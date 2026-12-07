"""
Threaded camera capture.

A background thread always holds the newest frame + its capture timestamp; the control loop never blocks on
the camera (a USB hiccup can't freeze the arm). Timestamps are taken right after read() returns, exactly like
v9, so the existing `vision_lag_s` calibration stays valid.

v11: one class for both APIs that existed in v10 (`read_latest()` from camera.py and `latest()/wait_new()`
from the inline camera in system.py), condition-variable wake-up (no polling), auto re-open after 90 failed
reads, Windows DirectShow / Linux V4L2 back-ends, MJPG + buffer size 1 for low latency.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from ..config import IS_WINDOWS


def open_capture(dev: str, width: int, height: int, fps: int = 30) -> cv2.VideoCapture:
    src = int(dev) if str(dev).lstrip("-").isdigit() else dev
    if IS_WINDOWS:
        cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if isinstance(src, int) else cv2.VideoCapture(src)
    elif hasattr(cv2, "CAP_V4L2") and not str(src).startswith(("http", "rtsp")):
        cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"[VISION WARNING] Could not open {dev}, falling back to index 0...")
        cap = cv2.VideoCapture(0)
    # MJPG before resolution so the driver doesn't throttle HD to 5-10 FPS over USB 2.0
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep latency low where supported
    except Exception:
        pass
    aw, ah = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if cap.isOpened() and (aw, ah) != (width, height):
        print(f"[VISION WARNING] Camera gave {aw}x{ah} instead of {width}x{height} - calibration K will be off!")
    return cap


@dataclass(frozen=True)
class FramePacket:
    seq: int
    ts: float          # time.time() wall clock (matches the kinematics joint history)
    perf_ts: float
    image: np.ndarray


class ThreadedCamera:
    def __init__(self, dev: str, width: int, height: int, target_fps: int = 30):
        self.dev = dev
        self.width, self.height, self.req_fps = width, height, target_fps
        self._cond = threading.Condition()
        self._pkt: Optional[FramePacket] = None
        self._seq = 0
        self._fails = 0
        self._running = True
        self.fps = 0.0
        self.cap = open_capture(dev, width, height, target_fps)
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()

    def _loop(self):
        last = None
        while self._running:
            ok, frame = self.cap.read() if self.cap is not None else (False, None)
            t = time.time()
            if not ok or frame is None:
                self._fails += 1
                time.sleep(0.01)
                if self._fails >= 90 and self._running:          # camera unplugged / driver hiccup
                    print("[VISION WARNING] camera stopped delivering frames - re-opening")
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                    self.cap = open_capture(self.dev, self.width, self.height, self.req_fps)
                    self._fails = 0
                continue
            self._fails = 0
            with self._cond:
                self._seq += 1
                self._pkt = FramePacket(self._seq, t, time.perf_counter(), frame)
                self._cond.notify_all()
            if last is not None and t > last:
                inst = 1.0 / (t - last)
                self.fps = inst if self.fps == 0.0 else 0.9 * self.fps + 0.1 * inst
            last = t

    # ------------------------------------------------------------------ v10 camera.py API
    def read_latest(self, last_id: int = -1, timeout: float = 0.03) -> Tuple[bool, Optional[np.ndarray], float, int]:
        """(is_new, frame, t_frame, frame_id). Waits up to `timeout` for a frame newer than last_id."""
        with self._cond:
            if timeout > 0:
                self._cond.wait_for(lambda: (self._pkt is not None and self._pkt.seq != last_id) or not self._running,
                                    timeout=timeout)
            pkt = self._pkt
        if pkt is None:
            return False, None, 0.0, -1
        return pkt.seq != last_id, pkt.image, pkt.ts, pkt.seq

    # ------------------------------------------------------------------ v10 system.py API
    def latest(self) -> Optional[FramePacket]:
        with self._cond:
            return self._pkt

    def wait_new(self, last_seq: int, timeout: float = 0.08) -> Optional[FramePacket]:
        with self._cond:
            self._cond.wait_for(lambda: (self._pkt is not None and self._pkt.seq > last_seq) or not self._running,
                                timeout=timeout)
            if self._pkt is not None and self._pkt.seq > last_seq:
                return self._pkt
        return None

    @property
    def healthy(self) -> bool:
        return self._pkt is not None and self._fails < 30

    def release(self):
        self._running = False
        with self._cond:
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)
        try:
            self.cap.release()
        except Exception:
            pass


CameraStream = ThreadedCamera   # v10 name
