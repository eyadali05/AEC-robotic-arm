"""Lazy MediaPipe fingertip detector used only by the post-pick placement workflow.

MediaPipe is intentionally imported inside ``MediaPipeFingerDetector.__init__`` so that
normal object detection / conveyor searching does not load the MediaPipe runtime.
The detector returns the index fingertip (landmark 8) in FULL-RESOLUTION camera pixels.
"""
from __future__ import annotations

import os
import tempfile
import urllib.request
from typing import Optional, Tuple

import cv2
import numpy as np


HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


class _NativeFingerDetector:
    """One-hand, index-fingertip detector with lazy import/model initialization.

    Supports both the legacy ``mp.solutions.hands`` API (MediaPipe 0.10.x builds
    that expose it) and the current Tasks HandLandmarker API.
    """

    def __init__(self, model_path: str, *, max_width: int = 640,
                 min_detection_confidence: float = 0.55,
                 min_presence_confidence: float = 0.55,
                 min_tracking_confidence: float = 0.55):
        # This must remain a local import. Do not import mediapipe at module scope.
        try:
            import mediapipe as mp
        except Exception as exc:  # ImportError and broken/incompatible wheel
            raise RuntimeError(
                "MediaPipe is not installed or could not be loaded. Install it with "
                "'python -m pip install mediapipe'."
            ) from exc

        self._mp = mp
        self._max_width = max(160, int(max_width))
        self._last_timestamp_ms = -1
        self._closed = False
        self.has_hand = False
        self.direction_pixel = None
        self._legacy = None
        self._landmarker = None

        # Prefer legacy solutions.hands when the installed 0.10.x package exposes it:
        # it includes its model assets and does not need a separate download. Newer
        # MediaPipe releases expose only the Tasks API, so use HandLandmarker there.
        solutions = getattr(mp, "solutions", None)
        hands_api = getattr(solutions, "hands", None) if solutions is not None else None
        if hands_api is not None:
            self._legacy = hands_api.Hands(
                static_image_mode=False,
                max_num_hands=2,
                model_complexity=1,
                min_detection_confidence=float(min_detection_confidence),
                min_tracking_confidence=float(min_tracking_confidence),
            )
            self._mode = "solutions"
        else:
            tasks = getattr(mp, "tasks", None)
            task_vision = getattr(tasks, "vision", None) if tasks is not None else None
            if task_vision is None or not hasattr(task_vision, "HandLandmarker"):
                raise RuntimeError(
                    "This MediaPipe build exposes neither Tasks HandLandmarker nor legacy solutions.hands. "
                    "Upgrade with 'python -m pip install --upgrade mediapipe'."
                )
            resolved = self._ensure_model(model_path)
            BaseOptions = tasks.BaseOptions
            Options = task_vision.HandLandmarkerOptions
            RunningMode = task_vision.RunningMode
            options = Options(
                base_options=BaseOptions(model_asset_path=resolved),
                running_mode=RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=float(min_detection_confidence),
                min_hand_presence_confidence=float(min_presence_confidence),
                min_tracking_confidence=float(min_tracking_confidence),
            )
            self._landmarker = task_vision.HandLandmarker.create_from_options(options)
            self._mode = "tasks"

    @staticmethod
    def _ensure_model(model_path: str) -> str:
        path = os.path.abspath(os.path.expanduser(str(model_path)))
        if os.path.isfile(path) and os.path.getsize(path) >= 500_000:
            return path
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix="hand_landmarker_", suffix=".task", dir=parent or None)
        os.close(fd)
        try:
            request = urllib.request.Request(HAND_LANDMARKER_URL, headers={"User-Agent": "robot-arm-placement/1.0"})
            with urllib.request.urlopen(request, timeout=25) as response, open(tmp_path, "wb") as out:
                total = 0
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > 20 * 1024 * 1024:
                        raise RuntimeError("MediaPipe hand model download exceeded the 20 MB safety limit")
                    out.write(chunk)
            if os.path.getsize(tmp_path) < 500_000:
                raise RuntimeError("Downloaded MediaPipe hand model is unexpectedly small")
            os.replace(tmp_path, path)
            print(f"[MEDIAPIPE] Downloaded Hand Landmarker model to {path}")
            return path
        except Exception as exc:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raise RuntimeError(
                "MediaPipe Tasks needs the hand_landmarker.task model. The automatic download failed. "
                f"Connect to the internet once or place the official model at: {path}. Details: {exc}"
            ) from exc

    def process(self, frame_bgr: np.ndarray, timestamp_s: float) -> Optional[Tuple[float, float, int]]:
        """Return (index_tip_x_px, index_tip_y_px, hand_id) or None."""
        self.has_hand = False
        self.direction_pixel = None
        if self._closed or frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
            return None
        h0, w0 = frame_bgr.shape[:2]
        if w0 <= 0 or h0 <= 0:
            return None
        frame = frame_bgr
        if w0 > self._max_width:
            scale = self._max_width / float(w0)
            frame = cv2.resize(frame_bgr, (self._max_width, max(1, int(round(h0 * scale)))),
                               interpolation=cv2.INTER_AREA)
        else:
            scale = 1.0
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if self._mode == "solutions":
            result = self._legacy.process(rgb)
            hands = getattr(result, "multi_hand_landmarks", None) or []
            self.has_hand = bool(hands)
            if len(hands) != 1:
                return None
            lm = hands[0].landmark[8]
            pip = hands[0].landmark[6]
        else:
            image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            stamp = int(float(timestamp_s) * 1000.0)
            stamp = max(self._last_timestamp_ms + 1, stamp)
            self._last_timestamp_ms = stamp
            result = self._landmarker.detect_for_video(image, stamp)
            hands = getattr(result, "hand_landmarks", None) or []
            self.has_hand = bool(hands)
            if len(hands) != 1:
                return None
            lm = hands[0][8]
            pip = hands[0][6]

        # Normalized landmarks are relative to the resized inference image. Restore
        # the original camera resolution before calibrated pixel-to-table projection.
        if not np.isfinite([lm.x, lm.y]).all() or not (0 <= lm.x <= 1 and 0 <= lm.y <= 1):
            return None
        if np.isfinite([pip.x, pip.y]).all() and 0 <= pip.x <= 1 and 0 <= pip.y <= 1:
            self.direction_pixel = (float(pip.x)*w0, float(pip.y)*h0)
        x = float(lm.x) * w0
        y = float(lm.y) * h0
        return float(np.clip(x, 0.0, w0 - 1)), float(np.clip(y, 0.0, h0 - 1)), 0

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for obj in (self._landmarker, self._legacy):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
        self._landmarker = None
        self._legacy = None
        self._mp = None


# Native inference lives in a fresh interpreter, never in the GUI/motor process.
# A native SIGSEGV becomes an EOF/exit code rather than killing the controller.
def _finger_worker(conn, model_path, kwargs):
    import faulthandler
    faulthandler.enable()
    detector = None
    try:
        detector = _NativeFingerDetector(model_path, **kwargs)
        conn.send(("ready",))
        while True:
            request = conn.recv()
            if request is None:
                break
            frame, ts = request
            obs = detector.process(frame, ts)
            conn.send(("result", obs, detector.has_hand, detector.direction_pixel))
    except EOFError:
        pass
    except Exception as exc:
        try:
            conn.send(("error", repr(exc)))
        except (OSError, EOFError):
            pass
    finally:
        if detector is not None:
            detector.close()
        conn.close()


class FingerWorkerStarting(Exception):
    """Worker is still starting; no observation is available."""


class MediaPipeFingerDetector:
    def __init__(self, model_path, **kwargs):
        import multiprocessing as mp
        import time
        ctx = mp.get_context("spawn")
        self._conn, child = ctx.Pipe()
        self._worker = ctx.Process(target=_finger_worker, args=(child, model_path, kwargs),
                                   daemon=True, name="isolated-mediapipe")
        self._worker.start()
        child.close()
        self._ready = False
        self._closed = False
        self._start = time.monotonic()
        self.has_hand = False
        self.direction_pixel = None

    def _receive(self, timeout):
        if not self._conn.poll(timeout):
            if not self._worker.is_alive():
                raise RuntimeError(f"MediaPipe worker exited ({self._worker.exitcode})")
            return None
        try:
            msg = self._conn.recv()
        except (EOFError, OSError) as exc:
            raise RuntimeError(f"MediaPipe worker disconnected (exit {self._worker.exitcode})") from exc
        if msg[0] == "error":
            raise RuntimeError(msg[1])
        return msg

    def process(self, frame_bgr, timestamp_s):
        import time
        if self._closed:
            raise RuntimeError("MediaPipe worker is closed")
        if not self._ready:
            msg = self._receive(0)
            if msg is None:
                if time.monotonic() - self._start > 45:
                    raise RuntimeError("MediaPipe worker startup timed out")
                raise FingerWorkerStarting()
            if msg[0] != "ready":
                raise RuntimeError("Unexpected MediaPipe startup response")
            self._ready = True
        try:
            self._conn.send((np.ascontiguousarray(frame_bgr), float(timestamp_s)))
            msg = self._receive(0.8)
        except (OSError, EOFError) as exc:
            raise RuntimeError("MediaPipe worker lost connection") from exc
        if msg is None or msg[0] != "result":
            raise RuntimeError("MediaPipe inference timed out; no motion authorised")
        _, obs, self.has_hand, self.direction_pixel = msg
        return obs

    def close(self):
        if self._closed:
            return
        self._closed = True
        # Closing the pipe also wakes an idle worker. Avoid waiting indefinitely on native teardown.
        self._conn.close()
        self._worker.join(0.2)
        if self._worker.is_alive():
            self._worker.terminate()
            self._worker.join(0.5)
        if self._worker.is_alive():
            self._worker.kill()
            self._worker.join(0.5)
