"""
Base-frame object tracking and the "selected target" used by the pick FSM (v10.3).

Why a second tracker on top of the image IoU tracker?
  * The camera rides on the wrist. Whenever the arm moves, every object jumps across the image, so image-space
    IoU matching loses identities exactly when the pick needs them (moving to the pre-grasp).
  * A static object, however, stays at the SAME place in the robot base frame. So identity is kept in the base
    frame: per image-track samples are filtered here, and the selected target is re-associated to whichever
    track of the same label re-appears near its last base-frame estimate ("reacquire").

Per track:     recent (t, x, y, width, ...) samples -> median position, spread (std), sample count, stable flag
Selected:      the object the user clicked. status TRACKING / LOST; last good estimate kept (with its age) so
               the FSM can decide what is still trustworthy instead of continuing blindly.

Nothing here moves the arm. The FSM reads estimates and decides.
"""
from __future__ import annotations

import collections
import time
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from ..types import Detection


@dataclass
class Sample:
    t: float
    xy: np.ndarray
    width_m: Optional[float]
    width_reliable: bool
    long_axis_xy: Optional[np.ndarray]
    conf: float
    settled: bool
    view_deg: float


@dataclass
class TrackRecord:
    track_id: int
    label: str
    samples: Deque[Sample] = field(default_factory=lambda: collections.deque(maxlen=30))
    first_seen: float = 0.0
    last_seen: float = 0.0
    last_t_frame: float = -1.0

    def window(self, n: int, since: float = -1.0, settled_only: bool = False) -> List[Sample]:
        out = [s for s in self.samples if s.t >= since and (s.settled or not settled_only)]
        return out[-n:]


def robust_stats(samples: List[Sample]) -> Tuple[Optional[np.ndarray], Optional[float]]:
    if not samples:
        return None, None
    xy = np.array([s.xy for s in samples])
    med = np.median(xy, axis=0)
    if len(samples) < 2:
        return med, None
    std = float(np.sqrt(np.mean(np.sum((xy - med) ** 2, axis=1))))      # RMS distance from the median
    return med, std


@dataclass
class SelectedTarget:
    track_id: int
    label: str
    xy: np.ndarray                    # last good (median) base-frame estimate
    std: Optional[float]
    n_obs: int
    selected_at: float
    last_seen: float                  # wall time of the newest sample of this target
    width_m: Optional[float] = None
    width_reliable: bool = False
    long_axis_xy: Optional[np.ndarray] = None
    status: str = "TRACKING"          # TRACKING | LOST
    reacquired: int = 0
    history: List[str] = field(default_factory=list)

    def age(self, now: Optional[float] = None) -> float:
        return (time.time() if now is None else now) - self.last_seen


class TargetManager:
    def __init__(self, cfg):
        self.cfg = cfg
        self.tracks: Dict[int, TrackRecord] = {}
        self.selected: Optional[SelectedTarget] = None

    @property
    def P(self) -> dict:
        return self.cfg.section("tracking")

    # ------------------------------------------------------------------ per frame (vision loop)
    def update(self, dets: List[Detection], now: float, arm_settled: bool) -> None:
        P = self.P
        win = int(P.get("window", 8))
        min_obs = int(P.get("min_obs", 5))
        tol = float(P.get("stable_std_m", 0.006))
        for d in dets:
            if d.track_id is None or d.track_id < 0 or d.base_xyz is None:
                continue
            rec = self.tracks.get(d.track_id)
            if rec is None:
                rec = self.tracks[d.track_id] = TrackRecord(d.track_id, d.label, first_seen=now)
            rec.label = d.label                       # v10.4: the tracker's voted label may change
            # a coasting box or the same frame seen again by the 30-50 Hz GUI loop is NOT a new measurement
            if not d.coasting and d.t_frame > rec.last_t_frame:
                rec.last_t_frame = d.t_frame
                rec.last_seen = now
                rec.samples.append(Sample(d.t_frame, d.base_xyz[:2].copy(), d.width_m, bool(d.width_reliable),
                                          None if d.long_axis_xy is None else d.long_axis_xy.copy(),
                                          float(d.conf), bool(arm_settled), float(d.view_deg)))
            sm = rec.window(win)
            med, std = robust_stats(sm)
            d.n_obs = len(rec.samples)
            d.xy_smooth = med
            d.pos_std_m = std
            d.stable = (len(sm) >= min_obs and std is not None and std <= tol)
        forget = float(P.get("forget_after_s", 4.0))
        for tid in [t for t, r in self.tracks.items() if now - r.last_seen > forget]:
            if self.selected is None or self.selected.track_id != tid:
                del self.tracks[tid]
        self._update_selected(now)

    def _size_ok(self, rec: "TrackRecord") -> bool:
        """
        v12 size gate: a track whose measured width differs from the selected target's by more than
        approach.size_gate_ratio is NOT the target (in the 2026-10-22 run a huge 'cup' box covering the gripper
        body and cable was adopted as the lost toy).
        """
        sel = self.selected
        if sel is None or not sel.width_m:
            return True
        ws = [s.width_m for s in rec.samples if s.width_m]
        if not ws:
            return True
        ratio = float(np.median(ws)) / max(float(sel.width_m), 1e-4)
        lim = float(self.cfg.section("approach").get("size_gate_ratio", 2.2))
        return 1.0 / lim <= ratio <= lim

    def _update_selected(self, now: float) -> None:
        sel = self.selected
        if sel is None:
            return
        P = self.P
        rec = self.tracks.get(sel.track_id)
        lost_after = float(P.get("lost_after_s", 0.5))
        if rec is not None and rec.samples and now - rec.last_seen <= lost_after:
            med, std = robust_stats(rec.window(int(P.get("window", 8))))
            sel.xy, sel.std, sel.n_obs, sel.last_seen = med, std, len(rec.samples), rec.last_seen
            sel.label = rec.label
            last = rec.samples[-1]
            rel = [s for s in rec.window(int(P.get("window", 8))) if s.width_m is not None]
            if rel:
                trusted = [s for s in rel if s.width_reliable]
                pool = trusted or rel
                sel.width_m = float(np.median([s.width_m for s in pool]))
                sel.width_reliable = bool(trusted)
            if last.long_axis_xy is not None:
                sel.long_axis_xy = last.long_axis_xy
            if sel.status != "TRACKING":
                sel.history.append(f"{time.strftime('%H:%M:%S')} visible again")
            sel.status = "TRACKING"
            return
        if sel.status == "TRACKING":
            sel.status = "LOST"
            sel.history.append(f"{time.strftime('%H:%M:%S')} lost (#{sel.track_id} not seen for {lost_after:.1f}s)")
        # reacquire: another image track of the same label close to the last base-frame estimate
        radius = float(P.get("reacquire_radius_m", 0.03))
        best, best_d = None, radius
        for tid, r in self.tracks.items():
            if tid == sel.track_id or not r.samples or now - r.last_seen > lost_after or not self._size_ok(r):
                continue
            med, _ = robust_stats(r.window(int(P.get("window", 8))))
            # v10.4: identity is the position; a different label (YOLOE word flip) only costs a little distance
            dist = float(np.linalg.norm(med - sel.xy)) + (0.0 if r.label == sel.label else 0.005)
            if dist < best_d:
                best, best_d = tid, dist
        if best is not None:
            old = sel.track_id
            sel.track_id = best
            sel.reacquired += 1
            msg = f"reacquired as #{best} (was #{old}), {best_d*1000:.0f} mm from the last estimate"
            sel.history.append(f"{time.strftime('%H:%M:%S')} {msg}")
            print(f"[TARGET] {msg}")
            self._update_selected(now)

    # ------------------------------------------------------------------ selection (main thread)
    def select(self, det: Detection) -> Optional[SelectedTarget]:
        if det.track_id is None or det.track_id < 0 or det.base_xyz is None:
            return None
        now = time.time()
        rec = self.tracks.get(det.track_id)
        xy = det.xy_smooth if det.xy_smooth is not None else det.base_xyz[:2]
        self.selected = SelectedTarget(det.track_id, det.label, np.asarray(xy, float).copy(), det.pos_std_m,
                                       det.n_obs, now, rec.last_seen if rec else now, det.width_m,
                                       bool(det.width_reliable),
                                       None if det.long_axis_xy is None else det.long_axis_xy.copy())
        self.selected.history.append(f"{time.strftime('%H:%M:%S')} selected #{det.track_id} '{det.label}'")
        return self.selected

    def clear(self) -> None:
        self.selected = None

    def follow(self, hint_xy: np.ndarray, radius: float, since: float) -> Optional[int]:
        """
        Used by the FSM after an arm move: image track ids usually change when the camera moves, so if the selected
        id has no measurement newer than `since`, adopt the same-label track whose fresh measurements lie closest to
        `hint_xy` (where the FSM expects the object to appear from the current pose), within `radius`.
        Returns the track id now followed (or None if nothing fresh is near).
        """
        sel = self.selected
        if sel is None:
            return None
        rec = self.tracks.get(sel.track_id)
        if rec is not None and any(s.t >= since for s in rec.samples):
            return sel.track_id
        best, best_d = None, radius
        for tid, r in self.tracks.items():
            fresh = [s for s in r.samples if s.t >= since]
            if not fresh or not self._size_ok(r):
                continue
            med, _ = robust_stats(fresh[-8:])
            d = float(np.linalg.norm(med - np.asarray(hint_xy)[:2])) + (0.0 if r.label == sel.label else 0.005)
            if d < best_d:
                best, best_d = tid, d
        if best is not None and best != sel.track_id:
            msg = f"following #{best} (was #{sel.track_id}) after the arm moved, {best_d*1000:.0f} mm from expected"
            sel.history.append(f"{time.strftime('%H:%M:%S')} {msg}")
            print(f"[TARGET] {msg}")
            sel.track_id = best
            sel.reacquired += 1
            sel.status = "TRACKING"
        return best

    def selected_samples(self, since: float, settled_only: bool = False) -> List[Sample]:
        """Fresh measurements of the selected target (follows reacquired ids) newer than `since` (frame time)."""
        if self.selected is None:
            return []
        rec = self.tracks.get(self.selected.track_id)
        if rec is None:
            return []
        return rec.window(30, since=since, settled_only=settled_only)

    def label_near(self, label: str, xy: np.ndarray, radius: float, since: float) -> Optional[Tuple[int, np.ndarray]]:
        """Any track of `label` with a sample newer than `since` within `radius` of xy (grasp / release checks)."""
        best = None
        for tid, r in self.tracks.items():
            if label is not None and r.label != label:
                continue
            fresh = [s for s in r.samples if s.t >= since]
            if not fresh:
                continue
            med, _ = robust_stats(fresh[-8:])
            d = float(np.linalg.norm(med - np.asarray(xy)[:2]))
            if d <= radius and (best is None or d < best[2]):
                best = (tid, med, d)
        return None if best is None else (best[0], best[1])
