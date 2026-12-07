"""Small, hardware-independent helpers for the pick -> finger-place workflow."""
from __future__ import annotations

from collections import deque
from typing import Optional, Tuple

import numpy as np


class StablePointTracker:
    """Accept a table point only after it stays in one place for a continuous interval.

    Input timestamps must be camera-frame timestamps (not UI-loop timestamps), and points
    must already be projected into table/base XY metres.  Missing frames, track changes,
    or excessive point movement restart the hold timer.
    """

    def __init__(self, hold_s: float = 2.0, jitter_m: float = 0.018,
                 max_gap_s: float = 0.65, min_observations: int = 5):
        self.hold_s = max(0.1, float(hold_s))
        self.jitter_m = max(0.001, float(jitter_m))
        self.max_gap_s = max(0.05, float(max_gap_s))
        self.min_observations = max(2, int(min_observations))
        self.reset()

    def reset(self) -> None:
        self._points = deque(maxlen=64)
        self._start_t: Optional[float] = None
        self._last_t: Optional[float] = None
        self._track_id: Optional[int] = None
        self._last_result_t: Optional[float] = None

    @property
    def last_timestamp(self) -> Optional[float]:
        return self._last_t

    @property
    def observation_count(self) -> int:
        return len(self._points)

    def update(self, point_xy_m, timestamp: float, track_id: int = -1) -> Optional[np.ndarray]:
        p = np.asarray(point_xy_m, dtype=np.float64).reshape(-1)
        if p.size < 2 or not np.all(np.isfinite(p[:2])):
            self.reset()
            return None
        p = p[:2].copy()
        t = float(timestamp)
        if not np.isfinite(t):
            self.reset()
            return None
        tid = int(track_id) if track_id is not None else -1

        if self._last_t is not None and t <= self._last_t + 1e-6:
            # The same camera frame must never count twice toward the two-second hold.
            return None
        if self._last_t is not None and (t - self._last_t > self.max_gap_s or
                                        (self._track_id not in (None, -1, tid) and tid != -1)):
            self.reset()

        if not self._points:
            self._start_t = t
            self._track_id = tid
            self._points.append((t, p))
            self._last_t = t
            return None

        pts = np.asarray([q for _, q in self._points] + [p], dtype=np.float64)
        centre = np.median(pts, axis=0)
        if float(np.max(np.linalg.norm(pts - centre, axis=1))) > self.jitter_m:
            # A moving finger is not a valid placement point. Start a fresh hold at its new location.
            self.reset()
            self._start_t = t
            self._track_id = tid
            self._points.append((t, p))
            self._last_t = t
            return None

        if self._track_id in (None, -1) and tid != -1:
            self._track_id = tid
        self._points.append((t, p))
        self._last_t = t
        if self._start_t is None or t - self._start_t < self.hold_s:
            return None
        if len(self._points) < self.min_observations:
            return None
        result = np.median(np.asarray([q for _, q in self._points]), axis=0)
        self._last_result_t = t
        return result
