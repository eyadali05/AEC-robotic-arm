"""
Cartesian path geometry + time scaling (v11) - the "MoveL / MoveC / blended spline" layer of a modern arm.

Geometry (all arc-length parameterised, so constant speed along the path really is constant):
  * LinePath(p0, p1)                      straight line              (MoveL)
  * ArcPath(p0, p_via, p1)                circle through 3 points    (MoveC)
  * BezierPath([c0, c1, ..., cn])         smooth free-form curve     (transit curves)
  * BlendedPolyline([w0, ..., wn], r)     corners rounded with radius r (move through via points without stopping)
  * CompositePath([...])                  chain of the above

Time scaling:
  * SmoothTrapezoid(L, vmax, amax)        trapezoidal speed with sinusoidal (jerk-limited) ramps:
                                          zero velocity AND zero acceleration at both ends, cruises at vmax,
                                          continuous acceleration everywhere -> no shocks on the servo gearboxes.

Orientation along a path is handled by the caller (approach elevation + wrist roll as functions of u).
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np


def _as3(p) -> np.ndarray:
    return np.asarray(p, dtype=np.float64).reshape(3).copy()


def smoothstep(u: float) -> float:
    """C2 smooth 0->1 blend (quintic)."""
    u = min(max(float(u), 0.0), 1.0)
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


class Path3D:
    """Dense-sampled curve with an arc-length lookup table. Subclasses implement `_raw(n)`."""

    kind = "path"

    def __init__(self, n: int = 241):
        pts = self._raw(max(8, int(n)))
        self._pts = np.asarray(pts, dtype=np.float64)
        seg = np.linalg.norm(np.diff(self._pts, axis=0), axis=1)
        self._cum = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(self._cum[-1])

    def _raw(self, n: int) -> np.ndarray:
        raise NotImplementedError

    @property
    def start(self) -> np.ndarray:
        return self._pts[0].copy()

    @property
    def end(self) -> np.ndarray:
        return self._pts[-1].copy()

    def point(self, u: float) -> np.ndarray:
        """Position at fraction u of the ARC LENGTH (u in [0, 1])."""
        if self.length < 1e-9:
            return self._pts[0].copy()
        s = min(max(float(u), 0.0), 1.0) * self.length
        i = int(np.searchsorted(self._cum, s, side="right") - 1)
        i = min(max(i, 0), len(self._pts) - 2)
        d = self._cum[i + 1] - self._cum[i]
        a = 0.0 if d < 1e-12 else (s - self._cum[i]) / d
        return (1.0 - a) * self._pts[i] + a * self._pts[i + 1]

    def tangent(self, u: float, h: float = 0.01) -> np.ndarray:
        a, b = self.point(max(0.0, u - h)), self.point(min(1.0, u + h))
        d = b - a
        n = float(np.linalg.norm(d))
        return d / n if n > 1e-9 else np.zeros(3)

    def polyline(self, n: int = 40) -> np.ndarray:
        return np.array([self.point(u) for u in np.linspace(0.0, 1.0, n)])

    def min_z(self) -> float:
        return float(np.min(self._pts[:, 2]))

    def max_z(self) -> float:
        return float(np.max(self._pts[:, 2]))


class LinePath(Path3D):
    kind = "line"

    def __init__(self, p0, p1):
        self.p0, self.p1 = _as3(p0), _as3(p1)
        super().__init__(n=9)

    def _raw(self, n):
        u = np.linspace(0.0, 1.0, n)[:, None]
        return (1.0 - u) * self.p0 + u * self.p1


class BezierPath(Path3D):
    kind = "bezier"

    def __init__(self, ctrl: Sequence, n: int = 241):
        self.ctrl = np.array([_as3(c) for c in ctrl])
        super().__init__(n=n)

    def _raw(self, n):
        c = self.ctrl
        k = len(c) - 1
        u = np.linspace(0.0, 1.0, n)
        from math import comb
        out = np.zeros((n, 3))
        for i in range(k + 1):
            b = comb(k, i) * (u ** i) * ((1.0 - u) ** (k - i))
            out += b[:, None] * c[i]
        return out


class ArcPath(Path3D):
    """Circular arc from p0 through p_via to p1 (falls back to a line if the points are collinear)."""

    kind = "arc"

    def __init__(self, p0, p_via, p1, n: int = 181):
        self.p0, self.pv, self.p1 = _as3(p0), _as3(p_via), _as3(p1)
        super().__init__(n=n)

    def _raw(self, n):
        a, b, c = self.p0, self.pv, self.p1
        ab, ac = b - a, c - a
        nrm = np.cross(ab, ac)
        nn = float(np.linalg.norm(nrm))
        if nn < 1e-9 or np.linalg.norm(ab) < 1e-6 or np.linalg.norm(ac) < 1e-6:
            u = np.linspace(0.0, 1.0, n)[:, None]
            return (1.0 - u) * a + u * c
        # circumcentre
        ab2, ac2 = ab @ ab, ac @ ac
        center = a + (np.cross(nrm, ab) * ac2 + np.cross(ac, nrm) * ab2) / (2.0 * nn * nn)
        r = float(np.linalg.norm(a - center))
        e1 = (a - center) / r
        e2 = np.cross(nrm / nn, e1)

        def ang(p):
            v = p - center
            return float(np.arctan2(v @ e2, v @ e1)) % (2 * np.pi)

        th_b, th_c = ang(b), ang(c)
        if not (0.0 <= th_b <= th_c):          # go the other way round so we pass through the via point
            th_c = th_c - 2 * np.pi
        th = np.linspace(0.0, th_c, n)
        return center + r * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)


class CompositePath(Path3D):
    kind = "composite"

    def __init__(self, parts: List[Path3D], n_per_part: int = 81):
        self.parts = [p for p in parts if p.length > 1e-6] or parts[:1]
        self._n_per = n_per_part
        super().__init__(n=0)

    def _raw(self, n):
        pts = []
        for i, p in enumerate(self.parts):
            seg = p.polyline(self._n_per)
            pts.append(seg if i == 0 else seg[1:])
        return np.vstack(pts)


class BlendedPolyline(CompositePath):
    """Polyline through waypoints whose corners are rounded (quadratic Bezier blends of radius <= r)."""

    kind = "blended"

    def __init__(self, waypoints: Sequence, blend_radius: float = 0.03):
        w = [_as3(p) for p in waypoints]
        parts: List[Path3D] = []
        if len(w) < 3:
            parts = [LinePath(w[0], w[-1])]
        else:
            cur = w[0]
            for i in range(1, len(w) - 1):
                a, b, c = w[i - 1], w[i], w[i + 1]
                la, lc = float(np.linalg.norm(b - a)), float(np.linalg.norm(c - b))
                r = min(blend_radius, 0.5 * la, 0.5 * lc)
                if r < 1e-4:
                    parts.append(LinePath(cur, b))
                    cur = b
                    continue
                pin = b + (a - b) / max(la, 1e-9) * r
                pout = b + (c - b) / max(lc, 1e-9) * r
                parts.append(LinePath(cur, pin))
                parts.append(BezierPath([pin, b, pout], n=41))
                cur = pout
            parts.append(LinePath(cur, w[-1]))
        super().__init__(parts)


# ------------------------------------------------------------------------------------- time scaling
class SmoothTrapezoid:
    """
    Distance profile s(t) for a path of length L: sinusoidal acceleration ramp, cruise, sinusoidal deceleration.
    Peak acceleration = amax, peak speed <= vmax, a(t) continuous, v = a = 0 at both ends.
    """

    def __init__(self, L: float, vmax: float, amax: float, min_duration: float = 0.0):
        self.L = max(float(L), 0.0)
        v = max(float(vmax), 1e-4)
        a = max(float(amax), 1e-4)
        if self.L < 1e-9:
            self.v, self.Ta, self.Tc = 0.0, 0.0, 0.0
            self.duration = max(min_duration, 0.0)
            self._scale = 1.0
            return
        Ta = np.pi * v / (2.0 * a)
        if v * Ta > self.L:                       # no cruise phase: lower the peak speed
            v = float(np.sqrt(2.0 * a * self.L / np.pi))
            Ta = np.pi * v / (2.0 * a)
        Tc = max(0.0, (self.L - v * Ta) / v)
        self.v, self.Ta, self.Tc = v, Ta, Tc
        T = 2.0 * Ta + Tc
        self._scale = 1.0
        if min_duration > T:                      # stretch uniformly in time
            self._scale = min_duration / T
            T = min_duration
        self.duration = T

    def s(self, t: float) -> float:
        if self.L < 1e-9:
            return 0.0
        t = min(max(float(t), 0.0), self.duration) / self._scale
        v, Ta, Tc = self.v, self.Ta, self.Tc
        T = 2.0 * Ta + Tc

        def acc_dist(tt):
            return 0.5 * v * (tt - Ta / np.pi * np.sin(np.pi * tt / Ta)) if Ta > 0 else 0.0

        if t < Ta:
            return acc_dist(t)
        if t < Ta + Tc:
            return 0.5 * v * Ta + v * (t - Ta)
        return self.L - acc_dist(max(0.0, T - t))

    def frac(self, t: float) -> float:
        return 0.0 if self.L < 1e-9 else min(1.0, self.s(t) / self.L)
