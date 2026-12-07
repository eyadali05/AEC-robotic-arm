"""
Trajectory generation.

* Minimum-jerk (quintic) time scaling - zero velocity AND acceleration at both ends, which is much
  kinder to hobby servo gearboxes than linear or cosine ramps.
* Per-joint velocity / acceleration limits -> the slowest joint sets the duration (synchronised move).
  The shoulder has the lowest limits by default.
* Torque-aware joint sequencing ("tuck before lift"): we evaluate a few staggered timings (elbow/wrist
  lead vs. shoulder lead) and keep the one with the lowest peak shoulder holding torque along the path.
  Folding the forearm before the shoulder lifts shortens the lever arm the shoulder has to fight.
* Straight-line Cartesian segments for approach / descend / lift.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

# min-jerk peak values for a unit move in unit time
MJ_PEAK_VEL = 1.875
MJ_PEAK_ACC = 5.7735


def min_jerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


def min_jerk_duration(delta: float, vmax: float, amax: float) -> float:
    d = abs(delta)
    if d < 1e-9:
        return 0.0
    return max(MJ_PEAK_VEL * d / max(vmax, 1e-6), np.sqrt(MJ_PEAK_ACC * d / max(amax, 1e-6)))


@dataclass
class JointTrajectory:
    q0: np.ndarray
    q1: np.ndarray
    duration: float
    windows: np.ndarray            # [n,2] start/end fraction of the total duration for each joint
    label: str = "sync"
    peak_shoulder_nm: float = 0.0

    def sample(self, t: float) -> np.ndarray:
        a = 1.0 if self.duration <= 1e-6 else min(max(t / self.duration, 0.0), 1.0)
        q = self.q0.copy()
        for i in range(len(q)):
            w0, w1 = self.windows[i]
            s = (a - w0) / max(w1 - w0, 1e-6)
            q[i] = self.q0[i] + min_jerk(s) * (self.q1[i] - self.q0[i])
        return q

    def done(self, t: float) -> bool:
        return t >= self.duration


SEQUENCES = {
    # name: (shoulder window, elbow+wrist window)
    "sync": ((0.0, 1.0), (0.0, 1.0)),
    "tuck_first": ((0.30, 1.0), (0.0, 0.70)),     # fold/unfold elbow+wrist first, shoulder later
    "shoulder_first": ((0.0, 0.70), (0.30, 1.0)),
}


def plan_joint_move(q0: np.ndarray, q1: np.ndarray, vmax: np.ndarray, amax: np.ndarray,
                    speed_scale: float = 1.0, min_duration: float = 0.35,
                    shoulder_torque_fn: Optional[Callable[[np.ndarray], float]] = None,
                    sequencing: bool = True, n_samples: int = 16,
                    sequence_hint: Optional[str] = None) -> JointTrajectory:
    """Synchronised min-jerk joint move, optionally with torque-aware sequencing of the shoulder."""
    q0 = np.asarray(q0, dtype=np.float64).copy()
    q1 = np.asarray(q1, dtype=np.float64).copy()
    s = max(float(speed_scale), 0.05)
    v = np.asarray(vmax, dtype=np.float64) * s
    a = np.asarray(amax, dtype=np.float64) * s * s
    n = len(q0)

    def build(name: str) -> JointTrajectory:
        sh_w, ew_w = SEQUENCES[name]
        win = np.tile(np.array([0.0, 1.0]), (n, 1))
        win[1] = sh_w
        win[2] = ew_w
        win[3] = ew_w
        if name == "tuck_first":
            # When carrying a payload, rotate/fold the wrist with the elbow before the heavy shoulder starts.
            win[4] = ew_w
        T = min_duration
        for i in range(n):
            frac = max(win[i, 1] - win[i, 0], 1e-3)
            T = max(T, min_jerk_duration(q1[i] - q0[i], v[i], a[i]) / frac)
        return JointTrajectory(q0, q1, T, win, name)

    if sequence_hint is not None:
        if sequence_hint not in SEQUENCES:
            raise ValueError(f"unknown joint sequence hint: {sequence_hint!r}")
        cands = [build(sequence_hint)]
    else:
        cands = [build("sync")]
        big_shoulder_move = abs(q1[1] - q0[1]) > np.radians(4.0)
        if sequencing and shoulder_torque_fn is not None and big_shoulder_move and n >= 4:
            cands += [build("tuck_first"), build("shoulder_first")]
    if shoulder_torque_fn is None:
        return cands[0]

    best = None
    for tr in cands:
        peak = max(abs(shoulder_torque_fn(tr.sample(tr.duration * k / (n_samples - 1)))) for k in range(n_samples))
        tr.peak_shoulder_nm = peak
        # small preference for the plain synchronised move & for shorter durations
        score = peak * (1.0 if tr.label == "sync" else 1.04) + 0.01 * tr.duration
        if best is None or score < best[0]:
            best = (score, tr)
    return best[1]


@dataclass
class CartesianSegment:
    p0: np.ndarray
    p1: np.ndarray
    duration: float

    @staticmethod
    def plan(p0: np.ndarray, p1: np.ndarray, speed_mps: float, speed_scale: float = 1.0,
             min_duration: float = 0.4) -> "CartesianSegment":
        L = float(np.linalg.norm(np.asarray(p1) - np.asarray(p0)))
        v = max(speed_mps * max(speed_scale, 0.05), 1e-3)
        return CartesianSegment(np.asarray(p0, float).copy(), np.asarray(p1, float).copy(),
                                max(min_duration, MJ_PEAK_VEL * L / v))

    def sample(self, t: float) -> np.ndarray:
        a = 1.0 if self.duration <= 1e-6 else min(max(t / self.duration, 0.0), 1.0)
        return self.p0 + min_jerk(a) * (self.p1 - self.p0)

    def done(self, t: float) -> bool:
        return t >= self.duration


def sample_path_clearance(traj: JointTrajectory, z_fn: Callable[[np.ndarray], float], n: int = 20) -> float:
    """Lowest value of z_fn (e.g. TCP / wrist height) along a joint trajectory."""
    return min(z_fn(traj.sample(traj.duration * k / (n - 1))) for k in range(n))


# =====================================================================================================
# v11: time-stamped joint splines + Cartesian path compilation ("MoveL / MoveC / curved transit")
# =====================================================================================================
def _hermite_tangents(t: np.ndarray, y: np.ndarray, monotone: bool = True) -> np.ndarray:
    """Per-joint tangents for a cubic Hermite spline (zero at both ends; Fritsch-Carlson limited inside)."""
    n = len(t)
    m = np.zeros_like(y)
    if n < 3:
        return m
    h = np.diff(t)
    d = np.diff(y, axis=0) / np.maximum(h, 1e-9)[:, None]
    for i in range(1, n - 1):
        w1, w2 = h[i], h[i - 1]
        m[i] = (w1 * d[i - 1] + w2 * d[i]) / max(w1 + w2, 1e-9)        # weighted central difference
        if monotone:
            same = d[i - 1] * d[i] > 0.0
            lim = 3.0 * np.minimum(np.abs(d[i - 1]), np.abs(d[i]))
            m[i] = np.where(same, np.clip(m[i], -lim, lim), 0.0)
    return m


class JointSplineTrajectory:
    """
    Cubic-Hermite joint trajectory through time-stamped waypoints. Interface-compatible with JointTrajectory
    (sample / done / duration / q0 / q1 / label), so every motion state can run either kind.
    """

    def __init__(self, times: Sequence[float], qs: Sequence[np.ndarray], label: str = "spline",
                 monotone: bool = True, path_pts: Optional[np.ndarray] = None):
        self.t = np.asarray(times, dtype=np.float64)
        self.q = np.asarray(qs, dtype=np.float64)
        self.m = _hermite_tangents(self.t, self.q, monotone)
        self.duration = float(self.t[-1] - self.t[0]) if len(self.t) > 1 else 0.0
        self.t -= self.t[0]
        self.q0 = self.q[0].copy()
        self.q1 = self.q[-1].copy()
        self.label = label
        self.peak_shoulder_nm = 0.0
        self.path_pts = path_pts              # TCP polyline (for the 3-D / HUD preview)

    def sample(self, t: float) -> np.ndarray:
        if len(self.t) == 1 or t <= 0.0:
            return self.q0.copy()
        if t >= self.duration:
            return self.q1.copy()
        i = int(np.searchsorted(self.t, t, side="right") - 1)
        i = min(max(i, 0), len(self.t) - 2)
        h = self.t[i + 1] - self.t[i]
        s = (t - self.t[i]) / max(h, 1e-9)
        s2, s3 = s * s, s * s * s
        h00, h10 = 2 * s3 - 3 * s2 + 1, s3 - 2 * s2 + s
        h01, h11 = -2 * s3 + 3 * s2, s3 - s2
        return h00 * self.q[i] + h10 * h * self.m[i] + h01 * self.q[i + 1] + h11 * h * self.m[i + 1]

    def done(self, t: float) -> bool:
        return t >= self.duration

    def max_joint_speed(self, n: int = 60) -> np.ndarray:
        if self.duration <= 1e-6:
            return np.zeros(self.q.shape[1])
        ts = np.linspace(0.0, self.duration, n)
        qs = np.array([self.sample(x) for x in ts])
        return np.max(np.abs(np.diff(qs, axis=0)), axis=0) / (ts[1] - ts[0])

    def retimed(self, factor: float) -> "JointSplineTrajectory":
        tr = JointSplineTrajectory(self.t * float(factor), self.q, self.label, path_pts=self.path_pts)
        return tr


def plan_joint_spline(waypoints: Sequence[np.ndarray], vmax: np.ndarray, amax: np.ndarray, speed_scale: float = 1.0,
                      min_duration: float = 0.35, label: str = "via") -> JointSplineTrajectory:
    """Smooth joint-space move THROUGH via points (no stop at the via points)."""
    W = [np.asarray(w, dtype=np.float64) for w in waypoints]
    s = max(float(speed_scale), 0.05)
    v = np.asarray(vmax, dtype=np.float64) * s
    a = np.asarray(amax, dtype=np.float64) * s * s
    times = [0.0]
    for w0, w1 in zip(W[:-1], W[1:]):
        seg = max(min_jerk_duration(float(d), float(vi), float(ai)) for d, vi, ai in zip(w1 - w0, v, a))
        times.append(times[-1] + max(0.15, 0.75 * seg))
    tr = JointSplineTrajectory(times, W, label, monotone=False)
    peak = tr.max_joint_speed()
    ratio = float(np.max(peak / np.maximum(v, 1e-6)))
    stretch = max(ratio, min_duration / max(tr.duration, 1e-6), 1.0)
    return tr.retimed(stretch) if stretch > 1.0 + 1e-6 else tr


def compile_cartesian_path(kin, path, orient_fn: Callable[[float], Tuple[Optional[float], Optional[float]]],
                           q_start: np.ndarray, speed_mps: float, accel_mps2: float,
                           vmax_joint: np.ndarray, speed_scale: float = 1.0, sample_dt: float = 0.04,
                           max_err: float = 0.006, min_duration: float = 0.4, clearance_fn=None,
                           label: str = "cartesian", q_goal: Optional[np.ndarray] = None
                           ) -> Tuple[Optional[JointSplineTrajectory], str]:
    """
    Solve IK along a Cartesian path ONCE (in a worker thread) and return a smooth joint spline.

    * the TCP follows `path` with a jerk-limited trapezoidal speed profile (speed_mps, accel_mps2)
    * orient_fn(u) -> (approach elevation [rad] or None, wrist roll [rad] or None) along the path
    * every sample must track the geometry within `max_err`, joints may not flip branches, and the
      optional clearance_fn(q) must hold -> otherwise (None, reason) and the caller falls back
    * if the result would exceed a joint speed limit, the whole move is slowed down uniformly
    * q_goal (optional, e.g. the planner's grasp joints): every IK solve is seeded with a prediction that moves
      toward it, which keeps the solution on the same arm configuration the planner verified
    """
    from .paths import SmoothTrapezoid   # local import keeps this module importable on its own
    sc = max(float(speed_scale), 0.05)
    prof = SmoothTrapezoid(path.length, speed_mps * sc, accel_mps2 * sc * sc, min_duration=min_duration)
    T = prof.duration
    n = max(3, int(np.ceil(T / max(sample_dt, 0.01))) + 1)
    ts = np.linspace(0.0, T, n)
    q = np.asarray(q_start, dtype=np.float64).copy()
    qs = [q.copy()]
    pts = [kin.get_tcp_pose(q)]
    worst = 0.0
    q_s = qs[0].copy()
    q_g = None if q_goal is None else np.asarray(q_goal, dtype=np.float64)
    u_prev = 0.0
    relaxed = 0                          # samples whose approach angle had to be relaxed (v12 diagnostics)
    v_lim = np.asarray(vmax_joint, dtype=np.float64) * sc
    de_prev = 0.0
    for k in range(1, n):
        u = prof.frac(ts[k])
        p = path.point(u)
        elev, roll = orient_fn(u)
        r_k = float(q[4] if roll is None else roll)
        seed = q if q_g is None else q + (u - u_prev) * (q_g - q_s)
        seed = kin.limits.clip(seed) if hasattr(kin, "limits") else seed
        u_prev = u
        # v12: the largest joint change between two samples that the speed check below could still accept
        # (3x the joint speed limit, after which the path would be refused anyway) - anything bigger is an IK
        # branch switch / wrist chatter, not motion, and is never taken when a continuous alternative exists
        lim_k = 3.0 * v_lim[:4] * max(float(ts[k] - ts[k - 1]), 1e-3) + 0.01
        cont = lambda qn: bool(np.all(np.abs(qn[:4] - q[:4]) <= lim_k))     # noqa: E731
        if elev is not None:
            q_new, err, _ = kin.solve_ik_approach(p, float(elev), r_k, q_seed=seed, iters=16)
            flipped = not cont(q_new)
            if err > max_err or flipped:
                # orientation relaxation: among reachable approach angles near the requested one, take the
                # solution closest to the previous joints -> the wrist stays continuous near joint limits
                best = None
                for de in (0.05, -0.05, 0.10, -0.10, 0.17, -0.17, 0.26, -0.26, 0.35, -0.35):
                    q_try, e_try, _ = kin.solve_ik_approach(p, float(elev) + de, r_k, q_seed=seed, iters=16)
                    if e_try <= max_err and cont(q_try):
                        # v12: also keep the relaxation itself continuous from sample to sample (no wrist chatter)
                        cost = float(np.max(np.abs(q_try[:4] - q[:4]))) + 0.3 * abs(de) + 1.0 * abs(de - de_prev)
                        if best is None or cost < best[0]:
                            best = (cost, q_try, e_try, de)
                if best is not None:
                    q_new, err = best[1], best[2]
                    de_prev = best[3]
                    relaxed += 1
            else:
                de_prev = 0.0
            # last resort (v12: also when the exact-orientation solution is on the other IK branch): position only,
            # NO null-space drift - the joints stay continuous, the approach angle drifts a little instead
            if err > max_err or not cont(q_new):
                q_new, err = kin.solve_ik_track(p, q if q_g is None else seed, r_k)
                relaxed += 1
        else:
            q_new, err = kin.solve_ik_track(p, seed, r_k)
        worst = max(worst, err)
        if err > max_err:
            return None, f"{label}: IK error {err*1000:.0f}mm at {u*100:.0f}% of the path"
        jump = np.abs(q_new[:4] - q[:4])
        if float(np.max(jump)) > 0.35:
            j = int(np.argmax(jump))
            return None, (f"{label}: joint branch flip at {u*100:.0f}% of the path (joint {j+1} "
                          f"{np.degrees(q[j]):.0f}->{np.degrees(q_new[j]):.0f}deg, err {err*1000:.1f}mm)")
        if clearance_fn is not None and not clearance_fn(q_new):
            return None, f"{label}: clearance violated at {u*100:.0f}% of the path"
        q = q_new
        qs.append(q.copy())
        pts.append(p)
    tr = JointSplineTrajectory(ts, qs, label, path_pts=np.array(pts))
    v = np.asarray(vmax_joint, dtype=np.float64) * sc
    ratio = float(np.max(tr.max_joint_speed() / np.maximum(v, 1e-6)))
    if ratio > 3.0:
        return None, f"{label}: joint motion too abrupt along the path (x{ratio:.1f} over the speed limit)"
    if ratio > 1.0:
        tr = tr.retimed(ratio * 1.05)
    rel = f", angle relaxed at {relaxed}/{n - 1} samples" if relaxed else ""
    return tr, f"ok ({tr.duration:.1f}s, max err {worst*1000:.1f}mm{rel})"
