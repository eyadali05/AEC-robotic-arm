"""
Hand-eye calibration from static ArUco markers (v10.4) - numpy only.

Model: the camera is rigidly mounted on the wrist (S5 body). For arm pose q_i and marker j seen by solvePnP at
t_ij (marker centre in camera coordinates) with normal n_ij:

    base position   W(q_i) @ X @ [t_ij, 1]  =  [m_jx, m_jy, z_table]      (markers lie flat on the table)
    base normal     R(W(q_i) X) n_ij        ~  [0, 0, 1]

W(q) = wrist frame from the (accurate) kinematics, X = unknown 4x4 camera pose in the wrist frame.
Unknowns: X (6), every marker's x/y (2 each) and the table height (1). Solved with Levenberg-Marquardt on numeric
Jacobians, then once more without outliers. Rotations about the base (yaw) AND the pitch axes are needed to make X
observable - the calibration task visits such poses.

This replaces the URDF camera link + 'camera_tilt_corr_rotvec' + forced 'tcp_ahead_of_camera_m' with one
measured transform, which is what the CAL check flags when it is wrong.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class Observation:
    W: np.ndarray            # 4x4 wrist frame at the COMMANDED pose (kept for reference)
    marker_id: int
    t_cam: np.ndarray        # marker centre in the camera frame [m]
    n_cam: Optional[np.ndarray]
    q: Optional[np.ndarray] = None       # commanded joints (needed for the droop model)
    tau: Optional[np.ndarray] = None     # gravity torques at q [Nm]
    frame: int = 0                       # observations of one camera frame share the pose


@dataclass
class HandEyeResult:
    X: np.ndarray
    table_z: float
    rms_before_mm: float
    rms_after_mm: float
    n_obs: int
    n_poses: int
    markers: Dict[int, Tuple[float, float]]
    per_marker_spread_mm: Dict[int, float]
    sag_deg_per_nm: Tuple[float, float] = (0.0, 0.0)     # residual droop (shoulder, elbow) on top of sag_comp


def _se3(d: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(d[:3], dtype=np.float64).reshape(3, 1))[0]
    T[:3, 3] = d[3:6]
    return T


class _Problem:
    """
    params = [dX(6), k_shoulder, k_elbow (rad/Nm, residual droop), marker xy (2 per marker), (table z if free)]
    real pose = commanded - k * tau  (the arm droops along its gravity torque; tau from the URDF masses)
    """
    def __init__(self, obs: List[Observation], X0: np.ndarray, normal_w: float, wrist_fn, table_z: Optional[float],
                 fit_sag: bool):
        self.obs = obs
        self.X0 = X0
        self.ids = sorted({o.marker_id for o in obs})
        self.idx = {m: k for k, m in enumerate(self.ids)}
        self.normal_w = normal_w
        self.wrist_fn = wrist_fn
        self.fixed_z = table_z
        self.fit_sag = fit_sag and wrist_fn is not None and all(o.q is not None for o in obs)
        self.frames: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        for o in obs:
            if o.frame not in self.frames:
                self.frames[o.frame] = (o.q, o.tau)
        self._cache_k = None
        self._cache_W: Dict[int, np.ndarray] = {}

    def n_params(self) -> int:
        return 8 + 2 * len(self.ids) + (0 if self.fixed_z is not None else 1)

    def _W(self, o: Observation, k: np.ndarray) -> np.ndarray:
        if not self.fit_sag:
            return o.W
        key = (float(k[0]), float(k[1]))
        if self._cache_k != key:
            self._cache_k, self._cache_W = key, {}
        W = self._cache_W.get(o.frame)
        if W is None:
            q, tau = self.frames[o.frame]
            dq = np.zeros(5)
            dq[1], dq[2] = -k[0] * tau[1], -k[1] * tau[2]
            W = self._cache_W[o.frame] = self.wrist_fn(np.asarray(q, float) + dq)
        return W

    def unpack(self, p):
        X = self.X0 @ _se3(p[:6])
        k = p[6:8] if self.fit_sag else np.zeros(2)
        n = 2 * len(self.ids)
        m = p[8:8 + n].reshape(-1, 2)
        zt = self.fixed_z if self.fixed_z is not None else p[8 + n]
        return X, k, m, zt

    def residual(self, p, mask=None):
        X, k, m, zt = self.unpack(p)
        out = []
        for i, o in enumerate(self.obs):
            if mask is not None and not mask[i]:
                continue
            T = self._W(o, k) @ X
            pb = T[:3, :3] @ o.t_cam + T[:3, 3]
            mj = m[self.idx[o.marker_id]]
            out.extend([pb[0] - mj[0], pb[1] - mj[1], pb[2] - zt])
            if o.n_cam is not None and self.normal_w > 0:
                nb = T[:3, :3] @ o.n_cam
                out.extend([self.normal_w * nb[0], self.normal_w * nb[1]])
        if self.fit_sag:                                   # weak prior: droop is not huge
            out.extend([0.002 * k[0] / np.radians(5), 0.002 * k[1] / np.radians(5)])
        return np.asarray(out)

    def pos_errors(self, p) -> np.ndarray:
        X, k, m, zt = self.unpack(p)
        e = []
        for o in self.obs:
            T = self._W(o, k) @ X
            pb = T[:3, :3] @ o.t_cam + T[:3, 3]
            mj = m[self.idx[o.marker_id]]
            e.append(np.linalg.norm(pb - np.array([mj[0], mj[1], zt])))
        return np.asarray(e)

    def init_params(self, X: np.ndarray) -> np.ndarray:
        pts = {m: [] for m in self.ids}
        for o in self.obs:
            T = o.W @ X
            pts[o.marker_id].append(T[:3, :3] @ o.t_cam + T[:3, 3])
        m = np.array([np.mean(pts[i], axis=0)[:2] for i in self.ids]).ravel()
        p = [np.zeros(8), m]
        if self.fixed_z is None:
            p.append([float(np.mean([np.mean(pts[i], axis=0)[2] for i in self.ids]))])
        return np.concatenate(p)


def _lm(prob: _Problem, p: np.ndarray, mask=None, iters: int = 60) -> np.ndarray:
    lam = 1e-3
    r = prob.residual(p, mask)
    cost = float(r @ r)
    for _ in range(iters):
        J = np.zeros((len(r), len(p)))
        for k in range(len(p)):
            h = 1e-6 if k >= 3 else 1e-7
            dp = np.zeros(len(p))
            dp[k] = h
            J[:, k] = (prob.residual(p + dp, mask) - r) / h
        A = J.T @ J
        g = J.T @ r
        improved = False
        step = np.zeros(len(p))
        for _ in range(8):
            step = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
            pn = p + step
            rn = prob.residual(pn, mask)
            cn = float(rn @ rn)
            if cn < cost:
                p, r, cost = pn, rn, cn
                lam = max(lam / 3.0, 1e-9)
                improved = True
                break
            lam *= 4.0
        if not improved or float(np.max(np.abs(step))) < 1e-9:
            break
    return p


def solve_hand_eye(obs: List[Observation], X0: np.ndarray, normal_w: float = 0.02, wrist_fn=None,
                   table_z: Optional[float] = None, fit_sag: bool = True) -> HandEyeResult:
    """
    wrist_fn(q) -> 4x4 wrist frame (enables the droop model); table_z fixes the table height (recommended: the
    z_floor you tuned with marker touches - otherwise the table height trades off against the droop).
    """
    if len(obs) < 12:
        raise ValueError(f"only {len(obs)} marker observations - need more poses / markers in view")
    prob = _Problem(obs, X0, normal_w, wrist_fn, table_z, fit_sag)
    p0 = prob.init_params(X0)
    # 'before': spread of the markers' positions across poses with the CURRENT camera model (X0, no droop)
    pts = {m: [] for m in prob.ids}
    for o in obs:
        T = o.W @ X0
        pts[o.marker_id].append(T[:3, :3] @ o.t_cam + T[:3, 3])
    eb = []
    for m_, P in pts.items():
        P = np.array(P)
        c = P.mean(axis=0)
        if table_z is not None:
            c[2] = table_z
        eb.extend(np.linalg.norm(P - c, axis=1))
    rms_before = float(np.sqrt(np.mean(np.square(eb)))) * 1000.0
    p = _lm(prob, p0)
    e = prob.pos_errors(p)
    mask = e <= max(0.006, 3.0 * float(np.median(e)))
    if mask.sum() >= 12 and mask.sum() < len(obs):
        p = _lm(prob, p, mask)
        e = prob.pos_errors(p)
    keep = e <= max(0.006, 3.0 * float(np.median(e)))
    rms_after = float(np.sqrt(np.mean(e[keep] ** 2))) * 1000.0
    X, k, m, zt = prob.unpack(p)
    spread = {}
    for mid in prob.ids:
        ek = [e[i] for i, o in enumerate(obs) if o.marker_id == mid and keep[i]]
        spread[mid] = float(np.sqrt(np.mean(np.square(ek)))) * 1000.0 if ek else float("nan")
    return HandEyeResult(X, float(zt), rms_before, rms_after, int(keep.sum()), len(prob.frames),
                         {mid: (float(m[i][0]), float(m[i][1])) for mid, i in prob.idx.items()}, spread,
                         (float(np.degrees(k[0])), float(np.degrees(k[1]))))
