"""
v12 scan pose = "gripper tip a given height above the REAL table, camera looking at the workspace".

Why not a fixed joint vector: the old default [0, 0, 65, 70, 0] deg puts the TCP 12.3 cm above the base frame,
which is only ~7.5 cm above a table at z_floor = 4.8 cm in the model - and the real arm sags under the shoulder's
gravity load, so the real tip ended up ~5 cm above the table (the 2026-10-22 photo). A height can only be met
reliably if it is (1) computed for the actual table height and (2) checked against the real table.

compute_scan_pose():  solves, with the arm's own kinematics, for joints (base yaw, shoulder, elbow, wrist; roll 0)
  * TCP height  = table_z + tip_height_m + z_correction_m                          (the requirement)
  * the camera's optical centre ray hits the table at the look-at point          (keeps the markers in view)
    look-at = centroid of the known markers (scan.look_at = "markers") or the point the configured fallback pose
    looks at (`look_at_r_m`, default = where the old scan pose looked)
  * among the remaining 1-DOF family: closest to the previous scan pose (least change), joint-limit margins
  It refuses (returns None + reason) instead of returning a pose that misses the height.

calibrate step (Shift+J in the app, ScanCalibTask): at the computed pose the camera MEASURES the tip height above the
real table from the markers (VisionSystem.tip_height, independent of arm model and sag); the difference becomes
`scan.z_correction_m`, the pose is recomputed and re-measured (<= scan.max_iters) until within scan.tolerance_m.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np


def _centre_hit(kin, q: np.ndarray, K: np.ndarray, table_z: float) -> Optional[np.ndarray]:
    o, R = kin.effective_camera_pose(q, K)
    d = R @ np.array([0.0, 0.0, 1.0])
    if d[2] > -1e-3:
        return None
    t = (table_z - o[2]) / d[2]
    return (o + t * d)[:2]


def look_at_point(kin, cfg, K: np.ndarray, table_z: float, registry=None) -> Tuple[np.ndarray, str]:
    """Where the scan camera should look: marker centroid if known, else the configured / legacy point."""
    S = cfg.section("scan")
    if str(S.get("look_at", "markers")) == "markers" and registry:
        pts = np.array([m.base_xyz[:2] for m in registry.values()], dtype=np.float64)
        if len(pts) >= 2:
            return pts.mean(axis=0), f"centroid of {len(pts)} markers"
    r = float(S.get("look_at_r_m", 0.285))
    yaw = np.radians(float(S.get("yaw_deg", 0.0)))
    return np.array([r * np.sin(yaw), -r * np.cos(yaw)]), f"r={r*100:.1f}cm in front of the base"


def compute_scan_pose(kin, cfg, K: np.ndarray, table_z: float, q_prev: Optional[np.ndarray] = None,
                      look_xy: Optional[np.ndarray] = None) -> Tuple[Optional[np.ndarray], Dict]:
    S = cfg.section("scan")
    z_tip = float(table_z) + float(S.get("tip_height_m", 0.12)) + float(S.get("z_correction_m", 0.0))
    if look_xy is None:
        look_xy, _ = look_at_point(kin, cfg, K, table_z)
    look_xy = np.asarray(look_xy, dtype=np.float64)
    lo, hi = kin.limits.lo.copy(), kin.limits.hi.copy()
    margin = np.radians(3.0)
    lo4, hi4 = lo[:4] + margin, hi[:4] - margin
    q_ref = (kin.scan_q if q_prev is None else np.asarray(q_prev, dtype=np.float64)).copy()
    q_ref[4] = 0.0

    def resid(x):
        q = np.array([x[0], x[1], x[2], x[3], 0.0])
        tcp = kin.get_tcp_pose(q)
        hit = _centre_hit(kin, q, K, table_z)
        if hit is None:
            return None
        return np.array([(tcp[2] - z_tip) / 0.005, (hit[0] - look_xy[0]) / 0.02, (hit[1] - look_xy[1]) / 0.02])

    best = None
    # a few starts: the previous pose plus a small grid over the redundant direction (shoulder)
    starts = [q_ref[:4].copy()]
    for sh in np.radians([-10.0, 5.0, 20.0, 35.0, 50.0]):
        for el in np.radians([30.0, 50.0, 70.0]):
            starts.append(np.array([q_ref[0], sh, el, np.radians(80.0)]))
    w_prior = 0.15                      # weak pull toward the previous pose (resolves the redundancy)
    for x in starts:
        x = np.clip(x, lo4, hi4)
        lam = 1e-2
        for _ in range(60):
            r = resid(x)
            if r is None:
                break
            J = np.zeros((3, 4))
            for j in range(4):
                dx = np.zeros(4)
                dx[j] = 1e-4
                r2 = resid(x + dx)
                if r2 is None:
                    break
                J[:, j] = (r2 - r) / 1e-4
            A = np.vstack([J, w_prior * np.eye(4)])
            b = np.concatenate([-r, -w_prior * (x - q_ref[:4])])
            step = np.linalg.solve(A.T @ A + lam * np.eye(4), A.T @ b)
            x_new = np.clip(x + np.clip(step, -0.15, 0.15), lo4, hi4)
            if float(np.max(np.abs(x_new - x))) < 1e-6:
                break
            x = x_new
        r = resid(x)
        if r is None:
            continue
        q = np.array([x[0], x[1], x[2], x[3], 0.0])
        tcp = kin.get_tcp_pose(q)
        h_err = abs(tcp[2] - z_tip)
        hit = _centre_hit(kin, q, K, table_z)
        look_err = float(np.linalg.norm(hit - look_xy)) if hit is not None else 9.0
        torque = abs(float(kin.model.gravity_torques(q, 0.0)[1]))
        change = float(np.max(np.abs(q[:4] - q_ref[:4])))
        cost = h_err / 0.002 + look_err / 0.02 + 0.3 * change + 0.2 * torque / max(kin.stall_nm, 1e-6)
        if best is None or cost < best[0]:
            best = (cost, q, h_err, look_err, tcp, hit, torque)
    if best is None:
        return None, {"reason": "no pose found (camera never sees the table)"}
    _, q, h_err, look_err, tcp, hit, torque = best
    info = {"z_tip": z_tip, "tcp": tcp, "look_xy": look_xy, "hit": hit, "h_err_m": h_err, "look_err_m": look_err,
            "elev_deg": float(np.degrees(kin.approach_elevation(q))), "shoulder_nm": torque,
            "tip_above_table_model_m": float(tcp[2] - table_z)}
    if h_err > 0.003:
        info["reason"] = (f"tip height {float(S.get('tip_height_m', 0.12))*100:.0f}cm not reachable while looking at "
                          f"the workspace (best {(tcp[2]-table_z)*100:.1f}cm)")
        return None, info
    if look_err > 0.04:
        info["reason"] = f"camera cannot look at the workspace from that height (centre ray {look_err*100:.0f}cm off)"
        return None, info
    return q, info
