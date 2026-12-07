"""
Pixel -> robot-base 3D via ray / plane intersection (v11 module + v10.3 marker-plane localisation, merged in v12).

The camera pose comes from forward kinematics at the frame's capture time (q at t_frame - vision_lag_s),
using the SAME effective camera model the ArUco base coordinates use, so objects and markers agree.
Lens distortion is removed with the calibrated K, D before building the ray.

WHICH table plane (v10.3, kept in v12): marker base positions are computed as
    base = tcp(q) + R(q) @ (p_cam - p_gripper_cam)
from the solvePnP position p_cam, and then their z is forced to the table height (lock_table_z). If the camera
model is off (tilt / offset calibration, shoulder sag), the markers' TRUE model height is not the table height,
and intersecting an object's pixel ray with z = table height puts the object several cm away from where the same
pixel would put a marker. So object rays are intersected with the plane the markers actually define:
  1. "markers-frame": >= 3 markers in the SAME camera frame -> plane through their solvePnP centres in camera
     coordinates (independent of the arm model and of vision lag); 1-2 markers -> their PnP normal
  2. "markers-reg":   plane through the registered markers' RAW (un-locked) model-frame positions
  3. "z_floor":       the plain table height (slider)
and the hit point is transformed with the exact marker formula. Objects and markers then share one frame.

Width (v11): measured on the object's TOP plane and flagged `width_trusted` only when the camera looks at the
object steeply enough (`pick.trust_width_min_elev_deg`); from the flat scan view the outline includes the
object's sides, so the width there is a hint, never a reason to refuse a pick.
"""
from __future__ import annotations

import collections
from typing import List, Optional, Tuple

import cv2
import numpy as np

from ..types import Detection


def object_height_for_label(label: str, fallback_m: float, profiles: dict) -> float:
    """Resolve a measured metric height by detector label; unknown labels use the live UI slider value."""
    label_n = str(label).strip().lower()
    valid = []
    if isinstance(profiles, dict):
        for key, value in profiles.items():
            token = str(key).strip().lower()
            try:
                height = float(value)
            except (TypeError, ValueError):
                continue
            if token and 0.002 <= height <= 0.30 and np.isfinite(height) and token in label_n:
                valid.append((len(token), height))
    if valid:
        return float(max(valid, key=lambda item: item[0])[1])
    return float(np.clip(float(fallback_m), 0.002, 0.30))


class TablePlanes:
    def __init__(self, maxlen: int = 40):
        self.frame_planes: "collections.OrderedDict[float, Tuple[np.ndarray, float, int]]" = collections.OrderedDict()
        self.maxlen = maxlen
        self.reg_plane: Optional[Tuple[float, float, float, int]] = None     # z = a x + b y + c, n markers

    def add_frame(self, ts: float, tvecs: List[np.ndarray], normals: List[np.ndarray]) -> None:
        if not tvecs:
            return
        P = np.array(tvecs, dtype=np.float64)
        if len(P) >= 3:
            c = P.mean(axis=0)
            _, sv, vt = np.linalg.svd(P - c)
            n = vt[2]
            if sv[1] < 0.02 * max(sv[0], 1e-9):          # (nearly) collinear centres -> normals instead
                n = np.mean(normals, axis=0)
        else:
            c = P.mean(axis=0)
            n = np.mean(np.array(normals, dtype=np.float64), axis=0)
        n = n / max(np.linalg.norm(n), 1e-9)
        if float(n @ c) > 0:                            # normal must point towards the camera (origin)
            n = -n
        self.frame_planes[ts] = (n, float(n @ c), len(P))
        while len(self.frame_planes) > self.maxlen:
            self.frame_planes.popitem(last=False)

    def frame_plane(self, ts: float, max_dt: float) -> Optional[Tuple[np.ndarray, float, int]]:
        best, best_dt = None, max_dt
        for t, pl in self.frame_planes.items():
            dt = abs(t - ts)
            if dt <= best_dt:
                best, best_dt = pl, dt
        return best

    def latest(self, max_age: float, now: float) -> Optional[Tuple[np.ndarray, float, int]]:
        if not self.frame_planes:
            return None
        t, pl = next(reversed(self.frame_planes.items()))
        return pl if now - t <= max_age else None

    def fit_registry(self, raw_pts: List[np.ndarray]) -> None:
        if not raw_pts:
            self.reg_plane = None
            return
        P = np.array(raw_pts, dtype=np.float64)
        if len(P) >= 3:
            A = np.column_stack([P[:, 0], P[:, 1], np.ones(len(P))])
            sol, *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
            if np.linalg.matrix_rank(A) == 3:
                self.reg_plane = (float(sol[0]), float(sol[1]), float(sol[2]), len(P))
                return
        self.reg_plane = (0.0, 0.0, float(np.mean(P[:, 2])), len(P))


class ObjectLocalizer:
    def __init__(self, kin, K: np.ndarray, D: np.ndarray, cfg):
        self.kin = kin
        self.K = np.asarray(K, dtype=np.float64)
        self.D = None if D is None or not np.any(np.asarray(D)) else np.asarray(D, dtype=np.float64)
        self.cfg = cfg
        self.planes = TablePlanes()

    # ------------------------------------------------------------------ rays
    def normalized(self, u: float, v: float) -> Tuple[float, float]:
        if self.D is not None:
            n = cv2.undistortPoints(np.array([[[float(u), float(v)]]], dtype=np.float64), self.K, self.D).reshape(2)
            return float(n[0]), float(n[1])
        fx, fy = float(self.K[0, 0]), float(self.K[1, 1])
        cx, cy = float(self.K[0, 2]), float(self.K[1, 2])
        return (float(u) - cx) / fx, (float(v) - cy) / fy

    def pixel_ray(self, u: float, v: float, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        nx, ny = self.normalized(u, v)
        cam_pos, R = self.kin.effective_camera_pose(q, self.K)
        d = R @ np.array([nx, ny, 1.0])
        return cam_pos, d / np.linalg.norm(d)

    def pixel_to_plane(self, u: float, v: float, q: np.ndarray, z_plane: float) -> Optional[np.ndarray]:
        """Model-frame ray intersected with the horizontal plane z = z_plane."""
        o, d = self.pixel_ray(u, v, q)
        if abs(d[2]) < 1e-6:
            return None
        t = (z_plane - o[2]) / d[2]
        if t <= 0.02 or t > 1.5:
            return None
        return o + t * d

    def pixel_to_table(self, u: float, v: float, q: np.ndarray, h_above: float, table_z: float,
                       t_frame: Optional[float] = None) -> Tuple[Optional[np.ndarray], str]:
        """
        Point at height h_above over the table seen at pixel (u, v), in the same base frame as the markers.
        The returned z is table_z + h_above (the same height convention the locked markers use).
        """
        P = self.cfg.section("positioning")
        mode = str(P.get("plane_mode", "auto"))
        nx, ny = self.normalized(u, v)
        r_cam = np.array([nx, ny, 1.0], dtype=np.float64)
        if mode == "auto" and t_frame is not None:
            settled = self.kin.is_settled()
            max_dt = float(P.get("frame_plane_max_dt_s", 0.12)) * (4.0 if settled else 1.0)
            pl = self.planes.frame_plane(t_frame, max_dt)
            if pl is not None:
                n, d, cnt = pl
                den = float(n @ r_cam)
                if abs(den) > 1e-6:
                    s_ = (d + h_above) / den
                    if 0.02 < s_ < 1.5:
                        tcp, _, R = self.kin.fk_at(q)
                        p = tcp + R @ (s_ * r_cam - self.kin.get_gripper_in_cam_frame(self.K))
                        p[2] = table_z + h_above
                        return p, f"markers-frame({cnt})"
        if mode in ("auto", "registry") and self.planes.reg_plane is not None:
            a, b, c, cnt = self.planes.reg_plane
            o, R = self.kin.effective_camera_pose(q, self.K)
            dvec = R @ r_cam
            den = float(dvec[2] - a * dvec[0] - b * dvec[1])
            if abs(den) > 1e-6:
                s_ = (a * o[0] + b * o[1] + c + h_above - o[2]) / den
                if 0.02 < s_ < 1.5:
                    p = o + s_ * dvec
                    p[2] = table_z + h_above
                    return p, f"markers-reg({cnt})"
        p = self.pixel_to_plane(u, v, q, table_z + h_above)
        return p, "z_floor"

    def q_for_frame(self, t_frame: float) -> np.ndarray:
        return self.kin.q_at_time(t_frame - float(self.cfg.get("vision_lag_s", 0.18)))

    def view_elevation_deg(self, u: float, v: float, q: np.ndarray) -> float:
        """How steeply the camera looks at pixel (u, v): 90 = straight down."""
        _, d = self.pixel_ray(u, v, q)
        return float(np.degrees(np.arcsin(np.clip(-d[2], -1.0, 1.0))))

    # ------------------------------------------------------------------ detections
    def localize(self, det: Detection, table_z: float, obj_h: float, q: Optional[np.ndarray] = None) -> bool:
        # Keep the exact height used for the ray/plane intersection with the detection so the later grasp planner
        # uses the same geometry (including per-label height profiles).
        det.height_m = float(obj_h)
        q = self.q_for_frame(det.t_frame) if q is None else q
        p, src = self.pixel_to_table(det.grasp_px[0], det.grasp_px[1], q, 0.5 * obj_h, table_z, det.t_frame)
        det.plane_src = src
        if p is None:
            det.base_xyz = None
            return False
        det.base_xyz = p
        det.width_m, det.long_axis_xy, det.long_m = None, None, None
        det.view_elev_deg = self.view_elevation_deg(det.grasp_px[0], det.grasp_px[1], q)
        P = self.cfg.section("pick")
        trust_deg = float(P.get("trust_width_min_elev_deg", P.get("width_check_min_view_deg", 55.0)))
        det.width_trusted = det.view_elev_deg >= trust_deg and det.seg_source in ("mask", "hull", "grabcut")
        if det.axis_angle_img is not None or det.short_px is not None:
            th = det.axis_angle_img if det.axis_angle_img is not None else 0.0
            u_long = np.array([np.cos(th), np.sin(th)])
            u_short = np.array([-u_long[1], u_long[0]])
            g = np.array(det.grasp_px)
            if det.short_px is not None:
                a, _ = self.pixel_to_table(*(g + 0.5 * det.short_px * u_short), q, obj_h, table_z, det.t_frame)
                b, _ = self.pixel_to_table(*(g - 0.5 * det.short_px * u_short), q, obj_h, table_z, det.t_frame)
                if a is not None and b is not None:
                    det.width_m = float(np.clip(np.linalg.norm((a - b)[:2]), 0.004, 0.30))
            if det.axis_angle_img is not None and det.long_px:
                a, _ = self.pixel_to_table(*(g + 0.5 * det.long_px * u_long), q, obj_h, table_z, det.t_frame)
                b, _ = self.pixel_to_table(*(g - 0.5 * det.long_px * u_long), q, obj_h, table_z, det.t_frame)
                if a is not None and b is not None:
                    v = (a - b)[:2]
                    n = float(np.linalg.norm(v))
                    det.long_axis_xy = v / n if n > 1e-6 else None
                    det.long_m = float(np.clip(n, 0.004, 0.40))
        return True

    # v10.2 system.py name
    def localize_detection(self, det: Detection, table_z: float, obj_h: float, workspace=None) -> None:
        self.localize(det, table_z, obj_h)
        if workspace is not None and det.base_xyz is not None:
            det.in_workspace = workspace.contains_xy(det.base_xyz[:2], margin_m=-0.015)


TableLocalizer = ObjectLocalizer   # v10.2 name
