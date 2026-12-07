"""
ArUco tracking + gripper-jaw detection - the v9 logic, moved into its own class.

Unchanged: IPPE_SQUARE PnP, lag-compensated FK (q at t_frame - vision_lag_s), base coordinate
  base_xyz = tcp(q_delayed) + R_cam(q_delayed) @ (tvec - p_gripper_cam)
table-Z lock, border/jaw "cleanly visible" gating, filter alpha 0.35 settled / 0.18 moving,
coordinate freeze when a marker is cut off, auto crosshair X tracking from the jaws.

Changed: every marker ID is registered (not only 0-3) so any 4+ markers can define a workspace.
GO buttons / AUTO patrol still use `target_ids`.

v12 (from the v10.3/10.4 line): every observation also keeps the marker's UN-locked model position (`raw_xyz`)
and its PnP pose (`rvec`); per frame the tracker collects the data VisionSystem needs for the table plane, the
calibration check and the camera-measured scan height (`frame_planes`, `calib_samples`).
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

import cv2
import numpy as np

from ..config import ArmConfig
from ..types import MarkerObservation


class ArucoTracker:
    def __init__(self, cfg: ArmConfig, K: np.ndarray, D: np.ndarray, width: int, height: int,
                 marker_size_m: float, dict_name: str, target_ids: Iterable[int]):
        self.cfg = cfg
        self.K, self.D = K, D
        self.width, self.height = width, height
        self.target_ids = list(target_ids)
        aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        # Relax border bits & min perimeter so slightly angled/close markers still decode reliably
        params.minMarkerPerimeterRate = 0.02
        params.polygonalApproxAccuracyRate = 0.05
        self.detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        half_s = marker_size_m / 2.0
        self.obj_pts = np.array([[-half_s, half_s, 0], [half_s, half_s, 0],
                                 [half_s, -half_s, 0], [-half_s, -half_s, 0]], dtype=np.float32)
        # Persistent registry of detected markers (prevents single-frame flicker click misses)
        self.registry: Dict[int, MarkerObservation] = {}
        self.visible_this_frame: Dict[int, MarkerObservation] = {}
        self.last_jaw_TopY = int(height * 0.85)
        # v12: per-frame side outputs (filled by process())
        self.frame_plane_pts: list = []        # PnP marker centres (camera frame) of THIS frame
        self.frame_plane_normals: list = []
        self.calib_z_res: list = []            # model height - table height of cleanly seen markers (arm settled)
        self.calib_reproj: list = []           # px error of the LOCKED positions re-projected into the image

    # ------------------------------------------------------------------ gripper jaws (v9)
    def detect_gripper_jaws(self, gray: np.ndarray) -> Optional[Tuple[int, int, Tuple[int, int, int, int]]]:
        h, w = gray.shape[:2]
        y0, y1 = int(h * 0.80), h
        x0, x1 = int(w * 0.25), int(w * 0.75)
        roi = gray[y0:y1, x0:x1]
        _, mask = cv2.threshold(roi, 75, 255, cv2.THRESH_BINARY_INV)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid = []
        for cnt in contours:
            if cv2.contourArea(cnt) > 350:
                bx, by, bw, bh = cv2.boundingRect(cnt)
                if by + bh >= (y1 - y0 - 8):
                    valid.append((bx + x0, by + y0, bw, bh))
        if not valid:
            return None
        min_x = min(b[0] for b in valid)
        max_x = max(b[0] + b[2] for b in valid)
        min_y = min(b[1] for b in valid)
        self.last_jaw_TopY = min_y
        return int(0.5 * (min_x + max_x)), min_y, (min_x, min_y, max_x - min_x, h - min_y)

    def is_cleanly_visible(self, corners_2d: np.ndarray, z_cam: float) -> bool:
        margin = 35.0
        jaw_limit_y = min(float(self.last_jaw_TopY) - 18.0, float(self.height) - margin)
        xs, ys = corners_2d[:, 0], corners_2d[:, 1]
        if np.any(xs < margin) or np.any(xs > (self.width - margin)):
            return False
        if np.any(ys < margin) or np.any(ys > jaw_limit_y):
            return False
        if z_cam < 0.145:  # Closer than 14.5 cm (2.5 cm from gripper tip): lock target, don't re-solve PnP
            return False
        return True

    # ------------------------------------------------------------------ per-frame processing (v9)
    def process(self, frame_gray: np.ndarray, display: np.ndarray, kin, t_frame: float,
                z_floor_m: float, lock_table_z: bool, crosshair: Tuple[int, int]) -> None:
        self.visible_this_frame.clear()
        self.frame_plane_pts, self.frame_plane_normals = [], []
        self.calib_z_res, self.calib_reproj = [], []
        corners, ids, _ = self.detector.detectMarkers(frame_gray)
        if ids is None:
            return
        u_plus, v_plus = crosshair
        q_delayed = kin.q_at_time(t_frame - float(self.cfg.get("vision_lag_s", 0.18)))
        tcp_del, _, R_cam_del = kin.fk_at(q_delayed)
        p_grip_cam = kin.get_gripper_in_cam_frame(self.K)

        cv2.aruco.drawDetectedMarkers(display, corners, ids)
        allowed = self.cfg.section("workspace").get("marker_ids")
        for i, m_id in enumerate(ids.flatten()):
            m_id = int(m_id)
            if allowed is not None and m_id not in allowed and m_id not in self.target_ids:
                continue
            m_corners = corners[i][0]
            center_2d = np.mean(m_corners, axis=0)
            ok, rvec, tvec = cv2.solvePnP(self.obj_pts, m_corners, self.K, self.D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            tvec_m = tvec.flatten().astype(np.float64)
            cv2.drawFrameAxes(display, self.K, self.D, rvec, tvec, 0.03)

            clean = self.is_cleanly_visible(m_corners, float(tvec_m[2]))
            delta_cam = tvec_m - p_grip_cam
            pt_raw = tcp_del + R_cam_del @ delta_cam
            pt_model = pt_raw.copy()                    # v10.3: un-locked model position
            n_cam = cv2.Rodrigues(rvec)[0][:, 2]
            if clean and tvec_m[2] > 0.08 and np.all(np.isfinite(tvec_m)):
                self.frame_plane_pts.append(tvec_m.copy())
                self.frame_plane_normals.append(n_cam.copy())
            if clean and kin.is_settled():
                self.calib_z_res.append(float(pt_model[2]) - float(z_floor_m))
                lk = np.array([pt_model[0], pt_model[1], z_floor_m])
                pr = kin.project_base_points([lk], self.K, self.D, q=q_delayed, allow_partial=True)
                if pr is not None and not np.isnan(pr).any():
                    self.calib_reproj.append(float(np.linalg.norm(pr[0] - center_2d)))
            if lock_table_z:
                pt_raw[2] = z_floor_m
            else:
                pt_raw[2] = max(z_floor_m, float(pt_raw[2]))

            prev = self.registry.get(m_id)
            prev_raw = None if prev is None else prev.raw_xyz
            if prev is not None and not clean:
                pt_filtered = prev.base_xyz.copy()          # border cut-off: keep the trusted coordinate
                raw_filtered = pt_model if prev_raw is None else prev_raw.copy()
            elif prev is not None and (t_frame - prev.timestamp) < 1.5:
                alpha = 0.35 if kin.is_settled() else 0.18
                pt_filtered = (1.0 - alpha) * prev.base_xyz + alpha * pt_raw
                raw_filtered = pt_model if prev_raw is None else (1.0 - alpha) * prev_raw + alpha * pt_model
            else:
                pt_filtered = pt_raw
                raw_filtered = pt_model

            obs = MarkerObservation(m_id, m_corners, center_2d, tvec_m, n_cam, pt_filtered, delta_cam, clean, t_frame,
                                    raw_xyz=raw_filtered, rvec=rvec.flatten().copy())
            self.visible_this_frame[m_id] = obs
            self.registry[m_id] = obs

            if m_id in self.target_ids:
                cv2.arrowedLine(display, (int(u_plus), int(v_plus)), (int(center_2d[0]), int(center_2d[1])),
                                (0, 255, 255), 2, tipLength=0.15)
            status_tag = "LOCKED" if not clean else "TRACK"
            col = (0, 255, 128) if clean else (0, 165, 255)
            cv2.putText(display, f"ID:{m_id}[{status_tag}] Z:{tvec_m[2]*100:.1f}cm "
                                 f"Base:({pt_filtered[0]*100:.1f},{pt_filtered[1]*100:.1f})cm",
                        (int(m_corners[0][0]) - 15, int(m_corners[0][1]) - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 2)

    def find_clicked_marker(self, x: int, y: int, now: float, ids: Optional[Iterable[int]] = None) -> Optional[int]:
        """Matches a mouse click against the current frame and the recent 3.0 s registry."""
        click = np.array([float(x), float(y)])
        best_id, best_d = None, 75.0
        for m_id, obs in self.registry.items():
            if ids is not None and m_id not in ids:
                continue
            if (now - obs.timestamp) <= 3.0:
                d = float(np.linalg.norm(click - obs.center_2d))
                if d < best_d:
                    best_d, best_id = d, m_id
        return best_id
