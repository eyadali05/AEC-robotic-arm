"""
VisionSystem (v11) - camera, ArUco, workspace, open-vocabulary detection, localisation and the overlay.

Pipeline per NEW camera frame (frames are not re-processed when the loop runs faster than the camera):
  1. gripper-jaw detection (auto crosshair X, jaw filter for the detector)              [v9]
  2. ArUco markers -> base XYZ with lag-compensated FK, registry of every marker        [v9/v10]
  3. marker workspace: convex hull of >= 4 markers, filled green, kept in base frame     [v10]
  4. frame handed to the detector thread (YOLOE-26n by default)                          [v11]
  5. each new detection batch is localised ONCE (undistorted ray / plane), classified for pick-ability and
     drawn: mask outline, GRIP marker (ring + finger bars), status tag                  [v11]

Pick-ability (`pick.zone_mode`, default "auto"):
  an object is PICKABLE when it is inside the >=4-marker area OR within `marker_zone_radius_m` of at least one
  known marker (the marker fixes the table plane and proves the camera calibration there), it is inside the
  arm's reach band, and it is not (reliably) wider than the gripper.

The public API used by the app / tasks / tests is unchanged: process_frame, detections, registry,
visible_this_frame, workspace_roi, localizer, detector, table_z, fresh_detections, find_clicked_detection,
find_clicked_marker, click_to_table, release; plus load_calibration, detection_px_now, pick_zone.

v12 (merged from the v10.3/10.4 line):
  * objects are located on the plane the MARKERS define (localizer.TablePlanes), so objects and markers share
    one frame even when the camera model is off
  * base-frame target tracking (`targets`, vision/target_tracker.py): identity, median position, spread, STABLE,
    the selected target and its reacquisition after the camera moved
  * calibration check (`calib`): marker model height vs table height and re-projection error, shown on the HUD
  * camera-measured gripper-tip height above the table (`tip_height`) -> scan-pose calibration Shift+J
  * the image region covered by the gripper / its servo is projected from the arm model every frame and passed to
    the detector, which ignores detections there (YOLOE called the gripper body a "cup" in the 2026-10-22 run)

v12.14 linear rail (P1): the rail moves the whole arm and therefore the camera. Every stored position (markers,
workspace, tracks, detections) stays in the ARM BASE frame, which is only meaningful while the rail stands still:
  * while the rail moves - and for `rail.settle_s` + `vision_lag_s` after the ESP32 reports it stopped - frames
    are NOT used (no marker update, no detector input, no tracking): `rail_motion_started/finished`
  * when a move has ended, everything world-fixed is re-expressed in the new base frame:
    p_base_new = p_base_old - axis * (d_end - d_start), with d taken from the ESP32-REPORTED positions
  * image-space tracks are reset (the image jumped), so no stale frame can confirm a target after a move
v12.15 sweep mode (continuous search): while the rail sweeps, frames ARE given to the detector, but nothing is stored
in the base frame (no markers, no tracks). Each detection is turned into a WORLD position with the rail position
interpolated at the frame time (`sweep_obs`). The search only uses these to decide where to STOP; the target is then
confirmed from stationary frames exactly as before.
"""
from __future__ import annotations

import os
import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..config import ArmConfig, Settings
from ..kinematics.engine import KinematicsEngine
from ..types import Detection, MarkerObservation
from .aruco_tracker import ArucoTracker
from .camera import ThreadedCamera
from .detector import OpenVocabDetector
from .localizer import ObjectLocalizer, object_height_for_label
from .target_tracker import TargetManager
from .workspace import WorkspaceROI

FONT = cv2.FONT_HERSHEY_SIMPLEX

STATUS_COLORS = {
    "PICKABLE": (0, 255, 100),
    "CHECK WIDTH": (0, 230, 255),
    "CHECK REACH": (0, 140, 255),
    "OUT OF REACH": (0, 140, 255),
    "TOO WIDE": (255, 0, 255),
}
GREY = (160, 160, 160)


def load_calibration(npz_path: str, width: int, height: int) -> Tuple[np.ndarray, np.ndarray]:
    """K, D from the calibration file. If the file was made at another resolution, K is rescaled."""
    if not os.path.exists(npz_path):
        print(f"[VISION WARNING] {npz_path} not found - using a generic pinhole model")
        K = np.array([[1000.0, 0.0, width / 2.0], [0.0, 1000.0, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return K, np.zeros((5, 1), dtype=np.float64)
    data = np.load(npz_path)
    files = data.files
    k_keys = ["mtx", "camera_matrix", "K", "camMatrix", "intrinsic_matrix"]
    d_keys = ["dist", "dist_coeffs", "D", "distCoeffs", "distortion_coefficients"]
    K = next((data[k] for k in k_keys if k in files), data[files[0]]).astype(np.float64).copy()
    D = next((data[d] for d in d_keys if d in files), data[files[1]]).astype(np.float64).copy()
    if "width" in files and "height" in files:
        cw, ch = float(np.asarray(data["width"]).ravel()[0]), float(np.asarray(data["height"]).ravel()[0])
        if cw > 0 and ch > 0 and (abs(cw - width) > 1 or abs(ch - height) > 1):
            sx, sy = width / cw, height / ch
            K[0, :] *= sx
            K[1, :] *= sy
            print(f"[VISION] calibration made at {cw:.0f}x{ch:.0f} -> K rescaled to {width}x{height}")
    return K, D


class VisionSystem:
    def __init__(self, settings: Settings, cfg: ArmConfig, kin: KinematicsEngine, camera=None):
        self.settings = settings
        self.cfg = cfg
        self.kin = kin
        self.width = settings.frame_width
        self.height = settings.frame_height
        self.K, self.D = load_calibration(settings.path(settings.calib_file), self.width, self.height)
        self.camera = camera if camera is not None else ThreadedCamera(settings.camera_dev, self.width,
                                                                        self.height, target_fps=30)
        self.aruco = ArucoTracker(cfg, self.K, self.D, self.width, self.height, settings.marker_size_m,
                                  "DICT_4X4_50", settings.target_ids)
        W = cfg.section("workspace")
        self.workspace_roi = WorkspaceROI(int(W.get("min_markers", 4)), float(W.get("stale_s", 120.0)),
                                          float(W.get("min_area_cm2", 40.0)), W.get("marker_ids"))
        self.localizer = ObjectLocalizer(kin, self.K, self.D, cfg)
        self.detector = OpenVocabDetector(cfg.section("yolo"), enabled=settings.enable_yolo,
                                          cache_dir=settings.path(os.path.join("weights", "text_cache")),
                                          weights_dir=settings.path("weights"))
        self.detections: List[Detection] = []
        self.targets = TargetManager(cfg)                  # v10.3 base-frame tracking + selected target
        self.calib = {"z_resid_cm": None, "reproj_px": None, "n": 0, "t": 0.0, "warned": False}
        self.tip_height = {"m": None, "t": 0.0, "n": 0, "samples": []}   # v12: camera-measured tip height
        self.last_frame_wall: float = 0.0                  # time of the newest processed camera frame
        self.self_polys: List[np.ndarray] = []             # v12: image region covered by the gripper (model)
        self.table_z: float = 0.015
        self.reach_profile: Optional[Dict[str, float]] = None
        self.reach_fn: Optional[Callable[[np.ndarray], Tuple[bool, float]]] = None
        self._last_id = -1
        self._display: Optional[np.ndarray] = None
        self._batch_seq = -1
        self._ring_cache: Dict[Tuple, List[np.ndarray]] = {}
        self.frames_processed = 0
        # v12.14 rail gating (see module docstring)
        self.rail_moving = False
        self.rail_gate_until = 0.0
        self.frames_gated = 0
        self.rail_sweep = False                      # v12.15
        self.sweep_obs: List[Tuple[float, np.ndarray, Detection]] = []
        self._sweep_pos_fn = None
        self._sweep_t0 = 0.0

    # ------------------------------------------------------------------ v10 attribute compatibility
    @property
    def registry(self) -> Dict[int, MarkerObservation]:
        return self.aruco.registry

    @property
    def visible_this_frame(self) -> Dict[int, MarkerObservation]:
        return self.aruco.visible_this_frame

    @property
    def last_jaw_TopY(self) -> int:
        return self.aruco.last_jaw_TopY

    # ------------------------------------------------------------------ pick-ability
    def pick_zone(self, xy: np.ndarray, now: Optional[float] = None) -> Tuple[bool, str]:
        P = self.cfg.section("pick")
        mode = str(P.get("zone_mode", "auto")).lower()
        if not P.get("require_workspace", True) or mode == "any":
            return True, "ANY"
        ws = self.workspace_roi
        if ws.active and ws.contains_xy(xy, margin_m=-0.015):
            return True, "IN AREA"
        if mode == "area":
            return False, "OUTSIDE AREA" if ws.active else "NO AREA (need 4 markers)"
        now = time.time() if now is None else now
        stale = float(P.get("marker_stale_s", 120.0))
        best = None
        for mid, obs in self.registry.items():
            if now - obs.timestamp > stale:
                continue
            d = float(np.linalg.norm(obs.base_xyz[:2] - np.asarray(xy[:2])))
            if best is None or d < best[0]:
                best = (d, mid)
        if best is None:
            return False, "NO MARKER"
        radius = float(P.get("marker_zone_radius_m", 0.30))
        if best[0] <= radius:
            return True, f"NEAR ID{best[1]}"
        return False, f"FAR FROM MARKERS ({best[0]*100:.0f}cm)"

    def classify(self, d: Detection):
        if d.base_xyz is None:
            d.pick_status, d.pickable, d.zone_reason, d.in_workspace = "NO 3D", False, "", False
            return
        xy = d.xy_smooth if getattr(d, "xy_smooth", None) is not None else d.base_xyz[:2]
        zone_ok, why = self.pick_zone(xy)
        d.zone_reason = why
        d.in_workspace = zone_ok
        reach_ok = True
        if self.reach_fn is not None:
            reach_ok, _ = self.reach_fn(xy)
        w_open = float(self.cfg.get("gripper_open_width_m", 0.055))
        tol = float(self.cfg.section("pick").get("width_tolerance_m", 0.012))
        wide = d.width_m is not None and d.width_m > w_open + tol
        if not zone_ok:
            d.pick_status = why
        elif wide and d.width_trusted:
            d.pick_status = "TOO WIDE"
        elif not reach_ok:
            d.pick_status = "CHECK REACH"  # real grasp planner decides
        elif wide:
            d.pick_status = "CHECK WIDTH"       # flat view: re-measured from above before grasping
        else:
            d.pick_status = "PICKABLE"
        d.pickable = d.pick_status in ("PICKABLE", "CHECK WIDTH", "CHECK REACH")

    # ------------------------------------------------------------------ per-frame
    def process_frame(self, kin: KinematicsEngine, z_floor_m: float, lock_table_z: bool,
                      object_height_m: float = 0.030) -> Tuple[bool, np.ndarray, List[Detection]]:
        is_new, frame, t_frame, fid = self.camera.read_latest(self._last_id, timeout=0.012)
        if frame is None:
            display = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            cv2.putText(display, f"CAMERA ({self.settings.camera_dev}) WAITING FOR FRAME...",
                        (30, 300), FONT, 0.9, (0, 0, 255), 2)
            return False, display, []
        if frame.shape[:2] != (self.height, self.width):
            self.detections = []
            self.visible_this_frame.clear()
            self.targets.tracks.clear()
            display = frame.copy()
            cv2.putText(display, "CAMERA RESOLUTION MISMATCH - check configured calibration size", (10, 30), FONT, 0.55, (0, 0, 255), 2)
            self._display = display
            return False, display, []
        if not is_new and self._display is not None:
            return True, self._display, self.detections          # nothing new: reuse the rendered overlay
        self._last_id = fid
        self.last_frame_wall = t_frame
        self.frames_processed += 1
        display = frame.copy()
        if self.rail_gated(t_frame):
            if self.rail_sweep and self.rail_moving and t_frame > self._sweep_t0:
                return self._sweep_frame(frame, display, t_frame, kin, object_height_m)   # v12.15
            return self._gated_frame(display)                    # v12.14: rail moving / settling
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 1. Gripper jaws (v9) -> crosshair X + detector jaw filter
        u_plus, v_plus = self.cfg.get("gripper_crosshair_px", [732, 360])
        jaw = self.aruco.detect_gripper_jaws(gray)
        if jaw is not None:
            u_jaw, v_jaw, (bx, by, bw, bh) = jaw
            self.detector.last_jaw_top_y = v_jaw
            if self.cfg.get("auto_detect_gripper_x", True):
                u_plus = int(0.88 * u_plus + 0.12 * u_jaw)
                self.cfg["gripper_crosshair_px"][0] = u_plus
            cv2.rectangle(display, (bx, by), (bx + bw, by + bh), (255, 200, 0), 2)
            cv2.line(display, (u_plus, v_jaw), (u_plus, v_plus), (0, 180, 0), 1, cv2.LINE_AA)
            cv2.putText(display, "GRIPPER JAWS (12cm)", (bx - 10, by - 8), FONT, 0.46, (255, 200, 0), 2)
        else:
            self.detector.last_jaw_top_y = 10 ** 6

        # 2. ArUco markers -> registry (all ids), base XYZ with lag-compensated FK
        self.aruco.process(gray, display, kin, t_frame, z_floor_m, lock_table_z, (int(u_plus), int(v_plus)))
        # v12: table plane of this frame, plane through the registered markers, calibration check, tip height
        self.localizer.planes.add_frame(t_frame, self.aruco.frame_plane_pts, self.aruco.frame_plane_normals)
        self.localizer.planes.fit_registry([m.raw_xyz for m in self.registry.values()
                                            if m.raw_xyz is not None and m.is_cleanly_visible and (t_frame - m.timestamp) < 5.0])
        self._update_calib_check(self.aruco.calib_z_res, self.aruco.calib_reproj, t_frame)
        self._update_tip_height(kin, t_frame)
        if lock_table_z or not self.registry:
            self.table_z = float(z_floor_m)
        else:
            self.table_z = float(np.median([m.base_xyz[2] for m in self.registry.values()]))

        # 3. Workspace polygon (base frame, re-projected with the current pose)
        ws = self.workspace_roi
        if ws.update(self.registry, t_frame, self.visible_this_frame):
            ws.draw(display, kin, self.K, self.D)
        self._draw_reach_rings(display, kin)

        # 4. Detection (background thread) + localisation of each NEW batch
        if self.detector.enabled:
            self.self_polys = kin.self_occlusion_polys(kin.current_q, self.K, self.D) \
                if hasattr(kin, "self_occlusion_polys") else []
            self.detector.self_polys = self.self_polys
            roi = self._detector_roi(kin) if self.cfg.section("yolo").get("roi_crop", False) else None
            self.detector.submit(frame, t_frame, roi)
            batch = self.detector.latest()
            if batch.seq != self._batch_seq and float(getattr(batch, "t_frame", 0.0) or 0.0) < self.rail_gate_until:
                self._batch_seq = batch.seq                      # v12.14: frame from before/while the rail moved
                self.detections = []
            elif batch.seq != self._batch_seq:
                self._batch_seq = batch.seq
                dets = list(batch.detections)
                height_profiles = self.cfg.section("yolo").get("object_height_profiles_m", {})
                for d in dets:
                    # A known label gets its saved height profile; unknown objects use the live Object Height slider.
                    effective_h = object_height_for_label(d.label, object_height_m, height_profiles)
                    self.localizer.localize(d, self.table_z, effective_h)
                    self.classify(d)
                self.targets.update(dets, time.time(), kin.is_settled())
                for d in dets:
                    self.classify(d)  # agree with the filtered target sent to IK
                self.detections = dets
        else:
            self.detections = []
        self._draw_detections(display)
        self._draw_selected_target(display, kin)
        self._draw_self_region(display)

        # 5. Fixed gripper '+' crosshair (v9)
        cv2.drawMarker(display, (int(u_plus), int(v_plus)), (0, 255, 0), cv2.MARKER_CROSS, 44, 3)
        cv2.circle(display, (int(u_plus), int(v_plus)), int(self.cfg.get("center_px_tol", 22)), (0, 255, 0), 2)
        cv2.putText(display, "FIXED GRIPPER '+'", (int(u_plus) + 28, int(v_plus) - 8), FONT, 0.54, (0, 255, 0), 2)
        self._display = display
        return True, display, self.detections

    def _detector_roi(self, kin) -> Optional[Tuple[int, int, int, int]]:
        poly = self.workspace_roi.polygon_px(kin, self.K, self.D)
        if poly is None:
            return None
        x0, y0 = np.min(poly, axis=0)
        x1, y1 = np.max(poly, axis=0)
        pad = 60
        return (int(max(0, x0 - pad)), int(max(0, y0 - pad)), int(min(self.width, x1 + pad)),
                int(min(self.height, y1 + pad)))

    def _draw_reach_rings(self, display: np.ndarray, kin):
        prof = self.reach_profile
        if not prof or not self.cfg.section("pick").get("show_reach_rings", True):
            return
        key = (round(self.table_z, 3), prof.get("any_in"), prof.get("any_out"), prof.get("steep_out"))
        if key not in self._ring_cache:
            rings = []
            ang = np.radians(np.linspace(-80, 80, 41)) - np.pi / 2       # arcs in front of the base (-Y)
            for r in (prof.get("any_in", 0), prof.get("steep_out", 0), prof.get("any_out", 0)):
                rings.append(np.column_stack([r * np.cos(ang), r * np.sin(ang), np.full_like(ang, self.table_z)])
                             if r else None)
            self._ring_cache = {key: rings}
        cols = [(120, 120, 255), (0, 220, 120), (0, 140, 255)]
        names = ["min reach", "steep grasp", "max reach"]
        for pts, col, nm in zip(self._ring_cache[key], cols, names):
            if pts is None:
                continue
            img = kin.project_base_points(list(pts), self.K, self.D, allow_partial=True)
            if img is None:
                continue
            ok = ~np.isnan(img).any(axis=1)
            seg = []
            for p, good in zip(img, ok):
                if good and -2000 < p[0] < 4000 and -2000 < p[1] < 4000:
                    seg.append(p)
                elif len(seg) > 1:
                    cv2.polylines(display, [np.array(seg, np.int32).reshape(-1, 1, 2)], False, col, 1, cv2.LINE_AA)
                    seg = []
                else:
                    seg = []
            if len(seg) > 1:
                arr = np.array(seg, np.int32)
                cv2.polylines(display, [arr.reshape(-1, 1, 2)], False, col, 1, cv2.LINE_AA)
                mid = arr[len(arr) // 2]
                if 0 <= mid[0] < self.width and 0 <= mid[1] < self.height:
                    cv2.putText(display, nm, (int(mid[0]) + 4, int(mid[1]) - 4), FONT, 0.38, col, 1, cv2.LINE_AA)

    def _draw_detections(self, display: np.ndarray):
        if not self.detections:
            return
        overlay = None
        H, W = display.shape[:2]
        for d in self.detections:
            if d.contour is None or len(d.contour) < 3 or d.seg_source != "mask":
                continue
            x0, y0, x1, y1 = [int(v) for v in d.bbox]
            x0, x1 = max(0, x0), min(W - 1, x1)
            y0, y1 = max(0, y0), min(H - 1, y1)
            bw, bh = x1 - x0, y1 - y0
            if bw < 2 or bh < 2:
                continue
            raw = np.asarray(d.contour, np.int32).reshape(-1, 2)
            # A contour outside its own box is not trusted for filled visualization.
            box_area = float(bw * bh)
            raw_area = abs(float(cv2.contourArea(raw.reshape(-1, 1, 2))))
            if raw_area > 1.45 * box_area or raw_area < 12.0:
                continue
            poly = raw.copy()
            poly[:, 0] = np.clip(poly[:, 0], x0, x1)
            poly[:, 1] = np.clip(poly[:, 1], y0, y1)
            if abs(float(cv2.contourArea(poly.reshape(-1, 1, 2)))) > 1.05 * box_area:
                continue
            if overlay is None:
                overlay = display.copy()
            col = STATUS_COLORS.get(d.pick_status, GREY)
            cv2.fillPoly(overlay, [poly.reshape(-1, 1, 2)], col)
        if overlay is not None:
            cv2.addWeighted(overlay, 0.28, display, 0.72, 0, dst=display)
        for d in self.detections:
            col = STATUS_COLORS.get(d.pick_status, GREY)
            x0, y0, x1, y1 = d.bbox
            cv2.rectangle(display, (x0, y0), (x1, y1), col, 1 if d.coasting else 2)
            sel = self.targets.selected
            if sel is not None and d.track_id == sel.track_id:
                cv2.rectangle(display, (x0 - 4, y0 - 4), (x1 + 4, y1 + 4), (255, 255, 255), 2)
            if d.contour is not None and len(d.contour) >= 3:
                cv2.polylines(display, [np.asarray(d.contour, np.int32).reshape(-1, 1, 2)], True,
                              (255, 220, 0) if d.seg_source != "mask" else col, 2, cv2.LINE_AA)
            gx, gy = int(round(d.grasp_px[0])), int(round(d.grasp_px[1]))
            # GRIP marker: ring + two finger bars across the short side (where the fingers will close)
            cv2.circle(display, (gx, gy), 9, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.circle(display, (gx, gy), 9, (0, 0, 255), 2, cv2.LINE_AA)
            if d.short_px is not None:
                th = d.axis_angle_img if d.axis_angle_img is not None else 0.0
                lx, ly = np.cos(th), np.sin(th)                 # long axis (finger bars run along it)
                nx, ny = -ly, lx                                # closing direction
                hw = 0.5 * float(d.short_px) + 6.0
                bar = 0.35 * float(d.long_px or d.short_px) + 6.0
                for sgn in (-1.0, 1.0):
                    cx, cy = gx + sgn * hw * nx, gy + sgn * hw * ny
                    p0 = (int(cx - bar * lx), int(cy - bar * ly))
                    p1 = (int(cx + bar * lx), int(cy + bar * ly))
                    cv2.line(display, p0, p1, (0, 0, 0), 5, cv2.LINE_AA)
                    cv2.line(display, p0, p1, (0, 0, 255), 3, cv2.LINE_AA)
            w_str = ""
            if d.width_m:
                w_str = f" w:{d.width_m*100:.1f}{'' if d.width_trusted else '?'}cm"
            if d.base_xyz is not None:
                xy = d.xy_smooth if d.xy_smooth is not None else d.base_xyz[:2]
                pos = f" Base({xy[0]*100:.1f},{xy[1]*100:.1f})cm"
            else:
                pos = ""
            spread = f" +-{d.pos_std_m*1000:.0f}mm" if d.pos_std_m is not None else ""
            st = " STABLE" if d.stable else (" coast" if d.coasting else " settling")
            tid = f"#{d.track_id} " if d.track_id >= 0 else ""
            shown_status = "IK CHECK" if d.pick_status == "PICKABLE" else d.pick_status
            tag1 = f"{tid}{d.label} {d.conf:.2f} [{shown_status}]"
            tag2 = f"{pos.strip()}{spread}{w_str}{st}"
            ty = y0 - 26
            if ty < 205:                                  # the HUD top bar would cover it -> put it under the box
                ty = min(y1 + 20, self.height - 175)
            for txt, yy in ((tag1, ty), (tag2, ty + 18)):
                if not txt:
                    continue
                (tw, th_), _ = cv2.getTextSize(txt, FONT, 0.5, 1)
                cv2.rectangle(display, (x0 - 1, yy - th_ - 4), (x0 + tw + 4, yy + 4), (20, 20, 20), -1)
                cv2.putText(display, txt, (x0 + 2, yy), FONT, 0.5, col, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------ v12.14 rail (P1) gating
    def rail_gated(self, t_frame: float) -> bool:
        return bool(self.rail_moving or t_frame < self.rail_gate_until)

    def _gated_frame(self, display: np.ndarray):
        self.frames_gated += 1
        self.detections = []
        remain = max(0.0, self.rail_gate_until - time.time())
        txt = "RAIL MOVING - vision paused" if self.rail_moving else f"RAIL SETTLING - vision resumes in {remain:.1f}s"
        cv2.putText(display, txt, (380, 400), FONT, 1.0, (0, 0, 0), 5)
        cv2.putText(display, txt, (380, 400), FONT, 1.0, (0, 220, 255), 2)
        u_plus, v_plus = self.cfg.get("gripper_crosshair_px", [732, 360])
        cv2.drawMarker(display, (int(u_plus), int(v_plus)), (0, 255, 0), cv2.MARKER_CROSS, 44, 3)
        self._display = display
        return True, display, self.detections

    def _sweep_frame(self, frame: np.ndarray, display: np.ndarray, t_frame: float, kin, object_height_m: float):
        """v12.15: detection while the rail sweeps -> world positions only (see module docstring)."""
        self.frames_gated += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Use nominal table height for sweep candidates, never the old base-frame plane.
        self.localizer.planes.reg_plane = None
        jaw = self.aruco.detect_gripper_jaws(gray)
        self.detector.last_jaw_top_y = jaw[1] if jaw is not None else 10 ** 6
        if self.detector.enabled:
            self.detector.self_polys = self.self_polys
            self.detector.submit(frame, t_frame, None)
            batch = self.detector.latest()
            t_b = float(getattr(batch, "t_frame", 0.0) or 0.0)
            if batch.seq != self._batch_seq:
                self._batch_seq = batch.seq
                dets = list(batch.detections) if t_b > self._sweep_t0 else []
                height_profiles = self.cfg.section("yolo").get("object_height_profiles_m", {})
                lag = float(self.cfg.get("vision_lag_s", 0.18))
                for d in dets:
                    self.localizer.localize(d, self.table_z, object_height_for_label(d.label, object_height_m,
                                                                                     height_profiles))
                    self.classify(d)
                    if d.base_xyz is None or d.coasting or self._sweep_pos_fn is None:
                        continue
                    d_rail = float(self._sweep_pos_fn(float(d.t_frame)))  # step telemetry uses camera capture wall time
                    self.sweep_obs.append((float(d.t_frame), kin.base_to_world(np.asarray(d.base_xyz, float),
                                                                               d_rail), d))
                del self.sweep_obs[:-400]
                self.detections = dets                      # display only (never tracked / stored)
        self._draw_detections(display)
        txt = "RAIL SWEEP - searching while moving"
        cv2.putText(display, txt, (380, 400), FONT, 1.0, (0, 0, 0), 5)
        cv2.putText(display, txt, (380, 400), FONT, 1.0, (255, 200, 0), 2)
        u_plus, v_plus = self.cfg.get("gripper_crosshair_px", [732, 360])
        cv2.drawMarker(display, (int(u_plus), int(v_plus)), (0, 255, 0), cv2.MARKER_CROSS, 44, 3)
        self._display = display
        return True, display, self.detections

    def rail_motion_started(self, sweep: bool = False, pos_fn=None) -> None:
        """Called BEFORE a rail move is commanded (or as soon as unexpected motion is seen).
        sweep=True (v12.15): keep detecting while moving; pos_fn(t) -> reported rail position [m] at time t."""
        self.rail_moving = True
        self.rail_gate_until = float("inf")
        self.rail_sweep = bool(sweep and pos_fn is not None)
        self._sweep_pos_fn = pos_fn
        self._sweep_t0 = time.time()
        self.sweep_obs = []
        self.detections = []
        self.targets.tracks.clear()
        reset = getattr(self.detector, "reset_tracking", None)
        if reset is not None:
            reset()

    def rail_motion_finished(self, delta_base: np.ndarray, t_stop: float, settle_s: float) -> None:
        """
        The ESP32 reported the end of a move: the base moved by delta_base (arm base frame, metres).
        World-fixed things are re-expressed in the new base frame; frames before t_stop + settle are ignored.
        """
        delta = np.asarray(delta_base, dtype=np.float64).reshape(3)
        if float(np.linalg.norm(delta)) > 1e-9:
            for obs in self.registry.values():
                obs.base_xyz = obs.base_xyz - delta
                if obs.raw_xyz is not None:
                    obs.raw_xyz = obs.raw_xyz - delta
            self.workspace_roi.homography_img_to_base = None     # pixel <-> base mapping of the old view
            sel = self.targets.selected
            if sel is not None:
                sel.xy = np.asarray(sel.xy, dtype=np.float64) - delta[:2]
        self.targets.tracks.clear()
        self.localizer.planes.frame_planes.clear()               # camera-frame planes of the old viewpoint
        self.localizer.planes.reg_plane = None  # fitted plane is in the OLD base frame
        self.detections = []
        self.rail_moving = False
        self.rail_sweep = False
        self.rail_gate_until = float(t_stop) + float(settle_s) + float(self.cfg.get("vision_lag_s", 0.18))

    def reset_spatial_memory(self, why: str = "") -> None:
        """Forget every stored base-frame position (rail position became unknown, e.g. motor disabled)."""
        self.registry.clear()
        self.visible_this_frame.clear()
        self.targets.tracks.clear()
        self.targets.clear()
        self.detections = []
        self.workspace_roi.active = False
        self.workspace_roi.homography_img_to_base = None
        self.localizer.planes.frame_planes.clear()
        self.localizer.planes.reg_plane = None
        self.sweep_obs = []
        if why:
            print(f"[VISION] spatial memory cleared ({why})")

    def detection_world_xyz(self, det: Detection, kin: Optional[KinematicsEngine] = None) -> Optional[np.ndarray]:
        """World (rail-zero) position of a localised detection; the rail stood still while it was measured."""
        if det.base_xyz is None:
            return None
        return (kin or self.kin).base_to_world(np.asarray(det.base_xyz, dtype=np.float64))

    # ------------------------------------------------------------------ v12 helpers (from v10.3/10.4)
    def frame_age(self) -> float:
        """Seconds since the newest camera frame (stale camera -> large)."""
        return time.time() - self.last_frame_wall if self.last_frame_wall else float("inf")

    def _update_calib_check(self, z_res: List[float], rep_px: List[float], t: float) -> None:
        if not z_res:
            return
        c = self.calib
        z = float(np.median(z_res)) * 100.0
        r = float(np.median(rep_px)) if rep_px else None
        c["z_resid_cm"] = z if c["z_resid_cm"] is None else 0.8 * c["z_resid_cm"] + 0.2 * z
        if r is not None:
            c["reproj_px"] = r if c["reproj_px"] is None else 0.8 * c["reproj_px"] + 0.2 * r
        c["n"], c["t"] = len(z_res), t
        if abs(c["z_resid_cm"]) > 2.0 and not c["warned"] and c["n"] >= 2:
            c["warned"] = True
            print(f"[CAL CHECK] The camera model puts the markers {c['z_resid_cm']:+.1f} cm from the table height "
                  f"(z_floor) at this pose; locked marker positions re-project ~{c['reproj_px'] or 0:.0f} px off. "
                  f"Objects are located on the markers' own plane and the approach is aligned on the '+', so picks "
                  f"stay consistent, but run the hand-eye calibration [9] at the scan pose to fix the camera model.")

    def _update_tip_height(self, kin: KinematicsEngine, t: float) -> None:
        """
        v12: height of the gripper TIP above the real table, measured by the camera alone: the markers' solvePnP
        poses give the table plane in camera coordinates; the tip's camera-frame position comes from the camera
        mount (hand-eye calibration, else the '+' crosshair at 12 cm). No arm kinematics / sag involved.
        """
        th = self.tip_height
        pts = self.aruco.frame_plane_pts
        if len(pts) < 2 or not kin.is_settled():
            return
        pl = self.localizer.planes.frame_plane(t, 0.05)
        if pl is None:
            return
        n, d, cnt = pl
        h = float(n @ kin.get_gripper_in_cam_frame(self.K) - d)
        th["samples"] = (th["samples"] + [h])[-15:]
        th["m"] = float(np.median(th["samples"]))
        th["t"], th["n"] = t, cnt

    def reset_tip_height(self) -> None:
        self.tip_height = {"m": None, "t": 0.0, "n": 0, "samples": []}

    def _draw_selected_target(self, display: np.ndarray, kin: KinematicsEngine) -> None:
        sel = self.targets.selected
        if sel is None:
            return
        age = sel.age()
        visible = any(d.track_id == sel.track_id and not d.coasting for d in self.detections)
        col = (255, 255, 255) if sel.status == "TRACKING" else (0, 0, 255)
        txt = (f"TARGET #{sel.track_id} '{sel.label}' {sel.status}"
               f"{'' if visible else f' (last seen {age:.1f}s ago)'} n={sel.n_obs}"
               f"{'' if sel.std is None else f' +-{sel.std*1000:.0f}mm'} @({sel.xy[0]*100:.1f},{sel.xy[1]*100:.1f})cm")
        cv2.putText(display, txt, (20, self.height - 150), FONT, 0.55, (0, 0, 0), 4)
        cv2.putText(display, txt, (20, self.height - 150), FONT, 0.55, col, 2)
        if not visible:   # show where the system believes it is
            z = self.table_z + 0.5 * self.cfg.section("pick").get("object_height_default_m", 0.03)
            px = kin.project_base_points([np.array([sel.xy[0], sel.xy[1], z])], self.K, self.D, allow_partial=True)
            if px is not None and not np.isnan(px).any():
                c = (int(px[0][0]), int(px[0][1]))
                cv2.circle(display, c, 18, col, 2)
                cv2.drawMarker(display, c, col, cv2.MARKER_TILTED_CROSS, 22, 2)

    def _draw_self_region(self, display: np.ndarray) -> None:
        if not self.self_polys or not self.cfg.section("approach").get("draw_self_region", True):
            return
        for pg in self.self_polys:
            if pg is None or len(pg) < 3:
                continue
            arr = np.clip(np.asarray(pg), -4 * self.width, 4 * self.width).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(display, [arr], True, (90, 90, 255), 1, cv2.LINE_AA)

    # ------------------------------------------------------------------ queries
    def fresh_detections(self, min_timestamp: float) -> List[Detection]:
        return [d for d in self.detections if d.t_frame >= min_timestamp]

    def find_clicked_detection(self, x: int, y: int, kin: Optional[KinematicsEngine] = None) -> Optional[Detection]:
        best, best_d = None, 1e9
        pt = np.array([float(x), float(y)])
        for d in self.detections:
            x0, y0, x1, y1 = d.bbox
            inside = (x0 - 12 <= x <= x1 + 12) and (y0 - 12 <= y <= y1 + 12)
            if d.contour is not None and len(d.contour) >= 3:
                inside = inside or cv2.pointPolygonTest(np.asarray(d.contour, np.float32).reshape(-1, 1, 2),
                                                        (float(x), float(y)), True) > -12
            dist = float(np.linalg.norm(pt - np.asarray(d.grasp_px)))
            if inside and dist < best_d:
                best, best_d = d, dist
        return best

    def find_clicked_marker(self, x: int, y: int, now: float) -> Optional[int]:
        return self.aruco.find_clicked_marker(x, y, now)

    def click_to_table(self, x: int, y: int, kin: KinematicsEngine,
                       t_frame: Optional[float] = None) -> Optional[np.ndarray]:
        # Use the joints at the capture time, not the current joints. This matters when a click or fingertip
        # is projected while S1 is slowly panning: the camera pixel belongs to an earlier arm pose.
        ts = float(t_frame or self.last_frame_wall or 0.0)
        q = self.localizer.q_for_frame(ts) if ts > 0.0 else kin.current_q.copy()
        p, _ = self.localizer.pixel_to_table(float(x), float(y), q, 0.0, self.table_z, ts or None)
        return p

    def detection_px_now(self, det: Detection, kin: KinematicsEngine) -> Tuple[Tuple[float, float], bool]:
        """Where a localised detection appears in the CURRENT image (it may have moved with the camera)."""
        if det.base_xyz is None:
            return det.grasp_px, False
        img = kin.project_base_points([det.base_xyz], self.K, self.D, allow_partial=True)
        if img is None or np.isnan(img).any():
            return det.grasp_px, False
        return (float(img[0][0]), float(img[0][1])), True

    def release(self) -> None:
        self.detector.stop()
        self.camera.release()
