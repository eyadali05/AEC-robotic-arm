"""
KinematicsEngine - v9 logic preserved, re-implemented on the fast numpy URDF model.

Preserved from v9 (same maths, same cost terms, same defaults):
  * stationary camera frame (evaluated with wrist_roll = 0, the camera sits on the S5 servo body)
  * camera roll + tilt-correction rotvec + optical-axis shift so the TCP is exactly 12 cm ahead
  * DLS Jacobian IK with null-space "gaze" task keeping a target on the fixed '+' crosshair
  * soft joint-centering regularisation, step clamp 0.18 rad, S5 held stationary
  * timestamped joint history for vision-lag compensation

New in v12.14 (linear rail P1, prismatic joint `rail_joint` upstream of base_link):
  * joint vector Q = [d, q1..q5] (+ gripper); `fk7`, `get_cam_pose_world`, `base_to_world`, `world_to_base`,
    `solve_ik_world` add the rail translation T_world_base(d) in front of the unchanged arm chain
  * every existing base-frame method is untouched, so with the rail standing still the six-joint arm behaves
    exactly as before; at d = 0 the world frame IS the base frame
  * the PyBullet view moves the rail joint (by NAME) to the ESP32-reported carriage position

New in v10:
  * analytic Jacobians (1 FK per IK iteration instead of 5 PyBullet teleports)
  * shoulder-relief term in the null space: minimise (shoulder gravity torque / stall torque)^2
  * approach-constrained IK (`solve_ik_approach`) for grasping: TCP position + approach elevation
  * gravity holding torques for HUD / planning, payload aware
  * PyBullet is only used for the 3D view (GUI) - it can be turned off (DIRECT) for headless runs
"""
from __future__ import annotations

import collections
import os
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from ..config import ACTIVE_IK_JOINTS, SETTLE_S, ArmConfig, ServoLimits
from .rail_kinematics import RAIL_JOINT, RailGeometry, RailUnits
from .urdf_model import ArmModel, cross

try:
    import pybullet as p
    import pybullet_data
    HAVE_PYBULLET = True
except ImportError:  # the engine works without PyBullet (no 3D view)
    HAVE_PYBULLET = False

SHOULDER = 1
PITCH_SUM_TOPDOWN = np.pi  # shoulder+elbow+wrist_pitch = pi -> approach axis points straight down


def wrap_pi(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


class KinematicsEngine:
    def __init__(self, urdf_path: str, cfg: ArmConfig, limits: ServoLimits, gui: bool = True):
        self.cfg = cfg
        self.limits = limits
        s5_rad = np.radians(float(self.cfg.get("fixed_s5_deg", 0.0)))
        self.home_q = np.array([0.0, 0.0, 0.0, 0.0, s5_rad], dtype=np.float64)
        self.scan_q = np.radians(np.array(self.cfg["scan_urdf_deg"], dtype=np.float64))
        self.scan_q[4] = s5_rad
        self.neutral_q = np.radians(np.array(self.cfg["neutral_urdf_deg"], dtype=np.float64))

        s5_mass = float(self.cfg.get("servo5_cam_mass_kg", 0.220))
        # v9 set the mass of the link driven by 'wrist_roll' (wrist_horn_link) to model S5 + camera.
        self.model = ArmModel(urdf_path, ACTIVE_IK_JOINTS, {"wrist_horn_link": s5_mass})
        self.payload_kg = 0.0
        self.stall_nm = float(self.cfg.get("servo_stall_torque_nm", 0.94))
        self._cam_idx, self._cam_rel = self.model.tip("camera_link")

        # v12.14 rail (P1). rail_d = carriage displacement [m] as REPORTED by the ESP32 (never the commanded one).
        self.rail_geom = RailGeometry(self.model.tree)
        try:
            self.rail_units = RailUnits.from_cfg(cfg)
        except Exception as e:
            print(f"[RAIL CONFIG ERROR] {e} - using 5 steps/mm, 0..2600 steps")
            self.rail_units = RailUnits()
        self.rail_d = 0.0
        self.rail_homed = False
        if self.rail_geom.present:
            lo, hi = self.rail_geom.limits(self.rail_units)
            if abs(self.rail_geom.upper - self.rail_units.max_m) > 1e-4 or abs(self.rail_geom.lower - self.rail_units.min_m) > 1e-4:
                print(f"[RAIL WARNING] URDF rail_joint limits {self.rail_geom.lower:.3f}..{self.rail_geom.upper:.3f} m "
                      f"differ from rail.min/max_steps ({self.rail_units.min_m:.3f}..{self.rail_units.max_m:.3f} m); "
                      f"using the intersection {lo:.3f}..{hi:.3f} m")
            if not self.rail_geom.identity_at_zero():
                print("[RAIL WARNING] T_world_base(0) is not the identity - world and base frames differ at 0 steps")

        # ---------------- optional PyBullet 3D view (unchanged look & feel)
        self.robot_id = None
        self.gui = gui and HAVE_PYBULLET
        if HAVE_PYBULLET:
            p.connect(p.GUI if self.gui else p.DIRECT)
            print(f"[PYBULLET] {'GUI window' if self.gui else 'headless (DIRECT) - no 3D window, minimal CPU'}")
            if self.gui:
                p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)
                # v10.4: the three "Synthetic Camera" preview panes and shadows re-render the scene every frame and
                # make the 3D view (and on weak laptop GPUs the whole desktop) lag; the sliders panel stays.
                for flag in ("COV_ENABLE_RGB_BUFFER_PREVIEW", "COV_ENABLE_DEPTH_BUFFER_PREVIEW",
                             "COV_ENABLE_SEGMENTATION_MARK_PREVIEW", "COV_ENABLE_SHADOWS"):
                    if hasattr(p, flag):
                        p.configureDebugVisualizer(getattr(p, flag), 0)
            p.setAdditionalSearchPath(pybullet_data.getDataPath())
            p.setGravity(0, 0, -9.81)
            # v12.14: the rail is drawn under the base, so the floor plane sits under the rail (visual only)
            p.loadURDF("plane.urdf", [0, 0, self._rail_floor_z(urdf_path)])
            # The visualized wrist-roll direction is reversed to match the physical arm's appearance.
            # IMPORTANT: ArmModel above keeps using urdf_path unchanged, so analytic IK and real servo targets do not change.
            sim_urdf_path = urdf_path
            if self.gui:
                candidate = os.path.splitext(urdf_path)[0] + "_sim.urdf"
                if os.path.isfile(candidate):
                    sim_urdf_path = candidate
            self.sim_urdf_path = sim_urdf_path
            self.robot_id = p.loadURDF(sim_urdf_path, [0, 0, 0], useFixedBase=True,
                                       flags=p.URDF_USE_SELF_COLLISION_EXCLUDE_ALL_PARENTS)
            self.joint_name_to_idx = {}
            for i in range(p.getNumJoints(self.robot_id)):
                info = p.getJointInfo(self.robot_id, i)
                self.joint_name_to_idx[info[1].decode("utf-8")] = i
            if "wrist_roll" in self.joint_name_to_idx:
                p.changeDynamics(self.robot_id, self.joint_name_to_idx["wrist_roll"], mass=s5_mass)
        # v12: every coupled gripper joint (<mimic> in the URDF). PyBullet does NOT enforce <mimic> when joints are
        # teleported with resetJointState, so the v10/v11 view only moved the two gears and left the fingers and
        # small links at 0 -> a broken, half-open looking gripper.
        self.gripper_mimic = self._parse_mimic(urdf_path, "tool_gripper_drive_joint")

        self.current_q = self.home_q.copy()
        # v12: the real gripper is CLOSED at home -> the model starts closed too (home_gripper = closed)
        self.gripper_us = int(self.limits.home_gripper_us()) if hasattr(self.limits, "home_gripper_us") else 1500
        self._view_dirty = True
        self.last_sent_us = [1500] * 6
        self._last_synced_q = None
        self.last_change_t = time.time()
        self.pose_version = 0
        self.q_hist = collections.deque(maxlen=400)

        self.cam_axis_shift_m = 0.0
        self.sync_pybullet(self.current_q)
        self.flush_view(force=True)          # v12: draw the start pose (gripper closed) immediately

        # Shift virtual camera along its sight axis so TCP is exactly 12.0 cm ahead (v9 logic)
        tcp0, cam0, R0 = self.fk_at(self.current_q)
        model_ahead = float((tcp0 - cam0) @ R0[:, 2])
        want_ahead = float(self.cfg.get("tcp_ahead_of_camera_m", 0.12))
        self.cam_axis_shift_m = model_ahead - want_ahead
        print(f"[KINEMATICS] Camera-to-Gripper offset locked to {want_ahead*100:.1f} cm "
              f"(shifted {self.cam_axis_shift_m*100:+.1f} cm along optical axis).")
        self._debug_items: List[int] = []

    # ------------------------------------------------------------------ limits shortcuts
    @property
    def lo(self) -> np.ndarray:
        return self.limits.lo

    @property
    def hi(self) -> np.ndarray:
        return self.limits.hi

    # ------------------------------------------------------------------ state / display
    def is_settled(self) -> bool:
        return (time.time() - self.last_change_t) > SETTLE_S

    @staticmethod
    def _parse_mimic(urdf_path: str, driver: str):
        """[(joint, multiplier, offset)] of every joint that mimics `driver` (read from the URDF XML)."""
        out = []
        try:
            import xml.etree.ElementTree as ET
            root = ET.parse(urdf_path).getroot()
            for j in root.findall("joint"):
                m = j.find("mimic")
                if m is not None and m.get("joint") == driver:
                    out.append((j.get("name"), float(m.get("multiplier", 1.0)), float(m.get("offset", 0.0))))
        except Exception as e:
            print(f"[PYBULLET] could not read gripper <mimic> joints: {e}")
        return out

    def gripper_drive_angle(self, gripper_us: Optional[float] = None) -> float:
        """Map the physical S6 pulse to the GUI-only jaw joint angles.

        The user's running simulation visibly had the jaws OPEN at the old zero-angle endpoint. Reverse only the
        visualization mapping: 1500 us (closed/home) -> -90 deg; 1050 us (full open) -> 0 deg. This function is
        used to pose PyBullet joints only; outgoing real-servo pulse widths are produced by ServoLimits and are
        not affected by this visual inversion.
        """
        us = self.gripper_us if gripper_us is None else gripper_us
        w = self.limits.gripper_us_to_width(us)
        w_open = max(float(self.cfg.get("gripper_open_width_m", 0.055)), 1e-3)
        frac_open = float(np.clip(w / w_open, 0.0, 1.0))
        a_closed = float(self.cfg.get("gripper_drive_closed_rad", -1.570796327))
        a_open = float(self.cfg.get("gripper_drive_open_rad", 0.0))
        return float(a_closed + frac_open * (a_open - a_closed))

    def sync_pybullet(self, q_urdf: np.ndarray):
        q_now = np.asarray(q_urdf, dtype=np.float64)
        if self._last_synced_q is None or float(np.max(np.abs(q_now - self._last_synced_q))) > 1e-4:
            self._last_synced_q = q_now.copy()
            self.last_change_t = time.time()
            self.pose_version += 1
            self.q_hist.append((self.last_change_t, q_now.copy()))
            self._view_dirty = True
        if getattr(self, "_view_grip_us", None) != self.gripper_us:
            self._view_dirty = True
        self.flush_view()

    # ------------------------------------------------------------------ v12.14 rail (P1) state + seven-axis model
    @staticmethod
    def _rail_floor_z(urdf_path: str) -> float:
        """Lowest point of the rail_base_link box visuals (the PyBullet floor is drawn there; visual only)."""
        try:
            import xml.etree.ElementTree as ET
            root = ET.parse(urdf_path).getroot()
            z_min = 0.0
            for link in root.findall("link"):
                if link.get("name") != "rail_base_link":
                    continue
                for vis in link.findall("visual"):
                    box = vis.find("geometry/box")
                    org = vis.find("origin")
                    if box is None:
                        continue
                    z = float(org.get("xyz", "0 0 0").split()[2]) if org is not None else 0.0
                    z_min = min(z_min, z - 0.5 * float(box.get("size").split()[2]))
            return float(z_min)
        except Exception:
            return 0.0

    @property
    def rail_present(self) -> bool:
        return bool(self.rail_geom.present)

    def set_rail_position(self, d_m: float, homed: Optional[bool] = None) -> None:
        """Called with the ESP32-REPORTED carriage position (metres). Marks the 3-D view for redraw."""
        d = float(d_m)
        if abs(d - self.rail_d) > 1e-7:
            self.rail_d = d
            self._view_dirty = True
        if homed is not None:
            self.rail_homed = bool(homed)

    def rail_limits_m(self) -> Tuple[float, float]:
        return self.rail_geom.limits(self.rail_units)

    def rail_axis_base(self) -> np.ndarray:
        """Unit direction in which +d moves the arm base, expressed in the arm base frame."""
        return self.rail_geom.axis_base.copy()

    def T_world_base(self, d: Optional[float] = None) -> np.ndarray:
        return self.rail_geom.T_world_base(self.rail_d if d is None else d)

    def base_to_world(self, p_base, d: Optional[float] = None) -> np.ndarray:
        T = self.T_world_base(d)
        P = np.asarray(p_base, dtype=np.float64)
        return (P @ T[:3, :3].T) + T[:3, 3]

    def world_to_base(self, p_world, d: Optional[float] = None) -> np.ndarray:
        T = self.T_world_base(d)
        P = np.asarray(p_world, dtype=np.float64)
        return (P - T[:3, 3]) @ T[:3, :3]

    def joint_vector7(self) -> np.ndarray:
        """Q = [d, q1..q5] (metres, radians). The gripper (S6) is kept separately in gripper_us, as before."""
        return np.concatenate([[float(self.rail_d)], np.asarray(self.current_q, dtype=np.float64)])

    def fk7(self, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(tcp, camera position, camera rotation) in WORLD coordinates for Q = [d, q1..q5]."""
        Q = np.asarray(Q, dtype=np.float64)
        tcp, cam, R = self.fk_at(Q[1:6])
        T = self.T_world_base(float(Q[0]))
        return T[:3, :3] @ tcp + T[:3, 3], T[:3, :3] @ cam + T[:3, 3], T[:3, :3] @ R

    def get_tcp_pose_world(self, q: Optional[np.ndarray] = None, d: Optional[float] = None) -> np.ndarray:
        return self.base_to_world(self.get_tcp_pose(q), d)

    def get_cam_pose_world(self, q: Optional[np.ndarray] = None, d: Optional[float] = None
                           ) -> Tuple[np.ndarray, np.ndarray]:
        """Camera pose in the world: the camera-to-gripper (hand-eye) transform is unchanged, the rail adds T_world_base."""
        pos, R = self.get_cam_pose(q)
        T = self.T_world_base(d)
        return T[:3, :3] @ pos + T[:3, 3], T[:3, :3] @ R

    def solve_ik_world(self, tcp_world: np.ndarray, d: float, elev_rad: float, roll: float,
                       q_seed: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float, float]:
        """Seven-axis IK with the rail at a GIVEN position d: the existing approach IK on the base-frame target."""
        return self.solve_ik_approach(self.world_to_base(tcp_world, d), elev_rad, roll, q_seed=q_seed)

    def flush_view(self, force: bool = False):
        """Teleport the 3-D model to the commanded pose (<= 30 Hz; the LAST pose is always drawn, v12)."""
        if self.robot_id is None or not (self.gui or force) or not (self._view_dirty or force):
            return
        now = time.time()
        if not force and now - getattr(self, "_t_last_view", 0.0) < 1.0 / 30.0:
            return                          # still dirty -> drawn on the next call (the studio calls every tick)
        self._t_last_view = now
        self._view_dirty = False
        q_now = self.current_q if self._last_synced_q is None else self._last_synced_q
        for idx, j_name in enumerate(ACTIVE_IK_JOINTS):
            p.resetJointState(self.robot_id, self.joint_name_to_idx[j_name], float(q_now[idx]))
        if RAIL_JOINT in self.joint_name_to_idx:          # v12.14: the whole arm rides on the rail carriage
            p.resetJointState(self.robot_id, self.joint_name_to_idx[RAIL_JOINT], float(self.rail_d))
            self._view_rail_d = float(self.rail_d)
        a = self.gripper_drive_angle()
        self._view_grip_us = self.gripper_us
        if "tool_gripper_drive_joint" in self.joint_name_to_idx:
            p.resetJointState(self.robot_id, self.joint_name_to_idx["tool_gripper_drive_joint"], a)
        for jn, mul, off in self.gripper_mimic:
            if jn in self.joint_name_to_idx:
                p.resetJointState(self.robot_id, self.joint_name_to_idx[jn], mul * a + off)

    # ------------------------------------------------------------------ v12: what the arm hides in the image
    # Bounding boxes (metres, in their link frames) of the parts that rotate with the wrist ROLL while the camera
    # (on the S5 body) does not: the gripper servo (mg996r_servo.stl) and the palm (gripper_palm.stl).
    SELF_BOXES = {
        "tool_servo_link": ((-0.010, -0.026, 0.000), (0.010, 0.026, 0.0432)),
        "tool_gripper_palm_link": ((-0.025, -0.015, -0.004), (0.025, 0.053, 0.006)),
    }

    def self_occlusion_polys(self, q: np.ndarray, K: np.ndarray, D: np.ndarray, links=None) -> List[np.ndarray]:
        """
        Image polygons covered by the gripper servo / palm for joint vector q (camera at roll 0, gripper at q[4]).
        At roll 0 they sit below / behind the jaws; rolling the wrist swings the gripper servo into the image -
        exactly the dark blob that hid the object in the 2026-10-22 recording (planned roll -19..-28 deg).
        """
        out = []
        frames = self.model.joint_frames(q)
        g = np.linspace(0.0, 1.0, 4)
        for link, (lo, hi) in self.SELF_BOXES.items():
            if links is not None and link not in links:
                continue
            try:
                T = self.model.frame(q, link, frames)
            except Exception:
                continue
            lo, hi = np.asarray(lo), np.asarray(hi)
            pts = []
            for ax in range(3):                       # sample the 6 faces on a 4x4 grid
                for side in (lo[ax], hi[ax]):
                    o = [i for i in range(3) if i != ax]
                    for a_ in g:
                        for b_ in g:
                            p_ = np.empty(3)
                            p_[ax] = side
                            p_[o[0]] = lo[o[0]] + a_ * (hi[o[0]] - lo[o[0]])
                            p_[o[1]] = lo[o[1]] + b_ * (hi[o[1]] - lo[o[1]])
                            pts.append((T @ np.append(p_, 1.0))[:3])
            img = self.project_base_points(pts, K, D, q=q, allow_partial=True)
            if img is None:
                continue
            img = img[~np.isnan(img).any(axis=1)]
            if len(img) < 3:
                continue
            hull = cv2.convexHull(img.astype(np.float32)).reshape(-1, 2)
            out.append(hull)
        return out

    def image_fraction_hidden(self, q: np.ndarray, K: np.ndarray, D: np.ndarray, px: Tuple[float, float],
                              margin_px: float = 25.0, links=None) -> float:
        """Signed distance-based test: > 0 if pixel px lies inside (or within margin of) a self-occluded region."""
        best = -1e9
        for hull in self.self_occlusion_polys(q, K, D, links):
            d = cv2.pointPolygonTest(hull.reshape(-1, 1, 2).astype(np.float32), (float(px[0]), float(px[1])), True)
            best = max(best, d + margin_px)
        return float(best)

    def draw_debug_target(self, pts: List[np.ndarray], color=(0, 1, 0)):
        """Small helper to show planned waypoints in the PyBullet view."""
        if not self.gui:
            return
        for it in self._debug_items:
            p.removeUserDebugItem(it)
        self._debug_items = []
        pts = [self.base_to_world(np.asarray(pt, dtype=np.float64)) for pt in pts]   # v12.14: PyBullet = world
        for a, b in zip(pts[:-1], pts[1:]):
            self._debug_items.append(p.addUserDebugLine(list(a), list(b), color, 3.0, 0))

    def urdf_rad_to_us(self, q_urdf: np.ndarray, sag: bool = True) -> List[int]:
        sag_rad = self.sag_compensation(q_urdf) if sag else None
        return self.limits.q_to_us(q_urdf, self.gripper_us, sag_rad)

    def sag_compensation(self, q: np.ndarray) -> Optional[np.ndarray]:
        k = np.radians(np.asarray(self.cfg.get("sag_comp_deg_per_nm", [0.0] * 5), dtype=np.float64))
        if not np.any(k):
            return None
        return k * self.gravity_torques(q)

    # ------------------------------------------------------------------ frames
    def cam_tilt_corr_R(self) -> np.ndarray:
        key = tuple(float(v) for v in self.cfg.get("camera_tilt_corr_rotvec", [0.0, 0.0, 0.0]))
        if getattr(self, "_tilt_cache", (None,))[0] != key:
            self._tilt_cache = (key, cv2.Rodrigues(np.asarray(key, dtype=np.float64).reshape(3, 1))[0])
        return self._tilt_cache[1]

    def _cam_roll_R(self) -> np.ndarray:
        key = float(self.cfg.get("camera_roll_deg", 270))
        if getattr(self, "_roll_cache", (None,))[0] != key:
            roll = np.radians(key)
            c, s = np.cos(roll), np.sin(roll)
            self._roll_cache = (key, np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]))
        return self._roll_cache[1]

    # ------------------------------------------------------------------ v10.4 hand-eye calibration
    def wrist_frame(self, q: np.ndarray, frames: Optional[List[np.ndarray]] = None) -> np.ndarray:
        """Frame the camera is rigidly attached to: wrist-roll joint frame with roll = 0 (S5 body)."""
        frames = self.model.joint_frames(q) if frames is None else frames
        return frames[3] @ self.model._pre[4]

    @property
    def hand_eye_X(self) -> Optional[np.ndarray]:
        """4x4 OpenCV-camera pose in the wrist frame, from the hand-eye calibration (None = URDF model)."""
        he = self.cfg.get("hand_eye")
        if not isinstance(he, dict) or not he.get("enabled", True) or he.get("X") is None:
            return None
        key = str(he.get("X"))
        if getattr(self, "_he_cache", (None,))[0] != key:
            X = np.asarray(he["X"], dtype=np.float64).reshape(4, 4)
            # gripper tip (TCP) in the camera frame - constant because the TCP lies on the roll axis
            q0 = self.home_q.copy()
            q0[4] = 0.0
            frames = self.model.joint_frames(q0)
            tcp = self.model.frame(q0, "tcp_link", frames)[:3, 3]
            T = self.wrist_frame(q0, frames) @ X
            p_grip = T[:3, :3].T @ (tcp - T[:3, 3])
            self._he_cache = (key, X, p_grip)
        return self._he_cache[1]

    def hand_eye_gripper_cam(self) -> Optional[np.ndarray]:
        return None if self.hand_eye_X is None else self._he_cache[2].copy()

    def _camera_link_T(self, frames: List[np.ndarray]) -> np.ndarray:
        """camera_link pose with wrist_roll forced to 0 (camera is mounted on the S5 body)."""
        F = frames[3] @ self.model._pre[4]          # wrist_roll joint frame at q=0
        return F @ self._cam_rel

    def _cam_from_frames(self, frames: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        X = self.hand_eye_X
        if X is not None:                                   # v10.4: calibrated camera mount
            T = frames[3] @ self.model._pre[4] @ X
            return T[:3, 3].copy(), T[:3, :3].copy()
        T = self._camera_link_T(frames)
        R_cam = T[:3, :3]
        pos = T[:3, 3] + R_cam[:, 2] * self.cam_axis_shift_m
        return pos, R_cam @ self._cam_roll_R() @ self.cam_tilt_corr_R()

    def get_cam_pose(self, q: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        q = self.current_q if q is None else q
        return self._cam_from_frames(self.model.joint_frames(q))

    def get_tcp_pose(self, q: Optional[np.ndarray] = None) -> np.ndarray:
        q = self.current_q if q is None else q
        return self.model.frame(q, "tcp_link")[:3, 3].copy()

    def fk_at(self, q5: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (tcp_pos, cam_pos, R_cam) for any joint vector q5 (never disturbs the 3D view)."""
        frames = self.model.joint_frames(q5)
        tcp = self.model.frame(q5, "tcp_link", frames)[:3, 3].copy()
        cam_pos, R_cam = self._cam_from_frames(frames)
        return tcp, cam_pos, R_cam

    def approach_axis(self, q: np.ndarray) -> np.ndarray:
        """Unit vector the gripper fingers point along (wrist_roll axis)."""
        frames = self.model.joint_frames(q)
        _, a = self.model.joint_axes_world(frames)
        return a[4].copy()

    @staticmethod
    def approach_elevation(q: np.ndarray) -> float:
        """Approach angle below horizontal [rad]: +pi/2 = straight down (pitch axes are parallel)."""
        return float(q[1] + q[2] + q[3]) - np.pi / 2

    def closing_axis(self, q: np.ndarray) -> np.ndarray:
        """Direction the two fingers close along (palm y == wrist_horn y)."""
        frames = self.model.joint_frames(q)
        return frames[4][:3, 1].copy()

    def roll_for_closing_dir(self, q: np.ndarray, d_world: np.ndarray) -> float:
        """Wrist-roll angle that aligns the finger closing axis with d_world (mod pi), within limits."""
        frames = self.model.joint_frames(q)
        Rw = (frames[3] @ self.model._pre[4])[:3, :3]      # wrist_roll frame at roll = 0
        d = np.asarray(d_world, dtype=np.float64)
        a, b = float(Rw[:, 0] @ d), float(Rw[:, 1] @ d)
        th = np.arctan2(-a, b)
        cands = [wrap_pi(th), wrap_pi(th + np.pi)]
        cands = [c for c in cands if self.lo[4] - 1e-6 <= c <= self.hi[4] + 1e-6] or [float(np.clip(th, self.lo[4], self.hi[4]))]
        return float(min(cands, key=lambda c: abs(c - float(q[4]))))

    def q_at_time(self, t: float) -> np.ndarray:
        q = self.current_q
        for t_i, q_i in reversed(self.q_hist):
            if t_i <= t:
                return q_i.copy()
            q = q_i
        return q.copy()

    def get_crosshair_ray_cam(self, K: np.ndarray) -> np.ndarray:
        pg = self.hand_eye_gripper_cam()
        if pg is not None:
            return pg / np.linalg.norm(pg)
        u_p, v_p = self.cfg.get("gripper_crosshair_px", [580, 360])
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        ray = np.array([(float(u_p) - cx) / fx, (float(v_p) - cy) / fy, 1.0], dtype=np.float64)
        return ray / np.linalg.norm(ray)

    def get_gripper_in_cam_frame(self, K: np.ndarray) -> np.ndarray:
        """3D coordinates of the gripper tip in the camera frame (hand-eye calibration, else crosshair + 12 cm)."""
        pg = self.hand_eye_gripper_cam()
        if pg is not None:
            return pg
        u_p, v_p = self.cfg.get("gripper_crosshair_px", [580, 360])
        z_g = float(self.cfg.get("tcp_ahead_of_camera_m", 0.12))
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        return np.array([z_g * (float(u_p) - cx) / fx, z_g * (float(v_p) - cy) / fy, z_g], dtype=np.float64)

    def effective_camera_pose(self, q: np.ndarray, K: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Camera origin consistent with how ArUco base coordinates are computed
        (base_xyz = tcp + R_cam @ (p_cam - p_gripper_cam)), i.e. the crosshair ray passes through the TCP.
        Used to back-project YOLO detections so objects and markers live in the same frame.
        """
        tcp, _, R = self.fk_at(q)
        return tcp - R @ self.get_gripper_in_cam_frame(K), R

    # ------------------------------------------------------------------ statics
    def gravity_torques(self, q: Optional[np.ndarray] = None, payload_kg: Optional[float] = None) -> np.ndarray:
        q = self.current_q if q is None else q
        pay = self.payload_kg if payload_kg is None else payload_kg
        return self.model.gravity_torques(q, pay)

    def shoulder_load(self, q: Optional[np.ndarray] = None) -> Tuple[float, float]:
        """(holding torque N*m, fraction of stall torque)."""
        tau = float(self.gravity_torques(q)[SHOULDER])
        return tau, abs(tau) / max(self.stall_nm, 1e-6)

    # ------------------------------------------------------------------ IK (v9 algorithm + relief)
    def solve_ik(
        self,
        tcp_target: np.ndarray,
        gaze_target: Optional[np.ndarray] = None,
        K: Optional[np.ndarray] = None,
        q_seed: Optional[np.ndarray] = None,
        w_gaze: float = 0.35,
        iters: int = 22,
        w_relief: Optional[float] = None,
        roll: Optional[float] = None,
        track: bool = False,
        null_budget: float = 0.012,
    ) -> Tuple[np.ndarray, float]:
        """
        Damped Least-Squares (DLS) Jacobian IK with Null-Space secondary objectives.
        - Primary Task: drive gripper TCP to `tcp_target`.
        - Null-space: keep `gaze_target` on the fixed '+' crosshair (v9) and, NEW, reduce the shoulder's
          gravity holding torque using the arm's redundancy (4 joints for a 3-D position).
        - Never returns None: always converges to the best physically reachable joint angles.
        track=True (v12, per-tick use while the arm moves): the seed is NOT re-aimed at the target (no base-yaw
        reseed) and the null-space objectives may move the joints at most `null_budget` rad per call, so they
        converge over several ticks instead of snapping the wrist in the first one.
        Returns: (q_sol_5, position_error_m)
        """
        lo, hi = self.lo, self.hi
        tgt = np.asarray(tcp_target, dtype=np.float64)
        q = (self.current_q if q_seed is None else np.asarray(q_seed, dtype=np.float64)).copy()
        relief = self.cfg.section("shoulder_relief")
        if w_relief is None:
            w_relief = float(relief.get("ik_weight", 0.02)) if relief.get("enabled", True) else 0.0

        # Smart initial yaw seed facing the target
        r_xy = float(np.hypot(tgt[0], tgt[1]))
        if r_xy > 0.04 and not track:
            tcp0, _, _ = self.fk_at(np.zeros(5))
            lat = float(tcp0[0])
            ratio = np.clip(lat / max(r_xy, abs(lat) + 1e-3), -0.95, 0.95)
            q[0] = float(np.clip(np.arctan2(tgt[0], -tgt[1]) - np.arcsin(ratio), lo[0], hi[0]))

        q[:4] = np.clip(q[:4], lo[:4], hi[:4])
        q[4] = float(self.current_q[4]) if roll is None else float(roll)  # Keep S5 stationary

        u_p, v_p = self.cfg.get("gripper_crosshair_px", [580, 360])
        tx_norm = (float(u_p) - float(K[0, 2])) / float(K[0, 0]) if K is not None else 0.0
        ty_norm = (float(v_p) - float(K[1, 2])) / float(K[1, 1]) if K is not None else 0.0
        gaze = None if gaze_target is None or w_gaze <= 0.0 else np.asarray(gaze_target, dtype=np.float64)
        mid = 0.5 * (lo[:4] + hi[:4])
        span = np.maximum(0.5 * (hi[:4] - lo[:4]), 1e-6)

        def evaluate(q4):
            """tcp, J(3x4), cost, grad(4) - all analytic."""
            qf = np.array([q4[0], q4[1], q4[2], q4[3], q[4]])
            frames = self.model.joint_frames(qf)
            J, tcp = self.model.jacobian_pos(qf, "tcp_link", cols=range(4), frames=frames)
            cost = 0.0
            grad = np.zeros(4)
            if gaze is not None:
                cam_pos, R_cam = self._cam_from_frames(frames)
                o, a = self.model.joint_axes_world(frames)
                d = gaze - cam_pos
                v = R_cam.T @ d
                vz_raw = float(v[2])
                vz = max(vz_raw, 0.04)
                ex = v[0] / vz - tx_norm
                ey = v[1] / vz - ty_norm
                cost += w_gaze * (ex * ex + ey * ey)
                for i in range(4):
                    # camera rigidly rotates about joint i: dv = R^T( -a x d - a x (cam - o) ) = -R^T (a x (g - o))
                    dv = -R_cam.T @ cross(a[i], gaze - o[i])
                    dvz = dv[2] if vz_raw > 0.04 else 0.0
                    dex = (dv[0] * vz - v[0] * dvz) / (vz * vz)
                    dey = (dv[1] * vz - v[1] * dvz) / (vz * vz)
                    grad[i] += w_gaze * 2.0 * (ex * dex + ey * dey)
            # Soft joint-centering regularization away from hard mechanical stops (v9)
            z = (q4 - mid) / span
            cost += 0.015 * float(np.sum(z * z))
            grad += 0.015 * 2.0 * z / span
            # NEW: shoulder relief (normalised gravity torque squared)
            if w_relief > 0.0:
                tau, dtau = self.model.gravity_torque_and_grad(qf, SHOULDER, self.payload_kg, frames=frames)
                s = tau / self.stall_nm
                cost += w_relief * s * s
                grad += w_relief * 2.0 * s * dtau[:4] / self.stall_nm
            return tcp, J, cost, grad

        q4 = q[:4].copy()
        damping = 1e-3
        null_used = 0.0
        for _ in range(iters):
            tcp, J, _, grad_c = evaluate(q4)
            err = tgt - tcp
            JJT = J @ J.T + (damping ** 2) * np.eye(3)
            J_pinv = J.T @ np.linalg.inv(JJT)
            dq_task = J_pinv @ err
            N = np.eye(4) - J_pinv @ J
            dq_null = -N @ grad_c
            null_norm = float(np.linalg.norm(dq_null))
            if null_norm > 0.04:
                dq_null = dq_null * (0.04 / null_norm)
                null_norm = 0.04
            if track:
                room = max(0.0, float(null_budget) - null_used)
                if null_norm > room:
                    dq_null = dq_null * (room / max(null_norm, 1e-12))
                null_used += min(null_norm, room)
            step = np.clip(dq_task + dq_null, -0.18, 0.18)
            q4 = np.clip(q4 + step, lo[:4], hi[:4])
            if float(np.linalg.norm(err)) < 1e-3 and float(np.max(np.abs(step))) < 1e-4:
                break

        # Polish: a few primary-task-only iterations remove the residual the last null-space step left behind
        if w_relief > 0.0:
            for _ in range(4):
                tcp, J, _, _ = evaluate(q4) if gaze is not None else (None, None, None, None)
                if tcp is None:
                    qf = np.array([q4[0], q4[1], q4[2], q4[3], q[4]])
                    J, tcp = self.model.jacobian_pos(qf, "tcp_link", cols=range(4))
                err = tgt - tcp
                if float(np.linalg.norm(err)) < 2e-4:
                    break
                dq = J.T @ np.linalg.solve(J @ J.T + (damping ** 2) * np.eye(3), err)
                q4 = np.clip(q4 + np.clip(dq, -0.18, 0.18), lo[:4], hi[:4])

        q_final = np.array([q4[0], q4[1], q4[2], q4[3], q[4]], dtype=np.float64)
        tcp_final = self.get_tcp_pose(q_final)
        return q_final, float(np.linalg.norm(tgt - tcp_final))

    # ------------------------------------------------------------------ v11: path-tracking IK
    def solve_ik_track(self, tcp_target: np.ndarray, q_seed: np.ndarray, roll: Optional[float] = None,
                       iters: int = 12, tol: float = 2e-4) -> Tuple[np.ndarray, float]:
        """
        Pure damped-least-squares position IK with NO secondary objectives: every step is the minimum-norm joint
        change, so consecutive solutions along a densely sampled path stay continuous (no null-space drift).
        Used when compiling Cartesian lines / curves whose orientation is left free.
        """
        lo, hi = self.lo, self.hi
        tgt = np.asarray(tcp_target, dtype=np.float64)
        q = np.asarray(q_seed, dtype=np.float64).copy()
        if roll is not None:
            q[4] = float(np.clip(roll, lo[4], hi[4]))
        lam2 = (2e-3) ** 2
        for _ in range(iters):
            J, tcp = self.model.jacobian_pos(q, "tcp_link", cols=range(4))
            err = tgt - tcp
            if float(np.linalg.norm(err)) < tol:
                break
            dq = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(3), err)
            q[:4] = np.clip(q[:4] + np.clip(dq, -0.12, 0.12), lo[:4], hi[:4])
        return q, float(np.linalg.norm(tgt - self.get_tcp_pose(q)))

    # ------------------------------------------------------------------ approach-constrained IK
    def solve_ik_approach(
        self,
        tcp_target: np.ndarray,
        elev_rad: float,
        roll: float,
        q_seed: Optional[np.ndarray] = None,
        iters: int = 60,
        tol: float = 2e-4,
    ) -> Tuple[np.ndarray, float, float]:
        """
        TCP position + approach elevation (angle below horizontal, pi/2 = straight down).

        All three pitch axes are parallel, so the approach elevation is linear in the joints:
              shoulder + elbow + wrist_pitch = elev + pi/2
        We eliminate wrist_pitch and solve the remaining 3x3 position problem with DLS. This is the
        classic "wrist-centre decoupling" of 5-DOF arms done numerically (robust to URDF offsets).
        Returns (q, position_error_m, elevation_error_rad).
        """
        lo, hi = self.lo, self.hi
        tgt = np.asarray(tcp_target, dtype=np.float64)
        sigma = float(elev_rad) + np.pi / 2
        seeds = []
        if q_seed is not None:
            seeds.append(np.asarray(q_seed, dtype=np.float64).copy())
        else:
            q_an, violation = self._planar_seed(tgt, sigma, roll, return_violation=True)
            seeds.append(q_an)
            if violation > np.radians(3.0):
                # The closed-form solution is unique on the elbow-forward branch: if it is clearly outside the
                # joint limits the pose is infeasible. Do a short refinement only to report a meaningful error.
                iters = min(iters, 8)
        best = None
        for q in seeds:
            q = q.copy()
            q[4] = float(np.clip(roll, lo[4], hi[4]))
            x = np.array([q[0], q[1], q[2]])
            lam = 2e-3
            e_hist = []
            for it in range(iters):
                qf = np.array([x[0], x[1], x[2], sigma - x[1] - x[2], q[4]])
                qf[3] = np.clip(qf[3], lo[3], hi[3])
                J, tcp = self.model.jacobian_pos(qf, "tcp_link", cols=range(4))
                err = tgt - tcp
                en = float(np.linalg.norm(err))
                if en < tol:
                    break
                e_hist.append(en)
                if it >= 6 and en > 0.7 * e_hist[-6] and en > 3e-3:
                    break  # stagnating against a joint limit -> infeasible
                wrist_unclipped = sigma - x[1] - x[2]
                wrist_deriv = J[:, 3] if lo[3] < wrist_unclipped < hi[3] else np.zeros(3)
                Jr = np.column_stack([J[:, 0], J[:, 1] - wrist_deriv, J[:, 2] - wrist_deriv])
                dx = Jr.T @ np.linalg.solve(Jr @ Jr.T + lam * lam * np.eye(3), err)
                dx = np.clip(dx, -0.25, 0.25)
                x = np.clip(x + dx, lo[:3], hi[:3])
            qf = np.array([x[0], x[1], x[2], np.clip(sigma - x[1] - x[2], lo[3], hi[3]), q[4]])
            pos_err = float(np.linalg.norm(tgt - self.get_tcp_pose(qf)))
            el_err = abs(float(qf[1] + qf[2] + qf[3]) - sigma)
            score = pos_err + 0.05 * el_err
            if best is None or score < best[0]:
                best = (score, qf, pos_err, el_err)
        return best[1], best[2], best[3]

    def _planar_geometry(self):
        """Arm-plane constants measured from the model at q = 0 (forward = -Y, up = +Z)."""
        if getattr(self, "_pg", None) is None:
            frames = self.model.joint_frames(np.zeros(5))
            o, _ = self.model.joint_axes_world(frames)
            tcp = self.model.frame(np.zeros(5), "tcp_link", frames)[:3, 3]
            S = np.array([-o[1][1], o[1][2]])
            L1 = float(np.linalg.norm(o[2] - o[1]))
            L2 = float(np.linalg.norm(o[3] - o[2]))
            d = np.array([-(tcp[1] - o[3][1]), tcp[2] - o[3][2]])   # wrist->TCP at sigma = 0
            self._pg = (S, L1, L2, d, float(tcp[0]))
        return self._pg

    def _planar_seed(self, tgt: np.ndarray, sigma: float, roll: float, return_violation: bool = False):
        """Closed-form 2-link solution in the arm plane (ignores the ~1 cm lateral offset; DLS fixes it)."""
        S, L1, L2, d, lat = self._planar_geometry()
        r_xy = float(np.hypot(tgt[0], tgt[1]))
        yaw = 0.0
        if r_xy > 0.03:
            ratio = np.clip(lat / max(r_xy, abs(lat) + 1e-3), -0.95, 0.95)
            yaw = float(np.arctan2(tgt[0], -tgt[1]) - np.arcsin(ratio))
        f_t = float(np.sqrt(max(r_xy * r_xy - lat * lat, 0.0)))
        c, s = np.cos(sigma), np.sin(sigma)
        d_rot = np.array([d[0] * c + d[1] * s, -d[0] * s + d[1] * c])
        w = np.array([f_t, tgt[2]]) - d_rot - S
        D_raw = (w @ w - L1 * L1 - L2 * L2) / (2 * L1 * L2)
        D = np.clip(D_raw, -1.0, 1.0)
        el = float(np.arccos(D))
        sh = float(np.arctan2(w[0], w[1]) - np.arctan2(L2 * np.sin(el), L1 + L2 * np.cos(el)))
        q = np.array([yaw, sh, el, sigma - sh - el, roll])
        qc = np.clip(q, self.lo, self.hi)
        if not return_violation:
            return qc
        violation = float(np.max(np.abs(q - qc))) + (1.0 if abs(D_raw) > 1.0 + 1e-6 else 0.0)
        return qc, violation

    # ------------------------------------------------------------------ calibration (v9)
    def calibrate_camera_tilt(self, normals_cam: List[np.ndarray]) -> float:
        n = np.mean(np.asarray(normals_cam, dtype=np.float64), axis=0)
        n /= np.linalg.norm(n)
        T = self._camera_link_T(self.model.joint_frames(self.current_q))
        A = T[:3, :3] @ self._cam_roll_R()
        u = A.T @ np.array([0.0, 0.0, 1.0])
        axis = cross(n, u)
        sin_a, cos_a = float(np.linalg.norm(axis)), float(np.dot(n, u))
        ang = float(np.arctan2(sin_a, cos_a))
        rv = np.zeros(3) if sin_a < 1e-9 else axis / sin_a * ang
        self.cfg["camera_tilt_corr_rotvec"] = [round(float(v), 5) for v in rv]
        return float(np.degrees(ang))

    def project_base_points(self, pts_base: List[np.ndarray], K: np.ndarray, D: np.ndarray,
                            q: Optional[np.ndarray] = None, allow_partial: bool = False) -> Optional[np.ndarray]:
        """Project base-frame points into the image using the effective (crosshair-consistent) camera."""
        q = self.current_q if q is None else q
        cam_pos, R = self.effective_camera_pose(q, K)
        pts = np.asarray(pts_base, dtype=np.float64).reshape(-1, 3)
        Rt = R.T
        pts_cam = (Rt @ (pts - cam_pos).T).T
        front = pts_cam[:, 2] > 0.01
        if not np.all(front) and not allow_partial:
            return None
        rvec, _ = cv2.Rodrigues(Rt)
        tvec = -Rt @ cam_pos
        img, _ = cv2.projectPoints(pts, rvec, tvec, K, D)
        img = img.reshape(-1, 2)
        if allow_partial:
            # the radial distortion polynomial is only valid inside the field of view: points far outside it
            # fold back into the image, so drop anything whose ideal pinhole projection is way off-screen
            z = np.where(front, pts_cam[:, 2], 1.0)
            u = K[0, 0] * pts_cam[:, 0] / z + K[0, 2]
            v = K[1, 1] * pts_cam[:, 1] / z + K[1, 2]
            w, h = 2.0 * K[0, 2], 2.0 * K[1, 2]
            inside = (u > -0.15 * w) & (u < 1.15 * w) & (v > -0.15 * h) & (v < 1.15 * h)
            img[~(front & inside)] = np.nan
        return img

    def shutdown(self):
        if HAVE_PYBULLET:
            try:
                p.disconnect()
            except Exception:
                pass
