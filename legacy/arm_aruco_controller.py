# arm_aruco_controller.py
import cv2
import numpy as np
import pybullet as p
import pybullet_data
import serial
import serial.tools.list_ports
import json
import time
import os
import copy
import collections
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple, List

# ================= CONSTANTS & PATHS =================
CAMERA_DEV = "/dev/video1"
CALIB_FILE = "./camera_calibration.npz"
URDF_PATH = "./robot_arm_calibrated.urdf"
ARM_CONFIG_JSON = "arm_calibration_config_v2.json"

SERIAL_PORT = "/dev/ttyACM0"
SERIAL_BAUD = 115200
ENABLE_SERIAL = True

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
MARKER_SIZE_M = 0.05
ARUCO_DICT_TYPE = cv2.aruco.DICT_4X4_50
TARGET_IDS = [0, 1, 2, 3]

ACTIVE_IK_JOINTS = ["base_yaw", "shoulder_pitch", "elbow_pitch", "wrist_pitch", "wrist_roll"]
SERVO_NAMES = ["S1 Base", "S2 Shoulder", "S3 Elbow", "S4 WristPitch", "S5 WristRoll", "S6 Gripper"]

US_PER_RAD = 636.61977  # 1000us per 90 deg (pi/2 rad)
SETTLE_S = 0.45

# Joint limits for S1..S5 (radians)
JOINT_LO = np.array([-1.48, -0.25, 0.10, 0.10, -1.57], dtype=np.float64)
JOINT_HI = np.array([ 1.48,  1.25, 1.57, 1.57,  1.57], dtype=np.float64)


# =====================================================
# 1. CONFIGURATION MANAGER
# =====================================================
class ArmConfig:
    DEFAULT = {
        "home_urdf_deg": [0.0, 0.0, 0.0, 0.0, 0.0],
        "scan_urdf_deg": [0.0, 0.0, 75.0, 60.0, 0.0],
        "servo_dir": [1, -1, 1, 1, -1, -1],
        "home_us": [1500, 1500, 1500, 1500, 1500, 1500],
        "min_us":  [500,  600,  500,  500,  500,  1000],
        "max_us":  [2500, 2400, 2500, 2500, 2500, 2000],
        "fixed_s5_deg": 0.0,
        "servo5_cam_mass_kg": 0.220,
        "camera_roll_deg": 270,
        "z_touch_offset_m": 0.020,
        "vision_lag_s": 0.18,
        "hover_height_m": 0.065,
        "tcp_ahead_of_camera_m": 0.12,
        "hold_duration_s": 2.5,
        "gripper_crosshair_px": [580, 360],
        "auto_detect_gripper_x": True,
        "center_px_tol": 22.0,
        "gripper_open_us": 1200,
        "gripper_closed_us": 1750,
        "camera_tilt_corr_rotvec": [-0.30243, -0.04547, 0.04547],
    }

    def __init__(self, json_path: str = ARM_CONFIG_JSON):
        self.json_path = json_path
        self.data = copy.deepcopy(self.DEFAULT)
        self.load()

    def load(self):
        if os.path.exists(self.json_path):
            try:
                with open(self.json_path, "r") as f:
                    loaded = json.load(f)
                self.data.update(loaded)
                self.data["tcp_ahead_of_camera_m"] = 0.12
                self.data["servo5_cam_mass_kg"] = 0.220
                if "hold_duration_s" not in self.data:
                    self.data["hold_duration_s"] = 2.5
                for key in ("servo_dir", "home_us", "min_us", "max_us"):
                    if len(self.data.get(key, [])) != 6:
                        self.data[key] = copy.deepcopy(self.DEFAULT[key])
                print(f"[CONFIG] Loaded '{self.json_path}' | dirs={self.data['servo_dir']} | "
                      f"offset=12cm | hold={self.data['hold_duration_s']}s")
            except Exception as e:
                print(f"[CONFIG WARNING] Failed to read {self.json_path}: {e}")
        self.save()

    def save(self):
        with open(self.json_path, "w") as f:
            json.dump(self.data, f, indent=2)

    def __getitem__(self, key):
        return self.data[key]

    def __setitem__(self, key, value):
        self.data[key] = value

    def get(self, key, default=None):
        return self.data.get(key, default)


# =====================================================
# 2. HARDWARE SERIAL BRIDGE
# =====================================================
class ESP32ServoBridge:
    def __init__(self, preferred_port: str, baud: int, enabled: bool = True):
        self.ser = None
        self.last_tx_us = None
        self.last_tx_time = 0.0
        self.min_packet_interval_s = 0.030  # ~33 Hz smooth streaming
        self.esp32_status = "DISCONNECTED"

        if not enabled:
            return

        candidates = [preferred_port]
        for port_info in serial.tools.list_ports.comports():
            if ("ACM" in port_info.device or "USB" in port_info.device) and port_info.device not in candidates:
                candidates.append(port_info.device)

        for port in candidates:
            if not os.path.exists(port):
                continue
            try:
                self.ser = serial.Serial(port, baud, timeout=0.05, write_timeout=0.05)
                self.ser.dtr = True
                self.ser.rts = False
                time.sleep(1.2)
                self.ser.reset_input_buffer()
                self.ser.reset_output_buffer()

                self.ser.write(b"PING\n")
                self.ser.flush()
                time.sleep(0.15)
                resp = ""
                while self.ser.in_waiting > 0:
                    resp = self.ser.readline().decode("ascii", errors="ignore").strip()
                self.esp32_status = resp if resp else f"OPEN ({port})"
                print(f"[SERIAL CONNECTED] Port: {port} | Status: {self.esp32_status}")
                break
            except Exception as e:
                print(f"[SERIAL WARNING] Could not open {port}: {e}")
                self.ser = None

        if self.ser is None:
            print("[SERIAL ERROR] No ESP32 port found! Check USB cable & permissions.")

    def read_feedback(self):
        if self.ser is None or not self.ser.is_open:
            return
        try:
            while self.ser.in_waiting > 0:
                line = self.ser.readline().decode("ascii", errors="ignore").strip()
                if line:
                    self.esp32_status = line
        except Exception:
            pass

    def send_us(self, us_six: List[int], move_time_ms: int = 40, force: bool = False):
        if self.ser is None or not self.ser.is_open:
            return

        self.read_feedback()
        now = time.time()
        us_int = [int(u) for u in us_six]

        if not force and self.last_tx_us is not None:
            max_diff = max(abs(a - b) for a, b in zip(us_int, self.last_tx_us))
            if max_diff < 2:
                return
            if (now - self.last_tx_time) < self.min_packet_interval_s:
                return

        cmd = f"P:{','.join(str(u) for u in us_int)},T:{int(move_time_ms)}\n"
        try:
            self.ser.write(cmd.encode("ascii"))
            self.ser.flush()
            self.last_tx_us = us_int
            self.last_tx_time = now
        except Exception as e:
            print(f"[SERIAL TX ERROR] {e}")
        self.read_feedback()


# =====================================================
# 3. MODERN KINEMATICS ENGINE (DLS + NULL-SPACE GAZE)
# =====================================================
class KinematicsEngine:
    """
    Encapsulates PyBullet URDF kinematics, 220g S5+Camera mass, stationary camera frame
    (invariant to S5 roll), and a modern Damped Least-Squares (DLS) Jacobian IK solver
    with secondary Null-Space Gaze alignment.
    """
    def __init__(self, urdf_path: str, cfg: ArmConfig):
        self.cfg = cfg
        s5_rad = np.radians(float(self.cfg.get("fixed_s5_deg", 0.0)))
        self.home_q = np.array([0.0, 0.0, 0.0, 0.0, s5_rad], dtype=np.float64)
        self.scan_q = np.radians(np.array(self.cfg["scan_urdf_deg"], dtype=np.float64))
        self.scan_q[4] = s5_rad

        p.connect(p.GUI)
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.loadURDF("plane.urdf")

        self.robot_id = p.loadURDF(
            urdf_path, [0, 0, 0], useFixedBase=True,
            flags=p.URDF_USE_SELF_COLLISION_EXCLUDE_ALL_PARENTS
        )

        self.joint_name_to_idx = {}
        self.link_name_to_idx = {}
        for i in range(p.getNumJoints(self.robot_id)):
            info = p.getJointInfo(self.robot_id, i)
            self.joint_name_to_idx[info[1].decode("utf-8")] = i
            self.link_name_to_idx[info[12].decode("utf-8")] = i

        self.tcp_idx = self.link_name_to_idx["tcp_link"]
        self.cam_idx = self.link_name_to_idx["camera_link"]

        # Model the 220g weight of Servo 5 + Camera
        s5_mass = float(self.cfg.get("servo5_cam_mass_kg", 0.220))
        if "wrist_roll" in self.joint_name_to_idx:
            p.changeDynamics(self.robot_id, self.joint_name_to_idx["wrist_roll"], mass=s5_mass)

        self.current_q = self.home_q.copy()
        self.gripper_us = 1500
        self.last_sent_us = [1500] * 6
        self._last_synced_q = None
        self.last_change_t = time.time()
        self.pose_version = 0
        self.q_hist = collections.deque(maxlen=400)

        self.cam_axis_shift_m = 0.0
        self.sync_pybullet(self.current_q)

        # Shift virtual camera along its sight axis so TCP is exactly 12.0 cm ahead
        tcp0, cam0, R0 = self.fk_at(self.current_q)
        model_ahead = float((tcp0 - cam0) @ R0[:, 2])
        want_ahead = float(self.cfg.get("tcp_ahead_of_camera_m", 0.12))
        self.cam_axis_shift_m = model_ahead - want_ahead
        print(f"[KINEMATICS] Camera-to-Gripper offset locked to {want_ahead*100:.1f} cm "
              f"(shifted {self.cam_axis_shift_m*100:+.1f} cm along optical axis).")

    def is_settled(self) -> bool:
        return (time.time() - self.last_change_t) > SETTLE_S

    def sync_pybullet(self, q_urdf: np.ndarray):
        q_now = np.asarray(q_urdf, dtype=np.float64)
        if self._last_synced_q is None or float(np.max(np.abs(q_now - self._last_synced_q))) > 1e-4:
            self._last_synced_q = q_now.copy()
            self.last_change_t = time.time()
            self.pose_version += 1
            self.q_hist.append((self.last_change_t, q_now.copy()))
        for idx, j_name in enumerate(ACTIVE_IK_JOINTS):
            j_idx = self.joint_name_to_idx[j_name]
            p.resetJointState(self.robot_id, j_idx, float(q_now[idx]))
            p.setJointMotorControl2(
                self.robot_id, j_idx, p.POSITION_CONTROL,
                targetPosition=float(q_now[idx]), force=1.5
            )
        p.stepSimulation()

    def urdf_rad_to_us(self, q_urdf: np.ndarray) -> List[int]:
        us_out = [1500] * 6
        for i in range(5):
            us = self.cfg["home_us"][i] + self.cfg["servo_dir"][i] * float(q_urdf[i]) * US_PER_RAD
            us_out[i] = int(np.clip(us, self.cfg["min_us"][i], self.cfg["max_us"][i]))
        us_out[5] = int(np.clip(self.gripper_us, self.cfg["min_us"][5], self.cfg["max_us"][5]))
        return us_out

    def cam_tilt_corr_R(self) -> np.ndarray:
        rv = np.asarray(self.cfg.get("camera_tilt_corr_rotvec", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3, 1)
        return cv2.Rodrigues(rv)[0]

    def get_cam_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Evaluates camera pose in base frame with wrist_roll=0 so S5 rotation never rotates the camera.
        """
        wr_idx = self.joint_name_to_idx["wrist_roll"]
        saved_wr = p.getJointState(self.robot_id, wr_idx)[0]
        if abs(saved_wr) > 1e-6:
            p.resetJointState(self.robot_id, wr_idx, 0.0)
        state = p.getLinkState(self.robot_id, self.cam_idx, computeForwardKinematics=True)
        if abs(saved_wr) > 1e-6:
            p.resetJointState(self.robot_id, wr_idx, saved_wr)

        R_cam = np.array(p.getMatrixFromQuaternion(state[5]), dtype=np.float64).reshape(3, 3)
        roll = np.radians(float(self.cfg.get("camera_roll_deg", 270)))
        c, s = np.cos(roll), np.sin(roll)
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        pos = np.array(state[4], dtype=np.float64) + R_cam[:, 2] * self.cam_axis_shift_m
        return pos, R_cam @ Rz @ self.cam_tilt_corr_R()

    def get_tcp_pose(self) -> np.ndarray:
        state = p.getLinkState(self.robot_id, self.tcp_idx, computeForwardKinematics=True)
        return np.array(state[4], dtype=np.float64)

    def fk_at(self, q5: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (tcp_pos, cam_pos, R_cam) for any joint vector q5 without disturbing the displayed sim."""
        for idx, j_name in enumerate(ACTIVE_IK_JOINTS):
            p.resetJointState(self.robot_id, self.joint_name_to_idx[j_name], float(q5[idx]))
        tcp = self.get_tcp_pose()
        cam_pos, R_cam = self.get_cam_pose()
        if self._last_synced_q is not None:
            for idx, j_name in enumerate(ACTIVE_IK_JOINTS):
                p.resetJointState(self.robot_id, self.joint_name_to_idx[j_name], float(self._last_synced_q[idx]))
        return tcp, cam_pos, R_cam

    def q_at_time(self, t: float) -> np.ndarray:
        q = self.current_q
        for t_i, q_i in reversed(self.q_hist):
            if t_i <= t:
                return q_i.copy()
            q = q_i
        return q.copy()

    def get_crosshair_ray_cam(self, K: np.ndarray) -> np.ndarray:
        """Unit ray in the camera frame passing through the fixed '+' crosshair pixel."""
        u_p, v_p = self.cfg.get("gripper_crosshair_px", [580, 360])
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        ray = np.array([(float(u_p) - cx) / fx, (float(v_p) - cy) / fy, 1.0], dtype=np.float64)
        return ray / np.linalg.norm(ray)

    def get_gripper_in_cam_frame(self, K: np.ndarray) -> np.ndarray:
        """3D coordinates of the gripper tip in the camera frame at Z = 12 cm."""
        u_p, v_p = self.cfg.get("gripper_crosshair_px", [580, 360])
        z_g = float(self.cfg.get("tcp_ahead_of_camera_m", 0.12))
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        return np.array([z_g * (float(u_p) - cx) / fx, z_g * (float(v_p) - cy) / fy, z_g], dtype=np.float64)

    def solve_ik(
        self,
        tcp_target: np.ndarray,
        gaze_target: Optional[np.ndarray] = None,
        K: Optional[np.ndarray] = None,
        q_seed: Optional[np.ndarray] = None,
        w_gaze: float = 0.35,
        iters: int = 22
    ) -> Tuple[np.ndarray, float]:
        """
        Modern Damped Least-Squares (DLS) Jacobian IK with Null-Space Gaze Alignment.
        - Primary Task: Drive gripper TCP to `tcp_target`.
        - Secondary Null-Space Task: Pitch the wrist/elbow/shoulder so `gaze_target` stays aligned
          with the fixed '+' crosshair ray in the camera image!
        - Never returns None: always converges to the best physically reachable joint angles.
        Returns: (q_sol_5, position_error_m)
        """
        tgt = np.asarray(tcp_target, dtype=np.float64)
        q = (self.current_q if q_seed is None else np.asarray(q_seed, dtype=np.float64)).copy()

        # Smart initial yaw seed facing the target
        r_xy = float(np.hypot(tgt[0], tgt[1]))
        if r_xy > 0.04:
            tcp0, _, _ = self.fk_at(np.zeros(5))
            lat = float(tcp0[0])
            ratio = np.clip(lat / max(r_xy, abs(lat) + 1e-3), -0.95, 0.95)
            q[0] = float(np.clip(np.arctan2(tgt[0], -tgt[1]) - np.arcsin(ratio), JOINT_LO[0], JOINT_HI[0]))

        q[:4] = np.clip(q[:4], JOINT_LO[:4], JOINT_HI[:4])
        q[4] = float(self.current_q[4])  # Keep S5 stationary

        u_p, v_p = self.cfg.get("gripper_crosshair_px", [580, 360])
        tx_norm = (float(u_p) - float(K[0, 2])) / float(K[0, 0]) if K is not None else 0.0
        ty_norm = (float(v_p) - float(K[1, 2])) / float(K[1, 1]) if K is not None else 0.0

        def eval_state(q4_vec):
            q_full = np.array([q4_vec[0], q4_vec[1], q4_vec[2], q4_vec[3], q[4]], dtype=np.float64)
            tcp, cam_pos, R_cam = self.fk_at(q_full)
            gaze_cost = 0.0
            if gaze_target is not None and w_gaze > 0.0:
                v_cam = R_cam.T @ (np.asarray(gaze_target, dtype=np.float64) - cam_pos)
                vz = max(float(v_cam[2]), 0.04)
                ex = (v_cam[0] / vz) - tx_norm
                ey = (v_cam[1] / vz) - ty_norm
                gaze_cost = w_gaze * (ex * ex + ey * ey)
            # Soft joint-centering regularization away from hard mechanical stops
            mid = 0.5 * (JOINT_LO[:4] + JOINT_HI[:4])
            span = 0.5 * (JOINT_HI[:4] - JOINT_LO[:4])
            reg_cost = 0.015 * float(np.sum(((q4_vec - mid) / span) ** 2))
            return tcp, gaze_cost + reg_cost

        q4 = q[:4].copy()
        h = 1e-4
        damping = 1e-3

        for _ in range(iters):
            tcp, c0 = eval_state(q4)
            err = tgt - tcp
            J = np.zeros((3, 4), dtype=np.float64)
            grad_c = np.zeros(4, dtype=np.float64)

            for i in range(4):
                dq = q4.copy()
                dq[i] += h
                tcp_i, c_i = eval_state(dq)
                J[:, i] = (tcp_i - tcp) / h
                grad_c[i] = (c_i - c0) / h

            # Damped Least-Squares pseudo-inverse
            JJT = J @ J.T + (damping ** 2) * np.eye(3)
            J_pinv = J.T @ np.linalg.inv(JJT)

            # Primary task step (TCP position) + Secondary null-space step (keep marker on '+' crosshair)
            dq_task = J_pinv @ err
            N = np.eye(4) - J_pinv @ J
            dq_null = -N @ grad_c
            null_norm = float(np.linalg.norm(dq_null))
            if null_norm > 0.04:
                dq_null = dq_null * (0.04 / null_norm)

            step = np.clip(dq_task + dq_null, -0.18, 0.18)
            q4 = np.clip(q4 + step, JOINT_LO[:4], JOINT_HI[:4])

            if float(np.linalg.norm(err)) < 1e-3 and float(np.max(np.abs(step))) < 1e-4:
                break

        q_final = np.array([q4[0], q4[1], q4[2], q4[3], q[4]], dtype=np.float64)
        tcp_final, _, _ = self.fk_at(q_final)
        pos_err = float(np.linalg.norm(tgt - tcp_final))
        return q_final, pos_err

    def calibrate_camera_tilt(self, normals_cam: List[np.ndarray]) -> float:
        n = np.mean(np.asarray(normals_cam, dtype=np.float64), axis=0)
        n /= np.linalg.norm(n)

        wr_idx = self.joint_name_to_idx["wrist_roll"]
        saved_wr = p.getJointState(self.robot_id, wr_idx)[0]
        p.resetJointState(self.robot_id, wr_idx, 0.0)
        state = p.getLinkState(self.robot_id, self.cam_idx, computeForwardKinematics=True)
        p.resetJointState(self.robot_id, wr_idx, saved_wr)

        R_cam = np.array(p.getMatrixFromQuaternion(state[5]), dtype=np.float64).reshape(3, 3)
        roll = np.radians(float(self.cfg.get("camera_roll_deg", 270)))
        c, s_ = np.cos(roll), np.sin(roll)
        A = R_cam @ np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
        u = A.T @ np.array([0.0, 0.0, 1.0])
        axis = np.cross(n, u)
        sin_a, cos_a = float(np.linalg.norm(axis)), float(np.dot(n, u))
        ang = float(np.arctan2(sin_a, cos_a))
        rv = np.zeros(3) if sin_a < 1e-9 else axis / sin_a * ang
        self.cfg["camera_tilt_corr_rotvec"] = [round(float(v), 5) for v in rv]
        return float(np.degrees(ang))

    def project_base_points(self, pts_base: List[np.ndarray], K: np.ndarray, D: np.ndarray) -> Optional[np.ndarray]:
        cam_pos, R = self.get_cam_pose()
        Rt = R.T
        pts_cam = (Rt @ (np.asarray(pts_base, dtype=np.float64) - cam_pos).T).T
        if np.any(pts_cam[:, 2] <= 0.01):
            return None
        rvec, _ = cv2.Rodrigues(Rt)
        tvec = -Rt @ cam_pos
        img, _ = cv2.projectPoints(np.asarray(pts_base, dtype=np.float64), rvec, tvec, K, D)
        return img.reshape(-1, 2)


# =====================================================
# 4. VISION SYSTEM & 4-ARUCO WORKSPACE ROI MANAGER
# =====================================================
@dataclass
class MarkerObservation:
    marker_id: int
    corners_2d: np.ndarray
    center_2d: np.ndarray
    tvec_cam: np.ndarray
    normal_cam: np.ndarray
    base_xyz: np.ndarray
    delta_from_gripper_cam: np.ndarray
    is_cleanly_visible: bool
    timestamp: float


class WorkspaceROI:
    """
    Manages the 4-ArUco enclosed area (IDs 0, 1, 2, 3) and provides a direct mapping
    from any 2D pixel inside the warped ROI to 3D Robot Base (X, Y, Z) coordinates
    for future object detection and pick-and-place.
    """
    def __init__(self, target_ids: List[int] = TARGET_IDS):
        self.target_ids = target_ids
        self.homography_img_to_base: Optional[np.ndarray] = None
        self.ordered_px: Optional[np.ndarray] = None
        self.ordered_base_xyz: Optional[np.ndarray] = None
        self.centroid_base_cm: Optional[np.ndarray] = None
        self.area_cm2: float = 0.0

    def update(self, registry: Dict[int, MarkerObservation], now: float) -> bool:
        active = [registry[m] for m in self.target_ids if m in registry and (now - registry[m].timestamp) < 2.5]
        if len(active) < 4:
            return False

        pts_2d = np.array([m.center_2d for m in active], dtype=np.float32)
        base_pts = np.array([m.base_xyz for m in active], dtype=np.float32)

        centroid = np.mean(pts_2d, axis=0)
        angles = np.arctan2(pts_2d[:, 1] - centroid[1], pts_2d[:, 0] - centroid[0])
        cw_idx = np.argsort(angles)
        ordered_2d = pts_2d[cw_idx]
        tl_pos = int(np.argmin(ordered_2d[:, 0] + ordered_2d[:, 1]))
        final_idx = np.roll(cw_idx, -tl_pos)

        self.ordered_px = pts_2d[final_idx]
        self.ordered_base_xyz = base_pts[final_idx]
        self.centroid_base_cm = np.mean(self.ordered_base_xyz, axis=0) * 100.0

        p0, p1, p2, p3 = self.ordered_base_xyz
        a1 = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0))
        a2 = 0.5 * np.linalg.norm(np.cross(p2 - p0, p3 - p0))
        self.area_cm2 = float((a1 + a2) * 10000.0)

        # Compute planar homography from camera image (u, v) -> robot base table (X, Y)
        self.homography_img_to_base, _ = cv2.findHomography(
            self.ordered_px, self.ordered_base_xyz[:, :2]
        )
        return True

    def pixel_to_base_xyz(self, u: float, v: float, table_z_m: float = 0.015) -> Optional[np.ndarray]:
        """Converts any object's pixel center (u, v) inside the 4-ArUco area to Robot Base (X, Y, Z)."""
        if self.homography_img_to_base is None:
            return None
        pt = np.array([[[float(u), float(v)]]], dtype=np.float32)
        xy = cv2.perspectiveTransform(pt, self.homography_img_to_base)[0, 0]
        return np.array([float(xy[0]), float(xy[1]), float(table_z_m)], dtype=np.float64)


class VisionSystem:
    def __init__(self, dev_path: str, calib_path: str, width: int, height: int, cfg: ArmConfig):
        self.cfg = cfg
        self.width = width
        self.height = height
        self.K, self.D = self._load_calibration(calib_path, width, height)

        self.cap = cv2.VideoCapture(dev_path, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            print(f"[VISION WARNING] Could not open {dev_path}, falling back to index 0...")
            self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_TYPE)
        aruco_params = cv2.aruco.DetectorParameters()
        aruco_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        # Relax border bits & min perimeter so slightly angled/close markers still decode reliably
        aruco_params.minMarkerPerimeterRate = 0.02
        aruco_params.polygonalApproxAccuracyRate = 0.05
        self.detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

        half_s = MARKER_SIZE_M / 2.0
        self.obj_pts = np.array([
            [-half_s,  half_s, 0],
            [ half_s,  half_s, 0],
            [ half_s, -half_s, 0],
            [-half_s, -half_s, 0]
        ], dtype=np.float32)

        # Persistent registry of detected markers (prevents single-frame flicker click misses)
        self.registry: Dict[int, MarkerObservation] = {}
        self.visible_this_frame: Dict[int, MarkerObservation] = {}
        self.workspace_roi = WorkspaceROI(TARGET_IDS)
        self.last_jaw_TopY = int(height * 0.85)

    @staticmethod
    def _load_calibration(npz_path: str, width: int, height: int) -> Tuple[np.ndarray, np.ndarray]:
        if not os.path.exists(npz_path):
            K = np.array([[1000.0, 0.0, width / 2.0],
                          [0.0, 1000.0, height / 2.0],
                          [0.0, 0.0, 1.0]], dtype=np.float32)
            return K, np.zeros((5, 1), dtype=np.float32)
        data = np.load(npz_path)
        files = data.files
        k_keys = ['mtx', 'camera_matrix', 'K', 'camMatrix', 'intrinsic_matrix']
        d_keys = ['dist', 'dist_coeffs', 'D', 'distCoeffs', 'distortion_coefficients']
        K = next((data[k] for k in k_keys if k in files), data[files[0]]).astype(np.float32)
        D = next((data[d] for d in d_keys if d in files), data[files[1]]).astype(np.float32)
        return K, D

    def detect_gripper_jaws(self, gray_frame: np.ndarray) -> Optional[Tuple[int, int, Tuple[int, int, int, int]]]:
        h, w = gray_frame.shape[:2]
        y0, y1 = int(h * 0.80), h
        x0, x1 = int(w * 0.25), int(w * 0.75)
        roi = gray_frame[y0:y1, x0:x1]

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

    def _is_marker_cleanly_visible(self, corners_2d: np.ndarray, z_cam: float) -> bool:
        """
        Returns True only if all 4 corners of the ArUco marker are safely inside the camera frame
        (at least 35 px from borders and above the gripper jaws) so border cutoff never corrupts PnP.
        """
        margin = 35.0
        jaw_limit_y = min(float(self.last_jaw_TopY) - 18.0, float(self.height) - margin)
        xs, ys = corners_2d[:, 0], corners_2d[:, 1]
        if np.any(xs < margin) or np.any(xs > (self.width - margin)):
            return False
        if np.any(ys < margin) or np.any(ys > jaw_limit_y):
            return False
        if z_cam < 0.145:  # Closer than 14.5 cm (2.5 cm from gripper tip), lock target & don't re-solve PnP
            return False
        return True

    def process_frame(
        self,
        kin: KinematicsEngine,
        z_floor_m: float,
        lock_table_z: bool
    ) -> Tuple[bool, np.ndarray]:
        ret, frame = self.cap.read()
        t_frame = time.time()
        self.visible_this_frame.clear()

        if not ret or frame is None:
            display = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            cv2.putText(display, f"CAMERA ({CAMERA_DEV}) NO FRAME - CONTROLS ACTIVE",
                        (30, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            return False, display

        display = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 1. Detect physical gripper jaws at bottom of frame
        jaw_info = self.detect_gripper_jaws(gray)
        u_plus, v_plus = self.cfg.get("gripper_crosshair_px", [580, 360])
        if jaw_info is not None:
            u_jaw, v_jaw, (bx, by, bw, bh) = jaw_info
            if self.cfg.get("auto_detect_gripper_x", True):
                u_plus = int(0.88 * u_plus + 0.12 * u_jaw)
                self.cfg["gripper_crosshair_px"][0] = u_plus
            cv2.rectangle(display, (bx, by), (bx + bw, by + bh), (255, 200, 0), 2)
            cv2.line(display, (u_plus, v_jaw), (u_plus, v_plus), (0, 180, 0), 1, cv2.LINE_AA)
            cv2.putText(display, "GRIPPER JAWS (12cm)", (bx - 10, by - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 200, 0), 2)

        # 2. Detect ArUco markers
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is not None:
            q_delayed = kin.q_at_time(t_frame - float(self.cfg.get("vision_lag_s", 0.18)))
            tcp_del, _, R_cam_del = kin.fk_at(q_delayed)
            p_grip_cam = kin.get_gripper_in_cam_frame(self.K)

            cv2.aruco.drawDetectedMarkers(display, corners, ids)
            for i, m_id in enumerate(ids.flatten()):
                m_id = int(m_id)
                m_corners = corners[i][0]
                center_2d = np.mean(m_corners, axis=0)
                ok, rvec, tvec = cv2.solvePnP(
                    self.obj_pts, m_corners, self.K, self.D, flags=cv2.SOLVEPNP_IPPE_SQUARE
                )
                if not ok:
                    continue

                tvec_m = tvec.flatten().astype(np.float64)
                cv2.drawFrameAxes(display, self.K, self.D, rvec, tvec, 0.03)

                if m_id in TARGET_IDS:
                    clean = self._is_marker_cleanly_visible(m_corners, float(tvec_m[2]))
                    delta_cam = tvec_m - p_grip_cam
                    pt_raw = tcp_del + R_cam_del @ delta_cam
                    if lock_table_z:
                        pt_raw[2] = z_floor_m
                    else:
                        pt_raw[2] = max(z_floor_m, float(pt_raw[2]))

                    # Smoothly filter 3D marker base coordinate only when borders are not cut off
                    prev_obs = self.registry.get(m_id)
                    if prev_obs is not None and not clean:
                        # Border is near cutoff/jaws: keep the trusted 3D base coordinate locked!
                        pt_filtered = prev_obs.base_xyz.copy()
                    elif prev_obs is not None and (t_frame - prev_obs.timestamp) < 1.5:
                        alpha = 0.35 if kin.is_settled() else 0.18
                        pt_filtered = (1.0 - alpha) * prev_obs.base_xyz + alpha * pt_raw
                    else:
                        pt_filtered = pt_raw

                    n_cam = cv2.Rodrigues(rvec)[0][:, 2]
                    obs = MarkerObservation(
                        marker_id=m_id,
                        corners_2d=m_corners,
                        center_2d=center_2d,
                        tvec_cam=tvec_m,
                        normal_cam=n_cam,
                        base_xyz=pt_filtered,
                        delta_from_gripper_cam=delta_cam,
                        is_cleanly_visible=clean,
                        timestamp=t_frame
                    )
                    self.visible_this_frame[m_id] = obs
                    self.registry[m_id] = obs

                    mc_pt = (int(center_2d[0]), int(center_2d[1]))
                    cv2.arrowedLine(display, (u_plus, v_plus), mc_pt, (0, 255, 255), 2, tipLength=0.15)

                    status_tag = "LOCKED" if not clean else "TRACK"
                    col = (0, 255, 128) if clean else (0, 165, 255)
                    cv2.putText(
                        display,
                        f"ID:{m_id}[{status_tag}] Z:{tvec_m[2]*100:.1f}cm "
                        f"Base:({pt_filtered[0]*100:.1f},{pt_filtered[1]*100:.1f})cm",
                        (int(m_corners[0][0]) - 15, int(m_corners[0][1]) - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 2
                    )

        # 3. Update 4-ArUco Workspace ROI if all 4 markers have been registered
        if self.workspace_roi.update(self.registry, t_frame):
            poly = self.workspace_roi.ordered_px.astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(display, [poly], True, (0, 255, 0), 2)
            c_px = np.mean(self.workspace_roi.ordered_px, axis=0).astype(int)
            c_cm = self.workspace_roi.centroid_base_cm
            cv2.putText(
                display,
                f"4-Marker Workspace: ({c_cm[0]:.1f},{c_cm[1]:.1f})cm | {self.workspace_roi.area_cm2:.1f}cm^2",
                (c_px[0] - 150, c_px[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2
            )

        # 4. Draw Stationary '+' Crosshair
        cv2.drawMarker(display, (u_plus, v_plus), (0, 255, 0), cv2.MARKER_CROSS, 44, 3)
        cv2.circle(display, (u_plus, v_plus), int(self.cfg.get("center_px_tol", 22)), (0, 255, 0), 2)
        cv2.putText(display, "FIXED GRIPPER '+'", (u_plus + 28, v_plus - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 255, 0), 2)

        return True, display

    def find_clicked_marker(self, x: int, y: int, now: float) -> Optional[int]:
        """Matches user mouse click against both current frame and recent 3.0s registry."""
        click_pt = np.array([float(x), float(y)])
        best_id, best_dist = None, 75.0
        for m_id, obs in self.registry.items():
            if (now - obs.timestamp) <= 3.0:
                d = float(np.linalg.norm(click_pt - obs.center_2d))
                if d < best_dist:
                    best_dist = d
                    best_id = m_id
        return best_id


# =====================================================
# 5. NON-BLOCKING TRAJECTORY & ACTION STATE MACHINE
# =====================================================
class TrajectoryController:
    """
    Non-blocking 50 Hz Trajectory & Visual Servoing Controller.
    Executes smooth Task-Space Optical-Ray trajectories without freezing the GUI:
      - ALIGN_AND_DESCEND: Moves gripper along the camera sight-line to the marker while keeping
        the marker centered on the '+' crosshair until touch.
      - HOLD_ON_MARKER: Presses and holds on the marker for 2.5 seconds (configurable 2-3s).
      - RETRACT_ALONG_GAZE: Smoothly lifts back up along the exact same sight-line trajectory
        so the ArUco marker remains centered in frame all the way up.
    """
    IDLE = "IDLE"
    JOINT_MOVE = "JOINT_MOVE"
    ALIGN_AND_DESCEND = "ALIGN_AND_DESCEND"
    HOLD_ON_MARKER = "HOLD_ON_MARKER"
    RETRACT_ALONG_GAZE = "RETRACT_ALONG_GAZE"

    def __init__(self, kin: KinematicsEngine, vision: VisionSystem, bridge: ESP32ServoBridge, cfg: ArmConfig):
        self.kin = kin
        self.vision = vision
        self.bridge = bridge
        self.cfg = cfg

        self.state = self.IDLE
        self.active_marker_id: Optional[int] = None
        self.visited_ids = set()

        # Trajectory interpolation variables
        self.t_phase_start = 0.0
        self.phase_duration = 1.0
        self.q_start = kin.current_q.copy()
        self.q_goal = kin.current_q.copy()

        self.start_tcp = np.zeros(3)
        self.hover_tcp = np.zeros(3)
        self.touch_tcp = np.zeros(3)
        self.locked_marker_xyz = np.zeros(3)
        self.retreat_tcp = np.zeros(3)
        self.status_message = "READY"

    def is_busy(self) -> bool:
        return self.state != self.IDLE

    def abort(self):
        self.state = self.IDLE
        self.active_marker_id = None
        self.status_message = "ABORTED -> IDLE"

    def start_joint_move(self, target_q: np.ndarray, duration_s: float, speed_scale: float, label: str = "MOVING"):
        self.state = self.JOINT_MOVE
        self.q_start = self.kin.current_q.copy()
        self.q_goal = np.asarray(target_q, dtype=np.float64).copy()
        self.t_phase_start = time.time()
        self.phase_duration = max(0.35, float(duration_s) / max(0.1, float(speed_scale)))
        self.status_message = label

    def start_marker_touch(
        self,
        marker_id: int,
        z_floor_m: float,
        z_offset_m: float,
        speed_scale: float
    ) -> bool:
        obs = self.vision.registry.get(marker_id)
        if obs is None:
            self.status_message = f"MARKER ID:{marker_id} NOT IN REGISTRY YET! Move to Scan Pose first."
            print(f"[CONTROLLER] {self.status_message}")
            return False

        self.active_marker_id = marker_id
        self.locked_marker_xyz = obs.base_xyz.copy()

        # Compute current TCP, camera pose, and sight-line approach waypoints
        self.start_tcp, cam_pos, R_cam = self.kin.fk_at(self.kin.current_q)
        z_touch = max(z_floor_m, float(self.locked_marker_xyz[2])) + z_offset_m
        hover_h = float(self.cfg.get("hover_height_m", 0.065))

        # Sight-line vector from camera to marker so the marker stays centered on '+' during descent
        ray_to_marker = self.locked_marker_xyz - cam_pos
        ray_norm = float(np.linalg.norm(ray_to_marker))
        ray_unit = ray_to_marker / max(ray_norm, 1e-4)

        self.touch_tcp = np.array([self.locked_marker_xyz[0], self.locked_marker_xyz[1], z_touch], dtype=np.float64)
        # Hover point lies directly back along the camera sight-line ray + vertical clearance
        self.hover_tcp = self.touch_tcp - 0.50 * hover_h * ray_unit + np.array([0.0, 0.0, 0.65 * hover_h])
        self.retreat_tcp = self.start_tcp.copy()

        self.t_phase_start = time.time()
        self.phase_duration = max(0.9, 2.2 / max(0.1, float(speed_scale)))
        self.state = self.ALIGN_AND_DESCEND
        self.status_message = f"DESCENDING TO MARKER ID:{marker_id} (KEEPING '+' CENTERED)"
        print(f"[ACTION] Started smooth sight-line approach to Marker ID:{marker_id} at "
              f"({self.touch_tcp[0]*100:.1f}, {self.touch_tcp[1]*100:.1f}, Z={self.touch_tcp[2]*100:.1f}) cm")
        return True

    def update(self, z_floor_m: float, z_offset_m: float, speed_scale: float) -> bool:
        """
        Called every control loop tick (50 Hz). Returns True when a state transition completes.
        """
        now = time.time()

        if self.state == self.IDLE:
            return False

        # 1. Smooth Joint-Space Move (used for Home / Scan Pose)
        if self.state == self.JOINT_MOVE:
            alpha = min(1.0, (now - self.t_phase_start) / self.phase_duration)
            s = 0.5 * (1.0 - np.cos(np.pi * alpha))
            q_cmd = self.q_start + s * (self.q_goal - self.q_start)
            self._apply_q(q_cmd, force=(alpha >= 1.0))
            if alpha >= 1.0:
                self.state = self.IDLE
                self.status_message = "READY"
                return True
            return False

        # 2. Continuous Optical-Ray Descent (keeps marker centered on '+' until touch)
        if self.state == self.ALIGN_AND_DESCEND:
            # Continuously refine target ONLY while marker borders are cleanly inside the frame
            obs = self.vision.visible_this_frame.get(self.active_marker_id)
            if obs is not None and obs.is_cleanly_visible:
                self.locked_marker_xyz = 0.85 * self.locked_marker_xyz + 0.15 * obs.base_xyz
                z_touch = max(z_floor_m, float(self.locked_marker_xyz[2])) + z_offset_m
                self.touch_tcp[0] = self.locked_marker_xyz[0]
                self.touch_tcp[1] = self.locked_marker_xyz[1]
                self.touch_tcp[2] = z_touch

            alpha = min(1.0, (now - self.t_phase_start) / self.phase_duration)
            s = 0.5 * (1.0 - np.cos(np.pi * alpha))

            # Two-segment C1 Bézier spline in Cartesian task space: Start -> Sight-line Hover -> Touch
            if s < 0.65:
                u = s / 0.65
                tcp_des = (1.0 - u) * self.start_tcp + u * self.hover_tcp
                w_gaze = 0.50  # Strong gaze centering during approach
            else:
                u = (s - 0.65) / 0.35
                tcp_des = (1.0 - u) * self.hover_tcp + u * self.touch_tcp
                w_gaze = 0.30 * (1.0 - u)  # Smoothly relax gaze weight on final press

            q_cmd, pos_err = self.kin.solve_ik(
                tcp_target=tcp_des,
                gaze_target=self.locked_marker_xyz,
                K=self.vision.K,
                q_seed=self.kin.current_q,
                w_gaze=w_gaze,
                iters=18
            )
            self._apply_q(q_cmd, force=(alpha >= 1.0))

            if alpha >= 1.0:
                self.state = self.HOLD_ON_MARKER
                self.t_phase_start = now
                self.phase_duration = float(self.cfg.get("hold_duration_s", 2.5))
                self.status_message = f"TOUCHED ID:{self.active_marker_id}! HOLDING FOR {self.phase_duration:.1f}s..."
                print(f"[HOLD] Pressing Marker ID:{self.active_marker_id} - holding for {self.phase_duration:.1f}s "
                      f"(IK pos residual={pos_err*1000:.1f}mm)")
            return False

        # 3. Hold on Marker for 2-3 Seconds
        if self.state == self.HOLD_ON_MARKER:
            elapsed = now - self.t_phase_start
            rem = max(0.0, self.phase_duration - elapsed)
            self.status_message = f"HOLDING ON MARKER ID:{self.active_marker_id} ({rem:.1f}s remaining)"
            if elapsed >= self.phase_duration:
                if self.active_marker_id is not None:
                    self.visited_ids.add(self.active_marker_id)
                self.state = self.RETRACT_ALONG_GAZE
                self.t_phase_start = now
                self.phase_duration = max(0.85, 1.9 / max(0.1, float(speed_scale)))
                self.status_message = f"RETRACTING FROM ID:{self.active_marker_id} (KEEPING ARUCO IN FRAME)"
                print(f"[RETRACT] Smoothly retracting along sight-line from Marker ID:{self.active_marker_id}...")
            return False

        # 4. Smooth Sight-Line Retraction (keeps ArUco centered in frame on the way back up)
        if self.state == self.RETRACT_ALONG_GAZE:
            alpha = min(1.0, (now - self.t_phase_start) / self.phase_duration)
            s = 0.5 * (1.0 - np.cos(np.pi * alpha))

            if s < 0.35:
                u = s / 0.35
                tcp_des = (1.0 - u) * self.touch_tcp + u * self.hover_tcp
            else:
                u = (s - 0.35) / 0.65
                tcp_des = (1.0 - u) * self.hover_tcp + u * self.retreat_tcp

            q_cmd, _ = self.kin.solve_ik(
                tcp_target=tcp_des,
                gaze_target=self.locked_marker_xyz,
                K=self.vision.K,
                q_seed=self.kin.current_q,
                w_gaze=0.45,
                iters=18
            )
            self._apply_q(q_cmd, force=(alpha >= 1.0))

            if alpha >= 1.0:
                done_id = self.active_marker_id
                self.active_marker_id = None
                self.state = self.IDLE
                self.status_message = f"FINISHED ID:{done_id}! Press [0-3] or Click Marker / [A]=Auto"
                print(f"[COMPLETE] Returned smoothly to Scan Pose with Marker ID:{done_id} in frame.")
                return True
            return False

        return False

    def _apply_q(self, q_cmd: np.ndarray, force: bool = False):
        self.kin.current_q = np.asarray(q_cmd, dtype=np.float64).copy()
        self.kin.sync_pybullet(self.kin.current_q)
        self.kin.last_sent_us = self.kin.urdf_rad_to_us(self.kin.current_q)
        self.bridge.send_us(self.kin.last_sent_us, move_time_ms=40, force=force)


# =====================================================
# 6. MAIN APPLICATION STUDIO (GUI + EVENT LOOP)
# =====================================================
class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for st in self.streams:
            try:
                st.write(data)
                st.flush()
            except Exception:
                pass

    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass


class ArmStudioApp:
    MODES = ["MANUAL_JOINT", "MANUAL_IK_XYZ", "AUTO_ARUCO"]

    def __init__(self):
        if not os.path.exists(URDF_PATH):
            raise FileNotFoundError(f"Run 'python3 inject_urdf_masses.py' first to generate {URDF_PATH}!")

        self.cfg = ArmConfig(ARM_CONFIG_JSON)
        self.bridge = ESP32ServoBridge(SERIAL_PORT, SERIAL_BAUD, ENABLE_SERIAL)
        self.kin = KinematicsEngine(URDF_PATH, self.cfg)
        self.vision = VisionSystem(CAMERA_DEV, CALIB_FILE, FRAME_WIDTH, FRAME_HEIGHT, self.cfg)
        self.traj = TrajectoryController(self.kin, self.vision, self.bridge, self.cfg)

        self.mode_idx = 0
        self.auto_calibrated = False
        self.auto_calib_normals = []
        self.calib_banner = "WAITING FOR MARKER TO AUTO-CALIBRATE..."

        self.kb_joint_delta = np.zeros(5, dtype=np.float64)
        self.trim_idx = 0
        self.patrol_yaws = [0.0, -0.35, 0.35, -0.65, 0.65]
        self.patrol_idx = 0

        self._init_pybullet_sliders()
        self.pose_reference_q = self.kin.current_q.copy()
        self.slider_baseline_rad = self.read_joint_sliders_rad()

        self.MAIN_WIN = "Arm Control Studio (1280x720)"
        cv2.namedWindow(self.MAIN_WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.MAIN_WIN, 1280, 720)
        cv2.setMouseCallback(self.MAIN_WIN, self.on_mouse_click)

    def _init_pybullet_sliders(self):
        self.btn_home = p.addUserDebugParameter("1500us VERTICAL HOME (H)", 1, 0, 0)
        self.btn_scan = p.addUserDebugParameter("GO TO SCAN POSE (V)", 1, 0, 0)
        self.btn_mode = p.addUserDebugParameter("CYCLE MODE (M)", 1, 0, 0)
        self.speed_slider = p.addUserDebugParameter("Speed Scale (0.1x - 2.0x)", 0.1, 2.0, 0.75)

        self.z_floor_slider = p.addUserDebugParameter("Min Table Z Floor (m)", 0.00, 0.08, 0.015)
        self.z_trim_slider = p.addUserDebugParameter("Z Touch Offset (m)", -0.04, 0.10,
                                                     float(self.cfg.get("z_touch_offset_m", 0.020)))
        self.use_table_z_lock = p.addUserDebugParameter("Lock Marker Z to Table (1=Yes,0=No)", 0, 1, 1)

        self.j_sliders = [
            p.addUserDebugParameter("Manual S1 Base (deg)", -85.0, 85.0, 0.0),
            p.addUserDebugParameter("Manual S2 Shoulder (deg)", -45.0, 75.0, 0.0),
            p.addUserDebugParameter("Manual S3 Elbow (deg)", -45.0, 90.0, 0.0),
            p.addUserDebugParameter("Manual S4 WristPitch (deg)", -45.0, 90.0, 0.0),
            p.addUserDebugParameter("Manual S5 WristRoll (deg)", -85.0, 85.0, float(self.cfg.get("fixed_s5_deg", 0.0))),
            p.addUserDebugParameter("Manual S6 Gripper (us)", 1000.0, 2000.0, 1500.0),
        ]

        self.x_slider = p.addUserDebugParameter("IK Target X (m)", -0.22, 0.22, 0.00)
        self.y_slider = p.addUserDebugParameter("IK Target Y (m)", -0.30, -0.10, -0.18)
        self.z_slider = p.addUserDebugParameter("IK Target Z (m)", 0.01, 0.30, 0.08)

        self.last_btn_home = p.readUserDebugParameter(self.btn_home)
        self.last_btn_scan = p.readUserDebugParameter(self.btn_scan)
        self.last_btn_mode = p.readUserDebugParameter(self.btn_mode)

    def read_joint_sliders_rad(self) -> np.ndarray:
        return np.array([
            np.radians(p.readUserDebugParameter(self.j_sliders[i])) for i in range(5)
        ], dtype=np.float64)

    def latch_reference_pose(self):
        self.pose_reference_q = self.kin.current_q.copy()
        self.slider_baseline_rad = self.read_joint_sliders_rad()
        self.kb_joint_delta[:] = 0.0

    def trigger_home(self):
        self.traj.abort()
        self.mode_idx = 0
        q_home = self.kin.home_q.copy()
        q_home[4] = self.kin.current_q[4]
        speed = p.readUserDebugParameter(self.speed_slider)
        self.traj.start_joint_move(q_home, duration_s=2.2, speed_scale=speed, label="MOVING TO HOME POSE")

    def trigger_scan_pose(self):
        self.traj.abort()
        q_scan = self.kin.scan_q.copy()
        q_scan[4] = self.kin.current_q[4]
        speed = p.readUserDebugParameter(self.speed_slider)
        self.traj.start_joint_move(q_scan, duration_s=2.0, speed_scale=speed, label="MOVING TO SCAN POSE")

    def trigger_marker_action(self, marker_id: int):
        z_floor = float(p.readUserDebugParameter(self.z_floor_slider))
        z_off = float(p.readUserDebugParameter(self.z_trim_slider))
        speed = float(p.readUserDebugParameter(self.speed_slider))
        self.traj.start_marker_touch(marker_id, z_floor, z_off, speed)

    def on_mouse_click(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if flags & cv2.EVENT_FLAG_CTRLKEY:
            self.cfg["gripper_crosshair_px"] = [int(x), int(y)]
            self.cfg.save()
            print(f"[CROSSHAIR] Locked '+' crosshair at ({x}, {y})")
            return

        # Bottom toolbar buttons
        if 640 <= y <= 695:
            if 15 <= x <= 185:
                self.trigger_home()
                return
            elif 195 <= x <= 365:
                self.trigger_scan_pose()
                return
            elif 375 <= x <= 555:
                self.traj.abort()
                self.mode_idx = (self.mode_idx + 1) % len(self.MODES)
                self.latch_reference_pose()
                print(f"[MODE] Switched to {self.MODES[self.mode_idx]}")
                return
            elif 565 <= x <= 705:
                self.traj.visited_ids.clear()
                self.vision.registry.clear()
                print("[INFO] Cleared visited ArUco history.")
                return
            elif 715 <= x <= 815:
                self.trigger_marker_action(0)
                return
            elif 825 <= x <= 925:
                self.trigger_marker_action(1)
                return
            elif 935 <= x <= 1035:
                self.trigger_marker_action(2)
                return
            elif 1045 <= x <= 1145:
                self.trigger_marker_action(3)
                return
            elif 1155 <= x <= 1265:
                self.mode_idx = 2
                print("[COMMAND] Switched to AUTO_ARUCO mode!")
                return

        # Direct click on any marker in the camera feed (uses 3.0s persistent registry)
        clicked_id = self.vision.find_clicked_marker(x, y, time.time())
        if clicked_id is not None:
            print(f"[CLICK-TO-TOUCH] Selected Marker ID:{clicked_id}!")
            self.trigger_marker_action(clicked_id)

    def handle_key(self, k: int):
        if k in (ord('0'), ord('1'), ord('2'), ord('3')):
            self.trigger_marker_action(k - ord('0'))
            return
        if k in (ord('h'), ord('H'), 32):
            self.trigger_home()
            return
        if k in (ord('v'), ord('V')):
            self.trigger_scan_pose()
            return
        if k in (ord('a'), ord('A')):
            self.mode_idx = 2
            self.latch_reference_pose()
            print("[USER COMMAND] Activated AUTO_ARUCO mode!")
            return
        if k in (ord('m'), ord('M')):
            self.traj.abort()
            self.mode_idx = (self.mode_idx + 1) % len(self.MODES)
            self.latch_reference_pose()
            print(f"[MODE] Switched to {self.MODES[self.mode_idx]}")
            return
        if k in (ord('g'), ord('G')):
            self.cfg["auto_detect_gripper_x"] = not bool(self.cfg.get("auto_detect_gripper_x", True))
            self.cfg.save()
            print(f"[GRIPPER TRACK] Auto-detect gripper jaw X = {self.cfg['auto_detect_gripper_x']}")
            return
        if k in (ord('k'), ord('K')):
            normals = [obs.normal_cam for obs in self.vision.registry.values()]
            if normals:
                ang = self.kin.calibrate_camera_tilt(normals)
                self.cfg.save()
                self.auto_calibrated = True
                self.calib_banner = f"CALIBRATED (Tilt {ang:.1f} deg)! Press [0-3] or Click Marker / [A]=Auto"
                print(f"[CAM CALIB] Corrected camera tilt by {ang:.2f} deg.")
            return
        if k in (ord('c'), ord('C')):
            self.cfg["camera_roll_deg"] = (int(self.cfg.get("camera_roll_deg", 0)) + 90) % 360
            self.cfg.save()
            return
        if k in (ord('s'), ord('S')):
            self.kin.scan_q = self.kin.current_q.copy()
            self.cfg["scan_urdf_deg"] = [round(float(x), 2) for x in np.degrees(self.kin.scan_q)]
            self.cfg.save()
            print(f"[SAVED SCAN POSE] {self.cfg['scan_urdf_deg']} deg")
            return
        if k in (ord('z'), ord('Z')):
            self.trim_idx = (self.trim_idx + 1) % 5
            return
        if k in (ord('['), ord(']')):
            i = self.trim_idx
            self.cfg["home_us"][i] = int(np.clip(self.cfg["home_us"][i] + (5 if k == ord(']') else -5), 1200, 1800))
            self.cfg.save()
            self.kin.last_sent_us = self.kin.urdf_rad_to_us(self.kin.current_q)
            self.bridge.send_us(self.kin.last_sent_us, move_time_ms=250, force=True)
            return

        step_r = np.radians(4.0)
        if k == ord('j'):
            self.kb_joint_delta[0] -= step_r
        elif k == ord('l'):
            self.kb_joint_delta[0] += step_r
        elif k == ord('w'):
            self.kb_joint_delta[1] += step_r
        elif k == ord('x'):
            self.kb_joint_delta[1] -= step_r
        elif k == ord('e'):
            self.kb_joint_delta[2] += step_r
        elif k == ord('q'):
            self.kb_joint_delta[2] -= step_r
        elif k == ord('r'):
            self.kb_joint_delta[3] += step_r
        elif k == ord('f'):
            self.kb_joint_delta[3] -= step_r
        elif k == ord('o'):
            self.kin.gripper_us = min(2000, self.kin.gripper_us + 80)
        elif k == ord('p'):
            self.kin.gripper_us = max(1000, self.kin.gripper_us - 80)

    def _draw_hud(self, display: np.ndarray):
        mode_name = self.MODES[self.mode_idx]
        q_deg = np.degrees(self.kin.current_q).round(1)
        tcp_cm = self.kin.get_tcp_pose() * 100.0

        cv2.rectangle(display, (15, 8), (1265, 130), (25, 25, 25), -1)
        cv2.putText(
            display,
            f"MODE: {mode_name} | STATE: {self.traj.state} | Servos: {self.kin.last_sent_us} | ESP32: {self.bridge.esp32_status[:22]}",
            (25, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 128), 2
        )
        q_txt = "[" + ", ".join(f"{float(v):.1f}" for v in q_deg) + "]"
        cv2.putText(
            display,
            f"Joints(deg): {q_txt} | TCP: ({tcp_cm[0]:.1f}, {tcp_cm[1]:.1f}, Z={tcp_cm[2]:.1f})cm | "
            f"Offset: 12cm | Hold: {self.cfg.get('hold_duration_s', 2.5)}s",
            (25, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (255, 220, 100), 2
        )
        cv2.putText(
            display,
            f"STATUS: {self.traj.status_message}",
            (25, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 220, 255), 2
        )
        banner_col = (0, 255, 100) if self.auto_calibrated else (0, 200, 255)
        cv2.putText(display, self.calib_banner, (25, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.50, banner_col, 2)

        # Hold countdown progress bar when pressing the marker
        if self.traj.state == TrajectoryController.HOLD_ON_MARKER:
            elapsed = time.time() - self.traj.t_phase_start
            ratio = np.clip(elapsed / max(0.1, self.traj.phase_duration), 0.0, 1.0)
            cv2.rectangle(display, (380, 140), (900, 172), (30, 30, 30), -1)
            cv2.rectangle(display, (380, 140), (int(380 + 520 * ratio), 172), (0, 255, 100), -1)
            cv2.putText(display, f"PRESSING & HOLDING MARKER ID:{self.traj.active_marker_id} ({self.traj.phase_duration - elapsed:.1f}s)",
                        (415, 162), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

        # Bottom clickable buttons
        cv2.rectangle(display, (15, 640), (185, 695), (0, 140, 0), -1)
        cv2.putText(display, "HOME (H)", (42, 674), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2)

        cv2.rectangle(display, (195, 640), (365, 695), (180, 100, 0), -1)
        cv2.putText(display, "SCAN (V)", (225, 674), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2)

        cv2.rectangle(display, (375, 640), (555, 695), (130, 60, 140), -1)
        cv2.putText(display, f"{mode_name[:10]}", (390, 674), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)

        cv2.rectangle(display, (565, 640), (705, 695), (70, 70, 70), -1)
        cv2.putText(display, "RESET IDs", (580, 674), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)

        now = time.time()
        for idx_btn, m_id_btn in enumerate(TARGET_IDS):
            bx0 = 715 + idx_btn * 110
            bx1 = bx0 + 100
            is_ready = m_id_btn in self.vision.registry and (now - self.vision.registry[m_id_btn].timestamp) < 3.0
            b_col = (0, 160, 80) if is_ready else (55, 55, 55)
            cv2.rectangle(display, (bx0, 640), (bx1, 695), b_col, -1)
            cv2.putText(display, f"GO ID:{m_id_btn}", (bx0 + 10, 674),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)

        cv2.rectangle(display, (1155, 640), (1265, 695), (0, 110, 200), -1)
        cv2.putText(display, "AUTO (A)", (1168, 674), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)

    def run(self):
        # Startup: move smoothly to Scan Pose so camera sees markers and auto-calibrates
        self.trigger_scan_pose()

        try:
            while True:
                z_floor = float(p.readUserDebugParameter(self.z_floor_slider))
                z_off = float(p.readUserDebugParameter(self.z_trim_slider))
                speed = float(p.readUserDebugParameter(self.speed_slider))
                lock_z = p.readUserDebugParameter(self.use_table_z_lock) >= 0.5

                # 1. Vision update
                _, display = self.vision.process_frame(self.kin, z_floor, lock_z)

                # 2. Automatic camera tilt calibration when first seeing a marker while settled
                if not self.auto_calibrated and self.kin.is_settled() and not self.traj.is_busy():
                    for obs in self.vision.visible_this_frame.values():
                        if obs.is_cleanly_visible and float(np.linalg.norm(obs.tvec_cam)) < 0.80:
                            self.auto_calib_normals.append(obs.normal_cam)
                    if len(self.auto_calib_normals) >= 12:
                        ang = self.kin.calibrate_camera_tilt(self.auto_calib_normals)
                        self.cfg.save()
                        self.auto_calibrated = True
                        vis_ids = sorted(list(self.vision.registry.keys()))
                        self.calib_banner = (
                            f"CALIBRATION DONE (Tilt {ang:.1f} deg)! "
                            f"Press [0-3] or Click Marker {vis_ids} / [A]=Auto Mode"
                        )
                        print(f"\n[CALIBRATION DONE] Tilt corrected by {ang:.2f} deg | Ready for commands!\n")

                # 3. Advance non-blocking trajectory controller if active
                if self.traj.is_busy():
                    finished = self.traj.update(z_floor, z_off, speed)
                    if finished:
                        self.latch_reference_pose()
                else:
                    # 4. When IDLE, handle current mode (Manual Sliders / Manual IK / Auto Patrol)
                    current_mode = self.MODES[self.mode_idx]
                    if current_mode == "MANUAL_JOINT":
                        slider_delta = self.read_joint_sliders_rad() - self.slider_baseline_rad
                        self.kin.gripper_us = int(p.readUserDebugParameter(self.j_sliders[5]))
                        target_q = np.clip(self.pose_reference_q + slider_delta + self.kb_joint_delta, JOINT_LO, JOINT_HI)
                        diff = target_q - self.kin.current_q
                        max_err = float(np.max(np.abs(diff)))
                        step_lim = 0.04 * speed
                        q_next = self.kin.current_q + (diff / max_err) * step_lim if max_err > step_lim else target_q
                        self.traj._apply_q(q_next)

                    elif current_mode == "MANUAL_IK_XYZ":
                        tx = p.readUserDebugParameter(self.x_slider)
                        ty = p.readUserDebugParameter(self.y_slider)
                        tz = p.readUserDebugParameter(self.z_slider)
                        q_ik, _ = self.kin.solve_ik([tx, ty, tz], K=self.vision.K, w_gaze=0.0)
                        diff = q_ik - self.kin.current_q
                        max_err = float(np.max(np.abs(diff)))
                        step_lim = 0.04 * speed
                        q_next = self.kin.current_q + (diff / max_err) * step_lim if max_err > step_lim else q_ik
                        self.traj._apply_q(q_next)

                    elif current_mode == "AUTO_ARUCO":
                        now = time.time()
                        unvisited = [
                            m for m in TARGET_IDS
                            if m not in self.traj.visited_ids
                            and m in self.vision.registry
                            and (now - self.vision.registry[m].timestamp) < 2.5
                        ]
                        if unvisited:
                            unvisited.sort(key=lambda m: np.linalg.norm(self.vision.registry[m].tvec_cam))
                            self.trigger_marker_action(unvisited[0])
                        elif len(self.traj.visited_ids) < len(TARGET_IDS):
                            q_patrol = self.kin.scan_q.copy()
                            q_patrol[0] = self.patrol_yaws[self.patrol_idx % len(self.patrol_yaws)]
                            q_patrol[4] = self.kin.current_q[4]
                            self.patrol_idx += 1
                            self.traj.start_joint_move(q_patrol, duration_s=1.5, speed_scale=speed, label="AUTO PATROL SCAN")
                        else:
                            print("[AUTO COMPLETE] All 4 markers touched and held! Returning to Scan Pose.")
                            self.mode_idx = 0
                            self.trigger_scan_pose()

                # 5. Render HUD & poll inputs
                self._draw_hud(display)
                cv2.imshow(self.MAIN_WIN, display)

                cv_key = cv2.waitKey(1) & 0xFF
                if cv_key == 27:
                    break
                if cv_key not in (255, -1):
                    self.handle_key(cv_key)

                # Poll PyBullet GUI buttons & keys
                b_home = p.readUserDebugParameter(self.btn_home)
                if b_home != self.last_btn_home:
                    self.last_btn_home = b_home
                    self.trigger_home()
                b_scan = p.readUserDebugParameter(self.btn_scan)
                if b_scan != self.last_btn_scan:
                    self.last_btn_scan = b_scan
                    self.trigger_scan_pose()
                b_mode = p.readUserDebugParameter(self.btn_mode)
                if b_mode != self.last_btn_mode:
                    self.last_btn_mode = b_mode
                    self.traj.abort()
                    self.mode_idx = (self.mode_idx + 1) % len(self.MODES)
                    self.latch_reference_pose()

                for k, state in p.getKeyboardEvents().items():
                    if state & p.KEY_WAS_TRIGGERED:
                        self.handle_key(k)

                time.sleep(0.015)

        except KeyboardInterrupt:
            print("\n[INFO] Shutting down cleanly...")
        finally:
            self.vision.cap.release()
            cv2.destroyAllWindows()
            p.disconnect()


if __name__ == "__main__":
    import sys
    log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "arm_log.txt")
    sys.stdout = _Tee(sys.__stdout__, open(log_path, "w", buffering=1))
    app = ArmStudioApp()
    app.run()
