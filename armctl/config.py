"""
Configuration, runtime settings, and physical servo-limit mapping.

v12 = merge of the v10.4 and v11 code lines. Both old JSON flavours load and are migrated forward to the current schema
(v12.13 / `config_version` 20): v10.x files carry `_config_version`, v11 files `config_version`.
  * v11: sections `startup`, `motion`, `workspace`; pick-zone rules; per-joint `us_per_rad`; `limit_margin_us`;
    atomic JSON save
  * v10.3/10.4: sections `tracking`, `positioning`, `hand_eye`, `hand_eye_calib`; FSM retry / place / verify keys
  * v12: optional camera-calibrated tip-height scan pose, camera-aware approach, and remembered UI sliders
  * v12.3: fixed repeatable scan pose by default; softer S6 close endpoint, extra 10 mm pick trim, faster YOLO scheduling
"""
from __future__ import annotations

import copy
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

IS_WINDOWS = sys.platform.startswith("win")

ACTIVE_IK_JOINTS = ["base_yaw", "shoulder_pitch", "elbow_pitch", "wrist_pitch", "wrist_roll"]
SERVO_NAMES = ["S1 Base", "S2 Shoulder", "S3 Elbow", "S4 WristPitch", "S5 WristRoll", "S6 Gripper"]

US_PER_RAD = 636.61977  # 1000 us per 90 deg (pi/2 rad)
SETTLE_S = 0.45
CONFIG_VERSION = 20

# scan poses that earlier versions shipped as DEFAULTS (a JSON still holding one of them gets the v12 scan pose,
# which is computed from the gripper-tip height). A pose you saved yourself with [S] is never touched.
OLD_DEFAULT_SCAN_POSES = ([0.0, 0.0, 75.0, 60.0, 0.0], [0.0, 0.0, 65.0, 70.0, 0.0], [0.0, 0.0, 63.0, 72.0, 0.0])

# Default URDF joint bounds (radians) matching v9 calibration
DEFAULT_JOINT_LO = np.array([-1.48, -0.25, 0.10, 0.10, -1.57], dtype=np.float64)
DEFAULT_JOINT_HI = np.array([ 1.48,  1.25, 1.57, 1.57,  1.57], dtype=np.float64)


@dataclass
class Settings:
    base_dir: str = field(default_factory=lambda: os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    camera_dev: str = "/dev/video1"
    calib_file: str = "camera_calibration.npz"
    urdf_path: str = "robot_arm_calibrated.urdf"
    arm_config_json: str = "arm_calibration_config_v2.json"
    log_file: str = "arm_log.txt"

    serial_port: str = "/dev/ttyACM0"
    serial_baud: int = 115200
    enable_serial: bool = True

    frame_width: int = 1280
    frame_height: int = 720
    marker_size_m: float = 0.05
    target_ids: List[int] = field(default_factory=lambda: [0, 1, 2, 3])

    pybullet_gui: bool = True
    control_window: bool = False
    start_minimal_view: bool = False
    enable_yolo: bool = True
    dry_run: bool = False          # v10.3: no servo output (banner on the HUD)

    _prompt: Optional[str] = None
    _model: Optional[str] = None
    _scan_on_start: Optional[bool] = None     # v11 CLI one-offs (never written into the JSON)
    _park_on_exit: Optional[bool] = None
    _rail_autohome: Optional[bool] = None     # v12.22: False = --no-rail-autohome (None = rail.auto_home_on_startup)
    _voice: Optional[bool] = None             # v12.24: False = --no-voice
    _voice_mode: Optional[str] = None         # v12.24: "continuous" = --voice-continuous
    _sound: Optional[bool] = None             # v12.24: False = --no-sound

    def path(self, rel_or_abs: str) -> str:
        if os.path.isabs(rel_or_abs):
            return rel_or_abs
        return os.path.join(self.base_dir, rel_or_abs)


class ArmConfig:
    DEFAULT: Dict[str, Any] = {
        "config_version": CONFIG_VERSION,
        "home_urdf_deg": [0.0, 0.0, 0.0, 0.0, 0.0],
        "scan_urdf_deg": [0.0, -15.0, 65.0, 70.0, 0.0],   # v12.3: fixed repeatable saved scan pose by default
        "neutral_urdf_deg": [0.0, 15.0, 65.0, 45.0, 85.0],   # v12.4: general-purpose neutral pose
        "servo_dir": [1, -1, -1, -1, -1, -1],
        "home_us": [1500, 1500, 1500, 1500, 1500, 1500],
        "min_us":  [500,  600,  500,  500,  500,  1000],
        "max_us":  [2500, 2400, 2500, 2500, 2500, 2000],
        "us_per_rad": [US_PER_RAD] * 5,    # v11: per-joint pulse scale (1000 us per 90 deg by default)
        "limit_margin_us": 0,              # v11: keep every joint this far from its measured end stop
        "joint_lo_deg": [-85.0, -15.0, 5.0, 5.0, -90.0],
        "joint_hi_deg": [ 85.0,  72.0, 90.0, 90.0, 90.0],
        "max_joint_speed_dps": [110.0, 12.0, 115.0, 130.0, 150.0],
        "max_joint_accel_dps2": [260.0, 25.0, 280.0, 320.0, 400.0],
        "safety_max_speed_dps": 360.0,
        "sag_comp_deg_per_nm": [0.0, 2.2, 0.8, 0.0, 0.0],
        "servo_stall_torque_nm": 0.94,
        "fixed_s5_deg": 0.0,
        "servo5_cam_mass_kg": 0.220,
        "camera_roll_deg": 270,
        "z_touch_offset_m": 0.020,
        "vision_lag_s": 0.18,
        "hover_height_m": 0.065,
        "tcp_ahead_of_camera_m": 0.12,
        "hold_duration_s": 2.5,
        "startup_ramp_s": 2.0,            # v10.2: start-up eases to HOME over this time (firmware S-curve)
        "reach_cache_file": "weights/reach_cache.json",
        "home_gripper": "closed",         # v12: gripper state at HOME / start-up: "closed" | "open" | pulse in us
        "gripper_crosshair_px": [732, 360],
        "auto_detect_gripper_x": True,
        "center_px_tol": 22.0,
        "gripper_open_us": 1050,       # cautiously extended from 1200; calibrate the real stop with servo_range_finder.py
        "gripper_closed_us": 1500,
        "gripper_open_width_m": 0.055,
        "gripper_drive_open_rad": 0.0,       # v12.3 GUI-only: 0 rad visually OPEN (matches the observed model)
        "gripper_drive_closed_rad": -1.570796327,  # v12.3 GUI-only: -90 deg visually CLOSED; real servo pulses are unchanged
        "gripper_ramp_s": 0.55,
        "camera_tilt_corr_rotvec": [-0.53642, 0.00916, -0.00916],
        "startup": {                       # v11
            "go_home": True,               # start by gliding to HOME (never to the scan pose)
            "scan_on_start": False,        # True = old behaviour (home -> scan automatically)
            "home_duration_s": 3.0,        # slow, smooth first move
            "warmup_s": 0.8,               # let camera / windows / threads settle before the first move
            "query_firmware_pose": True,   # v11 firmware reports where the servos are -> no jump at start
            "park_on_exit": True,          # glide back to HOME on Esc / Ctrl+C so the next start is jump-free
            "park_timeout_s": 6.0,
            "detector_preload_delay_s": 0.6,  # v12.3: preload shortly after HOME so first object pick is already warm
        },
        "motion": {                        # v11 (+ v12 keys)
            "max_tick_dt_s": 0.05,         # trajectory clock never jumps more than this per control tick
            "cart_speed_mps": 0.11,        # Cartesian transit speed (scaled by the Speed slider)
            "cart_accel_mps2": 0.30,
            "transit_style": "curved",     # curved | arc | joint
            "transit_clearance_m": 0.05,   # extra height of the transit curve over its end points
            "path_sample_dt_s": 0.04,      # IK sample spacing when compiling Cartesian paths
            "path_max_err_m": 0.006,       # a compiled line must track the geometry this well
            "transit_max_err_m": 0.015,    # transit curves may deviate a little more (only the end point matters)
            "warn_step_deg": 6.0,          # v12: log a tick step > this that is also faster than the joint limit
            "gaze_ramp": 0.35,             # v12: fraction of the marker approach over which the gaze task fades in
                                           #      (the gaze IK no longer snaps the wrist on the first tick)
            "speculative_plan": True,      # v12: plan the grasp while VERIFY_TARGET collects samples
            "speculative_tol_m": 0.004,    # reuse that plan if the verified target moved less than this
        },
        "workspace": {                     # v11
            "marker_ids": None,            # None = any DICT_4X4_50 marker may define the area
            "min_markers": 4,
            "stale_s": 120.0,              # markers lie still on the table: keep their XY while out of view
            "min_area_cm2": 40.0,
        },
        "scan": {                          # v12: scan pose = gripper tip a given height above the REAL table
            "mode": "fixed",               # v12.3: keep the saved, stable scan joint pose | optional tip_height
            "tip_height_m": 0.12,          # gripper TIP above the table top (reference photo with the ruler)
            "look_at": "markers",          # camera centre ray aims at: "markers" (their centroid) | "fixed"
            "look_at_r_m": 0.285,          # fallback look-at distance in front of the base (= the old scan view)
            "yaw_deg": 0.0,
            "calibrated": False,           # True after Shift+J measured the real tip height with the camera
            "z_correction_m": 0.0,         # model -> real height correction found by Shift+J (sag, table offset)
            "measured_tip_height_m": None,
            "max_iters": 3,
            "tolerance_m": 0.006,
        },
        "approach": {                      # v12: camera-aware grasp approach
            "mode": "sightline",           # sightline (descend along the camera ray, object stays on '+') | axis
            "pre_dist_m": 0.070,           # pre-grasp stand-off along the descent line
            "sight_elev_tol_deg": 10.0,    # pre-grasp elevation may differ this much from the grasp elevation
            "keep_roll_zero": True,        # wrist roll stays at roll_vis while the camera must see the object
            "camera_safe_roll_deg": 3.0,   # keep the camera-visible approach at baseline; rotate near the grasp
            "roll_align_above_m": 0.012,   # wrist turns to the grasp roll this far above the object's top
            "limit_pick_roll": True,       # constrain orientation-driven wrist motion during a pick
            "pick_roll_min_deg": -90.0,    # absolute joint-safe interval; per-pick delta is limited separately
            "pick_roll_max_deg": 90.0,
            "max_pick_roll_delta_deg": 15.0, # never rotate the wrist more than 15 deg from its scan-time baseline
            "rotate_to_pick_baseline": False, # preserve the scan-time S5 angle by default
            "allow_final_roll_alignment": True, # use detected object orientation, with the conservative delta above
            "roll_deadband_deg": 2.5,       # ignore only very small orientation-driven S5 changes
            "fit_any_orientation_m": 0.010,  # legacy compatibility only; v12.13 uses the bounded axis-alignment delta
            "min_vis_score": 0.35,         # reject approaches whose object would leave the useful image area
            "image_margin_px": 60,
            "ignore_self_px": True,        # detections inside the gripper/servo image region are ignored
            "size_gate_ratio": 2.2,        # a re-detection this much bigger/smaller than the target is NOT it
        },
        "ui": {                            # v12: slider values remembered between runs (saved on change)
            "remember_sliders": True,
            "z_floor_m": 0.015,            # v12.14: may be negative (base raised by the rail carriage)
            "object_height_m": 0.030,
            "speed": 0.75,
            "z_offset_m": 0.020,
            "pick_z_trim_m": 0.0,          # object grasp height only; negative = lower, positive = higher
        },
        "shoulder_relief": {
            "enabled": True,
            "ik_weight": 0.025,
            "approach_torque_weight": 0.65,
            "torque_aware_sequencing": True,
        },
        "pick": {
            "require_workspace": True,
            "zone_mode": "auto",           # v11: auto = inside marker area OR within marker_zone_radius_m of a marker
            "marker_zone_radius_m": 0.30,  #   | area = only inside >=4-marker area | marker | any
            "marker_stale_s": 120.0,       #   markers are fixed on the table: their base XY stays valid
            "trust_width_min_elev_deg": 55.0,  # v11 name of width_check_min_view_deg
            "refine_frames": 3,
            "auto_drop_after_hold": False,           # v12.4: hold after pickup; user chooses table placement or air release
            "hold_picked_duration_s": 3.0,
            "movement_style": "curved",  # "curved" | "arc" (compiled, v11) | "angled" | "straight" (v10 per-tick)
            "curve_apex_m": 0.045,
            "object_height_default_m": 0.030,
            "table_clearance_m": 0.012,
            "wrist_clearance_m": 0.025,
            "grasp_height_ratio": 0.45,
            "grasp_height_ratio_profiles": {},  # v12.11: optional per-label contact-height fraction (0.1..0.9)
            "pregrasp_dist_m": 0.055,
            "lift_height_m": 0.085,
            "safe_transit_z_m": 0.095,
            "min_approach_elev_deg": 35.0,
            "approach_step_deg": 5.0,
            "max_elev_change_deg": 22.0,
            "start_roll_deg": 80.0,          # v12.1: rotate S5 near-horizontal before travelling to the object
            "reach_trim_m": 0.000,           # v12.4: user-tested 25 mm total pick reach correction
            "lift_torque_assist": True,      # v12.6: lift to the lowest-shoulder-load wrist/elbow posture (S3/S4 unload S2)
            "lift_torque_path_samples": 9,   # v12.10: choose q_lift by peak S2 torque over the transition, not endpoint only
            "lift_payload_factor": 1.20,    # conservative planning load multiplier; does not change physical payload
            "ik_pos_tol_m": 0.009,
            "ik_ang_tol_deg": 6.0,
            "open_margin_m": 0.018,
            "squeeze_m": 0.06,                # v12.4: slightly tighter width-based close for smaller objects
            "untrusted_close_bias": 0.60,     # move uncertain-width command a little closer to the safe closed pulse
            "payload_kg": 0.060,
            "descend_speed_mps": 0.055,
            "lift_speed_mps": 0.065,
            "grip_settle_s": 0.35,
            "refine_from_above": True,
            "refine_timeout_s": 1.2,
            "max_refine_shift_m": 0.045,
            "verify_grasp": True,
            # v10.2: width seen from the oblique scan view is only a guess. If it looks wider than the gripper
            # the arm still goes to the pre-grasp, re-measures from above and only then decides.
            "width_check_min_view_deg": 55.0,   # camera ray at least this steep -> width estimate trusted
            "width_tolerance_m": 0.008,
            # v10.3
            "max_grasp_retries": 1,             # VERIFY_GRASP says missed -> open, back off, re-align, try again
            "verify_before_lift": True,         # v12.15: short lift -> check the grasp -> only then the full lift
            "check_lift_m": 0.03,               # v12.15: height of that short check lift
            "second_look_up_m": 0.04,           # v12.15: ambiguous check -> look again this much higher
            "place_xy_m": None,                 # [x, y] in metres -> carry the object there instead of dropping it
            "return_pose": "scan",              # where RETURN_HOME goes after a pick: "scan" | "home"
            "carry_urdf_deg": [0.0, 0.0, 5.0, 31.737, 0.0],  # v12.5 screenshot-matched post-pick pose (limit-safe)
            "carry_return_min_duration_s": 2.2,  # slower, controlled post-pick carry transition
            "carry_return_sequence": "tuck_first",  # fold elbow/wrist before the loaded shoulder moves
            # v10.4
            "visual_servo_descent": True,       # MOVE_TO_GRASP keeps correcting from the camera (like marker touch)
            "transit_speed_mps": 0.11,          # long curved moves (to pre-grasp / place point); descents stay slow
            "shoulder_warn_ratio": 1.4,         # warn when the planned shoulder torque exceeds this x stall
            "shoulder_max_ratio": 9.9,          # refuse above this (9.9 = never); e.g. 1.6 once you know your arm
        },
        "tracking": {                           # v10.3 target tracking / verification (vision/target_tracker.py)
            "min_obs": 5,                       # VERIFY_TARGET: samples needed (arm standing still)
            "stable_std_m": 0.006,              #   ... with at most this spread
            "window": 8,                        # samples used for the median / spread
            "verify_timeout_s": 3.0,
            "lost_after_s": 0.8,                # v12.3: tolerate short inference gaps before marking LOST
            "forget_after_s": 4.0,
            "reacquire_radius_m": 0.03,         # same label re-appearing this close -> same object
            "align_min_obs": 3,                 # ALIGN_WITH_OBJECT: fresh samples from the pre-grasp pose
            "align_timeout_s": 2.2,              # v12.3: allow a brief YOLO relock while the camera is moving
            "align_mode": "differential",       # "differential" (seen - predicted, cancels camera bias) | "absolute"
            "align_tol_m": 0.004,               # correction above this -> replan and align again
            "align_accept_m": 0.010,            # residual accepted after max_align_iters
            "align_max_jump_m": 0.06,           # bigger correction -> probably a different object -> fail
            "align_search_radius_m": 0.045,
            "max_align_iters": 3,
            "max_reacquire": 1,
            "reacquire_back_m": 0.04,
            "descend_abort_shift_m": 0.03,      # object seen this far from the grasp point while descending -> abort
            "max_approach_aborts": 1,
            "verify_window_s": 1.0,
            "verify_radius_m": 0.05,            # v10.4: searched from the VERIFY_VIEW pose, any prompt word
            "verify_size_ratio_max": 1.25,      # larger than at the pre-grasp -> likely the object in the gripper
            "verify_held_pixel_radius_px": 60.0, # held-object projection tolerance at the verification pose
            "verify_held_table_separation_px": 30.0, # overlapping table/held projections are ambiguous, not a miss
            "servo_gain": 0.5,                  # v10.4 closed-loop descent: fraction of each correction applied
            "servo_rate_mps": 0.03,             #   max speed of the moving grasp point
            "servo_max_total_m": 0.04,          #   max total correction during one descent
            "servo_freeze_height_m": 0.02,      #   stop correcting this close to the grasp point (fingers hide it)
            "servo_lost_s": 0.9,                # v12.3: tolerate a short detection gap during approach
            "servo_pause_s": 1.3,               #   paused this long -> abort, back off, re-align
            "release_radius_m": 0.035,
            "camera_stale_s": 1.0,
            "link_timeout_s": 1.5,              # ESP32 ACKs missing this long while sending -> SAFE_STOP
        },
        "hand_eye": None,                       # v10.4: filled by the [9] hand-eye calibration (camera mount)
        "hand_eye_calib": {
            "fix_table_z": True,                # table height = the z_floor slider (tuned with marker touches)
            "fit_sag": True,                    # also measure the arm's residual droop (shoulder, elbow)
            "apply_sag": True,                  # ... and add it to sag_comp_deg_per_nm
        },
        "positioning": {
            "plane_mode": "auto",               # auto: markers in frame -> registered markers -> z_floor | "z_floor"
            "frame_plane_max_dt_s": 0.12,
        },
        "yolo": {
            "model": "yoloe-26n-seg.pt",       # v10.2: YOLOE-26 nano (text prompts + masks). Old: yolov8s-worldv2.pt
            "default_prompt": "bottle, cup, box, cube, toy",
            "max_box_area_frac": 0.32,        # reject huge false detections / masks that tint most of the camera image
            "conf": 0.15,                      # v10.3: a NEW object must reach this (keys [-] / [=] change it live)
            "conf_keep": 0.08,                 # v10.3: a confirmed track is kept down to this score
            "track_min_hits": 3,               # v10.3: frames before a new object is shown
            "track_coast_frames": 10,          # v12.3: ride through brief detector stalls / camera-motion dropouts
            "track_class_agnostic": True,      # v10.4: one object = one track even if YOLOE changes the word
            "track": True,
            "fallback_models": [],             # v12: EMPTY = never silently switch detector (errors are shown).
                                               #      e.g. ["yoloe-11s-seg.pt"] to allow a fallback (v11 behaviour)
            "iou": 0.50,
            "imgsz": 512,                     # v12.3: lower latency and temporary GPU memory while keeping YOLOE-26n
            "max_fps": 24.0,                  # v12.3: fresher detections; smaller 512px input limits resource use
            "max_det": 25,
            "max_detections": 10,
            "use_contour_hull": True,          # boxes without a mask -> Lab/Canny contour + hull segmentation
            "use_masks": True,                 # YOLOE-seg masks -> object outline, grasp point and width
            "device": "auto",                  # auto | cpu | cuda | 0
            "half": "auto",                    # FP16 on CUDA (quantize=16 on new ultralytics)
            "torch_threads": 0,                # 0 -> half the CPU threads (keeps the control loop smooth)
            "object_height_profiles_m": {},   # v12.10: optional per-label metric height; overrides the global height slider
            "text_cache_dir": "weights/text_cache",
            "roi_crop": False,
            "preload": True,
            "prompt_free_model": "yoloe-26n-seg-pf.pt",   # v11: prompt "*" = find ANY object (built-in names)
            "free_conf": 0.25,
            "free_max_area_frac": 0.35,
            "free_ignore": ["table", "desk", "dining table", "floor", "wall", "person", "man", "woman", "hand",
                            "finger", "arm", "robot", "robot arm", "machine", "carpet", "rug", "tablecloth",
                            "mat", "shadow", "light", "board", "paper", "sheet", "qr code", "barcode", "pattern",
                            "chessboard", "checkerboard", "cable", "wire", "cord"],
        },
        "command": {                    # v12.12: terminal natural-language -> YOLOE -> guarded auto-pick
            "enabled": True,
            "model": "qwen2.5:0.5b-instruct",
            "host": "http://127.0.0.1:11434",
            "gpu_layers": 0,             # keep the small command extractor on CPU by default
            "timeout_s": 45,
            "auto_pick": True,
            "auto_scan": True,           # move HOME/idle arm to saved scan pose before searching
            "search_timeout_s": 60.0,
            "scan_pose_tolerance_deg": 2.0,
            "min_observations": 5,
            "max_detection_age_s": 0.75,
            "min_confidence": 0.15,
            "require_single_candidate": True,
        },
        "workflow": {                    # v12.17+: conveyor pick -> lazy MediaPipe -> S1 sweep -> finger placement
            "enabled": True,
            "placement_view_urdf_deg": None,  # None = reuse the calibrated scan pose; optional 5-joint URDF pose
            "finger_prompt": "fingertip|index fingertip|finger tip|index finger tip",  # kept for old configs
            "mediapipe_model_path": "weights/hand_landmarker.task",
            "finger_process_fps": 10.0,
            "finger_max_width_px": 960,
            "finger_min_confidence": 0.25,  # legacy YOLO confidence key
            "mediapipe_min_confidence": 0.45,
            "finger_hold_s": 2.0,
            "finger_clear_s": 1.0,
            "finger_front_offset_m": 0.08,
            "finger_jitter_m": 0.010,
            "finger_max_gap_s": 0.65,
            "finger_min_observations": 5,
            "placement_right_deg": 40.0,
            "base_pan_enabled": False,
            "base_pan_left_deg": -60.0,
            "base_pan_right_deg": 60.0,
            "base_pan_move_s": 8.0,
            "base_pan_return_s": 4.0,
            "base_pan_limit_margin_deg": 3.0,
        },
        "rail": {                       # v12.14: linear rail P1 (NEMA17 + AccelStepper on the same ESP32-S3)
            "enabled": True,             # RAIL_ENABLED
            # --- mechanics: the ONLY place the travel is stored (mm and metres are derived from it) ----------
            "steps_per_mm": 5.0,         # RAIL_STEPS_PER_MM (measured: 50 steps/cm, 0.2 mm/step)
            "min_steps": 0,              # RAIL_MIN_STEPS = mechanical zero (manual reference mark)
            "max_steps": 2600,           # RAIL_MAX_STEPS = 520 mm measured travel from the reference mark
            "operational_home_steps": 0, # RAIL_HOME_STEPS: normal working position (may differ from zero)
            "boundary_margin_mm": 10.0,  # automatic moves keep this far from both travel limits
            # --- motion (sent to the firmware at connect; steps/s and steps/s^2) -------------------------------
            "max_speed_sps": 250.0,     # RAIL_MAX_SPEED (= 200 mm/s; from the unloaded test sketch)
            "accel_sps2": 100.0,         # RAIL_ACCELERATION (= 100 mm/s^2). Lower both if the arm sways
            # --- communication / supervision ------------------------------------------------------------------
            "status_poll_hz": 5.0,       # RAIL P requests while a move is pending (also feeds the ESP32 watchdog)
            "link_timeout_s": 1.5,       # no RAIL:STAT for this long while moving -> stop + report
            "move_timeout_margin_s": 3.0,
            "settle_s": 1.2,             # RAIL_SETTLE_TIME: after the ESP32 reports 'stopped', before frames count
            # --- automatic search ------------------------------------------------------------------------------
            "scan_enabled": True,        # RAIL_SCAN_ENABLED
            "scan_mode": "sweep",        # v12.15: "sweep" = one smooth pass over the FULL travel, stopping only to
                                         #   confirm a candidate | "stops" = v12.14 stop-and-look positions
            "sweep_speed_mm_s": 25.0,    # sweep speed (slow enough for the detector; 40 mm/s = 200 steps/s)
            "sweep_margin_mm": 0.0,      # 0 = the sweep reaches both ends of the travel (0 and 520 mm)
            "sweep_detect_frames": 2,    # distinct frames that must agree while moving before the rail stops
            "sweep_cluster_radius_m": 0.05,  # agreement radius while moving (stationary confirmation is stricter)
            "scan_step_mm": "auto",      # RAIL_SCAN_STEP_MM: number, or "auto" = from the camera footprint
            "scan_overlap": 0.35,        # neighbouring views overlap by this fraction of the footprint ("auto")
            "scan_step_min_mm": 20.0,
            "scan_step_max_mm": 200.0,
            "detection_frames": 3,       # RAIL_DETECTION_FRAMES: distinct fresh frames needed to confirm a target
            "observe_frames": 6,         # fresh detector frames examined at every scan position
            "observe_timeout_s": 4.0,
            "verify_extra_s": 3.0,       # extra observation time when a candidate is seen but not yet confirmed
            "confirm_radius_m": 0.025,   # confirmations must agree within this radius (world frame)
            "initial_check_frames": 5,   # fresh frames with NO match before the current view counts as 'not visible'
            "initial_check_timeout_s": 8.0,
            "search_timeout_s": 240.0,
            "reconfirm_timeout_s": 12.0, # after repositioning: the existing auto-pick checks must pass within this
            # --- rail position selection for the pick -----------------------------------------------------------
            "ik_candidate_step_mm": 10.0,
            "ik_max_evaluations": 60,
            "w_travel": 0.35,            # cost of rail travel (fraction of the full range)
            "w_yaw": 0.60,               # cost of base yaw (prefer objects straight in front of the arm)
            "w_boundary": 0.50,          # cost of ending close to a travel limit
            "w_view": 0.40,              # cost of the object lying off-centre in the scan-pose camera view
            "reconfirm_radius_m": 0.05,  # after repositioning, the re-detected object must be this close to the
                                         # position predicted from the search (else no pick)
            "console_progress": True,    # print [SEARCH]/[RAIL] progress lines at the System> prompt
            "prefer_current_position": True, # v12.15: found object reachable from where the rail stands -> pick
                                             #   there; only otherwise move the calculated number of steps
            "reposition_unpickable": True,   # v12.15: visible but not pickable from here (reach, planner, markers)
                                             #   -> let the rail move the arm to a pickable position first
            "require_geometry_verify": True, # LEGACY (camera_feedback_primary = false only): require a real
                                             #   marker-based 'rail verify' after homing before automatic use
            "direction_check": True,     # v12.15: after every rail move compare re-seen ArUco markers with the
                                         #   prediction; an inverted rail direction stops all automatic rail use
            "direction_check_min_mm": 20.0,
            # --- v12.22 camera-primary rail feedback ------------------------------------------------------------
            "camera_feedback_primary": True,  # the wrist camera re-measures the object after EVERY rail move and
                                              #   the pick always uses that fresh measurement, so step-count /
                                              #   marker geometry errors are advisory (logged, corrected) instead
                                              #   of blocking search, pick or placement. Only a confirmed INVERTED
                                              #   direction or a pending restart still blocks automatic rail use.
                                              #   false = v12.21 strict behaviour (rail verify + optical gate).
            "max_camera_corrections": 4,      # closed-loop rail corrections (move -> re-measure -> re-plan) before
                                              #   an automatic pick gives up
            "max_camera_correction_mm": 80.0, # largest consistent marker residual applied as a camera correction
            "comfort_shoulder_ratio": "auto", # a grasp from HERE needing more than this x the shoulder stall torque
                                              #   first lets the conveyor bring the object closer (once); never a
                                              #   refusal - if no rail position is lighter it picks from here.
                                              #   "auto" = pick.shoulder_warn_ratio (1.4); 0 = off
            "require_optical_for_placement": False,  # camera mode: True = no finger placement after a rail move
                                                     #   without a consistent marker re-measurement
            "auto_home_on_startup": True,     # v12.22: when the arm reaches HOME at start-up, zero the rail at the
                                              #   carriage's current position (= 'rail home' + 'rail confirm').
                                              #   Place the carriage on the reference mark before/while starting.
            "auto_home_wait_s": 3.0,          # minimum time after launch before the automatic zeroing
        },
        # --- v12.24 voice commands + sound feedback ------------------------------------------------------------
        "voice": {
            "enabled": True,             # laptop microphone -> offline speech-to-text -> same path as a typed command
            "mode": "push_to_talk",      # "push_to_talk": press ENTER in the camera window, then speak (best in noisy
                                         #   rooms) | "continuous": always listening, no key
            "model": "base.en",          # faster-whisper model (tiny.en = fastest, small.en = most accurate)
            "model_dir": "weights/whisper",  # downloaded once (needs internet the first time), then offline
            "device": "cpu",             # cpu + int8 is fast enough for short commands and never fights YOLOE
            "compute_type": "int8",
            "beam_size": 3,
            "input_device": None,        # None = Windows default microphone (or a device name / index)
            "listen_timeout_s": 6.0,     # push-to-talk: give up if nothing is said within this time
            "end_silence_s": 0.8,        # this much silence ends a command
            "min_speech_s": 0.35,        # shorter sounds (clicks, coughs) are ignored
            "max_utterance_s": 8.0,
            "vad_margin_db": 10.0,       # speech must be this much louder than the room background
            "vad_min_db": -52.0,         # ... and at least this loud (dBFS)
        },
        "sound": {
            "enabled": True,             # musical feedback notes on the laptop speaker
            "volume": 0.35,              # 0..1
            "device": None,              # None = Windows default output
        },
    }

    def __init__(self, json_path: str):
        self.json_path = json_path
        self.data: Dict[str, Any] = copy.deepcopy(self.DEFAULT)
        self.load()

    def load(self):
        loaded: Dict[str, Any] = {}
        if os.path.exists(self.json_path):
            try:
                with open(self.json_path, "r") as f:
                    loaded = json.load(f)
                for k, v in loaded.items():
                    if isinstance(v, dict) and isinstance(self.data.get(k), dict):
                        self.data[k].update(v)
                    else:
                        self.data[k] = v
                # Keep user-calibrated camera geometry and S5 camera mass from JSON.
                # Defaults already supply 0.12 m / 0.220 kg when these keys are absent.
                for key in ("servo_dir", "home_us", "min_us", "max_us"):
                    if len(self.data.get(key, [])) != 6:
                        self.data[key] = copy.deepcopy(self.DEFAULT[key])
                if len(self.data.get("us_per_rad", [])) < 5:
                    self.data["us_per_rad"] = [US_PER_RAD] * 5
                print(f"[CONFIG] Loaded '{self.json_path}' | dirs={self.data['servo_dir']} | "
                      f"offset=12cm | hold={self.data['hold_duration_s']}s")
            except Exception as e:
                print(f"[CONFIG WARNING] Failed to read {self.json_path}: {e}")
        self._migrate(loaded)
        self.save()

    def _migrate(self, loaded: Dict[str, Any]):
        """One-time upgrades of older JSON files; only migrate values matching known shipped defaults."""
        if not loaded:
            return
        v10 = float(loaded.get("_config_version", 0) or 0)
        v11 = int(loaded.get("config_version", 0) or 0)
        version = max(v10, v11)
        if version >= CONFIG_VERSION:
            return

        # These migrations were part of v12 and remain necessary for older project folders.
        y = self.section("yolo")
        if "world" in str(y.get("model", "")).lower():
            print(f"[CONFIG] detector {y['model']} -> yoloe-26n-seg.pt")
            y["model"] = "yoloe-26n-seg.pt"
        if abs(float(y.get("conf", 0.15)) - 0.25) < 1e-9 or abs(float(y.get("conf", 0.15)) - 0.20) < 1e-9:
            y["conf"] = self.DEFAULT["yolo"]["conf"]
        if y.get("fallback_models"):
            print(f"[CONFIG] yolo.fallback_models {y['fallback_models']} -> [] (v12 never switches detector silently;"
                  f" a load error is shown instead. Put the list back to allow a fallback)")
            y["fallback_models"] = []
        y.setdefault("conf_keep", 0.08)
        t = self.section("tracking")
        if abs(float(t.get("verify_radius_m", 0.05)) - 0.025) < 1e-9:
            t["verify_radius_m"] = 0.05
        pick = self.section("pick")
        if float(pick.get("refine_timeout_s", 1.2)) < 1.2:
            pick["refine_timeout_s"] = 1.2
        if "width_check_min_view_deg" in pick and "trust_width_min_elev_deg" not in loaded.get("pick", {}):
            pick["trust_width_min_elev_deg"] = pick["width_check_min_view_deg"]

        scan = [round(float(v), 2) for v in self.data.get("scan_urdf_deg", [])]
        if version >= 12:
            # v12.3 user-requested fixes. Only replace the exact values shipped in v12/v12.2; preserve
            # pulses / trim / scan positions users have already calibrated themselves.
            if abs(float(self.data.get("gripper_closed_us", 1750)) - 1750.0) < 1e-6:
                self.data["gripper_closed_us"] = 1500
            if abs(float(self.data.get("gripper_drive_open_rad", -1.570796327)) + 1.570796327) < 1e-6:
                self.data["gripper_drive_open_rad"] = 0.0
            if "gripper_drive_closed_rad" not in self.data:
                self.data["gripper_drive_closed_rad"] = -1.570796327
            if abs(float(pick.get("reach_trim_m", 0.010)) - 0.010) < 1e-6:
                pick["reach_trim_m"] = 0.020
            if scan == [0.0, 0.0, 65.0, 70.0, 0.0] and \
                    str(self.section("scan").get("mode", "tip_height")) == "tip_height" and \
                    not self.section("scan").get("calibrated", False):
                self.section("scan")["mode"] = "fixed"
            if int(y.get("imgsz", 640)) == 640:
                y["imgsz"] = 512
            if abs(float(y.get("max_fps", 20.0)) - 20.0) < 1e-6:
                y["max_fps"] = 24.0
            if int(y.get("track_coast_frames", 6)) == 6:
                y["track_coast_frames"] = 10
            startup = self.section("startup")
            if abs(float(startup.get("detector_preload_delay_s", 2.5)) - 2.5) < 1e-6:
                startup["detector_preload_delay_s"] = 0.6
            if abs(float(t.get("lost_after_s", 0.5)) - 0.5) < 1e-6:
                t["lost_after_s"] = 0.8
            if abs(float(t.get("align_timeout_s", 1.6)) - 1.6) < 1e-6:
                t["align_timeout_s"] = 2.2
            if abs(float(t.get("servo_lost_s", 0.7)) - 0.7) < 1e-6:
                t["servo_lost_s"] = 0.9
            if abs(float(t.get("servo_pause_s", 1.0)) - 1.0) < 1e-6:
                t["servo_pause_s"] = 1.3

            # v12.4: apply only known shipped defaults; preserve custom reach/close settings.
            # User explicitly confirmed 25 mm is the working pick trim, so migrate the old v12.3 20 mm default.
            if abs(float(pick.get("reach_trim_m", -1.0)) - 0.020) < 1e-6:
                pick["reach_trim_m"] = 0.025
            if bool(pick.get("auto_drop_after_hold", True)):
                pick["auto_drop_after_hold"] = False
            # Keep the familiar neutral joint posture, but carry with the same horizontal S5 roll
            # that was validated during the successful pick. Preserve any user-saved custom pose.
            neutral = [round(float(v), 2) for v in self.data.get("neutral_urdf_deg", [])]
            if neutral == [0.0, 15.0, 65.0, 45.0, 0.0]:
                self.data["neutral_urdf_deg"] = [0.0, 15.0, 65.0, 45.0, 85.0]
            if abs(float(pick.get("squeeze_m", 0.006)) - 0.006) < 1e-6:
                pick["squeeze_m"] = 0.010
            pick.setdefault("untrusted_close_bias", 0.60)
            y.setdefault("max_box_area_frac", 0.32)
        else:
            # Legacy v10/v11 behaviour: old default poses are intentionally upgraded to the v12 tip-height pose.
            # v12 files use the migration block above so the user's stable saved scan position stays fixed.
            if any(scan == old for old in OLD_DEFAULT_SCAN_POSES):
                self.section("scan")["mode"] = "tip_height"
                print(f"[CONFIG] scan pose {scan} was an old default -> v12 computes it from the gripper-tip height "
                      f"({self.section('scan')['tip_height_m']*100:.0f} cm above the table); press Shift+J at the scan pose "
                      f"to calibrate it against the real table")
            elif "scan" not in loaded:
                self.section("scan")["mode"] = "fixed"
                print(f"[CONFIG] keeping your saved scan pose {scan} (scan.mode = fixed; set 'tip_height' to use the "
                      f"12 cm tip-height pose)")

        # v12.5: add an explicit post-pick carry pose, while preserving the separate general NEUTRAL pose.
        # Only defaults are added; any user-specified carry pose and neutral pose remain untouched.
        if version < 16:
            pick = self.section("pick")
            pick.setdefault("carry_urdf_deg", [0.0, 0.0, 5.0, 31.737, 0.0])
            pick.setdefault("carry_return_min_duration_s", 2.2)
            pick.setdefault("carry_return_sequence", "tuck_first")

        # v12.10/v12.11: enforce a physically attainable S6 open endpoint in the kinematic width map.
        # The supplied v12.9 JSON had gripper_open_us=550 while min_us[5]=1000. q_to_us clipped every
        # command to 1000 us, but gripper_width_to_us still modelled 550 us, corrupting width estimates.
        # Set only values below the configured hardware minimum to that same minimum: the physical pulse
        # is therefore unchanged from what the previous code was actually sending.
        try:
            gripper_min = int(self.data.get("min_us", [500, 500, 500, 500, 500, 1000])[5])
            if int(self.data.get("gripper_open_us", gripper_min)) < gripper_min:
                self.data["gripper_open_us"] = gripper_min
                print(f"[CONFIG] gripper_open_us was below S6 min_us; corrected width model to {gripper_min} us")
        except (TypeError, ValueError, IndexError):
            pass

        # v12.13: enable restrained object-axis wrist alignment and camera-aware grasp verification.
        # Upgrade only values that still match the previous shipped defaults; keep any user tuning.
        if version < 20:
            approach = self.section("approach")
            upgrades = {
                "camera_safe_roll_deg": (20.0, 3.0),
                "pick_roll_min_deg": (-10.0, -90.0),
                "pick_roll_max_deg": (10.0, 90.0),
                "allow_final_roll_alignment": (False, True),
                "roll_deadband_deg": (5.0, 2.5),
            }
            for key, (old_value, new_value) in upgrades.items():
                if approach.get(key) == old_value:
                    approach[key] = new_value
            approach.setdefault("max_pick_roll_delta_deg", 15.0)
            tracking = self.section("tracking")
            tracking.setdefault("verify_held_pixel_radius_px", 60.0)
            tracking.setdefault("verify_held_table_separation_px", 30.0)

        # Ensure the camera-safe roll controls exist while preserving saved user values.
        approach = self.section("approach")
        approach.setdefault("limit_pick_roll", True)
        approach.setdefault("pick_roll_min_deg", -90.0)
        approach.setdefault("pick_roll_max_deg", 90.0)
        approach.setdefault("max_pick_roll_delta_deg", 15.0)
        approach.setdefault("rotate_to_pick_baseline", False)
        approach.setdefault("allow_final_roll_alignment", True)
        approach.setdefault("roll_deadband_deg", 2.5)
        approach.setdefault("camera_safe_roll_deg", 3.0)
        tracking = self.section("tracking")
        tracking.setdefault("verify_held_pixel_radius_px", 60.0)
        tracking.setdefault("verify_held_table_separation_px", 30.0)
        pick = self.section("pick")
        pick.setdefault("lift_torque_path_samples", 9)
        pick.setdefault("lift_payload_factor", 1.20)
        self.section("yolo").setdefault("object_height_profiles_m", {})
        self.section("pick").setdefault("grasp_height_ratio_profiles", {})
        self.section("ui").setdefault("pick_z_trim_m", 0.0)

        self.data["config_version"] = CONFIG_VERSION
        self.data["_config_version"] = float(CONFIG_VERSION)

    def save(self):
        """Atomic write (v11): never leaves a half-written file behind."""
        tmp = self.json_path + ".tmp"
        try:
            with open(tmp, "w") as f:
                json.dump(self.data, f, indent=2)
            os.replace(tmp, self.json_path)
        except Exception as e:
            print(f"[CONFIG WARNING] Could not save {self.json_path}: {e}")
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except Exception:
                pass

    def section(self, name: str) -> Dict[str, Any]:
        if name not in self.data or not isinstance(self.data[name], dict):
            self.data[name] = copy.deepcopy(self.DEFAULT.get(name, {}))
        return self.data[name]

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self.data[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)


class ServoLimits:
    """
    Maps between URDF joint angles (radians) and PCA9685 pulse widths (microseconds),
    combining soft URDF bounds with physical pulse limits.
    """
    def __init__(self, cfg: ArmConfig):
        self.cfg = cfg
        self.lo = DEFAULT_JOINT_LO.copy()
        self.hi = DEFAULT_JOINT_HI.copy()
        self.refresh()

    def _k(self, i: int) -> float:
        upr = self.cfg.get("us_per_rad", [US_PER_RAD] * 5)
        k = float(upr[i]) if i < len(upr) else US_PER_RAD
        return k if abs(k) > 1.0 else US_PER_RAD

    def refresh(self):
        lo_cfg = np.radians(np.asarray(self.cfg.get("joint_lo_deg", [-85.0, -15.0, 5.0, 5.0, -90.0]), dtype=np.float64))
        hi_cfg = np.radians(np.asarray(self.cfg.get("joint_hi_deg", [ 85.0,  72.0, 90.0, 90.0, 90.0]), dtype=np.float64))
        margin = float(self.cfg.get("limit_margin_us", 0))

        lo_us_rad = np.zeros(5, dtype=np.float64)
        hi_us_rad = np.zeros(5, dtype=np.float64)
        for i in range(5):
            d = float(self.cfg["servo_dir"][i]) * self._k(i)
            h_us = float(self.cfg["home_us"][i])
            mn_us = float(self.cfg["min_us"][i]) + margin
            mx_us = float(self.cfg["max_us"][i]) - margin
            r1 = (mn_us - h_us) / d
            r2 = (mx_us - h_us) / d
            lo_us_rad[i] = min(r1, r2)
            hi_us_rad[i] = max(r1, r2)

        self.lo = np.maximum(lo_cfg, lo_us_rad)
        self.hi = np.minimum(hi_cfg, hi_us_rad)

    def clip(self, q: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(q, dtype=np.float64), self.lo, self.hi)

    def margin_ratio(self, q: np.ndarray) -> np.ndarray:
        q_arr = np.asarray(q, dtype=np.float64)[:5]
        span = np.maximum(self.hi - self.lo, 1e-6)
        dist = np.minimum(q_arr - self.lo, self.hi - q_arr)
        return np.clip(dist / (0.5 * span), 0.0, 1.0)

    def q_to_us(self, q_urdf: np.ndarray, gripper_us: int, sag_rad: Optional[np.ndarray] = None) -> List[int]:
        q_eff = np.asarray(q_urdf, dtype=np.float64).copy()
        if sag_rad is not None:
            q_eff[:5] += np.asarray(sag_rad, dtype=np.float64)[:5]
        us_out = [1500] * 6
        for i in range(5):
            us = self.cfg["home_us"][i] + self.cfg["servo_dir"][i] * float(q_eff[i]) * self._k(i)
            us_out[i] = int(np.clip(round(us), self.cfg["min_us"][i], self.cfg["max_us"][i]))
        us_out[5] = int(np.clip(round(gripper_us), self.cfg["min_us"][5], self.cfg["max_us"][5]))
        return us_out

    def us_to_q(self, us: List[float]) -> np.ndarray:
        """Inverse of q_to_us (without sag compensation) for the 5 arm joints (v11)."""
        q = np.zeros(5, dtype=np.float64)
        for i in range(5):
            q[i] = (float(us[i]) - float(self.cfg["home_us"][i])) / (float(self.cfg["servo_dir"][i]) * self._k(i))
        return q

    def home_gripper_us(self) -> int:
        """v12: gripper pulse for HOME / start-up (`home_gripper`: closed | open | number)."""
        v = self.cfg.get("home_gripper", "closed")
        if isinstance(v, (int, float)):
            us = float(v)
        elif str(v).lower() == "open":
            us = float(self.cfg.get("gripper_open_us", 1200))
        else:
            us = float(self.cfg.get("gripper_closed_us", 1500))
        return int(np.clip(round(us), self.cfg["min_us"][5], self.cfg["max_us"][5]))

    def gripper_us_to_width(self, us: float) -> float:
        u_open = float(self.cfg.get("gripper_open_us", 1200))
        u_close = float(self.cfg.get("gripper_closed_us", 1500))
        w_max = float(self.cfg.get("gripper_open_width_m", 0.055))
        if abs(u_close - u_open) < 1e-3:
            return w_max
        frac_open = (u_close - float(us)) / (u_close - u_open)
        return float(np.clip(frac_open, 0.0, 1.0) * w_max)

    def gripper_width_to_us(self, width_m: float) -> int:
        u_open = float(self.cfg.get("gripper_open_us", 1200))
        u_close = float(self.cfg.get("gripper_closed_us", 1500))
        w_max = max(float(self.cfg.get("gripper_open_width_m", 0.055)), 1e-4)
        frac_open = float(np.clip(width_m / w_max, 0.0, 1.0))
        us = u_close - frac_open * (u_close - u_open)
        return int(np.clip(round(us), self.cfg["min_us"][5], self.cfg["max_us"][5]))
