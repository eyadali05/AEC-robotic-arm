"""
ArmStudioApp - GUI + event loop. Wires config -> hardware -> kinematics -> vision -> planning -> tasks.

Everything v9/v10 did is still here (modes, keys, toolbar, auto-calibration, AUTO_ARUCO patrol, prompt typing,
click-to-pick, click-to-place, neutral / release / stop, minimal view). v11:
  * start-up: the arm starts where it IS (v11 firmware reports its pulses) and glides to HOME slowly; it does
    NOT go to the scan pose by itself any more (press [V] / SCAN when you want it). Heavy start-up work (YOLOE
    load, reach map) waits until that first move is done, and the motion clock pauses during any loop stall,
    so there is no jump at start-up.
  * Esc / Ctrl+C parks the arm at HOME first (`startup.park_on_exit`) -> the next start is jump-free too
  * click a detected object: PICKABLE / CHECK WIDTH objects start PICK; anything else shows WHY on screen
    (no marker nearby, out of reach, too wide ...). Shift+click overrides the zone and width checks.
  * pop-up notifications ("toasts") for every failure, so a click never silently does nothing
  * reach map cached on disk, computed in its own thread (never blocks planning)
v12 (merge of v10.4 + v11):
  * scan pose computed from the gripper-TIP height above the table (scan.tip_height_m, default 12 cm) with the
    arm's kinematics, for the table height set on the slider; Shift+J measures the real tip height with the camera
    and corrects the pose (ScanCalibTask). The gripper is closed at start-up / HOME / SCAN.
  * ONE task per selection: while any motion task runs, clicks and marker keys start nothing (toast: press STOP);
    a double click is ignored; the target is validated (VERIFY_TARGET / CHECK_REACHABILITY) before any motion.
  * firmware without pose report: soft start (one firmware-interpolated move) instead of a streamed jump
  * kept from v10.4: hand-eye calibration [9], detector threshold keys [-]/[=], dry-run / sim banner,
    tilt calibration only at the scan pose, the selected-target tracker
  * slider values (table height, object height, speed, touch offset) are remembered in the config (ui section)
v12.14 (linear rail P1 under the base):
  * the rail lives on the same ESP32 (`armctl/hardware/rail.py`); `RailSync` keeps kinematics and vision in step
    with the ESP32-REPORTED carriage position (vision pauses while it moves and re-anchors afterwards)
  * terminal commands `rail ...` (status / manual home / confirm / go / move / stop / verify ...), handled locally
    - the LLM is never involved in motor control
  * v12.17 workflow: after a successful pick, lazily start MediaPipe, sweep S1 slowly, lock a stable fingertip in
    world coordinates, choose a reachable place-rail position, and run the existing placement task
  * v12.16 workflow foundation: HOME parks the conveyor at its configured absolute home, then the arm; a
    successful pick returns to the exact rail step count saved before search and uses the coordinated place flow
  * terminal auto-pick: if the requested object is not in view (or out of reach from here), `RailSearch` scans the
    whole travel, picks the best rail position with the unchanged grasp planner, moves there, and hands the target
    back to the unchanged auto-pick checks and PickTask
  * the rail never moves while an arm task runs; STOP (B) also stops the rail
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import queue
import re
import sys
import threading
import time
from typing import Optional
import cv2
import numpy as np

from ..config import ArmConfig, ServoLimits, Settings
from ..command_extractor import ExtractorError, extract_target
from ..command_flow import stable_fresh_detections
from ..control.executive import TaskExecutive
from ..control.fsm import FAILED
from ..control.motion import MotionCommander, RobotContext
from ..control.pick_place import PickTask, PlaceTask, target_from_detection
from ..control.rail_search import (AMBIGUOUS, CANCELLED, FOUND, NOT_FOUND, RUNNING, UNREACHABLE, RailAxisCheck,
                                   RailSearch, RailSync, shoulder_overload)
from ..control.workflow import StablePointTracker
from ..hardware.rail import create_rail
from ..control.tasks import HandEyeCalibTask, JointMoveTask, MarkerTouchTask, ScanCalibTask, SoftStartTask
from ..hardware.servo_bridge import ESP32ServoBridge
from ..kinematics.engine import KinematicsEngine
from ..kinematics.grasp_planner import GraspPlanner
from ..kinematics.scan_pose import compute_scan_pose, look_at_point
from ..kinematics.rail_planner import RailPositionPlanner
from ..vision.finger import MediaPipeFingerDetector, FingerWorkerStarting
from ..audio.sounds import SoundPlayer
from ..audio.voice import VoiceInput
from ..vision.system import VisionSystem
from ..types import ObjectTarget
from .hud import button_at, draw_hud
from .panel import ControlPanel

STYLES = ["curved", "arc", "angled"]


class _VoiceText(str):
    """v12.24: a command that came from the microphone (replies are printed, not handed to the System> prompt)."""


class ArmStudioApp:
    MODES = ["MANUAL_JOINT", "MANUAL_IK_XYZ", "AUTO_ARUCO"]
    MAIN_WIN = "Arm Control Studio (1280x720)"

    def __init__(self, settings: Settings):
        self.settings = settings
        urdf = settings.path(settings.urdf_path)
        if not os.path.exists(urdf):
            raise FileNotFoundError(f"Run 'python3 inject_urdf_masses.py' first to generate {urdf}!")
        self.cfg = ArmConfig(settings.path(settings.arm_config_json))
        S = self.cfg.section("startup")
        # one-off CLI switches stay in the app (they are NOT written into the JSON)
        self.scan_on_start = bool(S.get("scan_on_start", False)) if settings._scan_on_start is None \
            else bool(settings._scan_on_start)
        self.park_on_exit = bool(S.get("park_on_exit", True)) if settings._park_on_exit is None \
            else bool(settings._park_on_exit)
        self.limits = ServoLimits(self.cfg)
        print("[LIMITS] joint limits (deg) lo=" + str(np.degrees(self.limits.lo).round(1).tolist())
              + " hi=" + str(np.degrees(self.limits.hi).round(1).tolist()))
        self.bridge = ESP32ServoBridge(settings.serial_port, settings.serial_baud, settings.enable_serial)
        self.kin = KinematicsEngine(urdf, self.cfg, self.limits, gui=settings.pybullet_gui)
        self.vision = VisionSystem(settings, self.cfg, self.kin)
        # v12.14 linear rail (P1): same ESP32; position from its telemetry only
        self.rail = create_rail(self.cfg, self.bridge, settings)
        self.rail_sync = RailSync(self.rail, self.kin, self.vision, self.cfg)
        self._rail_search: Optional[RailSearch] = None
        self._rail_job: Optional[RailAxisCheck] = None
        self._rail_homing: Optional[dict] = None
        self._rail_manual: Optional[dict] = None
        self._rail_home_pending = False             # legacy rail-only home request; kept for compatibility
        self._rail_autohome = None                  # v12.22: pending start-up auto-home (armed in run())
        self._arm_rail_sequence = None               # serialized rail-then-arm moves (never move both axes together)
        self._pick_workflow = None                   # saved rail origin + finger-selected placement state
        self._finger_tracker = None
        self._finger_detector = None                 # MediaPipe object is created only after a verified pickup
        self._finger_last_seq = -1
        self._finger_last_proc_t = 0.0
        self._console_prompt_visible = False
        self._auto_pick_started_label: Optional[str] = None
        self.motion = MotionCommander(self.kin, self.bridge, self.cfg)
        self.planner = GraspPlanner(self.kin, self.cfg)
        self.planner.K, self.planner.D = self.vision.K, self.vision.D        # v12: visibility-aware planning
        self.planner.img_size = (settings.frame_width, settings.frame_height)
        self.panel = ControlPanel(settings.pybullet_gui, self.cfg,
                                  cv_window=(not settings.pybullet_gui) and settings.control_window)
        self.ctx = RobotContext(self.cfg, self.kin, self.vision, self.bridge, self.motion, self.planner,
                                self.panel.read())
        self.executive = TaskExecutive()
        # v12: the gripper starts (and stays at HOME) closed - in the 3D view and on the real arm
        self.kin.gripper_us = int(self.limits.home_gripper_us())
        self._last_click_t = 0.0
        self._ui_saved = None
        self._ui_changed_t = 0.0
        self._update_scan_pose("start-up")

        self.mode_idx = 0
        self.auto_calibrated = False
        self.auto_calib_normals = []
        self.calib_banner = "WAITING FOR MARKER TO AUTO-CALIBRATE... (press [V] for the scan pose)"
        self.kb_joint_delta = np.zeros(5, dtype=np.float64)
        self.trim_idx = 0
        self.patrol_yaws = [0.0, -0.35, 0.35, -0.65, 0.65]
        self.patrol_idx = 0
        self.pose_reference_q = self.kin.current_q.copy()
        self.slider_baseline_rad = self.panel.joint_sliders_rad()

        # view state
        self.minimal = bool(settings.start_minimal_view)
        self.loop_fps = 0.0
        self._t_last_loop = time.time()
        self.toasts = collections.deque(maxlen=4)       # (text, colour, t_expire)
        self.startup_phase = "INIT"
        self._ticks = 0

        # prompt entry
        self.typing = False
        self.typed = ""
        self._console_q: "queue.Queue[str]" = queue.Queue()
        self._command_result_q: "queue.Queue[tuple]" = queue.Queue()
        command_cfg = self.cfg.section("command")
        self._console_ack = threading.Event()
        self._console_enabled = bool(command_cfg.get("enabled", True) and
                                     sys.stdin is not None and sys.stdin.isatty())
        self._auto_pick_request = None
        self._init_voice_and_sound(settings, command_cfg)
        if self._console_enabled or self.voice is not None:
            # the LLM worker also serves voice commands (even when there is no interactive terminal)
            threading.Thread(target=self._command_worker, daemon=True, name="object-command-llm").start()
        if self._console_enabled:
            threading.Thread(target=self._console_reader, daemon=True, name="console").start()
        elif command_cfg.get("enabled", True):
            self._console_write("[System] Interactive terminal input is unavailable; launch from a terminal to use System>.")

        # detector pre-flight; the (heavy) model load waits until the first move is done
        self.vision.detector.startup_check(float(S.get("detector_preload_delay_s", 0.0)), hold_for_startup=True)

        self._reach_future = None
        self._reach_result = None
        self._reach_started = False
        self._reach_z = None                 # table height the current reach band was computed for (v12.6)

        cv2.namedWindow(self.MAIN_WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.MAIN_WIN, settings.frame_width, settings.frame_height)
        cv2.setMouseCallback(self.MAIN_WIN, self.on_mouse_click)

    # v9 alias so old snippets keep working
    @property
    def traj(self):
        return self.executive

    # ------------------------------------------------------------------ notifications
    def toast(self, text: str, level: str = "info", seconds: float = 4.0):
        col = {"info": (0, 220, 255), "ok": (0, 255, 120), "warn": (0, 170, 255), "error": (80, 80, 255)}.get(level,
                                                                                                          (255, 255, 255))
        self.toasts.append((text, col, time.time() + seconds))
        print(f"[{level.upper()}] {text}")

    # ------------------------------------------------------------------ console prompt thread
    @staticmethod
    def _console_write(message: str, *, newline: bool = True):
        """Write only the small interactive console UI to the real terminal (all diagnostics go to arm_log.txt)."""
        stream = getattr(sys, "__stdout__", None)
        if stream is None:
            return
        try:
            stream.write(str(message) + ("\n" if newline else ""))
            stream.flush()
        except Exception:
            pass

    def _console_reply(self, message: str):
        if getattr(self, "_voice_reply", False):
            # a voice command: print it like a progress line; the System> prompt is not waiting for this reply
            self._console_event(f"[System] {message}")
            return
        if not getattr(self, "_console_enabled", False):
            return
        self._console_write(f"[System] {message}")
        ack = getattr(self, "_console_ack", None)
        if ack is not None:
            ack.set()

    def _console_reader(self):
        self._console_write("[System] Ready. Enter a natural-language pick request; type 'exit' to close terminal input.")
        while True:
            try:
                self._console_write("System> ", newline=False)
                self._console_prompt_visible = True
                line = sys.stdin.readline()
                self._console_prompt_visible = False
            except Exception:
                return
            if line == "":
                self._console_write("\n[System] Terminal input closed; the arm application is still running.")
                return
            raw = line.rstrip("\r\n")
            if raw.strip().lower() in {"exit", "quit", "/exit"}:
                self._console_write("[System] Terminal input closed; the arm application is still running.")
                return
            self._console_q.put(raw)
            # Let the GUI thread handle the LLM result and print one concise response before prompting again.
            self._console_ack.wait()
            self._console_ack.clear()

    def _command_worker(self):
        """Run Ollama extraction off the GUI/control thread; only return results through a queue."""
        C = dict(self.cfg.section("command"))
        while True:
            try:
                raw = self._console_q.get()
            except Exception:
                return
            if raw.strip().lower() in {"/cancel", "cancel search"}:
                self._command_result_q.put(("cancel", raw, None))
                continue
            command = " ".join(raw.strip().lower().replace("-", " ").split())
            command = re.sub(r"[^a-z0-9 ]+", " ", command)
            command = " ".join(command.split())
            # v12.24: spoken (or typed) stop / cancel never goes through the LLM
            if command in {"stop", "stop stop", "stop it", "stop now", "stop the robot", "stop the arm",
                           "emergency stop", "halt", "freeze"}:
                self._command_result_q.put(("stop", raw, None))
                continue
            if command in {"cancel", "cancel search", "cancel that", "never mind", "nevermind"}:
                self._command_result_q.put(("cancel", raw, None))
                continue
            home_commands = {
                "home", "go home", "go to home", "return home", "home position", "move home",
                "send the robot home", "send robot home", "go back home", "back to home",
                "return to home", "move to home", "go to the home position", "go to home position",
                "please go home", "please return home", "robot go home", "arm go home",
            }
            if command == "confirm placement":
                self._command_result_q.put(("confirm_placement", raw, None))
                continue
            if command in home_commands:
                self._command_result_q.put(("home", raw, None))
                continue
            if raw.strip().lower().split()[:1] == ["rail"]:
                # v12.14: rail commands are handled locally; the LLM never controls a motor
                self._command_result_q.put(("rail", raw, None))
                continue
            if not raw.strip():
                self._command_result_q.put(("clear", None, None))
                continue
            try:
                target = extract_target(
                    raw,
                    model=str(C.get("model", "qwen2.5:0.5b-instruct")),
                    host=str(C.get("host", "http://127.0.0.1:11434")),
                    gpu_layers=int(C.get("gpu_layers", 0)),
                    timeout=int(C.get("timeout_s", 45)),
                )
                self._command_result_q.put(("target", raw, target))
            except (ExtractorError, ValueError) as exc:
                self._command_result_q.put(("error", raw, str(exc)))
            except Exception as exc:
                self._command_result_q.put(("error", raw, f"Unexpected extractor error: {exc}"))

    def _scan_pose_near(self) -> bool:
        q_scan = self.kin.scan_q.copy()
        q_scan[4] = 0.0  # the application uses S5=0 for the camera-safe scan posture
        delta_deg = np.abs(np.degrees(self.kin.current_q - q_scan))
        tol = float(self.cfg.section("command").get("scan_pose_tolerance_deg", 10.0))
        return bool(float(np.max(delta_deg)) <= tol)

    def _scan_pose_ready(self) -> bool:
        return self._scan_pose_near() and self.kin.is_settled()

    def _drain_command_results(self):
        try:
            self._drain_command_results_inner()
        finally:
            self._voice_reply = False

    def _drain_command_results_inner(self):
        while True:
            try:
                kind, raw, value = self._command_result_q.get_nowait()
            except queue.Empty:
                break
            self._voice_reply = isinstance(raw, _VoiceText)
            if kind == "stop":
                self._press("stop")                     # plays the stop note
                self._console_reply("STOP: arm and rail stopped.")
                continue
            if kind == "error":
                self._sound("fail")
                self.toast(f"Command extractor failed: {value}", "error", 8.0)
                print(f"[COMMAND ERROR] {value}")
                self._console_reply(f"Command extractor failed: {value}")
                continue
            if kind == "clear":
                self._fb_quiet = True
                self._auto_pick_request = None
                self.set_prompt("")
                self.toast("YOLO prompt cleared", "info", 2.0)
                self._console_reply("YOLO prompt cleared.")
                continue
            if kind == "cancel":
                self._fb_quiet = True
                self._sound("stop")
                self._auto_pick_request = None
                self._rail_interrupt("search cancelled")
                self.toast("Automatic target search cancelled", "warn", 2.5)
                self._console_reply("Target search cancelled.")
                continue
            if kind == "rail":
                self._rail_cli(str(raw))
                continue
            if kind == "confirm_placement":
                wf = self._pick_workflow
                self._console_reply("Placement is automatic after a stable fingertip and hand withdrawal; no confirmation needed.")
                continue
            if kind == "home":
                started = self.trigger_home()
                self._sound("ack" if started else "fail")
                if started:
                    self._console_reply("HOME sequence started. The app will verify the conveyor position before moving the arm; check the status for full or partial HOME.")
                else:
                    self._console_reply("HOME did not start. Check the warning shown in the app; the arm must be idle and the rail controller available.")
                continue
            if kind != "target":
                continue
            target = str(value or "").strip()
            if not target:
                self._sound("fail")
                self.toast("The command did not contain a clear object target", "warn", 4.0)
                print(f"[COMMAND] No target extracted from: {raw}")
                self._console_reply("No clear object name was found. Try a shorter command such as 'pick the blue box'.")
                continue
            if len(target) > 80 or any(ch in target for ch in "\r\n\0"):
                self._sound("fail")
                self.toast("The extracted target was invalid or too long; not sent to YOLOE", "error", 5.0)
                self._console_reply("The extracted target was invalid or too long; it was not sent to vision.")
                continue
            if self.executive.is_busy() or self.ctx.held is not None or self.startup_phase != "DONE" \
                    or self._rail_busy():
                why = "arm is busy" if self.executive.is_busy() else (
                    "the arm is already holding an object" if self.ctx.held is not None else
                    "start-up is not complete" if self.startup_phase != "DONE" else "the rail is moving / searching")
                self._sound("fail")
                self.toast(f"Target '{target}' extracted, but auto-pick was not armed because {why}. Try again when ready.",
                           "warn", 6.0)
                print(f"[COMMAND] extracted '{target}' but refused auto-pick: {why}")
                self._console_reply(f"Recognized '{target}', but did not start: {why}.")
                continue

            if self._auto_pick_request is not None:
                self._fb_quiet = True                   # replaced by this command: no "failed" note for the old one
            # Natural-language picking is a one-shot task; do not let AUTO_ARUCO patrol compete for the arm.
            self.mode_idx = 0
            # Use the exact same prompt path as the T key; this updates YOLOE and the visible HUD prompt.
            self.set_prompt(target, preserve_auto_pick=True)
            C = self.cfg.section("command")
            if not bool(C.get("auto_pick", True)):
                print(f"[COMMAND] YOLOE is searching for '{target}' (automatic pick disabled in config)")
                self._console_reply(f"Vision target set to '{target}'; automatic picking is disabled in settings.")
                continue
            issue = self.rail_sync.geometry_issue() if bool(self.cfg.section("rail").get("enabled", True)) else ""
            if issue:
                self._sound("fail")
                self._console_reply(f"Search not started: {issue}")
                self.toast(issue, "warn", 8.0)
                continue
            warn = self.rail_sync.geometry_warning() if bool(self.cfg.section("rail").get("enabled", True)) else ""
            if warn:
                print(f"[RAIL] advisory (not blocking, camera feedback is primary): {warn}")
            now = time.time()
            rail_home_steps, rail_why = self._rail_step_anchor_status()
            if bool(self.cfg.section("rail").get("enabled", True)) and rail_home_steps is None:
                self._auto_pick_request = None
                self._sound("fail")
                self.toast(f"Automatic conveyor search refused: {rail_why}.", "error", 9.0)
                self._console_reply(f"Search not started: {rail_why}.")
                continue
            self._auto_pick_request = {
                "target": target,
                "rail_home_steps": rail_home_steps,  # exact ESP32-reported origin before RailSearch moves the carriage
                "started_at": now,
                "deadline": now + float(C.get("search_timeout_s", 60.0)),
                "state": "searching" if self._scan_pose_ready() else "waiting_scan",
                "prompt_set_at": now,
                "not_pickable_reported": False,
            }
            print(f"[COMMAND] extracted target: '{target}' -> YOLOE prompt set")
            self.executive.status_message = f"COMMAND SEARCH: {target}"
            if self._auto_pick_request["state"] == "waiting_scan":
                if bool(C.get("auto_scan", True)):
                    self._auto_pick_request["state"] = "moving_to_scan"
                    self.toast(f"Searching for '{target}' — moving to scan pose first", "info", 4.0)
                    self.trigger_scan_pose()
                else:
                    self.toast(f"YOLOE searching for '{target}'. Press V to move to scan pose.", "info", 5.0)
            else:
                self.toast(f"YOLOE searching for '{target}' — waiting for a stable detection", "info", 4.0)
            self._console_reply(f"Searching for '{target}'. Waiting for one stable, pickable match.")

    def _auto_pick_tick(self):
        """Auto-pick only one fresh, stable, unique and normally-pickable detection for a terminal command."""
        req = self._auto_pick_request
        if req is None:
            return
        now = time.time()
        search = getattr(self, "_rail_search", None)
        if search is not None:                       # v12.14: the rail search owns this request for now
            self._rail_search_step(req, search, now)
            return
        if now > float(req["deadline"]):
            if req.get("phase") == "reconfirm" and self._retry_reconfirm(req):
                return
            self._auto_pick_request = None
            self.executive.status_message = "COMMAND SEARCH TIMED OUT"
            if req.get("phase") == "reconfirm":
                msg = (f"'{req['target']}' was not reconfirmed from the new rail position - no pickup started")
                self.toast(msg, "warn", 6.0)
                ev = getattr(self, "_console_event", None)
                if ev is not None:
                    ev(f"[SEARCH] {msg}")
                return
            self.toast(f"Could not find a stable pickable '{req['target']}' before timeout", "warn", 6.0)
            return
        if self.ctx.held is not None:
            self._auto_pick_request = None
            self.toast("Automatic pick cancelled: the gripper is already holding an object", "warn", 4.0)
            return
        if self.executive.is_busy() or self.startup_phase != "DONE":
            self._pick_wait(req, now, "start-up sequence is still running" if self.startup_phase != "DONE"
                            else "the arm is still busy with a task")
            return

        if req["state"] in ("waiting_scan", "moving_to_scan"):
            if self._scan_pose_near():
                if self.kin.is_settled():
                    req["state"] = "searching"
                    req["prompt_set_at"] = now
                    self.toast(f"Scan pose ready — looking for '{req['target']}'", "info", 3.0)
                else:
                    self._pick_wait(req, now, "the arm is at the scan pose but still settling")
                return  # the arm may be at the pose but still settling
            if req["state"] == "waiting_scan":
                self._pick_wait(req, now, "the arm is not at the scan pose - press V")
                return
            # Give the commanded scan movement time to finish before declaring failure.
            if not self.executive.is_busy() and now - float(req["started_at"]) > 15.0:
                self._auto_pick_request = None
                self.toast("Could not reach the scan pose; automatic pick cancelled", "error", 5.0)
            return

        if req["state"] != "searching":
            return
        rail, sync = getattr(self, "rail", None), getattr(self, "rail_sync", None)
        if ((rail is not None and rail.running) or (sync is not None and sync.motion_active)
                or getattr(self, "_rail_job", None) is not None):
            self._pick_wait(req, now, "the conveyor is moving (vision resumes when it has stopped)"
                            if (rail is not None and rail.running) else
                            "a rail check/move is still finishing - vision is paused until it settles")
            return          # wait until the conveyor has stopped and vision has resumed before judging / picking
        if self.cfg.section("rail").get("enabled", True) and self.rail_sync.geometry_issue():
            self._auto_pick_request = None
            self.toast(self.rail_sync.geometry_issue(), "error", 8.0)
            return
        if not self._scan_pose_ready():
            self._auto_pick_request = None
            self.toast("Arm left the scan pose; automatic search cancelled for safety", "warn", 5.0)
            return

        batch = self.vision.detector.latest()
        expected = str(req["target"]).strip().lower()
        batch_prompt = str(getattr(batch, "prompt", "")).strip().lower()
        if batch_prompt != expected:
            det = self.vision.detector
            self._pick_wait(req, now, f"YOLOE has no results for '{expected}' yet (detector: "
                                      f"{getattr(det, 'state', '?')}, {getattr(det, 'status', '?')}, "
                                      f"{float(getattr(det, 'fps', 0.0) or 0.0):.1f} fps)")
            return  # don't act on results left over from the previous YOLO prompt

        C = self.cfg.section("command")
        min_obs = max(1, int(C.get("min_observations", self.cfg.section("tracking").get("min_obs", 5))))
        max_age = max(0.1, float(C.get("max_detection_age_s", 0.75)))
        min_conf = float(C.get("min_confidence", self.cfg.section("yolo").get("conf", 0.15)))
        detections = stable_fresh_detections(
            self.vision.detections,
            now=now,
            prompt_set_at=float(req["prompt_set_at"]),
            max_age_s=max_age,
            min_observations=min_obs,
            min_confidence=min_conf,
            keep_confidence=float(self.cfg.section("yolo").get("conf_keep", 0.09)),
        )

        # Multiple identical matches are ambiguous without a spatial instruction mapped to a track.
        # Do not guess which cup/box the user meant.
        if len(detections) > 1 and bool(C.get("require_single_candidate", True)):
            self._auto_pick_request = None
            self.toast(f"Found {len(detections)} stable '{req['target']}' objects. Click the one you want to pick.",
                       "warn", 6.0)
            return
        if detections and req.get("phase") == "reconfirm" and req.get("expected_base_xy") is not None:
            detections = self._reconfirm_filter(req, detections)
        if not detections:
            hook = getattr(self, "_rail_not_visible_check", None)
            if hook is not None:
                hook(req, batch, now)
            if getattr(self, "_rail_search", None) is None and self._auto_pick_request is req:
                n = len(req.get("frames_checked", ()))
                seen = any(float(getattr(d, "t_frame", 0.0)) >= float(req["prompt_set_at"])
                           for d in self.vision.detections)
                self._pick_wait(req, now, (f"'{expected}' is detected but not stable/confident yet" if seen else
                                           f"no '{expected}' in view yet ({n} fresh frame(s) checked)"))
            return
        det = max(detections, key=lambda d: float(d.conf))
        if not req.get("reach_logged") and getattr(det, "base_xyz", None) is not None:
            r = float(np.linalg.norm(np.asarray(det.xy_smooth if getattr(det, "xy_smooth", None) is not None else det.base_xyz[:2])))
            self._console_event(f"[REACH] {det.label}: {r*100:.1f} cm horizontal distance from base; {getattr(det, 'pick_status', 'unknown')} (reach ring is approximate; IK decides)")
            req["reach_logged"] = True
        if not getattr(det, "pickable", False):
            hook = getattr(self, "_rail_reposition_check", None)
            if hook is not None and hook(req, det, now):
                return
            self._auto_pick_request = None
            reason = str(getattr(det, "pick_status", "not pickable"))
            self.toast(f"Detected '{req['target']}', but it is not pickable: {reason}. No movement started.",
                       "warn", 7.0)
            return
        if bool(self.cfg.section("rail").get("enabled", True)):
            anchor, rail_why = self._rail_step_anchor_status()
            if anchor is None:
                transient = (self.rail.available and self.rail.homed and self.rail.enabled
                             and not self.rail_sync.geometry_issue())
                if transient:
                    self._pick_wait(req, now, f"waiting for fresh rail position telemetry ({rail_why})")
                    return                      # conveyor still stopping / telemetry refreshing: try next tick
                self._auto_pick_request = None
                self.toast(f"Detected '{req['target']}', but the pickup cannot start: {rail_why}", "error", 9.0)
                self._console_event(f"[ARM] Pickup not started: {rail_why}.")
                return
        pre = getattr(self, "_rail_precheck_pick", None)
        if pre is not None and pre(req, det, now):
            return
        if self.trigger_pick(det, override=False):
            self._auto_pick_request = None
            print(f"[COMMAND AUTO-PICK] started '{det.label}' track #{det.track_id} conf={det.conf:.2f}")
            ev = getattr(self, "_console_event", None)
            if ev is not None:
                self._auto_pick_started_label = str(det.label)
                ev(f"[ARM] Picking up {det.label} ...")


    def _pick_wait(self, req: dict, now: float, why: str):
        """v13: a command search that is waiting says WHY (console + terminal), after 3 s and then every 8 s."""
        if req.get("wait_why") != why:
            req["wait_why"], req["wait_since"], req["wait_logged"] = why, now, None
            return
        last = req.get("wait_logged")
        if now - float(req["wait_since"]) < 3.0 or (last is not None and now - float(last) < 8.0):
            return
        req["wait_logged"] = now
        msg = f"[SEARCH] '{req['target']}': waiting - {why}"
        print(msg)
        ev = getattr(self, "_console_event", None)
        if ev is not None:
            ev(msg)

    def _reconfirm_filter(self, req: dict, detections):
        """After a rail move: which fresh detections are the object the search found?

        v12.14 required the re-detection within reconfirm_radius_m of the position PREDICTED from the rail model.
        v12.22 (camera-primary): the prediction only associates. With one stable match of the requested object (the
        default single-candidate mode already refuses ambiguous scenes) that fresh camera measurement IS the target,
        wherever the imperfect rail model predicted it. With several matches the one nearest the prediction is used
        (within a wider radius), so a different object is never picked because the rail drifted."""
        radius = float(self.cfg.section("rail").get("reconfirm_radius_m", 0.05))
        exp = np.asarray(req["expected_base_xy"], dtype=float)

        def err(d):
            xy = d.xy_smooth if getattr(d, "xy_smooth", None) is not None else d.base_xyz[:2]
            return float(np.linalg.norm(np.asarray(xy, float)[:2] - exp))

        if not self.rail_sync.camera_primary:
            return [d for d in detections if err(d) <= radius]
        if len(detections) == 1:
            e = err(detections[0])
            if e > radius and not req.get("prediction_error_logged"):
                req["prediction_error_logged"] = True
                self._console_event(f"[VISION] Target re-measured {e*100:.1f} cm from the rail-model prediction - "
                                    f"using the camera measurement (rail geometry is advisory).")
            return list(detections)
        near = sorted((err(d), i) for i, d in enumerate(detections) if err(d) <= 2.0 * radius)
        return [detections[near[0][1]]] if near else []

    # ================================================================== v12.24 voice commands + sound feedback
    def _init_voice_and_sound(self, settings, command_cfg):
        """Speaker notes and the microphone. Neither is required: if a library or device is missing the app runs
        exactly as before and says why."""
        S = dict(self.cfg.section("sound"))
        if getattr(settings, "_sound", None) is False:
            S["enabled"] = False
        self.sound = SoundPlayer(S)
        self.voice = None
        self._voice_reason = ""
        self._voice_last_heard = ("", 0.0)
        V = dict(self.cfg.section("voice"))
        if getattr(settings, "_voice_mode", None):
            V["mode"] = settings._voice_mode
        if getattr(settings, "_voice", None) is False or not bool(V.get("enabled", True)):
            self._voice_reason = "voice commands are switched off"
        elif not bool(command_cfg.get("enabled", True)):
            self._voice_reason = "voice needs the command LLM (command.enabled = false)"
        else:
            try:
                self.voice = VoiceInput(V, settings.base_dir, is_speaker_busy=self.sound.busy,
                                        prompt_fn=self._voice_prompt)
                self.voice.start()
            except Exception as e:
                self.voice, self._voice_reason = None, f"voice could not start: {e}"
        if self._voice_reason:
            print(f"[VOICE] {self._voice_reason}")

    def _sound(self, name: str) -> None:
        player = getattr(self, "sound", None)
        if player is not None:
            player.play(name)

    def _voice_prompt(self) -> str:
        """Words the speech model should expect: the object names this arm usually picks (better recognition)."""
        names = []
        for src in (str(self.cfg.section("yolo").get("default_prompt", "")), str(self.vision.detector.prompt or "")):
            for part in re.split(r"[,|]", src):
                p = " ".join(part.split()).strip()
                if p and p.lower() not in [n.lower() for n in names]:
                    names.append(p)
        names = names[:8] or ["blue cube", "toy"]
        return "Commands for a robot arm: " + " ".join(f"Pick up the {n}." for n in names) + " Go home. Stop."

    def _voice_arm(self) -> None:
        v = getattr(self, "voice", None)
        if v is None:
            self.toast(f"Voice is not available: {getattr(self, '_voice_reason', '') or 'not started'}", "warn", 5.0)
            return
        if v.mode == "continuous":
            self.toast("Voice is always listening (continuous mode) - just speak", "info", 3.0)
            return
        ok, why = v.arm()
        if not ok:
            self._sound("nothing")
            self.toast(f"Voice not ready: {why}", "warn", 4.0)

    def _voice_tick(self) -> None:
        """Voice events (from the microphone threads) are handled here, on the GUI thread."""
        v = getattr(self, "voice", None)
        if v is None:
            return
        while True:
            try:
                ev = v.events.get_nowait()
            except queue.Empty:
                break
            kind = ev[0]
            if kind == "ready":
                self._sound("ready")
                how = "say a command" if v.mode == "continuous" else "press ENTER in the camera window, then speak"
                self.toast(f"Voice ready - {how} (e.g. 'pick the blue cube')", "ok", 6.0)
                self._console_event(f"[VOICE] Ready ({ev[1]}; {v.mic_desc or 'microphone starting'}): {how}.")
            elif kind == "error":
                self._sound("fail")
                self._voice_reason = str(ev[1])
                self.toast(f"Voice unavailable: {ev[1]}", "error", 9.0)
                self._console_event(f"[VOICE] Unavailable: {ev[1]}")
            elif kind == "listening":
                self._sound("listen")
            elif kind == "speech_start":
                self._sound("speech_start")
            elif kind == "heard":
                self._sound("heard")
            elif kind == "nothing":
                self._sound("nothing")
                self.toast(f"Voice: {ev[1]} - press ENTER and try again", "warn", 4.0)
            elif kind == "transcript":
                text = str(ev[1])
                self._voice_last_heard = (text, time.time())
                self.toast(f'Heard: "{text}"', "info", 5.0)
                self._console_event(f'[VOICE] Heard: "{text}"')
                self._console_q.put(_VoiceText(text))

    def _feedback_tick(self) -> None:
        """Notes for the life of an automatic pick request (typed or spoken): started -> found / failed."""
        cur = self._auto_pick_request
        prev = getattr(self, "_fb_req", None)
        if cur is prev:
            return
        if prev is not None and not getattr(self, "_fb_quiet", False):
            self._sound("found" if self._auto_pick_started_label else "fail")
        if cur is not None:
            self._sound("searching")
        self._fb_req = cur
        self._fb_quiet = False

    def _draw_voice_status(self, frame) -> None:
        v = getattr(self, "voice", None)
        if v is None and not getattr(self, "_voice_reason", ""):
            return
        txt = v.status_text() if v is not None else "VOICE OFF"
        heard, t_heard = getattr(self, "_voice_last_heard", ("", 0.0))
        if heard and time.time() - t_heard < 8.0:
            txt = f'HEARD: "{heard}"'
        active = v is not None and v.state in ("listening", "speech", "thinking")
        col = (0, 255, 120) if active else ((0, 220, 255) if v is not None and v.stt.state == "ready" else (150, 150, 150))
        if self.minimal:
            x0, y0 = 15, frame.shape[0] - 36
        else:
            x0, y0 = 910, 186
        (tw, _th), _ = cv2.getTextSize(txt[:40], cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        cv2.rectangle(frame, (x0, y0), (min(x0 + tw + 20, frame.shape[1] - 15), y0 + 28),
                      (0, 90, 0) if active else (25, 25, 25), -1)
        cv2.putText(frame, txt[:40], (x0 + 10, y0 + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1, cv2.LINE_AA)

    # ================================================================== v12.14 linear rail (P1)
    def _console_event(self, message: str):
        """An asynchronous progress line at the System> prompt (detailed copy in arm_log.txt)."""
        print(message)
        if not getattr(self, "_console_enabled", False) or not bool(self.cfg.section("rail").get("console_progress", True)):
            return
        if getattr(self, "_console_prompt_visible", False):
            self._console_write("\r" + message + " " * 4)
            self._console_write("System> ", newline=False)
        else:
            self._console_write(message)

    def _rail_arm_ok(self):
        """The arm must stand still at the scan pose, idle and empty-handed, while the rail searches."""
        if self.executive.is_busy():
            return False, f"{self.executive.task.name} is running"
        if self.ctx.held is not None:
            return False, "the gripper is holding an object"
        if self.startup_phase != "DONE":
            return False, "start-up is not complete"
        if not self._scan_pose_near():
            return False, "the arm is not at the scan pose"
        return True, "ok"

    def _rail_tool_arm_ok(self):
        if self.executive.is_busy():
            return False, f"{self.executive.task.name} is running"
        if self.ctx.held is not None:
            return False, "the gripper is holding an object"
        if getattr(self, "_arm_rail_sequence", None) is not None:
            return False, "an arm/conveyor sequence is running"
        if self.startup_phase != "DONE":
            return False, "start-up is not complete"
        return True, "ok"

    def _rail_busy(self) -> bool:
        return bool(self.rail.running or self._rail_search is not None or self._rail_job is not None)

    def _rail_interrupt(self, why: str):
        """STOP / a manual arm command: end any rail activity and stop the carriage (decelerating)."""
        if self._rail_search is not None:
            self._rail_search.cancel(why)
            self._rail_search = None
            self._console_event(f"[SEARCH] Rail search stopped ({why}).")
        if self._rail_job is not None:
            self.rail_sync.geometry_verified = False
            self.rail_sync.optical_offset_base[:] = 0.0
            self._rail_job = None
        if self.rail.running:
            self.rail.stop()
            self._console_event(f"[RAIL] Stop requested ({why}).")
        self._rail_manual = None

    def _rail_still_moving(self, what: str) -> bool:
        """The arm does not start a move while the rail carriage is still decelerating (try again a moment later)."""
        rail = getattr(self, "rail", None)
        if rail is not None and rail.status.running:
            self.toast(f"Rail is stopping - {what} ignored, try again in a moment", "warn", 3.0)
            return True
        return False

    def _sys_tick(self, now: float):
        """v13 firmware diagnostics: poll SYS? every 2 s and explain PCA9685 resets / ESP32 reboots / I2C trouble."""
        b = getattr(self, "bridge", None)
        if (b is None or not getattr(b, "connected", False) or getattr(b, "sys_supported", None) is False
                or not callable(getattr(b, "request_sys", None))):
            return                                  # no link / pre-v13 firmware / a bridge without diagnostics
        try:
            self._sys_report(b, now)
        except Exception as e:                      # diagnostics must never disturb the control loop
            print(f"[ESP32] diagnostics skipped: {e}")

    def _sys_report(self, b, now: float):
        if now - getattr(self, "_sys_last_poll", 0.0) >= 2.0:
            self._sys_last_poll = now
            b.request_sys()
        events, b.sys_events = list(getattr(b, "sys_events", [])), []
        for line in events:
            if line.startswith("SYS:PCA_RESET"):
                msg = ("[POWER] The PCA9685 servo board reset (its outputs went OFF - that is the arm 'collapsing'). "
                       "Firmware re-armed it and restored the pose. Cause is electrical: servo/PCA supply dipping "
                       "or no common GND between ESP32, PCA9685, servo PSU and stepper driver.")
                self.toast("Servo board reset (power dip) - pose restored; check servo supply & common GND",
                           "error", 8.0)
            elif line.startswith("SYS:I2C_RECOVERED"):
                msg = ("[POWER] I2C bus to the PCA9685 was disturbed and recovered (often stepper wiring noise "
                       "near SDA/SCL - route them apart, keep I2C wires short).")
            else:
                msg = f"[ESP32] {line}"
            print(msg)
            self._console_event(msg)
        info, t_info = getattr(b, "sys_info", {}), float(getattr(b, "sys_info_time", 0.0))
        if not info or t_info <= getattr(self, "_sys_seen_t", 0.0):
            return
        self._sys_seen_t = t_info
        try:
            up = int(info.get("uptime_ms", "0"))
        except ValueError:
            up = 0
        prev = getattr(self, "_sys_prev_uptime", None)
        self._sys_prev_uptime = up
        if prev is None:
            reason = info.get("reset", "?")
            print(f"[ESP32] firmware v{info.get('fw', '?')}, last reset: {reason}, stepper on core "
                  f"{info.get('rail_core', '?')}")
            if reason in ("BROWNOUT", "TASK_WDT", "INT_WDT", "PANIC", "WDT"):
                self._console_event(f"[POWER] ESP32 had restarted ({reason}) before this session.")
        elif up + 1500 < prev:
            reason = info.get("reset", "?")
            msg = (f"[POWER] The ESP32 REBOOTED (reason: {reason}). The rail is NOT HOMED now - home and confirm "
                   f"it again." + (" BROWNOUT = its supply dipped: power it separately / add a capacitor."
                                   if reason == "BROWNOUT" else ""))
            print(msg)
            self._console_event(msg)
            self.toast(f"ESP32 rebooted ({reason}) - re-home the rail", "error", 10.0)

    def _rail_tick(self):
        now = time.time()
        self.rail_sync.tick(now)
        self._sys_tick(now)
        for msg in self.rail.drain_events():
            self._console_event(f"[RAIL] {msg}")
        for msg in self.rail_sync.events:                       # v12.15: e.g. the automatic direction check
            self._console_event(f"[RAIL] {msg}")
            if "INVERTED" in msg:
                self.toast("RAIL DIRECTION INVERTED - type 'rail flip' at the System> prompt, then restart",
                           "error", 10.0)
        self.rail_sync.events.clear()
        # safety: the rail must never move while an arm task runs (all rail commands are refused then; this
        # catches anything unexpected)
        if self.rail.running and self.executive.is_busy():
            self.rail.stop()
            self.executive.abort("rail moved during an arm task")
            self.toast("Rail motion during an arm task - rail stopped and the task aborted", "error", 6.0)
        h = self._rail_homing
        if h is not None and h.get("stage") == "confirming":
            st = self.rail.status
            auto = bool(h.get("auto"))
            # the start-up auto-home was not typed at the prompt: it must not consume the prompt's reply slot
            say = self._console_event if auto else self._console_reply
            if st.t > h["t"] and st.homed and st.enabled and st.cur == 0:
                self._rail_homing = None
                self._console_event("[RAIL] Start-up homing confirmed (carriage = reference mark)." if auto
                                    else "[RAIL] Homing confirmed.")
                self._console_event("[RAIL] Position: 0 steps / 0 mm")
                self.toast("RAIL HOMED at the reference mark (0 mm)", "ok", 4.0)
                if self.rail_sync.camera_primary:
                    say("[RAIL] HOMED and ready - automatic picking can start now (camera feedback is primary; "
                        "'rail verify' is optional).")
                else:
                    say("[RAIL] HOMED. Press V, wait for scan pose, then run rail verify before automatic picking.")
            elif now - h["t"] > 3.0:
                self._rail_homing = None
                say(f"[RAIL] Homing confirmation failed: {self.rail.describe()}"
                    + (" - home it by hand: 'rail home', then 'rail confirm'." if auto else ""))
        self._rail_autohome_tick(now)
        m = self._rail_manual
        if m is not None and self.rail.move is not None and self.rail.move.finished:
            if not self.rail.move.ok:
                self._rail_manual = None
                self._console_event(f"[RAIL] Move failed: {self.rail.move.reason or self.rail.move.state}")
            elif self.rail_sync.settled(now):
                self._rail_manual = None
                self._console_event(f"[RAIL] Position reached: {self.rail.position_steps} steps / "
                                    f"{self.rail.position_mm:.1f} mm")
        if getattr(self, "_rail_home_pending", False) and not self.rail.running \
                and not self.rail_sync.motion_active and not self.executive.is_busy():
            self._rail_send_home()
        job = self._rail_job
        if job is not None:
            res = job.tick(now)
            if res != RUNNING:
                self._rail_job = None
                lvl = "ok" if res == FOUND else "warn"
                self._console_event(f"[RAIL] Axis check: {job.reason}")
                self.toast(f"RAIL CHECK: {job.reason}", lvl, 8.0)

    def _rail_cli(self, raw: str):
        """`rail ...` at the System> prompt. Exactly one _console_reply per command (the prompt waits for it)."""
        parts = raw.strip().split()
        cmd = parts[1].lower() if len(parts) > 1 else "status"
        arg = parts[2] if len(parts) > 2 else None
        rail, units = self.rail, self.rail.units
        R = self.cfg.section("rail")

        def reply(msg):
            print(f"[RAIL CLI] {raw!r} -> {msg}")
            self._console_reply(msg)

        if cmd in ("help", "?"):
            reply("rail status | home (manual reference) | confirm | cancel | enable | disable | go <mm> | "
                  "move <+-mm> | ophome (rail only) | sethome | gohome (arm + rail) | stop | kill | verify | flip")
            return
        if cmd == "flip":
            # v12.15: reverse the modelled rail direction in all four URDFs (tools/configure_rail_urdf.py)
            if self._rail_busy() or self.executive.is_busy():
                reply("[RAIL] Not now: the arm or the rail is busy.")
                return
            new_dir = "-x" if self.kin.rail_axis_base()[0] > 0 else "+x"
            import subprocess
            tool = self.settings.path(os.path.join("tools", "configure_rail_urdf.py"))
            try:
                out = subprocess.run([sys.executable, tool, "--direction", new_dir, "--travel", str(self.rail.units.max_m)], capture_output=True, text=True,
                                     timeout=30, cwd=self.settings.base_dir)
                ok = out.returncode == 0
                print(out.stdout + out.stderr)
            except Exception as e:
                ok, out = False, None
                print(f"[RAIL] flip failed: {e}")
            if ok:
                self.rail_sync.direction_state = "RESTART"
                self.rail_sync.direction_detail = "the rail direction was changed - restart the application"
                reply(f"[RAIL] Rail direction set to {new_dir.upper()} in the URDF files. RESTART the application "
                      f"now (automatic rail use is blocked until then), re-home, then check with 'rail verify'.")
            else:
                reply("[RAIL] Could not change the URDF files - run 'python tools/configure_rail_urdf.py "
                      f"--direction {new_dir}' yourself and restart.")
            return
        if cmd == "status":
            d = self.rail_sync.direction_state
            dtxt = {"ok": " | direction OK", "INVERTED": " | DIRECTION INVERTED ('rail flip')",
                    "RESTART": " | restart needed (direction changed)", "mismatch": " | direction/scale mismatch"
                    }.get(d, "")
            axis = "+X" if self.kin.rail_axis_base()[0] > 0 else "-X"
            reply(rail.describe() + f" | model axis {axis}{dtxt}"
                  + (f" | search running ({self._rail_search.state})" if self._rail_search else "")
                  + (" | geometry: " + (self.rail_sync.geometry_issue()
                                         or (("camera-primary, advisory: " + self.rail_sync.geometry_warning())
                                             if self.rail_sync.geometry_warning() else "verified / simulation"))))
            return
        if not rail.available:
            reply(f"[RAIL] Not available: {rail.unavailable_reason}")
            return
        if cmd == "stop":
            self._auto_pick_request = None
            self._rail_interrupt("rail stop")
            reply("[RAIL] Stop sent (decelerating). The position stays known; check 'rail status'.")
            return
        if cmd == "kill":
            self._auto_pick_request = None
            self._rail_interrupt("rail kill")
            rail.kill()
            reply("[RAIL] Immediate halt sent. If the carriage was moving fast the axis is NOT HOMED any more "
                  "(steps may have been lost) - check 'rail status' and re-home if needed.")
            return
        if cmd == "home":
            ok, why = self._rail_tool_arm_ok()
            if not ok or rail.running:
                reply(f"[RAIL] Not now: {why if not ok else 'the rail is moving'}")
                return
            self._rail_interrupt("homing")
            self.rail_sync.geometry_verified = False
            rail.enable(False)                      # releases the motor and clears HOMED in the firmware
            self._rail_homing = {"stage": "manual", "t": time.time()}
            self._console_write("[RAIL] NOT HOMED")
            self._console_write("[RAIL] Motor disabled. Please move carriage to reference mark (by hand).")
            reply("[RAIL] Confirm homing in terminal: type 'rail confirm' (or 'rail cancel').")
            return
        if cmd == "confirm":
            if self._rail_homing is None or self._rail_homing.get("stage") != "manual":
                reply("[RAIL] Type 'rail home' first (it releases the motor), move the carriage to the mark, "
                      "then 'rail confirm'.")
                return
            if rail.status.running:
                reply("[RAIL] The rail is moving - not confirmed.")
                return
            rail.configure()                        # speed / acceleration / limits again (ESP32 may have reset)
            rail.confirm_home()                     # ESP32: current position := 0 steps, HOMED
            rail.enable(True)
            self._rail_homing = {"stage": "confirming", "t": time.time()}
            return                                  # the reply follows when the ESP32 reports HOMED (_rail_tick)
        if cmd == "cancel":
            self._rail_homing = None
            reply("[RAIL] Homing cancelled - the axis stays NOT HOMED and the motor disabled.")
            return
        if cmd in ("enable", "disable"):
            if cmd == "disable":
                self._rail_interrupt("motor disabled")
            rail.enable(cmd == "enable")
            reply(f"[RAIL] Motor {'enabled' if cmd == 'enable' else 'disabled (axis is NOT HOMED now)'}.")
            return
        if cmd == "verify":
            if not self._scan_pose_ready():
                reply("[RAIL] Press V to move to the scan pose and wait until still before rail verify.")
                return
            ok, why = self._rail_tool_arm_ok()
            if not ok or self._rail_busy():
                reply(f"[RAIL] Not now: {why if not ok else 'rail busy'}")
                return
            self.rail_sync.geometry_verified = False
            self._rail_job = RailAxisCheck(rail, self.rail_sync, self.kin, self.vision, self.cfg,
                                           type("H", (), {"arm_ok": staticmethod(self._rail_tool_arm_ok)}))
            reply("[RAIL] Axis check started (moves about 40 mm and back; ArUco markers must be in view).")
            return
        if cmd == "sethome":
            if not rail.homed:
                reply("[RAIL] Not homed - home first.")
                return
            R["operational_home_steps"] = int(rail.position_steps)
            self.cfg.save()
            reply(f"[RAIL] Operational home saved: {rail.position_steps} steps / {rail.position_mm:.1f} mm")
            return
        if cmd in ("gohome", "homepos"):
            # Natural-language / explicit gohome means the coordinated arm + conveyor HOME cycle.
            started = self.trigger_home()
            reply("HOME sequence started; check the app status for full or partial HOME." if started else
                  "HOME did not start; check the warning in the app. The arm must be idle and the rail controller available.")
            return
        if cmd in ("go", "move", "ophome"):
            ok, why = self._rail_tool_arm_ok()
            if not ok or self._rail_search is not None or self._rail_job is not None:
                reply(f"[RAIL] Not now: {why if not ok else 'a rail search/check is running'}")
                return
            try:
                if cmd == "ophome":
                    steps = int(R.get("operational_home_steps", 0))
                elif arg is None:
                    raise ValueError
                elif cmd == "go":
                    steps = units.mm_to_steps(float(arg))
                else:
                    steps = rail.position_steps + units.mm_to_steps(float(arg))
            except ValueError:
                reply("[RAIL] Usage: rail go <mm> | rail move <+-mm> (millimetres)")
                return
            ok, msg = self.rail_sync.command_move(steps, cmd)
            if ok:
                self._rail_manual = {"target": steps}
                reply(f"[RAIL] Moving to position {units.steps_to_mm(steps):.1f} mm ...")
            else:
                reply(f"[RAIL] Refused: {msg}")
            return
        reply(f"[RAIL] Unknown rail command '{cmd}'. Type 'rail help'.")

    def rail_go_home(self):
        """Compatibility callback: HOME now parks both the conveyor and the arm."""
        self.trigger_home()

    def _capture_rail_step_anchor(self):
        """Return a fresh, trusted absolute rail step count, or None if it cannot be trusted."""
        return self._rail_step_anchor_status()[0]

    def _rail_step_anchor_status(self):
        """(steps, "ok") for a fresh, HOMED, ENABLED, stationary ESP32 step count, else (None, precise reason).

        v12.22: the step count is trusted because the ESP32 counted it from the confirmed reference mark - it does
        NOT depend on the optical rail-geometry check (camera-primary mode); only a blocking geometry issue
        (inverted direction / restart pending) is still refused here.
        """
        R = self.cfg.section("rail")
        rail = self.rail
        if not bool(R.get("enabled", True)):
            return None, "the rail is disabled in the configuration"
        if not rail.available:
            return None, f"the rail controller is unavailable ({rail.unavailable_reason})"
        if not rail.homed:
            return None, ("the rail is NOT HOMED - put the carriage on the reference mark and type 'rail home' "
                          "then 'rail confirm' (start-up does this automatically)")
        if not rail.enabled:
            return None, "the rail motor is disabled ('rail enable', or re-home)"
        issue = self.rail_sync.geometry_issue()
        if issue:
            return None, issue
        status = rail.status
        max_age = max(1.5, float(R.get("link_timeout_s", 1.5)))
        if status.t <= 0 or time.time() - status.t > max_age:
            return None, "the rail position telemetry is stale (no fresh RAIL:STAT from the ESP32)"
        if status.running or rail.running or self.rail_sync.motion_active:
            return None, "the conveyor is still moving - wait until it has stopped"
        return int(status.cur), "ok"

    def _workflow_rail_view_valid(self, wf):
        """A fingertip/click target is valid only while the carriage is still at the saved, homed view origin."""
        R = self.cfg.section("rail")
        if not bool(R.get("enabled", True)):
            return True, "rail is explicitly disabled in config"
        if not self.rail.available:
            return False, f"rail controller is unavailable ({self.rail.unavailable_reason}); carriage position cannot be verified"
        issue = self.rail_sync.geometry_issue()
        if issue:
            return False, issue
        anchor = wf.get("home_steps")
        if anchor is None:
            return False, "no trusted rail HOME target is set for this pick"
        status = self.rail.status
        max_age = max(1.5, float(R.get("link_timeout_s", 1.5)))
        if status.t <= 0 or time.time() - status.t > max_age:
            return False, "rail telemetry is stale"
        if not self.rail.homed or not self.rail.enabled:
            return False, "rail lost its HOMED/ENABLED state"
        if self.rail.running or status.running or self.rail_sync.motion_active:
            return False, "conveyor is moving"
        if int(status.cur) != int(anchor):
            return False, f"conveyor moved from the saved view position {int(anchor)} to {int(status.cur)} steps"
        return True, "ok"

    def _home_joint_target(self) -> np.ndarray:
        # Use the configured mechanical limits. On this calibration S3/S4 have a 5-degree minimum,
        # so the safe physical HOME pose is the clipped version of the nominal all-zero pose.
        q = self.kin.home_q.copy()
        q[4] = 0.0
        return self.limits.clip(q)

    def _start_joint_after_rail(self, seq):
        """Start the arm only after the rail has been verified stopped at its absolute target."""
        if self.rail.running or self.rail_sync.motion_active:
            return False
        # HOME / the post-pick return reach an ABSOLUTE step count: the modelled rail geometry is irrelevant there,
        # so a geometry fault must not leave the arm stranded away from HOME (v12.22 fix).
        if (seq.get("rail_required") and self.rail_sync.geometry_issue()
                and str(seq.get("action", "")) not in RailSync.GEOMETRY_INDEPENDENT_MOVES):
            self._fail_arm_rail_sequence(self.rail_sync.geometry_issue())
            return False
        if seq.get("rail_required") and not self.rail.available:
            self._fail_arm_rail_sequence("rail disconnected; arm move withheld")
            return False
        if bool(self.cfg.section("rail").get("enabled", True)) and self.rail.available:
            status = self.rail.status
            max_age = max(1.5, float(self.cfg.section("rail").get("link_timeout_s", 1.5)))
            if status.t <= 0 or time.time() - status.t > max_age:
                self._fail_arm_rail_sequence("rail telemetry is stale; arm move withheld for safety")
                return False
            if status.running:
                return False
            if seq.get("rail_required") and (not self.rail.homed or not self.rail.enabled):
                self._fail_arm_rail_sequence("rail lost homed/enabled state; arm move withheld")
                return False
            target = seq.get("target_steps")
            if target is not None and int(status.cur) != int(target):
                self._fail_arm_rail_sequence(
                    f"rail reported {status.cur} steps, not the required {int(target)}; arm move withheld")
                return False
        q = np.asarray(seq["arm_q"], dtype=np.float64).copy()
        gripper_us = seq.get("gripper_us")
        task = JointMoveTask(self.ctx, q, float(seq.get("duration_s", 2.2)),
                             str(seq.get("arm_label", "MOVING")), gripper_us=gripper_us)
        self.executive.start(task)
        seq["stage"] = "wait_arm"
        seq["arm_task_id"] = id(task)
        return True

    def _fail_arm_rail_sequence(self, reason: str):
        seq = self._arm_rail_sequence
        self._arm_rail_sequence = None
        self._sound("fail")
        self.toast(f"HOME/workflow stopped: {reason}", "error", 8.0)
        self._console_event(f"[WORKFLOW] sequence stopped: {reason}")
        if seq and seq.get("action") == "placement_view" and self._pick_workflow is not None:
            # Keep the object gripped. The operator can recover the conveyor, then request HOME or retry manually.
            self._pick_workflow["stage"] = "held_recovery"
            self._restore_pick_prompt()
        elif seq and seq.get("action") == "home_complete" and self._pick_workflow is not None \
                and self.ctx.held is None:
            # A place can succeed even if the later HOME return fails. The placement workflow is complete;
            # do not leave MediaPipe open or YOLO paused while the arm waits for manual HOME recovery.
            self._restore_pick_prompt()
            self._pick_workflow = None

    def _queue_rail_then_arm(self, target_steps, arm_q, *, action: str, arm_label: str,
                             duration_s: float = 2.2, allow_arm_only: bool = False, gripper_us=None):
        """Queue an absolute rail target and only then move the arm; never issue a relative rail return."""
        if self.executive.is_busy():
            self.toast("Arm is busy; conveyor/arm sequence was not started", "warn", 4.0)
            return False
        R = self.cfg.section("rail")
        enabled = bool(R.get("enabled", True))
        rail = self.rail
        q = np.asarray(arm_q, dtype=np.float64).copy()
        seq = {"stage": "wait_idle", "target_steps": None if target_steps is None else int(target_steps),
               "arm_q": q, "action": str(action), "arm_label": str(arm_label),
               "duration_s": float(duration_s), "gripper_us": gripper_us,
               "allow_arm_only": bool(allow_arm_only), "started_at": time.time(), "rail_required": False}
        self._arm_rail_sequence = seq
        self.executive.status_message = f"{arm_label}: waiting for conveyor to stop / reach target"

        if not enabled:
            seq["target_steps"] = None
            seq["stage"] = "start_arm"
            self.toast("Rail is disabled in config; moving the arm only", "warn", 4.0)
            return True
        if not rail.available:
            # A configured physical rail may still be moving or may have lost its position while disconnected.
            # Do not infer that it is stationary and move the arm through an unverified conveyor workspace.
            self._fail_arm_rail_sequence(
                f"rail controller unavailable ({rail.unavailable_reason}); conveyor position/motion cannot be verified. "
                "Reconnect the controller before coordinated HOME or placement")
            return False
        if not rail.homed or not rail.enabled:
            if not allow_arm_only:
                self._fail_arm_rail_sequence("rail is not homed/enabled; no guessed stepper movement was sent")
                return False
            seq["target_steps"] = None
            seq["stage"] = "start_arm"
            self.toast("Rail is not homed/enabled; conveyor will stay still and only the arm will move",
                       "warn", 6.0)
            return True
        if target_steps is None:
            self._fail_arm_rail_sequence("no verified starting step was saved for this pick")
            return False
        ok = rail.units.in_range(int(target_steps))
        if not ok:
            self._fail_arm_rail_sequence(
                f"saved rail origin {int(target_steps)} steps is outside {rail.units.min_steps}..{rail.units.max_steps}")
            return False
        seq["rail_required"] = True
        self._console_event(f"[WORKFLOW] return to absolute rail position {int(target_steps)} steps")
        return True

    def _arm_rail_sequence_tick(self):
        seq = self._arm_rail_sequence
        if seq is None:
            return
        now = time.time()
        if now - float(seq.get("started_at", now)) > 30.0 and seq.get("stage") != "wait_arm":
            self._fail_arm_rail_sequence("timed out waiting for conveyor telemetry / motion")
            return
        stage = seq.get("stage")
        if stage == "start_arm":
            if self.rail.running or self.rail_sync.motion_active:
                return
            self._start_joint_after_rail(seq)
            return
        if stage == "wait_idle":
            if self.rail.running or self.rail_sync.motion_active or self.rail.status.running:
                return
            if not self.rail_sync.settled(now):
                return
            status = self.rail.status
            max_age = max(1.5, float(self.cfg.section("rail").get("link_timeout_s", 1.5)))
            if self.rail.available and (status.t <= 0 or now - status.t > max_age):
                self._fail_arm_rail_sequence("no fresh ESP32 rail position; arm move withheld")
                return
            if seq.get("rail_required"):
                if not self.rail.homed or not self.rail.enabled:
                    self._fail_arm_rail_sequence("rail lost HOMED/ENABLED state before return")
                    return
                target = int(seq["target_steps"])
                if int(status.cur) != target:
                    ok, msg = self.rail_sync.command_move(target, str(seq.get("action", "workflow return")))
                    if not ok:
                        self._fail_arm_rail_sequence(f"rail refused absolute target {target}: {msg}")
                        return
                    seq["stage"] = "wait_move"
                    seq["move_sent_at"] = now
                    self.executive.status_message = f"CONVEYOR MOVING TO {target} STEPS"
                    return
            seq["stage"] = "wait_settle"
        if seq.get("stage") == "wait_move":
            move = self.rail.move
            if move is None or not move.finished:
                return
            if not move.ok:
                self._fail_arm_rail_sequence(move.reason or f"rail move to {move.target} steps failed")
                return
            if self.rail.status.running or int(self.rail.status.cur) != int(seq["target_steps"]):
                self._fail_arm_rail_sequence(
                    f"rail did not report the exact target {int(seq['target_steps'])} steps after motion")
                return
            seq["stage"] = "wait_settle"
        if seq.get("stage") == "wait_settle":
            if not self.rail_sync.settled(now):
                return
            if seq.get("rail_required"):
                status = self.rail.status
                if status.running or int(status.cur) != int(seq["target_steps"]):
                    self._fail_arm_rail_sequence("rail position changed during settle; arm move withheld")
                    return
            self.executive.status_message = "CONVEYOR AT VERIFIED TARGET — MOVING ARM"
            self._start_joint_after_rail(seq)
        elif seq.get("stage") == "wait_arm":
            return  # completed by _workflow_task_finished(), after TaskExecutive reports the result

    def _placement_view_q(self, right=False) -> np.ndarray:
        W = self.cfg.section("workflow")
        pose = W.get("placement_view_urdf_deg")
        if pose is not None:
            arr = np.asarray(pose, dtype=np.float64).reshape(-1)
            if arr.size != 5 or not np.all(np.isfinite(arr)):
                raise ValueError("workflow.placement_view_urdf_deg must be null or five finite joint angles")
            q = self.kin.limits.clip(np.radians(arr))
        else:
            q = self.kin.scan_q.copy()
        q[4] = 0.0
        if right:
            # the physical arm turned LEFT with +S1; turn the same angle the other way (to the right)
            q[0] -= np.radians(float(W.get("placement_right_deg", 40.0)))
        return self.kin.limits.clip(q)

    def _start_finger_wait(self):
        """Start the post-pick finger workflow and begin a slow S1 left/right table scan."""
        wf = self._pick_workflow
        if wf is None or self.ctx.held is None:
            return
        W = self.cfg.section("workflow")
        detector = self.vision.detector
        # Keep the original YOLO prompt/state in wf, but stop its inference thread while
        # MediaPipe is doing the placement scan. YOLO is restored after place/HOME/STOP.
        if detector.enabled:
            detector.toggle()
        if self._finger_tracker is not None:
            self._finger_tracker.reset()
        self._finger_tracker = StablePointTracker(
            hold_s=float(W.get("finger_hold_s", 2.0)),
            jitter_m=float(W.get("finger_jitter_m", 0.010)),
            max_gap_s=float(W.get("finger_max_gap_s", 0.65)),
            min_observations=int(W.get("finger_min_observations", 5)))
        self._finger_last_seq = -1
        self._finger_last_proc_t = 0.0
        wf["finger_ambiguous_reported"] = False
        wf["finger_outside_reported"] = False
        wf["finger_world_xyz"] = None
        wf["finger_pixel"] = None
        wf["place_future"] = None
        wf["place_choice"] = None
        wf["pan_direction"] = -1
        wf["scan_q"] = self._placement_view_q()
        wf["scan_q"][4] = 0.0
        wf["stage"] = "pan_scan"

        if self._finger_detector is None:
            model_path = self.settings.path(str(W.get("mediapipe_model_path", "weights/hand_landmarker.task")))
            try:
                self._finger_detector = MediaPipeFingerDetector(
                    model_path,
                    max_width=int(W.get("finger_max_width_px", 640)),
                    min_detection_confidence=float(W.get("mediapipe_min_confidence", 0.55)),
                    min_presence_confidence=float(W.get("mediapipe_min_confidence", 0.55)),
                    min_tracking_confidence=float(W.get("mediapipe_min_confidence", 0.55)))
                print("[MEDIAPIPE] Isolated hand-landmark worker starting (one pointing hand; multiple hands rejected)")
            except Exception as exc:
                self._finger_detector = None
                wf["mediapipe_error"] = str(exc)
                self.toast(f"MediaPipe unavailable: {exc}. The slow table sweep will continue; click a table point manually.",
                           "warn", 10.0)
                self._console_event(f"[WORKFLOW] MediaPipe unavailable; manual click fallback enabled: {exc}")

        detector_state = "MediaPipe finger tracking" if self._finger_detector is not None else "manual click fallback"
        self.executive.status_message = f"PLACEMENT: {detector_state}"
        self.toast("Object picked. Hold your index fingertip still at the table for 2 seconds, or click a table point.",
                   "info", 8.0)
        self._console_event("[WORKFLOW] Object held at HOME/right view; waiting for index fingertip")
        if bool(W.get("base_pan_enabled", False)):
            self._start_pan_leg(-1)
        else:
            wf["stage"] = "wait_manual"
            self.toast("Stationary finger tracking active. Point at the table for 2 seconds, or click a table point.",
                       "info", 7.0)

    def _start_pan_leg(self, direction: int):
        wf = self._pick_workflow
        if wf is None or self.ctx.held is None or wf.get("stage") not in ("pan_scan", "pan_found"):
            return False
        if self.executive.is_busy() or self._arm_rail_sequence is not None:
            return False
        if self.rail.running or self.rail_sync.motion_active or self.rail.status.running:
            wf["stage"] = "held_recovery"
            self.toast("Base sweep paused because the conveyor is moving. Stop/verify the rail before continuing.",
                       "error", 8.0)
            return False
        W = self.cfg.section("workflow")
        center = np.asarray(wf.get("scan_q", self._placement_view_q()), dtype=np.float64).copy()
        target = center.copy()
        side_key = "base_pan_left_deg" if int(direction) < 0 else "base_pan_right_deg"
        offset = float(W.get(side_key, -60.0 if int(direction) < 0 else 60.0))
        requested = float(center[0]) + np.radians(offset)
        margin = np.radians(max(0.0, float(W.get("base_pan_limit_margin_deg", 3.0))))
        lo = float(self.kin.limits.lo[0]) + margin
        hi = float(self.kin.limits.hi[0]) - margin
        target[0] = float(np.clip(requested, lo, hi))
        actual_offset = float(np.degrees(target[0] - center[0]))
        if abs(actual_offset) < 5.0:
            wf["stage"] = "wait_manual"
            self.toast("S1 cannot safely reach the configured left/right sweep angle with the current joint limits. Use a table click.",
                       "error", 8.0)
            return False
        target = self.kin.limits.clip(target)
        wf["pan_direction"] = -1 if direction < 0 else 1
        wf["pan_target_deg"] = float(np.degrees(target[0]))
        wf["stage"] = "pan_scan" if wf.get("finger_world_xyz") is None else "pan_found"
        duration = max(1.0, float(W.get("base_pan_move_s", 5.5)))
        side = "LEFT" if direction < 0 else "RIGHT"
        self.executive.start(JointMoveTask(self.ctx, target, duration, f"S1 SLOW TABLE SWEEP {side}"))
        self.executive.status_message = f"PLACEMENT SCAN: S1 moving {side.lower()} slowly"
        return True

    def _start_pan_center(self):
        wf = self._pick_workflow
        if wf is None or self.ctx.held is None or self.executive.is_busy():
            return False
        target = np.asarray(wf.get("scan_q", self._placement_view_q()), dtype=np.float64).copy()
        target = self.kin.limits.clip(target)
        wf["stage"] = "centering_for_place"
        duration = max(1.0, float(self.cfg.section("workflow").get("base_pan_return_s", 3.0)))
        self.executive.start(JointMoveTask(self.ctx, target, duration, "CENTERING S1 FOR PLACEMENT"))
        self.executive.status_message = "PLACEMENT: centering base before conveyor positioning"
        return True

    def _queue_finger_world_target(self, world_xyz, source: str, override: bool = False):
        """Lock a stable world-space table point; let the current pan leg finish before centering."""
        wf = self._pick_workflow
        if wf is None or self.ctx.held is None:
            return False
        if wf.get("stage") == "wait_clear":
            self.toast("Placement is locked; withdraw your hand before motion.", "warn", 4.0)
            return False
        p = np.asarray(world_xyz, dtype=np.float64).reshape(-1)
        if p.size < 3 or not np.all(np.isfinite(p[:3])):
            self.toast("Finger point could not be projected onto the table; object remains gripped", "warn", 5.0)
            return False
        wf["finger_world_xyz"] = p[:3].copy()
        wf["finger_optical_offset"] = self.rail_sync.optical_offset()
        wf["place_source"] = str(source)
        # Override applies only to the newly selected point; never leak a previous
        # shift-click override into a later MediaPipe-selected target.
        wf["place_override"] = bool(override)
        wf["stage"] = "pan_found"
        if source == "MediaPipe index fingertip":
            wf["stage"] = "wait_clear"
            wf["clear_since"] = None
            wf["clear_last_ts"] = None
            self.toast("Point confirmed automatically. Withdraw your hand; placement starts automatically once clear.", "ok", 12.0)
            self.executive.status_message = "POINT LOCKED - withdraw hand for automatic placement"
            return True
        if self._finger_tracker is not None:
            self._finger_tracker.reset()
        self.toast("Placement point locked. Finishing the current slow sweep, then positioning the conveyor.",
                   "ok", 5.0)
        if not self.executive.is_busy():
            self._start_pan_center()
        return True

    def _start_place_rail_planning(self):
        """Plan a reachable conveyor position for the fixed world-space finger point off the UI thread."""
        wf = self._pick_workflow
        if wf is None or self.ctx.held is None or wf.get("finger_world_xyz") is None:
            return False
        if self.executive.is_busy() or self.rail.running or self.rail_sync.motion_active:
            return False
        rail_enabled = bool(self.cfg.section("rail").get("enabled", True))
        if rail_enabled:
            ok, why = self._workflow_rail_view_valid(wf)
            if not ok:
                wf["stage"] = "held_recovery"
                self.toast(f"Cannot plan finger placement: {why}. The object is still held.", "error", 8.0)
                return False
        held = self.ctx.held
        template = ObjectTarget(held.label, np.zeros(2, dtype=np.float64), float(self.vision.table_z),
                                float(held.height_m), held.width_m)
        world = np.asarray(wf["finger_world_xyz"], dtype=np.float64).copy()
        d_now = float(self.kin.rail_d)
        q_seed = self.kin.current_q.copy()
        z_trim = float(self.ctx.params.pick_z_trim)
        planner = RailPositionPlanner(self.kin, self.planner, self.cfg)
        future = self.ctx.executor.submit(planner.choose_place, world, template, d_now, q_seed, None,
                                          fixed_d_only=not rail_enabled, z_trim=z_trim)
        wf["place_future"] = future
        wf["stage"] = "planning_place_rail"
        self.executive.status_message = "PLACEMENT: checking reachable conveyor positions"
        self._console_event("[WORKFLOW] Checking rail positions with the normal place IK planner")
        return True

    def _begin_place_at_current_rail(self):
        wf = self._pick_workflow
        if wf is None or self.ctx.held is None:
            return False
        raw_world = wf.get("finger_world_xyz")
        if raw_world is None:
            wf["stage"] = "held_recovery"
            self.toast("No valid saved finger point; object remains held", "error", 6.0)
            return False
        world = np.asarray(raw_world, dtype=np.float64).reshape(-1)
        if world.size < 3 or not np.all(np.isfinite(world[:3])):
            wf["stage"] = "held_recovery"
            self.toast("No valid saved finger point; object remains held", "error", 6.0)
            return False
        if self.rail.running or self.rail_sync.motion_active or self.rail.status.running:
            return False
        issue = self.rail_sync.geometry_issue() if self.cfg.section("rail").get("enabled", True) else ""
        if issue:
            wf["stage"] = "held_recovery"
            self.toast(issue + "; object remains held", "error", 9.0)
            return False
        base = self.kin.world_to_base(world[:3], float(self.kin.rail_d))
        base[:2] += self.rail_sync.optical_offset() - np.asarray(wf.get("finger_optical_offset", np.zeros(2)))
        started = self._start_place_xy(base[:2], source=str(wf.get("place_source", "finger")),
                             override=bool(wf.get("place_override", False)))
        if not started:
            wf["stage"] = "held_recovery"
        return bool(started)

    def _workflow_placement_tick(self):
        wf = self._pick_workflow
        if wf is None or self.ctx.held is None:
            return
        stage = wf.get("stage")
        if stage == "planning_place_rail":
            future = wf.get("place_future")
            if future is None or not future.done():
                return
            try:
                choice = future.result()
            except Exception as exc:
                choice = None
                reason = f"placement planner error: {exc}"
            else:
                reason = getattr(choice, "reason", "no feasible rail position")
            wf["place_future"] = None
            if choice is None or not bool(getattr(choice, "ok", False)):
                wf["stage"] = "held_recovery"
                self.toast(f"No reachable conveyor/arm placement found: {reason}. Object remains in the gripper; click another point or use HOME.",
                           "error", 10.0)
                self._console_event(f"[WORKFLOW] finger placement planning failed: {reason}")
                return
            wf["place_choice"] = choice
            target_steps = int(choice.steps)
            R = self.cfg.section("rail")
            if not bool(R.get("enabled", True)):
                self._begin_place_at_current_rail()
                return
            status = self.rail.status
            max_age = max(1.5, float(R.get("link_timeout_s", 1.5)))
            if (not self.rail.available or not self.rail.homed or not self.rail.enabled or status.t <= 0
                    or time.time() - status.t > max_age or self.rail.running or status.running):
                wf["stage"] = "held_recovery"
                self.toast("Cannot move conveyor to the finger point: rail position is not freshly HOMED/ENABLED. Object remains held.",
                           "error", 9.0)
                return
            if int(status.cur) == target_steps:
                self._begin_place_at_current_rail()
                return
            ok, msg = self.rail_sync.command_move(target_steps, "finger placement position")
            if not ok:
                wf["stage"] = "held_recovery"
                self.toast(f"Conveyor refused the finger placement position: {msg}. Object remains held.", "error", 8.0)
                return
            wf["stage"] = "moving_to_finger"
            wf["place_rail_target_steps"] = target_steps
            wf["place_rail_started_at"] = time.time()
            wf["place_rail_settled_at"] = None
            self.executive.status_message = f"CONVEYOR MOVING TO FINGER POINT ({target_steps} steps)"
            self._console_event(f"[WORKFLOW] Conveyor moving to planned placement position {target_steps} steps")
            return

        if stage != "moving_to_finger":
            return
        now = time.time()
        if now - float(wf.get("place_rail_started_at", now)) > 90.0:
            wf["stage"] = "held_recovery"
            self.toast("Timed out moving the conveyor to the finger point. Object remains held; verify the rail before retrying.",
                       "error", 9.0)
            return
        move = self.rail.move
        if move is None or not move.finished:
            return
        if not move.ok:
            wf["stage"] = "held_recovery"
            self.toast(f"Conveyor move to finger point failed: {move.reason or move.state}. Object remains held.",
                       "error", 9.0)
            return
        target_steps = int(wf["place_rail_target_steps"])
        status = self.rail.status
        max_age = max(1.5, float(self.cfg.section("rail").get("link_timeout_s", 1.5)))
        if (not self.rail.homed or not self.rail.enabled or status.t <= 0 or now - status.t > max_age
                or self.rail.running or status.running or int(status.cur) != target_steps):
            return  # wait for the next fresh exact ESP32 position report
        if not self.rail_sync.settled(now):
            return
        if (getattr(self.rail, "requires_physical_verification", False)
                and self.rail_sync.last_optical_check is False):
            strict = (not self.rail_sync.camera_primary
                      or bool(self.cfg.section("rail").get("require_optical_for_placement", False)))
            if strict:
                wf["stage"] = "held_recovery"
                self.toast("Placement rail displacement could not be optically confirmed; object remains held.", "error", 10.0)
                return
            if not wf.get("optical_place_warned"):
                wf["optical_place_warned"] = True
                self._console_event("[WORKFLOW] No consistent marker re-measurement after the placement move - "
                                    "placing at the step-count estimate (advisory; set "
                                    "rail.require_optical_for_placement to block instead).")
        if wf.get("place_rail_settled_at") is None:
            wf["place_rail_settled_at"] = now
            self.executive.status_message = "CONVEYOR AT FINGER POSITION — WAITING FOR A FRESH CAMERA FRAME"
            return
        packet = self.vision.camera.latest()
        settled_at = float(wf["place_rail_settled_at"])
        if packet is None or float(packet.ts) <= settled_at or now - float(packet.ts) > 0.75:
            return
        # The pixel-to-world transform is already locked. Only convert it into the NEW base frame now
        # that the rail reports its exact target and a camera frame has arrived after settling.
        self._begin_place_at_current_rail()

    def _restore_pick_prompt(self):
        wf = self._pick_workflow
        if wf is None:
            return
        detector = self.vision.detector
        original = str(wf.get("original_prompt", ""))
        try:
            detector.set_prompt(original)
        except Exception as exc:
            print(f"[WORKFLOW] could not restore YOLO prompt: {exc}")
        should_enable = bool(wf.get("detector_was_enabled", True))
        if bool(detector.enabled) != should_enable:
            detector.toggle()
        if self._finger_tracker is not None:
            self._finger_tracker.reset()
        self._finger_tracker = None
        if self._finger_detector is not None:
            try:
                self._finger_detector.close()
            except Exception as exc:
                print(f"[MEDIAPIPE] close warning: {exc}")
        self._finger_detector = None
        self._finger_last_seq = -1
        self._finger_last_proc_t = 0.0

    def _finish_pick_workflow(self, expected_rail_steps=None):
        self._sound("done")
        self._restore_pick_prompt()
        self._pick_workflow = None
        R = self.cfg.section("rail")
        target = int(R.get("operational_home_steps", 0) if expected_rail_steps is None else expected_rail_steps)
        status = self.rail.status
        max_age = max(1.5, float(R.get("link_timeout_s", 1.5)))
        rail_verified = (bool(R.get("enabled", True)) and self.rail.available and self.rail.homed
                         and self.rail.enabled and not self.rail.running and not status.running
                         and status.t > 0 and time.time() - status.t <= max_age and int(status.cur) == target
                         and not self.rail_sync.geometry_issue())
        if rail_verified:
            msg = f"[WORKFLOW] complete; arm at commanded HOME, rail reports HOME ({target} steps; open-loop estimate)"
        else:
            msg = "[WORKFLOW] arm is parked at HOME; conveyor was not moved / could not be verified at its HOME step"
        self._console_event(msg)
        self.executive.status_message = msg.replace("[WORKFLOW] ", "")

    def _workflow_task_finished(self, task_name: str, outcome: str):
        # Pick/place task callbacks are invoked only after the executive has declared the task finished.
        wf = self._pick_workflow
        if task_name == "JOINT_MOVE" and self._arm_rail_sequence is not None:
            seq = self._arm_rail_sequence
            if seq.get("stage") == "wait_arm" and seq.get("arm_task_id") == id(self.executive.task):
                self._arm_rail_sequence = None
                if outcome == FAILED:
                    self.toast(f"{seq.get('arm_label', 'Arm move')} failed: {self.executive.status_message}",
                               "error", 7.0)
                    if seq.get("action") == "placement_view":
                        self._restore_pick_prompt()
                        if self._pick_workflow is not None:
                            self._pick_workflow["stage"] = "held_recovery"
                    return
                if seq.get("action") == "placement_view":
                    self._start_finger_wait()
                elif seq.get("action") == "home_complete":
                    self._finish_pick_workflow(expected_rail_steps=seq.get("target_steps"))
                return
        if wf is None:
            return

        if task_name == "JOINT_MOVE" and wf.get("stage") == "returning_to_scan_before_rail":
            if outcome == FAILED:
                wf["stage"] = "held_recovery"
                self.toast("Return to scan failed; rail will not move. Object remains held.", "error", 8.0)
                return
            wf["stage"] = "returning_to_view"
            self._queue_rail_then_arm(wf.get("home_steps"), self._placement_view_q(right=True), action="placement_view",
                                      arm_label="HOME VERIFIED — TURNING BASE RIGHT FOR FINGER", duration_s=4.0)
            return

        # The S1 pan is made of separate, slow, min-jerk joint moves. A detected point
        # is allowed to finish the current leg before the base returns to centre.
        if task_name == "JOINT_MOVE" and wf.get("stage") in (
                "pan_scan", "pan_found", "centering_for_place", "recovering_scan"):
            if outcome == FAILED:
                wf["stage"] = "wait_manual"
                self.toast(f"Post-pick S1 scan move failed: {self.executive.status_message}. Click a table point or press HOME.",
                           "error", 8.0)
                return
            stage = wf.get("stage")
            if stage == "pan_found":
                self._start_pan_center()
            elif stage == "pan_scan":
                self._start_pan_leg(-int(wf.get("pan_direction", -1)))
            elif stage == "centering_for_place":
                self._start_place_rail_planning()
            elif stage == "recovering_scan":
                self._start_finger_wait()
            return

        if task_name == "PICK" and wf.get("stage") == "picking":
            if outcome == FAILED or self.ctx.held is None:
                self._restore_pick_prompt()
                self._pick_workflow = None
                return
            rail_cfg_enabled = bool(self.cfg.section("rail").get("enabled", True))
            if rail_cfg_enabled and (not self.rail.available or self._capture_rail_step_anchor() is None):
                wf["stage"] = "held_recovery"
                self._restore_pick_prompt()
                reason = (f"rail controller is unavailable ({self.rail.unavailable_reason})"
                          if not self.rail.available else "no fresh stationary HOMED/ENABLED rail position")
                self.toast(f"Object is held, but {reason}. Restore a fresh HOMED rail position before attempting table-view placement.",
                           "error", 9.0)
                return
            try:
                q_view = self.kin.scan_q.copy()
            except ValueError as exc:
                self.toast(str(exc), "error", 8.0)
                wf["stage"] = "held_recovery"
                return
            wf["home_steps"] = 0 if rail_cfg_enabled else None
            wf["stage"] = "returning_to_scan_before_rail"
            self.executive.start(JointMoveTask(self.ctx, q_view, 2.4, "RETURNING TO SCAN WITH OBJECT"))
        elif task_name == "PLACE" and wf.get("stage") == "placing":
            if outcome == FAILED or self.ctx.held is not None:
                # A failed placement may leave the arm at a recovery pose. Return to the known scan pose
                # before restarting finger tracking; never pan from an unknown joint configuration.
                if self._finger_tracker is not None:
                    self._finger_tracker.reset()
                wf["stage"] = "recovering_scan"
                q_scan = np.asarray(wf.get("scan_q", self._placement_view_q()), dtype=np.float64).copy()
                self.executive.start(JointMoveTask(self.ctx, q_scan, 2.5, "RECOVERING TO PLACEMENT SCAN POSE"))
                self.toast("Place did not complete. Returning to scan pose; the object is still held.", "warn", 7.0)
                return
            self.toast("Object placed — returning the arm and conveyor to HOME", "ok", 4.0)
            self._queue_rail_then_arm(wf.get("home_steps"), self._home_joint_target(), action="home_complete",
                                      arm_label="RETURNING ARM TO HOME", duration_s=2.4,
                                      allow_arm_only=True,
                                      gripper_us=int(self.limits.home_gripper_us()))

    def _workflow_finger_detection_tick(self):
        wf = self._pick_workflow
        if wf is None or wf.get("stage") not in ("pan_scan", "wait_manual", "wait_clear") or self.ctx.held is None:
            return
        if self._finger_detector is None or self._finger_tracker is None:
            return  # manual click fallback remains active while the arm sweeps
        if self._arm_rail_sequence is not None or self.rail.running or self.rail_sync.motion_active:
            self._finger_tracker.reset()
            return
        if self.executive.is_busy() and getattr(self.executive.task, "name", "") != "JOINT_MOVE":
            self._finger_tracker.reset()
            return
        rail_ok, rail_why = self._workflow_rail_view_valid(wf)
        if not rail_ok:
            self._finger_tracker.reset()
            if not wf.get("rail_view_invalid_reported", False):
                self.toast(f"Finger scan paused: {rail_why}. The object remains held; restore the rail reference.",
                           "error", 8.0)
                wf["rail_view_invalid_reported"] = True
            return
        wf["rail_view_invalid_reported"] = False
        packet = self.vision.camera.latest()
        if packet is None or int(packet.seq) == self._finger_last_seq:
            if wf.get("stage") == "wait_clear" and (packet is None or time.time() - float(packet.ts) > float(self.cfg.section("workflow").get("finger_max_gap_s", 0.65))):
                wf["clear_since"] = None
                wf["clear_last_ts"] = None
            return
        self._finger_last_seq = int(packet.seq)
        now = time.time()
        max_gap = float(self.cfg.section("workflow").get("finger_max_gap_s", 0.65))
        if now - float(packet.ts) > max_gap:
            self._finger_tracker.reset()
            return
        fps = max(1.0, float(self.cfg.section("workflow").get("finger_process_fps", 10.0)))
        if self._finger_last_proc_t > 0.0 and float(packet.ts) - self._finger_last_proc_t < 1.0 / fps:
            return
        self._finger_last_proc_t = float(packet.ts)
        try:
            obs = self._finger_detector.process(packet.image, float(packet.ts))
        except FingerWorkerStarting:
            self._finger_tracker.reset()
            return
        except Exception as exc:
            self._finger_tracker.reset()
            wf["stage"] = "held_recovery"
            self._finger_detector.close()
            self._finger_detector = None
            wf["mediapipe_error"] = str(exc)
            self.toast(f"MediaPipe stopped: {exc}. Continue with a table click; the object is still held.",
                       "error", 9.0)
            return
        if wf.get("stage") == "wait_clear":
            # A missing/invalid fingertip is not proof of no hand: use the full hand detector result.
            # Keep the arm stationary until fresh, consecutive no-hand frames arrive.
            t = float(packet.ts)
            last = wf.get("clear_last_ts")
            if (last is None or t - last > max_gap or t <= last or
                    getattr(self._finger_detector, "has_hand", True) or obs is not None):
                wf["clear_since"] = None
            wf["clear_last_ts"] = t
            if not getattr(self._finger_detector, "has_hand", True) and obs is None:
                if wf.get("clear_since") is None:
                    wf["clear_since"] = t
                if t - wf["clear_since"] >= float(self.cfg.section("workflow").get("finger_clear_s", 1.0)) and not self.executive.is_busy():
                    wf["stage"] = "pan_found"
                    self._console_event("[WORKFLOW] Hand withdrawn; automatic placement starting. Keep workspace clear.")
                    self._start_pan_center()
            return
        wf["finger_pixel"] = None if obs is None else (int(round(obs[0])), int(round(obs[1])))
        wf["finger_pixel_ts"] = float(packet.ts)
        if obs is None:
            self._finger_tracker.reset()
            return
        px, py, track_id = obs
        table_xyz = self.vision.click_to_table(int(round(px)), int(round(py)), self.kin,
                                               t_frame=float(packet.ts))
        if table_xyz is None:
            self.executive.status_message = "FINGER DETECTED — table projection unavailable"
            self._finger_tracker.reset()
            return
        base_xyz = np.asarray(table_xyz, dtype=np.float64)
        zone_ok, why = self.vision.pick_zone(base_xyz[:2])
        if self.cfg.section("pick").get("require_workspace", True) and not zone_ok:
            self._finger_tracker.reset()
            if not wf.get("finger_outside_reported", False):
                self.toast(f"Index fingertip is outside the permitted placement area: {why}", "warn", 5.0)
                wf["finger_outside_reported"] = True
            return
        wf["finger_outside_reported"] = False
        # The base may yaw during this sweep. Convert each observation to the fixed world frame
        # before the 2-second stability test so camera motion cannot look like finger motion.
        world_xyz = self.kin.base_to_world(base_xyz[:3], float(self.kin.rail_d))
        stable_world_xy = self._finger_tracker.update(world_xyz[:2], float(packet.ts), int(track_id))
        self.executive.status_message = "FINGER DETECTED — hold still for 2 seconds"
        if stable_world_xy is not None:
            target_world = np.array([stable_world_xy[0], stable_world_xy[1], float(self.vision.table_z)],
                                    dtype=np.float64)
            # Project the middle joint too, so "in front" follows the pointing direction.
            pip = getattr(self._finger_detector, "direction_pixel", None)
            if pip is None:
                self.executive.status_message = "POINTING DIRECTION UNAVAILABLE - point along table"
                self._finger_tracker.reset()
                return
            pip_xyz = self.vision.click_to_table(int(round(pip[0])), int(round(pip[1])), self.kin, t_frame=float(packet.ts))
            if pip_xyz is None:
                self._finger_tracker.reset()
                return
            pip_world = self.kin.base_to_world(np.asarray(pip_xyz), float(self.kin.rail_d))
            direction = world_xyz[:2] - pip_world[:2]
            norm = float(np.linalg.norm(direction))
            if not np.isfinite(norm) or norm < 0.005:
                self._finger_tracker.reset()
                return
            offset = max(0.08, float(self.cfg.section("workflow").get("finger_front_offset_m", 0.08)))
            target_world[:2] += offset * direction / norm
            target_base = self.kin.world_to_base(target_world, float(self.kin.rail_d))
            if self.cfg.section("pick").get("require_workspace", True) and not self.vision.pick_zone(target_base[:2])[0]:
                self._finger_tracker.reset()
                self.toast("Point further inside the permitted table area; offset target is outside.", "warn", 5.0)
                return
            self._console_event("[WORKFLOW] Stable index fingertip confirmed automatically for 2 seconds")
            self._queue_finger_world_target(target_world, "MediaPipe index fingertip")

    def _start_place_xy(self, xy, source: str = "manual", override: bool = False):
        if self._busy_guard("place"):
            return False
        p = np.asarray(xy, dtype=np.float64).reshape(-1)[:2]
        if p.size != 2 or not np.all(np.isfinite(p)):
            self.toast("Invalid placement point; object remains gripped", "error")
            return False
        wf = self._pick_workflow
        if wf is not None and wf.get("stage") == "pan_scan":
            self.toast("S1 is scanning. Your point must be supplied as a camera click or a stable finger detection.",
                       "info", 4.0)
            return False
        zone_ok, why = self.vision.pick_zone(p)
        if self.cfg.section("pick").get("require_workspace", True) and not override and not zone_ok:
            self.toast(f"Place point not allowed: {why} (Shift+click to override)", "warn", 5.0)
            return False
        print(f"[PLACE-{source.upper()}] at ({p[0]*100:.1f}, {p[1]*100:.1f}) cm")
        self.mode_idx = 0
        started = self.executive.start(PlaceTask(self.ctx, p, self.vision.table_z))
        if started and wf is not None:
            wf["stage"] = "placing"
            wf["place_source"] = source
        return bool(started)

    def rail_goto_slider(self):
        """PyBullet 'RAIL: GO TO TARGET' button / Shift+R: move to the rail target slider (all checks apply)."""
        mm = self.panel.rail_target_mm()
        if mm is None:
            self.toast("No rail slider in this view - use 'rail go <mm>' at the System> prompt", "info", 3.0)
            return
        if self._busy_guard("rail move"):
            return
        ok, msg = self.rail_sync.command_move(self.rail.units.mm_to_steps(mm), "slider")
        self.toast(f"RAIL: {msg}", "info" if ok else "warn", 4.0)
        if ok:
            self._rail_manual = {"target": self.rail.units.mm_to_steps(mm)}

    def _rail_search_log(self, msg: str):
        self.executive.status_message = f"RAIL SEARCH: {msg}"[:110]
        self._console_event(f"[SEARCH] {msg}")

    def _start_rail_search(self, req: dict, world=None, det=None, note: str = ""):
        host = type("SearchHost", (), {})()
        host.arm_ok = self._rail_arm_ok
        host.log = self._rail_search_log
        host.object_height = lambda: float(self.ctx.params.object_height)
        host.z_trim = lambda: float(self.ctx.params.pick_z_trim)
        host.excluded_steps = tuple(req.get("failed_rail_steps", ()))
        table_z, obj_h = self.vision.table_z, self.ctx.params.object_height
        self._rail_search = RailSearch(
            req["target"], self.rail, self.rail_sync, self.kin, self.vision, self.planner, self.cfg,
            self.ctx.executor, host,
            target_from_det=lambda d: target_from_detection(d, table_z, obj_h),
            q_seed_fn=lambda: self.kin.current_q.copy(), known_world_xyz=world, known_det=det,
            reposition_note=note)
        req["state"] = "rail_search"
        if world is None:
            self._console_event(f"[SEARCH] '{req['target']}' is not visible in the current view.")
            self._console_event("[SEARCH] Starting automatic rail search.")

    def _rail_not_visible_check(self, req: dict, batch, now: float):
        """Decide (from FRESH frames) that the target is not in the current view, then start the rail search."""
        if req.get("phase", "initial") != "initial" or req.get("state") != "searching":
            return
        R = self.cfg.section("rail")
        if not (bool(R.get("enabled", True)) and bool(R.get("scan_enabled", True))):
            return
        t0 = float(req["prompt_set_at"])
        frames = req.setdefault("frames_checked", set())
        t_b = float(getattr(batch, "t_frame", 0.0) or 0.0)
        if t_b >= t0:
            frames.add(t_b)
        if any((not d.coasting) and float(d.t_frame) >= t0 for d in self.vision.detections):
            req["any_seen_t"] = now                  # something matching is in view: let the normal path work
            return
        if len(frames) < int(R.get("initial_check_frames", 5)) or now - float(req.get("any_seen_t", 0.0)) < 2.0:
            return
        ok, why = self.rail.ready_for_motion()
        if ok and self.rail_sync.geometry_issue():
            ok, why = False, self.rail_sync.geometry_issue()
        if not ok:
            if not req.get("rail_reported"):
                req["rail_reported"] = True
                self._console_event(f"[SEARCH] '{req['target']}' is not visible here. Automatic rail search not "
                                    f"started: {why}.")
                self.toast(f"Target not in view - rail search unavailable: {why}", "warn", 6.0)
            return
        self._start_rail_search(req)

    # statuses the rail cannot change (the object itself is the problem) -> keep the v12.13 refusal
    _RAIL_CANNOT_FIX = ("TOO WIDE", "NO 3D")

    def _rail_reposition_check(self, req: dict, det, now: float, why: str = "") -> bool:
        """
        Visible but not pickable from HERE (out of the reach band, far from the ArUco markers, or - see
        _rail_precheck_pick - no grasp plan from this base position): let the rail bring the arm to the best pick
        position first. After the move every normal check runs again, so nothing unsafe is forced.
        """
        R = self.cfg.section("rail")
        status = str(getattr(det, "pick_status", ""))
        if status in self._RAIL_CANNOT_FIX or status.startswith("OUTSIDE AREA"):
            return False
        if not (bool(R.get("enabled", True)) and bool(R.get("reposition_unpickable", True))):
            return False
        ok, rail_why = self.rail.ready_for_motion()
        if ok and self.rail_sync.geometry_issue():
            ok, rail_why = False, self.rail_sync.geometry_issue()
        if not ok:
            if not req.get("rail_reported"):
                req["rail_reported"] = True
                self._console_event(f"[SEARCH] '{req['target']}' is visible but not pickable here ({why or status}); "
                                    f"the rail cannot help: {rail_why}.")
            return False
        xy = det.xy_smooth if getattr(det, "xy_smooth", None) is not None else np.asarray(det.base_xyz)[:2]
        base = np.array([float(xy[0]), float(xy[1]), float(det.base_xyz[2])])
        failed = req.setdefault("failed_rail_steps", [])
        cur = int(self.rail.status.cur)
        limit = self._max_camera_corrections()
        if len(failed) >= limit or cur in failed:
            self._console_event(f"[SEARCH] '{req['target']}' still not pickable after {len(failed)} camera-guided "
                                f"rail correction(s) ({why or status}).")
            return False
        failed.append(cur)
        # Closed loop (v12.22): the world position comes from THIS fresh camera measurement at the reported rail
        # position, so the next rail target is relative to where the camera sees the object now - any rail scale /
        # alignment error of the previous move is measured and corrected instead of blocking.
        self._console_event(f"[SEARCH] '{req['target']}' is visible but cannot be picked from this rail position "
                            f"({why or status}) - camera-guided rail correction {len(failed)}/{limit}.")
        self._start_rail_search(req, world=self.kin.base_to_world(base), det=det)
        return True

    def _max_camera_corrections(self) -> int:
        return max(1, int(self.cfg.section("rail").get("max_camera_corrections", 4)))

    def _rail_precheck_pick(self, req: dict, det, now: float) -> bool:
        """
        v12.15: a detection the vision calls PICKABLE may still have no grasp plan from this base position (the reach
        band is only a radius check). Ask the unchanged grasp planner once; if it finds nothing, reposition the rail
        instead of starting a pick that would fail in CHECK_REACHABILITY.
        """
        if not self.rail.ready_for_motion()[0]:
            return False
        if not bool(self.cfg.section("rail").get("reposition_unpickable", True)):
            return False
        tgt = target_from_detection(det, self.vision.table_z, self.ctx.params.object_height)
        xy = np.asarray(tgt.xy, dtype=float).copy()
        cur = int(self.rail.status.cur)
        pending = req.get("pick_precheck")
        if pending is not None:
            future, old_xy, old_cur = pending
            if not future.done():
                return True
            req.pop("pick_precheck", None)
            if old_cur != cur or np.linalg.norm(xy - old_xy) > 0.012:
                return True  # refresh from the current stationary detection on the next tick
            try:
                plan, why = future.result()
            except Exception as e:
                self._auto_pick_request = None
                self.toast(f"Pick planning error: {e}", "error", 8.0)
                return True
        else:
            future = self.ctx.executor.submit(self.planner.plan, tgt, self.kin.current_q.copy(),
                                              "pick", float(self.ctx.params.pick_z_trim))
            req["pick_precheck"] = (future, xy, cur)
            return True
        if plan is not None:
            heavy = shoulder_overload(plan, self.kin, self.cfg)
            if heavy and not req.get("comfort_reposition_tried") and not self.rail_sync.geometry_issue():
                # v12.22: pickable from here, but at the edge of the shoulder servo's strength. Use the conveyor once
                # to bring the object closer; the rail planner keeps the current position if nothing is lighter, and
                # afterwards the pick runs from wherever the arm stands (never refused for this reason).
                req["comfort_reposition_tried"] = True
                req["comfort_search"] = True
                xy_d = det.xy_smooth if getattr(det, "xy_smooth", None) is not None else np.asarray(det.base_xyz)[:2]
                base = np.array([float(xy_d[0]), float(xy_d[1]), float(det.base_xyz[2])])
                self._console_event(f"[SEARCH] '{req['target']}' is reachable from here but heavy ({heavy}) - "
                                    f"letting the conveyor bring it closer first.")
                self._start_rail_search(req, world=self.kin.base_to_world(base), det=det,
                                        note=f"'{req['target']}': comparing rail positions for a lighter grasp "
                                             f"(current position included)")
                return True
            return False
        if self._rail_reposition_check(req, det, now, why=f"no grasp plan: {why}"):
            return True
        self._auto_pick_request = None
        self.toast(f"No safe grasp after rail planning: {why}", "warn", 8.0)
        return True

    def _retry_reconfirm(self, req):
        if req.get("last_search_world") is None or req.get("last_search_det") is None:
            return False
        if not self.rail.ready_for_motion()[0] or self.rail_sync.geometry_issue() or not self._scan_pose_ready():
            return False
        failed = req.setdefault("failed_rail_steps", [])
        cur = int(self.rail.status.cur)
        if len(failed) >= self._max_camera_corrections() or cur in failed:
            return False
        failed.append(cur)
        base = self.kin.world_to_base(req["last_search_world"])
        base[:2] += self.rail_sync.optical_offset() - req["last_search_offset"]
        self._console_event("[SEARCH] Candidate no longer visible; trying another IK-validated rail position")
        self._start_rail_search(req, world=self.kin.base_to_world(base), det=req["last_search_det"])
        return True

    def _rail_search_step(self, req: dict, search: RailSearch, now: float):
        res = search.tick(now)
        if res == RUNNING:
            return
        self._rail_search = None
        R = self.cfg.section("rail")
        comfort = bool(req.pop("comfort_search", False))
        if res == UNREACHABLE and comfort:
            # the optional 'lighter grasp' comparison found nothing better: the rail did not move, so pick from here
            self._console_event("[SEARCH] No lighter rail position - picking from the current position.")
            req.update(state="searching", phase="initial", frames_checked=set(),
                       prompt_set_at=max(now, float(self.vision.rail_gate_until)),
                       deadline=now + float(R.get("reconfirm_timeout_s", 12.0)))
            return
        if res == FOUND:
            ch = search.choice
            if ch is not None and (getattr(ch, "compared", False) or not getattr(ch, "here", False)):
                # every rail position (the current one included) was already compared for the lightest grasp:
                # do not repeat that comparison in the pre-pick check
                req["comfort_reposition_tried"] = True
            req["last_search_world"] = np.asarray(search.found_world, dtype=float).copy()
            req["last_search_det"] = search.found_det
            req["last_search_offset"] = search.found_offset.copy()
            req.update(state="searching", phase="reconfirm", frames_checked=set(),
                       prompt_set_at=max(now, float(self.vision.rail_gate_until)),
                       deadline=now + float(R.get("reconfirm_timeout_s", 12.0)),
                       expected_base_xy=search.expected_base_xy())
            self._console_event("[VISION] Reconfirming target from the new position ...")
            return
        self._auto_pick_request = None
        title = {NOT_FOUND: "Target not found", AMBIGUOUS: "Several matching objects", UNREACHABLE: "Unreachable",
                 CANCELLED: "Search cancelled"}.get(res, "Search failed")
        self.executive.status_message = f"RAIL SEARCH: {title}"
        self._console_event(f"[SEARCH] {title}: {search.reason}. No pickup started; the arm stays at the scan pose.")
        self.toast(f"{title}: {search.reason}", "warn" if res != CANCELLED else "info", 8.0)

    # ------------------------------------------------------------------ v12.22 automatic rail homing at start-up
    def _rail_autohome_enabled(self) -> bool:
        R = self.cfg.section("rail")
        cli = getattr(getattr(self, "settings", None), "_rail_autohome", None)
        on = bool(R.get("auto_home_on_startup", True)) if cli is None else bool(cli)
        return bool(R.get("enabled", True)) and on

    def _rail_autohome_arm(self):
        """At launch: the rail will be zeroed at the carriage's position once the arm has reached HOME.

        This is exactly 'rail home' + 'rail confirm' without typing them: the operator places the carriage on the
        reference mark (the ESP32 boots with the stepper driver disabled, so it can be pushed by hand) while the
        arm glides home. Manual rail commands keep working; a manual 'rail home' started first wins."""
        self._rail_autohome = None
        if not self._rail_autohome_enabled():
            return
        self._rail_autohome = {"t0": time.time()}
        if self.rail.available and not self.rail.homed:
            self._console_event("[RAIL] Start-up: place the carriage on the HOME reference mark now - it is zeroed "
                                "automatically when the arm reaches HOME.")

    def _rail_autohome_tick(self, now: float):
        a = getattr(self, "_rail_autohome", None)
        if a is None or self.startup_phase != "DONE":
            return
        R = self.cfg.section("rail")
        if now - float(a["t0"]) < float(R.get("auto_home_wait_s", 3.0)):
            return
        rail = self.rail
        if not rail.available:
            self._rail_autohome = None
            print(f"[RAIL] start-up auto-home skipped: {rail.unavailable_reason}")
            return
        if self._rail_homing is not None:          # the operator started 'rail home' by hand: manual wins
            self._rail_autohome = None
            return
        st = rail.status
        max_age = max(1.5, float(R.get("link_timeout_s", 1.5)))
        if st.t <= 0 or now - st.t > max_age:
            if now - float(a.get("t_req", 0.0)) > 0.5:
                a["t_req"] = now
                rail.request_status()               # wait for FRESH telemetry before deciding anything
            if now - float(a["t0"]) > float(R.get("auto_home_wait_s", 3.0)) + 8.0:
                self._rail_autohome = None
                self._console_event("[RAIL] Start-up auto-home skipped: no fresh rail status from the ESP32. "
                                    "Home by hand: 'rail home', then 'rail confirm'.")
            return
        self._rail_autohome = None
        if st.running or rail.running:
            self._console_event("[RAIL] Start-up auto-home skipped: the carriage is moving. Home by hand: "
                                "'rail home', then 'rail confirm'.")
            return
        if st.homed and st.enabled:
            # Warm restart of the app (ESP32 not reset): the motor was energised the whole time, so the counted
            # reference is still valid - re-zeroing here would make a carriage standing at e.g. 200 mm the new 0
            # and shift the travel limits past the real end of the rail.
            self._console_event(f"[RAIL] Already HOMED from the previous session ({rail.position_steps} steps / "
                                f"{rail.position_mm:.1f} mm) - reference kept. HOME (H) returns the carriage to 0; "
                                f"'rail home' + 'rail confirm' re-zeroes it.")
            return
        rail.configure()                            # speed / acceleration / limits (the ESP32 may have reset)
        rail.confirm_home()                         # ESP32: current position := 0 steps, HOMED
        rail.enable(True)
        self.rail_sync.geometry_verified = False
        self._rail_homing = {"stage": "confirming", "t": time.time(), "auto": True}
        self._console_event("[RAIL] Start-up auto-home: zeroing the rail at the current carriage position "
                            "('rail home' + 'rail confirm') ...")

    def _rail_startup_notice(self):
        if not self.rail.available:
            if bool(self.cfg.section("rail").get("enabled", True)):
                print(f"[RAIL] {self.rail.unavailable_reason}")
            return
        if not self.rail.homed:
            for line in ("[RAIL] NOT HOMED", "[RAIL] Please move carriage to reference mark: type 'rail home', "
                         "slide the carriage to the mark, then 'rail confirm'."):
                self._console_event(line)
            self.toast("RAIL NOT HOMED - type 'rail home' at the System> prompt", "warn", 6.0)

    # ------------------------------------------------------------------ v12 scan pose from the tip height
    def _update_scan_pose(self, why: str, registry=None) -> bool:
        S = self.cfg.section("scan")
        if str(S.get("mode", "fixed")) != "tip_height":
            return False
        if S.get("calibrated", False) and why != "recompute":
            print(f"[SCAN POSE] using the calibrated scan pose {self.cfg['scan_urdf_deg']} deg (tip measured "
                  f"{(S.get('measured_tip_height_m') or 0)*100:.1f} cm above the table; Shift+J to recalibrate)")
            return False
        table_z = float(self.ctx.params.z_floor)
        look, src = look_at_point(self.kin, self.cfg, self.vision.K, table_z, registry)
        q, info = compute_scan_pose(self.kin, self.cfg, self.vision.K, table_z, q_prev=self.kin.scan_q, look_xy=look)
        if q is None:
            print(f"[SCAN POSE] {why}: {info.get('reason')} - keeping {np.degrees(self.kin.scan_q).round(1).tolist()}")
            return False
        changed = float(np.max(np.abs(q - self.kin.scan_q))) > np.radians(0.5)
        self.kin.scan_q = q
        if changed or why == "start-up":
            print(f"[SCAN POSE] {why}: tip {float(S.get('tip_height_m', 0.12))*100:.0f} cm above the table "
                  f"(z_floor {table_z*100:.1f} cm{', correction %+.1f cm' % (S.get('z_correction_m', 0)*100) if S.get('z_correction_m') else ''}), "
                  f"camera aimed at {src} -> joints {np.degrees(q).round(1).tolist()} deg, gripper "
                  f"{info['elev_deg']:.0f} deg below horizontal (uncalibrated: press Shift+J at the scan pose to "
                  f"measure the real height)")
        return True

    def trigger_scan_calibration(self):
        """Shift+J: move to the scan pose and correct it until the camera measures the wanted tip height."""
        if self._busy_guard("scan calibration"):
            return
        S = self.cfg.section("scan")
        S["mode"] = "tip_height"
        table_z = float(self.ctx.params.z_floor)
        look, src = look_at_point(self.kin, self.cfg, self.vision.K, table_z, self.vision.registry)
        self._update_scan_pose("recompute", self.vision.registry)
        print(f"[SCAN CALIB] target tip height {float(S['tip_height_m'])*100:.0f} cm, camera aimed at {src}")
        self.mode_idx = 0
        self.executive.start(ScanCalibTask(self.ctx, look, table_z))

    # ------------------------------------------------------------------ v12 one task per selection
    def _busy_guard(self, what: str) -> bool:
        """True (and a toast) when a motion task is running: a click / key never pre-empts or duplicates it."""
        if self.executive.is_busy():
            t = self.executive.task
            self.toast(f"{t.name} running ({t.state_name}) - {what} ignored. Press STOP (B) first.", "warn", 3.0)
            return True
        if getattr(self, "_arm_rail_sequence", None) is not None:
            self.toast(f"Conveyor/arm sequence running - {what} ignored", "warn", 3.0)
            return True
        wf = getattr(self, "_pick_workflow", None)
        active_workflow_stages = {"returning_to_scan_before_rail", "returning_to_view", "pan_scan", "pan_found", "centering_for_place",
                                  "planning_place_rail", "moving_to_finger", "recovering_scan", "wait_manual", "wait_clear",
                                  "held_recovery"}
        if wf is not None and wf.get("stage") in active_workflow_stages and what != "place":
            self.toast("Post-pick placement workflow is active. Click a table point, hold your index fingertip still, or press HOME.",
                       "info", 4.0)
            return True
        rail = getattr(self, "rail", None)
        if rail is not None and (rail.running or getattr(self, "_rail_search", None) is not None
                                 or getattr(self, "_rail_job", None) is not None):
            self.toast(f"rail is moving / searching - {what} ignored. Press STOP (B) first.", "warn", 3.0)
            return True
        if self.startup_phase != "DONE":
            self.toast(f"start-up not finished - {what} ignored", "warn", 2.5)
            return True
        return False

    # ------------------------------------------------------------------ start-up / shut-down
    def _startup_begin(self):
        """Adopt the real servo pose (v11 firmware) or the firmware boot pose (HOME), hold it, then glide home."""
        S = self.cfg.section("startup")
        us = self.bridge.query_pose() if S.get("query_firmware_pose", True) else None
        if us is not None:
            q = self.limits.us_to_q(us[:5])
            sag = self.kin.sag_compensation(q)
            if sag is not None:
                q = q - sag                      # the pulses included sag compensation
            self.kin.current_q = np.asarray(q, dtype=np.float64)   # NOT clipped: the glide home brings it inside
            self.kin.gripper_us = int(us[5])
            warm = " (warm restart: servos kept their position)" if self.bridge.firmware_warm else ""
            print(f"[STARTUP] firmware reports servo pulses {us}{warm} -> starting from "
                  f"{np.degrees(self.kin.current_q).round(1).tolist()} deg")
        else:
            self.kin.current_q = self.kin.home_q.copy()
            self.kin.gripper_us = int(self.limits.home_gripper_us())
            if self.bridge.connected:
                print("[STARTUP] firmware does not report its pose (pre-v11 sketch) -> the servos are at the boot "
                      "pose (1500 us); one firmware-interpolated soft start eases them to HOME (gripper closed). "
                      "Flash firmware/esp32_pca9685_servo for jump-free restarts.")
                self.kin.last_change_t = time.time()
                self.executive.start(SoftStartTask(self.ctx, self.kin.home_q.copy(),
                                                   float(self.cfg.get("startup_ramp_s", 2.0))))
                self.latch_reference_pose()
                self.startup_phase = "HOMING"
                self._t_start = time.time()
                return
        self.kin.last_change_t = time.time()
        self.motion.apply_q(self.kin.current_q, force=True)   # hold exactly where we are: no motion
        self.latch_reference_pose()
        self.startup_phase = "WARMUP"
        self._t_start = time.time()

    def _startup_tick(self):
        if self.startup_phase in ("DONE", "INIT"):
            return
        S = self.cfg.section("startup")
        if self.startup_phase == "WARMUP":
            if time.time() - self._t_start < float(S.get("warmup_s", 0.8)) or self._ticks < 5:
                return
            home = self.limits.clip(self.kin.home_q)
            g_home = int(self.limits.home_gripper_us())
            far = float(np.max(np.abs(self.kin.current_q - home))) > np.radians(0.5) or \
                abs(int(self.kin.gripper_us) - g_home) > 5
            if S.get("go_home", True) and far:
                self.executive.start(JointMoveTask(self.ctx, home,
                                                   float(S.get("home_duration_s", 3.0)) * self.ctx.params.speed,
                                                   "STARTUP: GLIDING TO HOME (gripper closing)", gripper_us=g_home))
            self.startup_phase = "HOMING"
            return
        if self.startup_phase == "HOMING" and not self.executive.is_busy():
            self.startup_phase = "DONE"
            rel = getattr(self.vision.detector, "release_hold", None)
            if rel is not None:
                rel()                                      # YOLOE may load now
            self._start_reach_profile()
            if self.scan_on_start:
                self.trigger_scan_pose()
            else:
                self.toast("READY at HOME - press [V] / SCAN for the scan pose, [T] to find objects", "ok", 6.0)
            if getattr(self, "_rail_autohome", None) is None:
                self._rail_startup_notice()       # auto-home off: tell the operator to home by hand

    def _park(self):
        S = self.cfg.section("startup")
        if not self.park_on_exit or not self.bridge.connected:
            return
        if self.ctx.held is not None:
            print("[EXIT] Object is held; automatic park withheld. Secure the object before shutdown.")
            return
        if float(np.max(np.abs(self.kin.current_q - self.limits.clip(self.kin.home_q)))) < np.radians(1.0):
            return
        print("[EXIT] parking the arm at HOME before shutting down (startup.park_on_exit) ...")
        self.executive.abort("exit")
        self.executive.start(JointMoveTask(self.ctx, self.kin.home_q.copy(), 2.0, "PARKING AT HOME",
                                           gripper_us=int(self.limits.home_gripper_us())))
        dur = 0.0
        try:
            dur = float(self.executive.task.current.traj.duration)
        except Exception:
            pass
        timeout = max(float(S.get("park_timeout_s", 6.0)), dur + 1.5)
        t0 = time.time()
        while self.executive.is_busy() and time.time() - t0 < timeout:
            self.executive.update()
            try:
                _, display, _ = self.vision.process_frame(self.kin, self.ctx.params.z_floor,
                                                          self.ctx.params.lock_table_z, self.ctx.params.object_height)
                frame = display.copy()
                cv2.putText(frame, "PARKING AT HOME ...", (420, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 220, 255), 3)
                cv2.imshow(self.MAIN_WIN, frame)
                cv2.waitKey(1)
            except Exception:
                time.sleep(0.02)
        print("[EXIT] parked." if not self.executive.is_busy() else "[EXIT] park timed out.")

    # ------------------------------------------------------------------ reach map (cached, own thread)
    def _reach_cache_key(self, table_z: float) -> str:
        P = self.cfg.section("pick")
        urdf = self.settings.path(self.settings.urdf_path)
        st = os.stat(urdf)
        blob = json.dumps({
            "urdf": [st.st_size, int(st.st_mtime)], "lo": np.round(self.limits.lo, 4).tolist(),
            "hi": np.round(self.limits.hi, 4).tolist(),
            "p": [P[k] for k in ("table_clearance_m", "grasp_height_ratio", "min_approach_elev_deg", "ik_pos_tol_m",
                                 "ik_ang_tol_deg", "wrist_clearance_m", "object_height_default_m",
                                 "reach_trim_m", "start_roll_deg")],
            "tcp": self.cfg.get("tcp_ahead_of_camera_m"), "table_z": round(float(table_z), 4), "v": 20}, sort_keys=True)
        return hashlib.sha1(blob.encode()).hexdigest()[:16]

    def _start_reach_profile(self):
        """Reach band for OUT OF REACH, at the table height the planner really uses (v12.6: was a hard-coded 1.5 cm)."""
        if self._reach_started:
            return
        self._reach_started = True
        table_z = round(float(self.ctx.params.z_floor), 4)
        self._reach_z = table_z
        cache = self.settings.path(".reach_cache.json")
        key = self._reach_cache_key(table_z)
        try:
            with open(cache) as f:
                d = json.load(f)
            if d.get("key") == key:
                prof = d["profile"]
                prof["best_elev_deg"] = {float(k): v for k, v in prof.get("best_elev_deg", {}).items()}
                self._reach_result = prof
                return
        except Exception:
            pass

        def work():
            prof = self.planner.reach_profile(table_z, float(self.cfg.section("pick")["object_height_default_m"]))
            try:
                with open(cache, "w") as f:
                    json.dump({"key": key, "profile": {**prof, "best_elev_deg": {str(k): v for k, v in
                                                                                 prof["best_elev_deg"].items()}}}, f)
            except Exception:
                pass
            return prof

        box = {}

        def run():
            try:
                box["prof"] = work()
            except Exception as e:
                box["err"] = e
        self._reach_box = box
        threading.Thread(target=run, daemon=True, name="reach-map").start()

    def _maybe_refresh_reach(self):
        """v12.6: Table Z changed -> recompute the reach band for the new height (about 0.5 s, own thread)."""
        if not self._reach_started or getattr(self, "_reach_box", None) is not None or self._reach_result is not None:
            return
        z = round(float(self.ctx.params.z_floor), 4)
        if self._reach_z is None or abs(z - self._reach_z) < 1e-4:
            return
        self._reach_started = False          # the next call starts a fresh computation at the new height
        self._start_reach_profile()

    def _poll_reach(self):
        prof = self._reach_result
        if prof is None and getattr(self, "_reach_box", None):
            if "err" in self._reach_box:
                print(f"[REACH] profile failed: {self._reach_box['err']}")
                self._reach_box = None
                return
            prof = self._reach_box.get("prof")
        if prof is None:
            return
        self._reach_result, self._reach_box = None, None
        self.vision.reach_profile = prof
        self.vision.reach_fn = self._reach_check
        print(f"[REACH] table-level grasps possible from {prof['any_in']*100:.0f} to "
              f"{prof['any_out']*100:.0f} cm (steep >=65deg up to {prof['steep_out']*100:.0f} cm)")

    # ------------------------------------------------------------------ helpers
    def _remember_sliders(self):
        """Persist table / object height / speed / marker touch offset / object-only pick Z trim."""
        ui = self.cfg.section("ui")
        if not ui.get("remember_sliders", True) or not self.panel.has_sliders:
            return
        P = self.ctx.params
        cur = (round(P.z_floor, 4), round(P.object_height, 4), round(P.speed, 2),
               round(P.z_offset, 4), round(P.pick_z_trim, 4))
        if self._ui_saved is None:
            self._ui_saved = cur
            return
        if cur != self._ui_saved:
            if self._ui_changed_t == 0.0:
                self._ui_changed_t = time.time()
            if time.time() - self._ui_changed_t > 1.5:
                old_z = self._ui_saved[0]
                (ui["z_floor_m"], ui["object_height_m"], ui["speed"], ui["z_offset_m"],
                 ui["pick_z_trim_m"]) = cur
                self.cfg.save()
                self._ui_saved, self._ui_changed_t = cur, 0.0
                if abs(cur[0] - old_z) > 1e-4 and not self.executive.is_busy():
                    self._update_scan_pose("table height changed")
        else:
            self._ui_changed_t = 0.0

    def latch_reference_pose(self):
        self.pose_reference_q = self.kin.current_q.copy()
        self.slider_baseline_rad = self.panel.joint_sliders_rad()
        self.kb_joint_delta[:] = 0.0
        # the gripper slider only takes over once it is actually moved (no snap to 1500 us after a task)
        self.grip_slider_ref = self.panel.gripper_slider_us() if self.panel.has_sliders else None

    def _reach_check(self, xy: np.ndarray):
        prof = self.vision.reach_profile
        if not prof:
            return True, 0.0
        r = float(np.hypot(xy[0], xy[1]))
        ok = prof["any_in"] - 0.005 <= r <= prof["any_out"] + 0.005
        return ok, 0.0

    # ------------------------------------------------------------------ triggers (v9 + new)
    def trigger_hand_eye(self):
        """v10.4 [9]: automatic hand-eye calibration around the CURRENT pose (all markers must be in view)."""
        if self._busy_guard("hand-eye calibration"):
            return
        n = len(self.vision.visible_this_frame)
        if n < 3:
            self.toast(f"HAND-EYE: only {n} markers in view - move the arm (e.g. SCAN) so that at least 3 (ideally "
                       f"all 4) markers are visible, then press [9]", "warn", 5.0)
            return
        self.mode_idx = 0
        print(f"[HAND_EYE] starting around joints {np.degrees(self.kin.current_q).round(1).tolist()} deg "
              f"with markers {sorted(self.vision.visible_this_frame)} in view")
        self.executive.start(HandEyeCalibTask(self.ctx, self.kin.current_q.copy()))

    def trigger_home(self):
        """Full HOME from an idle arm: stop rail activity, return the carriage, then park the arm."""
        self._fb_quiet = True
        self._auto_pick_request = None
        # Do not move the rail underneath an arm that was interrupted at an arbitrary joint pose.
        # HOME is a coordinated recovery action, not an emergency stop; let the current arm task finish first.
        if self.executive.is_busy():
            task_name = str(getattr(self.executive.task, "name", "arm task"))
            message = f"HOME not started: {task_name} is still running. Wait for it to finish, then request HOME."
            self.toast(message, "warn", 7.0)
            self._console_event(f"[WORKFLOW] {message}")
            return False
        self._rail_interrupt("HOME requested")
        self.mode_idx = 0
        self._restore_pick_prompt()
        self._pick_workflow = None
        self._finger_tracker = None
        self._arm_rail_sequence = None
        R = self.cfg.section("rail")
        rail_target = int(R.get("operational_home_steps", 0))
        g_cmd = int(self.limits.home_gripper_us()) if self.ctx.held is None else None
        self.toast("HOME: stopping conveyor, then returning arm and conveyor to home", "info", 5.0)
        # An unhomed/unavailable/disabled rail is never driven by guesswork. The arm may still park if the rail
        # reports that it is stationary; the toast makes the partial-home condition explicit.
        return self._queue_rail_then_arm(rail_target, self._home_joint_target(), action="home_complete",
                                         arm_label="MOVING TO HOME POSE", duration_s=2.4,
                                         allow_arm_only=True, gripper_us=g_cmd)

    def trigger_scan_pose(self, gripper_us: Optional[int] = None):
        if self._pick_workflow is not None and self.ctx.held is not None:
            self.toast("The post-pick placement workflow owns the scan pose. Choose a finger point/click, press STOP, or HOME.",
                       "info", 4.0)
            return
        self._rail_interrupt("SCAN pressed")
        if self._rail_still_moving("scan"):
            return
        self.executive.abort()
        self._update_scan_pose("scan", self.vision.registry)
        q_scan = self.kin.scan_q.copy()
        q_scan[4] = 0.0                      # camera-safe roll (the camera does not roll with S5)
        g_cmd = (int(gripper_us) if gripper_us is not None else
                 (int(self.limits.home_gripper_us()) if self.ctx.held is None else None))
        self.executive.start(JointMoveTask(self.ctx, q_scan, 2.0, "MOVING TO SCAN POSE",
                                           gripper_us=g_cmd))

    def trigger_neutral(self):
        if self._pick_workflow is not None and self.ctx.held is not None:
            self.toast("The post-pick placement workflow owns the arm pose. Choose a finger point/click, press STOP, or HOME.",
                       "info", 4.0)
            return
        self._rail_interrupt("NEUTRAL pressed")
        if self._rail_still_moving("neutral"):
            return
        self.executive.abort()
        self.mode_idx = 0
        self.executive.start(JointMoveTask(self.ctx, self.kin.neutral_q.copy(), 2.0, "MOVING TO NEUTRAL POSE"))

    def trigger_marker_action(self, marker_id: int, guard: bool = True):
        if guard and self._busy_guard(f"marker {marker_id}"):
            return
        task = MarkerTouchTask.create(self.ctx, marker_id)
        if task is None:
            self.executive.status_message = f"MARKER ID:{marker_id} NOT IN REGISTRY YET! Move to Scan Pose first."
            self.toast(self.executive.status_message, "warn")
            return
        self.executive.start(task)

    def trigger_pick(self, det, override: bool = False) -> bool:
        if self._busy_guard(f"pick '{det.label}'"):
            return False
        if self.ctx.held is not None:
            self.toast(f"Already holding '{self.ctx.held.label}' - place it or press [U]", "warn")
            return False
        R = self.cfg.section("rail")
        auto_request = self._auto_pick_request
        if bool(R.get("enabled", True)) and not self.rail.available:
            self.toast(f"Cannot pick safely: the configured rail controller is unavailable ({self.rail.unavailable_reason}). "
                       "Reconnect the ESP32; do not assume the conveyor is at zero.", "error", 9.0)
            return False
        # v12.22 fix: the pick needs a CURRENT trusted step count (rail homed, enabled, stopped, fresh telemetry) so
        # the post-pick workflow can return the carriage to its home step. It no longer depends on the optical
        # rail-geometry check (that refused picks of visible, reachable objects after a sweep had stopped mid-rail)
        # and it is checked NOW, not only when the request was typed.
        rail_anchor, rail_why = self._rail_step_anchor_status()
        if bool(R.get("enabled", True)) and rail_anchor is None:
            self.toast(f"Cannot pick yet: {rail_why}.", "error", 9.0)
            ev = getattr(self, "_console_event", None)
            if ev is not None and auto_request is not None:
                ev(f"[ARM] Pickup not started: {rail_why}.")
            return False
        workflow_anchor = (auto_request.get("rail_home_steps") if auto_request is not None else None)
        if workflow_anchor is None:
            workflow_anchor = rail_anchor
        if det.base_xyz is None:
            self.toast("Object position unknown (detection could not be located on the table)", "error")
            return False
        if not getattr(det, "pickable", det.in_workspace) and not override:
            st = getattr(det, "pick_status", "?")
            r = float(np.hypot(det.base_xyz[0], det.base_xyz[1])) * 100
            why = {
                "OUT OF REACH": f"'{det.label}' is {r:.0f} cm from the base - outside the grasp band",
                "TOO WIDE": f"'{det.label}' is ~{(det.width_m or 0)*100:.1f} cm wide, the gripper opens "
                            f"{float(self.cfg['gripper_open_width_m'])*100:.1f} cm",
                "NO MARKER": f"'{det.label}': no ArUco marker seen yet - put one near it (<= "
                             f"{float(self.cfg.section('pick').get('marker_zone_radius_m', 0.3))*100:.0f} cm) "
                             f"or use a 4-marker area",
            }.get(st, f"'{det.label}' not pickable: {st}")
            self.toast(why + "  (Shift+click to try anyway)", "warn", 5.0)
            return False
        sel = self.vision.targets.select(det)            # v10.3 base-frame tracker follows THIS object
        if sel is None:
            self.toast("Object has no track/position yet - wait a moment and click again", "warn")
            return False
        tgt = target_from_detection(det, self.vision.table_z, self.ctx.params.object_height, force=override)
        if bool(self.cfg.section("workflow").get("enabled", True)):
            anchor = 0 if bool(R.get("enabled", True)) else None
            detector = self.vision.detector
            self._pick_workflow = {
                "stage": "picking",
                "home_steps": None if anchor is None else int(anchor),
                "search_origin_steps": workflow_anchor,
                "original_prompt": str(detector.prompt),
                "detector_was_enabled": bool(detector.enabled),
                "started_at": time.time(),
            }
        x0, y0, x1, y1 = det.bbox
        print(f"[CLICK-TO-PICK] #{det.track_id} '{det.label}' conf {det.conf:.2f} box ({x0},{y0},{x1},{y1}) grasp px "
              f"({det.grasp_px[0]:.0f},{det.grasp_px[1]:.0f}) plane {det.plane_src or '-'} | samples {det.n_obs} "
              f"spread {'-' if det.pos_std_m is None else f'{det.pos_std_m*1000:.1f}mm'} "
              f"{'STABLE' if det.stable else 'not yet stable'}")
        print(f"[CLICK-TO-PICK] '{det.label}' ({det.conf:.2f}) [{getattr(det, 'pick_status', '?')}] at base "
              f"({tgt.xy[0]*100:.1f}, {tgt.xy[1]*100:.1f}) cm, table z {tgt.table_z*100:.1f} cm, "
              f"h {tgt.height_m*100:.1f} cm, w {('%.1f' % (tgt.width_m*100)) if tgt.width_m else '?'} cm"
              f"{'' if tgt.width_trusted else ' (width from a flat view - re-measured from above)'}"
              f"{' [FORCED]' if override else ''}")
        self.mode_idx = 0
        self.executive.start(PickTask(self.ctx, tgt))
        self.toast(f"PICKING '{det.label}'", "info", 2.5)
        return True

    def trigger_place(self, x: int, y: int, override: bool = False):
        wf = self._pick_workflow
        if wf is not None and self.ctx.held is not None:
            allowed = {"pan_scan", "wait_manual", "held_recovery"}
            if wf.get("stage") not in allowed:
                self.toast("A placement step is already running. Wait for it to finish before choosing another point.",
                           "warn", 4.0)
                return
            ts = float(self.vision.last_frame_wall or 0.0)
            xyz = self.vision.click_to_table(x, y, self.kin, t_frame=ts or None)
            if xyz is None:
                self.toast("Could not project the click onto the table", "error")
                return
            world = self.kin.base_to_world(np.asarray(xyz, dtype=np.float64), float(self.kin.rail_d))
            self._queue_finger_world_target(world, "manual click", override=override)
            return
        if self._busy_guard("place"):
            return
        xyz = self.vision.click_to_table(x, y, self.kin, t_frame=self.vision.last_frame_wall or None)
        if xyz is None:
            self.toast("Could not project the click onto the table", "error")
            return
        self._start_place_xy(xyz[:2], source="manual click", override=override)

    def release_gripper(self):
        was_holding = self.ctx.held is not None
        self._restore_pick_prompt()
        self._pick_workflow = None
        self._arm_rail_sequence = None
        was_busy = self.executive.is_busy()
        held_label = self.ctx.held.label if self.ctx.held is not None else None
        self.executive.abort()
        open_us = int(self.cfg["gripper_open_us"])
        self.motion.set_gripper(open_us, force=True)
        if held_label:
            print(f"[RELEASE] Dropped '{held_label}'")
        self.ctx.held = None
        self.kin.payload_kg = 0.0
        self.executive.status_message = "GRIPPER OPENED"
        # In hold-to-place mode, U is an intentional air-drop command. If the arm was already
        # stationary while holding, return to the scan pose with the jaws held OPEN. Never auto-move
        # back to scan when U interrupted an active motion (that remains a stop/release action).
        if was_holding and not was_busy and self.startup_phase == "DONE":
            self.toast("Released in air — returning to scan with gripper open", "info", 3.0)
            self.trigger_scan_pose(gripper_us=open_us)

    def set_prompt(self, text: str, *, preserve_auto_pick: bool = False):
        text = str(text).strip()
        if self._pick_workflow is not None and self.ctx.held is not None:
            self.toast("The post-pick placement workflow is active; object-search prompts are paused until placement/HOME.",
                       "info", 4.0)
            return
        if not preserve_auto_pick:
            # A manual T-key prompt replaces any pending terminal-command auto-pick request.
            self._fb_quiet = True
            self._auto_pick_request = None
        self.vision.detector.set_prompt(text)
        # Remember the latest named prompt across launches. YOLOE's a|b syntax is a synonym group:
        # first word is the display label; subsequent words are the semantic descriptions searched by YOLOE.
        self.cfg.section("yolo")["default_prompt"] = text
        self.cfg.save()
        if text and not self.vision.detector.enabled:
            self.vision.detector.toggle()
        if text:
            self.toast("Saved YOLO prompt. Use 'Display name|class|synonym' to name known objects.", "info", 3.5)

    # ------------------------------------------------------------------ input
    def on_mouse_click(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if flags & cv2.EVENT_FLAG_CTRLKEY:
            # A manual click defines the physical gripper/TCP midpoint in the camera image.
            # The automatic jaw detector normally nudges this point horizontally every frame;
            # leave that mode immediately so the user's calibration remains fixed.
            self.cfg["gripper_crosshair_px"] = [int(x), int(y)]
            self.cfg["auto_detect_gripper_x"] = False
            self.cfg.save()
            print(f"[CROSSHAIR] Manually locked gripper midpoint at ({int(x)}, {int(y)}); "
                  "automatic jaw-X tracking disabled")
            return
        override = bool(flags & cv2.EVENT_FLAG_SHIFTKEY)

        btn = button_at(x, y, self.minimal)
        if btn:
            self._press(btn)
            return
        # v12: one selection = one task. A double click (or a click bounce) within 0.4 s is ignored; while a task
        # runs, the trigger_* guards refuse new motion (STOP first).
        now = time.time()
        if now - self._last_click_t < 0.4:
            return
        self._last_click_t = now

        # 1) a detected object?
        det = self.vision.find_clicked_detection(x, y, self.kin)
        if det is not None and self.ctx.held is None:
            self.trigger_pick(det, override)
            return
        # 2) a marker? (v9 click-to-touch)
        clicked_id = self.vision.find_clicked_marker(x, y, time.time())
        if clicked_id is not None and self.ctx.held is None:
            print(f"[CLICK-TO-TOUCH] Selected Marker ID:{clicked_id}!")
            self.trigger_marker_action(clicked_id)
            return
        # 3) holding something -> place where clicked
        if self.ctx.held is not None:
            self.trigger_place(x, y, override)

    def _press(self, btn: str):
        if btn == "home":
            self.trigger_home()
        elif btn == "scan":
            self.trigger_scan_pose()
        elif btn == "mode":
            self.executive.abort()
            self.mode_idx = (self.mode_idx + 1) % len(self.MODES)
            self.latch_reference_pose()
            print(f"[MODE] Switched to {self.MODES[self.mode_idx]}")
        elif btn == "reset_ids":
            self.ctx.visited_ids.clear()
            self.vision.registry.clear()
            print("[INFO] Cleared visited ArUco history.")
        elif btn == "style":
            P_cfg = self.cfg.section("pick")
            cur = str(P_cfg.get("movement_style", "curved")).lower()
            nxt = STYLES[(STYLES.index(cur) + 1) % len(STYLES)] if cur in STYLES else "curved"
            P_cfg["movement_style"] = nxt
            self.cfg.save()
            print(f"[PICK STYLE] Switched trajectory movement style to '{nxt.upper()}'")
            self.toast(f"PATH STYLE: {nxt.upper()}", "info", 2.0)
        elif btn.startswith("go"):
            idx = int(btn[2:])
            if idx < len(self.settings.target_ids):
                self.trigger_marker_action(self.settings.target_ids[idx])
        elif btn == "scan_calib":
            self.trigger_scan_calibration()
        elif btn == "auto":
            self.mode_idx = 2
            print("[COMMAND] Switched to AUTO_ARUCO mode!")
        elif btn == "prompt":
            self.typing, self.typed = True, self.vision.detector.prompt
        elif btn == "yolo":
            print(f"[YOLO] {'enabled' if self.vision.detector.toggle() else 'disabled'}")
        elif btn == "neutral":
            self.trigger_neutral()
        elif btn == "release":
            self.release_gripper()
        elif btn == "stop":
            self._fb_quiet = True
            self._sound("stop")
            self._auto_pick_request = None
            self._rail_interrupt("STOP pressed")         # v12.14: STOP also stops the rail
            self.executive.abort("STOP pressed")
            self._arm_rail_sequence = None
            if self._pick_workflow is not None:
                self._restore_pick_prompt()
                self._pick_workflow["stage"] = "held_recovery" if self.ctx.held is not None else "cancelled"
            self.mode_idx = 0
            self.latch_reference_pose()
        elif btn == "rail_go":
            self.rail_goto_slider()
        elif btn == "rail_home":
            self.trigger_home()
        elif btn == "minimal":
            self.minimal = not self.minimal
            print(f"[VIEW] {'minimal (overlay only) - [D]/[Tab] or click the fps badge for the full view' if self.minimal else 'full HUD'}")

    def handle_typing_key(self, k: int):
        if k in (13, 10):
            self.typing = False
            self.set_prompt(self.typed)
        elif k == 27:
            self.typing = False
        elif k in (8, 127):
            self.typed = self.typed[:-1]
        elif 32 <= k <= 126 and len(self.typed) < 60:
            self.typed += chr(k)

    def handle_key(self, k: int):
        if k in (13, 10):                     # v12.24 ENTER: push-to-talk voice command
            self._voice_arm()
            return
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
            self._press("mode")
            return
        if k in (ord('t'), ord('T'), ord('/')):
            self._press("prompt")
            return
        if k in (ord('y'), ord('Y')):
            self._press("yolo")
            return
        if k in (ord('n'), ord('N')):
            self.trigger_neutral()
            return
        if k in (ord('u'), ord('U')):
            self.release_gripper()
            return
        if k in (ord('b'), ord('B')):
            self._press("stop")
            return
        if k in (ord('d'), ord('D'), 9):      # 9 = Tab
            self._press("minimal")
            return
        if k in (ord('F'),):                  # Shift+F: cycle path style (button label says (F))
            self._press("style")
            return
        if k == ord('R'):                     # v12.14 Shift+R: move the rail to the rail target slider
            self.rail_goto_slider()
            return
        if k in (ord('i'), ord('I')):
            self.kin.neutral_q = self.kin.current_q.copy()
            self.cfg["neutral_urdf_deg"] = [round(float(x), 2) for x in np.degrees(self.kin.neutral_q)]
            self.cfg.save()
            print(f"[SAVED NEUTRAL POSE] {self.cfg['neutral_urdf_deg']} deg")
            return
        if k in (ord('g'), ord('G')):
            self.cfg["auto_detect_gripper_x"] = not bool(self.cfg.get("auto_detect_gripper_x", True))
            self.cfg.save()
            print(f"[GRIPPER TRACK] Auto-detect gripper jaw X = {self.cfg['auto_detect_gripper_x']}")
            return
        if k == ord('9'):
            self.trigger_hand_eye()
            return
        if k == ord('J'):                     # Shift+J (lower-case j = base jog, kept from v9)
            self.trigger_scan_calibration()
            return
        if k in (ord('-'), ord('=')):
            y = self.cfg.section("yolo")
            y["conf"] = round(float(np.clip(float(y.get("conf", 0.15)) + (0.02 if k == ord('=') else -0.02), 0.04,
                                            0.9)), 2)
            self.cfg.save()
            new, keep = self.vision.detector.thresholds()
            self.toast(f"YOLOE new-object confidence {new:.2f} (tracks kept down to {keep:.2f})", "info", 2.5)
            return
        if k in (ord('k'), ord('K')):
            if self.kin.hand_eye_X is not None:
                self.toast("hand-eye calibration active - [K] (tilt only) not used; [9] redoes the hand-eye "
                           "calibration", "info", 4.0)
                return
            if not self._near_scan_pose():
                print("[CAM CALIB] WARNING: not at the scan pose - the tilt correction will be measured at THIS pose")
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
            self.cfg.section("scan")["mode"] = "fixed"      # your hand-set pose wins over the computed one
            self.cfg.save()
            print(f"[SAVED SCAN POSE] {self.cfg['scan_urdf_deg']} deg")
            self.toast(f"SCAN POSE SAVED {self.cfg['scan_urdf_deg']}", "ok", 3.0)
            return
        if k in (ord('z'), ord('Z')):
            self.trim_idx = (self.trim_idx + 1) % 5
            return
        if k in (ord('['), ord(']')):
            i = self.trim_idx
            self.cfg["home_us"][i] = int(np.clip(self.cfg["home_us"][i] + (5 if k == ord(']') else -5), 1200, 1800))
            self.cfg.save()
            self.limits.refresh()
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
            self.kin.gripper_us = min(int(self.cfg["max_us"][5]), self.kin.gripper_us + 80)
        elif k == ord('p'):
            self.kin.gripper_us = max(int(self.cfg["min_us"][5]), self.kin.gripper_us - 80)

    # ------------------------------------------------------------------ per-tick logic
    def _near_scan_pose(self, tol_deg: float = 3.0) -> bool:
        return float(np.max(np.abs(np.degrees(self.kin.current_q[:4] - self.kin.scan_q[:4])))) <= tol_deg

    def _auto_calibration(self):
        if self.auto_calibrated or not self.kin.is_settled() or self.executive.is_busy() or self._rail_busy():
            return
        # v10.3: the tilt correction is only valid for the pose it was measured at - measure it where the
        # objects are detected (the scan pose), never at an arbitrary manual pose
        if not self._near_scan_pose():
            return
        he = self.cfg.get("hand_eye")
        if self.kin.hand_eye_X is not None:            # v10.4: calibrated mount - no tilt guessing needed
            self.auto_calibrated = True
            self.calib_banner = (f"HAND-EYE CALIBRATED ({he.get('date', '?')}, {he.get('rms_mm', '?')} mm) | "
                                 f"click an object / [9] recalibrate")
            return
        for obs in self.vision.visible_this_frame.values():
            if obs.is_cleanly_visible and float(np.linalg.norm(obs.tvec_cam)) < 0.80:
                self.auto_calib_normals.append(obs.normal_cam)
        if len(self.auto_calib_normals) >= 12:
            ang = self.kin.calibrate_camera_tilt(self.auto_calib_normals)
            self.cfg.save()
            self.auto_calibrated = True
            vis_ids = sorted(list(self.vision.registry.keys()))
            self.calib_banner = (f"CALIBRATION DONE (Tilt {ang:.1f} deg)! "
                                 f"Press [0-3] or Click Marker {vis_ids} / [A]=Auto | [T] find objects")
            print(f"\n[CALIBRATION DONE] Tilt corrected by {ang:.2f} deg | Ready for commands!\n")

    def _idle_modes(self):
        P = self.ctx.params
        mode = self.MODES[self.mode_idx]
        lo, hi = self.limits.lo, self.limits.hi
        if mode == "MANUAL_JOINT":
            slider_delta = self.panel.joint_sliders_rad() - self.slider_baseline_rad
            if self.panel.has_sliders and self.ctx.held is None:
                g = self.panel.gripper_slider_us()
                ref = getattr(self, "grip_slider_ref", None)
                if ref is None or abs(g - ref) > 2:
                    self.grip_slider_ref = None                 # slider moved: follow it from now on
                    self.kin.gripper_us = g
            target_q = np.clip(self.pose_reference_q + slider_delta + self.kb_joint_delta, lo, hi)
            diff = target_q - self.kin.current_q
            max_err = float(np.max(np.abs(diff)))
            step_lim = 0.04 * P.speed
            q_next = self.kin.current_q + (diff / max_err) * step_lim if max_err > step_lim else target_q
            self.motion.apply_q(q_next)
        elif mode == "MANUAL_IK_XYZ":
            q_ik, _ = self.kin.solve_ik(self.panel.ik_xyz(), K=self.vision.K, w_gaze=0.0)
            diff = q_ik - self.kin.current_q
            max_err = float(np.max(np.abs(diff)))
            step_lim = 0.04 * P.speed
            q_next = self.kin.current_q + (diff / max_err) * step_lim if max_err > step_lim else q_ik
            self.motion.apply_q(q_next)
        elif mode == "AUTO_ARUCO":
            now = time.time()
            ids = list(self.settings.target_ids)
            unvisited = [m for m in ids if m not in self.ctx.visited_ids and m in self.vision.registry
                         and (now - self.vision.registry[m].timestamp) < 2.5]
            if unvisited:
                unvisited.sort(key=lambda m: np.linalg.norm(self.vision.registry[m].tvec_cam))
                self.trigger_marker_action(unvisited[0], guard=False)
            elif len(self.ctx.visited_ids) < len(ids):
                q_patrol = self.kin.scan_q.copy()
                q_patrol[0] = self.patrol_yaws[self.patrol_idx % len(self.patrol_yaws)]
                q_patrol[4] = self.kin.current_q[4]
                self.patrol_idx += 1
                self.executive.start(JointMoveTask(self.ctx, q_patrol, 1.5, "AUTO PATROL SCAN"))
            else:
                print("[AUTO COMPLETE] All markers touched and held! Returning to Scan Pose.")
                self.mode_idx = 0
                self.trigger_scan_pose()

    def _tick(self) -> bool:
        now = time.time()
        dt, self._t_last_loop = now - self._t_last_loop, now
        if dt > 0:
            self.loop_fps = 0.9 * self.loop_fps + 0.1 * (1.0 / dt) if self.loop_fps else 1.0 / dt
        self._ticks += 1
        self.ctx.params = self.panel.read()
        P = self.ctx.params
        self._poll_reach()
        self._maybe_refresh_reach()
        self._remember_sliders()
        # 0. v12.14 rail telemetry -> kinematics + vision gating (before the frame is processed)
        self._rail_tick()

        # 1. Vision (only new camera frames are processed; otherwise the cached overlay is reused)
        _, display, _ = self.vision.process_frame(self.kin, P.z_floor, P.lock_table_z, P.object_height)

        # 2. Auto camera-tilt calibration (v9)
        self._auto_calibration()

        # 3. Start-up sequence, active task / idle modes
        self._startup_tick()
        if self.executive.is_busy():
            if self.executive.update():
                self.latch_reference_pose()
                self._workflow_task_finished(str(self.executive.last_task_name or ""),
                                             str(self.executive.last_outcome or ""))
                if self.executive.last_outcome == FAILED:
                    self.toast(self.executive.status_message, "error", 6.0)
                elif self.executive.last_task_name in ("PICK", "PLACE", "SCAN_CALIB", "HAND_EYE"):
                    self.toast(self.executive.status_message, "ok", 5.0)
                if self._auto_pick_started_label and self.executive.last_task_name == "PICK":
                    ok = self.executive.last_outcome != FAILED
                    self._sound("success" if ok else "fail")
                    self._console_event(f"[SYSTEM] {'Pickup finished' if ok else 'Pickup failed'}: "
                                        f"{self.executive.status_message}")
                    self._auto_pick_started_label = None
        elif self.startup_phase == "DONE":
            workflow_holds_arm = (self._pick_workflow is not None and self.ctx.held is not None and
                                  self._pick_workflow.get("stage") in {
                                      "returning_to_scan_before_rail", "returning_to_view", "pan_scan", "pan_found", "centering_for_place",
                                      "planning_place_rail", "moving_to_finger", "recovering_scan", "wait_manual", "wait_clear",
                                      "held_recovery"})
            # Manual slider/IK idle control must not compete with a held-object finger scan / placement.
            if self._arm_rail_sequence is None and not workflow_holds_arm:
                self._idle_modes()
        self._arm_rail_sequence_tick()
        self._workflow_finger_detection_tick()
        self._workflow_placement_tick()
        self.kin.flush_view()          # v12: rate-limited 3-D view; always ends on the latest commanded pose

        # 4. HUD & input (the minimal view skips the bars and buttons)
        frame = display.copy()
        draw_hud(self, frame)
        self._draw_voice_status(frame)
        wf = self._pick_workflow or {}
        if wf.get("stage") in ("pan_scan", "wait_manual", "wait_clear"):
            px = wf.get("finger_pixel")
            if px is not None and time.time() - wf.get("finger_pixel_ts", 0) < 0.65:
                cv2.circle(frame, px, 10, (0, 255, 0), 2)
            cv2.putText(frame, self.executive.status_message[:100], (15, frame.shape[0] - 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.imshow(self.MAIN_WIN, frame)
        k = cv2.waitKey(1) & 0xFF
        if self.typing:
            if k not in (255,):
                self.handle_typing_key(k)
        else:
            if k == 27:
                return False
            if k != 255:
                self.handle_key(k)
        self._voice_tick()
        self._drain_command_results()
        self._auto_pick_tick()
        self._feedback_tick()
        for b in self.panel.pressed_buttons():
            self._press(b)
        if not self.typing:
            for k2 in self.panel.keyboard_events():
                self.handle_key(k2)
        time.sleep(0.002)
        return True

    def run(self):
        self._rail_autohome_arm()  # v12.22: zero the rail automatically once the arm is at HOME
        self._startup_begin()      # v11: start where the arm is, glide to HOME (no automatic scan pose)
        try:
            while self._tick():
                pass
        except KeyboardInterrupt:
            print("\n[INFO] Shutting down cleanly...")
        finally:
            try:
                if self.rail.running:
                    self.rail.stop()                 # v12.14: never leave the carriage moving
            except Exception:
                pass
            try:
                self._park()
            except Exception as e:
                print(f"[EXIT] park failed: {e}")
            if self._finger_detector is not None:
                self._finger_detector.close()
            if getattr(self, "voice", None) is not None:
                self.voice.close()
            self.vision.release()
            cv2.destroyAllWindows()
            self.ctx.executor.shutdown(wait=False, cancel_futures=True)
            self.kin.shutdown()
            self.bridge.close()
