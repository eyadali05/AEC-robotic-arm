"""
v12.14 linear rail (P1): rail <-> vision synchronisation, automatic object search and the axis-direction check.

RailSync          the ONLY place that turns rail telemetry into kinematic / vision state:
                    * kin.rail_d follows the ESP32-REPORTED position (never the commanded one)
                    * before a commanded move (and on any unexpected motion) vision is paused; when the ESP32 reports
                      the stop, stored base-frame positions are shifted by the measured displacement and frames
                      before stop + settle are ignored
                    * homing / enable changes make the old base-frame memory untrustworthy -> it is cleared

RailSearch        tick-driven state machine started by the terminal auto-pick when the requested object is not in
                  the current view (or is visible but out of reach from where the base is):

    v12.15 (default, rail.scan_mode = "sweep"): ONE smooth pass over the full travel at rail.sweep_speed_mm_s,
    detecting while moving (world positions from the interpolated rail telemetry). Only when a candidate is seen in
    several frames does the rail stop; the target is then confirmed from stationary frames (OBSERVE, unchanged):
    CHECK -> PLAN_SCAN -> SWEEP -> (candidate) SWEEP_STOP -> OBSERVE -> confirmed -> PLAN_PICK -> MOVE_BEST -> FOUND
                                                                        `- not confirmed -> SWEEP continues
    v12.14 ("stops"):
    CHECK -> PLAN_SCAN -> [MOVE -> SETTLE -> OBSERVE]* -> PLAN_PICK -> MOVE_BEST -> SETTLE_BEST -> FOUND
                                     |  candidate seen -> VERIFY (more fresh frames) -> confirmed -> PLAN_PICK
                                     +- whole travel scanned -> NOT_FOUND
    any rail error / timeout / stale camera -> FAILED (rail stopped);  STOP / arm moved -> CANCELLED
    several confirmed matches -> AMBIGUOUS;  no rail position gives a grasp plan -> UNREACHABLE

  The search never moves the ARM and never grasps. FOUND hands the target back to the existing auto-pick path,
  which re-confirms it from fresh frames at the new rail position and runs the unchanged PickTask.

RailAxisCheck     `rail verify`: moves the rail a little and compares where the ArUco markers re-appear with where
                  the rail model predicts them -> confirms (or refutes) the URDF rail direction and steps/mm.
"""
from __future__ import annotations

import collections
import time
from concurrent.futures import Future
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ..command_flow import confidence_ok
from ..kinematics.rail_planner import (RailChoice, RailPositionPlanner, camera_footprint_along_rail,
                                       scan_positions, scan_spacing_steps)

RUNNING, FOUND, NOT_FOUND, AMBIGUOUS, UNREACHABLE, FAILED, CANCELLED = (
    "RUNNING", "FOUND", "NOT_FOUND", "AMBIGUOUS", "UNREACHABLE", "FAILED", "CANCELLED")


def shoulder_overload(plan, kin, cfg) -> str:
    """v12.22: '' if a grasp plan is comfortable for the shoulder servo, else a short reason.

    The grasp planner accepts plans above the MG996R stall torque (pick.shoulder_max_ratio defaults to 'never
    refuse'); such picks sag and stop short ("move the object closer to the base"). With a rail, the conveyor can
    do exactly that, so a plan above rail.comfort_shoulder_ratio x stall is a reason to compare rail positions
    first. It is never a reason to refuse: if no rail position is lighter, the arm still picks from here.
    "auto" uses the pick task's own warning threshold (pick.shoulder_warn_ratio, default 1.4 x stall)."""
    if plan is None:
        return ""
    v = cfg.section("rail").get("comfort_shoulder_ratio", "auto")
    lim = (float(cfg.section("pick").get("shoulder_warn_ratio", 1.4)) if v in (None, "auto") else float(v))
    stall = max(float(getattr(kin, "stall_nm", 0.94)), 1e-6)
    peak = float(getattr(plan, "shoulder_peak_nm", 0.0) or 0.0)
    if lim <= 0.0 or peak <= lim * stall:
        return ""
    return f"grasp needs {peak:.2f} Nm at the shoulder = {peak / stall * 100:.0f}% of stall - too far out"


class RailSync:
    # rail moves to an absolute step count whose meaning does not depend on the URDF rail direction / scale
    GEOMETRY_INDEPENDENT_MOVES = ("axis check", "axis check return", "manual", "slider", "go", "move", "ophome",
                                  "home_complete", "placement_view")

    def __init__(self, rail, kin, vision, cfg):
        self.rail, self.kin, self.vision, self.cfg = rail, kin, vision, cfg
        self.motion_active = False
        self.motion_start_steps = 0
        self.t_motion_begin = 0.0
        self.last_stop_t = 0.0
        self._last_cur: Optional[int] = None
        self._last_homed: Optional[bool] = None
        self._last_enabled: Optional[bool] = None
        self.events: List[str] = []
        # v12.15: reported positions over time (sweep: where was the camera when a frame was taken?)
        self._hist = collections.deque(maxlen=600)          # (t_received, steps)
        # v12.15: automatic direction check with ArUco markers after every move
        self.direction_state = "unknown"                    # unknown | ok | INVERTED | mismatch
        self.direction_detail = ""
        self.geometry_verified = False
        self.last_optical_check = None
        self.optical_offset_base = np.zeros(2)  # measured minus nominal marker shift since verification
        self._pre_markers: Dict[int, np.ndarray] = {}
        self._dir_check: Optional[dict] = None

    @property
    def camera_primary(self) -> bool:
        """v12.22: the camera re-measures the target after every rail move, so rail geometry is only advisory."""
        return bool(self.cfg.section("rail").get("camera_feedback_primary", True))

    def geometry_issue(self):
        """A BLOCKING rail-geometry problem ('' = automatic rail use allowed).

        Camera-primary mode (default): only a confirmed inverted direction or a pending restart after 'rail flip'
        blocks - with those the rail would drive the wrong way. Scale/lateral residuals and a missing 'rail verify'
        are reported by geometry_warning(); the object is re-measured by the camera after every move anyway.
        """
        if self.direction_state in ("INVERTED", "RESTART"):
            return self.direction_detail or "rail direction must be fixed; run rail verify"
        if self.camera_primary:
            return ""
        if self.direction_state == "mismatch":
            return self.direction_detail or "rail geometry mismatch; run rail verify"
        if (getattr(self.rail, "requires_physical_verification", False)
                and self.cfg.section("rail").get("require_geometry_verify", True) and not self.geometry_verified):
            return "rail geometry not verified after homing; enter rail verify with fixed ArUco markers in view"
        return ""

    def geometry_warning(self) -> str:
        """Advisory rail-geometry note (never blocks in camera-primary mode)."""
        if self.geometry_issue():
            return ""
        if self.direction_state in ("mismatch", "suspect"):
            return self.direction_detail or "last rail optical check disagreed with the model"
        if getattr(self.rail, "requires_physical_verification", False) and not self.geometry_verified:
            return "rail not optically verified (optional: 'rail verify'); camera feedback corrects positions"
        return ""

    @property
    def settle_s(self) -> float:
        return float(self.cfg.section("rail").get("settle_s", 0.8))

    def _log(self, msg: str):
        self.events.append(msg)
        print(f"[RAIL] {msg}")

    def begin_motion(self, now: Optional[float] = None, start_steps: Optional[int] = None, sweep: bool = False):
        if not self.motion_active:
            self.motion_active = True
            self.motion_start_steps = int(self.rail.status.cur if start_steps is None else start_steps)
            self.t_motion_begin = time.time() if now is None else now
            self._remember_markers(self.t_motion_begin)
            if sweep:
                self.vision.rail_motion_started(sweep=True, pos_fn=self.position_m_at)
            else:
                self.vision.rail_motion_started()

    def command_move(self, steps: int, why: str = "", speed_sps: Optional[float] = None,
                     sweep: bool = False) -> Tuple[bool, str]:
        """Pause vision (or switch it to sweep mode), then send a validated absolute move. Nothing is assumed
        about the result."""
        # Manual calibration jogs/axis checks remain available for recovery. HOME and the post-pick return go to an
        # ABSOLUTE step count that does not depend on the modelled rail geometry, so a geometry fault must never
        # block the recovery move itself (v12.22 fix: HOME used to be refused after an optical-check fault).
        if why not in self.GEOMETRY_INDEPENDENT_MOVES and not str(why).startswith("manual"):
            issue = self.geometry_issue()
            if issue:
                return False, issue
        was_active = self.motion_active
        self.begin_motion(sweep=sweep)
        ok, msg = self.rail.move_to_steps(int(steps), why, speed_sps=speed_sps)
        if not ok and not was_active:
            self.motion_active = False                     # nothing moved: resume vision immediately
            self.vision.rail_motion_finished(np.zeros(3), time.time(), 0.0)
        return ok, msg

    def tick(self, now: Optional[float] = None) -> None:
        now = time.time() if now is None else now
        self.rail.tick(now)
        st = self.rail.status
        if st.t <= 0:
            return
        if self.rail.comm_fault or st.fault:
            self.geometry_verified = False
        homed, enabled = bool(st.homed), bool(st.enabled)
        units = self.rail.units
        if self._last_homed is not None and (homed != self._last_homed or enabled != self._last_enabled):
            # the step counter's meaning changed (homing confirmed, reset, motor released): no shift possible
            why = ("homing confirmed" if homed and not self._last_homed else
                   "axis not homed" if not homed else ("motor disabled" if not enabled else "motor enabled"))
            if why != "motor enabled":
                self.geometry_verified = False
                if self.direction_state != "RESTART":
                    self.direction_state, self.direction_detail = "unknown", ""
                self._hist.clear()
                self.optical_offset_base[:] = 0.0
                self.last_optical_check = None
                self._dir_check = None
                self.vision.reset_spatial_memory(f"rail {why}")
            if self.motion_active:
                self.motion_active = False
                self.vision.rail_motion_finished(np.zeros(3), now, self.settle_s)
            self._last_cur = int(st.cur)
        self._last_homed, self._last_enabled = homed, enabled
        if not self.motion_active and self._last_cur is not None and (st.running or int(st.cur) != self._last_cur) \
                and homed and enabled:
            self._log(f"unexpected rail motion seen ({self._last_cur} -> {st.cur} steps) - vision paused")
            self.begin_motion(now, self._last_cur)
        self.kin.set_rail_position(units.steps_to_m(st.cur), homed=self.rail.homed)
        self._last_cur = int(st.cur)
        if not self._hist or self._hist[-1][0] != st.t:
            self._hist.append((float(st.t), int(st.cur)))
        if self.motion_active and not self.rail.running and st.t >= self.t_motion_begin:
            delta_steps = int(st.cur) - int(self.motion_start_steps)
            delta = self.kin.rail_axis_base() * units.steps_to_m(delta_steps)
            self.motion_active = False
            self.last_stop_t = now
            self.vision.rail_motion_finished(delta, now, self.settle_s)
            self._arm_direction_check(delta_steps)
        self._run_direction_check(now)

    # ---------------------------------------------------------------- v12.15 position history (sweep)
    def position_m_at(self, t: float) -> float:
        """Reported carriage position [m] at wall time t (linear interpolation of the telemetry)."""
        h = self._hist
        units = self.rail.units
        if not h:
            return units.steps_to_m(self.rail.status.cur)
        if t <= h[0][0]:
            return units.steps_to_m(h[0][1])
        if t >= h[-1][0]:
            return units.steps_to_m(h[-1][1])
        for (t0, s0), (t1, s1) in zip(reversed(list(h)[:-1]), reversed(list(h)[1:])):
            if t0 <= t <= t1:
                a = (t - t0) / max(t1 - t0, 1e-9)
                return units.steps_to_m(s0 + a * (s1 - s0))
        return units.steps_to_m(h[-1][1])

    # ---------------------------------------------------------------- v12.15 automatic direction check
    def _marker_measurement(self, obs):
        # Do not use the registry's filtered/shifted position: it already contains the model prediction.
        q = self.kin.q_at_time(obs.timestamp - float(self.cfg.get("vision_lag_s", 0.18))) if hasattr(self.kin, "q_at_time") else self.kin.current_q
        tcp, _, R = self.kin.fk_at(q)
        return tcp + R @ obs.delta_from_gripper_cam

    def _remember_markers(self, now: float):
        self._pre_markers = {mid: self._marker_measurement(obs) for mid, obs in self.vision.visible_this_frame.items()
                             if obs.is_cleanly_visible and 0 <= now - obs.timestamp < 0.6}

    def _arm_direction_check(self, delta_steps: int):
        R = self.cfg.section("rail")
        d_m = self.rail.units.steps_to_m(delta_steps)
        self.last_optical_check = None if abs(d_m)*1000.0 < float(R.get("direction_check_min_mm", 20.0)) else False
        if not bool(R.get("direction_check", True)) or not self._pre_markers \
                or abs(d_m) * 1000.0 < float(R.get("direction_check_min_mm", 20.0)):
            self._dir_check = None
            return
        axis = self.kin.rail_axis_base()
        # model prediction: a world-fixed marker moves by -axis*d in the base frame
        pred = {mid: p - axis * d_m for mid, p in self._pre_markers.items()}
        self._dir_check = {"pred": pred, "d": d_m, "t_gate": self.vision.rail_gate_until,
                           "t_end": self.vision.rail_gate_until + 4.0, "samples": {}, "marker_ids": set()}

    def _run_direction_check(self, now: float):
        c = self._dir_check
        if c is None or self.motion_active:
            return
        if now < c["t_gate"]:
            return
        R = self.cfg.section("rail")
        # Collect distinct stationary camera frames, not repeated GUI ticks. A single
        # outlying marker must not latch a geometry fault.
        for mid, obs in self.vision.visible_this_frame.items():
            if mid not in c["pred"] or obs.timestamp < c["t_gate"] or not obs.is_cleanly_visible:
                continue
            key = round(float(obs.timestamp), 6)
            meas = self._marker_measurement(obs)
            err = meas[:2] - c["pred"][mid][:2]
            if np.all(np.isfinite(err)):
                c["samples"].setdefault(key, {})[mid] = err
                c["marker_ids"].add(mid)
        expired = now >= c["t_end"]
        if len(c["samples"]) < 3 and not expired:
            return
        if not c["samples"]:
            self._dir_check = None
            self._log("No common fresh marker after move; position is step-count estimate only")
            return
        recent = list(c["samples"].values())[-8:]
        frames = np.array([np.median(list(v.values()), axis=0) for v in recent])
        e = np.median(frames, axis=0)
        spread = float(np.max(np.linalg.norm(frames - e, axis=1)))
        agreement = sum(len(v) >= 2 and max(np.linalg.norm(x - e) for x in v.values()) <= 0.008 for v in recent)
        if spread > 0.008 and not expired:
            return
        self._dir_check = None
        axis = self.kin.rail_axis_base()[:2]
        axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
        d = c["d"]
        along = float(e @ axis)
        side = float(np.linalg.norm(e - along * axis))
        ratio = 1.0 - along / d
        total = self.optical_offset_base + e
        strict = abs(along) <= max(0.005, 0.10 * abs(d)) and side < 0.010
        # A bounded moderate discrepancy can be compensated in target transforms;
        # require prior calibration plus independent markers and repeatable frames.
        moderate = (self.geometry_verified and len(frames) >= 3 and agreement >= 3
                    and spread <= 0.005 and 0.75 <= ratio <= 1.25
                    and abs(along) <= 0.015 and side <= 0.006)
        if (strict or moderate) and spread <= 0.008 and np.linalg.norm(total) <= 0.025:
            self.optical_offset_base = total
            self.last_optical_check = True
            # Old, non-visible registry markers were shifted by the nominal displacement.
            # Apply the optical residual to those only; currently visible markers have fresh measurements.
            for mid, obs in getattr(self.vision, "registry", {}).items():
                if obs.timestamp < c["t_gate"]:
                    obs.base_xyz[:2] += e
                    if obs.raw_xyz is not None:
                        obs.raw_xyz[:2] += e
            if self.direction_state not in ("mismatch", "INVERTED", "RESTART"):
                self.direction_state, self.direction_detail = "ok", ""
            self._log(f"{'BOUNDED optical correction' if not strict else 'geometry check OK'}: "
                      f"{d*1000:+.0f} mm, residual {np.linalg.norm(e)*1000:.1f} mm, "
                      f"cumulative {np.linalg.norm(total)*1000:.1f} mm, {len(frames)} frame(s)")
            return
        if self.camera_primary:
            self._camera_primary_residual(c, e, total, along, side, ratio, spread, frames, d)
            return
        self.geometry_verified = False
        self.direction_state = "INVERTED" if ratio < -0.2 else "mismatch"
        self.direction_detail = (f"rail optical check failed after {d*1000:+.0f} mm: "
                                 f"along {along*1000:+.1f} mm, sideways {side*1000:.1f} mm, "
                                 f"ratio {ratio:.2f}, spread {spread*1000:.1f} mm; check calibration / 'rail verify'")
        self._log(self.direction_detail)

    def _camera_primary_residual(self, c, e, total, along, side, ratio, spread, frames, d):
        """v12.22: a residual outside the strict/moderate bounds is ADVISORY when the camera is the primary
        feedback. A repeatable residual measured on fixed markers is the camera's own measurement of how the
        world really shifted, so it is applied (bounded) to stale marker positions and to the optical offset used
        for target/finger transforms. Nothing is blocked: the object itself is re-measured before any grasp."""
        R = self.cfg.section("rail")
        reliable = spread <= 0.008 and len(frames) >= 2
        detail = (f"rail optical residual after {d*1000:+.0f} mm: along {along*1000:+.1f} mm, "
                  f"sideways {side*1000:.1f} mm, ratio {ratio:.2f}, spread {spread*1000:.1f} mm")
        if reliable and ratio < -0.2 and abs(d) >= 0.04:
            # repeatable markers moved the OTHER way: the modelled direction is wrong -> the rail would drive
            # away from every target. This (and only this) still blocks automatic rail use.
            self.geometry_verified = False
            self.direction_state = "INVERTED"
            self.direction_detail = detail + " - rail direction looks INVERTED; run 'rail verify' / 'rail flip'"
            self.last_optical_check = False
            self._log(self.direction_detail)
            return
        max_corr = max(0.0, float(R.get("max_camera_correction_mm", 80.0))) / 1000.0
        if reliable and float(np.linalg.norm(e)) <= max_corr and float(np.linalg.norm(total)) <= 2.0 * max_corr:
            self.optical_offset_base = np.asarray(total, dtype=float)
            self.last_optical_check = True
            for _mid, obs in getattr(self.vision, "registry", {}).items():
                if obs.timestamp < c["t_gate"]:
                    obs.base_xyz[:2] += e
                    if obs.raw_xyz is not None:
                        obs.raw_xyz[:2] += e
            if self.direction_state not in ("INVERTED", "RESTART"):
                self.direction_state = "suspect"
                self.direction_detail = detail + " (camera-corrected; check rail alignment / steps_per_mm)"
            self._log(f"CAMERA-CORRECTED {detail}; cumulative {np.linalg.norm(total)*1000:.1f} mm. "
                      f"Not blocking - the target is re-measured by the camera before grasping.")
            return
        self.last_optical_check = False
        if self.direction_state not in ("INVERTED", "RESTART"):
            self.direction_state = "suspect"
            self.direction_detail = detail + " (not applied: inconsistent or too large)"
        self._log(f"advisory: {detail} - not applied ({'inconsistent frames' if not reliable else 'too large'}); "
                  f"position is the step-count estimate, the camera re-measures the target before grasping")

    def optical_offset(self):
        return np.asarray(self.optical_offset_base, dtype=float).copy()

    def settled(self, now: Optional[float] = None) -> bool:
        now = time.time() if now is None else now
        return (not self.motion_active and not self.rail.running and not self.vision.rail_moving
                and now >= self.vision.rail_gate_until and self._dir_check is None)


class RailSearch:
    """See the module docstring. `host` provides arm_ok() -> (bool, reason) and log(str)."""

    def __init__(self, target: str, rail, sync: RailSync, kin, vision, planner, cfg, executor, host,
                 target_from_det: Callable, q_seed_fn: Callable[[], np.ndarray],
                 known_world_xyz: Optional[np.ndarray] = None, known_det=None, reposition_note: str = ""):
        self.target = str(target).strip()
        self.rail, self.sync, self.kin, self.vision, self.cfg = rail, sync, kin, vision, cfg
        self.executor, self.host = executor, host
        self.target_from_det, self.q_seed_fn = target_from_det, q_seed_fn
        self.rail_planner = RailPositionPlanner(kin, planner, cfg)
        self.state = "CHECK"
        self.result = RUNNING
        self.reason = ""
        self.t_start = time.time()
        self.t_state = self.t_start
        self.stops: List[int] = []
        self.stop_idx = -1
        self.visited: List[int] = []
        self.found_world: Optional[np.ndarray] = known_world_xyz
        self.found_det = known_det
        self.found_offset = sync.optical_offset() if hasattr(sync, "optical_offset") else np.zeros(2)
        self.mode = "reposition" if known_world_xyz is not None else "search"
        self.reposition_note = str(reposition_note or "")
        self.choice: Optional[RailChoice] = None
        self.best_steps: Optional[int] = None
        self._future: Optional[Future] = None
        self._cancel = False
        self._obs: List[Tuple[float, np.ndarray, object]] = []
        self._frames: set = set()
        self._last_seq = None
        self._t_obs0 = 0.0
        self._verify_extended = False
        self.spacing_note = ""
        self.trail: List[str] = []
        # v12.15 sweep
        self.legs: List[int] = []
        self.leg_idx = 0
        self.rejected: List[np.ndarray] = []
        self.sweep_cand: Optional[np.ndarray] = None
        self._center_attempted = False
        self.visited_range = [None, None]

    # ---------------------------------------------------------------- helpers
    @property
    def R(self) -> dict:
        return self.cfg.section("rail")

    def _log(self, msg: str):
        self.trail.append(msg)
        self.host.log(msg)

    def _goto(self, state: str):
        self.state, self.t_state = state, time.time()

    def _finish(self, result: str, reason: str = ""):
        self.result, self.reason = result, reason
        self._goto("END")
        if result not in (FOUND,) and self.rail.running:
            self.rail.stop()

    def cancel(self, why: str = "cancelled"):
        if self.result == RUNNING:
            self._cancel = True
            self._finish(CANCELLED, why)

    @property
    def done(self) -> bool:
        return self.result != RUNNING

    def _move(self, steps: int, why: str) -> bool:
        ok, msg = self.sync.command_move(int(steps), why)
        if not ok:
            self._finish(FAILED, f"rail move refused: {msg}")
            return False
        return True

    def _wait_move(self, now: float) -> Optional[bool]:
        """True = arrived and settled, False = failed (search finished), None = still waiting."""
        m = self.rail.move
        if m is not None and m.finished and not m.ok:
            self._finish(FAILED, f"rail move failed: {m.reason or m.state} (the commanded position is NOT assumed)")
            return False
        if m is not None and m.ok and self.sync.settled(now):
            return True
        return None

    # ---------------------------------------------------------------- per tick
    def tick(self, now: Optional[float] = None) -> str:
        if self.done:
            return self.result
        now = time.time() if now is None else now
        if now - self.t_start > float(self.R.get("search_timeout_s", 240.0)):
            self._finish(FAILED, "search timed out")
            return self.result
        ok, why = self.host.arm_ok()
        if not ok:
            self._finish(CANCELLED, f"arm state changed: {why}")
            return self.result
        if self.sync.geometry_issue():
            self._finish(FAILED, "rail geometry problem - " + self.sync.geometry_issue())
            return self.result
        cur = int(self.rail.status.cur)
        lo_v, hi_v = self.visited_range
        self.visited_range = [cur if lo_v is None else min(lo_v, cur), cur if hi_v is None else max(hi_v, cur)]
        fn = getattr(self, "_st_" + self.state.lower(), None)
        if fn is None:
            self._finish(FAILED, f"internal: unknown state {self.state}")
        else:
            fn(now)
        return self.result

    def _st_check(self, now):
        ok, why = self.rail.ready_for_motion()
        if not ok:
            self._finish(FAILED, why)
            return
        self.sync.vision.sweep_obs = []
        if self.mode == "reposition":
            self._log(self.reposition_note or f"'{self.target}' is visible but outside the arm's reach from here - "
                                              f"finding a better rail position")
            self._start_plan_pick()
            return
        self._goto("PLAN_SCAN")

    def _st_plan_scan(self, now):
        if str(self.R.get("scan_mode", "sweep")).lower() == "sweep":
            self._plan_sweep()
            return
        units = self.rail.units
        P = self.cfg.section("pick")
        h_fn = getattr(self.host, "object_height", None)
        h = float(h_fn()) if callable(h_fn) else float(P.get("object_height_default_m", 0.03))
        q = np.asarray(self.kin.current_q, dtype=np.float64)
        foot, info = camera_footprint_along_rail(self.kin, self.vision.K, self.vision.D, q, self.vision.table_z, h,
                                                 (self.vision.width, self.vision.height),
                                                 float(self.cfg.section("approach").get("image_margin_px", 60)))
        spacing, note = scan_spacing_steps(self.cfg, units, foot)
        self.spacing_note = note
        margin = units.mm_to_steps(float(self.R.get("boundary_margin_mm", 10.0)))
        lo, hi = units.min_steps + margin, units.max_steps - margin
        cur = int(self.rail.status.cur)
        self.stops = scan_positions(lo, hi, spacing, cur)
        foot_txt = f"{foot*1000:.0f} mm" if foot is not None else "unknown"
        self._log(f"rail search over {units.steps_to_mm(lo):.0f}..{units.steps_to_mm(hi):.0f} mm: "
                  f"{len(self.stops)} scan positions, spacing {units.steps_to_mm(spacing):.0f} mm "
                  f"(camera footprint along the rail {foot_txt}; {note})")
        print(f"[SEARCH] footprint detail {info}; stops {self.stops}")
        self._next_stop()

    # ---------------------------------------------------------------- v12.15 continuous sweep
    def _sweep_sps(self) -> float:
        return max(1.0, float(self.R.get("sweep_speed_mm_s", 40.0)) * self.rail.units.steps_per_mm)

    def _plan_sweep(self):
        units = self.rail.units
        # where the scan view is centred (base frame) - used to centre a candidate before confirming it
        P = self.cfg.section("pick")
        h_fn = getattr(self.host, "object_height", None)
        h = float(h_fn()) if callable(h_fn) else float(P.get("object_height_default_m", 0.03))
        _foot, info = camera_footprint_along_rail(self.kin, self.vision.K, self.vision.D,
                                                  np.asarray(self.kin.current_q, dtype=np.float64),
                                                  self.vision.table_z, h, (self.vision.width, self.vision.height),
                                                  float(self.cfg.section("approach").get("image_margin_px", 60)))
        self.view_centre_base = np.asarray(info["view_centre_base"], dtype=np.float64) \
            if "view_centre_base" in info else None
        margin = units.mm_to_steps(float(self.R.get("sweep_margin_mm", 0.0)))
        lo, hi = units.min_steps + margin, units.max_steps - margin
        cur = int(self.rail.status.cur)
        near, far = (lo, hi) if (cur - lo) <= (hi - cur) else (hi, lo)
        self.legs = ([near] if abs(cur - near) > units.mm_to_steps(5.0) else []) + [far]
        self.leg_idx = 0
        path = " -> ".join(f"{units.steps_to_mm(x):.0f}" for x in [cur] + self.legs)
        self._log(f"sweeping the full rail in one smooth pass: {path} mm at "
                  f"{float(self.R.get('sweep_speed_mm_s', 40.0)):.0f} mm/s, looking for '{self.target}' while moving")
        self._start_leg()

    def _start_leg(self):
        if self.leg_idx >= len(self.legs):
            u = self.rail.units
            lo, hi = self.visited_range
            self._finish(NOT_FOUND, f"'{self.target}' was not found anywhere along the rail (swept "
                                    f"{u.steps_to_mm(lo or 0):.0f}..{u.steps_to_mm(hi or 0):.0f} mm)")
            return
        if self._move_sweep(self.legs[self.leg_idx]):
            self._goto("SWEEP")
            self._leg_t0 = time.time()
            self._last_fresh = self._leg_t0
            self._leg_frames = 0

    def _move_sweep(self, steps: int) -> bool:
        ok, msg = self.sync.command_move(int(steps), "sweep", speed_sps=self._sweep_sps(), sweep=True)
        if not ok:
            self._finish(FAILED, f"rail move refused: {msg}")
        return ok

    def _sweep_candidate(self) -> Optional[np.ndarray]:
        r = float(self.R.get("sweep_cluster_radius_m", 0.05))
        need = max(1, int(self.R.get("sweep_detect_frames", 2)))
        C = self.cfg.section("command")
        min_conf = float(C.get("min_confidence", self.cfg.section("yolo").get("conf", 0.15)))
        pts = [(tf, w) for tf, w, d in self.vision.sweep_obs
               if confidence_ok(d, min_conf, float(self.cfg.section("yolo").get("conf_keep", 0.09)))
               and all(float(np.linalg.norm(w[:2] - rj[:2])) > 2.0 * r for rj in self.rejected)]
        best = None
        for tf, w in pts:
            near = [(t2, w2) for t2, w2 in pts if float(np.linalg.norm(w2[:2] - w[:2])) <= r]
            frames = {round(t2, 6) for t2, _ in near}
            if len(frames) >= need and (best is None or len(frames) > best[0]):
                best = (len(frames), np.median(np.array([w2 for _, w2 in near]), axis=0))
        return None if best is None else best[1]

    def _st_sweep(self, now):
        m = self.rail.move
        if m is not None and m.finished and not m.ok and m.state != "cancelled":
            self._finish(FAILED, f"rail move failed: {m.reason or m.state} (the commanded position is NOT assumed)")
            return
        # Wait for the final stationary geometry check before starting another leg.
        if m is not None and m.ok and not self.sync.motion_active and not self.sync.settled(now):
            return
        # the camera + detector must keep delivering fresh frames while sweeping, otherwise nothing is searched
        batch = self.vision.detector.latest()
        t_b = float(getattr(batch, "t_frame", 0.0) or 0.0)
        if str(getattr(batch, "prompt", "")).strip().lower() == self.target.lower() and t_b > self._last_fresh:
            self._last_fresh = t_b
            self._leg_frames += 1
        if now - self._last_fresh > float(self.R.get("observe_timeout_s", 4.0)):
            self._finish(FAILED, "no fresh camera/detector frames while sweeping (camera stalled or detector not "
                                 "running) - search stopped, rail stopped")
            return
        cand = self._sweep_candidate()
        if cand is not None and self.rail.running:
            self.sweep_cand = cand
            self._center_attempted = False
            self._log(f"'{self.target}' seen while sweeping near world ({cand[0]*100:.1f}, {cand[1]*100:.1f}) cm "
                      f"- stopping to verify it")
            self.rail.stop()
            self._goto("SWEEP_STOP")
            return
        if m is not None and m.ok and not self.sync.motion_active:
            if cand is not None:                       # seen at the very end of the leg
                self.sweep_cand = cand
                self._center_attempted = False
                self._goto("SWEEP_STOP")
                return
            if self._leg_frames < 3:                   # a leg without fresh frames searched nothing
                self._finish(FAILED, f"only {self._leg_frames} fresh camera/detector frames during the sweep "
                                     f"(camera stalled or detector too slow) - search stopped")
                return
            self.leg_idx += 1
            self._start_leg()

    def _st_sweep_stop(self, now):
        if self.rail.running or self.sync.motion_active or not self.sync.settled(now):
            return
        self._log(f"rail stopped at {self.rail.position_mm:.0f} mm - verifying with stationary frames")
        self._begin_observe(now)

    def _st_center(self, now):
        r = self._wait_move(now)
        if r:
            self._log(f"rail at {self.rail.position_mm:.0f} mm - verifying with stationary frames")
            self._begin_observe(now)

    def _after_observe_miss(self):
        if str(self.R.get("scan_mode", "sweep")).lower() != "sweep":
            self._next_stop()
            return
        # Only centre after stationary confirmation failed; a moving-frame estimate is less trustworthy.
        c = self.sweep_cand
        vc = getattr(self, "view_centre_base", None)
        if c is not None and vc is not None and not self._center_attempted:
            self._center_attempted = True
            u = self.rail.units
            axis = self.kin.rail_axis_base()
            d_c = float((np.asarray(c) - vc) @ axis)          # base = world - axis*d  ->  d = (world - centre).axis
            lo, hi = u.min_m, u.max_m
            d_c = float(np.clip(d_c, lo, hi))
            if abs(d_c - self.kin.rail_d) * 1000.0 > 20.0:
                self._log(f"centring the candidate in the camera view: rail -> {d_c * 1000:.0f} mm")
                if self._move(u.m_to_steps(d_c), "centre candidate"):
                    self._goto("CENTER")
                return
        if self.sweep_cand is not None:
            self.rejected.append(self.sweep_cand)
            self.sweep_cand = None
            self._center_attempted = False
        self._log("not confirmed - continuing the sweep")
        self._start_leg()                               # resume toward the end of the current leg

    def _next_stop(self):
        self.stop_idx += 1
        if self.stop_idx >= len(self.stops):
            self._finish(NOT_FOUND, f"'{self.target}' was not found anywhere along the "
                                    f"{self.rail.units.max_mm - self.rail.units.min_mm:.0f} mm rail")
            return
        s = self.stops[self.stop_idx]
        self._log(f"moving to scan position {self.stop_idx + 1}/{len(self.stops)} "
                  f"({self.rail.units.steps_to_mm(s):.0f} mm)")
        if self._move(s, "scan"):
            self._goto("MOVE")

    def _st_move(self, now):
        r = self._wait_move(now)
        if r:
            self.visited.append(int(self.rail.status.cur))
            self._begin_observe(now)

    def _begin_observe(self, now):
        self._obs, self._frames, self._last_seq = [], set(), None
        self._t_obs0 = max(now, self.vision.rail_gate_until)
        self._verify_extended = False
        self._goto("OBSERVE")

    def _collect(self):
        batch = self.vision.detector.latest()
        if str(getattr(batch, "prompt", "")).strip().lower() != self.target.lower():
            return
        t_b = float(getattr(batch, "t_frame", 0.0) or 0.0)
        if t_b >= self._t_obs0 and t_b not in self._frames:
            self._frames.add(t_b)
        C = self.cfg.section("command")
        min_conf = float(C.get("min_confidence", self.cfg.section("yolo").get("conf", 0.15)))
        for d in self.vision.detections:
            if bool(getattr(d, "coasting", True)) or getattr(d, "base_xyz", None) is None:
                continue
            tf = float(getattr(d, "t_frame", 0.0) or 0.0)
            if tf < self._t_obs0 or not confidence_ok(d, min_conf, float(self.cfg.section("yolo").get("conf_keep", 0.09))):
                continue
            key = (round(tf, 6), int(getattr(d, "track_id", -1)))
            if any(round(o[0], 6) == key[0] and getattr(o[2], "track_id", -2) == key[1] for o in self._obs):
                continue                                   # the same frame re-read by a faster GUI loop
            world = self.vision.detection_world_xyz(d, self.kin)
            if world is not None and np.all(np.isfinite(world)):
                self._obs.append((tf, world, d))

    def _clusters(self) -> List[Dict]:
        r = float(self.R.get("confirm_radius_m", 0.025))
        clusters: List[Dict] = []
        for tf, w, d in self._obs:
            for c in clusters:
                if float(np.linalg.norm(c["med"][:2] - w[:2])) <= 2.0 * r:
                    c["pts"].append(w)
                    c["frames"].add(tf)
                    c["dets"].append(d)
                    c["med"] = np.median(np.array(c["pts"]), axis=0)
                    break
            else:
                clusters.append({"pts": [w], "frames": {tf}, "dets": [d], "med": w.copy()})
        need = max(1, int(self.R.get("detection_frames", 3)))
        for c in clusters:
            P = np.array(c["pts"])
            c["spread"] = float(np.sqrt(np.mean(np.sum((P[:, :2] - c["med"][:2]) ** 2, axis=1))))
            c["confirmed"] = len(c["frames"]) >= need and c["spread"] <= r
        return clusters

    def _st_observe(self, now):
        self._collect()
        clusters = self._clusters()
        confirmed = [c for c in clusters if c["confirmed"]]
        n_frames = len(self._frames)
        window = float(self.R.get("observe_timeout_s", 4.0)) + (float(self.R.get("verify_extra_s", 3.0))
                                                                  if self._verify_extended else 0.0)
        enough = n_frames >= int(self.R.get("observe_frames", 6))
        timed_out = now - self._t_obs0 > window
        if confirmed and (enough or timed_out):
            if len(confirmed) > 1 and bool(self.cfg.section("command").get("require_single_candidate", True)):
                where = ", ".join(f"({c['med'][0]*100:.0f},{c['med'][1]*100:.0f})cm" for c in confirmed)
                self._finish(AMBIGUOUS, f"found {len(confirmed)} matching '{self.target}' objects at world {where} "
                                        f"- click the one you want (or remove the others) and try again")
                return
            c = min(confirmed, key=lambda c: c["spread"])
            self.found_world = c["med"].copy()
            self.found_offset = self.sync.optical_offset()
            self.found_det = max(c["dets"], key=lambda d: float(getattr(d, "conf", 0.0)))
            self._log(f"target confirmed in {len(c['frames'])} fresh frames at world "
                      f"({self.found_world[0]*100:.1f}, {self.found_world[1]*100:.1f}) cm "
                      f"(spread {c['spread']*1000:.0f} mm, rail at {self.rail.position_mm:.0f} mm)")
            self._start_plan_pick()
            return
        if clusters and not confirmed and not self._verify_extended and (enough or timed_out):
            self._verify_extended = True
            self._log("target detected - verifying detection with more fresh frames ...")
            return
        if not (enough or timed_out):
            return
        if n_frames == 0:
            self._finish(FAILED, "no fresh camera/detector frames arrived after the rail stopped "
                                 "(camera stalled or detector not running) - search stopped")
            return
        if clusters:
            self._log("an unconfirmed detection was ignored (not stable over enough fresh frames)")
        self._after_observe_miss()

    # ---------------------------------------------------------------- choose the rail position for the pick
    def _start_plan_pick(self):
        det = self.found_det
        tmpl = self.target_from_det(det)
        q_seed = np.asarray(self.q_seed_fn(), dtype=np.float64)
        d_now = float(self.kin.rail_d)
        world = np.asarray(self.found_world, dtype=np.float64)
        reach = getattr(self.vision, "reach_profile", None)
        self._log("evaluating rail positions for a comfortable, reachable grasp ...")

        # v12.15: pick from where the rail stands if possible. Not in "reposition" mode: there the vision already
        # said it cannot be picked from here.
        prefer_here = bool(self.R.get("prefer_current_position", True)) and self.mode != "reposition"

        def work():
            if prefer_here:
                # v12.15: can the arm pick it from WHERE IT IS? (the unchanged grasp planner decides)
                import copy as _copy
                here = _copy.copy(tmpl)
                here.xy = np.asarray(self.kin.world_to_base(world, d_now)[:2], dtype=np.float64)
                plan, why = self.rail_planner.planner.plan(here, q_seed, mode="pick", z_trim=float(getattr(self.host, "z_trim", lambda: 0.0)()))
                heavy = shoulder_overload(plan, self.kin, self.cfg)
                if heavy:
                    # v12.22: reachable, but only at the edge of the servo's strength (the arm sags and the grasp
                    # misses). Let the rail planner compare every position - the current one included - so the
                    # conveyor brings the object closer whenever that gives a lighter grasp.
                    plan, why = None, heavy
                    self._heavy_here = True
                if plan is not None:
                    ch = RailChoice(True, d_now, self.kin.rail_units.m_to_steps(d_now), plan, 0.0, here.xy.copy(),
                                    1, 1, "reachable from the current rail position")
                    ch.here = True
                    return ch
                self._why_not_here = why
            return self.rail_planner.choose(world, tmpl, d_now, q_seed, reach, lambda: self._cancel,
                                            z_trim=float(getattr(self.host, "z_trim", lambda: 0.0)()),
                                            excluded_steps=getattr(self.host, "excluded_steps", ()))
        self._future = self.executor.submit(work)
        self._goto("PLAN_PICK")

    def _st_plan_pick(self, now):
        f = self._future
        if f is None or not f.done():
            return
        try:
            ch: RailChoice = f.result()
        except Exception as e:
            self._finish(FAILED, f"rail position planning failed: {e}")
            return
        self.choice = ch
        for d, cost, note in sorted(ch.table, key=lambda t: t[1])[:6]:
            print(f"[KINEMATICS] rail {d*1000:6.1f} mm -> cost {cost:.3f} ({note})")
        ch.compared = bool(getattr(self, "_heavy_here", False))   # every rail position was weighed (v12.22)
        if not ch.ok and getattr(self, "_heavy_here", False):
            # a heavy-but-feasible grasp from here is still better than refusing (never a refusal reason)
            self._log(f"no other rail position was usable ({ch.reason}) - picking from {self.rail.position_mm:.0f} mm")
            ch.here = True
            self._finish(FOUND, "ok")
            return
        if not ch.ok:
            self._finish(UNREACHABLE, f"'{self.target}' at world ({self.found_world[0]*100:.1f}, "
                                      f"{self.found_world[1]*100:.1f}) cm cannot be grasped: {ch.reason}")
            return
        self.best_steps = int(ch.steps)
        cur = int(self.rail.status.cur)
        if getattr(ch, "here", False):
            self._log(f"'{self.target}' is reachable from here ({self.rail.position_mm:.0f} mm, grasp "
                      f"{ch.plan.elev_deg:.0f} deg below horizontal) - picking without moving the rail")
            self._finish(FOUND, "ok")
            return
        why_not = getattr(self, "_why_not_here", "")
        if why_not and abs(self.best_steps - cur) <= 1:
            self._log(f"{self.rail.position_mm:.0f} mm is still the best rail position ({why_not}; no rail position "
                      f"gives a lighter grasp) - picking from here")
            ch.here = True                                   # picked from where the rail stands, no extra move
            self._finish(FOUND, "ok")
            return
        if why_not:
            self._log(f"not picking from {self.rail.position_mm:.0f} mm ({why_not})")
        self._log(f"reachable rail position found: {self.rail.units.steps_to_mm(ch.steps):.0f} mm "
                  f"(grasp {ch.plan.elev_deg:.0f} deg below horizontal; {ch.n_feasible}/{ch.n_eval} candidates "
                  f"feasible)")
        if abs(self.best_steps - cur) <= 1:
            self._log("the arm is already at the best rail position")
            self._finish(FOUND, "ok")
            return
        delta = self.best_steps - cur
        self._log(f"moving the rail {delta:+d} steps ({self.rail.units.steps_to_mm(delta):+.1f} mm) to "
                  f"{self.rail.units.steps_to_mm(self.best_steps):.0f} mm, then picking ...")
        if self._move(self.best_steps, "pick position"):
            self._goto("MOVE_BEST")

    def _st_move_best(self, now):
        r = self._wait_move(now)
        if r:
            self._log(f"pick position reached ({self.rail.position_mm:.0f} mm) - reconfirming the target")
            self._finish(FOUND, "ok")

    def expected_base_xy(self) -> Optional[np.ndarray]:
        """Where the found object should appear NOW (base frame at the current, reported rail position)."""
        if self.found_world is None:
            return None
        return self.kin.world_to_base(self.found_world)[:2] + self.sync.optical_offset() - self.found_offset


class RailAxisCheck:
    """`rail verify`: move by `delta_mm`, compare marker re-observations with the model's prediction, move back."""

    def __init__(self, rail, sync: RailSync, kin, vision, cfg, host, delta_mm: float = 40.0):
        self.rail, self.sync, self.kin, self.vision, self.cfg, self.host = rail, sync, kin, vision, cfg, host
        self.state = "START"
        self.result = RUNNING
        self.reason = ""
        self.t_state = time.time()
        u = rail.units
        cur = int(rail.status.cur)
        d_steps = u.mm_to_steps(delta_mm)
        if cur + d_steps > u.max_steps - u.mm_to_steps(5.0):
            d_steps = -d_steps
        self.start_steps, self.goal_steps = cur, cur + d_steps
        self.before: Dict[int, np.ndarray] = {}
        self.ratio: Optional[float] = None
        self.lateral_mm: Optional[float] = None
        self.return_gate = None

    @property
    def done(self) -> bool:
        return self.result != RUNNING

    def _finish(self, res: str, why: str):
        self.result, self.reason = res, why
        self.state = "END"

    def _fresh_markers(self, since: float) -> Dict[int, np.ndarray]:
        return {mid: self.sync._marker_measurement(obs) for mid, obs in self.vision.visible_this_frame.items()
                if obs.timestamp >= since and obs.is_cleanly_visible}

    def tick(self, now: Optional[float] = None) -> str:
        if self.done:
            return self.result
        now = time.time() if now is None else now
        ok, why = self.host.arm_ok()
        if not ok:
            self._finish(CANCELLED, why)
            return self.result
        if now - self.t_state > 20.0:
            if self.rail.running:
                self.rail.stop()
            self._finish(FAILED, f"timed out in {self.state}")
            return self.result
        if self.state == "START":
            ok, why = self.rail.ready_for_motion()
            if not ok:
                self._finish(FAILED, why)
                return self.result
            if not self.sync.settled(now):
                return self.result
            self.before = self._fresh_markers(now - 0.6)
            if not self.before:
                self._finish(FAILED, "no ArUco marker is cleanly visible right now - go to the scan pose with "
                                     "markers in view and try again")
                return self.result
            ok, msg = self.sync.command_move(self.goal_steps, "axis check")
            if not ok:
                self._finish(FAILED, msg)
                return self.result
            self.state, self.t_state = "MOVE", now
        elif self.state == "MOVE":
            m = self.rail.move
            if m is not None and m.finished and not m.ok:
                self._finish(FAILED, m.reason or m.state)
            elif m is not None and m.ok and self.sync.settled(now):
                self.t_obs0 = self.vision.rail_gate_until
                self.state, self.t_state = "MEASURE", now
        elif self.state == "MEASURE":
            after = self._fresh_markers(self.t_obs0)
            common = [mid for mid in self.before if mid in after]
            if not common and now - self.t_state < 4.0:
                return self.result
            if not common:
                ok, msg = self.sync.command_move(self.start_steps, "axis check return")
                if not ok:
                    self._finish(FAILED, "no matching markers and return refused: " + msg)
                    return self.result
                self.state, self.t_state = "RETURN", now
                return self.result
            moved_steps = int(self.rail.status.cur) - int(self.start_steps)
            d_m = self.rail.units.steps_to_m(moved_steps)
            axis = self.kin.rail_axis_base()
            # the base moved by +axis*d_m  ->  a world-fixed marker moves by -axis*d_m in the base frame
            disp = np.median([self.before[mid] - after[mid] for mid in common], axis=0)
            self.ratio = float(disp @ axis) / d_m if abs(d_m) > 1e-6 else None
            self.lateral_mm = float(np.linalg.norm(disp - (disp @ axis) * axis)) * 1000.0
            ok, msg = self.sync.command_move(self.start_steps, "axis check return")
            if not ok:
                self._finish(FAILED, "axis check return refused: " + msg)
                return self.result
            self.state, self.t_state = "RETURN", now
        elif self.state == "RETURN":
            m = self.rail.move
            if m is not None and m.finished:
                r = self.ratio
                if not m.ok or int(self.rail.status.cur) != int(self.start_steps):
                    self._finish(FAILED, "rail verification return failed; re-home")
                elif r is None:
                    self._finish(FAILED, "no common marker measured during the outward move")
                elif 0.90 <= r <= 1.10 and (self.lateral_mm or 0.0) < 10.0:
                    if not self.sync.settled(now):
                        return self.result
                    if self.return_gate is None:
                        self.return_gate = now
                    after = self._fresh_markers(self.vision.rail_gate_until)
                    common = [mid for mid in self.before if mid in after]
                    if not common and now - self.return_gate < 4.0:
                        return self.result
                    drift = float(np.linalg.norm(np.median([self.before[mid] - after[mid] for mid in common], axis=0))) if common else float("inf")
                    if drift > 0.010:
                        self.sync.geometry_verified = False
                        self.sync.direction_state = "mismatch"
                        self.sync.direction_detail = "rail return position not optically confirmed; re-home and check for lost steps"
                        self._finish(FAILED, self.sync.direction_detail)
                        return self.result
                    self.sync.geometry_verified = True
                    self.sync.optical_offset_base[:] = 0.0
                    self.sync.last_optical_check = True
                    self.sync.direction_state, self.sync.direction_detail = "ok", ""
                    self._finish(FOUND, f"rail direction and scale CONFIRMED (measured/model = {r:.2f}, "
                                        f"sideways error {self.lateral_mm:.0f} mm)")
                elif r < -0.5:
                    self.sync.geometry_verified = False
                    self.sync.direction_state = "INVERTED"
                    self.sync.direction_detail = "rail direction inverted; rail flip then restart"
                    self._finish(FAILED, f"rail direction is INVERTED (measured/model = {r:.2f}). Run "
                                         f"'python tools/configure_rail_urdf.py --direction "
                                         f"{'-x' if self.kin.rail_axis_base()[0] > 0 else '+x'}' and restart")
                else:
                    self.sync.geometry_verified = False
                    self.sync.direction_state = "mismatch"
                    self.sync.direction_detail = f"rail scale mismatch: measured/model {r:.2f}; recalibrate and run rail verify"
                    self._finish(FAILED, f"rail motion does not match the model (measured/model = {r:.2f}, "
                                         f"sideways {self.lateral_mm:.0f} mm): check rail.steps_per_mm, the rail "
                                         f"alignment with the base X axis and the marker calibration")
        return self.result
