"""
Basic tasks:
  * JointMoveTask   - Home / Scan / Neutral / Patrol moves (v9 JOINT_MOVE, now min-jerk + shoulder-aware)
  * MarkerTouchTask - v9 ALIGN_AND_DESCEND -> HOLD_ON_MARKER -> RETRACT_ALONG_GAZE, ported 1:1 into FSM states
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np

from .fsm import FAILED, SUCCEEDED, State, Task
from .motion import JointMoveState, RobotContext, _max_step_rad


def _smoothstep(x: float) -> float:
    x = min(max(float(x), 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def _continuous(ctx, q_cmd: np.ndarray, dt: float):
    """v12: never command a joint faster than its speed limit allows (no first-tick snap). Returns (q, lagging)."""
    cur = ctx.kin.current_q
    lim = _max_step_rad(ctx, dt)
    q = cur + np.clip(np.asarray(q_cmd, dtype=np.float64) - cur, -lim, lim)
    return q, bool(np.any(np.abs(q - q_cmd) > 1e-4))


class JointMoveTask(Task):
    label = "JOINT_MOVE"

    def __init__(self, ctx: RobotContext, target_q: np.ndarray, duration_s: float, label: str = "MOVING",
                 gripper_us: Optional[int] = None):
        super().__init__(ctx, "JOINT_MOVE")
        speed = max(0.1, float(ctx.params.speed))
        min_dur = max(0.35, float(duration_s) / speed)   # v9 duration acts as a lower bound
        tq = np.asarray(target_q, dtype=np.float64).copy()
        self.add(JointMoveState("JOINT_MOVE", lambda t: tq, SUCCEEDED, min_duration=min_dur,
                                gripper_fn=(lambda t: gripper_us) if gripper_us is not None else None, label=label))
        self.status_message = label

    def update(self):
        out = super().update()
        if out == SUCCEEDED:
            self.status_message = "READY"
        return out


class _SoftStart(State):
    """
    One gentle firmware-interpolated move (T > 100 ms -> the ESP32 runs its own S-curve from wherever the
    servos really are) instead of streaming 40 ms slices from an assumed pose. Nothing else is streamed
    while it runs, so the S-curve is never cut short.
    """
    name = "SOFT_START"

    def __init__(self, target_q: np.ndarray, ramp_s: float):
        super().__init__()
        self.target_q = np.asarray(target_q, dtype=np.float64).copy()
        self.ramp_s = max(0.3, float(ramp_s))

    def enter(self, task):
        ctx = task.ctx
        kin = ctx.kin
        kin.current_q = kin.limits.clip(self.target_q)
        kin.sync_pybullet(kin.current_q)
        kin.last_sent_us = kin.urdf_rad_to_us(kin.current_q)
        ctx.bridge.send_us(kin.last_sent_us, move_time_ms=int(self.ramp_s * 1000), force=True)
        ctx.motion._t_last_apply = time.time()
        task.say(f"STARTUP: EASING TO HOME ({self.ramp_s:.1f}s)")

    def update(self, task, dt):
        el = self.elapsed()
        task.progress = min(1.0, el / (self.ramp_s + 0.25))
        if el >= self.ramp_s + 0.25:
            task.say("AT HOME - press SCAN (V) when you want the scan pose")
            return SUCCEEDED
        return None


class SoftStartTask(Task):
    label = "SOFT_START"

    def __init__(self, ctx: RobotContext, target_q: np.ndarray, ramp_s: float = 2.0):
        super().__init__(ctx, "SOFT_START")
        self.add(_SoftStart(target_q, ramp_s), initial=True)


# ------------------------------------------------------------------------------- marker touch (v9)
class _AlignAndDescend(State):
    name = "ALIGN_AND_DESCEND"

    def enter(self, task):
        ctx = task.ctx
        P = ctx.params
        kin = ctx.kin
        bb = task.bb
        bb["start_tcp"], cam_pos, _ = kin.fk_at(kin.current_q)
        locked = bb["locked_marker_xyz"]
        z_touch = max(P.z_floor, float(locked[2])) + P.z_offset
        hover_h = float(ctx.cfg.get("hover_height_m", 0.065))
        ray = locked - cam_pos
        ray_unit = ray / max(float(np.linalg.norm(ray)), 1e-4)
        bb["touch_tcp"] = np.array([locked[0], locked[1], z_touch], dtype=np.float64)
        bb["hover_tcp"] = bb["touch_tcp"] - 0.50 * hover_h * ray_unit + np.array([0.0, 0.0, 0.65 * hover_h])
        bb["retreat_tcp"] = bb["start_tcp"].copy()
        self.duration = max(0.9, 2.2 / max(0.1, float(P.speed)))
        mid = task.bb["marker_id"]
        task.say(f"DESCENDING TO MARKER ID:{mid} (KEEPING '+' CENTERED)")
        tt = bb["touch_tcp"]
        print(f"[ACTION] Started smooth sight-line approach to Marker ID:{mid} at "
              f"({tt[0]*100:.1f}, {tt[1]*100:.1f}, Z={tt[2]*100:.1f}) cm")
        ctx.kin.draw_debug_target([bb["start_tcp"], bb["hover_tcp"], bb["touch_tcp"]], (1, 0.8, 0))

    def update(self, task, dt):
        ctx = task.ctx
        P = ctx.params
        bb = task.bb
        obs = ctx.vision.visible_this_frame.get(bb["marker_id"])
        if obs is not None and obs.is_cleanly_visible:
            bb["locked_marker_xyz"] = 0.85 * bb["locked_marker_xyz"] + 0.15 * obs.base_xyz
            z_touch = max(P.z_floor, float(bb["locked_marker_xyz"][2])) + P.z_offset
            bb["touch_tcp"][0] = bb["locked_marker_xyz"][0]
            bb["touch_tcp"][1] = bb["locked_marker_xyz"][1]
            bb["touch_tcp"][2] = z_touch
        alpha = min(1.0, self.motion_elapsed() / self.duration)
        s = 0.5 * (1.0 - np.cos(np.pi * alpha))
        # v12: the gaze task FADES IN. At alpha = 0 the arm already satisfies the position target, so a full gaze
        # weight made the null-space IK re-orient the wrist in the very first tick (the click "twitch").
        ramp = _smoothstep(alpha / max(float(ctx.cfg.section("motion").get("gaze_ramp", 0.35)), 1e-3))
        if s < 0.65:
            u = s / 0.65
            tcp_des = (1.0 - u) * bb["start_tcp"] + u * bb["hover_tcp"]
            w_gaze = 0.50 * ramp
        else:
            u = (s - 0.65) / 0.35
            tcp_des = (1.0 - u) * bb["hover_tcp"] + u * bb["touch_tcp"]
            w_gaze = 0.30 * (1.0 - u) * ramp
        q_cmd, pos_err = ctx.kin.solve_ik(tcp_target=tcp_des, gaze_target=bb["locked_marker_xyz"],
                                          K=ctx.vision.K, q_seed=ctx.kin.current_q, w_gaze=w_gaze, iters=18,
                                          track=True)
        q_cmd, lagging = _continuous(ctx, q_cmd, dt)
        done = alpha >= 1.0 and not lagging
        ctx.motion.apply_q(q_cmd, force=done)
        task.progress = alpha
        if done:
            hold = float(ctx.cfg.get("hold_duration_s", 2.5))
            print(f"[HOLD] Pressing Marker ID:{bb['marker_id']} - holding for {hold:.1f}s "
                  f"(IK pos residual={pos_err*1000:.1f}mm)")
            return "HOLD_ON_MARKER"
        return None


class _HoldOnMarker(State):
    name = "HOLD_ON_MARKER"

    def enter(self, task):
        self.duration = float(task.ctx.cfg.get("hold_duration_s", 2.5))

    def update(self, task, dt):
        el = self.elapsed()
        rem = max(0.0, self.duration - el)
        task.say(f"HOLDING ON MARKER ID:{task.bb['marker_id']} ({rem:.1f}s remaining)")
        task.progress = min(1.0, el / max(self.duration, 1e-6))
        if el >= self.duration:
            task.ctx.visited_ids.add(task.bb["marker_id"])
            print(f"[RETRACT] Smoothly retracting along sight-line from Marker ID:{task.bb['marker_id']}...")
            return "RETRACT_ALONG_GAZE"
        return None


class _RetractAlongGaze(State):
    name = "RETRACT_ALONG_GAZE"

    def enter(self, task):
        self.duration = max(0.85, 1.9 / max(0.1, float(task.ctx.params.speed)))
        task.say(f"RETRACTING FROM ID:{task.bb['marker_id']} (KEEPING ARUCO IN FRAME)")

    def update(self, task, dt):
        ctx = task.ctx
        bb = task.bb
        alpha = min(1.0, self.motion_elapsed() / self.duration)
        s = 0.5 * (1.0 - np.cos(np.pi * alpha))
        if s < 0.35:
            u = s / 0.35
            tcp_des = (1.0 - u) * bb["touch_tcp"] + u * bb["hover_tcp"]
        else:
            u = (s - 0.35) / 0.65
            tcp_des = (1.0 - u) * bb["hover_tcp"] + u * bb["retreat_tcp"]
        # v12: the touch ends with the gaze weight at 0 - fade it back in instead of snapping to 0.45
        ramp = _smoothstep(alpha / max(float(ctx.cfg.section("motion").get("gaze_ramp", 0.35)), 1e-3))
        q_cmd, _ = ctx.kin.solve_ik(tcp_target=tcp_des, gaze_target=bb["locked_marker_xyz"], K=ctx.vision.K,
                                    q_seed=ctx.kin.current_q, w_gaze=0.45 * ramp, iters=18, track=True)
        q_cmd, lagging = _continuous(ctx, q_cmd, dt)
        done = alpha >= 1.0 and not lagging
        ctx.motion.apply_q(q_cmd, force=done)
        task.progress = alpha
        if done:
            print(f"[COMPLETE] Returned smoothly to Scan Pose with Marker ID:{bb['marker_id']} in frame.")
            task.say(f"FINISHED ID:{bb['marker_id']}! Press [0-3] or Click Marker / [A]=Auto")
            return SUCCEEDED
        return None


class MarkerTouchTask(Task):
    label = "MARKER_TOUCH"

    def __init__(self, ctx: RobotContext, marker_id: int):
        super().__init__(ctx, "MARKER_TOUCH")
        self.bb["marker_id"] = int(marker_id)
        self.add(_AlignAndDescend(), initial=True)
        self.add(_HoldOnMarker())
        self.add(_RetractAlongGaze())

    @staticmethod
    def create(ctx: RobotContext, marker_id: int) -> Optional["MarkerTouchTask"]:
        obs = ctx.vision.registry.get(marker_id)
        if obs is None:
            msg = f"MARKER ID:{marker_id} NOT IN REGISTRY YET! Move to Scan Pose first."
            print(f"[CONTROLLER] {msg}")
            return None
        t = MarkerTouchTask(ctx, marker_id)
        t.bb["locked_marker_xyz"] = obs.base_xyz.copy()
        return t

    @property
    def active_marker_id(self) -> int:
        return int(self.bb["marker_id"])


# ------------------------------------------------------------------------------- v10.4 hand-eye calibration
class HandEyeCalibTask(Task):
    """
    Automatic hand-eye calibration ([9]): start with ALL markers in view and the arm still (e.g. the scan pose).
    The arm visits small yaw / pitch variations around that pose, collects solvePnP observations of the static
    markers at each one, solves for the camera's real mount (kinematics/hand_eye.py), and applies it only if it
    is clearly better than the current camera model. STOP (B) aborts at any time; nothing is changed then.
    """
    label = "HAND_EYE"
    # deltas (deg) on base, shoulder, elbow, wrist-pitch - small enough to keep the markers in view
    # (shoulder/elbow variations change the gravity torque, which makes the droop observable)
    DELTAS = [(0, 0, 0, 0), (12, 0, 0, 0), (-12, 0, 0, 0), (0, 0, -6, 6), (0, 0, 6, -6),
              (8, 0, 0, 8), (-8, 0, 0, -8), (0, 6, -8, 4), (0, -5, 6, -3), (6, -3, 3, 4), (0, 0, 0, 0)]

    def __init__(self, ctx: RobotContext, center_q: np.ndarray):
        super().__init__(ctx, "HAND_EYE")
        self.log_transitions = True
        lim = ctx.kin.limits
        self.bb["poses"] = [lim.clip(np.asarray(center_q, float) + np.radians(list(d) + [0.0]))
                            for d in self.DELTAS]
        self.bb["center"] = np.asarray(center_q, float).copy()
        self.bb["k"] = 0
        self.bb["obs"] = []
        self.bb["views"] = 0
        self.add(JointMoveState("CAL_MOVE", lambda t: t.bb["poses"][t.bb["k"]], "CAL_SETTLE", min_duration=0.8,
                                label="HAND-EYE: MOVING TO VIEW"), initial=True)
        self.add(_CalSettle())
        self.add(_CalCollect())
        self.add(_CalSolve())
        self.add(JointMoveState("CAL_RETURN", lambda t: t.bb["center"], SUCCEEDED, label="HAND-EYE: RETURNING"))


class _CalSettle(State):
    name = "CAL_SETTLE"

    def update(self, task, dt):
        if task.ctx.kin.is_settled() or self.elapsed() > 3.0:
            return "CAL_COLLECT"
        return None


class _CalCollect(State):
    name = "CAL_COLLECT"

    def enter(self, task):
        self.t0 = time.time() + float(task.ctx.cfg.get("vision_lag_s", 0.18))
        self.seen_ts = set()
        self.frames = 0
        k = task.bb["k"]
        task.say(f"HAND-EYE: VIEW {k + 1}/{len(task.bb['poses'])} - collecting marker observations")

    def update(self, task, dt):
        from ..kinematics.hand_eye import Observation
        ctx = task.ctx
        vis = ctx.vision
        vis_now = dict(vis.visible_this_frame)
        ts = next((o.timestamp for o in vis_now.values()), None)
        if ts is not None and ts >= self.t0 and ts not in self.seen_ts:
            self.seen_ts.add(ts)
            q = ctx.kin.q_at_time(ts - float(ctx.cfg.get("vision_lag_s", 0.18)))
            W = ctx.kin.wrist_frame(q)
            tau = ctx.kin.gravity_torques(q, 0.0)
            fid = len(task.bb.setdefault("frames", []))
            task.bb["frames"].append(ts)
            n = 0
            for o in vis_now.values():
                if o.tvec_cam[2] > 0.08:
                    task.bb["obs"].append(Observation(W, o.marker_id, o.tvec_cam.copy(), o.normal_cam.copy(),
                                                      q.copy(), tau.copy(), fid))
                    n += 1
            if n:
                self.frames += 1
        task.progress = (task.bb["k"] + min(1.0, self.frames / 5.0)) / len(task.bb["poses"])
        if self.frames >= 5 or self.elapsed() > 4.0:
            task.bb["views"] += 1 if self.frames else 0
            print(f"[HAND_EYE] view {task.bb['k'] + 1}: {self.frames} frames, markers "
                  f"{sorted(vis_now)} ({len(task.bb['obs'])} observations so far)")
            task.bb["k"] += 1
            return "CAL_MOVE" if task.bb["k"] < len(task.bb["poses"]) else "CAL_SOLVE"
        return None


class _CalSolve(State):
    name = "CAL_SOLVE"
    timeout_s = 60.0

    def enter(self, task):
        from ..kinematics.hand_eye import solve_hand_eye
        ctx = task.ctx
        kin = ctx.kin
        X0 = np.linalg.inv(kin.wrist_frame(kin.current_q))
        cam, R = kin.effective_camera_pose(kin.current_q, ctx.vision.K)
        Tc = np.eye(4)
        Tc[:3, :3], Tc[:3, 3] = R, cam
        X0 = X0 @ Tc                                       # current camera model expressed in the wrist frame
        task.say("HAND-EYE: SOLVING (camera mount + arm droop) ...")
        he_cfg = ctx.cfg.section("hand_eye_calib")
        table_z = float(ctx.params.z_floor) if he_cfg.get("fix_table_z", True) else None
        self.future = ctx.executor.submit(solve_hand_eye, list(task.bb["obs"]), X0, 0.02, kin.wrist_frame, table_z,
                                          bool(he_cfg.get("fit_sag", True)))

    def update(self, task, dt):
        if not self.future.done():
            return None
        ctx = task.ctx
        try:
            res = self.future.result()
        except Exception as e:
            task.say(f"HAND-EYE FAILED: {e}", log=True)
            task.note(str(e))
            return "CAL_RETURN"
        print(f"[HAND_EYE] residual droop: shoulder {res.sag_deg_per_nm[0]:+.2f}, elbow {res.sag_deg_per_nm[1]:+.2f} "
              f"deg/Nm (on top of sag_comp_deg_per_nm {ctx.cfg.get('sag_comp_deg_per_nm')})")
        print(f"[HAND_EYE] {res.n_obs} observations from {task.bb['views']} views: marker position RMS "
              f"{res.rms_before_mm:.1f} mm with the current camera model -> {res.rms_after_mm:.1f} mm calibrated; "
              f"table z {res.table_z*100:.1f} cm; per marker {', '.join(f'{k}:{v:.1f}mm' for k, v in res.per_marker_spread_mm.items())}")
        ok = res.rms_after_mm < min(0.7 * res.rms_before_mm, 12.0) and task.bb["views"] >= 6
        if not ok:
            task.say(f"HAND-EYE NOT APPLIED (RMS {res.rms_before_mm:.1f} -> {res.rms_after_mm:.1f} mm, "
                     f"{task.bb['views']} views) - check that all markers stay in view", log=True)
            task.note("calibration rejected")
            return "CAL_RETURN"
        old = list(ctx.cfg.get("gripper_crosshair_px", [727, 360]))
        sc = [float(v) for v in ctx.cfg.get("sag_comp_deg_per_nm", [0.0] * 5)]
        old_sc = list(sc)
        if bool(ctx.cfg.section("hand_eye_calib").get("apply_sag", True)):
            sc[1] = float(np.clip(sc[1] + res.sag_deg_per_nm[0], 0.0, 15.0))
            sc[2] = float(np.clip(sc[2] + res.sag_deg_per_nm[1], 0.0, 15.0))
            ctx.cfg["sag_comp_deg_per_nm"] = [round(v, 3) for v in sc]
        ctx.cfg["hand_eye"] = {"enabled": True, "X": [[round(float(v), 6) for v in row] for row in res.X],
                               "rms_mm": round(res.rms_after_mm, 2), "rms_before_mm": round(res.rms_before_mm, 2),
                               "table_z_m": round(res.table_z, 4), "n_obs": res.n_obs,
                               "date": time.strftime("%Y-%m-%d %H:%M")}
        # the '+' becomes where the calibrated model sees the gripper tip
        pg = ctx.kin.hand_eye_gripper_cam()
        import cv2
        px, _ = cv2.projectPoints(pg.reshape(1, 3), np.zeros(3), np.zeros(3), ctx.vision.K, ctx.vision.D)
        new = [int(round(px[0, 0, 0])), int(round(px[0, 0, 1]))]
        ctx.cfg["gripper_crosshair_px"] = new
        ctx.cfg["auto_detect_gripper_x"] = False
        ctx.cfg.save()
        # everything registered with the old camera model is stale
        ctx.vision.registry.clear()
        if hasattr(ctx.vision, "targets"):
            ctx.vision.targets.clear()
        ctx.vision.calib.update({"z_resid_cm": None, "reproj_px": None, "warned": False})
        dz = (res.table_z - float(ctx.params.z_floor)) * 100
        task.say(f"HAND-EYE APPLIED: {res.rms_before_mm:.1f} -> {res.rms_after_mm:.1f} mm. '+' {old} -> {new}. "
                 f"sag_comp {old_sc[1]:.1f}/{old_sc[2]:.1f} -> {sc[1]:.1f}/{sc[2]:.1f} deg/Nm", log=True)
        if abs(np.hypot(new[0] - old[0], new[1] - old[1])) > 25:
            print(f"[HAND_EYE] note: the '+' moved {np.hypot(new[0]-old[0], new[1]-old[1]):.0f}px. If the closed "
                  f"fingertips are not on the new '+', the URDF TCP is off - Ctrl+click to override.")
        task.note("calibration applied")
        return "CAL_RETURN"


# ------------------------------------------------------------------------------- v12 scan-pose calibration Shift+J
class ScanCalibTask(Task):
    """
    [J]: make the scan pose put the gripper TIP `scan.tip_height_m` above the REAL table.

      SCAN_CALIB_MOVE     joint move to the computed scan pose (gripper closed)
      SCAN_CALIB_MEASURE  arm settled -> the camera measures the tip height above the marker plane
                          (VisionSystem.tip_height: solvePnP table plane vs. the tip's camera-frame position - no
                          arm kinematics, so shoulder sag and z_floor errors are measured, not assumed)
      -> within scan.tolerance_m: save the pose + correction, SUCCEEDED
      -> else z_correction += (wanted - measured), recompute the pose with the arm's kinematics, move again
         (at most scan.max_iters times), then save the best result and report the residual honestly.
    Needs >= 2 markers in view at the scan pose.
    """
    label = "SCAN_CALIB"

    def __init__(self, ctx: RobotContext, look_xy: np.ndarray, table_z: float):
        super().__init__(ctx, "SCAN_CALIB")
        self.log_transitions = True
        self.bb.update(look_xy=np.asarray(look_xy, float), table_z=float(table_z), iters=0, best=None)
        self.add(JointMoveState("SCAN_CALIB_MOVE", lambda t: t.ctx.kin.scan_q.copy(), "SCAN_CALIB_MEASURE",
                                gripper_fn=lambda t: t.ctx.kin.limits.home_gripper_us(),
                                label="SCAN CALIBRATION: MOVING TO SCAN POSE"), initial=True)
        self.add(_ScanMeasure())


class _ScanMeasure(State):
    name = "SCAN_CALIB_MEASURE"

    def enter(self, task):
        self.t_settled = None
        self.timeout_s = 8.0
        task.say("SCAN CALIBRATION: measuring the tip height with the camera ...")

    def update(self, task, dt):
        from ..kinematics.scan_pose import compute_scan_pose
        ctx = task.ctx
        vis, kin, cfg = ctx.vision, ctx.kin, ctx.cfg
        S = cfg.section("scan")
        ctx.motion.hold()
        if self.t_settled is None:
            if kin.is_settled() or self.elapsed() > 2.0:
                self.t_settled = time.time()
                vis.reset_tip_height()
            return None
        th = vis.tip_height
        if len(th["samples"]) < 8:
            if time.time() - self.t_settled > 5.0:
                return task.fail("scan calibration: fewer than 2 markers in view at the scan pose - put markers "
                                 "on the table in front of the arm (the camera measures the table from them)")
            return None
        h_meas = float(th["m"])
        want = float(S.get("tip_height_m", 0.12))
        err = want - h_meas
        z_corr = float(S.get("z_correction_m", 0.0))
        it = int(task.bb["iters"]) + 1
        task.bb["iters"] = it
        best = task.bb["best"]
        if best is None or abs(err) < abs(best[0]):
            task.bb["best"] = (err, kin.scan_q.copy(), z_corr, h_meas)
        print(f"[SCAN CALIB] iteration {it}: tip measured {h_meas*100:.1f} cm above the table (wanted "
              f"{want*100:.1f} cm, model said {(kin.get_tcp_pose(kin.scan_q)[2]-task.bb['table_z'])*100:.1f} cm), "
              f"z_correction {z_corr*100:+.1f} cm")
        tol = float(S.get("tolerance_m", 0.006))
        if abs(err) <= tol or it >= int(S.get("max_iters", 3)):
            err_b, q_b, zc_b, h_b = task.bb["best"]
            kin.scan_q = q_b.copy()
            cfg["scan_urdf_deg"] = [round(float(x), 2) for x in np.degrees(q_b)]
            S["z_correction_m"] = round(float(zc_b), 4)
            S["measured_tip_height_m"] = round(float(h_b), 4)
            S["calibrated"] = abs(err_b) <= tol
            cfg.save()
            if abs(err_b) <= tol:
                task.say(f"SCAN POSE CALIBRATED: tip {h_b*100:.1f} cm above the table (target {want*100:.0f} cm, "
                         f"correction {zc_b*100:+.1f} cm) - saved", log=True)
                return SUCCEEDED
            return task.fail(f"scan calibration: best tip height {h_b*100:.1f} cm after {it} tries (target "
                             f"{want*100:.0f} cm) - saved the best pose; check the markers / camera mount ([9])")
        S["z_correction_m"] = z_corr + err
        q, info = compute_scan_pose(kin, cfg, vis.K, task.bb["table_z"], q_prev=kin.scan_q,
                                    look_xy=task.bb["look_xy"])
        if q is None:
            S["z_correction_m"] = z_corr
            return task.fail(f"scan calibration: {info.get('reason', 'no pose')} (correction would be "
                             f"{(z_corr + err)*100:+.1f} cm)")
        kin.scan_q = q
        return "SCAN_CALIB_MOVE"
