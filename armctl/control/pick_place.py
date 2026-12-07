"""
Pick & place tasks (finite state machines) - v12 = v10.4 FSM + v11 compiled motion + camera-aware approach.

Every state has an entry action, a completion condition, a timeout (motion states: 2x planned duration + 3 s)
and an explicit failure path. Only the active state may command the arm; vision never moves it.

MOTION (v11, kept): every Cartesian move is compiled ONCE in the worker thread into a smooth joint spline
(paths.py + trajectory.compile_cartesian_path): reach, wrist clearance, IK-branch continuity and joint speed
limits are checked BEFORE the arm moves, then the spline is streamed with the lag-robust motion clock. A move that
cannot be compiled falls back to a planner-verified joint move, or to the v10 per-tick state (`*_TICK`), which
v12 made continuity-safe (pure DLS tracking, step limit). movement_style "angled"/"straight" use the v10 per-tick
states directly.

CAMERA-AWARE APPROACH (v12): the pre-grasp lies on the camera's line of sight through the grasp point; the arm
arrives there along that line, aligns from there, descends along it with the wrist roll held at `plan.roll_vis`
(gripper servo / cable out of the image) while closed-loop corrections come from the camera, and turns to the
grasp roll only in FINAL_APPROACH, just above the object, where the fingers hide it anyway.

PICK
  VERIFY_TARGET        selected object seen >= min_obs times with spread <= stable_std_m (arm settled) [no motion]
                       (v12: the grasp is planned speculatively meanwhile; reused if the target did not move)
  CHECK_REACHABILITY   grasp planner: approach / sight line / visibility / IK / clearance / width [no motion]
  MOVE_TO_PRE_GRASP    one compiled 3-D curve arriving along the sight line, gripper pre-opens
                       (v10 route RETREAT_UP -> VIA -> MOVE_TO_PRE_GRASP_JOINT for the per-tick styles)
  ALIGN_WITH_OBJECT    re-detect from the pre-grasp; correct by (seen - predicted) from the same pose;
                       corrected > align_tol -> REPLAN -> RE_AIM -> ALIGN (max_align_iters)
                       not seen -> TARGET_LOST -> REACQUIRE (back off along the sight line) -> ALIGN (max_reacquire)
  MOVE_TO_GRASP_SERVO  closed-loop descent along the sight line to the align point (roll_vis); occlusion aware
  (MOVE_TO_GRASP_PATH  compiled straight descent when the detector is off / servo disabled)
  FINAL_APPROACH       short compiled line align point -> grasp, wrist turns roll_vis -> grasp roll
  SETTLE_AT_GRASP -> GRASP_OBJECT -> LIFT_OBJECT -> VERIFY_VIEW (roll_vis again) -> VERIFY_GRASP
                       missed -> RELEASE_MISSED -> GRASP_MISSED -> RETRY_BACK_OFF -> ALIGN (max_grasp_retries)
  v12.15 (pick.verify_before_lift, default on): CHECK FIRST, THEN GO UP
    GRASP_OBJECT -> LIFT_CHECK (short straight lift, pick.check_lift_m) -> VERIFY_VIEW -> VERIFY_GRASP
       held                  -> LIFT_OBJECT (the full lift) -> GRASP_OK ...
       missed                -> RELEASE_MISSED -> retry once (pick.max_grasp_retries) -> ... -> VERIFY_GRASP again
       unverified (ambiguous) -> LOOK_AGAIN (higher view) -> VERIFY_GRASP_AGAIN -> held / missed as above
  then HOLD -> LOWER_TO_DROP -> DROP_RELEASE -> RETRACT_AFTER_DROP -> VERIFY_RELEASE        (auto-drop, default)
    or SET_PLACE_TARGET -> PLAN_PLACE -> MOVE_TO_PLACE -> PLACE_OBJECT -> PLACE_RELEASE -> PLACE_RETREAT
       -> VERIFY_RELEASE_PLACE                                                              (pick.place_xy_m)
    or TO_NEUTRAL -> FINISH_HOLD (holding; click the table to PLACE)                         (hold-to-place)
  RETURN_HOME -> COMPLETE (summary with the evidence that was actually available)
  RECOVERY             RECOVER_LIFT -> RECOVER_HOME -> FAILED       (first failure after the arm moved)
  SAFE_STOP            no further motion (failure during recovery, ESP32 not acknowledging)
"""
from __future__ import annotations

import time
from collections import deque
from typing import List, Optional

import numpy as np

from ..kinematics.paths import ArcPath, BezierPath, LinePath
from ..kinematics.trajectory import min_jerk, plan_joint_spline
from ..types import Detection, GraspPlan, ObjectTarget
from .fsm import FAILED, SUCCEEDED, FnState, State, Task
from .motion import (
    CartesianMoveState,
    CurvedCartesianMoveState,
    GripperState,
    HeldObject,
    JointMoveState,
    RobotContext,
    SettleState,
    TrajectoryState,
    WaitState,
)

COMPILED_STYLES = ("curved", "arc")


# ------------------------------------------------------------------------------------------------ helpers
def _TP(task) -> dict:
    return task.ctx.cfg.section("tracking")


def _P(task) -> dict:
    return task.ctx.cfg.section("pick")


def _visual(task) -> bool:
    return bool(task.bb.get("visual", False))


def _lag(task) -> float:
    return float(task.ctx.cfg.get("vision_lag_s", 0.18))


def _camera_stale(task) -> Optional[float]:
    vis = task.ctx.vision
    if vis is None or not hasattr(vis, "frame_age"):
        return None
    age = vis.frame_age()
    return age if age > float(_TP(task).get("camera_stale_s", 1.0)) else None


def _fail_now(task, why: str) -> str:
    """Failure BEFORE the arm moved: no recovery motion needed."""
    task.fail(why)
    return FAILED


# v12.6: failures that look like "out of reach" to the operator. When the planned grasp needs more shoulder torque
# than the servo can hold, the arm droops and these are the messages it produces - so say so.
_LOAD_SUSPECT = ("IK tracking error", "out of reach", "grasp missed", "target lost", "not seen", "kept moving",
                 "unreachable")


def _with_load_hint(task, why: str) -> str:
    plan = task.bb.get("plan") if hasattr(task, "bb") else None
    peak = float(getattr(plan, "shoulder_peak_nm", 0.0) or 0.0)
    if plan is None or peak <= 0.0 or not any(s in why for s in _LOAD_SUSPECT):
        return why
    stall = float(task.ctx.kin.stall_nm)
    ratio = peak / max(stall, 1e-6)
    if ratio < 1.0:
        return why
    r_cm = float(np.hypot(plan.tcp_grasp[0], plan.tcp_grasp[1])) * 100
    return (f"{why}  [planned grasp needs {peak:.2f} Nm at the shoulder = {ratio*100:.0f}% of the {stall:.2f} Nm "
            f"MG996R stall at r~{r_cm:.0f} cm: the arm sags and can stop short - move the object closer to the base]")


def _sightline(task, q: np.ndarray, h_above: float, t_frame: Optional[float]):
    """
    The '+' crosshair is clicked on the REAL image where the gripper tip appears, so the line from the camera
    through that pixel really passes through the TCP. Returns
      loc_c   - where the localizer (with whatever camera-model error it has) puts the crosshair pixel, and
      c_true  - where that line, anchored at the TCP (kinematics are accurate), meets the plane h_above over the table.
    Any constant camera-model bias affects loc_c exactly like it affects an object seen next to the crosshair, so
    (object - loc_c) is a bias-free displacement from c_true. This is the object version of keeping a marker
    on the '+' crosshair, which is why marker touching works even with an imperfect camera model.
    """
    ctx = task.ctx
    vis, kin = ctx.vision, ctx.kin
    u, v = ctx.cfg.get("gripper_crosshair_px", [727, 360])
    tz = float(vis.table_z)
    loc_c, _ = vis.localizer.pixel_to_table(float(u), float(v), q, h_above, tz,
                                            t_frame if t_frame is not None else vis.last_frame_wall)
    if loc_c is None:
        return None
    tcp, _, R = kin.fk_at(q)
    nx, ny = vis.localizer.normalized(float(u), float(v))
    d = R @ np.array([nx, ny, 1.0])
    if d[2] > -1e-4:
        return None
    t = (tz + h_above - tcp[2]) / d[2]
    if t <= 0:
        return None
    return loc_c[:2], (tcp + t * d)[:2]


def _expected_abs(task, xy: np.ndarray, h_above: float, q: Optional[np.ndarray] = None,
                  t_frame: Optional[float] = None) -> Optional[np.ndarray]:
    """
    Where the localizer WILL report a point that truly sits at `xy` when seen from pose q, i.e. true position +
    the camera-model bias measured at the crosshair. Comparing measurements with this (not with xy) cancels the
    bias. Falls back to a pure model projection when the crosshair line does not hit the plane.
    """
    ctx = task.ctx
    vis = ctx.vision
    kin = ctx.kin
    q = kin.current_q if q is None else q
    sl = _sightline(task, q, h_above, t_frame)
    if sl is not None:
        loc_c, c_true = sl
        return loc_c + (np.asarray(xy, float)[:2] - c_true)
    z = float(vis.table_z) + h_above
    px = kin.project_base_points([np.array([xy[0], xy[1], z])], vis.K, vis.D, q=q, allow_partial=True)
    if px is None or np.isnan(px).any():
        return None
    p, _ = vis.localizer.pixel_to_table(float(px[0][0]), float(px[0][1]), q, h_above, float(vis.table_z),
                                        t_frame if t_frame is not None else vis.last_frame_wall)
    return None if p is None else p[:2]


def _latest_selected_det(task) -> Optional[Detection]:
    sel = task.ctx.vision.targets.selected
    if sel is None:
        return None
    for d in task.ctx.vision.detections:
        if d.track_id == sel.track_id and not d.coasting:
            return d
    return None


def _ensure_selected(task) -> bool:
    """Make sure vision.targets follows this task's target (programmatic picks / tests)."""
    vis = task.ctx.vision
    tgt: ObjectTarget = task.bb["target"]
    sel = vis.targets.selected
    if sel is not None and (tgt.track_id < 0 or sel.track_id == tgt.track_id or sel.label == tgt.label):
        return True
    best, best_d = None, float(_TP(task).get("reacquire_radius_m", 0.03))
    for d in vis.detections:
        if d.base_xyz is None or d.label != tgt.label:
            continue
        if tgt.track_id >= 0 and d.track_id == tgt.track_id:
            best = d
            break
        dist = float(np.linalg.norm(d.base_xyz[:2] - tgt.xy))
        if dist < best_d:
            best, best_d = d, dist
    if best is None:
        return False
    vis.targets.select(best)
    return True


def _lock_pick_target(task, xy: Optional[np.ndarray] = None, reason: str = "aligned") -> None:
    """Latch the best trusted base-frame target so a detector reconnect cannot redefine it abruptly."""
    tgt: ObjectTarget = task.bb["target"]
    if xy is not None:
        tgt.xy = np.asarray(xy, dtype=float).copy()
    pos = np.asarray(tgt.xy, dtype=float).copy()
    task.bb["target_locked_xy"] = pos.copy()
    task.bb["target_locked_at"] = time.time()
    task.bb["target_lock_reason"] = str(reason)
    task.bb["last_trusted_target_xy"] = pos.copy()


def _correction_consensus(vectors, max_spread_m: float) -> Optional[np.ndarray]:
    """Return a 2-D median correction only when at least three fresh samples agree spatially."""
    if len(vectors) < 3:
        return None
    arr = np.asarray(vectors, dtype=float).reshape(-1, 2)
    med = np.median(arr, axis=0)
    spread = float(np.sqrt(np.mean(np.sum((arr - med) ** 2, axis=1))))
    return med if spread <= float(max_spread_m) else None


# ------------------------------------------------------------------------------------------------ v11 path builders
def _style(ctx) -> str:
    return str(ctx.cfg.section("pick").get("movement_style", "curved")).lower()


def _compiled(task) -> bool:
    return _style(task.ctx) in COMPILED_STYLES


def _plan_elev(plan: GraspPlan, which: str) -> Optional[float]:
    if plan.mode != "approach":
        return None
    return {"pre": plan.elev_pre, "grasp": plan.elev_rad, "lift": plan.elev_lift}[which]


def _descent_dir(plan: GraspPlan) -> np.ndarray:
    """Direction the gripper travels on the final approach (sight line in v12, finger axis before)."""
    d = plan.sight if (plan.approach_kind == "sightline" and plan.sight is not None) else plan.approach
    d = np.asarray(d, dtype=np.float64)
    return d / max(float(np.linalg.norm(d)), 1e-9)


def _orient_blend(e0: float, e1: Optional[float], r0: float, r1: Optional[float]):
    r1 = r0 if r1 is None else float(r1)

    def f(u: float):
        # linear in path length (u already follows a smooth, jerk-limited time profile); this is also exactly
        # what the grasp planner verified for the approach line
        s_ = min(max(float(u), 0.0), 1.0)
        return (None if e1 is None else e0 + s_ * (float(e1) - e0)), r0 + s_ * (r1 - r0)
    return f


def _joint_fallback(ctx, q0: np.ndarray, q_goal: np.ndarray, tcp_goal: np.ndarray, table_z: float):
    """v10 transit: torque-sequenced joint move, through a via point above the goal if it would dip low."""
    kin = ctx.kin
    traj = ctx.motion.plan_joint(q_goal, ctx.params.speed, q_start=q0)
    lowest = min(kin.get_tcp_pose(traj.sample(traj.duration * k / 19))[2] for k in range(20))
    if lowest < table_z + float(ctx.cfg.section("pick")["safe_transit_z_m"]) * 0.5:
        q_via, err = kin.solve_ik(np.asarray(tcp_goal) + np.array([0, 0, 0.06]), q_seed=q_goal, w_gaze=0.0, iters=40)
        if err < 0.01:
            traj = plan_joint_spline([q0, q_via, q_goal], ctx.motion.vmax(), ctx.motion.amax(), ctx.params.speed,
                                     label="joint+via")
    return traj


def build_transit(task, plan_key: str = "plan", target_key: str = "target"):
    """
    Current pose -> pre-grasp / pre-place as ONE smooth 3-D curve (v11). v12: it arrives along the descent
    direction (the camera sight line for sight-line plans) with the camera-safe roll, so the object is already on
    the crosshair when the arm gets there.
    """
    ctx = task.ctx
    kin = ctx.kin
    plan: GraspPlan = task.bb[plan_key]
    tgt: ObjectTarget = task.bb[target_key]
    if not _compiled(task):
        return None, f"movement_style '{_style(ctx)}' -> v10 per-tick route"
    P, M = ctx.cfg.section("pick"), ctx.cfg.section("motion")
    q0 = kin.current_q.copy()
    p0 = kin.get_tcp_pose(q0)
    p1 = np.asarray(plan.tcp_pre, dtype=np.float64)
    table = float(tgt.table_z)
    z_safe = table + float(P["safe_transit_z_m"])
    clear = float(M.get("transit_clearance_m", 0.05))
    style = _style(ctx)
    if style == "arc":
        mid = 0.5 * (p0 + p1)
        mid[2] = max(p0[2], p1[2], z_safe) + 0.5 * clear
        path = ArcPath(p0, mid, p1)
    else:
        a = _descent_dir(plan)
        dist = float(np.linalg.norm(p1 - p0))
        horiz = (p1 - p0) * np.array([1.0, 1.0, 0.0])
        h0 = max(0.5 * clear, z_safe - p0[2], 0.0)
        c1 = p0 + np.array([0.0, 0.0, h0]) + 0.2 * horiz              # rise and lean toward the goal
        c2 = p1 - a * max(clear, 0.35 * dist)                         # come in along the descent direction
        c2[2] = max(c2[2], p1[2], z_safe if p1[2] < z_safe else p1[2])
        path = BezierPath([p0, c1, c2, p1])
    e0, r0 = kin.approach_elevation(q0), float(q0[4])
    # never faster than the equivalent joint move: big re-orientations over short distances stay gentle
    t_joint = ctx.motion.plan_joint(plan.q_pre, ctx.params.speed, q_start=q0, sequencing=False).duration
    traj, msg = ctx.motion.compile_path(
        path, _orient_blend(e0, _plan_elev(plan, "pre"), r0, plan.roll_vis), q0,
        float(M.get("cart_speed_mps", 0.11)), ctx.params.speed,
        clearance_fn=lambda q: ctx.planner.clearance_ok(q, table), label=style, min_duration=max(0.8, 1.15 * t_joint),
        q_goal=plan.q_pre, max_err=float(M.get("transit_max_err_m", 0.015)))
    if traj is not None:
        task.bb["transit_msg"] = msg
        return traj, msg
    return _joint_fallback(ctx, q0, plan.q_pre, plan.tcp_pre, table), f"{msg} -> joint-space fallback"


def build_line(task, p_goal, e_goal: Optional[float], r_goal: Optional[float], speed: float, label: str,
               check_clearance: bool = False, q_goal: Optional[np.ndarray] = None, target_key: str = "target"):
    """Straight TCP line (MoveL) from the current pose with blended approach elevation and roll (v11)."""
    ctx = task.ctx
    kin = ctx.kin
    if not _compiled(task):
        return None, f"movement_style '{_style(ctx)}' -> per-tick line"
    q0 = kin.current_q.copy()
    p0 = kin.get_tcp_pose(q0)
    table = float(task.bb[target_key].table_z)
    clr = (lambda q: ctx.planner.clearance_ok(q, table)) if check_clearance else None
    return ctx.motion.compile_path(LinePath(p0, p_goal), _orient_blend(kin.approach_elevation(q0), e_goal,
                                                                      float(q0[4]), r_goal),
                                   q0, speed, ctx.params.speed, accel_mps2=0.25, clearance_fn=clr, label=label,
                                   min_duration=0.4, q_goal=q_goal)


def line_states(task: Task, name: str, goal_fn, next_state: str, speed_key: str, label: str,
                q_goal_fn=None, monitor_fn=None, check_clearance: bool = False, fail_tol_m: float = 0.03,
                target_key: str = "target", gripper_fn=None):
    """
    Adds TWO states: `name` (compiled straight line, v11) and `name_TICK` (v10 per-tick line, continuity-safe).
    Compiled line impossible -> planner-verified joint move to q_goal_fn (if given) -> otherwise the per-tick state.
    """
    def build(t):
        p, e, r = goal_fn(t)
        speed = float(t.ctx.cfg.section("pick")[speed_key])
        qg = q_goal_fn(t) if q_goal_fn is not None else None
        return build_line(t, p, e, r, speed, name.lower(), check_clearance, qg, target_key)
    fb = None
    if q_goal_fn is not None:
        fb = lambda t: q_goal_fn(t) if _compiled(t) else None          # noqa: E731
    task.add(TrajectoryState(name, build, next_state, label=label, fallback_fn=fb, fail_state=name + "_TICK",
                             monitor_fn=monitor_fn, gripper_fn=gripper_fn))
    task.add(CartesianMoveState(name + "_TICK", goal_fn, next_state, speed_key=speed_key, fail_tol_m=fail_tol_m,
                                label=label, monitor_fn=monitor_fn))


# ------------------------------------------------------------------------------------------------ states
class VerifyTargetState(State):
    """DETECT / TRACK / VERIFY_TARGET: never approach because of a single detection."""

    def __init__(self, name: str, ok_state: str):
        super().__init__(name)
        self.ok_state = ok_state

    def enter(self, task):
        self.t_start = time.time()
        if _visual(task) and not _ensure_selected(task):
            self.missing = True
        else:
            self.missing = False
        task.say("VERIFYING TARGET (needs a stable position before moving)")
        _start_speculative_plan(task)

    def update(self, task, dt):
        if not _visual(task):
            task.note("no detector running - target taken as given (blind pick, tests only)")
            return self.ok_state
        if self.missing:
            return _fail_now(task, "no tracked object matches the clicked target")
        age = _camera_stale(task)
        if age is not None:
            return _fail_now(task, f"camera frames stale ({age:.1f}s) - not moving")
        ctx = task.ctx
        TP = _TP(task)
        vis = ctx.vision
        tgt: ObjectTarget = task.bb["target"]
        timeout = float(TP.get("verify_timeout_s", 3.0))
        if not ctx.kin.is_settled():
            if self.elapsed() > timeout:
                return _fail_now(task, "arm never settled - cannot verify the target")
            return None
        # only frames taken with the arm standing still AND recent (an object that just vanished is not "stable")
        since = max(ctx.kin.last_change_t + _lag(task), time.time() - float(TP.get("verify_recent_s", 2.0)))
        samples = vis.targets.selected_samples(since)[-int(TP.get("window", 8)):]
        sel_now = vis.targets.selected
        if sel_now is not None and sel_now.status != "TRACKING":
            samples = []                                       # lost right now -> keep waiting / time out
        # ... and it must be measured again AFTER the pick command (history alone does not prove it is still there)
        if sum(1 for s_ in samples if s_.t >= self.t_start) < int(TP.get("verify_new_obs", 2)):
            samples = samples if self.elapsed() < timeout else []
            if self.elapsed() < timeout:
                task.progress = 0.1
                return None
        from ..vision.target_tracker import robust_stats
        med, std = robust_stats(samples)
        n = len(samples)
        tol = float(TP.get("stable_std_m", 0.006))
        task.progress = min(1.0, n / max(1, int(TP.get("min_obs", 5))))
        if n >= int(TP.get("min_obs", 5)) and std is not None and std <= tol:
            sel = vis.targets.selected
            old = tgt.xy.copy()
            tgt.xy = med.copy()
            tgt.track_id = sel.track_id
            widths = [s for s in samples if s.width_m is not None]
            if widths:
                trusted = [s for s in widths if s.width_reliable]
                pool = trusted or widths
                tgt.width_m = float(np.median([s.width_m for s in pool]))
                tgt.width_reliable = bool(trusted)
            if samples[-1].long_axis_xy is not None:
                tgt.long_axis_xy = samples[-1].long_axis_xy
            task.bb["t_verified"] = time.time()
            task.bb["target_verified_xy"] = tgt.xy.copy()
            task.bb["last_trusted_target_xy"] = tgt.xy.copy()
            task.note(f"stable: n={n} spread {std*1000:.1f}mm, moved {np.linalg.norm(med-old)*1000:.0f}mm vs click")
            print(f"[{task.name}] VERIFY_TARGET ok: #{sel.track_id} '{tgt.label}' at ({tgt.xy[0]*100:.1f},"
                  f"{tgt.xy[1]*100:.1f})cm, n={n}, spread {std*1000:.1f}mm, width "
                  f"{'?' if tgt.width_m is None else f'{tgt.width_m*100:.1f}cm'}"
                  f"{'' if tgt.width_reliable else ' (guess)'}, plane {self._plane(task)}")
            return self.ok_state
        if self.elapsed() > timeout:
            sel = vis.targets.selected
            why = (f"target not stable: {n} samples, spread "
                   f"{'-' if std is None else f'{std*1000:.0f}mm'} (need {int(TP.get('min_obs', 5))} within "
                   f"{tol*1000:.0f}mm)" if n else
                   f"target not visible ({'' if sel is None else sel.status.lower()}) - no measurement in {timeout:.0f}s")
            return _fail_now(task, why)
        return None

    @staticmethod
    def _plane(task) -> str:
        d = _latest_selected_det(task)
        return d.plane_src if d is not None and d.plane_src else "-"


def _start_speculative_plan(task) -> None:
    """
    v12: plan the grasp for the clicked estimate WHILE VERIFY_TARGET collects samples (the arm stands still either
    way). CHECK_REACHABILITY reuses the result when the verified target is (nearly) where it was clicked, so the
    first motion starts right after verification instead of after another planning pause.
    """
    ctx = task.ctx
    if not bool(ctx.cfg.section("motion").get("speculative_plan", True)) or ctx.executor is None:
        return
    import copy
    tgt = copy.deepcopy(task.bb["target"])
    held_h = None
    task.bb["spec"] = (tgt, ctx.executor.submit(ctx.planner.plan, tgt, ctx.kin.current_q.copy(), "pick",
                                                ctx.params.pick_z_trim, held_h))


def _spec_result(task, tgt: ObjectTarget):
    spec = task.bb.pop("spec", None)
    if spec is None:
        return None
    t0, fut = spec
    if not fut.done():
        return ("wait", spec)
    try:
        plan, why = fut.result()
    except Exception:
        return None
    if plan is None:
        return None
    if float(np.linalg.norm(np.asarray(tgt.xy) - t0.xy)) > float(task.ctx.cfg.section("motion").get(
            "speculative_tol_m", 0.004)):
        return None
    if (tgt.long_axis_xy is None) != (t0.long_axis_xy is None):
        return None
    if tgt.long_axis_xy is not None and abs(float(np.dot(tgt.long_axis_xy, t0.long_axis_xy))) < np.cos(np.radians(10)):
        return None
    if (tgt.width_m or 0) != (t0.width_m or 0) or tgt.width_trusted != t0.width_trusted:
        o, c, w = task.ctx.planner._gripper_pulses(tgt, "pick")
        if o is None:
            return None
        plan.open_us, plan.close_us = o, c
    # the plan was made for the click estimate: shift it by the (small) correction so it matches the verified xy
    d = np.zeros(3)
    d[:2] = np.asarray(tgt.xy) - t0.xy
    for k in ("tcp_grasp", "tcp_pre", "tcp_lift"):
        setattr(plan, k, getattr(plan, k) + d)
    if plan.tcp_align is not None:
        plan.tcp_align = plan.tcp_align + d
    return plan, why + " (speculative)"


class PlanState(State):
    """CHECK_REACHABILITY: run GraspPlanner.plan() in the worker thread and wait for it."""

    def __init__(self, name: str, mode: str, next_state: str, target_key: str = "target", plan_key: str = "plan"):
        super().__init__(name)
        self.mode, self.next_state = mode, next_state
        self.target_key, self.plan_key = target_key, plan_key
        self.timeout_s = 12.0

    def enter(self, task):
        ctx = task.ctx
        tgt: ObjectTarget = task.bb[self.target_key]
        self.future = None
        self.reused = None
        if self.name == "CHECK_REACHABILITY" and self.mode == "pick":
            r = _spec_result(task, tgt)
            if r is not None and r[0] == "wait":
                task.bb["spec"] = r[1]            # still running: wait for it (cheaper than starting again)
                self.reused = "wait"
            elif r is not None:
                self.reused = r
        if self.reused is None:
            self._submit(task)
        task.say(f"{self.name}: {self.mode.upper()} '{tgt.label}' at ({tgt.xy[0]*100:.1f},{tgt.xy[1]*100:.1f})cm ...")

    def _submit(self, task):
        ctx = task.ctx
        tgt: ObjectTarget = task.bb[self.target_key]
        held_h = ctx.held.height_m if (self.mode == "place" and ctx.held) else None
        self.future = ctx.executor.submit(ctx.planner.plan, tgt, ctx.kin.current_q.copy(), self.mode,
                                          ctx.params.pick_z_trim, held_h)

    def update(self, task, dt):
        ctx = task.ctx
        if self.reused == "wait":
            r = _spec_result(task, task.bb[self.target_key])
            if r is not None and r[0] == "wait":
                task.bb["spec"] = r[1]
                return None
            self.reused = r
            if r is None:
                self._submit(task)
                return None
        if self.reused is not None:
            plan, why = self.reused
        else:
            if not self.future.done():
                task.progress = min(0.95, self.elapsed() / 1.5)
                ctx.motion.hold()
                return None
            try:
                plan, why = self.future.result()
            except Exception as e:
                why, plan = f"planner error: {e}", None
        initial = self.name == "CHECK_REACHABILITY"
        if plan is None:
            return _fail_now(task, why) if initial else task.fail(why)
        if initial and self.mode == "pick":
            place = _P(task).get("place_xy_m")
            prof = getattr(ctx.vision, "reach_profile", None) if ctx.vision is not None else None
            if place is not None and prof:
                r = float(np.hypot(place[0], place[1]))
                if not (prof["any_in"] - 0.005 <= r <= prof["any_out"] + 0.005):
                    return _fail_now(task, f"configured place point {np.round(np.array(place)*100,1)}cm is outside "
                                           f"the reach band {prof['any_in']*100:.0f}-{prof['any_out']*100:.0f}cm")
        task.bb[self.plan_key] = plan
        task.bb["plan_msg"] = why
        stall = float(ctx.kin.stall_nm)
        ratio = plan.shoulder_peak_nm / max(stall, 1e-6)
        if initial and ratio > float(_P(task).get("shoulder_warn_ratio", 1.4)):
            r = float(np.hypot(*task.bb[self.target_key].xy)) * 100
            msg = (f"WARNING: at r={r:.0f}cm the shoulder needs {plan.shoulder_peak_nm:.2f}Nm = {ratio*100:.0f}% of the "
                   f"MG996R stall torque - the real arm will droop and may miss. Move objects closer to the base.")
            print(f"[{task.name}] {msg}")
            task.bb["load_warning"] = msg
            if ratio > float(_P(task).get("shoulder_max_ratio", 9.9)):
                return _fail_now(task, f"shoulder load {ratio*100:.0f}% of stall at r={r:.0f}cm (limit "
                                       f"{float(_P(task)['shoulder_max_ratio'])*100:.0f}%)")
        notes = "; ".join(plan.notes)
        print(f"[{task.name}] {self.name}: {plan.approach_kind} approach {plan.elev_deg:.0f}deg (pre "
              f"{np.degrees(plan.elev_pre):.0f}deg) roll {np.degrees(plan.roll_vis):.0f}->{np.degrees(plan.roll):.0f}deg "
              f"vis {plan.vis_score:.2f} | grasp TCP ({plan.tcp_grasp[0]*100:.1f},"
              f"{plan.tcp_grasp[1]*100:.1f},{plan.tcp_grasp[2]*100:.1f})cm | peak shoulder "
              f"{plan.shoulder_peak_nm:.2f}Nm | gripper {plan.open_us}->{plan.close_us}us {notes}")
        ctx.kin.draw_debug_target([ctx.kin.get_tcp_pose(), plan.tcp_pre, plan.tcp_grasp, plan.tcp_lift], (0, 1, 0))
        task.note(f"reachable ({why})")
        return self.next_state


def _route_v10_transit(task, plan_key: str = "plan", target_key: str = "target", direct: str = "MOVE_TO_PRE_GRASP_JOINT"):
    """v10 transit for the per-tick styles: climb first if low and far, via point if the joint move would dip."""
    ctx = task.ctx
    plan: GraspPlan = task.bb[plan_key]
    table = float(task.bb[target_key].table_z)
    traj = ctx.motion.plan_joint(plan.q_pre, ctx.params.speed)
    lowest = min(ctx.kin.get_tcp_pose(traj.sample(traj.duration * k / 19))[2] for k in range(20))
    task.bb["via"] = None
    if lowest < table + float(_P(task)["safe_transit_z_m"]) * 0.5:
        q_via, err = ctx.kin.solve_ik(plan.tcp_pre + np.array([0, 0, 0.06]), q_seed=plan.q_pre, w_gaze=0.0, iters=40)
        if err < 0.01:
            task.bb["via"] = q_via
    tcp_now = ctx.kin.get_tcp_pose()
    low = tcp_now[2] < table + float(_P(task)["safe_transit_z_m"]) - 0.01
    far = float(np.linalg.norm(tcp_now - plan.tcp_pre)) > 0.03
    task.bb["v10_direct"] = direct
    if low and far:
        return "RETREAT_UP"
    return "VIA" if task.bb["via"] is not None else direct


class AlignState(State):
    """ALIGN_WITH_OBJECT: look-then-move from the pre-grasp pose (visual feedback before the final approach)."""

    def __init__(self, name, ok_state, replan_state, lost_state):
        super().__init__(name)
        self.ok_state, self.replan_state, self.lost_state = ok_state, replan_state, lost_state

    def enter(self, task):
        self.t_settled = None
        task.say("ALIGNING WITH OBJECT (re-measuring from above)" if _visual(task) else "PRE-GRASP REACHED")

    def update(self, task, dt):
        if not _visual(task):
            return self.ok_state
        age = _camera_stale(task)
        if age is not None:
            return task.fail(f"camera frames stale ({age:.1f}s) during alignment")
        ctx = task.ctx
        TP = _TP(task)
        vis = ctx.vision
        tgt: ObjectTarget = task.bb["target"]
        if self.t_settled is None:
            if ctx.kin.is_settled() or self.elapsed() > 2.0:
                self.t_settled = time.time()
                self.ref = _expected_abs(task, tgt.xy, 0.5 * tgt.height_m)
            return None
        timeout = float(TP.get("align_timeout_s", 1.6))
        task.progress = min(1.0, (time.time() - self.t_settled) / timeout)
        since = self.t_settled + _lag(task)
        hint = self.ref if self.ref is not None else tgt.xy
        vis.targets.follow(hint, float(TP.get("align_search_radius_m", 0.045)), since)
        samples = vis.targets.selected_samples(since)
        if len(samples) < int(TP.get("align_min_obs", 3)):
            if time.time() - self.t_settled > timeout:
                fallback = task.bb.get("last_trusted_target_xy", task.bb.get("target_verified_xy"))
                if fallback is not None:
                    _lock_pick_target(task, np.asarray(fallback, dtype=float), "YOLO unavailable at pre-grasp")
                    task.note(f"YOLO target unavailable at pre-grasp; using last trusted position "
                              f"({tgt.xy[0]*100:.1f}, {tgt.xy[1]*100:.1f}) cm")
                    return self.ok_state
                task.note(f"not seen from the pre-grasp within {timeout:.1f}s")
                return self.lost_state
            return None
        from ..vision.target_tracker import robust_stats
        med, std = robust_stats(samples[-8:])
        if std is not None and std > float(TP.get("align_max_spread_m", 0.010)):
            if time.time() - self.t_settled > timeout:
                fallback = task.bb.get("last_trusted_target_xy", task.bb.get("target_verified_xy"))
                if fallback is not None:
                    _lock_pick_target(task, np.asarray(fallback, dtype=float), "unstable YOLO after reconnect")
                    task.note(f"YOLO reacquisition was unstable (spread {std*1000:.0f} mm); "
                              "using last trusted target position")
                    return self.ok_state
                return self.lost_state
            return None
        mode = str(TP.get("align_mode", "differential"))
        if mode == "differential" and self.ref is not None:
            corr = med - self.ref                 # (seen - predicted), both through the same camera model
        else:
            corr = med - tgt.xy                   # v10.2 behaviour (absolute re-measurement)
        shift = float(np.linalg.norm(corr))
        if shift > float(TP.get("align_max_jump_m", 0.06)):
            if time.time() - self.t_settled > timeout:
                fallback = task.bb.get("last_trusted_target_xy", task.bb.get("target_verified_xy"))
                if fallback is not None:
                    _lock_pick_target(task, np.asarray(fallback, dtype=float), "YOLO relock jump rejected")
                    task.note(f"rejected {shift*100:.1f} cm YOLO relock jump; continuing on last trusted target")
                    return self.ok_state
            return None
        new_xy = tgt.xy + corr
        d = _latest_selected_det(task)
        if d is not None:
            x0, y0, x1, y1 = d.bbox
            task.bb["size_pre_px"] = float(np.hypot(x1 - x0, y1 - y0))
        # width / orientation from the (steeper) pre-grasp view
        old_axis = tgt.long_axis_xy
        last = samples[-1]
        if last.long_axis_xy is not None:
            tgt.long_axis_xy = last.long_axis_xy
        axis_change = 0.0
        if old_axis is not None and tgt.long_axis_xy is not None:
            axis_change = float(np.degrees(np.arccos(np.clip(abs(float(np.dot(old_axis, tgt.long_axis_xy))), 0, 1))))
        elif old_axis is None and tgt.long_axis_xy is not None:
            axis_change = 90.0
        widths = [s for s in samples if s.width_m is not None]
        plan = task.bb["plan"]
        if widths:
            trusted = [s for s in widths if s.width_reliable]
            pool = trusted or widths
            tgt.width_m = float(np.median([s.width_m for s in pool]))
            tgt.width_reliable = bool(trusted)
            o, c, why = ctx.planner._gripper_pulses(tgt, "pick")
            if o is None:
                print(f"[{task.name}] ALIGN: {why} (measured from above, view {last.view_deg:.0f}deg)")
                return task.fail(f"{why} - measured from above")
            plan.open_us, plan.close_us = o, c
            ctx.motion.set_gripper(o)
        iters = int(task.bb.get("align_iters", 0))
        tol = float(TP.get("align_tol_m", 0.004))
        print(f"[{task.name}] ALIGN #{iters + 1}: seen {len(samples)}x (spread "
              f"{'-' if std is None else f'{std*1000:.1f}mm'}), correction {shift*1000:.1f}mm ({mode}), axis change "
              f"{axis_change:.0f}deg, width {'?' if tgt.width_m is None else f'{tgt.width_m*100:.1f}cm'}"
              f"{'' if tgt.width_reliable else ' (guess)'}")
        if shift > tol or axis_change > 12.0:
            task.bb["align_iters"] = iters + 1
            if iters + 1 <= int(TP.get("max_align_iters", 3)):
                tgt.xy = new_xy
                task.bb["last_trusted_target_xy"] = new_xy.copy()
                task.note(f"corrected target by {shift*1000:.0f}mm -> replan")
                return self.replan_state
            if shift <= float(TP.get("align_accept_m", 0.010)):
                tgt.xy = new_xy
                task.bb["t_aligned"] = time.time()
                _lock_pick_target(task, new_xy, "stable pre-grasp alignment")
                task.note(f"residual {shift*1000:.0f}mm accepted after {iters + 1} alignments")
                return self.ok_state
            fallback = task.bb.get("last_trusted_target_xy", task.bb.get("target_verified_xy"))
            if fallback is not None:
                _lock_pick_target(task, np.asarray(fallback, dtype=float), "maximum alignment iterations reached")
                task.note(f"residual {shift*1000:.0f}mm after {iters + 1} alignments; "
                          "using the last trusted target instead of an unverified update")
                return self.ok_state
            return task.fail(f"could not align: still {shift*1000:.0f}mm off after {iters + 1} alignments")
        tgt.xy = new_xy
        task.bb["t_aligned"] = time.time()
        _lock_pick_target(task, new_xy, "stable pre-grasp alignment")
        task.note(f"aligned (residual {shift*1000:.1f}mm)")
        return self.ok_state


def _approach_monitor(task) -> Optional[str]:
    """During MOVE_TO_GRASP: abort if the object is seen clearly AWAY from the planned grasp (pushed / moved)."""
    if not _visual(task):
        return None
    st = task.current
    TP = _TP(task)
    vis = task.ctx.vision
    since = st.t_enter + _lag(task)
    samples = vis.targets.selected_samples(since)[-3:]
    if len(samples) < 2:
        return None
    tgt: ObjectTarget = task.bb["target"]
    devs = []
    for s in samples:
        q_s = vis.localizer.q_for_frame(s.t)
        ref = _expected_abs(task, tgt.xy, 0.5 * tgt.height_m, q=q_s, t_frame=s.t)
        if ref is not None:
            devs.append(float(np.linalg.norm(s.xy - ref)))
    lim = float(TP.get("descend_abort_shift_m", 0.03))
    # Once the target has been verified/aligned, keep that base-frame anchor. YOLO can return a stable but wrong
    # location after reconnect/re-ID; do not let that single relock abort a pick of a stationary object.
    if task.bb.get("target_locked_xy") is not None:
        return None
    if len(devs) >= 3 and min(devs) > lim and float(np.std(devs)) < 0.008:
        task.note(f"object consistently seen {np.median(devs)*1000:.0f}mm from the grasp point during the approach")
        return "APPROACH_ABORTED"
    return None


class ServoDescendState(State):
    """
    v10.4 MOVE_TO_GRASP_SERVO - closed-loop final approach (the object version of the marker touch).

    The wrist camera does not look along the gripper's approach axis: from the pre-grasp the grasp point appears
    ~150 px above the '+' and slides down onto the '+' as the gripper descends (at the grasp pose the TCP is on the
    '+' by definition). So the object stays in view for most of the descent, and every new detection is turned
    into a correction of the grasp point:
        correction = (object seen) - (where the localizer would put the current grasp point from THIS pose)
    using the '+'-anchored reference (_expected_abs), which cancels the camera-model bias AND the arm's sag at the
    current pose. The correction is smoothed, rate-limited and capped. Below `freeze_height_m` above the grasp
    point (fingers start hiding the object) the target is frozen.
    Not seen for `lost_s` while it should be visible -> the motion pauses (holds position) for up to `pause_s`;
    still not seen -> APPROACH_ABORTED (back off and re-align). A jump > descend_abort_shift_m -> also aborted.
    """

    timeout_clock = "motion"

    def __init__(self, name: str, next_state: str, abort_state: str):
        super().__init__(name)
        self.next_state, self.abort_state = next_state, abort_state

    def enter(self, task):
        ctx = task.ctx
        kin = ctx.kin
        plan: GraspPlan = task.bb["plan"]
        self.p0 = kin.get_tcp_pose().copy()
        # v12: descend (along the sight line) to the ALIGN point just above the object with the camera-safe roll;
        # FINAL_APPROACH turns the wrist and closes the last centimetres
        self.goal = np.asarray(plan.tcp_align if plan.tcp_align is not None else plan.tcp_grasp, float).copy()
        self.z_grasp = float(plan.tcp_grasp[2])
        self.goal_cmd = self.goal.copy()                    # rate-limited version actually followed
        self.goal0 = self.goal.copy()
        self.xy0 = np.asarray(task.bb["target"].xy, float).copy()   # corrections move the goal by (xy - xy0)
        self.e0 = kin.approach_elevation(kin.current_q)
        self.e1 = plan.elev_rad if plan.mode == "approach" else None
        self.r0, self.r1 = float(kin.current_q[4]), float(plan.roll_vis if plan.tcp_align is not None else plan.roll)
        self.occluded_note = False
        speed = float(_P(task)["descend_speed_mps"]) * max(ctx.params.speed, 0.1)
        L = float(np.linalg.norm(self.goal - self.p0))
        self.duration = max(0.8, 1.875 * L / max(speed, 1e-3))
        self.timeout_s = 2.0 * self.duration + 3.0 + float(_TP(task).get("servo_pause_s", 1.0)) * 3
        self.t_seen = time.time()
        self.t_last_sample = self.t_enter + _lag(task)
        self.last_detection_frame = self.t_last_sample
        self.correction_window = deque(maxlen=max(3, int(_TP(task).get("servo_consensus_obs", 3))))
        self.target_locked = task.bb.get("target_locked_xy") is not None
        self.loss_note = False
        self.last_jump_note = 0.0
        self.paused_for = 0.0
        self.n_updates = 0
        self.worst = 0.0
        task.say(f"CLOSED-LOOP DESCENT TO GRASP POINT ({self.duration:.1f}s)")

    def update(self, task, dt):
        ctx = task.ctx
        kin = ctx.kin
        TP = _TP(task)
        tgt: ObjectTarget = task.bb["target"]
        height = float(kin.get_tcp_pose()[2] - self.z_grasp)
        frozen = height < float(TP.get("servo_freeze_height_m", 0.02))
        if _visual(task) and not frozen:
            age = _camera_stale(task)
            if age is not None:
                return task.fail(f"camera frames stale ({age:.1f}s) during the descent")
            new = [s_ for s_ in ctx.vision.targets.selected_samples(self.t_last_sample) if s_.t > self.t_last_sample]
            for smp in new:
                self.t_last_sample = smp.t
                gap_s = float(smp.t - self.last_detection_frame)
                if gap_s > float(TP.get("servo_reconnect_gap_s", 0.75)):
                    # Discard pre-outage residuals; the first post-reconnect box is never trusted alone.
                    self.correction_window.clear()
                self.last_detection_frame = smp.t
                q_s = ctx.vision.localizer.q_for_frame(smp.t)
                ref = _expected_abs(task, tgt.xy, 0.5 * tgt.height_m, q=q_s, t_frame=smp.t)
                if ref is None:
                    continue
                corr = np.asarray(smp.xy, dtype=float) - np.asarray(ref, dtype=float)
                c = float(np.linalg.norm(corr))
                max_jump = float(TP.get("servo_max_residual_m", 0.015))
                if c > max_jump:
                    # YOLO reconnects can assign a fresh box/ID to a neighbour. Keep the verified target pose.
                    self.correction_window.clear()
                    if time.time() - self.last_jump_note > 1.0:
                        task.note(f"ignored untrusted YOLO relock ({c*1000:.0f}mm residual); keeping target lock")
                        self.last_jump_note = time.time()
                    continue
                self.t_seen = time.time()
                self.loss_note = False
                self.correction_window.append(corr.copy())
                consistent = _correction_consensus(
                    list(self.correction_window), float(TP.get("servo_consensus_spread_m", 0.008)))
                if consistent is None:
                    continue
                gain = float(TP.get("servo_gain", 0.5))
                step = gain * consistent
                total = (tgt.xy + step) - self.xy0
                cap = float(TP.get("servo_max_total_m", 0.025))
                if np.linalg.norm(total) > cap:
                    step = self.xy0 + total * (cap / np.linalg.norm(total)) - tgt.xy
                tgt.xy = tgt.xy + step
                task.bb["last_trusted_target_xy"] = tgt.xy.copy()
                self.goal[:2] = self.goal0[:2] + (tgt.xy - self.xy0)
                self.correction_window.clear()
                self.n_updates += 1
            unseen = time.time() - self.t_seen
            if unseen > float(TP.get("servo_lost_s", 0.7)) and self._occluded_by_gripper(task):
                # The modeled gripper/jaw band hides the object. Descend on the last verified estimate.
                if not self.occluded_note:
                    task.note(f"object hidden by the gripper {height*100:.1f}cm above the grasp - continuing on the "
                              "last trusted position")
                    self.occluded_note = True
                self.t_seen = time.time() - 0.5 * float(TP.get("servo_lost_s", 0.7))
                unseen = 0.0
            if unseen > float(TP.get("servo_lost_s", 0.7)):
                if self.target_locked:
                    # Continue through YOLO inference/reconnect gaps using the verified, stationary target.
                    # Camera staleness is checked separately above and still fails safely.
                    if not self.loss_note:
                        task.note(f"YOLO target temporarily unavailable for {unseen:.1f}s; continuing toward "
                                  "the last aligned target position")
                        self.loss_note = True
                    self.correction_window.clear()
                    self.t_seen = time.time() - 0.5 * float(TP.get("servo_lost_s", 0.7))
                    unseen = 0.0
                else:
                    # No trusted pre-grasp lock: keep the conservative pause/abort behavior.
                    self.t_motion = max(0.0, self.t_motion - dt)
                    self.paused_for += dt
                    task.say(f"DESCENT PAUSED - object not seen for {unseen:.1f}s")
                    if self.paused_for > float(TP.get("servo_pause_s", 1.0)):
                        task.note(f"object not seen for {unseen:.1f}s during the descent")
                        return self.abort_state
                    ctx.motion.apply_q(kin.current_q)
                    return None
        # rate-limit the goal the arm actually follows
        rate = float(TP.get("servo_rate_mps", 0.03))
        dg = self.goal - self.goal_cmd
        n = float(np.linalg.norm(dg))
        lim = rate * max(dt, 0.0)
        self.goal_cmd = self.goal.copy() if n <= lim else self.goal_cmd + dg * (lim / n)
        t = self.motion_elapsed()
        a = min(1.0, t / max(self.duration, 1e-6))
        sj = min_jerk(a)
        p = self.p0 + sj * (self.goal_cmd - self.p0)
        roll = self.r0 + sj * (self.r1 - self.r0)
        elev = None if self.e1 is None else self.e0 + sj * (self.e1 - self.e0)
        if elev is None:
            q, err = kin.solve_ik_track(p, kin.current_q, roll)
        else:
            q, err, _ = kin.solve_ik_approach(p, elev, roll, q_seed=kin.current_q, iters=12)
            if err > 0.003:
                q2, err2 = kin.solve_ik_track(p, kin.current_q, roll)
                if err2 < err:
                    q, err = q2, err2
        # continuity guard (v12): a per-tick IK may never jump - limit the step to the joint speed limits
        lim_q = ctx.motion.vmax() * max(ctx.params.speed, 0.1) * max(dt, 0.02) * 1.5
        q = kin.current_q + np.clip(q - kin.current_q, -lim_q, lim_q)
        self.worst = max(self.worst, err)
        if err > 0.02:
            return task.fail(f"{self.name}: IK tracking error {err*1000:.0f}mm (servo target out of reach?)")
        done = a >= 1.0 and float(np.linalg.norm(self.goal - self.goal_cmd)) < 1e-4
        ctx.motion.apply_q(q, force=done)
        task.progress = a
        if done:
            shift = self.goal[:2] - self.goal0[:2]
            moved = float(np.linalg.norm(shift))
            plan: GraspPlan = task.bb["plan"]
            plan.tcp_grasp = plan.tcp_grasp.copy()           # FINAL_APPROACH / LIFT / drop use the corrected point
            plan.tcp_grasp[:2] += shift
            if plan.tcp_align is not None:
                plan.tcp_align = self.goal.copy()
            plan.tcp_lift = plan.tcp_lift.copy()
            plan.tcp_lift[:2] += shift
            if moved > 0.002:
                _refit_final(task)
            task.bb["servo_correction_mm"] = moved * 1000
            task.note(f"closed-loop descent: {self.n_updates} visual updates, grasp point moved {moved*1000:.0f}mm")
            print(f"[{task.name}] {self.name}: {self.n_updates} visual updates, grasp point corrected by "
                  f"{moved*1000:.1f}mm, paused {self.paused_for:.1f}s")
            return self.next_state
        return None

    @staticmethod
    def _occluded_by_gripper(task) -> bool:
        """Model check: is the target's predicted image position behind the jaws / inside the self region?"""
        ctx = task.ctx
        vis, kin = ctx.vision, ctx.kin
        tgt: ObjectTarget = task.bb["target"]
        pt = np.array([tgt.xy[0], tgt.xy[1], float(vis.table_z) + 0.5 * tgt.height_m])
        px = kin.project_base_points([pt], vis.K, vis.D, allow_partial=True)
        if px is None or np.isnan(px).any():
            return False
        u, v = float(px[0][0]), float(px[0][1])
        jaw = float(getattr(vis, "last_jaw_TopY", 0.8 * vis.height))
        if v >= jaw - 10:
            return True
        try:
            return kin.image_fraction_hidden(kin.current_q, vis.K, vis.D, (u, v), margin_px=10.0) > 0
        except Exception:
            return False


def _refit_final(task) -> None:
    """
    v12: after a visual correction the planned grasp elevation may no longer be reachable at the corrected point
    (e.g. elbow at its limit at long reach). Re-solve the final pose near the planned elevation, seeded from the
    current joints (same IK branch), so FINAL_APPROACH is a short continuous line instead of a joint fallback.
    """
    ctx = task.ctx
    plan: GraspPlan = task.bb["plan"]
    if plan.mode != "approach":
        return
    tz = float(task.bb["target"].table_z)
    seed = ctx.kin.current_q.copy()
    seed[4] = plan.roll
    res = ctx.planner._search_elev(plan.tcp_grasp, plan.elev_rad, plan.roll, seed, tz, np.radians(15.0))
    if res is None:
        task.note("corrected grasp point: no exact-orientation solution near the plan - final line will relax it")
        return
    e_new, q_new = res
    if abs(e_new - plan.elev_rad) > np.radians(0.5):
        task.note(f"grasp elevation {np.degrees(plan.elev_rad):.0f} -> {np.degrees(e_new):.0f}deg after the correction")
    plan.elev_rad, plan.q_grasp = float(e_new), q_new


def _capture_grasp_object_offset(task) -> None:
    """Record the detected object centre in the TCP frame immediately before closing the gripper."""
    try:
        kin = task.ctx.kin
        tgt: ObjectTarget = task.bb["target"]
        q = np.asarray(kin.current_q, dtype=np.float64).copy()
        frames = kin.model.joint_frames(q)
        tcp_T = kin.model.frame(q, "tcp_link", frames)
        centre = np.array([tgt.xy[0], tgt.xy[1], tgt.table_z + 0.5 * tgt.height_m], dtype=np.float64)
        offset = tcp_T[:3, :3].T @ (centre - tcp_T[:3, 3])
        if np.all(np.isfinite(offset)):
            task.bb["held_object_tcp_offset"] = offset
            task.bb["grasp_frame_q"] = q
    except Exception as exc:
        # Verification can fall back to the planned grasp pose. Never stop a valid pick because this visual aid
        # could not be recorded.
        task.bb.pop("held_object_tcp_offset", None)
        task.note(f"held-object camera prediction unavailable: {exc}")


def _predicted_held_object_centre(task) -> Optional[np.ndarray]:
    """Predict the carried object's centre from the current TCP pose and the captured grasp-frame offset."""
    try:
        kin = task.ctx.kin
        offset = task.bb.get("held_object_tcp_offset")
        if offset is None:
            plan: GraspPlan = task.bb["plan"]
            tgt: ObjectTarget = task.bb["target"]
            q_grasp = np.asarray(plan.q_grasp, dtype=np.float64)
            frames_g = kin.model.joint_frames(q_grasp)
            tcp_g = kin.model.frame(q_grasp, "tcp_link", frames_g)
            centre = np.array([tgt.xy[0], tgt.xy[1], tgt.table_z + 0.5 * tgt.height_m], dtype=np.float64)
            offset = tcp_g[:3, :3].T @ (centre - tcp_g[:3, 3])
        q_now = np.asarray(kin.current_q, dtype=np.float64)
        frames_now = kin.model.joint_frames(q_now)
        tcp_now = kin.model.frame(q_now, "tcp_link", frames_now)
        centre_now = tcp_now[:3, 3] + tcp_now[:3, :3] @ np.asarray(offset, dtype=np.float64)
        return centre_now if np.all(np.isfinite(centre_now)) else None
    except Exception:
        return None


class GraspEvidence:
    """
    Visual-only grasp evidence (there is no gripper or force sensor and the MG996R reports no position).
    Verification runs from VERIFY_VIEW, where the original pick spot is normally visible. It compares detections
    with both the table position and the camera-projected position of an object rigidly carried by the gripper.
      * MISSED: the object is repeatedly detected near the table position and clearly away from the held pose
      * probably held: a detection matches the predicted carried-object position, or the pick spot is empty
      * UNVERIFIED: the two projections overlap, the pick spot is outside view, or too few fresh frames arrived
    The ambiguous case deliberately avoids an automatic lower-and-retry motion because that can push into an object
    already held by the fingers.
    """

    def __init__(self, task, xy: np.ndarray):
        self.task = task
        self.t0 = time.time()
        tgt: ObjectTarget = task.bb["target"]
        self.ref = _expected_abs(task, xy, 0.5 * tgt.height_m)
        self.frames0 = getattr(task.ctx.vision.detector, "frames_done", 0)
        self.hits = 0
        self.hit_frames = set()          # count distinct detector frames, never repeated GUI-loop reads
        self.held_hit_frames = set()
        self.ambiguous_held_projection = False
        self.held_pixel = None
        self.table_pixel = None
        self.visible = self._spot_visible(task, xy, tgt)
        # A wrist-mounted camera can see a grasped object at almost the same image/base-plane position as the
        # original table object. Predict both projections so that a carried object is not called a missed grasp.
        try:
            kin = task.ctx.kin
            q_now = np.asarray(kin.current_q, dtype=np.float64)
            held_centre = _predicted_held_object_centre(task)
            if held_centre is not None:
                hp = kin.project_base_points([held_centre], task.ctx.vision.K, task.ctx.vision.D,
                                             q=q_now, allow_partial=True)
                if hp is not None and np.all(np.isfinite(hp[0])):
                    self.held_pixel = np.asarray(hp[0], dtype=np.float64)
            table_centre = np.array([tgt.xy[0], tgt.xy[1], tgt.table_z + 0.5 * tgt.height_m], dtype=np.float64)
            tp = kin.project_base_points([table_centre], task.ctx.vision.K, task.ctx.vision.D,
                                         q=q_now, allow_partial=True)
            if tp is not None and np.all(np.isfinite(tp[0])):
                self.table_pixel = np.asarray(tp[0], dtype=np.float64)
        except Exception:
            # Keep the original table-plane verification as a fallback if projection is unavailable.
            self.held_pixel = self.table_pixel = None

    @staticmethod
    def _spot_visible(task, xy, tgt) -> bool:
        vis, kin = task.ctx.vision, task.ctx.kin
        z = float(vis.table_z) + 0.5 * tgt.height_m
        px = kin.project_base_points([np.array([xy[0], xy[1], z])], vis.K, vis.D, allow_partial=True)
        if px is None or np.isnan(px).any():
            return False
        u, v = px[0]
        jaw = float(getattr(vis, "last_jaw_TopY", vis.height))
        return 20 <= u <= vis.width - 20 and 20 <= v <= min(vis.height - 20, jaw - 25)

    def on_table(self) -> bool:
        task = self.task
        if self.ref is None:
            return False
        vis = task.ctx.vision
        TP = _TP(task)
        size_pre = task.bb.get("size_pre_px")
        held_radius_px = float(TP.get("verify_held_pixel_radius_px", 60.0))
        min_separation_px = float(TP.get("verify_held_table_separation_px", 30.0))
        for d in vis.detections:
            if d.coasting or d.base_xyz is None or d.t_frame < self.t0 + _lag(task):
                continue

            # The object centre is carried rigidly with the TCP. When a detection is closer to that prediction
            # than to the projected table position, it is evidence of an object in the gripper, not on the table.
            x0, y0, x1, y1 = d.bbox
            det_px = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1)], dtype=np.float64)
            if self.held_pixel is not None:
                held_dist = float(np.linalg.norm(det_px - self.held_pixel))
                table_dist = (float(np.linalg.norm(det_px - self.table_pixel))
                              if self.table_pixel is not None else float("inf"))
                projection_separation = (float(np.linalg.norm(self.held_pixel - self.table_pixel))
                                         if self.table_pixel is not None else float("inf"))
                if held_dist <= held_radius_px:
                    if self.table_pixel is None:
                        self.held_hit_frames.add(float(d.t_frame))
                        continue
                    if projection_separation < min_separation_px:
                        # The camera cannot distinguish the carried object from the old table position here.
                        # Treat that evidence as ambiguous rather than opening the gripper and reaching lower.
                        self.ambiguous_held_projection = True
                        continue
                    if table_dist - held_dist >= 12.0:
                        self.held_hit_frames.add(float(d.t_frame))
                        continue
                    if held_dist - table_dist < 12.0:
                        # The detection is not clearly closer to either projection; do not risk retrying downward.
                        self.ambiguous_held_projection = True
                        continue
                    # Otherwise the detection is clearly closer to the table projection; let the miss test below
                    # verify it is also in the expected base-frame region and at a plausible table size.

            if float(np.linalg.norm(d.base_xyz[:2] - self.ref)) > float(TP.get("verify_radius_m", 0.05)):
                continue
            if size_pre:
                size_now = float(np.hypot(x1 - x0, y1 - y0))
                if size_now / float(size_pre) > float(TP.get("verify_size_ratio_max", 1.25)):
                    continue                       # substantially larger = likely close to the camera/in the gripper
            # The detections list is reused between GUI ticks. Require two DIFFERENT YOLO frames before calling
            # a grasp missed; the same cached frame must never count twice.
            frame_id = float(d.t_frame)
            if frame_id not in self.hit_frames:
                self.hit_frames.add(frame_id)
                self.hits = len(self.hit_frames)
            if self.hits >= 2:
                return True
        return False

    def frames(self) -> int:
        return getattr(self.task.ctx.vision.detector, "frames_done", 0) - self.frames0


class VerifyGraspState(State):
    def __init__(self, name, held_state, missed_state, unverified_state: Optional[str] = None):
        super().__init__(name)
        self.held_state, self.missed_state = held_state, missed_state
        self.unverified_state = unverified_state      # v12.15: ambiguous evidence -> look again first

    def enter(self, task):
        self.ev = None
        task.say("VERIFYING GRASP (is the object still on the table?)")

    def update(self, task, dt):
        if not _visual(task):
            task.bb["grasp_evidence"] = "not checked (detector off)"
            return self.held_state
        if self.ev is None:
            if not task.ctx.kin.is_settled() and self.elapsed() < 2.0:
                return None
            self.ev = GraspEvidence(task, task.bb["target"].xy)
        age = _camera_stale(task)
        if age is not None:
            return task.fail(f"camera frames stale ({age:.1f}s) - cannot verify the grasp")
        if self.ev.on_table():
            task.bb["grasp_evidence"] = "MISSED (object still on the table)"
            print(f"[{task.name}] VERIFY_GRASP: object still seen at the pick spot -> grasp missed")
            task.note("object still on the table")
            return self.missed_state
        window = float(_TP(task).get("verify_window_s", 1.0))
        if time.time() - self.ev.t0 > window:
            n = self.ev.frames()
            if self.ev.held_hit_frames:
                task.bb["grasp_evidence"] = (f"probably held (object matched predicted gripper position in "
                                              f"{len(self.ev.held_hit_frames)} detector frame(s))")
            elif self.ev.ambiguous_held_projection:
                task.bb["grasp_evidence"] = ("UNVERIFIED (table and gripper-held projections overlap; "
                                              "automatic retry prevented)")
            elif not self.ev.visible:
                task.bb["grasp_evidence"] = "UNVERIFIED (pick spot not in the camera view from here)"
            elif n >= 3:
                task.bb["grasp_evidence"] = f"probably held (pick spot in view, empty in {n} detector frames)"
            else:
                task.bb["grasp_evidence"] = f"UNVERIFIED (detector produced only {n} frames)"
            print(f"[{task.name}] VERIFY_GRASP: {task.bb['grasp_evidence']}")
            task.note(task.bb["grasp_evidence"])
            key = f"second_look_{int(task.bb.get('grasp_retries', 0))}"
            if self.unverified_state and task.bb["grasp_evidence"].startswith("UNVERIFIED") and not task.bb.get(key):
                task.bb[key] = True
                return self.unverified_state
            return self.held_state
        return None


class VerifyReleaseState(State):
    def __init__(self, name, next_state, xy_fn):
        super().__init__(name)
        self.next_state, self.xy_fn = next_state, xy_fn
        self.timeout_s = 8.0

    def enter(self, task):
        self.t_settled = None
        task.say("VERIFYING RELEASE (object back on the table?)")

    def update(self, task, dt):
        if not _visual(task):
            task.bb["release_evidence"] = "not checked (detector off)"
            return self.next_state
        ctx = task.ctx
        if self.t_settled is None:
            if ctx.kin.is_settled() or self.elapsed() > 2.0:
                self.t_settled = time.time()
                tgt: ObjectTarget = task.bb["target"]
                self.ref = _expected_abs(task, self.xy_fn(task), 0.5 * tgt.height_m)
            return None
        tgt: ObjectTarget = task.bb["target"]
        if self.ref is not None:
            hit = ctx.vision.targets.label_near(None, self.ref, float(_TP(task).get("release_radius_m", 0.035)),
                                                since=self.t_settled + _lag(task))
            if hit is not None:
                task.bb["release_evidence"] = f"verified (seen back on the table as #{hit[0]})"
                print(f"[{task.name}] VERIFY_RELEASE: object seen on the table at the release spot")
                task.note("release verified")
                return self.next_state
        if time.time() - self.t_settled > float(_TP(task).get("verify_window_s", 1.0)) + 0.5:
            task.bb["release_evidence"] = "NOT verified (not seen at the release spot)"
            print(f"[{task.name}] VERIFY_RELEASE: object not seen at the release spot (rolled away, out of view, "
                  f"or still stuck in the gripper) - check it")
            task.note("release not verified")
            return self.next_state
        return None


class _Router(State):
    def __init__(self, name, fn):
        super().__init__(name)
        self.fn = fn

    def update(self, task, dt):
        return self.fn(task)


def _retreat_goal(task):
    ctx = task.ctx
    p = ctx.kin.get_tcp_pose()
    z = float(task.bb["target"].table_z) + float(_P(task)["safe_transit_z_m"])
    return np.array([p[0], p[1], max(p[2], z)]), None, None


def _after_retreat(task) -> str:
    return "VIA" if task.bb.get("via") is not None else task.bb.get("v10_direct", "MOVE_TO_PRE_GRASP_JOINT")


def _after_via(task) -> str:
    return task.bb.get("v10_direct", "MOVE_TO_PRE_GRASP_JOINT")


def _route_descend(task) -> str:
    if bool(_P(task).get("visual_servo_descent", True)) and _visual(task):
        return "MOVE_TO_GRASP_SERVO"
    if not _compiled(task) and bool(_P(task).get("curved_descent", False)):
        return "MOVE_TO_GRASP_CURVE"
    return "MOVE_TO_GRASP_PATH"


def _route_final(task) -> str:
    plan: GraspPlan = task.bb["plan"]
    if plan.tcp_align is None and float(np.linalg.norm(task.ctx.kin.get_tcp_pose() - plan.tcp_grasp)) < 0.002:
        return "SETTLE_AT_GRASP"
    return "FINAL_APPROACH"


def _route_after_grasp(task) -> str:
    P = _P(task)
    if P.get("place_xy_m") is not None:
        return "SET_PLACE_TARGET"
    return "HOLD" if bool(P.get("auto_drop_after_hold", True)) else "TO_NEUTRAL"


def _counted(key: str, limit_fn, ok_state: str, why_fn):
    def fn(task):
        n = int(task.bb.get(key, 0)) + 1
        task.bb[key] = n
        if n <= int(limit_fn(task)):
            task.note(f"{key} {n}/{int(limit_fn(task))}")
            return ok_state
        return task.fail(why_fn(task, n - 1))
    return fn


def _return_q(task):
    pose = str(_P(task).get("return_pose", "scan"))
    return task.ctx.kin.home_q.copy() if pose == "home" else task.ctx.kin.scan_q.copy()


def _carry_q(task) -> np.ndarray:
    """Requested post-pick carry pose, clipped to established soft/physical joint limits."""
    raw = _P(task).get("carry_urdf_deg", [0.0, 0.0, 5.0, 31.737, 0.0])
    q = np.radians(np.asarray(raw, dtype=np.float64)[:5])
    if q.shape != (5,):
        q = np.radians(np.array([0.0, 0.0, 5.0, 31.737, 0.0], dtype=np.float64))
    return task.ctx.kin.limits.clip(q)


def _pick_start_q(task) -> np.ndarray:
    """Optionally rotate S5 to a camera-safe pick baseline; other joints hold their current pose."""
    kin = task.ctx.kin
    q = kin.current_q.copy()
    A = task.ctx.cfg.section("approach")
    if not bool(A.get("rotate_to_pick_baseline", True)):
        return q
    roll_deg = float(_P(task).get("start_roll_deg", 80.0))
    if bool(A.get("limit_pick_roll", True)):
        lo = float(A.get("pick_roll_min_deg", -90.0))
        hi = float(A.get("pick_roll_max_deg", 90.0))
        if lo > hi:
            lo, hi = hi, lo
        roll_deg = float(np.clip(roll_deg, lo, hi))
    q[4] = np.radians(roll_deg)
    return kin.limits.clip(q)


def _add_recovery(task: Task):
    line_states(task, "RECOVER_LIFT", lambda t: (t.ctx.kin.get_tcp_pose() + np.array([0.0, 0.0, 0.05]), None, None),
                "RECOVER_HOME", "lift_speed_mps", "RECOVERY: LIFTING CLEAR", fail_tol_m=0.08)
    task.add(JointMoveState("RECOVER_HOME", lambda t: t.ctx.kin.scan_q.copy(), FAILED,
                            label="RECOVERY: BACK TO SCAN POSE"))
    task.add(FnState("SAFE_STOP", _safe_stop))
    task.recovery_state = "RECOVER_LIFT"


def _safe_stop(task, st, dt):
    why = task.failure or "unsafe condition"
    task.status_message = f"{why} - arm holding position. Check it, then press SCAN (V) / HOME (H)."
    print(f"[{task.name}] SAFE_STOP: {why}. No further motion commands from this task.")
    return FAILED


def _link_guard(task) -> Optional[str]:
    br = task.ctx.bridge
    if hasattr(br, "link_ok") and not br.link_ok(
            float(task.ctx.cfg.section("tracking").get("link_timeout_s", 1.5))):
        if task.current is not None and task.current.name != "SAFE_STOP":
            return task.safe_stop("ESP32 stopped acknowledging servo commands (USB / power / firmware?)")
    return None


def _add_v10_transit(task: Task, plan_key: str, next_state: str, direct: str, label: str, gripper_fn=None):
    """v10 route kept for movement_style angled / straight (and as the last resort when compiling fails)."""
    task.add(_Router("ROUTE_V10_" + direct, lambda t: _route_v10_transit(t, plan_key, "target", direct)))
    task.add(CartesianMoveState("RETREAT_UP", _retreat_goal, "ROUTE_AFTER_RETREAT", speed_key="lift_speed_mps",
                                fail_tol_m=0.03, label="CLIMBING TO SAFE HEIGHT"))
    task.add(_Router("ROUTE_AFTER_RETREAT", _after_retreat))
    task.add(JointMoveState("VIA", lambda t: t.bb["via"], "ROUTE_AFTER_VIA", label="VIA POINT (clearing table)"))
    task.add(_Router("ROUTE_AFTER_VIA", _after_via))
    task.add(JointMoveState(direct, lambda t: t.bb[plan_key].q_pre, next_state, gripper_fn=gripper_fn, label=label))


# ------------------------------------------------------------------------------------------------ PICK
class PickTask(Task):
    label = "PICK"
    HOLDING = ("LIFT_CHECK", "LIFT_CHECK_TICK", "LOOK_AGAIN", "LOOK_AGAIN_TICK", "VERIFY_GRASP_AGAIN",   # v12.15
               "LIFT_OBJECT", "LIFT_OBJECT_TICK", "ROUTE_VERIFY_VIEW", "VERIFY_VIEW", "VERIFY_VIEW_TICK",
               "VERIFY_GRASP", "GRASP_OK", "HOLD", "LOWER_TO_DROP", "LOWER_TO_DROP_TICK", "TO_NEUTRAL",
               "SET_PLACE_TARGET", "PLAN_PLACE", "MOVE_TO_PLACE", "MOVE_TO_PLACE_JOINT", "PLACE_OBJECT",
               "PLACE_OBJECT_TICK")
    EMPTY = ("DROP_RELEASE", "RETRACT_AFTER_DROP", "RETRACT_AFTER_DROP_TICK", "VERIFY_RELEASE", "RETURN_HOME",
             "RELEASE_MISSED", "RETRY_BACK_OFF", "RETRY_BACK_OFF_TICK", "PLACE_RELEASE", "PLACE_RETREAT",
             "PLACE_RETREAT_TICK", "VERIFY_RELEASE_PLACE")

    def __init__(self, ctx: RobotContext, target: ObjectTarget, visual: Optional[bool] = None):
        super().__init__(ctx, "PICK")
        self.log_transitions = True
        self.t_created = time.time()
        if visual is None:
            det = getattr(ctx.vision, "detector", None) if ctx.vision is not None else None
            visual = bool(det is not None and det.enabled and det.prompt and hasattr(ctx.vision, "targets"))
        self.bb.update(target=target, visual=visual, align_iters=0, reacquires=0, grasp_retries=0,
                       approach_aborts=0)
        P = ctx.cfg.section("pick")
        hold_s = float(P.get("hold_picked_duration_s", 3.0))
        mode = lambda t: t.bb["plan"].mode == "approach"          # noqa: E731
        plan = lambda t: t.bb["plan"]                             # noqa: E731
        e_pre = lambda t: plan(t).elev_pre if mode(t) else None   # noqa: E731
        e_g = lambda t: plan(t).elev_rad if mode(t) else None     # noqa: E731
        open_fn = lambda t: plan(t).open_us                       # noqa: E731

        self.add(VerifyTargetState("VERIFY_TARGET", "CHECK_REACHABILITY"), initial=True)
        self.add(PlanState("CHECK_REACHABILITY", "pick", "ORIENT_GRIPPER_FOR_PICK"))
        self.add(JointMoveState("ORIENT_GRIPPER_FOR_PICK", _pick_start_q, "MOVE_TO_PRE_GRASP",
                                min_duration=0.8, label="ROTATING S5 TO HORIZONTAL PICK ORIENTATION"))

        # transit: v11 compiled curve arriving along the sight line (v10 joint route for the per-tick styles)
        self.add(TrajectoryState("MOVE_TO_PRE_GRASP", build_transit, "ALIGN_WITH_OBJECT", gripper_fn=open_fn,
                                 label="CURVED APPROACH TO PRE-GRASP", fail_state="ROUTE_V10_MOVE_TO_PRE_GRASP_JOINT"))
        _add_v10_transit(self, "plan", "ALIGN_WITH_OBJECT", "MOVE_TO_PRE_GRASP_JOINT", "MOVING TO PRE-GRASP",
                         gripper_fn=open_fn)

        # look-then-move from the pre-grasp
        self.add(AlignState("ALIGN_WITH_OBJECT", "ROUTE_DESCEND", "REPLAN", "TARGET_LOST"))
        self.add(PlanState("REPLAN", "pick", "RE_AIM"))
        line_states(self, "RE_AIM", lambda t: (plan(t).tcp_pre, e_pre(t), plan(t).roll_vis), "ALIGN_WITH_OBJECT",
                    "descend_speed_mps", "RE-AIMING ON THE SIGHT LINE", q_goal_fn=lambda t: plan(t).q_pre,
                    check_clearance=True, gripper_fn=open_fn)
        self.add(_Router("TARGET_LOST", _counted(
            "reacquires", lambda t: _TP(t).get("max_reacquire", 1), "REACQUIRE",
            lambda t, n: f"target lost: not visible from the pre-grasp ({n} reacquire attempt(s))")))
        line_states(self, "REACQUIRE",
                    lambda t: (plan(t).tcp_pre - _descent_dir(plan(t)) * float(_TP(t).get("reacquire_back_m", 0.04))
                               + np.array([0.0, 0.0, 0.02]), e_pre(t), plan(t).roll_vis),
                    "ALIGN_WITH_OBJECT", "lift_speed_mps", "REACQUIRE: BACKING OFF TO LOOK AGAIN")
        self.add(_Router("ROUTE_DESCEND", _route_descend))

        # descent along the sight line with the camera-safe roll (closed loop), then the short final approach
        self.add(ServoDescendState("MOVE_TO_GRASP_SERVO", "ROUTE_FINAL", "APPROACH_ABORTED"))
        line_states(self, "MOVE_TO_GRASP_PATH",
                    lambda t: (plan(t).tcp_align if plan(t).tcp_align is not None else plan(t).tcp_grasp, e_g(t),
                               plan(t).roll_vis if plan(t).tcp_align is not None else plan(t).roll),
                    "ROUTE_FINAL", "descend_speed_mps", "DESCENDING ALONG THE SIGHT LINE",
                    q_goal_fn=lambda t: plan(t).q_align if plan(t).tcp_align is not None else plan(t).q_grasp,
                    monitor_fn=_approach_monitor, fail_tol_m=0.015)
        self.add(CurvedCartesianMoveState(
            "MOVE_TO_GRASP_CURVE", lambda t: (plan(t).tcp_grasp, e_g(t), plan(t).roll),
            "SETTLE_AT_GRASP", apex_z_m=0.015, speed_key="descend_speed_mps", label="CURVED DESCENT TO GRASP POINT",
            monitor_fn=_approach_monitor))
        self.add(_Router("ROUTE_FINAL", _route_final))
        line_states(self, "FINAL_APPROACH", lambda t: (plan(t).tcp_grasp, e_g(t), plan(t).roll), "SETTLE_AT_GRASP",
                    "descend_speed_mps", "FINAL APPROACH (wrist turns to the grasp roll)",
                    q_goal_fn=lambda t: plan(t).q_grasp, fail_tol_m=0.015)
        self.add(_Router("APPROACH_ABORTED", _counted(
            "approach_aborts", lambda t: _TP(t).get("max_approach_aborts", 1), "BACK_OFF",
            lambda t, n: "object kept moving during the approach")))
        line_states(self, "BACK_OFF", lambda t: (plan(t).tcp_pre, e_pre(t), plan(t).roll_vis), "ALIGN_WITH_OBJECT",
                    "lift_speed_mps", "BACKING OFF TO PRE-GRASP", q_goal_fn=lambda t: plan(t).q_pre)

        self.add(SettleState("SETTLE_AT_GRASP", "CAPTURE_GRASP_FRAME", label="SETTLING AT GRASP POSE"))
        self.add(FnState("CAPTURE_GRASP_FRAME", lambda t, st, dt: "GRASP_OBJECT",
                         enter=lambda t, st: _capture_grasp_object_offset(t)))
        vbl = bool(P.get("verify_before_lift", True))          # v12.15: check the grasp BEFORE the full lift
        self.add(GripperState("GRASP_OBJECT", lambda t: plan(t).close_us, "LIFT_CHECK" if vbl else "LIFT_OBJECT",
                              settle_s=float(P["grip_settle_s"]), label="GRASPING OBJECT"))
        if vbl:
            # short straight lift with the grasp orientation: the object (if held) leaves the table, so the camera
            # can tell "still on the table" from "in the gripper"; then look from the pre-grasp view pose
            line_states(self, "LIFT_CHECK",
                        lambda t: (plan(t).tcp_grasp + np.array([0.0, 0.0, float(_P(t).get("check_lift_m", 0.03))]),
                                   e_g(t), plan(t).roll),
                        "ROUTE_VERIFY_VIEW", "lift_speed_mps", "SHORT LIFT - CHECKING THE GRASP")
        # v11: lift with the approach angle FREE (a fixed wrist angle drives this arm into its stretched-elbow limit).
        # v12.6 lift assist: the lift instead ends at the planner's lowest-shoulder-load posture (S3/S4 unload S2),
        # both endpoints planner-verified; a failed compile still falls back to the verified joint move.
        lift_assist = bool(P.get("lift_torque_assist", True))
        e_lift = (lambda t: plan(t).elev_lift if (lift_assist and mode(t)) else None)       # noqa: E731
        line_states(self, "LIFT_OBJECT", lambda t: (plan(t).tcp_lift, e_lift(t),
                                                     plan(t).roll_vis if lift_assist and mode(t) else plan(t).roll),
                    "GRASP_OK" if vbl else "ROUTE_VERIFY_VIEW",
                    "lift_speed_mps", "PICKING UP OBJECT",
                    q_goal_fn=(lambda t: plan(t).q_lift) if lift_assist else None)
        self.add(_Router("ROUTE_VERIFY_VIEW", lambda t: "VERIFY_VIEW" if _visual(t) else "VERIFY_GRASP"))
        # v10.4: look at the pick spot from (above) the pre-grasp; v12: with the camera-safe roll again
        # (the pre-grasp pose is planner-verified: if the straight line is not possible the joint move goes there)
        line_states(self, "VERIFY_VIEW", lambda t: (plan(t).tcp_pre, e_pre(t), plan(t).roll_vis),
                    "VERIFY_GRASP", "lift_speed_mps", "MOVING TO LOOK AT THE PICK SPOT", q_goal_fn=lambda t: plan(t).q_pre)
        if vbl:
            # held -> only now the full lift; ambiguous -> one more look from higher before deciding
            self.add(VerifyGraspState("VERIFY_GRASP", "LIFT_OBJECT", "RELEASE_MISSED", unverified_state="LOOK_AGAIN"))
            line_states(self, "LOOK_AGAIN",
                        lambda t: (plan(t).tcp_pre + np.array([0.0, 0.0, float(_P(t).get("second_look_up_m", 0.04))]),
                                   e_pre(t), plan(t).roll_vis),
                        "VERIFY_GRASP_AGAIN", "lift_speed_mps", "LOOKING AGAIN FROM HIGHER")
            self.add(VerifyGraspState("VERIFY_GRASP_AGAIN", "LIFT_OBJECT", "RELEASE_MISSED"))
        else:
            self.add(VerifyGraspState("VERIFY_GRASP", "GRASP_OK", "RELEASE_MISSED"))
        self.add(GripperState("RELEASE_MISSED", lambda t: int(t.ctx.cfg["gripper_open_us"]), "GRASP_MISSED",
                              settle_s=0.2, label="GRASP MISSED - OPENING"))
        self.add(_Router("GRASP_MISSED", _counted(
            "grasp_retries", lambda t: _P(t).get("max_grasp_retries", 1), "RETRY_BACK_OFF",
            lambda t, n: f"grasp missed ({n + 1} attempt(s))")))
        line_states(self, "RETRY_BACK_OFF", lambda t: (plan(t).tcp_pre, e_pre(t), plan(t).roll_vis),
                    "ALIGN_WITH_OBJECT", "lift_speed_mps", "RETRY: BACK TO PRE-GRASP", q_goal_fn=lambda t: plan(t).q_pre)
        self.add(_Router("GRASP_OK", _route_after_grasp))

        # --- default: hold for a few seconds (watching that it stays held), then put it back down
        self.add(WaitState("HOLD", hold_s, "LOWER_TO_DROP", label=f"HOLDING '{target.label.upper()}'",
                           enter_fn=lambda t: t.bb.__setitem__("hold_ev", GraspEvidence(t, t.bb["target"].xy)),
                           monitor_fn=self._held_monitor))
        self.add(_Router("OBJECT_DROPPED", lambda t: t.fail("object dropped while holding (seen back on the table)")))
        line_states(self, "LOWER_TO_DROP", lambda t: (plan(t).tcp_grasp + np.array([0.0, 0.0, 0.008]), None,
                                                      plan(t).roll),
                    "DROP_RELEASE", "descend_speed_mps", "LOWERING OBJECT TO DROP", q_goal_fn=lambda t: plan(t).q_grasp)
        self.add(GripperState("DROP_RELEASE", lambda t: int(t.ctx.cfg["gripper_open_us"]), "RETRACT_AFTER_DROP",
                              settle_s=0.35, label="RELEASING OBJECT"))
        line_states(self, "RETRACT_AFTER_DROP", lambda t: (plan(t).tcp_pre, None, plan(t).roll_vis), "VERIFY_RELEASE",
                    "lift_speed_mps", "RETRACTING CLEAR OF OBJECT")
        self.add(VerifyReleaseState("VERIFY_RELEASE", "RETURN_HOME", lambda t: t.bb["target"].xy))

        # --- transport to a configured place point (pick.place_xy_m = [x, y] in metres)
        pp = lambda t: t.bb["place_plan"]                          # noqa: E731
        self.add(FnState("SET_PLACE_TARGET", self._set_place_target))
        self.add(PlanState("PLAN_PLACE", "place", "MOVE_TO_PLACE", target_key="place_target", plan_key="place_plan"))
        self.add(TrajectoryState("MOVE_TO_PLACE", lambda t: build_transit(t, "place_plan", "place_target"),
                                 "PLACE_OBJECT", label="TRANSPORTING TO PLACE POINT", fail_state="MOVE_TO_PLACE_JOINT"))
        self.add(JointMoveState("MOVE_TO_PLACE_JOINT", lambda t: pp(t).q_pre, "PLACE_OBJECT",
                                label="TRANSPORTING TO PLACE POINT"))
        line_states(self, "PLACE_OBJECT",
                    lambda t: (pp(t).tcp_grasp, pp(t).elev_rad if pp(t).mode == "approach" else None, pp(t).roll),
                    "PLACE_RELEASE", "descend_speed_mps", "LOWERING AT PLACE POINT",
                    q_goal_fn=lambda t: pp(t).q_grasp, target_key="place_target")
        self.add(GripperState("PLACE_RELEASE", lambda t: int(t.ctx.cfg["gripper_open_us"]), "PLACE_RETREAT",
                              settle_s=0.3, label="RELEASING AT PLACE POINT"))
        line_states(self, "PLACE_RETREAT", lambda t: (pp(t).tcp_pre, None, pp(t).roll), "VERIFY_RELEASE_PLACE",
                    "lift_speed_mps", "BACKING OFF", target_key="place_target")
        self.add(VerifyReleaseState("VERIFY_RELEASE_PLACE", "RETURN_HOME", lambda t: t.bb["place_target"].xy))

        self.add(JointMoveState("RETURN_HOME", _return_q, "COMPLETE", label="RETURNING"))
        self.add(FnState("COMPLETE", self._complete))

        # --- hold-to-place branch (auto_drop_after_hold = false)
        self.add(JointMoveState(
            "TO_NEUTRAL", _carry_q, "FINISH_HOLD",
            min_duration=float(P.get("carry_return_min_duration_s", 2.2)),
            label="SMOOTH CARRY RETURN (ELBOW/WRIST FIRST, SHOULDER LAST)",
            sequence_hint=str(P.get("carry_return_sequence", "tuck_first"))))
        self.add(FnState("FINISH_HOLD", self._finish_hold))
        _add_recovery(self)

    def fail(self, why: str) -> str:
        return super().fail(_with_load_hint(self, why))

    @staticmethod
    def _held_monitor(task) -> Optional[str]:
        ev = task.bb.get("hold_ev")
        if ev is not None and _visual(task) and ev.on_table():
            return "OBJECT_DROPPED"
        return None

    def update(self):
        guard = _link_guard(self)
        if guard is not None:
            self._goto(guard)
        name = self.current.name if self.current is not None else ""
        if name in self.HOLDING:
            self.ctx.kin.payload_kg = float(self.ctx.cfg.section("pick")["payload_kg"])
        elif name in self.EMPTY or (name.startswith("RECOVER") and self.ctx.held is None):
            self.ctx.kin.payload_kg = 0.0
        return super().update()

    @staticmethod
    def _set_place_target(task, st, dt):
        ctx = task.ctx
        tgt: ObjectTarget = task.bb["target"]
        xy = np.asarray(_P(task)["place_xy_m"], dtype=np.float64)[:2]
        task.bb["place_target"] = ObjectTarget(tgt.label, xy.copy(), float(tgt.table_z), tgt.height_m, tgt.width_m)
        ctx.held = HeldObject(tgt.label, tgt.height_m, tgt.width_m, int(ctx.kin.gripper_us))
        task.note(f"place point ({xy[0]*100:.1f},{xy[1]*100:.1f})cm")
        return "PLAN_PLACE"

    @staticmethod
    def _complete(task, st, dt):
        ctx = task.ctx
        tgt: ObjectTarget = task.bb["target"]
        ctx.held = None
        ctx.kin.payload_kg = 0.0
        took = time.time() - task.t_created
        summary = (f"COMPLETE: '{tgt.label}' picked at ({tgt.xy[0]*100:.1f},{tgt.xy[1]*100:.1f})cm"
                   f"{'' if 'place_target' not in task.bb else ' and placed at the configured point'} in {took:.0f}s | "
                   f"grasp: {task.bb.get('grasp_evidence', '-')} | release: {task.bb.get('release_evidence', '-')} | "
                   f"alignments {task.bb.get('align_iters', 0)}, reacquires {task.bb.get('reacquires', 0)}, "
                   f"grasp retries {task.bb.get('grasp_retries', 0)}")
        task.say(summary, log=True)
        if ctx.vision is not None and hasattr(ctx.vision, "targets"):
            ctx.vision.targets.clear()
        return SUCCEEDED

    @staticmethod
    def _finish_hold(task, st, dt):
        ctx = task.ctx
        plan: GraspPlan = task.bb["plan"]
        tgt: ObjectTarget = task.bb["target"]
        ctx.held = HeldObject(tgt.label, tgt.height_m, tgt.width_m, plan.close_us)
        task.say(f"HOLDING '{tgt.label}' (grasp: {task.bb.get('grasp_evidence', '-')}) - click inside the workspace "
                 f"to place it, [U] to release", log=True)
        return SUCCEEDED


# ------------------------------------------------------------------------------------------------ PLACE
class PlaceTask(Task):
    label = "PLACE"

    def __init__(self, ctx: RobotContext, xy: np.ndarray, table_z: float):
        super().__init__(ctx, "PLACE")
        self.log_transitions = True
        held = ctx.held
        self.bb["target"] = ObjectTarget(held.label if held else "object", np.asarray(xy, float)[:2].copy(),
                                         float(table_z), held.height_m if held else 0.03,
                                         held.width_m if held else None)
        det = getattr(ctx.vision, "detector", None) if ctx.vision is not None else None
        self.bb["visual"] = bool(det is not None and det.enabled and det.prompt and hasattr(ctx.vision, "targets"))
        plan = lambda t: t.bb["plan"]                                                         # noqa: E731
        e_g = lambda t: plan(t).elev_rad if plan(t).mode == "approach" else None              # noqa: E731
        self.add(PlanState("CHECK_REACHABILITY", "place", "TRANSIT"), initial=True)
        self.add(TrajectoryState("TRANSIT", build_transit, "DESCEND", label="CURVED MOVE TO PRE-PLACE",
                                 fail_state="ROUTE_V10_TRANSIT_JOINT"))
        _add_v10_transit(self, "plan", "DESCEND", "TRANSIT_JOINT", "MOVING TO PRE-PLACE")
        line_states(self, "DESCEND", lambda t: (plan(t).tcp_grasp, e_g(t), plan(t).roll), "RELEASE",
                    "descend_speed_mps", "LOWERING OBJECT", q_goal_fn=lambda t: plan(t).q_grasp, fail_tol_m=0.015)
        self.add(GripperState("RELEASE", lambda t: int(t.ctx.cfg["gripper_open_us"]), "RETREAT",
                              settle_s=0.3, label="RELEASING"))
        line_states(self, "RETREAT", lambda t: (plan(t).tcp_pre, None, plan(t).roll), "VERIFY_RELEASE",
                    "lift_speed_mps", "BACKING OFF")
        self.add(VerifyReleaseState("VERIFY_RELEASE", "TO_NEUTRAL", lambda t: t.bb["target"].xy))
        self.add(JointMoveState("TO_NEUTRAL", lambda t: t.ctx.kin.scan_q.copy(), "FINISH", label="RETURNING TO SCAN"))
        self.add(FnState("FINISH", self._finish))
        _add_recovery(self)

    def update(self):
        guard = _link_guard(self)
        if guard is not None:
            self._goto(guard)
        if self.current is not None and self.current.name in ("RETREAT", "RETREAT_TICK", "VERIFY_RELEASE",
                                                              "TO_NEUTRAL", "FINISH"):
            self.ctx.kin.payload_kg = 0.0
            self.ctx.held = None
        return super().update()

    @staticmethod
    def _finish(task, st, dt):
        task.ctx.held = None
        task.ctx.kin.payload_kg = 0.0
        task.say(f"PLACED - release {task.bb.get('release_evidence', '-')}", log=True)
        return SUCCEEDED


def target_from_detection(det: Detection, table_z: float, obj_h: float, force: bool = False) -> ObjectTarget:
    xy = det.xy_smooth if getattr(det, "xy_smooth", None) is not None else det.base_xyz[:2]
    target_height = getattr(det, "height_m", None)
    if target_height is None or not np.isfinite(float(target_height)):
        target_height = obj_h
    return ObjectTarget(det.label, np.asarray(xy, float).copy(), float(table_z), float(target_height), det.width_m,
                        None if det.long_axis_xy is None else det.long_axis_xy.copy(), det.grasp_px, det.t_frame,
                        width_trusted=bool(getattr(det, "width_trusted", False)),
                        track_id=int(getattr(det, "track_id", -1)), force=bool(force),
                        long_m=getattr(det, "long_m", None))
