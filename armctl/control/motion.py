"""
Motion layer: the single place that turns joint targets into servo pulses, plus reusable FSM motion states.

Includes:
  * JointMoveState           - min-jerk, velocity-limited, torque-aware sequenced joint move       (MoveJ)
  * TrajectoryState          - v11: runs a pre-compiled joint spline (Cartesian line / arc / curve compiled
                               in a worker thread, so the control loop never waits for IK)         (MoveL / MoveC)
  * CartesianMoveState       - straight-line TCP move with per-tick IK (v10, kept as the FALLBACK only)
  * CurvedCartesianMoveState - per-tick IK Bezier arc (v10, kept as a fallback only)
  * GripperState             - smooth gripper ramp + settle time
  * SettleState              - wait until the commanded pose has been still for SETTLE_S (v10.3)
  * WaitState                - timed pause with optional monitor (v10.3)

v12 (merge of v10.4 + v11):
  * every motion state samples its trajectory with the lag-robust motion clock (`State.mt()`)
  * every motion state has a timeout (2 x planned duration + 3 s) and an optional `monitor_fn(task)` that may
    interrupt the move (target moved / lost) - the arm then simply holds its last commanded pose
  * MotionCommander measures the joint step of every tick and warns when one is unusually large, naming the
    state that produced it (this is how the v10.4 "PyBullet jumping" was found: 30-35 deg in one tick from the
    per-tick IK of the curved transit switching IK branches)
"""
from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Optional, Set, Tuple

import numpy as np

from ..config import ArmConfig
from ..kinematics.engine import SHOULDER, KinematicsEngine
from ..kinematics.trajectory import (CartesianSegment, JointSplineTrajectory, JointTrajectory,
                                     compile_cartesian_path, min_jerk, min_jerk_duration, plan_joint_move)
from .fsm import State, Task


@dataclass
class LiveParams:
    z_floor: float = 0.015
    z_offset: float = 0.020
    speed: float = 0.75
    lock_table_z: bool = True
    object_height: float = 0.03
    pick_z_trim: float = 0.0


@dataclass
class HeldObject:
    label: str
    height_m: float
    width_m: Optional[float]
    grip_us: int


@dataclass
class RobotContext:
    cfg: ArmConfig
    kin: KinematicsEngine
    vision: object
    bridge: object
    motion: "MotionCommander"
    planner: object
    params: LiveParams = field(default_factory=LiveParams)
    executor: ThreadPoolExecutor = field(default_factory=lambda: ThreadPoolExecutor(max_workers=1))
    visited_ids: Set[int] = field(default_factory=set)
    held: Optional[HeldObject] = None


class MotionCommander:
    def __init__(self, kin: KinematicsEngine, bridge, cfg: ArmConfig):
        self.kin = kin
        self.bridge = bridge
        self.cfg = cfg
        self._t_last_apply = time.time()
        self.tag = "-"                       # which task/state is commanding (set by Task._goto)
        self.last_step_deg = 0.0
        self.max_step_deg = 0.0              # largest single-tick joint step since reset_stats()
        self.max_step_tag = "-"
        self.big_steps = 0

    def reset_stats(self):
        self.max_step_deg, self.max_step_tag, self.big_steps = 0.0, "-", 0

    def apply_q(self, q_cmd: np.ndarray, force: bool = False, move_time_ms: int = 40):
        # soft limits, but a joint that STARTS outside them (e.g. the firmware boot pose at 1500 us is 5 deg below
        # the elbow/wrist soft limit) may only move back toward the inside: no snap at start-up (v11)
        cur = self.kin.current_q
        lo = np.minimum(self.kin.limits.lo, cur)
        hi = np.maximum(self.kin.limits.hi, cur)
        q = np.clip(np.asarray(q_cmd, dtype=np.float64), lo, hi)
        now = time.time()
        # The safety clamp is per joint. A previous global 4-degree minimum step could exceed the S2 speed limit
        # during short control ticks and appear as a physical twitch on the MG996R. Never invent elapsed time.
        dt = min(max(now - self._t_last_apply, 0.0), 0.05)
        self._t_last_apply = now
        dq = q - self.kin.current_q
        per_joint_limit = np.minimum(self.vmax(), np.radians(float(self.cfg.get("safety_max_speed_dps", 360.0))))
        max_step = per_joint_limit * dt
        applied_dq = np.clip(dq, -max_step, max_step)
        q = self.kin.current_q + applied_dq
        worst = float(np.max(np.abs(applied_dq)))
        step = float(np.degrees(worst))
        self.last_step_deg = step
        if step > self.max_step_deg:
            self.max_step_deg, self.max_step_tag = step, self.tag
        # a JUMP = a joint moving faster than its own speed limit allows for the time since the last command
        # (a big step after a slow tick is fine - that is the motion clock catching up within the limits)
        warn = float(self.cfg.section("motion").get("warn_step_deg", 6.0))
        denom = np.maximum(per_joint_limit * max(dt, 1e-6), 1e-9)
        ratio = float(np.max(np.abs(applied_dq) / denom)) if dt > 1e-6 else 0.0
        self.last_ratio = ratio
        if step > warn and ratio > 1.6:
            self.big_steps += 1
            if self.big_steps <= 20:
                print(f"[MOTION WARNING] {step:.1f} deg joint step in one tick ({self.tag}) = {ratio:.1f}x the joint "
                      f"speed limit")
        self.kin.current_q = np.asarray(q, dtype=np.float64).copy()
        self.kin.sync_pybullet(self.kin.current_q)
        self.kin.last_sent_us = self.kin.urdf_rad_to_us(self.kin.current_q)
        self.bridge.send_us(self.kin.last_sent_us, move_time_ms=move_time_ms, force=force)

    def hold(self):
        """Re-send the current pose (keeps the serial link alive while a path is being compiled)."""
        self.apply_q(self.kin.current_q)

    def set_gripper(self, us: float, force: bool = False):
        self.kin.gripper_us = int(np.clip(us, self.cfg["min_us"][5], self.cfg["max_us"][5]))
        self.apply_q(self.kin.current_q, force=force)

    # ------------------------------------------------------------------ planning helpers
    def vmax(self) -> np.ndarray:
        v = np.asarray(self.cfg["max_joint_speed_dps"], dtype=np.float64).copy()
        v[SHOULDER] = min(v[SHOULDER], 12.0)  # hard ceiling even with older config
        return np.radians(v)

    def amax(self) -> np.ndarray:
        a = np.asarray(self.cfg["max_joint_accel_dps2"], dtype=np.float64).copy()
        a[SHOULDER] = min(a[SHOULDER], 25.0)
        return np.radians(a)

    def plan_joint(self, q_goal: np.ndarray, speed: float, min_duration: float = 0.35,
                   q_start: Optional[np.ndarray] = None, sequencing: bool = True,
                   sequence_hint: Optional[str] = None) -> JointTrajectory:
        relief = self.cfg.section("shoulder_relief")
        q0 = self.kin.current_q.copy() if q_start is None else np.asarray(q_start, dtype=np.float64).copy()
        q1 = self.kin.limits.clip(q_goal)
        fn = (lambda q: float(self.kin.gravity_torques(q)[SHOULDER])) \
            if sequencing and relief.get("enabled", True) and relief.get("torque_aware_sequencing", True) else None
        return plan_joint_move(q0, q1, self.vmax(), self.amax(), speed, min_duration, fn,
                                sequence_hint=sequence_hint)

    def compile_path(self, path, orient_fn, q_start: np.ndarray, speed_mps: float, speed_scale: float,
                     accel_mps2: Optional[float] = None, clearance_fn=None, label: str = "path",
                     min_duration: float = 0.4, q_goal: Optional[np.ndarray] = None,
                     max_err: Optional[float] = None) -> Tuple[Optional[JointSplineTrajectory], str]:
        M = self.cfg.section("motion")
        acc = float(M.get("cart_accel_mps2", 0.30)) if accel_mps2 is None else float(accel_mps2)
        tol = float(M.get("path_max_err_m", 0.006)) if max_err is None else float(max_err)
        return compile_cartesian_path(
            self.kin, path, orient_fn, q_start, float(speed_mps), acc, self.vmax(), speed_scale,
            sample_dt=float(M.get("path_sample_dt_s", 0.04)), max_err=tol,
            min_duration=min_duration, clearance_fn=clearance_fn, label=label, q_goal=q_goal)


def _settled_on(ctx, q_target: np.ndarray, t_over: float) -> bool:
    err = float(np.max(np.abs(ctx.kin.current_q - q_target)))
    return err <= np.radians(0.3)  # timeout must fail rather than report a missed target as reached


def _monitor(state, task) -> Optional[str]:
    fn = getattr(state, "monitor_fn", None)
    return fn(task) if fn is not None else None


class JointMoveState(State):
    timeout_clock = "motion"         # v12: timeout on the motion clock (see fsm.StateMachine.update)

    def __init__(self, name: str, goal_fn: Callable[[Task], np.ndarray], next_state: str,
                 min_duration: float = 0.35, gripper_fn: Optional[Callable[[Task], int]] = None,
                 label: Optional[str] = None, monitor_fn: Optional[Callable[[Task], Optional[str]]] = None,
                 sequence_hint: Optional[str] = None):
        super().__init__(name)
        self.goal_fn, self.next_state = goal_fn, next_state
        self.min_duration, self.gripper_fn, self.label = min_duration, gripper_fn, label
        self.monitor_fn = monitor_fn
        self.sequence_hint = sequence_hint
        self.traj: Optional[JointTrajectory] = None

    def enter(self, task):
        ctx = task.ctx
        self.traj = ctx.motion.plan_joint(self.goal_fn(task), ctx.params.speed, self.min_duration,
                                          sequence_hint=self.sequence_hint)
        self.g0 = ctx.kin.gripper_us
        self.g1 = self.gripper_fn(task) if self.gripper_fn else self.g0
        seq = "" if self.traj.label == "sync" else f" [{self.traj.label}]"
        self.timeout_s = 2.0 * self.traj.duration + 3.0
        task.say(f"{self.label or self.name}{seq} ({self.traj.duration:.1f}s)")

    def update(self, task, dt):
        ctx = task.ctx
        stop = _monitor(self, task)
        if stop:
            return stop
        t = self.mt()
        q = self.traj.sample(t)
        a = min(1.0, t / max(self.traj.duration, 1e-6))
        ctx.kin.gripper_us = int(round(self.g0 + min_jerk(a) * (self.g1 - self.g0)))
        done = self.traj.done(t)
        ctx.motion.apply_q(q, force=done)
        task.progress = a
        if done and not _settled_on(ctx, self.traj.q1, t - self.traj.duration):
            return None
        return self.next_state if done else None


class TrajectoryState(State):
    """
    Executes a joint trajectory produced by `build_fn(task) -> (traj | None, message)`.

    * `async_build=True` runs build_fn in the worker thread; the arm holds still meanwhile (no loop stall)
    * if build_fn fails and `fallback_fn(task) -> q_goal` is given, a plain joint move to that goal is used
    * if the trajectory does not start exactly where the arm is, a short joint blend is prepended
    * `monitor_fn(task)` (v12) may interrupt the move; the arm holds its last commanded pose
    """

    timeout_clock = "motion"         # v12: timeout on the motion clock (see fsm.StateMachine.update)

    def __init__(self, name: str, build_fn: Callable[[Task], Tuple[Optional[object], str]], next_state: str,
                 gripper_fn: Optional[Callable[[Task], int]] = None, label: Optional[str] = None,
                 async_build: bool = True, fallback_fn: Optional[Callable[[Task], np.ndarray]] = None,
                 fail_state: Optional[str] = None, monitor_fn: Optional[Callable[[Task], Optional[str]]] = None):
        super().__init__(name)
        self.build_fn, self.next_state = build_fn, next_state
        self.gripper_fn, self.label = gripper_fn, label
        self.async_build, self.fallback_fn, self.fail_state = async_build, fallback_fn, fail_state
        self.monitor_fn = monitor_fn
        self.traj = None
        self.future: Optional[Future] = None

    def enter(self, task):
        ctx = task.ctx
        self.traj, self.future, self.t0 = None, None, 0.0
        self.g0 = ctx.kin.gripper_us
        self.g1 = self.g0
        self.timeout_s = 20.0                    # covers path compilation; reset once the trajectory is known
        if self.async_build:
            self.future = ctx.executor.submit(self._safe_build, task)
            task.say(f"{self.label or self.name}: planning path ...")
        else:
            self._start(task, *self._safe_build(task))

    def _safe_build(self, task):
        try:
            res = self.build_fn(task)
            return res if isinstance(res, tuple) else (res, "ok")
        except Exception as e:
            import traceback
            traceback.print_exc()
            return None, f"path build error: {e}"

    def _start(self, task, traj, msg):
        ctx = task.ctx
        if traj is None:
            q_fb = self.fallback_fn(task) if self.fallback_fn is not None else None
            if q_fb is not None:
                print(f"[{task.name}] {self.name}: {msg} -> joint-space fallback")
                traj = ctx.motion.plan_joint(q_fb, ctx.params.speed, sequencing=False)
                msg = "joint fallback"
            else:
                self._fail_msg = msg
                print(f"[{task.name}] {self.name}: {msg}")
                return False
        q_now = ctx.kin.current_q.copy()
        gap = float(np.max(np.abs(np.asarray(traj.q0) - q_now)))
        if gap > np.radians(1.0):
            # prepend a short smooth blend from where the arm really is
            dur = max(0.2, max(min_jerk_duration(float(d), float(v), float(a)) for d, v, a in
                               zip(np.asarray(traj.q0) - q_now, ctx.motion.vmax() * ctx.params.speed,
                                   ctx.motion.amax() * ctx.params.speed ** 2)))
            if isinstance(traj, JointSplineTrajectory):
                ts = np.concatenate([[0.0], dur + np.asarray(traj.t)])
                qs = np.vstack([q_now, traj.q])
                traj = JointSplineTrajectory(ts, qs, traj.label + "+blend", path_pts=traj.path_pts)
            else:
                traj = ctx.motion.plan_joint(traj.q1, ctx.params.speed)
        self.traj = traj
        self.t0 = self.mt()
        self.timeout_s = self.t_motion + 2.0 * traj.duration + 3.0
        self.g1 = self.gripper_fn(task) if self.gripper_fn else self.g0
        pts = getattr(traj, "path_pts", None)
        if pts is not None and len(pts) > 1:
            idx = np.linspace(0, len(pts) - 1, min(len(pts), 24)).astype(int)
            ctx.kin.draw_debug_target([pts[i] for i in idx], (0.2, 0.6, 1.0))
        task.say(f"{self.label or self.name} [{traj.label}] ({traj.duration:.1f}s)")
        return True

    def update(self, task, dt):
        ctx = task.ctx
        if self.traj is None:
            if self.future is not None:
                if not self.future.done():
                    ctx.motion.hold()
                    task.progress = None
                    return None
                traj, msg = self.future.result()
                self.future = None
                if not self._start(task, traj, msg):
                    if self.fail_state:          # graceful fallback state (e.g. per-tick Cartesian move)
                        return self.fail_state
                    return task.fail(f"{self.name}: {getattr(self, '_fail_msg', msg)}")
            else:
                if self.fail_state:
                    return self.fail_state
                return task.fail(f"{self.name}: {getattr(self, '_fail_msg', 'no trajectory')}")
        stop = _monitor(self, task)
        if stop:
            return stop
        t = self.mt() - self.t0
        q = self.traj.sample(t)
        a = min(1.0, t / max(self.traj.duration, 1e-6))
        ctx.kin.gripper_us = int(round(self.g0 + min_jerk(a) * (self.g1 - self.g0)))
        done = self.traj.done(t)
        ctx.motion.apply_q(q, force=done)
        task.progress = a
        if done and not _settled_on(ctx, self.traj.q1, t - self.traj.duration):
            return None
        return self.next_state if done else None


class CartesianMoveState(State):
    """v10 per-tick straight line. v12: fallback only (compiled TrajectoryState is the default)."""

    timeout_clock = "motion"         # v12: timeout on the motion clock (see fsm.StateMachine.update)

    def __init__(self, name: str, goal_fn, next_state: str, speed_key: str = "descend_speed_mps",
                 fail_tol_m: float = 0.015, label: Optional[str] = None,
                 monitor_fn: Optional[Callable[[Task], Optional[str]]] = None):
        super().__init__(name)
        self.goal_fn, self.next_state = goal_fn, next_state
        self.speed_key, self.fail_tol, self.label = speed_key, fail_tol_m, label
        self.monitor_fn = monitor_fn

    def enter(self, task):
        ctx = task.ctx
        kin = ctx.kin
        p1, e1, r1 = self.goal_fn(task)
        self.p1 = np.asarray(p1, dtype=np.float64)
        self.e0 = kin.approach_elevation(kin.current_q)
        self.e1 = None if e1 is None else float(e1)
        self.r0 = float(kin.current_q[4])
        self.r1 = self.r0 if r1 is None else float(r1)
        speed = float(ctx.cfg.section("pick").get(self.speed_key, 0.055))
        self.seg = CartesianSegment.plan(kin.get_tcp_pose(), self.p1, speed, ctx.params.speed)
        self.worst = 0.0
        self.timeout_s = 2.0 * self.seg.duration + 3.0
        task.say(f"{self.label or self.name} ({self.seg.duration:.1f}s)")

    def update(self, task, dt):
        ctx = task.ctx
        kin = ctx.kin
        t = self.mt()
        a = min(1.0, t / max(self.seg.duration, 1e-6))
        s = min_jerk(a)
        p = self.seg.sample(t)
        roll = self.r0 + s * (self.r1 - self.r0)
        if self.e1 is None:
            # v12: pure DLS tracking (no null-space drift) keeps consecutive solutions continuous
            q, err = kin.solve_ik_track(p, kin.current_q, roll)
        else:
            elev = self.e0 + s * (self.e1 - self.e0)
            q, err, _ = kin.solve_ik_approach(p, elev, roll, q_seed=kin.current_q, iters=12)
            # v12: a solution on another IK branch (big joint change for a small TCP step) is never taken -
            # position-only DLS from the current joints keeps the motion continuous
            if err > self.fail_tol or bool(np.any(np.abs(q - kin.current_q)[:4] > self._max_step(ctx, dt)[:4])):
                q, err = kin.solve_ik_track(p, kin.current_q, roll)
        lim_q = self._max_step(ctx, dt)
        q_c = kin.current_q + np.clip(q - kin.current_q, -lim_q, lim_q)
        lagging = bool(np.any(np.abs(q - q_c) > 1e-4))
        q = q_c
        self.worst = max(self.worst, err)
        if err > self.fail_tol:
            return task.fail(f"{self.name}: IK tracking error {err*1000:.0f}mm (target out of reach?)")
        stop = _monitor(self, task)
        if stop:
            return stop
        done = self.seg.done(t) and not lagging
        ctx.motion.apply_q(q, force=done)
        task.progress = a
        return self.next_state if done else None


def _max_step_rad(ctx, dt: float) -> np.ndarray:
    """Largest joint change one tick may command (joint speed limits x speed slider, with margin)."""
    return ctx.motion.vmax() * max(ctx.params.speed, 0.1) * max(float(dt), 0.02) * 1.5


CartesianMoveState._max_step = staticmethod(_max_step_rad)


class CurvedCartesianMoveState(State):
    """
    v10 per-tick quadratic Bezier arc in task space (fallback only in v12):
      B(s) = (1-s)^2 * p0 + 2(1-s)s * p_ctrl + s^2 * p1
    """
    timeout_clock = "motion"         # v12: timeout on the motion clock (see fsm.StateMachine.update)

    def __init__(self, name: str, goal_fn, next_state: str, apex_z_m: float = 0.04,
                 speed_key: str = "lift_speed_mps", fail_tol_m: float = 0.025,
                 gripper_fn: Optional[Callable[[Task], int]] = None, label: Optional[str] = None,
                 monitor_fn: Optional[Callable[[Task], Optional[str]]] = None):
        super().__init__(name)
        self.goal_fn = goal_fn
        self.next_state = next_state
        self.apex_z_m = apex_z_m
        self.speed_key = speed_key
        self.fail_tol = fail_tol_m
        self.gripper_fn = gripper_fn
        self.label = label
        self.monitor_fn = monitor_fn

    def enter(self, task):
        ctx = task.ctx
        kin = ctx.kin
        p1, e1, r1 = self.goal_fn(task)
        self.p0 = kin.get_tcp_pose().copy()
        self.p1 = np.asarray(p1, dtype=np.float64).copy()
        mid = 0.5 * (self.p0 + self.p1)
        mid[2] = max(self.p0[2], self.p1[2]) + float(self.apex_z_m)
        self.p_ctrl = mid
        self.e0 = kin.approach_elevation(kin.current_q)
        self.e1 = None if e1 is None else float(e1)
        self.r0 = float(kin.current_q[4])
        self.r1 = self.r0 if r1 is None else float(r1)
        self.g0 = kin.gripper_us
        self.g1 = self.gripper_fn(task) if self.gripper_fn else self.g0
        arc_len = float(np.linalg.norm(self.p_ctrl - self.p0) + np.linalg.norm(self.p1 - self.p_ctrl))
        speed = float(ctx.cfg.section("pick").get(self.speed_key, 0.065)) * max(ctx.params.speed, 0.1)
        self.duration = max(0.55, 1.875 * arc_len / max(speed, 1e-3))
        self.timeout_s = 2.0 * self.duration + 3.0
        task.say(f"{self.label or self.name} [CURVED ARC] ({self.duration:.1f}s)")

    def update(self, task, dt):
        ctx = task.ctx
        kin = ctx.kin
        t = self.mt()
        a = min(1.0, t / max(self.duration, 1e-6))
        s = min_jerk(a)
        u = 1.0 - s
        p = (u * u) * self.p0 + (2.0 * u * s) * self.p_ctrl + (s * s) * self.p1
        roll = self.r0 + s * (self.r1 - self.r0)
        kin.gripper_us = int(round(self.g0 + s * (self.g1 - self.g0)))
        if self.e1 is None:
            q, err = kin.solve_ik_track(p, kin.current_q, roll)
        else:
            elev = self.e0 + s * (self.e1 - self.e0)
            q, err, _ = kin.solve_ik_approach(p, elev, roll, q_seed=kin.current_q, iters=14)
            if err > self.fail_tol or bool(np.any(np.abs(q - kin.current_q)[:4] > _max_step_rad(ctx, dt)[:4])):
                q, err = kin.solve_ik_track(p, kin.current_q, roll)      # v12: never switch IK branch mid-move
        lim_q = _max_step_rad(ctx, dt)
        q_c = kin.current_q + np.clip(q - kin.current_q, -lim_q, lim_q)
        lagging = bool(np.any(np.abs(q - q_c) > 1e-4))
        q = q_c
        if err > self.fail_tol * 1.5:
            return task.fail(f"{self.name}: curve IK residual {err*1000:.0f}mm")
        stop = _monitor(self, task)
        if stop:
            return stop
        done = t >= self.duration and not lagging
        ctx.motion.apply_q(q, force=done)
        task.progress = a
        return self.next_state if done else None


class GripperState(State):
    def __init__(self, name: str, us_fn: Callable[[Task], int], next_state: str,
                 settle_s: float = 0.3, label: Optional[str] = None):
        super().__init__(name)
        self.us_fn, self.next_state, self.settle_s, self.label = us_fn, next_state, settle_s, label

    def enter(self, task):
        ctx = task.ctx
        self.g0 = ctx.kin.gripper_us
        self.g1 = int(self.us_fn(task))
        self.ramp = float(ctx.cfg.get("gripper_ramp_s", 0.6)) * min(1.0, abs(self.g1 - self.g0) / 400.0 + 0.2)
        self.timeout_s = 2.0 * (self.ramp + self.settle_s) + 2.0
        task.say(f"{self.label or self.name} ({self.g0}->{self.g1}us)")
        if getattr(task, "log_transitions", False):
            print(f"[{task.name}] gripper command {self.g0} -> {self.g1} us over {self.ramp:.2f}s + "
                  f"{self.settle_s:.2f}s settle (no position feedback from the MG996R)")

    def update(self, task, dt):
        ctx = task.ctx
        t = self.mt()
        a = min(1.0, t / max(self.ramp, 1e-6))
        ctx.kin.gripper_us = int(round(self.g0 + min_jerk(a) * (self.g1 - self.g0)))
        ctx.motion.apply_q(ctx.kin.current_q, force=(a >= 1.0))
        task.progress = min(1.0, t / (self.ramp + self.settle_s))
        return self.next_state if t >= self.ramp + self.settle_s else None


class SettleState(State):
    """
    v10.3: wait until the commanded pose has been constant for SETTLE_S (kin.is_settled()). The MG996R gives no
    position feedback, so 'the servos have had time to get there' is the best available completion check.
    """
    def __init__(self, name: str, next_state: str, timeout_s: float = 3.0, label: Optional[str] = None):
        super().__init__(name)
        self.next_state, self.label = next_state, label
        self.timeout_s = timeout_s

    def enter(self, task):
        task.say(self.label or f"{self.name}: waiting for the servos to settle")

    def update(self, task, dt):
        task.ctx.motion.hold()
        return self.next_state if task.ctx.kin.is_settled() else None


class WaitState(State):
    def __init__(self, name: str, seconds: float, next_state: str, label: Optional[str] = None,
                 monitor_fn: Optional[Callable[[Task], Optional[str]]] = None, enter_fn=None):
        super().__init__(name)
        self.seconds, self.next_state, self.label = seconds, next_state, label
        self.monitor_fn, self.enter_fn = monitor_fn, enter_fn

    def enter(self, task):
        task.say(self.label or self.name)
        if self.enter_fn is not None:
            self.enter_fn(task)

    def update(self, task, dt):
        stop = _monitor(self, task)
        if stop:
            return stop
        el = self.elapsed()
        rem = max(0.0, self.seconds - el)
        task.progress = min(1.0, el / max(self.seconds, 1e-6))
        if self.label:
            task.say(f"{self.label} ({rem:.1f}s remaining)")
        return self.next_state if el >= self.seconds else None
