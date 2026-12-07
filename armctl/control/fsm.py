"""
A small, explicit finite-state-machine framework (SMACH / FlexBE style, no ROS needed).

* `State`        - enter / update / exit hooks; `update` returns the NAME of the next state or None.
* `StateMachine` - runs states, times them, logs transitions, supports abort and terminal outcomes.
* `Task`         - a StateMachine with a user-facing status line and progress (drawn on the HUD).

All states are non-blocking: `update()` is called every control tick (~30-50 Hz) and must return quickly.
Long computations (grasp planning, path compilation) run in a worker thread and a state polls the future.

Two clocks per state (v10.2 / v11, merged in v12):
  `elapsed()`  wall time - timeouts, countdowns, holds
  `mt()`       motion time (= `motion_elapsed()`): advances by the real tick dt but never by more than
               `max_dt` per tick, so a stalled control loop PAUSES a trajectory instead of making it jump.
"""
from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Tuple

SUCCEEDED = "SUCCEEDED"
FAILED = "FAILED"
ABORTED = "ABORTED"
TERMINAL = (SUCCEEDED, FAILED, ABORTED)

# v10.2: the motion clock advances by at most this much per control tick. If the loop stalls (model loading,
# GC pause, PyBullet window drag ...) a trajectory now *pauses* instead of skipping ahead, so the servos never
# receive a big jump. Normal ticks (loop >= 10 fps) are unaffected.
MAX_MOTION_DT_S = 0.10
DEFAULT_MAX_TICK_DT = 0.05            # v11 default (configurable: motion.max_tick_dt_s)


class State:
    name: str = "STATE"

    # v10.3: wall-clock limit for this state (None = no limit). Exceeding it calls Task.fail("... timed out").
    timeout_s: Optional[float] = None

    def __init__(self, name: Optional[str] = None):
        if name:
            self.name = name
        self.t_enter = 0.0
        self.t_motion = 0.0

    def enter(self, task: "Task") -> None:
        pass

    def update(self, task: "Task", dt: float) -> Optional[str]:
        return None

    def exit(self, task: "Task") -> None:
        pass

    def elapsed(self) -> float:
        """Wall-clock time in this state (use for timeouts / holds)."""
        return time.time() - self.t_enter

    def motion_elapsed(self) -> float:
        """Stall-safe trajectory time (use to sample motion profiles)."""
        return self.t_motion

    def mt(self) -> float:
        """v11 name of motion_elapsed()."""
        return self.t_motion


class FnState(State):
    """Adapter so simple states can be written as lambdas / small functions."""

    def __init__(self, name: str, update: Callable[["Task", "FnState", float], Optional[str]],
                 enter: Optional[Callable[["Task", "FnState"], None]] = None,
                 exit: Optional[Callable[["Task", "FnState"], None]] = None):
        super().__init__(name)
        self._update, self._enter, self._exit = update, enter, exit

    def enter(self, task):
        if self._enter:
            self._enter(task, self)

    def update(self, task, dt):
        return self._update(task, self, dt)

    def exit(self, task):
        if self._exit:
            self._exit(task, self)


class StateMachine:
    def __init__(self, name: str):
        self.name = name
        self.states: Dict[str, State] = {}
        self.initial: Optional[str] = None
        self.current: Optional[State] = None
        self.outcome: Optional[str] = None
        self.history: List[Tuple[float, str, str, str]] = []
        self._last_t = time.time()
        self.on_transition: Optional[Callable[[str, str, str], None]] = None
        self.log_transitions = False          # v10.3: print every transition with its reason and duration
        self._next_reason = ""
        self.max_dt = DEFAULT_MAX_TICK_DT     # motion-clock cap per tick (v11)
        self.stalls = 0                       # ticks where the loop was slower than max_dt (diagnostics)

    def add(self, state: State, initial: bool = False) -> State:
        self.states[state.name] = state
        if initial or self.initial is None:
            self.initial = state.name
        return state

    @property
    def state_name(self) -> str:
        if self.outcome:
            return self.outcome
        return self.current.name if self.current else "-"

    @property
    def running(self) -> bool:
        return self.current is not None and self.outcome is None

    def start(self):
        self.outcome = None
        self._last_t = time.time()      # a task built long before start() must not see a huge first dt
        self._goto(self.initial, "start")

    def note(self, reason: str) -> None:
        """Reason attached to the NEXT transition (shown in the log and on the HUD)."""
        self._next_reason = reason

    def _goto(self, name: str, reason: str = ""):
        prev = self.current.name if self.current else "-"
        reason = reason or self._next_reason or ("done" if name not in TERMINAL else name.lower())
        self._next_reason = ""
        if self.log_transitions:
            spent = f" after {self.current.elapsed():.1f}s" if self.current is not None else ""
            print(f"[{self.name}] {prev} -> {name}  ({reason}){spent}")
        if self.current is not None:
            self.current.exit(self)
        if name in TERMINAL:
            self.current = None
            self.outcome = name
        else:
            if name not in self.states:
                raise KeyError(f"[FSM {self.name}] unknown state '{name}'")
            self.current = self.states[name]
            self.current.t_enter = time.time()
            self.current.t_motion = 0.0
        self.history.append((time.time(), prev, name, reason))
        if self.on_transition:
            self.on_transition(prev, name, reason)
        if self.current is not None:
            self.current.enter(self)

    def update(self) -> Optional[str]:
        now = time.time()
        dt, self._last_t = now - self._last_t, now
        if not self.running:
            return self.outcome
        dt_m = min(max(dt, 0.0), self.max_dt)
        if dt > self.max_dt * 1.5:
            self.stalls += 1
        self.current.t_motion += dt_m
        to = getattr(self.current, "timeout_s", None)
        # v12: motion states measure their timeout on the MOTION clock - a slow loop (e.g. CPU-only YOLOE in the
        # same process) slows a trajectory down on purpose (no jumps) and must not make it "time out"
        clock = self.current.t_motion if getattr(self.current, "timeout_clock", "wall") == "motion" \
            else self.current.elapsed()
        if to is not None and clock > to and hasattr(self, "fail"):
            nxt = self.fail(f"{self.current.name} timed out after {to:.1f}s")
        else:
            nxt = self.current.update(self, dt_m)
        # allow chains of instantaneous transitions, bounded to avoid infinite loops
        hops = 0
        while nxt is not None and hops < 8:
            self._goto(nxt)
            if not self.running:
                break
            nxt = self.current.update(self, 0.0)
            hops += 1
        return self.outcome

    def abort(self, reason: str = "aborted"):
        if self.running:
            self._goto(ABORTED, reason)


class Task(StateMachine):
    """A StateMachine with a status line, a progress value and a shared blackboard."""

    label = "TASK"

    def __init__(self, ctx, name: Optional[str] = None):
        super().__init__(name or self.label)
        self.ctx = ctx
        self.status_message = "READY"
        self.progress: Optional[float] = None
        self.failure: Optional[str] = None
        self.bb: Dict[str, object] = {}
        self.recovery_state: Optional[str] = None   # where to go on failure once the arm has moved
        try:
            self.max_dt = float(ctx.cfg.section("motion").get("max_tick_dt_s", DEFAULT_MAX_TICK_DT))
        except Exception:
            self.max_dt = DEFAULT_MAX_TICK_DT

    def fail(self, why: str) -> str:
        """
        First failure after the arm has moved -> the recovery sequence (lift clear, back to scan).
        A failure DURING recovery (or a task without recovery but with SAFE_STOP) -> SAFE_STOP: no further motion.
        """
        first = self.failure is None
        self.failure = self.failure or why
        self.status_message = f"FAILED: {why}"
        print(f"[{self.name}] FAILED: {why}")
        self.note(f"failure: {why}")
        cur = self.current.name if self.current is not None else None
        if first and self.recovery_state and self.recovery_state in self.states and cur != self.recovery_state:
            return self.recovery_state
        if not first and "SAFE_STOP" in self.states and cur != "SAFE_STOP":
            return "SAFE_STOP"
        return FAILED

    def _goto(self, name: str, reason: str = ""):
        super()._goto(name, reason)
        m = getattr(self.ctx, "motion", None)
        if m is not None and hasattr(m, "tag"):
            m.tag = f"{self.name}:{self.state_name}"        # names big joint steps in the motion log

    def safe_stop(self, why: str) -> str:
        """Unsafe / unrecoverable condition: stop all motion now (no recovery moves)."""
        self.failure = f"SAFE_STOP: {why}"
        self.note(f"SAFE_STOP: {why}")
        return "SAFE_STOP" if "SAFE_STOP" in self.states else FAILED

    def say(self, msg: str, log: bool = False):
        self.status_message = msg
        if log:
            print(f"[{self.name}] {msg}")
