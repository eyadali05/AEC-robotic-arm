"""
v12.14 linear rail (P1) - host side of the NEMA17 / AccelStepper axis on the arm's ESP32-S3.

The rail shares the serial link with the servos (`ESP32ServoBridge`). Its commands are namespaced ("RAIL ...")
and its replies start with "RAIL:", so the servo protocol ("P:", "PING", "GET", ACK/NAK) is untouched; the
bridge hands every "RAIL:" line to `RailController.on_line()`.

Trust model - nothing here assumes that a commanded move happened:
  * the position used everywhere is the ESP32-REPORTED step count (RAIL:STAT), never the commanded target
  * a move is DONE only when a status line received after the command says: not running, current == target ==
    the requested target, no fault
  * the rail starts NOT HOMED after every power-up / reset (the firmware reports it); without a switch or encoder
    only the operator's manual confirmation ("rail confirm") defines 0 steps
  * if status lines stop arriving while a move is pending, the move FAILS (and a stop is requested); the firmware
    additionally stops the carriage by itself when the PC goes silent during a move

Classes:
  RailController - real hardware through the bridge
  SimRail        - the same API and the same firmware rules, simulated in time (--sim and the tests)
  NullRail       - no rail available (dry run, rail disabled, old firmware)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

from ..kinematics.rail_kinematics import RailUnits

FAULTS = {0: "", 1: "ESP32 link watchdog stopped the rail", 2: "abrupt halt at speed (steps may be lost)",
          3: "travel-limit halt"}


@dataclass
class RailStatus:
    cur: int = 0
    tgt: int = 0
    running: bool = False
    enabled: bool = False
    homed: bool = False
    fault: int = 0
    t: float = 0.0              # wall time this status was RECEIVED (0 = never)
    seq: int = 0


@dataclass
class RailMove:
    target: int
    t_sent: float
    timeout_s: float
    state: str = "sent"         # sent | accepted | done | rejected | failed | cancelled
    reason: str = ""
    t_accepted: float = 0.0
    t_done: float = 0.0
    start_steps: int = 0

    @property
    def finished(self) -> bool:
        return self.state in ("done", "rejected", "failed", "cancelled")

    @property
    def ok(self) -> bool:
        return self.state == "done"


def parse_status(line: str) -> Optional[RailStatus]:
    """'RAIL:STAT:cur,tgt,running,enabled,homed,fault' -> RailStatus (None if malformed)."""
    if not line.startswith("RAIL:STAT:"):
        return None
    parts = line[len("RAIL:STAT:"):].strip().split(",")
    if len(parts) != 6:
        return None
    try:
        cur, tgt, run, en, homed, fault = (int(p) for p in parts)
    except ValueError:
        return None
    if run not in (0, 1) or en not in (0, 1) or homed not in (0, 1):
        return None
    return RailStatus(cur, tgt, bool(run), bool(en), bool(homed), fault)


def move_duration_s(dist_steps: float, v_sps: float, a_sps2: float) -> float:
    """Trapezoidal / triangular profile duration."""
    d = abs(float(dist_steps))
    v, a = max(float(v_sps), 1e-6), max(float(a_sps2), 1e-6)
    d_acc = v * v / a                       # accelerate + decelerate distance at full speed
    if d <= d_acc:
        return 2.0 * (d / a) ** 0.5
    return d / v + v / a


class _RailCommon:
    kind = "none"

    def __init__(self, cfg):
        self.cfg = cfg
        self.units = RailUnits.from_cfg(cfg)
        self.status = RailStatus()
        self.move: Optional[RailMove] = None
        self.last_error: str = ""
        self.last_error_t: float = 0.0
        self.events: List[Tuple[float, str]] = []      # (time, message) for the UI / console (drained by the app)
        self.comm_fault: str = ""
        self.listeners: List[Callable[[RailStatus], None]] = []
        self._speed_now: Optional[float] = None      # v12.15: speed last sent to the firmware

    # ---------------------------------------------------------------- config
    @property
    def R(self) -> dict:
        return self.cfg.section("rail")

    def speed_sps(self) -> float:
        """Speed currently programmed in the firmware (v12.15: a sweep may run slower than max_speed_sps)."""
        v = getattr(self, "_speed_now", None)
        return float(v) if v else self.normal_speed_sps()

    def normal_speed_sps(self) -> float:
        return float(self.R.get("max_speed_sps", 1000.0))

    def accel_sps2(self) -> float:
        return float(self.R.get("accel_sps2", 500.0))

    # ---------------------------------------------------------------- state queries
    @property
    def available(self) -> bool:
        return False

    @property
    def unavailable_reason(self) -> str:
        return "no rail"

    @property
    def homed(self) -> bool:
        return self.available and self.status.homed and self.status.t > 0

    @property
    def enabled(self) -> bool:
        return self.available and self.status.enabled

    @property
    def running(self) -> bool:
        """True while the carriage moves OR a move was sent and has not finished (be conservative)."""
        return bool(self.status.running) or (self.move is not None and not self.move.finished)

    @property
    def position_steps(self) -> int:
        return int(self.status.cur)

    @property
    def position_mm(self) -> float:
        return self.units.steps_to_mm(self.status.cur)

    @property
    def position_m(self) -> float:
        return self.units.steps_to_m(self.status.cur)

    def ready_for_motion(self) -> Tuple[bool, str]:
        if not bool(self.R.get("enabled", True)):
            return False, "the rail is disabled in the configuration (rail.enabled = false)"
        if not self.available:
            return False, self.unavailable_reason
        if self.comm_fault:
            return False, self.comm_fault
        if self.status.t <= 0:
            return False, "no rail status received yet"
        if getattr(self, "requires_physical_verification", False) and time.time() - self.status.t > max(1.5, float(self.R.get("link_timeout_s", 1.5))):
            return False, "rail status is stale; request fresh telemetry"
        if not self.status.homed:
            return False, "rail NOT HOMED - manual homing required ('rail home')"
        if not self.status.enabled:
            return False, "rail motor is disabled ('rail enable')"
        if self.status.fault in (2, 3):
            return False, f"rail fault: {FAULTS.get(self.status.fault, self.status.fault)}"
        return True, "ok"

    def describe(self) -> str:
        if not self.available:
            return f"RAIL unavailable ({self.unavailable_reason})"
        st = self.status
        flags = ["HOMED" if st.homed else "NOT HOMED", "ENABLED" if st.enabled else "DISABLED"]
        if st.running:
            flags.append(f"MOVING -> {self.units.steps_to_mm(st.tgt):.1f} mm")
        if st.fault:
            flags.append(f"FAULT {st.fault}: {FAULTS.get(st.fault, '?')}")
        if self.comm_fault:
            flags.append(self.comm_fault)
        return f"RAIL {st.cur} steps / {self.position_mm:.1f} mm | " + " | ".join(flags)

    def _event(self, msg: str):
        self.events.append((time.time(), msg))
        if len(self.events) > 50:
            del self.events[:-50]
        print(f"[RAIL] {msg}")

    def drain_events(self) -> List[str]:
        out = [m for _, m in self.events]
        self.events.clear()
        return out

    def _fail(self, why: str):
        self.last_error, self.last_error_t = why, time.time()
        if self.move is not None and not self.move.finished:
            self.move.state, self.move.reason = "failed", why
        self._event(f"ERROR: {why}")

    # ---------------------------------------------------------------- validated commands (shared rules)
    def validate_target(self, steps: int) -> Tuple[bool, str]:
        steps = int(steps)
        if not self.units.in_range(steps):
            return False, (f"target {steps} steps ({self.units.steps_to_mm(steps):.1f} mm) is outside the travel "
                           f"{self.units.min_steps}..{self.units.max_steps} steps "
                           f"({self.units.min_mm:.0f}..{self.units.max_mm:.0f} mm)")
        ok, why = self.ready_for_motion()
        if not ok:
            return False, why
        if self.status.running or (self.move is not None and not self.move.finished):
            return False, "the rail is already moving"
        return True, "ok"

    def _send_speed(self, sps: float) -> None:
        """Hook: program the firmware's max speed (RailController sends 'RAIL S')."""
        self._speed_now = float(sps)

    def _ensure_speed(self, speed_sps: Optional[float]) -> None:
        """v12.15: every move runs at its requested speed; a move without one restores rail.max_speed_sps."""
        want = float(speed_sps) if speed_sps else self.normal_speed_sps()
        want = max(1.0, min(want, 1500.0))                 # firmware cap RAIL_SPEED_CAP
        if self._speed_now is None or abs(want - self._speed_now) > 1e-6:
            self._send_speed(want)

    def move_to_mm(self, mm: float, why: str = "") -> Tuple[bool, str]:
        return self.move_to_steps(self.units.mm_to_steps(mm), why)

    def move_by_mm(self, mm: float, why: str = "") -> Tuple[bool, str]:
        return self.move_to_steps(self.status.cur + self.units.mm_to_steps(mm), why)

    def move_to_m(self, m: float, why: str = "") -> Tuple[bool, str]:
        return self.move_to_steps(self.units.m_to_steps(m), why)

    def _new_move(self, steps: int) -> RailMove:
        dur = move_duration_s(steps - self.status.cur, self.speed_sps(), self.accel_sps2())
        timeout = 1.5 * dur + float(self.R.get("move_timeout_margin_s", 3.0))
        self.move = RailMove(int(steps), time.time(), timeout, start_steps=int(self.status.cur))
        return self.move

    def move_to_steps(self, steps: int, why: str = "", speed_sps: Optional[float] = None) -> Tuple[bool, str]:
        raise NotImplementedError

    def is_done(self, move: Optional[RailMove] = None) -> bool:
        m = self.move if move is None else move
        return m is not None and m.ok

    # hooks for subclasses
    def tick(self, now: Optional[float] = None) -> None:
        pass

    def stop(self) -> None:
        pass

    def kill(self) -> None:
        pass

    def enable(self, on: bool) -> None:
        pass

    def confirm_home(self) -> None:
        pass

    def unhome(self) -> None:
        pass

    def request_status(self) -> None:
        pass

    def configure(self) -> None:
        pass

    # ---------------------------------------------------------------- status bookkeeping (shared)
    def _apply_status(self, st: RailStatus, now: float):
        prev = self.status
        st.t, st.seq = now, prev.seq + 1
        if prev.t > 0 and prev.homed and not st.homed:
            self._event("axis is NOT HOMED any more (reset, motor disabled or abrupt stop) - re-home before use")
        if st.fault and st.fault != prev.fault:
            self._event(f"fault {st.fault}: {FAULTS.get(st.fault, '?')}")
        self.status = st
        self.comm_fault = ""
        m = self.move
        if m is not None and not m.finished and m.state == "accepted" and now >= m.t_accepted:
            if not st.homed or not st.enabled:
                self._fail("rail lost HOMED/ENABLED state during move")
            elif st.fault in (1, 2, 3):
                self._fail(f"move to {m.target} steps interrupted: {FAULTS.get(st.fault, st.fault)} "
                           f"(stopped at {st.cur} steps)")
            elif not st.running:
                if st.cur == m.target and st.tgt == m.target:
                    m.state, m.t_done = "done", now
                elif st.tgt != m.target:
                    self._fail(f"rail target changed to {st.tgt} steps while moving to {m.target}")
                else:
                    self._fail(f"rail stopped at {st.cur} steps, commanded {m.target}")
        for fn in list(self.listeners):
            try:
                fn(st)
            except Exception as e:  # never let a UI listener break the control loop
                print(f"[RAIL] listener error: {e}")


class NullRail(_RailCommon):
    kind = "none"

    def __init__(self, cfg, reason: str):
        super().__init__(cfg)
        self._reason = reason

    @property
    def unavailable_reason(self) -> str:
        return self._reason

    def move_to_steps(self, steps: int, why: str = "", speed_sps: Optional[float] = None) -> Tuple[bool, str]:
        return False, self._reason


class RailController(_RailCommon):
    requires_physical_verification = True
    """Real rail through ESP32ServoBridge (same serial port as the servos)."""
    kind = "esp32"

    def __init__(self, cfg, bridge, probe_timeout_s: float = 0.8):
        super().__init__(cfg)
        self.bridge = bridge
        self._fw_ok = False
        self._fw_reason = "ESP32 not connected"
        self._t_last_poll = 0.0
        self._t_last_rx = 0.0
        self._cfg_echo: Optional[Tuple[float, float, int, int]] = None
        self.last_reply = ""
        bridge.rail_line_handler = self.on_line
        if bridge.connected:
            self._probe(probe_timeout_s)

    # ---------------------------------------------------------------- connection
    def _probe(self, timeout_s: float):
        self._fw_reason = "firmware did not answer 'RAIL P' (flash firmware/esp32_pca9685_servo v12.14)"
        self.bridge.send_line("RAIL P")
        t_end = time.time() + timeout_s
        while time.time() < t_end and not self._fw_ok:
            self.bridge.read_feedback()
            time.sleep(0.02)
        if self._fw_ok:
            self.configure()
            print(f"[RAIL] firmware rail support detected: {self.describe()}")
        else:
            print(f"[RAIL] {self._fw_reason}")

    def _send_speed(self, sps: float) -> None:
        self.bridge.send_line(f"RAIL S{float(sps):.1f}")
        self._speed_now = float(sps)

    def configure(self):
        """Send speed, acceleration and the software travel limits (the firmware enforces its own hard limits)."""
        self._send_speed(self.normal_speed_sps())
        self.bridge.send_line(f"RAIL A{self.accel_sps2():.1f}")
        if not self.status.running:
            self.bridge.send_line(f"RAIL L{self.units.min_steps},{self.units.max_steps}")
        self.bridge.send_line("RAIL P")

    @property
    def available(self) -> bool:
        return bool(self._fw_ok and self.bridge.connected)

    @property
    def unavailable_reason(self) -> str:
        if not self.bridge.connected:
            return "ESP32 not connected"
        return self._fw_reason

    # ---------------------------------------------------------------- serial input (called by the bridge)
    def on_line(self, line: str):
        now = time.time()
        line = line.strip()
        if line.startswith("NAK:RAIL"):
            self._fw_ok = False
            self._fw_reason = "ESP32 firmware has no rail support (NAK) - flash firmware/esp32_pca9685_servo v12.14"
            return
        if not line.startswith("RAIL:"):
            return
        self.last_reply = line
        st = parse_status(line)
        if st is not None:
            self._t_last_rx = now  # only position telemetry proves the link is providing position
            self._fw_ok = True
            self._apply_status(st, now)
            return
        if line.startswith("RAIL:OK:"):
            body = line[len("RAIL:OK:"):]
            m = self.move
            if body[:1] in ("G", "M") and m is not None and m.state == "sent":
                try:
                    tgt = int(body.split(",")[1])
                except (IndexError, ValueError):
                    tgt = None
                if tgt == m.target:
                    m.state, m.t_accepted = "accepted", now
                else:
                    self._fail(f"ESP32 accepted target {tgt}, expected {m.target}")
                    self.stop()
            return
        if line.startswith("RAIL:ERR:"):
            code = line[len("RAIL:ERR:"):].strip()
            m = self.move
            if m is not None and m.state == "sent":
                m.state, m.reason = "rejected", f"ESP32 rejected the move: {code}"
                self._event(m.reason)
            else:
                self._event(f"ESP32 reported {code}")
            self.last_error, self.last_error_t = code, now
            return
        if line.startswith("RAIL:CFG:"):
            try:
                v, a, lo, hi = line[len("RAIL:CFG:"):].split(",")
                self._cfg_echo = (float(v), float(a), int(lo), int(hi))
            except ValueError:
                pass

    # ---------------------------------------------------------------- periodic supervision (GUI thread)
    def tick(self, now: Optional[float] = None) -> None:
        now = time.time() if now is None else now
        if not self.bridge.connected:
            return
        self.bridge.read_feedback()
        if not self._fw_ok:
            return
        pending = self.move is not None and not self.move.finished
        hz = float(self.R.get("status_poll_hz", 5.0)) if (pending or self.status.running) else 1.0
        if now - self._t_last_poll >= 1.0 / max(hz, 0.2):
            self._t_last_poll = now
            self.bridge.send_line("RAIL P")
        link_to = float(self.R.get("link_timeout_s", 1.5))
        if (pending or self.status.running) and self._t_last_rx > 0 and now - self._t_last_rx > link_to:
            self.comm_fault = f"no rail status from the ESP32 for {now - self._t_last_rx:.1f}s"
            self._fail(self.comm_fault + " - stop requested")
            self.bridge.send_line("RAIL X")
        elif not pending and not self.status.running and self._t_last_rx > 0 and now - self._t_last_rx > 5.0:
            self.comm_fault = "rail status is stale (ESP32 silent)"
        m = self.move
        if m is not None and not m.finished:
            if m.state == "sent" and now - m.t_sent > link_to:
                self._fail(f"ESP32 did not acknowledge the move to {m.target} steps")
                self.bridge.send_line("RAIL X")
            elif now - m.t_sent > m.timeout_s:
                self._fail(f"move to {m.target} steps timed out after {now - m.t_sent:.1f}s "
                           f"(reported position {self.status.cur} steps)")
                self.bridge.send_line("RAIL X")

    # ---------------------------------------------------------------- commands
    def request_status(self) -> None:
        self.bridge.send_line("RAIL P")

    def move_to_steps(self, steps: int, why: str = "", speed_sps: Optional[float] = None) -> Tuple[bool, str]:
        ok, reason = self.validate_target(int(steps))
        if not ok:
            return False, reason
        self._ensure_speed(speed_sps)
        m = self._new_move(int(steps))
        if not self.bridge.send_line(f"RAIL G{int(steps)}"):
            m.state, m.reason = "failed", "serial write failed"
            return False, m.reason
        self._t_last_poll = time.time()
        return True, f"moving to {steps} steps ({self.units.steps_to_mm(steps):.1f} mm){' - ' + why if why else ''}"

    def stop(self) -> None:
        if self.move is not None and not self.move.finished:
            self.move.state, self.move.reason = "cancelled", "stop requested"
        self.bridge.send_line("RAIL X")

    def kill(self) -> None:
        if self.move is not None and not self.move.finished:
            self.move.state, self.move.reason = "cancelled", "emergency halt"
        self.bridge.send_line("RAIL K")

    def enable(self, on: bool) -> None:
        self.bridge.send_line(f"RAIL E{1 if on else 0}")

    def confirm_home(self) -> None:
        self.bridge.send_line("RAIL Z")

    def unhome(self) -> None:
        self.bridge.send_line("RAIL U")


class SimRail(_RailCommon):
    """
    Simulated rail with the firmware's rules (boots disabled + NOT HOMED, rejects moves when disabled / not homed /
    out of range, E0 clears HOMED). Motion is a trapezoidal profile in wall time.

    fail_mode (tests): None | "no_status" (telemetry stops) | "stall_at:<steps>" (stops early there) |
                       "reject" (every move rejected)
    """
    kind = "sim"

    def __init__(self, cfg, homed: bool = False, enabled: bool = False, start_steps: int = 0):
        super().__init__(cfg)
        self.fail_mode: Optional[str] = None
        self._pos = float(start_steps)
        self._v = 0.0
        self._tgt = int(start_steps)
        self._en = bool(enabled)
        self._homed = bool(homed)
        self._fault = 0
        self._t = time.time()
        self.time_scale = 1.0                   # tests may run the profile faster
        self._push(time.time())

    @property
    def available(self) -> bool:
        return True

    @property
    def unavailable_reason(self) -> str:
        return ""

    def _push(self, now: float):
        if self.fail_mode == "no_status":
            return
        running = abs(self._v) > 1e-9 or int(round(self._pos)) != self._tgt
        self._apply_status(RailStatus(int(round(self._pos)), self._tgt, running, self._en, self._homed,
                                      self._fault), now)

    def tick(self, now: Optional[float] = None) -> None:
        now = time.time() if now is None else now
        dt = max(0.0, min(now - self._t, 0.1)) * self.time_scale
        self._t = now
        if self.fail_mode and self.fail_mode.startswith("stall_at:"):
            stall = int(self.fail_mode.split(":")[1])
            if (self._tgt - stall) * (self._pos - stall) <= 0 and int(round(self._pos)) != self._tgt:
                # the firmware stopped the carriage early (e.g. its link watchdog) and reports where it is
                self._pos, self._v, self._tgt, self._fault = float(stall), 0.0, stall, 1
        dist = self._tgt - self._pos
        if abs(dist) > 0.5 or abs(self._v) > 1e-9:
            v_max, a = self.speed_sps(), self.accel_sps2()
            want = (1 if dist > 0 else -1) * min(v_max, (2 * a * abs(dist)) ** 0.5)
            dv = max(-a * dt, min(a * dt, want - self._v))
            self._v += dv
            step = self._v * dt
            if abs(step) >= abs(dist):
                self._pos, self._v = float(self._tgt), 0.0
            else:
                self._pos += step
        m = self.move
        link_to = float(self.R.get("link_timeout_s", 1.5))
        if m is not None and not m.finished and self.fail_mode == "no_status" and now - self.status.t > link_to:
            # same host-side supervision as RailController: telemetry missing while a move is pending
            self.comm_fault = f"no rail status from the ESP32 for {now - self.status.t:.1f}s"
            self._fail(self.comm_fault + " - stop requested")
        elif m is not None and not m.finished and now - m.t_sent > m.timeout_s:
            self._fail(f"move to {m.target} steps timed out (reported position {self.status.cur} steps)")
        if self.fail_mode == "no_status":
            return
        self._push(now)

    def move_to_steps(self, steps: int, why: str = "", speed_sps: Optional[float] = None) -> Tuple[bool, str]:
        ok, reason = self.validate_target(int(steps))
        if not ok:
            return False, reason
        self._ensure_speed(speed_sps)
        m = self._new_move(int(steps))
        if self.fail_mode == "reject":
            m.state, m.reason = "rejected", "ESP32 rejected the move: RANGE"
            return False, m.reason
        self._tgt = int(steps)
        self._fault = 0
        m.state, m.t_accepted = "accepted", time.time()
        self._push(time.time())
        return True, f"moving to {steps} steps ({self.units.steps_to_mm(steps):.1f} mm)"

    def stop(self) -> None:
        if self.move is not None and not self.move.finished:
            self.move.state, self.move.reason = "cancelled", "stop requested"
        a = self.accel_sps2()
        brake = int(round(self._v * abs(self._v) / (2 * a)))
        self._tgt = int(round(self._pos)) + brake
        self._tgt = max(self.units.min_steps, min(self.units.max_steps, self._tgt))
        self._push(time.time())

    def kill(self) -> None:
        if self.move is not None and not self.move.finished:
            self.move.state, self.move.reason = "cancelled", "emergency halt"
        if abs(self._v) > 150.0:
            self._homed, self._fault = False, 2
        self._tgt = int(round(self._pos))
        self._pos, self._v = float(self._tgt), 0.0
        self._push(time.time())

    def enable(self, on: bool) -> None:
        if not on:
            self.kill()
            self._homed = False
        self._en = bool(on)
        self._push(time.time())

    def confirm_home(self) -> None:
        if self.status.running:
            return
        self._pos, self._tgt, self._v = 0.0, 0, 0.0
        self._homed, self._fault = True, 0
        self._push(time.time())

    def unhome(self) -> None:
        self._homed = False
        self._push(time.time())

    def request_status(self) -> None:
        self._push(time.time())

    # tests: where the carriage really is (the simulated "truth")
    @property
    def true_steps(self) -> float:
        return self._pos


def create_rail(cfg, bridge, settings=None):
    """The rail object the app uses: real ESP32 rail, simulated rail (--sim) or none."""
    R = cfg.section("rail")
    if not bool(R.get("enabled", True)):
        return NullRail(cfg, "rail disabled in the configuration (rail.enabled = false)")
    if settings is not None and getattr(settings, "_sim", False):
        homed = bool(getattr(settings, "_sim_rail_homed", False))
        return SimRail(cfg, homed=homed, enabled=homed)
    if bridge is None or not getattr(bridge, "connected", False):
        why = "dry run / no ESP32 - the rail cannot move" if (settings is not None and settings.dry_run) \
            else "ESP32 not connected"
        return NullRail(cfg, why)
    if not (callable(getattr(bridge, "send_line", None)) and callable(getattr(bridge, "read_feedback", None))):
        return NullRail(cfg, "serial bridge without rail support")
    return RailController(cfg, bridge)
