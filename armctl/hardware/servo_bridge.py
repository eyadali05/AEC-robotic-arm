"""
ESP32 + PCA9685 serial bridge (protocol unchanged: "P:s1,..,s6,T:ms\\n", "PING\\n").

v10: Windows COM-port support, a NullBridge for running without hardware, ACK/NAK counters for the HUD.
v11: `query_pose()` asks the v11 firmware where the servos currently are ("GET" -> "POS:..."), so the app can
     start from the REAL pose and glide to HOME instead of jumping. Old firmware answers NAK -> None (the app
     then assumes the firmware boot pose = 1500 us = HOME, exactly like before).
v12.14: the linear rail (P1) shares this port. Rail commands are plain "RAIL ..." lines (`send_line`), and every
     "RAIL:" reply is handed to `rail_line_handler` (armctl/hardware/rail.py) instead of the ESP32 status text.
v12 (merged from v10.3): link health - every P: packet is ACKed by the firmware; `link_ok()` reports a link that
     stopped acknowledging (cable out, ESP32 reset / hung) so a running pick goes to SAFE_STOP instead of
     streaming into the void. An ACK proves the command arrived; the MG996R servos give no position feedback.
"""
from __future__ import annotations

import os
import time
from typing import List, Optional

from ..config import IS_WINDOWS

try:
    import serial
    import serial.tools.list_ports
    HAVE_SERIAL = True
except ImportError:
    HAVE_SERIAL = False


class ESP32ServoBridge:
    def __init__(self, preferred_port: str, baud: int, enabled: bool = True):
        self.ser = None
        self.last_tx_us: Optional[List[int]] = None
        self.last_tx_time = 0.0
        self.min_packet_interval_s = 0.020  # ~50 Hz; aligned with the motion loop for smaller target increments
        self._rx_pending = bytearray()      # incomplete serial lines are buffered without blocking the control loop
        self.esp32_status = "DISCONNECTED" if enabled else "SERIAL DISABLED"
        self.acks = 0
        self.naks = 0
        self.firmware_pose: Optional[List[int]] = None
        self.firmware_warm: Optional[bool] = None
        self.last_ack_time = 0.0          # v10.3: link health (the firmware ACKs every P: packet)
        self.tx_errors = 0
        self.last_tx_error_time = 0.0
        self.rail_line_handler = None     # v12.14: callable(line) for "RAIL:..." replies
        self.sys_info: dict = {}          # v13 firmware: last "SYS:INFO,..." reply (key -> value strings)
        self.sys_info_time = 0.0
        self.sys_events: List[str] = []   # v13 firmware: unread "SYS:PCA_RESET,n" / "SYS:I2C_RECOVERED,n" lines
        self.sys_supported: Optional[bool] = None   # False once an older firmware answered NAK:SYS?
        if not enabled:
            return
        if not HAVE_SERIAL:
            self.esp32_status = "pyserial missing"
            print("[SERIAL ERROR] pyserial not installed (pip install pyserial)")
            return

        candidates = [preferred_port]
        for info in serial.tools.list_ports.comports():
            dev = info.device
            if ("ACM" in dev or "USB" in dev or dev.upper().startswith("COM")) and dev not in candidates:
                candidates.append(dev)

        fallback = None                       # a port that opened but did not answer PING
        for port in candidates:
            if not IS_WINDOWS and not os.path.exists(port):
                continue
            try:
                ser = serial.Serial(port, baud, timeout=0.05, write_timeout=0.05)
                ser.dtr = True
                ser.rts = False
                time.sleep(1.2)
                ser.reset_input_buffer()
                ser.reset_output_buffer()
                ser.write(b"PING\n")
                ser.flush()
                time.sleep(0.15)
                resp = ""
                while ser.in_waiting > 0:
                    resp = ser.readline().decode("ascii", errors="ignore").strip()
                if resp.startswith("ESP32"):
                    self.ser = ser
                    self.esp32_status = resp
                    print(f"[SERIAL CONNECTED] Port: {port} | Status: {self.esp32_status}")
                    break
                # v11: a port that opens but doesn't answer like our sketch (Bluetooth COM port, other USB device)
                # is only used if nothing better is found - the preferred port first
                if fallback is None and port == preferred_port:
                    fallback = (ser, port)
                else:
                    ser.close()
                print(f"[SERIAL] {port} opened but answered '{resp or 'nothing'}' - looking further")
            except Exception as e:
                print(f"[SERIAL WARNING] Could not open {port}: {e}")
        if self.ser is None and fallback is not None:
            self.ser, port = fallback
            self.esp32_status = f"OPEN ({port})"
            print(f"[SERIAL CONNECTED] Port: {port} (no PING answer - check firmware/baud)")
        elif fallback is not None and fallback[0] is not self.ser:
            try:
                fallback[0].close()
            except Exception:
                pass

        if self.ser is None:
            print("[SERIAL ERROR] No ESP32 port found! Check USB cable & permissions.")

    @property
    def connected(self) -> bool:
        return self.ser is not None and self.ser.is_open

    def query_pose(self, timeout: float = 0.5) -> Optional[List[int]]:
        """v11 firmware: 'GET' -> 'POS:us1,..,us6[,WARM|COLD]'. Returns the six pulses or None."""
        if not self.connected:
            return None
        try:
            self.ser.reset_input_buffer()
            self.ser.write(b"GET\n")
            self.ser.flush()
            t_end = time.time() + timeout
            while time.time() < t_end:
                line = self.ser.readline().decode("ascii", errors="ignore").strip()
                if not line:
                    continue
                if self._dispatch_rail(line) or self._dispatch_sys(line):
                    continue
                if line.startswith("POS:"):
                    parts = line[4:].split(",")
                    us = [int(float(v)) for v in parts[:6]]
                    if len(us) == 6 and all(400 <= u <= 2600 for u in us):
                        self.firmware_pose = us
                        self.firmware_warm = (len(parts) > 6 and parts[6].strip().upper().startswith("WARM"))
                        return us
                    return None
                if line.startswith("NAK"):
                    return None                    # pre-v11 firmware
        except Exception as e:
            print(f"[SERIAL WARNING] pose query failed: {e}")
        return None

    def read_feedback(self):
        """Consume available serial bytes without readline() stalls in the real-time motion loop."""
        if not self.connected:
            return
        try:
            n = int(self.ser.in_waiting)
            if n <= 0:
                return
            raw = self.ser.read(n)
            if not raw:
                return
            self._rx_pending.extend(raw)
            while True:
                try:
                    end = self._rx_pending.index(ord("\n"))
                except ValueError:
                    break  # retain a partial ACK until the rest arrives; never wait for it here
                line = bytes(self._rx_pending[:end]).decode("ascii", errors="ignore").strip()
                del self._rx_pending[:end + 1]
                if not line:
                    continue
                if self._dispatch_rail(line):
                    continue                       # v12.14: rail telemetry never overwrites the servo status
                if self._dispatch_sys(line):
                    continue                       # v13: diagnostics never overwrite the servo status / NAK count
                self.esp32_status = line
                if line.startswith("ACK"):
                    self.acks += 1
                    self.last_ack_time = time.time()
                elif line.startswith("NAK"):
                    self.naks += 1
        except Exception:
            pass

    def _dispatch_rail(self, line: str) -> bool:
        if not (line.startswith("RAIL:") or line.startswith("NAK:RAIL")):
            return False
        fn = self.rail_line_handler
        if fn is not None:
            try:
                fn(line)
            except Exception as e:
                print(f"[RAIL] could not handle '{line}': {e}")
        return True

    def _dispatch_sys(self, line: str) -> bool:
        if line.startswith("NAK:SYS"):
            self.sys_supported = False             # firmware older than v13: stop asking
            return True
        if not line.startswith("SYS:"):
            return False
        self.sys_supported = True
        if line.startswith("SYS:INFO,"):
            info = {}
            for part in line[9:].split(","):
                k, _, v = part.partition("=")
                if k:
                    info[k.strip()] = v.strip()
            self.sys_info, self.sys_info_time = info, time.time()
        else:
            self.sys_events.append(line)
            del self.sys_events[:-20]
        return True

    def request_sys(self) -> bool:
        """v13: ask the firmware for its diagnostics (reply arrives later via read_feedback)."""
        if self.sys_supported is False:
            return False
        return self.send_line("SYS?")

    def send_line(self, text: str) -> bool:
        """v12.14: one non-servo command line (e.g. 'RAIL G1300'). Never blocks on the reply."""
        if not self.connected:
            return False
        try:
            self.ser.write((str(text).strip() + "\n").encode("ascii"))
            return True
        except Exception as e:
            self.tx_errors += 1
            self.last_tx_error_time = time.time()
            print(f"[SERIAL TX ERROR] {e}")
            return False

    def send_us(self, us_six: List[int], move_time_ms: int = 40, force: bool = False):
        if not self.connected:
            return
        self.read_feedback()
        now = time.time()
        us_int = [int(u) for u in us_six]
        if not force and self.last_tx_us is not None:
            max_diff = max(abs(a - b) for a, b in zip(us_int, self.last_tx_us))
            if max_diff < 1:
                return
            if (now - self.last_tx_time) < self.min_packet_interval_s:
                return
        cmd = f"P:{','.join(str(u) for u in us_int)},T:{int(move_time_ms)}\n"
        try:
            self.ser.write(cmd.encode("ascii"))
            # Do not flush every 20 ms motion packet: flush waits for the UART/USB transmit path to drain and
            # makes Python's real-time control loop inherit USB scheduling jitter. The frame is tiny and the
            # firmware accepts buffered newline-delimited commands; startup/query operations still flush.
            self.last_tx_us = us_int
            if self.last_tx_time == 0.0:
                self.first_tx_time = now
            self.last_tx_time = now
        except Exception as e:
            self.tx_errors += 1
            self.last_tx_error_time = now
            print(f"[SERIAL TX ERROR] {e}")
        self.read_feedback()

    def link_ok(self, timeout_s: float = 1.5) -> bool:
        """
        False when packets were sent recently but the ESP32 has not acknowledged any of them for timeout_s
        (cable out, ESP32 reset/hung, wrong firmware). True when not connected (dry run) - nothing to check.
        Note: an ACK only proves the ESP32 received the command; the servos give no position feedback.
        """
        if self.last_tx_error_time and time.time() - self.last_tx_error_time < timeout_s:
            return False                   # writes are failing (cable pulled / port gone)
        if not self.connected:
            return self.last_tx_time == 0.0   # never opened -> dry run; opened then closed -> lost
        self.read_feedback()
        if self.last_tx_time == 0.0:
            return True
        if time.time() - self.last_tx_time > timeout_s:
            return True                    # idle: nothing outstanding
        if self.last_ack_time == 0.0:
            return time.time() - getattr(self, "first_tx_time", time.time()) < timeout_s
        return (self.last_tx_time - self.last_ack_time) < timeout_s

    def close(self):
        if self.connected:
            try:
                self.ser.close()
            except Exception:
                pass


class NullBridge:
    """Stand-in when running without hardware (tests / --no-serial)."""
    esp32_status = "SIM"
    connected = False
    acks = naks = 0

    def __init__(self):
        self.sent = []
        self.lines = []
        self.rail_line_handler = None
        self.sys_info = {}
        self.sys_info_time = 0.0
        self.sys_events = []
        self.sys_supported = None

    def request_sys(self) -> bool:
        return False

    def query_pose(self, timeout: float = 0.5):
        return None

    def send_line(self, text: str) -> bool:
        self.lines.append(str(text))
        return False

    def read_feedback(self):
        pass

    def send_us(self, us, move_time_ms=40, force=False):
        self.sent.append(list(us))

    def link_ok(self, timeout_s: float = 1.5) -> bool:
        return True

    def close(self):
        pass
