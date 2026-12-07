#!/usr/bin/env python3
"""
Servo Range Finder - measure the real minimum / maximum pulse (us) of every servo and save it.

The rest of the stack converts these into joint limits automatically (armctl.config.ServoLimits), so
after you measure, IK, the grasp planner, manual sliders and every trajectory respect the real end stops.

    python3 tools/servo_range_finder.py                  # /dev/ttyACM0 (Linux) / COM3 (Windows)
    python3 tools/servo_range_finder.py --port COM5
    python3 tools/servo_range_finder.py --no-serial      # practice the UI without hardware

PROCEDURE (per servo)
  1. Select the servo with 1..6. Support the arm by hand when testing the SHOULDER (S2).
  2. Nudge with  a / d  (-5 / +5 us)  or  z / c  (-25 / +25 us).  Go slowly near the end.
  3. Stop as soon as the servo buzzes, stalls, or a bracket touches something: that is the limit.
     Press  [  to store the current pulse as MIN, or  ]  to store it as MAX.
  4. Press  h  to send the servo back to its home pulse.
  5. Gripper (S6): additionally  o = this pulse is "fully open",  k = this pulse is "closed on nothing".
  6. Press  s  to save (a timestamped backup of the old JSON is written first).  q / Esc quits.

Optional: press  m  at a pulse where the joint is at exactly +45 deg from its zero (protractor / phone
level) to calibrate that servo's us-per-radian scale (two-point calibration with home_us).

The software keeps `limit_margin_us` (default 25 us) away from whatever you measure.
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from armctl.config import IS_WINDOWS, SERVO_NAMES, ArmConfig, ServoLimits  # noqa: E402
from armctl.hardware.servo_bridge import ESP32ServoBridge  # noqa: E402

HARD_MIN, HARD_MAX = 450, 2550   # never command outside this, whatever you press


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="COM3" if IS_WINDOWS else "/dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--config", default=os.path.join(ROOT, "arm_calibration_config_v2.json"))
    ap.add_argument("--no-serial", action="store_true")
    a = ap.parse_args()

    cfg = ArmConfig(a.config)
    bridge = ESP32ServoBridge(a.port, a.baud, enabled=not a.no_serial)
    home = [int(u) for u in cfg["home_us"]]
    us = list(home)
    us[5] = int(cfg["gripper_open_us"])
    new_min = [int(v) for v in cfg["min_us"]]
    new_max = [int(v) for v in cfg["max_us"]]
    measured = list(cfg.get("servo_limits_measured", [False] * 6))
    us_per_rad = [float(v) for v in cfg["us_per_rad"]]
    grip_open, grip_closed = int(cfg["gripper_open_us"]), int(cfg["gripper_closed_us"])
    sel = 0
    dirty = False
    msg = "Select a servo (1-6). SUPPORT THE ARM when testing the shoulder."
    # first command: slow onboard S-curve to the home pose
    bridge.send_us(us, move_time_ms=1500, force=True)

    win = "Servo Range Finder"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 980, 560)

    def send():
        bridge.send_us(us, move_time_ms=150, force=True)

    while True:
        img = np.full((560, 980, 3), 28, np.uint8)
        cv2.putText(img, "SERVO RANGE FINDER", (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 160), 2)
        cv2.putText(img, f"ESP32: {bridge.esp32_status[:40]}", (520, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        hdr = f"{'':3}{'servo':16}{'now':>7}{'home':>7}{'MIN':>7}{'MAX':>7}{'deg now':>9}{'range deg':>16}{'measured':>10}"
        cv2.putText(img, hdr, (20, 80), cv2.FONT_HERSHEY_PLAIN, 1.2, (180, 180, 180), 1)
        for i in range(6):
            k = us_per_rad[i] * float(cfg["servo_dir"][i])
            deg_now = np.degrees((us[i] - home[i]) / k) if i < 5 else 0.0
            lo_d, hi_d = sorted([np.degrees((new_min[i] - home[i]) / k), np.degrees((new_max[i] - home[i]) / k)])
            rng = f"{lo_d:7.1f}..{hi_d:6.1f}" if i < 5 else "   (gripper)"
            row = (f"{'>>' if i == sel else '  '} {SERVO_NAMES[i]:16}{us[i]:7d}{home[i]:7d}{new_min[i]:7d}{new_max[i]:7d}"
                   f"{deg_now:9.1f}{rng:>16}{'yes' if measured[i] else '-':>10}")
            col = (0, 255, 255) if i == sel else (230, 230, 230)
            cv2.putText(img, row, (20, 115 + 32 * i), cv2.FONT_HERSHEY_PLAIN, 1.2, col, 1 if i != sel else 2)
        cv2.putText(img, f"Gripper open={grip_open}us  closed={grip_closed}us", (20, 330),
                    cv2.FONT_HERSHEY_PLAIN, 1.2, (200, 200, 255), 1)
        help_lines = [
            "1-6 select | a/d -5/+5us | z/c -25/+25us | h home | [ set MIN | ] set MAX",
            "o gripper OPEN pulse | k gripper CLOSED pulse | m: joint is at +45deg now (scale calib)",
            "s save to JSON (backup first) | q / Esc quit",
        ]
        for j, t in enumerate(help_lines):
            cv2.putText(img, t, (20, 380 + 26 * j), cv2.FONT_HERSHEY_PLAIN, 1.15, (150, 220, 150), 1)
        cv2.putText(img, msg[:110], (20, 480), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
        if dirty:
            cv2.putText(img, "UNSAVED CHANGES (press s)", (20, 520), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        cv2.imshow(win, img)
        key = cv2.waitKey(30) & 0xFF
        bridge.read_feedback()
        if key == 255:
            continue
        ch = chr(key) if key < 128 else ""
        if ch in "123456":
            sel = int(ch) - 1
            msg = f"Selected {SERVO_NAMES[sel]}."
        elif ch in "adzc":
            step = {"a": -5, "d": 5, "z": -25, "c": 25}[ch]
            us[sel] = int(np.clip(us[sel] + step, HARD_MIN, HARD_MAX))
            send()
            msg = f"{SERVO_NAMES[sel]} -> {us[sel]} us"
        elif ch == "h":
            us[sel] = home[sel] if sel < 5 else grip_open
            bridge.send_us(us, move_time_ms=600, force=True)
            msg = f"{SERVO_NAMES[sel]} back to {us[sel]} us"
        elif ch == "[":
            new_min[sel] = us[sel]
            measured[sel] = True
            dirty = True
            msg = f"{SERVO_NAMES[sel]} MIN = {us[sel]} us"
        elif ch == "]":
            new_max[sel] = us[sel]
            measured[sel] = True
            dirty = True
            msg = f"{SERVO_NAMES[sel]} MAX = {us[sel]} us"
        elif ch == "o" and sel == 5:
            grip_open, dirty, msg = us[5], True, f"gripper OPEN = {us[5]} us (measure the jaw gap -> gripper_open_width_m)"
        elif ch == "k" and sel == 5:
            grip_closed, dirty, msg = us[5], True, f"gripper CLOSED = {us[5]} us"
        elif ch == "m" and sel < 5:
            d_us = abs(us[sel] - home[sel])
            if d_us < 100:
                msg = "Move the joint ~45 deg away from home first."
            else:
                us_per_rad[sel] = d_us / (np.pi / 4)
                dirty = True
                msg = f"{SERVO_NAMES[sel]} scale = {us_per_rad[sel]:.1f} us/rad (default 636.6)"
        elif ch == "s":
            for i in range(6):
                if new_min[i] > new_max[i]:
                    new_min[i], new_max[i] = new_max[i], new_min[i]
            bak = cfg.backup()
            cfg["min_us"], cfg["max_us"] = new_min, new_max
            cfg["servo_limits_measured"] = measured
            cfg["us_per_rad"] = [round(v, 3) for v in us_per_rad]
            cfg["gripper_open_us"], cfg["gripper_closed_us"] = grip_open, grip_closed
            cfg.save()
            lim = ServoLimits(cfg)
            dirty = False
            msg = (f"Saved (backup {os.path.basename(bak)}). Joint limits now "
                   f"{np.degrees(lim.lo).round(0).tolist()} .. {np.degrees(lim.hi).round(0).tolist()} deg")
            print("[RANGE FINDER] " + msg)
        elif key == 27 or ch == "q":
            if dirty:
                msg = "Unsaved changes! Press s to save, or q again to quit without saving."
                dirty = False
                continue
            break

    bridge.send_us(home[:5] + [grip_open], move_time_ms=1200, force=True)
    time.sleep(0.2)
    bridge.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
