#!/usr/bin/env python3
"""
Robot Arm Studio v12 - entry point (merge of v10.4 and v11).

    python3 main.py                       # same defaults as v9 (/dev/video1, /dev/ttyACM0, PyBullet GUI)
    python3 main.py --camera 0 --port COM5          # Windows
    python3 main.py --no-serial                     # dry run without the ESP32
    python3 main.py --prompt "cup, eraser"          # start YOLOE-26 with a prompt
    python3 main.py --no-yolo                       # ArUco only (v9 behaviour)
    python3 main.py --scan-on-start                 # old start-up (home -> scan automatically)
    python3 main.py --no-park                       # don't park at HOME on exit
    python3 main.py --dry-run                       # real camera + YOLOE + full FSM, NO servo output (3D view moves)
    python3 main.py --sim                           # no hardware at all: virtual camera, markers and a red block
    python3 main.py --sim --sim-yolo                # ... with the real YOLOE detector on the rendered images
    python3 main.py --sim --sim-box-x 0.30          # v12.14: block 30 cm along the rail -> try "pick the red block"
    python3 main.py --sim --sim-rail-homed          # v12.14: simulated rail starts homed (skip 'rail home')
    python3 main.py --no-rail-autohome              # v12.22: do NOT zero the rail automatically at start-up
                                                    #         (then use 'rail home' + 'rail confirm' by hand)
    python3 main.py --voice-continuous              # v12.24: always listening (default: press ENTER, then speak)
    python3 main.py --no-voice / --no-sound         # v12.24: switch voice commands / feedback notes off
    python3 tools/check_voice.py                    # v12.24: test microphone, speaker and speech model ONCE

v12.22 start-up: put the carriage on the rail's HOME reference mark (the stepper is unpowered at boot, so it can be
pushed by hand). When the arm has glided to HOME the rail is zeroed there automatically ('rail home' + 'rail confirm'
without typing) and automatic picking can start straight away. Manual rail commands and the HOME button are unchanged.
"""
import faulthandler
faulthandler.enable()

import argparse
import os
import sys

from armctl.config import Settings

# ============================== QUICK SWITCHES ==============================
PYBULLET_GUI = True        # False -> PyBullet runs headless (DIRECT): no 3D window, saves CPU/GPU
CONTROL_WINDOW = True      # only when headless: small OpenCV "Arm Controls" window with the same sliders
START_MINIMAL_VIEW = False # True -> camera window starts with overlays only (toggle any time with D / Tab)
ENABLE_YOLO = True         # False -> ArUco only (v9 behaviour), detector never loads
# CLI flags (--gui / --no-gui / --minimal / --no-yolo / --no-control-window) override these.
# ============================================================================


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for st in self.streams:
            try:
                st.write(data)
                st.flush()
            except Exception:
                pass

    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass

    def isatty(self):
        return False


def parse_args() -> Settings:
    s = Settings()
    ap = argparse.ArgumentParser(description="Robot Arm Studio v12")
    ap.add_argument("--camera", default=s.camera_dev, help="camera device path or index (default %(default)s)")
    ap.add_argument("--port", default=s.serial_port, help="ESP32 serial port (default %(default)s)")
    ap.add_argument("--baud", type=int, default=s.serial_baud)
    ap.add_argument("--no-serial", action="store_true", help="run without the ESP32 (simulation only)")
    ap.add_argument("--gui", dest="gui", action="store_true", default=None, help="force the PyBullet 3D window")
    ap.add_argument("--no-gui", dest="gui", action="store_false", help="PyBullet headless (no 3D window)")
    ap.add_argument("--no-control-window", action="store_true", help="headless: no OpenCV slider window either")
    ap.add_argument("--minimal", action="store_true", help="start the camera view in minimal mode")
    ap.add_argument("--no-yolo", action="store_true", help="disable the open-vocabulary detector")
    ap.add_argument("--prompt", default=None, help="initial object prompt, e.g. 'cup, red block'")
    ap.add_argument("--model", default=None, help="detector weights, e.g. yoloe-26n-seg.pt (default) / yoloe-26s-seg.pt / yolov8s-worldv2.pt")
    ap.add_argument("--config", default=s.arm_config_json)
    ap.add_argument("--scan-on-start", action="store_true", default=None,
                    help="go to the scan pose automatically after homing (v10 behaviour)")
    ap.add_argument("--no-park", action="store_true", help="do not park the arm at HOME on exit")
    ap.add_argument("--dry-run", action="store_true",
                    help="no ESP32 output at all (same as --no-serial) + DRY RUN banner; test the FSM with the real camera")
    ap.add_argument("--sim", action="store_true", help="virtual camera/markers/object from tests/sim_harness.py")
    ap.add_argument("--sim-yolo", action="store_true", help="with --sim: run the real detector on the rendered images")
    ap.add_argument("--sim-box-x", type=float, default=None,
                    help="with --sim: distance of the red block along the rail (m), e.g. 0.30 = out of the first view")
    ap.add_argument("--sim-rail-homed", action="store_true",
                    help="with --sim: the simulated rail starts HOMED and enabled (real hardware never does)")
    ap.add_argument("--no-voice", action="store_true", help="no microphone / voice commands")
    ap.add_argument("--voice-continuous", action="store_true",
                    help="voice: listen all the time instead of push-to-talk (ENTER)")
    ap.add_argument("--no-sound", action="store_true", help="no musical feedback notes")
    ap.add_argument("--no-rail-autohome", action="store_true",
                    help="do not zero the rail automatically when the arm reaches HOME at start-up "
                         "(rail.auto_home_on_startup); home by hand with 'rail home' + 'rail confirm'")
    a = ap.parse_args()
    s.camera_dev = str(a.camera)
    s.serial_port = a.port
    s.serial_baud = a.baud
    s.enable_serial = not (a.no_serial or a.dry_run or a.sim)
    s.dry_run = bool(a.dry_run or a.sim or a.no_serial)
    s._sim = bool(a.sim)
    s._sim_yolo = bool(a.sim_yolo)
    s._sim_box_x = a.sim_box_x
    s._sim_rail_homed = bool(a.sim_rail_homed)
    s._rail_autohome = False if a.no_rail_autohome else None   # None = use rail.auto_home_on_startup
    s._voice = False if a.no_voice else None
    s._voice_mode = "continuous" if a.voice_continuous else None
    s._sound = False if a.no_sound else None
    s._scan_on_start = True if a.scan_on_start else None
    s._park_on_exit = False if a.no_park else None
    s.pybullet_gui = PYBULLET_GUI if a.gui is None else a.gui
    s.control_window = CONTROL_WINDOW and not a.no_control_window
    s.start_minimal_view = START_MINIMAL_VIEW or a.minimal
    s.enable_yolo = ENABLE_YOLO and not a.no_yolo
    s.arm_config_json = a.config
    s._prompt = a.prompt
    s._model = a.model
    return s


def main():
    settings = parse_args()
    os.chdir(settings.base_dir)  # relative paths (URDF meshes, weights) resolve next to this file
    log_path = settings.path(settings.log_file)
    # Keep detailed diagnostics (including library warnings) in arm_log.txt. The concise interactive
    # System> prompt uses sys.__stdout__, so normal app logging never overwrites the prompt.
    log_stream = open(log_path, "w", buffering=1)
    faulthandler.enable(file=log_stream, all_threads=True)
    sys.stdout = _Tee(log_stream)
    sys.stderr = _Tee(log_stream)

    try:
        from armctl.app import studio
        from armctl.app.studio import ArmStudioApp

        if getattr(settings, "_sim", False):
            _install_sim(studio, settings)
        app = ArmStudioApp(settings)
        if settings._model:
            app.vision.detector.model_override = settings._model   # this run only (not saved into the JSON)
        if settings._prompt is not None:
            app.set_prompt(settings._prompt)
        app.run()
    except Exception as exc:
        terminal = sys.__stderr__ or sys.__stdout__
        if terminal is not None:
            try:
                terminal.write(f"\n[System] Application error: {exc}\nFull details saved to {log_path}\n")
                terminal.flush()
            except Exception:
                pass
        raise


def _install_sim(studio, settings):
    """--sim: swap the camera for the test harness' virtual camera (4 markers + a red block on a table)."""
    sys.path.insert(0, os.path.join(settings.base_dir, "tests"))
    import sim_harness as H
    import numpy as np
    from armctl.vision.system import load_calibration
    markers = {0: (-0.075, -0.255), 1: (0.075, -0.255), 2: (0.075, -0.365), 3: (-0.075, -0.365)}
    box = dict(center=(0.012, -0.305), size=(0.045, 0.022, 0.03), yaw=np.radians(30))
    if getattr(settings, "_sim_box_x", None) is not None:
        # v12.14: markers every 15 cm along the rail (pick zone everywhere) and the block further along the rail
        from armctl.kinematics.rail_kinematics import RailGeometry
        from armctl.kinematics.urdf_model import URDFTree
        sgn = float(RailGeometry(URDFTree(settings.path(settings.urdf_path))).axis_base[0])   # rail +X or -X
        markers.update({4: (0.225, -0.255), 5: (0.225, -0.365), 6: (0.375, -0.255), 7: (0.375, -0.365),
                        8: (0.525, -0.255), 9: (0.525, -0.365)})
        markers = {k: (sgn * x, y) for k, (x, y) in markers.items()}
        box = dict(box, center=(sgn * float(settings._sim_box_x), -0.305))
    orig_init = studio.VisionSystem.__init__

    def patched(self, st, cfg, kin, camera=None):
        K, D = load_calibration(st.path(st.calib_file), 1280, 720)
        cam = H.VirtualCamera(kin, K, D, markers=markers, box=box, table_z=float(cfg.section("ui").get("z_floor_m", 0.015)))   # virtual table at the Table Z slider height
        orig_init(self, st, cfg, kin, camera=cam)
        cfg["vision_lag_s"] = 0.0
        if not settings._sim_yolo:
            self.detector.stop()
            self.detector = H.ColorDetector(cam)
        else:
            cfg.section("yolo")["conf"] = min(float(cfg.section("yolo").get("conf", 0.15)), 0.10)
    studio.VisionSystem.__init__ = patched
    if settings._prompt is None:
        settings._prompt = "red block"
    print("[SIM] virtual camera: 4 markers + a red block. Press V (scan), then click the block. "
          "Physics is not simulated - the block does not move when grasped.")
    print("[SIM] v12.14: simulated rail (starts NOT HOMED unless --sim-rail-homed; v12.22 zeroes it automatically "
          "at start-up unless --no-rail-autohome), then e.g. 'pick the red block' at the System> prompt")


if __name__ == "__main__":
    main()
