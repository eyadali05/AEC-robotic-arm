"""
Operator control panel.

* PyBullet GUI mode   -> the v9 sliders/buttons inside the PyBullet window (unchanged)
* headless mode       -> the same sliders in a small OpenCV "Arm Controls" window (cheap: no 3D rendering)
* neither             -> fixed defaults (scripted / test runs)

The rest of the code only talks to this class, never to PyBullet or OpenCV trackbars directly.

v12: the table-height / object-height / speed / touch-offset sliders start at the values saved in the config
section "ui" (the app saves them when you change them, `ui.remember_sliders`), so e.g. the table height you set
(4.8 cm in the 2026-10-22 recording) survives a restart and the scan pose is computed for it.

v12.14: the Table Z slider also accepts negative heights (the rail carriage raises the arm base above a table
that carries the rail), and a "Rail target (mm)" slider + "RAIL: GO TO TARGET" button move the homed linear rail
(the app applies every rail safety check; the slider alone never moves anything).
"""
from __future__ import annotations

from typing import List

import numpy as np

from ..config import ArmConfig
from ..control.motion import LiveParams

try:
    import pybullet as p
except ImportError:
    p = None


class _CvSliders:
    """OpenCV trackbars are integer-only: each slider stores (scale, offset) to map to real values."""

    WIN = "Arm Controls"

    def __init__(self):
        import cv2
        self.cv2 = cv2
        cv2.namedWindow(self.WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.WIN, 420, 640)
        self.spec = {}

    def add(self, name: str, lo: float, hi: float, val: float, scale: float = 1.0):
        n_lo, n_hi = int(round(lo * scale)), int(round(hi * scale))
        self.spec[name] = (scale, n_lo)
        self.cv2.createTrackbar(name, self.WIN, int(round(val * scale)) - n_lo, n_hi - n_lo, lambda _v: None)
        return name

    def read(self, name: str) -> float:
        scale, n_lo = self.spec[name]
        try:
            return (self.cv2.getTrackbarPos(name, self.WIN) + n_lo) / scale
        except self.cv2.error:  # window closed by the user -> keep working with the last values
            return (0 + n_lo) / scale


class ControlPanel:
    def __init__(self, gui: bool, cfg: ArmConfig, cv_window: bool = False):
        self.cfg = cfg
        self.mode = "pybullet" if (gui and p is not None) else ("opencv" if cv_window else "none")
        self.gui = self.mode == "pybullet"
        ui = cfg.section("ui")
        rem = bool(ui.get("remember_sliders", True))
        z_off = float(ui.get("z_offset_m", cfg.get("z_touch_offset_m", 0.020))) if rem else \
            float(cfg.get("z_touch_offset_m", 0.020))
        obj_h = float(ui.get("object_height_m", cfg.section("pick")["object_height_default_m"])) if rem else \
            float(cfg.section("pick")["object_height_default_m"])
        z_fl = float(ui.get("z_floor_m", 0.015)) if rem else 0.015
        spd = float(ui.get("speed", 0.75)) if rem else 0.75
        pick_trim = float(ui.get("pick_z_trim_m", 0.0)) if rem else 0.0
        self.z_floor_min = -0.10                     # v12.14: base raised by the rail -> table below z = 0
        self.defaults = LiveParams(z_floor=float(np.clip(z_fl, self.z_floor_min, 0.08)), z_offset=z_off,
                                   speed=float(np.clip(spd, 0.1, 2.0)), object_height=obj_h,
                                   pick_z_trim=float(np.clip(pick_trim, -0.03, 0.05)))
        g_closed = float(np.clip(cfg.get("gripper_closed_us", 1500), cfg["min_us"][5], cfg["max_us"][5]))
        self._joint_defaults = [0.0, 0.0, 0.0, 0.0, float(cfg.get("fixed_s5_deg", 0.0)), 1500.0]
        self._ik_defaults = [0.0, -0.18, 0.08]
        g_lo, g_hi = float(cfg["min_us"][5]), float(cfg["max_us"][5])
        R = cfg.section("rail")
        spm = max(float(R.get("steps_per_mm", 5.0)), 1e-6)
        self._rail_min_mm = float(R.get("min_steps", 0)) / spm
        self._rail_max_mm = float(R.get("max_steps", 2600)) / spm
        self.rail_slider = None
        joint_specs = [("Manual S1 Base (deg)", -85.0, 85.0, 0.0), ("Manual S2 Shoulder (deg)", -45.0, 75.0, 0.0),
                       ("Manual S3 Elbow (deg)", -45.0, 90.0, 0.0), ("Manual S4 WristPitch (deg)", -45.0, 90.0, 0.0),
                       ("Manual S5 WristRoll (deg)", -85.0, 85.0, float(cfg.get("fixed_s5_deg", 0.0))),
                       ("Manual S6 Gripper (us)", g_lo, g_hi, float(np.clip(g_closed, g_lo, g_hi)))]
        self._joint_defaults[5] = float(np.clip(g_closed, g_lo, g_hi))

        if self.mode == "pybullet":
            self.btn_home = p.addUserDebugParameter("1500us VERTICAL HOME (H)", 1, 0, 0)
            self.btn_scan = p.addUserDebugParameter("GO TO SCAN POSE (V)", 1, 0, 0)
            self.btn_mode = p.addUserDebugParameter("CYCLE MODE (M)", 1, 0, 0)
            self.btn_neutral = p.addUserDebugParameter("GO TO NEUTRAL (N)", 1, 0, 0)
            self.speed_slider = p.addUserDebugParameter("Speed Scale (0.1x - 2.0x)", 0.1, 2.0, self.defaults.speed)
            self.z_floor_slider = p.addUserDebugParameter("Min Table Z Floor (m)", self.z_floor_min, 0.08, self.defaults.z_floor)
            self.z_trim_slider = p.addUserDebugParameter("Z Touch Offset (m)", -0.04, 0.10, self.defaults.z_offset)
            self.use_table_z_lock = p.addUserDebugParameter("Lock Marker Z to Table (1=Yes,0=No)", 0, 1, 1)
            self.obj_h_slider = p.addUserDebugParameter("Object Height (m)", 0.002, 0.12, self.defaults.object_height)
            self.pick_trim_slider = p.addUserDebugParameter("Pick Z Trim (m; negative=lower)", -0.03, 0.05, self.defaults.pick_z_trim)
            self.j_sliders = [p.addUserDebugParameter(n, lo, hi, v) for n, lo, hi, v in joint_specs]
            self.x_slider = p.addUserDebugParameter("IK Target X (m)", -0.22, 0.22, 0.00)
            self.y_slider = p.addUserDebugParameter("IK Target Y (m)", -0.30, -0.10, -0.18)
            self.z_slider = p.addUserDebugParameter("IK Target Z (m)", 0.01, 0.30, 0.08)
            self.rail_slider = p.addUserDebugParameter("Rail target (mm)", self._rail_min_mm, self._rail_max_mm,
                                                       self._rail_min_mm)
            self.btn_rail = p.addUserDebugParameter("RAIL: GO TO TARGET", 1, 0, 0)
            self.btn_rail_home = p.addUserDebugParameter("ARM + RAIL HOME (FULL HOME)", 1, 0, 0)
            self._last = {b: p.readUserDebugParameter(b) for b in (self.btn_home, self.btn_scan, self.btn_mode,
                                                                    self.btn_neutral, self.btn_rail,
                                                                    self.btn_rail_home)}
            self._r = p.readUserDebugParameter
        elif self.mode == "opencv":
            cv = _CvSliders()
            self.speed_slider = cv.add("Speed x100", 0.1, 2.0, self.defaults.speed, 100)
            self.z_floor_slider = cv.add("Table Z mm", self.z_floor_min, 0.08, self.defaults.z_floor, 1000)
            self.z_trim_slider = cv.add("Touch Z offset mm", -0.04, 0.10, self.defaults.z_offset, 1000)
            self.use_table_z_lock = cv.add("Lock marker Z", 0, 1, 1, 1)
            self.obj_h_slider = cv.add("Object height mm", 0.002, 0.12, self.defaults.object_height, 1000)
            self.pick_trim_slider = cv.add("Pick Z trim mm (- lower)", -0.03, 0.05, self.defaults.pick_z_trim, 1000)
            short = ["S1 base deg", "S2 shoulder deg", "S3 elbow deg", "S4 wrist deg", "S5 roll deg", "S6 grip us"]
            self.j_sliders = [cv.add(sn, lo, hi, v, 1) for sn, (_, lo, hi, v) in zip(short, joint_specs)]
            self.x_slider = cv.add("IK X mm", -0.22, 0.22, 0.0, 1000)
            self.y_slider = cv.add("IK Y mm", -0.30, -0.10, -0.18, 1000)
            self.z_slider = cv.add("IK Z mm", 0.01, 0.30, 0.08, 1000)
            self.rail_slider = cv.add("Rail target mm (Shift+R)", self._rail_min_mm, self._rail_max_mm,
                                      self._rail_min_mm, 1)
            self._r = cv.read
            print("[PANEL] PyBullet is headless - sliders are in the 'Arm Controls' window")

    def read(self) -> LiveParams:
        if self.mode == "none":
            return self.defaults
        r = self._r
        return LiveParams(z_floor=float(r(self.z_floor_slider)), z_offset=float(r(self.z_trim_slider)),
                          speed=max(0.1, float(r(self.speed_slider))), lock_table_z=r(self.use_table_z_lock) >= 0.5,
                          object_height=max(0.002, float(r(self.obj_h_slider))),
                          pick_z_trim=float(r(self.pick_trim_slider)))

    @property
    def has_sliders(self) -> bool:
        return self.mode != "none"

    def joint_sliders_rad(self) -> np.ndarray:
        if self.mode == "none":
            return np.radians(np.array(self._joint_defaults[:5]))
        return np.array([np.radians(self._r(self.j_sliders[i])) for i in range(5)])

    def gripper_slider_us(self) -> int:
        return int(self._joint_defaults[5] if self.mode == "none" else self._r(self.j_sliders[5]))

    def rail_target_mm(self):
        """v12.14: value of the rail target slider (None without sliders). Moving it does NOT move the rail."""
        if self.mode == "none" or self.rail_slider is None:
            return None
        return float(self._r(self.rail_slider))

    def ik_xyz(self) -> List[float]:
        if self.mode == "none":
            return list(self._ik_defaults)
        return [self._r(s) for s in (self.x_slider, self.y_slider, self.z_slider)]

    def pressed_buttons(self) -> List[str]:
        if self.mode != "pybullet":
            return []
        out = []
        for name, b in (("home", self.btn_home), ("scan", self.btn_scan), ("mode", self.btn_mode),
                        ("neutral", self.btn_neutral), ("rail_go", self.btn_rail),
                        ("rail_home", self.btn_rail_home)):
            v = p.readUserDebugParameter(b)
            if v != self._last[b]:
                self._last[b] = v
                out.append(name)
        return out

    def keyboard_events(self) -> List[int]:
        if self.mode != "pybullet":
            return []  # OpenCV windows deliver keys through cv2.waitKey already
        return [k for k, st in p.getKeyboardEvents().items() if st & p.KEY_WAS_TRIGGERED]
