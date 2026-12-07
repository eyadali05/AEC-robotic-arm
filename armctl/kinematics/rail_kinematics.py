"""
v12.14 linear rail (prismatic axis P1) - geometry and unit conversions.

Frames
------
* world  = URDF root (`rail_base_link`) = the arm base frame when the carriage is at mechanical zero
           (0 steps, the manual reference mark).
* base   = the existing arm base frame (`base_link`). EVERY v12.13 coordinate (markers, objects, table height,
           IK targets, hand-eye calibration) is expressed in this frame and stays valid while the rail stands still.

    T_world_base(d) = T_root->rail_joint  @  Trans(axis * d)  @  T_carriage->base

For the shipped URDF the two fixed transforms cancel, so T_world_base(d) = Trans(axis * d): with the rail at 0 the
seven-axis model is identical to the old six-joint model, and a world point p is seen from the base at
p_base = p - axis * d.

Units
-----
* firmware commands: integer stepper steps
* kinematics / URDF:  metres
* human-readable:     millimetres
All three come from ONE source (`rail.steps_per_mm` + `rail.min_steps` / `rail.max_steps`); nothing else stores a
second copy of the travel.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .urdf_model import URDFTree, make_T

RAIL_JOINT = "rail_joint"


@dataclass(frozen=True)
class RailUnits:
    steps_per_mm: float = 5.0
    min_steps: int = 0
    max_steps: int = 2600

    @classmethod
    def from_cfg(cls, cfg) -> "RailUnits":
        R = cfg.section("rail") if hasattr(cfg, "section") else dict(cfg or {})
        spm = float(R.get("steps_per_mm", 5.0))
        if not (0.1 <= spm <= 1000.0):
            raise ValueError(f"rail.steps_per_mm={spm} is not plausible")
        lo, hi = int(R.get("min_steps", 0)), int(R.get("max_steps", 2600))
        if hi <= lo:
            raise ValueError(f"rail.max_steps ({hi}) must be greater than rail.min_steps ({lo})")
        return cls(spm, lo, hi)

    # --- conversions -------------------------------------------------------------------------------------------
    def steps_to_mm(self, steps: float) -> float:
        return float(steps) / self.steps_per_mm

    def mm_to_steps(self, mm: float) -> int:
        return int(round(float(mm) * self.steps_per_mm))

    def steps_to_m(self, steps: float) -> float:
        return float(steps) / self.steps_per_mm / 1000.0

    def m_to_steps(self, m: float) -> int:
        return int(round(float(m) * 1000.0 * self.steps_per_mm))

    @property
    def min_mm(self) -> float:
        return self.steps_to_mm(self.min_steps)

    @property
    def max_mm(self) -> float:
        return self.steps_to_mm(self.max_steps)

    @property
    def min_m(self) -> float:
        return self.steps_to_m(self.min_steps)

    @property
    def max_m(self) -> float:
        return self.steps_to_m(self.max_steps)

    def in_range(self, steps: int) -> bool:
        return self.min_steps <= int(steps) <= self.max_steps


class RailGeometry:
    """Where the prismatic joint is and which way it moves, read from the URDF (the single source of truth)."""

    def __init__(self, tree: URDFTree, base_link: str = "base_link"):
        jt = tree.joints.get(RAIL_JOINT)
        self.present = jt is not None and jt.jtype == "prismatic"
        self.base_link = base_link
        if not self.present:
            self.axis_joint = np.array([1.0, 0.0, 0.0])
            self.T_pre = np.eye(4)
            self.T_post = np.eye(4)
            self.lower, self.upper = 0.0, 0.0
            self.R_world_base0 = np.eye(3)
            self.axis_world = self.axis_joint.copy()
            self.axis_base = self.axis_joint.copy()
            return
        self.axis_joint = jt.axis / max(np.linalg.norm(jt.axis), 1e-12)
        self.T_pre = tree.fixed_chain(tree.root_link, jt.parent) @ jt.T_origin   # world -> rail joint frame
        self.T_post = tree.fixed_chain(jt.child, base_link)                       # carriage -> arm base
        self.lower, self.upper = float(jt.lower), float(jt.upper)
        self.R_world_base0 = (self.T_pre @ self.T_post)[:3, :3]
        # direction of travel expressed in the ARM BASE frame (what the base-frame vision/planning code needs)
        self.axis_world = self.T_pre[:3, :3] @ self.axis_joint
        self.axis_base = self.R_world_base0.T @ self.axis_world

    def T_world_base(self, d: float) -> np.ndarray:
        if not self.present:
            return np.eye(4)
        return self.T_pre @ make_T(np.eye(3), self.axis_joint * float(d)) @ self.T_post

    def identity_at_zero(self, tol: float = 1e-9) -> bool:
        return bool(np.allclose(self.T_world_base(0.0), np.eye(4), atol=tol))

    def limits(self, units: Optional[RailUnits] = None) -> Tuple[float, float]:
        """Allowed displacement [m]: the intersection of the URDF limits and the configured step range."""
        if units is None:
            return self.lower, self.upper
        return max(self.lower, units.min_m), min(self.upper, units.max_m)
