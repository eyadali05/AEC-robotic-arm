"""
Grasp / place planner.

This arm's elbow and wrist-pitch can only bend 0..90 deg and the TCP sits ~19 cm past the wrist axis,
so at table height every radius admits only a narrow band of approach angles (see README "Reach map").
The planner therefore searches, instead of assuming a fixed top-down grasp:

  1. grasp elevation  e_g  from 90 deg (straight down) towards `min_approach_elev_deg`
  2. pre-grasp stand-off along the approach axis, allowing its elevation e_p to differ from e_g by up to
     `max_elev_change_deg` (the descent blends position AND elevation - straight line in position)
  3. a straight lift (elevation free within the same tolerance), falling back to the pre-grasp
  4. wrist clearance above the table for every pose and for the intermediate line points

and scores feasible candidates with

     cost = (90 - e_g)/90 + 0.3*|e_p - e_g|/90 + w_torque * peak_shoulder_torque / stall + limit penalty

If no orientation-constrained grasp exists, a position-only fallback (redundancy resolved by the shoulder
relief cost) is tried so the arm still *attempts* reachable objects.

v12 camera-aware approach (`approach` config section):
  * SIGHT-LINE descent (default): the pre-grasp lies on the camera's line of sight through the grasp point, the
    descent keeps the gripper orientation fixed and moves along that line, so the object stays on the '+'
    crosshair (image centre, far from every edge and above the jaws) for the whole approach - the same geometry
    that makes the v9 marker touch reliable. Measured on this arm: the sight line is 29 deg off the finger axis and
    72-86 deg below horizontal; the open fingers move inside their own slot plane, so they do not hit the object.
  * ROLL POLICY: object-axis alignment is enabled for picks, but the wrist turn is capped to a small configurable
    delta from its scan-time angle. The camera-visible approach keeps `roll_vis` at the baseline; the wrist turns
    to the limited grasp roll only at `tcp_align`, just above the object, after visual alignment is complete.
  * VISIBILITY SCORE: every candidate is checked by projecting the object into the camera at the pre-grasp and
    along the descent (inside the image with a margin, above the jaws, outside the model's self-occlusion
    region); candidates whose object would leave the useful image are rejected / penalised.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..config import ArmConfig
from ..types import GraspPlan, ObjectTarget
from .engine import SHOULDER, KinematicsEngine


def _radial_reach_trim_xy(xy: np.ndarray, trim_m: float) -> np.ndarray:
    """Shift a pick TCP slightly farther from the base; leave the measured object coordinate unchanged."""
    point = np.asarray(xy, dtype=np.float64).reshape(2).copy()
    radius = float(np.linalg.norm(point))
    trim = float(trim_m)
    if abs(trim) > 1e-12 and radius > 1e-6:
        point += point * (trim / radius)
    return point


class GraspPlanner:
    def __init__(self, kin: KinematicsEngine, cfg: ArmConfig):
        self.kin = kin
        self.cfg = cfg
        self._rings_cache: Dict[Tuple[float, float], Dict[str, float]] = {}
        # camera intrinsics for the visibility check (set by the app / harness from the calibration file)
        self.K = np.array([[950.0, 0.0, 640.0], [0.0, 950.0, 360.0], [0.0, 0.0, 1.0]])
        self.D = np.zeros(5)
        self.img_size = (1280, 720)
        self._plan_cache: Dict[tuple, Tuple[GraspPlan, str]] = {}

    @property
    def P(self) -> dict:
        return self.cfg.section("pick")

    @property
    def A(self) -> dict:
        return self.cfg.section("approach")

    # ------------------------------------------------------------------ v12 camera-aware helpers
    def sight_dir(self, q: np.ndarray) -> np.ndarray:
        """Unit vector from the (effective) camera centre through the TCP for joint vector q."""
        tcp = self.kin.get_tcp_pose(q)
        o, _ = self.kin.effective_camera_pose(q, self.K)
        d = tcp - o
        return d / max(float(np.linalg.norm(d)), 1e-9)

    def vis_score(self, q: np.ndarray, pt: np.ndarray) -> float:
        """
        1 = the point projects onto the '+' crosshair, 0 = outside the useful image (margin, jaw band, self-occluded).
        Linear in the distance from the crosshair, relative to the largest distance that is still useful.
        """
        img = self.kin.project_base_points([np.asarray(pt, dtype=np.float64)], self.K, self.D, q=q, allow_partial=True)
        if img is None or np.isnan(img).any():
            return 0.0
        u, v = float(img[0][0]), float(img[0][1])
        W, H = self.img_size
        m = float(self.A.get("image_margin_px", 60))
        jaw_top = 0.80 * H                                  # the jaws occupy the bottom ~20 % of the image
        if not (m <= u <= W - m and m <= v <= jaw_top - 0.5 * m):
            return 0.0
        if self.kin.image_fraction_hidden(q, self.K, self.D, (u, v), margin_px=20.0) > 0:
            return 0.0
        cu, cv = self.cfg.get("gripper_crosshair_px", [W * 0.55, H * 0.5])
        dmax = max(np.hypot(max(cu - m, W - m - cu), max(cv - m, jaw_top - 0.5 * m - cv)), 1.0)
        return float(np.clip(1.0 - np.hypot(u - cu, v - cv) / dmax, 0.0, 1.0))

    def roll_policy(self, q_g: np.ndarray, xy: np.ndarray, e_g: float, target: ObjectTarget,
                    mode: str, seed_roll: float) -> Tuple[float, float]:
        """(roll at the grasp, roll while the camera must see the object)."""
        A = self.A
        if mode == "place":
            return seed_roll, seed_roll                     # keep the held object's orientation
        if bool(A.get("limit_pick_roll", True)):
            lo_deg = float(A.get("pick_roll_min_deg", -90.0))
            hi_deg = float(A.get("pick_roll_max_deg", 90.0))
            if lo_deg > hi_deg:
                lo_deg, hi_deg = hi_deg, lo_deg
            lo = max(self.kin.limits.lo[4], np.radians(lo_deg))
            hi = min(self.kin.limits.hi[4], np.radians(hi_deg))
        else:
            lo, hi = self.kin.limits.lo[4], self.kin.limits.hi[4]
        if lo > hi:
            # Invalid user interval: fail closed to the joint's existing calibrated limits.
            lo, hi = self.kin.limits.lo[4], self.kin.limits.hi[4]
        rotate_to_baseline = bool(A.get("rotate_to_pick_baseline", True))
        baseline_deg = (float(self.P.get("start_roll_deg", 0.0)) if rotate_to_baseline
                        else float(np.degrees(seed_roll)))
        # When rotation-to-baseline is disabled, preserve the wrist's actual current angle. Do not force
        # it into the configured interval before the camera has seen the object. Any NEW orientation-driven
        # roll request is still constrained to [lo, hi] below.
        base_roll = (float(np.clip(np.radians(baseline_deg), lo, hi)) if rotate_to_baseline
                     else float(np.clip(np.radians(baseline_deg), self.kin.limits.lo[4], self.kin.limits.hi[4])))
        # Cap the requested rotation RELATIVE to the actual scan-time wrist angle. This is safer than an
        # absolute +/- angle limit because a calibrated arm may have a non-zero baseline.
        max_delta = np.radians(max(0.0, float(A.get("max_pick_roll_delta_deg", 15.0))))
        roll_lo = max(lo, base_roll - max_delta)
        roll_hi = min(hi, base_roll + max_delta)
        if roll_lo > roll_hi:
            # The configured absolute interval excludes the current baseline. Do not snap to that interval;
            # preserve the current wrist angle rather than violating the relative camera-safe delta.
            roll_lo = roll_hi = base_roll
        if (not bool(A.get("allow_final_roll_alignment", True)) or target.long_axis_xy is None):
            roll = base_roll
        else:
            q0 = np.asarray(q_g, dtype=np.float64).copy()
            q0[4] = base_roll                            # choose the equivalent grasp roll nearest the baseline
            desired = self.kin.roll_for_closing_dir(q0, self._closing_dir(xy, e_g, target.long_axis_xy))
            # The finger closing axis is pi-periodic. Choose an equivalent roll inside the limited interval;
            # never command a large wrist turn just to match a strongly rotated object.
            equivalents = [desired + k * np.pi for k in range(-2, 3)]
            feasible = [r for r in equivalents if roll_lo - 1e-6 <= r <= roll_hi + 1e-6]
            roll = (min(feasible, key=lambda r: abs(r - base_roll)) if feasible
                    else float(np.clip(desired, roll_lo, roll_hi)))
            deadband = np.radians(max(0.0, float(A.get("roll_deadband_deg", 2.5))))
            if abs(roll - base_roll) < deadband:
                roll = base_roll
        safe = np.radians(float(A.get("camera_safe_roll_deg", 3.0)))
        # The camera remains fixed to the S5 body. Keep this baseline while tracking; only move farther from it
        # at final approach, after ALIGN has confirmed that the object is visible.
        roll_vis = roll if (abs(roll - base_roll) <= safe or not A.get("keep_roll_zero", True)) else base_roll
        return float(roll), float(roll_vis)

    # ------------------------------------------------------------------ geometry helpers
    @staticmethod
    def approach_vector(xy: np.ndarray, elev: float) -> np.ndarray:
        r = np.array([xy[0], xy[1], 0.0])
        n = np.linalg.norm(r)
        r_hat = r / n if n > 1e-6 else np.array([0.0, -1.0, 0.0])
        return np.cos(elev) * r_hat + np.sin(elev) * np.array([0.0, 0.0, -1.0])

    def clearance_ok(self, q: np.ndarray, table_z: float) -> bool:
        frames = self.kin.model.joint_frames(q)
        o, _ = self.kin.model.joint_axes_world(frames)
        wz = float(self.P["wrist_clearance_m"])
        cam_pos, _ = self.kin._cam_from_frames(frames)
        tcp = self.kin.model.frame(q, "tcp_link", frames)[:3, 3]
        return bool(o[3][2] >= table_z + wz and o[4][2] >= table_z + wz and cam_pos[2] >= table_z + wz
                    and tcp[2] >= table_z + 0.5 * float(self.P["table_clearance_m"]))

    def ik(self, tcp, elev, roll, seed) -> Tuple[np.ndarray, bool, float]:
        tol_p = float(self.P["ik_pos_tol_m"])
        tol_a = np.radians(float(self.P["ik_ang_tol_deg"]))
        q, pe, ee = self.kin.solve_ik_approach(tcp, elev, roll, q_seed=seed)
        if seed is not None and (pe > tol_p or ee > tol_a):
            q2, pe2, ee2 = self.kin.solve_ik_approach(tcp, elev, roll, q_seed=None)
            if pe2 + 0.05 * ee2 < pe + 0.05 * ee:
                q, pe, ee = q2, pe2, ee2
        return q, (pe <= tol_p and ee <= tol_a), pe

    def _closing_dir(self, xy: np.ndarray, elev: float, long_axis: Optional[np.ndarray]) -> np.ndarray:
        if long_axis is not None and elev >= np.radians(55.0):
            la = np.asarray(long_axis, dtype=np.float64)
            return np.array([-la[1], la[0], 0.0])            # close across the object's short side
        r = np.array([xy[0], xy[1], 0.0])
        r /= max(np.linalg.norm(r), 1e-6)
        return np.array([-r[1], r[0], 0.0])                  # horizontal, perpendicular to the arm plane

    def _search_elev(self, tcp: np.ndarray, e_ref: float, roll: float, seed: np.ndarray, table_z: float,
                     max_change: float) -> Optional[Tuple[float, np.ndarray]]:
        """Closest elevation to e_ref (within max_change) at which tcp is reachable with clearance."""
        step = np.radians(2.5)
        offs = [0.0]
        k = 1
        while k * step <= max_change + 1e-9:
            offs += [k * step, -k * step]
            k += 1
        min_e = np.radians(float(self.P["min_approach_elev_deg"])) - np.radians(10)
        for d in offs:
            e = e_ref + d
            if e > np.pi / 2 + 1e-9 or e < min_e:
                continue
            q, ok, _ = self.ik(tcp, e, roll, seed)
            if ok and self.clearance_ok(q, table_z):
                return e, q
        return None

    def _search_elev_min_load(self, tcp: np.ndarray, e_ref: float, roll: float, seed: np.ndarray, table_z: float,
                              max_change: float, payload_kg: float) -> Optional[Tuple[float, np.ndarray]]:
        """
        v12.10 lift assist: among verified elevations near e_ref, choose the wrist/elbow posture that minimizes
        estimated peak SHOULDER (S2) gravity torque over the transition, not just at the endpoint. The path score
        is an open-loop model estimate; it cannot measure cable tension, servo current, or real payload mass.
        """
        step = np.radians(2.5)
        offs = [0.0]
        k = 1
        while k * step <= max_change + 1e-9:
            offs += [k * step, -k * step]
            k += 1
        min_e = np.radians(float(self.P["min_approach_elev_deg"])) - np.radians(10)
        best = None
        samples = max(3, int(self.P.get("lift_torque_path_samples", 9)))
        payload = max(0.0, float(payload_kg)) * max(1.0, float(self.P.get("lift_payload_factor", 1.20)))
        for d in offs:
            e = e_ref + d
            if e > np.pi / 2 + 1e-9 or e < min_e:
                continue
            q, ok, _ = self.ik(tcp, e, roll, seed)
            if not (ok and self.clearance_ok(q, table_z)):
                continue
            # Evaluate the actual intended lift geometry: vertical TCP interpolation while approach elevation
            # changes smoothly from the grasp angle to this candidate. Solve each intermediate pose with the
            # previous solution as the seed, just like the compiled Cartesian path. Reject candidates whose
            # intermediate IK/clearance fails instead of scoring only an endpoint or a fictitious joint chord.
            torques = []
            tcp_start = self.kin.get_tcp_pose(seed)
            q_prev = np.asarray(seed, dtype=np.float64).copy()
            path_ok = True
            for alpha in np.linspace(0.0, 1.0, samples):
                tcp_sample = tcp_start + float(alpha) * (np.asarray(tcp, dtype=np.float64) - tcp_start)
                e_sample = float(e_ref) + float(alpha) * (float(e) - float(e_ref))
                if alpha >= 1.0 - 1e-9:
                    q_sample = q
                else:
                    q_sample, ok_sample, _ = self.ik(tcp_sample, e_sample, roll, q_prev)
                    if not ok_sample:
                        path_ok = False
                        break
                if not self.clearance_ok(q_sample, table_z):
                    path_ok = False
                    break
                q_prev = np.asarray(q_sample, dtype=np.float64).copy()
                torques.append(abs(float(self.kin.model.gravity_torques(q_sample, payload)[SHOULDER])))
            if not path_ok or len(torques) != samples:
                continue
            peak = max(torques)
            mean_sq = float(np.mean(np.square(torques)))
            # Peak torque dominates; mean-square breaks near-ties in favor of a less-loaded overall transition.
            score = peak + 0.08 * np.sqrt(mean_sq)
            key = (round(score, 4), abs(d))
            if best is None or key < best[0]:
                best = (key, e, q)
        return None if best is None else (best[1], best[2])

    def _gripper_pulses(self, target: ObjectTarget, mode: str) -> Tuple[Optional[int], Optional[int], str]:
        """
        Open / close pulses for the gripper (v11 rules, merged in v12):
        a width measured from a FLAT (oblique) camera view is only a hint - untrusted widths never refuse a pick:
        the gripper opens fully and the width is re-measured from above (ALIGN_WITH_OBJECT), where it is trusted.
        """
        P = self.P
        if mode != "pick":
            return int(self.cfg["gripper_open_us"]), int(self.kin.gripper_us), ""
        w = target.width_m
        w_open_max = float(self.cfg["gripper_open_width_m"])
        tol = float(P.get("width_tolerance_m", 0.008))
        trusted = bool(getattr(target, "width_trusted", False))
        forced = bool(getattr(target, "force", False))
        if w is not None and trusted and not forced and w > w_open_max + tol:
            return None, None, (f"object ~{w*100:.1f}cm wider than gripper opening {w_open_max*100:.1f}cm "
                                f"(Shift+click to try anyway)")
        # Competition fix: ALWAYS open the gripper all the way for a pick. Opening only "measured width +
        # open_margin_m" left the jaws too narrow whenever the camera under-measured the object (and made the
        # opening differ from pick to pick). The close / squeeze and the too-wide check below are unchanged.
        open_w = w_open_max
        if w is None or w >= w_open_max:
            close_us = int(self.cfg["gripper_closed_us"])
        else:
            close_us = self.kin.limits.gripper_width_to_us(max(0.0, w - float(P["squeeze_m"])))
            if not trusted:                                       # width is uncertain: bias closer to the safe closed endpoint
                bias = float(np.clip(P.get("untrusted_close_bias", 0.60), 0.0, 1.0))
                closed_us = int(self.cfg["gripper_closed_us"])
                close_us = int(round((1.0 - bias) * close_us + bias * closed_us))
        return self.kin.limits.gripper_width_to_us(open_w), close_us, ""

    def _grasp_height_ratio(self, label: str) -> float:
        """Resolve a safe per-label grasp-height fraction; longest matching label wins."""
        default = float(self.P.get("grasp_height_ratio", 0.45))
        profiles = self.P.get("grasp_height_ratio_profiles", {})
        label_n = str(label).strip().lower()
        matches = []
        if isinstance(profiles, dict):
            for token, value in profiles.items():
                token_n = str(token).strip().lower()
                try:
                    ratio = float(value)
                except (TypeError, ValueError):
                    continue
                if token_n and token_n in label_n and np.isfinite(ratio) and 0.10 <= ratio <= 0.90:
                    matches.append((len(token_n), ratio))
        return float(max(matches, key=lambda item: item[0])[1]) if matches else default

    # ------------------------------------------------------------------ main entry
    def plan(self, target: ObjectTarget, q_seed: np.ndarray, mode: str = "pick",
             z_trim: float = 0.0, held_height: Optional[float] = None) -> Tuple[Optional[GraspPlan], str]:
        P = self.P
        xy = np.asarray(target.xy, dtype=np.float64)
        table_z = float(target.table_z)
        h = float(held_height if (mode == "place" and held_height) else target.height_m)
        grasp_ratio = self._grasp_height_ratio(target.label)
        tcp_z = table_z + max(float(P["table_clearance_m"]), grasp_ratio * h) + z_trim
        if mode == "place":
            tcp_z += 0.008  # release slightly above the surface
        # Pick-only empirical correction for the observed small real-arm under-reach. This offsets the TCP goal,
        # not the detected object's base coordinate and not any individual servo calibration.
        trim = float(P.get("reach_trim_m", 0.0)) if mode == "pick" else 0.0
        tcp_xy = _radial_reach_trim_xy(xy, trim)
        tcp_goal = np.array([tcp_xy[0], tcp_xy[1], tcp_z])
        r = float(np.hypot(xy[0], xy[1]))

        open_us, close_us, why = self._gripper_pulses(target, mode)
        if open_us is None:
            return None, why

        stall = self.kin.stall_nm
        w_t = float(self.cfg.section("shoulder_relief").get("approach_torque_weight", 0.6))
        obj_kg = float(P["payload_kg"])
        max_change = np.radians(float(P.get("max_elev_change_deg", 20.0)))
        step = max(1.0, float(P["approach_step_deg"]))
        elevs = np.radians(np.arange(90.0, float(P["min_approach_elev_deg"]) - 1e-6, -step))
        seed = np.asarray(q_seed, dtype=np.float64).copy()
        if mode == "pick":
            A = self.A
            if A.get("rotate_to_pick_baseline", True):
                requested_roll = float(P.get("start_roll_deg", 0.0))
                if A.get("limit_pick_roll", True):
                    rlo, rhi = float(A.get("pick_roll_min_deg", -90.0)), float(A.get("pick_roll_max_deg", 90.0))
                    if rlo > rhi:
                        rlo, rhi = rhi, rlo
                    rlo = max(self.kin.limits.lo[4], np.radians(rlo))
                    rhi = min(self.kin.limits.hi[4], np.radians(rhi))
                    seed[4] = float(np.clip(np.radians(requested_roll), rlo, rhi)) if rlo <= rhi else \
                              float(np.clip(seed[4], self.kin.limits.lo[4], self.kin.limits.hi[4]))
                else:
                    seed[4] = float(np.clip(np.radians(requested_roll),
                                            self.kin.limits.lo[4], self.kin.limits.hi[4]))
            else:
                # No preliminary wrist motion: use the measured/current S5 angle as the camera-visible baseline.
                seed[4] = float(np.clip(seed[4], self.kin.limits.lo[4], self.kin.limits.hi[4]))

        best: Optional[Tuple[float, GraspPlan]] = None
        reasons: Dict[str, int] = {}

        def fail(k: str):
            reasons[k] = reasons.get(k, 0) + 1

        A = self.A
        want_sight = str(A.get("mode", "sightline")).lower() == "sightline" and mode == "pick"
        min_vis = float(A.get("min_vis_score", 0.35)) if mode == "pick" else 0.0
        obj_pt = np.array([xy[0], xy[1], table_z + 0.5 * h])
        for e_g in elevs:
            e_g = float(e_g)
            q_g, ok, _ = self.ik(tcp_goal, e_g, float(seed[4]), None)
            if not ok:
                fail("out of reach")
                continue
            roll, roll_vis = self.roll_policy(q_g, xy, e_g, target, mode, float(seed[4]))
            q_g, ok, _ = self.ik(tcp_goal, e_g, roll, q_g)
            if not ok:
                fail("roll limit")
                continue
            if not self.clearance_ok(q_g, table_z):
                fail("wrist would hit the table")
                continue
            q_gv = q_g.copy()
            q_gv[4] = roll_vis                               # same pose, camera-safe roll (camera does not roll)
            a = self.approach_vector(xy, e_g)
            cand = None
            if want_sight:
                cand = self._sightline_approach(tcp_goal, e_g, roll_vis, q_gv, table_z, h, obj_pt)
                if cand is None:
                    fail("sight-line descent infeasible")
            if cand is None:
                cand = self._axis_approach(tcp_goal, a, e_g, roll_vis, q_gv, table_z, max_change, obj_pt)
                if cand is None:
                    fail("no pre-grasp stand-off / approach line infeasible")
                    continue
            kind, tcp_pre, e_p, q_p, sdir, vis = cand
            if vis < min_vis:
                fail(f"object would leave the camera view during the approach (vis {vis:.2f})")
                continue
            tcp_lift = tcp_goal + np.array([0.0, 0.0, float(P["lift_height_m"])])
            lift = None
            if mode == "pick" and bool(P.get("lift_torque_assist", True)):
                # v12.6: the lift is the most loaded shoulder pose; pick the wrist/elbow posture that unloads it
                lift = self._search_elev_min_load(tcp_lift, e_g, roll_vis, q_gv, table_z,
                                                  max_change + np.radians(10), obj_kg)
            if lift is None:
                lift = self._search_elev(tcp_lift, e_g, roll_vis, q_gv, table_z, max_change + np.radians(10))
            if lift is None:
                tcp_lift, e_l, q_l = tcp_pre.copy(), e_p, q_p.copy()
            else:
                e_l, q_l = lift
            pays = (obj_kg, obj_kg, obj_kg) if mode == "place" else (0.0, 0.0, obj_kg)
            peak = max(abs(float(self.kin.model.gravity_torques(q, m)[SHOULDER]))
                       for q, m in zip((q_p, q_g, q_l), pays))
            margin = float(np.min(self.kin.limits.margin_ratio(q_g)[:4]))
            cost = ((np.pi / 2 - e_g) / (np.pi / 2) + 0.3 * abs(e_p - e_g) / (np.pi / 2)
                    + w_t * peak / stall + 0.15 * max(0.0, 0.1 - margin) + 0.4 * (1.0 - vis))
            plan = GraspPlan(e_g, a, roll, tcp_goal.copy(), tcp_pre, tcp_lift, q_p, q_g, q_l,
                             int(open_us), int(close_us), peak)
            plan.elev_pre, plan.elev_lift, plan.mode = float(e_p), float(e_l), "approach"
            plan.approach_kind, plan.sight, plan.roll_vis, plan.vis_score = kind, sdir, float(roll_vis), float(vis)
            if abs(roll - roll_vis) > np.radians(2.0):
                top = table_z + h + float(A.get("roll_align_above_m", 0.012))
                d = sdir if sdir is not None else a
                if d[2] < -1e-3 and top > tcp_goal[2]:
                    plan.tcp_align = tcp_goal - d * ((top - tcp_goal[2]) / -d[2])
                    q_al, ok_al, _ = self.ik(plan.tcp_align, e_g, roll_vis, q_gv)
                    plan.q_align = q_al if ok_al else None
                plan.notes.append(f"wrist turns {np.degrees(roll_vis):.0f}->{np.degrees(roll):.0f}deg just above the "
                                  f"object (camera stays clear before that)")
            if peak > stall:
                plan.notes.append(f"shoulder load {peak:.2f}Nm > stall {stall:.2f}Nm (expect sag)")
            if best is None or cost < best[0]:
                best = (cost, plan)
            elif best is not None and e_g < best[1].elev_rad - np.radians(30):
                break

        if best is None:
            fb = self._plan_free(target, tcp_goal, seed, table_z, open_us, close_us, mode)
            if fb is not None:
                return fb, "ok (position-only fallback)"
            why = max(reasons, key=reasons.get) if reasons else "no solution"
            return None, f"unreachable at r={r*100:.1f}cm ({why})"
        return best[1], "ok"

    def _sightline_approach(self, tcp_goal, e_g, roll_vis, q_gv, table_z, h, obj_pt):
        """
        Pre-grasp on the camera ray through the grasp point. The gripper elevation is kept at e_g where the arm can
        (then the camera ray IS the motion direction and the object stays exactly on the crosshair); where joint
        limits forbid that, the closest elevation within `approach.sight_elev_tol_deg` is used and blended in -
        the visibility score along the line decides whether that is still acceptable.
        """
        sdir = self.sight_dir(q_gv)
        if sdir[2] > -0.2:                                   # ray not pointing down: no sensible descent
            return None
        dist = float(self.A.get("pre_dist_m", 0.07))
        tcp_pre = tcp_goal - sdir * dist
        pre = self._search_elev(tcp_pre, e_g, roll_vis, q_gv, table_z,
                                np.radians(float(self.A.get("sight_elev_tol_deg", 10.0))))
        if pre is None:
            return None
        e_p, q_p = pre
        vis = self.vis_score(q_p, obj_pt)
        q_prev = q_p
        for s_ in (0.33, 0.66):
            q_prev, ok_l, _ = self.ik(tcp_pre + s_ * (tcp_goal - tcp_pre), e_p + s_ * (e_g - e_p), roll_vis, q_prev)
            if not ok_l or not self.clearance_ok(q_prev, table_z):
                return None
            vis = min(vis, self.vis_score(q_prev, obj_pt))
        return "sightline", tcp_pre, e_p, q_p, sdir, vis

    def _axis_approach(self, tcp_goal, a, e_g, roll_vis, q_gv, table_z, max_change, obj_pt):
        """v10/v11 approach: pre-grasp on the finger axis (elevation may blend by max_change)."""
        tcp_pre = tcp_goal - a * float(self.P["pregrasp_dist_m"])
        pre = self._search_elev(tcp_pre, e_g, roll_vis, q_gv, table_z, max_change)
        if pre is None:
            return None
        e_p, q_p = pre
        q_prev = q_p
        for s_ in (0.33, 0.66):
            q_prev, ok_l, _ = self.ik(tcp_pre + s_ * (tcp_goal - tcp_pre), e_p + s_ * (e_g - e_p), roll_vis, q_prev)
            if not ok_l or not self.clearance_ok(q_prev, table_z):
                return None
        return "axis", tcp_pre, e_p, q_p, None, self.vis_score(q_p, obj_pt)

    def _plan_free(self, target: ObjectTarget, tcp_goal: np.ndarray, seed: np.ndarray, table_z: float,
                   open_us: int, close_us: int, mode: str) -> Optional[GraspPlan]:
        """Position-only grasp: the arm's spare DOF is used to minimise shoulder torque."""
        P = self.P
        q_g, pe = self.kin.solve_ik(tcp_goal, q_seed=seed, w_gaze=0.0, iters=60)
        if pe > float(P["ik_pos_tol_m"]) or not self.clearance_ok(q_g, table_z):
            return None
        e_g = self.kin.approach_elevation(q_g)
        a = self.approach_vector(target.xy, e_g)
        tcp_pre = tcp_goal - a * float(P["pregrasp_dist_m"])
        q_p, pe_p = self.kin.solve_ik(tcp_pre, q_seed=q_g, w_gaze=0.0, iters=60)
        if pe_p > float(P["ik_pos_tol_m"]):
            tcp_pre = tcp_goal + np.array([0.0, 0.0, 0.04])
            q_p, pe_p = self.kin.solve_ik(tcp_pre, q_seed=q_g, w_gaze=0.0, iters=60)
            if pe_p > float(P["ik_pos_tol_m"]):
                return None
        peak = max(abs(float(self.kin.model.gravity_torques(q)[SHOULDER])) for q in (q_p, q_g))
        plan = GraspPlan(e_g, a, float(seed[4]), tcp_goal.copy(), tcp_pre, tcp_pre.copy(), q_p, q_g, q_p.copy(),
                         int(open_us), int(close_us), peak, ["position-only fallback (approach angle not controlled)"])
        plan.elev_pre = self.kin.approach_elevation(q_p)
        plan.elev_lift = plan.elev_pre
        plan.mode = "free"
        plan.roll_vis = plan.roll            # free fallback keeps the current roll the whole way
        plan.vis_score = self.vis_score(q_p, np.array([target.xy[0], target.xy[1], table_z + 0.5 * target.height_m]))
        return plan

    # ------------------------------------------------------------------ reach rings for the HUD
    def _reach_signature(self, table_z: float, obj_h: float) -> str:
        """Everything the reach rings depend on -> a disk-cache key (recomputed if any of it changes)."""
        P = self.P
        parts = {
            "z": round(table_z, 4), "h": round(obj_h, 4),
            "lo": np.round(self.kin.limits.lo, 4).tolist(), "hi": np.round(self.kin.limits.hi, 4).tolist(),
            "pick": {k: P.get(k) for k in ("table_clearance_m", "grasp_height_ratio", "grasp_height_ratio_profiles", "min_approach_elev_deg",
                                           "wrist_clearance_m", "ik_pos_tol_m", "ik_ang_tol_deg", "reach_trim_m",
                                           "start_roll_deg")},
            "tcp": self.cfg.get("tcp_ahead_of_camera_m"), "s5": self.cfg.get("fixed_s5_deg"),
            "geom": [np.round(T, 4).tolist() for T in self.kin.model.joint_frames(np.zeros(5))],   # URDF geometry
            "v": 1,
        }
        return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()

    def reach_profile(self, table_z: float, obj_h: float, cache_path: Optional[str] = None) -> Dict[str, float]:
        """
        Radii (from the base axis) where a grasp at table height is possible:
          any_in / any_out   - some approach angle works
          steep_in/steep_out - an approach of >= 65 deg below horizontal works (best for flat objects)
        v10.2: optionally cached on disk (cache_path) - it is ~600 IK solves and used to run on every start-up.
        """
        key = (round(table_z, 3), round(obj_h, 3))
        if key in self._rings_cache:
            return self._rings_cache[key]
        sig = self._reach_signature(table_z, obj_h) if cache_path else ""
        if cache_path and os.path.exists(cache_path):
            try:
                with open(cache_path, "r") as f:
                    stored = json.load(f)
                if sig in stored:
                    prof = dict(stored[sig])
                    prof["best_elev_deg"] = {float(r): float(e) for r, e in prof.get("best_elev_deg", {}).items()}
                    self._rings_cache[key] = prof
                    return prof
            except Exception:
                pass
        prof = self._compute_reach_profile(table_z, obj_h)
        self._rings_cache[key] = prof
        if cache_path:
            try:
                stored = {}
                if os.path.exists(cache_path):
                    with open(cache_path, "r") as f:
                        stored = json.load(f)
                stored = dict(list(stored.items())[-7:])        # keep a handful of table heights
                stored[sig] = {**prof, "best_elev_deg": {str(r): e for r, e in prof["best_elev_deg"].items()}}
                os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
                with open(cache_path, "w") as f:
                    json.dump(stored, f)
            except Exception:
                pass
        return prof

    def _compute_reach_profile(self, table_z: float, obj_h: float) -> Dict[str, float]:
        P = self.P
        z = table_z + max(float(P["table_clearance_m"]), float(P["grasp_height_ratio"]) * obj_h)
        elevs = np.radians(np.arange(90.0, float(P["min_approach_elev_deg"]) - 1e-6, -5.0))
        best_elev = {}
        reach_trim = float(P.get("reach_trim_m", 0.0))
        # v12.6: the same wrist roll the pick planner starts with (start_roll_deg). The old profile used roll 0, so
        # the OUT OF REACH label and the planner could disagree near the far edge of the band.
        roll0 = float(np.clip(np.radians(float(P.get("start_roll_deg", 0.0))),
                              self.kin.limits.lo[4], self.kin.limits.hi[4]))
        for r in np.arange(0.06, 0.56, 0.01):
            # r labels the actual object radius; the pick TCP is commanded slightly farther out.
            tcp = np.array([0.0, -(float(r) + reach_trim), z])
            for e in elevs:
                q, ok, _ = self.ik(tcp, float(e), roll0, None)
                if ok and self.clearance_ok(q, table_z):
                    best_elev[float(r)] = float(np.degrees(e))
                    break
        rs = sorted(best_elev)
        steep = [r for r in rs if best_elev[r] >= 65.0]
        return {
            "any_in": rs[0] if rs else 0.0, "any_out": rs[-1] if rs else 0.0,
            "steep_in": steep[0] if steep else 0.0, "steep_out": steep[-1] if steep else 0.0,
            "best_elev_deg": best_elev,
        }
