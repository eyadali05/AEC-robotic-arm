"""
v12.14 rail-aware planning helpers.

1. `camera_footprint_along_rail` - how much of the table the wrist camera sees ALONG the rail axis at the scan pose,
   measured from the real calibration (K, D), the real camera model and the scan joint pose (no guessed FOV).
   The automatic scan spacing is (1 - overlap) x the NARROWEST footprint row inside the useful image area.
2. `scan_positions` - rail stops that cover the whole travel with that spacing, ordered to keep travel short.
3. `RailPositionPlanner` - picks the rail position from which the EXISTING six-joint grasp planner finds the most
   comfortable reachable grasp for an object at a fixed WORLD position:
       for each candidate d:  target_base = world - axis*d   ->  GraspPlanner.plan()  (IK, joint limits, table /
       wrist clearance, camera visibility, shoulder torque - the unchanged pick checks)
       cost = grasp cost (approach steepness, shoulder load, visibility, joint margins)
            + w_yaw * |base yaw| + w_travel * |d - d_now| / range + w_boundary * (near a travel limit)
            + w_view * (distance of the object from the image centre in the SCAN view)
   The object must also lie inside the useful image area of the scan pose at that rail position: after the move
   the unchanged auto-pick path re-confirms the target from fresh frames, so it has to be in view there.
   A candidate is only accepted when the real planner returns a plan, never because an IK residual is small.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from ..types import GraspPlan, ObjectTarget


def _pixel_on_plane(kin, K, D, q, u: float, v: float, z: float) -> Optional[np.ndarray]:
    xy = cv2.undistortPoints(np.array([[[float(u), float(v)]]], dtype=np.float32), K, D).reshape(2)
    o, R = kin.effective_camera_pose(q, K)
    d = R @ np.array([float(xy[0]), float(xy[1]), 1.0])
    if d[2] > -1e-6:
        return None
    t = (z - o[2]) / d[2]
    return o + t * d if t > 0 else None


def camera_footprint_along_rail(kin, K, D, q_scan, table_z: float, obj_h: float, img_size=(1280, 720),
                                margin_px: float = 60.0, axis_base: Optional[np.ndarray] = None
                                ) -> Tuple[Optional[float], dict]:
    """Narrowest width [m] (along the rail axis) of the useful image area projected onto the object plane."""
    W, H = img_size
    axis = kin.rail_axis_base() if axis_base is None else np.asarray(axis_base, dtype=np.float64)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    z = float(table_z) + 0.5 * float(obj_h)
    jaw_top = 0.80 * H                             # same useful-image rule as GraspPlanner.vis_score
    rows = [margin_px, 0.5 * (margin_px + jaw_top - 0.5 * margin_px), jaw_top - 0.5 * margin_px]
    widths, centres = [], []
    for v in rows:
        a = _pixel_on_plane(kin, K, D, q_scan, margin_px, v, z)
        b = _pixel_on_plane(kin, K, D, q_scan, W - margin_px, v, z)
        if a is None or b is None:
            continue
        widths.append(abs(float((b - a) @ axis)))
        centres.append(0.5 * (a + b))
    if not widths:
        return None, {"reason": "the scan pose camera does not see the table plane"}
    info = {"row_widths_m": [round(w, 4) for w in widths], "rows_px": [round(r, 1) for r in rows],
            "view_centre_base": np.mean(centres, axis=0).round(4).tolist()}
    return float(min(widths)), info


def scan_spacing_steps(cfg, units, footprint_m: Optional[float]) -> Tuple[int, str]:
    R = cfg.section("rail")
    lo_mm, hi_mm = float(R.get("scan_step_min_mm", 20.0)), float(R.get("scan_step_max_mm", 200.0))
    val = R.get("scan_step_mm", "auto")
    if isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) > 0:
        mm = float(np.clip(float(val), lo_mm, hi_mm))
        note = f"configured {float(val):.0f} mm"
        if footprint_m is not None and mm > 1000.0 * footprint_m:
            note += f" (WARNING: wider than the {footprint_m*1000:.0f} mm camera footprint - gaps between views)"
        return max(1, units.mm_to_steps(mm)), note
    if footprint_m is None:
        mm = lo_mm + 0.5 * (hi_mm - lo_mm)
        return max(1, units.mm_to_steps(mm)), f"footprint unknown - fallback {mm:.0f} mm"
    overlap = float(np.clip(float(R.get("scan_overlap", 0.35)), 0.0, 0.9))
    mm = float(np.clip((1.0 - overlap) * footprint_m * 1000.0, lo_mm, hi_mm))
    return max(1, units.mm_to_steps(mm)), (f"auto: {(1 - overlap)*100:.0f}% of the {footprint_m*1000:.0f} mm "
                                            f"camera footprint = {mm:.0f} mm")


def scan_positions(min_steps: int, max_steps: int, spacing: int, start: int, skip_radius: Optional[int] = None
                   ) -> List[int]:
    """
    Evenly spaced stops covering [min, max] (both ends included, spacing <= `spacing`). Order: first the side of
    the start position that is closer to an end (moving outward), then the other side (moving outward). Stops
    within `skip_radius` of `start` are skipped - that view was already checked.
    """
    span = int(max_steps) - int(min_steps)
    n = max(1, int(np.ceil(span / max(int(spacing), 1)))) + 1
    stops = sorted({int(round(v)) for v in np.linspace(int(min_steps), int(max_steps), n)})
    skip = int(spacing) // 2 if skip_radius is None else int(skip_radius)
    stops = [s for s in stops if abs(s - int(start)) > skip]
    lower = sorted([s for s in stops if s < start], reverse=True)       # moving outward toward min
    upper = sorted([s for s in stops if s >= start])                    # moving outward toward max
    near_lower = (int(start) - int(min_steps)) <= (int(max_steps) - int(start))
    return lower + upper if near_lower else upper + lower


@dataclass
class RailChoice:
    ok: bool
    d_m: float = 0.0
    steps: int = 0
    plan: Optional[GraspPlan] = None
    cost: float = float("inf")
    base_xy: Optional[np.ndarray] = None
    n_eval: int = 0
    n_feasible: int = 0
    reason: str = ""
    table: List[Tuple[float, float, str]] = field(default_factory=list)   # (d_m, cost, note) for the log


class RailPositionPlanner:
    def __init__(self, kin, planner, cfg):
        self.kin, self.planner, self.cfg = kin, planner, cfg

    @property
    def R(self) -> dict:
        return self.cfg.section("rail")

    def candidates(self, d_now: float) -> List[float]:
        lo, hi = self.kin.rail_limits_m()
        margin = float(self.R.get("boundary_margin_mm", 10.0)) / 1000.0
        lo, hi = lo + margin, hi - margin
        step = max(float(self.R.get("ik_candidate_step_mm", 10.0)), 1.0) / 1000.0
        if hi < lo:
            return [float(np.clip(d_now, lo - margin, hi + margin))]
        c = list(np.arange(lo, hi + 1e-9, step)) + [hi]
        if lo - margin <= d_now <= hi + margin:
            c.append(float(d_now))                      # staying put is always a candidate
        return sorted(set(round(float(v), 6) for v in c))

    def _heuristic(self, base_xy: np.ndarray, d: float, d_now: float, reach: Optional[dict]) -> Optional[float]:
        lo_l, hi_l = self.kin.limits.lo, self.kin.limits.hi
        x, y = float(base_xy[0]), float(base_xy[1])
        r = float(np.hypot(x, y))
        # Reach rings are sampled at a nominal height/yaw, not authoritative IK.
        reach_penalty = 0.0
        if reach and reach.get("any_out"):
            reach_penalty = min(1.0, 5.0 * max(float(reach["any_in"]) - r, r - float(reach["any_out"]), 0.0))
        yaw = float(np.arctan2(x, -y))                  # 0 = straight in front of the base (-Y)
        yaw_penalty = 2.0 * max(float(lo_l[0]) - yaw, yaw - float(hi_l[0]), 0.0)
        rlo, rhi = self.kin.rail_limits_m()
        span = max(rhi - rlo, 1e-6)
        margin = float(self.R.get("boundary_margin_mm", 10.0)) / 1000.0
        edge = min(d - rlo, rhi - d)
        near_edge = max(0.0, (3.0 * margin - edge) / (3.0 * margin)) if margin > 0 else 0.0
        return (yaw_penalty + reach_penalty + float(self.R.get("w_yaw", 0.6)) * abs(yaw) / (np.pi / 2)
                + float(self.R.get("w_travel", 0.35)) * abs(d - d_now) / span
                + float(self.R.get("w_boundary", 0.5)) * near_edge)

    def _scan_view_score(self, world_xyz: np.ndarray, d: float, q_scan: np.ndarray) -> Optional[float]:
        """0 = image centre .. 1 = edge of the useful area; None = not visible from the scan pose at rail d."""
        K, D = getattr(self.planner, "K", None), getattr(self.planner, "D", None)
        if K is None:
            return 0.0
        W, H = getattr(self.planner, "img_size", (1280, 720))
        m = float(self.cfg.section("approach").get("image_margin_px", 60))
        img = self.kin.project_base_points([self.kin.world_to_base(world_xyz, d)], K, D, q=q_scan, allow_partial=True)
        if img is None or np.isnan(img).any():
            return None
        u, v = float(img[0][0]), float(img[0][1])
        x0, x1, y0, y1 = 2.0 * m, W - 2.0 * m, 1.5 * m, 0.80 * H - m       # a little inside the detector's useful area
        if not (x0 <= u <= x1 and y0 <= v <= y1):
            return None
        cu, cv_ = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        return float(max(abs(u - cu) / (0.5 * (x1 - x0)), abs(v - cv_) / (0.5 * (y1 - y0))))

    def _plan_cost(self, plan: GraspPlan) -> float:
        stall = max(float(self.kin.stall_nm), 1e-6)
        w_t = float(self.cfg.section("shoulder_relief").get("approach_torque_weight", 0.6))
        margin = float(np.min(self.kin.limits.margin_ratio(plan.q_grasp)[:4]))
        vis = float(getattr(plan, "vis_score", 1.0) or 0.0)
        free = 0.5 if plan.mode != "approach" else 0.0  # position-only fallback = less comfortable
        return ((np.pi / 2 - plan.elev_rad) / (np.pi / 2) + w_t * plan.shoulder_peak_nm / stall
                + 0.4 * (1.0 - vis) + 0.3 * max(0.0, 0.25 - margin) + free)

    def choose_place(self, world_xyz: np.ndarray, template: ObjectTarget, d_now: float, q_seed: np.ndarray,
                     should_stop: Optional[Callable[[], bool]] = None, *, fixed_d_only: bool = False,
                     z_trim: float = 0.0) -> RailChoice:
        """Find a rail position from which the existing planner can place a held object at WORLD XYZ.

        Unlike ``choose`` (object pickup), placement does not depend on camera visibility after the move.
        The arm is expected to be at its safe scan/overview pose while this search runs. Every rail candidate
        is checked by the real GraspPlanner in ``place`` mode; the geometric heuristic only removes impossible
        base-yaw positions and ranks travel/boundary comfort.
        """
        w = np.asarray(world_xyz, dtype=np.float64).reshape(-1)
        out = RailChoice(False, d_m=float(d_now), steps=self.kin.rail_units.m_to_steps(float(d_now)))
        if w.size < 3 or not np.all(np.isfinite(w[:3])):
            out.reason = "placement target is not a finite world XYZ point"
            return out
        lo, hi = self.kin.rail_limits_m()
        margin = float(self.R.get("boundary_margin_mm", 10.0)) / 1000.0
        lo, hi = lo + margin, hi - margin
        if hi < lo:
            out.reason = "the configured rail travel is smaller than its boundary margins"
            return out
        candidates = [float(d_now)] if fixed_d_only else self.candidates(float(d_now))
        candidates = sorted(candidates, key=lambda d: abs(d - d_now))
        max_eval = max(1, int(self.R.get("ik_max_evaluations", 60)))
        if len(candidates) > max_eval:
            # Keep the current position and evenly distribute the remaining tests over the travel.
            sampled = np.linspace(lo, hi, max_eval).tolist()
            candidates = sorted(set(round(float(v), 6) for v in sampled + [float(d_now)]), key=lambda d: abs(d-d_now))[:max_eval]
        best = None
        reasons = {}
        for d in candidates:
            if should_stop is not None and should_stop():
                out.reason = "cancelled"
                return out
            base = self.kin.world_to_base(w[:3], float(d))
            h = self._heuristic(base[:2], float(d), float(d_now), None)
            if h is None:
                out.table.append((float(d), float("inf"), "outside base-yaw limits"))
                reasons["outside base-yaw limits"] = reasons.get("outside base-yaw limits", 0) + 1
                continue
            target = copy.deepcopy(template)
            target.xy = np.asarray(base[:2], dtype=np.float64).copy()
            target.table_z = float(w[2])
            plan, why = self.planner.plan(target, np.asarray(q_seed, dtype=np.float64).copy(), "place",
                                          float(z_trim), float(template.height_m))
            out.n_eval += 1
            if plan is None:
                note = str(why or "place planner rejected this rail position")
                out.table.append((float(d), float("inf"), note))
                reasons[note] = reasons.get(note, 0) + 1
                continue
            out.n_feasible += 1
            cost = self._plan_cost(plan) + h
            # Prefer a little distance from a rail endpoint when two plans are otherwise similar.
            edge = min(float(d) - lo, hi - float(d))
            if edge < 2.0 * margin:
                cost += 0.15
            out.table.append((float(d), float(cost), f"{why}; place elevation {plan.elev_deg:.0f}deg"))
            if best is None or cost < best.cost:
                steps = self.kin.rail_units.m_to_steps(float(d))
                best = RailChoice(True, float(d), int(steps), plan, float(cost),
                                  np.asarray(base[:2], dtype=np.float64).copy())
            if abs(d - d_now) < 0.0005:
                break  # direct placement wins if already reachable
        if best is None:
            common = max(reasons, key=reasons.get) if reasons else "no candidate passed the place planner"
            out.reason = f"no rail position can reach the finger point ({out.n_eval} plans checked; common reason: {common})"
            return out
        best.n_eval = out.n_eval
        best.n_feasible = out.n_feasible
        best.table = out.table
        best.reason = "ok"
        return best

    def choose(self, world_xyz: np.ndarray, template: ObjectTarget, d_now: float, q_seed: np.ndarray,
               reach: Optional[dict] = None, should_stop: Optional[Callable[[], bool]] = None, *,
               z_trim: float = 0.0, excluded_steps=()) -> RailChoice:
        """
        Coarse-to-fine search: every coarse candidate (3 x ik_candidate_step_mm) that passes the cheap reach / yaw
        pre-filter is planned with the real grasp planner, then the two best are refined at ik_candidate_step_mm.
        A candidate whose direct neighbour is infeasible is penalised (small rail or vision errors must not push
        the grasp over an edge of the feasible region).
        """
        w = np.asarray(world_xyz, dtype=np.float64)
        step = max(float(self.R.get("ik_candidate_step_mm", 10.0)), 1.0) / 1000.0
        lo, hi = self.kin.rail_limits_m()
        margin = float(self.R.get("boundary_margin_mm", 10.0)) / 1000.0
        lo, hi = lo + margin, hi - margin
        max_eval = max(1, int(self.R.get("ik_max_evaluations", 60)))
        out = RailChoice(False)
        results = {}                                  # d -> (cost or inf, plan, base_xy, note)
        reasons = {}

        def evaluate(d: float) -> None:
            d = round(float(d), 6)
            if any(abs(self.kin.rail_units.m_to_steps(d)-int(x)) <= 1 for x in excluded_steps):
                return
            if d in results or (not (lo - 1e-9 <= d <= hi + 1e-9) and abs(d-d_now) > 0.0005) or out.n_eval >= max_eval:
                return
            base = self.kin.world_to_base(w, d)
            h = self._heuristic(base[:2], d, d_now, reach)
            if h is None:
                results[d] = (float("inf"), None, base[:2], "outside the reach band / yaw limits")
                return
            view = self._scan_view_score(w, d, q_seed)
            if view is None and abs(d - d_now) <= 0.0005:
                view = 0.0  # the object has actually been seen here
            if view is None:
                view = 3.0  # prediction is advisory; actual fresh detection is still mandatory
            h += float(self.R.get("w_view", 0.4)) * view
            tgt = copy.copy(template)
            tgt.xy = np.asarray(base[:2], dtype=np.float64)
            plan, why = self.planner.plan(tgt, q_seed, mode="pick", z_trim=z_trim)
            out.n_eval += 1
            if plan is None:
                reasons[why] = reasons.get(why, 0) + 1
                results[d] = (float("inf"), None, tgt.xy, why)
                return
            out.n_feasible += 1
            results[d] = (h + self._plan_cost(plan), plan, tgt.xy,
                          f"elev {plan.elev_deg:.0f}deg, S2 {plan.shoulder_peak_nm:.2f}Nm")

        if hi < lo:
            out.reason = "the configured travel minus the boundary margins is empty"
            return out
        coarse = list(np.arange(lo, hi + 1e-9, step)) + [hi]  # test full grid, not just neighbours of successful coarse samples
        if lo - margin <= d_now <= hi + margin:
            coarse.append(float(d_now))
        pre = []
        for d in coarse:
            base = self.kin.world_to_base(w, d)
            h = self._heuristic(base[:2], d, d_now, reach)
            if h is not None:
                pre.append((h, round(float(d), 6)))
        if not pre:
            out.reason = ("no rail position puts the object inside the arm's reach band (it is too close to / too far "
                          "from the rail line, or beyond the travel)")
            return out
        for _h, d in sorted(pre):
            if should_stop is not None and should_stop():
                out.reason = "cancelled"
                return out
            evaluate(d)
        feas = sorted((c, d) for d, (c, p, _b, _n) in results.items() if p is not None)
        for _c, d0 in feas[:2]:                       # refine around the two best coarse positions
            for k in (-2, -1, 1, 2):
                if should_stop is not None and should_stop():
                    out.reason = "cancelled"
                    return out
                evaluate(d0 + k * step)
        best = None
        for d, (c, plan, bxy, note) in results.items():
            if plan is None:
                continue
            nb = [results.get(round(d + k * step, 6)) for k in (-1, 1)]
            edge = any(n is not None and n[1] is None for n in nb)
            cost = c + (0.3 if edge else 0.0)
            out.table.append((d, cost, note + (" [next to an infeasible position]" if edge else "")))
            if best is None or cost < best.cost:
                best = RailChoice(True, d, self.kin.rail_units.m_to_steps(d), plan, cost, np.asarray(bxy).copy())
        for d, (c, plan, bxy, note) in results.items():
            if plan is None:
                out.table.append((d, float("inf"), note))
        if best is None:
            top = max(reasons, key=reasons.get) if reasons else "outside the reach band"
            out.reason = f"unreachable from every rail position tried ({out.n_eval} planned; most common: {top})"
            return out
        best.n_eval, best.n_feasible, best.table = out.n_eval, out.n_feasible, out.table
        best.reason = "ok"
        return best
