"""
Grasp point inside a detection box.

A bounding-box centre is a poor grasp point (L-shaped objects, shadows, boxes that include background).
We segment the object and use:
  * the outline centroid (if it lies well inside the object) else a blend with the "deepest" interior point
    (distance-transform maximum, the pole of inaccessibility) so the jaws never close on air
  * the min-area rectangle of the outline for the object's long axis -> fingers close across the short side
  * the short side in pixels -> object width (converted to metres by the localizer)

Segmentation source, in order of quality (v11):
  1. "mask"    - YOLOE-26 instance mask polygon (exact object pixels, no extra cost)
  2. "hull"    - CIE-Lab table-colour distance + Canny edges + convex hull (the v10.2 'Hull+Centroid' method)
  3. "grabcut" - GrabCut seeded with the box (+ Otsu fallback)
  4. "box"     - box centre
"""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

Result = Tuple[Tuple[float, float], Optional[float], Optional[float], Optional[float], Optional[np.ndarray], str]


def _outline_to_grasp(cnt: np.ndarray, offset=(0, 0)) -> Optional[Result]:
    """Common maths for any outline (Nx1x2 or Nx2 int/float, in local coords)."""
    cnt = np.asarray(cnt, dtype=np.float32).reshape(-1, 1, 2)
    if len(cnt) < 3:
        return None
    area = float(cv2.contourArea(cnt))
    if area < 12.0:
        return None
    M = cv2.moments(cnt)
    if M["m00"] <= 1e-6:
        return None
    gx, gy = M["m10"] / M["m00"], M["m01"] / M["m00"]
    hull = cv2.convexHull(cnt)
    solidity = area / max(float(cv2.contourArea(hull)), 1.0)
    depth = cv2.pointPolygonTest(cnt, (float(gx), float(gy)), True)
    if depth < 3.0 or solidity < 0.80:
        # concave / irregular: pull the point toward the deepest interior point
        x, y, w, h = cv2.boundingRect(cnt.astype(np.int32))
        solid = np.zeros((h + 4, w + 4), np.uint8)
        cv2.drawContours(solid, [(cnt - np.array([x - 2, y - 2], np.float32)).astype(np.int32)], -1, 255, -1)
        dist = cv2.distanceTransform(solid, cv2.DIST_L2, 5)
        _, _, _, (dx, dy) = cv2.minMaxLoc(dist)
        dx, dy = dx + x - 2, dy + y - 2
        if depth < 3.0:
            gx, gy = float(dx), float(dy)
        else:
            gx, gy = 0.4 * gx + 0.6 * dx, 0.4 * gy + 0.6 * dy
    (_, _), (rw, rh), ang = cv2.minAreaRect(hull)
    if rw >= rh:
        long_px, short_px, theta = rw, rh, np.radians(ang)
    else:
        long_px, short_px, theta = rh, rw, np.radians(ang + 90.0)
    if long_px < 1.15 * short_px:
        theta = None  # roughly round/square: orientation is meaningless
    full = cnt.reshape(-1, 2) + np.asarray(offset, dtype=np.float32)
    return ((float(gx + offset[0]), float(gy + offset[1])), theta, float(max(short_px, 3.0)),
            float(max(long_px, 3.0)), full.astype(np.int32), "")


def segment_object_contour_hull(frame_bgr: np.ndarray, bbox: Tuple[int, int, int, int], jaw_top_y: int
                                ) -> Optional[np.ndarray]:
    """
    v10.2 'Hull+Centroid' segmentation: separates the object inside `bbox` from the table using a robust
    CIE-Lab colour distance to the surrounding table ring + Canny edges, returns the best outline in
    FULL-FRAME pixel coordinates (or None).
    """
    h, w = frame_bgr.shape[:2]
    x0, y0, x1, y1 = bbox
    bw, bh = x1 - x0, y1 - y0
    if bw < 14 or bh < 14:
        return None
    pad = max(8, int(0.14 * max(bw, bh)))
    rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
    rx1, ry1 = min(w, x1 + pad), min(min(h, jaw_top_y - 6), y1 + pad)
    if ry1 - ry0 < 14 or rx1 - rx0 < 14:
        return None
    roi = frame_bgr[ry0:ry1, rx0:rx1]
    rh_, rw_ = roi.shape[:2]
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    ring = np.zeros((rh_, rw_), dtype=bool)
    bx0, by0 = max(2, x0 - rx0), max(2, y0 - ry0)
    bx1, by1 = min(rw_ - 2, x1 - rx0), min(rh_ - 2, y1 - ry0)
    ring[:by0, :] = True
    ring[by1:, :] = True
    ring[:, :bx0] = True
    ring[:, bx1:] = True
    border = lab[ring]
    if len(border) < 20:
        border = np.concatenate([lab[0:3, :].reshape(-1, 3), lab[-3:, :].reshape(-1, 3),
                                 lab[:, 0:3].reshape(-1, 3), lab[:, -3:].reshape(-1, 3)], axis=0)
    med = np.median(border, axis=0)
    mad = np.maximum(np.median(np.abs(border - med), axis=0), np.array([6.0, 3.5, 3.5], dtype=np.float32))
    diff = np.abs(lab - med)
    score = 0.45 * (diff[:, :, 0] / mad[0]) + 0.85 * (diff[:, :, 1] / mad[1]) + 0.85 * (diff[:, :, 2] / mad[2])
    fg = (score > 3.2).astype(np.uint8) * 255
    inner = np.zeros_like(fg)
    inner[by0:by1, bx0:bx1] = 255
    fg = cv2.bitwise_and(fg, inner)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.bitwise_and(cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120), inner)
    comb = cv2.bitwise_or(fg, edges)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    comb = cv2.morphologyEx(comb, cv2.MORPH_CLOSE, k5, iterations=2)
    comb = cv2.morphologyEx(comb, cv2.MORPH_OPEN, k5, iterations=1)
    cnts, _ = cv2.findContours(comb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    box_area = float(max(bw * bh, 1))
    rcx, rcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
    best, best_s = None, -1.0
    for c in cnts:
        a = float(cv2.contourArea(c))
        if a < 0.04 * box_area or a > 0.98 * box_area:
            continue
        M = cv2.moments(c)
        if M["m00"] <= 1e-5:
            continue
        dn = np.hypot(M["m10"] / M["m00"] - rcx, M["m01"] / M["m00"] - rcy) / max(np.hypot(bw, bh), 1.0)
        sc = (a / box_area) * max(0.1, 1.0 - 1.2 * dn)
        if sc > best_s:
            best, best_s = c, sc
    if best is None:
        return None
    return (cv2.convexHull(best).reshape(-1, 2) + np.array([rx0, ry0])).astype(np.int32)


class GraspPointEstimator:
    def __init__(self, use_grabcut: bool = True, max_side: int = 160, use_hull: bool = True):
        self.use_grabcut = use_grabcut
        self.use_hull = use_hull
        self.max_side = max_side

    def estimate(self, frame: np.ndarray, bbox: Tuple[int, int, int, int], mask_full: Optional[np.ndarray] = None,
                 polygon: Optional[np.ndarray] = None, jaw_top_y: Optional[int] = None):
        """Returns (grasp_px, axis_angle_img, short_px, long_px, contour_full) - never raises.
        The segmentation source is available afterwards as `self.last_source`."""
        r = self.estimate_ex(frame, bbox, mask_full, polygon, jaw_top_y)
        self.last_source = r[5]
        return r[:5]

    def estimate_ex(self, frame, bbox, mask_full=None, polygon=None, jaw_top_y=None) -> Result:
        x0, y0, x1, y1 = [int(v) for v in bbox]
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w - 1, x1), min(h - 1, y1)
        center = (0.5 * (x0 + x1), 0.5 * (y0 + y1))
        box_res = (center, None, float(min(x1 - x0, y1 - y0)), float(max(x1 - x0, y1 - y0)), None, "box")
        if x1 - x0 < 6 or y1 - y0 < 6:
            return box_res
        try:
            # 1. detector mask (polygon is cheapest; full mask also supported)
            if polygon is not None and len(polygon) >= 3:
                poly = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
                if float(cv2.contourArea(poly)) >= 0.06 * (x1 - x0) * (y1 - y0):
                    r = _outline_to_grasp(poly)
                    if r is not None:
                        return r[:5] + ("mask",)
            if mask_full is not None:
                m = (mask_full[y0:y1, x0:x1] > 0).astype(np.uint8) * 255
                if cv2.countNonZero(m) >= 20:
                    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                    if cnts:
                        r = _outline_to_grasp(max(cnts, key=cv2.contourArea), (x0, y0))
                        if r is not None:
                            return r[:5] + ("mask",)
            # 2. Lab + edges + hull (v10.2)
            if self.use_hull:
                hull = segment_object_contour_hull(frame, (x0, y0, x1, y1), int(jaw_top_y or h))
                if hull is not None:
                    r = _outline_to_grasp(hull)
                    if r is not None:
                        return r[:5] + ("hull",)
            # 3. GrabCut
            m = self._segment(frame, (x0, y0, x1, y1)) if self.use_grabcut else None
            if m is not None:
                cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    c = max(cnts, key=cv2.contourArea)
                    if cv2.contourArea(c) >= 0.08 * (x1 - x0) * (y1 - y0):
                        r = _outline_to_grasp(c, (x0, y0))
                        if r is not None:
                            return r[:5] + ("grabcut",)
        except cv2.error:
            pass
        return box_res

    def _segment(self, frame: np.ndarray, box) -> Optional[np.ndarray]:
        x0, y0, x1, y1 = box
        h, w = frame.shape[:2]
        pad = int(0.12 * max(x1 - x0, y1 - y0)) + 4
        X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
        crop = frame[Y0:Y1, X0:X1]
        scale = min(1.0, self.max_side / max(crop.shape[:2]))
        small = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else crop
        rect = (int((x0 - X0) * scale), int((y0 - Y0) * scale),
                max(2, int((x1 - x0) * scale)), max(2, int((y1 - y0) * scale)))
        m_small = None
        if self.use_grabcut:
            gc = np.zeros(small.shape[:2], np.uint8)
            bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
            try:
                cv2.grabCut(small, gc, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
                m_small = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
                frac = cv2.countNonZero(m_small) / float(rect[2] * rect[3])
                if frac < 0.10 or frac > 0.97:
                    m_small = None
            except cv2.error:
                m_small = None
        if m_small is None:  # Otsu fallback, polarity chosen from the border colour
            g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            g = cv2.GaussianBlur(g, (5, 5), 0)
            _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            border = np.concatenate([th[0], th[-1], th[:, 0], th[:, -1]])
            if np.mean(border) > 127:
                th = 255 - th
            m_small = th
        m_small = cv2.morphologyEx(m_small, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.resize(m_small, (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_NEAREST) if scale < 1.0 else m_small
        return m[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0].copy()
