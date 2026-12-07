"""
Marker-defined workspace.

Any >= `min_markers` (default 4) recently-seen ArUco markers whose table positions enclose a real area
(convex hull area >= min_area_cm2) define the pick area. The polygon is kept in the ROBOT BASE frame and
re-projected into the image with the current camera pose every frame, so it stays glued to the table
while the arm (and camera) moves and even when some markers are momentarily out of view.

The v9 API (`ordered_px`, `ordered_base_xyz`, `centroid_base_cm`, `area_cm2`, `homography_img_to_base`,
`pixel_to_base_xyz`) is kept.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import cv2
import numpy as np

from ..types import MarkerObservation


class WorkspaceROI:
    def __init__(self, min_markers: int = 4, stale_s: float = 2.5, min_area_cm2: float = 40.0,
                 marker_ids: Optional[List[int]] = None):
        self.min_markers = int(min_markers)
        self.stale_s = float(stale_s)
        self.min_area_cm2 = float(min_area_cm2)
        self.marker_ids = marker_ids
        self.active = False
        self.marker_count = 0
        self.hull_base: Optional[np.ndarray] = None       # [N,3] ordered polygon on the table (m)
        self.hull_raw: Optional[np.ndarray] = None        # v12: same corners, UN-locked model positions (drawing)
        self.ordered_px: Optional[np.ndarray] = None
        self.ordered_base_xyz: Optional[np.ndarray] = None
        self.centroid_base_cm: Optional[np.ndarray] = None
        self.area_cm2: float = 0.0
        self.table_z: float = 0.0
        self.homography_img_to_base: Optional[np.ndarray] = None

    def update(self, registry: Dict[int, MarkerObservation], now: float,
               visible_now: Optional[Dict[int, MarkerObservation]] = None) -> bool:
        ids = [m for m in registry if (self.marker_ids is None or m in self.marker_ids)]
        active = [registry[m] for m in ids if (now - registry[m].timestamp) < self.stale_s]
        self.marker_count = len(active)
        if len(active) < self.min_markers:
            self.active = False
            return False
        base = np.array([m.base_xyz for m in active], dtype=np.float64)
        hull_idx = cv2.convexHull(base[:, :2].astype(np.float32), returnPoints=False).flatten()
        hull = base[hull_idx]
        area = 0.5 * abs(float(np.dot(hull[:, 0], np.roll(hull[:, 1], 1)) - np.dot(hull[:, 1], np.roll(hull[:, 0], 1))))
        area_cm2 = area * 1e4
        if len(hull) < 3 or area_cm2 < self.min_area_cm2:
            self.active = False
            return False
        self.active = True
        self.table_z = float(np.mean(base[:, 2]))
        self.hull_base = np.column_stack([hull[:, :2], np.full(len(hull), self.table_z)])
        self.ordered_base_xyz = self.hull_base
        act = np.array(active, dtype=object)[hull_idx]
        self.hull_raw = np.array([m.raw_xyz if m.raw_xyz is not None else m.base_xyz for m in act], dtype=np.float64)
        self.area_cm2 = area_cm2
        self.centroid_base_cm = np.mean(self.hull_base, axis=0) * 100.0
        # image-space ordering (v9 compatibility) from the markers' last pixel centres
        self.ordered_px = np.array([m.center_2d for m in np.array(active, dtype=object)[hull_idx]], dtype=np.float32)
        # Homography image->table from markers visible in THIS frame (pixel coords are only valid then)
        if visible_now is not None:
            self.homography_img_to_base = None
            vis = [visible_now[m] for m in visible_now if m in ids]
            if len(vis) >= 4:
                H, _ = cv2.findHomography(np.array([m.center_2d for m in vis], dtype=np.float32),
                                          np.array([m.base_xyz[:2] for m in vis], dtype=np.float32))
                if H is not None:
                    self.homography_img_to_base = H
        return True

    # ------------------------------------------------------------------ queries
    def contains_xy(self, xy: np.ndarray, margin_m: float = 0.0) -> bool:
        if not self.active or self.hull_base is None:
            return False
        poly = (self.hull_base[:, :2] * 1000.0).astype(np.float32)   # mm for numerical comfort
        d = cv2.pointPolygonTest(poly, (float(xy[0]) * 1000.0, float(xy[1]) * 1000.0), True)
        return d >= margin_m * 1000.0

    def pixel_to_base_xyz(self, u: float, v: float, table_z_m: float = 0.015) -> Optional[np.ndarray]:
        """v9 helper: planar homography (only valid while >=4 markers are in view)."""
        if self.homography_img_to_base is None:
            return None
        pt = np.array([[[float(u), float(v)]]], dtype=np.float32)
        xy = cv2.perspectiveTransform(pt, self.homography_img_to_base)[0, 0]
        return np.array([float(xy[0]), float(xy[1]), float(table_z_m)], dtype=np.float64)

    def polygon_px(self, kin, K: np.ndarray, D: np.ndarray, samples_per_edge: int = 12,
                   use_raw: bool = False) -> Optional[np.ndarray]:
        """
        Hull projected into the current image (edges densified so lens distortion is drawn correctly).
        use_raw (v12): project the markers' UN-locked model positions, so the outline lies on the markers even when
        the camera model's table height is off (the locked positions are still what the pick logic uses).
        """
        if not self.active or self.hull_base is None:
            return None
        hull = self.hull_raw if (use_raw and self.hull_raw is not None) else self.hull_base
        pts = []
        n = len(hull)
        for i in range(n):
            a, b = hull[i], hull[(i + 1) % n]
            for s in np.linspace(0.0, 1.0, samples_per_edge, endpoint=False):
                pts.append(a + s * (b - a))
        img = kin.project_base_points(pts, K, D, allow_partial=True)
        if img is None:
            return None
        img = img[~np.isnan(img).any(axis=1)]
        if len(img) < 3:
            return None
        return img.astype(np.int32)

    def draw(self, display: np.ndarray, kin, K: np.ndarray, D: np.ndarray, label_extra: str = "") -> Optional[np.ndarray]:
        poly = self.polygon_px(kin, K, D, use_raw=True)
        if poly is None:
            return None
        h, w = display.shape[:2]
        poly_c = np.clip(poly, -4 * w, 4 * w)
        overlay = display.copy()
        cv2.fillPoly(overlay, [poly_c.reshape(-1, 1, 2)], (60, 200, 60))
        cv2.addWeighted(overlay, 0.22, display, 0.78, 0, dst=display)
        cv2.polylines(display, [poly_c.reshape(-1, 1, 2)], True, (0, 255, 0), 2, cv2.LINE_AA)
        c_cm = self.centroid_base_cm
        txt = (f"WORKSPACE {self.marker_count} markers | ({c_cm[0]:.1f},{c_cm[1]:.1f})cm | "
               f"{self.area_cm2:.0f}cm^2 {label_extra}")
        # label just inside the polygon's top edge so it never covers objects in the middle
        top = poly_c[np.argmin(poly_c[:, 1])]
        cv2.putText(display, txt, (int(np.clip(top[0] - 190, 5, w - 420)), int(np.clip(top[1] + 22, 172, h - 140))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        return poly
