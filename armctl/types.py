"""
Plain data containers shared between vision, planning and control.

v12: field names unified between the v10.4 and v11 code lines. The v11 names are canonical
(`width_trusted`, `view_elev_deg`, `seg_source`, `track_id = -1` when untracked); the v10.x names are kept as
read/write aliases (`width_reliable`, `view_deg`, `has_mask`) so nothing that used them breaks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class MarkerObservation:
    marker_id: int
    corners_2d: np.ndarray
    center_2d: np.ndarray
    tvec_cam: np.ndarray
    normal_cam: np.ndarray
    base_xyz: np.ndarray
    delta_from_gripper_cam: np.ndarray
    is_cleanly_visible: bool
    timestamp: float
    raw_xyz: Optional[np.ndarray] = None           # v10.3: base position BEFORE the table-z lock (calibration check)
    rvec: Optional[np.ndarray] = None              # v10.3: marker pose in the camera frame (table plane)


@dataclass
class Detection:
    """One open-vocabulary detection (image space) + its grasp point estimate."""
    label: str
    conf: float
    bbox: Tuple[int, int, int, int]                # x0, y0, x1, y1 (full-frame pixels)
    grasp_px: Tuple[float, float]                  # where the gripper should go (inside the box)
    axis_angle_img: Optional[float] = None         # long-axis angle in the image [rad], None = unknown
    short_px: Optional[float] = None               # object width across the long axis [px]
    long_px: Optional[float] = None
    contour: Optional[np.ndarray] = None           # object outline (full-frame px) if segmented
    t_frame: float = 0.0
    # tracking (v11 image tracker, v10.3 hysteresis / coasting)
    track_id: int = -1                             # stable id from the IoU tracker (-1 = untracked)
    seg_source: str = "box"                        # mask (YOLOE) | hull | grabcut | box
    coasting: bool = False                         # True -> not detected in this frame, box is the last known one
    # filled by the localizer
    base_xyz: Optional[np.ndarray] = None          # grasp point on the object's mid-height plane
    width_m: Optional[float] = None
    width_trusted: bool = False                    # measured from a steep (near top-down) view
    view_elev_deg: float = 0.0                     # camera ray elevation at the grasp point (90 = straight down)
    long_axis_xy: Optional[np.ndarray] = None      # unit vector in the base XY plane
    long_m: Optional[float] = None                 # estimated object length along its long axis
    in_workspace: bool = False
    plane_src: str = ""                            # v10.3: table plane used: markers-frame / markers-reg / z_floor
    # filled by VisionSystem (pick-ability for the HUD and the click handler, v11)
    pick_status: str = "?"                         # PICKABLE | CHECK WIDTH | OUT OF REACH | TOO WIDE | NO MARKER ...
    pickable: bool = False
    zone_reason: str = ""
    # base-frame tracking (vision/target_tracker.py, v10.3)
    n_obs: int = 0                                 # base-frame samples of this track
    pos_std_m: Optional[float] = None              # spread of those samples (noise)
    stable: bool = False                           # enough samples with small spread -> OK to plan a grasp
    xy_smooth: Optional[np.ndarray] = None         # median of recent base-frame samples
    height_m: Optional[float] = None               # v12.10: effective metric height used by localization

    track_peak_conf: float = 0.0  # peak on the current confirmed detector track
    track_confirmed: bool = False

    # ---- v10.x compatibility aliases --------------------------------------------------------------------
    @property
    def has_mask(self) -> bool:
        return self.seg_source == "mask"

    @has_mask.setter
    def has_mask(self, v: bool) -> None:
        if v:
            self.seg_source = "mask"
        elif self.seg_source == "mask":
            self.seg_source = "hull"

    @property
    def width_reliable(self) -> bool:
        return self.width_trusted

    @width_reliable.setter
    def width_reliable(self, v: bool) -> None:
        self.width_trusted = bool(v)

    @property
    def view_deg(self) -> float:
        return self.view_elev_deg

    @view_deg.setter
    def view_deg(self, v: float) -> None:
        self.view_elev_deg = float(v)


@dataclass
class ObjectTarget:
    label: str
    xy: np.ndarray                     # grasp point in the base XY plane [m]
    table_z: float
    height_m: float
    width_m: Optional[float] = None
    long_axis_xy: Optional[np.ndarray] = None
    pixel: Tuple[float, float] = (0.0, 0.0)
    t_frame: float = 0.0
    width_trusted: bool = False        # False -> width is a guess from the oblique scan view
    track_id: int = -1                 # id of the tracked object this target follows (-1 = none)
    force: bool = False                # Shift+click: ignore zone / width checks
    long_m: Optional[float] = None     # estimated object length; retained for grasp planning compatibility

    @property
    def center(self) -> np.ndarray:
        return np.array([self.xy[0], self.xy[1], self.table_z + 0.5 * self.height_m])

    @property
    def width_reliable(self) -> bool:
        return self.width_trusted

    @width_reliable.setter
    def width_reliable(self, v: bool) -> None:
        self.width_trusted = bool(v)


@dataclass
class GraspPlan:
    elev_rad: float                    # approach angle below horizontal (pi/2 = top-down)
    approach: np.ndarray               # unit approach vector (fingers point along it)
    roll: float                        # wrist roll AT THE GRASP
    tcp_grasp: np.ndarray
    tcp_pre: np.ndarray
    tcp_lift: np.ndarray
    q_pre: np.ndarray
    q_grasp: np.ndarray
    q_lift: np.ndarray
    open_us: int
    close_us: int
    shoulder_peak_nm: float
    notes: List[str] = field(default_factory=list)
    elev_pre: float = 0.0              # approach elevation at the pre-grasp stand-off
    elev_lift: float = 0.0             # approach elevation at the lift point
    mode: str = "approach"             # approach (orientation controlled) | free (position-only fallback)
    # v12 camera-aware approach
    approach_kind: str = "axis"        # axis (along the fingers, v10/v11) | sightline (along the camera ray, v12)
    sight: Optional[np.ndarray] = None # unit vector camera -> TCP at the grasp pose (the descent direction)
    roll_vis: float = 0.0              # wrist roll while the camera must see the object (keeps the gripper
                                       # servo out of the image); the grasp roll is applied below tcp_align
    tcp_align: Optional[np.ndarray] = None   # where the wrist turns from roll_vis to roll (just above the object)
    q_align: Optional[np.ndarray] = None
    vis_score: float = 0.0             # how well the object stays in view along the approach (1 = centred)

    @property
    def elev_deg(self) -> float:
        return float(np.degrees(self.elev_rad))
