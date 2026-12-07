"""Safety gates for converting a natural-language target into one auto-pick attempt."""
from __future__ import annotations

from typing import Iterable, List


def confidence_ok(det, threshold: float, keep: float = 0.09) -> bool:
    """Honor detector hysteresis without allowing a never-confirmed weak match."""
    score = float(getattr(det, "conf", 0.0))
    return score >= threshold or (bool(getattr(det, "track_confirmed", False))
            and float(getattr(det, "track_peak_conf", 0.0)) >= threshold
            and score >= min(threshold, keep))


def stable_fresh_detections(
    detections: Iterable[object],
    *,
    now: float,
    prompt_set_at: float,
    max_age_s: float,
    min_observations: int,
    min_confidence: float,
    keep_confidence: float = 0.09,
) -> List[object]:
    """Return only detections measured after the prompt was set and stable on distinct frames.

    Coasting detections, stale frames, untracked detections and detections without a 3-D location
    are deliberately excluded. This helper does not decide pickability; the main app applies the
    project's normal reach/workspace/width checks afterwards.
    """
    ready = []
    for det in detections:
        if bool(getattr(det, "coasting", True)):
            continue
        timestamp = float(getattr(det, "t_frame", 0.0) or 0.0)
        age = float(now) - timestamp
        if timestamp < float(prompt_set_at) or age < -0.10 or age > float(max_age_s):
            continue
        if int(getattr(det, "track_id", -1)) < 0:
            continue
        if not bool(getattr(det, "stable", False)):
            continue
        if int(getattr(det, "n_obs", 0)) < int(min_observations):
            continue
        if not confidence_ok(det, float(min_confidence), float(keep_confidence)):
            continue
        if getattr(det, "base_xyz", None) is None:
            continue
        ready.append(det)
    return ready
