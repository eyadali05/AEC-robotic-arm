"""
Open-vocabulary detector running in a background thread (v11: YOLOE-26 first).

Type a prompt such as "cup, eraser" and the model looks for those words. Backends (ultralytics >= 8.4):
  * YOLOE-26   (yoloe-26n-seg.pt, DEFAULT) - boxes + instance MASKS, NMS-free head, text encoder MobileCLIP2
                (mobileclip2_b.ts, ~254 MB, downloaded once on the first prompt). More reliable with text
                prompts than YOLO-World and the masks give exact grasp points / widths / axes.
  * YOLOE-11   (yoloe-11s-seg.pt)          - same API, MobileCLIP text encoder
  * YOLO-World (yolov8s-worldv2.pt)        - boxes only, CLIP ViT-B/32 text encoder (old default, now fallback)
  * YOLOE prompt-free (*-seg-pf.pt) / plain YOLO - fixed vocabulary, the prompt filters class names
  * prompt "*" (or "any" / "anything" / "everything"): "pick anything" mode - the prompt-free YOLOE-26 model
    (yoloe-26n-seg-pf.pt, 4,585 built-in names, no text encoder) finds every object it knows; table / person /
    robot-like classes and huge boxes are ignored

Robustness:
  * the configured model is tried first, then `yolo.fallback_models` in order (a missing download or an old
    ultralytics that does not know YOLOE-26 never leaves you without a detector)
  * a pre-flight check runs at start-up and tells you exactly what is missing (ultralytics, CLIP, git, ...)
  * a failed prompt is NOT retried every frame - fix the cause, then re-enter the prompt or press [Y]
  * text embeddings are cached per word on disk (weights/text_cache/<model>): once a word was encoded, the text
    encoder is not needed again for it (offline works, prompt switching is instant)
  * the text encoder stays loaded after the first prompt (cache_clip_model) -> new words encode in ~0.1 s
  * CUDA is used automatically with FP16 (`quantize=16` on new ultralytics, `half=True` on older ones)
  * torch is limited to half the CPU threads so inference never starves the control loop
  * an IoU tracker gives every object a stable id, coasts over 1-frame drop-outs and smooths the grasp point
"""
from __future__ import annotations

import importlib.util
import os
import re
import shutil
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import cv2

from ..types import Detection
from .grasp_point import GraspPointEstimator


@dataclass
class DetectionBatch:
    detections: List[Detection] = field(default_factory=list)
    t_frame: float = 0.0
    prompt: str = ""
    infer_ms: float = 0.0
    seq: int = 0


def parse_prompt(text: str) -> List[str]:
    """'cup|mug, eraser' -> ['cup', 'mug', 'eraser']  (every word/phrase the model is asked for)."""
    out: List[str] = []
    for group in text.replace(";", ",").split(","):
        for w in group.split("|"):
            w = w.strip()
            if w and w not in out:
                out.append(w)
    return out


def synonym_map(text: str) -> Dict[str, str]:
    """'cup|mug, eraser' -> {'cup': 'cup', 'mug': 'cup', 'eraser': 'eraser'} (label shown = first word)."""
    m: Dict[str, str] = {}
    for group in text.replace(";", ",").split(","):
        words = [w.strip() for w in group.split("|") if w.strip()]
        for w in words:
            m.setdefault(w, words[0])
    return m


FREE_PROMPTS = ("*", "any", "anything", "everything", "all objects")


def is_free_prompt(classes: List[str]) -> bool:
    return len(classes) == 1 and classes[0].strip().lower() in FREE_PROMPTS


def model_kind(name: str) -> str:
    low = os.path.basename(str(name)).lower()
    if "yoloe" in low:
        return "yoloe_pf" if "-pf" in low else "yoloe"
    if "world" in low:
        return "world"
    return "closed"




def sanitize_instance_polygon(poly, bbox, frame_shape, max_area_ratio: float = 1.45):
    """Return a mask polygon safely clipped to its detection box, or None if it is geometrically implausible.

    YOLO segmentation polygons should stay close to their own box. A malformed/full-frame polygon used to tint
    nearly the entire camera preview purple and could corrupt the mask-derived grasp point. Reject those masks
    and let the contour-hull/box estimator provide a bounded fallback instead.
    """
    try:
        pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
        x0, y0, x1, y1 = [int(v) for v in bbox]
        h, w = frame_shape[:2]
        x0, x1 = max(0, x0), min(w - 1, x1)
        y0, y1 = max(0, y0), min(h - 1, y1)
        bw, bh = x1 - x0, y1 - y0
        if len(pts) < 3 or bw < 6 or bh < 6 or not np.isfinite(pts).all():
            return None
        box_area = float(bw * bh)
        raw_area = float(abs(cv2.contourArea(pts.reshape(-1, 1, 2))))
        if raw_area < max(12.0, 0.025 * box_area) or raw_area > max_area_ratio * box_area:
            return None
        margin = max(4.0, 0.08 * max(bw, bh))
        outside = ((pts[:, 0] < x0 - margin) | (pts[:, 0] > x1 + margin) |
                   (pts[:, 1] < y0 - margin) | (pts[:, 1] > y1 + margin))
        if float(np.mean(outside)) > 0.10:
            return None
        pts[:, 0] = np.clip(pts[:, 0], x0, x1)
        pts[:, 1] = np.clip(pts[:, 1], y0, y1)
        clipped_area = float(abs(cv2.contourArea(pts.reshape(-1, 1, 2))))
        if clipped_area < max(12.0, 0.025 * box_area) or clipped_area > 1.05 * box_area:
            return None
        return pts
    except (ValueError, TypeError, cv2.error):
        return None


def explain_error(e: BaseException) -> str:
    """Turn the usual set-up failures into an actionable one-liner."""
    s = f"{type(e).__name__}: {e}"
    low = s.lower()
    if "no module named 'ultralytics'" in low:
        return "ultralytics not installed -> pip install -U ultralytics   (run tools/check_yolo.py)"
    if "no module named 'clip'" in low or "clip.git" in low:
        return ("CLIP tokenizer missing -> pip install git+https://github.com/ultralytics/CLIP.git "
                "(needs git; run tools/check_yolo.py)")
    if "externally-managed" in low or "externally managed" in low:
        return "pip refused (system Python). Use a venv: see README 'YOLO set-up'  (tools/check_yolo.py)"
    if ("yoloe-26" in low or "yoloe26" in low) and ("not found" in low or "keyerror" in low or "unknown" in low):
        return "this ultralytics is too old for YOLOE-26 -> pip install -U ultralytics"
    if any(k in low for k in ("urlopen", "connection", "timed out", "403", "404", "ssl", "name resolution",
                              "download", "temporary failure")):
        return "download failed (internet?) - first prompt downloads the text encoder; run tools/check_yolo.py"
    if "sha256" in low or "checksum" in low or "corrupt" in low or "pytorchstreamreader" in low:
        return "a weights file is corrupt - delete it (see tools/check_yolo.py output) and retry"
    return s[:160]


def preflight(model_name: str) -> Tuple[bool, str]:
    """Cheap checks that do NOT import torch. Returns (ok, message)."""
    if importlib.util.find_spec("ultralytics") is None:
        return False, "ultralytics not installed -> pip install -U ultralytics   (run tools/check_yolo.py)"
    needs_text = model_kind(model_name) in ("world", "yoloe")
    if needs_text and importlib.util.find_spec("clip") is None:
        if shutil.which("git") is None:
            return False, ("CLIP tokenizer package missing and git not found -> install git, then "
                           "pip install git+https://github.com/ultralytics/CLIP.git")
        return True, "CLIP tokenizer missing - ultralytics will try to pip-install it on the first prompt"
    return True, "ok"


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class IoUTracker:
    """
    Greedy IoU tracker on Detection objects (v11 base + v10.3/10.4 behaviour, merged in v12):
      * stable ids, EMA-smoothed grasp point (jitter only - real motion is followed)
      * confidence HYSTERESIS: the model runs at the low `conf_keep`; a new object must reach `conf_new` once and
        be seen `min_hits` times before it is shown, but a confirmed track survives frames where YOLOE's score
        dips (small table-top objects typically score 0.1-0.3)
      * COASTING: a confirmed track that misses a few frames is still reported, flagged `coasting=True`, with the
        frame time it was last seen in (its pixels belong to that camera pose)
      * CLASS-AGNOSTIC: one object = one track even when YOLOE switches between prompt words ('toy' <-> 'cup');
        the label shown is a confidence-weighted vote
      * a second matching chance by box-centre distance when the IoU fails (the box jumped because the camera moved)
    """

    def __init__(self, iou_thresh: float = 0.3, max_age: int = 12, min_hits: int = 3, coast: int = 6,
                 alpha: float = 0.6, conf_new: float = 0.0, class_agnostic: bool = True):
        self.iou_thresh, self.max_age, self.min_hits, self.coast, self.alpha = iou_thresh, max_age, min_hits, coast, alpha
        self.conf_new = conf_new
        self.class_agnostic = class_agnostic
        self._tracks: List[dict] = []
        self._next = 1

    def reset(self):
        self._tracks.clear()

    @staticmethod
    def _vote(t: dict, label: str, conf: float):
        v = t.setdefault("votes", {})
        v[label] = v.get(label, 0.0) + float(conf)
        t["label"] = max(v, key=v.get)

    def update(self, dets: List[Detection]) -> List[Detection]:
        if self.class_agnostic and len(dets) > 1:
            # the same object reported under two prompt words -> keep the most confident box only
            dets = sorted(dets, key=lambda d: -d.conf)
            kept: List[Detection] = []
            for d in dets:
                if all(_iou(d.bbox, k.bbox) < 0.7 for k in kept):
                    kept.append(d)
            dets = kept
        pairs = []
        for ti, t in enumerate(self._tracks):
            ob = t["det"].bbox
            tw, th = ob[2] - ob[0], ob[3] - ob[1]
            tc = np.array([ob[0] + ob[2], ob[1] + ob[3]]) * 0.5
            for di, d in enumerate(dets):
                if not self.class_agnostic and t["label"] != d.label:
                    continue
                v = _iou(ob, d.bbox)
                if v >= self.iou_thresh:
                    pairs.append((1.0 + v, ti, di))
                else:
                    dc = np.array([d.bbox[0] + d.bbox[2], d.bbox[1] + d.bbox[3]]) * 0.5
                    dist = float(np.linalg.norm(dc - tc))
                    if dist < 0.6 * max(tw, th, 1.0):
                        pairs.append((0.5 - 0.5 * dist / max(tw, th, 1.0), ti, di))
        pairs.sort(reverse=True)
        used_t, used_d = set(), set()
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            t, d = self._tracks[ti], dets[di]
            old = t["det"]
            g_old, g_new = np.asarray(old.grasp_px), np.asarray(d.grasp_px)
            if float(np.linalg.norm(g_new - g_old)) < 25.0 and not t.get("missed"):   # smooth jitter only
                g = self.alpha * g_new + (1.0 - self.alpha) * g_old
                d.grasp_px = (float(g[0]), float(g[1]))
            raw_conf = float(d.conf)
            d.conf = self.alpha * d.conf + (1.0 - self.alpha) * old.conf
            t["max_conf"] = max(t.get("max_conf", 0.0), raw_conf)
            self._vote(t, d.label, raw_conf)
            d.track_id = t["id"]
            t["det"], t["hits"], t["missed"] = d, t["hits"] + 1, 0
        for ti, t in enumerate(self._tracks):
            if ti not in used_t:
                t["missed"] += 1
        for di, d in enumerate(dets):
            if di not in used_d:
                d.track_id = self._next
                t = {"id": self._next, "det": d, "hits": 1, "missed": 0, "max_conf": float(d.conf),
                     "label": d.label, "confirmed": False}
                self._vote(t, d.label, d.conf)
                self._tracks.append(t)
                self._next += 1
        # tentative tracks die quickly, confirmed ones are kept for max_age frames
        self._tracks = [t for t in self._tracks if t["missed"] <= (self.max_age if t["confirmed"] else 2)]
        out: List[Detection] = []
        for t in self._tracks:
            if not t["confirmed"] and t["hits"] >= self.min_hits and t.get("max_conf", 0.0) >= self.conf_new:
                t["confirmed"] = True
            if t["confirmed"] and t["missed"] <= self.coast:
                d = t["det"]
                d.label = t["label"]
                d.coasting = t["missed"] > 0
                d.track_peak_conf = float(t.get("max_conf", 0.0))
                d.track_confirmed = True
                out.append(d)
        return out


class OpenVocabDetector:
    def __init__(self, cfg_section: dict, enabled: bool = True, cache_dir: Optional[str] = None,
                 weights_dir: Optional[str] = None):
        self.cfg = cfg_section
        self.enabled = enabled
        self.state = "idle"            # idle | loading | encoding | ready | error | off
        self.status = "type a prompt with [T]"
        self.last_error: Optional[str] = None
        self.prompt = str(cfg_section.get("default_prompt", "") or "")
        self._classes: List[str] = parse_prompt(self.prompt)
        self._prompt_dirty = bool(self._classes)
        self._failed_prompt: Optional[List[str]] = None
        self._lock = threading.Lock()
        self._job: Optional[Tuple[np.ndarray, float, Optional[Tuple[int, int, int, int]]]] = None
        self._latest = DetectionBatch(prompt=self.prompt)
        self._model = None
        self._kind = ""
        self.model_name = ""
        self.device = "cpu"
        self._half = False
        self._load_failed = False
        self._grasp = GraspPointEstimator(bool(cfg_section.get("grabcut_refine", True)),
                                          use_hull=bool(cfg_section.get("use_contour_hull", True)))
        self._tracker = IoUTracker() if bool(cfg_section.get("track", True)) else None
        self.best_raw: Optional[Tuple[str, float]] = None    # v10.3: top raw score of the last frame (HUD debug)
        self.n_raw = 0
        self.self_polys: List[np.ndarray] = []                # v12: image regions covered by the arm itself
        self._wake = threading.Event()
        self._running = True
        self._last_run = 0.0
        self.fps = 0.0
        self.infer_ms = 0.0
        self.frames_done = 0
        self.last_jaw_top_y = 10 ** 6
        self._cache_dir = cache_dir
        self._weights_dir = weights_dir
        self._emb_cache: Dict[str, object] = {}
        self._load_lock = threading.Lock()
        self._predict_kw: Dict[str, object] = {}
        self._hold_until = 0.0                         # start-up: don't load torch during the first move
        self._pf = None                                # prompt-free model ("*" prompt), loaded on demand
        self._pf_failed = False
        self._startup_hold = False                     # True until the app's start-up move has finished
        self.model_override: Optional[str] = None      # --model (not written into the JSON)
        if not enabled:
            self.state, self.status = "off", "disabled (--no-yolo / [Y])"
        self._thread = threading.Thread(target=self._loop, name="detector", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------ public API (main thread)
    def set_prompt(self, text: str):
        with self._lock:
            self.prompt = text.strip()
            self._classes = parse_prompt(self.prompt)
            self._prompt_dirty = True
            self._failed_prompt = None          # a new prompt is an explicit retry
            self._latest = DetectionBatch(prompt=self.prompt)
        if self._load_failed:
            self._load_failed = False           # retry the model load too
        self._pf_failed = False
        self._hold_until = 0.0                  # the user asked for something: load now (after start-up)
        if self._classes:
            self._set_status("ready" if self._model is not None else "idle", f"prompt set: {self._classes}")
        else:
            self._set_status("idle", "prompt cleared")
        print(f"[YOLO] Prompt -> {self._classes if self._classes else '(none)'}")
        self._wake.set()

    def submit(self, frame: np.ndarray, t_frame: float, roi: Optional[Tuple[int, int, int, int]] = None):
        if not self.enabled or not self._classes:
            return
        with self._lock:
            self._job = (frame, t_frame, roi)
        self._wake.set()

    def latest(self) -> DetectionBatch:
        with self._lock:
            return self._latest

    def reset_tracking(self):
        """v12.14: the camera jumped (rail move) - drop the pending frame and restart the image tracks.
        The reset itself runs in the detector thread (the tracker is not thread-safe)."""
        with self._lock:
            self._job = None
            self._reset_tracks = True

    def get_latest(self) -> List[Detection]:          # v10.2 system.py API
        return list(self.latest().detections)

    def toggle(self) -> bool:
        self.enabled = not self.enabled
        if self.enabled:
            # re-enabling is a retry of whatever failed
            self._load_failed = False
            with self._lock:
                self._failed_prompt = None
                self._prompt_dirty = bool(self._classes)
            self._set_status("loading" if self._model is None else "ready", "enabled")
            self._wake.set()
        else:
            with self._lock:
                self._latest = DetectionBatch(prompt=self.prompt)
            self._set_status("off", "disabled")
            self.fps = 0.0
        return self.enabled

    def stop(self):
        self._running = False
        self._wake.set()
        self._thread.join(timeout=2.0)

    # ------------------------------------------------------------------ helpers
    @property
    def model_tag(self) -> str:
        name = self.model_name or str(self.model_override or self.cfg.get("model", "yolo"))
        return os.path.splitext(os.path.basename(name))[0]

    def thresholds(self) -> Tuple[float, float]:
        """(conf_new, conf_keep): a new object must reach conf_new; a confirmed one is kept down to conf_keep."""
        conf_new = float(self.cfg.get("conf", 0.15))
        return conf_new, min(conf_new, float(self.cfg.get("conf_keep", 0.08)))

    def _sync_tracker_params(self):
        t = self._tracker
        if t is None:
            return
        t.conf_new = self.thresholds()[0]
        t.min_hits = int(self.cfg.get("track_min_hits", 3))
        t.coast = int(self.cfg.get("track_coast_frames", 6))
        t.max_age = max(t.coast + 2, int(self.cfg.get("track_max_age_frames", 12)))
        t.class_agnostic = bool(self.cfg.get("track_class_agnostic", True))

    def _in_self_region(self, bbox) -> bool:
        """v12: box centre inside the image area covered by the gripper / its servo (cable, palm ...)."""
        if not self.self_polys or not bool(self.cfg.get("ignore_self_px", True)):
            return False
        import cv2
        c = (0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3]))
        return any(cv2.pointPolygonTest(np.asarray(pg, np.float32).reshape(-1, 1, 2), c, False) >= 0
                   for pg in self.self_polys if pg is not None and len(pg) >= 3)

    def _set_status(self, state: str, msg: str):
        self.state, self.status = state, msg

    def _error(self, where: str, e: BaseException):
        hint = explain_error(e)
        self.last_error = hint
        self._set_status("error", f"{where}: {hint}")
        print(f"[YOLO ERROR] {where}: {hint}")
        print("[YOLO ERROR] details:\n" + "".join(traceback.format_exception(type(e), e, e.__traceback__))[-2500:])

    def _cache_file(self, word: str) -> Optional[str]:
        if not self._cache_dir:
            return None
        safe = re.sub(r"[^a-z0-9_-]+", "_", word.lower())[:60]
        model_tag = re.sub(r"[^a-z0-9_-]+", "_", os.path.basename(self.model_name or str(self.cfg.get("model", ""))).lower())
        return os.path.join(self._cache_dir, model_tag, f"{safe}.pt")

    def _resolve_weights(self, name: str) -> str:
        if self._weights_dir:
            cand = os.path.join(self._weights_dir, name)
            if os.path.exists(cand):
                return cand
        return name

    def _resolve_device(self):
        import torch
        want = str(self.cfg.get("device", "auto")).lower()
        if want in ("auto", ""):
            if torch.cuda.is_available():
                dev = "cuda:0"
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                dev = "mps"
            else:
                dev = "cpu"
        elif want.isdigit():
            dev = f"cuda:{want}"
        else:
            dev = want
        half_cfg = str(self.cfg.get("half", "auto")).lower()
        half = dev.startswith("cuda") if half_cfg == "auto" else half_cfg in ("1", "true", "yes")
        if dev.startswith("cuda"):
            torch.backends.cudnn.benchmark = True
        return dev, half

    def _build_predict_kw(self):
        kw: Dict[str, object] = {"device": self.device, "verbose": False}
        if self._half:
            try:
                from ultralytics.cfg import DEFAULT_CFG_DICT
                if "quantize" in DEFAULT_CFG_DICT:
                    kw["quantize"] = 16          # new ultralytics: 'half' is deprecated (spammed the v10 log)
                else:
                    kw["half"] = True
            except Exception:
                kw["half"] = True
        self._predict_kw = kw

    # ------------------------------------------------------------------ worker thread
    def _load(self):
        with self._load_lock:            # pre-flight preload and the worker may race
            if self._model is None:
                try:
                    self._load_locked()
                except Exception as e:      # anything unexpected: report once, wait for a retry
                    self._load_failed = True
                    self._model = None
                    self._error("model load", e)

    def _load_locked(self):
        names = [self.model_override] if self.model_override else []
        names += [m for m in [str(self.cfg.get("model", "yoloe-26n-seg.pt"))] if m not in names]
        names += [m for m in self.cfg.get("fallback_models", []) if m and m not in names]
        import torch
        # leave at least half the CPU to the camera + control loop (a 2-core/4-thread laptop gets 2)
        torch.set_num_threads(int(self.cfg.get("torch_threads", 0)) or max(1, (os.cpu_count() or 4) // 2))
        self.device, self._half = self._resolve_device()
        errors = []
        for name in names:
            ok, msg = preflight(name)
            if not ok:
                errors.append(f"{name}: {msg}")
                continue
            if msg != "ok":
                print(f"[YOLO] {msg}")
            self._set_status("loading", f"loading {name} on {self.device.upper()} (first run downloads it) ...")
            try:
                kind = model_kind(name)
                path = self._resolve_weights(name)
                if kind.startswith("yoloe"):
                    from ultralytics import YOLOE
                    model = YOLOE(path)
                elif kind == "world":
                    from ultralytics import YOLOWorld
                    model = YOLOWorld(path)
                else:
                    from ultralytics import YOLO
                    model = YOLO(path)
                self._model, self._kind, self.model_name = model, kind, name
                self._build_predict_kw()
                if name != names[0]:
                    print(f"[YOLO] '{names[0]}' unavailable -> using fallback '{name}'")
                self._set_status("ready", f"{name} loaded ({self.device}{', fp16' if self._half else ''})")
                print(f"[YOLO] Loaded {name} ({kind}) on {self.device}{' fp16' if self._half else ''}, "
                      f"torch threads={torch.get_num_threads()}")
                return
            except Exception as e:
                errors.append(f"{name}: {explain_error(e)}")
                print(f"[YOLO] could not load {name}: {explain_error(e)}")
                print("[YOLO] details:\n" + "".join(traceback.format_exception(type(e), e, e.__traceback__))[-1500:])
        self._load_failed = True
        self._model = None
        self.last_error = errors[0] if errors else "no model"
        self._set_status("error", f"model load: {self.last_error}")
        print(f"[YOLO ERROR] no detector could be loaded: {errors}")

    def _load_pf(self):
        name = str(self.cfg.get("prompt_free_model", "yoloe-26n-seg-pf.pt"))
        with self._load_lock:
            if self._pf is not None:
                return
            self._set_status("loading", f"loading {name} (prompt-free, finds anything) ...")
            try:
                from ultralytics import YOLOE
                self._pf = YOLOE(self._resolve_weights(name))
                if not self._predict_kw:
                    self.device, self._half = self._resolve_device()
                    self._build_predict_kw()
                print(f"[YOLO] Loaded prompt-free {name} on {self.device}")
            except Exception as e:
                self._pf_failed = True
                self._error("prompt-free model", e)

    def _text_embeddings(self, classes: List[str]):
        """Per-word embeddings with an in-memory + on-disk cache. Encodes only the missing words."""
        import torch
        missing = [c for c in classes if c not in self._emb_cache]
        for c in list(missing):
            f = self._cache_file(c)
            if f and os.path.exists(f):
                try:
                    self._emb_cache[c] = torch.load(f, map_location="cpu")
                    missing.remove(c)
                except Exception:
                    pass
        if missing:
            self._set_status("encoding", f"encoding {missing} (first time downloads the text encoder) ...")
            t0 = time.time()
            inner = self._model.model
            pe = None
            # v12: the whole encoding runs under inference_mode. Recent ultralytics releases create the text
            # features inside inference_mode; feeding them to the prompt head (reprta) OUTSIDE it raised
            # "Inference tensors cannot be saved for backward" (found with ultralytics 8.4.184 / torch 2.14).
            with torch.inference_mode():
                if self._kind == "yoloe":
                    # encode in float32, then run the model's own prompt head (reprta) in ITS dtype/device: after
                    # the first FP16 inference the head is half precision and older 8.4 releases mixed dtypes
                    try:
                        head = inner.model[-1]
                        prm = next(head.parameters())
                        raw = inner.get_text_pe(missing, cache_clip_model=True, without_reprta=True)
                        pe = head.get_tpe(raw.to(prm.device, prm.dtype))
                    except (AttributeError, TypeError, StopIteration):
                        pe = None
                if pe is None:
                    try:
                        pe = inner.get_text_pe(missing, cache_clip_model=True)    # keeps the text encoder loaded
                    except TypeError:
                        pe = self._model.get_text_pe(missing)
            pe = pe.detach().float().cpu().clone()        # clone outside inference_mode -> a normal tensor
            for i, c in enumerate(missing):
                self._emb_cache[c] = pe[:, i:i + 1, :].clone()
                f = self._cache_file(c)
                if f:
                    try:
                        os.makedirs(os.path.dirname(f), exist_ok=True)
                        torch.save(self._emb_cache[c], f)
                    except Exception:
                        pass
            print(f"[YOLO] encoded {missing} in {time.time() - t0:.1f}s (cached for next time)")
        return torch.cat([self._emb_cache[c] for c in classes], dim=1)

    def _apply_prompt(self, classes: List[str]):
        if self._kind in ("closed", "yoloe_pf"):
            return                                            # fixed vocabulary: the prompt filters names
        try:
            emb = self._text_embeddings(classes)
            if self._kind == "world":
                dev = next(self._model.model.parameters()).device
                inner = self._model.model
                inner.txt_feats = emb.to(dev)
                inner.model[-1].nc = len(classes)
                inner.names = list(classes)
                self._model.predictor = None
            else:
                self._model.set_classes(list(classes), emb)
        except (AttributeError, TypeError, KeyError, AssertionError) as e:
            # different ultralytics internals -> use the public API (no cache)
            print(f"[YOLO] cached-embedding path unavailable ({type(e).__name__}: {e}) - using set_classes()")
            self._model.set_classes(list(classes))

    def _loop(self):
        while self._running:
            self._wake.wait(timeout=0.5)
            self._wake.clear()
            if not self._running:
                break
            try:
                self._step()
            except Exception as e:  # never let the thread die silently
                self._error("detector thread", e)
                time.sleep(1.0)

    def _step(self):
        if not self.enabled:
            return
        with self._lock:
            classes = list(self._classes)
            dirty = self._prompt_dirty
            failed = self._failed_prompt
            job = self._job
            self._job = None
            reset_tracks = getattr(self, "_reset_tracks", False)
            self._reset_tracks = False
        if reset_tracks and self._tracker is not None:
            self._tracker.reset()
        if not classes:
            return
        free = is_free_prompt(classes)
        if self._startup_hold:
            return                          # torch import / model load would stutter the start-up glide
        if free:
            if self._pf is None:
                if self._pf_failed or time.time() < self._hold_until:
                    return
                self._load_pf()
                if self._pf is None:
                    return
            if dirty:
                with self._lock:
                    if classes == self._classes:
                        self._prompt_dirty = False
                if self._tracker is not None:
                    self._tracker.reset()
                self._set_status("ready", "looking for ANYTHING (prompt-free)")
        elif self._model is None:
            if self._load_failed or time.time() < self._hold_until:
                return                      # wait for a new prompt / [Y] before retrying
            self._load()
            if self._model is None:
                return
        if failed == classes:
            return                          # this prompt already failed - don't hammer pip/downloads
        if dirty and not free:
            try:
                self._apply_prompt(classes)
                with self._lock:
                    if classes == self._classes:
                        self._prompt_dirty = False
                if self._tracker is not None:
                    self._tracker.reset()
                self._set_status("ready", f"looking for {classes}")
            except Exception as e:
                with self._lock:
                    self._failed_prompt = classes
                self._error("prompt", e)
                return
        if job is None:
            return
        max_fps = float(self.cfg.get("max_fps", 20.0))
        wait = (1.0 / max(max_fps, 0.1)) - (time.time() - self._last_run)
        if wait > 0:
            time.sleep(wait)
            with self._lock:                # a newer frame may have arrived while we waited
                if self._job is not None:
                    job, self._job = self._job, None
        t_start = time.time()
        dt_cycle = t_start - self._last_run
        self._last_run = t_start
        try:
            batch = self._infer(job, classes, free)
        except Exception as e:
            if self._half:                  # FP16 trouble on this GPU/driver -> stay in FP32 from now on
                print(f"[YOLO] FP16 inference failed ({explain_error(e)}) - switching to FP32")
                self._half = False
                self._build_predict_kw()
                for m in (self._model, self._pf):          # the cached predictor keeps the fp16 model: rebuild
                    if m is not None:
                        try:
                            m.predictor = None
                            m.model.float()
                        except Exception:
                            pass
                return
            self._error("inference", e)
            time.sleep(0.5)
            return
        with self._lock:
            if self.prompt and parse_prompt(self.prompt) == classes:
                batch.seq = self._latest.seq + 1
                self._latest = batch
        self.frames_done += 1
        self.infer_ms = batch.infer_ms
        if 0 < dt_cycle < 10:
            self.fps = 0.8 * self.fps + 0.2 * (1.0 / dt_cycle) if self.fps > 0 else 1.0 / max(dt_cycle, 1e-3)
        if self.state != "ready":
            self._set_status("ready", f"looking for {classes}")

    def _infer(self, job, classes: List[str], free: bool = False) -> DetectionBatch:
        frame, t_frame, roi = job
        model = self._pf if free else self._model
        kind = "yoloe_pf" if free else self._kind
        ignore = [w.lower() for w in self.cfg.get("free_ignore", [])] if free else []
        x_off, y_off = 0, 0
        img = frame
        if roi is not None:
            x0, y0, x1, y1 = roi
            if x1 - x0 > 32 and y1 - y0 > 32:
                img, x_off, y_off = frame[y0:y1, x0:x1], x0, y0
        t0 = time.time()
        self._sync_tracker_params()                  # thresholds can be changed live ([-] / [=])
        conf_keep = self.thresholds()[1]
        res = model.predict(img, imgsz=int(self.cfg.get("imgsz", 640)),
                                  conf=float(self.cfg.get("free_conf", 0.25) if free else conf_keep),
                                  iou=float(self.cfg.get("iou", 0.5)),
                                  max_det=int(self.cfg.get("max_detections", 10)) * 3, **self._predict_kw)[0]
        dets: List[Detection] = []
        boxes = res.boxes
        masks = getattr(res, "masks", None) if bool(self.cfg.get("use_masks", True)) else None
        names = res.names if hasattr(res, "names") else {}
        jaw_y = int(self.last_jaw_top_y)
        best_raw = None
        n_raw = 0
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            order = np.argsort(-confs)[: int(self.cfg.get("max_detections", 10))]
            polys = None
            if masks is not None:
                try:
                    polys = masks.xy                        # list of (N,2) polygons in input-image pixels
                except Exception:
                    polys = None
            wanted = [c.lower() for c in classes]
            syn = synonym_map(self.prompt)
            seen_boxes: List[Tuple[int, int, int, int]] = []
            for i in order:
                if isinstance(names, dict):
                    label = str(names.get(int(clss[i]), clss[i]))
                elif isinstance(names, (list, tuple)) and int(clss[i]) < len(names):
                    label = str(names[int(clss[i])])
                else:
                    label = classes[int(clss[i])] if int(clss[i]) < len(classes) else str(clss[i])
                if free:
                    if any(w == label.lower() or w in label.lower().split() for w in ignore):
                        continue
                elif kind in ("closed", "yoloe_pf") and not any(w in label.lower() or label.lower() in w
                                                               for w in wanted):
                    continue
                label = syn.get(label, label)
                n_raw += 1
                if best_raw is None or float(confs[i]) > best_raw[1]:
                    best_raw = (label, float(confs[i]))
                x0, y0, x1, y1 = xyxy[i]
                bbox = (int(x0 + x_off), int(y0 + y_off), int(x1 + x_off), int(y1 + y_off))
                box_area = max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1])
                frame_area = float(frame.shape[0] * frame.shape[1])
                if free and box_area > float(self.cfg.get("free_max_area_frac", 0.35)) * frame_area:
                    continue                                 # the table / background, not an object
                # Table-top picks should not use a near-full-frame object/hand/background hypothesis. This also
                # prevents one bad mask from tinting most of the preview or biasing a pick toward the hand.
                if box_area > float(self.cfg.get("max_box_area_frac", 0.32)) * frame_area:
                    continue
                # ignore the gripper jaws at the bottom of the image (v10.2 filter)
                if bbox[3] > jaw_y + 15 and 0.5 * (bbox[1] + bbox[3]) > jaw_y - 10:
                    continue
                # v12: ignore the arm itself (gripper servo / palm / cable region projected from the model)
                if self._in_self_region(bbox):
                    continue
                # synonyms can fire on the same object twice: keep the higher-confidence box only
                if any(_iou(bbox, b) > 0.6 for b in seen_boxes):
                    continue
                seen_boxes.append(bbox)
                poly = None
                if polys is not None and i < len(polys) and len(polys[i]) >= 3:
                    raw_poly = np.asarray(polys[i], dtype=np.float32) + np.array([x_off, y_off], np.float32)
                    poly = sanitize_instance_polygon(raw_poly, bbox, frame.shape)
                gp, ang, short_px, long_px, cnt, src = self._grasp.estimate_ex(frame, bbox, None, poly, jaw_y)
                dets.append(Detection(label, float(confs[i]), bbox, gp, ang, short_px, long_px, cnt, t_frame,
                                      seg_source=src))
        self.best_raw, self.n_raw = best_raw, n_raw
        if self._tracker is not None:
            dets = self._tracker.update(dets)          # coasted tracks keep their own (older) t_frame
        return DetectionBatch(dets, t_frame, ", ".join(classes), (time.time() - t0) * 1000.0)

    # ------------------------------------------------------------------ start-up check (called by the app)
    def release_hold(self):
        """Called by the app when its start-up move is finished: model loading may begin."""
        self._startup_hold = False
        self._wake.set()

    def startup_check(self, preload_delay_s: float = 0.0, hold_for_startup: bool = False):
        """Run preflight + preload the model in the background so the first prompt is fast. With
        `hold_for_startup` nothing heavy happens until `release_hold()`; `preload_delay_s` adds a delay."""
        if not self.enabled:
            return
        self._startup_hold = bool(hold_for_startup)
        self._hold_until = time.time() + max(0.0, float(preload_delay_s))

        def _go():
            name = str(self.cfg.get("model", "yoloe-26n-seg.pt"))
            ok, msg = preflight(name)
            if not ok:
                fb_ok = any(preflight(m)[0] for m in self.cfg.get("fallback_models", []))
                if not fb_ok:
                    self._load_failed = True
                    self.last_error = msg
                    self._set_status("error", msg)
                    print(f"[YOLO ERROR] {msg}")
                    return
            print(f"[YOLO] pre-flight: {msg}")
            if self._startup_hold or preload_delay_s > 0:
                self._set_status("idle", "detector loads after the start-up move")
            while self._startup_hold and self._running:
                time.sleep(0.1)
            if preload_delay_s > 0:
                time.sleep(max(0.0, self._hold_until - time.time()))
            if self.cfg.get("preload", True) and self.enabled and self._model is None:
                self._load()
                if self._model is not None and self._classes:
                    self._wake.set()          # encode the default prompt right away
        threading.Thread(target=_go, daemon=True, name="detector-preflight").start()


YoloWorldDetector = OpenVocabDetector   # v10.2 name kept for old scripts
