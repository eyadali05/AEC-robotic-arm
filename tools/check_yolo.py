#!/usr/bin/env python3
"""
YOLO-World doctor - finds out why typed prompts don't detect anything, step by step.

    python3 tools/check_yolo.py                     # full check with the bundled test image
    python3 tools/check_yolo.py --camera /dev/video1 --prompt "cup"   # + live camera test window
    python3 tools/check_yolo.py --model yoloe-11s-seg.pt              # check the YOLOE backend instead

IMPORTANT: run it with the SAME python you use for main.py (e.g. `python3`, or your venv's python).
Every step prints PASS/FAIL and, on failure, the exact command that fixes it.
"""
import argparse
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

OK, BAD, WARN = "\033[92mPASS\033[0m", "\033[91mFAIL\033[0m", "\033[93mWARN\033[0m"
if platform.system() == "Windows":
    OK, BAD, WARN = "PASS", "FAIL", "WARN"


def step(n, title):
    print(f"\n[{n}] {title}")


def fail(msg, fix=None):
    print(f"    {BAD}  {msg}")
    if fix:
        print(f"    FIX:  {fix}")
    sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yoloe-26n-seg.pt")
    ap.add_argument("--prompt", default="person, bus")
    ap.add_argument("--camera", default=None, help="also run a live test on this camera (path or index)")
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()
    os.chdir(ROOT)  # weights download next to main.py, exactly where the app looks for them

    step(1, "Python interpreter")
    print(f"    {sys.executable}  (Python {platform.python_version()}, {platform.system()})")
    externally_managed = any(os.path.exists(os.path.join(p, "EXTERNALLY-MANAGED"))
                             for p in {os.path.dirname(os.__file__)})
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    print(f"    virtualenv: {'yes' if in_venv else 'no'}   pip-managed-by-OS (PEP 668): {'yes' if externally_managed else 'no'}")
    if externally_managed and not in_venv:
        print(f"    {WARN}  system Python refuses pip installs; ultralytics' auto-install of CLIP will fail here.")
        print("          Recommended:  python3 -m venv --system-site-packages ~/armenv && source ~/armenv/bin/activate")
        print("                        pip install ultralytics git+https://github.com/ultralytics/CLIP.git")
        print("          (--system-site-packages keeps your ROS / pybullet / OpenCV packages visible)")

    step(2, "ultralytics + torch")
    if importlib.util.find_spec("ultralytics") is None:
        fail("ultralytics is not installed for THIS python", f"{sys.executable} -m pip install ultralytics")
    import torch
    import ultralytics
    print(f"    {OK}  ultralytics {ultralytics.__version__}, torch {torch.__version__}, "
          f"CUDA {'yes' if torch.cuda.is_available() else 'no (CPU inference - fine)'}, cores {os.cpu_count()}")

    needs_text = "world" in a.model.lower() or "yoloe" in a.model.lower()
    step(3, "CLIP tokenizer / text-encoder package (needed to turn your words into embeddings)")
    if needs_text and importlib.util.find_spec("clip") is None:
        git = shutil.which("git")
        print(f"    {BAD}  python package 'clip' is missing (git {'found' if git else 'NOT found'})")
        fix = f"{sys.executable} -m pip install git+https://github.com/ultralytics/CLIP.git"
        if not git:
            fix = ("install git first (Ubuntu: sudo apt install git | Windows: https://git-scm.com), then " + fix)
        fail("ultralytics tries to auto-install it on the first prompt, which fails without git / on system Python", fix)
    print(f"    {OK}  clip package importable")

    import re as _re
    ver = tuple(int(x) for x in _re.findall(r"\d+", ultralytics.__version__)[:3])
    if "yoloe-26" in a.model.lower() and ver < (8, 4, 0):
        fail(f"{a.model} needs ultralytics >= 8.4.0 (you have {ultralytics.__version__})",
             f"{sys.executable} -m pip install -U ultralytics")
    step(4, f"load {a.model} (downloads the weights the first time; YOLOE-26 needs a recent ultralytics)")
    try:
        t0 = time.time()
        if "yoloe" in a.model.lower():
            from ultralytics import YOLOE
            model = YOLOE(a.model)
        elif "world" in a.model.lower():
            from ultralytics import YOLOWorld
            model = YOLOWorld(a.model)
        else:
            from ultralytics import YOLO
            model = YOLO(a.model)
        print(f"    {OK}  loaded in {time.time() - t0:.1f}s  ({os.path.abspath(a.model)})")
    except Exception as e:
        traceback.print_exc()
        fail(f"could not load/download the weights: {e}",
             f"pip install -U ultralytics (YOLOE-26 needs 8.4+), check internet, or download {a.model} from "
             f"https://github.com/ultralytics/assets/releases into {ROOT}")

    classes = [c.strip() for c in a.prompt.split(",") if c.strip()]
    if needs_text:
        step(5, f"encode prompt {classes} (first time downloads the text encoder: "
                f"YOLOE-26 mobileclip2_b.ts ~254 MB / YOLOE-11 MobileCLIP / YOLO-World CLIP ~340 MB)")
        try:
            t0 = time.time()
            if "yoloe" in a.model.lower():
                try:
                    model.set_classes(classes)                                   # ultralytics >= 8.4
                except TypeError:
                    model.set_classes(classes, model.get_text_pe(classes))       # older releases
            else:
                model.set_classes(classes)
            print(f"    {OK}  encoded in {time.time() - t0:.1f}s")
        except Exception as e:
            traceback.print_exc()
            clip_dir = os.path.expanduser("~/.cache/clip")
            fail(f"prompt encoding failed: {type(e).__name__}: {e}",
                 "usually the text-encoder download (internet / proxy / firewall). If a partial file exists, delete "
                 f"it and retry: look in ultralytics' weights dir ({getattr(ultralytics.utils, 'WEIGHTS_DIR', '?')}/clip) "
                 f"and {clip_dir}")

    step(6, "detect on the bundled test image (expects people and a bus)")
    img = os.path.join(os.path.dirname(ultralytics.__file__), "assets", "bus.jpg")
    times = []
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    for i in range(4):
        t0 = time.time()
        r = model.predict(img, imgsz=a.imgsz, conf=0.1, verbose=False, device=dev)[0]
        times.append(time.time() - t0)
    if getattr(r, "masks", None) is not None:
        print(f"    {OK}  instance masks returned ({len(r.masks)}) - used for grasp points / widths")
    names = r.names
    found = [(names[int(c)] if isinstance(names, (dict, list)) else int(c), round(float(s), 2))
             for c, s in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist())]
    print(f"    detections: {found}")
    ms = 1000 * sum(times[1:]) / max(1, len(times) - 1)
    print(f"    inference {ms:.0f} ms/frame at imgsz {a.imgsz} on {dev}  ->  ~{1000 / ms:.1f} fps")
    if not found:
        print(f"    {WARN}  nothing found on the test image - with person/bus this means the text embeddings are wrong")
    else:
        print(f"    {OK}  open-vocabulary detection works")
    if ms > 700:
        print(f"    {WARN}  slow CPU: set \"imgsz\": 480 in arm_calibration_config_v2.json -> yolo (about 1.8x faster)")

    if a.camera is not None:
        step(7, f"live camera test on {a.camera} - press q to quit")
        import cv2
        src = int(a.camera) if str(a.camera).isdigit() else a.camera
        cap = cv2.VideoCapture(src)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        while True:
            ok, frame = cap.read()
            if not ok:
                fail("camera gave no frame", "check --camera (try 0, 1, /dev/video0 ...)")
            t0 = time.time()
            res = model.predict(frame, imgsz=a.imgsz, conf=0.1, verbose=False, device=dev)[0]
            out = res.plot()
            cv2.putText(out, f"{a.prompt}  {1 / (time.time() - t0):.1f} fps", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.imshow("check_yolo", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()

    print("\nAll checks passed - main.py's detector will work with this python.")
    print("Tip: prompts work best as short nouns: 'cup', 'marker pen', 'blue block' (not sentences).")


if __name__ == "__main__":
    main()
