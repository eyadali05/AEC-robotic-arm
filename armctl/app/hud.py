"""
HUD rendering for the camera window.

v12 = v11 HUD (toasts, start-up banner, pick-ability counts) + v10.3/10.4 diagnostics: detector thresholds and
best raw score ("0 det" always says why), camera-model CAL check, FSM state trail, DRY RUN banner, plus the
camera-measured gripper-tip height above the table (scan-pose calibration Shift+J).
"""
from __future__ import annotations

import time
from typing import List, Tuple

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX

ROW1_Y = (640, 695)
ROW2_Y = (590, 632)
ROW2_BUTTONS: List[Tuple[str, int, int]] = [
    ("prompt", 15, 185), ("yolo", 195, 365), ("neutral", 375, 555), ("release", 565, 705), ("stop", 715, 845),
    ("minimal", 855, 1025), ("style", 1035, 1265),
]
BADGE = (8, 8, 600, 36)
RAIL_HOME_BTN = (1110, 186, 1265, 214)     # v12.16: full arm + conveyor HOME

YOLO_COLORS = {"ready": (120, 255, 120), "error": (60, 60, 255), "loading": (0, 210, 255),
               "encoding": (0, 210, 255), "idle": (230, 180, 255), "off": (150, 150, 150)}


def button_at(x: int, y: int, minimal: bool = False) -> str:
    if minimal:
        x0, y0, x1, y1 = BADGE
        return "minimal" if (x0 <= x <= x1 and y0 <= y <= y1) else ""
    if ROW1_Y[0] <= y <= ROW1_Y[1]:
        if 15 <= x <= 185:
            return "home"
        if 195 <= x <= 365:
            return "scan"
        if 375 <= x <= 555:
            return "mode"
        if 565 <= x <= 705:
            return "reset_ids"
        for i in range(4):
            bx0 = 715 + i * 110
            if bx0 <= x <= bx0 + 100:
                return f"go{i}"
        if 1155 <= x <= 1265:
            return "auto"
    bx0, by0, bx1, by1 = RAIL_HOME_BTN
    if bx0 <= x <= bx1 and by0 <= y <= by1:
        return "rail_home"
    if ROW2_Y[0] <= y <= ROW2_Y[1]:
        for name, x0, x1 in ROW2_BUTTONS:
            if x0 <= x <= x1:
                return name
    return ""


def _fps_text(app) -> str:
    det = app.vision.detector
    cam_fps = float(getattr(app.vision.camera, "fps", 0.0))
    yolo = f"{det.fps:.1f}" if det.enabled else "off"
    return f"CAM {cam_fps:4.1f} | LOOP {app.loop_fps:4.1f} | YOLO {yolo} fps"


def _draw_typing(app, display):
    if not app.typing:
        return
    cursor = "_" if int(time.time() * 2) % 2 == 0 else " "
    cv2.rectangle(display, (240, 225), (1040, 280), (40, 40, 40), -1)
    cv2.rectangle(display, (240, 225), (1040, 280), (230, 180, 255), 2)
    cv2.putText(display, f"FIND> {app.typed}{cursor}", (255, 261), FONT, 0.8, (255, 255, 255), 2)
    cv2.putText(display, "Enter = search + save   Esc = cancel   (Label|class|synonym, comma = more, * = ANYTHING)",
                (255, 300), FONT, 0.47, (230, 180, 255), 1)


def _draw_toasts(app, display):
    """Pop-up notifications (newest at the bottom), e.g. why a clicked object was not picked."""
    now = time.time()
    live = [t for t in list(getattr(app, "toasts", [])) if t[2] > now]
    if not live:
        return
    y = 290                                   # below the FSM trail bar (v12)
    for text, col, t_end in live[-3:]:
        txt = text[:110]
        (tw, th), _ = cv2.getTextSize(txt, FONT, 0.62, 2)
        x0 = max(10, (display.shape[1] - tw) // 2 - 14)
        overlay = display.copy()
        cv2.rectangle(overlay, (x0, y - th - 14), (x0 + tw + 28, y + 12), (25, 25, 25), -1)
        cv2.addWeighted(overlay, 0.78, display, 0.22, 0, dst=display)
        cv2.rectangle(display, (x0, y - th - 14), (x0 + tw + 28, y + 12), col, 2)
        cv2.putText(display, txt, (x0 + 14, y), FONT, 0.62, col, 2, cv2.LINE_AA)
        y += th + 34


def _draw_startup(app, display):
    phase = getattr(app, "startup_phase", "DONE")
    if phase in ("DONE",):
        return
    msg = {"INIT": "STARTING ...", "WARMUP": "STARTUP: HOLDING POSITION (warm-up)",
           "HOMING": "STARTUP: GLIDING TO HOME"}.get(phase, phase)
    cv2.putText(display, msg, (400, 230), FONT, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(display, msg, (400, 230), FONT, 0.9, (0, 220, 255), 2, cv2.LINE_AA)


def _det_extra(det) -> str:
    """v10.3: thresholds + best raw score, so '0 det' always says WHY (nothing there vs. under threshold)."""
    if not hasattr(det, "thresholds"):
        return ""
    new, keep = det.thresholds()
    best = getattr(det, "best_raw", None)
    raw = f"top raw: {best[0]} {best[1]:.2f}" if best else "top raw: none"
    return f"thr {new:.2f}/{keep:.2f} [-/=] | {raw}"


def _calib_text(app):
    c = getattr(app.vision, "calib", None)
    if not c or c.get("z_resid_cm") is None:
        return "", (200, 200, 200)
    z, r = c["z_resid_cm"], c.get("reproj_px")
    bad = abs(z) > 2.0 or (r is not None and r > 25)
    txt = f"CAL z-resid {z:+.1f}cm" + ("" if r is None else f" reproj {r:.0f}px") + (" CHECK!" if bad else " ok")
    return txt, ((0, 140, 255) if bad else (150, 230, 150))


def _tip_text(app):
    """v12: gripper-tip height above the real table as the CAMERA measures it (markers), vs. the scan target."""
    th = getattr(app.vision, "tip_height", None)
    if not th or th.get("m") is None or time.time() - th.get("t", 0.0) > 2.0:
        return "", (200, 200, 200)
    S = app.cfg.section("scan")
    want = float(S.get("tip_height_m", 0.12))
    h = float(th["m"])
    near = app._near_scan_pose() if hasattr(app, "_near_scan_pose") else False
    txt = f"TIP {h*100:.1f}cm above table"
    if near:
        ok = abs(h - want) <= float(S.get("tolerance_m", 0.006))
        txt += f" (scan target {want*100:.0f}cm{' ok' if ok else ' - press Shift+J'})"
        return txt, ((150, 230, 150) if ok else (0, 170, 255))
    return txt, (200, 200, 200)


def _rail_text(app):
    """v12.14: one compact rail line (position from the ESP32 telemetry)."""
    rail = getattr(app, "rail", None)
    if rail is None or not bool(app.cfg.section("rail").get("enabled", True)):
        return "", (200, 200, 200)
    if not rail.available:
        return "RAIL: n/a", (150, 150, 150)
    st = rail.status
    sync = getattr(app, "rail_sync", None)
    dstate = getattr(sync, "direction_state", "")
    cam_primary = bool(getattr(sync, "camera_primary", False))
    if dstate == "mismatch" and not cam_primary:
        return f"RAIL EST {rail.position_mm:5.1f}mm GEOMETRY MISMATCH", (60, 60, 255)
    if dstate in ("INVERTED", "RESTART"):
        return f"RAIL {rail.position_mm:5.1f}mm DIR {'INVERTED' if dstate == 'INVERTED' else 'RESTART'}", (60, 60, 255)
    if getattr(app, "_rail_search", None) is not None:
        tag, col = f"SEARCH {app._rail_search.state}", (255, 200, 0)
    elif st.running:
        tag, col = "MOVING", (0, 220, 255)
    elif st.fault or rail.comm_fault:
        tag, col = f"FAULT {st.fault}", (60, 60, 255)
    elif not st.homed:
        tag, col = "NOT HOMED", (0, 140, 255)
    elif not st.enabled:
        tag, col = "MOTOR OFF", (0, 140, 255)
    elif getattr(rail, "requires_physical_verification", False) and app.rail_sync.geometry_issue():
        tag, col = "VERIFY REQUIRED", (0, 140, 255)
    elif cam_primary and dstate in ("mismatch", "suspect"):
        tag, col = "READY (CAM-CORRECTED)", (0, 220, 255)     # advisory: the camera re-measures every target
    else:
        tag, col = "READY", (0, 255, 120)
    return f"RAIL EST {rail.position_mm:5.1f}mm {tag}", col


def _fsm_trail(app) -> str:
    task = app.executive.task
    if task is None or not getattr(task, "history", None):
        return ""
    if not app.executive.is_busy() and time.time() - task.history[-1][0] > 15.0:
        return ""
    names = [h[2] for h in task.history[-6:]]
    reason = task.history[-1][3]
    return f"FSM {task.name}: " + " > ".join(names) + (f"  [{reason}]" if reason else "")


def draw_minimal(app, display: np.ndarray):
    det = app.vision.detector
    x0, y0, x1, y1 = BADGE
    overlay = display.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, display, 0.45, 0, dst=display)
    cv2.putText(display, ("DRY RUN | " if getattr(app.settings, "dry_run", False) else "") +
                _fps_text(app) + f" | {len(app.vision.detections)} det", (x0 + 8, y0 + 20),
                FONT, 0.5, (0, 255, 128), 1, cv2.LINE_AA)
    line = ""
    if app.executive.is_busy():
        line = f"{app.executive.state}  {app.executive.status_message}"
    elif det.state in ("error", "loading", "encoding"):
        line = f"YOLO: {det.status}"
    elif det.enabled:
        line = f"{getattr(det, 'model_tag', 'YOLO')} '{det.prompt}' | {_det_extra(det)}"
    if line:
        col = (60, 60, 255) if det.state == "error" and not app.executive.is_busy() else (0, 220, 255)
        cv2.putText(display, line[:120], (x0 + 8, y1 + 22), FONT, 0.5, col, 1, cv2.LINE_AA)
    prog = app.executive.progress
    if prog is not None:
        cv2.rectangle(display, (x0, y1 + 30), (int(x0 + (x1 - x0) * np.clip(prog, 0, 1)), y1 + 34), (0, 255, 100), -1)
    trail = _fsm_trail(app)
    if trail:
        cv2.putText(display, trail[:150], (x0 + 8, y1 + 54), FONT, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    _draw_typing(app, display)
    _draw_startup(app, display)
    _draw_toasts(app, display)


def draw_hud(app, display: np.ndarray):
    if app.minimal:
        draw_minimal(app, display)
        return
    kin, ex, cfg, vis = app.kin, app.executive, app.cfg, app.vision
    det = vis.detector
    mode_name = app.MODES[app.mode_idx]
    q_deg = np.degrees(kin.current_q).round(1)
    tcp_cm = kin.get_tcp_pose() * 100.0
    P_cfg = cfg.section("pick")
    style_str = str(P_cfg.get("movement_style", "curved")).upper()
    drop_str = f"AUTO-DROP {P_cfg.get('hold_picked_duration_s', 3.0):.0f}s" if P_cfg.get("auto_drop_after_hold", True) else "HOLD-TO-PLACE"

    cv2.rectangle(display, (15, 8), (1265, 178), (25, 25, 25), -1)
    cv2.putText(display, f"MODE: {mode_name} | STATE: {ex.state} | Servos: {kin.last_sent_us} | "
                         f"ESP32: {app.bridge.esp32_status[:22]}", (25, 32), FONT, 0.52, (0, 255, 128), 2)
    q_txt = "[" + ", ".join(f"{float(v):.1f}" for v in q_deg) + "]"
    cv2.putText(display, f"Joints(deg): {q_txt} | TCP: ({tcp_cm[0]:.1f}, {tcp_cm[1]:.1f}, Z={tcp_cm[2]:.1f})cm | "
                         f"Pick: {drop_str} | Path: {style_str}", (25, 56), FONT, 0.47, (255, 220, 100), 2)
    cv2.putText(display, f"STATUS: {ex.status_message}"[:118], (25, 82), FONT, 0.52, (0, 220, 255), 2)
    banner_col = (0, 255, 100) if app.auto_calibrated else (0, 200, 255)
    banner = app.calib_banner
    if getattr(app.settings, "dry_run", False):
        banner = "DRY RUN - NO SERVO OUTPUT | " + banner
        banner_col = (0, 140, 255)
    cv2.putText(display, banner[:110], (25, 108), FONT, 0.50, banner_col, 2)

    prompt = det.prompt if det.prompt else "-"
    ycol = YOLO_COLORS.get(det.state, (230, 180, 255))
    infer = f" {det.infer_ms:.0f}ms" if det.infer_ms else ""
    model = getattr(det, "model_name", "") or str(cfg.section("yolo").get("model", ""))
    n_pick = sum(1 for d in vis.detections if getattr(d, "pickable", False))
    yolo_txt = (f"{model.replace('.pt', '')}[{det.state}] '{prompt}' {len(vis.detections)} det ({n_pick} pickable)"
                f"{infer} | {_det_extra(det)} | {det.status}")
    cv2.putText(display, yolo_txt[:125], (25, 134), FONT, 0.47, ycol, 2 if det.state == "error" else 1)

    ws = vis.workspace_roi
    held = f" | HOLDING '{app.ctx.held.label}'" if app.ctx.held else ""
    cv2.putText(display, f"{_fps_text(app)} | WS: {ws.marker_count} markers {'ON' if ws.active else 'off'}{held}",
                (25, 160), FONT, 0.47, (200, 200, 200), 1)
    cal, cal_col = _calib_text(app)
    if cal:
        cv2.putText(display, cal, (600, 160), FONT, 0.47, cal_col, 1)
    tip, tip_col = _tip_text(app)
    if tip:
        cv2.putText(display, tip[:60], (600, 136 + 40), FONT, 0.45, tip_col, 1)
    rail_txt, rail_col = _rail_text(app)
    rail = getattr(app, "rail", None)
    if rail_txt and rail is not None and rail.available:
        x0, y0, x1, y1 = RAIL_HOME_BTN
        ready = bool(rail.homed)
        cv2.rectangle(display, (x0, y0), (x1, y1), (0, 120, 160) if ready else (70, 70, 70), -1)
        cv2.putText(display, "ARM+RAIL HOME", (x0 + 7, y0 + 20), FONT, 0.48, (255, 255, 255) if ready else (170, 170, 170),
                    2)
    if rail_txt:
        (tw, th), _ = cv2.getTextSize(rail_txt, FONT, 0.46, 1)
        cv2.rectangle(display, (15, 186), (min(25 + tw + 10, 375), 214), (25, 25, 25), -1)
        cv2.putText(display, rail_txt[:44], (25, 205), FONT, 0.46, rail_col, 1, cv2.LINE_AA)
    trail = _fsm_trail(app)
    if trail:
        cv2.rectangle(display, (15, 220), (1265, 246), (25, 25, 25), -1)
        cv2.putText(display, trail[:150], (25, 238), FONT, 0.47, (255, 255, 255), 1, cv2.LINE_AA)

    # Shoulder load gauge
    tau, ratio = kin.shoulder_load()
    gx0, gy0, gw = 1040, 142, 215
    col = (0, 200, 0) if ratio < 0.6 else ((0, 200, 255) if ratio < 1.0 else (0, 0, 255))
    cv2.rectangle(display, (gx0, gy0), (gx0 + gw, gy0 + 26), (60, 60, 60), -1)
    cv2.rectangle(display, (gx0, gy0), (gx0 + int(gw * min(ratio, 1.5) / 1.5), gy0 + 26), col, -1)
    x_st = gx0 + int(gw / 1.5)
    cv2.line(display, (x_st, gy0 - 2), (x_st, gy0 + 28), (255, 255, 255), 1)
    cv2.putText(display, f"SHOULDER {abs(tau):.2f}Nm {ratio*100:.0f}%", (gx0 + 6, gy0 + 19), FONT, 0.45, (255, 255, 255), 1)

    prog = ex.progress
    if prog is not None:
        cv2.rectangle(display, (380, 186), (900, 214), (30, 30, 30), -1)
        cv2.rectangle(display, (380, 186), (int(380 + 520 * np.clip(prog, 0, 1)), 214), (0, 255, 100), -1)
        cv2.putText(display, f"{ex.state} - {ex.status_message}"[:48], (395, 206), FONT, 0.50, (0, 0, 0), 2)

    _draw_typing(app, display)
    _draw_startup(app, display)
    _draw_toasts(app, display)

    # Bottom toolbar (v9 row)
    cv2.rectangle(display, (15, 640), (185, 695), (0, 140, 0), -1)
    cv2.putText(display, "HOME (H)", (42, 674), FONT, 0.56, (255, 255, 255), 2)
    cv2.rectangle(display, (195, 640), (365, 695), (180, 100, 0), -1)
    cv2.putText(display, "SCAN (V)", (225, 674), FONT, 0.56, (255, 255, 255), 2)
    cv2.rectangle(display, (375, 640), (555, 695), (130, 60, 140), -1)
    cv2.putText(display, f"{mode_name[:10]}", (390, 674), FONT, 0.52, (255, 255, 255), 2)
    cv2.rectangle(display, (565, 640), (705, 695), (70, 70, 70), -1)
    cv2.putText(display, "RESET IDs", (580, 674), FONT, 0.52, (255, 255, 255), 2)
    now = time.time()
    for i, m_id in enumerate(app.settings.target_ids[:4]):
        bx0 = 715 + i * 110
        ready = m_id in vis.registry and (now - vis.registry[m_id].timestamp) < 3.0
        cv2.rectangle(display, (bx0, 640), (bx0 + 100, 695), (0, 160, 80) if ready else (55, 55, 55), -1)
        cv2.putText(display, f"GO ID:{m_id}", (bx0 + 10, 674), FONT, 0.52, (255, 255, 255), 2)
    cv2.rectangle(display, (1155, 640), (1265, 695), (0, 110, 200), -1)
    cv2.putText(display, "AUTO (A)", (1168, 674), FONT, 0.52, (255, 255, 255), 2)

    # Second row
    labels = {
        "prompt": "FIND OBJ (T)",
        "yolo": f"YOLO {'ON' if det.enabled else 'OFF'} (Y)",
        "neutral": "NEUTRAL (N)",
        "release": "RELEASE (U)",
        "stop": "STOP (B)",
        "minimal": "MINIMAL (D)",
        "style": f"PATH:{style_str[:7]} (F)",
    }
    colors = {
        "prompt": (150, 70, 150), "yolo": (110, 80, 40), "neutral": (0, 120, 120),
        "release": (40, 110, 180), "stop": (0, 0, 170), "minimal": (90, 90, 90), "style": (60, 130, 90)
    }
    for name, x0, x1 in ROW2_BUTTONS:
        cv2.rectangle(display, (x0, ROW2_Y[0]), (x1, ROW2_Y[1]), colors[name], -1)
        cv2.putText(display, labels[name], (x0 + 10, ROW2_Y[0] + 28), FONT, 0.48, (255, 255, 255), 2)
