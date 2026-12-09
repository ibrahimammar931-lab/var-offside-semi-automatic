"""Landmark pixels: OpenCV click window (local, with a screen) or json mode (MANUAL dicts + pixel grid view).
Source: 03 cell 10 (fit_ellipse_poly, click_landmarks, show_grid; make_minimap is in ..ui_common) and
        03 cell 11 (input mode, landmarks_pixels.json, circle_pixels.json, sideline_pixels.json).
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd

from ...common.plotting import show
from ..ui_common import gui_available, make_minimap


def fit_ellipse_poly(uv, n=240):
    # ellipse through >= 5 image points as an (n, 2) polygon in image pixels (or None)
    uv = np.asarray(uv, np.float32).reshape(-1, 2)
    if len(uv) < 5: return None
    try: (cx, cy), (w_, h_), ang = cv2.fitEllipse(uv)
    except cv2.error: return None
    t = np.linspace(0, 2 * np.pi, n); a, b, th = w_ / 2, h_ / 2, np.radians(ang)
    return np.c_[cx + a * np.cos(t) * np.cos(th) - b * np.sin(t) * np.sin(th), cy + a * np.cos(t) * np.sin(th) + b * np.sin(t) * np.cos(th)]


def click_landmarks(ctx, cam, img, names, existing, spec=None, curve=False):
    # interactive; returns (dict name → [u, v], stop_flag)
    # curve=True: the points are free points ON the centre-circle outline (spec[name] = dict(xyz=None, label=...))
    cfg, pitch = ctx.cfg, ctx.pitch
    L, CY, R_CIRCLE = pitch.L, pitch.CY, pitch.R_CIRCLE
    WW, WH = cfg.WINDOW; ih, iw = img.shape[:2]
    spec = spec or pitch.LANDMARKS
    pts = {k: list(v) for k, v in existing.items() if k in spec}
    cur = next((i for i, n in enumerate(names) if n not in pts), len(names))
    z_fit = min(WW / iw, WH / ih)
    st = dict(z=z_fit, ox=0.0, oy=0.0, mx=WW // 2, my=WH // 2, pan=None, click=None)
    mini, mS, mM = make_minimap(pitch); win = f"{cam} - click landmarks"

    def clamp():
        vw, vh = WW / st["z"], WH / st["z"]
        st["ox"] = float(min(max(st["ox"], min(0, iw - vw)), max(0, iw - vw))); st["oy"] = float(min(max(st["oy"], min(0, ih - vh)), max(0, ih - vh)))
    def zoom_at(wx, wy, f):
        u, v = st["ox"] + wx / st["z"], st["oy"] + wy / st["z"]
        st["z"] = float(np.clip(st["z"] * f, z_fit, 24.0)); st["ox"], st["oy"] = u - wx / st["z"], v - wy / st["z"]; clamp()
    def on_mouse(ev, wx, wy, flags, _):
        st["mx"], st["my"] = wx, wy
        if ev == cv2.EVENT_LBUTTONDOWN: st["click"] = (st["ox"] + wx / st["z"], st["oy"] + wy / st["z"])
        elif ev == cv2.EVENT_RBUTTONDOWN: st["pan"] = (wx, wy, st["ox"], st["oy"])
        elif ev == cv2.EVENT_RBUTTONUP: st["pan"] = None
        elif ev == cv2.EVENT_MOUSEMOVE and st["pan"] is not None and (flags & cv2.EVENT_FLAG_RBUTTON):
            x0, y0, ox0, oy0 = st["pan"]; st["ox"] = ox0 - (wx - x0) / st["z"]; st["oy"] = oy0 - (wy - y0) / st["z"]; clamp()
        elif ev == cv2.EVENT_MOUSEWHEEL:
            d = cv2.getMouseWheelDelta(flags) if hasattr(cv2, "getMouseWheelDelta") else flags
            zoom_at(wx, wy, 1.25 if d > 0 else 1 / 1.25)

    def render():
        z, ox, oy = st["z"], st["ox"], st["oy"]
        canvas = cv2.warpAffine(img, np.array([[z, 0, -ox * z], [0, z, -oy * z]], np.float32), (WW, WH),
                                flags=cv2.INTER_NEAREST if z > 4 else cv2.INTER_LINEAR)
        for n, (u, v) in pts.items():
            p = (int(round((u - ox) * z)), int(round((v - oy) * z)))
            if 0 <= p[0] < WW and 0 <= p[1] < WH:
                cv2.drawMarker(canvas, p, (0, 255, 0), cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)
                cv2.putText(canvas, n, (p[0] + 7, p[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
        if curve and len(pts) >= 5:                                  # live ellipse through the circle points placed so far
            el = fit_ellipse_poly(list(pts.values()))
            if el is not None: cv2.polylines(canvas, [np.round(np.c_[(el[:, 0] - ox) * z, (el[:, 1] - oy) * z]).astype(np.int32).reshape(-1, 1, 2)], True, (255, 0, 255), 1, cv2.LINE_AA)
        cv2.line(canvas, (st["mx"], 0), (st["mx"], WH), (0, 255, 255), 1); cv2.line(canvas, (0, st["my"]), (WW, st["my"]), (0, 255, 255), 1)
        # mini-map (bottom right)
        m = mini.copy()
        if curve:                                                    # circle mode: highlight the whole centre circle
            if cur < len(names):
                cc = np.round(np.c_[mM + (L / 2 + R_CIRCLE * np.cos(np.linspace(0, 2 * np.pi, 90))) * mS, mM + (CY + R_CIRCLE * np.sin(np.linspace(0, 2 * np.pi, 90))) * mS]).astype(np.int32)
                cv2.polylines(m, [cc.reshape(-1, 1, 2)], True, (0, 0, 255), 2, cv2.LINE_AA)
        else:
            for i, n in enumerate(names):
                x, y, zz = spec[n]["xyz"]; p = (int(mM + x * mS), int(mM + y * mS))
                if n in pts: cv2.circle(m, p, 3, (0, 255, 0), -1, cv2.LINE_AA)
                elif i != cur: cv2.circle(m, p, 2, (170, 170, 170), -1, cv2.LINE_AA)
            if cur < len(names):
                x, y, zz = spec[names[cur]]["xyz"]; p = (int(mM + x * mS), int(mM + y * mS))
                cv2.circle(m, p, 7, (0, 0, 255), 2, cv2.LINE_AA); cv2.circle(m, p, 2, (0, 0, 255), -1, cv2.LINE_AA)
        mh, mw = m.shape[:2]; canvas[WH - mh:WH, WW - mw:WW] = m
        # HUD
        cv2.rectangle(canvas, (0, 0), (WW, 46), (0, 0, 0), -1)
        if cur < len(names) and curve:
            l1 = f"{cam}   {cur + 1}/{len(names)}   >>  {spec[names[cur]]['label']}"
        elif cur < len(names):
            x, y, zz = spec[names[cur]]["xyz"]
            l1 = f"{cam}   {cur + 1}/{len(names)}   >>  {names[cur]}   (x={x:.2f}  y={y:.2f}  z={zz:.2f})" + ("   [goal-post TOP]" if zz > 0 else "")
        else: l1 = f"{cam}   all landmarks visited - ENTER to save,  b to go back"
        cv2.putText(canvas, l1, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"placed {len(pts)} | click=place  SPACE=skip  b=back  wheel=zoom  right-drag=pan  r=reset  ENTER=save+next  ESC=save+stop  | zoom x{z / z_fit:.1f}",
                    (8, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (190, 190, 190), 1, cv2.LINE_AA)
        return canvas

    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE); cv2.setMouseCallback(win, on_mouse); stop = False
    while True:
        cv2.imshow(win, render()); k = cv2.waitKey(15) & 0xFF
        if st["click"] is not None:
            if cur < len(names):
                pts[names[cur]] = [round(st["click"][0], 2), round(st["click"][1], 2)]; cur += 1
                while cur < len(names) and names[cur] in pts: cur += 1
            st["click"] = None
        if k in (13, 10): break
        elif k == 27: stop = True; break
        elif k == 32 and cur < len(names): cur += 1
        elif k in (ord("b"), 8) and cur > 0: cur -= 1; pts.pop(names[cur], None)
        elif k == ord("r"): st["z"] = z_fit; st["ox"] = st["oy"] = 0.0; clamp()
        elif k in (ord("+"), ord("=")): zoom_at(st["mx"], st["my"], 1.25)
        elif k == ord("-"): zoom_at(st["mx"], st["my"], 1 / 1.25)
    cv2.destroyWindow(win)
    for _ in range(4): cv2.waitKey(1)
    return pts, stop


def show_grid(ctx, cam, region=None, step=None, figsize=(16, 9)):
    # calibration image with a labelled pixel grid and the landmarks entered so far
    import matplotlib.pyplot as plt
    img = cv2.imread(str(ctx.FRAME_PATH[cam])); h, w = img.shape[:2]
    x0, y0, x1, y1 = region or (0, 0, w, h); step = step or (100 if region is None else max(5, int(round((x1 - x0) / 25 / 5) * 5)))
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(img[y0:y1, x0:x1, ::-1], extent=(x0, x1, y1, y0), interpolation="nearest")
    ax.set_xticks(np.arange((x0 // step) * step, x1 + 1, step)); ax.set_yticks(np.arange((y0 // step) * step, y1 + 1, step))
    ax.tick_params(labelsize=7); plt.setp(ax.get_xticklabels(), rotation=90); ax.grid(True, color="yellow", alpha=.35, lw=.5)
    for n, (u, v) in ctx.PIX.get(cam, {}).items():
        if x0 <= u <= x1 and y0 <= v <= y1:
            ax.plot([u], [v], "r+", ms=12); ax.annotate(n, (u, v), textcoords="offset points", xytext=(5, -6), fontsize=8, color="red")
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_title(f"{cam}  pixel grid (u right, v down) – step {step} px"); plt.tight_layout(); show()


# ───────────────────────────────── 03 cell 11 ─────────────────────────────────

def collect_landmarks(ctx):
    """03 cell 11, named landmarks: input mode, landmarks_pixels.json (+ MANUAL), click windows or grid view."""
    cfg, OUT, CAMS, LANDMARKS = ctx.cfg, ctx.OUT, ctx.CAMS, ctx.pitch.LANDMARKS
    MANUAL = cfg.MANUAL
    ctx.MODE = MODE = cfg.INPUT_MODE if cfg.INPUT_MODE != "auto" else ("cv2" if gui_available() else "json")
    print("input mode:", MODE)

    LM_JSON = OUT / "landmarks_pixels.json"
    PIX = json.load(open(LM_JSON)) if LM_JSON.exists() else {}
    PIX = {c: {n: [float(v[0]), float(v[1])] for n, v in d.items() if n in LANDMARKS} for c, d in PIX.items()}
    for c, d in MANUAL.items():
        bad = [n for n in d if n not in LANDMARKS]
        if bad: print(f"⚠️ {c}: unknown landmark names ignored: {bad}")
        PIX.setdefault(c, {}).update({n: [float(v[0]), float(v[1])] for n, v in d.items() if n in LANDMARKS})
    ctx.PIX = PIX
    def save_pix(): json.dump(PIX, open(LM_JSON, "w"), indent=1)

    stopped = False
    for c in CAMS:
        names = [n for n, d in LANDMARKS.items() if cfg.GROUPS_PER_CAM is None or c not in cfg.GROUPS_PER_CAM or d["group"] in cfg.GROUPS_PER_CAM[c]]
        have = len(PIX.get(c, {}))
        if MODE == "cv2":
            if have >= 4 and not cfg.RECLICK: print(f"[{c}] {have} landmarks already stored – skipping the click window (RECLICK=True to edit)"); continue
            img = cv2.imread(str(ctx.FRAME_PATH[c])); PIX[c], stop = click_landmarks(ctx, c, img, names, PIX.get(c, {})); save_pix()
            print(f"[{c}] {len(PIX[c])} landmarks saved")
            if stop: print("stopped (ESC)"); stopped = True; break
        else:
            if have >= 4: print(f"[{c}] {have} landmarks")
            else:
                print(f"[{c}] only {have} landmarks → read the pixels of the visible landmarks from the grid, put them in MANUAL above and re-run this cell"); show_grid(ctx, c)
    save_pix()
    ctx.stopped = stopped
    return PIX


def collect_circle_points(ctx):
    """03 cell 11, centre-circle outline points: circle_pixels.json (+ MANUAL_CIRCLE), click windows."""
    cfg, OUT, CAMS, MODE = ctx.cfg, ctx.OUT, ctx.CAMS, ctx.MODE
    CIRC_JSON = OUT / "circle_pixels.json"
    CIRC = json.load(open(CIRC_JSON)) if CIRC_JSON.exists() else {}
    CIRC = {c: [[float(p[0]), float(p[1])] for p in d] for c, d in CIRC.items()}
    for c, d in cfg.MANUAL_CIRCLE.items(): CIRC[c] = [[float(p[0]), float(p[1])] for p in d]
    ctx.CIRC = CIRC
    def save_circ(): json.dump(CIRC, open(CIRC_JSON, "w"), indent=1)

    if cfg.CIRCLE_PTS_N > 0 and not ctx.stopped:
        for c in CAMS:
            if MODE == "cv2":
                if c in CIRC and not cfg.RECLICK_CIRCLE: print(f"[{c}] {len(CIRC[c])} circle points already stored – skipping (RECLICK_CIRCLE=True to edit)"); continue
                cn = [f"circle_edge_{i + 1}" for i in range(cfg.CIRCLE_PTS_N)]
                csp = {n: dict(xyz=None, label=f"point {i + 1}/{cfg.CIRCLE_PTS_N} ON the white centre-circle outline (spread around the visible arc; ENTER if the circle is not visible)") for i, n in enumerate(cn)}
                ex = {cn[i]: p for i, p in enumerate(CIRC.get(c, [])[:len(cn)])}
                img = cv2.imread(str(ctx.FRAME_PATH[c])); cp, stop = click_landmarks(ctx, c, img, cn, ex, spec=csp, curve=True)
                CIRC[c] = [cp[n] for n in cn if n in cp]; save_circ(); print(f"[{c}] {len(CIRC[c])} circle points saved")
                if stop: print("stopped (ESC)"); break
            elif c not in CIRC:
                print(f"[{c}] no circle points → if the centre circle is visible, add {cfg.CIRCLE_MIN_USED}+ points on its outline to MANUAL_CIRCLE and re-run this cell")
    save_circ()
    print("circle points per camera:", {c: len(CIRC.get(c, [])) for c in CAMS})

    LANDMARKS = ctx.pitch.LANDMARKS
    print(pd.DataFrame({c: dict(landmarks=len(d), ground=sum(LANDMARKS[n]["xyz"][2] == 0 for n in d), elevated=sum(LANDMARKS[n]["xyz"][2] > 0 for n in d)) for c, d in ctx.PIX.items() if c in CAMS}).T.to_string())
    return CIRC


def collect_sideline_points(ctx):
    """03 cell 11, long touchline outline points: sideline_pixels.json, click windows."""
    cfg, OUT, CAMS, MODE = ctx.cfg, ctx.OUT, ctx.CAMS, ctx.MODE
    L, W = ctx.pitch.L, ctx.pitch.W
    SIDE_JSON = OUT / "sideline_pixels.json"
    SIDES = json.load(open(SIDE_JSON)) if SIDE_JSON.exists() else {}
    SIDES = {c: {s: [[float(p[0]), float(p[1])] for p in d.get(s, [])] for s in ("A", "B")} for c, d in SIDES.items()}
    ctx.SIDES = SIDES
    def save_sides(): json.dump(SIDES, open(SIDE_JSON, "w"), indent=1)

    stopped = ctx.stopped
    if cfg.SIDELINE_PTS_N > 0 and not stopped:
        for c in CAMS:
            SIDES.setdefault(c, {"A": [], "B": []})
            for side, yy in (("A", 0.0), ("B", W)):
                if MODE == "cv2":
                    if SIDES[c].get(side) and not cfg.RECLICK_SIDELINES:
                        print(f"[{c}] {len(SIDES[c][side])} side-{side} touchline points already stored – skipping")
                        continue
                    names = [f"touchline_{side}_{i + 1}" for i in range(cfg.SIDELINE_PTS_N)]
                    spec = {
                        n: dict(
                            xyz=(L / 2, yy, 0.0),  # dummy pitch point only for the click-window UI
                            label=f"point {i + 1}/{cfg.SIDELINE_PTS_N} ON touchline side {side} (pitch y={yy:g}); spread along the white line, ENTER if not visible"
                        )
                        for i, n in enumerate(names)
                    }
                    existing = {names[i]: p for i, p in enumerate(SIDES[c].get(side, [])[:len(names)])}
                    result = click_landmarks(ctx, f"{c} touchline {side}", cv2.imread(str(ctx.FRAME_PATH[c])), names, existing, spec=spec)
                    # A manually closed OpenCV window can return None in some GUI builds.
                    # Treat it as an interrupted click session, retaining any saved points.
                    if result is None:
                        print(f"⚠️ [{c}] touchline-{side} click window closed before saving; rerun this cell to try again")
                        stopped = True
                        break
                    got, stop = result
                    SIDES[c][side] = [got[n] for n in names if n in got]; save_sides()
                    print(f"[{c}] {len(SIDES[c][side])} side-{side} touchline points saved")
                    if stop: stopped = True; break
                elif len(SIDES[c].get(side, [])) < cfg.SIDELINE_MIN_USED:
                    print(f"[{c}] add {cfg.SIDELINE_MIN_USED}+ pixels on side-{side} touchline to sideline_pixels.json (or use cv2 mode)")
            if stopped: break
    save_sides()
    ctx.stopped = stopped
    print("touchline points per camera:", {c: {s: len(SIDES.get(c, {}).get(s, [])) for s in ("A", "B")} for c in CAMS})
    return SIDES


def collect_pixels(ctx):
    """03 cell 11 in the notebook's order."""
    collect_landmarks(ctx)
    collect_circle_points(ctx)
    collect_sideline_points(ctx)
