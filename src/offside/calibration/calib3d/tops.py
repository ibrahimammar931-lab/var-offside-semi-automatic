"""Goal-post tops: click window (cv2) or MANUAL_TOPS (json) -> goal_tops_pixels.json -> merged into PIX.
Source: 04 cell 8 (gui_available and make_minimap are the same code as in 03 and live in ..ui_common).
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd

from ...common.plotting import show
from ..ui_common import gui_available, make_minimap


def click_tops(ctx, cam, img, names, existing):
    # interactive; returns (dict name → [u, v], stop_flag)
    cfg, LANDMARKS = ctx.cfg, ctx.pitch.LANDMARKS
    WW, WH = cfg.WINDOW; ih, iw = img.shape[:2]
    pts = {k: list(v) for k, v in existing.items() if k in names}
    cur = next((i for i, n in enumerate(names) if n not in pts), len(names))
    z_fit = min(WW / iw, WH / ih)
    st = dict(z=z_fit, ox=0.0, oy=0.0, mx=WW // 2, my=WH // 2, pan=None, click=None)
    mini, mS, mM = make_minimap(ctx.pitch); win = f"{cam} - click goal-post tops"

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
        canvas = cv2.warpAffine(img, np.array([[z, 0, -ox * z], [0, z, -oy * z]], np.float32), (WW, WH), flags=cv2.INTER_NEAREST if z > 4 else cv2.INTER_LINEAR)
        for n, (u, v) in pts.items():
            p = (int(round((u - ox) * z)), int(round((v - oy) * z)))
            if 0 <= p[0] < WW and 0 <= p[1] < WH:
                cv2.drawMarker(canvas, p, (0, 255, 0), cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)
                cv2.putText(canvas, n.replace("post_", ""), (p[0] + 7, p[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.line(canvas, (st["mx"], 0), (st["mx"], WH), (0, 255, 255), 1); cv2.line(canvas, (0, st["my"]), (WW, st["my"]), (0, 255, 255), 1)
        m = mini.copy()                                                                       # mini-map (bottom right): which goal / which post
        for i, n in enumerate(names):
            x, y, zz = LANDMARKS[n]["xyz"]; p = (int(mM + x * mS), int(mM + y * mS))
            if n in pts: cv2.circle(m, p, 3, (0, 255, 0), -1, cv2.LINE_AA)
            elif i != cur: cv2.circle(m, p, 2, (170, 170, 170), -1, cv2.LINE_AA)
        if cur < len(names):
            x, y, zz = LANDMARKS[names[cur]]["xyz"]; p = (int(mM + x * mS), int(mM + y * mS))
            cv2.circle(m, p, 7, (0, 0, 255), 2, cv2.LINE_AA); cv2.circle(m, p, 2, (0, 0, 255), -1, cv2.LINE_AA)
        mh, mw = m.shape[:2]; canvas[WH - mh:WH, WW - mw:WW] = m
        cv2.rectangle(canvas, (0, 0), (WW, 46), (0, 0, 0), -1)
        if cur < len(names):
            x, y, zz = LANDMARKS[names[cur]]["xyz"]
            l1 = f"{cam}   {cur + 1}/{len(names)}   >>  {names[cur]}   (x={x:.2f}  y={y:.2f}  z={zz:.2f})   [TOP of the post, z = {zz:.2f} m]"
        else: l1 = f"{cam}   all tops visited - ENTER to save,  b to go back"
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
    # frame with a labelled pixel grid and the tops entered so far (json mode)
    import matplotlib.pyplot as plt
    img = cv2.imread(str(ctx.FRAME_PATH[cam])); h, w = img.shape[:2]
    x0, y0, x1, y1 = region or (0, 0, w, h); step = step or (100 if region is None else max(5, int(round((x1 - x0) / 25 / 5) * 5)))
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(img[y0:y1, x0:x1, ::-1], extent=(x0, x1, y1, y0), interpolation="nearest")
    ax.set_xticks(np.arange((x0 // step) * step, x1 + 1, step)); ax.set_yticks(np.arange((y0 // step) * step, y1 + 1, step))
    ax.tick_params(labelsize=7); plt.setp(ax.get_xticklabels(), rotation=90); ax.grid(True, color="yellow", alpha=.35, lw=.5)
    for n, (u, v) in {**ctx.PIX.get(cam, {}), **ctx.TOPS_PIX.get(cam, {})}.items():
        if x0 <= u <= x1 and y0 <= v <= y1:
            ax.plot([u], [v], "r+", ms=12); ax.annotate(n, (u, v), textcoords="offset points", xytext=(5, -6), fontsize=8, color="red")
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_title(f"{cam}  pixel grid (u right, v down) – step {step} px"); plt.tight_layout(); show()


def collect_tops(ctx):
    """04 cell 8 (the procedural part)."""
    cfg, IN, OUT, CAMS, LANDMARKS = ctx.cfg, ctx.IN, ctx.OUT, ctx.CAMS, ctx.pitch.LANDMARKS
    TOP_NAMES = [n for n, d in LANDMARKS.items() if d["xyz"][2] > 0]            # post_L_A_top, post_L_B_top, post_R_A_top, post_R_B_top
    FRAME_PATH = {c: IN / "frames" / f"{c}.jpg" for c in CAMS}
    for c in CAMS: assert FRAME_PATH[c].exists(), f"{FRAME_PATH[c]} not found: the tops must be clicked on the exact image the 2D notebook used"
    ctx.TOP_NAMES, ctx.FRAME_PATH = TOP_NAMES, FRAME_PATH
    MANUAL_TOPS = cfg.MANUAL_TOPS

    TOPS_JSON = OUT / "goal_tops_pixels.json"
    TOPS_PIX = json.load(open(TOPS_JSON)) if TOPS_JSON.exists() else {}
    TOPS_PIX = {c: {n: [float(v[0]), float(v[1])] for n, v in d.items() if n in TOP_NAMES} for c, d in TOPS_PIX.items() if c in CAMS}
    for c, d in MANUAL_TOPS.items():
        bad = [n for n in d if n not in TOP_NAMES]
        if bad: print(f"⚠️ {c}: not a goal-post top, ignored: {bad}")
        TOPS_PIX.setdefault(c, {}).update({n: [float(v[0]), float(v[1])] for n, v in d.items() if n in TOP_NAMES})
    ctx.TOPS_PIX = TOPS_PIX
    def save_tops(): json.dump(TOPS_PIX, open(TOPS_JSON, "w"), indent=1)

    ctx.MODE = MODE = cfg.INPUT_MODE if cfg.INPUT_MODE != "auto" else ("cv2" if gui_available() else "json")
    print("input mode:", MODE)
    if cfg.CLICK_TOPS:
        for c in CAMS:
            names = [n for n in TOP_NAMES if cfg.TOPS_PER_CAM is None or c not in cfg.TOPS_PER_CAM or LANDMARKS[n]["group"] in cfg.TOPS_PER_CAM[c]]
            have = len(TOPS_PIX.get(c, {}))
            if MODE == "cv2":
                if have and not cfg.RECLICK_TOPS: print(f"[{c}] {have} goal top(s) already stored – skipping (RECLICK_TOPS=True to edit)"); continue
                res = click_tops(ctx, c, cv2.imread(str(FRAME_PATH[c])), names, TOPS_PIX.get(c, {}))
                if res is None: print(f"⚠️ [{c}] window closed before saving; re-run this cell"); break
                TOPS_PIX[c], stop = res; save_tops(); print(f"[{c}] {len(TOPS_PIX[c])} goal top(s) saved")
                if stop: print("stopped (ESC)"); break
            elif not have:
                print(f"[{c}] no goal tops → read the pixels of the visible tops from the grid, put them in MANUAL_TOPS and re-run this cell"); show_grid(ctx, c)
    save_tops()

    # merge into the landmark pixels used by the fit (the 2D file is NOT modified); a top clicked here replaces one of the same name from the 2D file
    PIX = ctx.PIX
    for c, d in TOPS_PIX.items():
        if d: PIX.setdefault(c, {}).update(d)

    per_top = {n: [c for c in CAMS if n in PIX.get(c, {})] for n in TOP_NAMES}
    print(pd.DataFrame({c: dict(ground=sum(LANDMARKS[n]["xyz"][2] == 0 for n in PIX.get(c, {})), elevated=sum(LANDMARKS[n]["xyz"][2] > 0 for n in PIX.get(c, {}))) for c in CAMS}).T.to_string())
    print("\ncameras that clicked each top:", {n: v for n, v in per_top.items()})
    print("testable tops (≥ 2 cameras):", [n for n, v in per_top.items() if len(v) >= 2] or "none yet")
    return TOPS_PIX
