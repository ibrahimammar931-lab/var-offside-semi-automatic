"""Load the 2D calibration (03's output folder).
Source: 04 cell 6.
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd


def load_2d(ctx):
    cfg, IN, LANDMARKS = ctx.cfg, ctx.IN, ctx.pitch.LANDMARKS

    def _load(name, default):
        p = IN / name
        return json.load(open(p)) if p.exists() else default

    PIX = {c: {n: [float(v[0]), float(v[1])] for n, v in d.items() if n in LANDMARKS} for c, d in _load("landmarks_pixels.json", {}).items()}
    CIRC = {c: [[float(p[0]), float(p[1])] for p in d] for c, d in _load("circle_pixels.json", {}).items()}
    SIDES = {c: {s: [[float(p[0]), float(p[1])] for p in d.get(s, [])] for s in ("A", "B")} for c, d in _load("sideline_pixels.json", {}).items()}
    HOMO = {}                                                   # pixel → pitch (raw video pixels), from the 2D notebook
    for p in sorted(IN.glob("H_cam*.npy")):
        H = np.load(p).astype(float); HOMO[p.stem[2:]] = H / H[2, 2]
    OLD = {p.stem[len("calib_"):]: json.load(open(p)) for p in sorted(IN.glob("calib_cam*.json"))}          # old per-camera PnP result (comparison only)

    CAMS = [c for c in (cfg.CAMS_TO_RUN or sorted(HOMO)) if c in HOMO or len(PIX.get(c, {})) >= 6]
    SIZE = {}
    for c in CAMS:
        f = IN / "frames" / f"{c}.jpg"
        if f.exists(): im = cv2.imread(str(f)); SIZE[c] = (im.shape[1], im.shape[0])
        elif c in OLD: SIZE[c] = tuple(OLD[c]["image_size"])
        else: raise SystemExit(f"{c}: no frames/{c}.jpg and no calib_{c}.json to read the image size from")
    if len({s for s in SIZE.values()}) > 1: print("⚠️ the cameras do not all have the same resolution:", SIZE, "→ the focal length is shared as a fraction of the image width")

    ctx.PIX, ctx.CIRC, ctx.SIDES, ctx.HOMO, ctx.OLD, ctx.CAMS, ctx.SIZE = PIX, CIRC, SIDES, HOMO, OLD, CAMS, SIZE

    rows = {}
    for c in CAMS:
        names = list(PIX.get(c, {}))
        rows[c] = dict(size=f"{SIZE[c][0]}×{SIZE[c][1]}", landmarks=len(names), ground=sum(LANDMARKS[n]["xyz"][2] == 0 for n in names), elevated=sum(LANDMARKS[n]["xyz"][2] > 0 for n in names),
                       circle=len(CIRC.get(c, [])), sideA=n_side(ctx, c, "A"), sideB=n_side(ctx, c, "B"), H="yes" if c in HOMO else "NO",
                       old_f_px=round(OLD[c]["K"][0][0]) if c in OLD else None, old_height_m=round(OLD[c]["camera_center_m"][2], 1) if c in OLD else None)
    print(pd.DataFrame(rows).T.to_string())
    no_elev = [c for c in CAMS if rows[c]["elevated"] == 0]
    print("cameras without any elevated landmark (their height/focal length come only from the shared lens and the other cameras):", no_elev or "none")
    ctx.ROWS_2D = rows
    return ctx


def n_side(ctx, c, s): return len(ctx.SIDES.get(c, {}).get(s, []))
