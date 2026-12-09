"""Calibration images: median of MEDIAN_N frames per camera, saved to frames/camX.jpg and reused on later runs.
Source: 03 cell 8.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from ...common.plotting import show


def read_video_info(ctx):
    """03 cell 8, first part: INFO (frame count, fps, size) per camera."""
    cfg, CAMS = ctx.cfg, ctx.CAMS
    INFO = {}
    for c in CAMS:
        cap = cv2.VideoCapture(cfg.CAMERAS[c]); assert cap.isOpened(), f"cannot open {c}: {cfg.CAMERAS[c]}"
        INFO[c] = dict(n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), fps=cap.get(cv2.CAP_PROP_FPS) or 25.0,
                       w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))); cap.release()
    print(pd.DataFrame(INFO).T.assign(offset=pd.Series(ctx.OFFSETS)).to_string())
    ctx.INFO = INFO
    ctx.FRAME_PATH = {c: ctx.FRAMES / f"{c}.jpg" for c in CAMS}
    return INFO


def build_calib_image(ctx, c):
    cfg, INFO, OFFSETS, FRAME_PATH = ctx.cfg, ctx.INFO, ctx.OFFSETS, ctx.FRAME_PATH
    i = INFO[c]
    if cfg.CALIB_IMAGES and c in cfg.CALIB_IMAGES:
        img = cv2.imread(cfg.CALIB_IMAGES[c]); assert img is not None, f"cannot read {cfg.CALIB_IMAGES[c]}"
    else:
        step = max(1, int(round(cfg.MEDIAN_SPAN_SEC * i["fps"] / max(cfg.MEDIAN_N, 1))))
        raw = np.clip(cfg.REF_FRAME + step * np.arange(max(cfg.MEDIAN_N, 1)) + OFFSETS[c], 0, i["n"] - 1)
        cap = cv2.VideoCapture(cfg.CAMERAS[c]); fr = []
        for r in raw:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(r)); ok, f = cap.read()
            if ok: fr.append(f)
        cap.release(); assert fr, f"{c}: could not read any frame"
        img = fr[0] if len(fr) == 1 else np.median(np.stack(fr), axis=0).astype(np.uint8)
    assert img.shape[1] == i["w"] and img.shape[0] == i["h"], f"{c}: image is {img.shape[1]}×{img.shape[0]} but the video is {i['w']}×{i['h']}"
    cv2.imwrite(str(FRAME_PATH[c]), img, [cv2.IMWRITE_JPEG_QUALITY, 98])


def prepare_frames(ctx):
    """03 cell 8: build or reuse the calibration image of every camera, then show them."""
    import matplotlib.pyplot as plt
    cfg, CAMS, FRAME_PATH = ctx.cfg, ctx.CAMS, ctx.FRAME_PATH
    for c in CAMS:
        if cfg.REBUILD_FRAMES or not FRAME_PATH[c].exists() or (cfg.CALIB_IMAGES and c in cfg.CALIB_IMAGES):
            build_calib_image(ctx, c); print(f"[{c}] saved {FRAME_PATH[c]}")
        else:
            print(f"[{c}] reusing {FRAME_PATH[c]}")

    cols = 3; rows = int(np.ceil(len(CAMS) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(6.5 * cols, 3.8 * rows)); axs = np.atleast_1d(axs).ravel()
    for a in axs: a.axis("off")
    for a, c in zip(axs, CAMS):
        im = cv2.imread(str(FRAME_PATH[c])); a.imshow(im[..., ::-1]); a.set_title(f"{c}  {im.shape[1]}×{im.shape[0]}")
    plt.tight_layout(); show()
