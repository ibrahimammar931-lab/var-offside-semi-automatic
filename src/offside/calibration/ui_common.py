"""Click-window helpers that are byte-for-byte the same in both calibration notebooks.
Source: gui_available  = 03 cell 11 == 04 cell 8
        make_minimap   = 03 cell 10 == 04 cell 8   (L, W and pitch_polylines come from the PitchModel argument)
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np


def gui_available():
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ: return False
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")): return False
    try:
        cv2.namedWindow("_t"); cv2.destroyWindow("_t"); cv2.waitKey(1); return True
    except cv2.error:
        return False


def make_minimap(pitch, S=3.0, M=10):
    L, W = pitch.L, pitch.W
    h, w = int(W * S + 2 * M), int(L * S + 2 * M)
    img = np.full((h, w, 3), (45, 105, 45), np.uint8)
    for pl in pitch.pitch_polylines():
        cv2.polylines(img, [np.round(np.c_[M + pl[:, 0] * S, M + pl[:, 1] * S]).astype(np.int32).reshape(-1, 1, 2)], False, (235, 235, 235), 1, cv2.LINE_AA)
    for txt, (x, y) in (("A", (w // 2 - 4, 9)), ("B", (w // 2 - 4, h - 1)), ("L", (1, h // 2 + 4)), ("R", (w - 10, h // 2 + 4))):
        cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return img, S, M
