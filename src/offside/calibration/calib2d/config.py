"""Settings and run state of the 2D calibration.
Source: 03 cell 4 (CFG dataclass, project config / offsets, output folders, camera list) and cell 11 (MANUAL, MANUAL_CIRCLE).

Every field keeps the notebook's name and default, except the two machine-specific paths (CAMERAS, OUT_DIR), which pointed
at the author's PC (C:\\Users\\...\\Downloads\\videos\\camX.mp4 and C:\\Users\\...\\data\\calibration_with_sidelines) and are now
relative paths; set them in configs/calibration.yaml or with --set.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from ..pitch import PitchModel


@dataclass
class CFG:
    # ── project files (same conventions as notebooks 00–02) ─────────────────
    PROJECT_CONFIG: str = "config.json"
    OFFSETS_JSON: str = "offsets.json"
    CAMERAS: Dict[str, str] = field(default_factory=lambda: {f"cam{i}": f"videos/cam{i}.mp4" for i in range(1, 7)})
    OUT_DIR: str = "data/calibration_with_sidelines"
    CAMS_TO_RUN: Optional[List[str]] = None                 # None = all

    # ── pitch in meters (origin = corner (0,0), x along the length, y along the width, z up) ──
    PITCH_L: float = 105.0
    PITCH_W: float = 68.0

    # ── calibration image = median of a few frames (removes moving players) ──
    REF_FRAME: int = 0                                      # first reference frame on the common timeline (offsets.json applied per camera)
    MEDIAN_N: int = 9                                       # 1 = a single frame
    MEDIAN_SPAN_SEC: float = 120.0                          # the N frames are spread over this many seconds
    REBUILD_FRAMES: bool = False                            # True = rebuild frames/camX.jpg (the clicked pixels refer to the saved image!)
    CALIB_IMAGES: Optional[Dict[str, str]] = None           # optional own image per camera, e.g. {"cam1": "my_cam1_empty_pitch.jpg"} (same resolution as the video)

    # ── landmark input ──────────────────────────────────
    INPUT_MODE: str = "auto"                                # "auto" | "cv2" (click window) | "json" (MANUAL dict + pixel grid view)
    RECLICK: bool = True                                   # True = open the click window again even if the camera already has landmarks
    GROUPS_PER_CAM: Optional[Dict[str, List[str]]] = None   # restrict the landmarks offered per camera, e.g. {"cam1": ["L", "center"], "cam4": ["R"]}; None = all
    WINDOW: tuple = (1280, 720)                             # click window size (shrink it on a small screen)

    # ── centre-circle outline points (extra constraint for the homography) ──
    CIRCLE_PTS_N: int = 12                                  # how many points per camera you are asked to click ON the white centre-circle outline (0 = off)
    RECLICK_CIRCLE: bool = False                            # True = open the circle click window again even if the camera already has circle points
    CIRCLE_MIN_USED: int = 6                                # a camera uses the circle only if it has at least this many circle points
    CIRCLE_WEIGHT: float = 1.0                              # weight of one circle point relative to one named landmark

    # ── touchline outline points: arbitrary pixels on the long pitch sidelines ──
    SIDELINE_PTS_N: int = 10                                # requested clicks per visible side A/B touchline (0 = off)
    RECLICK_SIDELINES: bool = False                          # True = click them again
    SIDELINE_MIN_USED: int = 4                              # fewer points on a side are ignored
    SIDELINE_WEIGHT: float = 0.8                             # one sideline click relative to one named landmark

    # ── solver ──────────────────────────────────────────
    H_THR_PX: float = 6.0                                   # drop the worst landmark while its homography error is above this (pixels)
    CAL_THR_PX: float = 6.0                                 # same for the camera model
    INTRINSICS: Optional[Dict[str, dict]] = None            # known intrinsics, e.g. {"cam1": dict(fx=1650, fy=1650, cx=960, cy=540, dist=[0, 0, 0, 0, 0])}; None = estimate
    ESTIMATE_DISTORTION: bool = False                       # estimate radial k1 (needs many well-spread landmarks; the homography does not depend on it)

    # ── validation ──────────────────────────────────────
    TOPDOWN_PX_PER_M: float = 8.0
    TOPDOWN_MARGIN_M: float = 5.0

    # ── cell 11: json-mode pixel input (were the MANUAL / MANUAL_CIRCLE dicts of the notebook cell) ──
    MANUAL: Dict[str, Dict[str, List[float]]] = field(default_factory=dict)        # pixel (u, v) in frames/<cam>.jpg, e.g. {"cam1": {"corner_LA": [312.5, 410.0]}}
    MANUAL_CIRCLE: Dict[str, List[List[float]]] = field(default_factory=dict)      # json mode: pixels (u, v) of points ON the white centre-circle outline


@dataclass
class Calib2DContext:
    """What the notebook kept as globals between cells."""
    cfg: CFG
    pitch: PitchModel = None
    OUT: Path = None
    FRAMES: Path = None
    VAL: Path = None
    OFFSETS: dict = None
    CAMS: list = None
    INFO: dict = None                 # cell 8
    FRAME_PATH: dict = None           # cell 8
    MODE: str = None                  # cell 11
    PIX: dict = None                  # cell 11
    CIRC: dict = None                 # cell 11
    SIDES: dict = None                # cell 11
    stopped: bool = False             # cell 11
    RES: dict = None                  # cell 13
    REPORT: object = None             # cell 15
    OVER: dict = None                 # cell 15
    TOP: dict = None                  # cell 16


def setup(cfg: CFG) -> Calib2DContext:
    """03 cell 4 (after the CFG definition). cfg is changed in place (cameras / pitch size from config.json), as in the notebook."""
    if Path(cfg.PROJECT_CONFIG).exists():
        pc = json.load(open(cfg.PROJECT_CONFIG))
        if "cameras" in pc: cfg.CAMERAS = pc["cameras"]
        for k in ("pitch", "pitch_size", "pitch_m"):
            if isinstance(pc.get(k), (list, tuple)) and len(pc[k]) == 2: cfg.PITCH_L, cfg.PITCH_W = map(float, pc[k])
        print("read", cfg.PROJECT_CONFIG, "→", len(cfg.CAMERAS), "cameras")
    OUT = Path(cfg.OUT_DIR); FRAMES = OUT / "frames"; VAL = OUT / "validation"
    for d in (OUT, FRAMES, VAL): d.mkdir(parents=True, exist_ok=True)

    OFFSETS = {c: 0 for c in cfg.CAMERAS}
    if Path(cfg.OFFSETS_JSON).exists():
        o = json.load(open(cfg.OFFSETS_JSON)); o = o.get("offsets", o)
        OFFSETS.update({c: int(v) for c, v in o.items() if c in cfg.CAMERAS})
        print("offsets:", OFFSETS)
    else:
        print(f"⚠️ {cfg.OFFSETS_JSON} not found → all offsets = 0")
    CAMS = cfg.CAMS_TO_RUN or list(cfg.CAMERAS)
    print("cameras:", CAMS, "| pitch:", cfg.PITCH_L, "×", cfg.PITCH_W, "m")
    return Calib2DContext(cfg=cfg, OUT=OUT, FRAMES=FRAMES, VAL=VAL, OFFSETS=OFFSETS, CAMS=CAMS)


def build_pitch(ctx: Calib2DContext) -> PitchModel:
    """03 cell 6: pitch model from the (possibly config.json-updated) pitch size, the summary print and the template figure."""
    ctx.pitch = PitchModel(ctx.cfg.PITCH_L, ctx.cfg.PITCH_W)
    ctx.pitch.print_summary_03()
    ctx.pitch.show_template()
    return ctx.pitch
