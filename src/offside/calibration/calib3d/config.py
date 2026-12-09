"""Settings and run state of the 3D calibration.
Source: 04 cell 2 (CFG dataclass, project config, folders) and cell 8 (MANUAL_TOPS).

IN_DIR / OUT_DIR pointed at the author's PC (C:\\Users\\...\\data\\calibration_with_sidelines and ...\\calibration_3d_v3); they are now
relative paths with the same folder names. IN_DIR is the 2D calibration's OUT_DIR.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from ..pitch import PitchModel


@dataclass
class CFG:
    # ── folders ─────────────────────────────────────────
    IN_DIR: str = "data/calibration_with_sidelines"         # output folder of the 2D notebook
    OUT_DIR: str = "data/calibration_3d_v3"
    PROJECT_CONFIG: str = "config.json"                     # only read for the pitch size
    CAMS_TO_RUN: Optional[List[str]] = None                 # None = every camera that has an H_camX.npy

    PITCH_L: float = 105.0
    PITCH_W: float = 68.0

    # ── goal-post tops (clicked here, saved in OUT_DIR/goal_tops_pixels.json; the 2D files are never modified) ──
    CLICK_TOPS: bool = True                                 # True = offer the goal-post tops in a click window (cv2 mode) for the cameras listed below
    RECLICK_TOPS: bool = False                              # True = open the click window again even if the camera already has tops stored
    TOPS_PER_CAM: Optional[Dict[str, List[str]]] = None     # restrict the tops offered per camera, e.g. {"cam1": ["R"], "cam5": ["L"]}; None = all four tops in every camera (SPACE skips the ones you cannot see)
    INPUT_MODE: str = "auto"                                # "auto" | "cv2" (click window) | "json" (MANUAL_TOPS dict + pixel grid view)
    WINDOW: tuple = (1280, 720)                             # click window size (shrink it on a small screen)

    # ── intrinsics ──────────────────────────────────────
    INTRINSIC_GROUPS: Optional[List[List[str]]] = None      # None = ONE lens model shared by all cameras (same camera model). Or e.g. [["cam1", "cam2", "cam3"], ["cam4", "cam5", "cam6"]] = one lens per group
    KNOWN_INTRINSICS: Optional[Dict[str, dict]] = None      # fixed intrinsics for some cameras (checkerboard), e.g. {"cam1": dict(fx=1650, fy=1650, cx=960, cy=540, dist=[k1, k2, 0, 0, 0])}
    ESTIMATE_K1: bool = True                                # radial distortion k1 (shared inside a group)
    ESTIMATE_K2: bool = False                               # k2 as well (only with many well spread points)
    ESTIMATE_PRINCIPAL_POINT: bool = False                  # False = principal point at the image centre (safe default)

    # ── what constrains the solve ───────────────────────
    LANDMARK_WEIGHT: float = 1.0
    CIRCLE_MIN_USED: int = 6                                # a camera uses its circle points only if it has at least this many
    CIRCLE_WEIGHT: float = 1.0
    SIDELINE_MIN_USED: int = 4                              # fewer touchline points on a side are ignored
    SIDELINE_WEIGHT: float = 0.8
    USE_H_GRID: bool = True                                 # add a grid of ground points taken from H_camX.npy (inside the area the 2D clicks cover) so the 3D model stays faithful to the 2D calibration
    H_GRID_N: int = 40                                      # points per camera
    H_GRID_WEIGHT: float = 0.3                              # weight of one grid point relative to one landmark (the grid repeats information that is already in the clicks)

    # ── solver ──────────────────────────────────────────
    THR_PX: float = 8.0                                     # drop the worst observation while its error is above this (pixels)
    KEEP_TOPS: bool = True                                  # goal-post tops are never dropped by the outlier loop: they are the only height information, so their error is reported instead
    MIN_LANDMARKS_PER_CAM: int = 6                          # never drop a camera below this many landmarks
    ROBUST_SCALE_PX: float = 3.0                            # soft-L1 loss scale: errors above this count less
    F_START_FACTORS: tuple = (0.75, 0.9, 1.0, 1.12, 1.3)    # the solve is started from the planar focal estimate times each factor; the best result wins
    UNCERTAINTY_SAMPLES: int = 300

    # ── cell 8: json-mode pixel input (was the MANUAL_TOPS dict of the notebook cell) ──
    MANUAL_TOPS: Dict[str, Dict[str, List[float]]] = field(default_factory=dict)   # pixel (u, v) in frames/<cam>.jpg, e.g. {"cam1": {"post_R_A_top": [812.5, 301.0]}}


@dataclass
class Calib3DContext:
    """What the notebook kept as globals between cells."""
    cfg: CFG
    pitch: PitchModel = None
    IN: Path = None
    OUT: Path = None
    OVL: Path = None
    # cell 6
    PIX: dict = None
    CIRC: dict = None
    SIDES: dict = None
    HOMO: dict = None
    OLD: dict = None
    CAMS: list = None
    SIZE: dict = None
    ROWS_2D: dict = None              # the dict `rows` of cell 6 (cell 12 reads its old_height_m / old_f_px)
    # cell 8
    TOP_NAMES: list = None
    FRAME_PATH: dict = None
    TOPS_PIX: dict = None
    MODE: str = None
    # cell 10
    ZS: float = -1.0
    HC: list = None
    FS: object = None
    COST: dict = None
    JOINT: object = None
    F_PLANAR: float = None
    # cell 12
    KNOWN: dict = None
    GROUPS: list = None
    G_OF: dict = None
    NB: int = None                    # parameters per lens
    NI: int = None
    POSE0: dict = None
    NPAR: int = None
    DROP: set = None
    data: dict = None
    P_BEST: object = None
    SOL: object = None
    COV: object = None
    SAMP: object = None
    STD: object = None
    INTR_TXT: list = None
    CAL3D: dict = None
    # cells 14-17
    CHK: object = None
    PARTS: dict = None
    IN_S: object = None
    HO_TOP: object = None
    HO_GND: object = None
    OVERLAY: dict = None


def setup(cfg: CFG) -> Calib3DContext:
    """04 cell 2 (after the CFG definition)."""
    if Path(cfg.PROJECT_CONFIG).exists():
        pc = json.load(open(cfg.PROJECT_CONFIG))
        for k in ("pitch", "pitch_size", "pitch_m"):
            if isinstance(pc.get(k), (list, tuple)) and len(pc[k]) == 2: cfg.PITCH_L, cfg.PITCH_W = map(float, pc[k])
    IN, OUT = Path(cfg.IN_DIR), Path(cfg.OUT_DIR); OVL = OUT / "overlays"
    for d in (OUT, OVL): d.mkdir(parents=True, exist_ok=True)
    assert IN.exists(), f"2D calibration folder not found: {IN} (set cfg.IN_DIR)"
    print("2D input :", IN); print("3D output:", OUT, "| pitch:", cfg.PITCH_L, "×", cfg.PITCH_W, "m")
    return Calib3DContext(cfg=cfg, IN=IN, OUT=OUT, OVL=OVL)


def build_pitch(ctx: Calib3DContext) -> PitchModel:
    """04 cell 4 (the notebook defines show_template here but does not call it)."""
    ctx.pitch = PitchModel(ctx.cfg.PITCH_L, ctx.cfg.PITCH_W)
    ctx.pitch.print_summary_04()
    return ctx.pitch
