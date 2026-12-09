"""Settings of Step 1 (detect, track, classify).
Source: detection-tracking-fusion2d.ipynb cell 4 (RUN SETTINGS) and cell 5 (STEP 03 CONFIGURATION).

Same names and defaults as the notebook, except:
  * DATASET_DIR / OUTPUT_DIR were Kaggle paths (/kaggle/input/your-dataset-name, /kaggle/working/output): now "dataset" / "output".
  * BALL_MODEL_PATH / REID_WEIGHTS_PATH were DATASET_DIR / "best.pt" and DATASET_DIR / "osnet_x1_0_msmt17.pt": None now means
    exactly that (resolved by finalize()); set a path to keep the weights elsewhere.
  * USE_HALF was torch.cuda.is_available(): None now means exactly that (resolved by finalize()).
VIDEO_NAMES / CALIB_NAMES are file names inside DATASET_DIR; they may contain sub-folders (e.g. "videos/cam1.mp4").
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..common.context import StageContext


@dataclass
class TrackingConfig:
    # ╔══ RUN SETTINGS (cell 4) ══╗
    DATASET_DIR: Any = "dataset"         # ← videos + calib3d_cam*.json + best.pt + ReID checkpoint   (notebook: /kaggle/input/your-dataset-name)
    BEGIN_FRAME: int = 0                 # first frame processed (absolute video frame number, included)
    END_FRAME: Optional[int] = None      # last frame processed (included); None = until the end of the video.  e.g. 0 / 599 = the first 600 frames
    PARALLEL_CAMERAS: bool = True        # True: one camera per GPU at the same time (2 × T4 -> 2 cameras at once). False: one camera at a time
    STEP1_VIDEOS: bool = True            # Step 1 annotated per-camera videos + 6-camera grid (slow). Step 2's pitch animation is separate

    # ╔══ STEP 03 CONFIGURATION (cell 5) ══╗
    # ┌───────┐
    # │ Paths │
    # └───────┘
    OUTPUT_DIR: Any = "output"           # notebook: /kaggle/working/output
    # Video files — map camera id → filename
    VIDEO_NAMES: Dict[int, str] = field(default_factory=lambda: {1: "cam1.mp4", 2: "cam2.mp4", 3: "cam3.mp4", 4: "cam4.mp4", 5: "cam5.mp4", 6: "cam6.mp4"})
    # 3D calibration files — map camera id → filename  (intrinsics K, rotation R, translation t, distortion)
    CALIB_NAMES: Dict[int, str] = field(default_factory=lambda: {1: "calib3d_cam1.json", 2: "calib3d_cam2.json", 3: "calib3d_cam3.json",
                                                                 4: "calib3d_cam4.json", 5: "calib3d_cam5.json", 6: "calib3d_cam6.json"})

    # ┌─────────────────────────┐
    # │ 3D calibration settings │
    # └─────────────────────────┘
    # "world_to_cam": x_cam = R @ X_world + t   (OpenCV solvePnP / calibrateCamera convention)
    # "cam_to_world": R rotates camera→world and t is the camera centre in world coords
    CALIB_CONVENTION: str = "world_to_cam"
    WORLD_UP_AXIS: int = 2               # 0/1/2 → which world axis is "up" (2 = Z-up, 1 = Y-up). Ground plane = that axis == 0
    WORLD_TO_METERS: float = 1.0         # 1.0 if calibration is in metres, 0.01 if in cm, 0.001 if in mm
    BALL_RADIUS_M: float = 0.11
    # Pitch limits on the two ground axes (in WORLD units, as (min,max)); None → no filtering.
    PITCH_BOUNDS: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = ((0.0, 105.0), (0.0, 68.0))   # (x: goal line→goal line, y: touchline→touchline); origin = pitch corner, derived from goal-post triangulation
    PITCH_MARGIN_M: float = 2.0          # tolerance outside the touchlines (m)
    MIN_ON_PITCH_FRAC: float = 0.5       # a track must be on the pitch for ≥ this fraction of its frames
    # Per-camera frame offset for sync (frames to ADD to that camera's frame_idx to align with cam 1)
    FRAME_OFFSETS: Dict[int, int] = field(default_factory=lambda: {cid: 0 for cid in range(1, 7)})
    # Ball triangulation
    TRI_MIN_CONF: float = 0.25
    TRI_MAX_RESID_M: float = 1.0         # max mean ray-to-point distance (m) to accept a 3D ball point
    TRI_Z_RANGE_M: Tuple[float, float] = (-0.5, 45.0)

    # Ball false-positive filter (from ball_position_two_cameras_v2_3dcalib): a ball box must have a plausible size and shape,
    # otherwise the detector is locking onto a player / referee / boot / line marking.  Sizes are in pixels of the INFERENCE frame.
    BALL_MIN_PX: float = 2               # px  smallest ball box side
    BALL_MAX_PX: float = 85              # px  largest ball box side - rejects player / referee bodies
    BALL_MIN_AR: float = 0.35            #     width / height limits (a ball box is roughly square; a standing person is ~0.3-0.5)
    BALL_MAX_AR: float = 2.8
    BALL_RELAX: float = 1.5              # a box up to BALL_RELAX × BALL_MAX_PX is still accepted if its shape is ball-like and nothing better exists
    BALL_COV_PIX_SIGMA: float = 1.5      # px  pixel noise of the ball centre (floor)  -> ball ground-position covariance (cov_xx / cov_xy / cov_yy)
    BALL_COV_BOX_FRAC: float = 0.10      #     plus this fraction of the ball box size

    # ┌────────┐
    # │ Models │
    # └────────┘
    PLAYER_MODEL_NAME: str = "yolo11x.pt"            # auto-downloads from Ultralytics hub (or a path to the .pt file)
    BALL_MODEL_PATH: Any = None                      # ← your fine-tuned YOLOv11m; None = DATASET_DIR / "best.pt" (notebook default)
    BALL_CLASS_ID: Optional[int] = 0                 # class index for "ball" in your model (0 if single-class)

    # ┌──────────────────────┐
    # │ Detection thresholds │
    # └──────────────────────┘
    PLAYER_CONF: float = 0.25
    PLAYER_IOU: float = 0.5
    BALL_CONF: float = 0.05              # v3: low on purpose — these are CANDIDATES; Step 2 keeps only those the other cameras / the trajectory confirm
    BALL_IOU: float = 0.3
    INFER_IMGSZ: int = 1920              # process at full resolution (best accuracy)

    # ┌────────────────────────────────────────────────────────────┐
    # │ Ball detection v3  (no tracker · tiled pass · top-K boxes) │
    # └────────────────────────────────────────────────────────────┘
    BALL_TOPK: int = 4                   # ball-like candidates kept per camera and frame (column ball_rank, 0 = best)
    BALL_MAX_DET: int = 30               # raw detector boxes per pass before filtering
    BALL_TILES: bool = True              # extra pass on overlapping tiles, each upscaled to BALL_TILE_IMGSZ (tiny far-side balls)
    BALL_TILE_GRID: Tuple[int, int] = (3, 2)     # (columns, rows): 1920x1080 -> six ~711x635 tiles, upscaled ~1.8x at 1280
    BALL_TILE_OVERLAP: float = 0.15      # fraction of a tile shared with its neighbour (≈100 px, larger than any ball)
    BALL_TILE_IMGSZ: int = 1280
    BALL_TILE_ROWS: Optional[List[int]] = None   # None = all tile rows; [0] = top row only (far side, where the ball is smallest) -> half the cost
    BALL_DRAW_MAX_RANK: int = 0          # annotated videos: draw only ball candidates with ball_rank <= this
    BALL_DIAG_FRAMES: int = 300          # STEP 10b recall check on this many frames before the full run (0 = skip)
    BALL_DIAG_CAM: int = 3

    # ┌──────────┐
    # │ Tracking │
    # └──────────┘
    PLAYER_TRACK_BUFFER: int = 60        # frames to keep a lost player track (~2 s @30 fps)
    BALL_TRACK_BUFFER: int = 90          # ball can disappear longer behind players

    # ┌──────────────────────────────┐
    # │ Jersey colour classification │
    # └──────────────────────────────┘
    COLOR_SAMPLE_EVERY: int = 3          # sample a jersey crop every N frames
    MIN_BBOX_AREA: float = 400           # px² — lowered to catch far-away broadcast players (e.g. 20x20)
    TORSO_Y_TOP: float = 0.12            # skip head/neck
    TORSO_Y_BOT: float = 0.60            # cover full shirt
    TORSO_X_PAD: float = 0.05            # keep more of jersey
    MIN_TRACK_FRAMES: int = 5            # lowered so even briefly tracked players get sampled
    RED_HUE_RANGES: List[Tuple[int, int]] = field(default_factory=lambda: [(0, 15), (165, 180)])  # OpenCV HSV hue for red
    RED_SAT_MIN: float = 60
    RED_VAL_MIN: float = 40
    RED_RATIO_THRESH: float = 0.20       # fraction of red pixels → referee
    GK_OUTLIER_SIGMA: float = 2.5        # std-devs from cluster centre → goalkeeper (was 1.8: cam6 saw ~2.6 goalkeepers per frame)

    # v2 colour classifier
    #  (1) clean-crop gate: a colour sample is marked "clean" only if the box is not truncated, confident enough and not
    #      covered by another player's box. A track's colour comes from its clean samples; tracks with fewer than
    #      COLOR_MIN_CLEAN clean samples fall back to all their samples (far / always-occluded players are not lost).
    COLOR_CLEAN_GATE: bool = True
    COLOR_MIN_CONF: float = 0.30
    COLOR_MAX_OVERLAP: float = 0.20      # max fraction of MY box covered by any other player box
    COLOR_MIN_CLEAN: int = 2
    #  (2) feature space + per-camera normalisation
    COLOR_FEATURE: str = "lab"           # "lab" (new) or "hsv" (old 4-D HSV-cartesian feature)
    COLOR_L_WEIGHT: float = 0.5          # lightness counts less than chroma (a*, b*) — lightness is what exposure changes most
    COLOR_CAM_NORM: bool = True          # re-centre each camera on the global median before the global K-means (removes exposure / white-balance offsets)
    COLOR_CAM_NORM_MIN: int = 8          # a camera with fewer colour tracks than this uses the global statistics instead

    # ┌─────────────────────────┐
    # │ Appearance ReID (OSNet) │
    # └─────────────────────────┘
    USE_REID: bool = True
    REID_MODEL_NAME: str = "osnet_x1_0"
    REID_WEIGHTS_PATH: Any = None        # ← person-ReID checkpoint; None = DATASET_DIR / "osnet_x1_0_msmt17.pt" (notebook default)
    REID_ALLOW_IMAGENET_FALLBACK: bool = False   # True = run with weak ImageNet-only weights if the checkpoint is missing (testing only)
    REID_EVERY: int = 2                  # embed every N-th frame; Step 2 averages over a time window so 2–3 is plenty
    REID_BATCH: int = 128                # crops per forward pass
    REID_INPUT_H: int = 256              # (notebook: REID_INPUT_H, REID_INPUT_W = 256, 128)
    REID_INPUT_W: int = 128
    REID_MIN_CONF: float = 0.40          # skip uncertain detections
    REID_MIN_H: float = 40               # px  – smaller crops give noisy embeddings
    REID_MIN_W: float = 16               # px
    REID_SKIP_TRUNCATED: bool = True     # boxes cut by the image border show only part of the body
    REID_MAX_OVERLAP: float = 0.30       # skip a box if another player's box covers more than this fraction of it
    REID_PITCH_EXTRA_M: float = 0.0      # extra margin (m) for the on-pitch pre-filter (spectators are not embedded)

    # ┌─────────────────────────────────────────────┐
    # │ Ground-position uncertainty of each detection │
    # └─────────────────────────────────────────────┘
    # The foot point is only known to a few pixels. One pixel is worth far more metres on the pitch when the player is far from
    # the camera, and the error is stretched along the viewing direction. Step 2 uses this covariance to weight the cameras.
    WRITE_COVARIANCE: bool = True
    COV_PIX_SIGMA: float = 2.0           # px  floor of the foot-point error (box jitter, shadow, quantisation)
    COV_BOX_H_FRAC: float = 0.03         # vertical foot error also grows with the box height  (fraction of box height)
    COV_BOX_W_FRAC: float = 0.05         # horizontal foot error                               (fraction of box width)

    # ┌──────────────────────────┐
    # │ Annotation colours (hex) │
    # └──────────────────────────┘
    ROLE_HEX: Dict[str, str] = field(default_factory=lambda: {
        "team_a":      "#2563EB",   # blue
        "team_b":      "#EAB308",   # yellow
        "goalkeeper":  "#A855F7",   # purple
        "referee":     "#EF4444",   # red
        "ball":        "#F97316",   # orange
        "unknown":     "#6B7280",   # grey
    })

    USE_HALF: Optional[bool] = None      # fp16 only works on GPU; None = torch.cuda.is_available() (notebook default)


def finalize(cfg: TrackingConfig) -> TrackingConfig:
    """The notebook's derived settings: paths as Path objects, weights inside DATASET_DIR, fp16 on GPU (done on the per-run copy)."""
    cfg.DATASET_DIR = Path(cfg.DATASET_DIR)
    cfg.OUTPUT_DIR = Path(cfg.OUTPUT_DIR)
    cfg.BALL_MODEL_PATH = cfg.DATASET_DIR / "best.pt" if cfg.BALL_MODEL_PATH is None else Path(cfg.BALL_MODEL_PATH)
    cfg.REID_WEIGHTS_PATH = cfg.DATASET_DIR / "osnet_x1_0_msmt17.pt" if cfg.REID_WEIGHTS_PATH is None else Path(cfg.REID_WEIGHTS_PATH)
    if cfg.USE_HALF is None:
        import torch
        cfg.USE_HALF = torch.cuda.is_available()
    cfg.VIDEO_NAMES = {int(k): v for k, v in cfg.VIDEO_NAMES.items()}
    cfg.CALIB_NAMES = {int(k): v for k, v in cfg.CALIB_NAMES.items()}
    cfg.FRAME_OFFSETS = {int(k): v for k, v in cfg.FRAME_OFFSETS.items()}
    return cfg


class TrackingContext(StageContext):
    """Step 1 run state: settings (cfg) + what the notebook's cells computed (calibs, WORKERS, all_cam, all_dfs, ...)."""
