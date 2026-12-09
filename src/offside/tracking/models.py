"""Step 1 models: one player / ball / tiled-ball model set per GPU worker, tracker YAML files (STEP 05-06).
Source: detection-tracking-fusion2d.ipynb cell(s) 7, 8.
"""
from ultralytics import YOLO
import torch
import yaml


def _load_worker(ctx, dev):
    tdev = f"cuda:{dev}" if dev != "cpu" else "cpu"
    pm  = YOLO(ctx.PLAYER_MODEL_NAME)
    bm  = YOLO(str(ctx.BALL_MODEL_PATH))
    bmt = YOLO(str(ctx.BALL_MODEL_PATH))          # ball v3: second instance for the tiled pass (different imgsz / batch shape)
    if dev != "cpu":
        for m_ in (pm, bm, bmt):
            m_.to(tdev)
    return dict(dev=dev, tdev=tdev, player=pm, ball=bm, ball_tiles=bmt, reid=None)


def load_models(ctx):
    """Notebook cell 7."""
    # ╔══════════════════════════════════════════════════════════════════╗
    # ║  STEP 05  ·  LOAD MODELS  (one full set per GPU)                 ║
    # ╚══════════════════════════════════════════════════════════════════╝
    # Each "worker" = one GPU with its own player model, ball model (+ a second instance for the tiled pass) and ReID model.
    # With 2 × T4 two cameras run at the same time; with 1 GPU (or PARALLEL_CAMERAS = False) there is one worker.
    # Models are loaded here, one after the other (the first YOLO call downloads yolo11x.pt once).
    N_GPU = torch.cuda.device_count()
    if N_GPU == 0:
        DEVICES = ["cpu"]
        print("⚠  No GPU detected — this will be very slow")
    else:
        DEVICES = list(range(N_GPU)) if ctx.PARALLEL_CAMERAS else [0]

    ctx.WORKERS = [_load_worker(ctx, d) for d in DEVICES]
    for w_ in ctx.WORKERS:
        print(f"→ worker on {w_['tdev']}: player {ctx.PLAYER_MODEL_NAME}, ball {ctx.BALL_MODEL_PATH.name} (+ tiled pass)")

    # names used by the single-camera cells (ball check, summary): the first worker's models
    ctx.player_model, ctx.ball_model, ctx.ball_model_tiles = ctx.WORKERS[0]["player"], ctx.WORKERS[0]["ball"], ctx.WORKERS[0]["ball_tiles"]
    ctx.BALL_DEVICE = ctx.WORKERS[0]["dev"]
    ctx.BALL_CLASSES = [ctx.BALL_CLASS_ID] if ctx.BALL_CLASS_ID is not None else None
    print(f"→ ball detection (v3, no tracker); tiled pass {'ON ' + str(ctx.BALL_TILE_GRID) if ctx.BALL_TILES else 'off'}")
    print(f"→ {len(ctx.WORKERS)} camera(s) processed at the same time")


def write_tracker_configs(ctx):
    """Notebook cell 8."""
    # ╔══════════════════════════════════════════════════════════════════╗
    # ║  STEP 06  ·  WRITE CUSTOM TRACKER CONFIGS                        ║
    # ╚══════════════════════════════════════════════════════════════════╝

    botsort_cfg = {
        "tracker_type":     "botsort",
        "track_high_thresh": 0.3,
        "track_low_thresh":  0.1,
        "new_track_thresh":  0.35,
        "track_buffer":      ctx.PLAYER_TRACK_BUFFER,
        "match_thresh":      0.82,
        "fuse_score":        True,
        "gmc_method":        "none",      # fixed cameras → camera-motion compensation off (faster, no drift). Use "sparseOptFlow" for PTZ/moving cams
        "proximity_thresh":  0.5,
        "appearance_thresh": 0.25,
        "with_reid":         False,
        "model":             "auto",      # required by newer ultralytics versions (ignored if with_reid=False)
    }
    bytetrack_cfg = {
        "tracker_type":     "bytetrack",
        "track_high_thresh": 0.2,
        "track_low_thresh":  0.05,
        "new_track_thresh":  0.25,
        "track_buffer":      ctx.BALL_TRACK_BUFFER,
        "match_thresh":      0.85,
        "fuse_score":        True,
    }

    ctx.BOTSORT_PATH    = ctx.OUTPUT_DIR / "botsort_football.yaml"
    ctx.BYTETRACK_PATH  = ctx.OUTPUT_DIR / "bytetrack_ball.yaml"
    with open(ctx.BOTSORT_PATH, "w") as f:
        yaml.dump(botsort_cfg, f)
    with open(ctx.BYTETRACK_PATH, "w") as f:
        yaml.dump(bytetrack_cfg, f)
    print("Tracker configs written ✓")
