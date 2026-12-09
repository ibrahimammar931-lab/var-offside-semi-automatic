"""Runs Step 1 (PART 1 of detection-tracking-fusion2d.ipynb) cell by cell, in the notebook's order.
Output: OUTPUT_DIR/tracks/ (cam*_tracks.csv, cam*_embeddings.npy, all_cameras_tracks.csv, tracking_data.pkl,
classification_reference.json, ball_3d.csv) and OUTPUT_DIR/videos/ (annotated videos, grid), botsort / bytetrack YAML in OUTPUT_DIR.
"""
from __future__ import annotations

from ..common.config import copy_config
from . import ball_check, ball_tri, calib3d, colours, detect, models, project, reid, runner, save, setup, summary, videos
from .config import TrackingConfig, TrackingContext, finalize


def run(cfg: TrackingConfig) -> TrackingContext:
    ctx = TrackingContext(finalize(copy_config(cfg)))
    setup.print_environment(ctx)          # cell 3   STEP 02 imports / GPUs
    setup.check_run_settings(ctx)         # cell 4   RUN SETTINGS
    setup.verify_inputs(ctx)              # cell 6   STEP 04
    models.load_models(ctx)               # cell 7   STEP 05
    models.write_tracker_configs(ctx)     # cell 8   STEP 06
    calib3d.load_calibrations(ctx)        # cell 11  STEP 09
    reid.load_reid(ctx)                   # cell 13  STEP 09b
    detect.init_ball_tile_cache(ctx)      # cell 14  STEP 10
    ball_check.ball_recall_check(ctx)     # cell 15  STEP 10b
    runner.run_all_cameras(ctx)           # cell 16  STEP 11
    project.project_to_world(ctx)         # cell 18  STEP 12   (cell 17 = covariance helper)
    colours.classify_jersey_colours(ctx)  # cell 19  STEP 13
    colours.build_dataframes(ctx)         # cell 20  STEP 14
    save.save_results(ctx)                # cell 21  STEP 15
    ball_tri.triangulate_ball(ctx)        # cell 22  STEP 16
    videos.annotated_videos(ctx)          # cell 23  STEP 17
    videos.grid_video(ctx)                # cell 24  STEP 18
    summary.print_summary(ctx)            # cell 25  STEP 19
    summary.hand_over(ctx)                # cell 26  STEP 1 -> STEP 2 (ctx.STEP1_TRACKS_DIR)
    return ctx
