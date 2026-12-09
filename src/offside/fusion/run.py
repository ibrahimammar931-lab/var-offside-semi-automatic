"""Runs Step 2 (PART 2 of detection-tracking-fusion2d.ipynb) cell by cell, in the notebook's order.
Input: STEP1_TRACKS_DIR (Step 1's tracks/ folder); optionally the videos + calibrations for B1 (DATASET_DIR / SEARCH_DIR).
Output in OUTPUT_DIR: fused_players.csv, fused_ball.csv, fused_all.csv, fused_members.csv, ball_bgs_candidates.csv (+ meta),
pitch_check.png, frame0_snapshot.png, match_2d_animation.mp4 (or .gif).
"""
from __future__ import annotations

from ..common.config import copy_config
from . import (ball, ball_bgs, covariance, embeddings, export, fuse_frame, load, reid_report, smoothing, stitch_roles, summary,
               team_align, tracker, viz)
from .config import FusionConfig, FusionContext, finalize


def run(cfg: FusionConfig) -> FusionContext:
    ctx = FusionContext(finalize(copy_config(cfg)))
    load.print_imports_ok(ctx)                    # cell 28
    load.find_inputs(ctx)                         # cell 30  configuration / inputs
    load.load_data(ctx)                           # cell 32  A
    load.sync_and_filter(ctx)                     # cell 34  B
    ball_bgs.ball_motion_candidates(ctx)          # cell 36  B1
    embeddings.appearance_per_detection(ctx)      # cell 38  B2
    covariance.measurement_covariance(ctx)        # cell 40  B3
    team_align.camera_track_roles(ctx)            # cell 42  C1, C2
    team_align.appearance_team_check(ctx)         # cell 43  C3
    fuse_frame.select_fusion(ctx)                 # cell 45  D
    tracker.temporal_tracking(ctx)                # cell 47  E
    stitch_roles.stitch_and_roles(ctx)            # cell 49  F
    reid_report.reid_self_consistency(ctx)        # cell 51  F4
    ball.run_ball(ctx)                            # cell 54  H   (cell 53 = ball functions)
    ball.ball_quality_report(ctx)                 # cell 55
    ball.ball_fallback(ctx)                       # cell 56
    smoothing.smooth_players(ctx)                 # cell 58  I
    export.save_outputs(ctx)                      # cell 60  J
    viz.pitch_layout(ctx)                         # cell 62  K
    viz.frame_snapshot(ctx)                       # cell 64
    viz.animation(ctx)                            # cell 66  L
    viz.show_animation(ctx)                       # cell 67
    summary.print_summary(ctx)                    # cell 69
    return ctx
