"""Runs pass-frames.ipynb cell by cell, in the notebook's order.
Input: FUSION_DIR (fused_players.csv, fused_ball.csv, fused_members.csv); the videos (VIDEO_DIR) only for event frames / contact sheets.
Output in OUT_DIR: offside_events.json, offside_checks.csv, event_<id>/cam<c>_frame_<n>.jpg, <id>_tracking.png,
<id>_kick_sheet_cam<c>.jpg, possession_timeline.png.
"""
from __future__ import annotations

from ..common.config import copy_config
from . import compare, data, events, figures, player_state, possession, replay, touches
from .config import LiveConfig, LiveContext, finalize


def run(cfg: LiveConfig) -> LiveContext:
    ctx = LiveContext(finalize(copy_config(cfg)))
    data.find_inputs(ctx)                 # cell 1   CONFIG: output folder, fusion folder
    data.load_fusion_output(ctx)          # cell 3   1. load the fusion output
    player_state.init_attack(ctx)         # cell 5   2. player state, attacking direction
    touches.init_touches(ctx)             # cell 7   3. touches, offside check
    possession.init_possession(ctx)       # cell 8   3a. possession model
    replay.replay(ctx)                    # cell 9   3. the replay loop
    replay.possession_timeline(ctx)       # cell 10
    compare.compare_offline(ctx)          # cell 12  4. live vs offline
    events.write_events(ctx)              # cell 14  5. events for the 3D stage
    figures.event_pictures(ctx)           # cell 16  6. pictures
    figures.contact_sheets(ctx)           # cell 18  7. contact sheets
    return ctx
