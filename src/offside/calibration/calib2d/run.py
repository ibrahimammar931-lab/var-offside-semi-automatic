"""Runs notebook 03 top to bottom (cells 4, 6, 8, 11, 13, 15, 16, 17)."""
from __future__ import annotations

import warnings

from ...common.config import copy_config
from . import clicking, frames, solve, validation
from .config import CFG, build_pitch, setup


def run(cfg: CFG):
    warnings.filterwarnings("ignore")          # as the notebook's import cell
    cfg = copy_config(cfg)
    ctx = setup(cfg)                  # cell 4
    build_pitch(ctx)                  # cell 6
    frames.read_video_info(ctx)       # cell 8
    frames.prepare_frames(ctx)        # cell 8
    clicking.collect_pixels(ctx)      # cells 10-11
    solve.solve_all(ctx)              # cell 13
    validation.report(ctx)            # cell 15
    validation.overlays(ctx)          # cell 15
    validation.topdown(ctx)           # cell 16
    validation.camera_plots(ctx)      # cell 17
    return ctx
