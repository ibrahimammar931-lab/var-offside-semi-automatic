"""Runs notebook 04 top to bottom (cells 2, 4, 6, 8, 10, 12, 14, 15, 16, 17, 18)."""
from __future__ import annotations

import warnings

from ...common.config import copy_config
from . import checks, geometry, load2d, overlays, solve, tops
from .config import CFG, build_pitch, setup


def run(cfg: CFG):
    warnings.filterwarnings("ignore")          # as the notebook's import cell
    cfg = copy_config(cfg)
    ctx = setup(cfg)                          # cell 2
    build_pitch(ctx)                          # cell 4
    load2d.load_2d(ctx)                       # cell 6
    tops.collect_tops(ctx)                    # cell 8
    geometry.planar_selfcalibration(ctx)      # cell 10
    solve.setup_parameters(ctx)               # cell 12
    solve.joint_solve(ctx)                    # cell 12
    checks.reprojection_checks(ctx)           # cell 14
    checks.in_sample_triangulation(ctx)       # cell 15
    checks.holdout_tests(ctx)                 # cell 16
    overlays.overlay_frames(ctx)              # cell 17
    overlays.scene_3d(ctx)                    # cell 18
    return ctx
