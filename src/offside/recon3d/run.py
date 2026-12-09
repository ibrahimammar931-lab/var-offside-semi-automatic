"""Runs 3d-reconstruction.ipynb cell by cell, in the notebook's order (sections 0-17).
Input: offside_events.json + its event frames (stage 3 output) or a manual frame (MANUAL_FRAME + fused_players.csv / fused_members.csv),
the calibrations calib3d_cam*.json, the videos (several frames around the kick). Output in OUT_DIR: players_3d.json / .csv,
event_<id>_offside_wall.json, figures/ (camera frames with the wall, 3D scene, ...), event_<id>_broadcast_cam<c>.mp4, bone_models.json.
"""
from __future__ import annotations

from ..common.config import copy_config
from . import broadcast, calib, detect, disagree, event, kick_helpers, kick_instant, kits, mesh, multihmr, multiview, natural, pitch, players, pose2d, setup, skeleton, triangulate, tube, uncertainty, wall
from .config import Recon3DConfig, Recon3DContext, finalize


def run(cfg: Recon3DConfig) -> Recon3DContext:
    ctx = Recon3DContext(finalize(copy_config(cfg)))
    event.load_event(ctx)                           # cell 2
    setup.setup(ctx)                                # cell 4
    calib.load_pair_calibrations(ctx)               # cell 6
    calib.verify_calibrations(ctx)                  # cell 7
    pitch.pitch_overlay(ctx)                        # cell 9
    detect.detect_target(ctx)                       # cell 11
    pose2d.pose_target(ctx)                         # cell 13
    triangulate.triangulate_target(ctx)             # cell 15
    skeleton.fit_target(ctx)                        # cell 17
    uncertainty.target_uncertainty(ctx)             # cell 19
    disagree.target_disagreement(ctx)               # cell 21
    mesh.init_mesh_constants(ctx)                   # cell 24
    players.init_player_constants(ctx)              # cell 27
    players.detect_and_match_players(ctx)           # cell 28
    players.reconstruct_players(ctx)                # cell 29
    players.player_mannequins(ctx)                  # cell 30
    players.player_checks_and_export(ctx)           # cell 31
    kick_helpers.init_kick_helpers(ctx)             # cell 33
    multiview.init_multiview(ctx)                   # cell 34
    kick_instant.kick_instant(ctx)                  # cell 36
    natural.init_natural(ctx)                       # cell 38
    multihmr.body_meshes(ctx)                       # cell 39
    kits.team_kits(ctx)                             # cell 41
    tube.tube_mannequins(ctx)                       # cell 43
    wall.offside_wall(ctx)                          # cell 45
    broadcast.broadcast(ctx)                        # cell 47
    return ctx
