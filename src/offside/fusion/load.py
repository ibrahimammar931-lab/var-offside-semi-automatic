"""Step 2 inputs: Step 1 track CSVs, ball_3d.csv, ReID embeddings; camera sync, foot shift, quality / pitch filter (sections A, B).
Source: detection-tracking-fusion2d.ipynb cell(s) 28, 30, 32, 34.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import warnings
from ..common.context import NB_DEFAULT


def print_imports_ok(ctx):
    """Notebook cell 28."""

    warnings.filterwarnings("ignore")
    print("Imports OK ✓")


def find_all(ctx, pattern, root=NB_DEFAULT):
    if root is NB_DEFAULT: root = ctx.INPUT_ROOT
    return sorted(Path(root).rglob(pattern))


def find_inputs(ctx):
    """Notebook cell 30."""
    ctx.INPUT_ROOT  = ctx.STEP1_TRACKS_DIR
    ctx.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ctx.TRACK_CSV_PATHS = find_all(ctx, "cam*_tracks.csv")
    ctx.BALL_3D_PATH    = find_all(ctx, "ball_3d.csv")
    ctx.BALL_3D_PATH    = ctx.BALL_3D_PATH[0] if ctx.BALL_3D_PATH else None

    print(f"Found {len(ctx.TRACK_CSV_PATHS)} tracking CSVs:")
    for p in ctx.TRACK_CSV_PATHS:
        print(f"  ✓ {p}")
    print(f"Ball 3D: {'✓ ' + str(ctx.BALL_3D_PATH) if ctx.BALL_3D_PATH else '✗ (will use 2D detections fallback)'}")


def load_data(ctx):
    """Notebook cell 32."""
    cam_dfs = []
    for csv_path in ctx.TRACK_CSV_PATHS:
        df = pd.read_csv(csv_path)
        cam_dfs.append(df)
        cid = df["camera_id"].iloc[0] if "camera_id" in df.columns else "?"
        n_tracks = df["track_id"].nunique() if "track_id" in df.columns else len(df)
        print(f"  cam{cid}: {len(df):,} rows | {n_tracks} unique tracks")

    if not cam_dfs:
        raise FileNotFoundError(f"No cam*_tracks.csv found in {ctx.INPUT_ROOT}: did Part 1 run?")

    ctx.all_tracks = pd.concat(cam_dfs, ignore_index=True)
    print(f"\nTotal raw detections: {len(ctx.all_tracks):,} rows from {ctx.all_tracks['camera_id'].nunique()} cameras")

    if ctx.BALL_3D_PATH and Path(ctx.BALL_3D_PATH).exists():
        ball_3d = pd.read_csv(ctx.BALL_3D_PATH)
        print(f"Ball 3D: {len(ball_3d):,} triangulated points")
    else:
        ball_3d = None
        print("No ball_3d.csv found — will fall back to per-camera ball detections.")

    # ── ReID embeddings from Step 1 (optional) ──
    ctx.cam_emb = {}
    if ctx.USE_REID:
        for csv_path, df_ in zip(ctx.TRACK_CSV_PATHS, cam_dfs):
            cid_ = int(df_["camera_id"].iloc[0])
            p_ = csv_path.parent / f"cam{cid_}_embeddings.npy"
            if "emb_idx" in df_.columns and p_.exists():
                ctx.cam_emb[cid_] = np.load(p_)
                print(f"  cam{cid_}: ReID {ctx.cam_emb[cid_].shape} | {(df_['emb_idx'] >= 0).sum():,}/{len(df_):,} detections embedded")
            else:
                print(f"  cam{cid_}: no embeddings found ({p_.name}) -> appearance off for this camera")
    ctx.REID_ACTIVE = bool(ctx.USE_REID and ctx.cam_emb)
    print(f"ReID active: {ctx.REID_ACTIVE}")


def sync_and_filter(ctx):
    """Notebook cell 34."""
    # v11: synchronise the cameras (players and ball) before anything is fused
    if ctx.CAM_SYNC_OFFSETS:
        _so = ctx.all_tracks["camera_id"].map(lambda c: int(ctx.CAM_SYNC_OFFSETS.get(int(c), 0))).astype(int)
        ctx.all_tracks = ctx.all_tracks.assign(frame_idx=ctx.all_tracks["frame_idx"] + _so)
        ctx.all_tracks = ctx.all_tracks[ctx.all_tracks["frame_idx"] >= 0].copy()
        if "time_s" in ctx.all_tracks.columns:
            ctx.all_tracks["time_s"] = ctx.all_tracks["frame_idx"] / ctx.FPS
        print(f"Camera sync applied: CAM_SYNC_OFFSETS = {ctx.CAM_SYNC_OFFSETS}")
    if ctx.CAM_SYNC_OFFSETS and ctx.BALL_SYNC_OFFSETS:
        print(f"  ⚠ BALL_SYNC_OFFSETS = {ctx.BALL_SYNC_OFFSETS} is added ON TOP of CAM_SYNC_OFFSETS for the ball. "
              "If it was set before v11 to fix the same sync, clear it.")

    # v12: foot-point correction (box bottom = foot nearest the camera -> every camera puts players too close to itself)
    if ctx.FOOT_SHIFT_M:
        _rc = ["ray_ox", "ray_oy"]
        if all(c in ctx.all_tracks.columns for c in _rc):
            _cc = ctx.all_tracks.dropna(subset=_rc).groupby("camera_id")[_rc].median()       # ray origin = camera centre
            _pl = (ctx.all_tracks["role"] != "ball").to_numpy()
            for _cid, _s in ctx.FOOT_SHIFT_M.items():
                if int(_cid) not in _cc.index:
                    print(f"  ⚠ FOOT_SHIFT_M: no ray columns for cam{_cid} -> not shifted"); continue
                _m = _pl & (ctx.all_tracks["camera_id"].astype(int) == int(_cid)).to_numpy()
                _dx = ctx.all_tracks.loc[_m, "world_x"] - _cc.loc[int(_cid), "ray_ox"]
                _dy = ctx.all_tracks.loc[_m, "world_y"] - _cc.loc[int(_cid), "ray_oy"]
                _n = np.hypot(_dx, _dy) + 1e-9
                ctx.all_tracks.loc[_m, "world_x"] += float(_s) * _dx / _n
                ctx.all_tracks.loc[_m, "world_y"] += float(_s) * _dy / _n
            print(f"Foot-point correction applied: FOOT_SHIFT_M = {ctx.FOOT_SHIFT_M} "
                  f"(camera ground positions {_cc.round(1).to_dict('index')})")
        else:
            print("  ⚠ FOOT_SHIFT_M set but the Step 1 CSVs have no ray_ox/ray_oy columns -> NOT applied")
    n_before = len(ctx.all_tracks)
    ctx.players = ctx.all_tracks[ctx.all_tracks["role"] != "ball"].copy()
    ctx.ball_det = ctx.all_tracks[ctx.all_tracks["role"] == "ball"].copy()

    # NOTE (v4): truncated detections are no longer thrown away. In v3 every player touching the
    # image border vanished from that camera, which is a main cause of "disappearing players".
    # They are kept with a lower weight instead.
    player_mask = (
        (ctx.players["on_pitch"] == True) &
        (ctx.players["confidence"] >= ctx.MIN_CONFIDENCE) &
        (ctx.players["role"] != "off_pitch") &
        (ctx.players["world_x"].notna()) &
        (ctx.players["world_y"].notna()) &
        (ctx.players["world_x"] >= -5.0) & (ctx.players["world_x"] <= ctx.PITCH_LENGTH + 5.0) &
        (ctx.players["world_y"] >= -5.0) & (ctx.players["world_y"] <= ctx.PITCH_WIDTH + 5.0)
    )
    ctx.players = ctx.players[player_mask].copy().reset_index(drop=True)   # positional index == row of E_loc (ReID)
    ctx.players["w"] = ctx.players["confidence"] * np.where(ctx.players["truncated"] == True, ctx.TRUNCATED_WEIGHT, 1.0)

    ctx.ball_det = ctx.ball_det[
        (ctx.ball_det["confidence"] >= min(0.10, ctx.BALL_CAND_MIN_CONF)) &
        (ctx.ball_det["world_x"].notna()) &
        (ctx.ball_det["world_y"].notna())
    ].copy()

    print(f"Filtered: {n_before:,} → {len(ctx.players) + len(ctx.ball_det):,} detections")
    print(f"  Players: {len(ctx.players):,}  |  Ball: {len(ctx.ball_det):,}")
