"""Live offside: inputs (fusion output, videos) and the per-frame measurements a live system has (sections 0-1).
Source: pass-frames.ipynb cell(s) 1, 3.
"""
from pathlib import Path
from types import SimpleNamespace
import glob
import numpy as np
import os
import pandas as pd


def find_file(ctx, name, prefer=None):
    roots = ([prefer] if prefer else []) + list(ctx.cfg.SEARCH_ROOTS)
    for r in roots:
        if r and Path(r).is_dir():
            hits = sorted(glob.glob(f"{r}/**/{name}", recursive=True))
            if hits:
                return Path(hits[0])
    return None


def find_video(ctx, cam):
    name = ctx.cfg.VIDEO_NAMES[cam]
    if ctx.cfg.VIDEO_DIR and (Path(ctx.cfg.VIDEO_DIR) / name).exists():
        return Path(ctx.cfg.VIDEO_DIR) / name
    return find_file(ctx, name, ctx.cfg.SEARCH_ROOTS[0] if ctx.cfg.SEARCH_ROOTS else None)


def find_inputs(ctx):
    """Notebook cell 1."""
    Path(ctx.cfg.OUT_DIR).mkdir(parents=True, exist_ok=True)
    ctx.TEAMS = ("team_a", "team_b")

    _fp = find_file(ctx, "fused_players.csv", ctx.cfg.FUSION_DIR)
    if _fp is None:
        raise FileNotFoundError("fused_players.csv not found: attach the fusion notebook's output or set cfg.FUSION_DIR")
    ctx.cfg.FUSION_DIR = str(_fp.parent)
    print("fusion output:", ctx.cfg.FUSION_DIR, "| output:", ctx.cfg.OUT_DIR)


def cam_offsets(ctx):
    """frame_idx - video_frame per camera (the sync shift applied in Step 2)"""
    if ctx.members is None or "video_frame" not in ctx.members:
        return {}
    return (ctx.members["frame_idx"] - ctx.members["video_frame"]).groupby(ctx.members["camera_id"]).median().round().astype(int).to_dict()


def load_fusion_output(ctx):
    """Notebook cell 3."""
    ctx.pl = pd.read_csv(Path(ctx.cfg.FUSION_DIR) / "fused_players.csv")
    ctx.ball = pd.read_csv(Path(ctx.cfg.FUSION_DIR) / "fused_ball.csv")
    _mp = Path(ctx.cfg.FUSION_DIR) / "fused_members.csv"
    ctx.members = pd.read_csv(_mp) if _mp.exists() else None
    if ctx.members is None:
        print("⚠ fused_members.csv missing (fusion notebook older than v8): passes are checked, but events get no camera boxes")

    ctx.ROLE_COL = "role_live" if "role_live" in ctx.pl.columns else "role"
    if ctx.ROLE_COL == "role":
        print("⚠ teams come from the fusion's whole-life vote per UID (not available live); add a running 'role_live' column upstream")
    _meas = ctx.pl["world_x"].notna() & ctx.pl["world_y"].notna()
    if "interpolated" in ctx.pl:
        _meas &= ~ctx.pl["interpolated"].fillna(False).astype(bool)
    _keep_roles = ctx.TEAMS + ("goalkeeper",) + (("unknown",) if ctx.ROLE_COL == "role_live" else ())   # live: a not-yet-labelled player is still tracked
    ctx.pl = ctx.pl[_meas & ctx.pl[ctx.ROLE_COL].isin(_keep_roles)].sort_values(["uid", "frame_idx"]).reset_index(drop=True)
    _has_cov = {"meas_cxx", "meas_cyy"} <= set(ctx.pl.columns)
    ctx.PLR = {}                                           # uid -> per-frame measurements (frames, xy, variance)
    for u, g in ctx.pl.groupby("uid"):
        var = (np.c_[g["meas_cxx"], g["meas_cyy"]].astype(float) if _has_cov else np.full((len(g), 2), ctx.cfg.LIVE_MEAS_STD ** 2))
        var = np.where(np.isfinite(var) & (var > 0), var, ctx.cfg.LIVE_MEAS_STD ** 2) + ctx.cfg.LIVE_MIN_STD ** 2
        ctx.PLR[int(u)] = dict(f=g["frame_idx"].to_numpy(int), xy=g[["world_x", "world_y"]].to_numpy(float), var=var,
                           role=g[ctx.ROLE_COL].to_numpy())

    bx = ctx.ball["world_x"].to_numpy(float); by = ctx.ball["world_y"].to_numpy(float)
    b_meas = np.isfinite(bx) & np.isfinite(by)
    for c_ in ("interpolated", "kf_rejected"):
        if c_ in ctx.ball:
            b_meas &= ~ctx.ball[c_].fillna(False).astype(bool).to_numpy()
    ctx.BM = pd.DataFrame({"f": ctx.ball["frame_idx"].to_numpy()[b_meas], "x": bx[b_meas], "y": by[b_meas]}).drop_duplicates("f").set_index("f")
    ctx.BMF = ctx.BM.index.to_numpy(); ctx.BMXY = ctx.BM[["x", "y"]].to_numpy(float)
    FRAMES = np.array(sorted(set(ctx.pl["frame_idx"].unique()) | set(ctx.BMF)))
    ctx.F_START, ctx.F_END = int(FRAMES.min()), int(FRAMES.max())
    print(f"players: {len(ctx.PLR)} UIDs, {len(ctx.pl):,} measured rows | ball: {len(ctx.BM)} measured frames | frames {ctx.F_START}-{ctx.F_END} "
          f"({(ctx.F_END - ctx.F_START + 1) / ctx.cfg.FPS:.1f} s) | members: {0 if ctx.members is None else len(ctx.members):,} rows")
    ctx.CAM_OFF = cam_offsets(ctx)
