"""Step 2 outputs: fused_players.csv, fused_ball.csv, fused_all.csv, fused_members.csv (section J).
Source: detection-tracking-fusion2d.ipynb cell(s) 60.
"""
import numpy as np
import pandas as pd


def save_outputs(ctx):
    """Notebook cell 60."""
    # v12: never write a player row without uid or position
    _bad = ctx.fused_smooth[["uid", "world_x", "world_y"]].isna().any(axis=1)
    if _bad.any():
        print(f"⚠ dropping {int(_bad.sum()):,} rows without uid/position before export: "
              f"{ {c: int(n) for c, n in ctx.fused_smooth.loc[_bad, ['uid', 'world_x', 'world_y']].isna().sum().items() if n} }")
        ctx.fused_smooth = ctx.fused_smooth[~_bad].copy()
    ctx.fused_smooth["uid"] = ctx.fused_smooth["uid"].astype(np.int64)

    ctx.fused_smooth.to_csv(ctx.OUTPUT_DIR / "fused_players.csv", index=False)
    ctx.ball_full.to_csv(ctx.OUTPUT_DIR / "fused_ball.csv", index=False)

    player_cols = ["frame_idx", "time_s", "uid", "role", "world_x", "world_y",
                   "world_x_smooth", "world_y_smooth", "vx", "vy", "speed_ms", "n_cams", "avg_confidence"]
    ball_cols   = ["frame_idx", "time_s", "uid", "role", "world_x", "world_y",
                   "world_x_smooth", "world_y_smooth", "n_cams"]

    p_export = ctx.fused_smooth[[c for c in player_cols if c in ctx.fused_smooth.columns]]
    b_export = ctx.ball_full[[c for c in ball_cols if c in ctx.ball_full.columns]].assign(avg_confidence=1.0)
    combined = pd.concat([p_export, b_export], ignore_index=True)
    combined.to_csv(ctx.OUTPUT_DIR / "fused_all.csv", index=False)

    # ── per-camera boxes behind every fused row -> fused_members.csv (offside events + 3D reconstruction) ──
    # video_frame = the frame number in that camera's video (frame_idx minus the sync shift applied in Step 2)
    if "members" in ctx.fused_smooth.columns:
        _m = ctx.fused_smooth.loc[ctx.fused_smooth["members"].fillna("").astype(str) != "", ["frame_idx", "uid", "members"]].copy()
        _m["members"] = _m["members"].astype(str).str.split(";")
        _m = _m.explode("members")
        _m[["camera_id", "track_id"]] = _m["members"].str.split(":", expand=True).astype(np.int64)
        _box_cols = [c for c in ("x1", "y1", "x2", "y2", "confidence", "truncated") if c in ctx.players.columns]
        _pl = ctx.players[["camera_id", "track_id", "frame_idx"] + _box_cols].drop_duplicates(["camera_id", "track_id", "frame_idx"])
        members_df = _m.drop(columns="members").merge(_pl, on=["camera_id", "track_id", "frame_idx"], how="left")
        members_df["video_frame"] = members_df["frame_idx"] - members_df["camera_id"].map(
            lambda c: int(ctx.CAM_SYNC_OFFSETS.get(int(c), 0))).astype(np.int64)
        members_df["track_id_step1"] = members_df["track_id"] % 100000          # C3a cuts add k*100000 to the Step-1 id
        members_df["uid"] = members_df["uid"].astype(np.int64)
        members_df.to_csv(ctx.OUTPUT_DIR / "fused_members.csv", index=False)
        print(f"  ✓ fused_members.csv ({len(members_df):,} rows: per-camera box of every fused row, "
              f"{int(members_df['x1'].isna().sum()) if 'x1' in members_df else 'no'} without a box)")
        if any(int(v) for v in ctx.FRAME_OFFSETS.values()) if "FRAME_OFFSETS" in ctx.globals() else False:
            print("  ⚠ Step-1 FRAME_OFFSETS are not zero: check that video_frame matches the video frame numbers")
    else:
        print("  (no 'members' column: fused_members.csv not written)")

    print(f"Exported to {ctx.OUTPUT_DIR}:")
    print(f"  ✓ fused_players.csv ({len(ctx.fused_smooth):,} rows)")
    print(f"  ✓ fused_ball.csv    ({len(ctx.ball_full):,} rows)")
    print(f"  ✓ fused_all.csv     ({len(combined):,} rows)")
