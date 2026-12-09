"""Step 1 summary and hand-over to Step 2 (STEP 19).
Source: detection-tracking-fusion2d.ipynb cell(s) 25, 26.
"""
import gc
import os
import torch
from .setup import frame_range


def print_summary(ctx):
    """Notebook cell 25."""
    # ╔══════════════════════════════════════════════════════════════════╗
    # ║  STEP 19  ·  SUMMARY & VERIFICATION                              ║
    # ╚══════════════════════════════════════════════════════════════════╝

    print("\n" + "=" * 65)
    print("  PIPELINE COMPLETE — SUMMARY")
    print("=" * 65)

    for cid, df in sorted(ctx.all_dfs.items()):
        rc = df.role.value_counts()
        _fs, _fe = frame_range(ctx, ctx.cam_meta[cid]['total_frames'])
        print(f"\n  Camera {cid}  (frames {_fs}–{_fe - 1} of {ctx.cam_meta[cid]['total_frames']}):")
        for role in ["team_a","team_b","goalkeeper","referee","ball","unknown"]:
            if role in rc.index:
                n_det = rc[role]
                n_trk = df[df.role==role]["track_id"].nunique()
                print(f"    {role:12s}  {n_det:>6,} detections  {n_trk:>3} tracks")

    print(f"\n  Reference colours:")
    print(f"    Team A:     {ctx.team_a_color}")
    print(f"    Team B:     {ctx.team_b_color}")
    print(f"    Goalkeeper: {ctx.gk_color}")
    print(f"    Referee:    {ctx.ref_color}")

    print(f"\n  ReID embeddings: {'ON' if ctx.reid is not None else 'OFF'}"
          + (f"  ({sum(len(c['embeddings']) for c in ctx.all_cam.values()):,} crops)" if ctx.reid is not None else ""))

    print(f"\n  Output files:")
    for p in sorted((ctx.OUTPUT_DIR / "tracks").glob("*")):
        print(f"    {p.name}")
    for p in sorted((ctx.OUTPUT_DIR / "videos").glob("*")):
        sz = os.path.getsize(p) / (1024*1024)
        print(f"    {p.name}  ({sz:.0f} MB)")

    print(f"\n  ✓ Ready for Step 2: multi-camera fusion")
    print("=" * 65)


def hand_over(ctx):
    """Notebook cell 26."""
    STEP1_TRACKS_DIR = ctx.OUTPUT_DIR / "tracks"           # Step 2 reads cam*_tracks.csv, cam*_embeddings.npy, ball_3d.csv from here
    assert any(STEP1_TRACKS_DIR.glob("cam*_tracks.csv")), f"no Step 1 CSVs in {STEP1_TRACKS_DIR}"
    print("Step 2 will read:", sorted(p.name for p in STEP1_TRACKS_DIR.iterdir()))

    # Step 2 does not need the models nor the in-memory detections (they are in the CSVs)
    for _n in ("all_cam", "all_dfs", "combined_df", "WORKERS", "player_model", "ball_model", "ball_model_tiles", "reid"):
        ctx.globals().pop(_n, None)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("memory freed ✓")
