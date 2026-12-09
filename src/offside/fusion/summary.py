"""Step 2 summary.
Source: detection-tracking-fusion2d.ipynb cell(s) 69.
"""
import os


def print_summary(ctx):
    """Notebook cell 69."""
    print("=" * 65)
    print("  STEP 2 MULTI-CAMERA FUSION (v5 · ReID) COMPLETE")
    print("=" * 65)
    print(f"  Total Duration:     {ctx.fused_smooth['time_s'].max():.2f}s ({len(ctx.frames)} frames @ {ctx.FPS} fps)")
    print(f"  Active Pitch UIDs:  {ctx.fused_smooth['uid'].nunique()} players")
    print(f"  Multi-Cam Overlap:  {100 * (ctx.fused_smooth['n_cams'] > 1).mean():.1f}%")
    print(f"  Deduplicated UIDs:  {len(ctx.merge_map)} merges")
    print(f"  Ghost Tracks Dropped:{ctx.n_ghosts}")
    print(f"  Weak team margins:  {len(ctx.weak)} UIDs (<30% vote margin)")
    print(f"  Appearance ReID:    {'ON' if ctx.REID_ACTIVE else 'OFF'}")
    print(f"  Tracker:            {'Kalman filter + Mahalanobis gate' if ctx.USE_KALMAN else 'v5 velocity blend'}")
    print(f"  Fusion weighting:   {('covariance-weighted (scale %.2f, floor %.2f m)' % (ctx.COV_SCALE_USED, ctx.COV_SYS_USED)) if ctx.COV_ACTIVE else 'confidence-weighted (v6)'}")
    print(f"  Ball:               {('v2 (3D + gated fusion + Kalman/RTS), ' + str(int(ctx.ball_full['world_x_smooth'].notna().sum())) + ' frames') if ctx.BALL_V2_DONE else 'legacy (interpolation + Savitzky-Golay)'}")
    print(f"\n  Team Distribution:")
    for r in ["team_a", "team_b", "goalkeeper", "referee"]:
        n = ctx.fused_smooth[ctx.fused_smooth['role'] == r]['uid'].nunique()
        print(f"    {r:12s}: {n} players")

    print(f"\nGenerated Output Files:")
    for p in sorted(ctx.OUTPUT_DIR.glob("*")):
        sz = os.path.getsize(p)
        unit = "KB" if sz < 1e6 else "MB"
        val = sz / 1024 if sz < 1e6 else sz / 1048576
        print(f"  {p.name:<25} ({val:.1f} {unit})")
    print("=" * 65)
