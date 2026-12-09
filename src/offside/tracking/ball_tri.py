"""Step 1 ball triangulation from the camera rays -> ball_3d.csv (STEP 16).
Source: detection-tracking-fusion2d.ipynb cell(s) 22.
"""
import itertools
import numpy as np
import pandas as pd


# ╔══════════════════════════════════════════════════════════════════╗
# ║  STEP 16  ·  BALL TRIANGULATION (MULTI-CAMERA 3D)                ║
# ╚══════════════════════════════════════════════════════════════════╝

# A single camera cannot give the ball's height (a ray hits the ground plane at the wrong place when the ball is
# airborne). With ≥2 synchronised cameras, the least-squares intersection of the rays gives true X/Y/Z.
# NOTE: Step 2 (v8) re-does this from the ray columns of the CSVs with range-weighted rays, height-aware gating and Kalman/RTS
#       smoothing (logic of the two-camera ball notebook); ball_3d.csv is kept as a fallback / for inspection.

def triangulate_rays(origins, dirs):
    """Point minimising Σ dist²(point, ray_i).  origins/dirs: (n,3). Returns point (3,), mean residual, all-in-front."""
    A = np.zeros((3, 3)); b = np.zeros(3)
    for o, d in zip(origins, dirs):
        M = np.eye(3) - np.outer(d, d)
        A += M; b += M @ o
    try:
        X = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None, np.inf, False
    res = np.mean([np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (X - o)) for o, d in zip(origins, dirs)])
    front = all(np.dot(X - o, d) > 0 for o, d in zip(origins, dirs))
    return X, res, front


def triangulate_ball(ctx):
    """Notebook cell 22."""


    print("\n── Triangulating ball ──\n")
    ball_rows = ctx.combined_df[(ctx.combined_df.role == "ball") & (ctx.combined_df.confidence >= ctx.TRI_MIN_CONF)].dropna(subset=["ray_ox"]).copy()
    ball_rows["sync_frame"] = ball_rows.frame_idx + ball_rows.camera_id.map(ctx.FRAME_OFFSETS).fillna(0).astype(int)
    max_res = ctx.TRI_MAX_RESID_M / ctx.WORLD_TO_METERS
    up = ctx.WORLD_UP_AXIS
    tri = []
    for fr, g in ball_rows.groupby("sync_frame"):
        g = g.sort_values("confidence", ascending=False).drop_duplicates("camera_id")
        if len(g) < 2:
            continue
        O = g[["ray_ox", "ray_oy", "ray_oz"]].values
        D = g[["ray_dx", "ray_dy", "ray_dz"]].values
        cams = g.camera_id.values
        best = None
        for n in range(len(g), 1, -1):              # prefer using more cameras; drop outliers if needed
            cands = []
            for sub in itertools.combinations(range(len(g)), n):
                X, r, front = triangulate_rays(O[list(sub)], D[list(sub)])
                z_m = X[up] * ctx.WORLD_TO_METERS if X is not None else np.nan
                if X is not None and front and r <= max_res and ctx.TRI_Z_RANGE_M[0] <= z_m <= ctx.TRI_Z_RANGE_M[1]:
                    cands.append((r, sub, X))
            if cands:
                best = min(cands, key=lambda c: c[0]); break
        if best is not None:
            r, sub, X = best
            tri.append(dict(sync_frame=fr, X=X[0], Y=X[1], Z=X[2], residual=r,
                            n_cams=len(sub), cams=",".join(str(int(cams[i])) for i in sub)))

    ball_3d = pd.DataFrame(tri)
    print(f"  Ball triangulated in {len(ball_3d):,} frames "
          f"({len(ball_3d) / max(1, ball_rows.sync_frame.nunique()) * 100:.0f}% of frames with a ball detection)")
    if len(ball_3d):
        print(f"  median residual: {ball_3d.residual.median() * ctx.WORLD_TO_METERS:.2f} m   "
              f"cams/frame: {ball_3d.n_cams.mean():.1f}")
        ball_3d.to_csv(ctx.OUTPUT_DIR / "tracks" / "ball_3d.csv", index=False)
        print("  ball_3d.csv saved")
