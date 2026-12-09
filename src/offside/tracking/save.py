"""Step 1 outputs: cam*_tracks.csv, cam*_embeddings.npy, all_cameras_tracks.csv, tracking_data.pkl, classification_reference.json (STEP 15).
Source: detection-tracking-fusion2d.ipynb cell(s) 21.
"""
import json
import numpy as np
import pickle


def save_results(ctx):
    """Notebook cell 21."""
    # ╔══════════════════════════════════════════════════════════════════╗
    # ║  STEP 15  ·  SAVE RESULTS                                        ║
    # ╚══════════════════════════════════════════════════════════════════╝

    print("\n── Saving results ──\n")

    # Per-camera CSVs
    for cid, df in ctx.all_dfs.items():
        p = ctx.OUTPUT_DIR / "tracks" / f"cam{cid}_tracks.csv"
        df.to_csv(p, index=False)
        print(f"  {p.name}  ({len(df):,} rows)")

    # Per-camera ReID embeddings: row r of the .npy  <->  rows with emb_idx == r in that camera's CSV
    for cid, cam in ctx.all_cam.items():
        E = cam.get("embeddings")
        if E is not None and len(E):
            p = ctx.OUTPUT_DIR / "tracks" / f"cam{cid}_embeddings.npy"
            np.save(p, E)
            print(f"  {p.name}  {E.shape} {E.dtype}  ({E.nbytes / 1e6:.0f} MB)")

    # Combined CSV
    p = ctx.OUTPUT_DIR / "tracks" / "all_cameras_tracks.csv"
    ctx.combined_df.to_csv(p, index=False)
    print(f"  {p.name}  ({len(ctx.combined_df):,} rows)")

    # Pickle with full data (for fusion notebook)
    pkl_data = {
        "all_dfs":          ctx.all_dfs,
        "combined_df":      ctx.combined_df,
        "classifications":  ctx.classifications,
        "track_info":       ctx.track_info,
        "cluster_centers":  ctx.kmeans.cluster_centers_.tolist() if ctx.kmeans is not None else [],
        "cam_meta":         ctx.cam_meta,
        "calibs": {cid: dict(K=c.K, R=c.R, t=c.t, dist=c.dist, C=c.C, up_axis=c.up) for cid, c in ctx.calibs.items()},
        "world_to_meters":  ctx.WORLD_TO_METERS,
        "config": {
            "player_conf": ctx.PLAYER_CONF, "ball_conf": ctx.BALL_CONF,
            "infer_imgsz": ctx.INFER_IMGSZ,
            "color_sample_every": ctx.COLOR_SAMPLE_EVERY,
            "min_track_frames": ctx.MIN_TRACK_FRAMES,
            "gk_outlier_sigma": ctx.GK_OUTLIER_SIGMA,
            "reid": {"enabled": ctx.reid is not None, "model": ctx.REID_MODEL_NAME, "every": ctx.REID_EVERY},
        },
    }
    pkl_path = ctx.OUTPUT_DIR / "tracks" / "tracking_data.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(pkl_data, f, protocol=4)
    print(f"  {pkl_path.name}  (pickle)")

    # Reference JSON (human-readable metadata)
    ref = {
        "team_a_color_hex":  ctx.team_a_color,
        "team_b_color_hex":  ctx.team_b_color,
        "goalkeeper_color_hex": ctx.gk_color,
        "referee_color_hex": ctx.ref_color,
        "role_counts":       dict(ctx.role_counts),
        "reid_enabled":      ctx.reid is not None,
        "cameras":           {str(k): v for k, v in ctx.cam_meta.items()},
        "cluster_centers_cart": ctx.kmeans.cluster_centers_.tolist() if ctx.kmeans is not None else [],
    }
    ref_path = ctx.OUTPUT_DIR / "tracks" / "classification_reference.json"
    with open(ref_path, "w") as f:
        json.dump(ref, f, indent=2)
    print(f"  {ref_path.name}  (JSON)")

    print("\n  ✓ All results saved")
