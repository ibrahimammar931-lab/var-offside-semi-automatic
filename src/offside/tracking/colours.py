"""Step 1 jersey colour classification and output dataframes (STEP 13-14).
Source: detection-tracking-fusion2d.ipynb cell(s) 19, 20.
"""
from collections import Counter
from sklearn.cluster import KMeans
import numpy as np
import pandas as pd
from .helpers import cart_to_hex, hsv_mean_to_hex, hsv_to_cart, hsv_to_lab


def classify_jersey_colours(ctx):
    """Notebook cell 19."""
    # ╔══════════════════════════════════════════════════════════════════╗
    # ║  STEP 13  ·  GLOBAL JERSEY COLOUR CLASSIFICATION                 ║
    # ╚══════════════════════════════════════════════════════════════════╝

    #
    # Strategy:
    #   1. Aggregate per-track colour features across ALL cameras
    #   2. Identify referees via red-pixel ratio
    #   3. K-means k=2 on the rest → two main teams
    #   4. Outlier detection (distance from cluster centre) → goalkeepers

    print("\n── Jersey Colour Classification ──\n")

    # Step 1: build per-track average features
    ctx.track_info = {}   # (cam_id, track_id) → {cart_feat, avg_hsv, avg_red, n_samples}

    for cid, cam in ctx.all_cam.items():
        for tid, samples in cam["color_data"].items():
            if len(samples) == 0:
                continue
            n_frames = cam["track_frame_count"].get(tid, len(samples))
            # relaxed filter: accept tracks with at least 1 clean sample
            if tid >= 0 and n_frames < ctx.MIN_TRACK_FRAMES and len(samples) < 2:
                continue

            # (1) prefer clean samples; fall back to all samples for tracks that are (almost) never seen clean
            clean = [s for s in samples if s.get("clean", True)]
            used  = clean if len(clean) >= ctx.COLOR_MIN_CLEAN else samples
            hsvs = np.array([s["hsv"] for s in used])
            reds = np.array([s["red_ratio"] for s in used])

            # circular mean for hue
            rads = hsvs[:, 0] * np.pi / 90.0
            avg_h = (np.arctan2(np.mean(np.sin(rads)), np.mean(np.cos(rads))) * 90.0 / np.pi) % 180
            avg_s = float(np.median(hsvs[:, 1]))
            avg_v = float(np.median(hsvs[:, 2]))
            avg_red = float(np.mean(reds))

            avg_hsv = np.array([avg_h, avg_s, avg_v])
            cart    = hsv_to_cart(avg_hsv)

            # (2) Lab per sample, median per track (robust to the odd bad crop), lightness down-weighted
            if ctx.COLOR_FEATURE == "lab":
                lab  = np.median(np.array([hsv_to_lab(h_) for h_ in hsvs]), axis=0)
                feat = np.array([ctx.COLOR_L_WEIGHT * lab[0], lab[1], lab[2]])
            else:
                feat = cart
            ctx.track_info[(cid, tid)] = dict(
                cart=cart, feat=feat, hsv=avg_hsv, red_ratio=avg_red,
                n_samples=len(used), n_samples_all=len(samples), n_clean=len(clean), n_frames=n_frames,
            )

    # drop tracks that are mostly off the pitch (spectators, coaches, ball boys)
    ctx.off_pitch_keys = {k for k in ctx.track_info if ctx.track_on_pitch.get(k, 1.0) < ctx.MIN_ON_PITCH_FRAC}
    for k in ctx.off_pitch_keys:
        ctx.track_info.pop(k)
    print(f"  Tracks with colour info: {len(ctx.track_info)}   (excluded off-pitch: {len(ctx.off_pitch_keys)})")
    if ctx.track_info:
        _fb = sum(1 for v in ctx.track_info.values() if v["n_clean"] < ctx.COLOR_MIN_CLEAN)
        _ns = sum(v["n_samples_all"] for v in ctx.track_info.values()); _nc = sum(v["n_clean"] for v in ctx.track_info.values())
        print(f"  Clean colour samples:    {_nc:,}/{_ns:,} ({100 * _nc / max(_ns, 1):.0f}%)   "
              f"tracks using the all-samples fallback: {_fb}")

    # Step 2: separate referees
    referees     = {}
    non_referees = {}
    for key, info in ctx.track_info.items():
        h, s, v = info["hsv"]
        is_red_hue = any(lo <= h <= hi for lo, hi in ctx.RED_HUE_RANGES) and s > ctx.RED_SAT_MIN
        if is_red_hue and info["red_ratio"] > ctx.RED_RATIO_THRESH:
            referees[key] = info
        else:
            non_referees[key] = info

    print(f"  Referees detected:       {len(referees)}")
    print(f"  Non-referee tracks:      {len(non_referees)}")

    # Step 3: K-means k=2 on non-referees → two main teams
    nr_keys = list(non_referees.keys())
    ctx.classifications = {}   # (cam_id, track_id) → role string

    # — assign referees first
    for key in referees:
        ctx.classifications[key] = "referee"

    ctx.kmeans = None
    if len(nr_keys) >= 2:
        nr_feats = np.array([non_referees[k]["feat"] for k in nr_keys], np.float64)

        # (2) per-camera normalisation: every camera is re-centred on the global median, so a camera that is brighter,
        #     darker or has a colour cast does not form its own cluster (K-means must split by kit, not by camera).
        #     Shift only, no per-axis rescaling: rescaling would blow up axes that carry little signal (noise wins).
        if ctx.COLOR_CAM_NORM:
            _cams = np.array([k[0] for k in nr_keys])
            g_med = np.median(nr_feats, axis=0)
            normed = nr_feats.copy()
            for c in np.unique(_cams):
                m = _cams == c
                med = np.median(nr_feats[m], axis=0) if m.sum() >= ctx.COLOR_CAM_NORM_MIN else g_med
                normed[m] = nr_feats[m] - med + g_med
                print(f"    cam{c}: {int(m.sum()):3d} tracks  median feature {np.round(med, 1)}"
                      + ("" if m.sum() >= ctx.COLOR_CAM_NORM_MIN else "  (too few → global stats)"))
            nr_feats = normed
        ctx.kmeans = KMeans(n_clusters=2, n_init=20, max_iter=300, random_state=42)
        labels = ctx.kmeans.fit_predict(nr_feats)

        # Step 4: identify goalkeepers as outliers
        distances = np.min(ctx.kmeans.transform(nr_feats), axis=1)   # dist to nearest centre
        per_cluster_stats = {}
        for cl in [0, 1]:
            mask = labels == cl
            d_cl = distances[mask]
            per_cluster_stats[cl] = dict(
                mean=float(np.mean(d_cl)) if len(d_cl) > 0 else 0.0,
                std=float(np.std(d_cl)) if len(d_cl) > 0 else 1.0,
                count=int(mask.sum()),
            )

        # — teams & goalkeepers
        team_counts = Counter()
        for i, key in enumerate(nr_keys):
            cl = int(labels[i])
            dist = distances[i]
            stats = per_cluster_stats[cl]
            threshold = stats["mean"] + ctx.GK_OUTLIER_SIGMA * stats["std"]

            if dist > threshold:
                ctx.classifications[key] = "goalkeeper"
            else:
                role = "team_a" if cl == 0 else "team_b"
                ctx.classifications[key] = role
                team_counts[role] += 1

        # Sort teams so team_a is the larger group for consistency
        if team_counts.get("team_a", 0) < team_counts.get("team_b", 0):
            for key in list(ctx.classifications.keys()):
                if ctx.classifications[key] == "team_a":
                    ctx.classifications[key] = "team_b"
                elif ctx.classifications[key] == "team_b":
                    ctx.classifications[key] = "team_a"
            ctx.kmeans.cluster_centers_ = ctx.kmeans.cluster_centers_[::-1]
            team_counts = Counter({
                "team_a": team_counts["team_b"],
                "team_b": team_counts["team_a"],
            })

        # display colours from the members' real HSV (cluster centres are in the normalised feature space)
        _ta = [ctx.track_info[k]["hsv"] for k, r in ctx.classifications.items() if r == "team_a"]
        _tb = [ctx.track_info[k]["hsv"] for k, r in ctx.classifications.items() if r == "team_b"]
        ctx.team_a_color = hsv_mean_to_hex(_ta) if _ta else "#2563EB"
        ctx.team_b_color = hsv_mean_to_hex(_tb) if _tb else "#EAB308"
        try:
            from sklearn.metrics import silhouette_score
            print(f"  Team split silhouette:   {silhouette_score(nr_feats, labels):.3f}   (higher = cleaner split; < 0.3 is weak)")
        except Exception:
            pass
    elif len(nr_keys) == 1:
        ctx.classifications[nr_keys[0]] = "team_a"
        ctx.team_a_color = cart_to_hex(non_referees[nr_keys[0]]["cart"])
        ctx.team_b_color = "#EAB308"
    else:
        print("⚠ No non-referee tracks available for clustering.")
        ctx.team_a_color = "#2563EB"
        ctx.team_b_color = "#EAB308"
    ref_hsv = np.mean([r["hsv"] for r in referees.values()], axis=0) if referees else np.array([0,200,200])
    ctx.ref_color = cart_to_hex(hsv_to_cart(ref_hsv))
    gk_keys = [k for k, v in ctx.classifications.items() if v == "goalkeeper"]
    if gk_keys:
        gk_hsv = np.mean([ctx.track_info[k]["hsv"] for k in gk_keys], axis=0)
        ctx.gk_color = cart_to_hex(hsv_to_cart(gk_hsv))
    else:
        ctx.gk_color = "#a855f7"

    print(f"\n  Classification summary:")
    ctx.role_counts = Counter(ctx.classifications.values())
    for role in ["team_a", "team_b", "goalkeeper", "referee"]:
        print(f"    {role:12s}: {ctx.role_counts.get(role, 0):3d} tracks")
    print(f"\n  Reference colours:")
    print(f"    Team A:      {ctx.team_a_color}")
    print(f"    Team B:      {ctx.team_b_color}")
    print(f"    Goalkeeper:  {ctx.gk_color}")
    print(f"    Referee:     {ctx.ref_color}")


def build_dataframes(ctx):
    """Notebook cell 20."""
    # ╔══════════════════════════════════════════════════════════════════╗
    # ║  STEP 14  ·  APPLY CLASSIFICATIONS & BUILD DATAFRAMES            ║
    # ╚══════════════════════════════════════════════════════════════════╝

    print("\n── Building output DataFrames ──\n")

    ctx.all_dfs = {}

    for cid, cam in ctx.all_cam.items():
        rows = []
        for det in cam["detections"]:
            tid  = det["track_id"]
            key  = (cid, tid)

            if det["det_type"] == "ball":
                role = "ball"
            elif not det.get("on_pitch", True) or key in ctx.off_pitch_keys:
                role = "off_pitch"
            elif key in ctx.classifications:
                role = ctx.classifications[key]
            else:
                role = "unknown"

            rows.append(dict(
                camera_id  = cid,
                frame_idx  = det["frame_idx"],
                track_id   = tid,
                role       = role,
                x1         = round(det["x1"], 1),
                y1         = round(det["y1"], 1),
                x2         = round(det["x2"], 1),
                y2         = round(det["y2"], 1),
                cx         = round(det["cx"], 1),
                cy         = round(det["cy"], 1),
                foot_x     = round(det["foot_x"], 1),
                foot_y     = round(det["foot_y"], 1),
                confidence = round(det["confidence"], 4),
                truncated  = det.get("truncated", False),
                on_pitch   = det.get("on_pitch", True),
                world_x    = round(det["world_x"], 3),
                world_y    = round(det["world_y"], 3),
                world_z    = round(det["world_z"], 3),
                cov_xx     = round(det["cov_xx"], 6), cov_xy = round(det["cov_xy"], 6), cov_yy = round(det["cov_yy"], 6),   # ground-position covariance
                ray_ox     = det["ray_ox"], ray_oy = det["ray_oy"], ray_oz = det["ray_oz"],
                ray_dx     = det["ray_dx"], ray_dy = det["ray_dy"], ray_dz = det["ray_dz"],
                time_s     = round((det["frame_idx"] + ctx.FRAME_OFFSETS.get(cid, 0)) / cam["fps"], 4),
                emb_idx    = int(det.get("emb_idx", -1)),     # row in cam{cid}_embeddings.npy (-1 = none)
                ball_rank  = int(det.get("ball_rank", -1)),   # ball v3: 0 = best candidate of that frame, -1 = not a ball row
            ))

        df = pd.DataFrame(rows)
        ctx.all_dfs[cid] = df
        print(f"  cam{cid}: {len(df):>7,} rows  |  "
              f"players={len(df[df.role.isin(['team_a','team_b','goalkeeper','referee'])])}"
              f"  ball={len(df[df.role=='ball'])}")

    # Combined DataFrame (all cameras)
    ctx.combined_df = pd.concat(ctx.all_dfs.values(), ignore_index=True)
    print(f"\n  Combined: {len(ctx.combined_df):,} rows")
