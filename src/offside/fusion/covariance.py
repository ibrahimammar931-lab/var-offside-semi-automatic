"""Step 2 measurement covariance per detection, auto-calibrated from cross-camera pairs (section B3).
Source: detection-tracking-fusion2d.ipynb cell(s) 40.
"""
from scipy.optimize import least_squares
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import chi2
import itertools
import numpy as np


def _eig_max(G):
    return (G[:, 0] + G[:, 2]) / 2 + np.sqrt(((G[:, 0] - G[:, 2]) / 2) ** 2 + G[:, 1] ** 2)


def measurement_covariance(ctx):
    """Notebook cell 40."""
    ctx.COV_ACTIVE, ctx.COV_SCALE_USED, ctx.COV_SYS_USED = False, ctx.COV_SCALE, ctx.COV_SYS_STD
    ctx.COV_DET = ctx.PREC_DET = None
    _need = ["cov_xx", "cov_xy", "cov_yy"]

    if ctx.USE_COV_FUSION and all(c in ctx.players.columns for c in _need):
        G = ctx.players[_need].to_numpy(float, copy=True)          # own copy: pandas may hand out a read-only view
        fin = np.isfinite(G).all(axis=1)
        ctx.COV_ACTIVE = bool(fin.mean() > 0.5)
        if not ctx.COV_ACTIVE:
            print(f"Only {fin.mean() * 100:.0f}% of detections carry a covariance -> covariance fusion OFF (v6 behaviour)")
    elif ctx.USE_COV_FUSION:
        print("No cov_xx/cov_xy/cov_yy columns -> covariance fusion OFF (v6 behaviour). Create them with the new Step 1 or Step 1b.")
    else:
        print("Covariance fusion disabled by config (USE_COV_FUSION = False)")

    if ctx.COV_ACTIVE:
        G[~fin] = [ctx.KF_MEAS_STD ** 2, 0.0, ctx.KF_MEAS_STD ** 2]                      # rows without covariance: isotropic fallback
        G *= np.minimum(1.0, ctx.COV_MAX_STD ** 2 / np.maximum(_eig_max(G), 1e-12))[:, None]
        trunc = (ctx.players["truncated"] == True).to_numpy()
        rel = (np.where(trunc, ctx.TRUNCATED_WEIGHT, 1.0) * np.clip(ctx.players["confidence"].to_numpy(float) / ctx.COV_CONF_REF, 0.3, 1.0))
        xy = ctx.players[["world_x", "world_y"]].to_numpy(float)

        def build_cov(scale, sys_std):
            C = scale * G
            C[:, 0] += sys_std ** 2; C[:, 2] += sys_std ** 2
            return C / rel[:, None]

        def to_precision(C):
            det = C[:, 0] * C[:, 2] - C[:, 1] ** 2
            return np.stack([C[:, 2] / det, -C[:, 1] / det, C[:, 0] / det], axis=1)

        def cross_camera_pairs(df, ok_rows, max_frames=400, gate=3.0):
            """same body, two cameras, same frame: nearest-neighbour matches of non-truncated detections"""
            frames = np.sort(df["frame_idx"].unique())
            if len(frames) > max_frames:
                frames = frames[np.linspace(0, len(frames) - 1, max_frames).astype(int)]
            sub = df[df["frame_idx"].isin(frames).to_numpy() & ok_rows]
            A, B = [], []
            for f, g in sub.groupby("frame_idx"):
                by_cam = {cid: s for cid, s in g.groupby("camera_id")}
                for ca, cb in itertools.combinations(sorted(by_cam), 2):
                    sa_, sb_ = by_cam[ca], by_cam[cb]
                    Dm = cdist(sa_[["world_x", "world_y"]].to_numpy(float), sb_[["world_x", "world_y"]].to_numpy(float))
                    r, c = linear_sum_assignment(Dm)
                    k = Dm[r, c] < gate
                    A += list(sa_.index[r[k]]); B += list(sb_.index[c[k]])
            return np.array(A, int), np.array(B, int)

        def pair_d2(A, B, scale, sys_std):
            C = build_cov(scale, sys_std)
            Sxx, Sxy, Syy = C[A, 0] + C[B, 0], C[A, 1] + C[B, 1], C[A, 2] + C[B, 2]
            dx, dy = (xy[A] - xy[B]).T
            return (Syy * dx * dx - 2 * Sxy * dx * dy + Sxx * dy * dy) / (Sxx * Syy - Sxy ** 2)

        A, B = cross_camera_pairs(ctx.players, ~trunc)
        target = 2.0 * np.log(2.0)                                                 # median of chi-square(2 dof)
        gate_chi2 = float(chi2.ppf(ctx.COV_GATE_PROB, 2))
        if len(A) >= 300:
            # three bands by predicted pixel-noise size (close / medium / far from the cameras)
            size = (G[A, 0] + G[A, 2]) / rel[A] + (G[B, 0] + G[B, 2]) / rel[B]
            edges = np.quantile(size, [1 / 3, 2 / 3])
            bands = [size <= edges[0], (size > edges[0]) & (size <= edges[1]), size > edges[1]]

            def band_med(sc, sy):
                d2 = pair_d2(A, B, sc, sy)
                return [float(np.median(d2[m])) for m in bands]

            m0 = band_med(ctx.COV_SCALE, ctx.COV_SYS_STD)
            print(f"Covariance calibration from {len(A):,} cross-camera detection pairs. Median Mahalanobis² (ideal {target:.2f}) "
                  f"near / mid / far: {m0[0]:.2f} / {m0[1]:.2f} / {m0[2]:.2f}  at scale {ctx.COV_SCALE}, floor {ctx.COV_SYS_STD} m")
            if ctx.COV_AUTO_CALIBRATE:
                def resid(p):
                    sc, sy = np.exp(p)
                    r = [np.log(max(m, 1e-9) / target) for m in band_med(sc, sy)]
                    return r + [0.05 * (p[0] - np.log(ctx.COV_SCALE)), 0.05 * (p[1] - np.log(ctx.COV_SYS_STD))]   # weak pull to the defaults
                sol = least_squares(resid, x0=[np.log(ctx.COV_SCALE), np.log(ctx.COV_SYS_STD)],
                                    bounds=([np.log(0.05), np.log(0.05)], [np.log(50.0), np.log(1.5)]), diff_step=1e-2)
                ctx.COV_SCALE_USED, ctx.COV_SYS_USED = [float(v) for v in np.exp(sol.x)]
                m1 = band_med(ctx.COV_SCALE_USED, ctx.COV_SYS_USED)
                d2_all = pair_d2(A, B, ctx.COV_SCALE_USED, ctx.COV_SYS_USED)
                print(f"  -> fitted: pixel-noise scale {ctx.COV_SCALE_USED:.2f}, systematic floor {ctx.COV_SYS_USED:.2f} m   "
                      f"(median d² near / mid / far: {m1[0]:.2f} / {m1[1]:.2f} / {m1[2]:.2f};  "
                      f"{(d2_all > gate_chi2).mean() * 100:.1f}% of pairs beyond the {ctx.COV_GATE_PROB:.0%} gate, ideal {100 * (1 - ctx.COV_GATE_PROB):.0f}%)")
                if ctx.COV_SCALE_USED > 8 or ctx.COV_SCALE_USED < 0.15 or ctx.COV_SYS_USED > 1.2:
                    print("  ⚠ calibrated values are extreme: check the calibrations, camera synchronisation and COV_PIX_SIGMA in Step 1")
        else:
            print(f"Only {len(A)} cross-camera pairs -> cannot calibrate, using COV_SCALE = {ctx.COV_SCALE}, COV_SYS_STD = {ctx.COV_SYS_STD} m")

        ctx.COV_DET = build_cov(ctx.COV_SCALE_USED, ctx.COV_SYS_USED)
        ctx.PREC_DET = to_precision(ctx.COV_DET)
        sd = np.sqrt(np.maximum(_eig_max(ctx.COV_DET), 0))
        print(f"Per-detection position std (major axis): median {np.median(sd):.2f} m | 5-95%: {np.percentile(sd, 5):.2f} … {np.percentile(sd, 95):.2f} m")
