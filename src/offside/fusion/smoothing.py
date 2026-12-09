"""Step 2 player trajectory smoothing: per-UID Kalman + RTS (section I).
Source: detection-tracking-fusion2d.ipynb cell(s) 58.
"""
from scipy.signal import savgol_filter
from scipy.stats import chi2
import numpy as np
import pandas as pd
from ..common.context import NB_DEFAULT


def smooth_segments(ctx, df, key="uid", win=NB_DEFAULT, order=NB_DEFAULT):
    """Savitzky-Golay per CONTIGUOUS segment (v3 smoothed across holes as if frames were consecutive)."""
    if win is NB_DEFAULT: win = ctx.SMOOTHING_WINDOW
    if order is NB_DEFAULT: order = ctx.SMOOTHING_ORDER
    df = df.sort_values([key, "frame_idx"]).reset_index(drop=True)
    df["world_x_smooth"], df["world_y_smooth"] = df["world_x"], df["world_y"]
    seg = ((df["frame_idx"].diff() != 1) | (df[key] != df[key].shift())).cumsum()
    for _, idx in df.groupby(seg).groups.items():
        n = len(idx)
        w = win if n >= win else (n if n % 2 == 1 else n - 1)
        if w <= order:
            continue
        df.loc[idx, "world_x_smooth"] = savgol_filter(df.loc[idx, "world_x"].values, w, order)
        df.loc[idx, "world_y_smooth"] = savgol_filter(df.loc[idx, "world_y"].values, w, order)
    return df


def _rts_segment(ctx, f, Z, R, has, accel_std, out_chi2):
    """Constant-velocity KF + RTS smoother on one contiguous-ish segment.
    f (n,) frame numbers · Z (n,2) positions · R (n,2,2) measurement covariances · has (n,) bool = real measurement."""
    n = len(f)
    q = accel_std ** 2
    I4 = np.eye(4); H = np.hstack([np.eye(2), np.zeros((2, 2))])
    xf = np.zeros((n, 4)); Pf = np.zeros((n, 4, 4)); xp = np.zeros((n, 4)); Pp = np.zeros((n, 4, 4)); Fs = np.zeros((n, 4, 4))
    i0 = int(np.argmax(has))
    x = np.array([Z[i0, 0], Z[i0, 1], 0.0, 0.0]); P = np.diag([R[i0, 0, 0], R[i0, 1, 1], 9.0, 9.0])
    n_out = 0
    for i in range(n):
        dt = 0.0 if i == 0 else (f[i] - f[i - 1]) / ctx.FPS
        F = np.eye(4); F[0, 2] = F[1, 3] = dt
        Q = np.zeros((4, 4))
        Q[0, 0] = Q[1, 1] = q * dt ** 4 / 4.0
        Q[0, 2] = Q[2, 0] = Q[1, 3] = Q[3, 1] = q * dt ** 3 / 2.0
        Q[2, 2] = Q[3, 3] = q * dt ** 2
        if i > 0:
            x = F @ x; P = F @ P @ F.T + Q
        Fs[i], xp[i], Pp[i] = F, x, P
        if has[i]:
            Ri = R[i]
            S = P[:2, :2] + Ri
            nu = Z[i] - x[:2]
            d2 = float(nu @ np.linalg.solve(S, nu))
            if d2 > out_chi2:                         # robust: inflate R so a one-frame jump cannot yank the dot
                Ri = Ri * (d2 / out_chi2); S = P[:2, :2] + Ri; n_out += 1
            K = P[:, :2] @ np.linalg.inv(S)
            x = x + K @ nu
            IKH = I4 - K @ H
            P = IKH @ P @ IKH.T + K @ Ri @ K.T
        xf[i], Pf[i] = x, P
    xs = xf.copy(); Ps = Pf.copy()
    for i in range(n - 2, -1, -1):                     # RTS backward pass
        G = Pf[i] @ Fs[i + 1].T @ np.linalg.inv(Pp[i + 1])
        xs[i] = xf[i] + G @ (xs[i + 1] - xp[i + 1])
        Ps[i] = Pf[i] + G @ (Ps[i + 1] - Pp[i + 1]) @ G.T
    return xs, n_out


def rts_smooth_players(ctx, df, key="uid"):
    df = df.sort_values([key, "frame_idx"]).reset_index(drop=True)
    N = len(df)
    Z = df[["world_x", "world_y"]].to_numpy(float)
    has = np.isfinite(Z).all(axis=1)
    if "interpolated" in df.columns:
        has &= ~df["interpolated"].fillna(False).to_numpy(bool)
    fb = ctx.KF_MEAS_STD ** 2 / np.maximum(df["n_cams"].fillna(1).to_numpy(float), 1.0) if "n_cams" in df.columns \
         else np.full(N, ctx.KF_MEAS_STD ** 2)
    if {"meas_cxx", "meas_cxy", "meas_cyy"} <= set(df.columns):
        cxx, cxy, cyy = (df[c].to_numpy(float) for c in ("meas_cxx", "meas_cxy", "meas_cyy"))
        bad = ~(np.isfinite(cxx) & np.isfinite(cyy) & np.isfinite(cxy) & (cxx > 0) & (cyy > 0) & (cxx * cyy - cxy ** 2 > 0))
        cxx, cxy, cyy = np.where(bad, fb, cxx), np.where(bad, 0.0, cxy), np.where(bad, fb, cyy)
    else:
        cxx, cxy, cyy = fb, np.zeros(N), fb
    R = np.stack([np.stack([cxx, cxy], -1), np.stack([cxy, cyy], -1)], -2) * ctx.PLAYER_SMOOTH_R_SCALE
    R = R + np.eye(2)[None] * ctx.PLAYER_SMOOTH_MIN_STD ** 2
    out_chi2 = float(chi2.ppf(ctx.PLAYER_SMOOTH_OUTLIER_P, df=2))

    S = np.full((N, 4), np.nan)
    fr = df["frame_idx"].to_numpy(int); keys = df[key].to_numpy()
    new_seg = np.r_[True, (keys[1:] != keys[:-1]) | (np.diff(fr) > ctx.PLAYER_SMOOTH_MAX_GAP + 1)]
    starts = np.flatnonzero(new_seg); ends = np.r_[starts[1:], N]
    n_out = 0
    for a, b in zip(starts, ends):
        if not has[a:b].any():
            continue
        xs, k = _rts_segment(ctx, fr[a:b], np.nan_to_num(Z[a:b]), R[a:b], has[a:b], ctx.PLAYER_SMOOTH_ACCEL_STD, out_chi2)
        S[a:b] = xs; n_out += k
    df["world_x_smooth"], df["world_y_smooth"] = S[:, 0], S[:, 1]
    df["vx"], df["vy"] = S[:, 2], S[:, 3]
    df["speed_ms"] = np.hypot(S[:, 2], S[:, 3])
    return df, n_out


def jitter_report(df, xcol, ycol, label):
    """Mean |second difference| of position (m/frame²) on consecutive frames: the 'shaking' a viewer sees."""
    d = df.sort_values(["uid", "frame_idx"])
    ok = (d["uid"].shift(1) == d["uid"]) & (d["uid"].shift(-1) == d["uid"]) & \
         (d["frame_idx"].diff() == 1) & (d["frame_idx"].diff(-1) == -1)
    ax_ = d[xcol].shift(-1) - 2 * d[xcol] + d[xcol].shift(1)
    ay_ = d[ycol].shift(-1) - 2 * d[ycol] + d[ycol].shift(1)
    j = np.hypot(ax_, ay_)[ok]
    print(f"  jitter {label:10s}: mean {100 * j.mean():5.1f} cm/frame²   p95 {100 * j.quantile(0.95):5.1f}")
    return j.mean()


def smooth_players(ctx):
    """Notebook cell 58."""


    if ctx.PLAYER_RTS_SMOOTH:
        ctx.fused_smooth, _n_out = rts_smooth_players(ctx, ctx.fused_df, "uid")
        print(f"Player smoothing: Kalman + RTS (accel std {ctx.PLAYER_SMOOTH_ACCEL_STD} m/s²) | down-weighted outlier frames: {_n_out:,}")
        _real = ctx.fused_smooth[~ctx.fused_smooth.get("interpolated", pd.Series(False, index=ctx.fused_smooth.index)).fillna(False).astype(bool)]
        _dev = np.hypot(_real["world_x_smooth"] - _real["world_x"], _real["world_y_smooth"] - _real["world_y"])
        print(f"  smoothed vs raw position: median {_dev.median():.2f} m, p95 {_dev.quantile(0.95):.2f} m   "
              f"| speed p99 {ctx.fused_smooth['speed_ms'].quantile(0.99):.1f} m/s, max {ctx.fused_smooth['speed_ms'].max():.1f} m/s")
        jitter_report(ctx.fused_smooth, "world_x", "world_y", "raw")
        jitter_report(ctx.fused_smooth, "world_x_smooth", "world_y_smooth", "smoothed")
    else:
        ctx.fused_smooth = smooth_segments(ctx, ctx.fused_df, "uid")
    if ctx.BALL_V2_DONE:
        ctx.ball_full = ctx.ball_full.sort_values("frame_idx").reset_index(drop=True)      # already smoothed in section H (Kalman + RTS)
    else:
        ctx.ball_full = smooth_segments(ctx, ctx.ball_full, "uid")
    print(f"Smoothing complete ✓ ({ctx.fused_smooth['uid'].nunique()} players smoothed, {len(ctx.ball_full)} ball frames)")
