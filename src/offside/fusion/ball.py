"""Step 2 ball trajectory: multi-camera 3D fusion, ballistic fill, Kalman + RTS, candidate selection passes (section H).
Source: detection-tracking-fusion2d.ipynb cell(s) 53, 54, 55, 56.
"""
from pathlib import Path
import itertools
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ..common.plotting import show


# ═══ BALL CORE: ported from ball_position_two_cameras_v2_3dcalib and generalised to N cameras ═══
# v4 (ball_v4): ballistic_fill() — airborne frames seen by ONE camera get a gravity fit instead of the ground plane
def ball_box_masks(ctx, x1, y1, x2, y2):
    """v2 false-positive filter: size + aspect ratio. Returns (strict, relaxed) boolean masks.
    strict  = a normal ball box;  relaxed = slightly oversized but still ball-shaped (kept, trusted less)."""
    w = np.asarray(x2, float) - np.asarray(x1, float)
    h = np.asarray(y2, float) - np.asarray(y1, float)
    ar = w / (h + 1e-6)
    ar_ok = (ar >= ctx.BALL_MIN_AR) & (ar <= ctx.BALL_MAX_AR)
    big = ctx.BALL_MAX_PX * ctx.BALL_RELAX
    strict = (w >= ctx.BALL_MIN_PX) & (h >= ctx.BALL_MIN_PX) & (w <= ctx.BALL_MAX_PX) & (h <= ctx.BALL_MAX_PX) & ar_ok
    relaxed = ~strict & (w >= ctx.BALL_MIN_PX) & (h >= ctx.BALL_MIN_PX) & (w <= big) & (h <= big) & ar_ok
    return strict, relaxed


def _ray_lsq(O, D, w):
    """Weighted least-squares intersection of rays. Returns (X, per-ray distances, all-in-front)."""
    A = np.zeros((3, 3)); b = np.zeros(3)
    for o, d, wi in zip(O, D, w):
        M = wi * (np.eye(3) - np.outer(d, d))
        A += M; b += M @ o
    try:
        X = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None, None, False
    per = np.array([np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (X - o)) for o, d in zip(O, D)])
    front = bool(all((X - o) @ d > 0 for o, d in zip(O, D)))
    return X, per, front


def triangulate_ball(ctx, c, min_conf=None):
    """Per synchronised frame: the largest set of cameras whose rays meet (all rays within BALL_TRI_MAX_RESID_M of the point).
    Rays are weighted 1/range² (a far camera's pixel is worth more metres).  Returns DataFrame sf, X, Y, Z, resid, n_cams, cams."""
    need = ["ray_ox", "ray_oy", "ray_oz", "ray_dx", "ray_dy", "ray_dz"]
    out = []
    for sf, g in c[c["conf"] >= (ctx.BALL_TRI_MIN_CONF if min_conf is None else min_conf)].groupby("sf", sort=True):
        if len(g) < 2:
            continue
        O = g[need[:3]].to_numpy(float); D = g[need[3:]].to_numpy(float)
        w = 1.0 / np.maximum(g["rng"].to_numpy(float), 1.0) ** 2 if ctx.BALL_RANGE_WEIGHT else np.ones(len(g))
        w = w / w.max()
        cams = g["camera_id"].to_numpy()
        best = None
        for n in range(len(g), 1, -1):                 # prefer more cameras, drop outliers if necessary
            cands = []
            for sub in itertools.combinations(range(len(g)), n):
                s = list(sub)
                X, per, front = _ray_lsq(O[s], D[s], w[s])
                if X is None or not front or not (ctx.BALL_TRI_Z_RANGE[0] <= X[2] <= ctx.BALL_TRI_Z_RANGE[1]):
                    continue
                if per.max() > ctx.BALL_TRI_MAX_RESID_M:
                    continue
                cands.append((float(per.mean()), s, X))
            if cands:
                best = min(cands, key=lambda t: t[0]); break
        if best is not None:
            r, s, X = best
            out.append(dict(sf=int(sf), X=X[0], Y=X[1], Z=X[2], resid=r, n_cams=len(s),
                            cams=",".join(str(int(cams[i])) for i in s)))
    return pd.DataFrame(out, columns=["sf", "X", "Y", "Z", "resid", "n_cams", "cams"])


def fill_short_gaps(v, max_gap):
    """Linear interpolation across NaN runs of at most max_gap samples that have a valid value on BOTH sides."""
    v = np.asarray(v, float); out = v.copy(); n = len(v); i = 0
    while i < n:
        if np.isnan(v[i]):
            j = i
            while j < n and np.isnan(v[j]):
                j += 1
            if i > 0 and j < n and (j - i) <= max_gap:
                out[i:j] = np.interp(np.arange(i, j), [i - 1, j], [v[i - 1], v[j]])
            i = j
        else:
            i += 1
    return out


def long_gap_mask(has, max_gap):
    mask = np.zeros(len(has), bool); i = 0
    while i < len(has):
        if not has[i]:
            j = i
            while j < len(has) and not has[j]:
                j += 1
            if j - i > max_gap:
                mask[i:j] = True
            i = j
        else:
            i += 1
    return mask


def _consensus(P, conf, gate):
    """Which camera positions agree. 2 cams: if further apart than `gate`, keep the more confident one (v2).
    >=3 cams: drop those further than `gate` from the median."""
    n = len(P); keep = np.ones(n, bool)
    if n == 1 or gate is None:
        return keep
    if n == 2:
        if np.hypot(*(P[0] - P[1])) > gate:
            keep[1 if conf[0] >= conf[1] else 0] = False
        return keep
    d = np.hypot(*(P - np.median(P, axis=0)).T)
    keep = d <= gate
    if not keep.any():
        keep[np.argmin(d)] = True
    return keep


def kalman_rts(z, R, dt, sigma_a, trust=None, gate_chi2=13.8, init_trust=3.0, reinit_trust=4.0, v_max=40.0, buf_frames=15):
    """Constant-velocity Kalman filter + RTS smoother (from v2) with a per-frame 2x2 measurement covariance R (N,2,2).

    Differences from v2 (which started on the first detection and restarted after 5 rejections IN A ROW):
      * a track starts only when measurements that are mutually reachable (<= v_max m/s) add up to `init_trust`
        (multi-camera / 3D measurement = 2, single camera = 1)  ->  a lone false positive can no longer capture the filter;
      * measurements failing the chi-square gate are false-positive candidates; when rejected ones that are consistent with
        each other add up to `reinit_trust` the filter restarts at the EARLIEST of them and replays them  ->  recovers from a
        wrong lock within a few frames, and random false positives (never mutually consistent) are still ignored.
    trust[k] = 2 for multi-camera / 3D measurements, 1 for single-camera."""
    N = len(z)
    trust = np.ones(N) if trust is None else np.asarray(trust, float)
    F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    q = np.array([[dt**4/4, 0, dt**3/2, 0], [0, dt**4/4, 0, dt**3/2], [dt**3/2, 0, dt**2, 0], [0, dt**3/2, 0, dt**2]])
    Q = sigma_a ** 2 * q
    Hm = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
    x_f = np.full((N, 4), np.nan); P_f = np.zeros((N, 4, 4))
    x_p = np.full((N, 4), np.nan); P_p = np.zeros((N, 4, 4))
    reset = np.zeros(N, bool); rejected = np.zeros(N, bool)
    x = None; P = None; buf = []; last_trigger = -1

    def init(zk, Rk):
        return np.array([zk[0], zk[1], 0, 0], float), np.diag([Rk[0, 0], Rk[1, 1], 100., 100.])

    def consistent_set(k):
        out = []
        for b in buf:
            if np.hypot(*(z[b] - z[k])) <= v_max * abs(k - b) * dt + 2 * np.sqrt(R[k][0, 0]):
                out.append(b)
        return out

    k = 0
    while k < N:
        has = not np.isnan(z[k, 0])
        if x is None:                                   # no track yet: wait for mutually consistent measurements
            if has:
                buf = [b for b in buf if k - b <= buf_frames] + [k]
                S = consistent_set(k)
                if k > last_trigger and trust[S].sum() >= init_trust:
                    j = min(S); last_trigger = k
                    x, P = init(z[j], R[j]); reset[j] = True; x_f[j], P_f[j] = x, P; x_p[j], P_p[j] = x, P
                    buf = []; k = j + 1
                    continue
            k += 1
            continue
        x = F @ x; P = F @ P @ F.T + Q
        x_p[k], P_p[k] = x, P
        if has:
            S_ = Hm @ P @ Hm.T + R[k]
            innov = z[k] - Hm @ x
            d2 = innov @ np.linalg.solve(S_, innov)
            if d2 <= gate_chi2:
                K = P @ Hm.T @ np.linalg.inv(S_)
                x = x + K @ innov; P = (np.eye(4) - K @ Hm) @ P; buf = []
            else:
                rejected[k] = True
                buf = [b for b in buf if k - b <= buf_frames] + [k]
                S = consistent_set(k)
                if k > last_trigger and trust[S].sum() >= reinit_trust:
                    j = min(S); last_trigger = k
                    rejected[j:k + 1] = False; reset[j + 1:k + 1] = False
                    x, P = init(z[j], R[j]); reset[j] = True; x_f[j], P_f[j] = x, P; x_p[j], P_p[j] = x, P
                    buf = []; k = j + 1
                    continue
        x_f[k], P_f[k] = x, P
        k += 1
    x_s = x_f.copy(); valid = ~np.isnan(x_f[:, 0])
    for k in range(N - 2, -1, -1):
        if reset[k + 1] or not valid[k] or not valid[k + 1]:
            continue
        C = P_f[k] @ F.T @ np.linalg.inv(P_p[k + 1])
        x_s[k] = x_f[k] + C @ (x_s[k + 1] - x_p[k + 1])
    return x_s[:, :2], x_s[:, 2:], rejected


def ballistic_fill(ctx, cand, f0, N, Z_tri, Z_med, X_tri, Y_tri):
    """Ball v4: fills the frames WITHOUT a triangulation that sit next to an airborne stretch (ball above one camera's image,
    or seen by one camera only) with a gravity curve fitted to the RAYS of every camera detection around them.
    Without this, such frames further than BALL_HEIGHT_INTERP_MAX from a triangulation were put on the ground plane, and the
    ball shot away from the camera that still saw it (10-25 m for a 4 m high pass seen by an opposite camera pair).
    Each gap is fitted locally with up to BALL_BALLISTIC_CONTEXT triangulated frames on each side, shrinking that context
    until the curve fits (a kick, header or a ball held for a throw-in just outside the gap then no longer spoils it).
    Returns per-frame Xb, Yb, Zb (NaN where not filled) and a list of (k_first, k_last, median residual mrad)."""
    from scipy.optimize import least_squares
    Xb = np.full(N, np.nan); Yb = np.full(N, np.nan); Zb = np.full(N, np.nan); flights = []
    if not ctx.BALL_BALLISTIC or len(cand) == 0:
        return Xb, Yb, Zb, flights
    dt, g = 1.0 / ctx.FPS, ctx.BALL_GRAVITY
    has_tri = np.isfinite(Z_tri)
    airz = np.where(np.isfinite(Z_med), Z_med, Z_tri)
    k_all = cand["k"].to_numpy(int)
    O = cand[["ray_ox", "ray_oy", "ray_oz"]].to_numpy(float); D = cand[["ray_dx", "ray_dy", "ray_dz"]].to_numpy(float)
    D = D / np.linalg.norm(D, axis=1, keepdims=True)
    has_det = np.zeros(N, bool); has_det[k_all] = True

    def pos(p, tt):
        return np.c_[p[0] + p[1] * tt, p[2] + p[3] * tt, p[4] + p[5] * tt - 0.5 * g * tt * tt]

    def fit(ks, t0):
        sel = np.isin(k_all, ks)
        if sel.sum() < ctx.BALL_BALLISTIC_MIN_OBS:
            return None
        kk, o, d = k_all[sel], O[sel], D[sel]
        t = (kk - t0) * dt

        def res(p):                                     # angle between each camera ray and the curve point, in mrad
            v = pos(p, t) - o
            r = np.linalg.norm(v, axis=1)
            perp = v - (v * d).sum(axis=1, keepdims=True) * d
            return 1000.0 * np.linalg.norm(perp, axis=1) / np.maximum(r, 1.0)

        tri_k = ks[has_tri[ks]]
        tt = (tri_k - t0) * dt
        A = np.c_[np.ones_like(tt), tt] if len(tri_k) >= 2 else np.ones((len(tri_k), 1))
        def lin(v):
            c = np.linalg.lstsq(A, v, rcond=None)[0]
            return [c[0], c[1] if len(c) > 1 else 0.0]
        p0 = lin(X_tri[tri_k]) + lin(Y_tri[tri_k]) + lin(Z_tri[tri_k] + 0.5 * g * tt * tt)
        s = least_squares(res, p0, loss="soft_l1", f_scale=ctx.BALL_BALLISTIC_FSCALE_MRAD)
        return s.x, float(np.median(res(s.x)))

    def fill_gap(g0, g1, L, R):
        l_air = len(L) >= 3 and np.median(airz[L[:3]]) > ctx.BALL_AIR_MIN_M
        r_air = len(R) >= 3 and np.median(airz[R[:3]]) > ctx.BALL_AIR_MIN_M
        if not (l_air or r_air) or not has_det[g0:g1 + 1].any():
            return                                      # ball on the ground on both sides: the ground plane is right
        if not l_air: L = []                            # a ground-side context would bend the curve onto the ground
        if not r_air: R = []
        best = None
        # context sizes to try, largest first; a one-sided fit (extrapolation) needs a longer context
        sizes = sorted({(wl, wr) for wl in (ctx.BALL_BALLISTIC_CONTEXT, 8, 5, 3, 0) for wr in (ctx.BALL_BALLISTIC_CONTEXT, 8, 5, 3, 0)
                        if wl <= len(L) and wr <= len(R) and (min(wl, wr) >= 3 or max(wl, wr) >= ctx.BALL_BALLISTIC_MIN_ONE_SIDED)},
                       key=lambda w: -(w[0] + w[1]))
        for wl, wr in sizes:
            if best is not None and wl + wr < best[0]:
                break
            ks = np.array(sorted(L[:wl] + list(range(g0, g1 + 1)) + R[:wr]))
            out = fit(ks, g0)
            if out is not None and out[1] <= ctx.BALL_BALLISTIC_MAX_MRAD and (best is None or out[1] < best[2]):
                best = (wl + wr, out[0], out[1])
        if best is None:
            return
        idx = np.arange(g0, g1 + 1)
        P = pos(best[1], (idx - g0) * dt)
        ok = (P[:, 2] >= ctx.BALL_H_M - 0.05) & (P[:, 2] <= ctx.BALL_TRI_Z_RANGE[1])   # before take-off / after landing: ground plane
        if l_air and not r_air and not ok.all():        # one-sided: stop at the first landing, do not jump over the ground
            ok &= np.cumprod(ok).astype(bool)
        if r_air and not l_air and not ok.all():
            ok &= np.cumprod(ok[::-1])[::-1].astype(bool)
        Xb[idx[ok]], Yb[idx[ok]], Zb[idx[ok]] = P[ok, 0], P[ok, 1], np.maximum(P[ok, 2], ctx.BALL_H_M)
        if ok.any():
            flights.append((int(idx[ok].min()), int(idx[ok].max()), best[2]))

    # gaps = runs of frames without a triangulation
    k = 0
    while k < N:
        if has_tri[k]:
            k += 1; continue
        g0 = k
        while k < N and not has_tri[k]:
            k += 1
        g1 = k - 1
        if not has_det[g0:g1 + 1].any():
            continue
        L = [j for j in range(g0 - 1, max(g0 - 1 - ctx.BALL_BALLISTIC_CONTEXT, -1), -1) if has_tri[j]]
        R = [j for j in range(g1 + 1, min(g1 + 1 + ctx.BALL_BALLISTIC_CONTEXT, N)) if has_tri[j]]
        L = L[:next((i for i in range(1, len(L)) if L[i] != L[i - 1] - 1), len(L))]   # contiguous triangulated runs only
        R = R[:next((i for i in range(1, len(R)) if R[i] != R[i - 1] + 1), len(R))]
        if len(L) and L[0] != g0 - 1: L = []
        if len(R) and R[0] != g1 + 1: R = []
        if g1 - g0 + 1 <= ctx.BALL_BALLISTIC_MAX_GAP:
            fill_gap(g0, g1, L, R)
        else:                                           # long gap: continue each side's flight into it, up to MAX_GAP frames
            fill_gap(g0, g0 + ctx.BALL_BALLISTIC_MAX_GAP - 1, L, [])
            fill_gap(g1 - ctx.BALL_BALLISTIC_MAX_GAP + 1, g1, [], R)
    return Xb, Yb, Zb, flights


def build_ball_candidates(ctx, ball_det, offsets=None, min_conf=None):
    """Per-camera ball detections -> candidate table (one row per camera and synchronised frame)."""
    ray = ["ray_ox", "ray_oy", "ray_oz", "ray_dx", "ray_dy", "ray_dz"]
    if not all(c in ball_det.columns for c in ray):
        return None, "no ray columns in the ball rows (needs Step 1 with 3D calibration)"
    d = ball_det.copy()
    d = d[np.isfinite(d[ray].to_numpy(float)).all(axis=1) & (d["confidence"] >= (ctx.BALL_MIN_CONF if min_conf is None else min_conf))].copy()
    n0 = len(d)
    if {"x1", "y1", "x2", "y2"} <= set(d.columns):
        strict, relaxed = ball_box_masks(ctx, d["x1"], d["y1"], d["x2"], d["y2"])
        d["relaxed"] = relaxed
        d = d[strict | relaxed]
    else:
        d["relaxed"] = False
    n_fp = n0 - len(d)
    offsets = offsets or {}
    d["sf"] = d["frame_idx"].astype(int) + d["camera_id"].map(lambda c: offsets.get(int(c), 0)).astype(int)
    d = d.sort_values("confidence", ascending=False).drop_duplicates(["sf", "camera_id"]).sort_values(["sf", "camera_id"])
    lam = (ctx.BALL_H_M - d["ray_oz"].to_numpy(float)) / d["ray_dz"].to_numpy(float)
    d = d[lam > 0].copy(); lam = lam[lam > 0]
    d["rng"] = lam
    d = d.rename(columns={"confidence": "conf"})
    for c in ("cov_xx", "cov_xy", "cov_yy"):
        if c not in d.columns:
            d[c] = np.nan
    return d.reset_index(drop=True), f"{n_fp:,} ball boxes rejected by the size/aspect filter"


def run_ball_v2(ctx, ball_det, frames, offsets=None, verbose=True, min_conf=None, tri_min_conf=None):
    """Full ball pipeline. Returns (ball_full DataFrame, info dict) or (None, reason).
    min_conf / tri_min_conf override BALL_MIN_CONF / BALL_TRI_MIN_CONF (selection passes feed already-confirmed candidates)."""
    cand, msg = build_ball_candidates(ctx, ball_det, offsets, min_conf)
    if cand is None:
        return None, msg
    if verbose:
        print(f"  {msg}; {len(cand):,} camera detections left ({cand['camera_id'].nunique()} cameras)")
    if len(cand) == 0:
        return None, "no ball detections left after filtering"
    f0, f1 = int(frames[0]), int(frames[-1]); N = f1 - f0 + 1
    cand = cand[(cand["sf"] >= f0) & (cand["sf"] <= f1)].copy()
    cand["k"] = cand["sf"] - f0

    # 1) multi-camera triangulation -> 3D position and height
    tri = triangulate_ball(ctx, cand, tri_min_conf)
    Z = np.full(N, np.nan); X3 = np.full(N, np.nan); Y3 = np.full(N, np.nan); n3 = np.zeros(N, int)
    if len(tri):
        kk = (tri["sf"] - f0).to_numpy(int)
        ok = (kk >= 0) & (kk < N)
        Z[kk[ok]] = tri["Z"].to_numpy(float)[ok]; X3[kk[ok]] = tri["X"].to_numpy(float)[ok]
        Y3[kk[ok]] = tri["Y"].to_numpy(float)[ok]; n3[kk[ok]] = tri["n_cams"].to_numpy(int)[ok]
    # height: running median over several triangulated frames (a single ghost triangulation cannot flip a frame to 'airborne')
    Zs = pd.Series(Z).rolling(ctx.BALL_Z_MEDIAN, center=True, min_periods=ctx.BALL_Z_MIN_PTS).median().to_numpy()
    Zi = fill_short_gaps(Zs, ctx.BALL_HEIGHT_INTERP_MAX)
    # ball v4: gravity fit through airborne stretches (uses single-camera rays too) -> height and position where only one
    # camera sees the ball; its height replaces the interpolated one, so those frames are no longer put on the ground
    Xb, Yb, Zb, flights = ballistic_fill(ctx, cand, f0, N, Z, Zs, X3, Y3)
    use_bal = np.isfinite(Xb)
    Zi = np.where(use_bal, Zb, Zi)
    air = np.nan_to_num(Zi, nan=0.0) > ctx.BALL_AIR_MIN_M
    use3d = air & np.isfinite(X3) & (np.abs(np.nan_to_num(Z, nan=1e9) - np.nan_to_num(Zi, nan=-1e9)) <= ctx.BALL_Z_CONSIST_M)

    # 2) ground-plane position of every camera detection, height-aware: airborne frames use the interpolated height
    k = cand["k"].to_numpy(int)
    H = np.where(air[k], Zi[k], ctx.BALL_H_M)
    o = cand[["ray_ox", "ray_oy", "ray_oz"]].to_numpy(float); dvec = cand[["ray_dx", "ray_dy", "ray_dz"]].to_numpy(float)
    lam = (H - o[:, 2]) / dvec[:, 2]
    good = lam > 0
    gxy = o[:, :2] + lam[:, None] * dvec[:, :2]
    cand["gx"], cand["gy"] = gxy[:, 0], gxy[:, 1]
    cand["air_corr"] = air[k] & good
    m = ctx.BALL_OUT_MARGIN_M
    inside = good & (cand["gx"] >= -m) & (cand["gx"] <= ctx.PITCH_LENGTH + m) & (cand["gy"] >= -m) & (cand["gy"] <= ctx.PITCH_WIDTH + m)
    cand = cand[inside.to_numpy()].copy()

    # 3) per-frame fusion (3D when airborne, otherwise gated covariance/range-weighted mean of the cameras)
    x = np.full(N, np.nan); y = np.full(N, np.nan); ncam = np.zeros(N, int); gated = np.zeros(N, bool)
    src = np.array(["none"] * N, dtype=object); Rm = np.zeros((N, 2, 2)); cmean = np.full(N, np.nan)
    used_bgs = np.zeros(N, bool)                                       # v13: a motion (background-subtraction) candidate was used
    _isb = (cand["ball_src"].fillna("det") == "bgs").to_numpy() if "ball_src" in cand.columns else np.zeros(len(cand), bool)
    cand = cand.assign(_isb=_isb)
    use_cov = bool(ctx.BALL_FUSION_WEIGHTING in ("auto", "cov") and np.isfinite(cand[["cov_xx", "cov_xy", "cov_yy"]].to_numpy(float)).all(axis=1).mean() > 0.5)
    floor2 = ctx.BALL_SYS_STD_M ** 2
    for kk, g in cand.groupby("k"):
        P = g[["gx", "gy"]].to_numpy(float); conf = g["conf"].to_numpy(float); rng_ = g["rng"].to_numpy(float)
        rel = g["relaxed"].to_numpy(bool); isb = g["_isb"].to_numpy(bool)
        if use3d[kk]:
            x[kk], y[kk], ncam[kk], src[kk] = X3[kk], Y3[kk], n3[kk], "3D"
            Rm[kk] = np.eye(2) * ctx.BALL_SIGMA_3D_M ** 2; cmean[kk] = conf.mean(); used_bgs[kk] = isb.any()
            continue
        if use_bal[kk]:                              # airborne, not triangulated this frame: the gravity fit, not the ground plane
            x[kk], y[kk], ncam[kk], src[kk] = Xb[kk], Yb[kk], len(P), "ballistic"
            Rm[kk] = np.eye(2) * ctx.BALL_SIGMA_BALLISTIC_M ** 2; cmean[kk] = conf.mean(); used_bgs[kk] = isb.any()
            continue
        keep = _consensus(P, conf, ctx.BALL_DISAGREEMENT_GATE_M)
        gated[kk] = not keep.all()
        P, conf, rng_, rel = P[keep], conf[keep], rng_[keep], rel[keep]; used_bgs[kk] = isb[keep].any()
        C = g[["cov_xx", "cov_xy", "cov_yy"]].to_numpy(float)[keep]
        covok = use_cov and np.isfinite(C).all()
        if covok:                                    # information-form fusion with each detection's own covariance
            Cm = np.zeros((len(P), 2, 2))
            Cm[:, 0, 0] = C[:, 0]; Cm[:, 0, 1] = Cm[:, 1, 0] = C[:, 1]; Cm[:, 1, 1] = C[:, 2]
            Cm *= (np.where(rel, ctx.BALL_RELAXED_SIGMA_MULT ** 2, 1.0))[:, None, None]
            Ci = np.linalg.inv(Cm + np.eye(2) * 1e-9)
            Pf = np.linalg.inv(Ci.sum(axis=0))
            pos = Pf @ np.einsum("nij,nj->i", Ci, P)
            R = Pf + np.eye(2) * floor2
        else:
            if ctx.BALL_FUSION_WEIGHTING == "mean":
                w = np.ones(len(P))
            elif ctx.BALL_FUSION_WEIGHTING == "confidence":
                w = conf
            else:
                w = 1.0 / np.maximum(rng_, 1.0) ** 2
            w = w / w.sum()
            pos = (w[:, None] * P).sum(axis=0)
            s = ctx.BALL_SIGMA_BOTH_M if len(P) >= 2 else ctx.BALL_SIGMA_ONE_M
            s = s * (ctx.BALL_RELAXED_SIGMA_MULT if rel.any() else 1.0)
            R = np.eye(2) * s ** 2
        if len(P) == 1 and air[kk]:                  # one camera + borrowed height: the height itself is uncertain
            R = R * ctx.BALL_AIR_SINGLE_VAR_MULT
        x[kk], y[kk], ncam[kk], src[kk] = pos[0], pos[1], len(P), ("multi" if len(P) >= 2 else "single")
        Rm[kk] = R; cmean[kk] = conf.mean()

    # ball v4: flight frames with no detection at all (ball outside every image) also take the gravity fit
    _nod = use_bal & np.isnan(x)
    x[_nod], y[_nod], src[_nod] = Xb[_nod], Yb[_nod], "ballistic"
    Rm[_nod] = np.eye(2) * ctx.BALL_SIGMA_BALLISTIC_M ** 2

    # 4) Kalman + RTS smoothing across the whole frame grid; short gaps are filled by the motion model
    z = np.c_[x, y]
    has = ~np.isnan(x)
    Rm[~has] = np.eye(2)
    if ctx.BALL_SMOOTH and has.sum() >= 3:
        trust = np.where((src == "3D") | (src == "multi") | (src == "ballistic"), 2.0, 1.0)
        pos_s, vel_s, rejected = kalman_rts(z, Rm, 1.0 / ctx.FPS, ctx.BALL_SIGMA_A, trust=trust)
        gap = long_gap_mask(has & ~rejected, ctx.BALL_MAX_GAP_FRAMES)     # coasting on rejected measurements counts as a gap too
        pos_s[gap] = np.nan; vel_s[gap] = np.nan
    else:
        pos_s, vel_s, rejected = z.copy(), np.full((N, 2), np.nan), np.zeros(N, bool)
    fr = np.arange(f0, f1 + 1)
    ball_full = pd.DataFrame({
        "frame_idx": fr, "time_s": fr / ctx.FPS, "role": "ball", "uid": -1,
        "world_x": x, "world_y": y, "world_x_smooth": pos_s[:, 0], "world_y_smooth": pos_s[:, 1],
        "speed_ms": np.hypot(vel_s[:, 0], vel_s[:, 1]), "ball_z": Zi, "airborne": air,
        "source": src, "n_cams": ncam, "gated": gated, "kf_rejected": rejected,
        "interpolated": (~(has & ~rejected)) & np.isfinite(pos_s[:, 0]), "conf": cmean, "bgs": used_bgs,
    })
    ball_full = ball_full[np.isfinite(ball_full["world_x_smooth"]) | np.isfinite(ball_full["world_x"])].reset_index(drop=True)
    info = dict(cand=cand, tri=tri, used_cov=use_cov, n_grid=N, f0=f0, flights=flights)
    return ball_full, info


def ball_sync_scan(ctx, ball_det, max_shift=10, min_pairs=20):
    """Camera synchronisation check (v2 section 7, generalised): the reference camera is the one with most ball detections;
    for every other camera, shift its frames by -max_shift..+max_shift and report the median distance between the two cameras'
    ground-plane positions.  The right shift has the lowest median.  Only meaningful if the ball moves during the clip."""
    cand, _ = build_ball_candidates(ctx, ball_det, None)
    if cand is None or len(cand) == 0:
        return None
    lam = (ctx.BALL_H_M - cand["ray_oz"]) / cand["ray_dz"]
    cand["g0x"] = cand["ray_ox"] + lam * cand["ray_dx"]; cand["g0y"] = cand["ray_oy"] + lam * cand["ray_dy"]
    cnt = cand.groupby("camera_id").size(); ref = int(cnt.idxmax())
    A = cand[cand["camera_id"] == ref].set_index("frame_idx")[["g0x", "g0y"]]
    out = {}
    for cam in sorted(int(c) for c in cnt.index if int(c) != ref):
        B = cand[cand["camera_id"] == cam]
        med = {}
        for off in range(-max_shift, max_shift + 1):
            Bi = B.assign(fr=B["frame_idx"] + off).set_index("fr")[["g0x", "g0y"]]
            j = A.join(Bi, lsuffix="_a", rsuffix="_b", how="inner")
            med[off] = float(np.hypot(j["g0x_a"] - j["g0x_b"], j["g0y_a"] - j["g0y_b"]).median()) if len(j) >= min_pairs else np.nan
        s = pd.Series(med)
        if s.notna().any():
            out[cam] = dict(ref=ref, best=int(s.idxmin()), med_best=float(s.min()), med_0=float(med[0]), n0=int(len(A.index.intersection(pd.Index(B["frame_idx"])))))
    return out


def select_ball_candidates(ctx, ball_det, ref, offsets=None):
    """Ball v3 selection pass: one candidate per camera and synchronised frame, chosen among ALL of that camera's candidates.
    Priority: (a) closest to the previous pass's smoothed ball, if within BALL_REF_GATE_M (ray intersected at the ball height of
    that frame: BALL_H_M when rolling, the interpolated height when airborne);  (b) closest to another camera's candidate of the
    same frame, if within BALL_XCAM_GATE_M;  (c) the most confident candidate if it reaches BALL_MIN_CONF (what v8 would use).
    Candidates below BALL_CAND_MIN_CONF are never used. Returns rows of ball_det (same columns) and a dict of counts."""
    ray = ["ray_ox", "ray_oy", "ray_oz", "ray_dx", "ray_dy", "ray_dz"]
    d = ball_det[np.isfinite(ball_det[ray].to_numpy(float)).all(axis=1) & (ball_det["confidence"] >= ctx.BALL_CAND_MIN_CONF)].copy()
    if {"x1", "y1", "x2", "y2"} <= set(d.columns):
        strict, relaxed = ball_box_masks(ctx, d["x1"], d["y1"], d["x2"], d["y2"])
        d = d[strict | relaxed].copy()
    offsets = offsets or {}
    d["_sf"] = d["frame_idx"].astype(int) + d["camera_id"].map(lambda c: offsets.get(int(c), 0)).astype(int)
    d["_row"] = np.arange(len(d))
    r = ref.drop_duplicates("frame_idx").set_index("frame_idx")
    rx = r["world_x_smooth"].reindex(d["_sf"]).to_numpy(float); ry = r["world_y_smooth"].reindex(d["_sf"]).to_numpy(float)
    rz = r["ball_z"].reindex(d["_sf"]).to_numpy(float) if "ball_z" in r.columns else np.full(len(d), np.nan)
    air = r["airborne"].reindex(d["_sf"]).fillna(False).to_numpy(bool) if "airborne" in r.columns else np.zeros(len(d), bool)
    Hh = np.where(air & np.isfinite(rz), rz, ctx.BALL_H_M)
    o = d[ray[:3]].to_numpy(float); v = d[ray[3:]].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = (Hh - o[:, 2]) / v[:, 2]
    lam[~(lam > 0)] = np.nan
    d["_gx"] = o[:, 0] + lam * v[:, 0]; d["_gy"] = o[:, 1] + lam * v[:, 1]
    d["_dref"] = np.hypot(d["_gx"] - rx, d["_gy"] - ry)                 # NaN where the previous pass has no ball
    # cross-camera support: distance to the nearest candidate of ANOTHER camera in the same synchronised frame
    d["_src"] = d["ball_src"].fillna("det").to_numpy() if "ball_src" in d.columns else "det"
    a = d[["_row", "_sf", "camera_id", "_gx", "_gy", "_src"]].dropna()
    pr = a.merge(a, on="_sf", suffixes=("", "_o"))
    pr = pr[pr["camera_id"] != pr["camera_id_o"]]
    if not ctx.globals().get("BALL_BGS_XCAM", True):                       # v13: two motion blobs may not confirm each other
        pr = pr[~((pr["_src"] == "bgs") & (pr["_src_o"] == "bgs"))]
    gdist = np.hypot(pr["_gx"] - pr["_gx_o"], pr["_gy"] - pr["_gy_o"]).to_numpy()
    # v13: an AIRBORNE ball projects to the ground far from where another camera puts it, so two cameras seeing the same ball in the
    # air never confirmed each other and it was never triangulated. Also accept a pair whose RAYS meet (closest approach
    # <= BALL_XCAM_RAY_M) at a height between BALL_AIR_MIN_M and BALL_XCAM_RAY_ZMAX above the pitch: they then triangulate.
    if ctx.globals().get("BALL_XCAM_RAY_M") and len(pr):
        rr = d.set_index("_row")[ray]
        o1 = rr.loc[pr["_row"], ray[:3]].to_numpy(float); u1 = rr.loc[pr["_row"], ray[3:]].to_numpy(float)
        o2 = rr.loc[pr["_row_o"], ray[:3]].to_numpy(float); u2 = rr.loc[pr["_row_o"], ray[3:]].to_numpy(float)
        w0 = o1 - o2; b_ = (u1 * u2).sum(1); dd_ = (u1 * w0).sum(1); e_ = (u2 * w0).sum(1); den = 1 - b_ ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            s_ = (b_ * e_ - dd_) / den; t_ = (e_ - b_ * dd_) / den
        p1 = o1 + s_[:, None] * u1; p2 = o2 + t_[:, None] * u2; mid = (p1 + p2) / 2
        rd = np.linalg.norm(p1 - p2, axis=1)
        m_ = ctx.BALL_OUT_MARGIN_M
        ok_ray = ((s_ > 0) & (t_ > 0) & (rd <= ctx.BALL_XCAM_RAY_M) & (mid[:, 2] >= ctx.BALL_AIR_MIN_M) & (mid[:, 2] <= ctx.BALL_XCAM_RAY_ZMAX)
                  & (mid[:, 0] >= -m_) & (mid[:, 0] <= ctx.PITCH_LENGTH + m_) & (mid[:, 1] >= -m_) & (mid[:, 1] <= ctx.PITCH_WIDTH + m_))
        gdist = np.where(ok_ray, np.minimum(gdist, rd), gdist)
    xc = pd.Series(gdist).groupby(pr["_row"].to_numpy()).min()
    d["_dx"] = xc.reindex(d["_row"]).to_numpy(float)
    ref_ok = (d["_dref"] <= ctx.BALL_REF_GATE_M).to_numpy()
    xc_ok = (d["_dx"] <= ctx.BALL_XCAM_GATE_M).to_numpy()
    conf_ok = (d["confidence"] >= ctx.BALL_MIN_CONF).to_numpy()
    d["_tier"] = np.where(ref_ok, 0, np.where(xc_ok, 1, np.where(conf_ok, 2, 9)))
    d["_key"] = np.where(ref_ok, d["_dref"], np.where(xc_ok, d["_dx"], -d["confidence"]))
    d = d[d["_tier"] < 9].sort_values(["_sf", "camera_id", "_tier", "_key"]).drop_duplicates(["_sf", "camera_id"])
    stats = dict(n=len(d), by_track=int((d["_tier"] == 0).sum()), by_camera=int((d["_tier"] == 1).sum()),
                 by_conf=int((d["_tier"] == 2).sum()),
                 not_top=int(((d["ball_rank"] > 0) if "ball_rank" in d.columns else pd.Series(False, index=d.index)).sum()),
                 weak=int((d["confidence"] < ctx.BALL_MIN_CONF).sum()), bgs=int((d["_src"] == "bgs").sum()))
    return d.drop(columns=[c for c in d.columns if c.startswith("_")]), stats


def ball_static_mask(ctx, ball_det):
    """True for ball rows sitting on a FIXED ball-like object of that camera's image (penalty spot, spare ball by the touchline,
    ad-board logo). Cameras are static, so such an object keeps producing boxes at the same pixels for most of the clip, and
    several cameras see it at the same world point - it passes every multi-camera check. A real ball only stays still for a
    set piece. Rule: the pixel spot (± one neighbouring spot) has boxes in >= BALL_STATIC_FRAC of the clip's time windows."""
    out = np.zeros(len(ball_det), bool)
    if ctx.BALL_STATIC_FRAC is None or len(ball_det) == 0:
        return out
    cx = ball_det["cx"] if "cx" in ball_det.columns else (ball_det["x1"] + ball_det["x2"]) / 2
    cy = ball_det["cy"] if "cy" in ball_det.columns else (ball_det["y1"] + ball_det["y2"]) / 2
    a = pd.DataFrame({"cam": ball_det["camera_id"].to_numpy(int),
                      "gx": np.floor(cx.to_numpy(float) / ctx.BALL_STATIC_CELL_PX).astype(int),
                      "gy": np.floor(cy.to_numpy(float) / ctx.BALL_STATIC_CELL_PX).astype(int),
                      "win": (ball_det["frame_idx"].to_numpy(float) / (ctx.BALL_STATIC_WINDOW_S * ctx.FPS)).astype(int)})
    n_win = a["win"].nunique()
    if n_win < 3:
        return out
    u = a.drop_duplicates()
    spread = pd.concat([u.assign(gx=u["gx"] + dx, gy=u["gy"] + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    score = spread.drop_duplicates().groupby(["cam", "gx", "gy"])["win"].nunique() / n_win
    s = score.reindex(pd.MultiIndex.from_frame(a[["cam", "gx", "gy"]])).to_numpy(float)
    return np.nan_to_num(s) >= ctx.BALL_STATIC_FRAC


def run_ball(ctx):
    """Notebook cell 54."""
    # ═══ BALL: run ═══
    ctx.ball_full, ctx.BALL_INFO, ctx.BALL_V2_DONE = None, {}, False

    if ctx.BALL_V2:
        _static = ball_static_mask(ctx, ctx.ball_det)
        if _static.any():
            _st_cams = ctx.ball_det.loc[_static, "camera_id"].value_counts().sort_index().to_dict()
            print(f"Static ball-like objects: {int(_static.sum()):,} ball boxes dropped (per camera: {_st_cams})")
            ctx.ball_det = ctx.ball_det[~_static].copy()
        # (a) are the cameras in sync?  (ball moves -> the right shift has the lowest median A-B distance)
        if ctx.BALL_SYNC_SCAN:
            _scan = ball_sync_scan(ctx, ctx.ball_det)
            if _scan:
                print("Camera sync scan (reference = camera with most ball detections; shift = frames to ADD to that camera's frame_idx):")
                _sug = {}
                for _c, _r in _scan.items():
                    _flag = "" if _r["best"] == 0 else f"   <-- better at {_r['best']:+d} ({_r['med_best']:.2f} m instead of {_r['med_0']:.2f} m)"
                    print(f"  cam{_c} vs cam{_r['ref']}: median distance {_r['med_0']:.2f} m at shift 0, best shift {_r['best']:+d}{_flag}")
                    if _r["best"] != 0 and _r["med_best"] < 0.8 * _r["med_0"]:
                        _sug[_c] = _r["best"]
                if _sug:
                    _vals = list(_sug.values())
                    if len(_sug) == len(_scan) and len(_scan) >= 3 and len(set(_vals)) == 1:
                        _ref = next(iter(_scan.values()))["ref"]
                        print(f"  => every camera needs {_vals[0]:+d} vs camera {_ref}: the reference camera {_ref} is the one out of sync -> BALL_SYNC_OFFSETS = {{{_ref}: {-_vals[0]}}}")
                    else:
                        print(f"  => suggestion: BALL_SYNC_OFFSETS = {_sug}   (players use the raw frame_idx: if a camera is really out of sync, fix it for the players too)")
                else:
                    print("  => cameras look synchronised")
            else:
                print("Sync scan skipped (not enough ball detections).")

        # (b) the pipeline (seed pass + selection passes), as a function so it can also run without the motion candidates
        _offs = {int(k): int(v) for k, v in (ctx.BALL_SYNC_OFFSETS or {}).items()}

        def run_ball_passes(bd, verbose=True):
            if verbose:
                print(f"\nBall v2: {len(bd):,} per-camera ball detections"
                      + (f" ({int((bd['ball_src'] == 'bgs').sum()):,} of them motion candidates)" if "ball_src" in bd.columns else ""))
            bf, info = run_ball_v2(ctx, bd, ctx.frames, _offs, verbose=verbose)
            if bf is None:
                return None, info
            if verbose:
                print(f"  pass 1 (seed, top candidate, conf ≥ {ctx.BALL_MIN_CONF}): ball on {int(bf['world_x_smooth'].notna().sum()):,} frames")
            for p in range(2, ctx.BALL_PASSES + 1):              # ball v3: re-pick every camera's candidate around the current track
                sel, st = select_ball_candidates(ctx, bd, bf, _offs)
                bf2, info2 = run_ball_v2(ctx, sel, ctx.frames, _offs, verbose=False, min_conf=ctx.BALL_CAND_MIN_CONF, tri_min_conf=ctx.BALL_CAND_MIN_CONF)
                if bf2 is None:
                    if verbose:
                        print(f"  pass {p}: skipped ({info2})")
                    break
                if verbose:
                    print(f"  pass {p}: {st['n']:,} camera detections chosen (by track {st['by_track']:,} · by another camera {st['by_camera']:,}"
                          f" · by confidence only {st['by_conf']:,}; not the top box {st['not_top']:,}; below conf {ctx.BALL_MIN_CONF}: {st['weak']:,};"
                          f" motion candidates {st['bgs']:,}) -> ball on {int(bf2['world_x_smooth'].notna().sum()):,} frames")
                bf, info = bf2, info2
            return bf, info

        _bf, _info = run_ball_passes(ctx.ball_det)
        if _bf is None:
            print(f"  ⚠ ball v2 not available: {_info}\n  -> using the old ball path below")
        else:
            ctx.ball_full, ctx.BALL_INFO, ctx.BALL_V2_DONE = _bf, _info, True
            _n = len(ctx.ball_full); _src = ctx.ball_full["source"].value_counts()
            print(f"  weighting: {'per-detection covariance' if ctx.BALL_INFO['used_cov'] else '1/range² (no cov_* on the ball rows -> run Step 1b to get covariance weighting)'}")
            print(f"  triangulated frames: {len(ctx.BALL_INFO['tri']):,} | airborne frames: {int(ctx.ball_full['airborne'].sum()):,}")
            _fl = ctx.BALL_INFO.get("flights", [])
            if _fl:
                print(f"  gravity-fit stretches (one camera lost the ball in the air): {len(_fl)} · {sum(b - a + 1 for a, b, _ in _fl):,} frames"
                      f" · median fit {np.median([m for *_, m in _fl]):.1f} mrad")
            print("  fused frames by source: " + ", ".join(f"{k}={v}" for k, v in _src.items() if k != "none"))
            print(f"  gated (cameras disagreed): {int(ctx.ball_full['gated'].sum())} | rejected by the filter as false positives: {int(ctx.ball_full['kf_rejected'].sum())} | filled by the motion model: {int(ctx.ball_full['interpolated'].sum())}")
            print(f"  ball available on {ctx.ball_full['world_x_smooth'].notna().sum():,} of {len(ctx.frames):,} frames")

            # v13: what the motion candidates added (the offside notebook detects touches on MEASURED frames, so those count most)
            if ctx.globals().get("BALL_BGS_DONE") and ctx.BALL_BGS_COMPARE:
                _b0, _ = run_ball_passes(ctx.ball_det_nobgs, verbose=False)
                def _meas(b):
                    return set(b.loc[b["world_x"].notna() & ~b["kf_rejected"].astype(bool), "frame_idx"]) if b is not None else set()
                def _any(b):
                    return set(b.loc[b["world_x_smooth"].notna(), "frame_idx"]) if b is not None else set()
                m0, m1, a0, a1 = _meas(_b0), _meas(ctx.ball_full), _any(_b0), _any(ctx.ball_full)
                print(f"\n  motion candidates (BALL_BGS): measured ball frames {len(m0):,} -> {len(m1):,} ({len(m1) - len(m0):+,}),"
                      f" ball available {len(a0):,} -> {len(a1):,} ({len(a1) - len(a0):+,}); frames using a motion candidate: {int(ctx.ball_full['bgs'].sum()):,}")
                if _b0 is not None:
                    _j = ctx.ball_full.merge(_b0, on="frame_idx", suffixes=("", "_0"))
                    _j = _j[_j["world_x_smooth"].notna() & _j["world_x_smooth_0"].notna()]
                    if len(_j):
                        _dd = np.hypot(_j["world_x_smooth"] - _j["world_x_smooth_0"], _j["world_y_smooth"] - _j["world_y_smooth_0"])
                        _mv = _dd > 2
                        _air = (_j["source"].isin(["3D", "ballistic"]) | _j["airborne"].astype(bool)) & ~(_j["source_0"].isin(["3D", "ballistic"]))
                        print(f"  where both have a ball: median shift {_dd.median():.2f} m, {int(_mv.sum()):,} frames moved by > 2 m, of which "
                              f"{int((_mv & _air).sum()):,} are now triangulated / airborne (there the old ground projection was the wrong one)")
                        if (_mv & ~_air).sum() > 10:
                            print(f"  ⚠ {int((_mv & ~_air).sum()):,} frames on the ground moved by > 2 m: look at them (first: "
                                  f"{_j.loc[_mv & ~_air, 'frame_idx'].head(10).tolist()}); raise BALL_BGS_MIN_LEN if the new track is wrong there")
                    _lost = sorted(a0 - a1)
                    if _lost:
                        print(f"  ⚠ {len(_lost):,} frames had a ball WITHOUT the motion candidates and lost it with them (first: {_lost[:10]})")


def ball_quality_report(ctx):
    """Notebook cell 55."""
    # ═══ BALL: quality report ═══
    if ctx.BALL_V2_DONE:
        _c = ctx.BALL_INFO["cand"].copy()
        _bf = ctx.ball_full.set_index("frame_idx")
        _c["sx"] = _bf["world_x_smooth"].reindex(_c["sf"]).to_numpy(); _c["sy"] = _bf["world_y_smooth"].reindex(_c["sf"]).to_numpy()
        _c["air"] = _bf["airborne"].reindex(_c["sf"]).to_numpy(dtype=object).astype(bool)
        _c = _c[np.isfinite(_c["sx"])]
        _c["d"] = np.hypot(_c["gx"] - _c["sx"], _c["gy"] - _c["sy"])
        print("=== Per-camera agreement with the final ball track (ground-plane position, height-corrected when airborne) ===")
        _t = _c.groupby("camera_id")["d"].agg(n="size", median="median", p90=lambda s: s.quantile(0.9), within_1m=lambda s: (s < 1).mean(), beyond_gate=lambda s: (s > ctx.BALL_DISAGREEMENT_GATE_M).mean())
        print(_t.round(2).to_string())
        print("  -> a camera with a much larger median / p90 than the others has a calibration, synchronisation or false-positive problem.")

        _tri = ctx.BALL_INFO["tri"]
        if len(_tri):
            _roll = _tri[_tri["Z"] < ctx.BALL_AIR_MIN_M]
            print(f"\n=== Height sanity ===\n  rolling ball: median triangulated height {_roll['Z'].median():.2f} m (should be about {ctx.BALL_H_M} m) over {len(_roll):,} frames;"
                  f" median ray residual {_tri['resid'].median():.2f} m; airborne frames {int(ctx.ball_full['airborne'].sum())}, max height {ctx.ball_full['ball_z'].max():.1f} m")
        print("\n=== Speed of the smoothed track ===")
        print(ctx.ball_full["speed_ms"].describe().round(1).to_string())
        print("frames above 35 m/s:", int((ctx.ball_full["speed_ms"] > 35).sum()))

        fig, ctx.ax = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
        ctx.ax[0].plot(ctx.ball_full["frame_idx"], ctx.ball_full["world_x"], ".", ms=3, label="fused (raw)"); ctx.ax[0].plot(ctx.ball_full["frame_idx"], ctx.ball_full["world_x_smooth"], "-", lw=1, label="Kalman + RTS"); ctx.ax[0].set_ylabel("x (m)"); ctx.ax[0].legend()
        ctx.ax[1].plot(ctx.ball_full["frame_idx"], ctx.ball_full["world_y"], ".", ms=3); ctx.ax[1].plot(ctx.ball_full["frame_idx"], ctx.ball_full["world_y_smooth"], "-", lw=1); ctx.ax[1].set_ylabel("y (m)")
        ctx.ax[2].plot(ctx.BALL_INFO["tri"]["sf"], ctx.BALL_INFO["tri"]["Z"], ".", ms=3, label="triangulated"); ctx.ax[2].plot(ctx.ball_full["frame_idx"], ctx.ball_full["ball_z"], "-", lw=1, label="median / interpolated")
        ctx.ax[2].axhline(ctx.BALL_AIR_MIN_M, c="r", ls="--", lw=0.8); ctx.ax[2].set_ylabel("height (m)"); ctx.ax[2].set_xlabel("frame"); ctx.ax[2].legend()
        plt.tight_layout(); show()
    else:
        print("Ball v2 not used (BALL_V2 = False or no ray columns) -> no report.")


def ball_fallback(ctx):
    """Notebook cell 56."""
    # ── Fallback (old path): only runs when the ball v2 pipeline above did not produce a trajectory ──
    if ctx.ball_full is None:
        if ctx.BALL_3D_PATH and Path(ctx.BALL_3D_PATH).exists():
            ball_3d = pd.read_csv(ctx.BALL_3D_PATH)
            print(f"Processing ball_3d.csv ({len(ball_3d):,} rows)...")
    
            # Normalize column names
            rename_map = {}
            for c in ball_3d.columns:
                cl = c.lower()
                if cl in ("x", "world_x"): rename_map[c] = "world_x"
                elif cl in ("y", "world_y"): rename_map[c] = "world_y"
                elif cl in ("z", "world_z"): rename_map[c] = "world_z"
                elif cl in ("sync_frame", "frame_idx", "frame"): rename_map[c] = "frame_idx"
            ball_fused = ball_3d.rename(columns=rename_map).copy()
    
            if "n_cams" not in ball_fused.columns:
                ball_fused["n_cams"] = 2
            ball_fused["time_s"] = ball_fused["frame_idx"] * (1.0 / ctx.FPS)
            ball_fused["role"] = "ball"
            ball_fused["uid"] = -1

            all_fi = np.arange(ctx.frames[0], ctx.frames[-1] + 1)
            ctx.ball_full = pd.DataFrame({"frame_idx": all_fi})
            cols_to_merge = [c for c in ["frame_idx", "world_x", "world_y", "time_s", "role", "uid", "n_cams"] if c in ball_fused.columns]
            ctx.ball_full = ctx.ball_full.merge(ball_fused[cols_to_merge], on="frame_idx", how="left")
            ctx.ball_full["world_x"] = ctx.ball_full["world_x"].interpolate("linear", limit=10, limit_direction="both")
            ctx.ball_full["world_y"] = ctx.ball_full["world_y"].interpolate("linear", limit=10, limit_direction="both")
            ctx.ball_full["time_s"]  = ctx.ball_full["frame_idx"] / ctx.FPS
            ctx.ball_full["role"]    = "ball"
            ctx.ball_full["uid"]     = -1
            ctx.ball_full["n_cams"]  = ctx.ball_full["n_cams"].fillna(0).astype(int)
            ctx.ball_full = ctx.ball_full.dropna(subset=["world_x", "world_y"])
            print(f"Ball 3D ready: {len(ctx.ball_full):,} frames interpolated")
        else:
            # Fallback to per-camera 2D detections
            ball_det_clean = ctx.ball_det.sort_values("confidence", ascending=False).groupby("frame_idx").first().reset_index()
            ctx.ball_full = ball_det_clean[["frame_idx", "world_x", "world_y", "confidence"]].copy()
            ctx.ball_full["time_s"] = ctx.ball_full["frame_idx"] / ctx.FPS
            ctx.ball_full["role"] = "ball"
            ctx.ball_full["uid"] = -1
            ctx.ball_full["n_cams"] = 1
            print(f"Ball 2D fallback: {len(ctx.ball_full):,} frames")
