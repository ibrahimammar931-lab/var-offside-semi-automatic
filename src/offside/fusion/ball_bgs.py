"""Step 2 ball motion candidates by background subtraction on the fixed cameras (section B1, v13).
Source: detection-tracking-fusion2d.ipynb cell(s) 36.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import json
import numpy as np
import pandas as pd
import time


class _BgsCam:
    """Minimal pinhole + radial camera from calib3d_cam*.json (x_cam = R·X + t; R may have det -1: used as saved)."""
    def __init__(self, path):
        raw = json.load(open(path))
        self.K = np.asarray(raw["K"], float); self.R = np.asarray(raw["R"], float)
        self.t = np.asarray(raw.get("tvec", raw.get("t")), float).reshape(3)
        self.dist = np.zeros(5); d = np.asarray(raw.get("dist", [0] * 5), float).ravel(); self.dist[:min(5, d.size)] = d[:5]
        self.C = -self.R.T @ self.t
        self.size = tuple(raw.get("image_size", (0, 0)))

    def undistort(self, uv):
        xd = (uv[:, 0] - self.K[0, 2]) / self.K[0, 0]; yd = (uv[:, 1] - self.K[1, 2]) / self.K[1, 1]
        k1, k2, p1, p2, k3 = self.dist; x, y = xd.copy(), yd.copy()
        for _ in range(60):
            r2 = x * x + y * y; rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
            x, y = (xd - (2 * p1 * x * y + p2 * (r2 + 2 * x * x))) / rad, (yd - (p1 * (r2 + 2 * y * y) + 2 * p2 * x * y)) / rad
        return np.c_[x, y]

    def rays(self, uv):
        n = self.undistort(np.asarray(uv, float).reshape(-1, 2))
        d = np.c_[n, np.ones(len(n))] @ self.R
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def ground(self, uv, h):
        d = self.rays(uv)
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = (h - self.C[2]) / d[:, 2]
        P = self.C[None, :] + lam[:, None] * d
        P[~(lam > 0)] = np.nan
        return P, d, lam


def _bgs_find(ctx, name, prefer):
    for r in ([prefer] if prefer else []) + [ctx.globals().get("DATASET_DIR"), ctx.SEARCH_DIR, "."]:
        if r and Path(r).is_dir():
            hits = sorted(Path(r).rglob(name))
            if hits:
                return hits[0]
    return None


def _bgs_maps(ctx, cam, W, H, step=8):
    """Per-pixel (on a coarse grid) expected ball diameter (px), on-pitch flag and metres per pixel (min / max axis)."""
    us = np.arange(step // 2, W, step); vs = np.arange(step // 2, H, step)
    U, V = np.meshgrid(us, vs); uv = np.c_[U.ravel(), V.ravel()].astype(float)
    P, d, lam = cam.ground(uv, ctx.BALL_H_M)
    rng = np.linalg.norm(P - cam.C, axis=1)
    d_exp = cam.K[0, 0] * 2 * ctx.BALL_H_M / rng
    m = ctx.BALL_BGS_PITCH_MARGIN_M
    onp = (P[:, 0] >= -m) & (P[:, 0] <= ctx.PITCH_LENGTH + m) & (P[:, 1] >= -m) & (P[:, 1] <= ctx.PITCH_WIDTH + m)
    Pu, _, _ = cam.ground(uv + [1, 0], ctx.BALL_H_M); Pv, _, _ = cam.ground(uv + [0, 1], ctx.BALL_H_M)
    a = np.linalg.norm(Pu - P, axis=1); b = np.linalg.norm(Pv - P, axis=1)
    shp = U.shape
    f = lambda x: np.nan_to_num(x, nan=0.0).reshape(shp)
    return dict(step=step, d_exp=f(d_exp), onp=(onp & np.isfinite(rng)).reshape(shp), mpp_min=f(np.minimum(a, b)), mpp_max=f(np.maximum(a, b)))


def _bgs_lookup(M, key, u, v):
    s = M["step"]; A = M[key]
    i = np.clip((np.asarray(v) // s).astype(int), 0, A.shape[0] - 1); j = np.clip((np.asarray(u) // s).astype(int), 0, A.shape[1] - 1)
    return A[i, j]


def bgs_blobs_camera(ctx, cid, video, cam, boxes_by_frame, f_first, f_last):
    """Blob detection on one camera, video frames f_first..f_last. Returns a DataFrame of blobs (before tracklet linking)."""
    cap = cv2.VideoCapture(str(video))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    M = _bgs_maps(ctx, cam, W, H)
    pitch = cv2.resize(M["onp"].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    K = ctx.BALL_BGS_K; s0 = max(0, f_first - K)
    cap.set(cv2.CAP_PROP_POS_FRAMES, s0)
    buf = {}; rows = []; skipped = 0; fr = s0
    def grey(im):
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(g, (ctx.BALL_BGS_BLUR, ctx.BALL_BGS_BLUR), 0) if ctx.BALL_BGS_BLUR else g
    while fr <= f_last + K:
        ok, im = cap.read()
        if not ok:
            break
        buf[fr] = grey(im)
        t = fr - K                                       # frame whose blobs can now be decided (needs t-K and t+K)
        if t >= f_first and (t - K) in buf and t in buf:
            g0, g1, g2 = buf[t - K], buf[t], buf[fr]
            if ctx.BALL_BGS_POLARITY == "bright":            # saturating subtraction keeps only the brighter-than-before part
                fg = cv2.min(cv2.subtract(g1, g0), cv2.subtract(g1, g2))
            else:
                fg = cv2.min(cv2.absdiff(g1, g0), cv2.absdiff(g1, g2))
            _, fg = cv2.threshold(fg, ctx.BALL_BGS_DIFF_THR, 1, cv2.THRESH_BINARY)
            fg &= pitch
            n, lab, st, cen = cv2.connectedComponentsWithStats(fg, connectivity=8)
            if n - 1 > ctx.BALL_BGS_MAX_BLOBS:
                skipped += 1
            elif n > 1:
                st, cen = st[1:], cen[1:]
                area = st[:, cv2.CC_STAT_AREA].astype(float); bw = st[:, 2].astype(float); bh = st[:, 3].astype(float)
                d_eq = np.sqrt(4 * area / np.pi)
                de = _bgs_lookup(M, "d_exp", cen[:, 0], cen[:, 1])
                lo, hi = ctx.BALL_BGS_SIZE_RANGE
                ok_ = (d_eq >= np.maximum(ctx.BALL_BGS_MIN_PX, lo * de)) & (d_eq <= np.maximum(hi * de, ctx.BALL_BGS_MIN_PX + 1))
                ok_ &= np.maximum(bw, bh) / np.maximum(np.minimum(bw, bh), 1) <= ctx.BALL_BGS_MAX_ELONG
                pb = boxes_by_frame.get(t)
                if pb is not None and len(pb) and ok_.any():
                    pw = (pb[:, 2] - pb[:, 0]) * ctx.BALL_BGS_PLAYER_PAD; ph = (pb[:, 3] - pb[:, 1]) * ctx.BALL_BGS_PLAYER_PAD
                    inside = ((cen[:, None, 0] >= pb[None, :, 0] - pw) & (cen[:, None, 0] <= pb[None, :, 2] + pw) &
                              (cen[:, None, 1] >= pb[None, :, 1] - ph) & (cen[:, None, 1] <= pb[None, :, 3] + ph)).any(axis=1)
                    ok_ &= ~inside
                for i in np.where(ok_)[0]:
                    rows.append((t, float(cen[i, 0]), float(cen[i, 1]), float(d_eq[i]), float(de[i])))
            buf.pop(t - K, None)
        fr += 1
    cap.release()
    df = pd.DataFrame(rows, columns=["vf", "u", "v", "d_eq", "d_exp"])
    df["camera_id"] = cid
    return df, dict(W=W, H=H, M=M, skipped=skipped, frames=fr - s0)


def bgs_tracklets(ctx, bl, cam, M):
    """Greedy frame-to-frame linking of one camera's blobs into tracklets (pixel space, constant-velocity prediction).
    Returns the blobs that belong to accepted tracklets, with tracklet id, position in it and a causal confidence."""
    if len(bl) == 0:
        return bl.assign(trk=[], pos=[], conf=[])
    P, _, _ = cam.ground(bl[["u", "v"]].to_numpy(float), ctx.BALL_H_M)
    bl = bl.assign(gx=P[:, 0], gy=P[:, 1]).reset_index(drop=True)
    vmax_px = ctx.BALL_BGS_MAX_SPEED / ctx.FPS / np.maximum(_bgs_lookup(M, "mpp_min", bl["u"], bl["v"]), 1e-3)
    by_f = {f: g.index.to_numpy() for f, g in bl.groupby("vf")}
    active, done = [], []                                 # tracklet = list of blob indices
    U = bl["u"].to_numpy(); V = bl["v"].to_numpy(); Fr = bl["vf"].to_numpy()
    for f in sorted(by_f):
        idx = list(by_f[f]); cost = []
        keep = []
        for ti, tr in enumerate(active):
            last = tr[-1]; gap = f - Fr[last]
            if gap > ctx.BALL_BGS_MAX_MISS + 1:
                done.append(tr); continue
            keep.append(tr)
        active = keep
        for ti, tr in enumerate(active):
            last = tr[-1]; gap = f - Fr[last]
            if len(tr) >= 2:
                p0 = tr[-2]; vel = np.array([U[last] - U[p0], V[last] - V[p0]]) / max(Fr[last] - Fr[p0], 1)
                pred = np.array([U[last], V[last]]) + vel * gap
                gate = ctx.BALL_BGS_LINK_PX * np.sqrt(gap) + ctx.BALL_BGS_LINK_VFRAC * np.hypot(*vel) * gap
            else:
                pred = np.array([U[last], V[last]]); gate = vmax_px[last] * gap + ctx.BALL_BGS_LINK_PX
            for bi in idx:
                d = np.hypot(U[bi] - pred[0], V[bi] - pred[1])
                if d <= gate:
                    cost.append((d / max(gate, 1e-6), ti, bi))
        used_t, used_b = set(), set()
        for c, ti, bi in sorted(cost):
            if ti in used_t or bi in used_b:
                continue
            active[ti].append(bi); used_t.add(ti); used_b.add(bi)
        for bi in idx:
            if bi not in used_b:
                active.append([bi])
    done += active
    out = []; gx = bl["gx"].to_numpy(); gy = bl["gy"].to_numpy(); n_ok = 0
    for tr in done:
        if len(tr) < ctx.BALL_BGS_MIN_LEN:
            continue
        tr = np.array(tr); ft = Fr[tr].astype(float)
        sp = np.hypot(np.diff(gx[tr]), np.diff(gy[tr])) / np.maximum(np.diff(ft), 1) * ctx.FPS
        if not np.isfinite(sp).any() or np.nanmedian(sp) < ctx.BALL_BGS_MIN_SPEED:
            continue
        if len(tr) >= 3:                                  # smoothness on frame-consecutive triples
            jerk = []
            for a, b, c in zip(tr[:-2], tr[1:-1], tr[2:]):
                if Fr[b] - Fr[a] == 1 and Fr[c] - Fr[b] == 1:
                    jerk.append(np.hypot(U[a] - 2 * U[b] + U[c], V[a] - 2 * V[b] + V[c]))
            if jerk and np.median(jerk) > ctx.BALL_BGS_MAX_JERK_PX:
                continue
        n_ok += 1
        for k, bi in enumerate(tr):
            n_seen = max(k + 1, ctx.BALL_BGS_MIN_LEN)        # causal: what was known when this candidate was released
            c = ctx.BALL_BGS_CONF_LO + (ctx.BALL_BGS_CONF_HI - ctx.BALL_BGS_CONF_LO) * min(1.0, (n_seen - ctx.BALL_BGS_MIN_LEN) / ctx.BALL_BGS_CONF_LEN)
            out.append((bi, n_ok, k, c))
    if not out:
        return bl.iloc[0:0].assign(trk=[], pos=[], conf=[])
    o = pd.DataFrame(out, columns=["bi", "trk", "pos", "conf"]).set_index("bi")
    return bl.loc[o.index].join(o)


def bgs_rows(ctx, cid, cand, cam, offset):
    """Accepted blobs -> rows with the Step 1 ball-row columns (rays, ground point at ball height, covariance)."""
    uv = cand[["u", "v"]].to_numpy(float)
    P, d, lam = cam.ground(uv, ctx.BALL_H_M)
    e = 0.5
    Pa, _, _ = cam.ground(uv + [e, 0], ctx.BALL_H_M); Pb, _, _ = cam.ground(uv - [e, 0], ctx.BALL_H_M)
    Pc, _, _ = cam.ground(uv + [0, e], ctx.BALL_H_M); Pd, _, _ = cam.ground(uv - [0, e], ctx.BALL_H_M)
    Ju = (Pa - Pb)[:, :2] / (2 * e); Jv = (Pc - Pd)[:, :2] / (2 * e)
    s2 = ctx.BALL_BGS_PIX_SIGMA ** 2 + (0.1 * cand["d_eq"].to_numpy()) ** 2
    r = (cand["d_eq"].to_numpy() / 2).clip(1.0)
    fi = cand["vf"].to_numpy(int) + int(offset)
    return pd.DataFrame(dict(
        camera_id=cid, frame_idx=fi, track_id=-1, role="ball",
        x1=uv[:, 0] - r, y1=uv[:, 1] - r, x2=uv[:, 0] + r, y2=uv[:, 1] + r, cx=uv[:, 0], cy=uv[:, 1], foot_x=uv[:, 0], foot_y=uv[:, 1],
        confidence=cand["conf"].to_numpy(float), truncated=False, on_pitch=True,
        world_x=P[:, 0], world_y=P[:, 1], world_z=P[:, 2],
        cov_xx=(Ju[:, 0] ** 2 + Jv[:, 0] ** 2) * s2, cov_xy=(Ju[:, 0] * Ju[:, 1] + Jv[:, 0] * Jv[:, 1]) * s2,
        cov_yy=(Ju[:, 1] ** 2 + Jv[:, 1] ** 2) * s2,
        ray_ox=cam.C[0], ray_oy=cam.C[1], ray_oz=cam.C[2], ray_dx=d[:, 0], ray_dy=d[:, 1], ray_dz=d[:, 2],
        time_s=fi / ctx.FPS, emb_idx=-1, ball_rank=50, ball_src="bgs",
        bgs_track=cand["trk"].to_numpy(int), bgs_pos=cand["pos"].to_numpy(int)))


def run_ball_bgs(ctx, all_tracks, ball_det):
    """All cameras: blobs -> tracklets -> ball rows. Returns (rows DataFrame, per-camera stats)."""
    _off = {int(k): int(v) for k, v in (ctx.CAM_SYNC_OFFSETS or {}).items()}
    cache, meta_p = ctx.OUTPUT_DIR / "ball_bgs_candidates.csv", ctx.OUTPUT_DIR / "ball_bgs_meta.json"
    rng_key = {int(c): [int(g["frame_idx"].min()) - _off.get(int(c), 0), int(g["frame_idx"].max()) - _off.get(int(c), 0)]
               for c, g in all_tracks.groupby("camera_id")}
    meta = dict(ranges={str(k): v for k, v in rng_key.items()},
                params={k: (list(v) if isinstance(v, tuple) else v) for k, v in ctx.globals().items()
                        if k.startswith("BALL_BGS_") and k not in ("BALL_BGS_REUSE", "BALL_BGS_THREADS", "BALL_BGS_COMPARE",
                                                                   "BALL_BGS_VIDEO_DIR", "BALL_BGS_CALIB_DIR", "BALL_BGS_VIDEO_NAMES")})
    meta = json.loads(json.dumps(meta, default=str))
    if ctx.BALL_BGS_REUSE and cache.exists() and meta_p.exists() and json.loads(meta_p.read_text()) == meta:
        old = pd.read_csv(cache)                          # stored in VIDEO frame numbers: apply today's sync offsets
        old["frame_idx"] = old["frame_idx"] + old["camera_id"].map(lambda c: _off.get(int(c), 0)).astype(int)
        old["time_s"] = old["frame_idx"] / ctx.FPS
        print(f"  reusing {cache.name}: {len(old):,} candidates (same frame range and settings)")
        return old, {}
    out, stats = [], {}
    pl = all_tracks[all_tracks["role"] != "ball"]
    def one(cid):
        video = _bgs_find(ctx, ctx.BALL_BGS_VIDEO_NAMES.get(cid, f"cam{cid}.mp4"), ctx.BALL_BGS_VIDEO_DIR)
        cpath = _bgs_find(ctx, f"calib3d_cam{cid}.json", ctx.BALL_BGS_CALIB_DIR)
        if video is None or cpath is None:
            return cid, None, f"{ctx.BALL_BGS_VIDEO_NAMES.get(cid) if video is None else f'calib3d_cam{cid}.json'} not found"
        cam = _BgsCam(cpath); off = _off.get(cid, 0)
        g = pl[pl["camera_id"] == cid]
        boxes = {int(f) - off: gg[["x1", "y1", "x2", "y2"]].to_numpy(float) for f, gg in g.groupby("frame_idx")}
        a, b = rng_key[cid]
        t0 = time.time()
        bl, info = bgs_blobs_camera(ctx, cid, video, cam, boxes, a, b)
        acc = bgs_tracklets(ctx, bl, cam, info["M"])
        rows = bgs_rows(ctx, cid, acc, cam, off) if len(acc) else None
        de = info["M"]["d_exp"][info["M"]["onp"]]
        return cid, rows, dict(frames=info["frames"], blobs=len(bl), blobs_per_frame=len(bl) / max(info["frames"], 1),
                               tracklets=int(acc["trk"].nunique()) if len(acc) else 0, candidates=len(acc),
                               skipped_frames=info["skipped"], d_exp=(float(np.percentile(de, 5)), float(np.percentile(de, 95))),
                               d_eq_med=float(acc["d_eq"].median()) if len(acc) else np.nan, s=time.time() - t0)
    cams = sorted(int(c) for c in all_tracks["camera_id"].unique())
    with ThreadPoolExecutor(max_workers=max(1, min(ctx.BALL_BGS_THREADS, len(cams)))) as ex:
        for cid, rows, st in ex.map(one, cams):
            stats[cid] = st
            if rows is not None:
                out.append(rows)
    allr = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    if len(allr) and all(not isinstance(v, str) for v in stats.values()):
        allr.assign(frame_idx=allr["frame_idx"] - allr["camera_id"].map(lambda c: _off.get(int(c), 0)).astype(int)).to_csv(cache, index=False)
        meta_p.write_text(json.dumps(meta))
    return allr, stats


def bgs_report(ctx, bgs, ball_det, stats):
    """No ground truth needed: how many frames the blobs add, and whether they agree with the detector where both exist."""
    for cid, st in sorted(stats.items()):
        if isinstance(st, str):
            print(f"  cam{cid}: skipped ({st})"); continue
        print(f"  cam{cid}: {st['frames']:,} frames in {st['s']:.0f} s | blobs {st['blobs_per_frame']:.1f}/frame -> {st['tracklets']} tracklets, "
              f"{st['candidates']:,} candidates | expected ball Ø {st['d_exp'][0]:.1f}-{st['d_exp'][1]:.1f} px, blobs kept Ø {st['d_eq_med']:.1f} px"
              + (f" | {st['skipped_frames']} frames skipped (too many blobs)" if st['skipped_frames'] else ""))
    if len(bgs) == 0:
        return
    det = ball_det[ball_det.get("ball_src", pd.Series("det", index=ball_det.index)).fillna("det") != "bgs"]
    det = det[det["confidence"] >= ctx.BALL_MIN_CONF]
    for cid, g in bgs.groupby("camera_id"):
        d = det[det["camera_id"] == cid]
        j = g.merge(d[["frame_idx", "cx", "cy"]], on="frame_idx", how="left", suffixes=("", "_d"))
        both = j.dropna(subset=["cx_d"])
        dist = np.hypot(both["cx"] - both["cx_d"], both["cy"] - both["cy_d"]).groupby(both.index).min() if len(both) else pd.Series(dtype=float)
        new_f = len(set(g["frame_idx"]) - set(d["frame_idx"]))
        print(f"    cam{cid}: frames with a bgs candidate {g['frame_idx'].nunique():,} | without any detector ball (conf ≥ {ctx.BALL_MIN_CONF}) {new_f:,} | "
              f"where both exist, bgs within 5 px of a detector box: {(dist < 5).mean() * 100 if len(dist) else float('nan'):.0f}% "
              f"(median {dist.median() if len(dist) else float('nan'):.1f} px)")
    print("    -> a camera where bgs rarely agrees with the detector (and the detector is right there) produces false blobs: "
          "raise BALL_BGS_MIN_LEN / BALL_BGS_DIFF_THR for it")


def ball_motion_candidates(ctx):
    """Notebook cell 36."""


    ctx.BALL_BGS_DONE = False
    if ctx.BALL_BGS and ctx.BALL_V2:
        print("Ball motion candidates (fixed cameras, background subtraction):")
        _t0 = time.time()
        try:
            ball_bgs, _bgs_stats = run_ball_bgs(ctx, ctx.all_tracks, ctx.ball_det)
        except Exception as _e:                                    # optional input: never stop the fusion
            ball_bgs, _bgs_stats = pd.DataFrame(), {}
            print(f"  ⚠ skipped ({type(_e).__name__}: {_e})")
        bgs_report(ctx, ball_bgs, ctx.ball_det, _bgs_stats)
        if len(ball_bgs):
            if "ball_src" not in ctx.ball_det.columns:
                ctx.ball_det["ball_src"] = "det"
            ctx.ball_det_nobgs = ctx.ball_det.copy()
            ctx.ball_det = pd.concat([ctx.ball_det, ball_bgs[[c for c in ball_bgs.columns if c in ctx.ball_det.columns or c in ("ball_src", "bgs_track", "bgs_pos")]]],
                                 ignore_index=True)
            ctx.BALL_BGS_DONE = True
            print(f"  -> {len(ball_bgs):,} motion candidates added to the ball rows ({time.time() - _t0:.0f} s); "
                  f"BALL_BGS_COMPARE = {ctx.BALL_BGS_COMPARE}")
        else:
            print("  no motion candidates (videos / calibrations not found, or nothing passed the filters)")
    else:
        print("Ball motion candidates off (BALL_BGS = False)")
