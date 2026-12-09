"""Homography (ground landmarks + centre-circle + touchline points) and per-camera camera model.
Source: 03 cell 13. Writes H_camX.npy and calib_camX.json into OUT_DIR.

The notebook's globals used here (cfg, L, W, CY, R_CIRCLE, LANDMARKS, PIX, CIRC, SIDES, INFO, OUT) come from ctx.
"""
from __future__ import annotations

import json

import cv2
import numpy as np
from scipy.optimize import least_squares

MIN_KEEP = 5


def apply_H(H, uv):
    p = np.c_[uv, np.ones(len(uv))] @ H.T
    return p[:, :2] / p[:, 2:3]


def circ_C(ctx):
    """CIRC_C = np.array([L / 2, CY]) of the notebook."""
    return np.array([ctx.pitch.L / 2, ctx.pitch.CY])


def circ_resid_m(ctx, H, cuv):
    return np.linalg.norm(apply_H(H, np.asarray(cuv, float)) - circ_C(ctx), axis=1) - ctx.pitch.R_CIRCLE


def fit_H(ctx, uv, xy, cuv=None, sides=None, init=None):
    # sides: {"A": pixels on y=0, "B": pixels on y=W}; x is deliberately unconstrained.
    cfg = ctx.cfg; L, W, CY = ctx.pitch.L, ctx.pitch.W, ctx.pitch.CY
    MIN_CIRCLE = cfg.CIRCLE_MIN_USED; CIRC_C = circ_C(ctx)
    Hwp, _ = cv2.findHomography(np.asarray(xy, np.float64), np.asarray(uv, np.float64), 0)
    if Hwp is None or not np.isfinite(Hwp).all(): return None
    cuv = None if cuv is None or len(cuv) < MIN_CIRCLE else np.asarray(cuv, float)
    sides = sides or {}
    a = np.asarray(sides.get("A", []), float).reshape(-1, 2); b = np.asarray(sides.get("B", []), float).reshape(-1, 2)
    if len(a) < cfg.SIDELINE_MIN_USED: a = np.zeros((0, 2))
    if len(b) < cfg.SIDELINE_MIN_USED: b = np.zeros((0, 2))
    if cuv is None and not len(a) and not len(b): return np.linalg.inv(Hwp) / np.linalg.inv(Hwp)[2, 2]
    Hwp = Hwp / Hwp[2, 2]; xy = np.asarray(xy, float); uv = np.asarray(uv, float)
    p0, p1, p2 = apply_H(Hwp, np.array([CIRC_C, CIRC_C + [1, 0], CIRC_C + [0, 1]]))
    s_px = float(np.sqrt(abs(np.linalg.det(np.array([p1 - p0, p2 - p0])))))
    nres = 2 * len(xy) + (0 if cuv is None else len(cuv)) + len(a) + len(b)
    def res(p):
        Hw = np.append(p, 1.0).reshape(3, 3)
        try: Hi = np.linalg.inv(Hw)
        except np.linalg.LinAlgError: return np.full(nres, 1e6)
        parts = [(apply_H(Hw, xy) - uv).ravel()]
        if cuv is not None: parts.append(circ_resid_m(ctx, Hi, cuv) * s_px * cfg.CIRCLE_WEIGHT)
        if len(a): parts.append(apply_H(Hi, a)[:, 1] * s_px * cfg.SIDELINE_WEIGHT)
        if len(b): parts.append((apply_H(Hi, b)[:, 1] - W) * s_px * cfg.SIDELINE_WEIGHT)
        r = np.concatenate(parts); return r if np.isfinite(r).all() else np.full(nres, 1e6)
    Mx = np.array([[-1, 0, L], [0, 1, 0], [0, 0, 1.0]]); My = np.array([[1, 0, 0], [0, -1, 2 * CY], [0, 0, 1.0]])
    starts = [Hwp] + ([Hwp @ M for M in (Mx, My, Mx @ My)] if cuv is not None else []) + ([init] if init is not None else [])
    best = None
    for H0 in starts:
        H0 = H0 / H0[2, 2]
        try: sol = least_squares(res, H0.ravel()[:8], method="lm", x_scale="jac", max_nfev=400)
        except Exception: continue
        if np.isfinite(sol.cost) and (best is None or sol.cost < best.cost): best = sol
    if best is None: return None
    H = np.linalg.inv(np.append(best.x, 1.0).reshape(3, 3)); return H / H[2, 2]


def robust_H(ctx, uv, xy, cuv=None, sides=None):
    keep = list(range(len(uv)))
    while True:
        H = fit_H(ctx, uv[keep], xy[keep], cuv, sides)
        if H is None: return None, keep
        e = np.linalg.norm(apply_H(np.linalg.inv(H), xy[keep]) - uv[keep], axis=1)
        if e.max() <= ctx.cfg.H_THR_PX or len(keep) <= MIN_KEEP: return H, keep
        keep.pop(int(np.argmax(e)))


def loo_errors_m(ctx, uv, xy, cuv=None, sides=None):
    if len(uv) < 5: return np.full(len(uv), np.nan)
    Hf = fit_H(ctx, uv, xy, cuv, sides); init0 = None if Hf is None else np.linalg.inv(Hf)
    out = []
    for i in range(len(uv)):
        m = np.arange(len(uv)) != i; H = fit_H(ctx, uv[m], xy[m], cuv, sides, init0)
        out.append(np.nan if H is None else np.linalg.norm(apply_H(H, uv[i:i + 1])[0] - xy[i]))
    return np.array(out)


def K_of(f, w, h): return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


def pnp_pose(obj, uv, K, dist):
    need = 4 if np.ptp(obj[:, 2]) < 1e-6 else 6
    if len(obj) < need: return None
    try: ok, rvec, tvec = cv2.solvePnP(obj, uv, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    except cv2.error: return None
    if not ok: return None
    R, _ = cv2.Rodrigues(rvec); Xc = obj @ R.T + tvec.ravel(); C = -R.T @ tvec.ravel()
    if (Xc[:, 2] <= 0).any() or C[2] <= 0: return None                  # points behind the camera / camera below ground
    e = np.linalg.norm(cv2.projectPoints(obj, rvec, tvec, K, dist)[0].reshape(-1, 2) - uv, axis=1)
    return rvec, tvec, e


def scan_focal(obj, uv, w, h):
    fs = np.geomspace(0.25 * w, 8 * w, 240); rms = np.full(len(fs), np.inf)
    for i, f in enumerate(fs):
        r = pnp_pose(obj, uv, K_of(f, w, h), np.zeros(5))
        if r is not None: rms[i] = np.sqrt(np.mean(r[2] ** 2))
    return fs, rms


def refine_K(ctx, obj, uv, w, h, f0):
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO
             | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    if not ctx.cfg.ESTIMATE_DISTORTION: flags |= cv2.CALIB_FIX_K1
    try:
        _, K, dist, _, _ = cv2.calibrateCamera([obj.astype(np.float32)], [uv.astype(np.float32).reshape(-1, 1, 2)], (w, h), K_of(f0, w, h), np.zeros((5, 1)), flags=flags)
    except cv2.error:
        return K_of(f0, w, h), np.zeros(5)
    K = np.asarray(K); dist = np.asarray(dist).ravel()
    return (K, dist) if 0.2 * w < K[0, 0] < 10 * w else (K_of(f0, w, h), np.zeros(5))


def calibrate(ctx, obj, uv, w, h, known=None):
    keep = list(range(len(obj))); prof = None
    while True:
        o, u = obj[keep], uv[keep]
        if known is not None:
            K, dist = known; r = pnp_pose(o, u, K, dist)
        else:
            fs, rms = scan_focal(o, u, w, h)
            if not np.isfinite(rms).any(): return None
            prof = (fs, rms); K, dist = refine_K(ctx, o, u, w, h, fs[int(np.argmin(rms))]); r = pnp_pose(o, u, K, dist)
        if r is None: return None
        rvec, tvec, e = r
        need = 4 if np.ptp(o[:, 2]) < 1e-6 else 6
        if e.max() <= ctx.cfg.CAL_THR_PX or len(keep) <= need + 2: break
        keep.pop(int(np.argmax(e)))
    return dict(K=K, dist=dist, rvec=rvec, tvec=tvec, err=e, keep=keep, profile=prof)


def solve_all(ctx):
    """03 cell 13, the loop over cameras: homography, camera model, files, console summary. Returns RES."""
    cfg, OUT, INFO = ctx.cfg, ctx.OUT, ctx.INFO
    L, W, LANDMARKS = ctx.pitch.L, ctx.pitch.W, ctx.pitch.LANDMARKS
    PIX, CIRC, SIDES = ctx.PIX, ctx.CIRC, ctx.SIDES
    MIN_CIRCLE = cfg.CIRCLE_MIN_USED
    RES = {}
    for c in ctx.CAMS:
        pts = PIX.get(c, {})
        if len(pts) < 4: print(f"[{c}] skipped – only {len(pts)} landmarks"); continue
        names = list(pts); obj = np.array([LANDMARKS[n]["xyz"] for n in names], float); uv = np.array([pts[n] for n in names], float)
        w, h = INFO[c]["w"], INFO[c]["h"]; r = dict(names=names, obj=obj, uv=uv, warn=[])
        # ── homography (ground landmarks + centre-circle outline points) ──
        # notebook: `... if "CIRC" in globals() else np.zeros((0, 2))` - CIRC always exists after cell 11, so the first branch
        cuv = np.array(CIRC.get(c, []), float).reshape(-1, 2) if CIRC is not None else np.zeros((0, 2))
        cuv = cuv if len(cuv) >= MIN_CIRCLE else None; r["n_circle"] = 0 if cuv is None else len(cuv)
        g = np.flatnonzero(obj[:, 2] == 0)
        sides = {s: np.asarray(SIDES.get(c, {}).get(s, []), float).reshape(-1, 2) for s in ("A", "B")}
        sides = {s: v for s, v in sides.items() if len(v) >= cfg.SIDELINE_MIN_USED}
        r["n_side_A"], r["n_side_B"] = len(sides.get("A", [])), len(sides.get("B", []))
        if len(g) >= 4:
            H, kp = robust_H(ctx, uv[g], obj[g, :2], cuv, sides)
            if H is None: print(f"[{c}] homography failed (degenerate landmarks – collinear?)"); r["H"] = None
            else:
                gi = g[kp]; r.update(H=H, H_used=[names[i] for i in gi], H_dropped=[names[i] for i in g if i not in gi])
                em = np.linalg.norm(apply_H(H, uv[gi]) - obj[gi, :2], axis=1); ep = np.linalg.norm(apply_H(np.linalg.inv(H), obj[gi, :2]) - uv[gi], axis=1)
                loo = loo_errors_m(ctx, uv[gi], obj[gi, :2], cuv, sides)
                hull = cv2.contourArea(cv2.convexHull(obj[gi, :2].astype(np.float32)))
                r.update(H_err_m=em, H_err_px=ep, H_loo_m=loo, hull_m2=float(hull))
                if cuv is not None: r["circ_err_m"] = np.abs(circ_resid_m(ctx, H, cuv))
                if r["n_side_A"]: r["side_A_err_m"] = np.abs(apply_H(H, sides["A"])[:, 1])
                if r["n_side_B"]: r["side_B_err_m"] = np.abs(apply_H(H, sides["B"])[:, 1] - W)
                np.save(OUT / f"H_{c}.npy", H)
                if np.nanmean(loo) > 0.5: r["warn"].append("homography uncertain (LOO > 0.5 m): more / better spread landmarks")
                if hull < 0.15 * L * W: r["warn"].append(f"landmarks cover only {hull / (L * W):.0%} of the pitch: positions outside that area are extrapolated")
        else:
            r["H"] = None; print(f"[{c}] need ≥ 4 ground landmarks for the homography (have {len(g)})")
        # ── camera model (all landmarks) ──
        known = None
        if cfg.INTRINSICS and c in cfg.INTRINSICS:
            k = cfg.INTRINSICS[c]; known = (np.array([[k["fx"], 0, k["cx"]], [0, k.get("fy", k["fx"]), k["cy"]], [0, 0, 1.0]]), np.array(k.get("dist", [0] * 5), float))
        cal = calibrate(ctx, obj, uv, w, h, known)
        if cal is None: r["cal"] = None; r["warn"].append("camera model failed (need ≥ 4 coplanar or ≥ 6 landmarks, camera above ground and in front of the points)")
        else:
            R, _ = cv2.Rodrigues(cal["rvec"]); C = (-R.T @ cal["tvec"]).ravel(); P = cal["K"] @ np.c_[R, cal["tvec"]]
            r["cal"] = dict(cal, R=R, C=C, P=P, used=[names[i] for i in cal["keep"]], dropped=[names[i] for i in range(len(names)) if i not in cal["keep"]])
            if cal["profile"] is not None:
                fs, rms = cal["profile"]; ok = rms <= rms.min() * 1.15 + 0.5
                if fs[ok].max() / fs[ok].min() > 1.5: r["warn"].append("focal length poorly constrained (flat error curve): add goal-post tops / more spread landmarks, or give INTRINSICS")
                if np.argmin(rms) in (0, len(rms) - 1): r["warn"].append("best focal length at the edge of the scanned range")
            if np.ptp(obj[cal["keep"], 2]) < 1e-6 and known is None: r["warn"].append("only ground landmarks → focal length / camera height are weakly determined (fine for H, risky for triangulation)")
            json.dump(dict(cam=c, image_size=[w, h], K=cal["K"].tolist(), dist=cal["dist"].tolist(), rvec=cal["rvec"].ravel().tolist(), tvec=cal["tvec"].ravel().tolist(),
                           R=R.tolist(), camera_center_m=C.tolist(), P=P.tolist(), intrinsics_source="given" if known else "estimated",
                           landmarks_used=r["cal"]["used"], landmarks_dropped=r["cal"]["dropped"],
                           H_file=f"H_{c}.npy", H_expects="raw (distorted) video pixels → pitch meters",
                           note="triangulation: u = cv2.undistortPoints(uv, K, dist, P=K); X = cv2.triangulatePoints(P1, P2, u1, u2)"), open(OUT / f"calib_{c}.json", "w"), indent=1)
        RES[c] = r
        # ── console summary ──
        s = f"[{c}] {len(names)} landmarks ({len(g)} ground, {len(names) - len(g)} elevated)" + (f" + {r['n_circle']} circle pts" if r["n_circle"] else "") + (f" + {r['n_side_A']}+{r['n_side_B']} touchline pts" if r["n_side_A"] or r["n_side_B"] else "")
        if r.get("H") is not None:
            s += f" · H: {len(r['H_used'])} used" + (f", dropped {r['H_dropped']}" if r["H_dropped"] else "") + f", mean {r['H_err_m'].mean():.2f} m (max {r['H_err_m'].max():.2f}), LOO {np.nanmean(r['H_loo_m']):.2f} m" + (f", circle fit {r['circ_err_m'].mean():.2f} m" if "circ_err_m" in r else "")
        if r["cal"] is not None:
            K = r["cal"]["K"]; s += f" · camera: f={K[0, 0]:.0f}px (HFOV {np.degrees(2 * np.arctan(w / (2 * K[0, 0]))):.0f}°), RMS {np.sqrt(np.mean(r['cal']['err'] ** 2)):.1f}px, at (x,y,z)=({C[0]:.1f}, {C[1]:.1f}, {C[2]:.1f}) m"
        print(s)
        for wmsg in r["warn"]: print("    ⚠️", wmsg)
    ctx.RES = RES
    return RES
