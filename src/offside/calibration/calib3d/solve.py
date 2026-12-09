"""Joint 3D solve: ONE lens model per group (default: all cameras) + one pose per camera (bundle adjustment).
Source: 04 cell 12. Writes calib3d_camX.json and calib3d_all.json into OUT_DIR.

Every function of the cell takes ctx first (it replaces the notebook globals CAMS, SIZE, KNOWN, GROUPS, G_OF, NB, POSE0, NPAR,
PIX, CIRC, SIDES, HOMO, LANDMARKS, cfg). scipy receives them through functools.partial; the numbers are the same.
"""
from __future__ import annotations

import json
from functools import partial

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .geometry import Kmat, Rmat, project_pts, undistort_norm
from .load2d import n_side


def setup_parameters(ctx):
    """04 cell 12, first lines: lens groups and the parameter layout."""
    cfg, CAMS = ctx.cfg, ctx.CAMS
    KNOWN = {}
    for c, k in (cfg.KNOWN_INTRINSICS or {}).items():
        if c in CAMS:
            d = list(k.get("dist", [0] * 5)) + [0] * 5
            if any(abs(v) > 1e-9 for v in (d[2], d[3], d[4])): print(f"⚠️ {c}: p1, p2, k3 of the given distortion are ignored (radial k1, k2 only)")
            KNOWN[c] = (float(k["fx"]), float(k["cx"]), float(k["cy"]), float(d[0]), float(d[1]))
    GROUPS = [[c for c in g if c in CAMS and c not in KNOWN] for g in (cfg.INTRINSIC_GROUPS or [list(CAMS)])]
    GROUPS = [g for g in GROUPS if g]
    G_OF = {c: gi for gi, g in enumerate(GROUPS) for c in g}
    NB = 1 + int(cfg.ESTIMATE_K1) + int(cfg.ESTIMATE_K2) + 2 * int(cfg.ESTIMATE_PRINCIPAL_POINT)            # parameters per lens: f/width, [k1], [k2], [dcx, dcy]
    NI = NB * len(GROUPS)
    POSE0 = {c: NI + 6 * i for i, c in enumerate(CAMS)}
    NPAR = NI + 6 * len(CAMS)
    ctx.KNOWN, ctx.GROUPS, ctx.G_OF, ctx.NB, ctx.NI, ctx.POSE0, ctx.NPAR = KNOWN, GROUPS, G_OF, NB, NI, POSE0, NPAR


def intr(ctx, c, p):
    cfg = ctx.cfg
    if c in ctx.KNOWN: return ctx.KNOWN[c]
    NB = ctx.NB
    b = p[ctx.G_OF[c] * NB:(ctx.G_OF[c] + 1) * NB]; w, h = ctx.SIZE[c]; i = 1; k1 = k2 = 0.0; dcx = dcy = 0.0
    if cfg.ESTIMATE_K1: k1 = b[i]; i += 1
    if cfg.ESTIMATE_K2: k2 = b[i]; i += 1
    if cfg.ESTIMATE_PRINCIPAL_POINT: dcx, dcy = b[i], b[i + 1]
    return b[0] * w, w / 2 + dcx * w, h / 2 + dcy * h, k1, k2


def pose(ctx, c, p): return p[ctx.POSE0[c]:ctx.POSE0[c] + 3], p[ctx.POSE0[c] + 3:ctx.POSE0[c] + 6]
def centre(ctx, c, p): rv, tv = pose(ctx, c, p); return -Rmat(ctx, rv).T @ tv


def ground_from_pixels_p(ctx, uv, c, p):
    # ray of every pixel (distortion removed) ∩ the plane z = 0 → pitch (n, 3) and a validity mask (ray must point down)
    f, cx, cy, k1, k2 = intr(ctx, c, p); rv, tv = pose(ctx, c, p); R = Rmat(ctx, rv); C = -R.T @ tv
    n = undistort_norm(uv, f, cx, cy, k1, k2); dw = np.c_[n, np.ones(len(n))] @ R
    s = -C[2] / np.where(np.abs(dw[:, 2]) < 1e-9, 1e-9, dw[:, 2]); return C + s[:, None] * dw, s > 0


def m_per_px(ctx, uv, c, p):
    uv = np.asarray(uv, float).reshape(-1, 2); X0, _ = ground_from_pixels_p(ctx, uv, c, p)
    X1, _ = ground_from_pixels_p(ctx, uv + [1, 0], c, p); X2, _ = ground_from_pixels_p(ctx, uv + [0, 1], c, p)
    J = np.stack([X1[:, :2] - X0[:, :2], X2[:, :2] - X0[:, :2]], axis=2)
    return np.sqrt(np.abs(np.linalg.det(J))) + 1e-9


def circ_C(ctx):
    """CIRC_C = np.array([L / 2, CY]) of the notebook."""
    return np.array([ctx.pitch.L / 2, ctx.pitch.CY])


def hull_pixels(ctx, c):
    # pixel area covered by ground evidence in camera c (ground landmarks, circle and touchline clicks): inside it the 2D homography is trusted
    PIX, CIRC, SIDES, LANDMARKS = ctx.PIX, ctx.CIRC, ctx.SIDES, ctx.pitch.LANDMARKS
    P = [PIX[c][n] for n in PIX.get(c, {}) if LANDMARKS[n]["xyz"][2] == 0] + CIRC.get(c, []) + SIDES.get(c, {}).get("A", []) + SIDES.get(c, {}).get("B", [])
    return None if len(P) < 4 else cv2.convexHull(np.array(P, np.float32))


def h_grid(ctx, c, n):
    L, W, HOMO = ctx.pitch.L, ctx.pitch.W, ctx.HOMO
    hull = hull_pixels(ctx, c)
    if hull is None or c not in HOMO: return np.zeros((0, 2)), np.zeros((0, 3))
    x0, y0 = hull.reshape(-1, 2).min(0); x1, y1 = hull.reshape(-1, 2).max(0)
    g = np.array([(u, v) for v in np.linspace(y0, y1, 16) for u in np.linspace(x0, x1, 22) if cv2.pointPolygonTest(hull, (float(u), float(v)), False) >= 0], float).reshape(-1, 2)
    if len(g) > n: g = g[np.linspace(0, len(g) - 1, n).astype(int)]
    xy = apply_H(HOMO[c], g) if len(g) else np.zeros((0, 2)); ok = (xy[:, 0] > -3) & (xy[:, 0] < L + 3) & (xy[:, 1] > -3) & (xy[:, 1] < W + 3) if len(g) else np.zeros(0, bool)
    return g[ok], np.c_[xy[ok], np.zeros(ok.sum())]


def apply_H(H, uv):
    p = np.c_[uv, np.ones(len(uv))] @ H.T
    return p[:, :2] / p[:, 2:3]


def build_data(ctx, exclude=frozenset(), drop=frozenset(), use_h_grid=None):
    # per camera: arrays of observations + their ids (so single observations can be dropped / held out)
    cfg, PIX, CIRC, SIDES, LANDMARKS = ctx.cfg, ctx.PIX, ctx.CIRC, ctx.SIDES, ctx.pitch.LANDMARKS
    use_h_grid = cfg.USE_H_GRID if use_h_grid is None else use_h_grid; data = {}
    for c in ctx.CAMS:
        lm = [n for n in PIX.get(c, {}) if n not in exclude and ("lm", c, n) not in drop]
        d = dict(lm_ids=[("lm", c, n) for n in lm], lm_X=np.array([LANDMARKS[n]["xyz"] for n in lm], float).reshape(-1, 3), lm_uv=np.array([PIX[c][n] for n in lm], float).reshape(-1, 2))
        ci = [i for i in range(len(CIRC.get(c, []))) if ("circ", c, i) not in drop] if len(CIRC.get(c, [])) >= cfg.CIRCLE_MIN_USED else []
        d.update(circ_ids=[("circ", c, i) for i in ci], circ_uv=np.array([CIRC[c][i] for i in ci], float).reshape(-1, 2))
        for s in ("A", "B"):
            si = [i for i in range(n_side(ctx, c, s)) if ("side" + s, c, i) not in drop] if n_side(ctx, c, s) >= cfg.SIDELINE_MIN_USED else []
            d.update({f"s{s}_ids": [("side" + s, c, i) for i in si], f"s{s}_uv": np.array([SIDES[c][s][i] for i in si], float).reshape(-1, 2)})
        gu, gX = h_grid(ctx, c, cfg.H_GRID_N) if use_h_grid else (np.zeros((0, 2)), np.zeros((0, 3)))
        d.update(hg_uv=gu, hg_X=gX); data[c] = d
    return data


def make_scales(ctx, p, data):
    # px per metre of every ground-constraint pixel (fixed during one solve) → residuals in metres become pixel-like numbers
    return {c: {k: (1.0 / m_per_px(ctx, d[k + "_uv"], c, p) if len(d[k + "_uv"]) else np.zeros(0)) for k in ("circ", "sA", "sB")} for c, d in data.items()}


def residual_parts(ctx, p, data, SC):
    # {cam: {type: residual array}}, everything in (pixel-equivalent) units and already weighted
    cfg, W, R_CIRCLE = ctx.cfg, ctx.pitch.W, ctx.pitch.R_CIRCLE
    CIRC_C = circ_C(ctx)
    out = {}
    for c, d in data.items():
        f, cx, cy, k1, k2 = intr(ctx, c, p); rv, tv = pose(ctx, c, p); o = {}
        if len(d["lm_uv"]):
            uvp, z = project_pts(ctx, d["lm_X"], rv, tv, f, cx, cy, k1, k2); r = uvp - d["lm_uv"]; r[z <= 0.5] = 1e3; o["lm"] = r * cfg.LANDMARK_WEIGHT
        if len(d["circ_uv"]):
            X, ok = ground_from_pixels_p(ctx, d["circ_uv"], c, p); r = (np.linalg.norm(X[:, :2] - CIRC_C, axis=1) - R_CIRCLE) * SC[c]["circ"] * cfg.CIRCLE_WEIGHT; r[~ok] = 1e3; o["circ"] = r
        for s, y0 in (("A", 0.0), ("B", W)):
            if len(d[f"s{s}_uv"]):
                X, ok = ground_from_pixels_p(ctx, d[f"s{s}_uv"], c, p); r = (X[:, 1] - y0) * SC[c]["s" + s] * cfg.SIDELINE_WEIGHT; r[~ok] = 1e3; o["side" + s] = r
        if len(d["hg_uv"]):
            uvp, z = project_pts(ctx, d["hg_X"], rv, tv, f, cx, cy, k1, k2); r = uvp - d["hg_uv"]; r[z <= 0.5] = 1e3; o["hg"] = r * cfg.H_GRID_WEIGHT
        out[c] = o
    return out


def residual_vec(ctx, p, data, SC):
    parts = residual_parts(ctx, p, data, SC); return np.concatenate([np.asarray(v).ravel() for c in data for v in parts[c].values()] or [np.zeros(0)])


def bounds(ctx):
    cfg, NB, NPAR = ctx.cfg, ctx.NB, ctx.NPAR
    lo, hi = np.full(NPAR, -np.inf), np.full(NPAR, np.inf)
    for g in range(len(ctx.GROUPS)):
        i = g * NB; lo[i], hi[i] = 0.2, 8.0; i += 1
        if cfg.ESTIMATE_K1: lo[i], hi[i] = -0.8, 0.8; i += 1
        if cfg.ESTIMATE_K2: lo[i], hi[i] = -0.8, 0.8; i += 1
        if cfg.ESTIMATE_PRINCIPAL_POINT: lo[i:i + 2], hi[i:i + 2] = -0.15, 0.15
    return lo, hi


def solve_ba(ctx, p0, data, SC, max_nfev=200):
    lo, hi = bounds(ctx); p0 = np.clip(p0, lo + 1e-9, hi - 1e-9)
    return least_squares(partial(residual_vec, ctx), p0, args=(data, SC), bounds=(lo, hi), loss="soft_l1", f_scale=ctx.cfg.ROBUST_SCALE_PX, x_scale="jac", max_nfev=max_nfev)


# ── starting point: poses from the homographies at a given focal length ──
def init_pose(ctx, c, f):
    HOMO, PIX, LANDMARKS = ctx.HOMO, ctx.PIX, ctx.pitch.LANDMARKS
    w, h = ctx.SIZE[c]; K = Kmat(f, w, h)
    if c in HOMO:
        M = np.linalg.inv(K) @ np.linalg.inv(HOMO[c]); M = M / np.mean([np.linalg.norm(M[:, 0]), np.linalg.norm(M[:, 1])])
        if (HOMO[c] @ np.array([w / 2, h / 2, 1.0]))[2] < 0: M = -M      # point under the image centre must be in front of the camera (t_z alone can be ~0 or negative)
        U, _, Vt = np.linalg.svd(np.c_[M[:, 0], M[:, 1], np.cross(M[:, 0], M[:, 1])]); R = U @ Vt; t = M[:, 2]
        return cv2.Rodrigues(R)[0].ravel(), t
    names = list(PIX[c]); ok, rv, tv = cv2.solvePnP(np.array([LANDMARKS[n]["xyz"] for n in names], float), np.array([PIX[c][n] for n in names], float), K, None)
    return rv.ravel(), tv.ravel()


def init_params(ctx, f):
    SIZE, CAMS, NB, POSE0 = ctx.SIZE, ctx.CAMS, ctx.NB, ctx.POSE0
    p = np.zeros(ctx.NPAR)
    for g, cams in enumerate(ctx.GROUPS): p[g * NB] = f / SIZE[cams[0]][0]
    for c in CAMS: rv, tv = init_pose(ctx, c, f * SIZE[c][0] / SIZE[CAMS[0]][0]); p[POSE0[c]:POSE0[c] + 3], p[POSE0[c] + 3:POSE0[c] + 6] = rv, tv
    return p


def joint_solve(ctx):
    """04 cell 12, procedural part: multi-start, outlier loop, uncertainty, results and files."""
    cfg, CAMS, SIZE, NB, POSE0, NPAR, GROUPS, G_OF = ctx.cfg, ctx.CAMS, ctx.SIZE, ctx.NB, ctx.POSE0, ctx.NPAR, ctx.GROUPS, ctx.G_OF
    LANDMARKS, F_PLANAR, OUT, rows = ctx.pitch.LANDMARKS, ctx.F_PLANAR, ctx.OUT, ctx.ROWS_2D

    # ── 1. multi-start from the planar focal length ──
    DROP = set(); data = build_data(ctx); runs = []
    for fac in cfg.F_START_FACTORS:
        p0 = init_params(ctx, F_PLANAR * fac); SC = make_scales(ctx, p0, data); sol = solve_ba(ctx, p0, data, SC)
        SC = make_scales(ctx, sol.x, data); sol = solve_ba(ctx, sol.x, data, SC)                                    # scales re-evaluated at the first solution
        f_fin = [sol.x[g * NB] * SIZE[cams[0]][0] for g, cams in enumerate(GROUPS)]
        runs.append((sol.cost, fac, f_fin, sol)); print(f"start f × {fac:<5} → cost {sol.cost:10.1f}   f = {[round(v) for v in f_fin]} px")
    best = min(runs, key=lambda r: r[0]); P_BEST = best[3].x; print("best start: ×", best[1])

    # ── 2. outlier loop: drop the worst observation while it is above THR_PX, re-solve from the last solution ──
    for it in range(60):
        SC = make_scales(ctx, P_BEST, data); parts = residual_parts(ctx, P_BEST, data, SC); worst = (0.0, None)
        for c in CAMS:
            n_lm = len(data[c]["lm_ids"])
            for key, ids in (("lm", data[c]["lm_ids"]), ("circ", data[c]["circ_ids"]), ("sideA", data[c]["sA_ids"]), ("sideB", data[c]["sB_ids"])):
                if key not in parts[c]: continue
                e = np.linalg.norm(parts[c][key], axis=1) if key == "lm" else np.abs(parts[c][key])
                if key == "lm": e = e / cfg.LANDMARK_WEIGHT
                if key == "lm" and cfg.KEEP_TOPS: e = np.where([LANDMARKS[j[2]]["xyz"][2] > 0 for j in ids], 0.0, e)      # tops are exempt from dropping
                if key == "lm" and n_lm <= cfg.MIN_LANDMARKS_PER_CAM: continue
                i = int(np.argmax(e))
                if e[i] > cfg.THR_PX and e[i] > worst[0]: worst = (float(e[i]), ids[i])
        if worst[1] is None: break
        DROP.add(worst[1]); print(f"   dropped {worst[1]} (error {worst[0]:.1f} px)")
        data = build_data(ctx, drop=DROP); SC = make_scales(ctx, P_BEST, data); P_BEST = solve_ba(ctx, P_BEST, data, SC).x
    SC = make_scales(ctx, P_BEST, data); SOL = solve_ba(ctx, P_BEST, data, SC); P_BEST = SOL.x
    print(f"\nfinal: {len(DROP)} observation(s) dropped, {len(residual_vec(ctx, P_BEST, data, SC))} residuals, robust cost {SOL.cost:.1f}")
    _pt = residual_parts(ctx, P_BEST, data, make_scales(ctx, P_BEST, data))
    print("goal tops in the fit, reprojection error (px):", [(c, j[2], round(float(np.linalg.norm(_pt[c]["lm"][k])), 1)) for c in CAMS if "lm" in _pt[c] for k, j in enumerate(data[c]["lm_ids"]) if LANDMARKS[j[2]]["xyz"][2] > 0] or "none (no tops clicked)")

    # ── 3. uncertainty from the Jacobian (parameters → focal length, distortion, camera heights) ──
    r_all = residual_vec(ctx, P_BEST, data, SC); J = SOL.jac; dof = max(1, len(r_all) - NPAR); sigma2 = float(np.sum(r_all ** 2) / dof)
    COV = np.linalg.pinv(J.T @ J) * sigma2; ev, evec = np.linalg.eigh((COV + COV.T) / 2); ev = np.clip(ev, 0, None)
    rng_ = np.random.default_rng(0); SAMP = P_BEST + (rng_.standard_normal((cfg.UNCERTAINTY_SAMPLES, NPAR)) * np.sqrt(ev)) @ evec.T
    STD = np.sqrt(np.diag(COV))
    INTR_TXT = []
    for g, cams in enumerate(GROUPS):
        f = P_BEST[g * NB] * SIZE[cams[0]][0]; sf = STD[g * NB] * SIZE[cams[0]][0]; _, _, _, k1, k2 = intr(ctx, cams[0], P_BEST)
        fs_s = SAMP[:, g * NB] * SIZE[cams[0]][0]
        INTR_TXT.append(f"lens {g + 1} ({', '.join(cams)}): f = {f:.0f} ± {sf:.0f} px (HFOV {np.degrees(2 * np.arctan(SIZE[cams[0]][0] / (2 * f))):.1f}°)" + (f", k1 = {k1:+.4f}" if cfg.ESTIMATE_K1 else "") + (f", k2 = {k2:+.4f}" if cfg.ESTIMATE_K2 else ""))
    print("\n".join(INTR_TXT)); print("(± = 1 standard deviation from the data; the planar-only estimate was %.0f px)" % F_PLANAR)

    # ── 4. results per camera ──
    CAL3D = {}
    for c in CAMS:
        f, cx, cy, k1, k2 = intr(ctx, c, P_BEST); rv, tv = pose(ctx, c, P_BEST); R = Rmat(ctx, rv); C = (-R.T @ tv); w, h = SIZE[c]
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]); Cs = np.array([-Rmat(ctx, SAMP[i, POSE0[c]:POSE0[c] + 3]).T @ SAMP[i, POSE0[c] + 3:POSE0[c] + 6] for i in range(len(SAMP))])
        CAL3D[c] = dict(cam=c, image_size=[w, h], K=K, dist=np.array([k1, k2, 0, 0, 0.0]), rvec=rv.copy(), tvec=tv.copy(), R=R, C=C, P=K @ np.c_[R, tv], f=f, cx=cx, cy=cy, k1=k1, k2=k2, C_std=Cs.std(0))
        json.dump(dict(cam=c, image_size=[w, h], K=K.tolist(), dist=[k1, k2, 0, 0, 0], rvec=rv.tolist(), tvec=tv.tolist(), R=R.tolist(), camera_center_m=C.tolist(), camera_center_std_m=Cs.std(0).tolist(),
                       P=(K @ np.c_[R, tv]).tolist(), intrinsics="shared" if c in G_OF else "given",
                       note="world (m, z up) → camera: X_c = R·X + t (R has determinant -1 because the pitch frame is left-handed with z up: use R / P as saved; rvec is only the proper-rotation part, do not feed it to cv2.projectPoints). Pixels are RAW (distorted): undistort first, u = cv2.undistortPoints(uv, K, dist, P=K), then X = cv2.triangulatePoints(P1, P2, u1, u2)"),
                  open(OUT / f"calib3d_{c}.json", "w"), indent=1)
    json.dump(dict(lenses=[dict(cams=cams, f_px=float(P_BEST[g * NB] * SIZE[cams[0]][0]), f_std_px=float(STD[g * NB] * SIZE[cams[0]][0]), k1=float(intr(ctx, cams[0], P_BEST)[3]), k2=float(intr(ctx, cams[0], P_BEST)[4])) for g, cams in enumerate(GROUPS)],
                   dropped=[list(map(str, d)) for d in sorted(DROP, key=str)], planar_f_px=F_PLANAR), open(OUT / "calib3d_all.json", "w"), indent=1)
    print(pd.DataFrame({c: dict(x=round(v["C"][0], 1), y=round(v["C"][1], 1), height_m=round(v["C"][2], 1), height_std_m=round(v["C_std"][2], 2), old_height_m=rows[c]["old_height_m"], old_f_px=rows[c]["old_f_px"]) for c, v in CAL3D.items()}).T.to_string())
    print("saved calib3d_camX.json + calib3d_all.json in", OUT)

    ctx.DROP, ctx.data, ctx.P_BEST, ctx.SOL, ctx.COV, ctx.SAMP, ctx.STD, ctx.INTR_TXT, ctx.CAL3D = DROP, data, P_BEST, SOL, COV, SAMP, STD, INTR_TXT, CAL3D
    return CAL3D
