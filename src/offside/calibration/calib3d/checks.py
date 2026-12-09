"""Checks of the 3D calibration and the helpers other notebooks can use.
Source: 04 cell 14 (reprojection, agreement with the 2D homographies; project, ground_from_pixels),
        04 cell 15 (triangulate, in-sample triangulation),
        04 cell 16 (held-out tests).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .geometry import Rmat, project_pts, undistort_norm
from .solve import apply_H, build_data, ground_from_pixels_p, h_grid, intr, make_scales, pose, residual_parts, solve_ba


def rms(a): a = np.asarray(a, float); return float(np.sqrt(np.mean(a ** 2))) if a.size else np.nan


def project(ctx, c, X):
    # world (n, 3) → raw (distorted) pixels of camera c
    k = ctx.CAL3D[c]; return project_pts(ctx, X, k["rvec"], k["tvec"], k["f"], k["cx"], k["cy"], k["k1"], k["k2"])[0]


def ground_from_pixels(ctx, c, uv):
    # raw pixels of camera c → pitch (x, y) of the point on the ground (z = 0) under that pixel (feet, ball on the grass)
    return ground_from_pixels_p(ctx, np.asarray(uv, float).reshape(-1, 2), c, ctx.P_BEST)[0][:, :2]


def reprojection_checks(ctx):
    """04 cell 14, procedural part."""
    CAMS, data, HOMO, DROP, LANDMARKS, P_BEST = ctx.CAMS, ctx.data, ctx.HOMO, ctx.DROP, ctx.pitch.LANDMARKS, ctx.P_BEST
    SC = make_scales(ctx, P_BEST, data); PARTS = residual_parts(ctx, P_BEST, data, SC)
    rows, rows3 = [], {}          # (notebook: this `rows` overwrote cell 6's dict of the same name; here it is local)
    for c in CAMS:
        d = data[c]; r = PARTS[c]; names = [i[2] for i in d["lm_ids"]]
        X3 = ground_from_pixels(ctx, c, d["lm_uv"]) if len(names) else np.zeros((0, 2)); gnd = np.array([LANDMARKS[n]["xyz"][2] == 0 for n in names], bool)
        e3 = np.linalg.norm(X3[gnd] - d["lm_X"][gnd, :2], axis=1) if gnd.any() else np.array([])
        e2 = np.linalg.norm(apply_H(HOMO[c], d["lm_uv"][gnd]) - d["lm_X"][gnd, :2], axis=1) if (gnd.any() and c in HOMO) else np.array([])
        g_uv, _ = h_grid(ctx, c, 400); dif = np.linalg.norm(ground_from_pixels(ctx, c, g_uv) - apply_H(HOMO[c], g_uv), axis=1) if len(g_uv) and c in HOMO else np.array([])
        rows.append(dict(cam=c, landmarks=len(names), lm_rms_px=round(rms(np.linalg.norm(r["lm"], axis=1)) if "lm" in r else np.nan, 2),
                         circle_rms_px=round(rms(r.get("circ", [])), 2), side_rms_px=round(rms(np.r_[r.get("sideA", []), r.get("sideB", [])]), 2),
                         ground_err_3D_m=round(float(e3.mean()), 3) if len(e3) else np.nan, ground_err_2D_m=round(float(e2.mean()), 3) if len(e2) else np.nan,
                         vs_H_mean_m=round(float(dif.mean()), 3) if len(dif) else np.nan, vs_H_p90_m=round(float(np.percentile(dif, 90)), 3) if len(dif) else np.nan))
    CHK = pd.DataFrame(rows).set_index("cam"); print(CHK.to_string())
    print("\nlm_rms_px            : clicked landmarks vs the 3D model reprojected into the image (distortion included)")
    print("ground_err_3D/2D_m   : ground landmarks, error of the 3D model vs the 2D homography (same clicks, in-sample; both should be small)")
    print("vs_H_mean/p90_m      : on a grid of pixels inside the clicked area, how far the 3D model's ground point is from the homography's (≈ how much 3D costs on the ground)")
    worst = sorted([(np.linalg.norm(PARTS[c]["lm"][i]), c, data[c]["lm_ids"][i][2]) for c in CAMS if "lm" in PARTS[c] for i in range(len(data[c]["lm_ids"]))], reverse=True)[:8]
    print("\nlargest landmark errors (px):", [(c, n, round(e, 1)) for e, c, n in worst])
    if DROP: print("dropped observations:", sorted(map(str, DROP)))
    ctx.CHK, ctx.PARTS = CHK, PARTS
    return CHK


# ── triangulation: 2+ cameras, raw pixels → 3D point (m) ──  (04 cell 15)
def triangulate(ctx, obs, refine=True):
    # obs = {"cam1": (u, v), "cam3": (u, v), ...} raw (distorted) pixels of the SAME point at the same instant → (X, info)
    CAL3D = ctx.CAL3D
    cams = [c for c in obs if c in CAL3D]
    if len(cams) < 2: return None, dict(error="need >= 2 calibrated cameras")
    A = []
    for c in cams:
        k = CAL3D[c]; x, y = undistort_norm(np.array([obs[c]], float), k["f"], k["cx"], k["cy"], k["k1"], k["k2"])[0]; Pn = np.c_[k["R"], k["tvec"]]
        A += [x * Pn[2] - Pn[0], y * Pn[2] - Pn[1]]
    X = np.linalg.svd(np.array(A))[2][-1]; X = X[:3] / X[3]
    def res(X):
        return np.concatenate([(project(ctx, c, X.reshape(1, 3))[0] - np.array(obs[c], float)) for c in cams])
    if refine:
        sol = least_squares(res, X, method="lm"); X = sol.x
    e = res(X).reshape(-1, 2); rays = [(CAL3D[c]["C"] - X) / np.linalg.norm(CAL3D[c]["C"] - X) for c in cams]
    ang = max(np.degrees(np.arccos(np.clip(a @ b, -1, 1))) for i, a in enumerate(rays) for b in rays[i + 1:])
    return X, dict(cams=cams, reproj_px={c: float(np.linalg.norm(e[i])) for i, c in enumerate(cams)}, max_ray_angle_deg=float(ang))


def triangulate_landmark_check(ctx, names, label):
    # triangulate each named landmark from the cameras that clicked it and compare with its true position
    PIX, CAMS, LANDMARKS = ctx.PIX, ctx.CAMS, ctx.pitch.LANDMARKS
    out = []
    for n in names:
        obs = {c: PIX[c][n] for c in CAMS if n in PIX.get(c, {})}
        if len(obs) < 2: continue
        X, info = triangulate(ctx, obs)
        if X is not None: out.append(dict(landmark=n, cams=len(obs), err_m=float(np.linalg.norm(X - np.array(LANDMARKS[n]["xyz"]))), err_z_m=float(X[2] - LANDMARKS[n]["xyz"][2]), angle_deg=info["max_ray_angle_deg"]))
    return pd.DataFrame(out)


def in_sample_triangulation(ctx):
    """04 cell 15, procedural part."""
    LANDMARKS = ctx.pitch.LANDMARKS
    IN_S = triangulate_landmark_check(ctx, list(LANDMARKS), "in-sample")
    print("IN-SAMPLE triangulation of every landmark seen by ≥ 2 cameras (these clicks were used in the fit, so this is optimistic):")
    print(IN_S.groupby(IN_S.landmark.map(lambda n: "elevated (goal tops)" if LANDMARKS[n]["xyz"][2] > 0 else "ground")).agg(n=("err_m", "size"), mean_err_m=("err_m", "mean"), max_err_m=("err_m", "max")).round(3).to_string() if len(IN_S) else "no landmark is seen by 2 cameras")
    ctx.IN_S = IN_S
    return IN_S


# ── checks 2 (the real 3D test): hold landmarks OUT of the fit, solve again, triangulate them ──  (04 cell 16)
def holdout_test(ctx, groups, use_h_grid):
    PIX, CAMS, CAL3D, DROP, P_BEST = ctx.PIX, ctx.CAMS, ctx.CAL3D, ctx.DROP, ctx.P_BEST
    rows = []
    for label, names in groups.items():
        names = [n for n in names if sum(n in PIX.get(c, {}) for c in CAMS) >= 2]
        if not names: continue
        d_ho = build_data(ctx, exclude=frozenset(names), drop=DROP, use_h_grid=use_h_grid); sc = make_scales(ctx, P_BEST, d_ho); sol = solve_ba(ctx, P_BEST, d_ho, sc)
        global_backup = (dict(CAL3D), P_BEST)                                                             # triangulate() reads CAL3D → fill it with the held-out solve, then restore
        for c in CAMS:
            f, cx, cy, k1, k2 = intr(ctx, c, sol.x); rv, tv = pose(ctx, c, sol.x); R = Rmat(ctx, rv)
            CAL3D[c] = dict(CAL3D[c], rvec=rv, tvec=tv, R=R, C=-R.T @ tv, f=f, cx=cx, cy=cy, k1=k1, k2=k2)
        df = triangulate_landmark_check(ctx, names, label); CAL3D.update(global_backup[0])
        if len(df): rows.append(dict(held_out=label, n=len(df), mean_err_m=df.err_m.mean(), max_err_m=df.err_m.max(), mean_abs_z_m=df.err_z_m.abs().mean(), min_angle_deg=df.angle_deg.min()))
    return pd.DataFrame(rows).set_index("held_out").round(3) if rows else pd.DataFrame()


def holdout_tests(ctx):
    """04 cell 16, procedural part."""
    cfg, PIX, CAMS, LANDMARKS = ctx.cfg, ctx.PIX, ctx.CAMS, ctx.pitch.LANDMARKS
    TOPS = {f"goal {s} tops": [f"post_{s}_A_top", f"post_{s}_B_top"] for s in ("L", "R")}
    print("A. goal-post TOPS held out (never used by the fit, not in the homographies either): the honest 3D / height test")
    HO_TOP = holdout_test(ctx, TOPS, use_h_grid=cfg.USE_H_GRID); print(HO_TOP.to_string() if len(HO_TOP) else "  no goal top is clicked in ≥ 2 cameras → nothing to test (click the goal tops in more cameras in section 2b (set RECLICK_TOPS=True))")
    gnd_names = [n for n in LANDMARKS if LANDMARKS[n]["xyz"][2] == 0 and sum(n in PIX.get(c, {}) for c in CAMS) >= 2]
    folds = {f"ground fold {i + 1}": gnd_names[i::4] for i in range(4)}
    print("\nB. ground landmarks held out in 4 folds (grid from H switched OFF here: H was fitted with these landmarks, so it would leak them)")
    HO_GND = holdout_test(ctx, folds, use_h_grid=False); print(HO_GND.to_string() if len(HO_GND) else "  no ground landmark is seen by ≥ 2 cameras")
    print("\nmin_angle_deg: the smallest angle between the cameras' rays to a held-out point. Triangulation is weak below ~15° (depth error grows), so a big error with a small angle is geometry, not calibration.")
    ctx.HO_TOP, ctx.HO_GND = HO_TOP, HO_GND
    return HO_TOP, HO_GND
