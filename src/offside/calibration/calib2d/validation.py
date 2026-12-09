"""Validation: report table, reprojected pitch lines, bird's-eye warps, camera positions, focal-length curves.
Source: 03 cell 15 (report + overlays), cell 16 (top-down warps), cell 17 (camera positions, focal profile).
Writes calibration_report.csv and validation/overlay_camX.jpg, topdown_camX.jpg, topdown_all.jpg into OUT_DIR.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from ...common.plotting import show


def report(ctx):
    """03 cell 15, first part: calibration_report.csv."""
    L, W, INFO = ctx.pitch.L, ctx.pitch.W, ctx.INFO
    rows = []
    for c, r in ctx.RES.items():
        row = dict(cam=c, n_landmarks=len(r["names"]), n_circle=r.get("n_circle", 0), n_side_A=r.get("n_side_A", 0), n_side_B=r.get("n_side_B", 0))
        if r.get("H") is not None:
            row.update(H_used=len(r["H_used"]), H_err_px_rms=round(float(np.sqrt(np.mean(r["H_err_px"] ** 2))), 2), H_err_m_mean=round(float(r["H_err_m"].mean()), 3),
                       H_err_m_max=round(float(r["H_err_m"].max()), 3), H_loo_m_mean=round(float(np.nanmean(r["H_loo_m"])), 3), hull_pct_pitch=round(100 * r["hull_m2"] / (L * W)))
        if r["cal"] is not None:
            K = r["cal"]["K"]; row.update(f_px=round(float(K[0, 0])), hfov_deg=round(float(np.degrees(2 * np.arctan(INFO[c]["w"] / (2 * K[0, 0])))), 1), k1=round(float(r["cal"]["dist"][0]), 4),
                                          cal_rms_px=round(float(np.sqrt(np.mean(r["cal"]["err"] ** 2))), 2), cam_x=round(float(r["cal"]["C"][0]), 1), cam_y=round(float(r["cal"]["C"][1]), 1), cam_z=round(float(r["cal"]["C"][2]), 1))
        row["warnings"] = len(r["warn"]); rows.append(row)
    REPORT = pd.DataFrame(rows).set_index("cam"); REPORT.to_csv(ctx.OUT / "calibration_report.csv")
    print(REPORT.to_string())
    print("\nwhat to look at: H_loo_m_mean (honest accuracy on the pitch, aim for < 0.3 m), hull_pct_pitch (outside the landmarks' hull the homography extrapolates), "
          "cam_x/y/z (is the camera where you know it stands?).")
    ctx.REPORT = REPORT
    return REPORT


# ── reprojection of the pitch lines on every calibration image ──
def densify(pl, step=0.5):
    out = [pl[:1]]
    for a, b in zip(pl[:-1], pl[1:]):
        k = max(1, int(np.ceil(np.linalg.norm(b - a) / step))); out.append(a + (b - a) * (np.arange(1, k + 1)[:, None] / k))
    return np.vstack(out)


def make_proj_H(H, ref_xy):
    Hwp = np.linalg.inv(H); s = np.sign(np.median((np.c_[ref_xy, np.ones(len(ref_xy))] @ Hwp.T)[:, 2])) or 1.0
    def f(xyz):
        p = np.c_[xyz[:, :2], np.ones(len(xyz))] @ Hwp.T; ok = p[:, 2] * s > 1e-6
        return p[:, :2] / np.where(ok[:, None], p[:, 2:3], 1.0), ok
    return f


def make_proj_cam(K, dist, rvec, tvec):
    R, _ = cv2.Rodrigues(rvec)
    def f(xyz):
        ok = (xyz @ R.T + tvec.ravel())[:, 2] > 0.5; uv = np.full((len(xyz), 2), np.nan)
        if ok.any(): uv[ok] = cv2.projectPoints(xyz[ok], rvec, tvec, K, dist)[0].reshape(-1, 2)
        return uv, ok
    return f


def draw_polys(img, proj, polys, color, th=2):
    for pl in polys:
        pl3 = pl if pl.shape[1] == 3 else np.c_[pl, np.zeros(len(pl))]
        uv, ok = proj(densify(pl3)); fin = np.isfinite(uv).all(1); ok = ok & fin & (np.abs(np.nan_to_num(uv)) < 1e5).all(1)
        idx = np.flatnonzero(ok)
        if len(idx) < 2: continue
        for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            if len(run) > 1: cv2.polylines(img, [np.round(uv[run]).astype(np.int32).reshape(-1, 1, 2)], False, color, th, cv2.LINE_AA)


def overlays(ctx):
    """03 cell 15, second part: validation/overlay_camX.jpg and the figure."""
    import matplotlib.pyplot as plt
    pitch, CIRC, SIDES, FRAME_PATH, VAL = ctx.pitch, ctx.CIRC, ctx.SIDES, ctx.FRAME_PATH, ctx.VAL
    pitch_polylines, goal_frames = pitch.pitch_polylines, pitch.goal_frames
    OVER = {}
    for c, r in ctx.RES.items():
        ov = cv2.imread(str(FRAME_PATH[c])); lw = max(1, ov.shape[1] // 900)
        gm = r["obj"][:, 2] == 0
        if r.get("H") is not None:
            pH = make_proj_H(r["H"], r["obj"][gm, :2]); draw_polys(ov, pH, pitch_polylines(), (0, 255, 0), 2 * lw)           # green = homography
        if r["cal"] is not None:
            cal = r["cal"]; pC = make_proj_cam(cal["K"], cal["dist"], cal["rvec"], cal["tvec"])
            draw_polys(ov, pC, pitch_polylines(), (255, 0, 255), lw); draw_polys(ov, pC, goal_frames(), (255, 255, 0), 2 * lw)   # magenta = camera model, cyan = goal frames
            pred, okp = pC(r["obj"])
        else: pred = None
        for u, v in (CIRC.get(c, []) if r.get("n_circle") else []): cv2.circle(ov, (int(round(u)), int(round(v))), 3 * lw, (0, 165, 255), -1, cv2.LINE_AA)
        for side, col in (("A", (0, 255, 0)), ("B", (255, 0, 255))):
            for u, v in SIDES.get(c, {}).get(side, []): cv2.drawMarker(ov, (int(round(u)), int(round(v))), col, cv2.MARKER_TILTED_CROSS, 8 * lw, lw, cv2.LINE_AA)
        for i, n in enumerate(r["names"]):
            u, v = r["uv"][i]; used = (n in r.get("H_used", [])) or (r["cal"] is not None and n in r["cal"]["used"])
            cv2.circle(ov, (int(round(u)), int(round(v))), 7 * lw, (0, 255, 255) if used else (255, 128, 0), lw + 1, cv2.LINE_AA)      # yellow = used click, blue = dropped click
            if pred is not None and np.isfinite(pred[i]).all(): cv2.circle(ov, (int(round(pred[i][0])), int(round(pred[i][1]))), 3 * lw, (0, 0, 255), -1, cv2.LINE_AA)   # red = where the model puts it
        cv2.putText(ov, f"{c}  green: homography | magenta: camera model | cyan: goal frames | yellow o: click, red .: model", (12, 30 * lw), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * lw, (255, 255, 255), 2 * lw, cv2.LINE_AA)
        cv2.imwrite(str(VAL / f"overlay_{c}.jpg"), ov); OVER[c] = ov

    cols = 2; rows = int(np.ceil(len(OVER) / cols))
    if OVER:
        fig, axs = plt.subplots(rows, cols, figsize=(11 * cols, 6.3 * rows)); axs = np.atleast_1d(axs).ravel()
        for a in axs: a.axis("off")
        for a, (c, ov) in zip(axs, OVER.items()): a.imshow(ov[..., ::-1]); a.set_title(f"{c}: do the drawn lines sit on the real lines (also far from the clicked points)?")
        plt.tight_layout(); show()
    ctx.OVER = OVER
    return OVER


def topdown(ctx):
    """03 cell 16: bird's-eye warps: the pitch lines seen by each camera must fall on the template (green)."""
    import matplotlib.pyplot as plt
    cfg, pitch, FRAME_PATH, VAL = ctx.cfg, ctx.pitch, ctx.FRAME_PATH, ctx.VAL
    L, W = pitch.L, pitch.W
    S, M = cfg.TOPDOWN_PX_PER_M, cfg.TOPDOWN_MARGIN_M
    TW, TH = int((L + 2 * M) * S), int((W + 2 * M) * S)
    T = np.array([[S, 0, M * S], [0, S, M * S], [0, 0, 1.0]])
    def template_lines(img, color=(0, 255, 0), th=1):
        for pl in pitch.pitch_polylines(): cv2.polylines(img, [np.round(np.c_[M * S + pl[:, 0] * S, M * S + pl[:, 1] * S]).astype(np.int32).reshape(-1, 1, 2)], False, color, th, cv2.LINE_AA)

    TOP, acc, cnt = {}, np.zeros((TH, TW, 3), np.float64), np.zeros((TH, TW), np.float64)
    for c, r in ctx.RES.items():
        if r.get("H") is None: continue
        im = cv2.imread(str(FRAME_PATH[c])); Wm = T @ r["H"]
        top = cv2.warpPerspective(im, Wm, (TW, TH)); mask = cv2.warpPerspective(np.full(im.shape[:2], 255, np.uint8), Wm, (TW, TH)) > 0
        acc += top * mask[..., None]; cnt += mask
        t = top.copy(); template_lines(t); cv2.putText(t, c, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(VAL / f"topdown_{c}.jpg"), t); TOP[c] = t
    if TOP:
        allv = (acc / np.maximum(cnt, 1)[..., None]).astype(np.uint8); template_lines(allv, (0, 255, 0), 1)
        cv2.putText(allv, "average of all cameras (double / blurred lines = cameras disagree)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(VAL / "topdown_all.jpg"), allv)
        imgs = list(TOP.values()) + [allv]; cols = 2; rows = int(np.ceil(len(imgs) / cols))
        fig, axs = plt.subplots(rows, cols, figsize=(10 * cols, 6.9 * rows)); axs = np.atleast_1d(axs).ravel()
        for a in axs: a.axis("off")
        for a, im in zip(axs, imgs): a.imshow(im[..., ::-1])
        plt.tight_layout(); show()
    ctx.TOP = TOP
    return TOP


def camera_plots(ctx):
    """03 cell 17: camera positions on the pitch, focal-length error curves."""
    import matplotlib.pyplot as plt
    pitch, RES, INFO = ctx.pitch, ctx.RES, ctx.INFO
    L, W = pitch.L, pitch.W
    # ── camera positions on the pitch (is each camera where you know it stands, on the right side?) ──
    fig, ax = plt.subplots(figsize=(13, 9)); ax.set_facecolor("#2e7d32")
    for pl in pitch.pitch_polylines(): ax.plot(pl[:, 0], pl[:, 1], color="white", lw=1.3)
    xs, ys = [0, L], [0, W]
    for c, r in RES.items():
        if r["cal"] is None: continue
        C, R = r["cal"]["C"], r["cal"]["R"]; d = R[2, :2]; d = d / (np.linalg.norm(d) + 1e-9) * 14
        ax.scatter([C[0]], [C[1]], marker="^", s=130, color="#ffd54f", edgecolor="k", zorder=4); ax.arrow(C[0], C[1], d[0], d[1], color="#ffd54f", width=.25, head_width=2, zorder=4)
        ax.annotate(f"{c}  z={C[2]:.1f} m", (C[0], C[1]), textcoords="offset points", xytext=(6, 6), color="white", fontsize=9, zorder=5); xs.append(C[0]); ys.append(C[1])
    ax.set_xlim(min(xs) - 6, max(xs) + 6); ax.set_ylim(max(ys) + 6, min(ys) - 6); ax.set_aspect("equal")
    ax.set_title("camera centres (triangles) and viewing direction on the ground  –  side A = top, goal L = left"); plt.tight_layout(); show()

    # ── focal length: reprojection error vs focal length (a clear minimum = well determined) ──
    P_ = {c: r["cal"]["profile"] for c, r in RES.items() if r["cal"] is not None and r["cal"]["profile"] is not None}
    if P_:
        fig, axs = plt.subplots(1, len(P_), figsize=(4.2 * len(P_), 3.2), squeeze=False)
        for a, (c, (fs, rms)) in zip(axs[0], P_.items()):
            a.semilogx(fs / INFO[c]["w"], np.clip(rms, 0, 40)); a.axvline(RES[c]["cal"]["K"][0, 0] / INFO[c]["w"], color="r", ls="--"); a.set_title(c); a.set_xlabel("f / image width"); a.set_ylabel("RMS px")
        plt.tight_layout(); show()
