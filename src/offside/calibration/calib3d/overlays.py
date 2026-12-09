"""3D pitch / goals / clicks drawn into every frame, and the 3D scene of cameras and landmarks.
Source: 04 cell 17 (overlays/overlay3d_camX.jpg) and 04 cell 18 (3D scene figure).
"""
from __future__ import annotations

import cv2
import numpy as np

from ...common.plotting import show
from .checks import project, triangulate
from .solve import ground_from_pixels_p


def draw_poly(ctx, img, pts3, col, c, th=2):
    CAL3D = ctx.CAL3D
    uv = project(ctx, c, pts3); z = (pts3 @ CAL3D[c]["R"].T + CAL3D[c]["tvec"])[:, 2]; h, w = img.shape[:2]
    for i in range(len(uv) - 1):
        if z[i] > 0.5 and z[i + 1] > 0.5 and all(abs(v) < 4 * max(w, h) for v in (*uv[i], *uv[i + 1])): cv2.line(img, tuple(np.round(uv[i]).astype(int)), tuple(np.round(uv[i + 1]).astype(int)), col, th, cv2.LINE_AA)


def densify(pl, step=0.5):
    out = [pl[0]]
    for a, b in zip(pl[:-1], pl[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step))); out += [a + (b - a) * (k / n) for k in range(1, n + 1)]
    return np.array(out)


def overlay_frames(ctx):
    """04 cell 17: the 3D pitch, the goals and the clicked landmarks drawn into every frame (green = pitch lines, cyan = goal frames, yellow ring = your click, red dot = model)."""
    import matplotlib.pyplot as plt
    IN, OVL, CAMS, PIX, CAL3D, pitch = ctx.IN, ctx.OVL, ctx.CAMS, ctx.PIX, ctx.CAL3D, ctx.pitch
    LANDMARKS = pitch.LANDMARKS
    OVERLAY = {}
    for c in CAMS:
        fp = IN / "frames" / f"{c}.jpg"
        if not fp.exists(): continue
        img = cv2.imread(str(fp)); lw = max(1, img.shape[1] // 960)
        for pl in pitch.pitch_polylines(): draw_poly(ctx, img, np.c_[densify(pl), np.zeros(len(densify(pl)))], (0, 220, 0), c, lw)
        for gf in pitch.goal_frames(): draw_poly(ctx, img, densify(gf, 0.1), (255, 255, 0), c, lw + 1)
        for n, uvp in PIX.get(c, {}).items():
            X = np.array([LANDMARKS[n]["xyz"]]); q = project(ctx, c, X)[0]; u = tuple(np.round(uvp).astype(int)); v = tuple(np.round(q).astype(int))
            el = LANDMARKS[n]["xyz"][2] > 0; cv2.circle(img, u, 7 * lw, (0, 255, 255), lw + 1, cv2.LINE_AA); cv2.circle(img, v, 3 * lw, (0, 0, 255), -1, cv2.LINE_AA)
            if el: cv2.putText(img, n.replace("post_", ""), (u[0] + 9 * lw, u[1] - 9 * lw), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * lw, (255, 255, 0), lw, cv2.LINE_AA)
        k = CAL3D[c]; cv2.putText(img, f"{c}  f={k['f']:.0f}px  k1={k['k1']:+.3f}  height {k['C'][2]:.1f} m", (12, 30 * lw), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * lw, (255, 255, 255), 2 * lw, cv2.LINE_AA)
        cv2.imwrite(str(OVL / f"overlay3d_{c}.jpg"), img); OVERLAY[c] = img
    cols = 2; rows_n = int(np.ceil(len(OVERLAY) / cols))
    if OVERLAY:
        fig, axs = plt.subplots(rows_n, cols, figsize=(11 * cols, 6.2 * rows_n)); axs = np.atleast_1d(axs).ravel()
        for a in axs: a.axis("off")
        for a, (c, im) in zip(axs, OVERLAY.items()): a.imshow(im[..., ::-1]); a.set_title(c)
        plt.tight_layout(); show()
    print("saved overlays in", OVL)
    ctx.OVERLAY = OVERLAY
    return OVERLAY


def scene_3d(ctx):
    """04 cell 18: pitch, goals, camera positions and viewing directions, triangulated landmarks."""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    CAMS, CAL3D, PIX, IN_S, P_BEST, pitch = ctx.CAMS, ctx.CAL3D, ctx.PIX, ctx.IN_S, ctx.P_BEST, ctx.pitch
    L, W = pitch.L, pitch.W
    fig = plt.figure(figsize=(14, 8)); ax = fig.add_subplot(111, projection="3d")
    for pl in pitch.pitch_polylines(): ax.plot(pl[:, 0], pl[:, 1], np.zeros(len(pl)), color="green", lw=1)
    for gf in pitch.goal_frames(): ax.plot(gf[:, 0], gf[:, 1], gf[:, 2], color="darkcyan", lw=2.5)
    col = plt.get_cmap("tab10")
    for i, c in enumerate(CAMS):
        k = CAL3D[c]; C = k["C"]; axis = k["R"].T @ np.array([0, 0, 1.0]); g, _ = ground_from_pixels_p(ctx, np.array([[k["cx"], k["cy"]]]), c, P_BEST)
        ax.scatter(*C, color=col(i % 10), s=60, depthshade=False); ax.text(*C, f" {c}", color=col(i % 10), fontsize=9)
        ax.plot([C[0], g[0, 0]], [C[1], g[0, 1]], [C[2], 0], color=col(i % 10), lw=.8, ls="--")
        ax.scatter([g[0, 0]], [g[0, 1]], [0], color=col(i % 10), marker="x", s=30)                                  # where the image centre hits the grass
    if len(IN_S):
        P_ = np.array([triangulate(ctx, {c: PIX[c][r.landmark] for c in CAMS if r.landmark in PIX.get(c, {})})[0] for r in IN_S.itertuples()]); ax.scatter(P_[:, 0], P_[:, 1], P_[:, 2], color="red", s=10, label="triangulated landmarks")
        ax.legend(loc="upper left")
    allp = np.array([CAL3D[c]["C"] for c in CAMS]); lo = np.minimum(allp.min(0), [0, 0, 0]) - 5; hi = np.maximum(allp.max(0), [L, W, 5]) + 5
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(hi[1], lo[1]); ax.set_zlim(0, max(hi[2], 30)); ax.set_box_aspect((hi[0] - lo[0], hi[1] - lo[1], max(hi[2], 30)))
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)"); ax.set_title("camera positions (dots), where each image centre hits the grass (×)"); plt.tight_layout(); show()
