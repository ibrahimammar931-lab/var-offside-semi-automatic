"""Geometry helpers and planar self-calibration (focal length from the six homographies).
Source: 04 cell 10.

The notebook's global ZS (sign of the z axis in the camera matrix, -1 = left-handed pitch frame) is ctx.ZS; it is set by
planar_selfcalibration() exactly where the notebook sets it, before any pose is built with Rmat().
"""
from __future__ import annotations

import cv2
import numpy as np

from ...common.plotting import show


# ── geometry helpers (used everywhere below) ──
# World → camera rotation. Rodrigues gives a proper rotation (determinant +1), but the pitch frame of the 2D notebook (x along the length, y across, side A at y = 0) with z UP is
# LEFT-handed, so the matrix that maps (x, y, z-up) into the camera must be R_proper · diag(1, 1, -1) (determinant -1). Without that flip the solver finds the mirror solution:
# cameras at negative height and goals below the grass. ZS is detected from the homographies just after the planar self-calibration below (+1 would mean a right-handed frame).
def Rmat(ctx, rvec): return cv2.Rodrigues(np.asarray(rvec, float).reshape(3, 1))[0] @ np.diag([1.0, 1.0, ctx.ZS])


def project_pts(ctx, X, rvec, tvec, f, cx, cy, k1=0.0, k2=0.0):
    # world (n, 3) → distorted pixels (n, 2) and depth; radial distortion k1, k2 (OpenCV convention, p1 = p2 = k3 = 0)
    Xc = np.asarray(X, float).reshape(-1, 3) @ Rmat(ctx, rvec).T + np.asarray(tvec, float).reshape(1, 3)
    z = Xc[:, 2]; z_ = np.where(np.abs(z) < 1e-9, 1e-9, z); x, y = Xc[:, 0] / z_, Xc[:, 1] / z_
    r2 = x * x + y * y; d = 1 + k1 * r2 + k2 * r2 * r2
    return np.c_[f * x * d + cx, f * y * d + cy], z


def undistort_norm(uv, f, cx, cy, k1=0.0, k2=0.0, iters=15):
    # raw pixels → normalised undistorted camera coordinates (fixed-point inversion of the radial model)
    uv = np.asarray(uv, float).reshape(-1, 2); xd, yd = (uv[:, 0] - cx) / f, (uv[:, 1] - cy) / f; x, y = xd.copy(), yd.copy()
    for _ in range(iters):
        r2 = x * x + y * y; d = 1 + k1 * r2 + k2 * r2 * r2; x, y = xd / d, yd / d
    return np.c_[x, y]


# ── planar self-calibration: focal length from the six homographies ──
# Pitch → pixel homography = K [r1 r2 t] (up to scale). With the principal point at the image centre and square pixels, K⁻¹h1 and K⁻¹h2 must be
# orthogonal and of equal length: this fixes f from ONE plane view; six cameras with the same lens give 12 equations for a single f.
def Kmat(f, w, h): return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


def planar_cost(ctx, f, c):
    Hwp = np.linalg.inv(ctx.HOMO[c]); w, h = ctx.SIZE[c]; M = np.linalg.inv(Kmat(f, w, h)) @ Hwp
    a, b = M[:, 0], M[:, 1]; na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return (a @ b / (na * nb)) ** 2 + ((na - nb) / (na + nb)) ** 2


def _camera_above_sign(ctx):
    # pose from the first homography with a PROPER rotation: is the camera centre on the +z side of the pitch plane (+1) or the -z side (-1)?
    HOMO, SIZE, HC, F_PLANAR = ctx.HOMO, ctx.SIZE, ctx.HC, ctx.F_PLANAR
    c = HC[0]; w, h = SIZE[c]; M = np.linalg.inv(Kmat(F_PLANAR, w, h)) @ np.linalg.inv(HOMO[c]); M = M / np.mean([np.linalg.norm(M[:, 0]), np.linalg.norm(M[:, 1])])
    if (HOMO[c] @ np.array([w / 2, h / 2, 1.0]))[2] < 0: M = -M      # point under the image centre must be in front of the camera (t_z alone can be ~0 or negative)
    U, _, Vt = np.linalg.svd(np.c_[M[:, 0], M[:, 1], np.cross(M[:, 0], M[:, 1])]); R = U @ Vt
    return 1.0 if (-R.T @ M[:, 2])[2] > 0 else -1.0


def planar_selfcalibration(ctx):
    """04 cell 10, procedural part: F_PLANAR, ZS, prints and the figure."""
    import matplotlib.pyplot as plt
    CAMS, HOMO, SIZE = ctx.CAMS, ctx.HOMO, ctx.SIZE
    ctx.ZS = -1.0
    HC = [c for c in CAMS if c in HOMO]
    FS = np.geomspace(0.25 * SIZE[HC[0]][0], 6 * SIZE[HC[0]][0], 400)
    COST = {c: np.array([planar_cost(ctx, f * SIZE[c][0] / SIZE[HC[0]][0], c) for f in FS]) for c in HC}         # f given for the first camera's width
    JOINT = sum(COST.values()) / len(HC)
    F_PLANAR = float(FS[int(np.argmin(JOINT))])
    ctx.HC, ctx.FS, ctx.COST, ctx.JOINT, ctx.F_PLANAR = HC, FS, COST, JOINT, F_PLANAR
    ctx.ZS = -1.0 if _camera_above_sign(ctx) < 0 else 1.0                       # -1: the frame is left-handed with z up (the usual case for these pitch coordinates)
    print("world frame (x, y, z up) is", "LEFT-handed → z flipped in the camera matrix (det R = -1)" if ctx.ZS < 0 else "right-handed")
    print(f"focal length from the planar self-calibration of all {len(HC)} homographies: {F_PLANAR:.0f} px (HFOV {np.degrees(2 * np.arctan(SIZE[HC[0]][0] / (2 * F_PLANAR))):.0f}°)")
    print("per camera alone:", {c: round(float(FS[int(np.argmin(COST[c]))])) for c in HC}, "(scattered = each camera alone is ambiguous, which is why the lens is shared)")
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for c in HC: ax.plot(FS, COST[c] / COST[c].max(), lw=1, alpha=.75, label=c)
    ax.plot(FS, JOINT / JOINT.max(), "k", lw=2.5, label="all cameras together"); ax.axvline(F_PLANAR, color="k", ls="--", lw=.8)
    ax.set_xscale("log"); ax.set_xlabel("focal length (px)"); ax.set_ylabel("planar inconsistency (normalised)"); ax.set_title("A sharp joint minimum = the shared focal length is well determined by the pitch alone"); ax.legend(ncol=4, fontsize=8); plt.tight_layout(); show()
    return F_PLANAR
