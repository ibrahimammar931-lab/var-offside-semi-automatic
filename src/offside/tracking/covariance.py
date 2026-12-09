"""Step 1 ground-position covariance from pixel noise (STEP 11b).
Source: detection-tracking-fusion2d.ipynb cell(s) 17.
"""
import numpy as np


# ╔══════════════════════════════════════════════════════════════════╗
# ║  STEP 11b  ·  GROUND-POSITION COVARIANCE (pixel noise → metres)  ║
# ╚══════════════════════════════════════════════════════════════════╝

def ground_covariance(ctx, calib, foot_xy, wh, height=0.0, pix_sigma=None, w_frac=None, h_frac=None):
    """Covariance of the ground position (world_x, world_y) of foot points, from foot-point pixel noise.

        Sigma = J · diag(su², sv²) · Jᵀ,   J = d(world_x, world_y) / d(pixel u, v)   (central differences through the
                                                                                    calibration, lens distortion included)
    foot_xy (N,2) pixels, wh (N,2) box width/height in pixels.
    height: plane height the ray is intersected with (0 = players' feet, ball radius for the ball centre).
    pix_sigma / w_frac / h_frac override COV_PIX_SIGMA / COV_BOX_W_FRAC / COV_BOX_H_FRAC (the ball needs its own values).
    Returns (cov (N,3) = [xx, xy, yy] in world-units², ok (N,) bool).  Rows with a degenerate geometry are NaN."""
    ps = ctx.COV_PIX_SIGMA if pix_sigma is None else pix_sigma
    wf = ctx.COV_BOX_W_FRAC if w_frac is None else w_frac
    hf = ctx.COV_BOX_H_FRAC if h_frac is None else h_frac
    p = np.asarray(foot_xy, np.float64).reshape(-1, 2)
    wh = np.asarray(wh, np.float64).reshape(-1, 2)
    n = len(p)
    out = np.full((n, 3), np.nan)
    if n == 0:
        return out, np.zeros(0, bool)
    e = 0.5                                                   # px; the undistortion is accurate to 1e-12, so this is safe

    def at(dx, dy):
        xyz, valid = calib.pixel_to_plane(p + np.array([dx, dy]), height)
        return xyz[:, :2], valid

    (a, va), (b, vb), (c, vc), (d, vd) = at(e, 0), at(-e, 0), at(0, e), at(0, -e)
    Ju, Jv = (a - b) / (2 * e), (c - d) / (2 * e)             # (N,2): ground shift per pixel step in u / in v
    su2 = ps ** 2 + (wf * wh[:, 0]) ** 2
    sv2 = ps ** 2 + (hf * wh[:, 1]) ** 2
    out[:, 0] = Ju[:, 0] ** 2 * su2 + Jv[:, 0] ** 2 * sv2
    out[:, 1] = Ju[:, 0] * Ju[:, 1] * su2 + Jv[:, 0] * Jv[:, 1] * sv2
    out[:, 2] = Ju[:, 1] ** 2 * su2 + Jv[:, 1] ** 2 * sv2
    ok = va & vb & vc & vd & np.isfinite(out).all(axis=1)
    out[~ok] = np.nan
    return out, ok
