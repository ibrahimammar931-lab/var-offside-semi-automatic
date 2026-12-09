"""3D stage, section 8: Monte-Carlo uncertainty.
Source: 3d-reconstruction.ipynb cell(s) 19.
"""
import numpy as np
import pandas as pd
import time
from .triangulate import midpoint_batch


def mc_uncertainty(ctx, c1, c2, kp1, kp2, valid, n, seed):
    rng = np.random.default_rng(seed); idx = np.where(valid)[0]; out = np.full((n, 17, 3), np.nan)
    for i in range(n):
        a = c1.perturbed(rng, ctx.cfg.MC_CENTRE_SIGMA, ctx.cfg.MC_ROT_SIGMA_DEG); b = c2.perturbed(rng, ctx.cfg.MC_CENTRE_SIGMA, ctx.cfg.MC_ROT_SIGMA_DEG)
        u1 = kp1[idx] + rng.normal(0, ctx.cfg.MC_PIX_SIGMA, (len(idx), 2)); u2 = kp2[idx] + rng.normal(0, ctx.cfg.MC_PIX_SIGMA, (len(idx), 2))
        o1, d1 = a.pixel_rays(u1); o2, d2 = b.pixel_rays(u2); X, g, s, t = midpoint_batch(o1, d1, o2, d2); out[i, idx] = X
    return out


def target_uncertainty(ctx):
    """Notebook cell 19."""
    if ctx.RUN_GK:

        t0 = time.time(); MC = mc_uncertainty(ctx, ctx.cal5, ctx.cal6, ctx.pose[ctx.NA]['kp'], ctx.pose[ctx.NB]['kp'], ctx.tri['valid'], ctx.cfg.MC_N, ctx.cfg.SEED); print(f'Monte-Carlo ({ctx.cfg.MC_N} draws) in {time.time()-t0:.1f}s')
        STD = np.nanstd(MC, axis=0)
        sd = pd.DataFrame({'joint': ctx.KP_NAMES, 'std_X_m': STD[:, 0], 'std_Y_m': STD[:, 1], 'std_Z_m': STD[:, 2]}).round(3); print(sd.to_string(index=False))
        mean_std = np.nanmean(STD[ctx.tri['valid']], axis=0); print(f'\nmean std  X={mean_std[0]:.3f} m  Y={mean_std[1]:.3f} m  Z={mean_std[2]:.3f} m  -> weakest axis: {"XYZ"[int(np.argmax(mean_std))]}  (Y/X = {mean_std[1]/mean_std[0]:.1f}, Y/Z = {mean_std[1]/mean_std[2]:.1f})')
