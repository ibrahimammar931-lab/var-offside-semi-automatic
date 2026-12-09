"""3D stage, section 6: triangulation per joint, left / right swap fix.
Source: 3d-reconstruction.ipynb cell(s) 15.
"""
from scipy.optimize import least_squares
import numpy as np
import pandas as pd


def midpoint_batch(o1, d1, o2, d2):
    w0 = o1 - o2; b = (d1*d2).sum(1); d = (d1*w0).sum(1); e = (d2*w0).sum(1); den = 1 - b*b
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    s = (b*e - d)/den; t = (e - b*d)/den; p1 = o1 + s[:, None]*d1; p2 = o2 + t[:, None]*d2
    return (p1 + p2)/2, np.linalg.norm(p1 - p2, axis=1), s, t


def triangulate_joint(ctx, c1, c2, uv1, uv2, refine=True):
    o1, d1 = c1.pixel_rays(uv1[None]); o2, d2 = c2.pixel_rays(uv2[None])
    X0, gap, s, t = midpoint_batch(o1, d1, o2, d2); X0 = X0[0]
    behind = bool(s[0] <= 0 or t[0] <= 0); X = X0
    if refine and not behind:
        f = lambda X: np.r_[c1.project(X[None])[0][0] - uv1, c2.project(X[None])[0][0] - uv2]
        X = least_squares(f, X0, loss='huber', f_scale=ctx.cfg.HUBER_PX, method='trf', x_scale=1.0).x
    e1 = np.linalg.norm(c1.project(X[None])[0][0] - uv1); e2 = np.linalg.norm(c2.project(X[None])[0][0] - uv2)
    return X, float(gap[0]), behind, e1, e2


def fix_lr_swaps(ctx, p1, p2, c1, c2):
    """Epipolar left/right check. If camera 2 names a limb the other way round than camera 1, the rays of 'left knee' do not meet (large ray gap) but the rays of
    cam1 'left knee' / cam2 'right knee' do. Swap that chain in camera 2 (in place) when the swapped pairing is clearly more consistent. Returns the swapped chains."""
    kp1, kp2, cf1, cf2 = p1['kp'], p2['kp'], p1['conf'], p2['conf']; done = []
    gap = lambda a, b: midpoint_batch(*c1.pixel_rays(kp1[a]), *c2.pixel_rays(kp2[b]))[1]
    for name, (Lj, Rj) in zip(('arm', 'leg', 'face'), ctx.LR_GROUPS):
        L, R = np.array(Lj), np.array(Rj); m = np.minimum.reduce([cf1[L], cf1[R], cf2[L], cf2[R]]) >= ctx.cfg.KP_CONF_MIN
        if m.sum() < 2: continue
        L, R = L[m], R[m]; keep = gap(L, L).sum() + gap(R, R).sum(); swap = gap(L, R).sum() + gap(R, L).sum(); n = 2*len(L)
        if swap < 0.6*keep and keep/n > 0.15:
            idx = np.array(Lj + Rj); idx2 = np.array(Rj + Lj); kp2[idx] = kp2[idx2]; cf2[idx] = cf2[idx2]; p2['spread_px'][idx] = p2['spread_px'][idx2]; done.append(name)
    return done


def triangulate_skeleton(ctx, c1, c2, kp1, kp2, conf1, conf2, refine=True):
    n = len(kp1); X = np.full((n, 3), np.nan); gap = np.full(n, np.nan); e1 = np.full(n, np.nan); e2 = np.full(n, np.nan)
    valid = np.zeros(n, bool); why = [''] * n
    for j in range(n):
        if conf1[j] < ctx.cfg.KP_CONF_MIN or conf2[j] < ctx.cfg.KP_CONF_MIN: why[j] = 'low confidence'; continue
        Xj, g, behind, a, b = triangulate_joint(ctx, c1, c2, kp1[j], kp2[j], refine)
        X[j], gap[j], e1[j], e2[j] = Xj, g, a, b
        if behind: why[j] = 'behind a camera'
        elif g > ctx.cfg.GAP_MAX: why[j] = f'ray gap {g:.2f} m > {ctx.cfg.GAP_MAX}'
        else: valid[j] = True
    return dict(X=X, gap=gap, e1=e1, e2=e2, valid=valid, why=why)


def triangulate_target(ctx):
    """Notebook cell 15."""
    if ctx.RUN_GK:

        sw_ = fix_lr_swaps(ctx, ctx.pose[ctx.NA], ctx.pose[ctx.NB], ctx.cal5, ctx.cal6)
        if sw_: print(f'left/right labels of {ctx.NB} swapped for:', sw_, f'(they disagreed with {ctx.NA})')
        ctx.tri = triangulate_skeleton(ctx, ctx.cal5, ctx.cal6, ctx.pose[ctx.NA]['kp'], ctx.pose[ctx.NB]['kp'], ctx.pose[ctx.NA]['conf'], ctx.pose[ctx.NB]['conf'])
        if ctx.tri['valid'].sum() < 8: raise RuntimeError(f"only {ctx.tri['valid'].sum()} joints triangulated: " + '; '.join(f'{ctx.KP_NAMES[j]}: {w}' for j, w in enumerate(ctx.tri['why']) if w))
        tab = pd.DataFrame({'joint': ctx.KP_NAMES, 'X': ctx.tri['X'][:, 0], 'Y': ctx.tri['X'][:, 1], 'Z': ctx.tri['X'][:, 2], 'ray_gap_m': ctx.tri['gap'],
                            f'reproj_{ctx.NA}_px': ctx.tri['e1'], f'reproj_{ctx.NB}_px': ctx.tri['e2'], 'kept': ctx.tri['valid'], 'reason': ctx.tri['why']}).round(3)
        print(tab.to_string()); print(f"\n{ctx.tri['valid'].sum()}/17 joints kept")
