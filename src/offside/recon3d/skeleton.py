"""3D stage, section 7: constrained skeleton fit (reprojection, bones, hinge, ground, height).
Source: 3d-reconstruction.ipynb cell(s) 17.
"""
from scipy.optimize import least_squares
import numpy as np
import pandas as pd


def bone_model(ctx, X):
    groups = {}
    for i, j, key, side in ctx.BONES:
        l = np.linalg.norm(X[i] - X[j]) if np.all(np.isfinite(X[[i, j]])) else np.nan; lo, hi = ctx.cfg.BONE_CLIP
        if np.isfinite(l) and lo*ctx.DEFAULT_BONE[key] <= l <= hi*ctx.DEFAULT_BONE[key]: groups.setdefault(ctx.gid(key, side), []).append(l)
        else: groups.setdefault(ctx.gid(key, side), [])
    out = {}
    for g, v in groups.items():
        base = ctx.DEFAULT_BONE[g.split('_L')[0].split('_R')[0]]
        out[g] = float((1 - ctx.cfg.BONE_PRIOR_W)*np.median(v) + ctx.cfg.BONE_PRIOR_W*base) if v else base      # shrink the noisy single-frame median towards the anthropometric default
    return out


def head_ref(ctx, X):
    """(head height Z, offset to the crown): mean ear height when both ears are available, else the nose."""
    if ctx.cfg.HEAD_REF == 'ears' and np.all(np.isfinite(X[[3, 4], 2])): return float(X[[3, 4], 2].mean()), ctx.cfg.HEAD_OFFSET_EARS
    return float(X[0, 2]), ctx.cfg.HEAD_OFFSET


def joint_sigma(ctx, p, n=17):
    """Pixel sigma per joint: low detector confidence and large TTA disagreement -> larger sigma (the joint counts less)."""
    if p is None or not ctx.cfg.JOINT_WEIGHTS: return np.full(n, float(ctx.cfg.SIGMA_PX))
    s = ctx.cfg.SIGMA_PX*np.sqrt(ctx.cfg.SIGMA_CONF_REF/np.clip(np.asarray(p['conf'], float), 0.15, 0.9)) + np.asarray(p.get('spread_px', np.zeros(n)), float)
    s[[0, 1, 2]] *= ctx.cfg.FACE_SIGMA_MULT
    return np.minimum(s, ctx.cfg.SIGMA_MAX)


def stance_height(ctx, X):
    """Head-to-ankle height in the current posture (smaller when crouching)."""
    ank = X[[15, 16]]; ank = ank[np.all(np.isfinite(ank), 1)]
    hz, off = head_ref(ctx, X)
    if not np.isfinite(hz) or len(ank) == 0: return np.nan
    return float(hz + off - ank[:, 2].mean() + ctx.cfg.ANKLE_OFFSET)


def body_stature(ctx, X):
    """Standing height measured along the body segments: head -> mid-shoulder -> mid-hip -> thigh -> shin (+ crown and sole offsets). Independent of crouching."""
    fin = lambda *js: all(np.all(np.isfinite(X[j])) for j in js)
    if not fin(5, 6, 11, 12): return np.nan
    msh, mhp = (X[5] + X[6])/2, (X[11] + X[12])/2
    if ctx.cfg.HEAD_REF == 'ears' and fin(3, 4): head, off = np.linalg.norm((X[3] + X[4])/2 - msh), ctx.cfg.HEAD_OFFSET_EARS
    elif fin(0): head, off = np.linalg.norm(X[0] - msh), ctx.cfg.HEAD_OFFSET
    else: return np.nan
    legs = [np.linalg.norm(X[h] - X[k]) + np.linalg.norm(X[k] - X[a]) for h, k, a in ((11, 13, 15), (12, 14, 16)) if fin(h, k, a)]
    if not legs: return np.nan
    return float(head + np.linalg.norm(msh - mhp) + np.mean(legs) + off + ctx.cfg.ANKLE_OFFSET)


def body_height(ctx, X):
    """Height used by the prior, the reports and the checks: segment stature (v3) or head-to-ankle stance height (v2)."""
    return body_stature(ctx, X) if ctx.cfg.HEIGHT_MODE == 'stature' else stance_height(ctx, X)


def planted_ankles(ctx, X0, valid):
    """Ankles treated as on the ground: within GROUND_PLANTED_DZ of the lowest triangulated ankle (the whole body may be lifted by the depth error, so the test is relative)."""
    ja = [j for j in (15, 16) if valid[j] and np.all(np.isfinite(X0[j]))]
    if not ja: return []
    zmin = min(X0[j, 2] for j in ja)
    return [j for j in ja if X0[j, 2] - zmin <= ctx.cfg.GROUND_PLANTED_DZ]


# ---- v13: anatomical leg constraints (knee hinge + leg plane), used by every skeleton fit
def _hdir(v):
    v = np.array([v[0], v[1], 0.0], float); n = np.linalg.norm(v); return v/n if n > 1e-6 else None


def leg_facing(X, toe_ref=None):
    """horizontal facing direction of a skeleton -> (unit vector or None, sign known?). Axis from the hips (else shoulders); the sign from the
    toes (heel -> toe), else the nose in front of the ears / shoulders. Without a sign only the leg-plane term is used."""
    fin = lambda *js: all(np.all(np.isfinite(X[j])) for j in js)
    ax = X[11] - X[12] if fin(11, 12) else (X[5] - X[6] if fin(5, 6) else None)
    if ax is None: return None, False
    c = _hdir(np.cross(ax, [0.0, 0.0, 1.0]))
    if c is None: return None, False
    ref = toe_ref
    if ref is None and fin(0, 3, 4): ref = X[0] - (X[3] + X[4])/2
    if ref is None and fin(0, 5, 6): ref = X[0] - (X[5] + X[6])/2
    if ref is None: return c, False
    sg = np.sign(c[:2] @ np.asarray(ref, float)[:2])
    return (c*sg, True) if sg != 0 else (c, False)


def hinge_res(ctx, Ph, Pk, Pa, f, signed):
    """knee in front of the hip-ankle line (towards f) and close to the leg plane (hip, ankle, f); 2 residuals"""
    u = Pa - Ph; u = u/max(np.linalg.norm(u), 1e-6); d = Pk - Ph; b = d - (d @ u)*u
    lat = np.cross(u, f); lat = lat/max(np.linalg.norm(lat), 1e-6)
    return [max(0.0, -(b @ f))/ctx.cfg.HINGE_SIGMA if signed else 0.0, (b @ lat)/ctx.cfg.LEGPLANE_SIGMA]


def leg_terms(ctx, X0, pos):
    """[(hip, knee, ankle) positions in the unknown vector, f, signed] for the legs whose 3 joints are fitted"""
    if not ctx.cfg.USE_HINGE: return []
    f, sg = leg_facing(X0)
    if f is None: return []
    return [(pos[h], pos[k], pos[a], f, sg) for h, k, a in ((11, 13, 15), (12, 14, 16)) if h in pos and k in pos and a in pos]


def refine_skeleton(ctx, c1, c2, kp1, kp2, X0, valid, p1=None, p2=None):
    idx = [j for j in ctx.BODY if valid[j]]; pos = {j: k for k, j in enumerate(idx)}; Lm = bone_model(ctx, np.where(valid[:, None], X0, np.nan))
    bones = [(pos[i], pos[j], ctx.gid(k, s)) for i, j, k, s in ctx.BONES if i in pos and j in pos]
    ank = [pos[j] for j in (15, 16) if j in pos]
    planted = planted_ankles(ctx, X0, valid); pl = [pos[j] for j in planted if j in pos]
    Pf = np.full_like(np.asarray(X0, float), np.nan)                                  # full joint array for the stature prior
    s1, s2 = joint_sigma(ctx, p1)[idx][:, None], joint_sigma(ctx, p2)[idx][:, None]            # per-joint pixel sigma
    legs = leg_terms(ctx, np.where(valid[:, None], X0, np.nan), pos)                       # v13: knee hinge + leg plane
    def res(v):
        P = v.reshape(-1, 3); u1, _ = c1.project(P); u2, _ = c2.project(P)
        r = [((u1 - kp1[idx])/s1).ravel(), ((u2 - kp2[idx])/s2).ravel()]
        if ctx.cfg.USE_BONE_LENGTHS: r.append(np.array([(np.linalg.norm(P[a] - P[b]) - Lm[g])/ctx.cfg.SIGMA_BONE for a, b, g in bones]))
        if legs: r.append(np.array([v for h_, k_, a_, f_, sg_ in legs for v in hinge_res(ctx, P[h_], P[k_], P[a_], f_, sg_)]))
        if ctx.cfg.USE_GROUND_PRIOR and ank:
            z = P[ank, 2]
            if ctx.cfg.GROUND_MODE == 'both': r.append((z - ctx.cfg.ANKLE_Z)/ctx.cfg.SIGMA_GROUND)
            elif ctx.cfg.GROUND_MODE == 'planted' and pl:    # planted ankles on the ground, raised ones only kept above it
                r.append((P[pl, 2] - ctx.cfg.ANKLE_Z)/ctx.cfg.SIGMA_GROUND); r.append(np.maximum(0.0, (ctx.cfg.ANKLE_Z - 0.05) - z)/ctx.cfg.SIGMA_GROUND)
            else:                                    # lower ankle on the ground; the other foot is free to be in the air but not below the ground
                r.append(np.array([(z.min() - ctx.cfg.ANKLE_Z)/ctx.cfg.SIGMA_GROUND])); r.append(np.maximum(0.0, (ctx.cfg.ANKLE_Z - 0.05) - z)/ctx.cfg.SIGMA_GROUND)
        if ctx.cfg.USE_HEIGHT_PRIOR and ank:
            Pf[idx] = P; h = body_height(ctx, Pf)                      # v3: segment stature (crouch-independent) or v2 stance height
            if np.isfinite(h): r.append(np.array([max(0.0, ctx.cfg.HEIGHT_RANGE[0] - h, h - ctx.cfg.HEIGHT_RANGE[1])/0.05]))
        return np.concatenate(r)
    sol = least_squares(res, X0[idx].ravel(), loss='huber', f_scale=2.0, method='trf')
    Xr = X0.copy(); Xr[idx] = sol.x.reshape(-1, 3)
    ja = [j for j in (15, 16) if j in pos]
    pj = [j for j in planted if j in pos]
    if ctx.cfg.SNAP_TO_GROUND and ja:                    # feet on the ground (the depth ambiguity lifts the whole body ~15-20 cm)
        zref = float(np.mean(Xr[pj, 2])) if (ctx.cfg.GROUND_MODE == 'planted' and pj) else float(np.min(Xr[ja, 2]))
        dz = zref - ctx.cfg.ANKLE_Z; fin = np.all(np.isfinite(Xr), 1); Xr[fin, 2] -= dz
    sol.planted = [ctx.KP_NAMES[j] for j in (pj if ctx.cfg.GROUND_MODE == 'planted' else ja if ctx.cfg.GROUND_MODE == 'both' else ja[:1] and [min(ja, key=lambda j: Xr[j, 2])])]
    return Xr, Lm, sol


def reproj_errors(ctx, X, kp1, kp2):
    e1 = np.full(len(X), np.nan); e2 = e1.copy(); m = np.all(np.isfinite(X), 1)
    e1[m] = np.linalg.norm(ctx.cal5.project(X[m])[0] - kp1[m], axis=1); e2[m] = np.linalg.norm(ctx.cal6.project(X[m])[0] - kp2[m], axis=1); return e1, e2


def fit_target(ctx):
    """Notebook cell 17."""
    ctx.BODY = [0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]      # v2: ears added (head height reference)
    ctx.BONES = [(5,6,'shoulders','C'), (11,12,'hips','C'), (5,11,'torso','L'), (6,12,'torso','R'), (5,7,'upper_arm','L'), (7,9,'forearm','L'),
             (6,8,'upper_arm','R'), (8,10,'forearm','R'), (11,13,'thigh','L'), (13,15,'shin','L'), (12,14,'thigh','R'), (14,16,'shin','R'),
             (0,5,'nose_shoulder','L'), (0,6,'nose_shoulder','R'), (3,4,'ear_width','C')]
    ctx.DEFAULT_BONE = dict(shoulders=0.40, hips=0.27, torso=0.52, upper_arm=0.31, forearm=0.27, thigh=0.45, shin=0.43, nose_shoulder=0.26, ear_width=0.15)
    ctx.gid = lambda key, side: key if (ctx.cfg.USE_SYMMETRY or side == 'C') else f'{key}_{side}'
    if ctx.RUN_GK:

        ctx.Xr, Lm, sol = refine_skeleton(ctx, ctx.cal5, ctx.cal6, ctx.pose[ctx.NA]['kp'], ctx.pose[ctx.NB]['kp'], ctx.tri['X'], ctx.tri['valid'], ctx.pose[ctx.NA], ctx.pose[ctx.NB])
        Xt = np.where(ctx.tri['valid'][:, None], ctx.tri['X'], np.nan); ctx.Xr = np.where(ctx.tri['valid'][:, None], ctx.Xr, np.nan)
    if ctx.RUN_GK:
        et5, et6 = reproj_errors(ctx, Xt, ctx.pose[ctx.NA]['kp'], ctx.pose[ctx.NB]['kp']); er5, er6 = reproj_errors(ctx, ctx.Xr, ctx.pose[ctx.NA]['kp'], ctx.pose[ctx.NB]['kp'])

        rows = []
        for i, j, key, side in ctx.BONES:
            lt = np.linalg.norm(Xt[i] - Xt[j]); lr = np.linalg.norm(ctx.Xr[i] - ctx.Xr[j])
            if np.isfinite(lt) or np.isfinite(lr): rows.append(dict(bone=f'{key}_{side}', triangulated_m=lt, model_m=Lm[ctx.gid(key, side)], refined_m=lr))
        print(pd.DataFrame(rows).round(3).to_string(index=False))
        d = np.abs(ctx.Xr - Xt)[ctx.tri['valid'] & np.isin(np.arange(17), ctx.BODY)]
        print(f"\nchange caused by the constraints (mean / max |delta| over body joints):  X {d[:,0].mean():.3f}/{d[:,0].max():.3f} m   Y(depth) {d[:,1].mean():.3f}/{d[:,1].max():.3f} m   Z {d[:,2].mean():.3f}/{d[:,2].max():.3f} m")
        print(f"median reprojection error  triangulated: {np.nanmedian(np.r_[et5, et6]):.2f} px   refined: {np.nanmedian(np.r_[er5, er6]):.2f} px")
        print(f"stature (segments)  triangulated: {body_stature(ctx, Xt):.2f} m   refined: {body_stature(ctx, ctx.Xr):.2f} m | stance height (head to ankle, smaller when crouching)  triangulated: {stance_height(ctx, Xt):.2f} m   refined: {stance_height(ctx, ctx.Xr):.2f} m")
        print(f"height prior uses: {ctx.cfg.HEIGHT_MODE} | ground mode: {ctx.cfg.GROUND_MODE}, planted ankle(s): {', '.join(sol.planted) or 'none'} | solver: {sol.message}, cost {sol.cost:.1f}")
