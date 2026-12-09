"""3D stage, section 9: cameras that disagree -> one-camera fit; kit colours from the boxes.
Source: 3d-reconstruction.ipynb cell(s) 21.
"""
from scipy.optimize import least_squares
import cv2
import numpy as np
from .skeleton import body_height, bone_model, hinge_res, joint_sigma, leg_terms, reproj_errors


# =============== 11b. Cameras that disagree -> one camera; kit colours from the boxes (v11) ===============
# When the two cameras see a person clearly but their rays do not meet (calibration off in part of one image, e.g. cam6 at its left edge),
# triangulation puts every joint halfway between them: the skeleton is shifted AND deformed in both views, and bone refinement makes the pose
# worse. If the median reprojection error with both cameras is above DISAGREE_MAX_PX, the person is fitted from ONE camera: its rays keep the
# image position of every joint, the depth along the rays comes from the ground (lowest ankle), the bone lengths, the height prior and a weak
# pull to the box-feet ground position. The camera is chosen by TRUST_CAMERA, else by the event's tracking position (event mode: the camera
# whose fit lands nearest it), else not one of WEAK_CAMERAS, else the one that sees more joints. The distance between the two one-camera fits
# along the pitch is kept: DISAGREE_SIGMA_FRAC x it is added to the offside sigma (section 16b).
def _foot_xy(X):
    a = X[[15, 16]]; a = a[np.all(np.isfinite(a), 1)]
    return a[:, :2].mean(0) if len(a) else np.nanmean(X[:, :2], 0)


def box_ground(cal, box):
    """ground point under the bottom centre of a box"""
    return cal.ray_ground(np.array([[(box[0] + box[2])/2, box[3]]], float))[0][:2]


def one_view_fit(ctx, cal, p, anchor_xy, other=None):
    """skeleton from one camera: joints on that camera's rays, depth from ground + bones + height prior + weak pull to anchor_xy.
    other = (cal, pose) of the camera that disagrees: kept for the body SHAPE with a free 2D offset of its own (its bulk shift, i.e. the local
    calibration error, is absorbed by the offset and cannot move the player; its relative keypoints still fix the depth of every joint)"""
    kp = np.asarray(p['kp'], float); b = ctx.cfg.KP_BORDER_PX
    seen = (np.asarray(p['conf'], float) >= ctx.cfg.KP_CONF_MIN) & np.isfinite(kp).all(1)
    with np.errstate(invalid='ignore'): seen &= (kp[:, 0] >= b) & (kp[:, 0] <= ctx.W - 1 - b) & (kp[:, 1] >= b) & (kp[:, 1] <= ctx.H - 1 - b)
    idx = [j for j in ctx.BODY if seen[j]]
    if len(idx) < ctx.cfg.PARTIAL_MIN_JOINTS: return None
    A = np.asarray(anchor_xy, float); o, d = cal.pixel_rays(kp[idx]); dh = d[:, :2]
    X0 = o + (((A - o[:, :2])*dh).sum(1)/np.maximum((dh*dh).sum(1), 1e-9))[:, None]*d
    pos = {j: n for n, j in enumerate(idx)}; Lm = bone_model(ctx, np.full((17, 3), np.nan))
    bones = [(pos[i], pos[j], ctx.gid(k_, s_)) for i, j, k_, s_ in ctx.BONES if i in pos and j in pos]
    ank = [pos[j] for j in (15, 16) if j in pos]; sg = joint_sigma(ctx, p)[idx][:, None]; kpi = kp[idx]; Pf = np.full((17, 3), np.nan)
    mo = None
    if other is not None and ctx.cfg.DISAGREE_SHAPE_FROM_OTHER:
        co, po = other; kpo = np.asarray(po['kp'], float)
        so = (np.asarray(po['conf'], float) >= ctx.cfg.KP_CONF_MIN) & np.isfinite(kpo).all(1)
        with np.errstate(invalid='ignore'): so &= (kpo[:, 0] >= b) & (kpo[:, 0] <= ctx.W - 1 - b) & (kpo[:, 1] >= b) & (kpo[:, 1] <= ctx.H - 1 - b)
        mo = np.array([so[j] for j in idx])
        if mo.sum() < 4: mo = None
        else: kpo_i, sgo = kpo[idx][mo], joint_sigma(ctx, po)[idx][mo][:, None]
    n3 = 3*len(idx); _Xf = np.full((17, 3), np.nan); _Xf[idx] = X0; legs = leg_terms(ctx, _Xf, pos)            # v13: knee hinge + leg plane
    def res(v):
        P = v[:n3].reshape(-1, 3); r = [((cal.project(P)[0] - kpi)/sg).ravel()]
        if mo is not None: r.append(((co.project(P[mo])[0] + v[n3:n3 + 2] - kpo_i)/sgo).ravel())
        if bones: r.append(np.array([(np.linalg.norm(P[a] - P[b_]) - Lm[g])/ctx.cfg.SIGMA_BONE for a, b_, g in bones]))
        if legs: r.append(np.array([v for h_, k_, a_, f_, sg_ in legs for v in hinge_res(ctx, P[h_], P[k_], P[a_], f_, sg_)]))
        if ank:
            z = P[ank, 2]; r.append(np.array([(z.min() - ctx.cfg.ANKLE_Z)/ctx.cfg.SIGMA_GROUND])); r.append(np.maximum(0.0, (ctx.cfg.ANKLE_Z - 0.05) - z)/ctx.cfg.SIGMA_GROUND)
        if ctx.cfg.USE_HEIGHT_PRIOR:
            Pf[idx] = P; h = body_height(ctx, Pf)
            r.append(np.array([max(0.0, ctx.cfg.HEIGHT_RANGE[0] - h, h - ctx.cfg.HEIGHT_RANGE[1])/0.05]) if np.isfinite(h) else np.zeros(1))
        r.append((P[:, :2].mean(0) - A)/ctx.cfg.PARTIAL_ANCHOR_SIGMA)
        return np.concatenate(r)
    x0 = X0.ravel() if mo is None else np.r_[X0.ravel(), np.median(kpo_i - co.project(X0[mo])[0], 0)]
    sol = least_squares(res, x0, loss='huber', f_scale=2.0, method='trf')
    X = np.full((17, 3), np.nan); X[idx] = sol.x[:n3].reshape(-1, 3)
    off = sol.x[n3:n3 + 2] if mo is not None else None
    ja = [j for j in (15, 16) if j in pos]
    if ctx.cfg.SNAP_TO_GROUND and ja: X[:, 2] -= float(np.nanmin(X[ja, 2])) - ctx.cfg.ANKLE_Z
    std = np.full((17, 3), np.nan)
    for n_, j in enumerate(idx): std[j] = np.abs(d[n_])*ctx.cfg.PARTIAL_DEPTH_SIGMA + 0.02
    e = np.linalg.norm(cal.project(X[idx])[0] - kpi, axis=1)
    return dict(X=X, std=std, idx=idx, med=float(np.median(e)), n=len(idx), other_offset_px=(None if off is None else [round(float(off[0]), 1), round(float(off[1]), 1)]))


def event_ref_xy(ctx, xy):
    """event mode: tracking position (offside_events.json) of the player nearest xy, within EVENT_MATCH_MAX_M"""
    if not (ctx.cfg.EVENT_MODE and ctx.EVENT is not None) or xy is None or not np.all(np.isfinite(xy)): return None
    pts = [(d['x'], d['y']) for d in ctx.EVENT.get('all_defenders', [])] + [(p['x'], p['y']) for p in ctx.EVENT.get('players', [])]
    if not pts: return None
    q = np.array(min(pts, key=lambda t: np.hypot(t[0] - xy[0], t[1] - xy[1])), float)
    return q if np.linalg.norm(q - np.asarray(xy, float)) <= ctx.cfg.EVENT_MATCH_MAX_M else None


def pick_camera(ctx, fits, mid_xy):
    """fits: {0: fit of the first camera, 1: fit of the second}. Returns (k, reason)."""
    cams = (ctx.CAM_A, ctx.CAM_B)
    if ctx.cfg.TRUST_CAMERA in cams and cams.index(ctx.cfg.TRUST_CAMERA) in fits: return cams.index(ctx.cfg.TRUST_CAMERA), f'TRUST_CAMERA = cam{ctx.cfg.TRUST_CAMERA}'
    if len(fits) == 1: k = next(iter(fits)); return k, 'the only camera that can fit him'
    ref = event_ref_xy(ctx, mid_xy)
    if ref is not None:
        dist = {k: float(np.linalg.norm(_foot_xy(f['X']) - ref)) for k, f in fits.items()}; k = min(dist, key=dist.get)
        txt = ', '.join(f'cam{cams[q]} {v:.2f} m' for q, v in dist.items())
        if max(dist.values()) - min(dist.values()) >= ctx.cfg.DISAGREE_TIE_M: return k, f'its fit is nearest the tracking position ({txt})'
        tie = f'tracking position undecided ({txt}); '
    else: tie = ''
    ok = [k for k in fits if cams[k] not in tuple(ctx.cfg.WEAK_CAMERAS or ())]
    if len(ok) == 1: return ok[0], tie + f'the other camera is in WEAK_CAMERAS {tuple(ctx.cfg.WEAK_CAMERAS)}'
    k = max(fits, key=lambda q: (fits[q]['n'], -fits[q]['med'])); return k, tie + f'it sees more joints ({fits[k]["n"]})'


def disagree_split(ctx, cal_p_box, two_med):
    """one-camera fits of both cameras + the choice. cal_p_box: [(cal, pose, box), (cal, pose, box)]"""
    fits, anc = {}, []
    for k, (cal, p, bx) in enumerate(cal_p_box):
        if bx is None: continue
        o_ = cal_p_box[1 - k]; oth = (o_[0], o_[1]) if o_[2] is not None else None
        A = box_ground(cal, bx); anc.append(A); f = one_view_fit(ctx, cal, p, A, oth)
        if f is not None: fits[k] = f
    if not fits: return None
    k, why = pick_camera(ctx, fits, np.mean(anc, 0) if anc else None)
    dx = abs(_foot_xy(fits[0]['X'])[0] - _foot_xy(fits[1]['X'])[0]) if len(fits) == 2 else 0.0
    return dict(k=k, fit=fits[k], fits=fits, why=why, dx=float(dx), two_view_px=float(two_med), camera=(ctx.CAM_A, ctx.CAM_B)[k], other_offset_px=fits[k].get('other_offset_px'))


# ---- kit colours from the 2D boxes (v11): independent of where the 3D landed
def kit_from_boxes(img_boxes, base):
    """img_boxes: [(image, box), ...]. Shirt / shorts / socks = median colour of fixed bands of the box (central 40 % of its width), grass removed."""
    pal = dict(base); bands = dict(shirt=(0.15, 0.40), shorts=(0.45, 0.58), socks=(0.72, 0.86)); px = {k: [] for k in bands}
    for im, bx in img_boxes:
        if bx is None: continue
        x0, y0, x1, y1 = [float(v) for v in bx]; w, h = x1 - x0, y1 - y0
        if w < 4 or h < 8: continue
        for k, (a, b) in bands.items():
            X0, X1 = int(max(0, x0 + 0.30*w)), int(min(im.shape[1], x0 + 0.70*w)); Y0, Y1 = int(max(0, y0 + a*h)), int(min(im.shape[0], y0 + b*h))
            if X1 > X0 and Y1 > Y0: px[k].append(im[Y0:Y1, X0:X1].reshape(-1, 3))
    for k, lst in px.items():
        if not lst: continue
        p_ = np.vstack(lst).astype(np.uint8); hsv = cv2.cvtColor(p_[None], cv2.COLOR_BGR2HSV)[0]
        grass = (hsv[:, 0] >= 31) & (hsv[:, 0] <= 90) & (hsv[:, 1] >= 50)
        if (~grass).sum() >= max(5, 0.25*len(p_)): p_ = p_[~grass]
        pal[k] = tuple(int(v) for v in np.clip(np.median(p_, axis=0)[::-1]*1.1, 0, 255))
    return pal


def target_disagreement(ctx):
    """Notebook cell 21."""

    # ---- the target of sections 4-15
    TARGET_DISAGREE = None
    if ctx.RUN_GK and ctx.cfg.DISAGREE_FALLBACK:
        _er5, _er6 = reproj_errors(ctx, ctx.Xr, ctx.pose[ctx.NA]['kp'], ctx.pose[ctx.NB]['kp']); _med2 = float(np.nanmedian(np.r_[_er5, _er6]))
        if _med2 > ctx.cfg.DISAGREE_MAX_PX:
            TARGET_DISAGREE = disagree_split(ctx, [(ctx.cal5, ctx.pose[ctx.NA], ctx.gk[ctx.NA]['box']), (ctx.cal6, ctx.pose[ctx.NB], ctx.gk[ctx.NB]['box'])], _med2)
            if TARGET_DISAGREE is not None:
                f_ = TARGET_DISAGREE['fit']; ctx.Xr = f_['X']; STD = f_['std']
                print(f"CAMERAS DISAGREE on the target: median reprojection {_med2:.1f} px with both cameras (> {ctx.cfg.DISAGREE_MAX_PX} px) -> rebuilt from "
                      f"cam{TARGET_DISAGREE['camera']} alone ({TARGET_DISAGREE['why']}); the two one-camera fits differ by {TARGET_DISAGREE['dx']:.2f} m along the pitch. "
                      f"The 'after' figures below show this one-camera skeleton (it sits on the player in cam{TARGET_DISAGREE['camera']}; the other camera shows the disagreement).")
            else: print(f'cameras disagree on the target ({_med2:.1f} px) but neither camera alone sees enough joints: both-camera fit kept')
        else: print(f'target: both cameras agree (median reprojection {_med2:.1f} px <= {ctx.cfg.DISAGREE_MAX_PX} px)')
