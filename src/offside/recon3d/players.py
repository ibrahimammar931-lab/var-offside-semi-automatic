"""3D stage, section 11: every player of the frame pair (detection, matching, measured skeleton X_ref, players_3d.json).
Source: 3d-reconstruction.ipynb cell(s) 27, 28, 29, 30, 31.
"""
from scipy.optimize import least_squares
from scipy.optimize import linear_sum_assignment
import cv2
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import time
from .detect import yellow_fraction, yellow_mask
from .disagree import disagree_split, kit_from_boxes
from .event import xr
from .mesh import build_mannequin, complete_skeleton, lift_missing_joints, mesh_to_obj, nn, plot_pitch_2d, ref_pos, render_mesh_on_image, sample_kit, unit
from .pitch import pitch_mask
from .pose2d import estimate_pose
from .setup import _show, check, savefig
from .skeleton import body_height, bone_model, joint_sigma, refine_skeleton, reproj_errors
from .triangulate import fix_lr_swaps, triangulate_skeleton
from .uncertainty import mc_uncertainty
from .wall import _iou
from ..common.plotting import show


def shirt_label(ctx, img, ymask, box):
    x0, y0, x1, y1 = box
    if yellow_fraction(ctx, ymask, box) >= ctx.cfg.YEL_MIN_FRAC: return 'yellow'
    w, h = x1 - x0, y1 - y0
    a, b = int(max(0, y0 + ctx.cfg.TORSO_Y[0]*h)), int(min(ctx.H, y0 + ctx.cfg.TORSO_Y[1]*h))
    c, d = int(max(0, x0 + ctx.cfg.TORSO_X[0]*w)), int(min(ctx.W, x0 + ctx.cfg.TORSO_X[1]*w))
    r = img[a:b, c:d]
    if r.size == 0: return 'other'
    hsv = cv2.cvtColor(r, cv2.COLOR_BGR2HSV).reshape(-1, 3); hh, ss, vv = np.median(hsv, axis=0)
    if float(((hsv[:, 2] >= 140) & (hsv[:, 1] < 80)).mean()) >= 0.30: return 'white'      # bright, unsaturated pixels = white shirt
    if (hh <= 12 or hh >= 165) and ss >= 110 and vv >= 120: return 'red'
    if vv < 110: return 'dark'
    return 'other'


def detect_people(ctx, img, roi):
    ymask = yellow_mask(ctx, img)
    r = ctx.det_model.predict(img, imgsz=ctx.cfg.DET_IMGSZ, conf=ctx.cfg.ALL_DET_CONF, classes=[0], device=ctx.DET_DEV, verbose=False)[0]
    out = []
    for (x0, y0, x1, y1), cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
        fx_, fy_ = int(np.clip((x0 + x1)/2, 0, ctx.W - 1)), int(np.clip(y1 - 1, 0, ctx.H - 1))
        if (y1 - y0) < ctx.cfg.MIN_PERSON_H_PX or roi[fy_, fx_] == 0: continue
        out.append(dict(box=[float(x0), float(y0), float(x1), float(y1)], conf=float(cf), label=shirt_label(ctx, img, ymask, (x0, y0, x1, y1)),
                        foot_uv=np.array([(x0 + x1)/2, y1], float)))
    out.sort(key=lambda d: d['foot_uv'][0])
    return out


def add_ground(dets, cal):
    for d in dets: d['ground_xy'] = cal.ray_ground(d['foot_uv'][None])[0][:2]
    return dets


def match_people(ctx, d5, d6):
    sx, sy = ctx.cfg.MATCH_SIGMA; Cm = np.full((len(d5), len(d6)), 1e3)
    for i, a in enumerate(d5):
        for j, b in enumerate(d6):
            c = float(np.hypot((a['ground_xy'][0] - b['ground_xy'][0])/sx, (a['ground_xy'][1] - b['ground_xy'][1])/sy))
            if a['label'] != b['label'] and 'other' not in (a['label'], b['label']): c += ctx.cfg.MATCH_COLOR_PENALTY
            Cm[i, j] = c
    pairs = []
    if Cm.size:
        ri, ci = linear_sum_assignment(np.where(Cm > ctx.cfg.MATCH_GATE, 1e3, Cm))
        pairs = [(int(i), int(j), float(Cm[i, j])) for i, j in zip(ri, ci) if Cm[i, j] <= ctx.cfg.MATCH_GATE]
    m5, m6 = {p[0] for p in pairs}, {p[1] for p in pairs}
    return pairs, [i for i in range(len(d5)) if i not in m5], [j for j in range(len(d6)) if j not in m6], Cm


def _no_pose():
    """Placeholder pose for a camera that does not see the person: every joint missing."""
    return dict(kp=np.full((17, 2), np.nan), conf=np.zeros(17), spread_px=np.zeros(17), crop=None, crop_info=None, n_passes=0)


def _seen(ctx, p):
    """Joints this camera really sees: confident, finite, and not on the image border (a cut-off joint is guessed at the border)."""
    kp, b = np.asarray(p['kp'], float), ctx.cfg.KP_BORDER_PX
    ins = np.isfinite(kp).all(1) & (kp[:, 0] >= b) & (kp[:, 0] <= ctx.W - 1 - b) & (kp[:, 1] >= b) & (kp[:, 1] <= ctx.H - 1 - b)
    return (np.asarray(p['conf'], float) >= ctx.cfg.KP_CONF_MIN) & ins


def reconstruct_partial(ctx, p5, p6, t, anchor_xy, sw):
    """Constrained skeleton fit with every joint seen by at least one camera. A joint seen by both is triangulated as usual; a joint seen by
    one camera only stays on that camera's ray, its depth set by the bone lengths to the other joints, the ground and height priors and a
    weak pull (PARTIAL_ANCHOR_SIGMA) of the body towards its ground-plane position. Start: one-view joints at the depth of that position."""
    s5, s6 = _seen(ctx, p5), _seen(ctx, p6); tv = t['valid'] & s5 & s6
    use = s5 | s6; idx = [j for j in ctx.BODY if use[j]]
    if len(idx) < ctx.cfg.PARTIAL_MIN_JOINTS:
        return dict(ok=False, why=f'only {len(idx)} joints seen in either camera (partial needs {ctx.cfg.PARTIAL_MIN_JOINTS})')
    A = np.asarray(anchor_xy, float) if anchor_xy is not None else np.nanmean(t['X'][tv][:, :2], 0)
    X0 = np.full((17, 3), np.nan); X0[tv] = t['X'][tv]; ray = {}
    for j in idx:
        if tv[j]: continue
        k = 0 if (s5[j] and (not s6[j] or p5['conf'][j] >= p6['conf'][j])) else 1
        cam, p = ((ctx.cal5, p5), (ctx.cal6, p6))[k]
        o, d = cam.pixel_rays(np.asarray(p['kp'][j], float)[None]); o, d = o[0], d[0]; ray[j] = (k, d)
        dh = d[:2]; s = float((A - o[:2]) @ dh / max(dh @ dh, 1e-9)); X0[j] = o + s*d            # depth of the ground-plane position
    pos = {j: n for n, j in enumerate(idx)}
    Lm = bone_model(ctx, np.where(tv[:, None], X0, np.nan))
    bones = [(pos[i], pos[j], ctx.gid(k_, s_)) for i, j, k_, s_ in ctx.BONES if i in pos and j in pos]
    ank = [pos[j] for j in (15, 16) if j in pos]
    m5 = np.array([s5[j] for j in idx]); m6 = np.array([s6[j] for j in idx])
    sg5, sg6 = joint_sigma(ctx, p5)[idx][:, None], joint_sigma(ctx, p6)[idx][:, None]
    kp5, kp6 = np.asarray(p5['kp'], float)[idx], np.asarray(p6['kp'], float)[idx]
    weak = tv.sum() < ctx.cfg.PLAYER_MIN_JOINTS; Pf = np.full((17, 3), np.nan)
    def res(v):
        P = v.reshape(-1, 3); r = []
        if m5.any(): r.append(((ctx.cal5.project(P[m5])[0] - kp5[m5])/sg5[m5]).ravel())
        if m6.any(): r.append(((ctx.cal6.project(P[m6])[0] - kp6[m6])/sg6[m6]).ravel())
        if bones: r.append(np.array([(np.linalg.norm(P[a] - P[b]) - Lm[g])/ctx.cfg.SIGMA_BONE for a, b, g in bones]))
        if ank:
            z = P[ank, 2]; r.append(np.array([(z.min() - ctx.cfg.ANKLE_Z)/ctx.cfg.SIGMA_GROUND])); r.append(np.maximum(0.0, (ctx.cfg.ANKLE_Z - 0.05) - z)/ctx.cfg.SIGMA_GROUND)
        if ctx.cfg.USE_HEIGHT_PRIOR:
            Pf[idx] = P; h = body_height(ctx, Pf)
            if np.isfinite(h): r.append(np.array([max(0.0, ctx.cfg.HEIGHT_RANGE[0] - h, h - ctx.cfg.HEIGHT_RANGE[1])/0.05]))
        if weak: r.append((P[:, :2].mean(0) - A)/ctx.cfg.PARTIAL_ANCHOR_SIGMA)
        return np.concatenate(r)
    sol = least_squares(res, X0[idx].ravel(), loss='huber', f_scale=2.0, method='trf')
    Xr = np.full((17, 3), np.nan); Xr[idx] = sol.x.reshape(-1, 3)
    ja = [j for j in (15, 16) if j in pos]
    if ctx.cfg.SNAP_TO_GROUND and ja: Xr[:, 2] -= float(np.nanmin(Xr[ja, 2])) - ctx.cfg.ANKLE_Z
    one_view = {j for j in idx if not tv[j]}
    # uncertainty: Monte-Carlo for the triangulated joints, PARTIAL_DEPTH_SIGMA along the viewing ray for the one-view joints
    std = np.full((17, 3), np.nan)
    if tv.any(): std[tv] = np.nanstd(mc_uncertainty(ctx, ctx.cal5, ctx.cal6, p5['kp'], p6['kp'], tv, max(20, ctx.cfg.ALL_MC_N // 2), ctx.cfg.SEED), axis=0)[tv]
    for j in one_view:
        d = ray[j][1] if j in ray else np.array([0, 1.0, 0]); std[j] = np.abs(d)*ctx.cfg.PARTIAL_DEPTH_SIGMA + 0.02
    e5, e6 = reproj_errors(ctx, Xr, p5['kp'], p6['kp']); Xd, soft = lift_missing_joints(ctx, Xr, (ctx.cal5, ctx.cal6), (p5, p6))
    nv = int(tv.sum())
    return dict(ok=True, mode='partial', p5=p5, p6=p6, X_draw=Xd, soft=set(soft) | one_view, swapped=sw, valid=np.array([j in pos for j in range(17)]), tri_valid=tv,
                one_view=sorted(one_view), X_tri=np.where(tv[:, None], t['X'], np.nan), X_ref=Xr, ray_gap=t['gap'], e5=e5, e6=e6,
                med_reproj=float(np.nanmedian(np.r_[e5, e6])), height=body_height(ctx, Xr), foot=ref_pos(Xr), n_joints=nv, n_one_view=len(one_view), std_partial=std,
                note=f'{nv} joints in both views, {len(one_view)} from one view only')


def reconstruct_person(ctx, b5, b6, anchor_xy=None):
    """b5 / b6: dict(box=...) of the person in each camera, or None if that camera does not see him. anchor_xy: his ground-plane position
    (box feet), used by the partial fit. Two good views -> as before; otherwise a partial fit (v8) unless PARTIAL_RECON is off."""
    p5 = estimate_pose(ctx, ctx.img5, b5['box'], ctx.pose_model) if b5 is not None else _no_pose()
    p6 = estimate_pose(ctx, ctx.img6, b6['box'], ctx.pose_model) if b6 is not None else _no_pose()
    for p in (p5, p6): p['conf'] = np.where(_seen(ctx, p), p['conf'], 0.0)          # border guesses of a cut-off body are not observations (both paths)
    sw = fix_lr_swaps(ctx, p5, p6, ctx.cal5, ctx.cal6) if (b5 is not None and b6 is not None) else []
    t = triangulate_skeleton(ctx, ctx.cal5, ctx.cal6, p5['kp'], p6['kp'], p5['conf'], p6['conf']); nv = int(t['valid'].sum())
    if nv < ctx.cfg.PLAYER_MIN_JOINTS or b5 is None or b6 is None:
        if not ctx.cfg.PARTIAL_RECON: return dict(ok=False, why=f'only {nv} joints triangulated')
        r = reconstruct_partial(ctx, p5, p6, t, anchor_xy, sw)
        if not r['ok']: r['why'] = f'only {nv} joints triangulated; ' + r['why']
        return r
    Xt_ = np.where(t['valid'][:, None], t['X'], np.nan)
    Xr_ = np.where(t['valid'][:, None], refine_skeleton(ctx, ctx.cal5, ctx.cal6, p5['kp'], p6['kp'], t['X'], t['valid'], p5, p6)[0], np.nan)
    e5, e6 = reproj_errors(ctx, Xr_, p5['kp'], p6['kp']); Xd, soft = lift_missing_joints(ctx, Xr_, (ctx.cal5, ctx.cal6), (p5, p6))
    two = dict(ok=True, mode='both views', p5=p5, p6=p6, X_draw=Xd, soft=soft, swapped=sw, valid=t['valid'], X_tri=Xt_, X_ref=Xr_, ray_gap=t['gap'], e5=e5, e6=e6,
                med_reproj=float(np.nanmedian(np.r_[e5, e6])), height=body_height(ctx, Xr_), foot=ref_pos(Xr_), n_joints=nv, n_one_view=0, one_view=[])
    if ctx.cfg.DISAGREE_FALLBACK and two['med_reproj'] > ctx.cfg.DISAGREE_MAX_PX:          # v11: the cameras disagree -> one camera
        D_ = disagree_split(ctx, [(ctx.cal5, p5, b5['box']), (ctx.cal6, p6, b6['box'])], two['med_reproj'])
        if D_ is not None:
            f_ = D_['fit']; Xr1 = f_['X']; k = D_['k']; e5, e6 = reproj_errors(ctx, Xr1, p5['kp'], p6['kp'])
            Xd1, soft1 = lift_missing_joints(ctx, Xr1, (ctx.cal5, ctx.cal6), (p5, _no_pose()) if k == 0 else (_no_pose(), p6))
            v1 = np.zeros(17, bool); v1[f_['idx']] = True
            return dict(ok=True, mode='one camera (cameras disagree)', p5=p5, p6=p6, X_draw=Xd1, soft=soft1, swapped=sw, valid=v1, tri_valid=t['valid'],
                        one_view=list(f_['idx']), X_tri=Xt_, X_ref=Xr1, ray_gap=t['gap'], e5=e5, e6=e6, med_reproj=f_['med'], height=body_height(ctx, Xr1), foot=ref_pos(Xr1),
                        n_joints=0, n_one_view=len(f_['idx']), std_partial=f_['std'], sys_sigma_x=ctx.cfg.DISAGREE_SIGMA_FRAC*D_['dx'],
                        disagree=dict(two_view_px=round(D_['two_view_px'], 1), camera=D_['camera'], why=D_['why'], dx_m=round(D_['dx'], 3), other_offset_px=D_['other_offset_px']),
                        note=f"cameras disagree ({D_['two_view_px']:.1f} px with both): position from cam{D_['camera']} ({D_['why']}), other camera for the shape (offset {D_['other_offset_px']} px); one-camera fits {D_['dx']:.2f} m apart along the pitch")
    return two


def sample_rgb(ctx, img, cal, P, r=2):
    u, v = cal.project(np.asarray(P, float)[None])[0][0]; x, y = int(round(u)), int(round(v))
    if not (0 <= x < ctx.W and 0 <= y < ctx.H): return None                      # point outside this camera's image
    patch = img[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].reshape(-1, 3)
    return np.median(patch, axis=0)[::-1] if len(patch) else None


def player_palette(ctx, X, label):
    lab = label.split('/')[0]
    if ctx.cfg.GK_COLORS == 'sample':                         # v3: sample several points per region; label colour only as fallback
        base = dict(ctx.MCOL)
        if lab != 'yellow':
            kit = ctx.TEAM_KIT.get(lab, ctx.TEAM_KIT['other']); base.update(shirt=kit, shorts=kit, socks=kit, gloves=base['skin'])
        return sample_kit(ctx, X, base)
    pal = dict(ctx.MCOL)
    if label == 'yellow': return pal
    kit = ctx.TEAM_KIT.get(label.split('/')[0], ctx.TEAM_KIT['other']); sh = so = None
    Xc = complete_skeleton(ctx, X, impute_limbs=False)[0]                      # torso completed when a shoulder/hip is missing
    if Xc is not None:
        msh, mhp = (Xc[5] + Xc[6])/2, (Xc[11] + Xc[12])/2; up = unit(msh - mhp)
        S = [sample_rgb(ctx, im, cl, msh + 0.35*(mhp - msh)) for im, cl in ((ctx.img5, ctx.cal5), (ctx.img6, ctx.cal6))]; O = [sample_rgb(ctx, im, cl, mhp - 0.10*up) for im, cl in ((ctx.img5, ctx.cal5), (ctx.img6, ctx.cal6))]
        S = [v for v in S if v is not None]; O = [v for v in O if v is not None]
        sh = np.mean(S, axis=0) if S else None; so = np.mean(O, axis=0) if O else None
    sh = kit if sh is None else sh; so = kit if so is None else so
    pal['shirt'] = tuple(int(v) for v in np.clip(np.asarray(sh)*1.1, 0, 255)); pal['shorts'] = tuple(int(v) for v in np.clip(np.asarray(so)*1.1, 0, 255)); pal['socks'] = pal['shorts']
    pal['gloves'] = pal['skin']; return pal


def init_player_constants(ctx):
    """Notebook cell 27."""

    ctx.TEAM_KIT = {'white': (235, 235, 235), 'red': (200, 40, 40), 'dark': (40, 45, 110), 'other': (128, 128, 128)}

    ctx.TEAM_RGB = {'yellow': 'gold', 'white': 'lightgray', 'red': 'tab:red', 'dark': 'navy', 'other': 'tab:gray'}
    print('all-player functions defined')


def detect_and_match_players(ctx):
    """Notebook cell 28."""
    if ctx.RUN_GK and ctx.cfg.RECONSTRUCT_ALL:
        ROI5s, ROI6s = pitch_mask(ctx, ctx.cal5, ctx.cfg.ALL_ROI_MARGIN), pitch_mask(ctx, ctx.cal6, ctx.cfg.ALL_ROI_MARGIN)
        ctx.PEOPLE5, ctx.PEOPLE6 = add_ground(detect_people(ctx, ctx.img5, ROI5s), ctx.cal5), add_ground(detect_people(ctx, ctx.img6, ROI6s), ctx.cal6)
        ctx.PAIRS, ctx.UN5, ctx.UN6, COST = match_people(ctx, ctx.PEOPLE5, ctx.PEOPLE6)
        def _iou(a, b):
            ix, iy = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1])); it = ix*iy
            return it / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - it + 1e-9)
        ctx.PID5, ctx.PID6, n_ = {}, {}, 0                                    # ids: matched pairs first, ordered along the pitch (X), then single-view people
        for i, j, c in sorted(ctx.PAIRS, key=lambda p: ctx.PEOPLE5[p[0]]['ground_xy'][0]):
            n_ += 1; _is_gk = ctx.PEOPLE5[i]['label'] == 'yellow' and ctx.PEOPLE6[j]['label'] == 'yellow'
            _is_t = _iou(ctx.PEOPLE5[i]['box'], ctx.gk[ctx.NA]['box']) > 0.5 and _iou(ctx.PEOPLE6[j]['box'], ctx.gk[ctx.NB]['box']) > 0.5
            nm = ('TGT' if (ctx.cfg.EVENT_MODE and _is_t and not _is_gk) else 'GK') if (_is_gk or _is_t) else f'P{n_}'
            if nm in ctx.PID5.values(): nm = f'{nm}{n_}'                    # v12: never two people with the same id (target and yellow keeper were both 'GK')
            ctx.PID5[i] = ctx.PID6[j] = nm
        for i in ctx.UN5: ctx.PID5[i] = f'c5-{i}'
        for j in ctx.UN6: ctx.PID6[j] = f'c6-{j}'
        print(f'{ctx.NA}: {len(ctx.PEOPLE5)} persons on the pitch | {ctx.NB}: {len(ctx.PEOPLE6)} | matched: {len(ctx.PAIRS)} | {ctx.NA} only: {len(ctx.UN5)} | {ctx.NB} only: {len(ctx.UN6)}')
        rows = []
        for cn, P_, PID in ((ctx.NA, ctx.PEOPLE5, ctx.PID5), (ctx.NB, ctx.PEOPLE6, ctx.PID6)):
            for i, d in enumerate(P_): rows.append(dict(cam=cn, id=PID[i], shirt=d['label'], conf=round(d['conf'], 2), box_h_px=round(d['box'][3] - d['box'][1]), ground_X=round(d['ground_xy'][0], 1), ground_Y=round(d['ground_xy'][1], 1)))
        print(pd.DataFrame(rows).to_string(index=False))
        print('matches (cost in sigma units):', [(ctx.PID5[i], round(c, 2)) for i, j, c in ctx.PAIRS])
        fig, ax = plt.subplots(1, 2, figsize=(22, 6.5))
        for a, im, P_, PID, cn in ((ax[0], ctx.img5, ctx.PEOPLE5, ctx.PID5, ctx.NA), (ax[1], ctx.img6, ctx.PEOPLE6, ctx.PID6, ctx.NB)):
            v = im.copy()
            for i, d in enumerate(P_):
                col = (0, 255, 0) if not PID[i].startswith('c') else (0, 165, 255); b = d['box']
                cv2.rectangle(v, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 2)
                cv2.putText(v, f"{PID[i]} {d['label']}", (int(b[0]) - 10, int(b[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)
            a.imshow(cv2.cvtColor(v, cv2.COLOR_BGR2RGB)); a.set_title(f'{cn}: green = matched in both cameras, orange = seen by this camera only'); a.axis('off')
        plt.tight_layout(); savefig(ctx, fig, 'all_players_detection_matching.png'); _show(ctx)


def reconstruct_players(ctx):
    """Notebook cell 29."""
    if ctx.RUN_GK and ctx.cfg.RECONSTRUCT_ALL:
        ctx.PLAYERS = []; t0 = time.time()
        for k, (i, j, cst) in enumerate(ctx.PAIRS):
            a, b = ctx.PEOPLE5[i], ctx.PEOPLE6[j]; pid = ctx.PID5[i]
            try: r = reconstruct_person(ctx, a, b, anchor_xy=(a['ground_xy'] + b['ground_xy'])/2)
            except Exception as e: r = dict(ok=False, why=f'{type(e).__name__}: {e}')
            r.update(id=pid, label=(a['label'] if a['label'] == b['label'] or b['label'] == 'other' else b['label'] if a['label'] == 'other' else f"{a['label']}/{b['label']}"), i5=i, i6=j, match_cost=cst, box5=a['box'], box6=b['box'],
                     ground_mid=(a['ground_xy'] + b['ground_xy'])/2)
            if r['ok']:
                r['std'] = r['std_partial'] if r['mode'] != 'both views' else np.nanstd(mc_uncertainty(ctx, ctx.cal5, ctx.cal6, r['p5']['kp'], r['p6']['kp'], r['valid'], ctx.cfg.ALL_MC_N, ctx.cfg.SEED + k), axis=0)
                r['mean_std'] = np.nanmean(r['std'][r['valid']], axis=0)
                r['foot_vs_ground'] = float(np.linalg.norm(r['foot'][:2] - r['ground_mid']))
                r['palette'] = player_palette(ctx, r['X_ref'], a['label'])
                if ctx.cfg.KIT_FROM_BOX: r['palette'] = kit_from_boxes([(ctx.img5, a['box']), (ctx.img6, b['box'])], r['palette'])   # v11
                if r.get('disagree'): print(f"  {pid}: {r['note']}")
            ctx.PLAYERS.append(r)
        # v8: people seen by ONE camera only get a partial reconstruction too (depth from their ground-plane position + body model)
        _single_done = set()
        if ctx.cfg.PARTIAL_RECON and ctx.cfg.RECON_SINGLE_VIEW:
            for k, (cn, P_, UN, PID) in enumerate(((ctx.NA, ctx.PEOPLE5, ctx.UN5, ctx.PID5), (ctx.NB, ctx.PEOPLE6, ctx.UN6, ctx.PID6))):
                for i in UN:
                    d = P_[i]
                    try: r = reconstruct_person(ctx, d, None, anchor_xy=d['ground_xy']) if k == 0 else reconstruct_person(ctx, None, d, anchor_xy=d['ground_xy'])
                    except Exception as e: r = dict(ok=False, why=f'{type(e).__name__}: {e}')
                    r.update(id=PID[i], label=d['label'], i5=i if k == 0 else None, i6=i if k == 1 else None, match_cost=np.nan,
                             box5=d['box'] if k == 0 else None, box6=d['box'] if k == 1 else None, ground_mid=d['ground_xy'])
                    if r['ok']:
                        r['std'] = r['std_partial']; r['mean_std'] = np.nanmean(r['std'][r['valid']], axis=0)
                        r['foot_vs_ground'] = float(np.linalg.norm(r['foot'][:2] - r['ground_mid'])); r['palette'] = player_palette(ctx, r['X_ref'], d['label'])
                        if ctx.cfg.KIT_FROM_BOX: r['palette'] = kit_from_boxes([((ctx.img5, ctx.img6)[k], d['box'])], r['palette'])
                        _single_done.add(PID[i]); r['note'] = f"{cn} only: " + r['note']
                    ctx.PLAYERS.append(r)
        print(f'{len(ctx.PLAYERS)} person(s) reconstructed in {time.time()-t0:.1f}s ({sum(1 for r in ctx.PLAYERS if r.get("mode") == "partial")} partial: joints seen by one camera only)')
        rows = []
        for r in ctx.PLAYERS:
            if r['ok']: rows.append(dict(id=r['id'], shirt=r['label'], joints=f"{r['n_joints']}/17" + (f" + {r['n_one_view']} one-view" if r.get('n_one_view') else ''), foot_X=round(r['foot'][0], 2), foot_Y=round(r['foot'][1], 2), height_m=round(r['height'], 2),
                                         reproj_px=round(r['med_reproj'], 2), ground_plane_X=round(r['ground_mid'][0], 2), ground_plane_Y=round(r['ground_mid'][1], 2), foot_vs_ground_m=round(r['foot_vs_ground'], 2),
                                         mc_std_cm=tuple(int(round(v*100)) for v in r['mean_std'])))
            else: rows.append(dict(id=r['id'], shirt=r['label'], joints=r['why']))
        print(pd.DataFrame(rows).to_string(index=False))
        # single-view people: ground-plane position only
        ctx.SINGLE = [s for s in ([dict(id=ctx.PID5[i], cam=ctx.NA, label=ctx.PEOPLE5[i]['label'], xy=ctx.PEOPLE5[i]['ground_xy']) for i in ctx.UN5] + [dict(id=ctx.PID6[j], cam=ctx.NB, label=ctx.PEOPLE6[j]['label'], xy=ctx.PEOPLE6[j]['ground_xy']) for j in ctx.UN6])
                  if s['id'] not in _single_done]                      # v8: the ones reconstructed above are drawn as skeletons
        for s in ctx.SINGLE: print(f"  {s['id']} ({s['cam']} only, {s['label']}): ground-plane X = {s['xy'][0]:.1f} m, Y = {s['xy'][1]:.1f} m (depth Y uncertain by ~1-2 m)")


def player_mannequins(ctx):
    """Notebook cell 30."""
    if ctx.RUN_GK and ctx.cfg.RECONSTRUCT_ALL:
        ctx.OK = [r for r in ctx.PLAYERS if r['ok']]
        for r in ctx.OK:
            miss = [ctx.KP_NAMES[j] for j in range(17) if not r['valid'][j]]; print(f"{r['id']} ({r['label']}): {r['n_joints']}/17 joints triangulated" + (f", missing: {', '.join(miss)}" if miss else '') + (f", {ctx.NB} left/right swapped for {r['swapped']}" if r['swapped'] else '') + (f", drawn from one view/default: {', '.join(ctx.KP_NAMES[j] for j in sorted(r['soft']))}" if r['soft'] else '') + (f"  [PARTIAL: {r['note']}]" if r.get('mode') == 'partial' else ''))
            try: r['parts'] = build_mannequin(ctx, r['X_draw'], r['palette'], soft=r['soft'])
            except Exception as e: r['parts'] = []; print(f"  mannequin failed for {r['id']}: {type(e).__name__}: {e}")
        ctx.ALL_PARTS = [(f"{r['id']}_{n}", c, V, F) for r in ctx.OK for (n, c, V, F) in r['parts']]
        print(f'{len(ctx.OK)} mannequin(s), {sum(len(p[3]) for p in ctx.ALL_PARTS)} triangles')
        if ctx.cfg.SHOW_STEPS:
            # ---- whole frames with all mannequins and pitch lines
            fig, ax = plt.subplots(1, 2, figsize=(22, 6.5))
            for a, (cn, im, cal) in zip(ax, ((ctx.NA, ctx.img5, ctx.cal5), (ctx.NB, ctx.img6, ctx.cal6))):
                ren, _ = render_mesh_on_image(ctx, im, cal, ctx.ALL_PARTS, [0, 0, ctx.W, ctx.H], scale=1, half=(ctx.W, ctx.H), lw=2)
                a.imshow(cv2.cvtColor(ren, cv2.COLOR_BGR2RGB)); a.set_title(f'{cn}: all reconstructed players + pitch model'); a.axis('off')
            plt.tight_layout(); savefig(ctx, fig, 'all_players_fullframe.png'); show()
            # ---- one close-up row per player, both cameras
            if ctx.OK:
                fig, ax = plt.subplots(len(ctx.OK), 2, figsize=(11, 6.5*len(ctx.OK)), squeeze=False)
                for rr, r in enumerate(ctx.OK):
                    for cc, (cn, im, cal, bx) in enumerate(((ctx.NA, ctx.img5, ctx.cal5, r['box5']), (ctx.NB, ctx.img6, ctx.cal6, r['box6']))):
                        if bx is None:                                  # v8: this camera does not see the person: box of his projected skeleton, if inside the image
                            uvp, zp = cal.project(r['X_draw'][np.all(np.isfinite(r['X_draw']), 1)]); uvp = uvp[zp > 0]
                            bx = [uvp[:, 0].min(), uvp[:, 1].min(), uvp[:, 0].max(), uvp[:, 1].max()] if len(uvp) else None
                            if bx is None or bx[2] < 0 or bx[0] > ctx.W or bx[3] < 0 or bx[1] > ctx.H:
                                ax[rr, cc].axis('off'); ax[rr, cc].set_title(f"{r['id']} - {cn}: not in this view"); continue
                        ren, (x0, y0, x1, y1) = render_mesh_on_image(ctx, im, cal, r['parts'], bx, scale=8, half=(45, 65), draw_lines=True, lw=1)
                        ax[rr, cc].imshow(cv2.cvtColor(ren, cv2.COLOR_BGR2RGB), extent=(x0, x1, y1, y0)); ax[rr, cc].set_title(f"{r['id']} ({r['label']}) - {cn}"); ax[rr, cc].axis('off')
                plt.tight_layout(); savefig(ctx, fig, 'all_players_closeups.png'); show()
            # ---- tactical map (true view from above, goal on the left)
            fig, ax = plt.subplots(figsize=(13, 9)); plot_pitch_2d(ctx, ax, 0, 1, 1.5)
            for k_, r in enumerate(ctx.OK):
                col = ctx.TEAM_RGB.get(r['label'].split('/')[0], 'tab:gray')
                ax.errorbar(r['foot'][0], r['foot'][1], xerr=r['mean_std'][0], yerr=r['mean_std'][1], fmt='none', ecolor='orange', lw=1.5, zorder=4)
                for i_, j_ in ctx.EDGES:
                    if np.all(np.isfinite(r['X_ref'][[i_, j_]])): ax.plot(r['X_ref'][[i_, j_], 0], r['X_ref'][[i_, j_], 1], '-', color=col, lw=1.2, zorder=5)
                ax.scatter(*r['foot'][:2], s=130, color=col, edgecolor='k', zorder=6); ax.annotate(r['id'], r['foot'][:2], textcoords='offset points', xytext=((7, 7) if k_ % 2 == 0 else (-24, -16)), fontsize=11, weight='bold')
            for s in ctx.SINGLE:
                ax.scatter(*s['xy'], s=110, facecolor='none', edgecolor=ctx.TEAM_RGB.get(s['label'], 'tab:gray'), lw=2, zorder=6)
                ax.annotate(f"{s['id']}\n({s['cam']} only)", s['xy'], textcoords='offset points', xytext=(7, -16), fontsize=8)
            ax.set_xlim(*xr(ctx, -3, 48)); ax.set_ylim((72, -3) if ctx.cfg.MIRROR_Y_DISPLAY else (-3, 72)); ax.set_aspect('equal'); ax.grid(alpha=.3)
            ax.set_xlabel('X (m, along pitch)'); ax.set_ylabel('Y (m, across pitch)')
            ax.set_title(f"Tactical map (view from above, goal on the {ctx.GOAL_WORD}). Filled = triangulated (orange bars = MC 1 sigma); hollow = single camera, depth (Y) uncertain")
            savefig(ctx, fig, 'all_players_map.png'); show()
            # ---- interactive Plotly: all mannequins, buttons to jump to each player
            def mannequin_plotly_all(players):
                fig = go.Figure(); yr = (lambda lo, hi: [hi, lo]) if ctx.cfg.MIRROR_Y_DISPLAY else (lambda lo, hi: [lo, hi])
                for r in players:
                    groups = {}
                    for n, c, V, F in r['parts']: groups.setdefault(c, []).append((V, F))
                    for c, items in groups.items():
                        Vs, Fs, off = [], [], 0
                        for V, F in items: Vs.append(V); Fs.append(F + off); off += len(V)
                        V, F = np.vstack(Vs), np.vstack(Fs)
                        fig.add_trace(go.Mesh3d(x=V[:, 0], y=V[:, 1], z=V[:, 2], i=F[:, 0], j=F[:, 1], k=F[:, 2], color='rgb(%d,%d,%d)' % c, flatshading=True, name=r['id'], showlegend=False,
                                                lighting=dict(ambient=0.55, diffuse=0.85, specular=0.1)))
                for k_, p in ctx.PITCH.items(): fig.add_trace(go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode='lines', line=dict(color='white', width=4), showlegend=False))
                ax_ = dict(showbackground=False, showgrid=False, zeroline=False, showticklabels=False, title='')
                whole = {'scene.xaxis.range': xr(ctx, -2, 48), 'scene.yaxis.range': yr(-2, 72), 'scene.zaxis.range': [0, 5], 'scene.aspectratio': dict(x=50/74, y=1, z=0.07)}
                btn = [dict(label='whole pitch', method='relayout', args=[whole])]
                for r in players:
                    f = r['foot']; btn.append(dict(label=r['id'], method='relayout', args=[{'scene.xaxis.range': [f[0]-2, f[0]+2], 'scene.yaxis.range': yr(f[1]-2, f[1]+2), 'scene.zaxis.range': [0, 2.2], 'scene.aspectratio': dict(x=1, y=1, z=0.55)}]))
                fig.update_layout(scene=dict(xaxis=dict(range=whole['scene.xaxis.range'], **ax_), yaxis=dict(range=whole['scene.yaxis.range'], **ax_), zaxis=dict(range=[0, 5], **ax_), aspectmode='manual', aspectratio=whole['scene.aspectratio'],
                                  bgcolor='rgb(25,90,170)', camera=dict(eye=dict(x=1.5, y=1.5, z=0.9))), height=720, margin=dict(l=0, r=0, t=40, b=0), title='All reconstructed players (true scale; buttons jump to a player)',
                                  updatemenus=[dict(type='buttons', direction='right', x=0.02, y=1.0, buttons=btn)])
                return fig
            if ctx.OK:
                afig = mannequin_plotly_all(ctx.OK); afig.write_html(str(ctx.OUT / 'all_players_mannequins.html'), include_plotlyjs='cdn')
                try: afig.show()
                except Exception as e: print('interactive display not available here, open all_players_mannequins.html instead:', e)


def player_checks_and_export(ctx):
    """Notebook cell 31."""
    if ctx.RUN_GK and ctx.cfg.RECONSTRUCT_ALL and ctx.cfg.SHOW_STEPS:
        print('\n================ ALL-PLAYER ACCEPTANCE TESTS ================')
        n_before = len(ctx.RESULTS)
        for r in ctx.OK:
            pid = r['id']; ank = r['X_ref'][[15, 16], 2]; ank = ank[np.isfinite(ank)]
            check(ctx, f'{pid}: median reprojection < {ctx.cfg.MEDIAN_REPROJ_MAX_PX} px', r['med_reproj'] < ctx.cfg.MEDIAN_REPROJ_MAX_PX, f"{r['med_reproj']:.2f} px")
            if np.isfinite(r['height']): check(ctx, f'{pid}: height in (1.5, 2.1) m', np.isfinite(r['height']) and 1.5 <= r['height'] <= 2.1, f"{r['height']:.2f} m")
            else: print(f'SKIP - {pid}: height (nose or ankles not triangulated)')
            if len(ank): check(ctx, f'{pid}: ankles within {ctx.cfg.ANKLE_Z_MAX} m of the ground', len(ank) > 0 and bool(np.all(np.abs(ank) < ctx.cfg.ANKLE_Z_MAX)), f'ankle Z = {np.round(ank, 3)} m')
            else: print(f'SKIP - {pid}: ankles (not triangulated)')
            check(ctx, f'{pid}: foot on the pitch', -0.5 <= r['foot'][0] <= ctx.cfg.PITCH_L + 0.5 and -0.5 <= r['foot'][1] <= ctx.cfg.PITCH_W + 0.5, f"X = {r['foot'][0]:.1f}, Y = {r['foot'][1]:.1f}")
            check(ctx, f'{pid}: 3D foot agrees with the ground-plane estimate (< {ctx.cfg.FOOT_VS_GROUND_MAX} m)', r['foot_vs_ground'] < ctx.cfg.FOOT_VS_GROUND_MAX, f"{r['foot_vs_ground']:.2f} m")
        for r in ctx.PLAYERS:
            if not r['ok']: print('SKIP -', r['id'], r['why'])
        print(f'{sum(list(ctx.RESULTS.values())[n_before:])}/{len(ctx.RESULTS) - n_before} all-player checks passed')

    if ctx.RUN_GK and ctx.cfg.RECONSTRUCT_ALL:
        # ---- export
        allj = []
        for r in ctx.OK:
            allj.append(dict(id=r['id'], shirt=r['label'], mode=r.get('mode', 'both views'), one_view_joints=[ctx.KP_NAMES[j] for j in r.get('one_view', [])], foot_xy_m=[nn(float(r['foot'][0])), nn(float(r['foot'][1]))], height_m=nn(r['height']), median_reproj_px=nn(r['med_reproj']), mean_mc_std_xyz_m=[nn(float(v)) for v in r['mean_std']],
                             match_cost=nn(r['match_cost']), ground_plane_xy_m=[nn(float(v)) for v in r['ground_mid']],
                             joints=[dict(name=ctx.KP_NAMES[j], xyz_refined_m=[nn(float(v)) for v in r['X_ref'][j]], xyz_triangulated_m=[nn(float(v)) for v in r['X_tri'][j]], std_xyz_m=[nn(float(v)) for v in r['std'][j]],
                                          **{f'pixel_{ctx.NA}': [nn(float(v)) for v in r['p5']['kp'][j]], f'pixel_{ctx.NB}': [nn(float(v)) for v in r['p6']['kp'][j]]}, kept=bool(r['valid'][j]), source=('one view' if j in r.get('one_view', []) else 'both views' if r['valid'][j] else 'missing')) for j in range(17)]))
        json.dump(dict(frame=ctx.cfg.FRAME_ID, world_frame='metres, X along pitch, Y across, Z up (left-handed)', players=allj,
                       single_view=[dict(id=s['id'], camera=s['cam'], shirt=s['label'], ground_xy_m=[nn(float(v)) for v in s['xy']]) for s in ctx.SINGLE], edges=ctx.EDGES), open(ctx.OUT / 'players_3d.json', 'w'), indent=1)
        pd.DataFrame([dict(player=r['id'], shirt=r['label'], joint=ctx.KP_NAMES[j], X=r['X_ref'][j, 0], Y=r['X_ref'][j, 1], Z=r['X_ref'][j, 2], std_X=r['std'][j, 0], std_Y=r['std'][j, 1], std_Z=r['std'][j, 2], kept=bool(r['valid'][j]))
                      for r in ctx.OK for j in range(17)]).to_csv(ctx.OUT / 'players_3d.csv', index=False)
        mesh_to_obj(ctx.OUT / 'players_mannequins.obj', ctx.ALL_PARTS)
        print('written: players_3d.json, players_3d.csv, players_mannequins.obj, all_players_mannequins.html + figures/all_players_*.png')
