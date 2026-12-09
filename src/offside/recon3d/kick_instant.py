"""3D stage, section 13: the event's key players over kick +- 4 frames, toes / heels, skeleton at the exact kick instant.
Source: 3d-reconstruction.ipynb cell(s) 36.
"""
from scipy.optimize import linear_sum_assignment
import cv2
import numpy as np
import time
from .event import _find_video
from .mesh import build_mannequin, lift_missing_joints, ref_pos
from .multiview import BoneModel, bone_samples, estimate_pose23, get_rtmw, guarded_fit, lr_fix_views, seen23, sigma23, state_at
from .players import _no_pose
from .pose2d import estimate_pose
from .skeleton import body_height


def _pad(ctx, im):
    if im.shape[0] == ctx.H and im.shape[1] == ctx.W: return im
    out = np.zeros((ctx.H, ctx.W, 3), im.dtype); out[:min(ctx.H, im.shape[0]), :min(ctx.W, im.shape[1])] = im[:ctx.H, :ctx.W]; return out


def _iou_(a, b):
    ix, iy = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1])); it = ix*iy
    return it/((a[2] - a[0])*(a[3] - a[1]) + (b[2] - b[0])*(b[3] - b[1]) - it + 1e-9)


def _follow(box, dets):
    """the detection that continues `box` in the next frame (IoU, else nearest centre within half a body height)"""
    if not dets: return None
    best = max(dets, key=lambda d: _iou_(box, d))
    if _iou_(box, best) >= 0.3: return best
    c = np.array([(box[0] + box[2])/2, (box[1] + box[3])/2]); h = box[3] - box[1]
    near = min(dets, key=lambda d: np.linalg.norm(np.array([(d[0] + d[2])/2, (d[1] + d[3])/2]) - c))
    dn = np.linalg.norm(np.array([(near[0] + near[2])/2, (near[1] + near[3])/2]) - c); hr = (near[3] - near[1])/max(h, 1)
    return near if (dn < 0.5*h and 0.7 < hr < 1.4) else None


def _read_frames(ctx, cam, vf0, offs):
    v = _find_video(ctx, cam); out = {}
    if v is None: return out
    cap = cv2.VideoCapture(str(v)); cap.set(cv2.CAP_PROP_POS_FRAMES, int(vf0 + min(offs)))
    for o in range(min(offs), max(offs) + 1):
        ok, im = cap.read()
        if not ok: break
        if o in offs: out[o] = _pad(ctx, im)
    cap.release(); return out


def _obs(ctx, cam, cal, im, box, feet_on):
    p = estimate_pose(ctx, im, box, ctx.pose_model); kp = np.full((23, 2), np.nan); cf = np.zeros(23); sp = np.zeros(23)
    kp[:17], cf[:17], sp[:17] = p['kp'], p['conf'], p['spread_px']
    if feet_on:
        try:
            q = estimate_pose23(ctx, im, box); kp[17:], cf[17:], sp[17:] = q['kp'][17:], q['conf'][17:], q['spread_px'][17:]
        except Exception: pass
    return dict(cam=cam, cal=cal, kp=kp, conf=cf, seen=seen23(ctx, kp, cf, im.shape), sig=sigma23(ctx, cf, sp), box=list(box), swapped=[])


def kick_instant(ctx):
    """Notebook cell 36."""
    # =============== 16c. Event players over several frames: toes / heels, exact kick instant (v13) ===============
    # For the players that matter for the offside line (receiver, event players, defenders within EVENT_T_NEAR_M of the tracking line):
    #   frames kick +- EVENT_T_HALF of both cameras from the videos (never past decided_at_frame), each player's box followed from the event frame
    #   with the same person detector, the same pose model as sections 13-16 for the body + RTMW for big toe / small toe / heel, then ONE fit over
    #   all frames (reprojection, bone lengths learned from these frames, acceleration, feet on/above the ground, knee hinge + leg plane, weak pull to
    #   the tracking position) and the skeleton at the exact kick instant (kick frame + kick_subframe, interpolated). Section 16b uses the result.
    EVENT_T = {}

    if ctx.RUN_GK and ctx.cfg.RECONSTRUCT_ALL and ctx.cfg.EVENT_MODE and ctx.EVENT is not None and ctx.cfg.EVENT_MULTIFRAME:
        ev = ctx.EVENT; s_ = int(ev['direction']); fps_ = ctx.EVENT_FPS; t0 = time.time()
        tk = float(ev.get('kick_subframe', 0.0)); last = int(ev.get('decided_at_frame', 10**9)) - int(ev['kick_frame'])
        offs = [o for o in range(-ctx.cfg.EVENT_T_HALF, ctx.cfg.EVENT_T_HALF + 1) if o <= last]
        feet_on = bool(ctx.cfg.EVENT_FEET and get_rtmw(ctx) is not None)
        # event players <-> reconstructed players (tracking position at the kick, Hungarian)
        trk, vel = {}, {}
        for d in ev.get('all_defenders', []): trk[str(d['uid'])] = np.array([d['x'], d['y']], float)
        for p in ev.get('players', []): trk[str(p['uid'])] = np.array([p['x'], p['y']], float); vel[str(p['uid'])] = np.array([p.get('vx', 0) or 0, p.get('vy', 0) or 0], float)
        recs = [r for r in ctx.OK if r.get('box5') is not None or r.get('box6') is not None]
        uids = list(trk); Cm = np.array([[np.linalg.norm(np.asarray(r['foot'][:2]) - trk[u]) for u in uids] for r in recs]) if recs and uids else np.zeros((0, 0))
        m_ = {}
        if Cm.size:
            ri, ci = linear_sum_assignment(Cm)
            m_ = {uids[j]: recs[i] for i, j in zip(ri, ci) if Cm[i, j] <= ctx.cfg.EVENT_MATCH_MAX_M}
        line_t = float(ev.get('tracking', {}).get('line_x', np.nan))
        key = [u for u in m_ if u == str(ev.get('receiver')) or any(str(p['uid']) == u for p in ev.get('players', []))
               or (np.isfinite(line_t) and abs(trk[u][0] - line_t) <= ctx.cfg.EVENT_T_NEAR_M)]
        print(f"16c: {len(key)} key player(s) {key} over frames {offs[0]:+d}..{offs[-1]:+d} around the kick (kick instant {tk:+.2f} frame), "
              f"pose: {ctx.cfg.POSE_BACKEND} body" + (' + RTMW toes/heels' if feet_on else ' (no toes/heels: RTMW not available)'))
        frames = {c: _read_frames(ctx, c, ctx.EVENT_VF[c], offs) for c in (ctx.CAM_A, ctx.CAM_B)}
        for c, im0 in ((ctx.CAM_A, ctx.img5), (ctx.CAM_B, ctx.img6)): frames[c][0] = im0                       # the event frame itself (exactly what sections 13-16 used)
        if any(len(frames[c]) < 2 for c in (ctx.CAM_A, ctx.CAM_B)): print(f"  videos not found / unreadable for some camera ({ {c: len(f) for c, f in frames.items()} } frames): fewer frames used")
        dets = {}
        for c in (ctx.CAM_A, ctx.CAM_B):
            for o, im in frames[c].items():
                if o == 0: continue
                rr = ctx.det_model.predict(im, imgsz=ctx.cfg.DET_IMGSZ, conf=ctx.cfg.ALL_DET_CONF, classes=[0], device=ctx.DET_DEV, verbose=False)[0]
                dets[(c, o)] = [list(map(float, b)) for b in rr.boxes.xyxy.cpu().numpy() if (b[3] - b[1]) >= ctx.cfg.MIN_PERSON_H_PX]
        calc = {ctx.CAM_A: ctx.cal5, ctx.CAM_B: ctx.cal6}
        for u in key:
            r = m_[u]; OBSu = {}
            d_ = r.get('disagree') or {}; off_px = d_.get('other_offset_px'); chosen = d_.get('camera')
            for c, b0 in ((ctx.CAM_A, r.get('box5')), (ctx.CAM_B, r.get('box6'))):
                if b0 is None: continue
                boxes = {0: list(b0)}
                for direc in (1, -1):
                    b = list(b0); o = direc
                    while o in frames[c]:
                        b = _follow(b, dets.get((c, o), []))
                        if b is None: break
                        boxes[o] = b; o += direc
                for o, b in boxes.items():
                    try: ob = _obs(ctx, c, calc[c], frames[c][o], b, feet_on)
                    except Exception: continue
                    if chosen is not None and c != chosen and off_px is not None:          # the camera that disagrees: its bulk 2D offset removed
                        ob['kp'] = ob['kp'] - np.asarray(off_px, float)
                    OBSu.setdefault(o, []).append(ob)
            for o in sorted(OBSu): lr_fix_views(ctx, OBSu[o])
            T = [o for o in offs if OBSu.get(o)]
            if len(T) < 2 or 0 not in T: print(f'  uid {u}: too few frames ({T}) -> single-frame skeleton kept'); continue
            T = list(range(T[0], T[-1] + 1))
            bm = BoneModel(ctx); new = {}
            for o in T:
                for g, lst in bone_samples(ctx, OBSu.get(o, [])).items(): new.setdefault(g, []).extend(lst)
            bm.update(new)
            anc = np.array([trk[u] + vel.get(u, np.zeros(2))*(o - tk)/fps_ for o in T])
            h0 = float(r.get('height', np.nan)); hb = (max(ctx.cfg.HEIGHT_RANGE[0], h0 - 0.05), min(ctx.cfg.HEIGHT_RANGE[1], h0 + 0.05)) if np.isfinite(h0) else None
            if hb is not None and hb[0] > hb[1]: hb = tuple(ctx.cfg.HEIGHT_RANGE)
            try: ft = guarded_fit(ctx, OBSu, T, anc, bm, height_band=hb)
            except Exception as e: print(f'  uid {u}: multi-frame fit failed ({type(e).__name__}: {e}) -> single-frame skeleton kept'); continue
            if not ft['ok']: print(f"  uid {u}: {ft['why']} -> single-frame skeleton kept"); continue
            Xk, Ck, f_near = state_at(ft, tk); K = ft['K']
            near = [e for t_, k_, cam_, e, en in ft['obs_res'] if ft['T'][t_] in (int(np.floor(tk)), int(np.floor(tk)) + 1)]
            med = float(np.median(near)) if near else np.nan
            if not np.isfinite(med) or med > ctx.cfg.EVENT_T_MAX_REPROJ_PX:
                print(f'  uid {u}: multi-frame fit {med:.1f} px at the kick (> {ctx.cfg.EVENT_T_MAX_REPROJ_PX}) -> single-frame skeleton kept'); continue
            X23 = np.full((23, 3), np.nan); X23[K] = Xk; S23 = np.full((23, 3), np.nan)
            for k_, j in enumerate(K): S23[j] = np.sqrt(np.clip(np.diag(Ck[k_]), 0, None))
            old_x = float(np.nanmin(s_*r['X_ref'][:, 0])*s_) if np.isfinite(r['X_ref'][:, 0]).any() else np.nan
            poses = (r['p5'] if r.get('p5') is not None else _no_pose(), r['p6'] if r.get('p6') is not None else _no_pose())
            if chosen is not None: poses = (poses[0], _no_pose()) if chosen == ctx.CAM_A else (_no_pose(), poses[1])
            Xd, soft = lift_missing_joints(ctx, X23[:17], (ctx.cal5, ctx.cal6), poses)
            r.update(X_ref=X23[:17], X_feet=X23[17:], std=S23[:17], std_feet=S23[17:], X_draw=Xd, soft=soft, foot=ref_pos(X23[:17]), med_reproj=med,
                     temporal=dict(frames=[T[0], T[-1]], n_obs=len(ft['obs_res']), cams=sorted({o_['cam'] for o in T for o_ in OBSu.get(o, [])}), guard=ft.get('guard', []),
                                   feet=int(np.isfinite(X23[17:, 0]).sum()), bone_scale=round(bm.scale(), 3)))
            try: r['parts'] = build_mannequin(ctx, r['X_draw'], r['palette'], soft=r['soft'])
            except Exception as e: print(f'  uid {u}: mannequin failed ({e})')
            EVENT_T[u] = r['temporal']
            print(f"  uid {u} ({r['id']}): {len(T)} frames, cams {r['temporal']['cams']}, {len(ft['obs_res'])} keypoints, reprojection at the kick {med:.1f} px, "
                  f"{r['temporal']['feet']} toe/heel points, stature {h0:.2f} -> {body_height(ctx, r['X_ref']):.2f} m" + (f", guard loosened {ft['guard']}" if ft.get('guard') else '') + (f", cam{chosen} position (cameras disagree)" if chosen else ''))
        print(f'16c done in {time.time() - t0:.0f} s')
    elif ctx.cfg.EVENT_MODE:
        print('16c skipped (EVENT_MULTIFRAME off or no all-player reconstruction)')
