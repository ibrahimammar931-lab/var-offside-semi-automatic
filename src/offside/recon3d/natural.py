"""3D stage, section 14 (helpers): natural mannequin from one camera.
Source: 3d-reconstruction.ipynb cell(s) 38.
"""
import numpy as np
from .mesh import unit


def _view_score(ctx, cal, p, box, im):
    if box is None or p is None: return -1e9, None
    kp, cf = np.asarray(p['kp'], float), np.asarray(p['conf'], float); h, w = im.shape[:2]; b = ctx.cfg.NATURAL_BORDER_PX
    cut = box[0] <= b or box[1] <= b or box[2] >= w - b or box[3] >= h - b
    legs = cf[[11, 12, 13, 14, 15, 16]]; legs = np.where(np.isfinite(legs), legs, 0)
    return (box[3] - box[1]) * (0.3 if cut else 1.0) * (0.5 + float(np.mean(legs))), dict(cal=cal, kp=kp, cf=cf, cut=cut)


def _lift(parent, o, d, L, ref):
    """point on the ray o + s d at distance L from parent; of the two solutions, the one closer to ref (measured joint)"""
    s0 = float(np.dot(parent - o, d)); q = o + s0*d; e2 = L*L - float(np.sum((q - parent)**2))
    if e2 <= 0: return [parent + L*unit(q - parent)]                       # ray too far: bone pointed straight at its closest point
    c = [q - np.sqrt(e2)*d, q + np.sqrt(e2)*d]
    if ref is not None and np.all(np.isfinite(ref)): c.sort(key=lambda x: np.linalg.norm(x - ref))
    return c


def player_heading(ctx, r):
    """horizontal unit vector the player faces: measured toes (heel -> big toe, section 16c), else his tracking velocity (> 1 m/s), else None"""
    F = r.get('X_feet')
    if F is not None:
        F = np.asarray(F, float); v = [F[q] - F[h] for q, h in ((0, 2), (3, 5)) if np.isfinite(F[[q, h]]).all()]
        if v:
            v = np.mean(v, 0); v[2] = 0
            if np.linalg.norm(v) > 0.05: return unit(v), 'toes'
    ev = ctx.globals().get('EVENT')
    if ev is not None and r.get('foot') is not None:
        best = None
        for p in ev.get('players', []):
            d = np.hypot(p['x'] - r['foot'][0], p['y'] - r['foot'][1]); vel = np.array([p.get('vx') or 0.0, p.get('vy') or 0.0, 0.0])
            if d < ctx.cfg.EVENT_MATCH_MAX_M and np.linalg.norm(vel) > 1.0 and (best is None or d < best[0]): best = (d, unit(vel))
        if best: return best[1], 'running direction'
    return None, 'nose'


def natural_skeleton(ctx, r):
    ims = {ctx.NA: ctx.img5, ctx.NB: ctx.img6}; cand = [_view_score(ctx, ctx.cal5, r.get('p5'), r.get('box5'), ctx.img5), _view_score(ctx, ctx.cal6, r.get('p6'), r.get('box6'), ctx.img6)]
    v = None
    for sc_, v_ in sorted(cand, key=lambda t: -t[0]):                       # best view whose hips are seen (else the other camera)
        if v_ is None: continue
        c_ = v_['cf']
        if all(np.isfinite(v_['kp'][j]).all() and np.isfinite(c_[j]) and c_[j] >= ctx.cfg.KP_CONF_MIN for j in (11, 12)): v = v_; break
    if v is None: return None, 'hips not seen in either camera'
    cal, kp, cf = v['cal'], v['kp'], v['cf']
    HEAD_, head_src = player_heading(ctx, r)
    Xm = np.asarray(r['X_draw'], float); ok = lambda j: np.isfinite(kp[j]).all() and np.isfinite(cf[j]) and cf[j] >= ctx.cfg.KP_CONF_MIN
    o_all, d_all = cal.pixel_rays(np.nan_to_num(kp)); ray = lambda j: (o_all[j], d_all[j])
    def ray_of(uv): o, d = cal.pixel_rays(np.asarray(uv, float)[None]); return o[0], d[0]
    if not (ok(11) and ok(12)): return None, 'hips not seen in the best view'
    # body size: fixed (NATURAL_STATURE) or from this picture: metres per pixel at the measured pelvis, bones mostly in the picture plane
    mp_ = np.nanmean(Xm[[11, 12]], 0)
    if ctx.cfg.NATURAL_STATURE: S = ctx.cfg.NATURAL_STATURE/1.80
    elif np.all(np.isfinite(mp_)):
        mpp = float(np.linalg.norm(mp_ - cal.C))/float(cal.K[0, 0]); ratios = []
        for a_, b_, k_ in ((11, 13, 'thigh'), (12, 14, 'thigh'), (13, 15, 'shin'), (14, 16, 'shin'), (5, 11, 'spine'), (6, 12, 'spine'), (5, 7, 'upper_arm'), (6, 8, 'upper_arm')):
            if ok(a_) and ok(b_): ratios.append(np.linalg.norm(kp[a_] - kp[b_])*mpp/ctx.NATURAL_LEN[k_])
        S = float(np.percentile(ratios, 75))/0.97 if len(ratios) >= 4 else 1.0
        S = float(np.clip(S, ctx.cfg.NATURAL_STATURE_RANGE[0]/1.80, ctx.cfg.NATURAL_STATURE_RANGE[1]/1.80))
    else: S = 1.0
    Ln = {k: x*S for k, x in ctx.NATURAL_LEN.items()}
    # pelvis: on its pixel ray, closest to the measured pelvis
    mp = np.nanmean(Xm[[11, 12]], 0); o, d = ray_of((kp[11] + kp[12])/2)
    if not np.all(np.isfinite(mp)): mp = np.r_[r['foot'][:2], 0.95*S]
    P0 = o + float(np.dot(mp - o, d))*d
    def build(P0):
        X = np.full((17, 3), np.nan)
        for j in (11, 12): X[j] = _lift(P0, *ray(j), Ln['hip_half'], Xm[j])[0]
        # spine, shoulders, head
        msp = (kp[5] + kp[6])/2 if ok(5) and ok(6) else None
        up_ref = np.nanmean(Xm[[5, 6]], 0) if np.isfinite(Xm[[5, 6]]).all() else P0 + [0, 0, Ln['spine']]
        def cap(u, ref, deg):                                                    # direction u at most deg degrees from ref
            u, ref = unit(u), unit(ref); c = float(np.dot(u, ref))
            if c >= np.cos(np.deg2rad(deg)): return u
            h = unit(u - c*ref) if np.linalg.norm(u - c*ref) > 1e-6 else unit(np.cross(ref, [1.0, 0, 0]))
            return unit(np.cos(np.deg2rad(deg))*ref + np.sin(np.deg2rad(deg))*h)
        zup = np.array([0, 0, 1.0])
        if msp is not None:
            c_ = _lift(P0, *ray_of(msp), Ln['spine'], None); MS = max(c_, key=lambda x: x[2])          # the more upright of the two depths
            MS = P0 + Ln['spine']*cap(MS - P0, zup, ctx.cfg.NATURAL_MAX_LEAN_DEG)                          # a runner leans ~10-20 deg, not more
            for j in (5, 6): X[j] = _lift(MS, *ray(j), Ln['shoulder_half'], Xm[j])[0]
        else:
            MS = P0 + [0, 0, Ln['spine']]; side = unit(X[12] - X[11]); X[5], X[6] = MS - side*Ln['shoulder_half'], MS + side*Ln['shoulder_half']
        MS = (X[5] + X[6])/2
        spine = unit(MS - P0)
        if ok(0): c_ = _lift(MS, *ray(0), Ln['neck_head'], None); X[0] = max(c_, key=lambda x: x[2])
        else: X[0] = MS + Ln['neck_head']*spine
        X[0] = MS + Ln['neck_head']*cap(X[0] - MS, spine, 25)                                         # head on top of the spine
        for j, off in ((1, 0.035), (2, 0.035), (3, 0.075), (4, 0.075)):
            if ok(j): X[j] = _lift(X[0], *ray(j), off, Xm[j])[0]
        # facing direction (horizontal): from the torso, sign from the nose
        side = unit(X[6] - X[5]); upv = unit(MS - P0); fwd = np.cross(side, upv); fwd[2] = 0; fwd = unit(fwd)
        if HEAD_ is not None:
            fwd = fwd if np.dot(fwd, HEAD_) >= 0 else -fwd                # torso normal, sign from the heading
            if np.dot(fwd, HEAD_) < 0.5: fwd = HEAD_                         # torso far from the heading (noisy shoulders): heading itself
        elif np.dot(fwd, X[0] - MS) < 0: fwd = -fwd
        # face on the front of the head (the mannequin's head and boots follow the nose)
        X[0] = MS + Ln['neck_head']*unit(upv + 0.25*fwd)
        rt = unit(np.cross(fwd, [0, 0, 1.0]))
        rt = rt if np.dot(rt, X[6] - X[5]) >= 0 else -rt
        X[1], X[2] = X[0] - 0.035*rt + [0, 0, 0.03], X[0] + 0.035*rt + [0, 0, 0.03]
        X[3], X[4] = X[0] - 0.075*rt - 0.08*fwd + [0, 0, 0.02], X[0] + 0.075*rt - 0.08*fwd + [0, 0, 0.02]
        # arms
        for sh, el, wr in ((5, 7, 9), (6, 8, 10)):
            if ok(el): X[el] = _lift(X[sh], *ray(el), Ln['upper_arm'], Xm[el])[0]
            else: X[el] = X[sh] + Ln['upper_arm']*unit([0, 0, -1.0] + 0.2*fwd)
            if ok(wr): X[wr] = _lift(X[el], *ray(wr), Ln['forearm'], Xm[wr])[0]
            else: X[wr] = X[el] + Ln['forearm']*unit(0.6*fwd + [0, 0, -0.4])
            def flat(u, lim=0.35):                                                  # arms swing forward / back, little sideways
                u = unit(u); c = float(np.dot(u, side))
                return unit(u - (c - np.clip(c, -lim, lim))*side)
            ua = flat(cap(X[el] - X[sh], [0, 0, -1.0], ctx.cfg.NATURAL_ARM_MAX_DEG)); X[el] = X[sh] + Ln['upper_arm']*ua
            X[wr] = X[el] + Ln['forearm']*flat(cap(X[wr] - X[el], ua, 120), 0.5)
        # legs: the 2 x 2 depth choices of knee and ankle; knees bend forward, then closest to the measured joints
        for hp, kn, an in ((11, 13, 15), (12, 14, 16)):
            best = None
            kc = _lift(X[hp], *ray(kn), Ln['thigh'], Xm[kn]) if ok(kn) else [X[hp] + Ln['thigh']*unit([0, 0, -1.0] + 0.15*fwd)]
            for K_ in kc:
                ac = _lift(K_, *ray(an), Ln['shin'], Xm[an]) if ok(an) else [K_ + Ln['shin']*unit([0, 0, -1.0] - 0.1*fwd)]
                for A_ in ac:
                    bulge = float(np.dot(K_ - (X[hp] + A_)/2, fwd)); hyper = max(0.0, -bulge - 0.02)          # knee behind the hip-ankle line = broken leg
                    dist = sum(np.linalg.norm(a - m) for a, m in ((K_, Xm[kn]), (A_, Xm[an])) if np.isfinite(m).all())
                    up_ankle = max(0.0, A_[2] - K_[2] + 0.05)                                                  # ankle above the knee only in a real kick
                    sg = -1.0 if hp == 11 else 1.0                                                          # left leg on the left of the pelvis
                    cross = sum(max(0.0, 0.04 - sg*float(np.dot(Q - P0, side))) for Q in (K_, A_))           # crossed legs
                    lift_t = max(0.0, np.degrees(np.arccos(np.clip(-unit(K_ - X[hp])[2], -1, 1))) - 50)/45            # thigh raised > 50 deg (a high knee) is rare
                    cost = 10*hyper + dist + 2*up_ankle + 15*cross + 3*lift_t
                    if best is None or cost < best[0]: best = (cost, K_, A_)
            X[kn], X[an] = best[1], best[2]
        return X
    # depth along the pelvis ray: the body is rebuilt at the depth where its lower ankle touches the ground (that depth also gives the
    # right metres-per-pixel, so the bones lie in the picture plane instead of tilting towards the camera). Capped at NATURAL_MAX_SLIDE_M.
    o, d = ray_of((kp[11] + kp[12])/2); Pm = P0.copy()
    for _ in range(8):
        X = build(P0); zmin = min(X[15, 2], X[16, 2])
        if abs(d[2]) < 1e-3 or abs(zmin - ctx.cfg.ANKLE_Z) < 0.005: break
        P1 = P0 + (ctx.cfg.ANKLE_Z - zmin)/d[2]*d; h = P1 - Pm; hz = np.linalg.norm(h[:2])
        if hz > ctx.cfg.NATURAL_MAX_SLIDE_M: P1 = Pm + h*(ctx.cfg.NATURAL_MAX_SLIDE_M/hz)
        if np.linalg.norm(P1 - P0) < 1e-3: break
        P0 = P1
    X = build(P0); X[:, 2] += ctx.cfg.ANKLE_Z - min(X[15, 2], X[16, 2])
    # natural stance: the standing leg (lower ankle) has its foot under the body (<= NATURAL_STANCE_REACH_M from the pelvis, horizontally)
    # and bends at most NATURAL_STANCE_KNEE_DEG; the body (and the swinging leg, unchanged in shape) rises to fit. 2-bone IK, knee forward.
    sup = (11, 13, 15) if X[15, 2] <= X[16, 2] else (12, 14, 16); swg = (12, 14, 16) if sup[0] == 11 else (11, 13, 15)
    hp, kn, an = sup; P = (X[11] + X[12])/2
    MS_ = (X[5] + X[6])/2; fwd = unit(np.r_[(X[0] - MS_)[:2], 0.0])          # the face was put on the heading side in build()
    A = X[an].copy(); hvec = A[:2] - X[hp][:2]; reach = np.linalg.norm(hvec)
    if reach > ctx.cfg.NATURAL_STANCE_REACH_M: A[:2] = X[hp][:2] + hvec*(ctx.cfg.NATURAL_STANCE_REACH_M/reach)
    A[2] = ctx.cfg.ANKLE_Z; Lt, Ls = Ln['thigh'], Ln['shin']
    side_ = unit(X[12] - X[11]); side_ = unit(side_ - np.dot(side_, [0, 0, 1.0])*np.array([0, 0, 1.0]))
    def own_side(Q, hip_j, m=0.06):                                         # foot at least m on its own side of the pelvis centre
        sg = -1.0 if hip_j == 11 else 1.0; l = float(np.dot(Q - P, side_))*sg
        return Q + (m - l)*sg*side_ if l < m else Q
    def ik(Hj, Aq):                                                          # knee of a 2-bone leg hip -> ankle, bending forward
        D = Aq - Hj; dd = min(np.linalg.norm(D), Lt + Ls - 1e-4); u = unit(D)
        a1 = (Lt*Lt - Ls*Ls + dd*dd)/(2*dd); h1 = np.sqrt(max(Lt*Lt - a1*a1, 0.0))
        bd = fwd - np.dot(fwd, u)*u; bd = unit(bd) if np.linalg.norm(bd) > 1e-6 else unit(np.cross(u, [1.0, 0, 0]))
        return Hj + a1*u + h1*bd, Hj + dd*u
    A = own_side(A, hp); A[2] = ctx.cfg.ANKLE_Z
    th = np.deg2rad(ctx.cfg.NATURAL_STANCE_KNEE_DEG); dmax = np.sqrt(Lt*Lt + Ls*Ls + 2*Lt*Ls*np.cos(th))
    hz = np.linalg.norm(A[:2] - X[hp][:2]); need = np.sqrt(max(dmax*dmax - hz*hz, 0.0)) + A[2]
    lift = max(0.0, need - X[hp][2])
    keep = [j for j in range(17) if j not in (kn, an)]
    X[keep, 2] += lift; X[an] = A
    H_, D_ = X[hp], A - X[hp]; dist = min(np.linalg.norm(D_), Lt + Ls - 1e-4)
    a_ = (Lt*Lt - Ls*Ls + dist*dist)/(2*dist); hk = np.sqrt(max(Lt*Lt - a_*a_, 0.0)); u = unit(D_)
    bend = fwd - np.dot(fwd, u)*u; bend = unit(bend) if np.linalg.norm(bend) > 1e-6 else unit(np.cross(u, [1.0, 0, 0]))
    X[kn] = H_ + a_*u + hk*bend
    # swinging leg: on its own side, ankle not below the ground, knee forward; re-solved with the same bone lengths
    sh_, sk_, sa_ = swg; Aq = own_side(X[sa_].copy(), sh_); Aq[2] = max(Aq[2], ctx.cfg.ANKLE_Z)
    if np.linalg.norm(Aq - X[sa_]) > 0.01 or np.dot(X[sk_] - (X[sh_] + X[sa_])/2, fwd) < -0.02: X[sk_], X[sa_] = ik(X[sh_], Aq)   # only if it had to move
    return X, f"from {cal.name}, stature {1.80*S:.2f} m, facing from {head_src}" + (' (its box touches the border)' if v['cut'] else '')


def init_natural(ctx):
    """Notebook cell 38."""
    # =============== 16d. Natural mannequin (v15): appearance only, the measured skeleton is not touched ===============
    # The mannequin is rebuilt from ONE camera: the one that sees the player best (box not touching the image border, tallest box, most confident
    # legs). Each bone gets a standard length (NATURAL_STATURE) and is lifted from that camera's 2D keypoints: the joint lies on its pixel ray at
    # exactly the bone length from its parent, so in that camera the mannequin covers the player exactly. Of the two possible depths, the one
    # closer to the measured 3D joint is kept, and knees always bend forward. The body is placed at the measured pelvis and slid along the
    # camera ray until the lower ankle is at ankle height. Nothing else uses X_draw: the decision, the wall position, the JSON are unchanged.
    # NATURAL_STATURE = None -> each player's size from his picture (clamped to NATURAL_STATURE_RANGE); a number -> that stature for everyone
    ctx.NATURAL_LEN = dict(hip_half=0.105, spine=0.50, shoulder_half=0.195, neck_head=0.26, upper_arm=0.30, forearm=0.26, thigh=0.45, shin=0.44)   # for 1.80 m
