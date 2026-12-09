"""3D stage, section 12: kick-instant helpers (events file, cameras, legal parts, decision, VAR picture).
Source: 3d-reconstruction.ipynb cell(s) 33.
"""
from pathlib import Path
import cv2
import glob
import numpy as np
from .calib import Calib3D
from .mesh import foot_forward, nn, unit
from .pitch import p16
from .players import reconstruct_person
from .uncertainty import mc_uncertainty


def _search(name, roots):
    for r in roots:
        if r and Path(r).is_dir():
            hits = sorted(glob.glob(f'{r}/**/{name}', recursive=True))
            if hits: return Path(hits[0])
    return None


def find_events_file(ctx):
    if ctx.cfg.OFFSIDE_EVENTS: return Path(ctx.cfg.OFFSIDE_EVENTS) if Path(ctx.cfg.OFFSIDE_EVENTS).exists() else None
    return _search('offside_events.json', [ctx.cfg.KAGGLE_INPUT, ctx.cfg.KAGGLE_WORKING, ctx.cfg.UPLOADS_DIR, '.'])


def load_cam(ctx, cam, near=None):
    p = _search(f'calib3d_cam{cam}.json', [near, ctx.cfg.DATASET_DIR, ctx.cfg.KAGGLE_INPUT, ctx.cfg.UPLOADS_DIR, '.'])
    if p is None: raise FileNotFoundError(f'calib3d_cam{cam}.json not found (attach the calibration dataset)')
    return Calib3D.from_json(p)


def event_image(ctx, ev, cam, ev_dir):
    """The event frame of one camera: the JPG written by the offside notebook, else read from the camera's video at video_frame."""
    fr = ev['frames'][str(cam)]
    if fr.get('file'):
        p = Path(ev_dir) / fr['file']
        if p.exists():
            im = cv2.imread(str(p))
            if im is not None: return im, str(p)
    v = _search(fr.get('video') or f'cam{cam}.mp4', [ctx.cfg.DATASET_DIR, ctx.cfg.KAGGLE_INPUT, '.'])
    if v is None: raise FileNotFoundError(f"cam{cam}: no event frame file and video {fr.get('video')} not found")
    cap = cv2.VideoCapture(str(v)); cap.set(cv2.CAP_PROP_POS_FRAMES, int(fr['video_frame'])); ok, im = cap.read(); cap.release()
    if not ok: raise RuntimeError(f"cam{cam}: could not read frame {fr['video_frame']} of {v.name}")
    return im, f"{v.name}#{fr['video_frame']}"


def fit_calib_to_image(ctx, cal, im, nm):
    """Same size handling as section 2 (calibrated on 1920x1088, frames 1920x1080)."""
    cw, ch = cal.meta['image_size']; h, w = im.shape[:2]
    if [cw, ch] == [w, h]: return
    if ctx.cfg.SIZE_MISMATCH == 'error' or abs(cw - w) > 16 or abs(ch - h) > 16: raise AssertionError(f'{nm}: frame {w}x{h} vs calibration {cw}x{ch}')
    if ctx.cfg.SIZE_MISMATCH == 'recentre':
        cal.K[0, 2], cal.K[1, 2] = w/2, h/2; cal.cx, cal.cy = w/2, h/2
    cal.meta['image_size'] = [w, h]


class camera_pair:
    """Temporarily rebinds the globals the reconstruction functions use (cal5, cal6, img5, img6, H, W) to an event's camera pair."""
    NAMES = ('cal5', 'cal6', 'img5', 'img6', 'H', 'W')
    def __init__(self, ctx, ca, cb, ia, ib): self.ctx = ctx; self.new = dict(cal5=ca, cal6=cb, img5=ia, img6=ib, H=max(ia.shape[0], ib.shape[0]), W=max(ia.shape[1], ib.shape[1]))
    def __enter__(self):
        g = self.ctx.globals(); self.old = {k: g.get(k, None) for k in self.NAMES}
        Hh, Ww = self.new['H'], self.new['W']
        pad = lambda im: im if im.shape[:2] == (Hh, Ww) else cv2.copyMakeBorder(im, 0, Hh - im.shape[0], 0, Ww - im.shape[1], cv2.BORDER_REPLICATE)
        self.new['img5'], self.new['img6'] = pad(self.new['img5']), pad(self.new['img6'])
        g.update(self.new); return self
    def __exit__(self, *a): self.ctx.globals().update(self.old); return False


def facing_dir(X):
    """Horizontal facing direction of a skeleton (the chest normal, oriented towards the face), or None when the face is not triangulated."""
    fin = lambda *js: all(np.all(np.isfinite(X[j])) for j in js)
    if not fin(5, 6, 11, 12): return None
    msh, mhp = (X[5] + X[6])/2, (X[11] + X[12])/2; up = unit(msh - mhp); side = unit(X[6] - X[5]); side = unit(side - np.dot(side, up)*up)
    fwd = np.cross(side, up); face = [j for j in range(5) if fin(j)]
    if not face: return None
    fp = np.mean(X[face], 0)
    if np.linalg.norm(fp - msh) > 0.6: return None
    if np.dot(fwd, fp - msh) < 0: fwd = -fwd
    fwd[2] = 0.0; n = np.linalg.norm(fwd)
    return fwd/n if n > 1e-6 else None


def boot_dirs(ctx, X):
    """Horizontal direction of each boot: where the knee points (foot_forward), else the facing direction, else unknown (None)."""
    fb = facing_dir(X); out = {}
    for side, (h, k, a) in (('L', (11, 13, 15)), ('R', (12, 14, 16))):
        if not np.all(np.isfinite(X[[h, k, a]])): out[side] = None; continue
        d = foot_forward(ctx, X[h], X[k], X[a], fb if fb is not None else np.full(3, np.nan))
        out[side] = d if (d is not None and np.all(np.isfinite(d))) else None
    return out


def legal_parts(ctx, X, dirs):
    """Legal body points: COCO head/trunk/leg joints + one boot tip per foot (ankle + BOOT_LEN along the boot) when its direction is known."""
    P = {ctx.KP_NAMES[j]: X[j] for j in ctx.LEGAL_JOINTS if np.all(np.isfinite(X[j]))}
    for side, a in (('L', 15), ('R', 16)):
        d = dirs.get(side)
        if d is not None and np.all(np.isfinite(X[a])):
            t = X[a] + ctx.cfg.BOOT_LEN*d; t[2] = max(0.03, X[a, 2] - 0.05); P[f'boot_tip_{side}'] = t
    return P


def extreme_part(P, s):
    """The legal part furthest in the attacking direction s (towards the goal the attack plays to)."""
    if not P: return None, np.nan
    k = max(P, key=lambda n: s*P[n][0]); return k, float(s*P[k][0])


def person_at_kick(ctx, pl, cams, s, dt, seed, f0_xy):
    """3D of one event player at the kick instant -> dict(method, value = s * x of his most forward legal part, sigma, part, X, ...)."""
    a, b = cams; bx = pl.get('boxes', {})
    v = np.array([pl.get('vx', 0.0) or 0.0, pl.get('vy', 0.0) or 0.0, 0.0]); shift = v*dt
    track_xy = np.array([pl['x'], pl['y']])
    base = dict(uid=pl['uid'], team=pl.get('team'), role_in_event=pl.get('role_in_event'), v=v[:2].tolist(), track_xy=track_xy.tolist())
    why = None
    if str(a) in bx or str(b) in bx:                                   # v8: one view is enough for a partial reconstruction
        try:
            r = reconstruct_person(ctx, dict(box=bx[str(a)]['box']) if str(a) in bx else None, dict(box=bx[str(b)]['box']) if str(b) in bx else None, anchor_xy=f0_xy)
        except Exception as e:
            r = dict(ok=False, why=f'{type(e).__name__}: {e}')
        if r.get('ok'):
            foot_dist = float(np.linalg.norm(r['foot'][:2] - f0_xy))
            if r['med_reproj'] > ctx.cfg.OFFSIDE_MAX_REPROJ_PX: why = f"3D rejected: median reprojection {r['med_reproj']:.1f} px"
            elif foot_dist > ctx.cfg.OFFSIDE_MAX_FOOT_DIST: why = f'3D rejected: feet {foot_dist:.1f} m from his tracking position (wrong person in a box?)'
            else:
                X = r['X_ref'] + shift; dirs = boot_dirs(ctx, r['X_ref']); P = legal_parts(ctx, X, dirs); part, val = extreme_part(P, s)
                # Monte-Carlo: pixel + calibration noise -> spread of the most forward part (re-picked in every draw)
                MC = mc_uncertainty(ctx, ctx.cal5, ctx.cal6, r['p5']['kp'], r['p6']['kp'], r['valid'], ctx.cfg.OFFSIDE_MC_N, seed) + shift
                mc_vals = [extreme_part(legal_parts(ctx, MC[i], dirs), s)[1] for i in range(len(MC))]
                mc_vals = np.array([m for m in mc_vals if np.isfinite(m)])
                sig = float(np.std(mc_vals)) if len(mc_vals) > 5 else ctx.cfg.OFFSIDE_TRACK_SIGMA
                if r.get('mode') == 'partial':                         # v8: deciding part seen by one camera -> its depth uncertainty along the ray
                    jn = {'boot_tip_L': 15, 'boot_tip_R': 16}.get(part, ctx.KP_NAMES.index(part) if part in ctx.KP_NAMES else None)
                    if jn is not None and jn in r['one_view']: sig = float(np.hypot(sig if np.isfinite(sig) else 0.0, r['std_partial'][jn][0]))
                unknown_boot = [k for k, d in dirs.items() if d is None]
                if unknown_boot and part in ('left_ankle', 'right_ankle', 'boot_tip_L', 'boot_tip_R'):
                    sig = float(np.hypot(sig, ctx.cfg.BOOT_LEN/2))          # a boot of unknown direction may reach BOOT_LEN further
                opp = bool(any(s*p[0] > s*ctx.cfg.PITCH_L/2 for p in P.values()))
                return dict(base, method='3d' if r.get('mode') != 'partial' else '3d-partial', part=part, value=val, sigma=sig, x=float(s*val), parts={k: [round(float(c), 3) for c in p] for k, p in P.items()},
                            X=X, n_joints=r['n_joints'], med_reproj=r['med_reproj'], height=r['height'], foot_vs_track_m=foot_dist,
                            boot_dirs={k: (None if d is None else [round(float(c), 3) for c in d]) for k, d in dirs.items()}, in_opp_half=opp,
                            kp=(r['p5']['kp'], r['p6']['kp']), boxes=(bx.get(str(a), {}).get('box'), bx.get(str(b), {}).get('box')))
        else:
            why = f"3D failed: {r.get('why')}"
    else:
        why = 'not boxed in either camera of the pair'
    # tracking fallback: feet position + a typical reach of the most forward part, with a large uncertainty
    x = float(pl['x'] + shift[0]); val = s*x + ctx.cfg.OFFSIDE_TRACK_EXT
    return dict(base, method='tracking', part='tracking position + reach', value=float(val), sigma=float(ctx.cfg.OFFSIDE_TRACK_SIGMA), x=float(s*val),
                in_opp_half=bool(s*x + ctx.cfg.OFFSIDE_TRACK_EXT > s*ctx.cfg.PITCH_L/2), note=why)


def decide_event(ctx, ev, ev_dir):
    """Full 3D decision for one event. Returns a dict (also written to offside_decisions.json)."""
    a, b = ev['camera_pair']; s = int(ev['direction']); fps = float(OFF_DOC.get('fps', ctx.cfg.TEMPORAL_FPS)); dt = float(ev.get('kick_subframe', 0.0))/fps
    ca, cb = load_cam(ctx, a, ev_dir), load_cam(ctx, b, ev_dir)
    ia, src_a = event_image(ctx, ev, a, ev_dir); ib, src_b = event_image(ctx, ev, b, ev_dir)
    fit_calib_to_image(ctx, ca, ia, f'cam{a}'); fit_calib_to_image(ctx, cb, ib, f'cam{b}')
    out = dict(id=ev['id'], camera_pair=[a, b], frames=[src_a, src_b], kick_frame=ev['kick_frame'], kick_subframe=ev.get('kick_subframe', 0.0),
               direction=s, attack_team=ev['attack_team'], tracking=ev.get('tracking', {}), players=[], notes=[])
    with camera_pair(ctx, ca, cb, ia, ib):
        res = {}
        for k, pl in enumerate(ev['players']):
            f0_xy = np.array([pl['x'], pl['y']]) - np.array([pl.get('vx', 0) or 0, pl.get('vy', 0) or 0])*dt     # tracking position at the frame itself
            res[pl['uid']] = person_at_kick(ctx, pl, (a, b), s, dt, ctx.cfg.SEED + 1000*k, f0_xy)
        out['_images'] = (ca, cb, ctx.globals()['img5'].copy(), ctx.globals()['img6'].copy())
    # every defender tracked at the kick enters the line (reconstructed ones with their 3D part, the others from tracking)
    defs = {u: r for u, r in res.items() if r['role_in_event'] in ctx.DEF_ROLES or (r.get('team') not in (None, ev['attack_team']))}
    for d in ev.get('all_defenders', []):
        if d['uid'] not in defs:
            defs[d['uid']] = dict(uid=d['uid'], method='tracking', part='tracking position + reach', value=float(s*d['x'] + ctx.cfg.OFFSIDE_TRACK_EXT),
                                  sigma=float(ctx.cfg.OFFSIDE_TRACK_SIGMA), x=float(d['x'] + s*ctx.cfg.OFFSIDE_TRACK_EXT), role_in_event='defender (tracking only)', v=[0.0, 0.0])
    order = sorted(defs.values(), key=lambda r: -r['value'])
    if len(order) < 2:
        out.update(decision='NO LINE: fewer than 2 defenders', margin_m=None, sigma_m=None); out['players'] = list(res.values()); return out
    ld = order[1]; line, line_sig, line_src = ld['value'], ld['sigma'], 'second-last defender'
    if order[0]['method'] == 'tracking' and order[0]['value'] - order[1]['value'] < 2*ctx.cfg.OFFSIDE_TRACK_SIGMA:
        out['notes'].append('the two deepest defenders are close and one is tracking-only: their order is uncertain')
    bx_ = s*ev['ball']['x']
    if ctx.cfg.OFFSIDE_BALL_LINE and bx_ > line:
        line, line_sig, line_src = bx_, ctx.cfg.OFFSIDE_BALL_SIGMA, 'ball'
    rec = res.get(ev['receiver'])
    if rec is None:
        out.update(decision='RECEIVER NOT IN EVENT', margin_m=None, sigma_m=None); out['players'] = list(res.values()); return out
    sig_t = float(ev.get('kick_time_sigma_s', 0.02))*abs(s*(rec['v'][0] - (ld['v'][0] if line_src != 'ball' else 0.0)))
    sigma = float(np.sqrt(rec['sigma']**2 + line_sig**2 + ctx.cfg.OFFSIDE_SIGMA_SYS**2 + sig_t**2))
    margin = float(rec['value'] - line)
    if not rec.get('in_opp_half', True): decision = 'ONSIDE (own half)'
    elif margin > ctx.cfg.OFFSIDE_K*sigma: decision = 'OFFSIDE'
    elif margin < -ctx.cfg.OFFSIDE_K*sigma: decision = 'ONSIDE'
    else: decision = 'TOO CLOSE: operator decides'
    for r in res.values():                                             # every attacker in the event against the same line (information)
        if r['role_in_event'] not in ctx.DEF_ROLES and r.get('team') == ev['attack_team']:
            r['margin_m'] = float(r['value'] - line); r['sigma_m'] = float(np.sqrt(r['sigma']**2 + line_sig**2 + ctx.cfg.OFFSIDE_SIGMA_SYS**2))
    out.update(decision=decision, margin_m=margin, sigma_m=sigma, k=ctx.cfg.OFFSIDE_K, timing_sigma_m=sig_t,
               line=dict(source=line_src, value=float(line), x=float(s*line), sigma=float(line_sig), uid=(None if line_src == 'ball' else ld['uid']),
                         part=(None if line_src == 'ball' else ld['part']), method=(None if line_src == 'ball' else ld['method'])),
               attacker=dict(uid=rec['uid'], part=rec['part'], value=rec['value'], x=float(s*rec['value']), sigma=rec['sigma'], method=rec['method']),
               players=list(res.values()) + [d for d in order if d['uid'] not in res])
    if not rec['method'].startswith('3d'): out['notes'].append(f"receiver from tracking only ({rec.get('note')})")
    if line_src != 'ball' and not ld['method'].startswith('3d'): out['notes'].append(f"line defender {ld['uid']} from tracking only ({ld.get('note', '')})")
    return out


# ---------------- figures ----------------
def var_line_px(ctx, cal, x, y0=-1.0, y1=None, z=0.0):
    y1 = ctx.cfg.PITCH_W + 1.0 if y1 is None else y1
    P = np.c_[np.full(120, x), np.linspace(y0, y1, 120), np.full(120, z)]; uv, zc = cal.project(P); return uv[zc > 0.5]


def var_image(ctx, dec, which):
    """One camera of the pair, cropped around the receiver and the line: red = offside line, blue = attacker's most forward part,
    skeletons of the reconstructed players (red joint = the part that decides)."""
    ca, cb, ia, ib = dec['_images']; cal, im = (ca, ia) if which == 0 else (cb, ib)
    v = im.copy(); s = dec['direction']
    pts = []
    for r in dec['players']:
        if str(r.get('method', '')).startswith('3d'):
            X = r['X']; m = np.all(np.isfinite(X), 1); uv = np.full((17, 2), np.nan); uv[m] = cal.project(X[m])[0]
            col = (60, 60, 230) if r.get('role_in_event') in ctx.DEF_ROLES else (230, 160, 40)
            for i, j in ctx.EDGES:
                if m[i] and m[j]: cv2.line(v, p16(uv[i]), p16(uv[j]), col, 1, cv2.LINE_AA, 4)
            if r.get('X_feet') is not None:                                   # v9: toes and heels
                for a_, fi in ((15, (0, 1, 2)), (16, (3, 4, 5))):
                    for q_ in fi:
                        if m[a_] and np.all(np.isfinite(r['X_feet'][q_])):
                            cv2.line(v, p16(uv[a_]), p16(cal.project(r['X_feet'][q_][None])[0][0]), col, 1, cv2.LINE_AA, 4)
            pts += list(uv[m])
            for nm_, p in r['parts'].items():
                if nm_ == r['part']:
                    q = cal.project(np.asarray(p)[None])[0][0]; cv2.circle(v, p16(q), 5*16, (0, 0, 255), 2, cv2.LINE_AA, 4); pts.append(q)
        else:
            q = cal.project(np.array([[*r.get('track_xy', [r['x'], 34.0]), 0.0]]))[0][0]; pts.append(q)
            cv2.drawMarker(v, (int(q[0]), int(q[1])), (200, 200, 200), cv2.MARKER_TILTED_CROSS, 12, 2)
    if dec.get('line'):
        L = var_line_px(ctx, cal, dec['line']['x']); A = var_line_px(ctx, cal, dec['attacker']['x'])
        cv2.polylines(v, [np.round(L*16).astype(np.int32)], False, (0, 0, 255), 2, cv2.LINE_AA, 4)
        cv2.polylines(v, [np.round(A*16).astype(np.int32)], False, (255, 140, 0), 2, cv2.LINE_AA, 4)
    pts = np.array([p for p in pts if np.all(np.isfinite(p))]) if pts else np.zeros((0, 2))
    hx, hy = ctx.cfg.OFFSIDE_CROP_HALF; Hh, Ww = v.shape[:2]
    c = np.median(pts, 0) if len(pts) else np.array([Ww/2, Hh/2])
    x0, y0 = int(np.clip(c[0] - hx, 0, max(Ww - 2*hx, 0))), int(np.clip(c[1] - hy, 0, max(Hh - 2*hy, 0)))
    return v[y0:y0 + 2*hy, x0:x0 + 2*hx], v


def top_view(ctx, dec, ax):
    s = dec['direction']
    for r in dec['players']:
        col = 'tab:red' if r.get('role_in_event') in ctx.DEF_ROLES or 'defender' in str(r.get('role_in_event')) else 'tab:blue'
        if str(r.get('method', '')).startswith('3d'):
            X = r['X']
            for i, j in ctx.EDGES:
                if np.all(np.isfinite(X[[i, j]])): ax.plot(X[[i, j], 0], X[[i, j], 1], '-', c=col, lw=1)
            for a_, fi in ((15, (0, 1, 2)), (16, (3, 4, 5))):                  # v9: toes and heels
                for q_ in (fi if r.get('X_feet') is not None else ()):
                    F_ = r['X_feet'][q_]
                    if np.all(np.isfinite(F_)) and np.all(np.isfinite(X[a_])): ax.plot([X[a_, 0], F_[0]], [X[a_, 1], F_[1]], '-', c=col, lw=1)
            px = r['parts'][r['part']]; ax.scatter(px[0], px[1], s=60, facecolor='none', edgecolor='k', lw=1.5, zorder=5)
        else:
            ax.scatter(*r.get('track_xy', [r['x'], np.nan]), marker='x', c=col, s=50)
        xy = r['X'][[15, 16], :2].mean(0) if str(r.get('method', '')).startswith('3d') and np.all(np.isfinite(r['X'][[15, 16]])) else np.array(r.get('track_xy', [np.nan, np.nan]))
        ax.annotate(f"{r['uid']}", xy, textcoords='offset points', xytext=(5, 5), fontsize=8)
    if dec.get('line'):
        lx, axx = dec['line']['x'], dec['attacker']['x']
        ax.axvline(lx, c='red', lw=2, label=f"line ({dec['line']['source']}, {dec['line'].get('part') or 'ball'})")
        ax.axvspan(lx - ctx.cfg.OFFSIDE_K*dec['sigma_m']*s, lx + ctx.cfg.OFFSIDE_K*dec['sigma_m']*s, color='orange', alpha=0.2, label=f"± {ctx.cfg.OFFSIDE_K:g} σ")
        ax.axvline(axx, c='tab:blue', lw=1.5, ls='--', label=f"attacker {dec['attacker']['uid']} ({dec['attacker']['part']})")
        xs = [lx, axx]; ax.set_xlim(min(xs) - 6, max(xs) + 6)
    ys = [p[1] for r in dec['players'] for p in ([r['X'][[15, 16], :2].mean(0)] if str(r.get('method', '')).startswith('3d') else [r.get('track_xy', [np.nan, np.nan])])]
    ys = [y for y in ys if np.isfinite(y)] or [0.0, ctx.cfg.PITCH_W]
    y0, y1 = max(-2, min(ys) - 5), min(ctx.cfg.PITCH_W + 2, max(ys) + 5)
    ax.set_ylim((y1, y0) if ctx.cfg.MIRROR_Y_DISPLAY else (y0, y1)); ax.set_aspect('equal'); ax.grid(alpha=.3)
    ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=1, frameon=False)
    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)')


# _json_player: notebook cell 33 defined it, cell 34 replaces it -> module multiview


def init_kick_helpers(ctx):
    """Notebook cell 33."""
    # =============== 18. Offside event mode: the decision at the kick instant from the two views of each event ===============
    # Input: offside_events.json from the offside notebook (notebook 3). Each event lists the camera pair, the frames, and the players to
    # measure (receiver, attackers near the line, the two deepest defenders, defenders near the line) with their boxes in both cameras.
    # For every player: pose in both views -> triangulation -> constrained skeleton fit (same code as sections 5-8 and 16) -> shift to the
    # kick instant with his tracking velocity -> most forward LEGAL body part (head, trunk, legs, feet + boot tips; no arms) -> Monte-Carlo
    # spread of that part. A player not in both views, or whose 3D does not fit (reprojection, far from his tracking position), falls back to
    # his tracking position. Line = second-last defender's deepest legal part (or the ball when it is nearer the goal line).
    ctx.LEGAL_JOINTS = [0, 1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16]    # COCO: head, shoulders, hips, knees, ankles (law 11: arms do not count)
    ctx.DEF_ROLES = ('last_defender', 'second_last_defender', 'defender_near_line')
    print('offside event functions defined')
