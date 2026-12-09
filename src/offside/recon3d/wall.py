"""3D stage, section 16: offside wall at the second-last defender, decision, 3D scene, camera frames, JSON.
Source: 3d-reconstruction.ipynb cell(s) 45.
"""
from scipy.optimize import linear_sum_assignment
import cv2
import json
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from .mesh import foot_forward, render_mesh_on_image, unit
from .multihmr import _U, _player_fg, mhmr_parts
from .setup import savefig
from ..common.plotting import show


def wall_parts(ctx, X, heading_xy, X_feet=None):
    """legal points of a reconstructed player {name: (point, joint)}: COCO head/trunk/legs + both boot tips. With toes / heels (16c): those
    points too, and the boot tip TOE_EXT beyond the big toe (heel -> toe) instead of BOOT_LEN guessed from the ankle"""
    P = {ctx.KP_NAMES[j]: (X[j], j) for j in ctx.WALL_LEGAL if np.all(np.isfinite(X[j]))}
    if X_feet is not None:
        names = ['left_big_toe', 'left_small_toe', 'left_heel', 'right_big_toe', 'right_small_toe', 'right_heel']
        for q, nm_ in enumerate(names):
            if np.all(np.isfinite(X_feet[q])): P[nm_] = (X_feet[q], 17 + q)
        done = set()
        for side, bt, hl, a in (('L', 0, 2, 15), ('R', 3, 5, 16)):
            if np.all(np.isfinite(X_feet[bt])):
                back = X_feet[hl] if np.all(np.isfinite(X_feet[hl])) else (X[a] if np.all(np.isfinite(X[a])) else None)
                if back is not None:
                    u = X_feet[bt] - back; u[2] = 0.0; n = np.linalg.norm(u)
                    if n > 1e-3:
                        t = X_feet[bt] + ctx.cfg.TOE_EXT*u/n; t[2] = max(0.02, X_feet[bt][2]); P[f'boot_tip_{side}'] = (t, 17 + bt); done.add(side)
        if len(done) == 2: return P
    fb = np.r_[unit(np.asarray(heading_xy, float)), 0.0] if np.linalg.norm(heading_xy) > 1e-6 else np.array([1.0, 0, 0])
    for side, (h, k, a) in (('L', (11, 13, 15)), ('R', (12, 14, 16))):
        if np.all(np.isfinite(X[[h, k, a]])):
            d = foot_forward(ctx, X[h], X[k], X[a], fb); t = X[a] + ctx.cfg.BOOT_LEN*d; t[2] = max(0.03, X[a][2] - 0.05); P[f'boot_tip_{side}'] = (t, a)
    return P


def _iou(a, b):
    if a is None or b is None: return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1])); i_ = ix*iy
    u_ = (a[2] - a[0])*(a[3] - a[1]) + (b[2] - b[0])*(b[3] - b[1]) - i_
    return float(i_/u_) if u_ > 0 else 0.0


def event_match(ctx, ev, players, single):
    """reconstructed players (and one-camera people) -> event uids. v26: first by BOX overlap in the event frames (the event / manual players carry
    their tracking boxes per camera; a reconstructed player has his detected boxes box5 / box6): identity, even when the tracking position is off;
    else by ground position (Hungarian, gate EVENT_MATCH_MAX_M)"""
    trk, tbox = {}, {}
    for d in ev.get('all_defenders', []): trk[str(d['uid'])] = np.array([d['x'], d['y']], float)
    for p in ev.get('players', []):
        trk[str(p['uid'])] = np.array([p['x'], p['y']], float)
        bx = p.get('boxes') or {}
        tbox[str(p['uid'])] = {c: (bx.get(str(c)) or {}).get('box') for c in (ctx.CAM_A, ctx.CAM_B)}
    uids = list(trk); rec = [(r['id'], np.asarray(r['foot'][:2], float), r) for r in players] + [(s_['id'], np.asarray(s_['xy'], float), None) for s_ in single]
    if not uids or not rec: return {}, trk
    BIG = 1e6; Cm = np.full((len(rec), len(uids)), BIG); how = {}
    for a, (rid, q, r) in enumerate(rec):
        for b, u in enumerate(uids):
            iou = max(_iou((r or {}).get('box5'), tbox.get(u, {}).get(ctx.CAM_A)), _iou((r or {}).get('box6'), tbox.get(u, {}).get(ctx.CAM_B))) if r is not None else 0.0
            d = float(np.linalg.norm(q - trk[u]))
            if iou >= 0.3: Cm[a, b] = 0.5*(1 - iou); how[(a, b)] = ('box', iou, d)
            elif d <= ctx.cfg.EVENT_MATCH_MAX_M: Cm[a, b] = 1 + d/ctx.cfg.EVENT_MATCH_MAX_M; how[(a, b)] = ('position', iou, d)
    ri, ci = linear_sum_assignment(Cm); out = {}
    for a, b in zip(ri, ci):
        if Cm[a, b] < BIG:
            h, iou, d = how[(a, b)]; out[uids[b]] = dict(id=rec[a][0], r=rec[a][2], dist=d, how=h, iou=iou)
    return out, trk


def deciding(ctx, uid, ev, match, trk, s):
    """value = s * x of the player's part nearest the goal line he is judged against; sigma; how it was obtained"""
    m = match.get(uid); pl = next((p for p in ev.get('players', []) if str(p['uid']) == uid), {})
    v = np.array([pl.get('vx', 0.0) or 0.0, pl.get('vy', 0.0) or 0.0]); head = v if np.linalg.norm(v) > 0.5 else np.array([s, 0.0])
    if m is not None and m['r'] is not None:
        r = m['r']; P = wall_parts(ctx, r['X_ref'], head, r.get('X_feet'))
        if P:
            name = max(P, key=lambda n: s*P[n][0][0]); Q, j = P[name]
            _ok_match = True
            Sj = r['std'][j] if j < 17 else r.get('std_feet', np.full((6, 3), np.nan))[j - 17]
            sd = float(Sj[0]) if np.isfinite(Sj[0]) else ctx.cfg.OFFSIDE_TRACK_SIGMA/2
            meth = ('3d' if not r.get('disagree') else f"3d, cam{r['disagree']['camera']} position (cameras disagree)") + (f", {r['temporal']['frames'][1] - r['temporal']['frames'][0] + 1} frames" if r.get('temporal') else ', 1 frame')
            txy = trk.get(uid)
            if txy is not None and abs(Q[0] - txy[0]) > ctx.cfg.WALL_MAX_X_DEV:
                if m.get('how') == 'box':      # identity from the boxes: the 3D body is the player, the tracking position is what is off
                    print(f"    note uid {uid}: 3D part {name} at x = {Q[0]:.2f} m, tracking x = {txy[0]:.2f} m (> {ctx.cfg.WALL_MAX_X_DEV} m apart); matched by his boxes -> 3D used")
                else:
                    print(f"    WARNING uid {uid}: 3D part {name} at x = {Q[0]:.2f} m but tracking x = {txy[0]:.2f} m (> {ctx.cfg.WALL_MAX_X_DEV} m): wrong match -> tracking used")
                    _ok_match = False
            if _ok_match: return dict(uid=uid, rid=m['id'], method=meth, part=name, x=float(Q[0]), value=float(s*Q[0]),
                                      sigma=float(np.sqrt(sd**2 + ctx.cfg.OFFSIDE_SIGMA_SYS**2 + r.get('sys_sigma_x', 0.0)**2)), point=Q.tolist())
    xy = trk.get(uid)
    if xy is None: return None
    return dict(uid=uid, rid=(m['id'] if m else None), method='tracking', part='tracking position + reach', x=float(xy[0] + s*ctx.cfg.OFFSIDE_TRACK_EXT),
                value=float(s*xy[0] + ctx.cfg.OFFSIDE_TRACK_EXT), sigma=float(ctx.cfg.OFFSIDE_TRACK_SIGMA), point=[float(xy[0] + s*ctx.cfg.OFFSIDE_TRACK_EXT), float(xy[1]), 0.1])


def offside_line(ctx, ev, players, single):
    s = int(ev['direction']); match, trk = event_match(ctx, ev, players, single)
    print(f"event {ev['id']}: {len(match)} of {len(trk)} event players matched to the reconstruction (by box overlap in the frames, else position within {ctx.cfg.EVENT_MATCH_MAX_M} m):")
    for u, m in sorted(match.items(), key=lambda t: t[0]):
        print(f"   uid {u:>4} -> {m['id']:<8} ({'3D' if m['r'] is not None else 'one camera only'}, by {m.get('how', 'position')}"
              + (f" (box overlap {m['iou']:.2f})" if m.get('how') == 'box' else '') + f", {m['dist']:.2f} m from its tracking position)")
    defs = [d for d in (deciding(ctx, str(d['uid']), ev, match, trk, s) for d in ev.get('all_defenders', [])) if d is not None]
    defs.sort(key=lambda d: -d['value'])
    if len(defs) < 2: print('fewer than 2 defenders in the event: no line'); return None
    ld = defs[1]
    if ev.get('force_line_uid') is not None:                          # manual mode: the line player chosen by the user
        f_ = next((d for d in defs if str(d['uid']) == str(ev['force_line_uid'])), None)
        if f_ is not None:
            if f_ is not ld: print(f"  line player forced to uid {f_['uid']} (MANUAL_LINE_DEFENDER); by 3D order the second-last would be uid {ld['uid']}")
            defs = [d for d in defs if d is not f_]; defs.insert(min(1, len(defs)), f_); ld = f_
    line = dict(source='second-last defender', **ld)
    bx = float(ev['ball']['x'])
    if ctx.cfg.OFFSIDE_BALL_LINE and s*bx > ld['value']:
        line = dict(source='ball', uid=None, rid=None, method='ball', part='ball', x=bx, value=s*bx, sigma=ctx.cfg.OFFSIDE_BALL_SIGMA, point=[bx, float(ev['ball']['y']), 0.11])
    rec = deciding(ctx, str(ev.get('receiver')), ev, match, trk, s)
    out = dict(event=ev['id'], direction=s, line=line, second_last=ld, last=defs[0], defenders=defs, receiver=rec, match={u: dict(id=m['id'], dist=round(m['dist'], 2)) for u, m in match.items()}, _match=match)
    if rec is not None:
        mg = rec['value'] - line['value']; sg = float(np.hypot(rec['sigma'], line['sigma'])); own = s*(rec['x'] - ctx.cfg.PITCH_L/2) < 0
        dec = 'ONSIDE (own half)' if own else 'OFFSIDE' if mg > ctx.cfg.OFFSIDE_K*sg else 'ONSIDE' if mg < -ctx.cfg.OFFSIDE_K*sg else 'TOO CLOSE: operator decides'
        out.update(margin_m=float(mg), sigma_m=sg, decision=dec)
    print(f"  defenders (part nearest their goal line, X):")
    for k, d in enumerate(defs[:5]):
        tx = trk.get(d['uid']); print(f"    {'last' if k == 0 else 'SECOND-LAST' if k == 1 else '':<12} uid {d['uid']:>4} ({d['rid'] or '-'}): {d['part']:<26} x = {d['x']:.3f} m (sigma {d['sigma']:.2f}, {d['method']})"
                                      + (f" | tracking x = {tx[0]:.2f} m" if tx is not None else ''))
    print(f"  OFFSIDE LINE: {line['source']} " + (f"uid {line['uid']}, {line['part']}" if line['uid'] is not None else '') + f" at x = {line['x']:.3f} m")
    if rec is not None:
        print(f"  receiver uid {rec['uid']} ({rec['rid'] or '-'}): {rec['part']} at x = {rec['x']:.3f} m ({rec['method']}) -> margin {out['margin_m']:+.3f} m (sigma {out['sigma_m']:.2f}) -> {out['decision']}")
    return out


def wall_quad(x, y0, y1, h):
    return np.array([[x, y0, 0.0], [x, y1, 0.0], [x, y1, h], [x, y0, h]])


def draw_wall_on_frame(im, cal, x, y0, y1, h, col, alpha):
    """translucent wall X = x, Y in [y0, y1], Z in [0, h] (edges sampled: lens distortion bends straight lines)"""
    n = 60; ys = np.linspace(y0, y1, n)
    P = np.vstack([np.c_[np.full(n, x), ys, np.zeros(n)], np.c_[np.full(n, x), ys[::-1], np.full(n, h)]])
    uv, z = cal.project(P)
    if np.any(z <= 0): return im
    ov = im.copy(); cv2.fillPoly(ov, [np.round(uv*16).astype(np.int32)], col, cv2.LINE_AA, 4)
    out = cv2.addWeighted(ov, alpha, im, 1 - alpha, 0)
    for a, b in ((0, n), (n, 2*n)):
        q = np.round(uv[a:b]*16).astype(np.int32); cv2.polylines(out, [q], False, col, 3, cv2.LINE_AA, 4)
    return out


def scene_mesh(ctx, r):
    """compact body mesh for the 3D scene: simplified to SCENE_FACES_PER_PLAYER triangles (fast-simplification, pip-installed if missing),
    unused vertices dropped, float32, one colour per triangle -> (V, F, facecolor list). Cached in r['scene_mesh']."""
    if r.get('scene_mesh') is not None: return r['scene_mesh']
    V, F = np.asarray(r['mesh_mhmr'], np.float64), np.asarray(r['mesh_faces'], np.int64)
    target = int(ctx.cfg.SCENE_FACES_PER_PLAYER or 0)
    if target and len(F) > target:
        try:
            try: import fast_simplification
            except ImportError:
                raise ImportError('fast-simplification is not installed: pip install -r requirements-gpu.txt (the notebook pip-installed it here)')
            V2, F2 = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32), target_reduction=1 - target/len(F))
            V, F = np.asarray(V2, np.float64), np.asarray(F2, np.int64)
        except Exception as e: print(f"  {r['id']}: mesh not simplified ({type(e).__name__}: {e}) -> full mesh in the scene")
    used = np.unique(F); remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used)); V, F = V[used], remap[F]
    if r.get('mesh_vcol') is not None:                                  # colours from the images: nearest original vertex
        from scipy.spatial import cKDTree
        vc = np.asarray(r['mesh_vcol'])[cKDTree(np.asarray(r['mesh_mhmr'])).query(V)[1]]; fc = vc[F].mean(1)
    else:                                                               # team kit / region colours
        fc = np.zeros((len(F), 3))
        for n, c, V_, F_ in mhmr_parts(ctx, V, F, r['palette'], False):
            idx = {tuple(t) for t in F_.tolist()}; m = np.array([tuple(t) in idx for t in F.tolist()]); fc[m] = c
    r['scene_mesh'] = (V.astype(np.float32), F.astype(np.int32), ['rgb(%d,%d,%d)' % tuple(int(v) for v in c) for c in fc]); return r['scene_mesh']


def wall_scene_plotly(ctx, players, W_, ev):
    """the all-players 3D scene (as section 16) + the offside wall, the deciding parts and the uids"""
    fig = go.Figure(); yr = (lambda lo, hi: [hi, lo]) if ctx.cfg.MIRROR_Y_DISPLAY else (lambda lo, hi: [lo, hi])
    rid2uid = {id(m['r']): u for u, m in W_['_match'].items() if m['r'] is not None}
    for r in players:
        if r.get('mesh_mhmr') is not None:                                  # body mesh: one compact trace per player
            V, F, fc = scene_mesh(ctx, r)
            fig.add_trace(go.Mesh3d(x=V[:, 0], y=V[:, 1], z=V[:, 2], i=F[:, 0], j=F[:, 1], k=F[:, 2], facecolor=fc, flatshading=False, name=r['id'], showlegend=False,
                                    lighting=dict(ambient=0.6, diffuse=0.8, specular=0.08, roughness=0.9, fresnel=0.05)))
            groups = {}
        else:
            groups = {}
            for n, c, V, F in r['parts']: groups.setdefault(c, []).append((V, F))
        for c, items in groups.items():
            Vs, Fs, off = [], [], 0
            for V, F in items: Vs.append(V); Fs.append(F + off); off += len(V)
            V, F = np.vstack(Vs), np.vstack(Fs)
            fig.add_trace(go.Mesh3d(x=V[:, 0], y=V[:, 1], z=V[:, 2], i=F[:, 0], j=F[:, 1], k=F[:, 2], color='rgb(%d,%d,%d)' % c, flatshading=len(F) < 3000, name=r['id'], showlegend=False,   # body meshes: smooth shading
                                    lighting=dict(ambient=0.55, diffuse=0.85, specular=0.1, roughness=0.9, fresnel=0.05)))
        if ctx.cfg.WALL_LABELS:
            top = np.nanmax(r['X_draw'][:, 2]) if np.isfinite(r['X_draw'][:, 2]).any() else 1.8; f = r['foot']
            fig.add_trace(go.Scatter3d(x=[f[0]], y=[f[1]], z=[top + 0.35], mode='text', text=[str(rid2uid.get(id(r), r['id']))], textfont=dict(color='white', size=13), showlegend=False))
    for k_, p in ctx.PITCH.items(): fig.add_trace(go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode='lines', line=dict(color='white', width=4), showlegend=False))
    L = W_['line']; x = L['x']
    ys = [r['foot'][1] for r in players] + [p[1] for p in (L['point'],)]
    y0, y1 = max(-1.0, min(ys) - ctx.cfg.WALL_Y_PAD), min(ctx.cfg.PITCH_W + 1.0, max(ys) + ctx.cfg.WALL_Y_PAD)
    Q = wall_quad(x, y0, y1, ctx.cfg.WALL_HEIGHT)
    fig.add_trace(go.Mesh3d(x=Q[:, 0], y=Q[:, 1], z=Q[:, 2], i=[0, 0], j=[1, 2], k=[2, 3], color=ctx.cfg.WALL_COLOR, opacity=ctx.cfg.WALL_OPACITY, flatshading=True, name='offside wall', showlegend=False))
    fig.add_trace(go.Scatter3d(x=[x, x, x, x, x], y=[y0, y1, y1, y0, y0], z=[0, 0, ctx.cfg.WALL_HEIGHT, ctx.cfg.WALL_HEIGHT, 0], mode='lines', line=dict(color=ctx.cfg.WALL_COLOR, width=6), showlegend=False))
    for d, col, lab in ((L, ctx.cfg.WALL_COLOR, 'line'), (W_.get('receiver'), 'rgb(230,40,40)', 'receiver')):
        if d is None or d.get('point') is None: continue
        q = d.get('point_shown', d['point']); fig.add_trace(go.Scatter3d(x=[q[0]], y=[q[1]], z=[q[2]], mode='markers', marker=dict(size=7, color=col, line=dict(color='white', width=2)),
                                                  name=f"{lab}: {d['part']}", showlegend=False))
    cx, cy = x, (y0 + y1)/2; xs_ = [r['foot'][0] for r in players]
    yc = float(np.mean([p[1] for p in (L.get('point'), (W_.get('receiver') or {}).get('point')) if p is not None])); hy = ctx.cfg.WALL_VIEW_HALF_Y   # v13: fixed framing
    near = {'scene.xaxis.range': [x - ctx.cfg.WALL_VIEW_HALF_X, x + ctx.cfg.WALL_VIEW_HALF_X], 'scene.yaxis.range': yr(yc - hy, yc + hy), 'scene.zaxis.range': [0, 4],
            'scene.aspectratio': dict(x=ctx.cfg.WALL_VIEW_HALF_X/hy, y=1, z=4/(2*hy)*1.6)}
    whole = {'scene.xaxis.range': [min(xs_ + [x]) - 3, max(xs_ + [x]) + 3], 'scene.yaxis.range': yr(-2, ctx.cfg.PITCH_W + 2), 'scene.zaxis.range': [0, 5],
             'scene.aspectratio': dict(x=(max(xs_ + [x]) - min(xs_ + [x]) + 6)/(ctx.cfg.PITCH_W + 4), y=1, z=0.07)}
    ax_ = dict(showbackground=False, showgrid=False, zeroline=False, showticklabels=False, title='')
    btn = [dict(label='offside line', method='relayout', args=[near]), dict(label='all players', method='relayout', args=[whole])]
    dec = W_.get('decision'); ttl = f"{ev['id']}: offside line = {L['source']}" + (f" {L['uid']} ({L['part']})" if L.get('uid') is not None else '') + f" at x = {x:.2f} m"
    if dec: ttl += f" | receiver {W_['receiver']['uid']}: margin {W_['margin_m']:+.2f} m (sigma {W_['sigma_m']:.2f}) -> {dec}"
    fig.update_layout(scene=dict(xaxis=dict(range=near['scene.xaxis.range'], **ax_), yaxis=dict(range=near['scene.yaxis.range'], **ax_), zaxis=dict(range=[0, 4], **ax_),
                                 aspectmode='manual', aspectratio=near['scene.aspectratio'], bgcolor='rgb(25,90,170)',
                                 camera=dict(eye=dict(x=-1.25*s_dir(ev), y=1.6 if not ctx.cfg.MIRROR_Y_DISPLAY else -1.6, z=0.75))),
                      height=760, margin=dict(l=0, r=0, t=50, b=0), title=ttl, updatemenus=[dict(type='buttons', direction='right', x=0.02, y=1.0, buttons=btn)])
    return fig


def s_dir(ev): return int(ev['direction'])


def offside_wall(ctx):
    """Notebook cell 45."""
    ctx.WALL = None
    ctx.WALL_LEGAL = [0, 1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16]

    if ctx.RUN_GK and ctx.cfg.RECONSTRUCT_ALL and ctx.cfg.EVENT_MODE and ctx.EVENT is not None:
        ctx.WALL = offside_line(ctx, ctx.EVENT, ctx.OK, ctx.SINGLE)
        if ctx.WALL is not None:
            L = ctx.WALL['line']; ev = ctx.EVENT
            # display: slide the deciding players' bodies so their forward-most point (no arms) sits exactly at the measured deciding X,
            # and draw the markers on the body there (X unchanged -> wall, margin and decision unchanged)
            _s = int(ev['direction'])
            for _d in (L, ctx.WALL.get('receiver')):
                if _d is None or _d.get('uid') is None or not str(_d.get('method', '')).startswith('3d'): continue
                _m = ctx.WALL['_match'].get(str(_d['uid'])); _r = _m['r'] if _m else None
                if _r is None or _r.get('mesh_mhmr') is None: continue
                _Vall = np.asarray(_r['mesh_mhmr'], float); _V = _U(ctx, _Vall); _H = _V[:, 2].max()
                _rax = np.linalg.norm(_V[:, :2] - _V[_V[:, 2] < 0.6*_H, :2].mean(0), axis=1); _keep = (_V[:, 2] < 0.5*_H) | (_rax < 0.20)
                _vk = _V[_keep]; _v = _vk[np.argmax(_s*_vk[:, 0])]; _dx = _d['x'] - _v[0]
                if abs(_dx) > 1.0: print(f"  note: body of {_d['uid']} moved {_dx:+.2f} m along the pitch to touch its measured point")
                _r['mesh_mhmr'] = _Vall + [_dx, 0.0, 0.0]; _r['scene_mesh'] = None; _d['point_shown'] = (_v + [_dx, 0.0, 0.0]).tolist()
            ys = [r['foot'][1] for r in ctx.OK] + [L['point'][1]]; y0, y1 = max(-1.0, min(ys) - ctx.cfg.WALL_Y_PAD), min(ctx.cfg.PITCH_W + 1.0, max(ys) + ctx.cfg.WALL_Y_PAD)
            # ---- 3D scene (same as the all-players scene of section 16) + wall
            wfig = wall_scene_plotly(ctx, ctx.OK, ctx.WALL, ev); wfig.write_html(str(ctx.OUT / f"event_{ev['id']}_offside_wall_3d.html"), include_plotlyjs='cdn')
            try: wfig.write_image(str(ctx.OUT / 'figures' / f"event_{ev['id']}_offside_wall_3d.png"), width=1400, height=800, scale=1)
            except Exception as e: print(f'(static PNG of the 3D scene needs kaleido: {type(e).__name__}; the interactive HTML is written)')
            print(f"3D scene: {sum(len(t.i) for t in wfig.data if t.type == 'mesh3d')} triangles")
            try: wfig.show()
            except Exception as e: print('interactive display not available here, open the HTML instead:', e)
            # ---- both camera frames: wall between the players (players on the camera's side of the line stay in front of it)
            col = tuple(int(c) for c in ctx.cfg.WALL_BGR); fr = []
            fig, ax = plt.subplots(2, 1, figsize=(20, 22))
            for a, (cn, im, cal) in zip(ax, ((ctx.NA, ctx.img5, ctx.cal5), (ctx.NB, ctx.img6, ctx.cal6))):
                side = np.sign(cal.C[0] - L['x'])
                behind = [p for r in ctx.OK if np.sign(r['foot'][0] - L['x']) != side for p in r['parts']]
                front = [p for r in ctx.OK if np.sign(r['foot'][0] - L['x']) == side for p in r['parts']]
                if ctx.cfg.FRAME_STYLE == 'broadcast':
                    # the real image + the translucent wall; players on this camera's side of the line are put back in front of it (their own pixels)
                    ren = draw_wall_on_frame(im.copy(), cal, L['x'], y0, y1, ctx.cfg.WALL_HEIGHT, col, ctx.cfg.WALL_ALPHA_FRAME)
                    bk = 'box5' if cn == ctx.NA else 'box6'
                    for r in ctx.OK:
                        if np.sign(r['foot'][0] - L['x']) != side or r.get(bk) is None: continue
                        fg, (X0, Y0), _ = _player_fg(im, r[bk])
                        if fg is None: continue
                        fg = cv2.dilate(fg, np.ones((3, 3), np.uint8)).astype(bool); sub = ren[Y0:Y0 + fg.shape[0], X0:X0 + fg.shape[1]]
                        sub[fg] = im[Y0:Y0 + fg.shape[0], X0:X0 + fg.shape[1]][fg]
                    # outline of the two deciding players (line player in the wall colour, receiver in red)
                    for d, c_ in ((L, col), (ctx.WALL.get('receiver'), (40, 40, 230))):
                        m_ = ctx.WALL['_match'].get(str(d.get('uid'))) if d is not None and d.get('uid') is not None else None
                        rr_ = m_['r'] if m_ is not None else None
                        if rr_ is None or rr_.get(bk) is None: continue
                        fg, (X0, Y0), _ = _player_fg(im, rr_[bk])
                        if fg is None: continue
                        cs, _ = cv2.findContours(cv2.dilate(fg, np.ones((3, 3), np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                        cs = [c__ + [X0, Y0] for c__ in cs if cv2.contourArea(c__) > 15]
                        cv2.drawContours(ren, cs, -1, (255, 255, 255), 3, cv2.LINE_AA); cv2.drawContours(ren, cs, -1, c_, 2, cv2.LINE_AA)
                else:
                    base, _ = render_mesh_on_image(ctx, im, cal, behind, [0, 0, ctx.W, ctx.H], scale=1, half=(ctx.W, ctx.H), lw=2)
                    base = draw_wall_on_frame(base, cal, L['x'], y0, y1, ctx.cfg.WALL_HEIGHT, col, ctx.cfg.WALL_ALPHA_FRAME)
                    ren, _ = render_mesh_on_image(ctx, base, cal, front, [0, 0, ctx.W, ctx.H], scale=1, half=(ctx.W, ctx.H), draw_lines=False, lw=2)
                for d, c_ in ((L, col), (ctx.WALL.get('receiver'), (40, 40, 230))):
                    if d is None or d.get('point') is None: continue
                    uv, z = cal.project(np.array([d.get('point_shown', d['point'])]))
                    if z[0] > 0: cv2.circle(ren, tuple(int(v) for v in uv[0]), 9, (255, 255, 255), 3, cv2.LINE_AA); cv2.circle(ren, tuple(int(v) for v in uv[0]), 9, c_, 2, cv2.LINE_AA)
                cv2.imwrite(str(ctx.OUT / 'figures' / f"event_{ev['id']}_offside_wall_{cn}.jpg"), ren, [cv2.IMWRITE_JPEG_QUALITY, 95])
                # zoom on the line and the deciding players
                pts = [p for p in (L.get('point'), (ctx.WALL.get('receiver') or {}).get('point')) if p is not None]
                uvp = cal.project(np.array(pts))[0]; cxp, cyp = uvp.mean(0); hw, hh = ctx.cfg.WALL_CROP_HALF
                x0_, y0_ = int(max(0, cxp - hw)), int(max(0, cyp - hh)); x1_, y1_ = int(min(ctx.W, cxp + hw)), int(min(ctx.H, cyp + hh))
                inside = 0 <= cxp < ctx.W and 0 <= cyp < ctx.H and x1_ - x0_ > 50 and y1_ - y0_ > 50
                a.imshow(cv2.cvtColor(ren[y0_:y1_, x0_:x1_] if inside else ren, cv2.COLOR_BGR2RGB)); a.axis('off')
                a.set_title(f"{cn}: offside wall at x = {L['x']:.2f} m ({L['source']}" + (f" {L['uid']}, {L['part']}" if L.get('uid') is not None else '') + ')', fontsize=12)
            plt.tight_layout(); savefig(ctx, fig, f"event_{ev['id']}_offside_wall_frames.png"); show(); plt.close(fig)
            json.dump(dict({k_: v_ for k_, v_ in ctx.WALL.items() if not k_.startswith('_')}, wall=dict(x=L['x'], y=[y0, y1], height=ctx.cfg.WALL_HEIGHT), frames=dict(cams=list(ctx.cfg.CAM_PAIR), frame_id=ctx.cfg.FRAME_ID)),
                      open(ctx.OUT / f"event_{ev['id']}_offside_wall.json", 'w'), indent=1, default=float)
            print(f"written: event_{ev['id']}_offside_wall_3d.html, figures/event_{ev['id']}_offside_wall_<cam>.jpg, event_{ev['id']}_offside_wall.json")
    elif ctx.cfg.EVENT_MODE:
        print('offside wall skipped: needs the all-player reconstruction (RECONSTRUCT_ALL) of the event frame pair')
