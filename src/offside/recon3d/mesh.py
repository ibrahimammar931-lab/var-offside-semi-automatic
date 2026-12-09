"""3D stage, section 10: tube mannequin, mesh rendering and export helpers.
Source: 3d-reconstruction.ipynb cell(s) 23, 24, 25.
"""
from pathlib import Path
import cv2
import numpy as np
import plotly.graph_objects as go
from .event import xr
from .skeleton import bone_model


def ref_pos(X):
    f = X[[15, 16]]; f = f[np.all(np.isfinite(f), 1)]
    return f.mean(0) if len(f) else np.nanmean(X, 0)


def plot_pitch_2d(ctx, ax, a, b, lw=1):
    for k, p in ctx.PITCH.items(): ax.plot(p[:, a], p[:, b], color='gray' if k != 'goal' else 'k', lw=lw*(2 if k == 'goal' else 1))


def unit(v):
    n = np.linalg.norm(v); return v / n if n > 1e-9 else v


def tube(p0, p1, ru0, rv0, ru1, rv1, n=14, u_hint=None):
    a = unit(p1 - p0); t = np.array([0, 0, 1.]) if abs(a[2]) < 0.9 else np.array([1., 0, 0])
    u = unit(np.cross(a, t))
    if u_hint is not None and np.linalg.norm(u_hint - np.dot(u_hint, a)*a) > 1e-6: u = unit(u_hint - np.dot(u_hint, a)*a)
    v = np.cross(a, u); th = np.linspace(0, 2*np.pi, n, endpoint=False); cu, cv_ = np.cos(th)[:, None]*u, np.sin(th)[:, None]*v
    V = np.vstack([p0 + ru0*cu + rv0*cv_, p1 + ru1*cu + rv1*cv_]); F = []
    for i in range(n): j = (i + 1) % n; F += [[i, j, n + i], [j, n + j, n + i]]
    return V, np.array(F)


def sphere(c, r, sz=1.0, nlat=7, nlon=12):
    V = [c + np.array([0, 0, r*sz])]; F = []
    for a in range(1, nlat):
        ph = np.pi*a/nlat
        for b in range(nlon): th = 2*np.pi*b/nlon; V.append(c + np.array([r*np.sin(ph)*np.cos(th), r*np.sin(ph)*np.sin(th), r*sz*np.cos(ph)]))
    V.append(c - np.array([0, 0, r*sz])); V = np.array(V); last = len(V) - 1
    for b in range(nlon): F.append([0, 1 + b, 1 + (b + 1) % nlon])
    for a in range(nlat - 2):
        for b in range(nlon):
            i, j = 1 + a*nlon + b, 1 + a*nlon + (b + 1) % nlon; F += [[i, j, i + nlon], [j, j + nlon, i + nlon]]
    for b in range(nlon): F.append([last, last - nlon + (b + 1) % nlon, last - nlon + b])
    return V, np.array(F)


def limb(p0, p1, r0, r1):
    V, F = tube(p0, p1, r0, r0, r1, r1); V1, F1 = sphere(p0, r0, nlat=5); V2, F2 = sphere(p1, r1, nlat=5)
    return np.vstack([V, V1, V2]), np.vstack([F, F1 + len(V), F2 + len(V) + len(V1)])


def complete_skeleton(ctx, X, impute_limbs=True):
    """Fill joints that could not be triangulated (player cut off by the image border / hidden in one camera).
    Torso: missing shoulder/hip from its partner + default widths; missing pair from the other pair + default torso length.
    Limbs (optional): missing elbow hangs down from the shoulder, missing knee below the hip, missing ankle extends the thigh.
    Returns (X_completed, set_of_imputed_joint_indices, note) ; X_completed is None if < 2 torso joints are available."""
    X = np.array(X, float); fin = np.all(np.isfinite(X), 1); imp = set(); zhat = np.array([0, 0, 1.])
    D = dict(shoulders=0.40, hips=0.27, torso=0.52, upper_arm=0.31, thigh=0.45, shin=0.43)
    sh = [j for j in (5, 6) if fin[j]]; hp = [j for j in (11, 12) if fin[j]]
    if len(sh) + len(hp) < 2: return None, imp, 'fewer than 2 of the 4 torso joints (shoulders/hips) were triangulated'
    same = [(s, h) for s, h in ((5, 11), (6, 12)) if fin[s] and fin[h]]
    tl = D['torso']
    if same:
        l = np.linalg.norm(X[same[0][0]] - X[same[0][1]])
        if 0.75*D['torso'] <= l <= 1.25*D['torso']: tl = l
    if len(sh) == 2 and len(hp) == 2: up = unit((X[5] + X[6])/2 - (X[11] + X[12])/2)
    elif same:
        up = unit(X[same[0][0]] - X[same[0][1]])
        if up[2] < 0.5: up = zhat                       # implausible lean from noisy depth -> assume upright
    else: up = zhat
    if len(sh) == 2: side = X[6] - X[5]
    elif len(hp) == 2: side = X[12] - X[11]
    else:                                                 # no shoulder pair and no hip pair: use the face point, else an assumed axis (cosmetic only)
        side = np.array([1., 0, 0]); fpts = [j for j in range(5) if fin[j]]; j0 = (sh + hp)[0]
        if fpts:
            v = np.mean(X[fpts], 0) - X[j0]; v = v - np.dot(v, up)*up
            if 0.10 <= np.linalg.norm(v) <= 0.45: side = v if j0 in (5, 11) else -v   # horizontal vector joint -> face points to the body midline
    side = unit(side - np.dot(side, up)*up)
    if np.linalg.norm(side) < 0.5: side = unit(np.cross(up, np.array([0, 1., 0])))
    shw = np.linalg.norm(X[6] - X[5]) if len(sh) == 2 else (np.linalg.norm(X[12] - X[11])*D['shoulders']/D['hips'] if len(hp) == 2 else D['shoulders'])
    hpw = np.linalg.norm(X[12] - X[11]) if len(hp) == 2 else shw*D['hips']/D['shoulders']
    shw_i, hpw_i = float(np.clip(shw, 0.28, 0.50)), float(np.clip(hpw, 0.18, 0.34))
    def mid(f, w, ids):
        if len(f) == 2: return (X[ids[0]] + X[ids[1]])/2
        return X[f[0]] + (side if f[0] == ids[0] else -side)*w/2
    msh = mid(sh, shw_i, (5, 6)) if sh else None; mhp = mid(hp, hpw_i, (11, 12)) if hp else None
    if msh is None: msh = mhp + up*tl
    if mhp is None: mhp = msh - up*tl
    for j, m, w, s in ((5, msh, shw_i, -1), (6, msh, shw_i, 1), (11, mhp, hpw_i, -1), (12, mhp, hpw_i, 1)):
        if not fin[j]: X[j] = m + s*side*w/2; imp.add(j)
    if impute_limbs:
        for s_, el in ((5, 7), (6, 8)):
            if not np.all(np.isfinite(X[el])): X[el] = X[s_] - up*D['upper_arm']; imp.add(el)
        for h_, kn, an in ((11, 13, 15), (12, 14, 16)):
            if not np.all(np.isfinite(X[kn])): X[kn] = X[h_] - zhat*D['thigh']; imp.add(kn)
            if not np.all(np.isfinite(X[an])):
                a = X[kn] + unit(X[kn] - X[h_])*D['shin']; a[2] = max(a[2], ctx.cfg.ANKLE_Z); X[an] = a; imp.add(an)
    return X, imp, ('imputed joints: ' + ', '.join(ctx.KP_NAMES[j] for j in sorted(imp))) if imp else ''


def lift_missing_joints(ctx, X, cams, poses, min_conf=0.15):
    """Arm/leg joints that could not be triangulated but are seen in one camera (conf >= min_conf) are put on that camera's ray at the bone length from their parent joint
    (two solutions on the ray: the one closer to a hanging limb is kept). The image position fixes X and Z well, only the weak depth axis is a guess; this keeps a running
    stride instead of hanging the leg straight down. Returns (X_for_drawing, set of joints that were not triangulated). Measured values (X_ref) are not touched."""
    X0 = np.array(X, float); fin0 = np.all(np.isfinite(X0), 1); Xc = complete_skeleton(ctx, X0, impute_limbs=False)[0]
    if Xc is None: return X0, set()
    Lm = bone_model(ctx, np.where(fin0[:, None], X0, np.nan)); X1 = Xc.copy()
    for p, j, key, side in ctx.CHAINS:
        if np.all(np.isfinite(X1[j])) or not np.all(np.isfinite(X1[p])): continue
        k = int(np.argmax([ps['conf'][j] for ps in poses]))
        if poses[k]['conf'][j] < min_conf: continue
        o, d = cams[k].pixel_rays(np.asarray(poses[k]['kp'][j], float)[None]); o, d = o[0], d[0]
        L = Lm[ctx.gid(key, side)]; w = o - X1[p]; b = float(d @ w); disc = b*b - float(w @ w - L*L); hang = X1[p] - np.array([0, 0, L])
        if disc >= 0: Xj = min((o + (-b + s*np.sqrt(disc))*d for s in (-1, 1)), key=lambda q: np.linalg.norm(q - hang))
        else: q = o - b*d; Xj = X1[p] + L*unit(q - X1[p])               # ray does not reach the sphere: closest point, pulled onto the sphere
        X1[j] = Xj
    return X1, {j for j in range(17) if np.all(np.isfinite(X1[j])) and not fin0[j]}


def foot_forward(ctx, hip, knee, ankle, fallback):
    """Boot direction (horizontal unit vector): the foot points roughly where the knee points. Knee bulge = knee minus the middle of the hip-ankle line.
    Straight leg (bulge < FOOT_KNEE_MIN) or a knee pointing backwards relative to the torso (depth noise) -> fallback (torso direction)."""
    if ctx.cfg.FOOT_DIR != 'knee': return fallback
    f = np.asarray(knee, float) - (np.asarray(hip, float) + np.asarray(ankle, float))/2; f[2] = 0.0
    if not np.all(np.isfinite(f)) or np.linalg.norm(f) < ctx.cfg.FOOT_KNEE_MIN: return fallback
    f = unit(f)
    return fallback if float(np.dot(f, fallback)) < -0.3 else f


def _sample_colour(ctx, points):
    """Median RGB of small patches around 3D points projected into both cameras; grass-coloured pixels are dropped (if enough others remain)."""
    vals, rr = [], int(ctx.cfg.COLOR_SAMPLE_R)
    for im, cl in ((ctx.img5, ctx.cal5), (ctx.img6, ctx.cal6)):
        uv, z = cl.project(np.asarray(points, float))
        for (u, v), zz in zip(uv, z):
            if not (zz > 0 and np.isfinite(u) and np.isfinite(v)): continue
            x, y = int(round(u)), int(round(v))
            if rr <= x < ctx.W - rr and rr <= y < ctx.H - rr: vals.append(im[y - rr:y + rr + 1, x - rr:x + rr + 1].reshape(-1, 3))
    if not vals: return None
    px = np.vstack(vals).astype(np.uint8)
    hsv = cv2.cvtColor(px[None], cv2.COLOR_BGR2HSV)[0]
    grass = (hsv[:, 0] >= 31) & (hsv[:, 0] <= 90) & (hsv[:, 1] >= 50)
    if (~grass).sum() >= max(3, 0.3*len(px)): px = px[~grass]
    return np.median(px, axis=0)[::-1]


def sample_kit(ctx, X, base=None):
    """Palette with shirt / shorts / socks sampled from the images (several points per region, both cameras). Regions that cannot be sampled keep `base`."""
    pal = dict(base or ctx.MCOL)
    Xc = complete_skeleton(ctx, X, impute_limbs=False)[0]
    if Xc is None: return pal
    fin = lambda *js: all(np.all(np.isfinite(Xc[j])) for j in js)
    msh, mhp = (Xc[5] + Xc[6])/2, (Xc[11] + Xc[12])/2; up = unit(msh - mhp)
    sd = Xc[6] - Xc[5]; sd = sd - np.dot(sd, up)*up; half = float(np.clip(np.linalg.norm(sd)/2, 0.12, 0.25)); sd = unit(sd)
    shirt = [msh + a*(mhp - msh) + b*half*sd for a in (0.2, 0.4, 0.6) for b in (-0.35, 0.0, 0.35)]
    shorts = [mhp - 0.06*up + b*half*sd for b in (-0.5, 0.0, 0.5)] + [Xc[h] + 0.25*(Xc[k] - Xc[h]) for h, k in ((11, 13), (12, 14)) if fin(h, k)]
    socks = [Xc[k] + a*(Xc[an] - Xc[k]) for k, an in ((13, 15), (14, 16)) if fin(k, an) for a in (0.4, 0.6, 0.8)]
    def bright(c): return tuple(int(v) for v in np.clip(np.asarray(c, float)*1.1, 0, 255))
    for key, pts in (('shirt', shirt), ('shorts', shorts), ('socks', socks)):
        c = _sample_colour(ctx, pts) if pts else None
        if c is not None: pal[key] = bright(c)
    if not socks: pal['socks'] = pal['shorts']
    return pal


def build_mannequin(ctx, X, pal=None, impute=True, soft=()):
    pal = pal or ctx.MCOL
    X, imp, note = complete_skeleton(ctx, X, impute_limbs=impute); imp = set(imp) | set(soft)
    if X is None: print('  mannequin skipped:', note); return []
    ok = lambda *js: all(np.all(np.isfinite(X[j])) for j in js)
    shl, shr, hpl, hpr = X[5], X[6], X[11], X[12]; msh, mhp = (shl + shr)/2, (hpl + hpr)/2
    up = unit(msh - mhp); side = unit(shr - shl); side = unit(side - np.dot(side, up)*up); fwd = np.cross(side, up)
    face = [j for j in range(5) if ok(j)]; fp = X[0] if ok(0) else (np.mean(X[face], 0) if face else None)
    if fp is not None and np.linalg.norm(fp - msh) > 0.6: fp = None          # face points inconsistent with the torso -> ignore
    if fp is not None and np.dot(fwd, fp - msh) < 0: fwd = -fwd
    zhat = np.array([0, 0, 1.]); fh = unit(fwd - np.dot(fwd, zhat)*zhat); parts = []
    def add(name, col, VF, js=()):
        parts.append((name + ('_imputed' if any(j in imp for j in js) else ''), pal[col], VF[0], VF[1]))
    wsh, whp = np.linalg.norm(shr - shl)/2 + 0.03, np.linalg.norm(hpr - hpl)/2 + 0.04
    add('torso', 'shirt', tube(mhp + up*0.02, msh + up*0.02, whp*0.95, 0.10, wsh, 0.11, n=16, u_hint=side), (5, 6, 11, 12))
    add('pelvis', 'shorts', tube(mhp - up*0.10, mhp + up*0.10, whp, 0.11, whp*0.95, 0.105, n=16, u_hint=side), (11, 12))
    hc = (X[0] - fwd*0.07 + up*0.03) if ok(0) else (fp - fwd*0.02 if fp is not None else msh + up*0.25)
    add('neck', 'skin', limb(msh, hc - up*0.05, 0.045, 0.045)); add('head', 'head', sphere(hc, 0.105, 1.15, 9, 14))
    for sh, el, wr, nm in ((5, 7, 9, 'L'), (6, 8, 10, 'R')):
        if not ok(el): continue
        w = X[wr] if ok(wr) else X[el] + unit(X[el] - X[sh])*0.27
        js = (sh, el) + ((wr,) if ok(wr) else ())
        add('upper_arm_' + nm, 'shirt', limb(X[sh], X[el], 0.05, 0.042), (sh, el)); add('forearm_' + nm, 'skin', limb(X[el], w, 0.040, 0.032), (el, wr)); add('glove_' + nm, 'gloves', sphere(w, 0.055), (el, wr))
    for hp, kn, an, nm in ((11, 13, 15, 'L'), (12, 14, 16, 'R')):
        if not ok(kn): continue
        mid = X[hp] + 0.55*(X[kn] - X[hp])
        add('shorts_' + nm, 'shorts', limb(X[hp], mid, 0.095, 0.082), (hp, kn)); add('thigh_' + nm, 'skin', limb(mid, X[kn], 0.078, 0.060), (hp, kn))
        if ok(an):
            add('shin_' + nm, 'socks', limb(X[kn], X[an], 0.058, 0.040), (kn, an))
            fd = foot_forward(ctx, X[hp], X[kn], X[an], fh)                            # v3: boot follows the knee
            heel = X[an] - fd*0.05; heel[2] = max(0.05, X[an][2] - 0.04); toe = X[an] + fd*0.20; toe[2] = max(0.04, X[an][2] - 0.06); add('boot_' + nm, 'boots', limb(heel, toe, 0.05, 0.045), (an,))
    if note: print('  mannequin:', note)
    return parts


def mesh_to_obj(path, parts):
    lines, off = ['# goalkeeper mannequin (metres, Z up); one group per body part'], 0
    for name, col, V, F in parts:
        lines.append(f'g {name}'); lines += [f'v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}' for v in V]; lines += [f'f {a+off+1} {b+off+1} {c+off+1}' for a, b, c in F]; off += len(V)
    Path(path).write_text('\n'.join(lines) + '\n')


def render_mesh_on_image(ctx, img, cal, parts, box, scale=8, half=(45, 65), draw_lines=True, lw=1):
    cx, cy = (box[0] + box[2])/2, (box[1] + box[3])/2; x0, y0, x1, y1 = int(max(cx - half[0], 0)), int(max(cy - half[1], 0)), int(min(cx + half[0], ctx.W)), int(min(cy + half[1], ctx.H))
    crop = cv2.resize(img[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC); over = crop.copy(); tris = []
    if draw_lines:                                   # whole projected pitch model (all lines visible in this crop)
        for k, p in ctx.PITCH.items():
            uvl, zl = cal.project(p); q = (uvl - [x0, y0])*scale; okl = (zl > 0.5) & np.all(np.abs(q) < 1e5, 1)
            for a_ in range(len(q) - 1):
                if okl[a_] and okl[a_ + 1]: cv2.line(over, (int(round(q[a_, 0]*16)), int(round(q[a_, 1]*16))), (int(round(q[a_ + 1, 0]*16)), int(round(q[a_ + 1, 1]*16))), ctx.COL[k], lw, cv2.LINE_AA, 4)
    for name, col, V, F in parts:
        uv, z = cal.project(V)
        for f in F:
            if np.any(z[f] <= 0): continue
            n = unit(np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])); cen = V[f].mean(0); shade = 0.35 + 0.65*abs(float(np.dot(n, unit(cal.C - cen))))
            tris.append((z[f].mean(), (uv[f] - [x0, y0])*scale, col, shade))
    tris.sort(key=lambda t: -t[0])
    for _, pts, col, shade in tris:
        cv2.fillConvexPoly(over, np.round(pts).astype(np.int32), tuple(int(c*shade) for c in col[::-1]), cv2.LINE_AA)
    return cv2.addWeighted(over, 0.92, crop, 0.08, 0), (x0, y0, x1, y1)


def mannequin_plotly(ctx, parts):
    fig = go.Figure(); groups = {}
    for name, col, V, F in parts: groups.setdefault(col, []).append((V, F))
    for col, items in groups.items():
        Vs, Fs, off = [], [], 0
        for V, F in items: Vs.append(V); Fs.append(F + off); off += len(V)
        V, F = np.vstack(Vs), np.vstack(Fs)
        fig.add_trace(go.Mesh3d(x=V[:, 0], y=V[:, 1], z=V[:, 2], i=F[:, 0], j=F[:, 1], k=F[:, 2], color='rgb(%d,%d,%d)' % col, flatshading=True,
                                lighting=dict(ambient=0.55, diffuse=0.85, specular=0.1), showlegend=False))
    for k, p in ctx.PITCH.items(): fig.add_trace(go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode='lines', line=dict(color='white', width=4), showlegend=False))
    ax_ = dict(showbackground=False, showgrid=False, zeroline=False, showticklabels=False, title='')
    fig.update_layout(scene=dict(xaxis=dict(range=[ctr[0]-2, ctr[0]+2], **ax_), yaxis=dict(range=([ctr[1]+2, ctr[1]-2] if ctx.cfg.MIRROR_Y_DISPLAY else [ctr[1]-2, ctr[1]+2]), **ax_), zaxis=dict(range=[0, 2.2], **ax_),
                      aspectmode='manual', aspectratio=dict(x=1, y=1, z=0.55), bgcolor='rgb(25,90,170)', camera=dict(eye=dict(x=1.5, y=1.5, z=0.5))),
                      title='Goalkeeper mannequin (true scale; use the buttons to switch between close-up and the whole penalty area)', height=700, margin=dict(l=0, r=0, t=40, b=0),
                      updatemenus=[dict(type='buttons', direction='right', x=0.02, y=1.0, buttons=[
                          dict(label='close-up', method='relayout', args=[{'scene.xaxis.range': [ctr[0]-2, ctr[0]+2], 'scene.yaxis.range': ([ctr[1]+2, ctr[1]-2] if ctx.cfg.MIRROR_Y_DISPLAY else [ctr[1]-2, ctr[1]+2]), 'scene.zaxis.range': [0, 2.2], 'scene.aspectratio': dict(x=1, y=1, z=0.55)}]),
                          dict(label='whole penalty area', method='relayout', args=[{'scene.xaxis.range': xr(ctx, -1, 34), 'scene.yaxis.range': ([58, 10] if ctx.cfg.MIRROR_Y_DISPLAY else [10, 58]), 'scene.zaxis.range': [0, 3], 'scene.aspectratio': dict(x=35/48, y=1, z=0.08)}])])])
    return fig


def init_mesh_constants(ctx):
    """Notebook cell 24."""

    ctx.MCOL = dict(head=(165, 168, 178), shirt=(245, 200, 30), shorts=(25, 30, 90), skin=(190, 150, 125), socks=(25, 30, 90), boots=(240, 240, 240), gloves=(235, 235, 235))

    ctx.CHAINS = [(5, 7, 'upper_arm', 'L'), (7, 9, 'forearm', 'L'), (6, 8, 'upper_arm', 'R'), (8, 10, 'forearm', 'R'),
              (11, 13, 'thigh', 'L'), (13, 15, 'shin', 'L'), (12, 14, 'thigh', 'R'), (14, 16, 'shin', 'R')]


def nn(x):  # NaN -> None for JSON
    return None if (x is None or (isinstance(x, float) and not np.isfinite(x))) else (round(float(x), 5) if isinstance(x, (float, np.floating)) else x)


def write_obj(ctx, path, X):
    ids = {}; lines = ['# goalkeeper stick figure (metres, Z up)']
    for j in range(17):
        if np.all(np.isfinite(X[j])): ids[j] = len(ids) + 1; lines.append(f'v {X[j,0]:.4f} {X[j,1]:.4f} {X[j,2]:.4f}')
    lines += [f'l {ids[i]} {ids[j]}' for i, j in ctx.EDGES if i in ids and j in ids]; Path(path).write_text('\n'.join(lines) + '\n')
