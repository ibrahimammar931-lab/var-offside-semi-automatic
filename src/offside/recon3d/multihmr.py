"""3D stage, section 14: Multi-HMR 2 body meshes (appearance only), placed on the measured skeleton.
Source: 3d-reconstruction.ipynb cell(s) 39.
"""
from pathlib import Path
import cv2
import glob
import numpy as np
from .mesh import unit
from .natural import player_heading


def mhmr_setup(ctx):
    if ctx.MHMR['session'] is not None: return True
    import subprocess, sys
    repo = Path(ctx.cfg.MHMR_REPO)
    try:
        if not repo.exists(): raise FileNotFoundError(f'Multi-HMR 2 not found at {repo}: run scripts/setup_multihmr2.sh {repo} (the notebook cloned https://github.com/naver/multi-hmr2.git here)')
        try: import multihmr2  # noqa
        except ImportError: raise ImportError(f'multihmr2 is not installed: run scripts/setup_multihmr2.sh {repo} (the notebook ran pip install -e on it here)')
        if str(repo / 'src') not in sys.path: sys.path.insert(0, str(repo / 'src'))
        from multihmr2.api import init_hmr_session
        ck = ctx.cfg.MHMR_CHECKPOINT
        if ck is None:
            h = sorted(glob.glob(f'{ctx.cfg.KAGGLE_INPUT}/**/multihmr2.pt', recursive=True)); ck = h[0] if h else str(Path(ctx.cfg.OUT_DIR) / 'checkpoints' / 'multihmr2.pt')
        if not Path(ck).exists():            # the CLI downloads the checkpoint when the path does not exist
            Path(ck).parent.mkdir(parents=True, exist_ok=True); dummy = Path(ctx.cfg.OUT_DIR) / 'mhmr_dummy.jpg'; cv2.imwrite(str(dummy), np.full((64, 64, 3), 128, np.uint8))
            subprocess.call(['multihmr2', '--checkpoint', ck, '--image', str(dummy), '--out', str(Path(ctx.cfg.OUT_DIR) / 'mhmr_dummy')])
        ctx.MHMR['session'] = init_hmr_session(ck)
        bm = ctx.MHMR['session'].model.full_body_decoder.body_model
        f = bm.faces; f = (f.detach().cpu().numpy() if hasattr(f, 'detach') else np.asarray(f)).astype(np.int64)
        if f.shape[1] == 4: f = np.r_[f[:, [0, 1, 2]], f[:, [0, 2, 3]]]      # the Anny body is made of quads: 2 triangles each (v18 drew only half -> holes)
        ctx.MHMR['faces'] = f; ctx.MHMR['used'] = np.unique(f)      # v28: vertices that are drawn (the model also carries ~5,400 hidden helper vertices, up to 0.35 m outside the body)
        print(f'Multi-HMR 2 ready ({ck}), mesh faces {ctx.MHMR["faces"].shape}'); return True
    except Exception as e:
        print(f'Multi-HMR 2 not available ({type(e).__name__}: {e}) -> the 16d / measured mannequins are kept'); return False


def _U(ctx, V):
    """only the drawn vertices of a body mesh (hidden helper vertices left out)"""
    u = ctx.MHMR.get('used')
    if u is None and ctx.MHMR.get('faces') is not None: u = ctx.MHMR['used'] = np.unique(ctx.MHMR['faces'])
    V = np.asarray(V)
    return V[u] if u is not None and len(V) > int(u.max()) else V


def _np_(x):
    if x is None: return None
    return x.detach().float().cpu().numpy() if hasattr(x, 'detach') else np.asarray(x)


def mhmr_crop(ctx, im, box):
    """square crop around the box, upscaled -> (crop, (X0, Y0, scale))"""
    x0, y0, x1, y1 = box; cx, cy = (x0 + x1)/2, (y0 + y1)/2; side = int(round(max(y1 - y0, x1 - x0)*ctx.cfg.MHMR_CROP_SCALE))
    X0, Y0 = int(round(cx - side/2)), int(round(cy - side/2)); pad = max(0, -X0, -Y0, X0 + side - im.shape[1], Y0 + side - im.shape[0])
    imp = cv2.copyMakeBorder(im, pad, pad, pad, pad, cv2.BORDER_REPLICATE) if pad else im
    crop = imp[Y0 + pad:Y0 + pad + side, X0 + pad:X0 + pad + side]; s = ctx.cfg.MHMR_CROP_SIZE/side
    return cv2.resize(crop, (ctx.cfg.MHMR_CROP_SIZE, ctx.cfg.MHMR_CROP_SIZE), interpolation=cv2.INTER_CUBIC), (X0, Y0, s)


def mhmr_body(ctx, im, box, tag):
    """the body at the crop centre: dict(v3d (V,3) model camera frame (x right, y down, z forward), pelvis (3,)) or None"""
    from multihmr2.api import infer_image
    crop, _ = mhmr_crop(ctx, im, box); p = Path(ctx.cfg.OUT_DIR) / 'mhmr_crops' / f'{tag}.jpg'; p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), crop, [cv2.IMWRITE_JPEG_QUALITY, 97])
    out = infer_image(ctx.MHMR['session'], str(p), conf_thresh=ctx.cfg.MHMR_CONF, dist_thresh_nms=0.25, lowres=False)
    P = getattr(out, 'persons', out); v3d = _np_(getattr(P, 'v3d', None))
    if v3d is None or v3d.size == 0 or v3d.ndim < 2: return None
    v3d = v3d.reshape(-1, *v3d.shape[-2:]); n = getattr(P, 'num_person', None); n = len(v3d) if n is None else min(int(np.asarray(_np_(n)).sum()), len(v3d))
    if n == 0: return None
    tp = _np_(getattr(P, 'transl_pelvis', None)); tp = None if tp is None or tp.size == 0 else tp.reshape(-1, 3)
    # the body nearest the crop centre = smallest angle between its centroid and the optical axis (crop centre)
    ang = [np.arccos(np.clip(unit(v3d[i].mean(0))[2], -1, 1)) for i in range(n)]; i = int(np.argmin(ang))
    return dict(v3d=v3d[i], pelvis=tp[i] if tp is not None and i < len(tp) else v3d[i].mean(0), n_found=n)


def _rot_a_b(a, b):
    a, b = unit(a), unit(b); v = np.cross(a, b); c = float(a @ b)
    if np.linalg.norm(v) < 1e-9: return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + vx + vx @ vx/(1 + c)


def mhmr_to_world(ctx, body, cal, box):
    """model camera -> real camera (optical axis of the crop = viewing ray through the box centre) -> pitch frame; pelvis at the origin"""
    ctr = np.array([[(box[0] + box[2])/2, (box[1] + box[3])/2]])
    o, d = cal.pixel_rays(ctr); d_cam = cal.R @ unit(d[0])                     # real camera frame
    Rm = _rot_a_b(np.array([0, 0, 1.0]), d_cam)
    Vw = ((body['v3d'] - body['pelvis']) @ Rm.T) @ cal.R                       # X = R^T Xc  (row vectors: Xc @ R)
    if ctx.cfg.MHMR_UPRIGHT_MAX_DEG:
        Vu_ = _U(ctx, Vw); ax_ = np.linalg.svd(Vu_ - Vu_.mean(0), full_matrices=False)[2][0]; ax_ = ax_ if ax_[2] > 0 else -ax_
        if np.degrees(np.arccos(np.clip(ax_[2], -1, 1))) < ctx.cfg.MHMR_UPRIGHT_MAX_DEG: Vw = Vw @ _rot_a_b(ax_, np.array([0, 0, 1.0])).T
    return Vw


def mhmr_facing(ctx, Vw):
    """horizontal facing of the mesh from its feet (toe tip -> heel of each foot, planted foot weighted more); None if unknown"""
    if len(Vw) <= max(ctx.MHMR_TOES): return None
    out = []
    for t in ctx.MHMR_TOES:
        T = Vw[t]; Vd_ = _U(ctx, Vw); m = (np.linalg.norm(Vd_ - T, axis=1) < 0.30) & (Vd_[:, 2] < T[2] + 0.10); H_ = Vd_[m]
        if len(H_) < 20: continue
        heel = H_[np.argmax(np.linalg.norm(H_[:, :2] - T[:2], axis=1))]; v = T[:2] - heel[:2]
        if np.linalg.norm(v) < 0.12: continue
        out.append(unit(v)/(1 + 10*max(0.0, T[2] - Vw[:, 2].min())))
    if not out: return None
    f = np.sum(out, 0); return unit(np.r_[f, 0.0]) if np.linalg.norm(f) > 1e-6 else None


def _rotz(V, ang, c):
    ca, sa = np.cos(ang), np.sin(ang); R_ = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1.0]]); return (V - c) @ R_.T + c


def _silhouette_iou(Vw, F, cal, im, box):
    """IoU of the mesh projected into a camera with the player's pixels there (not grass), after aligning the centroids (calibration offset)"""
    x0, y0, x1, y1 = box; w, h = x1 - x0, y1 - y0; X0, Y0 = int(max(0, x0 - 0.4*w)), int(max(0, y0 - 0.25*h)); X1, Y1 = int(min(im.shape[1], x1 + 0.4*w)), int(min(im.shape[0], y1 + 0.2*h))
    roi = im[Y0:Y1, X0:X1]
    if roi.size == 0: return 0.0
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32); ring = np.r_[lab[:3].reshape(-1, 3), lab[-3:].reshape(-1, 3), lab[:, :3].reshape(-1, 3), lab[:, -3:].reshape(-1, 3)]
    g = np.median(ring, 0); fg = (np.linalg.norm(lab - g, axis=2) > 25).astype(np.uint8)
    bm = np.zeros_like(fg); bm[int(y0 - Y0):int(y1 - Y0), int(x0 - X0):int(x1 - X0)] = 1; fg &= bm
    uv, z = cal.project(Vw)
    if not (z > 0).all(): return 0.0
    m = np.zeros_like(fg); T = np.round(uv[F] - [X0, Y0]).astype(np.int32)
    for tri in T: cv2.fillConvexPoly(m, tri, 1)
    if m.sum() < 10 or fg.sum() < 10: return 0.0
    ym, xm = np.nonzero(m); yf, xf = np.nonzero(fg); sh = (np.mean(xf) - np.mean(xm), np.mean(yf) - np.mean(ym))
    m2 = cv2.warpAffine(m, np.float32([[1, 0, sh[0]], [0, 1, sh[1]]]), (m.shape[1], m.shape[0]), flags=cv2.INTER_NEAREST)
    return float((m2 & fg).sum())/float((m2 | fg).sum())


def mhmr_parts(ctx, Vw, F, pal, flip):
    """faces coloured by body region (height bands + arms away from the body axis) -> [(name, colour, V, F)]"""
    F = F[:, [0, 2, 1]] if flip else F
    Vu_ = _U(ctx, Vw); Hh = max(Vu_[:, 2].max(), 1.0); C = Vw[F].mean(1); z = C[:, 2]/Hh; r_ax = np.linalg.norm(C[:, :2] - Vu_[:, :2].mean(0), axis=1)
    arm = (r_ax > 0.23) & (z > 0.58) & (z < 0.84)      # v23: only above the hips (v17-v22 also caught wide thighs / hips -> painted as skin)
    lab = np.select([z < 0.06, z < 0.28, z < 0.35, z < 0.56, arm & (z < 0.66), z < 0.84], ['boots', 'socks', 'skin', 'shorts', 'skin', 'shirt'], 'head')
    lab[(z >= 0.84)] = 'skin'; lab[z >= 0.935] = 'hair'
    out = []
    for name in ('boots', 'socks', 'skin', 'shorts', 'shirt', 'hair'):
        sel = F[lab == name]
        if len(sel): out.append((('mhmr_arm_' if name == 'skin' else 'mhmr_') + name, pal.get(name, ctx.MCOL.get(name, (45, 35, 30) if name == 'hair' else (200, 200, 200))), Vw, sel))
    return out


def _player_fg(im, box):
    """player pixels in his box (not grass): mask of the box region (X0, Y0 offset), grass colour (Lab)"""
    x0, y0, x1, y1 = box; w, h = x1 - x0, y1 - y0; X0, Y0 = int(max(0, x0 - 0.3*w)), int(max(0, y0 - 0.15*h)); X1, Y1 = int(min(im.shape[1], x1 + 0.3*w)), int(min(im.shape[0], y1 + 0.15*h))
    roi = im[Y0:Y1, X0:X1]
    if roi.size == 0: return None, (X0, Y0), None
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32); ring = np.r_[lab[:2].reshape(-1, 3), lab[-2:].reshape(-1, 3), lab[:, :2].reshape(-1, 3), lab[:, -2:].reshape(-1, 3)]
    g = np.median(ring, 0); fg = (np.linalg.norm(lab - g, axis=2) > 22).astype(np.uint8)
    bm = np.zeros_like(fg); bm[max(0, int(y0 - Y0)):int(y1 - Y0), max(0, int(x0 - X0)):int(x1 - X0)] = 1; fg &= bm
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)); return fg, (X0, Y0), g


def _vertex_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.zeros_like(V)
    for k in range(3): np.add.at(N, F[:, k], n)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    c = V.mean(0); out = V - c; out[:, 2] *= 0.2                                    # outward = away from the body's vertical axis
    return N if np.mean(np.sum(N*out, 1)) >= 0 else -N


def mesh_colors(Vw, F, views):
    """per-vertex RGB (0-255) from the camera images. views: [(cal, image, box)]. Each camera: the mesh is projected, then moved / scaled so its
    silhouette matches the player's pixels in the box (absorbs calibration and placement offsets); each vertex takes the colour of its pixel,
    weighted by how much it faces that camera; grass-coloured samples are dropped and filled from the neighbouring vertices."""
    N = _vertex_normals(Vw, F); acc = np.zeros((len(Vw), 3)); wsum = np.zeros(len(Vw))
    for cal, im, box in views:
        if box is None: continue
        fg, (X0, Y0), g = _player_fg(im, box)
        if fg is None or fg.sum() < 20: continue
        uv, z = cal.project(Vw)
        if not (z > 0).all(): continue
        yf, xf = np.nonzero(fg); fy0, fy1 = np.percentile(yf, [2, 98]) + Y0; fc = np.array([np.mean(xf) + X0, np.mean(yf) + Y0])
        my0, my1 = np.percentile(uv[:, 1], [2, 98]); mc = uv.mean(0); sc = (fy1 - fy0)/max(my1 - my0, 1.0)
        q = (uv - mc)*sc + fc                                                          # aligned pixel of every vertex
        xi, yi = np.clip(np.round(q[:, 0]).astype(int), 0, im.shape[1] - 1), np.clip(np.round(q[:, 1]).astype(int), 0, im.shape[0] - 1)
        col = im[yi, xi][:, ::-1].astype(float)                                       # RGB
        lab = cv2.cvtColor(im[yi, xi][None].astype(np.uint8), cv2.COLOR_BGR2LAB)[0].astype(np.float32)
        grass = np.linalg.norm(lab - g, axis=1) < 22
        view = cal.C - Vw; view /= np.linalg.norm(view, axis=1, keepdims=True); w = np.clip(np.sum(N*view, 1), 0, 1)**1.5
        inner = cv2.distanceTransform(fg, cv2.DIST_L2, 3)                              # pixels near the player's outline carry the lens colour fringes
        fx, fy = np.clip(xi - X0, 0, fg.shape[1] - 1), np.clip(yi - Y0, 0, fg.shape[0] - 1); w *= np.clip(inner[fy, fx]/3.0, 0.05, 1.0)
        w[grass] = 0; acc += w[:, None]*col; wsum += w
    ok = wsum > 1e-3
    if ok.sum() < 0.2*len(Vw): return None
    C_ = np.zeros((len(Vw), 3)); C_[ok] = acc[ok]/wsum[ok, None]
    # fill the vertices no camera coloured (back of the body seen by nobody, grass samples) from their neighbours
    import scipy.sparse as sp
    e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; A = sp.coo_matrix((np.ones(len(e)*2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(Vw),)*2).tocsr()
    known = ok.astype(float)
    for _ in range(60):
        if known.min() > 0: break
        s_ = A @ (C_*known[:, None]); n_ = A @ known; new = (known == 0) & (n_ > 0)
        C_[new] = s_[new]/n_[new, None]; known[new] = 1.0
    if (known == 0).any(): C_[known == 0] = C_[known > 0].mean(0)
    for _ in range(5): C_ = 0.5*C_ + 0.5*(A @ C_)/np.maximum(A.sum(1).A1, 1)[:, None]     # smoothing (pixel noise, colour fringes)
    m = C_.mean(0); C_ = np.clip(m + 1.15*(C_ - m), 0, 255)                         # a little contrast (the frames are dull)
    return C_


def _skin_weights(bm, nb_):
    """(V, bones) dense skinning weights found among the body model's tensors, or None"""
    import torch
    T = {}
    for src in (lambda: bm.named_buffers(), lambda: bm.named_parameters()):
        try: T.update({k: v for k, v in src()})
        except Exception: pass
    for obj in (bm, getattr(bm, 'skinning', None), getattr(bm, 'lbs', None)):
        if obj is None: continue
        for k, v in vars(obj).items():
            if torch.is_tensor(v): T.setdefault(k, v)
    dense = [(k, v) for k, v in T.items() if v.ndim == 2 and nb_ in v.shape and min(v.shape) == nb_ and v.dtype.is_floating_point]
    for k, v in sorted(dense, key=lambda kv: ('weight' not in kv[0].lower(), kv[0])):
        W = v.detach().float().cpu().numpy(); W = W if W.shape[1] == nb_ else W.T
        if W.shape[0] > nb_ and np.allclose(W.sum(1)[:50], 1, atol=0.05): return W, k
    idx = [(k, v) for k, v in T.items() if v.ndim == 2 and not v.dtype.is_floating_point and v.max() < nb_ and v.shape[1] <= 16]
    for ki, vi in idx:
        for kw, vw in T.items():
            if vw.ndim == 2 and vw.shape == vi.shape and vw.dtype.is_floating_point:
                I, Wk = vi.detach().cpu().numpy(), vw.detach().float().cpu().numpy(); W = np.zeros((len(I), nb_)); np.add.at(W, (np.arange(len(I))[:, None].repeat(I.shape[1], 1), I), Wk)
                return W, f'{ki}+{kw}'
    return None, None


def anny_vertex_parts(ctx):
    """per-vertex part name ('shirt', 'shorts', 'socks', 'boots', 'skin') from the dominant bone; None if the weights are not found"""
    if 'vpart' in ctx.MHMR: return ctx.MHMR['vpart']
    ctx.MHMR['vpart'] = None
    try:
        bm = ctx.MHMR['session'].model.full_body_decoder.body_model; names = [str(b).lower() for b in getattr(bm, 'bone_labels', [])]
        if not names: print('  body part labels: the body model has no bone_labels -> geometric colouring'); return None
        W, src = _skin_weights(bm, len(names))
        if W is None: print('  body part labels: skinning weights not found -> geometric colouring'); return None
        part_of_bone = []
        for n in names:
            part_of_bone.append(next((p for key, p in ctx.BONE_TO_PART if key in n), None))
        dom = np.argmax(W, 1); vp = np.array([part_of_bone[b] or '' for b in dom], dtype=object)
        cnt = {p: int((vp == p).sum()) for p in ('shirt', 'shorts', 'socks', 'boots', 'skin', '')}
        print(f"  body part labels from the skeleton ({src}, {W.shape[0]} vertices, {len(names)} bones): " + ', '.join(f"{k or 'unknown'} {v}" for k, v in cnt.items())
              + f" | bones without a part: {sorted({names[b] for b in np.unique(dom) if part_of_bone[b] is None})[:12]}")
        ctx.MHMR['vpart'] = vp
    except Exception as e: print(f'  body part labels failed ({type(e).__name__}: {e}) -> geometric colouring')
    return ctx.MHMR['vpart']


def kit_vertex_colors(ctx, Vw, pal):
    """per-vertex RGB of the kit: skeleton parts when available (hair = top of the head, shorts / skin split on the thigh), else height bands"""
    Hh = max(_U(ctx, Vw)[:, 2].max(), 1.0); z = Vw[:, 2]/Hh; vp = anny_vertex_parts(ctx)
    if vp is None or len(vp) != len(Vw):
        r_ax = np.linalg.norm(Vw[:, :2] - Vw[z < 0.6, :2].mean(0), axis=1); arm = (r_ax > 0.23) & (z > 0.58) & (z < 0.84)
        vp = np.select([z < 0.06, z < 0.28, z < 0.35, z < 0.56, arm & (z < 0.66), z < 0.84], ['boots', 'socks', 'skin', 'shorts', 'skin', 'shirt'], 'skin').astype(object)
    else:
        vp = vp.copy(); unk = vp == ''
        vp[unk] = np.select([z[unk] < 0.06, z[unk] < 0.28, z[unk] < 0.56, z[unk] < 0.84], ['boots', 'socks', 'shorts', 'shirt'], 'skin')
        thigh_low = (vp == 'shorts') & (z < 0.36); vp[thigh_low] = 'skin'                 # shorts stop above the knee
        sock_top = (vp == 'socks') & (z > 0.30); vp[sock_top] = 'skin'                    # knee
    vp[(vp == 'skin') & (z > 0.935)] = 'hair'
    col = {k: np.array(pal.get(k, ctx.MCOL.get(k, (200, 200, 200))), float) for k in ('shirt', 'shorts', 'socks', 'boots', 'skin', 'hair')}
    return np.stack([col.get(p, col['skin']) for p in vp])


def _legal_ext(ctx, Vw, sd_):
    """forward-most legal point of a mesh along the attack direction: legs / feet / torso / head, not the arms (far from the body axis)"""
    Vw = _U(ctx, Vw); Hh = Vw[:, 2].max(); r_ax = np.linalg.norm(Vw[:, :2] - Vw[Vw[:, 2] < 0.6*Hh, :2].mean(0), axis=1)
    keep = (Vw[:, 2] < 0.5*Hh) | (r_ax < 0.20); return float(np.max(sd_*Vw[keep, 0]))


def body_meshes(ctx):
    """Notebook cell 39."""
    # =============== 16e. Multi-HMR 2 body meshes (v17): appearance only, the measured skeleton is not touched ===============
    # MANNEQUIN_MODEL='multihmr2': each player's body is a mesh predicted by Multi-HMR 2 (NAVER, github.com/naver/multi-hmr2, Anny body model)
    # from an upscaled square crop of his box, in BOTH cameras. Each mesh is turned from the model's camera to the real camera and to the pitch.
    # The kept mesh is the one whose silhouette, projected into the OTHER camera, best covers the player there (+ agreement with his running
    # direction). If it still faces > MHMR_TURN_MAX_DEG away from the toes / running direction, it is turned to face it. It is placed with the
    # pelvis over the measured pelvis, soles on the grass and (event mode) its forward-most legal part at the measured X, like 16d.
    # Players with boxes < MHMR_MIN_BOX_H px, or no body found, keep the 16d / measured mannequin. Decision, wall and JSON use X_ref, unchanged.
    ctx.MHMR_TOES = (14107, 13667)        # toe-tip vertices of the Anny mesh (anny 0.6.0, 19158 vertices; found on ISSIA cam1/cam2 meshes)
    ctx.MHMR = dict(session=None, faces=None)


    # ---- v23: body part of every vertex from the body model's skeleton (skinning weights + bone names), for painting the kit
    ctx.BONE_TO_PART = (('toe', 'boots'), ('foot', 'boots'), ('ankle', 'boots'), ('lowerleg', 'socks'), ('calf', 'socks'), ('shin', 'socks'), ('knee', 'skin'),
                    ('upperleg', 'shorts'), ('thigh', 'shorts'), ('pelvis', 'shorts'), ('hip', 'shorts'), ('root', 'shorts'),
                    ('finger', 'skin'), ('thumb', 'skin'), ('metacarpal', 'skin'), ('hand', 'skin'), ('wrist', 'skin'), ('lowerarm', 'skin'), ('forearm', 'skin'),
                    ('upperarm', 'shirt'), ('shoulder', 'shirt'), ('clavicle', 'shirt'), ('spine', 'shirt'), ('chest', 'shirt'), ('breast', 'shirt'), ('abdomen', 'shirt'),
                    ('neck', 'skin'), ('head', 'skin'), ('jaw', 'skin'), ('eye', 'skin'), ('ear', 'skin'), ('nose', 'skin'), ('tongue', 'skin'), ('teeth', 'skin'), ('lip', 'skin'), ('cheek', 'skin'), ('brow', 'skin'))

    if ctx.RUN_GK and ctx.cfg.RECONSTRUCT_ALL and ctx.cfg.MANNEQUIN_MODEL == 'multihmr2' and mhmr_setup(ctx):
        F_ = ctx.MHMR['faces']; cams_ = ((ctx.NA, ctx.img5, ctx.cal5, 'box5'), (ctx.NB, ctx.img6, ctx.cal6, 'box6'))
        for r in [r for r in ctx.PLAYERS if r['ok']]:
            try:
                Xmeas = np.asarray(r.get('X_draw_measured', r['X_draw']), float); mp = np.nanmean(Xmeas[[11, 12]], 0)
                if not np.all(np.isfinite(mp)): print(f"{r['id']}: Multi-HMR 2 skipped (no measured pelvis)"); continue
                heading, hsrc = player_heading(ctx, r); cand = []
                for k, (cn, im, cal, bk) in enumerate(cams_):
                    b = r.get(bk)
                    if b is None or b[3] - b[1] < ctx.cfg.MHMR_MIN_BOX_H: continue
                    body = mhmr_body(ctx, im, b, f"{r['id']}_{cn}")
                    if body is None: continue
                    Vw = mhmr_to_world(ctx, body, cal, b); pz_ = float(-_U(ctx, Vw)[:, 2].min()); Vw = Vw + np.r_[mp[:2], pz_]
                    cand.append(dict(cam=cn, V=Vw, k=k, pz=pz_))
                if not cand: print(f"{r['id']}: Multi-HMR 2 found no body (boxes < {ctx.cfg.MHMR_MIN_BOX_H} px or not detected), mannequin kept"); continue
                for c in cand:      # fit in the other camera (silhouette) + agreement with the heading
                    o = cams_[1 - c['k']]; ob = r.get(o[3])
                    c['iou'] = _silhouette_iou(c['V'], F_, o[2], o[1], ob) if ob is not None else np.nan
                    c['face'] = mhmr_facing(ctx, c['V']); c['cos'] = float(np.dot(c['face'], heading)) if (heading is not None and c['face'] is not None) else np.nan
                    c['score'] = np.nan_to_num(c['iou'], nan=0.3) + 0.5*np.nan_to_num(c['cos'], nan=0.0)
                best = max(cand, key=lambda c: c['score']); Vw = best['V']; turn = 0.0
                if heading is not None and best['face'] is not None:
                    a_ = np.degrees(np.arccos(np.clip(np.dot(best['face'], heading), -1, 1)))
                    if a_ > ctx.cfg.MHMR_TURN_MAX_DEG:
                        turn = np.arctan2(heading[1], heading[0]) - np.arctan2(best['face'][1], best['face'][0]); Vw = _rotz(Vw, turn, np.r_[mp[:2], 0.0])
                # v32: body matched to the measured skeleton: pelvis height (size), then pelvis -> head direction (lean)
                if ctx.cfg.MHMR_MATCH_MEASURED:
                    hd_m = np.nanmean(Xmeas[[3, 4]], 0) if np.all(np.isfinite(Xmeas[[3, 4]])) else Xmeas[0]      # measured head: ears, else nose
                    s_, ang_, pz_b = 1.0, 0.0, best['pz']
                    if np.isfinite(mp[2]) and pz_b > 0.3:
                        s_ = float(np.clip(mp[2]/pz_b, *ctx.cfg.MHMR_SCALE_CLIP)); g_ = np.r_[mp[:2], 0.0]; Vw = (Vw - g_)*s_ + g_
                    pb_ = np.r_[mp[:2], pz_b*s_]                                   # body pelvis after scaling
                    if np.all(np.isfinite(hd_m)):
                        Vu_ = _U(ctx, Vw); top_ = Vu_[Vu_[:, 2] > Vu_[:, 2].max() - 0.12].mean(0)      # body head (top 12 cm)
                        a_, b_ = unit(top_ - pb_), unit(hd_m - mp)
                        ang_ = float(np.degrees(np.arccos(np.clip(a_ @ b_, -1, 1))))
                        if ang_ <= ctx.cfg.MHMR_LEAN_MAX_DEG: Vw = (Vw - pb_) @ _rot_a_b(a_, b_).T + pb_
                        else: ang_ = 0.0
                    Vw = Vw - np.r_[0.0, 0.0, _U(ctx, Vw)[:, 2].min()]                  # soles back on the grass
                    r['mhmr_match'] = dict(scale=round(s_, 3), tilt_deg=round(ang_, 1))
                    print(f"  {r['id']}: body scaled x{s_:.2f}, tilted {ang_:.0f} deg to the measured lean")
                # v30: pelvis over the measured pelvis only (bodies sit on the real players); step 16 lines up the two deciding players' fronts exactly
                r['parts_16d'] = r['parts']; r['parts'] = mhmr_parts(ctx, Vw, F_, r['palette'], np.linalg.det(ctx.cal5.R) < 0); r['mesh_mhmr'] = Vw
                r['mesh_vcol'] = None
                if ctx.cfg.MESH_COLORS == 'image':
                    try: r['mesh_vcol'] = mesh_colors(Vw, F_, [(ctx.cal5, ctx.img5, r.get('box5')), (ctx.cal6, ctx.img6, r.get('box6'))])
                    except Exception as e: print(f"  {r['id']}: colours from the image failed ({type(e).__name__}: {e}) -> kit colours")
                r['mesh_faces'] = F_[:, [0, 2, 1]] if np.linalg.det(ctx.cal5.R) < 0 else F_
                info = ', '.join(f"{c['cam']} fit {c['iou']:.2f}" + ('' if np.isnan(c['cos']) else f" facing {np.degrees(np.arccos(np.clip(c['cos'], -1, 1))):.0f} deg off") for c in cand)
                print(f"{r['id']}: Multi-HMR 2 body from {best['cam']} ({info}; heading from {hsrc})" + (f", turned {np.degrees(turn):+.0f} deg" if turn else '')
                      + f", height {Vw[:, 2].max():.2f} m")
            except Exception as e: print(f"{r['id']}: Multi-HMR 2 failed ({type(e).__name__}: {e}), mannequin kept")
        ctx.OK = [r for r in ctx.PLAYERS if r['ok']]
