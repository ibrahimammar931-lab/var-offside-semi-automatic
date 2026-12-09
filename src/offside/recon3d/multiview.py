"""3D stage, section 12: RTMW whole-body pose, N-view triangulation, per-player bone models, multi-frame fit, v9 decision.
Source: 3d-reconstruction.ipynb cell(s) 34.
"""
from pathlib import Path
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.special import logsumexp
import cv2
import functools
import json
import numpy as np
import pandas as pd
import subprocess
import sys
import torch
from .kick_helpers import _search, boot_dirs, camera_pair, decide_event, event_image, fit_calib_to_image, load_cam, person_at_kick
from .mesh import nn
from .pose2d import estimate_pose
from .skeleton import _hdir, body_height, body_stature, leg_facing
from .triangulate import midpoint_batch


def gid23(ctx, key, side): return key if (ctx.cfg.USE_SYMMETRY or side == 'C') else f'{key}_{side}'


def _acc_sigma(ctx, j):
    a, b, c = ctx.cfg.SIGMA_ACC_18
    return a if j in (0, 1, 2, 3, 4, 5, 6, 11, 12) else b if j in (7, 8, 13, 14) else c


def get_rtmw(ctx):
    pass  # notebook: global RTMW, _RTMW_TRIED
    if ctx.RTMW is not None or ctx._RTMW_TRIED or ctx.cfg.POSE_18 != 'rtmw': return ctx.RTMW
    ctx._RTMW_TRIED = True
    try:
        gpu = bool(torch.cuda.is_available())
        try: import rtmlib  # noqa: F401
        except ImportError:
            raise ImportError('rtmlib is not installed: pip install -r requirements-gpu.txt (rtmlib + onnxruntime-gpu or onnxruntime; the notebook pip-installed them here)')
        from rtmlib import RTMPose
        url, size = ctx.cfg.RTMW_MODEL, ctx.cfg.RTMW_INPUT_SIZE
        if url is None:
            try:
                from rtmlib import Wholebody
                m = Wholebody.MODE[ctx.cfg.RTMW_MODE]; url, size = m['pose'], m['pose_input_size']
            except Exception:
                url, size = ctx.RTMW_FALLBACK_URL, (288, 384)
        ctx.RTMW = RTMPose(onnx_model=url, model_input_size=tuple(size), backend='onnxruntime', device='cuda' if gpu else 'cpu')
        print(f'section 18 pose: RTMW whole-body ({Path(str(url)).name}, input {tuple(size)}, {"GPU" if gpu else "CPU"})')
    except Exception as e:
        ctx.RTMW = None
        print(f'section 18 pose: RTMW not available ({type(e).__name__}: {str(e)[:160]}) -> pose backend of section 5, 17 joints, no toes/heels')
    return ctx.RTMW


def _rtmw_pass(ctx, img, box, flip):
    x0, y0, x1, y1 = [float(v) for v in box]; w, h = x1 - x0, y1 - y0; m = ctx.cfg.RTMW_CROP_MARGIN
    X0, Y0 = int(max(0, x0 - m*w)), int(max(0, y0 - m*h)); X1, Y1 = int(min(img.shape[1], x1 + m*w)), int(min(img.shape[0], y1 + m*h))
    crop = img[Y0:Y1, X0:X1]; cw = crop.shape[1]; b = np.array([x0 - X0, y0 - Y0, x1 - X0, y1 - Y0], float)
    if flip: crop = crop[:, ::-1].copy(); b = np.array([cw - 1 - b[2], b[1], cw - 1 - b[0], b[3]])
    kp, sc = ctx.RTMW(crop, bboxes=[b.tolist()])
    kp, sc = np.asarray(kp, float)[0, :23], np.asarray(sc, float)[0, :23]
    if flip: kp = np.c_[cw - 1 - kp[:, 0], kp[:, 1]][ctx.FLIP23]; sc = sc[ctx.FLIP23]
    return kp + np.array([X0, Y0], float), np.clip(sc*ctx.cfg.RTMW_CONF_SCALE, 0.0, 1.0)


def _align23(ctx, a_xy, b_xy, b_cf):
    b_xy, b_cf = b_xy.copy(), b_cf.copy()
    for Lc, Rc in ctx.LR_CHAINS23:
        L, R = list(Lc), list(Rc)
        keep = np.linalg.norm(a_xy[L] - b_xy[L], axis=1).sum() + np.linalg.norm(a_xy[R] - b_xy[R], axis=1).sum()
        swap = np.linalg.norm(a_xy[L] - b_xy[R], axis=1).sum() + np.linalg.norm(a_xy[R] - b_xy[L], axis=1).sum()
        if swap < 0.7*keep: b_xy[L + R], b_cf[L + R] = b_xy[R + L], b_cf[R + L]
    return b_xy, b_cf


def estimate_pose23(ctx, img, box):
    """23 keypoints (COCO-17 + 6 foot points) in full-image pixels, confidences, TTA spread."""
    if get_rtmw(ctx) is not None:
        passes = [_rtmw_pass(ctx, img, box, fl) for fl in ((False, True) if ctx.cfg.USE_FLIP_TTA else (False,))]
        XY = np.stack([passes[0][0]] + [_align23(ctx, passes[0][0], p[0], p[1])[0] for p in passes[1:]])
        CF = np.stack([passes[0][1]] + [_align23(ctx, passes[0][0], p[0], p[1])[1] for p in passes[1:]])
        w = CF[..., None] + 1e-6; kp = (w*XY).sum(0)/w.sum(0); cf = CF.mean(0)
        spread = np.linalg.norm(XY - XY[0], axis=2).max(0) if len(XY) > 1 else np.zeros(23)
        far = spread > ctx.cfg.FLIP_SPREAD_MAX_PX
        if far.any():
            best = CF.argmax(0); kp = np.where(far[:, None], XY[best, np.arange(23)], kp); cf = np.where(far, CF[best, np.arange(23)]*0.9, cf)
        return dict(kp=kp, conf=cf, spread_px=spread)
    g = ctx.globals(); old = (g.get('H'), g.get('W')); g['H'], g['W'] = img.shape[:2]          # crop_for_pose reads the image size from H, W
    try: p = estimate_pose(ctx, img, box, ctx.pose_model)
    finally: g['H'], g['W'] = old
    kp = np.full((23, 2), np.nan); kp[:17] = p['kp']; cf = np.zeros(23); cf[:17] = p['conf']; sp = np.zeros(23); sp[:17] = p['spread_px']
    return dict(kp=kp, conf=cf, spread_px=sp)


def seen23(ctx, kp, conf, shape):
    h, w = shape[:2]; b = ctx.cfg.KP_BORDER_PX; kp = np.asarray(kp, float)
    ok = np.isfinite(kp).all(1)
    with np.errstate(invalid='ignore'):
        ok &= (kp[:, 0] >= b) & (kp[:, 0] <= w - 1 - b) & (kp[:, 1] >= b) & (kp[:, 1] <= h - 1 - b)
    return ok & (np.asarray(conf, float) >= ctx.cfg.KP_CONF_MIN)


def sigma23(ctx, conf, spread):
    s = ctx.cfg.SIGMA_PX*np.sqrt(ctx.cfg.SIGMA_CONF_REF/np.clip(np.asarray(conf, float), 0.15, 0.9)) + np.asarray(spread, float)
    s[[0, 1, 2]] *= ctx.cfg.FACE_SIGMA_MULT; s[ctx.FEET] *= ctx.cfg.FEET_SIGMA_MULT
    return np.minimum(s, ctx.cfg.SIGMA_MAX)


# ---------------- inputs: fused_members.csv (boxes of every camera, every frame), fused_players.csv (anchor), videos
def _find(ctx, name, override):
    if override: return Path(override) if Path(override).exists() else None
    return _search(name, [ctx.cfg.KAGGLE_INPUT, ctx.cfg.KAGGLE_WORKING, ctx.cfg.UPLOADS_DIR, '.'])


def load_members(ctx):
    p = _find(ctx, 'fused_members.csv', ctx.cfg.MEMBERS_FILE)
    if p is None: print('v9: fused_members.csv not found (attach the tracking notebook output) -> v8 section 18'); return None
    df = pd.read_csv(p); need = {'frame_idx', 'uid', 'camera_id', 'x1', 'y1', 'x2', 'y2', 'video_frame'}
    if not need <= set(df.columns): print(f'v9: {p} lacks columns {sorted(need - set(df.columns))} -> v8 section 18'); return None
    df['uid'] = df['uid'].astype(str); df['camera_id'] = df['camera_id'].astype(int)
    print(f'v9: {p}: {len(df)} boxes, cameras {sorted(df.camera_id.unique())}, frames {int(df.frame_idx.min())}..{int(df.frame_idx.max())}')
    return df


def load_tracks(ctx):
    p = _find(ctx, 'fused_players.csv', ctx.cfg.TRACKS_FILE)
    if p is None: return None
    df = pd.read_csv(p, usecols=lambda c: c in ('frame_idx', 'uid', 'world_x', 'world_y'))
    if not {'frame_idx', 'uid', 'world_x', 'world_y'} <= set(df.columns): return None
    df['uid'] = df['uid'].astype(str); return df.dropna(subset=['world_x', 'world_y'])


class FrameSource:
    """Frames of any camera by video frame: the offside notebook's JPG when it is that frame, else the camera's video (read forwards)."""
    def __init__(self, ctx, ev, ev_dir): self.ctx = ctx; self.ev, self.dir, self.caps, self.next, self.paths = ev, ev_dir, {}, {}, {}
    def get(self, cam, vf):
        fr = self.ev.get('frames', {}).get(str(cam))
        if fr and fr.get('file') and int(fr.get('video_frame', -1)) == int(vf):
            p = Path(self.dir) / fr['file']
            if p.exists():
                im = cv2.imread(str(p))
                if im is not None: return im
        if cam not in self.paths: self.paths[cam] = _search(f'cam{cam}.mp4', [self.ctx.cfg.VIDEO_DIR, self.ctx.cfg.DATASET_DIR, self.ctx.cfg.KAGGLE_INPUT, '.'])
        if self.paths[cam] is None: return None
        cap = self.caps.get(cam)
        if cap is None: cap = self.caps[cam] = cv2.VideoCapture(str(self.paths[cam]))
        if self.next.get(cam) != int(vf): cap.set(cv2.CAP_PROP_POS_FRAMES, int(vf))
        ok, im = cap.read(); self.next[cam] = int(vf) + 1
        return im if ok else None
    def close(self):
        for c in self.caps.values(): c.release()


# ---------------- (3) N-view triangulation
def tri_nview(vs):
    """vs = [(cal, uv, sigma_px)], >= 2 views. Weighted least-squares point closest to every ray. Returns X, 3x3 covariance, largest ray distance."""
    O, D, A_ = [], [], []
    for cal, uv, s in vs:
        o, d = cal.pixel_rays(np.asarray(uv, float)[None]); O.append(o[0]); D.append(d[0]); A_.append(float(s)/cal.fx)
    def solve(w):
        A = np.zeros((3, 3)); b = np.zeros(3)
        for o, d, wi in zip(O, D, w): M = np.eye(3) - np.outer(d, d); A += wi*M; b += wi*(M @ o)
        return np.linalg.solve(A, b), A
    try:
        X, _ = solve([1.0]*len(O))
        w = [1.0/(a*max(np.linalg.norm(X - o), 1.0))**2 for a, o in zip(A_, O)]       # angular sigma x range = metric sigma across the ray
        X, A = solve(w); C = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        return np.full(3, np.nan), np.full((3, 3), np.nan), np.inf
    if any(float(d @ (X - o)) <= 0 for o, d in zip(O, D)): return np.full(3, np.nan), np.full((3, 3), np.nan), np.inf
    gap = max(np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (X - o)) for o, d in zip(O, D))
    return X, C, float(gap)


def lr_fix_views(ctx, views):
    """Cross-camera left/right check at one frame (the epipolar test of v8, every camera against the most confident one, toes/heels with the leg)."""
    if len(views) < 2: return
    ref = max(views, key=lambda o: float(o['conf'].sum()))
    for o in views:
        if o is ref: continue
        for name, (Lc, Rc) in zip(('arm', 'leg', 'face'), ctx.LR_CHAINS23):
            L, R = np.array(Lc), np.array(Rc); m = ref['seen'][L] & ref['seen'][R] & o['seen'][L] & o['seen'][R]
            if m.sum() < 2: continue
            Lm, Rm = L[m], R[m]
            gap = lambda a, b: midpoint_batch(*ref['cal'].pixel_rays(ref['kp'][a]), *o['cal'].pixel_rays(o['kp'][b]))[1]
            keep = gap(Lm, Lm).sum() + gap(Rm, Rm).sum(); swap = gap(Lm, Rm).sum() + gap(Rm, Lm).sum()
            if swap < 0.6*keep and keep/(2*len(Lm)) > 0.15:
                i1, i2 = np.r_[L, R], np.r_[R, L]
                for k in ('kp', 'conf', 'sig', 'seen'): o[k][i1] = o[k][i2]
                o['swapped'].append(name)


def lr_fix_time(ctx, prev, o):
    """Single-camera frames: keep the left/right naming of the same camera in the previous frame."""
    for Lc, Rc in ctx.LR_CHAINS23[:2]:
        L, R = np.array(Lc), np.array(Rc); m = prev['seen'][L] & prev['seen'][R] & o['seen'][L] & o['seen'][R]
        if m.sum() < 2: continue
        Lm, Rm = L[m], R[m]
        keep = np.linalg.norm(o['kp'][Lm] - prev['kp'][Lm], axis=1).sum() + np.linalg.norm(o['kp'][Rm] - prev['kp'][Rm], axis=1).sum()
        swap = np.linalg.norm(o['kp'][Lm] - prev['kp'][Rm], axis=1).sum() + np.linalg.norm(o['kp'][Rm] - prev['kp'][Lm], axis=1).sum()
        if swap < 0.6*keep and keep > 2.0*len(Lm):
            i1, i2 = np.r_[L, R], np.r_[R, L]
            for k in ('kp', 'conf', 'sig', 'seen'): o[k][i1] = o[k][i2]
            o['swapped'].append('leg/time' if 11 in Lc else 'arm/time')


# ---------------- (1) per-player bone lengths (kept between events, in time order: causal)
def _wmedian(v, w):
    o = np.argsort(v); v, w = np.asarray(v)[o], np.asarray(w)[o]; c = np.cumsum(w); return float(v[np.searchsorted(c, 0.5*c[-1])])


class BoneModel:
    """Samples (length, sigma) per bone group; posterior = anthropometric prior (scaled to the player) + robust weighted median of the samples."""
    def __init__(self, ctx): self.ctx = ctx; self.v, self.resets = {}, 0
    def scale(self):
        r, w = [], []
        for g, lst in self.v.items():
            for L, s in lst: r.append(L/self.ctx.DEFAULT_BONE23[self.ctx.GROUP_KEY[g]]); w.append(1.0/(s*s + self.ctx.cfg.BONE_FLEX**2))
        return float(np.clip(_wmedian(r, w), 0.85, 1.15)) if len(r) >= 5 else 1.0
    def stats(self, g, sc=None):
        sc = self.scale() if sc is None else sc; L0 = sc*self.ctx.DEFAULT_BONE23[self.ctx.GROUP_KEY[g]]; ps = self.ctx.cfg.BONE_PRIOR_SIGMA
        lst = self.v.get(g, [])
        if not lst: return L0, ps, 0.0
        L = np.array([a for a, _ in lst]); var = np.array([b for _, b in lst])**2 + self.ctx.cfg.BONE_FLEX**2; w = 1.0/var
        med = _wmedian(L, w); n_eff = float(w.sum()**2/(w**2).sum())
        if len(L) >= 5:
            scatter = 1.4826*_wmedian(np.abs(L - med), w); expected = float(np.sqrt(len(L)/w.sum()))
            infl = max(1.0, scatter/max(expected, 1e-6))
        else: infl = 1.0
        prec_d = float(w.sum())/infl**2; prec = 1.0/ps**2 + prec_d
        return float((L0/ps**2 + med*prec_d)/prec), max(self.ctx.cfg.BONE_SIG_FLOOR, float(1.0/np.sqrt(prec))), n_eff
    def update(self, new):
        """new = {group: [(L, sigma), ...]}. Reset first when the new samples contradict the model (ID swap: another player behind the uid)."""
        bad = 0
        for g, lst in new.items():
            if len(lst) >= 3 and len(self.v.get(g, [])) >= 5:
                L, _, _ = self.stats(g); m = np.median([a for a, _ in lst])
                if abs(m - L) > self.ctx.cfg.BONE_RESET_FRAC*L: bad += 1
        if bad >= 2: self.v = {}; self.resets += 1
        for g, lst in new.items(): self.v[g] = (self.v.get(g, []) + list(lst))[-self.ctx.cfg.BONE_MAX_SAMPLES:]
        return bad >= 2
    def to_json(self):
        sc = self.scale(); out = dict(scale=round(sc, 3), resets=self.resets, groups={})
        for g in sorted(self.ctx.GROUP_KEY):
            L, s, n = self.stats(g, sc); out['groups'][g] = dict(L=round(L, 4), sigma=round(s, 4), n_eff=round(n, 1), n=len(self.v.get(g, [])))
        out['samples'] = {g: [[round(a, 4), round(b, 4)] for a, b in lst] for g, lst in self.v.items()}
        return out
    @classmethod
    def from_json(cls, ctx, d):
        o = cls(ctx); o.resets = int(d.get('resets', 0)); o.v = {g: [tuple(x) for x in lst] for g, lst in d.get('samples', {}).items()}; return o


def bone_samples(ctx, views):
    """Bone-length samples of one frame: joints seen by >= 2 cameras with good confidence and small ray distance; the length's sigma comes from
    the triangulation covariance along the bone (a bone pointing along the weak depth axis gets a large sigma and is dropped)."""
    Xs, Cs, out = {}, {}, {}
    for j in ctx.FIT23:
        vs = [(o['cal'], o['kp'][j], o['sig'][j]) for o in views if o['seen'][j] and o['conf'][j] >= ctx.cfg.BONE_CONF_MIN]
        if len(vs) < 2: continue
        X, C, gap = tri_nview(vs)
        if gap <= ctx.cfg.BONE_GAP_MAX and np.all(np.isfinite(X)): Xs[j], Cs[j] = X, C
    for i, j, key, side in ctx.BONES23:
        if i not in Xs or j not in Xs: continue
        b = Xs[j] - Xs[i]; L = float(np.linalg.norm(b)); u = b/max(L, 1e-9); sL = float(np.sqrt(max(u @ (Cs[i] + Cs[j]) @ u, 0.0)))
        lo, hi = ctx.cfg.BONE_CLIP
        if sL <= ctx.cfg.BONE_SAMPLE_SIG_MAX and lo*ctx.DEFAULT_BONE23[key] <= L <= hi*ctx.DEFAULT_BONE23[key]: out.setdefault(gid23(ctx, key, side), []).append((L, sL))
    return out


# ---------------- (3) fixed-lag temporal fit with every camera
def fit_player_temporal(ctx, OBSu, T, anchors, bm, bone_inflate=None, x_init=None, height_band=None):
    """OBSu[frame] = list of observations (one per camera). Unknowns: the 3D joints in every frame of T. Residuals: reprojection (every camera,
    per-joint sigma, Huber), bone lengths of this player (BoneModel), acceleration, feet on/above the ground, weak pull of the hips to the tracking position."""
    Tn = len(T); seen_any = {j for f in T for o in OBSu.get(f, []) for j in ctx.FIT23 if o['seen'][j]}
    K = [j for j in ctx.FIT23 if j in seen_any]
    if len(K) < ctx.cfg.PARTIAL_MIN_JOINTS: return dict(ok=False, why=f'only {len(K)} joints seen in the window')
    kp_ = {j: i for i, j in enumerate(K)}; nk = len(K); var = lambda t, k, d: (t*nk + k)*3 + d
    # initial guess: N-view triangulation, else the ray at the depth of the tracking position, else interpolation in time
    X0 = np.full((Tn, nk, 3), np.nan)
    for ti, f in enumerate(T):
        views = OBSu.get(f, []); A = np.asarray(anchors[ti], float)
        for j in K:
            vs = [(o['cal'], o['kp'][j], o['sig'][j]) for o in views if o['seen'][j]]
            if len(vs) >= 2:
                X, C, gap = tri_nview(vs)
                if gap <= ctx.cfg.GAP_MAX and np.all(np.isfinite(X)): X0[ti, kp_[j]] = X; continue
            if vs:
                cal, uv, s = min(vs, key=lambda v: v[2]); o, d = cal.pixel_rays(np.asarray(uv, float)[None]); o, d = o[0], d[0]; dh = d[:2]
                X0[ti, kp_[j]] = o + float((A - o[:2]) @ dh/max(dh @ dh, 1e-9))*d
    for k, j in enumerate(K):
        fin = np.all(np.isfinite(X0[:, k]), 1)
        if not fin.any(): X0[:, k] = np.c_[np.asarray(anchors, float), np.full(Tn, ctx.DEFAULT_Z23[j])]; continue
        for d in range(3): X0[~fin, k, d] = np.interp(np.where(~fin)[0], np.where(fin)[0], X0[fin, k, d])
    if x_init is not None: X0 = x_init.reshape(Tn, nk, 3).copy()
    # observations grouped by camera
    OB = {}
    for ti, f in enumerate(T):
        for o in OBSu.get(f, []):
            for j in K:
                if not o['seen'][j]: continue
                g = OB.setdefault(o['cam'], dict(cal=o['cal'], t=[], k=[], uv=[], s=[]))
                g['t'].append(ti); g['k'].append(kp_[j]); g['uv'].append(o['kp'][j]); g['s'].append(o['sig'][j])
    for g in OB.values():
        for c in ('t', 'k', 's'): g[c] = np.asarray(g[c], int if c != 's' else float)
        g['uv'] = np.asarray(g['uv'], float)
    sc = bm.scale(); bl = []
    for i, j, key, side in ctx.BONES23:
        if i in kp_ and j in kp_:
            L, s, n = bm.stats(gid23(ctx, key, side), sc); s = float(np.hypot(s, ctx.cfg.BONE_FLEX))
            if bone_inflate and (i in bone_inflate or j in bone_inflate): s *= ctx.cfg.GUARD_BONE_INFLATE
            bl.append((kp_[i], kp_[j], L, s))
    BA = np.array([b[0] for b in bl], int); BB = np.array([b[1] for b in bl], int); BL = np.array([b[2] for b in bl]); BS = np.array([b[3] for b in bl])
    ACC = np.array([_acc_sigma(ctx, j) for j in K])
    fk = [kp_[j] for j in ctx.GROUND_Z23 if j in kp_]; z0 = np.array([ctx.GROUND_Z23[K[k]] for k in fk]); tau = 0.02
    hips = [kp_[j] for j in (11, 12) if j in kp_] or list(range(nk)); ANCH = np.asarray(anchors, float)
    HB = height_band if height_band is not None else (ctx.cfg.HEIGHT_RANGE if ctx.cfg.USE_HEIGHT_PRIOR else None)   # v13: stature kept in this band (per frame)
    K17 = [k for k, j in enumerate(K) if j < 17]; J17 = [K[k] for k in K17]
    LG = []                                                                       # v13: knee hinge + leg plane per frame (direction from the initial guess)
    if ctx.cfg.USE_HINGE:
        for ti in range(Tn):
            Xi = np.full((23, 3), np.nan); Xi[K] = X0[ti]; tr = None
            if all(j in kp_ for j in (17, 19, 20, 22)): tr = (Xi[17] - Xi[19]) + (Xi[20] - Xi[22])
            f_, sg_ = leg_facing(Xi[:17], tr)
            if f_ is None: continue
            for h_, k_, a_, to_, he_ in ((11, 13, 15, 17, 19), (12, 14, 16, 20, 22)):
                if h_ in kp_ and k_ in kp_ and a_ in kp_:
                    fl_ = _hdir(Xi[to_] - Xi[he_]) if (to_ in kp_ and he_ in kp_) else None
                    LG.append((ti, kp_[h_], kp_[k_], kp_[a_], fl_ if fl_ is not None else f_, bool(sg_ or fl_ is not None)))
    if LG:
        LT = np.array([g[0] for g in LG]); LH = np.array([g[1] for g in LG]); LK = np.array([g[2] for g in LG]); LA = np.array([g[3] for g in LG])
        LF = np.array([g[4] for g in LG]); LS = np.array([g[5] for g in LG])
    def res(x):
        P = x.reshape(Tn, nk, 3); out = []
        for g in OB.values():
            u, _ = g['cal'].project(P[g['t'], g['k']]); out.append(((u - g['uv'])/g['s'][:, None]).ravel())
        if len(bl): out.append(((np.linalg.norm(P[:, BA] - P[:, BB], axis=2) - BL)/BS).ravel())
        if Tn >= 3: out.append(((P[:-2] - 2*P[1:-1] + P[2:])/ACC[None, :, None]).ravel())
        if fk:
            dz = P[:, fk, 2] - z0; out.append(-tau*logsumexp(-dz/tau, axis=1)/ctx.cfg.SIGMA_GROUND_18)
            out.append((np.maximum(0.0, -dz - 0.03)/ctx.cfg.SIGMA_GROUND).ravel())
        if LG:
            Ph, Pk, Pa = P[LT, LH], P[LT, LK], P[LT, LA]; uu = Pa - Ph; uu = uu/np.maximum(np.linalg.norm(uu, axis=1, keepdims=True), 1e-6)
            dd = Pk - Ph; bb = dd - (dd*uu).sum(1, keepdims=True)*uu; la = np.cross(uu, LF); la = la/np.maximum(np.linalg.norm(la, axis=1, keepdims=True), 1e-6)
            out.append(np.where(LS, np.maximum(0.0, -(bb*LF).sum(1))/ctx.cfg.HINGE_SIGMA, 0.0)); out.append((bb*la).sum(1)/ctx.cfg.LEGPLANE_SIGMA)
        if HB is not None:
            hs = []
            for t in range(Tn):
                Pf = np.full((17, 3), np.nan); Pf[J17] = P[t, K17]; h = body_height(ctx, Pf)
                hs.append(max(0.0, HB[0] - h, h - HB[1])/0.03 if np.isfinite(h) else 0.0)
            out.append(np.array(hs))
        out.append(((P[:, hips, :2].mean(1) - ANCH)/ctx.cfg.PARTIAL_ANCHOR_SIGMA).ravel())
        return np.concatenate(out)
    # Jacobian sparsity (same row order as res)
    rows = []
    for g in OB.values():
        for t, k in zip(g['t'], g['k']): rows += [[var(t, k, d) for d in range(3)]]*2
    for t in range(Tn):
        for a, b in zip(BA, BB): rows.append([var(t, a, d) for d in range(3)] + [var(t, b, d) for d in range(3)])
    if Tn >= 3:
        for t in range(Tn - 2):
            for k in range(nk):
                for d in range(3): rows.append([var(t, k, d), var(t + 1, k, d), var(t + 2, k, d)])
    if fk:
        for t in range(Tn): rows.append([var(t, k, 2) for k in fk])
        for t in range(Tn):
            for k in fk: rows.append([var(t, k, 2)])
    for blk in range(2 if LG else 0):
        for g in LG: rows.append([var(g[0], q, d) for q in (g[1], g[2], g[3]) for d in range(3)])
    if HB is not None:
        for t in range(Tn): rows.append([var(t, q, d) for q in K17 for d in range(3)])
    for t in range(Tn):
        for d in range(2): rows.append([var(t, k, d) for k in hips])
    S = lil_matrix((len(rows), Tn*nk*3), dtype=int)
    for r, cols in enumerate(rows): S[r, cols] = 1
    sol = least_squares(res, X0.ravel(), jac_sparsity=S, loss='huber', f_scale=2.0, method='trf', x_scale='jac', max_nfev=ctx.cfg.T18_MAX_NFEV)
    J = sol.jac; JTJ = (J.T @ J); JTJ = JTJ.toarray() if hasattr(JTJ, 'toarray') else np.asarray(JTJ)
    m_, n_ = J.shape; s2 = max(1.0, 2*sol.cost/max(m_ - n_, 1))
    try: cov = np.linalg.inv(JTJ + 1e-9*np.eye(n_))*s2
    except np.linalg.LinAlgError: cov = np.linalg.pinv(JTJ)*s2
    P = sol.x.reshape(Tn, nk, 3)
    # residuals per observation (pixels and in sigma) for the guard and the report
    obs_res = []
    for cam, g in OB.items():
        u, _ = g['cal'].project(P[g['t'], g['k']]); e = np.linalg.norm(u - g['uv'], axis=1)
        for t, k, ee, s in zip(g['t'], g['k'], e, g['s']): obs_res.append((int(t), int(k), cam, float(ee), float(ee/s)))
    return dict(ok=True, K=K, kpos=kp_, P=P, cov=cov, var=var, sol=sol, obs_res=obs_res, T=list(T), OB=OB, s2=s2, nk=nk)


def guarded_fit(ctx, OBSu, T, anchors, bm, height_band=None):
    """v9 guard: an observation the fit misses by > GUARD_K sigma although the cameras alone agree on that joint (triangulation reprojects
    within GUARD_K sigma) means the bone prior is pulling it away: loosen the bones at that joint and fit again (once)."""
    r = fit_player_temporal(ctx, OBSu, T, anchors, bm, height_band=height_band)
    if not r['ok']: return r
    loosen = set()
    for t, k, cam, epx, en in r['obs_res']:
        if en <= ctx.cfg.GUARD_K: continue
        j = r['K'][k]; views = [o for o in OBSu.get(T[t], []) if o['seen'][j]]
        if len(views) < 2: continue
        X, C, gap = tri_nview([(o['cal'], o['kp'][j], o['sig'][j]) for o in views])
        if gap > ctx.cfg.GAP_MAX or not np.all(np.isfinite(X)): continue
        if all(np.linalg.norm(o['cal'].project(X[None])[0][0] - o['kp'][j]) <= ctx.cfg.GUARD_K*o['sig'][j] for o in views): loosen.add(j)
    r['guard'] = sorted(ctx.KP23[j] for j in loosen)
    if loosen:
        r2 = fit_player_temporal(ctx, OBSu, T, anchors, bm, bone_inflate=loosen, x_init=r['sol'].x, height_band=height_band)
        if r2['ok']: r2['guard'] = r['guard']; return r2
    return r


def state_at(r, tk):
    """Joints and their covariance at the fractional frame tk (linear interpolation between the two frames around it, or extrapolation at the end)."""
    T = r['T']; fl = int(np.floor(tk)); a = float(tk - fl); P, cov, nk = r['P'], r['cov'], r['nk']
    if fl in T and fl + 1 in T: i0, i1, w0, w1 = T.index(fl), T.index(fl + 1), 1 - a, a
    elif fl in T and T.index(fl) >= 1: i0, i1, w0, w1 = T.index(fl), T.index(fl) - 1, 1 + a, -a        # past the last frame: extrapolate
    else: i0 = int(np.argmin([abs(t - tk) for t in T])); i1, w0, w1 = i0, 1.0, 0.0
    X = w0*P[i0] + w1*P[i1]; C = np.zeros((nk, 3, 3))
    for k in range(nk):
        a0 = [r['var'](i0, k, d) for d in range(3)]; a1 = [r['var'](i1, k, d) for d in range(3)]
        C[k] = w0*w0*cov[np.ix_(a0, a0)] + w1*w1*cov[np.ix_(a1, a1)] + w0*w1*(cov[np.ix_(a0, a1)] + cov[np.ix_(a1, a0)])
    return X, C, (T[i0] if w0 >= 0.5 else T[i1])


# ---------------- (4) deciding X: fused point or the camera most level with the line
def x_options(ctx, Q, j, kpos, Xk, Ck, obs_near, Pn):
    """Q = 3D deciding point at the kick, j = joint it comes from, Pn = that joint in the observed frame nearest the kick. Fused X with its sigma
    (covariance + depth bias leaking through the average ray slant), and per camera seeing j in that frame: X where its ray reaches the fitted
    depth (+ the fitted motion to the kick instant and the boot-tip offset), sigma = lateral pixel error + |dX/dY| x depth sigma + calibration."""
    k = kpos[j]; Pj = np.asarray(Pn, float); sY = float(np.sqrt(max(Ck[k][1, 1], 0.0) + ctx.cfg.DEPTH_SYS_SIGMA**2)); cands, slopes, ws = [], [], []
    for o in obs_near:
        if not o['seen'][j]: continue
        oo, d = o['cal'].pixel_rays(np.asarray(o['kp'][j], float)[None]); oo, d = oo[0], d[0]
        if abs(d[1]) < 1e-3: continue
        rng = float(np.linalg.norm(Pj - oo)); slope = float(d[0]/d[1]); xc = oo[0] + (Pj[1] - oo[1])/d[1]*d[0]
        sl = o['sig'][j]*rng/o['cal'].fx; scal = ctx.cfg.CALIB_PX_SIGMA*rng/o['cal'].fx
        cands.append(dict(cam=int(o['cam']), x=float(xc + (Q[0] - Pj[0])), sigma=float(np.sqrt(sl**2 + (slope*sY)**2 + scal**2)),
                          slope=round(slope, 3), range_m=round(rng, 1)))
        slopes.append(slope); ws.append(1.0/max(sl, 1e-4)**2)
    nc = max(len(cands), 1); mean_slope = float(np.dot(ws, slopes)/sum(ws)) if ws else 0.0
    rng_m = float(np.mean([c['range_m'] for c in cands])) if cands else 60.0; f_ = float(np.mean([o['cal'].fx for o in obs_near])) if obs_near else 4800.0
    sf = float(np.sqrt(max(Ck[k][0, 0], 0.0) + (mean_slope*ctx.cfg.DEPTH_SYS_SIGMA)**2 + (ctx.cfg.CALIB_PX_SIGMA*rng_m/f_)**2/nc))
    return dict(x=float(Q[0]), sigma=sf, mean_slope=round(mean_slope, 3)), cands


def legal_parts23(ctx, X23):
    """Legal points: head, trunk, legs (COCO) + toes and heels + a boot tip TOE_EXT beyond each big toe. Without foot keypoints: v8 boot tip
    (ankle + BOOT_LEN along the knee / facing direction). Returns {name: (point, source joint)} and the unknown-boot flag."""
    fin = lambda j: np.all(np.isfinite(X23[j])); P = {ctx.KP23[j]: (X23[j], j) for j in ctx.LEGAL23 if fin(j)}; unknown = False
    for side, (a, bt, hl) in (('L', (15, 17, 19)), ('R', (16, 20, 22))):
        if fin(bt):
            back = X23[hl] if fin(hl) else (X23[a] if fin(a) else None)
            if back is not None:
                u = X23[bt] - back; u[2] = 0.0; n = np.linalg.norm(u)
                if n > 1e-3:
                    t = X23[bt] + ctx.cfg.TOE_EXT*u/n; t[2] = max(0.02, X23[bt][2]); P[f'boot_tip_{side}'] = (t, bt)
        elif fin(a):
            d = boot_dirs(ctx, X23[:17]).get(side)
            if d is not None: t = X23[a] + ctx.cfg.BOOT_LEN*d; t[2] = max(0.03, X23[a][2] - 0.05); P[f'boot_tip_{side}'] = (t, a)
            else: unknown = True
    return P, unknown


def person_v9(ctx, pl, s, tk, T, OBSu, anchors, fps):
    uid = str(pl['uid']); bm = ctx.BONE_DB.setdefault(uid, BoneModel(ctx))
    r = guarded_fit(ctx, OBSu, T, anchors, bm)
    if not r['ok']: return None, r['why']
    Xk, Ck, f_near = state_at(r, tk); K, kpos = r['K'], r['kpos']
    X23 = np.full((23, 3), np.nan); X23[K] = Xk
    P, unknown = legal_parts23(ctx, X23)
    if not P: return None, 'no legal part'
    part = max(P, key=lambda n: s*P[n][0][0]); Q, j = P[part]
    fused, cands = x_options(ctx, Q, j, kpos, Xk, Ck, OBSu.get(f_near, []), r['P'][T.index(f_near)][kpos[j]])
    best = min(cands, key=lambda c: c['sigma']) if cands else None
    use_level = best is not None and (ctx.cfg.LEVEL_CAMERA == 'always' or (ctx.cfg.LEVEL_CAMERA == 'auto' and best['sigma'] < fused['sigma']))
    x_dec, sig = (best['x'], best['sigma']) if use_level else (fused['x'], fused['sigma'])
    if unknown and part in ('left_ankle', 'right_ankle'): sig = float(np.hypot(sig, ctx.cfg.BOOT_LEN/2))
    near = [e for t, k, cam, e, en in r['obs_res'] if r['T'][t] in (int(np.floor(tk)), int(np.floor(tk)) + 1)]
    med = float(np.median(near)) if near else float(np.median([e for *_, e, _ in r['obs_res']]))
    anc_k = np.array([np.interp(tk, T, np.asarray(anchors)[:, d]) for d in range(2)])
    feet = [X23[a] for a in (15, 16) if np.all(np.isfinite(X23[a]))]
    foot_dist = float(np.linalg.norm(np.mean(feet, 0)[:2] - anc_k)) if feet else float(np.linalg.norm(np.nanmean(Xk, 0)[:2] - anc_k))
    n_views_dec = sum(1 for o in OBSu.get(f_near, []) if o['seen'][j])
    return dict(method='3d-nview' if n_views_dec >= 2 else '3d-nview-1view', part=part, value=float(s*x_dec), sigma=float(sig), x=float(x_dec),
                X=X23[:17].copy(), X_feet=X23[17:].copy(), parts={k: [round(float(c), 3) for c in p] for k, (p, _) in P.items()},
                n_joints=len(K), med_reproj=med, height=body_stature(ctx, X23[:17]), foot_vs_track_m=foot_dist,
                in_opp_half=bool(any(s*p[0] > s*ctx.cfg.PITCH_L/2 for p, _ in P.values())),
                cams=sorted({int(o['cam']) for f in T for o in OBSu.get(f, [])}), n_frames=len(T), deciding_views=n_views_dec,
                fused=fused, level_cams=cands, level_used=(best['cam'] if use_level else None), guard=r.get('guard', []),
                bone_scale=round(bm.scale(), 3), bone_n=round(float(np.mean([bm.stats(g)[2] for g in ctx.GROUP_KEY])), 1),
                swaps=sorted({w for f in T for o in OBSu.get(f, []) for w in o['swapped']}), fit_scale=round(float(np.sqrt(r['s2'])), 2)), None


# ---------------- event: observations of every listed player, every camera, bone frames + temporal window
def collect_event(ctx, ev, ev_dir, uids, fps):
    tk = int(ev['kick_frame']) + float(ev.get('kick_subframe', 0.0)); fl = int(np.floor(tk))
    last = int(ev.get('decided_at_frame', fl + 1 + ctx.cfg.T18_HALF)) if ctx.cfg.T18_RESPECT_DECISION else fl + 1 + ctx.cfg.T18_HALF
    T = list(range(fl - ctx.cfg.T18_HALF, max(min(fl + 1 + ctx.cfg.T18_HALF, last), fl) + 1))
    B = list(range(fl - int(round(ctx.cfg.BONE_WIN_S*fps)), last + 1, max(1, ctx.cfg.BONE_STEP)))
    frames = sorted(set(T) | set(B))
    sub = ctx.MEMBERS[ctx.MEMBERS.frame_idx.isin(frames) & ctx.MEMBERS.uid.isin(uids)]
    src = FrameSource(ctx, ev, ev_dir); OBS = {u: {} for u in uids}; cals, no_cal, no_img, n_pose = {}, set(), set(), 0
    try:
        for (cam, vf), g in sub.sort_values(['camera_id', 'video_frame']).groupby(['camera_id', 'video_frame'], sort=False):
            if cam in no_cal: continue
            im = src.get(int(cam), int(vf))
            if im is None: no_img.add(int(cam)); continue
            if cam not in cals:
                try: c = load_cam(ctx, int(cam), ev_dir); fit_calib_to_image(ctx, c, im, f'cam{cam}'); cals[cam] = c
                except Exception: no_cal.add(cam); continue
            for _, row in g.iterrows():
                box = [float(row.x1), float(row.y1), float(row.x2), float(row.y2)]
                if box[3] - box[1] < ctx.cfg.MIN_PERSON_H_PX*0.5: continue
                try: p = estimate_pose23(ctx, im, box); n_pose += 1
                except Exception: continue
                o = dict(cam=int(cam), cal=cals[cam], kp=p['kp'], conf=p['conf'], seen=seen23(ctx, p['kp'], p['conf'], im.shape),
                         sig=sigma23(ctx, p['conf'], p['spread_px']), box=box, swapped=[])
                OBS[str(row.uid)].setdefault(int(row.frame_idx), []).append(o)
    finally: src.close()
    for u in uids:                                                 # left/right: across cameras, then over time for single-camera frames
        prev = {}
        for f in sorted(OBS[u]):
            vs = OBS[u][f]; lr_fix_views(ctx, vs)
            if len(vs) == 1 and f - 1 in OBS[u]:
                p_ = [o for o in OBS[u][f - 1] if o['cam'] == vs[0]['cam']]
                if p_: lr_fix_time(ctx, p_[0], vs[0])
    return dict(T=T, B=B, tk=tk, OBS=OBS, cams=sorted(int(c) for c in cals), no_cal=sorted(int(c) for c in no_cal), no_img=sorted(no_img), n_pose=n_pose)


def anchors_for(ctx, pl, T, tk, fps):
    """Tracking position per frame (fused_players.csv raw position; else the event position moved with the tracking velocity)."""
    u = str(pl['uid']); v = np.array([pl.get('vx', 0.0) or 0.0, pl.get('vy', 0.0) or 0.0]); base = np.array([pl['x'], pl['y']], float)
    out = np.array([base + v*(f - tk)/fps for f in T])
    if ctx.TRACKS is not None:
        d = ctx.TRACKS[(ctx.TRACKS.uid == u) & ctx.TRACKS.frame_idx.between(T[0] - 3, T[-1] + 3)]
        if len(d) >= 2:
            d = d.sort_values('frame_idx'); fx = d.frame_idx.to_numpy(float)
            out = np.c_[np.interp(T, fx, d.world_x.to_numpy()), np.interp(T, fx, d.world_y.to_numpy())]
    return out


def finish_decision(ctx, ev, out, res, s):
    """Line, margin, sigma and decision from the per-player results (same rules as v8)."""
    defs = {u: r for u, r in res.items() if r['role_in_event'] in ctx.DEF_ROLES or (r.get('team') not in (None, ev['attack_team']))}
    for d in ev.get('all_defenders', []):
        if str(d['uid']) not in defs:
            defs[str(d['uid'])] = dict(uid=d['uid'], method='tracking', part='tracking position + reach', value=float(s*d['x'] + ctx.cfg.OFFSIDE_TRACK_EXT),
                                       sigma=float(ctx.cfg.OFFSIDE_TRACK_SIGMA), x=float(d['x'] + s*ctx.cfg.OFFSIDE_TRACK_EXT), role_in_event='defender (tracking only)', v=[0.0, 0.0])
    order = sorted(defs.values(), key=lambda r: -r['value'])
    if len(order) < 2:
        out.update(decision='NO LINE: fewer than 2 defenders', margin_m=None, sigma_m=None); out['players'] = list(res.values()); return out
    ld = order[1]; line, line_sig, line_src = ld['value'], ld['sigma'], 'second-last defender'
    if order[0]['method'] == 'tracking' and order[0]['value'] - order[1]['value'] < 2*ctx.cfg.OFFSIDE_TRACK_SIGMA:
        out['notes'].append('the two deepest defenders are close and one is tracking-only: their order is uncertain')
    bx_ = s*ev['ball']['x']
    if ctx.cfg.OFFSIDE_BALL_LINE and bx_ > line: line, line_sig, line_src = bx_, ctx.cfg.OFFSIDE_BALL_SIGMA, 'ball'
    rec = res.get(str(ev['receiver']))
    if rec is None:
        out.update(decision='RECEIVER NOT IN EVENT', margin_m=None, sigma_m=None); out['players'] = list(res.values()); return out
    sig_t = float(ev.get('kick_time_sigma_s', 0.02))*abs(s*(rec['v'][0] - (ld['v'][0] if line_src != 'ball' else 0.0)))
    sigma = float(np.sqrt(rec['sigma']**2 + line_sig**2 + ctx.cfg.OFFSIDE_SIGMA_SYS**2 + sig_t**2)); margin = float(rec['value'] - line)
    if not rec.get('in_opp_half', True): decision = 'ONSIDE (own half)'
    elif margin > ctx.cfg.OFFSIDE_K*sigma: decision = 'OFFSIDE'
    elif margin < -ctx.cfg.OFFSIDE_K*sigma: decision = 'ONSIDE'
    else: decision = 'TOO CLOSE: operator decides'
    for r in res.values():
        if r['role_in_event'] not in ctx.DEF_ROLES and r.get('team') == ev['attack_team']:
            r['margin_m'] = float(r['value'] - line); r['sigma_m'] = float(np.sqrt(r['sigma']**2 + line_sig**2 + ctx.cfg.OFFSIDE_SIGMA_SYS**2))
    out.update(decision=decision, margin_m=margin, sigma_m=sigma, k=ctx.cfg.OFFSIDE_K, timing_sigma_m=sig_t,
               line=dict(source=line_src, value=float(line), x=float(s*line), sigma=float(line_sig), uid=(None if line_src == 'ball' else ld['uid']),
                         part=(None if line_src == 'ball' else ld['part']), method=(None if line_src == 'ball' else ld['method'])),
               attacker=dict(uid=rec['uid'], part=rec['part'], value=rec['value'], x=float(s*rec['value']), sigma=rec['sigma'], method=rec['method']),
               players=list(res.values()) + [d for d in order if str(d['uid']) not in res])
    if not rec['method'].startswith('3d'): out['notes'].append(f"receiver from tracking only ({rec.get('note')})")
    if line_src != 'ball' and not ld['method'].startswith('3d'): out['notes'].append(f"line defender {ld['uid']} from tracking only ({ld.get('note', '')})")
    return out


def decide_event_v9(ctx, ev, ev_dir):
    if ctx.MEMBERS is None: return ctx.decide_event_v8(ev, ev_dir)
    a, b = ev['camera_pair']; s = int(ev['direction']); fps = float(OFF_DOC.get('fps', ctx.cfg.TEMPORAL_FPS)); dt = float(ev.get('kick_subframe', 0.0))/fps
    ca, cb = load_cam(ctx, a, ev_dir), load_cam(ctx, b, ev_dir)
    ia, src_a = event_image(ctx, ev, a, ev_dir); ib, src_b = event_image(ctx, ev, b, ev_dir)
    fit_calib_to_image(ctx, ca, ia, f'cam{a}'); fit_calib_to_image(ctx, cb, ib, f'cam{b}')
    uids = [str(p['uid']) for p in ev['players']]
    C = collect_event(ctx, ev, ev_dir, uids, fps); T, tk = C['T'], C['tk']
    # bone samples from the bone frames (frames <= decided_at_frame only), added before the fit: causal and per uid
    resets = []
    for u in uids:
        new = {}
        for f in C['B']:
            for g, lst in bone_samples(ctx, C['OBS'][u].get(f, [])).items(): new.setdefault(g, []).extend(lst)
        if ctx.BONE_DB.setdefault(u, BoneModel(ctx)).update(new): resets.append(u)
    out = dict(id=ev['id'], camera_pair=[a, b], frames=[src_a, src_b], kick_frame=ev['kick_frame'], kick_subframe=ev.get('kick_subframe', 0.0),
               direction=s, attack_team=ev['attack_team'], tracking=ev.get('tracking', {}), players=[], notes=[], version='v9',
               v9=dict(window=[T[0], T[-1]], bone_frames=len(C['B']), cameras=C['cams'], poses=C['n_pose'], cams_without_calibration=C['no_cal'],
                       cams_without_video=C['no_img'], bone_resets=resets))
    if resets: out['notes'].append(f'bone model reset (the samples did not match: ID swap?) for {resets}')
    with camera_pair(ctx, ca, cb, ia, ib):
        res = {}
        for k, pl in enumerate(ev['players']):
            u = str(pl['uid']); v = np.array([pl.get('vx', 0.0) or 0.0, pl.get('vy', 0.0) or 0.0])
            base = dict(uid=pl['uid'], team=pl.get('team'), role_in_event=pl.get('role_in_event'), v=v.tolist(), track_xy=[pl['x'], pl['y']])
            r, why = (None, 'no box in the window')
            if any(C['OBS'][u].get(f) for f in T):
                try: r, why = person_v9(ctx, pl, s, tk, T, C['OBS'][u], anchors_for(ctx, pl, T, tk, fps), fps)
                except Exception as e: r, why = None, f'{type(e).__name__}: {e}'
            if r is not None:
                if r['med_reproj'] > ctx.cfg.OFFSIDE_MAX_REPROJ_PX: why, r = f"3D rejected: median reprojection {r['med_reproj']:.1f} px", None
                elif r['foot_vs_track_m'] > ctx.cfg.OFFSIDE_MAX_FOOT_DIST: why, r = f"3D rejected: feet {r['foot_vs_track_m']:.1f} m from tracking", None
            if r is not None: res[u] = dict(base, **r); continue
            f0_xy = np.array([pl['x'], pl['y']]) - v*dt                 # v8 path for this player (event pair, one frame)
            r8 = person_at_kick(ctx, pl, (a, b), s, dt, ctx.cfg.SEED + 1000*k, f0_xy); r8['note'] = f"v9: {why}; v8: {r8.get('note', 'ok')}"; res[u] = r8
        out['_images'] = (ca, cb, ctx.globals()['img5'].copy(), ctx.globals()['img6'].copy())
    return finish_decision(ctx, ev, out, res, s)


def _json_player(ctx, r):
    keep = ('uid', 'team', 'role_in_event', 'method', 'part', 'value', 'sigma', 'x', 'in_opp_half', 'margin_m', 'sigma_m', 'n_joints', 'med_reproj', 'height',
            'foot_vs_track_m', 'boot_dirs', 'parts', 'note', 'track_xy', 'v', 'cams', 'n_frames', 'deciding_views', 'fused', 'level_cams', 'level_used',
            'guard', 'bone_scale', 'bone_n', 'swaps', 'fit_scale')
    o = {k: r[k] for k in keep if k in r}
    if str(r.get('method', '')).startswith('3d'):
        o['joints_xyz'] = {ctx.KP_NAMES[j]: [nn(float(c)) for c in r['X'][j]] for j in range(17)}
        if 'X_feet' in r: o['joints_xyz'].update({ctx.FEET_NAMES[i]: [nn(float(c)) for c in r['X_feet'][i]] for i in range(6)})
    return o


def init_multiview(ctx):
    """Notebook cell 34."""

    ctx.FEET_NAMES = ['left_big_toe', 'left_small_toe', 'left_heel', 'right_big_toe', 'right_small_toe', 'right_heel']
    ctx.KP23 = ctx.KP_NAMES + ctx.FEET_NAMES
    ctx.FEET = [17, 18, 19, 20, 21, 22]
    ctx.FLIP23 = list(ctx.FLIP_IDX) + [20, 21, 22, 17, 18, 19]
    ctx.FIT23 = list(ctx.BODY) + ctx.FEET                                              # joints in the fit (eyes left out, as in v8)
    ctx.BONES23 = list(ctx.BONES) + [(15, 17, 'ankle_toe', 'L'), (15, 19, 'ankle_heel', 'L'), (17, 18, 'toe_width', 'L'),
                             (16, 20, 'ankle_toe', 'R'), (16, 22, 'ankle_heel', 'R'), (20, 21, 'toe_width', 'R')]
    ctx.DEFAULT_BONE23 = dict(ctx.DEFAULT_BONE, ankle_toe=0.17, ankle_heel=0.08, toe_width=0.06)
    ctx.GROUP_KEY = {gid23(ctx, k, s): k for _, _, k, s in ctx.BONES23}
    ctx.LR_CHAINS23 = [((5, 7, 9), (6, 8, 10)), ((11, 13, 15, 17, 18, 19), (12, 14, 16, 20, 21, 22)), ((1, 3), (2, 4))]
    ctx.LEGAL23 = list(ctx.LEGAL_JOINTS) + ctx.FEET
    ctx.GROUND_Z23 = {15: ctx.cfg.ANKLE_Z, 16: ctx.cfg.ANKLE_Z, 17: ctx.cfg.TOE_Z, 18: ctx.cfg.TOE_Z, 19: ctx.cfg.HEEL_Z, 20: ctx.cfg.TOE_Z, 21: ctx.cfg.TOE_Z, 22: ctx.cfg.HEEL_Z}
    ctx.DEFAULT_Z23 = {0: 1.68, 1: 1.70, 2: 1.70, 3: 1.66, 4: 1.66, 5: 1.45, 6: 1.45, 7: 1.15, 8: 1.15, 9: 0.90, 10: 0.90, 11: 0.95, 12: 0.95,
                   13: 0.50, 14: 0.50, 15: 0.08, 16: 0.08, 17: 0.03, 18: 0.03, 19: 0.04, 20: 0.03, 21: 0.03, 22: 0.04}

    # ---------------- (2) whole-body pose: RTMW (rtmlib, ONNX) with flip TTA; fallback = the pose backend of section 5 (17 joints, no feet)
    ctx.RTMW, ctx._RTMW_TRIED = None, False
    ctx.RTMW_FALLBACK_URL = 'https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip'

    ctx.BONE_DB = {}
    if ctx.cfg.BONE_DB_IN and Path(ctx.cfg.BONE_DB_IN).exists():
        ctx.BONE_DB = {u: BoneModel.from_json(ctx, d) for u, d in json.load(open(ctx.cfg.BONE_DB_IN)).get('players', {}).items()}
        print(f'v9: {len(ctx.BONE_DB)} bone model(s) loaded from {ctx.cfg.BONE_DB_IN}')

    ctx.decide_event_v8 = functools.partial(decide_event, ctx)

    ctx.MEMBERS = load_members(ctx) if (ctx.RUN_OFFSIDE and ctx.cfg.V9_EVENTS) else None
    ctx.TRACKS = load_tracks(ctx) if ctx.MEMBERS is not None else None
    if ctx.MEMBERS is not None:
        ctx.decide_event = functools.partial(decide_event_v9, ctx)
        print(f"v9 section 18: N-view temporal fit ±{ctx.cfg.T18_HALF} frames, bones over {ctx.cfg.BONE_WIN_S:g} s, pose {ctx.cfg.POSE_18}, level camera {ctx.cfg.LEVEL_CAMERA}"
              + ('' if ctx.TRACKS is not None else ' | fused_players.csv not found: anchors from the event velocity'))
    else:
        print('step 12: helper functions loaded (used by step 13); the old section 18 does not run in this pipeline')
