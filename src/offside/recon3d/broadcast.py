"""3D stage, section 17: broadcast clip (real camera -> 3D at the same viewpoint -> flight to the offside line).
Source: 3d-reconstruction.ipynb cell(s) 47.
"""
from pathlib import Path
from scipy.spatial.transform import Rotation as _Rot
from scipy.spatial.transform import Slerp as _Slerp
import cv2
import numpy as np
import os
import shutil as _sh
import subprocess as _sp
import time as _time
from .event import _find_video
from .mesh import unit
from .wall import scene_mesh


def _look_at(eye, target):
    """camera rotation (rows = camera x right, y down, z forward) with det -1 like the calibrations (image not mirrored)"""
    z = unit(np.asarray(target, float) - eye); down = np.array([0, 0, -1.0]); y = unit(down - np.dot(down, z)*z); x = np.cross(z, y)
    return np.stack([x, y, z])


def _pitch_texture(ctx, ppm=20, margin=12.0):
    """top view of the pitch (grass stripes + lines), ppm pixels per metre, margin metres around"""
    L, Wd = ctx.cfg.PITCH_L, ctx.cfg.PITCH_W; w, h = int((L + 2*margin)*ppm), int((Wd + 2*margin)*ppm)
    tex = np.zeros((h, w, 3), np.uint8); xs = (np.arange(w)/ppm - margin)
    stripe = ((np.floor(xs/(L/16)) % 2) == 0)
    tex[:] = (38, 118, 52); tex[:, stripe] = (44, 132, 58)                     # BGR grass, two greens
    out = np.zeros((h, w), bool); X_, Y_ = np.meshgrid(xs, np.arange(h)/ppm - margin)
    out = (X_ < -0.5) | (X_ > L + 0.5) | (Y_ < -0.5) | (Y_ > Wd + 0.5); tex[out] = (34, 98, 44)
    P_ = lambda x, y: (int(round((x + margin)*ppm)), int(round((y + margin)*ppm))); lw = max(2, int(0.12*ppm)); white = (235, 240, 240)
    def seg(a, b): cv2.line(tex, P_(*a), P_(*b), white, lw, cv2.LINE_AA)
    for a, b in (((0, 0), (L, 0)), ((L, 0), (L, Wd)), ((L, Wd), (0, Wd)), ((0, Wd), (0, 0)), ((L/2, 0), (L/2, Wd))): seg(a, b)
    cv2.circle(tex, P_(L/2, Wd/2), int(9.15*ppm), white, lw, cv2.LINE_AA); cv2.circle(tex, P_(L/2, Wd/2), lw, white, -1)
    for x0, sg in ((0.0, 1), (L, -1)):
        for dpt, half in ((16.5, 20.16), (5.5, 9.16)):
            seg((x0, Wd/2 - half), (x0 + sg*dpt, Wd/2 - half)); seg((x0 + sg*dpt, Wd/2 - half), (x0 + sg*dpt, Wd/2 + half)); seg((x0 + sg*dpt, Wd/2 + half), (x0, Wd/2 + half))
        cv2.circle(tex, P_(x0 + sg*11, Wd/2), lw, white, -1); a_ = np.degrees(np.arccos(5.5/9.15))
        cv2.ellipse(tex, P_(x0 + sg*11, Wd/2), (int(9.15*ppm), int(9.15*ppm)), 0 if sg > 0 else 180, -a_, a_, white, lw, cv2.LINE_AA)
    return tex, ppm, margin


class _VCam:
    """pinhole camera (+ radial k1 for the real camera) rendering at W x H"""
    def __init__(self, R, C, f, cx, cy, W, H, k1=0.0): self.R, self.C, self.f, self.cx, self.cy, self.W, self.H, self.k1 = np.asarray(R, float), np.asarray(C, float), float(f), float(cx), float(cy), W, H, float(k1)
    def project(self, X):
        Xc = (np.asarray(X, float) - self.C) @ self.R.T; z = Xc[:, 2]; zz = np.where(np.abs(z) < 1e-6, 1e-6, z); x = Xc[:, :2]/zz[:, None]
        if self.k1: x = x*(1 + self.k1*(x**2).sum(1, keepdims=True))
        return np.c_[self.f*x[:, 0] + self.cx, self.f*x[:, 1] + self.cy], z


def _cam_from_calib(cal, imshape, W, H):
    sx, sy = W/imshape[1], H/imshape[0]
    return _VCam(cal.R, cal.C, cal.fx*sx, cal.cx*sx, cal.cy*sy, W, H, k1=float(cal.dist[0])), (sx + sy)/2


def _render_background(cam, TEX):
    """synthetic stadium: sky gradient, pitch texture by casting every pixel's ray on the ground (lens distortion ignored here)"""
    tex, ppm, mg = TEX; W, H = cam.W, cam.H; uu, vv = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    dc = np.stack([(uu - cam.cx)/cam.f, (vv - cam.cy)/cam.f, np.ones_like(uu)], -1); d = dc @ cam.R           # world directions
    img = np.zeros((H, W, 3), np.uint8); t_ = np.linspace(0, 1, H)[:, None, None]
    img[:] = (np.array([150, 120, 95])*(1 - t_) + np.array([95, 80, 70])*t_).astype(np.uint8)                   # stands / sky (BGR)
    g = d[..., 2] < -1e-4; s = np.where(g, -cam.C[2]/np.where(g, d[..., 2], -1), 0)
    gx, gy = cam.C[0] + s*d[..., 0], cam.C[1] + s*d[..., 1]
    tx, ty = ((gx + mg)*ppm).astype(np.float32), ((gy + mg)*ppm).astype(np.float32)
    ground = cv2.remap(tex, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(60, 75, 70))
    img[g] = ground[g]; far = g & (s > 400); img[far] = (95, 80, 70)
    return img


def _scene_tris(ctx, players):
    """all body triangles: (vertices (N,3,3), BGR colours (N,3), owner index)"""
    T, C, O = [], [], []
    for k, r in enumerate(players):
        if r.get('mesh_mhmr') is not None:
            V, F, fc = scene_mesh(ctx, r); col = np.array([[int(v) for v in c_[4:-1].split(',')] for c_ in fc], float)[:, ::-1]
            T.append(np.asarray(V, float)[np.asarray(F)]); C.append(col); O.append(np.full(len(F), k))
        else:
            for n, c, V, F in r['parts']:
                T.append(np.asarray(V, float)[np.asarray(F)]); C.append(np.tile(np.array(c, float)[::-1], (len(F), 1))); O.append(np.full(len(F), k))
    return np.concatenate(T), np.concatenate(C), np.concatenate(O)


def _draw_tris(img, cam, T, C, light=np.array([0.35, -0.45, 0.82])):
    """painter's algorithm, two-sided Lambert shading, 4x subpixel"""
    if len(T) == 0: return img
    P = T.reshape(-1, 3); uv, z = cam.project(P); uv, z = uv.reshape(-1, 3, 2), z.reshape(-1, 3)
    ok = (z > 0.3).all(1) & (np.abs(uv) < 4*max(cam.W, cam.H)).all((1, 2))
    if not ok.any(): return img
    T, C, uv, z = T[ok], C[ok], uv[ok], z[ok]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    sh = 0.50 + 0.50*np.abs(n @ unit(light)); col = np.clip(C*sh[:, None], 0, 255).astype(np.uint8)
    order = np.argsort(-z.mean(1)); pts = np.round(uv*4).astype(np.int32)
    for i in order: cv2.fillConvexPoly(img, pts[i], tuple(int(v) for v in col[i]), cv2.LINE_AA, 2)
    return img


def _clip_near(P, cam, znear=0.3):
    """3D polygon clipped against the camera's near plane (Sutherland-Hodgman)"""
    z = (P - cam.C) @ cam.R[2]; out = []
    for k in range(len(P)):
        a, b, za, zb = P[k], P[(k + 1) % len(P)], z[k], z[(k + 1) % len(P)]
        if za > znear: out.append(a)
        if (za > znear) != (zb > znear): out.append(a + (b - a)*(znear - za)/(zb - za))
    return np.array(out)


def _poly(img, cam, P, col, alpha=None, lw=0):
    P = np.asarray(P, float)
    if lw:                                                            # polyline: keep the points in front of the camera
        z = (P - cam.C) @ cam.R[2]; P = P[z > 0.3]
        if len(P) < 2: return img
        uv, _ = cam.project(P); q = np.round(np.c_[np.clip(uv[:, 0], -3*cam.W, 4*cam.W), np.clip(uv[:, 1], -3*cam.H, 4*cam.H)]*4).astype(np.int32)
        cv2.polylines(img, [q], False, col, lw, cv2.LINE_AA, 2); return img
    P = _clip_near(P, cam)                                            # filled polygon: clipped at the near plane, outline densified
    if len(P) < 3: return img
    P = np.vstack([np.linspace(P[k], P[(k + 1) % len(P)], 24, endpoint=False) for k in range(len(P))])
    uv, _ = cam.project(P); uv = np.c_[np.clip(uv[:, 0], -3*cam.W, 4*cam.W), np.clip(uv[:, 1], -3*cam.H, 4*cam.H)]
    q = np.round(uv*4).astype(np.int32)
    ov = img.copy(); cv2.fillPoly(ov, [q], col, cv2.LINE_AA, 2); return cv2.addWeighted(ov, alpha, img, 1 - alpha, 0)


def _goals(ctx, img, cam):
    for x0 in (0.0, ctx.cfg.PITCH_L):
        y0, y1, h = ctx.cfg.PITCH_W/2 - ctx.cfg.GOAL_HALF, ctx.cfg.PITCH_W/2 + ctx.cfg.GOAL_HALF, ctx.cfg.GOAL_H
        img = _poly(img, cam, [[x0, y0, 0], [x0, y0, h], [x0, y1, h], [x0, y1, 0]], (245, 245, 245), lw=3)
    return img


def render_frame(ctx, cam, players, TRI, wall, bg, a_overlay=1.0, show_markers=False, caption=None, labels=False):
    """one frame: background (real or synthetic) + bodies behind the wall, the wall, bodies in front, markers, labels"""
    L = wall['line']; x = L['x']; T, C, O = TRI
    side = np.sign(cam.C[0] - x); foot_x = np.array([r['foot'][0] for r in players])
    behind = np.sign(foot_x[O] - x) != side
    img = bg.copy(); lay = bg.copy()
    lay = _draw_tris(lay, cam, T[behind], C[behind]); lay = _goals(ctx, lay, cam)
    y0, y1 = wall['_y']; Hw = ctx.cfg.WALL_HEIGHT; colw = tuple(int(c) for c in ctx.cfg.WALL_BGR)
    lay = _poly(lay, cam, [[x, y0, 0.01], [x, y1, 0.01], [x, y1, Hw], [x, y0, Hw]], colw, alpha=0.38)
    for e in ([[x, y0, 0.01], [x, y1, 0.01]], [[x, y0, Hw], [x, y1, Hw]], [[x, y0, 0.01], [x, y0, Hw]], [[x, y1, 0.01], [x, y1, Hw]]):
        lay = _poly(lay, cam, np.linspace(e[0], e[1], 30), colw, lw=3)
    lay = _draw_tris(lay, cam, T[~behind], C[~behind])
    img = cv2.addWeighted(lay, a_overlay, img, 1 - a_overlay, 0) if a_overlay < 1 else lay
    if show_markers:
        for d, c_ in ((L, colw), (wall.get('receiver'), (40, 40, 230))):
            if d is None: continue
            uv, z = cam.project(np.array([d.get('point_shown', d['point'])]))
            if z[0] > 0.3:
                p = tuple(int(v) for v in uv[0]); cv2.circle(img, p, 9, (255, 255, 255), 3, cv2.LINE_AA); cv2.circle(img, p, 9, c_, -1, cv2.LINE_AA)
    if labels:
        placed = []
        for r in players:
            u_ = wall['_rid2uid'].get(id(r))
            if u_ is None or u_ not in wall['_key_uids']: continue
            top = np.r_[r['foot'][:2], np.nanmax(r['X_draw'][:, 2]) + 0.45]; uv, z = cam.project(top[None])
            if z[0] > 0.3:
                t_ = f"#{u_}"; (tw, th), _ = cv2.getTextSize(t_, cv2.FONT_HERSHEY_DUPLEX, 0.8, 2); p = [int(uv[0, 0] - tw/2), int(uv[0, 1])]
                while any(abs(p[0] - q[0]) < tw + 14 and abs(p[1] - q[1]) < th + 14 for q in placed): p[1] -= th + 16      # tags never overlap
                placed.append(tuple(p)); p = tuple(p)
                cv2.rectangle(img, (p[0] - 6, p[1] - th - 6), (p[0] + tw + 6, p[1] + 6), (30, 30, 30), -1); cv2.putText(img, t_, p, cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    if caption:
        H_, W_ = img.shape[:2]; bar = img[H_ - 70:H_].copy(); bar[:] = (25, 25, 25)
        img[H_ - 70:H_] = cv2.addWeighted(bar, 0.85, img[H_ - 70:H_], 0.15, 0)
        cv2.putText(img, caption, (24, H_ - 26), cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def _ease(t): t = float(np.clip(t, 0, 1)); return t*t*(3 - 2*t)


def broadcast_clip(ctx, players, wall, ev, cal, frame_img, cam_id, vf, out_path):
    W, H = ctx.cfg.BROADCAST_SIZE; fps = ctx.cfg.BROADCAST_FPS; t0 = _time.time()
    real_cam, _ = _cam_from_calib(cal, frame_img.shape, W, H)
    TEX = _pitch_texture(ctx); TRI = _scene_tris(ctx, players)
    L = wall['line']; x = L['x']; s = int(ev['direction'])
    yk = [p[1] for p in (L.get('point_shown', L['point']), (wall.get('receiver') or {}).get('point_shown', (wall.get('receiver') or {}).get('point'))) if p is not None]
    yc = float(np.mean(yk)); ys = [r['foot'][1] for r in players] + yk
    wall['_y'] = (max(-1.0, min(ys) - ctx.cfg.WALL_Y_PAD), min(ctx.cfg.PITCH_W + 1.0, max(ys) + ctx.cfg.WALL_Y_PAD))
    # the line view: level with the line, on the real camera's side of the pitch, slightly behind it (towards the defenders' goal) so the wall shows as a plane
    sideY = 1.0 if real_cam.C[1] > ctx.cfg.PITCH_W/2 else -1.0
    eye = np.array([x + s*ctx.cfg.BROADCAST_LINE_OFFSET_X, yc + sideY*ctx.cfg.BROADCAST_LINE_DIST, ctx.cfg.BROADCAST_LINE_HEIGHT]); tgt = np.array([x, yc, 0.9])
    R1 = _look_at(eye, tgt); f1 = (W/2)/np.tan(np.radians(ctx.cfg.BROADCAST_LINE_FOV/2))
    slerp = _Slerp([0, 1], _Rot.from_matrix([real_cam.R @ ctx._D, R1 @ ctx._D]))
    frames = []
    # 1) real video up to the event frame
    v = _find_video(ctx, cam_id); n_real = int(ctx.cfg.BROADCAST_REAL_S*fps)
    if v is not None and n_real > 0:
        cap = cv2.VideoCapture(str(v)); cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, vf - n_real + 1))
        for _ in range(n_real):
            ok, im = cap.read()
            if not ok: break
            frames.append(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA))
        cap.release()
    real = cv2.resize(frame_img, (W, H), interpolation=cv2.INTER_AREA)
    frames += [real]*int(0.4*fps)                                                     # freeze
    # 2) 3D fades in over the real frame (same camera, with its lens distortion), then the real picture fades to the synthetic pitch
    synth0 = _render_background(_VCam(real_cam.R, real_cam.C, real_cam.f, real_cam.cx, real_cam.cy, W, H), TEX)
    full_synth = render_frame(ctx, real_cam, players, TRI, wall, synth0, show_markers=False)
    n_in = int(ctx.cfg.BROADCAST_FADE_S*fps)
    for k in range(n_in): frames.append(render_frame(ctx, real_cam, players, TRI, wall, real, a_overlay=_ease((k + 1)/n_in)))
    over_real = frames[-1]
    for k in range(int(0.6*fps)): a_ = _ease((k + 1)/(0.6*fps)); frames.append(cv2.addWeighted(full_synth, a_, over_real, 1 - a_, 0))
    # 3) fly to the line view (eased; position with a small arc up; focal length interpolated in log; distortion fades out)
    n_fly = int(ctx.cfg.BROADCAST_FLY_S*fps)
    for k in range(1, n_fly + 1):
        t = _ease(k/n_fly); R_ = slerp([t]).as_matrix()[0] @ ctx._D
        C_ = (1 - t)*real_cam.C + t*eye + np.array([0, 0, ctx.cfg.BROADCAST_ARC_M*np.sin(np.pi*t)])
        f_ = np.exp((1 - t)*np.log(real_cam.f) + t*np.log(f1)); cx_ = (1 - t)*real_cam.cx + t*W/2; cy_ = (1 - t)*real_cam.cy + t*H/2
        cam = _VCam(R_, C_, f_, cx_, cy_, W, H, k1=(1 - t)*real_cam.k1)
        frames.append(render_frame(ctx, cam, players, TRI, wall, _render_background(cam, TEX), show_markers=t > 0.7))
    # 4) hold on the line view with the deciding parts, labels and the decision
    cam = _VCam(R1, eye, f1, W/2, H/2, W, H); bg1 = _render_background(cam, TEX)
    rec = wall.get('receiver'); dec = wall.get('decision')
    cap_ = (f"Line: #{L['uid']} {L['part'].replace('_', ' ')}" if L.get('uid') is not None else f"Line: {L['source']}") + \
           (f"   |   #{rec['uid']} {rec['part'].replace('_', ' ')}: {wall['margin_m']:+.2f} m   ->   {dec}" if rec is not None and dec else '')
    hold = render_frame(ctx, cam, players, TRI, wall, bg1, show_markers=True, caption=cap_, labels=True)
    frames += [hold]*int(ctx.cfg.BROADCAST_HOLD_S*fps)
    # write: mp4v, then H.264 with ffmpeg when available (plays in the browser / notebook)
    tmp = str(out_path) + '.tmp.mp4'; vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
    for f in frames: vw.write(f)
    vw.release()
    if _sh.which('ffmpeg'):
        r_ = _sp.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', tmp, '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-preset', 'veryfast', str(out_path)])
        if r_.returncode == 0: os.remove(tmp)
        else: os.replace(tmp, out_path)
    else: os.replace(tmp, out_path)
    for name, im in (('start_3d', over_real), ('line_view', hold)): cv2.imwrite(str(Path(out_path).with_name(Path(out_path).stem + f'_{name}.jpg')), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"broadcast clip: {len(frames)} frames ({len(frames)/fps:.1f} s, {W}x{H}) in {_time.time() - t0:.0f} s -> {out_path}")
    return frames


def broadcast(ctx):
    """Notebook cell 47."""

    ctx._D = np.diag([1.0, 1.0, -1.0])        # calibrations: R has det -1 (left-handed pitch frame); R @ _D is a proper rotation

    if ctx.RUN_GK and ctx.cfg.RECONSTRUCT_ALL and ctx.cfg.EVENT_MODE and ctx.EVENT is not None and ctx.WALL is not None and ctx.cfg.BROADCAST_CLIP:
        _bc = ctx.cfg.BROADCAST_CAM or ctx.CAM_A; _cal, _img = (ctx.cal5, ctx.img5) if _bc == ctx.CAM_A else (ctx.cal6, ctx.img6)
        ctx.WALL['_rid2uid'] = {id(m['r']): u for u, m in ctx.WALL['_match'].items() if m['r'] is not None}
        ctx.WALL['_key_uids'] = {str(ctx.WALL['line'].get('uid')), str((ctx.WALL.get('receiver') or {}).get('uid'))}
        _out = ctx.OUT / f"event_{ctx.EVENT['id']}_broadcast_cam{_bc}.mp4"
        try:
            broadcast_clip(ctx, ctx.OK, ctx.WALL, ctx.EVENT, _cal, _img, _bc, ctx.EVENT_VF[_bc], _out)
            from ..common.plotting import show_video; show_video(str(_out), embed=True, width=960)
        except Exception as e:
            import traceback; traceback.print_exc(); print(f'broadcast clip failed ({type(e).__name__}: {e})')
