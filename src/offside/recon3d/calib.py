"""3D stage, section 2: Calib3D (own projection with lens distortion, rays, ground hits) and its verification.
Source: 3d-reconstruction.ipynb cell(s) 6, 7.
"""
from pathlib import Path
from scipy.spatial.transform import Rotation
import cv2
import json
import numpy as np
from .event import cam_file, xr
from .setup import check


class Calib3D:
    # world (m, Z up) -> camera: Xc = R X + t ;  R has det -1 (left-handed world), used exactly as saved.
    def __init__(self, K, dist, R, t, name='cam'):
        self.K = np.asarray(K, float); d = np.zeros(5); dd = np.asarray(dist, float).ravel(); d[:len(dd)] = dd
        self.dist = d; self.R = np.asarray(R, float); self.t = np.asarray(t, float).ravel(); self.name = name
        self.C = -self.R.T @ self.t
        self.fx, self.fy, self.cx, self.cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]

    @classmethod
    def from_json(cls, path):
        j = json.load(open(path)); o = cls(j['K'], j['dist'], j['R'], j['tvec'], j.get('cam', Path(path).stem)); o.meta = j; return o

    def distort_norm(self, xy):
        k1, k2, p1, p2, k3 = self.dist; x, y = xy[:, 0], xy[:, 1]; r2 = x*x + y*y
        rad = 1 + k1*r2 + k2*r2**2 + k3*r2**3
        return np.stack([x*rad + 2*p1*x*y + p2*(r2 + 2*x*x), y*rad + p1*(r2 + 2*y*y) + 2*p2*x*y], 1)

    def undistort_norm(self, uv, iters=40):
        uv = np.atleast_2d(np.asarray(uv, float))
        xd = np.stack([(uv[:, 0] - self.cx)/self.fx, (uv[:, 1] - self.cy)/self.fy], 1); x = xd.copy()
        k1, k2, p1, p2, k3 = self.dist
        for _ in range(iters):                       # fixed point: x = (x_d - tangential(x)) / radial(x)
            r2 = (x**2).sum(1); rad = 1 + k1*r2 + k2*r2**2 + k3*r2**3
            dx = 2*p1*x[:, 0]*x[:, 1] + p2*(r2 + 2*x[:, 0]**2); dy = p1*(r2 + 2*x[:, 1]**2) + 2*p2*x[:, 0]*x[:, 1]
            x = (xd - np.stack([dx, dy], 1)) / rad[:, None]
        return x

    def undistort(self, uv):                          # undistorted PIXEL coordinates (P = K)
        x = self.undistort_norm(uv); return np.stack([x[:, 0]*self.fx + self.cx, x[:, 1]*self.fy + self.cy], 1)

    def pixel_rays(self, uv):                         # -> origins (N,3), unit directions (N,3) in the world frame
        x = self.undistort_norm(uv); dc = np.c_[x, np.ones(len(x))]
        d = dc @ self.R                               # == (R^T d_c) for every row
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return np.tile(self.C, (len(d), 1)), d

    def project(self, Xw):                            # world (N,3) -> distorted pixels (N,2), depth z_cam (N,)
        Xc = np.atleast_2d(np.asarray(Xw, float)) @ self.R.T + self.t; z = Xc[:, 2]
        with np.errstate(divide='ignore', invalid='ignore'):
            xd = self.distort_norm(Xc[:, :2] / z[:, None])
        return np.stack([xd[:, 0]*self.fx + self.cx, xd[:, 1]*self.fy + self.cy], 1), z

    def ray_ground(self, uv, z0=0.0):                 # intersection of the pixel rays with the plane Z = z0
        o, d = self.pixel_rays(uv); s = (z0 - o[:, 2]) / d[:, 2]; return o + s[:, None]*d

    def perturbed(self, rng, sig_c, sig_rot_deg):     # noisy copy: centre shift + small rotation in the camera frame
        C2 = self.C + rng.normal(0, sig_c, 3)
        Rd = Rotation.from_rotvec(np.deg2rad(rng.normal(0, sig_rot_deg, 3))).as_matrix()
        R2 = Rd @ self.R; return Calib3D(self.K, self.dist, R2, -R2 @ C2, self.name + '*')


def pad_to(ctx, im):                                   # bottom/right padding only -> pixel coordinates (and the calibration) stay valid
    return im if im.shape[:2] == (ctx.H, ctx.W) else cv2.copyMakeBorder(im, 0, ctx.H - im.shape[0], 0, ctx.W - im.shape[1], cv2.BORDER_REPLICATE)


def load_pair_calibrations(ctx):
    """Notebook cell 6."""

    D = Path(ctx.cfg.DATASET_DIR)
    if ctx.RUN_GK:
        ctx.cal5 = Calib3D.from_json(D / f'calib3d_{ctx.NA}.json'); ctx.cal6 = Calib3D.from_json(D / f'calib3d_{ctx.NB}.json')   # cal5/img5 = first camera of CAM_PAIR, cal6/img6 = second
        F5, F6 = cam_file(ctx, D, ctx.NA, ctx.cfg.CAM_A_FILE), cam_file(ctx, D, ctx.NB, ctx.cfg.CAM_B_FILE); print('frames:', F5.name, F6.name)
        ctx.img5 = cv2.imread(str(F5)); ctx.img6 = cv2.imread(str(F6))
        if ctx.img5 is None or ctx.img6 is None: raise FileNotFoundError('could not read the two frames')
        for cal_, im_, nm_ in ((ctx.cal5, ctx.img5, ctx.NA), (ctx.cal6, ctx.img6, ctx.NB)):
            cw_, ch_ = cal_.meta['image_size']; h_, w_ = im_.shape[:2]
            if [cw_, ch_] == [w_, h_]: continue
            msg_ = f'{nm_}: frame is {w_}x{h_} but the calibration says {cw_}x{ch_}'
            if ctx.cfg.SIZE_MISMATCH == 'error' or abs(cw_ - w_) > 16 or abs(ch_ - h_) > 16: raise AssertionError('image size mismatch with calibration: ' + msg_)
            if ctx.cfg.SIZE_MISMATCH == 'recentre':      # these calibrations put the principal point at the image centre, so move it to the centre of the real frame
                cal_.K[0, 2], cal_.K[1, 2] = w_/2, h_/2; cal_.cx, cal_.cy = w_/2, h_/2; cal_.meta['P'] = (cal_.K @ np.c_[cal_.R, cal_.t]).tolist()
                print(f'WARNING {msg_} -> principal point moved to ({w_/2:g}, {h_/2:g}). Check the calibration overlay (section 2); use cfg.SIZE_MISMATCH="keep" if the lines are then off by ~4 px.')
            else: print(f'WARNING {msg_} -> calibration kept unchanged')
            cal_.meta['image_size'] = [w_, h_]
        ctx.H, ctx.W = max(ctx.img5.shape[0], ctx.img6.shape[0]), max(ctx.img5.shape[1], ctx.img6.shape[1])
    if ctx.RUN_GK:
        ctx.img5, ctx.img6 = pad_to(ctx, ctx.img5), pad_to(ctx, ctx.img6)
        print('images', ctx.img5.shape, ctx.img6.shape, '(the smaller frame is padded at the bottom/right; the calibration sizes match the original frames)')


def verify_calibrations(ctx):
    """Notebook cell 7."""
    if ctx.RUN_GK:
        print('=== calibration verification ===')
        for c in (ctx.cal5, ctx.cal6):
            Rm = c.R; Pm = np.array(c.meta['P'])
            det = np.linalg.det(Rm); orth = np.abs(Rm @ Rm.T - np.eye(3)).max()
            dC = np.linalg.norm(c.C - np.array(c.meta['camera_center_m']))
            Pk = c.K @ np.c_[Rm, c.t]; dP = np.abs(Pm - Pk).max() / np.abs(Pm).max()
            print(f'{c.name}: det(R)={det:+.6f}  |RR^T-I|max={orth:.2e}  |C-camera_center_m|={dC:.4f} m  C={np.round(c.C,2)}  rel|P-K[R|t]|={dP:.2e}')
            check(ctx, f'{c.name} det(R)=-1', abs(det + 1) < 1e-6); check(ctx, f'{c.name} R orthonormal', orth < 1e-6)
            check(ctx, f'{c.name} centre = -R^T t matches json', dC < 0.05, f'{dC:.4f} m'); check(ctx, f'{c.name} P = K[R|t]', dP < 1e-5, f'{dP:.1e}')

        # ---- unit tests: undistort vs OpenCV, projection vs OpenCV, round trip pixel -> ray -> ground -> pixel
        rng = np.random.default_rng(ctx.cfg.SEED)
        for c in (ctx.cal5, ctx.cal6):
            uv = np.c_[rng.uniform(0, ctx.W, 500), rng.uniform(0, ctx.H, 500)]
            ref = cv2.undistortPoints(uv.reshape(-1, 1, 2), c.K, c.dist, P=c.K).reshape(-1, 2)
            e_und = np.abs(c.undistort(uv) - ref).max()
            Xw = rng.uniform([xr(ctx, 0, 30)[0], 0, 0], [xr(ctx, 0, 30)[1], 68, 3], (200, 3)); uvp, z = c.project(Xw)
            uv_cv, _ = cv2.projectPoints((Xw @ c.R.T + c.t).reshape(-1, 1, 3), np.zeros(3), np.zeros(3), c.K, c.dist)
            e_proj = np.abs(uvp - uv_cv.reshape(-1, 2)).max()
            g = c.ray_ground(uv); back, _ = c.project(g); e_rt = np.abs(back - uv).max()
            check(ctx, f'{c.name} undistort == cv2.undistortPoints', e_und < ctx.cfg.TOL_ROUNDTRIP_PX, f'{e_und:.2e} px')
            check(ctx, f'{c.name} project == cv2.projectPoints(Xc, rvec=0)', e_proj < ctx.cfg.TOL_ROUNDTRIP_PX, f'{e_proj:.2e} px')
            check(ctx, f'{c.name} round trip pixel->ray->ground->pixel < {ctx.cfg.TOL_ROUNDTRIP_PX} px', e_rt < ctx.cfg.TOL_ROUNDTRIP_PX, f'{e_rt:.2e} px')
