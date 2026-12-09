"""Step 1 3D calibration: tolerant calib3d_camX.json loader, Calib3D camera, checks (STEP 08-09).
Source: detection-tracking-fusion2d.ipynb cell(s) 10, 11.
"""
import cv2
import json
import numpy as np
import re


# ╔══════════════════════════════════════════════════════════════════╗
# ║  STEP 08  ·  3D CALIBRATION: LOADER + GEOMETRY                   ║
# ╚══════════════════════════════════════════════════════════════════╝

def _norm(k):
    return re.sub(r"[^a-z0-9]", "", str(k).lower())


def _find(obj, names):
    """Depth-first search for the first key whose normalised name is in `names`."""
    names = {_norm(n) for n in names}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if _norm(k) in names and not isinstance(v, str):
                return v
        for v in obj.values():
            r = _find(v, names)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _find(v, names)
            if r is not None:
                return r
    return None


def _as_mat(x, shape):
    a = np.array(x, dtype=np.float64)
    if a.size == int(np.prod(shape)):
        return a.reshape(shape)
    raise ValueError(f"cannot reshape array of size {a.size} to {shape}")


class Calib3D:
    """Pinhole camera with optional lens distortion, in OpenCV convention (x_cam = R·X + t)."""

    def __init__(self, cam_id, K, R, t, dist=None, size=None, up_axis=2):
        self.cam_id = cam_id
        self.K = np.asarray(K, np.float64)
        self.R = np.asarray(R, np.float64)
        self.t = np.asarray(t, np.float64).reshape(3)
        self.dist = np.zeros(5) if dist is None else np.asarray(dist, np.float64).ravel()
        self.size = size                       # (w, h) the calibration refers to, if known
        self.up = up_axis
        self.C = -self.R.T @ self.t            # camera centre in world coords

    # -- resolution handling
    def rescale(self, w, h):
        if self.size is None or tuple(self.size) == (w, h):
            return
        sx, sy = w / self.size[0], h / self.size[1]
        if abs(sx - 1) < 0.02 and abs(sy - 1) < 0.02:
            # e.g. calibrated on 1920×1088 (16-aligned padded frame) but video is 1920×1080:
            # pixel coordinates are identical (padding), so do NOT rescale K.
            print(f"    cam{self.cam_id}: calib size {self.size} vs video {(w, h)} → treated as padding, K unchanged")
            return
        print(f"    cam{self.cam_id}: rescaling K from {self.size} to {(w, h)}")
        self.K = self.K.copy()
        self.K[0] *= sx
        self.K[1] *= sy
        self.size = (w, h)

    def _undistort_normalised(self, pts):
        """Pixels (raw, distorted) → ideal normalised coords. Own fixed-point iteration (k1,k2,p1,p2,k3) —
        independent of OpenCV version quirks and accurate to ~1e-12 even for f≈4800 px, k1≈0.27."""
        xd = (pts[:, 0] - self.K[0, 2]) / self.K[0, 0]
        yd = (pts[:, 1] - self.K[1, 2]) / self.K[1, 1]
        dd = np.zeros(5); dd[:min(5, len(self.dist))] = self.dist[:5]
        k1, k2, p1, p2, k3 = dd
        x, y = xd.copy(), yd.copy()
        for _ in range(100):
            r2 = x * x + y * y
            rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
            dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
            dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
            xn, yn = (xd - dx) / rad, (yd - dy) / rad
            if max(np.abs(xn - x).max(), np.abs(yn - y).max()) < 1e-13:
                x, y = xn, yn
                break
            x, y = xn, yn
        return np.stack([x, y], axis=1)

    # -- pixels → world rays
    def pixel_rays(self, pts_px):
        """Returns (origin (3,), unit directions (N,3)) in world coords. Distortion is removed."""
        pts = np.asarray(pts_px, np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return self.C, np.zeros((0, 3))
        und = self._undistort_normalised(pts)
        d_cam = np.concatenate([und, np.ones((len(und), 1))], axis=1)
        d_w = d_cam @ self.R                                               # = (Rᵀ d)ᵀ
        d_w /= np.linalg.norm(d_w, axis=1, keepdims=True)
        return self.C, d_w

    def pixel_to_plane(self, pts_px, height=0.0):
        """Intersect pixel rays with the plane  world[up] == height.  Returns XYZ (N,3), valid (N,)"""
        o, d = self.pixel_rays(pts_px)
        if len(d) == 0:
            return np.zeros((0, 3)), np.zeros(0, bool)
        dz = d[:, self.up]
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = (height - o[self.up]) / dz
        xyz = o[None, :] + lam[:, None] * d
        valid = np.isfinite(lam) & (lam > 0)
        return xyz, valid

    # -- world → pixels (for debugging / reprojection checks)
    def project(self, xyz):
        """World → RAW (distorted) pixels. Works for det(R) = -1 (left-handed world) too."""
        Xc = np.asarray(xyz, np.float64).reshape(-1, 3) @ self.R.T + self.t
        px, _ = cv2.projectPoints(Xc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.dist)
        return px.reshape(-1, 2)

    @property
    def ground_axes(self):
        return [a for a in range(3) if a != self.up]


def load_calib3d(path, cam_id, convention="world_to_cam", up_axis=2):
    """Parse a calib3d_camX.json. Tolerant to key names / nesting / flat or nested matrices."""
    raw = json.load(open(path))

    # ── intrinsics ───────────────────────────────────────────
    K = _find(raw, ["K", "intrinsic", "intrinsics", "intrinsic_matrix", "camera_matrix", "cameraMatrix", "mtx"])
    if isinstance(K, dict):                      # {"fx":..,"fy":..,"cx":..,"cy":..}
        raw_k = K
        K = None
    else:
        raw_k = raw
    if K is not None:
        K = _as_mat(K, (3, 3))
    else:
        fx = _find(raw_k, ["fx", "focal_x", "f_x"]); fy = _find(raw_k, ["fy", "focal_y", "f_y"])
        f  = _find(raw_k, ["f", "focal", "focal_length"])
        cx = _find(raw_k, ["cx", "ppx", "principal_x", "c_x"]); cy = _find(raw_k, ["cy", "ppy", "principal_y", "c_y"])
        if fx is None and f is not None:
            fx = fy = f
        if fx is not None and cx is not None:
            K = np.array([[fx, 0, cx], [0, fy if fy is not None else fx, cy], [0, 0, 1]], np.float64)

    # ── extrinsics ───────────────────────────────────────────
    R = _find(raw, ["R", "rotation", "rotation_matrix", "rot", "R_matrix"])
    rv = _find(raw, ["rvec", "rvecs", "rodrigues", "rotation_vector"])
    t = _find(raw, ["t", "T", "tvec", "tvecs", "translation", "translation_vector"])
    E = _find(raw, ["extrinsic", "extrinsics", "extrinsic_matrix", "RT", "pose"])
    P = _find(raw, ["P", "projection", "projection_matrix", "proj_matrix"])

    if R is not None:
        R = np.array(R, np.float64)
        R = R.reshape(3, 3) if R.size == 9 else cv2.Rodrigues(R.reshape(3, 1))[0]
    elif rv is not None:
        R = cv2.Rodrigues(np.array(rv, np.float64).reshape(3, 1))[0]
    if t is not None:
        t = np.array(t, np.float64).reshape(3)
    if (R is None or t is None) and E is not None:
        E = np.array(E, np.float64)
        E = E.reshape(4, 4) if E.size == 16 else E.reshape(3, 4)
        R, t = E[:3, :3], E[:3, 3]
    if (K is None or R is None or t is None) and P is not None:
        P = _as_mat(P, (3, 4))
        K_p, R_p, c_h, *_ = cv2.decomposeProjectionMatrix(P)
        K_p = K_p / K_p[2, 2]
        C_p = (c_h[:3] / c_h[3]).ravel()
        K = K if K is not None else K_p
        if R is None or t is None:
            R, t = R_p, -R_p @ C_p
        convention = "world_to_cam"            # P is always world→image

    if K is None or R is None or t is None:
        raise KeyError(f"{path}: could not find K / R / t. Top-level keys = {list(raw.keys()) if isinstance(raw, dict) else type(raw)}")

    if convention == "cam_to_world":           # given R,t describe the camera pose in the world
        C_w = t.copy()
        R = R.T
        t = -R @ C_w

    # ── distortion ───────────────────────────────────────────
    dist = _find(raw, ["dist", "distortion", "dist_coeffs", "distCoeffs", "distortion_coefficients", "dist_coefs"])
    if dist is None:
        ks = [_find(raw, [n]) for n in ("k1", "k2", "p1", "p2", "k3")]
        dist = [v if v is not None else 0.0 for v in ks]
    dist = np.array(dist, np.float64).ravel()

    # ── calibration image size (optional) ────────────────────
    w = _find(raw, ["width", "image_width", "img_width", "w"]); h = _find(raw, ["height", "image_height", "img_height", "h"])
    size = (int(w), int(h)) if (w and h) else None
    sz = _find(raw, ["image_size", "imageSize", "resolution", "size"])
    if size is None and sz is not None and len(sz) == 2:
        size = (int(sz[0]), int(sz[1]))

    cal = Calib3D(cam_id, K, R, t, dist, size, up_axis)
    cc = _find(raw, ["camera_center_m", "camera_center", "center", "C"])
    cal.ref_center = np.array(cc, np.float64).ravel() if cc is not None and np.size(cc) == 3 else None
    return cal


def validate_calib(ctx, calib, W, H):
    """Sanity checks that catch the usual convention mistakes. Prints warnings."""
    up = calib.up
    ok = True
    print(f"  cam{calib.cam_id}: centre={np.round(calib.C, 2).tolist()}  "
          f"height(up-axis)={calib.C[up] * ctx.WORLD_TO_METERS:.1f} m  "
          f"f≈{calib.K[0,0]:.0f}px  dist={np.round(calib.dist, 3).tolist()}")
    if calib.C[up] <= 0:
        print("    ⚠ camera centre is below/at the ground plane → wrong CALIB_CONVENTION or WORLD_UP_AXIS?")
        ok = False
    print(f"    det(R) = {np.linalg.det(calib.R):+.0f}  ({'left-handed world, handled' if np.linalg.det(calib.R) < 0 else 'right-handed'})")
    if getattr(calib, "ref_center", None) is not None:
        e = np.linalg.norm(calib.C - calib.ref_center)
        print(f"    centre vs camera_center_m in file: Δ={e:.3f} m  {'✓' if e < 0.5 else '⚠ MISMATCH → check CALIB_CONVENTION'}")
    probe = np.array([[W / 2, H / 2], [W / 2, H * 0.9]])
    xyz, valid = calib.pixel_to_plane(probe)
    if not valid.all():
        print("    ⚠ image centre / lower image ray does not hit the ground in front of the camera "
              "→ check CALIB_CONVENTION / WORLD_UP_AXIS")
        ok = False
    else:
        print(f"    image-centre ground hit: {np.round(xyz[0], 1).tolist()}")
    # round-trip: project(pixel_to_plane(p)) == p
    err = np.abs(calib.project(xyz[valid]) - probe[valid]).max() if valid.any() else np.nan
    print(f"    round-trip error: {err:.4f}px")
    return ok


def load_calibrations(ctx):
    """Notebook cell 11."""
    # ╔══════════════════════════════════════════════════════════════════╗
    # ║  STEP 09  ·  LOAD 3D CALIBRATIONS                                ║
    # ╚══════════════════════════════════════════════════════════════════╝

    ctx.calibs = {}
    for cid, name in ctx.CALIB_NAMES.items():
        p = ctx.DATASET_DIR / name
        if not p.exists():
            print(f"⚠ cam{cid}: calibration missing → world coordinates will be NaN")
            continue
        c = load_calib3d(p, cid, ctx.CALIB_CONVENTION, ctx.WORLD_UP_AXIS)
        if cid in ctx.cam_meta:
            c.rescale(ctx.cam_meta[cid]["width"], ctx.cam_meta[cid]["height"])   # no-op if sizes already match / unknown
            validate_calib(ctx, c, ctx.cam_meta[cid]["width"], ctx.cam_meta[cid]["height"])
        ctx.calibs[cid] = c
    print(f"\nLoaded {len(ctx.calibs)} calibrations")
