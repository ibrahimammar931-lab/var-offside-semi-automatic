"""Step 1 projection of detections to the pitch with the 3D calibration (STEP 12).
Source: detection-tracking-fusion2d.ipynb cell(s) 18.
"""
from collections import defaultdict
import numpy as np
from .covariance import ground_covariance


def _in_pitch(ctx, a, b):
    if ctx.PITCH_BOUNDS is None:
        return np.ones(len(a), bool)
    m = ctx.PITCH_MARGIN_M / ctx.WORLD_TO_METERS
    (a0, a1), (b0, b1) = ctx.PITCH_BOUNDS
    return (a >= a0 - m) & (a <= a1 + m) & (b >= b0 - m) & (b <= b1 + m)


def project_to_world(ctx):
    """Notebook cell 18."""
    # ╔══════════════════════════════════════════════════════════════════╗
    # ║  STEP 12  ·  PROJECT DETECTIONS INTO THE WORLD WITH THE 3D CALIBRATION║
    # ╚══════════════════════════════════════════════════════════════════╝

    #   players : foot point  → intersection with ground plane (up-axis = 0)
    #   ball    : bbox centre → (a) 3D ray (origin + direction, used for triangulation)
    #                           (b) ground-plane intersection at ball-radius height ("assuming ball on the ground")
    # Pixels are UNDISTORTED with the calibration's distortion coefficients before intersecting.

    print("\n── Projecting to world coordinates ──\n")
    BALL_H = ctx.BALL_RADIUS_M / ctx.WORLD_TO_METERS

    for cid, cam in ctx.all_cam.items():
        dets = cam["detections"]
        calib = ctx.calibs.get(cid)
        for d in dets:
            d.update(world_x=np.nan, world_y=np.nan, world_z=np.nan, on_pitch=True,
                     ray_ox=np.nan, ray_oy=np.nan, ray_oz=np.nan, ray_dx=np.nan, ray_dy=np.nan, ray_dz=np.nan,
                     cov_xx=np.nan, cov_xy=np.nan, cov_yy=np.nan)
        if calib is None or not dets:
            continue
        ga = calib.ground_axes

        # players → ground plane
        idx = [i for i, d in enumerate(dets) if d["det_type"] == "player"]
        if idx:
            pts = np.array([[dets[i]["foot_x"], dets[i]["foot_y"]] for i in idx])
            xyz, valid = calib.pixel_to_plane(pts, 0.0)
            onp = _in_pitch(ctx, xyz[:, ga[0]], xyz[:, ga[1]]) & valid
            for j, i in enumerate(idx):
                if valid[j]:
                    dets[i]["world_x"], dets[i]["world_y"], dets[i]["world_z"] = xyz[j]
                dets[i]["on_pitch"] = bool(onp[j])
            if ctx.WRITE_COVARIANCE:                      # ground-position uncertainty of every player foot point
                wh = np.array([[dets[i]["x2"] - dets[i]["x1"], dets[i]["y2"] - dets[i]["y1"]] for i in idx])
                cov, cov_ok = ground_covariance(ctx, calib, pts, wh)
                for j, i in enumerate(idx):
                    if cov_ok[j]:
                        dets[i]["cov_xx"], dets[i]["cov_xy"], dets[i]["cov_yy"] = cov[j]

        # ball → ray + ground assumption
        idx = [i for i, d in enumerate(dets) if d["det_type"] == "ball"]
        if idx:
            pts = np.array([[dets[i]["cx"], dets[i]["cy"]] for i in idx])
            o, dirs = calib.pixel_rays(pts)
            xyz, valid = calib.pixel_to_plane(pts, BALL_H)
            for j, i in enumerate(idx):
                dets[i]["ray_ox"], dets[i]["ray_oy"], dets[i]["ray_oz"] = o
                dets[i]["ray_dx"], dets[i]["ray_dy"], dets[i]["ray_dz"] = dirs[j]
                if valid[j]:
                    dets[i]["world_x"], dets[i]["world_y"], dets[i]["world_z"] = xyz[j]
            if ctx.WRITE_COVARIANCE:                      # ground-position uncertainty of the ball centre (at ball-centre height)
                wh = np.array([[dets[i]["x2"] - dets[i]["x1"], dets[i]["y2"] - dets[i]["y1"]] for i in idx])
                cov, cov_ok = ground_covariance(ctx, calib, pts, wh, height=BALL_H, pix_sigma=ctx.BALL_COV_PIX_SIGMA,
                                                w_frac=ctx.BALL_COV_BOX_FRAC, h_frac=ctx.BALL_COV_BOX_FRAC)
                for j, i in enumerate(idx):
                    if cov_ok[j]:
                        dets[i]["cov_xx"], dets[i]["cov_xy"], dets[i]["cov_yy"] = cov[j]

        # world-range summary → helps you set PITCH_BOUNDS
        wp = np.array([[d["world_x"], d["world_y"]] for d in dets if d["det_type"] == "player" and np.isfinite(d["world_x"])])
        if ctx.WRITE_COVARIANCE:
            sg = np.array([[d["cov_xx"], d["cov_xy"], d["cov_yy"]] for d in dets if d["det_type"] == "player" and np.isfinite(d["cov_xx"])])
            if len(sg):
                major = np.sqrt(np.maximum((sg[:, 0] + sg[:, 2]) / 2 + np.sqrt(((sg[:, 0] - sg[:, 2]) / 2) ** 2 + sg[:, 1] ** 2), 0))
                print(f"  cam{cid}: ground-position std (major axis)  median {np.median(major):.2f}  |  5–95%: "
                      f"{np.percentile(major, 5):.2f} … {np.percentile(major, 95):.2f}  (world units)")
        if len(wp):
            lo, hi = np.percentile(wp, 1, axis=0), np.percentile(wp, 99, axis=0)
            print(f"  cam{cid}: player ground-plane range (1–99%)  axis{ga[0]}: [{lo[0]:.1f}, {hi[0]:.1f}]  axis{ga[1]}: [{lo[1]:.1f}, {hi[1]:.1f}]  (world units)")

    # per-track fraction of frames on the pitch → used to exclude spectators/staff from jersey clustering
    ctx.track_on_pitch = {}
    for cid, cam in ctx.all_cam.items():
        acc = defaultdict(list)
        for d in cam["detections"]:
            if d["det_type"] == "player" and d["track_id"] >= 0:
                acc[d["track_id"]].append(d["on_pitch"])
        for tid, v in acc.items():
            ctx.track_on_pitch[(cid, tid)] = float(np.mean(v))
