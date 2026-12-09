"""Step 2 temporal tracking: Kalman filter + Mahalanobis gating, link memory, birth suppression (section E).
Source: detection-tracking-fusion2d.ipynb cell(s) 47.
"""
from collections import Counter
from collections import defaultdict
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import chi2
import numpy as np
import pandas as pd
from .fuse_frame import _team_of


def kf_F(dt):
    F = np.eye(4); F[0, 2] = F[1, 3] = dt
    return F


def kf_Q(ctx, dt):
    """white-noise-acceleration process noise, acceleration std = KF_ACCEL_STD (m/s²)."""
    q = ctx.KF_ACCEL_STD ** 2
    Q = np.zeros((4, 4))
    Q[0, 0] = Q[1, 1] = q * dt ** 4 / 4.0
    Q[0, 2] = Q[2, 0] = Q[1, 3] = Q[3, 1] = q * dt ** 3 / 2.0
    Q[2, 2] = Q[3, 3] = q * dt ** 2
    return Q


def kf_predict(ctx, t, frame_idx):
    """Prior (mean, covariance) of track t at frame_idx, without modifying t. The covariance grows over the whole gap
    (so the gate widens); the mean only extrapolates KF_MAX_EXTRAP_S (a coasting player rarely keeps his velocity)."""
    dt = (frame_idx - t["last_frame"]) / ctx.FPS
    F = kf_F(dt)
    P = F @ t["P"] @ F.T + kf_Q(ctx, dt)
    s = t["s"].copy()
    de = min(dt, ctx.KF_MAX_EXTRAP_S)
    s[0] += s[2] * de; s[1] += s[3] * de
    return s, P


def kf_update(ctx, t, z, R, frame_idx):
    s, P = kf_predict(ctx, t, frame_idx)
    S = P[:2, :2] + R
    Sinv = np.linalg.inv(S)
    nu = z - s[:2]
    ctx.NIS.append(float(nu @ Sinv @ nu))
    K = P[:, :2] @ Sinv
    s = s + K @ nu
    IKH = ctx._I4 - K @ ctx._H
    P = IKH @ P @ IKH.T + K @ R @ K.T                 # Joseph form (stays symmetric / positive definite)
    sp = np.hypot(s[2], s[3])
    if sp > ctx.MAX_PLAYER_SPEED:                          # physical limit
        s[2:] *= ctx.MAX_PLAYER_SPEED / sp
    t["s"], t["P"] = s, P
    t["x"], t["y"] = float(s[0]), float(s[1])


def _update(ctx, t, c, frame_idx, iso_ok=False):
    if ctx.USE_KALMAN:
        kf_update(ctx, t, np.array([c["x"], c["y"]]), c["meas_cov"], frame_idx)
    else:                                              # v5 velocity blend
        gap = frame_idx - t["last_frame"]
        if gap > 0:
            t["vx"] = 0.6 * t["vx"] + 0.4 * (c["x"] - t["x"]) / gap
            t["vy"] = 0.6 * t["vy"] + 0.4 * (c["y"] - t["y"]) / gap
            sp = np.hypot(t["vx"], t["vy"])
            if sp > ctx.VMAX_PF:
                t["vx"] *= ctx.VMAX_PF / sp; t["vy"] *= ctx.VMAX_PF / sp
        t["x"], t["y"] = c["x"], c["y"]
    t["last_frame"], t["members"] = frame_idx, c["members"]
    for r, v in c["votes"].items():
        t["votes"][r] += v
    if ctx.REID_ACTIVE and c["emb"] is not None:        # appearance gallery: slow EMA, only from isolated, consistent detections
        if t["emb"] is None:
            t["emb"] = c["emb"]
        elif iso_ok and (1.0 - float(t["emb"] @ c["emb"])) < ctx.EMB_UPDATE_MAX_DIST:
            e = (1.0 - ctx.EMB_EMA) * t["emb"] + ctx.EMB_EMA * c["emb"]
            t["emb"] = (e / (np.linalg.norm(e) + 1e-9)).astype(np.float32)
        else:
            ctx.emb_stats["gallery_update_skipped"] += 1


def temporal_tracking(ctx):
    """Notebook cell 47."""
    ctx.frames = sorted(ctx.players["frame_idx"].unique())
    print(f"Tracking across {len(ctx.frames)} frames "
          f"({'Kalman filter + Mahalanobis gating' if ctx.USE_KALMAN else 'v5 velocity blend, fixed gate'})...")

    ctx.VMAX_PF = ctx.MAX_PLAYER_SPEED / ctx.FPS
    ctx.BIG = 1e6
    ctx.tracks, active = {}, set()
    fused_rows, uid_counter, n_suppressed = [], 0, 0
    FUSED_EMB = []                      # one appearance vector per fused row (row.emb_idx -> index here)
    ctx.emb_stats = Counter()
    ctx.NIS = []                            # normalised innovation squared of every accepted match (consistent filter: mean ≈ 2)

    # ── constant-velocity Kalman filter: state [x, y, vx, vy], position-only measurement ─────────────────
    CHI2_GATE = float(chi2.ppf(ctx.KF_GATE_PROB, df=2))
    ctx.KF_MAX_EXTRAP_S = ctx.KF_MAX_EXTRAP_FRAMES / ctx.FPS
    _I2, ctx._I4 = np.eye(2), np.eye(4)
    ctx._H = np.hstack([_I2, np.zeros((2, 2))])

    for frame_idx, g in ctx.players.groupby("frame_idx", sort=True):
        time_s = float(g["time_s"].iloc[0])
        clusters = ctx.fuse_frame(g)
        if not clusters:
            continue
        if len(clusters) > 1:                            # is each body isolated? (no other body within EMB_UPDATE_ISOLATION)
            _cxy = np.array([[c["x"], c["y"]] for c in clusters])
            _D = cdist(_cxy, _cxy); np.fill_diagonal(_D, np.inf)
            iso = _D.min(axis=1) > ctx.EMB_UPDATE_ISOLATION
        else:
            iso = np.ones(len(clusters), bool)

        active = {u for u in active if frame_idx - ctx.tracks[u]["last_frame"] <= ctx.MAX_COAST_FRAMES}
        cand = sorted(active)
        matches = {}
        if cand:
            C = np.full((len(clusters), len(cand)), ctx.BIG)
            ED = None                                      # appearance distance clusters x candidate tracks (NaN = unknown)
            if ctx.REID_ACTIVE:
                cval = np.array([c["emb"] is not None for c in clusters])
                tval = np.array([ctx.tracks[u]["emb"] is not None for u in cand])
                if cval.any() and tval.any():
                    _z = np.zeros(ctx.EMB_DIM, np.float32)
                    CE = np.stack([c["emb"] if c["emb"] is not None else _z for c in clusters])
                    TE = np.stack([ctx.tracks[u]["emb"] if ctx.tracks[u]["emb"] is not None else _z for u in cand])
                    ED = np.where(cval[:, None] & tval[None, :], 1.0 - CE @ TE.T, np.nan)

            if ctx.USE_KALMAN:
                # Mahalanobis distance of every (cluster, track) pair against S = P_pos + R, vectorised
                pred = [kf_predict(ctx, ctx.tracks[u], frame_idx) for u in cand]
                Xp = np.array([p[0][:2] for p in pred])                         # (m, 2) predicted positions
                Pp = np.array([p[1][:2, :2] for p in pred])                     # (m, 2, 2) their covariance
                Z = np.array([[c["x"], c["y"]] for c in clusters])              # (n, 2)
                Rm = np.array([c["meas_cov"] for c in clusters])                # (n, 2, 2) measurement covariance of each cluster
                nu = Z[:, None, :] - Xp[None, :, :]                             # (n, m, 2) innovations
                sa = Pp[None, :, 0, 0] + Rm[:, None, 0, 0]; sb = Pp[None, :, 0, 1] + Rm[:, None, 0, 1]; sc = Pp[None, :, 1, 1] + Rm[:, None, 1, 1]
                det = sa * sc - sb * sb
                d2 = (sc * nu[..., 0] ** 2 - 2 * sb * nu[..., 0] * nu[..., 1] + sa * nu[..., 1] ** 2) / det
                lndet = np.log(det)
                eucl = np.hypot(nu[..., 0], nu[..., 1])
                for i, j in np.argwhere(d2 <= CHI2_GATE * ctx.KF_LINK_GATE_SCALE):  # widest possible gate first (cheap)
                    t, c = ctx.tracks[cand[j]], clusters[i]
                    linked = bool(t["members"] & c["members"])
                    if d2[i, j] > CHI2_GATE * (ctx.KF_LINK_GATE_SCALE if linked else 1.0):
                        continue
                    if eucl[i, j] > ctx.TEMPORAL_MAX_GATE * (1.5 if linked else 1.0):
                        continue
                    cost = d2[i, j] + lndet[i, j]                               # -2 log-likelihood (up to a constant)
                    if ED is not None and not np.isnan(ED[i, j]):
                        if ED[i, j] > ctx.EMB_HARD_REJECT:
                            ctx.emb_stats["track_candidate_vetoed"] += 1
                            continue
                        cost += ctx.KF_EMB_LAMBDA * ED[i, j]
                    t_team, c_team = _team_of(t["votes"]), _team_of(c["votes"])
                    if t_team and c_team and t_team != c_team:
                        cost += ctx.KF_ROLE_PENALTY
                    if linked:
                        cost -= ctx.KF_LINK_BONUS
                    C[i, j] = cost
            else:                                                               # v5 behaviour
                for j, u in enumerate(cand):
                    t = ctx.tracks[u]
                    gap = frame_idx - t["last_frame"]
                    ext = min(gap, 10)
                    px, py = t["x"] + t["vx"] * ext, t["y"] + t["vy"] * ext
                    gate = min(ctx.TEMPORAL_BASE_GATE + ctx.VMAX_PF * gap, ctx.TEMPORAL_MAX_GATE)
                    t_team = _team_of(t["votes"])
                    for i, c in enumerate(clusters):
                        d = np.hypot(c["x"] - px, c["y"] - py)
                        linked = bool(t["members"] & c["members"])
                        if d > gate * (1.5 if linked else 1.0):
                            continue
                        cost = d + 0.04 * gap
                        if ED is not None and not np.isnan(ED[i, j]):
                            if ED[i, j] > ctx.EMB_HARD_REJECT:
                                ctx.emb_stats["track_candidate_vetoed"] += 1
                                continue
                            cost += ctx.EMB_LAMBDA_TRACK * ED[i, j]
                        c_team = _team_of(c["votes"])
                        if t_team and c_team and t_team != c_team:
                            cost += ctx.ROLE_MISMATCH_PENALTY
                        if linked:
                            cost = max(cost - ctx.LINK_BONUS, 0.0)
                        C[i, j] = cost
            rr, cc = linear_sum_assignment(C)
            matches = {i: cand[j] for i, j in zip(rr, cc) if C[i, j] < ctx.BIG}

        taken_xy, out = [], []
        for i, u in matches.items():
            _update(ctx, ctx.tracks[u], clusters[i], frame_idx, bool(iso[i]))
            taken_xy.append((clusters[i]["x"], clusters[i]["y"]))
            out.append((u, clusters[i]))

        for i, c in enumerate(clusters):
            if i in matches:
                continue
            if taken_xy and min(np.hypot(c["x"] - x, c["y"] - y) for x, y in taken_xy) < ctx.BIRTH_SUPPRESS_DIST:
                n_suppressed += 1                  # failed cross-cam merge -> would have been a duplicate dot
                continue
            u = uid_counter; uid_counter += 1
            P0 = np.zeros((4, 4)); P0[:2, :2] = c["meas_cov"]; P0[2, 2] = P0[3, 3] = ctx.KF_INIT_VEL_STD ** 2
            ctx.tracks[u] = dict(x=c["x"], y=c["y"], vx=0.0, vy=0.0, last_frame=frame_idx,
                             members=c["members"], votes=defaultdict(float), emb=c["emb"],
                             s=np.array([c["x"], c["y"], 0.0, 0.0]),
                             P=P0)
            for r, v in c["votes"].items():
                ctx.tracks[u]["votes"][r] += v
            active.add(u)
            taken_xy.append((c["x"], c["y"]))
            out.append((u, c))

        for u, c in out:
            e_i = -1
            if c["emb"] is not None:
                FUSED_EMB.append(c["emb"].astype(np.float16)); e_i = len(FUSED_EMB) - 1
            _R = c.get("meas_cov")
            if _R is None:
                _v = float(c.get("meas_var", ctx.KF_MEAS_STD ** 2)); _R = np.array([[_v, 0.0], [0.0, _v]])
            fused_rows.append(dict(frame_idx=frame_idx, time_s=time_s, uid=u, world_x=c["x"], world_y=c["y"],
                                   n_cams=c["n_cams"], avg_confidence=c["conf"], emb_idx=e_i,
                                   cam_mask=int(c.get("cam_mask", 0)),
                                   meas_cxx=float(_R[0, 0]), meas_cxy=float(_R[0, 1]), meas_cyy=float(_R[1, 1]),
                                   members=";".join(f"{a_}:{b_}" for a_, b_ in sorted(c["members"]))))

    ctx.fused_df = pd.DataFrame(fused_rows)
    bodies = ctx.fused_df.groupby("frame_idx").size()
    print(f"Tracking complete: {len(ctx.fused_df):,} rows | {ctx.fused_df['uid'].nunique()} raw UIDs")
    print(f"Duplicate births suppressed: {n_suppressed:,}")
    print(f"Bodies per frame: median {bodies.median():.0f}, min {bodies.min()}, max {bodies.max()}")
    print(f"Multi-camera coverage: {100 * (ctx.fused_df['n_cams'] > 1).mean():.1f}%")
    ctx.FUSED_EMB_MAT = np.stack(FUSED_EMB) if FUSED_EMB else np.zeros((0, max(ctx.EMB_DIM, 1)), np.float16)
    if ctx.REID_ACTIVE:
        print(f"Appearance: {len(FUSED_EMB):,}/{len(ctx.fused_df):,} fused rows carry an embedding | "
              f"candidate matches vetoed: {ctx.emb_stats['track_candidate_vetoed']:,} | gallery updates skipped: {ctx.emb_stats['gallery_update_skipped']:,}")
    if ctx.USE_KALMAN and ctx.NIS:
        _n = np.array(ctx.NIS)
        print(f"Kalman consistency (NIS: how large the innovations are vs what the filter expects): "
              f"mean {_n.mean():.2f} | median {np.median(_n):.2f} | 95th pct {np.percentile(_n, 95):.2f}")
        if _n.mean() > 1.5:
            print("  ⚠ gate too TIGHT for this data (the expensive direction: fragmented tracks, duplicate UIDs) -> raise KF_MEAS_STD (and/or KF_ACCEL_STD)")
        elif _n.mean() < 0.4:
            print("  ℹ gate is looser than necessary (safe, but close players can swap IDs more easily) -> you may lower KF_MEAS_STD in small steps "
                  "and re-check that this number stays below ~1")
        else:
            print("  ✓ noise settings fit the data")
