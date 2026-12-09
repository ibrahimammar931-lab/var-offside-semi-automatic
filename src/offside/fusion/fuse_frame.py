"""Step 2 intra-frame multi-camera fusion, Euclidean (v6) or covariance-weighted (v7) (section D).
Source: detection-tracking-fusion2d.ipynb cell(s) 45.
"""
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import chi2
import functools
import numpy as np
from ..common.context import NB_DEFAULT


def _team_of(votes, margin=0.15):
    a, b = votes.get("team_a", 0.0), votes.get("team_b", 0.0)
    if a + b < 1e-9 or abs(a - b) < margin * (a + b):
        return None
    return "team_a" if a > b else "team_b"


def _unit(v):
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-9 else None


def _fuse_frame_euclid(ctx, g, thresh=NB_DEFAULT):
    """v6: confidence-weighted mean, Euclidean gate (used when no covariance is available)."""
    if thresh is NB_DEFAULT: thresh = ctx.CROSS_CAM_DIST_THRESH
    cams = {}
    for cid, s in g.groupby("camera_id", sort=False):
        ids = s.index.to_numpy()                      # == row positions in E_loc (players was reset_index'ed)
        cams[cid] = dict(xy=s[["world_x", "world_y"]].to_numpy(float), w=s["w"].to_numpy(float),
                         role=s["role"].to_numpy(), tid=s["track_id"].to_numpy(),
                         conf=s["confidence"].to_numpy(),
                         rel=np.where((s["truncated"] == True).to_numpy(), ctx.TRUNCATED_WEIGHT, 1.0),   # reliability of the foot point
                         emb=(ctx.E_loc[ids].astype(np.float32) if ctx.REID_ACTIVE else None),
                         eok=(ctx.emb_ok[ids] if ctx.REID_ACTIVE else None))
    order = sorted(cams, key=lambda c: -len(cams[c]["w"]))
    clusters = []

    def new_cluster(cid, d, k):
        w = max(d["w"][k], 1e-3)
        c = dict(sx=d["xy"][k, 0] * w, sy=d["xy"][k, 1] * w, sw=w,
                 votes={d["role"][k]: w},
                 members=({(int(cid), int(d["tid"][k]))} if d["tid"][k] >= 0 else set()),   # tid -1 = untracked, not a real identity
                 cams={cid}, confs=[d["conf"][k]], se=None, sew=0.0, srel=d["rel"][k])
        if ctx.REID_ACTIVE:
            c["se"] = np.zeros(ctx.EMB_DIM, np.float32)
            if d["eok"][k]:
                c["se"] = d["emb"][k] * w; c["sew"] = w
        return c

    for cid in order:
        d = cams[cid]
        n = len(d["w"])
        if not clusters:
            clusters = [new_cluster(cid, d, k) for k in range(n)]
            continue
        cen = np.array([[c["sx"] / c["sw"], c["sy"] / c["sw"]] for c in clusters])
        dist = cdist(cen, d["xy"])
        cost = dist.copy()
        for i, c in enumerate(clusters):
            ct = _team_of(c["votes"])
            if ct is None:
                continue
            for k in range(n):
                if d["role"][k] in ctx.TEAM_ROLES and d["role"][k] != ct:
                    cost[i, k] += ctx.ROLE_MISMATCH_PENALTY
        veto = None
        if ctx.REID_ACTIVE:                                # appearance: soft cost + veto for clearly different bodies
            CE = np.stack([c["se"] for c in clusters])
            cvalid = np.array([c["sew"] > 0 for c in clusters])
            CE = CE / (np.linalg.norm(CE, axis=1, keepdims=True) + 1e-9)
            ed = 1.0 - CE @ d["emb"].T
            both = cvalid[:, None] & d["eok"][None, :]
            cost = cost + ctx.EMB_LAMBDA_FUSE * np.where(both, ed, 0.0)
            veto = both & (ed > ctx.EMB_HARD_REJECT)
        cost[dist >= thresh] = 1e6
        if veto is not None:
            cost[veto] = 1e6
        rr, cc = linear_sum_assignment(cost)
        used = set()
        for i, k in zip(rr, cc):
            if cost[i, k] >= 1e6:
                continue
            c = clusters[i]; w = max(d["w"][k], 1e-3)
            c["sx"] += d["xy"][k, 0] * w; c["sy"] += d["xy"][k, 1] * w; c["sw"] += w
            c["votes"][d["role"][k]] = c["votes"].get(d["role"][k], 0.0) + w
            if d["tid"][k] >= 0:
                c["members"].add((int(cid), int(d["tid"][k])))
            c["cams"].add(cid); c["confs"].append(d["conf"][k]); c["srel"] += d["rel"][k]
            if ctx.REID_ACTIVE and d["eok"][k]:
                c["se"] = c["se"] + d["emb"][k] * w; c["sew"] += w
            used.add(k)
        for k in range(n):
            if k not in used:
                clusters.append(new_cluster(cid, d, k))

    return [dict(x=c["sx"] / c["sw"], y=c["sy"] / c["sw"], votes=c["votes"], members=c["members"],
                 n_cams=len(c["cams"]), conf=float(np.mean(c["confs"])),
                 meas_var=ctx.KF_MEAS_STD ** 2 / c["srel"],     # inverse-variance fusion: more / cleaner cameras -> smaller R
                 meas_cov=np.eye(2) * (ctx.KF_MEAS_STD ** 2 / c["srel"]),
                 cam_mask=int(sum(1 << int(ci) for ci in c["cams"])),
                
                 emb=(_unit(c["se"]) if (ctx.REID_ACTIVE and c["sew"] > 0) else None)) for c in clusters]


def _fuse_frame_cov(ctx, g):
    """One detection per camera per body, like v6, but every detection carries its own 2x2 covariance:
       - the fused position is the inverse-covariance (information-form) weighted mean  Λ = ΣΛ_i,  x = Λ⁻¹ ΣΛ_i x_i
       - association uses the Mahalanobis distance against Σ_cluster + Σ_detection (chi-square gate, hard cap COV_DIST_CAP)
       - the fused covariance Λ⁻¹ is returned as the measurement noise for the Kalman filter"""
    cams = {}
    for cid, s in g.groupby("camera_id", sort=False):
        ids = s.index.to_numpy()
        cams[cid] = dict(xy=s[["world_x", "world_y"]].to_numpy(float), w=s["w"].to_numpy(float),
                         role=s["role"].to_numpy(), tid=s["track_id"].to_numpy(), conf=s["confidence"].to_numpy(),
                         cov=ctx.COV_DET[ids], lam=ctx.PREC_DET[ids],
                         emb=(ctx.E_loc[ids].astype(np.float32) if ctx.REID_ACTIVE else None),
                         eok=(ctx.emb_ok[ids] if ctx.REID_ACTIVE else None))
    order = sorted(cams, key=lambda c: -len(cams[c]["w"]))
    clusters = []

    def new_cluster(cid, d, k):
        w = max(d["w"][k], 1e-3)                                    # w: role votes / appearance only (position uses precision)
        lxx, lxy, lyy = d["lam"][k]; x, y = d["xy"][k]
        c = dict(Lxx=lxx, Lxy=lxy, Lyy=lyy, ex=lxx * x + lxy * y, ey=lxy * x + lyy * y,
                 votes={d["role"][k]: w},
                 members=({(int(cid), int(d["tid"][k]))} if d["tid"][k] >= 0 else set()),
                 cams={cid}, confs=[d["conf"][k]], se=None, sew=0.0)
        if ctx.REID_ACTIVE:
            c["se"] = np.zeros(ctx.EMB_DIM, np.float32)
            if d["eok"][k]:
                c["se"] = d["emb"][k] * w; c["sew"] = w
        return c

    def moments(c):                                                 # mean and covariance of a cluster
        det = c["Lxx"] * c["Lyy"] - c["Lxy"] ** 2
        a, b, cc = c["Lyy"] / det, -c["Lxy"] / det, c["Lxx"] / det
        return a * c["ex"] + b * c["ey"], b * c["ex"] + cc * c["ey"], a, b, cc

    for cid in order:
        d = cams[cid]
        n = len(d["w"])
        if not clusters:
            clusters = [new_cluster(cid, d, k) for k in range(n)]
            continue
        M = np.array([moments(c) for c in clusters])                # (n_cl, 5)
        cx, cy, ca, cb, cc = M.T
        dx = d["xy"][None, :, 0] - cx[:, None]
        dy = d["xy"][None, :, 1] - cy[:, None]
        sa = ca[:, None] + d["cov"][None, :, 0]; sb = cb[:, None] + d["cov"][None, :, 1]; sc = cc[:, None] + d["cov"][None, :, 2]
        det = sa * sc - sb * sb
        d2 = (sc * dx * dx - 2 * sb * dx * dy + sa * dy * dy) / det
        dist = np.hypot(dx, dy)
        cost = d2 + np.log(det)                                     # -2 log-likelihood (up to a constant)
        for i, c in enumerate(clusters):
            ct = _team_of(c["votes"])
            if ct is None:
                continue
            for k in range(n):
                if d["role"][k] in ctx.TEAM_ROLES and d["role"][k] != ct:
                    cost[i, k] += ctx.KF_ROLE_PENALTY
        veto = None
        if ctx.REID_ACTIVE:
            CE = np.stack([c["se"] for c in clusters])
            cvalid = np.array([c["sew"] > 0 for c in clusters])
            CE = CE / (np.linalg.norm(CE, axis=1, keepdims=True) + 1e-9)
            ed = 1.0 - CE @ d["emb"].T
            both = cvalid[:, None] & d["eok"][None, :]
            cost = cost + ctx.KF_EMB_LAMBDA * np.where(both, ed, 0.0)
            veto = both & (ed > ctx.EMB_HARD_REJECT)
        outside = (d2 > ctx._CHI2_ASSOC) | (dist > ctx.COV_DIST_CAP)
        cost[outside] = 1e6
        if veto is not None:
            cost[veto] = 1e6
        rr, cc_ = linear_sum_assignment(cost)
        used = set()
        for i, k in zip(rr, cc_):
            if cost[i, k] >= 1e6:
                continue
            c = clusters[i]; w = max(d["w"][k], 1e-3)
            lxx, lxy, lyy = d["lam"][k]; x, y = d["xy"][k]
            c["Lxx"] += lxx; c["Lxy"] += lxy; c["Lyy"] += lyy
            c["ex"] += lxx * x + lxy * y; c["ey"] += lxy * x + lyy * y
            c["votes"][d["role"][k]] = c["votes"].get(d["role"][k], 0.0) + w
            if d["tid"][k] >= 0:
                c["members"].add((int(cid), int(d["tid"][k])))
            c["cams"].add(cid); c["confs"].append(d["conf"][k])
            if ctx.REID_ACTIVE and d["eok"][k]:
                c["se"] = c["se"] + d["emb"][k] * w; c["sew"] += w
            used.add(k)
        for k in range(n):
            if k not in used:
                clusters.append(new_cluster(cid, d, k))

    out = []
    for c in clusters:
        x, y, a, b, cc = moments(c)
        out.append(dict(x=x, y=y, votes=c["votes"], members=c["members"], n_cams=len(c["cams"]), conf=float(np.mean(c["confs"])),
                        meas_var=(a + cc) / 2.0, meas_cov=np.array([[a, b], [b, cc]]),
                        cam_mask=int(sum(1 << int(ci) for ci in c["cams"])),
                        emb=(_unit(c["se"]) if (ctx.REID_ACTIVE and c["sew"] > 0) else None)))
    return out


def select_fusion(ctx):
    """Notebook cell 45."""


    # ══ v7: covariance-weighted fusion ═══════════════════════════════════════════════════════════════
    ctx._CHI2_ASSOC = float(chi2.ppf(ctx.COV_GATE_PROB, df=2))


    ctx.fuse_frame = functools.partial(_fuse_frame_cov, ctx) if ctx.COV_ACTIVE else functools.partial(_fuse_frame_euclid, ctx)
    print(("Intra-frame multi-camera fusion defined ✓  (covariance-weighted" if ctx.COV_ACTIVE else "Intra-frame multi-camera fusion defined ✓  (confidence-weighted, v6")
          + (", appearance-aware)" if ctx.REID_ACTIVE else ")"))
