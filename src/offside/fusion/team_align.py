"""Step 2 per-camera role smoothing, team-label alignment, appearance check / track split (sections C1-C3).
Source: detection-tracking-fusion2d.ipynb cell(s) 42, 43.
"""
from collections import defaultdict
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import itertools
import numpy as np
import pandas as pd
from .embeddings import build_local_embeddings


# ── C1. one role per camera-local track ──────────────────────────────────────
def smooth_camera_track_roles(ctx, df):
    piv = df.pivot_table(index=["camera_id", "track_id"], columns="role", values="w",
                         aggfunc="sum", fill_value=0.0)
    for r in ("team_a", "team_b", "goalkeeper", "referee"):
        if r not in piv.columns:
            piv[r] = 0.0
    tot = piv.sum(axis=1) + 1e-9
    a, b = piv["team_a"], piv["team_b"]
    new = np.where(piv["referee"] / tot >= ctx.REFEREE_FRAC, "referee",
          np.where(piv["goalkeeper"] / tot >= ctx.GOALKEEPER_FRAC, "goalkeeper",
          np.where(a + b == 0, "unknown", np.where(a >= b, "team_a", "team_b"))))
    lookup = pd.Series(new, index=piv.index)
    key = pd.MultiIndex.from_frame(df[["camera_id", "track_id"]])
    return lookup.reindex(key).to_numpy()


# ── C2. align K-Means team labels between ALL camera pairs ───────────────────
def camera_pair_stats(ctx, df, max_d=1.5):
    stats = defaultdict(lambda: [0, 0])          # (ci, cj) -> [agree, disagree]
    team_df = df[df["role"].isin(ctx.TEAM_ROLES)]
    for f, g in team_df.groupby("frame_idx"):
        cams = {c: (s[["world_x", "world_y"]].to_numpy(float), s["role"].to_numpy())
                for c, s in g.groupby("camera_id")}
        if len(cams) < 2:
            continue
        for ci, cj in itertools.combinations(sorted(cams), 2):
            pi, ri = cams[ci]; pj, rj = cams[cj]
            D = cdist(pi, pj)
            rr, cc = linear_sum_assignment(D)
            for a_, b_ in zip(rr, cc):
                if D[a_, b_] <= max_d:
                    stats[(ci, cj)][0 if ri[a_] == rj[b_] else 1] += 1
    return stats


def solve_flips(stats, cam_ids, ref_cam, min_pairs=30):
    edges = {}
    for (ci, cj), (ag, dis) in stats.items():
        tot = ag + dis
        if tot >= min_pairs:
            edges[(ci, cj)] = (tot, +1 if ag >= dis else -1)
    parity = {ref_cam: +1}
    while True:                                   # Prim-style maximum spanning tree
        best = None
        for (ci, cj), (tot, s) in edges.items():
            if (ci in parity) != (cj in parity) and (best is None or tot > best[0]):
                best = (tot, ci, cj, s)
        if best is None:
            break
        tot, ci, cj, s = best
        if ci in parity: parity[cj] = parity[ci] * s
        else:            parity[ci] = parity[cj] * s
    return {c: parity.get(c, +1) == -1 for c in cam_ids}, parity


def camera_track_roles(ctx):
    """Notebook cell 42."""
    ctx.TEAM_ROLES = ("team_a", "team_b")

    ctx.players["role_raw"] = ctx.players["role"]
    ctx.players["role"] = smooth_camera_track_roles(ctx, ctx.players)
    print(f"C1: per-camera track smoothing changed {100 * (ctx.players['role'] != ctx.players['role_raw']).mean():.1f}% of detection labels")

    cam_ids = sorted(ctx.players["camera_id"].unique())
    ref_cam = ctx.players[ctx.players["role"].isin(ctx.TEAM_ROLES)].groupby("camera_id").size().idxmax()
    stats = camera_pair_stats(ctx, ctx.players)

    print(f"\nReference camera: cam{ref_cam}")
    print("Camera-pair label agreement (the closer to 50%, the less trustworthy that camera's team clustering):")
    for (ci, cj), (ag, dis) in sorted(stats.items()):
        tot = ag + dis
        print(f"  cam{ci} ↔ cam{cj}: {tot:5d} pairs | agree {100 * ag / max(tot, 1):5.1f}%")

    label_swaps, parity = solve_flips(stats, cam_ids, ref_cam)
    for cid in cam_ids:
        if cid not in parity:
            print(f"  cam{cid}: no usable overlap with any aligned camera → kept (cannot verify)")
        elif label_swaps[cid]:
            print(f"  cam{cid}: team labels SWAPPED ⚠")
            m = ctx.players["camera_id"] == cid
            ma, mb = m & (ctx.players["role"] == "team_a"), m & (ctx.players["role"] == "team_b")
            ctx.players.loc[ma, "role"] = "team_b"
            ctx.players.loc[mb, "role"] = "team_a"
        else:
            print(f"  cam{cid}: OK ✓")
    print("\nLabel alignment complete ✓")


# ╔══════════════════════════════════════════════════════════════════╗
# ║  C3 · APPEARANCE CHECK OF EVERY CAMERA TRACK'S TEAM LABEL         ║
# ╚══════════════════════════════════════════════════════════════════╝
# A camera track's team comes from its jersey colour in THAT camera only. When one camera gets it wrong, the same player is blue in
# one camera and yellow in another; the fused UID then takes whichever camera weighs more, and stitching refuses to join it to the
# player's earlier (correct) UID. Here each camera track's mean ReID vector is compared with the two teams' mean appearance
# (leave-one-out, each camera's own bias removed) and the label is flipped when appearance clearly says the other team.
# Other cameras' labels of the same body (same frame, < 1.5 m) lower the bar for a flip but never decide it alone.

def xcam_partner_votes(ctx, df, max_d=1.5):
    """(cam, tid) -> [frames where partners in other cameras say team_a, ... team_b]"""
    out = defaultdict(lambda: [0, 0])
    t = df[df["role"].isin(ctx.TEAM_ROLES) & (df["track_id"] >= 0)]
    for f, g in t.groupby("frame_idx"):
        cams = {c: (s[["world_x", "world_y"]].to_numpy(float), s["role"].to_numpy(), s["track_id"].to_numpy())
                for c, s in g.groupby("camera_id")}
        for ci, cj in itertools.combinations(sorted(cams), 2):
            (pi, ri, ti), (pj, rj, tj) = cams[ci], cams[cj]
            D = cdist(pi, pj); rr, cc = linear_sum_assignment(D)
            for a_, b_ in zip(rr, cc):
                if D[a_, b_] <= max_d:
                    out[(ci, int(ti[a_]))][0 if rj[b_] == "team_a" else 1] += 1
                    out[(cj, int(tj[b_]))][0 if ri[a_] == "team_a" else 1] += 1
    return out


def _team_axis(ctx, df):
    """Appearance axis (team_a - team_b) from the current track labels, with each camera's mean look removed.
    -> (axis vector, {cam: mean vector to subtract})"""
    vs, cs, ls, ws = [], [], [], []
    for (cid, tid), idx in df.groupby(["camera_id", "track_id"]).indices.items():
        if tid < 0:
            continue
        r = df["role"].to_numpy()[idx[0]]
        ok = idx[ctx.emb_ok[idx]]
        if r not in ctx.TEAM_ROLES or len(ok) < ctx.TEAM_EMB_MIN_ROWS:
            continue
        v = ctx.E_loc[ok].astype(np.float32).mean(0)
        vs.append(v / (np.linalg.norm(v) + 1e-9)); cs.append(int(cid)); ls.append(r); ws.append(np.sqrt(len(ok)))
    vs, cs, ls, ws = np.array(vs), np.array(cs), np.array(ls), np.array(ws)
    cm = {c: vs[cs == c].mean(0) for c in np.unique(cs) if (cs == c).sum() >= ctx.TEAM_EMB_MIN_TRACKS}
    Vc = np.array([v - cm.get(c, 0.0) for v, c in zip(vs, cs)]); Vc /= np.linalg.norm(Vc, axis=1, keepdims=True) + 1e-9
    a = (Vc[ls == "team_a"] * ws[ls == "team_a", None]).sum(0); b = (Vc[ls == "team_b"] * ws[ls == "team_b", None]).sum(0)
    return a / (np.linalg.norm(a) + 1e-9) - b / (np.linalg.norm(b) + 1e-9), cm


def _best_cut(ctx, s, guard):
    """index k splitting score series s into two sustained, opposite-team parts, or None.
    The `guard` samples on each side of k are ignored: the appearance vectors are averaged over +/- EMB_WINDOW frames, so
    right around a swap they are a blend of the two players."""
    n, m = len(s), ctx.TRACK_SPLIT_MIN_FRAMES
    if n < 2 * (m + guard):
        return None
    cs = np.r_[0.0, np.cumsum(s)]; pos = np.r_[0, np.cumsum(s > 0)]
    k = np.arange(m + guard, n - m - guard + 1)
    a1, b2 = k - guard, k + guard                          # part 1 = s[:a1], part 2 = s[b2:]
    m1, m2 = cs[a1] / a1, (cs[n] - cs[b2]) / (n - b2)
    p1, p2 = pos[a1] / a1, (pos[n] - pos[b2]) / (n - b2)
    c1 = np.where(m1 > 0, p1, 1 - p1); c2 = np.where(m2 > 0, p2, 1 - p2)
    ok = (np.sign(m1) != np.sign(m2)) & (np.minimum(np.abs(m1), np.abs(m2)) >= ctx.TRACK_SPLIT_MIN_ABS) & (np.abs(m1 - m2) >= ctx.TRACK_SPLIT_MIN_GAP) & \
         (c1 >= ctx.TRACK_SPLIT_CONSIST) & (c2 >= ctx.TRACK_SPLIT_CONSIST)
    if not ok.any():
        return None
    # the cut goes where the score crosses over between the two means (inside the blended zone)
    kk = int(k[np.argmax(np.where(ok, np.abs(m1 - m2), -1))])
    mid = 0.5 * (cs[kk - guard] / (kk - guard) + (cs[n] - cs[kk + guard]) / (n - kk - guard))
    seg = s[kk - guard:kk + guard + 1]
    sign1 = np.sign(cs[kk - guard] / (kk - guard))
    cross = np.flatnonzero(np.sign(seg - mid) != sign1)
    return kk - guard + (int(cross[0]) if len(cross) else guard)


def appearance_team_check(ctx):
    """Notebook cell 43."""

    TRACK_ID_SPLIT_BASE = 100000      # a cut-off piece of camera track t gets id t + k * TRACK_ID_SPLIT_BASE

    if ctx.TEAM_EMB_FIX and ctx.REID_ACTIVE and ctx.TRACK_SPLIT:
        axis, cmean = _team_axis(ctx, ctx.players)
        cam_a, tid_a, fr_a = ctx.players["camera_id"].to_numpy(), ctx.players["track_id"].to_numpy(), ctx.players["frame_idx"].to_numpy()
        new_tid = tid_a.copy(); new_role = ctx.players["role"].to_numpy().copy(); cuts = []; n_pieces = {}
        todo = [(int(c), int(t), idx) for (c, t), idx in ctx.players.groupby(["camera_id", "track_id"]).indices.items() if t >= 0]
        while todo:
            cid, tid, idx = todo.pop()
            idx = idx[np.argsort(fr_a[idx], kind="stable")]
            e = idx[ctx.emb_ok[idx]]
            if len(e) < 2 * ctx.TRACK_SPLIT_MIN_FRAMES:
                continue
            V = ctx.E_loc[e].astype(np.float32)
            if cid in cmean:
                V = V - cmean[cid]
            V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
            s = V @ axis
            fr_e = fr_a[e]
            guard = int(np.searchsorted(fr_e, fr_e[0] + ctx.EMB_WINDOW))      # samples covering EMB_WINDOW frames
            k = _best_cut(ctx, s, max(guard, 1))
            if k is None:
                continue
            f_cut = int(fr_a[e[k]])
            part2 = idx[fr_a[idx] >= f_cut]; part1 = idx[fr_a[idx] < f_cut]
            base = tid % TRACK_ID_SPLIT_BASE
            n_pieces[(cid, base)] = n_pieces.get((cid, base), 0) + 1
            t2 = base + n_pieces[(cid, base)] * TRACK_ID_SPLIT_BASE
            new_tid[part2] = t2
            new_role[part1] = "team_a" if s[:k].mean() > 0 else "team_b"
            new_role[part2] = "team_a" if s[k:].mean() > 0 else "team_b"
            cuts.append((cid, tid, t2, f_cut, round(float(s[:k].mean()), 2), round(float(s[k:].mean()), 2)))
            todo += [(cid, tid, part1), (cid, t2, part2)]                    # a piece can be cut again
        if cuts:
            ctx.players["track_id"] = new_tid; ctx.players["role"] = new_role
            aff = np.where(np.isin(cam_a * 10**9 + tid_a, [c * 10**9 + t for c, t, *_ in cuts]))[0]
            sub = ctx.players.iloc[aff].reset_index(drop=True)
            E_sub, ok_sub = build_local_embeddings(sub, ctx.cam_emb, ctx.EMB_WINDOW)   # re-average appearance inside each piece only
            ctx.E_loc[aff], ctx.emb_ok[aff] = E_sub, ok_sub
        print(f"C3a track split: {len(cuts)} camera tracks cut where their appearance switches team")
        for cid, tid, t2, f_cut, a1, a2 in sorted(cuts):
            print(f"   cam{cid} track {tid:>6}: cut at frame {f_cut} -> before {'A' if a1 > 0 else 'B'} ({a1:+.2f}), "
                  f"after {'A' if a2 > 0 else 'B'} ({a2:+.2f}) = new track {t2}")

    if ctx.TEAM_EMB_FIX and ctx.REID_ACTIVE:
        stats_before = camera_pair_stats(ctx, ctx.players)
        cam_arr, tid_arr = ctx.players["camera_id"].to_numpy(), ctx.players["track_id"].to_numpy()
        keys, vecs, labs, ncnt = [], [], [], []
        for (cid, tid), idx in ctx.players.groupby(["camera_id", "track_id"]).indices.items():
            if tid < 0:
                continue
            r = ctx.players["role"].to_numpy()[idx[0]]
            if r not in ctx.TEAM_ROLES:
                continue
            ok = idx[ctx.emb_ok[idx]]
            if len(ok) < ctx.TEAM_EMB_MIN_ROWS:
                continue
            v = ctx.E_loc[ok].astype(np.float32).mean(0)
            keys.append((int(cid), int(tid))); vecs.append(v / (np.linalg.norm(v) + 1e-9)); labs.append(r); ncnt.append(len(ok))
        if len(keys) >= 2 * ctx.TEAM_EMB_MIN_TRACKS:
            V = np.array(vecs); cams_k = np.array([k[0] for k in keys]); w = np.sqrt(np.array(ncnt, float))
            for c in np.unique(cams_k):                                  # remove each camera's own appearance bias
                m = cams_k == c
                if m.sum() >= ctx.TEAM_EMB_MIN_TRACKS:
                    V[m] -= V[m].mean(0)
            V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
            partners = xcam_partner_votes(ctx, ctx.players)
            lab = np.array(labs, dtype=object); flips = {}
            # how trustworthy is appearance here? share of tracks whose leave-one-out appearance agrees with the colour label
            _isa = lab == "team_a"
            _Sa, _Sb = (V[_isa] * w[_isa, None]).sum(0), (V[~_isa] * w[~_isa, None]).sum(0)
            _agree = []
            for i in range(len(keys)):
                pa = _Sa - (V[i] * w[i] if _isa[i] else 0); pb = _Sb - (V[i] * w[i] if not _isa[i] else 0)
                _agree.append(((V[i] @ pa / (np.linalg.norm(pa) + 1e-9)) > (V[i] @ pb / (np.linalg.norm(pb) + 1e-9))) == _isa[i])
            emb_trust = float(np.mean(_agree))
            strong = emb_trust >= 0.80
            print(f"C3: appearance agrees with the colour label on {100 * emb_trust:.0f}% of camera tracks -> "
                  + ("appearance trusted" if strong else "appearance weak: only labels the other cameras also dispute are flipped"))
            for _ in range(3):                                           # prototypes improve as wrong labels are fixed
                isa = lab == "team_a"
                Sa, Sb = (V[isa] * w[isa, None]).sum(0), (V[~isa] * w[~isa, None]).sum(0)
                changed = 0
                for i, k in enumerate(keys):
                    pa = Sa - (V[i] * w[i] if isa[i] else 0); pb = Sb - (V[i] * w[i] if not isa[i] else 0)
                    pa /= np.linalg.norm(pa) + 1e-9; pb /= np.linalg.norm(pb) + 1e-9
                    s = float(V[i] @ pa - V[i] @ pb)                     # > 0: looks like team_a
                    pv = partners.get(k, [0, 0])
                    other = "team_b" if lab[i] == "team_a" else "team_a"
                    xcam_against = sum(pv) >= 10 and pv[0 if other == "team_a" else 1] >= 0.7 * sum(pv)
                    xcam_for     = sum(pv) >= 10 and pv[0 if lab[i] == "team_a" else 1] >= 0.7 * sum(pv)
                    if xcam_for or (not strong and not xcam_against):
                        continue                                         # other cameras confirm the label / appearance too weak alone
                    need = ctx.TEAM_EMB_MARGIN_XCAM if xcam_against else ctx.TEAM_EMB_MARGIN
                    if (s if other == "team_a" else -s) >= need:
                        lab[i] = other; changed += 1
                        flips[k] = (labs[i], other, round(abs(s), 3), pv)
                if not changed:
                    break
            flips = {k: v for k, v in flips.items() if v[0] != lab[keys.index(k)]}   # keep only net changes
            for (cid, tid), (old, new, s, pv) in flips.items():
                ctx.players.loc[(cam_arr == cid) & (tid_arr == tid), "role"] = new
            print(f"C3 appearance check: {len(keys)} camera tracks checked, {len(flips)} team labels flipped")
            for (cid, tid), (old, new, s, pv) in sorted(flips.items()):
                print(f"   cam{cid} track {tid:>4}: {old} -> {new}   (appearance margin {s:.3f}, other cameras say a/b = {pv[0]}/{pv[1]})")
            stats_after = camera_pair_stats(ctx, ctx.players)
            print("Camera-pair agreement before → after:")
            for pair in sorted(set(stats_before) | set(stats_after)):
                b_, a_ = stats_before.get(pair, [0, 0]), stats_after.get(pair, [0, 0])
                if sum(a_) >= 30:
                    print(f"  cam{pair[0]} ↔ cam{pair[1]}: {sum(a_):5d} pairs | {100 * b_[0] / max(sum(b_), 1):5.1f}% → {100 * a_[0] / max(sum(a_), 1):5.1f}%")
        else:
            print(f"C3 appearance check skipped: only {len(keys)} camera tracks with enough embeddings")
    else:
        print("C3 appearance check off (TEAM_EMB_FIX = False or ReID inactive)")
