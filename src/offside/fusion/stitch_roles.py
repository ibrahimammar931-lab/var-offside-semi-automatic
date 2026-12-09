"""Step 2 stitching, duplicate merges, role limits / position roles, gap filling (section F).
Source: detection-tracking-fusion2d.ipynb cell(s) 49.
"""
from collections import Counter
from collections import defaultdict
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
import numpy as np
import pandas as pd
from ..common.context import NB_DEFAULT
from .fuse_frame import _unit


def stable_role(ctx, votes):
    tot = sum(votes.values()) + 1e-9
    if votes.get("referee", 0.0) / tot >= ctx.REFEREE_FRAC:      return "referee"
    if votes.get("goalkeeper", 0.0) / tot >= ctx.GOALKEEPER_FRAC: return "goalkeeper"
    a, b = votes.get("team_a", 0.0), votes.get("team_b", 0.0)
    if a + b < 1e-9 or abs(a - b) < 1e-9:                     return "unknown"
    return "team_a" if a > b else "team_b"


# ── appearance helpers (ReID) ─────────────────────────────────────────────────
def uid_edge_embeddings(ctx, df, n=NB_DEFAULT):
    """uid -> (appearance at the START of the track, appearance at the END); None where nothing was embedded."""
    if n is NB_DEFAULT: n = ctx.EMB_STITCH_N
    out = {}
    if not ctx.REID_ACTIVE:
        return out
    for u, g in df.sort_values("frame_idx").groupby("uid"):
        e = g["emb_idx"].to_numpy(); e = e[e >= 0].astype(int)
        if len(e) == 0:
            out[u] = (None, None); continue
        out[u] = (_unit(ctx.FUSED_EMB_MAT[e[:n]].astype(np.float32).mean(0)),
                  _unit(ctx.FUSED_EMB_MAT[e[-n:]].astype(np.float32).mean(0)))
    return out


def uid_mean_embeddings(ctx, df):
    out = {}
    if not ctx.REID_ACTIVE:
        return out
    for u, g in df.groupby("uid"):
        e = g["emb_idx"].to_numpy(); e = e[e >= 0].astype(int)
        out[u] = _unit(ctx.FUSED_EMB_MAT[e].astype(np.float32).mean(0)) if len(e) else None
    return out


def _resolve(m, u):
    while u in m:
        u = m[u]
    return u


def apply_merges(ctx, df, child_to_root):
    """Merge UIDs *and their role votes*, then average any frame that now holds two rows."""
    local = {}
    for ch, rt in child_to_root.items():
        local[ch] = rt
    resolved = {ch: _resolve(local, ch) for ch in local}
    for ch, rt in resolved.items():
        for r, v in ctx.uid_votes.get(ch, {}).items():
            ctx.uid_votes[rt][r] += v
        ctx.uid_votes.pop(ch, None)
    for k in list(ctx.merge_map):
        ctx.merge_map[k] = resolved.get(ctx.merge_map[k], ctx.merge_map[k])
    ctx.merge_map.update(resolved)
    df = df.copy()
    df["uid"] = df["uid"].map(lambda u: resolved.get(u, u))
    if df.duplicated(["frame_idx", "uid"]).any():
        _cov_agg = {c_: (c_, lambda s: s.mean() / max(s.notna().sum(), 1)) for c_ in ("meas_cxx", "meas_cxy", "meas_cyy")
                    if c_ in df.columns}
        df = df.groupby(["frame_idx", "uid"], as_index=False).agg(
            time_s=("time_s", "first"), world_x=("world_x", "mean"), world_y=("world_y", "mean"),
            n_cams=("n_cams", "max"), avg_confidence=("avg_confidence", "mean"),
            emb_idx=("emb_idx", "first"),
            cam_mask=("cam_mask", lambda m: int(np.bitwise_or.reduce(m.fillna(0).astype(np.int64).to_numpy()))),
            **_cov_agg,
            **({"members": ("members", lambda m: ";".join(sorted({x_ for v_ in m.dropna() for x_ in str(v_).split(";") if x_})))}
               if "members" in df.columns else {}))
    return df


# ── F1. stitch fragments ─────────────────────────────────────────────────────
def stitch_round(ctx, df):
    s = df.sort_values("frame_idx")
    gb = s.groupby("uid")
    first, last, length = gb.first(), gb.last(), gb.size()
    uids = first.index.to_numpy()
    ff, lf = first["frame_idx"].to_numpy(), last["frame_idx"].to_numpy()
    fx, fy = first["world_x"].to_numpy(), first["world_y"].to_numpy()
    lx, ly = last["world_x"].to_numpy(), last["world_y"].to_numpy()
    ln = length.reindex(uids).to_numpy()
    roles = [stable_role(ctx, ctx.uid_votes[u]) for u in uids]
    n = len(uids)
    edge = uid_edge_embeddings(ctx, df)                 # appearance at the start / end of every fragment
    cost = np.full((n, n), ctx.BIG)                    # rows: track ends, cols: track starts
    for i in range(n):
        gaps = ff - lf[i]
        for j in np.where((gaps >= 1) & (gaps <= ctx.STITCH_MAX_GAP))[0]:
            d = np.hypot(fx[j] - lx[i], fy[j] - ly[i])
            gate = min(ctx.TEMPORAL_BASE_GATE + ctx.STITCH_SPEED / ctx.FPS * gaps[j], 15.0)
            if d > gate:
                continue
            ok = roles[i] == roles[j] or "unknown" in (roles[i], roles[j]) or min(ln[i], ln[j]) < 15
            if not ok:
                continue
            extra = 0.0
            e_end, e_start = edge.get(uids[i], (None, None))[1], edge.get(uids[j], (None, None))[0]
            if e_end is not None and e_start is not None:
                ed = 1.0 - float(e_end @ e_start)
                if ed > ctx.EMB_HARD_REJECT:
                    ctx.emb_stats["stitch_vetoed"] += 1
                    continue
                extra = ctx.EMB_LAMBDA_STITCH * ed
            cost[i, j] = d / gate + 0.3 * gaps[j] / ctx.STITCH_MAX_GAP + extra
    rr, cc = linear_sum_assignment(cost)
    pairs = {uids[j]: uids[i] for i, j in zip(rr, cc) if cost[i, j] < ctx.BIG}
    return pairs


# ── F2. concurrent duplicates (two UIDs on one body) ─────────────────────────
def find_concurrent_duplicates(ctx, df, dist=NB_DEFAULT, min_shared=NB_DEFAULT):
    if dist is NB_DEFAULT: dist = ctx.DEDUP_MAX_DIST
    if min_shared is NB_DEFAULT: min_shared = ctx.DEDUP_MIN_SHARED
    cnt, ssum = Counter(), defaultdict(float)
    for f, g in df.groupby("frame_idx"):
        if len(g) < 2:
            continue
        xy, u = g[["world_x", "world_y"]].to_numpy(), g["uid"].to_numpy()
        for i, j in cKDTree(xy).query_pairs(dist * 1.5):
            key = tuple(sorted((u[i], u[j])))
            cnt[key] += 1
            ssum[key] += float(np.hypot(*(xy[i] - xy[j])))
    length = df.groupby("uid").size()
    um = uid_mean_embeddings(ctx, df)
    child_to_root = {}
    for (a, b), n in cnt.items():
        if n < min_shared or ssum[(a, b)] / n > dist:
            continue
        if n < 0.6 * min(length[a], length[b]):    # must cover most of the shorter track
            continue
        if ctx.REID_ACTIVE and um.get(a) is not None and um.get(b) is not None \
                and (1.0 - float(um[a] @ um[b])) > ctx.EMB_DEDUP_REJECT:
            ctx.emb_stats["dedup_vetoed"] += 1         # two different-looking people walking together
            continue
        root, child = (a, b) if length[a] >= length[b] else (b, a)
        child_to_root[child] = root
    return child_to_root


# ── F2b. camera-exclusive duplicates (one body that two cameras place a few metres apart) ──
def _roles_compatible(ra, rb):
    if ra == rb or "unknown" in (ra, rb):
        return True
    if "goalkeeper" in (ra, rb):                   # a false-GK duplicate of a team player, or the keeper seen by two cameras
        return "referee" not in (ra, rb)
    return False                                   # team_a vs team_b, referee vs player


def find_xcam_duplicates(ctx, df):
    if "cam_mask" not in df.columns:
        return {}
    close, excl, dsum = Counter(), Counter(), defaultdict(float)
    for f, g in df.groupby("frame_idx"):
        if len(g) < 2:
            continue
        xy, u, m = g[["world_x", "world_y"]].to_numpy(), g["uid"].to_numpy(), g["cam_mask"].fillna(0).to_numpy(np.int64)
        for i, j in cKDTree(xy).query_pairs(ctx.XCAM_DUP_MAX_DIST):
            key = (u[i], u[j]) if u[i] < u[j] else (u[j], u[i])
            close[key] += 1
            dsum[key] += float(np.hypot(*(xy[i] - xy[j])))
            excl[key] += int(m[i] != 0 and m[j] != 0 and (m[i] & m[j]) == 0)
    frames = df.groupby("uid")["frame_idx"].apply(lambda x: set(x.tolist()))
    length = df.groupby("uid").size()
    um = uid_mean_embeddings(ctx, df)
    cand = []
    for (a, b), n in close.items():
        if n < ctx.XCAM_DUP_MIN_SHARED or excl[(a, b)] < ctx.XCAM_DUP_EXCL_FRAC * n:
            continue
        if n < ctx.XCAM_DUP_CLOSE_FRAC * len(frames[a] & frames[b]):
            continue
        if not _roles_compatible(stable_role(ctx, ctx.uid_votes[a]), stable_role(ctx, ctx.uid_votes[b])):
            ctx.emb_stats["xcam_role_blocked"] += 1
            continue
        if ctx.REID_ACTIVE and um.get(a) is not None and um.get(b) is not None \
                and (1.0 - float(um[a] @ um[b])) > ctx.EMB_DEDUP_REJECT:
            ctx.emb_stats["xcam_emb_vetoed"] += 1
            continue
        cand.append((n, a, b))
    child_to_root, taken = {}, set()
    for n, a, b in sorted(cand, reverse=True):     # strongest evidence first; each UID merged at most once per round
        if a in taken or b in taken:
            continue
        root, child = (a, b) if length[a] >= length[b] else (b, a)
        child_to_root[child] = root
        taken.update((a, b))
    return child_to_root


def role_cardinality(ctx, df, tag):
    c = df.groupby(["frame_idx", "role"]).size().unstack(fill_value=0)
    caps = {"goalkeeper": 2, "referee": ctx.REFEREE_MAX, "team_a": 11, "team_b": 11}
    parts = [f"{r} > {k}: {int((c[r] > k).sum())}" for r, k in caps.items() if r in c.columns]
    print(f"  {tag}: frames with " + " | ".join(parts) + f"   (of {len(c)} frames)")


# ── F3b. role limits: <= 1 goalkeeper per half at any time, <= REFEREE_MAX referees ──
def _team_by_votes(v):
    a, b = v.get("team_a", 0.0), v.get("team_b", 0.0)
    return "unknown" if a + b < 1e-9 else ("team_a" if a >= b else "team_b")


def enforce_role_limits(ctx, df):
    """Returns (child_to_root merges, {uid: new_role} demotions)."""
    fr = df.groupby("uid")["frame_idx"].apply(lambda x: np.unique(x.to_numpy()))
    med_x = df.groupby("uid")["world_x"].median()
    pos = {u: g.drop_duplicates("frame_idx").set_index("frame_idx") for u, g in df.groupby("uid")}
    n_f = int(df["frame_idx"].max()) + 1
    merges, demote = {}, {}

    def gk_share(u):
        v = ctx.uid_votes[u]; return v.get("goalkeeper", 0.0) / (sum(v.values()) + 1e-9)

    # goalkeepers, per half
    cands = [u for u in fr.index if ctx.uid_stable_role[u] == "goalkeeper" or gk_share(u) >= ctx.GK_MIN_FRAC]
    for side in (0, 1):
        goal_x = 0.0 if side == 0 else ctx.PITCH_LENGTH
        mine = [u for u in cands if (med_x[u] < ctx.PITCH_LENGTH / 2) == (side == 0)]
        mine.sort(key=lambda u: -ctx.uid_votes[u].get("goalkeeper", 0.0))
        occ = np.full(n_f, -1, np.int64)                       # accepted GK uid per frame
        for u in mine:
            is_gk = ctx.uid_stable_role[u] == "goalkeeper"
            if abs(med_x[u] - goal_x) > ctx.GK_MAX_GOAL_DIST:
                if is_gk:
                    demote[u] = _team_by_votes(ctx.uid_votes[u])
                continue
            clash = occ[fr[u]]; clash = clash[clash >= 0]
            if len(clash) <= ctx.GK_OVERLAP_TOL:
                if is_gk:                                       # accepted (only real GK-labelled UIDs occupy the slot)
                    occ[fr[u]] = u
                continue
            if not is_gk:
                continue
            other = Counter(clash.tolist()).most_common(1)[0][0]
            shared = np.intersect1d(fr[u], fr[other])
            pu, po = pos[u].loc[shared], pos[other].loc[shared]
            dd = np.hypot(pu["world_x"].to_numpy() - po["world_x"].to_numpy(), pu["world_y"].to_numpy() - po["world_y"].to_numpy()).mean()
            excl = 1.0
            if "cam_mask" in pu.columns:                        # one body never shares a camera with itself
                mu, mo = pu["cam_mask"].fillna(0).to_numpy(np.int64), po["cam_mask"].fillna(0).to_numpy(np.int64)
                excl = float(((mu & mo) == 0).mean())
            if dd <= ctx.GK_MERGE_DIST and excl >= 0.7:
                merges[u] = other                               # the same keeper, placed apart by two cameras
            else:
                demote[u] = _team_by_votes(ctx.uid_votes[u])        # a false goalkeeper (colour outlier)
    # referees
    refs = sorted([u for u in fr.index if ctx.uid_stable_role[u] == "referee"], key=lambda u: -ctx.uid_votes[u].get("referee", 0.0))
    cnt = np.zeros(n_f, np.int64)
    for u in refs:
        if int((cnt[fr[u]] >= ctx.REFEREE_MAX).sum()) > ctx.GK_OVERLAP_TOL:
            demote[u] = _team_by_votes(ctx.uid_votes[u])
        else:
            cnt[fr[u]] += 1
    return merges, demote


# ── F3c. position-based role correction ─────────────────────────────────────
#  goalkeeper : lives in one penalty area AND is the deepest body towards that goal most of the time
#               (catches a keeper whose kit tripped the referee rule, or that K-Means put in a team)
#  assistant  : lives on a touchline (inside or just outside) for nearly the whole track -> referee
def position_roles(ctx, df):
    d = df[df["world_x"].notna() & df["world_y"].notna()]
    n = d.groupby("uid").size()
    ok_u = n[n >= ctx.ROLE_POS_MIN_ROWS].index
    x, y = d["world_x"].to_numpy(float), d["world_y"].to_numpy(float)
    in_left  = (x <= 16.5) & (np.abs(y - ctx.PITCH_WIDTH / 2) <= 20.16)
    in_right = (x >= ctx.PITCH_LENGTH - 16.5) & (np.abs(y - ctx.PITCH_WIDTH / 2) <= 20.16)
    deep_l = np.zeros(len(d), bool); deep_r = np.zeros(len(d), bool)
    deep_l[d.index.get_indexer(d.groupby("frame_idx")["world_x"].idxmin())] = True
    deep_r[d.index.get_indexer(d.groupby("frame_idx")["world_x"].idxmax())] = True
    t = pd.DataFrame({"uid": d["uid"].to_numpy(), "frame": d["frame_idx"].to_numpy(),
                      "bl": in_left, "br": in_right, "dl": deep_l, "dr": deep_r,
                      "line": np.minimum(y, ctx.PITCH_WIDTH - y)})          # distance to the nearest touchline (< 0 = outside)
    s = t.groupby("uid").agg(bl=("bl", "mean"), br=("br", "mean"), dl=("dl", "mean"), dr=("dr", "mean"),
                             near=("line", lambda v: (v <= ctx.AR_LINE_M).mean()), med=("line", "median"))
    s = s.loc[s.index.isin(ok_u)]
    frames = t.groupby("uid")["frame"].apply(lambda v: np.unique(v.to_numpy()))
    n_f = int(t["frame"].max()) + 1
    new = {}
    # goalkeepers: best candidate per goal first; a second one only where the first is absent
    for box, deep in (("bl", "dl"), ("br", "dr")):
        cand = s[(s[box] >= ctx.GKPOS_BOX_FRAC) & (s[deep] >= ctx.GKPOS_DEEPEST_FRAC)]
        occ = np.zeros(n_f, bool)
        for u in cand.sort_values(deep, ascending=False).index:
            if int(occ[frames[u]].sum()) <= ctx.GK_OVERLAP_TOL:
                occ[frames[u]] = True
                new[u] = "goalkeeper"
    # assistant referees: at most one per touchline at a time
    for side in (0, 1):
        med_y = d.groupby("uid")["world_y"].median()
        cand = s[(s["near"] >= ctx.AR_LINE_FRAC) & (s["med"] <= ctx.AR_MEDIAN_M) & ~s.index.isin(list(new))]
        cand = cand[(med_y.reindex(cand.index) < ctx.PITCH_WIDTH / 2) == (side == 0)]
        occ = np.zeros(n_f, bool)
        for u in cand.sort_values("near", ascending=False).index:
            if int(occ[frames[u]].sum()) <= ctx.GK_OVERLAP_TOL:
                occ[frames[u]] = True
                new[u] = "referee"
    return new, s


def margin(v):
    a, b = v.get("team_a", 0.0), v.get("team_b", 0.0)
    return abs(a - b) / (a + b + 1e-9)


def fill_gaps(ctx, df, max_gap=NB_DEFAULT):
    if max_gap is NB_DEFAULT: max_gap = ctx.MAX_INTERP_GAP
    parts = []
    for uid, t in df.sort_values("frame_idx").groupby("uid"):
        t = t[t["world_x"].notna() & t["world_y"].notna()]      # v12: rows without a position become holes (were written with empty x/y)
        if t.empty:
            continue
        f = t["frame_idx"].to_numpy()
        t = t.set_index("frame_idx").reindex(np.arange(f[0], f[-1] + 1))
        isn = t["world_x"].isna()
        run_len = isn.groupby((~isn).cumsum()).transform("sum")
        t[["world_x", "world_y"]] = t[["world_x", "world_y"]].interpolate("linear")
        t = t[~isn | (run_len <= max_gap)].copy()
        interp = isn[t.index].to_numpy()
        t["uid"], t["role"] = uid, ctx.uid_stable_role[uid]
        t["time_s"] = t.index / ctx.FPS
        t["n_cams"] = t["n_cams"].fillna(0).astype(int)
        if "cam_mask" in t.columns:
            t["cam_mask"] = t["cam_mask"].fillna(0).astype(np.int64)
        t["avg_confidence"] = t["avg_confidence"].fillna(0.0)
        t["interpolated"] = interp
        parts.append(t.reset_index(names="frame_idx"))
    return pd.concat(parts, ignore_index=True)


def stitch_and_roles(ctx):
    """Notebook cell 49."""
    ctx.uid_votes = {u: defaultdict(float, t["votes"]) for u, t in ctx.tracks.items()}
    ctx.merge_map = {}

    n_before_stitch = ctx.fused_df["uid"].nunique()
    for _ in range(3):
        pairs = stitch_round(ctx, ctx.fused_df)
        if not pairs:
            break
        ctx.fused_df = apply_merges(ctx, ctx.fused_df, pairs)
    print(f"F1 stitching: {n_before_stitch} → {ctx.fused_df['uid'].nunique()} UIDs" + (f"   (appearance vetoed {ctx.emb_stats['stitch_vetoed']:,} candidate links)" if ctx.REID_ACTIVE else ""))

    dups = find_concurrent_duplicates(ctx, ctx.fused_df)
    if dups:
        ctx.fused_df = apply_merges(ctx, ctx.fused_df, dups)
    print(f"F2 concurrent-duplicate merge: {len(dups)} UIDs merged into another body" + (f"   (appearance vetoed {ctx.emb_stats['dedup_vetoed']} merges)" if ctx.REID_ACTIVE else ""))

    n_xcam = 0
    for _ in range(3):
        dx = find_xcam_duplicates(ctx, ctx.fused_df)
        if not dx:
            break
        ctx.fused_df = apply_merges(ctx, ctx.fused_df, dx); n_xcam += len(dx)
    print(f"F2b camera-exclusive duplicate merge: {n_xcam} UIDs merged"
          f"   (blocked: different roles {ctx.emb_stats['xcam_role_blocked']}, appearance {ctx.emb_stats['xcam_emb_vetoed']})")

    # ── F3. ghost filter (after stitching), permanent role, hole filling ─────────
    lens = ctx.fused_df.groupby("uid").size()
    keep = lens[lens >= ctx.MIN_TRACK_LENGTH].index
    ctx.n_ghosts = len(lens) - len(keep)
    ctx.fused_df = ctx.fused_df[ctx.fused_df["uid"].isin(keep)].copy()
    print(f"F3 ghost filter: removed {ctx.n_ghosts} tracks shorter than {ctx.MIN_TRACK_LENGTH} frames (after stitching)")

    ctx.uid_stable_role = {u: stable_role(ctx, ctx.uid_votes[u]) for u in ctx.fused_df["uid"].unique()}
    ctx.fused_df["role"] = ctx.fused_df["uid"].map(ctx.uid_stable_role)

    role_cardinality(ctx, ctx.fused_df, "before role limits")
    gk_merges, role_demote = enforce_role_limits(ctx, ctx.fused_df)
    if gk_merges:
        ctx.fused_df = apply_merges(ctx, ctx.fused_df, gk_merges)
    for u, r in role_demote.items():
        u = _resolve(ctx.merge_map, u)
        if u in ctx.uid_votes:
            ctx.uid_votes[u]["goalkeeper"] = 0.0; ctx.uid_votes[u]["referee"] = 0.0
    ctx.uid_stable_role = {u: stable_role(ctx, ctx.uid_votes[u]) for u in ctx.fused_df["uid"].unique()}
    ctx.fused_df["role"] = ctx.fused_df["uid"].map(ctx.uid_stable_role)
    print(f"F3b role limits: {len(gk_merges)} duplicate goalkeepers merged, {len(role_demote)} UIDs demoted "
          f"({Counter(role_demote.values())})")
    role_cardinality(ctx, ctx.fused_df, "after role limits ")

    if ctx.ROLE_POS_FIX:
        _pos_roles, _pos_stats = position_roles(ctx, ctx.fused_df)
        _changed = {u: r for u, r in _pos_roles.items() if ctx.uid_stable_role.get(u) != r}
        for u, r in _changed.items():
            tot = sum(ctx.uid_votes[u].values()) or 1.0
            ctx.uid_votes[u] = defaultdict(float, {r: tot})                # the position verdict becomes the UID's permanent role
        # a colour-only goalkeeper / referee that the positions do not support, while the slot is now taken -> back to its team
        _mx = ctx.fused_df.groupby("uid")["world_x"].median()
        _gk_sides = {bool(_mx[u] < ctx.PITCH_LENGTH / 2) for u, r in _pos_roles.items() if r == "goalkeeper"}
        for u, r in list(ctx.uid_stable_role.items()):
            if (r == "goalkeeper" and _pos_roles.get(u) != "goalkeeper" and u in _pos_stats.index
                    and bool(_mx[u] < ctx.PITCH_LENGTH / 2) in _gk_sides):     # that goal already has a position-confirmed keeper
                ctx.uid_votes[u]["goalkeeper"] = 0.0; _changed[u] = stable_role(ctx, ctx.uid_votes[u])
        print(f"F3c position roles: {len(_changed)} UIDs changed")
        for u, r in sorted(_changed.items()):
            st = _pos_stats.loc[u] if u in _pos_stats.index else None
            why = "" if st is None else (f"in box {100 * max(st.bl, st.br):.0f}%, deepest {100 * max(st.dl, st.dr):.0f}%, "
                                         f"on touchline {100 * st.near:.0f}% (median {st.med:.1f} m)")
            print(f"   uid {int(u):>4}: {ctx.uid_stable_role.get(u, '?'):<10} -> {r:<10} {why}")
        ctx.uid_stable_role = {u: stable_role(ctx, ctx.uid_votes[u]) for u in ctx.fused_df["uid"].unique()}
        ctx.fused_df["role"] = ctx.fused_df["uid"].map(ctx.uid_stable_role)
        role_cardinality(ctx, ctx.fused_df, "after position roles")
    ctx.weak = [u for u in ctx.uid_stable_role if ctx.uid_stable_role[u] in ctx.TEAM_ROLES and margin(ctx.uid_votes[u]) < 0.3]
    print(f"Role stabilised ✓  | UIDs with a weak team margin (<30%): {len(ctx.weak)} {ctx.weak[:15]}")

    n_rows_before = len(ctx.fused_df)
    _nopos = ctx.fused_df[["world_x", "world_y"]].isna().any(axis=1)
    if _nopos.any():
        print(f"  ⚠ {int(_nopos.sum()):,} tracked rows have no position (UIDs {sorted(ctx.fused_df.loc[_nopos, 'uid'].unique().tolist())[:10]}, "
              f"frames {sorted(ctx.fused_df.loc[_nopos, 'frame_idx'].unique().tolist())[:10]}) -> treated as holes")
    ctx.fused_df = fill_gaps(ctx, ctx.fused_df)
    print(f"Gap filling: +{len(ctx.fused_df) - n_rows_before:,} interpolated rows (holes ≤ {ctx.MAX_INTERP_GAP} frames)")

    # v12: drop gap-filled rows that sit on a body another UID is DETECTING in the same frame (the old UID kept alive next to the new one)
    if ctx.GHOST_M:
        _keep = np.ones(len(ctx.fused_df), bool)
        _det = ~ctx.fused_df["interpolated"].to_numpy(bool)
        _xy = ctx.fused_df[["world_x", "world_y"]].to_numpy(float); _u = ctx.fused_df["uid"].to_numpy()
        for _f, _ix in ctx.fused_df.groupby("frame_idx").indices.items():
            _gi, _di = _ix[~_det[_ix]], _ix[_det[_ix]]
            if len(_gi) == 0 or len(_di) == 0:
                continue
            _D = cdist(_xy[_gi], _xy[_di]); _D[_u[_gi][:, None] == _u[_di][None, :]] = np.inf
            _keep[_gi[_D.min(axis=1) <= ctx.GHOST_M]] = False
        _gu = ctx.fused_df.loc[~_keep, "uid"].value_counts()
        print(f"Ghost filter: dropped {int((~_keep).sum()):,} gap-filled rows lying on another UID's detection "
              f"({len(_gu)} UIDs, most: {_gu.head(8).to_dict()})")
        ctx.fused_df = ctx.fused_df[_keep].reset_index(drop=True)

    # v12: drop UIDs that live outside the lines (bench, staff, warm-up). Referees are kept (assistant referees run outside the touchline).
    if ctx.OFFPITCH_FRAC:
        _d = ctx.fused_df[~ctx.fused_df["interpolated"]]
        _out = ((_d["world_x"] < -ctx.OFFPITCH_OUT_M) | (_d["world_x"] > ctx.PITCH_LENGTH + ctx.OFFPITCH_OUT_M) |
                (_d["world_y"] < -ctx.OFFPITCH_OUT_M) | (_d["world_y"] > ctx.PITCH_WIDTH + ctx.OFFPITCH_OUT_M))
        _frac = _out.groupby(_d["uid"]).mean()
        _drop = [u for u, v in _frac.items() if v >= ctx.OFFPITCH_FRAC and ctx.uid_stable_role.get(u) != "referee"]
        if _drop:
            _med = _d[_d["uid"].isin(_drop)].groupby("uid")[["world_x", "world_y"]].median().round(1)
            print(f"Off-pitch filter: dropped {len(_drop)} UIDs living > {ctx.OFFPITCH_OUT_M} m outside the lines (uid, role, median x/y):")
            for u in _drop:
                print(f"   {int(u):>4}  {ctx.uid_stable_role.get(u, '?'):<10} {_med.loc[u].tolist()}  rows={int((ctx.fused_df['uid'] == u).sum())}")
        else:
            print("Off-pitch filter: no UID lives outside the lines")
        ctx.fused_df = ctx.fused_df[~ctx.fused_df["uid"].isin(_drop)].reset_index(drop=True)


    print(f"\nFinal UIDs: {ctx.fused_df['uid'].nunique()}")
    for r in ["team_a", "team_b", "goalkeeper", "referee", "unknown"]:
        print(f"    {r:12s}: {ctx.fused_df[ctx.fused_df['role'] == r]['uid'].nunique()} UIDs")
    per_frame = ctx.fused_df.groupby("frame_idx").size()
    print(f"Bodies per frame after cleanup: median {per_frame.median():.0f}, min {per_frame.min()}, max {per_frame.max()}")
