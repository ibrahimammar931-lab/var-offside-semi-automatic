"""Step 2 appearance embedding per detection (section B2).
Source: detection-tracking-fusion2d.ipynb cell(s) 38.
"""
import numpy as np


def build_local_embeddings(df, cam_emb, window):
    """-> (E float16 (N,D), ok bool (N,)): per detection, the mean embedding of its camera track within +/- window frames."""
    D = next(iter(cam_emb.values())).shape[1]
    out = np.zeros((len(df), D), np.float16)
    ok = np.zeros(len(df), bool)
    frames, eidx = df["frame_idx"].to_numpy(), df["emb_idx"].to_numpy()
    for (cid, tid), idx in df.groupby(["camera_id", "track_id"]).indices.items():
        E = cam_emb.get(int(cid))
        if E is None:
            continue
        has = eidx[idx] >= 0
        if not has.any():
            continue
        if tid < 0:                                  # untracked: never average different people together
            rows = idx[has]
            v = E[eidx[rows]].astype(np.float32)
            v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
            out[rows] = v; ok[rows] = True
            continue
        rows_s = idx[has]
        order = np.argsort(frames[rows_s], kind="stable")
        sf = frames[rows_s][order]
        S = E[eidx[rows_s][order]].astype(np.float64)
        C = np.vstack([np.zeros((1, D)), np.cumsum(S, axis=0)])
        f = frames[idx]
        lo = np.searchsorted(sf, f - window, side="left")
        hi = np.searchsorted(sf, f + window, side="right")
        cnt = hi - lo
        g = cnt > 0
        if not g.any():
            continue
        m = (C[hi[g]] - C[lo[g]]) / cnt[g, None]
        m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-9
        out[idx[g]] = m.astype(np.float16); ok[idx[g]] = True
    return out, ok


def appearance_per_detection(ctx):
    """Notebook cell 38."""
    ctx.EMB_DIM = 0
    ctx.E_loc, ctx.emb_ok = None, None
    if "emb_idx" not in ctx.players.columns:
        ctx.players["emb_idx"] = -1
    ctx.players["emb_idx"] = ctx.players["emb_idx"].fillna(-1).astype(int)

    if ctx.REID_ACTIVE:
        ctx.E_loc, ctx.emb_ok = build_local_embeddings(ctx.players, ctx.cam_emb, ctx.EMB_WINDOW)
        ctx.EMB_DIM = ctx.E_loc.shape[1]
        print(f"Detections with an appearance vector: {ctx.emb_ok.mean() * 100:.1f}%  |  matrix {ctx.E_loc.shape}, {ctx.E_loc.nbytes / 1e6:.0f} MB")
        if ctx.emb_ok.mean() < 0.3:
            print("  ⚠ low coverage: lower REID_MIN_H / REID_MAX_OVERLAP in Step 1, or raise EMB_WINDOW")

        # sanity: do the embeddings separate the two teams? (same camera only, so camera-specific label flips cannot confuse it)
        rng = np.random.default_rng(0)
        within, between = [], []
        for cid in ctx.players["camera_id"].unique():
            m = np.where((ctx.players["camera_id"].to_numpy() == cid) & ctx.emb_ok & ctx.players["role"].isin(("team_a", "team_b")).to_numpy())[0]
            if len(m) < 50:
                continue
            m = rng.choice(m, size=min(800, len(m)), replace=False)
            X = ctx.E_loc[m].astype(np.float32)
            D_ = 1.0 - X @ X.T
            r = ctx.players["role"].to_numpy()[m]
            t = ctx.players["track_id"].to_numpy()[m]
            same_role = r[:, None] == r[None, :]
            diff_trk = t[:, None] != t[None, :]
            iu = np.triu_indices(len(m), 1)
            within.append(D_[iu][(same_role & diff_trk)[iu]]); between.append(D_[iu][(~same_role)[iu]])
        if within and between:
            w_, b_ = np.concatenate(within), np.concatenate(between)
            print(f"Embedding sanity (cosine distance, different people): same team median {np.median(w_):.2f} | other team median {np.median(b_):.2f}")
            if np.median(b_) - np.median(w_) < 0.05:
                print("  ⚠ the embeddings barely separate the teams -> wrong/ImageNet-only ReID weights in Step 1? "
                      "Appearance terms will add noise; consider USE_REID = False.")
    else:
        print("ReID off -> v4 behaviour")
