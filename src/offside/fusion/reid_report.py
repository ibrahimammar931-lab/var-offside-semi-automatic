"""Step 2 ReID self-consistency report (section F4).
Source: detection-tracking-fusion2d.ipynb cell(s) 51.
"""
import numpy as np
from .fuse_frame import _unit


def reid_self_consistency(ctx):
    """Notebook cell 51."""
    if ctx.REID_ACTIVE:
        rows = ctx.fused_df[ctx.fused_df["emb_idx"].notna() & (ctx.fused_df["emb_idx"] >= 0)]
        intra, means, nrows = {}, {}, {}
        for u, g in rows.groupby("uid"):
            e = ctx.FUSED_EMB_MAT[g["emb_idx"].astype(int).to_numpy()].astype(np.float32)
            if len(e) < 10:
                continue
            m = _unit(e.mean(0))
            if m is None:
                continue
            means[u], intra[u], nrows[u] = m, float(np.mean(1.0 - e @ m)), len(e)
        if intra:
            vals = np.array(list(intra.values()))
            print(f"UIDs with an appearance profile: {len(intra)} / {ctx.fused_df['uid'].nunique()}")
            print(f"Spread inside a UID (mean cosine distance to its own mean): median {np.median(vals):.3f} | 90th pct {np.percentile(vals, 90):.3f}")
            worst = sorted(intra, key=intra.get, reverse=True)[:8]
            print("Most spread-out UIDs (look at these first):")
            for u in worst:
                print(f"   uid {int(u):>4}  role={ctx.uid_stable_role.get(u, '?'):<10} spread={intra[u]:.3f}  rows={nrows[u]}")
            # near-identical UIDs of one team = candidates for two UIDs on one person (or genuinely look-alike teammates)
            ids = list(means)
            if len(ids) > 1:
                M = np.stack([means[u] for u in ids]); Dm = 1.0 - M @ M.T; np.fill_diagonal(Dm, 9)
                close = [(ids[a], ids[b], Dm[a, b]) for a, b in zip(*np.where(np.triu(Dm < 0.08, 1)))]
                print(f"Pairs of UIDs with almost identical mean appearance (<0.08): {len(close)}"
                      + (f"  e.g. {[(int(a), int(b), round(float(d), 3)) for a, b, d in close[:5]]}" if close else ""))
        else:
            print("No UID has enough embedded rows for a report.")
    ctx.fused_df = ctx.fused_df.drop(columns=["emb_idx"], errors="ignore")
