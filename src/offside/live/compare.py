"""Live offside: live decision vs the offline answer (section 4).
Source: pass-frames.ipynb cell(s) 12.
"""
import numpy as np
import pandas as pd
from .touches import check_pass


def compare_offline(ctx):
    """Notebook cell 12."""
    if ctx.cfg.COMPARE_OFFLINE and ctx.CHECKS:
        rows_ = []
        for c in [c for c in ctx.CHECKS if np.isfinite(c.get("margin", np.nan))]:
            p = {k: c.get(k) for k in ("id", "kick_frame", "tau", "passer", "passer_team", "receiver", "receiver_team", "ball_x", "ball_y", "kick_exact",
                                        "kick_sigma_s", "restart", "restart_offside")}
            off = check_pass(ctx, dict(p), 10 ** 9, hist_s=1e6)
            rows_.append(dict(id=c["id"], live_status=c["status"], live_margin=c["margin"], offline_status=off["status"] if off else None,
                              offline_margin=off["margin"] if off else np.nan, latency_s=c["latency_s"]))
        cmp_ = pd.DataFrame(rows_); cmp_["diff_cm"] = (cmp_["live_margin"] - cmp_["offline_margin"]) * 100
        print(cmp_.round(2).to_string(index=False))
        print(f"\nmargin difference live vs offline: median {cmp_['diff_cm'].abs().median():.1f} cm, max {cmp_['diff_cm'].abs().max():.1f} cm | "
              f"status changed for {(cmp_['live_status'] != cmp_['offline_status']).sum()} of {len(cmp_)} passes")
