"""Live offside: ball kinks (touches) and the offside check of one pass (section 3).
Source: pass-frames.ipynb cell(s) 7.
"""
import numpy as np
from .player_state import attack_dir, players_at, team_at


def kink_at(ctx, t, now, min_pts):
    """velocity change of the measured ball at frame t, using only measurements <= now"""
    W = ctx.cfg.TOUCH_WIN
    mb = (ctx.BMF >= t - W) & (ctx.BMF <= t - 1); ma = (ctx.BMF >= t + 1) & (ctx.BMF <= min(t + W, now))
    if mb.sum() < min_pts or ma.sum() < min_pts:
        return None
    def fit(m):
        fr = ctx.BMF[m].astype(float); c = fr.mean(); A = np.c_[np.ones_like(fr), fr - c]
        sol, *_ = np.linalg.lstsq(A, ctx.BMXY[m], rcond=None); return sol[0], sol[1], c
    pb, vb, cb = fit(mb); pa, va, ca = fit(ma)
    vb_s, va_s = vb * ctx.cfg.FPS, va * ctx.cfg.FPS
    dv = float(np.linalg.norm(va_s - vb_s)); sb, sa = np.linalg.norm(vb_s), np.linalg.norm(va_s)
    ang = float(np.degrees(np.arccos(np.clip(vb_s @ va_s / (sb * sa + 1e-9), -1, 1)))) if sb > 0.5 and sa > 0.5 else 0.0
    a0 = pb - vb * cb; a1 = pa - va * ca; dvv = va - vb
    tau = float(np.clip(-(a1 - a0) @ dvv / (dvv @ dvv + 1e-12), t - 1, t + 1))
    return dict(frame=t, tau=tau, dv=dv, angle=ang, speed_before=float(sb), speed_after=float(sa),
                bx=float((a0 + vb * tau)[0]), by=float((a0 + vb * tau)[1]))


def is_touch(ctx, k):
    return k is not None and (k["dv"] >= ctx.cfg.TOUCH_DV or (k["angle"] >= ctx.cfg.TOUCH_ANGLE_DEG and max(k["speed_before"], k["speed_after"]) >= ctx.cfg.TOUCH_MIN_SPEED))


def assign_toucher(ctx, c, radius, now, att):
    if not np.isfinite(c.get("bx", np.nan)):
        c.update(uid=None, dist=np.nan, team=None); return c
    P = players_at(ctx, c["tau"], now)
    d = sorted(((np.hypot(p["x"] - c["bx"], p["y"] - c["by"]), u) for u, p in P.items()), key=lambda z: z[0])
    c["uid"] = int(d[0][1]) if d and d[0][0] <= radius else None
    c["dist"] = float(d[0][0]) if d else np.nan
    c["team"] = team_at(ctx, c["uid"], c["tau"], att) if c["uid"] is not None else None
    return c


# ---- offside check of one pass, at time `now`
def check_pass(ctx, p, now, hist_s=None):
    att = attack_dir(ctx, now); T = p["passer_team"]
    if T not in ctx.TEAMS or p["receiver_team"] != T:
        return None
    s = att[T]; P = players_at(ctx, p["tau"], now, hist_s)
    for q in P.values():
        q["team"] = team_at(ctx, q["uid"], p["tau"], att)
    att_pl = [q for q in P.values() if q["team"] == T and q["uid"] != p["passer"]]
    dfn = sorted([q for q in P.values() if q["team"] not in (T, None)], key=lambda q: -s * q["x"])
    res = dict(p, t_kick=p["tau"] / ctx.cfg.FPS, direction=s, n_defenders=len(dfn), warnings=[], decided_at=now,
               latency_s=round((now - p["tau"]) / ctx.cfg.FPS, 2))
    if p.get("restart") and not p.get("restart_offside", True):       # v2: goal kick / corner / throw-in -> no offside offence
        res.update(status=f"NO OFFSIDE ({p['restart']})", margin=np.nan, line_x=np.nan, line_source=None, line_uid=None, last_uid=None,
                   others_near=[], players=P, defenders=[q["uid"] for q in dfn]); return res
    if p.get("restart"):
        res["warnings"].append(f"set piece: {p['restart']} (offside applies)")
    if len(dfn) < 2:
        res.update(status="NO LINE", margin=np.nan); res["warnings"].append("fewer than 2 defenders tracked at the kick"); return res
    if len(dfn) < 8:
        res["warnings"].append(f"only {len(dfn)} defenders tracked at the kick: the line may be missing someone")
    line_def = dfn[1]; line = s * line_def["x"]; line_src = "defender"
    if ctx.cfg.BALL_LINE and s * p["ball_x"] > line:
        line, line_src = s * p["ball_x"], "ball"
    for q in att_pl:
        q["margin"] = s * q["x"] - line; q["in_opp_half"] = s * q["x"] > s * ctx.cfg.PITCH_L / 2
    rec = P.get(p["receiver"])
    if rec is None:
        res.update(status="RECEIVER MISSING", margin=np.nan)
    else:
        m = s * rec["x"] - line
        t_sig = float(p.get("kick_sigma_s", ctx.cfg.EXACT_TIME_SIGMA))      # v2: kick time from the flight / end of possession is less sure
        rel_v = abs(s * (rec["vx"] - (line_def["vx"] if line_src == "defender" else 0.0)))
        close = ctx.cfg.CLOSE_M + 2 * t_sig * rel_v
        res.update(close_m=float(close), kick_time_sigma_s=t_sig)
        status = ("onside (own half)" if not s * rec["x"] > s * ctx.cfg.PITCH_L / 2 else "OFFSIDE (tracking)" if m > close
                  else "onside" if m < -close else "CLOSE → 3D")
        res.update(status=status, margin=float(m))
    others = [q for q in att_pl if q["uid"] != p["receiver"] and q["in_opp_half"] and q["margin"] > -ctx.cfg.CLOSE_M]
    res.update(line_x=float(line * s), line_source=line_src, line_uid=int(line_def["uid"]), last_uid=int(dfn[0]["uid"]),
               others_near=[dict(uid=q["uid"], margin=round(float(q["margin"]), 2)) for q in others], players=P,
               defenders=[q["uid"] for q in dfn])
    return res


def init_touches(ctx):
    """Notebook cell 7."""

    ctx.SETTLE_F = ctx.cfg.TOUCH_WIN + ctx.cfg.TOUCH_NMS + 2
    print(f"touches from the ball only | a touch is confirmed {(ctx.cfg.TOUCH_WIN + ctx.cfg.TOUCH_NMS) / ctx.cfg.FPS:.2f} s after it")
