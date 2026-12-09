"""Live offside: player state at any instant from frames up to 'now' (short-lag Kalman + RTS), attacking direction (section 2).
Source: pass-frames.ipynb cell(s) 5.
"""
import numpy as np


def _cv_smooth(ctx, f, Z, V):
    """CV Kalman + RTS on one player's measurements; returns smoothed states (n, 4) [x, y, vx, vy]"""
    n = len(f); q = ctx.cfg.LIVE_ACCEL_STD ** 2; H = np.hstack([np.eye(2), np.zeros((2, 2))])
    xf = np.zeros((n, 4)); Pf = np.zeros((n, 4, 4)); xp = np.zeros((n, 4)); Pp = np.zeros((n, 4, 4)); Fs = np.zeros((n, 4, 4))
    x = np.array([Z[0, 0], Z[0, 1], 0.0, 0.0]); P = np.diag([V[0, 0], V[0, 1], 16.0, 16.0])
    for i in range(n):
        dt = 0.0 if i == 0 else (f[i] - f[i - 1]) / ctx.cfg.FPS
        F = np.eye(4); F[0, 2] = F[1, 3] = dt
        Q = np.zeros((4, 4)); Q[0, 0] = Q[1, 1] = q * dt ** 4 / 4; Q[0, 2] = Q[2, 0] = Q[1, 3] = Q[3, 1] = q * dt ** 3 / 2; Q[2, 2] = Q[3, 3] = q * dt ** 2
        if i > 0:
            x = F @ x; P = F @ P @ F.T + Q
        Fs[i], xp[i], Pp[i] = F, x, P
        R = np.diag(V[i]); S = P[:2, :2] + R; K = P[:, :2] @ np.linalg.inv(S)
        x = x + K @ (Z[i] - x[:2]); P = (np.eye(4) - K @ H) @ P
        xf[i], Pf[i] = x, P
    xs = xf.copy(); Ps = Pf.copy()
    for i in range(n - 2, -1, -1):
        G = Pf[i] @ Fs[i + 1].T @ np.linalg.inv(Pp[i + 1]); xs[i] = xf[i] + G @ (xs[i + 1] - xp[i + 1]); Ps[i] = Pf[i] + G @ (Ps[i + 1] - Pp[i + 1]) @ G.T
    return xs


def state_at(ctx, uid, tau, now, hist_s=None):
    """[x, y, vx, vy] of a player at time tau (in frames, may be fractional) from his measurements in [tau - hist, now]; None if absent"""
    r = ctx.PLR.get(uid)
    if r is None:
        return None
    hist = int((ctx.cfg.LIVE_HIST_S if hist_s is None else hist_s) * ctx.cfg.FPS)
    m = (r["f"] >= tau - hist) & (r["f"] <= now)
    if m.sum() == 0:
        return None
    f, Z, V = r["f"][m], r["xy"][m], r["var"][m]
    if np.min(np.abs(f - tau)) > ctx.cfg.MAX_FRAME_LOOKUP + 0.5 and not (f.min() <= tau <= f.max()):
        return None                                        # not tracked around tau
    xs = _cv_smooth(ctx, f, Z, V)
    i = int(np.clip(np.searchsorted(f, tau, side="right") - 1, 0, len(f) - 1))
    dt = (tau - f[i]) / ctx.cfg.FPS
    return np.array([xs[i, 0] + xs[i, 2] * dt, xs[i, 1] + xs[i, 3] * dt, xs[i, 2], xs[i, 3]])


def role_at(ctx, uid, tau):
    r = ctx.PLR[uid]
    if ctx.ROLE_COL == "role_live":                                   # live label: the last one decided at or before tau
        i = max(int(np.searchsorted(r["f"], tau, side="right")) - 1, 0)
    else:
        i = int(np.argmin(np.abs(r["f"] - tau)))
    return r["role"][i]


def attack_dir(ctx, now):
    pass  # notebook: global ATTACK
    if ctx.ATTACK:
        return ctx.ATTACK
    w_end = min(now, ctx.F_START + ctx.cfg.LIVE_WARMUP_S * ctx.cfg.FPS)
    sub = ctx.pl[(ctx.pl["frame_idx"] <= w_end) & ctx.pl[ctx.ROLE_COL].isin(ctx.TEAMS)]
    mx = {t: sub.loc[sub[ctx.ROLE_COL] == t, "world_x"].mean() for t in ctx.TEAMS}
    low = min(ctx.TEAMS, key=lambda t: mx[t]); est = {low: +1, [t for t in ctx.TEAMS if t != low][0]: -1}
    if now >= ctx.F_START + ctx.cfg.LIVE_WARMUP_S * ctx.cfg.FPS:
        ctx.ATTACK = est
        print(f"  attacking direction fixed after the warm-up: {est} (mean x {mx['team_a']:.1f} / {mx['team_b']:.1f} m)")
    return est


def team_at(ctx, uid, tau, att):
    """a goalkeeper belongs to the team defending the goal he stands in front of at that moment"""
    r = role_at(ctx, uid, tau)
    if r in ctx.TEAMS:
        return r
    if r == "unknown":                                            # live label not decided yet: in no team (not an attacker, not a defender)
        return None
    s_ = state_at(ctx, uid, tau, tau + 1)
    left = (s_[0] if s_ is not None else ctx.PLR[uid]["xy"][0, 0]) < ctx.cfg.PITCH_L / 2
    return [t for t in ctx.TEAMS if att[t] == (+1 if left else -1)][0]


def players_at(ctx, tau, now, hist_s=None):
    """every player tracked around tau, at tau exactly (fractional frame), from frames <= now"""
    out = {}
    for u in ctx.PLR:
        st = state_at(ctx, u, tau, now, hist_s)
        if st is not None:
            out[u] = dict(uid=u, x=st[0], y=st[1], vx=st[2], vy=st[3], role=role_at(ctx, u, tau))
    return out


def init_attack(ctx):
    """Notebook cell 5."""

    # attacking direction: from the config (live: known before kick-off) or estimated from the warm-up only
    ctx.ATTACK = dict(ctx.cfg.ATTACK_DIR) if ctx.cfg.ATTACK_DIR else None
    print(f"short-lag smoother ready: history {ctx.cfg.LIVE_HIST_S} s, accel std {ctx.cfg.LIVE_ACCEL_STD} m/s²")
