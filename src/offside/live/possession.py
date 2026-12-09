"""Live offside: fixed-lag possession model, kick instant of a pass, restarts without offside (section 3a).
Source: pass-frames.ipynb cell(s) 8.
"""
import numpy as np
from .touches import is_touch, kink_at


def _dense_positions(ctx):
    P = np.full((ctx.NT, len(ctx.UIDS), 2), np.nan); last = np.full((len(ctx.UIDS),), -10 ** 9)
    for u, r in ctx.PLR.items():
        P[r["f"] - ctx.T0F, ctx.U_IX[u] - 1] = r["xy"]
    # causal hold: a missing frame keeps the last position for at most POSS_HOLD frames
    out = P.copy(); age = np.zeros(len(ctx.UIDS), int) + 10 ** 6
    for t in range(ctx.NT):
        m = np.isfinite(P[t, :, 0]); age[m] = 0; age[~m] += 1
        if t > 0:
            hold = ~m & (age <= ctx.cfg.POSS_HOLD)
            out[t, hold] = out[t - 1, hold]
    return out


def poss_emission(ctx, t):
    """log-likelihood of every state at frame index t (0 = flight, k = UIDS[k-1])."""
    E = np.full(ctx.NS, -50.0)
    s2 = ctx.cfg.POSS_SIGMA ** 2; logn = -np.log(2 * np.pi * s2)
    have = np.isfinite(ctx.POS[t, :, 0])
    if np.isfinite(ctx.BALL[t, 0]):
        d2 = ((ctx.POS[t] - ctx.BALL[t]) ** 2).sum(1)
        e = logn - d2 / (2 * s2)
        if np.isfinite(ctx.BVEL[t, 0]):
            rv = np.linalg.norm(np.nan_to_num(ctx.VEL[t]) - ctx.BVEL[t], axis=1)
            e = e - np.maximum(0.0, rv - ctx.cfg.POSS_REL_SPEED) ** 2 / (2 * ctx.cfg.POSS_REL_SPEED_SIGMA ** 2)
        E[1:] = np.where(have, e, -50.0)
        E[0] = logn - ctx.cfg.POSS_FREE_R ** 2 / (2 * s2)
    else:
        E[1:] = np.where(have, np.log(ctx.cfg.P_MISS_POSS), -50.0); E[0] = np.log(ctx.cfg.P_MISS_FLIGHT)
    return E


def poss_transition(ctx, t):
    L = np.full((ctx.NS, ctx.NS), -np.inf)
    stay = np.log(1 - ctx.cfg.POSS_P_CHANGE)
    np.fill_diagonal(L, stay)
    L[1:, 0] = np.log(ctx.cfg.POSS_P_CHANGE)                          # kick / loss
    L[0, 1:] = np.log(ctx.cfg.POSS_P_CHANGE)                          # reception
    P = ctx.POS[t]; ok = np.isfinite(P[:, 0])
    D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1)); D[~ok] = np.inf; D[:, ~ok] = np.inf
    sw = (D <= ctx.cfg.POSS_SWITCH_R); np.fill_diagonal(sw, False)
    L[1:, 1:] = np.where(sw, np.log(ctx.cfg.POSS_P_SWITCH), L[1:, 1:])
    return L


class FixedLagViterbi:
    def __init__(self, ctx):
        self.ctx = ctx
        self.delta = None; self.back = []
    def step(self, t):
        E = poss_emission(self.ctx, t)
        if self.delta is None:
            self.delta = E + np.r_[0.0, np.full(self.ctx.NS - 1, np.log(1.0 / self.ctx.NS))]; self.back.append(np.arange(self.ctx.NS))
        else:
            M = self.delta[:, None] + poss_transition(self.ctx, t)
            self.back.append(np.argmax(M, 0)); self.delta = M.max(0) + E
            self.delta -= self.delta.max()
    def decide(self, lag):
        """state of frame index len(back)-1-lag, by backtracking from the best current state"""
        s = int(np.argmax(self.delta)); n = len(self.back) - 1
        for k in range(n, n - lag, -1):
            s = int(self.back[k][s])
        return s


# ---- kick instant of a possession-detected pass
def kick_from_flight(ctx, a_uid, e_a, s_b, now):
    """Kick time from the flight: constant-velocity line through the measured ball frames after the passer's last possession frame,
    back-extrapolated to the instant it passes closest to the passer. Returns (tau, ball_xy, sigma_s) or None."""
    ks = [t for t in range(e_a + 1, min(s_b, e_a + 1 + ctx.cfg.KICK_FLIGHT_MAX), 1) if t + ctx.T0F <= now and np.isfinite(ctx.BALL[t, 0])]
    if len(ks) < ctx.cfg.KICK_FLIGHT_MIN:
        return None
    kk = np.array(ks, float); A = np.c_[np.ones_like(kk), kk]
    c, *_ = np.linalg.lstsq(A, ctx.BALL[ks], rcond=None); res = ctx.BALL[ks] - A @ c
    sp = np.linalg.norm(c[1]) * ctx.cfg.FPS
    if sp < ctx.cfg.TOUCH_MIN_SPEED:
        return None
    grid = np.arange(max(0, e_a - ctx.cfg.KICK_BACK_MAX), ks[0] + 0.01, 0.1)
    pa = np.array([ctx.POS[int(round(g)), ctx.U_IX[a_uid] - 1] for g in grid])
    line = c[0] + np.outer(grid, c[1]); d = np.linalg.norm(line - pa, axis=1)
    if not np.isfinite(d).any():
        return None
    i = int(np.nanargmin(d))
    if d[i] > ctx.cfg.TOUCH_R * 1.5:
        return None
    rms = float(np.sqrt((res ** 2).sum(1).mean()))
    sig = float(np.hypot(0.04, (rms + 0.3) / sp))                  # line noise + the passer's foot is ~0.3 m from his tracked centre
    return float(grid[i]), line[i], sig


def kick_from_kink(ctx, a_uid, e_a, now):
    """The passer's kick as a measured ball kink: searched from KICK_BACK_MAX frames before the end of his possession (a slow pass stays
    near his feet for a while, so the possession ends late) to KICK_KINK_SEARCH after it. A kink counts only if its own fitted instant lies
    on the frame tested (not clipped: otherwise the two line fits straddle the wrong frames) and the ball is at the passer's feet then.
    Among those, the EARLIEST whose velocity change is at least KICK_DV_FRAC of the strongest wins: a pass is much stronger than the
    dribbling touches before it, and kinks after it are measurement noise during the flight. Returns the kink dict or None."""
    found = []
    for t in range(e_a - ctx.cfg.KICK_BACK_MAX, e_a + ctx.cfg.KICK_KINK_SEARCH + 1):
        k = kink_at(ctx, t + ctx.T0F, now, ctx.cfg.TOUCH_MIN_PTS)
        if not is_touch(ctx, k) or abs(k["tau"] - (t + ctx.T0F)) > 0.99 or k["speed_after"] < ctx.cfg.TOUCH_MIN_SPEED:
            continue
        ti = int(np.clip(round(k["tau"]) - ctx.T0F, 0, ctx.NT - 1)); pa = ctx.POS[ti, ctx.U_IX[a_uid] - 1]
        if not np.isfinite(pa[0]) or np.hypot(k["bx"] - pa[0], k["by"] - pa[1]) > ctx.cfg.TOUCH_R:
            continue
        found.append(k)
    if not found:
        return None
    top = max(k["dv"] for k in found)
    return min((k for k in found if k["dv"] >= ctx.cfg.KICK_DV_FRAC * top), key=lambda k: k["tau"])


def restart_before(ctx, tau, kick_xy):
    """Type of restart that the kick at tau (frames) is, from the ball before it. Returns (type or None, offside_applies)."""
    t = int(np.floor(tau)) - ctx.T0F; L, Wd = ctx.cfg.PITCH_L, ctx.cfg.PITCH_W
    w0 = max(0, t - int(ctx.cfg.RESTART_OUT_S * ctx.cfg.FPS))
    pre = ctx.BALL[w0:max(w0, t - 1)]; pre = pre[np.isfinite(pre[:, 0])]
    bx, by = kick_xy
    near_corner = min(np.hypot(bx - cx, by - cy) for cx, cy in ctx.CORNERS) <= ctx.cfg.RESTART_CORNER_R
    in_goal_area = (min(bx, L - bx) <= 5.5 + 0.5) and (Wd / 2 - 9.16 - 0.5 <= by <= Wd / 2 + 9.16 + 0.5)
    near_touch = min(by, Wd - by) <= ctx.cfg.RESTART_TOUCH_M
    out = len(pre) and ((pre[:, 1] < -ctx.cfg.RESTART_OUT_M) | (pre[:, 1] > Wd + ctx.cfg.RESTART_OUT_M) |
                        (pre[:, 0] < -ctx.cfg.RESTART_OUT_M) | (pre[:, 0] > L + ctx.cfg.RESTART_OUT_M)).any()
    s0 = max(0, t - int(ctx.cfg.RESTART_STILL_S * ctx.cfg.FPS))
    win = ctx.BALL[s0:max(s0, t - 1)]; fin = np.isfinite(win[:, 0])
    still = fin.sum() >= 0.6 * max(len(win), 1) and fin.sum() >= 5 and \
        np.max(np.linalg.norm(win[fin] - np.median(win[fin], 0), axis=1)) <= ctx.cfg.RESTART_STILL_M
    held = ctx.BALL_Z is not None and still and np.nanmedian(ctx.BALL_Z[s0:max(s0, t - 1)]) > 0.5 if ctx.BALL_Z is not None else False
    if near_corner and (still or out):
        return "corner kick", False
    if near_touch and (out or held or (still and min(by, Wd - by) <= 0.5)):
        return "throw-in", False
    if in_goal_area and (out or (still and not held)):
        return "goal kick", False
    if still and np.hypot(bx - L / 2, by - Wd / 2) <= 1.5:
        return "kick-off", True
    if still and not held:
        return "free kick", True                                  # offside applies to free kicks: checked, but flagged
    return None, True


def init_possession(ctx):
    """Notebook cell 8."""
    # ---- 3a. Possession model (live, fixed lag): who has the ball, frame by frame, even while the ball is not detected
    # States: 0 = ball in flight / loose, 1..U = player u has it (ball at his feet). Observations per frame: the MEASURED ball (if any) and
    # every player's raw fused position (held POSS_HOLD frames when a measurement is missing). Emissions:
    #   possession by u : ball within ~POSS_SIGMA of u (Gaussian), and moving with him (ball speed relative to u beyond POSS_REL_SPEED is penalised)
    #   flight          : constant density, equal to the possession density at POSS_FREE_R (ball further than that from everyone -> flight)
    #   ball missing    : P_MISS_POSS for a possession state (feet / bodies hide it), P_MISS_FLIGHT for flight
    # Transitions: stay; u -> flight (kick); flight -> v (reception); u -> v directly only when u and v are within POSS_SWITCH_R (tackle,
    # one-touch pass at close range). Decoding: forward Viterbi every frame; the state of frame now - POSS_LAG is fixed by backtracking from
    # the best state at `now` (fixed-lag decision: a live system knows who had the ball POSS_LAG after the fact).
    ctx.UIDS = sorted(ctx.PLR); ctx.U_IX = {u: k + 1 for k, u in enumerate(ctx.UIDS)}; ctx.NS = len(ctx.UIDS) + 1
    ctx.T0F = ctx.F_START; ctx.NT = ctx.F_END - ctx.F_START + 1
    ctx.POS = _dense_positions(ctx)
    ctx.VEL = np.full_like(ctx.POS, np.nan)                                   # causal player velocity: difference over the last 5 frames
    ctx.VEL[5:] = (ctx.POS[5:] - ctx.POS[:-5]) / 5 * ctx.cfg.FPS
    ctx.BALL = np.full((ctx.NT, 2), np.nan); ctx.BALL[ctx.BMF - ctx.T0F] = ctx.BMXY
    ctx.BVEL = np.full((ctx.NT, 2), np.nan)                                   # causal ball velocity: line fit on the measured frames of [t-4, t]
    for t in range(ctx.NT):
        if not np.isfinite(ctx.BALL[t, 0]):
            continue
        ks = [k for k in range(max(0, t - 4), t + 1) if np.isfinite(ctx.BALL[k, 0])]
        if len(ks) >= 2:
            kk = np.array(ks, float); A = np.c_[np.ones_like(kk), kk - kk.mean()]
            ctx.BVEL[t] = np.linalg.lstsq(A, ctx.BALL[ks], rcond=None)[0][1] * ctx.cfg.FPS

    # ---- restarts without offside (law 11: goal kick, throw-in, corner kick)
    ctx.CORNERS = [(0, 0), (0, ctx.cfg.PITCH_W), (ctx.cfg.PITCH_L, 0), (ctx.cfg.PITCH_L, ctx.cfg.PITCH_W)]
    ctx.BALL_Z = None
    if "ball_z" in ctx.ball.columns:
        ctx.BALL_Z = np.full(ctx.NT, np.nan); _bz = ctx.ball[["frame_idx", "ball_z"]].dropna()
        _bz = _bz[(_bz["frame_idx"] >= ctx.F_START) & (_bz["frame_idx"] <= ctx.F_END)]
        ctx.BALL_Z[_bz["frame_idx"].to_numpy(int) - ctx.T0F] = _bz["ball_z"].to_numpy(float)
