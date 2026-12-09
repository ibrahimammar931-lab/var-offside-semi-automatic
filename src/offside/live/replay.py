"""Live offside: frame-by-frame replay, operator triggers / kick corrections, possession timeline (section 3).
Source: pass-frames.ipynb cell(s) 9, 10.
"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import time
from .player_state import attack_dir, team_at
from .possession import FixedLagViterbi, kick_from_flight, kick_from_kink, restart_before
from .touches import assign_toucher, check_pass, is_touch, kink_at
from ..common.plotting import show


def _new_pass(ctx, a, b, now, att):
    """Possession changed from segment a to segment b (both confirmed). Builds the pass, its kick instant and checks it."""
    e_a, s_b = a["end"], b["start"]
    ta, tb = team_at(ctx, a["uid"], e_a + ctx.T0F, att), team_at(ctx, b["uid"], s_b + ctx.T0F, att)
    k = kick_from_kink(ctx, a["uid"], e_a, now)
    pa_pos = ctx.POS[e_a, ctx.U_IX[a["uid"]] - 1]
    if k is not None:
        tau, bxy, sig, how = k["tau"], (k["bx"], k["by"]), ctx.cfg.EXACT_TIME_SIGMA, "ball kink"
    else:
        fl = kick_from_flight(ctx, a["uid"], e_a, s_b, now)
        if fl is not None:
            tau, bxy, sig, how = fl[0] + ctx.T0F, tuple(fl[1]), fl[2], "flight back-extrapolated"
        else:
            nxt = next((t for t in range(e_a + 1, s_b + 1) if np.isfinite(ctx.BALL[t, 0])), s_b)
            lastb = next((ctx.BALL[t] for t in range(e_a, max(e_a - 10, -1), -1) if np.isfinite(ctx.BALL[t, 0])), pa_pos)
            tau, bxy, sig, how = e_a + 0.5 + ctx.T0F, tuple(lastb), max(ctx.cfg.EXACT_TIME_SIGMA, (nxt - e_a) / 2 / ctx.cfg.FPS), "end of possession"
    rs = restart_before(ctx, tau, bxy) if ctx.cfg.RESTART_CHECK else (None, True)
    p = dict(id=f"P{len(ctx.PASSES) + 1:03d}", kick_frame=int(round(tau)), tau=float(tau), passer=a["uid"], passer_team=ta, receiver=b["uid"],
             receiver_team=tb, receive_frame=int(s_b + ctx.T0F), ball_x=float(bxy[0]), ball_y=float(bxy[1]), kick_exact=(how == "ball kink"),
             kick_sigma_s=float(sig), kick_method=how, restart=rs[0], restart_offside=rs[1], model_frame=None, source="possession",
             note=f"kick: {how}" + (f"; restart: {rs[0]}" if rs[0] else ""))
    ctx.PASSES.append(p)
    if p["id"] in set(ctx.cfg.DROP_PASSES):
        return
    res = check_pass(ctx, p, now)
    if res is not None:
        ctx.CHECKS.append(res)
        ctx.LOG.append(f"  t={now / ctx.cfg.FPS:7.2f} s: {p['id']} kick {p['tau'] / ctx.cfg.FPS:.2f} s ({how}, σ {sig * 1000:.0f} ms)  {p['passer']}→{p['receiver']}  "
                   f"{res['status']} ({res['margin']:+.2f} m)  latency {res['latency_s']:.2f} s")


def _commit(ctx, t, s, now, att):
    """Frame index t is decided to be in state s (at time now). Tracks runs and confirmed possession segments."""
    pass  # notebook: global _owner
    ctx.COMMITTED[t] = s
    if s != ctx._run["state"]:
        ctx._run.update(state=s, start=t)
    if s == 0:
        return
    uid = ctx.UIDS[s - 1]; n = t - ctx._run["start"] + 1
    if ctx._owner is not None and ctx._owner["uid"] == uid and ctx._owner["end"] >= ctx._run["start"] - 1 - ctx.cfg.POSS_REGAIN:
        ctx._owner["end"] = t; return                            # same player still (or again, after a short loss) in possession
    if n == ctx.cfg.POSS_MIN_FRAMES:                             # a new possession is confirmed
        seg = dict(uid=uid, start=ctx._run["start"], end=t, confirmed_at=now)
        ctx.POSS_SEG.append(seg)
        if ctx._owner is not None and ctx._owner["uid"] != uid:
            _new_pass(ctx, ctx._owner, seg, now, att)
        ctx._owner = seg
    elif n > ctx.cfg.POSS_MIN_FRAMES and ctx._owner is not None and ctx._owner["uid"] == uid:
        ctx._owner["end"] = t


def replay(ctx):
    """Notebook cell 9."""
    # ---- the replay loop: frame by frame, every step only sees frames <= now
    TOUCHES, ctx.PASSES, ctx.CHECKS, ctx.LOG, ctx.POSS_SEG = [], [], [], [], []
    _pending_ball = []                                        # ball touch candidates waiting for non-maximum suppression
    _last_known = None                                         # (touch mode) last touch with a player, already in the ordered sequence
    _queue = []                                                # touches waiting to be put in order (SETTLE)
    VIT = FixedLagViterbi(ctx) if ctx.cfg.PASS_SOURCE == "possession" else None
    ctx.COMMITTED = np.full(ctx.NT, -1, int)                           # possession state of each frame once it is decided (fixed lag)
    ctx._run = dict(state=None, start=None)                        # current run of identical committed states
    ctx._owner = None                                              # last confirmed possession segment dict(uid, start, end)

    t_run = time.time()
    for now in range(ctx.F_START, ctx.F_END + 1 + ctx.SETTLE_F):
        att = attack_dir(ctx, now)
        # 1) ball touch at now - TOUCH_WIN (velocity kink of the measured ball)
        k = kink_at(ctx, now - ctx.cfg.TOUCH_WIN, now, ctx.cfg.TOUCH_MIN_PTS) if now - ctx.cfg.TOUCH_WIN >= ctx.F_START else None
        if is_touch(ctx, k):
            _pending_ball.append(k)
        for c in [c for c in _pending_ball if now - ctx.cfg.TOUCH_WIN - c["frame"] >= ctx.cfg.TOUCH_NMS]:
            _pending_ball.remove(c)
            rivals = [d for d in _pending_ball + _queue + TOUCHES if d is not c and abs(d["frame"] - c["frame"]) <= ctx.cfg.TOUCH_NMS and d.get("dv", 0) > c["dv"]]
            if not rivals:
                _queue.append(assign_toucher(ctx, dict(c, source="ball", label="touch", refined=True, released=now), ctx.cfg.TOUCH_R, now, att))
        ready = sorted([c for c in _queue if c["tau"] <= now - ctx.SETTLE_F], key=lambda c: c["tau"])
        for c in ready:
            _queue.remove(c); TOUCHES.append(c)
            if ctx.cfg.PASS_SOURCE != "touch" or c["uid"] is None:
                continue
            a = _last_known; _last_known = c                   # v1: touch A then touch B = pass A -> B
            if a is None or a["uid"] == c["uid"]:
                continue
            p = dict(id=f"P{len(ctx.PASSES) + 1:03d}", kick_frame=a["frame"], tau=a["tau"], passer=a["uid"], passer_team=a["team"],
                     receiver=c["uid"], receiver_team=c["team"], receive_frame=c["frame"], ball_x=a["bx"], ball_y=a["by"],
                     kick_exact=True, kick_sigma_s=ctx.cfg.EXACT_TIME_SIGMA, kick_method="ball kink", model_frame=None, source="ball", note="")
            p["restart"], p["restart_offside"] = restart_before(ctx, p["tau"], (p["ball_x"], p["ball_y"])) if ctx.cfg.RESTART_CHECK else (None, True)
            ctx.PASSES.append(p)
            if p["id"] in set(ctx.cfg.DROP_PASSES):
                continue
            res = check_pass(ctx, p, now)
            if res is not None:
                ctx.CHECKS.append(res)
                ctx.LOG.append(f"  t={now / ctx.cfg.FPS:7.2f} s: {p['id']} kick {p['tau'] / ctx.cfg.FPS:.2f} s  {p['passer']}→{p['receiver']}  "
                           f"{res['status']} ({res['margin']:+.2f} m)  latency {res['latency_s']:.2f} s")
        # 2) possession model: one Viterbi step, the frame POSS_LAG ago is decided
        if VIT is not None and now <= ctx.F_END:
            t = now - ctx.T0F; VIT.step(t)
            lag = int(round(ctx.cfg.POSS_LAG_S * ctx.cfg.FPS))
            if t - lag >= 0:
                _commit(ctx, t - lag, VIT.decide(lag), now, att)
            if now == ctx.F_END:                                       # end of the recording: decide the last frames with what exists
                for lg in range(min(lag, t + 1) - 1, -1, -1):
                    _commit(ctx, t - lg, VIT.decide(lg), now, att)
    print(f"replayed {ctx.F_END - ctx.F_START + 1 + ctx.SETTLE_F} frames in {time.time() - t_run:.1f} s | pass source: {ctx.cfg.PASS_SOURCE} | {len(TOUCHES)} touches, "
          f"{len(ctx.POSS_SEG)} possessions, {len(ctx.PASSES)} passes, {len(ctx.CHECKS)} checked")
    print("\n".join(ctx.LOG) if ctx.LOG else "  no pass between team-mates")
    if ctx.POSS_SEG:
        _ps = pd.DataFrame([dict(uid=s["uid"], team=team_at(ctx, s["uid"], s["start"] + ctx.T0F, ctx.ATTACK or attack_dir(ctx, ctx.F_END)), start_s=(s["start"] + ctx.T0F) / ctx.cfg.FPS,
                                 end_s=(s["end"] + ctx.T0F) / ctx.cfg.FPS, frames=s["end"] - s["start"] + 1,
                                 ball_seen=f"{np.isfinite(ctx.BALL[s['start']:s['end'] + 1, 0]).mean() * 100:.0f}%",
                                 decided_after_s=(s["confirmed_at"] - s["start"] - ctx.T0F) / ctx.cfg.FPS) for s in ctx.POSS_SEG])
        print("\npossessions (decided with a fixed lag of", ctx.cfg.POSS_LAG_S, "s):")
        print(_ps.round(2).to_string(index=False))
    if TOUCHES:
        _t = pd.DataFrame(TOUCHES)
        _t["release_delay_s"] = (_t["released"] - _t["frame"]) / ctx.cfg.FPS
        cols = [c for c in ("frame", "tau", "uid", "team", "dist", "dv", "angle", "speed_after", "release_delay_s") if c in _t]
        print("\nball kinks (touches):"); print(_t[cols].round(2).to_string(index=False))

    # ---- operator: manual triggers and kick-frame corrections (a VAR review happens after the play, so it may use later frames)
    for k_, m in enumerate(ctx.cfg.MANUAL_TRIGGERS):
        F = int(m["frame"]); now = F + ctx.SETTLE_F
        if m.get("passer") is not None and m.get("receiver") is not None:
            att = attack_dir(ctx, now); bi = ctx.BMF[np.argmin(np.abs(ctx.BMF - F))]
            p = dict(id=f"M{k_ + 1:03d}", kick_frame=F, tau=float(F), passer=int(m["passer"]), passer_team=team_at(ctx, int(m["passer"]), F, att),
                     receiver=int(m["receiver"]), receiver_team=team_at(ctx, int(m["receiver"]), F, att), receive_frame=None,
                     ball_x=float(ctx.BM.loc[bi, "x"]), ball_y=float(ctx.BM.loc[bi, "y"]), kick_exact=True, model_frame=None, source="manual", note="operator trigger")
        else:
            prev = [q for q in ctx.PASSES if q["kick_frame"] <= F and q["passer_team"] == q["receiver_team"]]
            if not prev:
                print(f"⚠ manual trigger at frame {F}: no pass between team-mates before it; give passer + receiver uids"); continue
            p = dict(max(prev, key=lambda q: q["kick_frame"])); p.update(id=f"M{k_ + 1:03d}", source="manual", note=f"last pass before frame {F}")
        r_ = check_pass(ctx, p, now)
        if r_: ctx.CHECKS.append(r_)
    for pid, F in ctx.cfg.KICK_OVERRIDE.items():
        for i_, c in enumerate(ctx.CHECKS):
            if c["id"] == pid:
                p = {k: c.get(k) for k in ("id", "passer", "passer_team", "receiver", "receiver_team", "receive_frame", "ball_x", "ball_y", "source", "model_frame")}
                p.update(kick_frame=int(F), tau=float(F), kick_exact=True, note=(c["note"] + "; kick frame set by operator").strip("; "))
                ctx.CHECKS[i_] = check_pass(ctx, p, c["decided_at"])

    ctx.tab = pd.DataFrame([{k: c.get(k) for k in ("id", "source", "kick_frame", "tau", "passer", "receiver", "status", "margin", "close_m",
                                              "latency_s", "line_source", "line_uid", "others_near", "note")} | {"warnings": "; ".join(c["warnings"])}
                        for c in ctx.CHECKS])
    if len(ctx.tab):
        ctx.tab.insert(4, "kick_method", [c.get("kick_method", "ball kink") for c in ctx.CHECKS]); ctx.tab.insert(5, "kick_sigma_ms", [round(1000 * c.get("kick_time_sigma_s", ctx.cfg.EXACT_TIME_SIGMA)) for c in ctx.CHECKS])
    print(ctx.tab.round(2).to_string(index=False) if len(ctx.tab) else "no pass between team-mates")


def possession_timeline(ctx):
    """Notebook cell 10."""
    # ---- possession timeline (what the model decided, frame by frame) with the passes
    if ctx.cfg.PASS_SOURCE == "possession" and ctx.POSS_SEG:
        fig, ax = plt.subplots(figsize=(15, 3.8)); fr = (np.arange(ctx.NT) + ctx.T0F) / ctx.cfg.FPS
        _att = ctx.ATTACK or attack_dir(ctx, ctx.F_END); _cols = {"team_a": "#1f6feb", "team_b": "#f2b705"}
        for s in ctx.POSS_SEG:
            ax.barh(0, (s["end"] - s["start"] + 1) / ctx.cfg.FPS, left=(s["start"] + ctx.T0F) / ctx.cfg.FPS, height=0.6,
                    color=_cols.get(team_at(ctx, s["uid"], s["start"] + ctx.T0F, _att), "gray"), edgecolor="k", lw=0.5)
            ax.text((s["start"] + s["end"] + 2 * ctx.T0F) / 2 / ctx.cfg.FPS, 0, str(s["uid"]), ha="center", va="center", fontsize=8)
        ax.plot(fr, np.where(np.isfinite(ctx.BALL[:, 0]), -0.6, np.nan), "|", c="k", ms=6, label="ball measured")
        for c in ctx.CHECKS:
            ax.axvline(c["tau"] / ctx.cfg.FPS, c="red" if str(c["status"]).startswith("OFF") else "green" if str(c["status"]).startswith(("onside", "NO")) else "orange", lw=1.5)
            ax.text(c["tau"] / ctx.cfg.FPS, 0.55, c["id"], fontsize=8, rotation=90, va="bottom")
        ax.set_yticks([]); ax.set_ylim(-1, 1.3); ax.set_xlabel("time (s)"); ax.legend(loc="lower right", fontsize=8)
        ax.set_title("possession (blue / yellow = team, number = UID), ball measurements (ticks), passes checked (red = offside, orange = close, green = onside / no offside)")
        fig.savefig(Path(ctx.cfg.OUT_DIR) / "possession_timeline.png", dpi=110, bbox_inches="tight"); show(); plt.close(fig)
