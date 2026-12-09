"""Live offside: events for the 3D stage -> offside_events.json, offside_checks.csv, event frames (section 5).
Source: pass-frames.ipynb cell(s) 14.
"""
from pathlib import Path
import itertools
import json
import numpy as np
from .data import find_video


def want_export(ctx, c):
    if ctx.cfg.EXPORT == "all":
        return True
    if c["status"] == "CLOSE → 3D":
        return True
    # v2.3: another attacker near the line only matters when the pass can create an offence (receiver in the opponents' half);
    # a pass between team-mates in their own half cannot involve an attacker standing 30 m away on the defenders' line
    no_offence = c["status"].startswith("onside (own half)") or c["status"].startswith("NO OFFSIDE")
    if not no_offence and any(abs(o["margin"]) <= c.get("close_m", ctx.cfg.CLOSE_M) for o in c.get("others_near", [])):
        return True
    return ctx.cfg.EXPORT == "flagged" and c["status"] == "OFFSIDE (tracking)"


def boxes_at(ctx, uid, frame):
    """{cam: dict(box, conf, video_frame, frame_used)} for one uid near one frame"""
    if ctx.members is None:
        return {}
    m = ctx.members[(ctx.members["uid"] == uid) & (ctx.members["frame_idx"].between(frame - ctx.cfg.MAX_FRAME_LOOKUP, frame + ctx.cfg.MAX_FRAME_LOOKUP))]
    m = m[m["x1"].notna()] if "x1" in m else m.iloc[0:0]
    out = {}
    for cam, g in m.groupby("camera_id"):
        r = g.iloc[np.argmin(np.abs(g["frame_idx"].to_numpy() - frame))]
        out[int(cam)] = dict(box=[round(float(r[k]), 1) for k in ("x1", "y1", "x2", "y2")],
                             conf=round(float(r.get("confidence", np.nan)), 3), frame_used=int(r["frame_idx"]),
                             video_frame=int(r["video_frame"]) if "video_frame" in r else int(r["frame_idx"]))
    return out


def choose_pair(ctx, people):
    """camera pair that sees the most (weighted) players in both views"""
    cams = sorted({c for q in people for c in q["boxes"]})
    cand = []
    pairs = itertools.combinations(cams, 2)
    if ctx.cfg.CAM_PAIR_FACING_ONLY:
        pairs = [p for p in ctx.cfg.CAM_PAIR_PREF if p[0] in cams and p[1] in cams]
    for a, b in pairs:
        sc = sum(q["weight"] for q in people if a in q["boxes"] and b in q["boxes"])
        rank = ctx.cfg.CAM_PAIR_PREF.index((a, b)) if (a, b) in ctx.cfg.CAM_PAIR_PREF else len(ctx.cfg.CAM_PAIR_PREF)
        cand.append((sc, -rank, (a, b)))
    if not cand or max(cand)[0] == 0:
        return None, 0
    sc, _, pair = max(cand)
    return list(pair), sc


def _vf(ctx, box, f0, cam):
    return int(box["video_frame"] - (box["frame_used"] - f0)) if box else int(f0 - ctx.CAM_OFF.get(cam, 0))


def kick_cameras(ctx, c, f0):
    """v2.1: cameras ranked by how well they see the KICK (passer + players near the ball), best first.
    The 3D pair is chosen from the offside line (receiver, defenders) and can be another part of the pitch."""
    P = c["players"]; bx, by = c["ball_x"], c["ball_y"]
    who = {int(c["passer"]): 3.0}
    near = sorted((np.hypot(q["x"] - bx, q["y"] - by), u) for u, q in P.items() if u != c["passer"])
    for d, u in near[:3]:
        if d <= ctx.cfg.KICK_CAM_NEAR_M:
            who.setdefault(int(u), 1.0)
    score, pbox = {}, {}
    for u, w in who.items():
        for cam, b in boxes_at(ctx, u, f0).items():
            x1, y1, x2, y2 = b["box"]
            edge = 0.5 if (x1 < 8 or x2 > 1912 or y1 < 8 or y2 > 1072) else 1.0      # cut by the image border
            score[cam] = score.get(cam, 0.0) + w * edge
            if u == c["passer"]:
                pbox[cam] = b
    if score:
        ranked = sorted(score, key=lambda k: (-score[k], -(pbox[k]["box"][3] - pbox[k]["box"][1]) if k in pbox else 0))
        why = {k: ("passer boxed" if k in pbox else "players near the ball boxed") for k in ranked}
    else:                                                          # nobody boxed: cameras whose players were near the ball just before (causal)
        why, ranked = {}, []
        if ctx.members is not None:
            m = ctx.members[ctx.members["frame_idx"].between(f0 - int(ctx.cfg.FPS), f0)]
            pos = ctx.pl[["frame_idx", "uid", "world_x", "world_y"]]
            m = m.merge(pos, on=["frame_idx", "uid"], how="inner")
            if len(m):
                m = m.assign(d=np.hypot(m["world_x"] - bx, m["world_y"] - by))
                d = m.groupby("camera_id")["d"].min().sort_values()
                ranked = [int(k) for k in d.index if d[k] <= 2 * ctx.cfg.KICK_CAM_NEAR_M]
                why = {k: "players near the ball seen just before" for k in ranked}
    return [dict(cam=int(k), video_frame=_vf(ctx, pbox.get(k), f0, k), why=why[k], score=round(score.get(k, 0.0), 2)) for k in ranked]


def write_frames(ctx, ev, folder):
    try:
        import cv2
    except ImportError:
        return "opencv missing"
    folder.mkdir(parents=True, exist_ok=True); msgs = []
    for cam in ev["camera_pair"]:
        vf0 = ev["frames"][str(cam)]["video_frame"]; v = find_video(ctx, cam)
        if v is None:
            msgs.append(f"cam{cam}: video {ctx.cfg.VIDEO_NAMES[cam]} not found"); continue
        cap = cv2.VideoCapture(str(v)); files = []
        for vf in range(vf0 - ctx.cfg.FRAME_HALF, vf0 + ctx.cfg.FRAME_HALF + 1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, vf); ok, im = cap.read()
            if ok:
                fn = folder / f"cam{cam}_frame_{vf:06d}.jpg"; cv2.imwrite(str(fn), im, [cv2.IMWRITE_JPEG_QUALITY, 97]); files.append(fn.name)
        cap.release()
        ev["frames"][str(cam)]["file"] = f"{folder.name}/cam{cam}_frame_{vf0:06d}.jpg" if files else None
        ev["frames"][str(cam)]["files"] = [f"{folder.name}/{f}" for f in files]
    return "; ".join(msgs)


def make_event(ctx, c):
    P = c["players"]; s = c["direction"]; f0 = int(round(c["tau"]))
    pick = {c["receiver"]: ("receiver", 3)}
    for o in c["others_near"]:
        pick.setdefault(o["uid"], ("attacker_near_line", 1))
    deep = c["defenders"][:max(ctx.cfg.LINE_DEFENDERS, 2)]
    for k, u in enumerate(deep):
        pick.setdefault(u, ("last_defender" if k == 0 else "second_last_defender", 3 if k == 1 else 2))
    for u in c["defenders"][2:]:
        if abs(s * P[u]["x"] - s * c["line_x"]) <= ctx.cfg.CLOSE_M:
            pick.setdefault(u, ("defender_near_line", 1))
    people = []
    for u, (why, w) in pick.items():
        q = P[u]
        people.append(dict(uid=int(u), team=q["team"], role=q["role"], role_in_event=why, weight=w,
                           x=round(q["x"], 3), y=round(q["y"], 3), vx=round(q["vx"], 3), vy=round(q["vy"], 3),
                           boxes=boxes_at(ctx, u, f0)))
    pair, score = choose_pair(ctx, people)
    kc = kick_cameras(ctx, c, f0)
    no_offside = c["status"].startswith("onside (own half)") or c["status"].startswith("NO OFFSIDE")
    if (no_offside or pair is None) and kc:                     # v2.2: nothing to measure on the line -> the pair follows the kick
        k0 = kc[0]["cam"]
        fp = next((p for p in ctx.cfg.CAM_PAIR_PREF if k0 in p), None)
        if fp:
            pair, score = list(fp), sum(q["weight"] for q in people if fp[0] in q["boxes"] and fp[1] in q["boxes"])
    late = (c["decided_at"] - c["tau"]) / ctx.cfg.FPS > ctx.cfg.LIVE_FRAME_BUFFER_S
    ev = dict(id=c["id"], source=c["source"], note=c["note"] + ("; kick older than the live frame buffer" if late else ""),
              kick_method=c.get("kick_method", "ball kink"), restart=c.get("restart"),
              decided_at_frame=int(c["decided_at"]), latency_s=c["latency_s"], kick_frame=f0, kick_time_s=round(c["t_kick"], 4),
              kick_subframe=round(c["tau"] - f0, 3), kick_exact=bool(c.get("kick_exact", True)),
              kick_time_sigma_s=float(c.get("kick_time_sigma_s", ctx.cfg.EXACT_TIME_SIGMA)), attack_team=c["passer_team"], direction=int(s),
              passer=int(c["passer"]), receiver=int(c["receiver"]), ball=dict(x=round(c["ball_x"], 3), y=round(c["ball_y"], 3)),
              tracking=dict(status=c["status"], margin_m=None if not np.isfinite(c["margin"]) else round(c["margin"], 3),
                            line_x=round(c["line_x"], 3), line_source=c["line_source"], line_uid=c["line_uid"],
                            close_m=round(c.get("close_m", ctx.cfg.CLOSE_M), 3),
                            warnings=c["warnings"]),
              all_defenders=[dict(uid=int(u), x=round(P[u]["x"], 3), y=round(P[u]["y"], 3)) for u in c["defenders"]],
              camera_pair=pair, pair_source=('kick' if pair and kc and kc[0]['cam'] in pair and no_offside else 'offside line'),
              pair_score=score, kick_cams=kc, frames={}, players=[])
    if pair:
        for cam in pair:
            vfs = [q["boxes"][cam]["video_frame"] - (q["boxes"][cam]["frame_used"] - f0) for q in people if cam in q["boxes"]]
            kv = [k["video_frame"] for k in kc if k["cam"] == cam]
            vf = int(np.median(vfs)) if vfs else (kv[0] if kv else int(f0 - ctx.CAM_OFF.get(cam, 0)))
            ev["frames"][str(cam)] = dict(video_frame=vf, video=ctx.cfg.VIDEO_NAMES[cam], file=None)
    for q in people:
        q2 = dict(q); q2["boxes"] = {str(k): v for k, v in q["boxes"].items()}
        q2["in_pair"] = bool(pair) and all(k in q["boxes"] for k in pair)
        ev["players"].append(q2)
    return ev


def write_events(ctx):
    """Notebook cell 14."""

    ctx.EVENTS = [make_event(ctx, c) for c in ctx.CHECKS if want_export(ctx, c) and np.isfinite(c.get("margin", np.nan))]
    for ev in ctx.EVENTS:
        if ctx.cfg.WRITE_FRAMES and ev["camera_pair"]:
            msg = write_frames(ctx, ev, Path(ctx.cfg.OUT_DIR) / f"event_{ev['id']}")
            if msg:
                print(f"  {ev['id']}: {msg} (notebook 4 will read the frames from the videos)")
    doc = dict(version=1, fps=ctx.cfg.FPS, pitch=[ctx.cfg.PITCH_L, ctx.cfg.PITCH_W], attack=ctx.ATTACK, events=ctx.EVENTS,

               fusion_dir=ctx.cfg.FUSION_DIR, created_by="offside live notebook", mode="live replay")
    Path(ctx.cfg.OUT_DIR, "offside_events.json").write_text(json.dumps(doc, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    ctx.tab.to_csv(Path(ctx.cfg.OUT_DIR) / "offside_checks.csv", index=False)
    print(f"\n{len(ctx.EVENTS)} event(s) written to {ctx.cfg.OUT_DIR}/offside_events.json (EXPORT = '{ctx.cfg.EXPORT}')")
    for ev in ctx.EVENTS:
        seen = sum(q["in_pair"] for q in ev["players"])
        print(f"  {ev['id']}: decided {ev['latency_s']:.2f} s after the kick | kick frame {ev['kick_frame']} ({ev['kick_subframe']:+.2f}), receiver {ev['receiver']}, tracking "
              f"{ev['tracking']['status']} ({ev['tracking']['margin_m']} m) | 3D pair {ev['camera_pair']} (from the {ev['pair_source']}): {seen}/{len(ev['players'])} players in both views"
              f" | kick seen by {[k['cam'] for k in ev['kick_cams']] or 'no camera (passer not boxed)'}")
        for q in ev["players"]:
            if not q["in_pair"]:
                print(f"      uid {q['uid']} ({q['role_in_event']}) is not in both cameras -> notebook 4 uses its tracking position")
