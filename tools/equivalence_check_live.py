"""Equivalence test of stage 3 (live offside) on a SYNTHETIC fusion output (CPU, seconds): the notebook's cells (exec'd from the
.ipynb) and offside.live run on the same fused_players.csv / fused_ball.csv / fused_members.csv; offside_events.json,
offside_checks.csv and the written frame / picture files are compared.

Synthetic match: team_a attacks towards x = 105; the ball goes from player to player of team_a (possessions, kicks, flights), one
receiver stands close to team_b's second-last defender, boxes come from projecting the players through calibration_3d_v3.
EXPORT = "all" on both sides so every checked pass becomes an event. Event frames / contact sheets are cut from videos/ (any video works for the comparison).

usage: python tools/equivalence_check_live.py
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools"))
from static_check import cells  # noqa: E402

NB = ROOT / "notebooks" / "pass-frames.ipynb"
CAL = ROOT / "data" / "calibration_3d_v3"
VIDEOS = ROOT / "videos"


def project(j, X):
    K = np.array(j["K"]); R = np.array(j["R"]); t = np.array(j["tvec"]); d = np.array(j["dist"], float)
    Xc = X @ R.T + t
    uv, _ = cv2.projectPoints(Xc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, d)
    return uv.reshape(-1, 2), Xc[:, 2]


def synth(out, N=400):
    rng = np.random.default_rng(3)
    # uid 0-9 team_a (attack +x), 10-19 team_b, 20 = team_b keeper at x ~ 101, 21 referee
    start = np.r_[np.c_[np.linspace(45, 78, 10), np.linspace(8, 60, 10)],
                  np.c_[np.linspace(60, 88, 10), np.linspace(10, 58, 10)], [[101.0, 34.0]], [[60.0, 30.0]]]
    start[9] = [79.5, 40.0]                          # attacker near the defenders' line
    start[18] = [80.0, 30.0]; start[19] = [86.0, 20.0]
    P = len(start); roles = ["team_a"] * 10 + ["team_b"] * 10 + ["goalkeeper", "referee"]
    t = np.arange(N) / 25.0
    pos = start[None] + np.c_[np.full(P, 0.8), np.zeros(P)][None] * t[:, None, None] + 0.3 * np.sin(t[:, None, None] + np.arange(P)[None, :, None])
    holders = [(0, 0, 40), (3, 60, 120), (6, 140, 200), (9, 225, 290), (5, 315, 380)]       # (uid, first frame, last frame) of each possession
    ball = np.full((N, 2), np.nan)
    for k, (u, a, b) in enumerate(holders):
        ball[a:b + 1] = pos[a:b + 1, u] + [0.4, 0.2]
        if k + 1 < len(holders):
            u2, a2, _ = holders[k + 1]
            p0, p1 = pos[b, u] + [0.4, 0.2], pos[a2, u2] + [0.4, 0.2]
            for f in range(b + 1, a2):
                ball[f] = p0 + (p1 - p0) * (f - b) / (a2 - b)
    ball[N - 20:] = ball[N - 21]
    miss = rng.random(N) < 0.12
    rows = []
    for f in range(N):
        for u in range(P):
            rows.append(dict(frame_idx=f, time_s=f / 25.0, uid=u, world_x=pos[f, u, 0] + rng.normal(0, 0.05), world_y=pos[f, u, 1] + rng.normal(0, 0.05),
                             n_cams=2, avg_confidence=0.8, meas_cxx=0.04, meas_cxy=0.0, meas_cyy=0.06, role=roles[u], interpolated=False))
    pd.DataFrame(rows).to_csv(out / "fused_players.csv", index=False)
    b = pd.DataFrame(dict(frame_idx=np.arange(N), world_x=np.where(miss, np.nan, ball[:, 0] + rng.normal(0, 0.05, N)),
                          world_y=np.where(miss, np.nan, ball[:, 1] + rng.normal(0, 0.05, N)), interpolated=False, kf_rejected=False, ball_z=0.11))
    b.to_csv(out / "fused_ball.csv", index=False)
    mem = []
    for c in range(1, 7):
        j = json.load(open(CAL / f"calib3d_cam{c}.json")); w, h = j["image_size"]
        for f in range(0, N):
            uf, zf = project(j, np.c_[pos[f], np.zeros(P)]); uh, _ = project(j, np.c_[pos[f], np.full(P, 1.8)])
            for u in range(P):
                if zf[u] > 1 and 0 <= uf[u, 0] < w and 10 <= uf[u, 1] < h:
                    bh = max(uf[u, 1] - uh[u, 1], 12.0)
                    mem.append(dict(frame_idx=f, uid=u, camera_id=c, track_id=u + 100 * c, x1=uf[u, 0] - 0.2 * bh, y1=uf[u, 1] - bh, x2=uf[u, 0] + 0.2 * bh,
                                    y2=uf[u, 1], confidence=0.8, truncated=False, video_frame=f, track_id_step1=u + 100 * c))
    pd.DataFrame(mem).to_csv(out / "fused_members.csv", index=False)


def run_notebook(fusion, out):
    import matplotlib.pyplot as plt
    plt.show = lambda *a, **k: None
    src = dict(cells(NB))
    s1 = src[1].replace("FUSION_DIR=None,", f'FUSION_DIR=r"{fusion}",').replace("VIDEO_DIR=None,", f'VIDEO_DIR=r"{VIDEOS}",').replace('EXPORT="flagged",', 'EXPORT="all",')
    s1 = s1.replace('OUT_DIR="/kaggle/working/offside" if os.path.isdir("/kaggle/working") else "./offside_out",', f'OUT_DIR=r"{out}",')
    g = {"__name__": "__nb__"}
    for i in [1, 3, 5, 7, 8, 9, 10, 12, 14, 16, 18]:
        exec(compile(s1 if i == 1 else src[i], f"<notebook cell {i}>", "exec"), g)
    return g


def run_package(fusion, out):
    from offside.common import plotting
    plotting.set_show(False)
    from offside.live.config import LiveConfig
    from offside.live.run import run
    return run(LiveConfig(FUSION_DIR=str(fusion), VIDEO_DIR=str(VIDEOS), OUT_DIR=str(out), SEARCH_ROOTS=[], EXPORT="all"))


def main():
    tmp = Path(tempfile.mkdtemp(prefix="eqlive_"))
    try:
        fusion, o_nb, o_pk = tmp / "fusion", tmp / "nb", tmp / "pk"
        fusion.mkdir(); synth(fusion)
        b1, b2 = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(b1):
            g = run_notebook(fusion, o_nb)
        with contextlib.redirect_stdout(b2):
            ctx = run_package(fusion, o_pk)
        ok = True
        ev_a = json.load(open(o_nb / "offside_events.json")); ev_b = json.load(open(o_pk / "offside_events.json"))
        same = ev_a == ev_b; ok &= same
        print(f"   {'✓' if same else '✗'} offside_events.json: {len(ev_a['events'])} event(s)  "
              f"({len(g['PASSES'])} passes, {len(g['CHECKS'])} checks; statuses {[c['status'] for c in g['CHECKS']]})")
        A, B = pd.read_csv(o_nb / "offside_checks.csv"), pd.read_csv(o_pk / "offside_checks.csv")
        same = A.equals(B); ok &= same
        print(f"   {'✓' if same else '✗'} offside_checks.csv: {len(A)} rows")
        fa = sorted(str(p.relative_to(o_nb)) for p in o_nb.rglob("*") if p.is_file())
        fb = sorted(str(p.relative_to(o_pk)) for p in o_pk.rglob("*") if p.is_file())
        same = fa == fb; ok &= same
        print(f"   {'✓' if same else '✗'} same {len(fa)} output files: {fa}")
        for f in fa:
            if f.endswith(".jpg") and "frame_" in f:
                same = np.array_equal(cv2.imread(str(o_nb / f)), cv2.imread(str(o_pk / f))); ok &= same
        la = [l.replace(str(o_nb), "OUT") for l in b1.getvalue().splitlines() if "replayed" not in l]
        lb = [l.replace(str(o_pk), "OUT") for l in b2.getvalue().splitlines() if "replayed" not in l]
        print(f"   {'✓' if la == lb else '✗'} console output identical ({len(la)} lines, timing line excluded)")
        ok &= la == lb
        print("\nRESULT:", "identical" if ok else "DIFFERENT")
        return 0 if ok else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
