"""Equivalence test of Step 2 (fusion) on SYNTHETIC Step-1 output (CPU, ~1-2 min): the notebook's Part 2 cells (exec'd from the
.ipynb) and offside.fusion run on the same synthetic cam*_tracks.csv / cam*_embeddings.npy, and their output files are compared.

Synthetic input: 22 players + 1 referee + 1 ball moving on the pitch for N frames, projected through calibration_3d_v3 (the real
cameras): boxes, foot points, ground positions with per-camera noise, ground covariance, ball rays, team labels with label noise,
ReID embeddings every 2nd frame. B1 (motion candidates, needs videos) is switched off on both sides.

usage: python tools/equivalence_check_fusion.py [n_frames]
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
import types
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools"))
from static_check import cells  # noqa: E402

NB = ROOT / "notebooks" / "detection-tracking-fusion2d.ipynb"
CAL = ROOT / "data" / "calibration_3d_v3"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 150


def project(j, X):
    K = np.array(j["K"]); R = np.array(j["R"]); t = np.array(j["tvec"]); d = np.array(j["dist"], float)
    Xc = X @ R.T + t
    uv, _ = cv2.projectPoints(Xc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, d)
    return uv.reshape(-1, 2), Xc[:, 2]


def synth(out):
    rng = np.random.default_rng(1)
    P = 23
    start = np.c_[rng.uniform(10, 95, P), rng.uniform(5, 63, P)]
    vel = rng.normal(0, 2.5, (P, 2))
    team = np.array(["team_a"] * 11 + ["team_b"] * 11 + ["referee"])
    base = rng.normal(0, 1, (P, 64)); base[:11] += 2.0; base[11:22] -= 2.0
    t = np.arange(N) / 25.0
    pos = start[None] + vel[None] * t[:, None, None] + 1.5 * np.sin(t[:, None, None] * rng.uniform(0.5, 1.5, (1, P, 2)))
    pos[..., 0] = np.clip(pos[..., 0], 1, 104); pos[..., 1] = np.clip(pos[..., 1], 1, 67)
    bt = np.linspace(0, 1, N)
    ball = np.c_[20 + 60 * bt, 30 + 10 * np.sin(6 * bt), np.maximum(0.11, 8 * np.sin(np.pi * np.clip((bt - 0.3) / 0.3, 0, 1)) * ((bt > 0.3) & (bt < 0.6)) + 0.11)]
    out.mkdir(parents=True, exist_ok=True)
    for c in range(1, 7):
        j = json.load(open(CAL / f"calib3d_cam{c}.json")); w, h = j["image_size"]
        Rm, tv = np.array(j["R"]), np.array(j["tvec"]); C = -Rm.T @ tv
        rows, embs = [], []
        for f in range(N):
            feet = np.c_[pos[f], np.zeros(P)]; heads = np.c_[pos[f], np.full(P, 1.8)]
            uf, zf = project(j, feet); uh, _ = project(j, heads)
            for p in range(P):
                if zf[p] < 1 or not (0 <= uf[p, 0] < w and 10 <= uf[p, 1] < h):
                    continue
                bh = max(uf[p, 1] - uh[p, 1], 12.0); bw = 0.4 * bh
                x1, y1, x2, y2 = uf[p, 0] - bw / 2, uf[p, 1] - bh, uf[p, 0] + bw / 2, uf[p, 1]
                noise = rng.normal(0, 0.25, 2) + 0.15 * (c - 3.5) * np.array([0.1, 0.05])
                wx, wy = pos[f, p] + noise
                role = team[p] if rng.random() > 0.05 else ("team_b" if team[p] == "team_a" else "team_a" if team[p] == "team_b" else team[p])
                e = -1
                if f % 2 == 0:
                    v = base[p] + rng.normal(0, 0.6, 64); embs.append((v / np.linalg.norm(v)).astype(np.float16)); e = len(embs) - 1
                rows.append(dict(camera_id=c, frame_idx=f, track_id=p + 100 * c, role=role, x1=x1, y1=y1, x2=x2, y2=y2,
                                 cx=(x1 + x2) / 2, cy=(y1 + y2) / 2, foot_x=uf[p, 0], foot_y=uf[p, 1], confidence=0.6 + 0.3 * rng.random(),
                                 truncated=bool(x1 <= 3 or x2 >= w - 3), on_pitch=True, world_x=wx, world_y=wy, world_z=0.0,
                                 cov_xx=0.05 + 0.01 * c, cov_xy=0.005, cov_yy=0.08 + 0.02 * c,
                                 ray_ox=np.nan, ray_oy=np.nan, ray_oz=np.nan, ray_dx=np.nan, ray_dy=np.nan, ray_dz=np.nan,
                                 time_s=f / 25.0, emb_idx=e, ball_rank=-1))
            ub, zb = project(j, ball[f:f + 1])
            if zb[0] > 1 and 0 <= ub[0, 0] < w and 0 <= ub[0, 1] < h and rng.random() > 0.2:
                d = ball[f] - C + rng.normal(0, 0.05, 3); d /= np.linalg.norm(d)
                lam = (0.11 - C[2]) / d[2]; g = C + lam * d
                rows.append(dict(camera_id=c, frame_idx=f, track_id=-1, role="ball", x1=ub[0, 0] - 4, y1=ub[0, 1] - 4, x2=ub[0, 0] + 4, y2=ub[0, 1] + 4,
                                 cx=ub[0, 0], cy=ub[0, 1], foot_x=ub[0, 0], foot_y=ub[0, 1], confidence=0.3 + 0.6 * rng.random(), truncated=False,
                                 on_pitch=True, world_x=g[0], world_y=g[1], world_z=g[2], cov_xx=0.1, cov_xy=0.0, cov_yy=0.2,
                                 ray_ox=C[0], ray_oy=C[1], ray_oz=C[2], ray_dx=d[0], ray_dy=d[1], ray_dz=d[2], time_s=f / 25.0, emb_idx=-1, ball_rank=0))
        pd.DataFrame(rows).to_csv(out / f"cam{c}_tracks.csv", index=False)
        np.save(out / f"cam{c}_embeddings.npy", np.array(embs, np.float16))


def run_notebook(step1, out):
    import matplotlib.pyplot as plt
    plt.show = lambda *a, **k: None
    src = dict(cells(NB))
    g = {"STEP1_TRACKS_DIR": step1, "__name__": "__nb__"}
    for i in [28, 30, 32, 34, 36, 38, 40, 42, 43, 45, 47, 49, 51, 53, 54, 55, 56, 58, 60, 62, 64, 66, 67, 69]:
        s = src[i]
        if i == 30:
            s = s.replace('Path("/kaggle/working/fusion_output")', f'Path(r"{out}")')
        if i == 36:
            s = s.replace("BALL_BGS                = True", "BALL_BGS                = False")
        exec(compile(s, f"<notebook cell {i}>", "exec"), g)
    return g


def run_package(step1, out):
    from offside.common import plotting
    plotting.set_show(False)
    from offside.fusion.config import FusionConfig
    from offside.fusion.run import run
    return run(FusionConfig(STEP1_TRACKS_DIR=str(step1), OUTPUT_DIR=str(out), BALL_BGS=False))


def main():
    tmp = Path(tempfile.mkdtemp(prefix="eqfusion_"))
    try:
        step1, o_nb, o_pk = tmp / "tracks", tmp / "nb", tmp / "pk"
        synth(step1)
        buf_nb, buf_pk = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf_nb):
            run_notebook(step1, o_nb)
        with contextlib.redirect_stdout(buf_pk):
            run_package(step1, o_pk)
        ok = True
        for name in ("fused_players.csv", "fused_ball.csv", "fused_all.csv", "fused_members.csv"):
            a, b = o_nb / name, o_pk / name
            if not a.exists() or not b.exists():
                print(f"   ✗ {name}: notebook {'has' if a.exists() else 'NO'} file, package {'has' if b.exists() else 'NO'} file"); ok = False; continue
            A, B = pd.read_csv(a), pd.read_csv(b)
            same = A.shape == B.shape and list(A.columns) == list(B.columns) and A.equals(B)
            ok &= same
            print(f"   {'✓' if same else '✗'} {name}: {A.shape[0]:,} rows × {A.shape[1]} columns" + ("" if same else f" | package {B.shape}"))
        for name in ("pitch_check.png", "frame0_snapshot.png"):
            print(f"   {'✓' if (o_nb / name).exists() == (o_pk / name).exists() else '✗'} {name} written by both")
        same_log = [l for l in buf_nb.getvalue().splitlines() if "s)" not in l and "Total Duration" not in l and "KB)" not in l and "MB)" not in l] == \
                   [l for l in buf_pk.getvalue().splitlines() if "s)" not in l and "Total Duration" not in l and "KB)" not in l and "MB)" not in l]
        print(f"   {'✓' if same_log else '~'} console output {'identical' if same_log else 'differs (paths / timings)'} ({len(buf_nb.getvalue().splitlines())} lines)")
        print("\nRESULT:", "identical" if ok else "DIFFERENT")
        return 0 if ok else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
