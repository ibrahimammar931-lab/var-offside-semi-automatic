"""Equivalence test of stage 0 on SYNTHETIC clicks (no video, no user input): the notebook cells' own code (exec'd from the
.ipynb) and the package are run on the same inputs, and their results are compared number by number.

Synthetic input: every pitch landmark / centre-circle point / touchline point projected through calibration_3d_v3/calib3d_camX.json
(the real cameras), plus a little deterministic pixel noise.

usage: python tools/equivalence_check_calibration.py [calib3d folder]
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from static_check import cells  # noqa: E402

from offside.calibration.pitch import PitchModel  # noqa: E402

CAL_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "calibration_3d_v3"
NB03 = ROOT / "notebooks" / "calibration01.ipynb"
NB04 = ROOT / "notebooks" / "calibration02.ipynb"


def cell(nb, i):
    return dict(cells(nb))[i]


def project_real(j, X):
    K = np.array(j["K"]); R = np.array(j["R"]); t = np.array(j["tvec"]); d = np.array(j["dist"], float)
    Xc = X @ R.T + t
    uv, _ = cv2.projectPoints(Xc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, d)
    return uv.reshape(-1, 2), Xc[:, 2]


def synthetic():
    pitch = PitchModel(105.0, 68.0); rng = np.random.default_rng(7)
    PIX, CIRC, SIDES, SIZE = {}, {}, {}, {}
    for c in range(1, 7):
        cam = f"cam{c}"; j = json.load(open(CAL_DIR / f"calib3d_{cam}.json")); w, h = j["image_size"]; SIZE[cam] = (w, h)
        inside = lambda uv, z: (z > 1) & (uv[:, 0] > 5) & (uv[:, 0] < w - 5) & (uv[:, 1] > 5) & (uv[:, 1] < h - 5)
        names = list(pitch.LANDMARKS); X = np.array([pitch.LANDMARKS[n]["xyz"] for n in names])
        uv, z = project_real(j, X); ok = inside(uv, z)
        PIX[cam] = {n: (uv[k] + rng.normal(0, 1.0, 2)).round(2).tolist() for k, n in enumerate(names) if ok[k]}
        t = np.linspace(0, 2 * np.pi, 24); Xc = np.c_[52.5 + 9.15 * np.cos(t), 34 + 9.15 * np.sin(t), np.zeros_like(t)]
        uv, z = project_real(j, Xc); ok = inside(uv, z); CIRC[cam] = (uv[ok] + rng.normal(0, 1.0, (ok.sum(), 2))).round(2).tolist()[:12]
        SIDES[cam] = {}
        for s, y in (("A", 0.0), ("B", 68.0)):
            xs = np.linspace(0, 105, 60); uv, z = project_real(j, np.c_[xs, np.full_like(xs, y), np.zeros_like(xs)]); ok = inside(uv, z)
            sel = uv[ok][:: max(1, ok.sum() // 10)][:10]
            SIDES[cam][s] = (sel + rng.normal(0, 1.0, sel.shape)).round(2).tolist()
    return pitch, PIX, CIRC, SIDES, SIZE


def compare(label, a, b, tol=0.0):
    a = np.asarray(a, float); b = np.asarray(b, float)
    same = a.shape == b.shape and (np.allclose(a, b, rtol=0, atol=tol, equal_nan=True) if tol else np.array_equal(a, b, equal_nan=True))
    print(f"   {'✓' if same else '✗'} {label}" + ("" if same else f"  max |diff| = {np.nanmax(np.abs(a - b)) if a.shape == b.shape else 'shape ' + str(a.shape) + ' vs ' + str(b.shape)}"))
    return same


def check_03(pitch, PIX, CIRC, SIDES, SIZE, tmp):
    print("notebook 03, cell 13 (homography + camera model) vs offside.calibration.calib2d.solve")
    from offside.calibration.calib2d.config import CFG, Calib2DContext
    from offside.calibration.calib2d import solve
    out_nb, out_pk = Path(tmp, "nb03"), Path(tmp, "pk03"); out_nb.mkdir(); out_pk.mkdir()
    INFO = {c: dict(w=SIZE[c][0], h=SIZE[c][1], n=3000, fps=25.0) for c in SIZE}
    # notebook: exec the CFG class (cell 4, definition only), the pitch cell 6 (without the figure) and cell 13
    g = {}
    src4 = cell(NB03, 4); exec(src4.split("cfg = CFG()")[0], g); g["cfg"] = g["CFG"](); g["cfg"].OUT_DIR = str(out_nb)
    exec(cell(NB03, 6).replace("show_template()\n", "").replace("print(len(LANDMARKS)", "(len(LANDMARKS)"), g)
    g.update(OUT=out_nb, CAMS=list(SIZE), INFO=INFO, PIX={c: dict(v) for c, v in PIX.items()}, CIRC={c: list(v) for c, v in CIRC.items()},
             SIDES={c: dict(v) for c, v in SIDES.items()})
    exec(cell(NB03, 13), g)
    ctx = Calib2DContext(cfg=CFG(OUT_DIR=str(out_pk)), pitch=pitch, OUT=out_pk, CAMS=list(SIZE), INFO=INFO, PIX={c: dict(v) for c, v in PIX.items()},
                         CIRC={c: list(v) for c, v in CIRC.items()}, SIDES={c: dict(v) for c, v in SIDES.items()})
    solve.solve_all(ctx)
    ok = True
    for c in SIZE:
        a, b = g["RES"][c], ctx.RES[c]
        ok &= compare(f"{c} H", a["H"], b["H"]) & compare(f"{c} H LOO errors", a["H_loo_m"], b["H_loo_m"])
        ok &= (a["cal"] is None) == (b["cal"] is None)
        ok &= np.array_equal(np.load(out_nb / f"H_{c}.npy"), np.load(out_pk / f"H_{c}.npy"))
    print(f"   camera model: notebook {sum(r['cal'] is not None for r in g['RES'].values())} / package {sum(r['cal'] is not None for r in ctx.RES.values())} cameras succeeded")
    return ok


def check_04(pitch, PIX, CIRC, SIDES, SIZE, tmp):
    print("notebook 04, cells 10-16 (planar self-calibration, joint solve, checks) vs offside.calibration.calib3d")
    from offside.calibration.calib3d.config import CFG, Calib3DContext
    from offside.calibration.calib3d import checks, geometry, solve
    # homographies pixel -> pitch from the synthetic ground clicks (stand-in for 03's H_camX.npy)
    HOMO = {}
    for c in SIZE:
        gn = [n for n in PIX[c] if pitch.LANDMARKS[n]["xyz"][2] == 0]
        H, _ = cv2.findHomography(np.array([PIX[c][n] for n in gn], float), np.array([pitch.LANDMARKS[n]["xyz"][:2] for n in gn], float), 0); HOMO[c] = H / H[2, 2]
    rows = {c: dict(old_height_m=None, old_f_px=None) for c in SIZE}
    out_nb, out_pk = Path(tmp, "nb04"), Path(tmp, "pk04"); out_nb.mkdir(); out_pk.mkdir()
    g = {}
    exec(cell(NB04, 2).split("cfg = CFG()")[0], g); g["cfg"] = g["CFG"](); g["cfg"].UNCERTAINTY_SAMPLES = 50
    exec(cell(NB04, 4), g)
    g.update(OUT=out_nb, IN=out_nb, CAMS=list(SIZE), SIZE=SIZE, HOMO=HOMO, PIX={c: dict(v) for c, v in PIX.items()}, CIRC={c: list(v) for c, v in CIRC.items()},
             SIDES={c: dict(v) for c, v in SIDES.items()}, rows=rows, OLD={}, n_side=lambda c, s: len(g["SIDES"].get(c, {}).get(s, [])))
    for i in (10, 12, 14, 15, 16):
        exec(cell(NB04, i), g)
    cfg = CFG(); cfg.UNCERTAINTY_SAMPLES = 50
    ctx = Calib3DContext(cfg=cfg, pitch=pitch, OUT=out_pk, IN=out_pk, CAMS=list(SIZE), SIZE=SIZE, HOMO=HOMO, PIX={c: dict(v) for c, v in PIX.items()},
                         CIRC={c: list(v) for c, v in CIRC.items()}, SIDES={c: dict(v) for c, v in SIDES.items()}, ROWS_2D=rows, OLD={})
    geometry.planar_selfcalibration(ctx); solve.setup_parameters(ctx); solve.joint_solve(ctx)
    checks.reprojection_checks(ctx); checks.in_sample_triangulation(ctx); checks.holdout_tests(ctx)
    ok = compare("F_PLANAR", g["F_PLANAR"], ctx.F_PLANAR) & (g["ZS"] == ctx.ZS) & compare("P_BEST", g["P_BEST"], ctx.P_BEST)
    ok &= (sorted(map(str, g["DROP"])) == sorted(map(str, ctx.DROP)))
    ok &= compare("SAMP (uncertainty draws)", g["SAMP"], ctx.SAMP)
    for c in SIZE:
        a = json.load(open(out_nb / f"calib3d_{c}.json")); b = json.load(open(out_pk / f"calib3d_{c}.json"))
        ok &= (a == b)
    print(f"   {'✓' if ok else '✗'} calib3d_camX.json files identical")
    ok &= (json.load(open(out_nb / "calib3d_all.json")) == json.load(open(out_pk / "calib3d_all.json")))
    ok &= compare("check table (cell 14)", g["CHK"].to_numpy(float), ctx.CHK.to_numpy(float))
    ok &= compare("held-out tops (cell 16)", g["HO_TOP"].to_numpy(float), ctx.HO_TOP.to_numpy(float))
    ok &= compare("held-out ground folds (cell 16)", g["HO_GND"].to_numpy(float), ctx.HO_GND.to_numpy(float))
    f = ctx.CAL3D["cam1"]["f"]; real = json.load(open(CAL_DIR / "calib3d_cam1.json"))["K"][0][0]
    print(f"   (sanity: synthetic re-solve f = {f:.1f} px vs real calibration {real:.1f} px)")
    return ok


if __name__ == "__main__":
    import contextlib, io
    data = synthetic()
    with tempfile.TemporaryDirectory() as tmp:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r3 = check_03(*data, tmp)
            r4 = check_04(*data, tmp)
        print("\n".join(l for l in buf.getvalue().splitlines() if l.startswith(("notebook", "   "))))
    print("\nRESULT:", "identical" if (r3 and r4) else "DIFFERENT")
