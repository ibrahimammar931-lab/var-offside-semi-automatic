"""Equivalence test of stage 4, sections 0-3 (CPU part: event loading, camera pair, calibrations + their verification against
OpenCV, pitch model / overlay), chained on the stage-3 synthetic test: tools/equivalence_check_live.synth -> offside.live (events
with frames cut from videos/) -> offside_events.json -> the 3D notebook's cells 2, 4, 6, 7, 9 (exec'd from the .ipynb) vs
offside.recon3d's functions for the same cells. Sections 4-17 need the GPU models (YOLO, ViTPose, RTMW, Multi-HMR 2): not run.

torch / ultralytics / plotly / transformers are replaced by minimal stand-ins (only cell 4 imports them; sections 0-3 do not use them).

usage: python tools/equivalence_check_recon3d.py
"""
from __future__ import annotations

import contextlib
import io
import shutil
import sys
import tempfile
import types
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools"))
from static_check import cells  # noqa: E402

NB = ROOT / "notebooks" / "3d-reconstruction.ipynb"


def stand_ins():
    torch = types.ModuleType("torch"); torch.__version__ = "stand-in"
    torch.manual_seed = lambda s: None
    torch.backends = types.SimpleNamespace(cudnn=types.SimpleNamespace(deterministic=False, benchmark=False))
    torch.cuda = types.SimpleNamespace(device_count=lambda: 0, is_available=lambda: False, get_device_name=lambda i: "")
    ul = types.ModuleType("ultralytics"); ul.__version__ = "stand-in"; ul.YOLO = object
    tr = types.ModuleType("transformers"); tr.VitPoseForPoseEstimation = tr.AutoProcessor = object
    pl = types.ModuleType("plotly"); go = types.ModuleType("plotly.graph_objects"); pl.graph_objects = go
    for n, m in (("torch", torch), ("ultralytics", ul), ("transformers", tr), ("plotly", pl), ("plotly.graph_objects", go)):
        sys.modules[n] = m


def make_events(tmp):
    import equivalence_check_live as L
    from offside.live.config import LiveConfig
    from offside.live.run import run
    fusion = tmp / "fusion"; fusion.mkdir(); L.synth(fusion)
    with contextlib.redirect_stdout(io.StringIO()):
        run(LiveConfig(FUSION_DIR=str(fusion), VIDEO_DIR=str(ROOT / "videos"), OUT_DIR=str(tmp / "offside"), SEARCH_ROOTS=[], EXPORT="all"))
    return tmp / "offside" / "offside_events.json"


SETTINGS = lambda ev, out: dict(EVENT_ID=None, OFFSIDE_EVENTS=str(ev), DATASET_DIR=str(ROOT / "data" / "calibration_3d_v3"),
                                VIDEO_DIR=str(ROOT / "videos"), OUT_DIR=str(out))


def run_notebook(ev, out):
    import matplotlib.pyplot as plt
    plt.show = lambda *a, **k: None
    src = dict(cells(NB))
    s2 = src[2]
    for k, v in SETTINGS(ev, out).items():
        old = {"EVENT_ID": "EVENT_ID='P005',", "OFFSIDE_EVENTS": "OFFSIDE_EVENTS=None,", "DATASET_DIR": "DATASET_DIR=None,",
               "VIDEO_DIR": "VIDEO_DIR=None,", "OUT_DIR": "OUT_DIR='/kaggle/working' if os.path.isdir('/kaggle/working') else './outputs',"}[k]
        assert s2.count(old) == 1, old
        s2 = s2.replace(old, f"{k}={v!r},")
    g = {"__name__": "__nb__"}
    for i in (2, 4, 6, 7, 9):
        exec(compile(s2 if i == 2 else src[i], f"<notebook cell {i}>", "exec"), g)
    return g


def run_package(ev, out):
    from offside.common import plotting
    plotting.set_show(False)
    from offside.recon3d import calib, event, pitch, setup
    from offside.recon3d.config import Recon3DConfig, Recon3DContext, finalize
    ctx = Recon3DContext(finalize(Recon3DConfig(**SETTINGS(ev, out))))
    event.load_event(ctx); setup.setup(ctx); calib.load_pair_calibrations(ctx); calib.verify_calibrations(ctx); pitch.pitch_overlay(ctx)
    return ctx


SHARED_2 = ("CAM_A", "CAM_B", "NA", "NB", "GOAL_RIGHT", "GOAL_WORD", "RUN_GK", "RUN_OFFSIDE", "EVENT_DIR", "EVENT_FPS", "EVENT_VF")


def same(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)
    return a == b


def main():
    stand_ins()
    tmp = Path(tempfile.mkdtemp(prefix="eqrecon3d_"))
    try:
        ev = make_events(tmp)
        b1, b2 = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(b1):
            g = run_notebook(ev, tmp / "nb")
        with contextlib.redirect_stdout(b2):
            ctx = run_package(ev, tmp / "pk")
        ok = True
        checks = [("EVENT (the event dict, cell 2)", g["EVENT"], ctx.EVENT),
                  ("cfg after cell 2 (camera pair, frame files, target, ...)", {k: v for k, v in vars(g["cfg"]).items() if k not in ("OUT_DIR", "WEIGHTS_DIR")},
                   {k: getattr(ctx.cfg, k) for k in vars(g["cfg"]) if k not in ("OUT_DIR", "WEIGHTS_DIR")}),
                  ("camera pair / goal side / RUN_GK (values later cells read)", tuple(g[n] for n in SHARED_2 if n in g and n in ctx.__dict__), tuple(getattr(ctx, n) for n in SHARED_2 if n in g and n in ctx.__dict__)),
                  ("calibrations cal5 / cal6 (K, dist, R, t, C)", [(c.K, c.dist, c.R, c.t, c.C) for c in (g["cal5"], g["cal6"])],
                   [(c.K, c.dist, c.R, c.t, c.C) for c in (ctx.cal5, ctx.cal6)]),
                  ("event frames img5 / img6", (g["img5"], g["img6"]), (ctx.img5, ctx.img6)),
                  ("acceptance checks RESULTS (cell 7)", g["RESULTS"], ctx.RESULTS),
                  ("pitch model PITCH (cell 9)", g["PITCH"], ctx.PITCH)]
        for name, a, b in checks:
            s = same(a, b); ok &= s
            print(f"   {'✓' if s else '✗'} {name}")
        print(f"      (event {g['EVENT']['id']}, cameras {g['cfg'].CAM_PAIR}, {sum(g['RESULTS'].values())}/{len(g['RESULTS'])} calibration checks passed)")
        fa = sorted(p.name for p in (tmp / "nb" / "figures").glob("*")); fb = sorted(p.name for p in (tmp / "pk" / "figures").glob("*"))
        s = fa == fb; ok &= s; print(f"   {'✓' if s else '✗'} figures written: {fa}")
        la = [l.replace(str(tmp / "nb"), "OUT") for l in b1.getvalue().splitlines()]
        lb = [l.replace(str(tmp / "pk"), "OUT") for l in b2.getvalue().splitlines()]
        s = la == lb; ok &= s; print(f"   {'✓' if s else '✗'} console output identical ({len(la)} lines)")
        print("\nRESULT:", "identical" if ok else "DIFFERENT")
        return 0 if ok else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
