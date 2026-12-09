"""3D stage, section 1: setup (seeds, devices, figure / check helpers).
Source: 3d-reconstruction.ipynb cell(s) 4.
"""
from pathlib import Path
import cv2
import importlib
import matplotlib.pyplot as plt
import numpy as np
import random
import scipy
import subprocess
import sys
import torch
import ultralytics
import warnings
from ..common.plotting import show


def savefig(ctx, fig, name):
    p = ctx.OUT / 'figures' / name; fig.savefig(p, dpi=110, bbox_inches='tight'); return p


def _skip(ctx, name, *a, **k): print('SKIP -', name, f'| not applicable to {ctx.NA}+{ctx.NB} / target {ctx.cfg.GK_SELECT}')


def check(ctx, name, cond, detail=''):
    ctx.RESULTS[name] = bool(cond); print(('PASS' if cond else 'FAIL'), '-', name, ('| ' + detail) if detail else '')


def _show(ctx):
    """intermediate pictures: shown only with cfg.SHOW_STEPS (they are always saved in OUT_DIR/figures)"""
    if ctx.cfg.SHOW_STEPS: show()
    else: plt.close('all')


def setup(ctx):
    """Notebook cell 4."""
    need = []
    for mod, pkg in [('ultralytics', 'ultralytics'), ('plotly', 'plotly'), ('scipy', 'scipy'),
                     ('cv2', 'opencv-python-headless'), ('pandas', 'pandas'), ('matplotlib', 'matplotlib')]:
        try: importlib.import_module(mod)
        except ImportError: need.append(pkg)
    try:
        from transformers import VitPoseForPoseEstimation, AutoProcessor     # ViTPose needs a recent transformers; install it only when the ViTPose backend is wanted
    except Exception:
        if ctx.cfg.POSE_BACKEND == 'vitpose': need.append('transformers>=4.52')
    if need:
        raise ImportError(f'missing packages {need}: pip install -r requirements.txt -r requirements-gpu.txt (the notebook pip-installed them here)')
    warnings.filterwarnings('ignore')

    random.seed(ctx.cfg.SEED); np.random.seed(ctx.cfg.SEED); torch.manual_seed(ctx.cfg.SEED)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    N_GPU = torch.cuda.device_count()
    ctx.DET_DEV  = 0 if N_GPU >= 1 else 'cpu'
    ctx.POSE_DEV = 1 if N_GPU >= 2 else (0 if N_GPU == 1 else 'cpu')
    print('python', sys.version.split()[0], '| numpy', np.__version__, '| opencv', cv2.__version__, '| scipy', scipy.__version__,
          '| torch', torch.__version__, '| ultralytics', ultralytics.__version__)
    print('GPUs:', N_GPU, [torch.cuda.get_device_name(i) for i in range(N_GPU)])
    print('detector device:', ctx.DET_DEV, '| pose device:', ctx.POSE_DEV,
          '(two GPUs used: detector and pose on different cards)' if N_GPU >= 2 else '(single device shared)')
    if N_GPU == 0: print('WARNING: no GPU found, running on CPU (slower, same results).')

    ctx.OUT = Path(ctx.cfg.OUT_DIR)
    ctx.RESULTS = {}
