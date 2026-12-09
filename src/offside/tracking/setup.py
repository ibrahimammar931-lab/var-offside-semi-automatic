"""Step 1 setup: environment print, run-settings check, frame range, input verification (STEP 02-04).
Source: detection-tracking-fusion2d.ipynb cell(s) 3, 4, 5, 6.
"""
from pathlib import Path
import cv2
import torch
import warnings


def print_environment(ctx):
    """Notebook cell 3."""

    warnings.filterwarnings("ignore")
    print(f"PyTorch {torch.__version__}  |  CUDA {torch.version.cuda}  |  GPUs: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  [{i}] {torch.cuda.get_device_name(i)}")


def check_run_settings(ctx):
    """Notebook cell 4."""

    assert ctx.END_FRAME is None or ctx.END_FRAME >= ctx.BEGIN_FRAME, "END_FRAME must be >= BEGIN_FRAME"
    print(f"frames {ctx.BEGIN_FRAME} … {'end' if ctx.END_FRAME is None else ctx.END_FRAME}  |  GPUs: {torch.cuda.device_count()}  |  "
          f"parallel cameras: {ctx.PARALLEL_CAMERAS}")


# ┌───────────────────────────────┐
# │ Frame range (for quick tests) │
# └───────────────────────────────┘
# BEGIN_FRAME / END_FRAME are set in the RUN SETTINGS cell (both included, absolute frame numbers).
# frame_idx in all outputs stays ABSOLUTE, so FRAME_OFFSETS / sync still work.

def frame_range(ctx, total):
    """(start, stop) as a Python range (stop excluded), clipped to the video length."""
    start = max(0, min(int(ctx.BEGIN_FRAME), total))
    stop  = total if ctx.END_FRAME is None else min(total, int(ctx.END_FRAME) + 1)
    return start, max(start, stop)


def verify_inputs(ctx):
    """Notebook cell 6."""
    # ╔══════════════════════════════════════════════════════════════════╗
    # ║  STEP 04  ·  SETUP & VERIFY INPUTS                               ║
    # ╚══════════════════════════════════════════════════════════════════╝

    ctx.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (ctx.OUTPUT_DIR / "tracks").mkdir(exist_ok=True)
    (ctx.OUTPUT_DIR / "videos").mkdir(exist_ok=True)

    print("=" * 65)
    print("INPUT VERIFICATION")
    print("=" * 65)

    ctx.cam_meta = {}
    for cid, name in ctx.VIDEO_NAMES.items():
        p = ctx.DATASET_DIR / name
        ok = p.exists()
        tag = "✓" if ok else "✗ NOT FOUND"
        if ok:
            cap = cv2.VideoCapture(str(p))
            w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            fc  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            ctx.cam_meta[cid] = dict(width=w, height=h, fps=fps, total_frames=fc)
            print(f"  cam{cid}: {tag}  {w}×{h} @{fps:.1f}fps  {fc} frames ({fc/fps:.1f}s)")
        else:
            print(f"  cam{cid}: {tag}")

    for cid, name in ctx.CALIB_NAMES.items():
        p = ctx.DATASET_DIR / name
        print(f"  calib3d_cam{cid}: {'✓' if p.exists() else '✗ NOT FOUND'}")

    print(f"  Ball model: {'✓' if ctx.BALL_MODEL_PATH.exists() else '✗ NOT FOUND'}")
    print()
