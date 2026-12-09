"""Step 1 run: every camera, one thread per GPU worker (STEP 11).
Source: detection-tracking-fusion2d.ipynb cell(s) 16.
"""
from concurrent.futures import ThreadPoolExecutor
import functools
import queue
import threading
import time
from .detect import process_camera


def _worker_loop(ctx, k):
    M = ctx.WORKERS[k]
    while True:
        try:
            cid, vpath = ctx._jobs.get_nowait()
        except queue.Empty:
            return
        t0 = time.time()
        cam = process_camera(ctx, cid, vpath, M, ctx.BOTSORT_PATH, ctx.BYTETRACK_PATH, position=k)
        for m_ in ("player", "ball", "ball_tiles"):        # reset tracker / predictor state before this worker's next camera
            M[m_].predictor = None
        with ctx._lock:
            ctx.all_cam[cid] = cam
            print(f"  ✓ cam{cid} on {M['tdev']}: {len(cam['detections']):,} detections  |  {len(cam['color_data'])} player tracks  |  "
                  f"{len(cam['embeddings']):,} ReID embeddings  |  {time.time() - t0:.0f}s")


def run_all_cameras(ctx):
    """Notebook cell 16."""

    ctx.all_cam = {}
    ctx._jobs = queue.Queue()
    for cid, vname in sorted(ctx.VIDEO_NAMES.items()):
        vpath = ctx.DATASET_DIR / vname
        if vpath.exists():
            ctx._jobs.put((cid, vpath))
        else:
            print(f"⚠  cam{cid} not found, skipping")
    ctx._lock = threading.Lock()

    T0 = time.time()
    with ThreadPoolExecutor(max_workers=len(ctx.WORKERS)) as ex:
        for fut in [ex.submit(functools.partial(_worker_loop, ctx), k) for k in range(len(ctx.WORKERS))]:
            fut.result()                                       # re-raises any error from a worker
    ctx.all_cam = dict(sorted(ctx.all_cam.items()))

    print(f"\n{'━'*65}")
    print(f"  ALL CAMERAS DONE  ({len(ctx.all_cam)} cameras, {time.time() - T0:.0f}s with {len(ctx.WORKERS)} GPU worker(s))")
    print(f"{'━'*65}")
