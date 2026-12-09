"""Step 1 ball recall check: old tracker path vs v3 (STEP 10b).
Source: detection-tracking-fusion2d.ipynb cell(s) 15.
"""
from collections import Counter
from tqdm.auto import tqdm
from ultralytics import YOLO
import cv2
from .detect import detect_ball_candidates, select_ball_candidate
from .setup import frame_range


def ball_recall_check(ctx):
    """Notebook cell 15."""
    # ╔══════════════════════════════════════════════════════════════════╗
    # ║  STEP 10b  ·  BALL RECALL CHECK: old tracker path vs v3          ║
    # ╚══════════════════════════════════════════════════════════════════╝
    # Counts, on BALL_DIAG_FRAMES frames of one camera, how often each method returns a ball-like box.
    # No ground truth here: a higher count is more recall OR more false positives; Step 2 removes the latter.
    # Look at the gap between the first two lines: that is what the tracker alone was throwing away.
    if ctx.BALL_DIAG_FRAMES:
        _cid = ctx.BALL_DIAG_CAM if ctx.BALL_DIAG_CAM in ctx.VIDEO_NAMES else min(ctx.VIDEO_NAMES)
        _cap = cv2.VideoCapture(str(ctx.DATASET_DIR / ctx.VIDEO_NAMES[_cid]))
        _s, _ = frame_range(ctx, int(_cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        _cap.set(cv2.CAP_PROP_POS_FRAMES, _s)
        _old = YOLO(str(ctx.BALL_MODEL_PATH))                     # fresh instance so the tracker state does not leak into the run
        _n, _nf = Counter(), 0
        for _ in tqdm(range(ctx.BALL_DIAG_FRAMES), desc=f"ball check cam{_cid}"):
            ok_, fr_ = _cap.read()
            if not ok_:
                break
            _nf += 1
            r_ = _old.track(fr_, persist=True, tracker=str(ctx.BYTETRACK_PATH), classes=ctx.BALL_CLASSES, conf=0.15, iou=ctx.BALL_IOU,
                            imgsz=ctx.INFER_IMGSZ, half=ctx.USE_HALF, device=ctx.BALL_DEVICE, verbose=False)[0].boxes
            _n["1 old: ByteTrack track(), conf 0.15"] += int(r_ is not None and len(r_) > 0 and select_ball_candidate(ctx, r_) is not None)
            p_ = ctx.ball_model.predict(fr_, conf=0.15, iou=ctx.BALL_IOU, imgsz=ctx.INFER_IMGSZ, classes=ctx.BALL_CLASSES,
                                    half=ctx.USE_HALF, device=ctx.BALL_DEVICE, verbose=False)[0].boxes
            _n["2 same detector, no tracker, conf 0.15"] += int(p_ is not None and len(p_) > 0 and select_ball_candidate(ctx, p_) is not None)
            B_, C_, _r = detect_ball_candidates(ctx, fr_)
            _n[f"3 v3 (tiles={ctx.BALL_TILES}), conf ≥ {ctx.BALL_CONF}"] += int(len(B_) > 0)
            _n["4 v3, best candidate conf ≥ 0.25"] += int(len(B_) > 0 and C_[0] >= 0.25)
            _n["  v3 candidates per frame (sum)"] += len(B_)
        _cap.release(); del _old
        print(f"\nBall check on cam{_cid}, {_nf} frames — frames with at least one ball-like box:")
        for k_ in sorted(_n):
            v_ = _n[k_]
            print(f"  {k_:<42s} {v_:6d}" + ("" if k_.startswith(" ") else f"   ({100 * v_ / max(1, _nf):.0f}%)"))
