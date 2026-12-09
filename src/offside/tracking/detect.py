"""Step 1 core: ball candidates (v3) and process_camera (STEP 10).
Source: detection-tracking-fusion2d.ipynb cell(s) 14.
"""
from collections import Counter
from collections import defaultdict
from tqdm.auto import tqdm
import cv2
import numpy as np
from .helpers import color_clean_gate, dominant_color_hsv, extract_torso, foot_point, red_pixel_ratio, touches_border
from .reid import reid_feet_on_pitch, reid_gate
from .setup import frame_range


# ╔══════════════════════════════════════════════════════════════════╗
# ║  STEP 10  ·  CORE: PROCESS ONE CAMERA                            ║
# ╚══════════════════════════════════════════════════════════════════╝

def select_ball_candidate(ctx, boxes):
    """v2 ball selection: among the detector's boxes keep those with a plausible ball size and aspect ratio and return the index of
    the most confident one.  If none passes the strict test, accept the most confident ball-SHAPED box that is only up to
    BALL_RELAX times too big.  Returns None when nothing looks like a ball (instead of locking onto the biggest-confidence box,
    which is often a player)."""
    bb = boxes.xyxy.cpu().numpy(); cf = boxes.conf.cpu().numpy()
    w = bb[:, 2] - bb[:, 0]; h = bb[:, 3] - bb[:, 1]
    ar = w / (h + 1e-6)
    ar_ok = (ar >= ctx.BALL_MIN_AR) & (ar <= ctx.BALL_MAX_AR)
    strict = (w >= ctx.BALL_MIN_PX) & (h >= ctx.BALL_MIN_PX) & (w <= ctx.BALL_MAX_PX) & (h <= ctx.BALL_MAX_PX) & ar_ok
    if strict.any():
        return int(np.where(strict)[0][np.argmax(cf[strict])])
    relaxed = (w >= ctx.BALL_MIN_PX) & (h >= ctx.BALL_MIN_PX) & (w <= ctx.BALL_MAX_PX * ctx.BALL_RELAX) & (h <= ctx.BALL_MAX_PX * ctx.BALL_RELAX) & ar_ok
    if relaxed.any():
        return int(np.where(relaxed)[0][np.argmax(cf[relaxed])])
    return None


# ── Ball v3 helpers: plain detection (no tracker) + tiled pass + top-K ball-like candidates ──
def ball_shape_masks(ctx, B):
    """Size / aspect-ratio filter on boxes (N,4). Returns (strict, relaxed): strict = normal ball box, relaxed = up to
    BALL_RELAX × too big but ball-shaped (kept, ranked after the strict ones; Step 2 trusts it less)."""
    w = B[:, 2] - B[:, 0]; h = B[:, 3] - B[:, 1]
    ar = w / (h + 1e-6)
    ar_ok = (ar >= ctx.BALL_MIN_AR) & (ar <= ctx.BALL_MAX_AR)
    big = ctx.BALL_MAX_PX * ctx.BALL_RELAX
    strict = (w >= ctx.BALL_MIN_PX) & (h >= ctx.BALL_MIN_PX) & (w <= ctx.BALL_MAX_PX) & (h <= ctx.BALL_MAX_PX) & ar_ok
    relaxed = ~strict & (w >= ctx.BALL_MIN_PX) & (h >= ctx.BALL_MIN_PX) & (w <= big) & (h <= big) & ar_ok
    return strict, relaxed


def ball_tiles(ctx, W, H):
    """Equal-size overlapping tiles (x0, y0, x1, y1) covering the frame (rows restricted by BALL_TILE_ROWS)."""
    nc, nr = ctx.BALL_TILE_GRID
    tw = min(W, int(np.ceil(W / (nc - (nc - 1) * ctx.BALL_TILE_OVERLAP))))
    th = min(H, int(np.ceil(H / (nr - (nr - 1) * ctx.BALL_TILE_OVERLAP))))
    xs = np.linspace(0, W - tw, nc).round().astype(int) if nc > 1 else np.array([0])
    ys = np.linspace(0, H - th, nr).round().astype(int) if nr > 1 else np.array([0])
    rows = range(nr) if ctx.BALL_TILE_ROWS is None else [r for r in ctx.BALL_TILE_ROWS if 0 <= r < nr]
    return [(int(x), int(ys[r]), int(x) + tw, int(ys[r]) + th) for r in rows for x in xs]


def merge_ball_boxes(B, C):
    """Duplicate removal across the full-frame and tile passes. IoU is unreliable for 5-10 px boxes (1-2 px offset -> IoU < 0.5),
    so boxes are merged by centre distance: keep the most confident, drop others whose centre is within 0.75 × the larger side."""
    cx = (B[:, 0] + B[:, 2]) / 2; cy = (B[:, 1] + B[:, 3]) / 2
    sz = np.maximum(B[:, 2] - B[:, 0], B[:, 3] - B[:, 1])
    keep = []
    for i in np.argsort(-C):
        if all(np.hypot(cx[i] - cx[j], cy[i] - cy[j]) > 0.75 * max(sz[i], sz[j], 4.0) for j in keep):
            keep.append(i)
    return np.array(keep, int)


def detect_ball_candidates(ctx, frame, M=None):
    """Returns (boxes (k,4), conf (k,), relaxed (k,) bool), at most BALL_TOPK ball-like boxes, best first.
    M = worker (its own ball models and GPU); None = the first worker."""
    M = ctx.WORKERS[0] if M is None else M
    H, W = frame.shape[:2]
    Bs, Cs = [], []
    r = M["ball"].predict(frame, conf=ctx.BALL_CONF, iou=ctx.BALL_IOU, imgsz=ctx.INFER_IMGSZ, classes=ctx.BALL_CLASSES, max_det=ctx.BALL_MAX_DET,
                           half=ctx.USE_HALF, device=M["dev"], verbose=False)[0].boxes
    if r is not None and len(r):
        Bs.append(r.xyxy.cpu().numpy().astype(np.float64)); Cs.append(r.conf.cpu().numpy().astype(np.float64))
    if ctx.BALL_TILES:
        tiles = ctx._BALL_TILE_CACHE.setdefault((W, H), ball_tiles(ctx, W, H))
        res = M["ball_tiles"].predict([frame[y0:y1, x0:x1] for (x0, y0, x1, y1) in tiles], conf=ctx.BALL_CONF, iou=ctx.BALL_IOU,
                                       imgsz=ctx.BALL_TILE_IMGSZ, classes=ctx.BALL_CLASSES, max_det=ctx.BALL_MAX_DET,
                                       half=ctx.USE_HALF, device=M["dev"], verbose=False)
        for (x0, y0, x1, y1), rr in zip(tiles, res):
            bx = rr.boxes
            if bx is None or len(bx) == 0:
                continue
            b = bx.xyxy.cpu().numpy().astype(np.float64); c = bx.conf.cpu().numpy().astype(np.float64)
            m = 2                                     # boxes cut by an INTERNAL tile edge: the neighbouring tile sees them whole
            cut = (((b[:, 0] <= m) & (x0 > 0)) | ((b[:, 2] >= (x1 - x0) - m) & (x1 < W)) |
                   ((b[:, 1] <= m) & (y0 > 0)) | ((b[:, 3] >= (y1 - y0) - m) & (y1 < H)))
            b, c = b[~cut], c[~cut]
            b[:, [0, 2]] += x0; b[:, [1, 3]] += y0
            Bs.append(b); Cs.append(c)
    if not Bs:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, bool)
    B = np.concatenate(Bs); C = np.concatenate(Cs)
    if len(B) == 0:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, bool)
    k = merge_ball_boxes(B, C); B, C = B[k], C[k]
    strict, relaxed = ball_shape_masks(ctx, B)
    ok = strict | relaxed
    B, C, rel = B[ok], C[ok], relaxed[ok]
    order = np.lexsort((-C, rel))[:ctx.BALL_TOPK]          # strict boxes first, then by confidence
    return B[order], C[order], rel[order]


def process_camera(ctx, cam_id, video_path, M, botsort_yaml, bytetrack_yaml, position=0):
    """
    Run player + ball detection & tracking on one camera.
    Returns a dict with:
        detections   – list[dict]  per-frame, per-object records
        color_data   – dict[track_id → list[dict]] with HSV + red_ratio samples
        embeddings   – float16 (N, D) ReID features; player detections carry `emb_idx` into it (-1 = none)
    M = worker: its own models and GPU (two workers run two cameras at the same time).
    """
    p_model, reid_ = M["player"], M["reid"]
    cap = cv2.VideoCapture(str(video_path))
    fps   = cap.get(cv2.CAP_PROP_FPS)
    fc    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    detections = []
    color_data = defaultdict(list)       # track_id → [{hsv, red_ratio}, ...]
    track_frame_count = Counter()         # track_id → n_frames seen

    # ReID: crops are buffered across frames and embedded in big batches
    emb_store, pend_d, pend_c = [], [], []
    def _flush():
        if not pend_c:
            return
        feats = reid_.embed(pend_c)
        for d_, f_ in zip(pend_d, feats):
            d_["emb_idx"] = len(emb_store)
            emb_store.append(f_)
        pend_d.clear(); pend_c.clear()

    f_start, f_stop = frame_range(ctx, fc)
    if f_start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)
    pbar = tqdm(total=f_stop - f_start, desc=f"cam{cam_id} ({M['tdev']})", unit="f", position=position, leave=True)

    fidx = f_start
    while cap.isOpened() and fidx < f_stop:
        ret, frame = cap.read()
        if not ret:
            break

        # ── Player detection + tracking ──────────────────────
        p_res = p_model.track(
            frame, persist=True,
            tracker=str(botsort_yaml),
            classes=[0],               # COCO person
            conf=ctx.PLAYER_CONF,
            iou=ctx.PLAYER_IOU,
            imgsz=ctx.INFER_IMGSZ,
            half=ctx.USE_HALF,
            device=M["dev"],
            verbose=False,
        )

        # ── Ball detection (v3: no tracker — Step 2 does the temporal filtering) ──
        bB, bC, bR = detect_ball_candidates(ctx, frame, M)

        # ── Collect player detections ────────────────────────
        frame_dets = []
        boxes = p_res[0].boxes
        if boxes is not None and len(boxes) > 0:
            for i in range(len(boxes)):
                bb   = boxes.xyxy[i].cpu().numpy()
                conf = float(boxes.conf[i].cpu())
                # If tracker hasn't assigned ID, assign a fallback pseudo-ID
                if boxes.id is not None and boxes.id[i] is not None:
                    tid = int(boxes.id[i].cpu())
                else:
                    tid = -1
                fx, fy = foot_point(bb)

                det = dict(
                    frame_idx=fidx, track_id=tid, det_type="player",
                    x1=float(bb[0]), y1=float(bb[1]),
                    x2=float(bb[2]), y2=float(bb[3]),
                    cx=float((bb[0]+bb[2])/2), cy=float((bb[1]+bb[3])/2),
                    foot_x=fx, foot_y=fy,
                    confidence=conf,
                    truncated=touches_border(bb, W, H),
                    emb_idx=-1,
                )
                detections.append(det)
                frame_dets.append(det)
                if tid >= 0:
                    track_frame_count[tid] += 1

        # ── Jersey colour samples (only tracked ids; id -1 can never be looked up later) ──
        #    every sample is tagged clean / not clean (occluded, truncated, low confidence) — STEP 13 prefers clean ones
        if frame_dets and fidx % ctx.COLOR_SAMPLE_EVERY == 0:
            _cb = np.array([[d_["x1"], d_["y1"], d_["x2"], d_["y2"]] for d_ in frame_dets])
            _clean = (color_clean_gate(ctx, _cb, [d_["confidence"] for d_ in frame_dets],
                                       [d_["truncated"] for d_ in frame_dets])
                      if ctx.COLOR_CLEAN_GATE else np.ones(len(frame_dets), bool))
            for d_, b_, c_ in zip(frame_dets, _cb, _clean):
                if d_["track_id"] < 0:
                    continue
                crop = extract_torso(ctx, frame, b_)
                if crop is None:
                    continue
                dc = dominant_color_hsv(crop)
                if dc is not None:
                    color_data[d_["track_id"]].append(dict(
                        hsv=dc, red_ratio=red_pixel_ratio(ctx, crop), frame=fidx, clean=bool(c_),
                    ))

        # ── ReID: embed the good crops of this frame ────────
        if reid_ is not None and frame_dets and fidx % ctx.REID_EVERY == 0:
            bxs = np.array([[d_["x1"], d_["y1"], d_["x2"], d_["y2"]] for d_ in frame_dets])
            ok_ = reid_gate(ctx, bxs, [d_["confidence"] for d_ in frame_dets], [d_["truncated"] for d_ in frame_dets])
            ok_ &= reid_feet_on_pitch(ctx, cam_id, bxs)
            for d_, b_, o_ in zip(frame_dets, bxs, ok_):
                if o_:
                    crop_ = reid_.prepare(frame, b_)
                    if crop_ is not None:
                        pend_d.append(d_); pend_c.append(crop_)
            if len(pend_c) >= ctx.REID_BATCH:
                _flush()

        # ── Collect ball candidates (v3: up to BALL_TOPK ball-like boxes, ranked; Step 2 v9 picks the right one per camera) ────
        for rank, (bb, conf, rel) in enumerate(zip(bB, bC, bR)):
            bcx = float((bb[0] + bb[2]) / 2)
            bcy = float((bb[1] + bb[3]) / 2)
            detections.append(dict(
                frame_idx=fidx, track_id=-1, det_type="ball",
                x1=float(bb[0]), y1=float(bb[1]),
                x2=float(bb[2]), y2=float(bb[3]),
                cx=bcx, cy=bcy,
                foot_x=bcx, foot_y=bcy,     # ball centre = "foot" point
                confidence=float(conf),
                truncated=touches_border(bb, W, H),
                ball_rank=rank, ball_relaxed=bool(rel),
            ))

        fidx += 1
        pbar.update(1)

    _flush()
    pbar.close()
    cap.release()

    return dict(
        cam_id=cam_id, fps=fps, total_frames=fidx - f_start,
        width=W, height=H,
        detections=detections,
        color_data=dict(color_data),
        track_frame_count=dict(track_frame_count),
        embeddings=(np.asarray(emb_store, dtype=np.float16) if emb_store else np.zeros((0, 0), np.float16)),
    )


def init_ball_tile_cache(ctx):
    """Notebook cell 14."""


    ctx._BALL_TILE_CACHE = {}
