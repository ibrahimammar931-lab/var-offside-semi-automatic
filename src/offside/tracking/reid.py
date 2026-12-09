"""Step 1 appearance ReID: OSNet extractor and crop quality gates (STEP 09b).
Source: detection-tracking-fusion2d.ipynb cell(s) 13.
"""
from pathlib import Path
import cv2
import numpy as np
import torch


class ReIDExtractor:
    """OSNet embedder.  prepare(): frame+box → small RGB crop.  embed(): crops → L2-normalised features (N, D)."""
    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD  = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, ctx, model_name, weights_path, device, batch, allow_imagenet=False):
        self.ctx = ctx
        import torchreid
        self.device, self.batch = device, batch
        self.half = device.startswith("cuda")
        have_w = weights_path is not None and Path(weights_path).exists()
        if not have_w and not allow_imagenet:
            raise FileNotFoundError(f"ReID checkpoint not found: {weights_path}")
        # num_classes is irrelevant at inference (only the 512-d feature vector is used)
        self.model = torchreid.models.build_model(model_name, num_classes=1, loss="softmax",
                                                  pretrained=(not have_w))
        if have_w:
            self._load_weights(weights_path)
        else:
            print("  ⚠ using ImageNet-only weights: embeddings will NOT separate people well")
        self.model.to(device).eval()
        if self.half:
            self.model.half()

    def _load_weights(self, path):
        try:
            ck = torch.load(str(path), map_location="cpu", weights_only=False)
        except TypeError:                       # older torch without weights_only
            ck = torch.load(str(path), map_location="cpu")
        sd = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
        sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
        msd = self.model.state_dict()
        ok = {k: v for k, v in sd.items() if k in msd and tuple(v.shape) == tuple(msd[k].shape)}
        body = [k for k in msd if not k.startswith("classifier")]
        frac = sum(k in ok for k in body) / max(1, len(body))
        print(f"  ReID weights: {len(ok)}/{len(msd)} tensors matched ({100 * frac:.0f}% of the backbone)")
        if frac < 0.9:
            raise RuntimeError("checkpoint does not match this architecture (REID_MODEL_NAME?)")
        self.model.load_state_dict(ok, strict=False)

    def prepare(self, frame_bgr, bb):
        H, W = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in bb[:4]]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            return None
        crop = cv2.resize(frame_bgr[y1:y2, x1:x2], (self.ctx.REID_INPUT_W, self.ctx.REID_INPUT_H), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)          # resize() already copied the pixels

    @torch.no_grad()
    def embed(self, crops):
        outs = []
        for i in range(0, len(crops), self.batch):
            x = np.stack(crops[i:i + self.batch]).astype(np.float32) / 255.0
            x = (x - self.MEAN) / self.STD
            t = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(self.device)
            if self.half:
                t = t.half()
            f = torch.nn.functional.normalize(self.model(t).float(), dim=1)
            outs.append(f.cpu().numpy())
        return np.concatenate(outs, axis=0) if outs else np.zeros((0, 0), np.float32)


# ── crop quality gates (pure numpy) ──────────────────────────────────────
def reid_gate(ctx, boxes, confs, truncs):
    """Which player boxes of ONE frame are good enough to embed. boxes (n,4) xyxy."""
    n = len(boxes)
    if n == 0:
        return np.zeros(0, bool)
    b = np.asarray(boxes, np.float64)
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    ok = (np.asarray(confs) >= ctx.REID_MIN_CONF) & (h >= ctx.REID_MIN_H) & (w >= ctx.REID_MIN_W)
    ar = h / np.maximum(w, 1e-6)
    ok &= (ar >= 1.2) & (ar <= 4.5)                          # standing-person aspect ratio
    if ctx.REID_SKIP_TRUNCATED:
        ok &= ~np.asarray(truncs, bool)
    if n > 1:                                                # how much of MY box is covered by someone else's box
        ix1 = np.maximum(b[:, None, 0], b[None, :, 0]); iy1 = np.maximum(b[:, None, 1], b[None, :, 1])
        ix2 = np.minimum(b[:, None, 2], b[None, :, 2]); iy2 = np.minimum(b[:, None, 3], b[None, :, 3])
        inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
        np.fill_diagonal(inter, 0.0)
        cover = (inter / np.maximum(w * h, 1e-6)[:, None]).max(axis=1)
        ok &= cover <= ctx.REID_MAX_OVERLAP
    return ok


def reid_feet_on_pitch(ctx, cam_id, boxes):
    """Cheap pre-filter so spectators / staff are not embedded (uses the calibration loaded in STEP 09)."""
    n = len(boxes)
    calib = ctx.calibs.get(cam_id)
    if n == 0 or calib is None or ctx.PITCH_BOUNDS is None:
        return np.ones(n, bool)
    b = np.asarray(boxes, np.float64)
    pts = np.stack([(b[:, 0] + b[:, 2]) / 2.0, b[:, 3]], axis=1)
    xyz, valid = calib.pixel_to_plane(pts, 0.0)
    ga = calib.ground_axes
    m = (ctx.PITCH_MARGIN_M + ctx.REID_PITCH_EXTRA_M) / ctx.WORLD_TO_METERS
    (a0, a1), (b0, b1) = ctx.PITCH_BOUNDS
    a, c = xyz[:, ga[0]], xyz[:, ga[1]]
    return valid & (a >= a0 - m) & (a <= a1 + m) & (c >= b0 - m) & (c <= b1 + m)


def load_reid(ctx):
    """Notebook cell 13."""
    # ╔══════════════════════════════════════════════════════════════════╗
    # ║  STEP 09b  ·  APPEARANCE REID: EXTRACTOR + CROP QUALITY GATES    ║
    # ╚══════════════════════════════════════════════════════════════════╝

    ctx.reid = None   # stays None → the rest of the pipeline behaves exactly as without ReID


    # ── load one model per worker / GPU (any failure → ReID off everywhere, pipeline unchanged) ──────────
    if ctx.USE_REID:
        try:
            for w_ in ctx.WORKERS:
                w_["reid"] = ReIDExtractor(ctx, ctx.REID_MODEL_NAME, ctx.REID_WEIGHTS_PATH, w_["tdev"], ctx.REID_BATCH, ctx.REID_ALLOW_IMAGENET_FALLBACK)
                _t = w_["reid"].embed([np.random.randint(0, 255, (ctx.REID_INPUT_H, ctx.REID_INPUT_W, 3), np.uint8) for _ in range(2)])
                print(f"ReID ready ✓  {ctx.REID_MODEL_NAME} on {w_['tdev']}  |  feature dim {_t.shape[1]}  |  |f|={np.linalg.norm(_t[0]):.3f}")
            if ctx.WORKERS[0]["tdev"] == "cpu":
                print("  ⚠ no GPU: embedding every detection on CPU will be slow — raise REID_EVERY")
        except Exception as e:
            for w_ in ctx.WORKERS:
                w_["reid"] = None
            print(f"⚠ ReID DISABLED ({type(e).__name__}: {e})\n  → continuing without appearance embeddings (identical to the old pipeline).")
    else:
        print("ReID disabled by config (USE_REID = False)")
    ctx.reid = ctx.WORKERS[0]["reid"]        # used by the summary / saved config only
