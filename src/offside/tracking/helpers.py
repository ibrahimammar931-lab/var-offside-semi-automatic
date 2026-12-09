"""Step 1 helpers: torso crop, jersey colour features, foot point, border test (STEP 07).
Source: detection-tracking-fusion2d.ipynb cell(s) 9.
"""
from sklearn.cluster import KMeans
import cv2
import numpy as np


# ╔══════════════════════════════════════════════════════════════════╗
# ║  STEP 07  ·  HELPER FUNCTIONS                                    ║
# ╚══════════════════════════════════════════════════════════════════╝

def extract_torso(ctx, frame: np.ndarray, bbox) -> np.ndarray | None:
    """Crop the jersey/torso region from a bounding box."""
    x1, y1, x2, y2 = map(int, bbox[:4])
    bh, bw = y2 - y1, x2 - x1
    if bh * bw < ctx.MIN_BBOX_AREA:
        return None
    ty1 = y1 + int(ctx.TORSO_Y_TOP * bh)
    ty2 = y1 + int(ctx.TORSO_Y_BOT * bh)
    tx1 = x1 + int(ctx.TORSO_X_PAD * bw)
    tx2 = x2 - int(ctx.TORSO_X_PAD * bw)
    ty1, ty2 = max(0, ty1), min(frame.shape[0], ty2)
    tx1, tx2 = max(0, tx1), min(frame.shape[1], tx2)
    crop = frame[ty1:ty2, tx1:tx2]
    return crop if crop.size > 0 and crop.shape[0] > 8 and crop.shape[1] > 8 else None


def dominant_color_hsv(crop: np.ndarray, k: int = 3) -> np.ndarray | None:
    """Return the dominant non-green HSV colour of a jersey crop via K-means."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    px  = hsv.reshape(-1, 3).astype(np.float32)
    # filter: remove grass-green, very dark, very bright
    green = (px[:, 0] >= 30) & (px[:, 0] <= 85) & (px[:, 1] > 40)
    dark  = px[:, 2] < 30
    blow  = (px[:, 2] > 250) & (px[:, 1] < 25)
    keep  = ~green & ~dark & ~blow
    px = px[keep]
    if len(px) < 15:
        # fall back: drop only dark/blown
        px = hsv.reshape(-1, 3).astype(np.float32)
        px = px[(px[:, 2] >= 25) & ~((px[:, 2] > 250) & (px[:, 1] < 25))]
    if len(px) < 5:
        # absolute fallback: take all pixels
        px = hsv.reshape(-1, 3).astype(np.float32)
    if len(px) == 0:
        return None
    n = min(k, max(1, len(px) // 10))
    km = KMeans(n_clusters=n, n_init=3, max_iter=50, random_state=42)
    km.fit(px)
    _, counts = np.unique(km.labels_, return_counts=True)
    return km.cluster_centers_[np.argmax(counts)]   # H, S, V


def red_pixel_ratio(ctx, crop: np.ndarray) -> float:
    """Fraction of pixels in the crop that are red in HSV."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=bool)
    for lo, hi in ctx.RED_HUE_RANGES:
        mask |= (
            (hsv[:, :, 0] >= lo) & (hsv[:, :, 0] <= hi) &
            (hsv[:, :, 1] > ctx.RED_SAT_MIN) & (hsv[:, :, 2] > ctx.RED_VAL_MIN)
        )
    return float(mask.sum()) / mask.size


def hsv_to_cart(hsv_color: np.ndarray) -> np.ndarray:
    """HSV → 4-D cartesian feature (handles circular hue)."""
    h, s, v = hsv_color
    rad = h * np.pi / 90.0        # OpenCV H ∈ [0,180] → [0, 2π]
    return np.array([
        np.cos(rad) * (s / 255.0),
        np.sin(rad) * (s / 255.0),
        s / 255.0,
        v / 255.0,
    ])


def hsv_to_lab(hsv_color: np.ndarray) -> np.ndarray:
    """OpenCV HSV (H 0-180) → CIELAB (L 0-100, a*, b* centred on 0). Lab separates white / grey / black kits
    and is far more perceptually uniform than HSV, whose hue is meaningless at low saturation."""
    h, s, v = np.clip(np.asarray(hsv_color, np.float64), 0, [179, 255, 255])
    bgr = cv2.cvtColor(np.uint8([[[round(h), round(s), round(v)]]]), cv2.COLOR_HSV2BGR).astype(np.float32) / 255.0
    L, a, b = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[0, 0]   # float input → L 0-100, a/b ≈ -128..127
    return np.array([L, a, b], np.float64)


def hsv_mean_to_hex(hsvs) -> str:
    """Display colour of a group of HSV colours (circular mean for hue)."""
    hsvs = np.asarray(hsvs, np.float64).reshape(-1, 3)
    r = hsvs[:, 0] * np.pi / 90.0
    h = (np.arctan2(np.sin(r).mean(), np.cos(r).mean()) * 90.0 / np.pi) % 180
    return cart_to_hex(hsv_to_cart(np.array([h, np.median(hsvs[:, 1]), np.median(hsvs[:, 2])])))


def color_clean_gate(ctx, boxes, confs, truncs) -> np.ndarray:
    """Which player boxes of ONE frame give an uncontaminated jersey colour (not cut by the border, confident,
    and not covered by another player's box — an overlapping box mixes two kits, often of opposite teams)."""
    n = len(boxes)
    if n == 0:
        return np.zeros(0, bool)
    b = np.asarray(boxes, np.float64)
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    ok = (np.asarray(confs) >= ctx.COLOR_MIN_CONF) & ~np.asarray(truncs, bool)
    if n > 1:
        ix1 = np.maximum(b[:, None, 0], b[None, :, 0]); iy1 = np.maximum(b[:, None, 1], b[None, :, 1])
        ix2 = np.minimum(b[:, None, 2], b[None, :, 2]); iy2 = np.minimum(b[:, None, 3], b[None, :, 3])
        inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
        np.fill_diagonal(inter, 0.0)
        cover = (inter / np.maximum(w * h, 1e-6)[:, None]).max(axis=1)
        ok &= cover <= ctx.COLOR_MAX_OVERLAP
    return ok


def cart_to_hex(feat: np.ndarray) -> str:
    """Cartesian feature → hex colour string for display."""
    hx, hy, s_n, v_n = feat
    h = (np.arctan2(hy, hx) * 90.0 / np.pi) % 180
    s, v = s_n * 255, v_n * 255
    bgr = cv2.cvtColor(np.uint8([[[int(h), int(s), int(v)]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return f"#{bgr[2]:02x}{bgr[1]:02x}{bgr[0]:02x}"


def foot_point(bbox):
    """Bottom-centre of bounding box — the point that touches the pitch."""
    x1, y1, x2, y2 = bbox[:4]
    return (x1 + x2) / 2.0, float(y2)


def touches_border(bbox, W, H, m=3):
    """True if the box is cut by the image edge (its foot point is then unreliable)."""
    x1, y1, x2, y2 = bbox[:4]
    return bool(x1 <= m or y1 <= m or x2 >= W - m or y2 >= H - m)
