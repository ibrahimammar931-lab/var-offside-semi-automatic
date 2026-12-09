"""3D stage, section 5: 2D pose (ViTPose++ or YOLO-pose) on an upscaled crop, flip / box-jitter TTA.
Source: 3d-reconstruction.ipynb cell(s) 13.
"""
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import time
import torch
from .pitch import p16
from .setup import _show, savefig


def crop_for_pose(ctx, img, box, min_px=None):
    x0, y0, x1, y1 = box; w, h = x1 - x0, y1 - y0; m = ctx.cfg.POSE_MARGIN; min_px = min_px or ctx.cfg.POSE_MIN_PERSON_PX
    X0, Y0, X1, Y1 = int(max(0, x0 - m*w)), int(max(0, y0 - m*h)), int(min(ctx.W, x1 + m*w)), int(min(ctx.H, y1 + m*h))
    crop = img[Y0:Y1, X0:X1]; s = max(1.0, min_px / h)
    big = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_LANCZOS4); sx, sy = big.shape[1]/crop.shape[1], big.shape[0]/crop.shape[0]
    return big, (sx, sy, X0, Y0)


def load_vitpose(ctx):
    from transformers import AutoProcessor, VitPoseForPoseEstimation
    name = ctx.cfg.VITPOSE_MODEL; dev = (f'cuda:{ctx.POSE_DEV}' if isinstance(ctx.POSE_DEV, int) else 'cpu'); cache = str(Path(ctx.cfg.WEIGHTS_DIR) / 'hf')
    proc = AutoProcessor.from_pretrained(name, cache_dir=cache); model = VitPoseForPoseEstimation.from_pretrained(name, cache_dir=cache).to(dev).eval()
    return dict(proc=proc, model=model, dev=dev, plus=('plus' in name.lower()), name=name)


def pose_on_vit(ctx, crop, box_crop):
    from PIL import Image
    h, w = crop.shape[:2]; x0, y0, x1, y1 = [float(v) for v in box_crop]; xywh = np.array([[x0, y0, x1 - x0, y1 - y0]], dtype=np.float32)
    inp = ctx.VIT['proc'](Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)), boxes=[xywh], return_tensors='pt').to(ctx.VIT['dev'])
    kw = dict(dataset_index=torch.tensor([0], device=ctx.VIT['dev'])) if ctx.VIT['plus'] else {}           # expert 0 = COCO
    with torch.no_grad(): out = ctx.VIT['model'](**inp, **kw)
    res = ctx.VIT['proc'].post_process_pose_estimation(out, boxes=[xywh])[0][0]
    xy, sc = res['keypoints'].detach().cpu().numpy().astype(float), res['scores'].detach().cpu().numpy().astype(float)
    if xy.shape != (17, 2) or not np.all(np.isfinite(xy)) or xy[:, 0].min() < -0.2*w or xy[:, 0].max() > 1.2*w or xy[:, 1].min() < -0.2*h or xy[:, 1].max() > 1.2*h:
        raise RuntimeError(f'ViTPose returned keypoints that do not fit the crop (shape {xy.shape})')    # sanity guard: wrong output format -> fall back to YOLO
    return xy, sc


def pose_on(ctx, model, crop, expect, box_crop=None):
    pass  # notebook: global VIT, VIT_WARNED
    if ctx.VIT is not None and box_crop is not None:
        try: return pose_on_vit(ctx, crop, box_crop)
        except Exception as e_:
            if not ctx.VIT_WARNED: print(f'ViTPose failed at run time ({type(e_).__name__}: {str(e_)[:160]}) -> using YOLO11x-pose from now on'); ctx.VIT_WARNED = True
            ctx.VIT = None
    h, w = crop.shape[:2]; imgsz = int(min(1280, np.ceil(max(h, w)/32)*32))
    r = model.predict(crop, imgsz=imgsz, conf=0.01, device=ctx.POSE_DEV, verbose=False)[0]
    if r.keypoints is None or len(r.boxes) == 0: return None
    xy, kc = r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy(); bx = r.boxes.xyxy.cpu().numpy(); sc = r.boxes.conf.cpu().numpy()
    ctr = np.c_[(bx[:, 0]+bx[:, 2])/2, (bx[:, 1]+bx[:, 3])/2]; score = np.linalg.norm(ctr - expect, axis=1)/h - 0.5*sc
    i = int(np.argmin(score)); return xy[i], kc[i]


def align_flip_pass(ctx, a_xy, a_cf, b_xy, b_cf):
    """The mirrored-image pass can name left/right the other way round (typical for players seen from behind). Averaging the two passes would then put both
    knees/ankles halfway between the legs (legs glued together). Swap a chain of the second pass when that matches the first pass much better."""
    b_xy, b_cf = b_xy.copy(), b_cf.copy()
    for Lj, Rj in ctx.LR_GROUPS:
        L, R = list(Lj), list(Rj)
        keep = np.linalg.norm(a_xy[L] - b_xy[L], axis=1).sum() + np.linalg.norm(a_xy[R] - b_xy[R], axis=1).sum()
        swap = np.linalg.norm(a_xy[L] - b_xy[R], axis=1).sum() + np.linalg.norm(a_xy[R] - b_xy[L], axis=1).sum()
        if swap < 0.7*keep: b_xy[L + R], b_cf[L + R] = b_xy[R + L], b_cf[R + L]
    return b_xy, b_cf


def _one_pass(ctx, model, img, box, min_px, flip, bscale):
    """One pose pass. Returns keypoints in FULL-IMAGE pixels (un-mirrored, COCO left/right order), confidences, and the crop that was fed."""
    crop, info = crop_for_pose(ctx, img, box, min_px); sx, sy, X0, Y0 = info; ch, cw = crop.shape[:2]
    bx = np.array([(box[0]-X0)*sx, (box[1]-Y0)*sy, (box[2]-X0)*sx, (box[3]-Y0)*sy])
    if bscale != 1.0: c = (bx[:2] + bx[2:])/2; hw = (bx[2:] - bx[:2])/2*bscale; bx = np.r_[c - hw, c + hw]
    exp = np.array([(bx[0]+bx[2])/2, (bx[1]+bx[3])/2]); fed = crop
    if flip: fed = crop[:, ::-1].copy(); bx = np.array([cw - bx[2], bx[1], cw - bx[0], bx[3]]); exp = np.array([cw - exp[0], exp[1]])
    r = pose_on(ctx, model, fed, exp, bx)
    if r is None: return None
    xy, kc = r
    if flip: xy = np.c_[cw - xy[:, 0], xy[:, 1]][ctx.FLIP_IDX]; kc = kc[ctx.FLIP_IDX]
    return np.c_[xy[:, 0]/sx + X0, xy[:, 1]/sy + Y0], kc, crop, info


def estimate_pose(ctx, img, box, model):
    flips = (False, True) if ctx.cfg.USE_FLIP_TTA else (False,)
    passes, first = [], None
    for mp in ctx.cfg.POSE_TTA_SCALES:
        for bs in (ctx.cfg.POSE_BOX_JITTER if ctx.VIT is not None else (1.0,)):             # box jitter only helps the top-down ViTPose
            for fl in flips:
                r = _one_pass(ctx, model, img, box, mp, fl, bs)
                if r is None: continue
                if first is None: first = r[2:]
                passes.append((r[0], r[1]))
    if not passes: raise RuntimeError('pose model found no person in the crop of the goalkeeper')
    ref_xy, ref_cf = passes[0]
    aligned = [(ref_xy, ref_cf)] + [align_flip_pass(ctx, ref_xy, ref_cf, xy, cf) for xy, cf in passes[1:]]      # fix left/right naming of the other passes
    XY = np.stack([p[0] for p in aligned]); CF = np.stack([p[1] for p in aligned]); K = len(aligned)       # (K,17,2), (K,17)
    w = CF[..., None] + 1e-6; kp = (w*XY).sum(0)/w.sum(0); cf = CF.mean(0)
    spread = np.linalg.norm(XY - XY[0], axis=2).max(0) if K > 1 else np.zeros(17)                           # image px: largest disagreement with the first pass
    far = spread > ctx.cfg.FLIP_SPREAD_MAX_PX                    # the passes still disagree -> do not average (joint would land in between): keep the most confident pass
    if far.any():
        best = CF.argmax(0); kb = XY[best, np.arange(17)]; cb = CF[best, np.arange(17)]*0.9
        kp = np.where(far[:, None], kb, kp); cf = np.where(far, cb, cf)
    return dict(kp=kp, conf=cf, spread_px=spread, crop=first[0], crop_info=first[1], n_passes=K)


def draw_skeleton_px(ctx, img, kp, conf=None, color=(0, 255, 0), r=2):
    for i, j in ctx.EDGES:
        cv2.line(img, p16(kp[i]), p16(kp[j]), color, 1, cv2.LINE_AA, 4)
    for k, p in enumerate(kp):
        cv2.circle(img, p16(p), int(r*16), color if conf is None or conf[k] >= ctx.cfg.KP_CONF_MIN else (0, 0, 255), -1, cv2.LINE_AA, 4)


def pose_target(ctx):
    """Notebook cell 13."""
    ctx.KP_NAMES = ['nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
                'left_wrist', 'right_wrist', 'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle']
    ctx.FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
    ctx.EDGES = [(0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16),(0,5),(0,6)]

    # ---------------- ViTPose backend (Hugging Face transformers; weights are downloaded automatically, nothing to upload)
    ctx.VIT = None; ctx.VIT_WARNED = False

    if ctx.cfg.POSE_BACKEND == 'vitpose':
        try:
            t0_ = time.time(); ctx.VIT = load_vitpose(ctx); print(f"pose backend: ViTPose ({ctx.VIT['name']}) on {ctx.VIT['dev']}, loaded in {time.time()-t0_:.1f}s")
        except Exception as e_:
            ctx.VIT = None; print(f'pose backend: ViTPose could not be loaded ({type(e_).__name__}: {str(e_)[:160]}) -> falling back to YOLO11x-pose')
    else: print('pose backend: YOLO11x-pose')

    ctx.LR_GROUPS = [((5, 7, 9), (6, 8, 10)), ((11, 13, 15), (12, 14, 16)), ((1, 3), (2, 4))]    # (left chain, right chain): shoulder-elbow-wrist, hip-knee-ankle, eye-ear
    if ctx.RUN_GK:

        t0 = time.time(); ctx.pose = {n: estimate_pose(ctx, im, ctx.gk[n]['box'], ctx.pose_model) for n, im in ((ctx.NA, ctx.img5), (ctx.NB, ctx.img6))}
        print(f'pose done in {time.time()-t0:.1f}s')
        df = pd.DataFrame({'joint': ctx.KP_NAMES, 'u5': ctx.pose[ctx.NA]['kp'][:, 0], 'v5': ctx.pose[ctx.NA]['kp'][:, 1], 'conf5': ctx.pose[ctx.NA]['conf'], 'flip_spread5_px': ctx.pose[ctx.NA]['spread_px'],
                           'u6': ctx.pose[ctx.NB]['kp'][:, 0], 'v6': ctx.pose[ctx.NB]['kp'][:, 1], 'conf6': ctx.pose[ctx.NB]['conf'], 'flip_spread6_px': ctx.pose[ctx.NB]['spread_px']}).round(2)
        ctx.display(df) if 'display' in ctx.globals() else print(df.to_string())
        fig, ax = plt.subplots(1, 4, figsize=(20, 6))
        for k, (name, im) in enumerate(((ctx.NA, ctx.img5), (ctx.NB, ctx.img6))):
            kp = ctx.pose[name]['kp']; b = ctx.gk[name]['box']; cx, cy = (b[0]+b[2])/2, (b[1]+b[3])/2; x0, y0, x1, y1 = int(max(cx-60, 0)), int(max(cy-80, 0)), int(min(cx+60, ctx.W)), int(min(cy+80, ctx.H))
            big = cv2.resize(im[y0:y1, x0:x1], None, fx=6, fy=6, interpolation=cv2.INTER_LANCZOS4); v = big.copy()
            draw_skeleton_px(ctx, v, (kp - [x0, y0])*6, ctx.pose[name]['conf'], r=2)
            ax[2*k].imshow(cv2.cvtColor(ctx.pose[name]['crop'], cv2.COLOR_BGR2RGB)); ax[2*k].set_title(f'{name} upscaled crop fed to the pose model'); ax[2*k].axis('off')
            ax[2*k+1].imshow(cv2.cvtColor(v, cv2.COLOR_BGR2RGB), extent=(x0, x1, y1, y0)); ax[2*k+1].set_title(f'{name} 2D keypoints (red = conf < {ctx.cfg.KP_CONF_MIN})')
        plt.tight_layout(); savefig(ctx, fig, 'pose_2d.png'); _show(ctx)
