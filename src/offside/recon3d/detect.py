"""3D stage, section 4: person detection, the target person (second-last defender / receiver / keeper).
Source: 3d-reconstruction.ipynb cell(s) 11.
"""
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import os
import time
from .event import gx
from .setup import _show, savefig


def load_yolo(ctx, name):
    from ultralytics import YOLO
    wd = Path(ctx.cfg.WEIGHTS_DIR); wd.mkdir(parents=True, exist_ok=True); p = wd / name
    if p.exists(): return YOLO(str(p))
    cwd = os.getcwd(); os.chdir(wd)
    try: m = YOLO(name)                     # downloads into the weights dir (cached for later runs)
    finally: os.chdir(cwd)
    return m


def yellow_mask(ctx, bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV); return cv2.inRange(hsv, np.array(ctx.cfg.YEL_HSV_LO), np.array(ctx.cfg.YEL_HSV_HI))


def yellow_fraction(ctx, mask, box):
    x0, y0, x1, y1 = box; w, h = x1 - x0, y1 - y0
    a, b = int(max(0, y0 + ctx.cfg.TORSO_Y[0]*h)), int(min(mask.shape[0], y0 + ctx.cfg.TORSO_Y[1]*h))
    c, d = int(max(0, x0 + ctx.cfg.TORSO_X[0]*w)), int(min(mask.shape[1], x0 + ctx.cfg.TORSO_X[0]*w + (ctx.cfg.TORSO_X[1]-ctx.cfg.TORSO_X[0])*w))
    r = mask[a:b, c:d]; return float((r > 0).mean()) if r.size else 0.0


def detect_goalkeeper(ctx, img, roi, model=None, cal=None):
    ymask = yellow_mask(ctx, img); cands = []
    if ctx.cfg.GK_SELECT in ('goal', 'point') and model is not None and cal is not None:   # kit colour does not matter: the person closest to the goal centre (or to TARGET_XY)
        goal_xy = np.array(ctx.cfg.TARGET_XY, float) if ctx.cfg.GK_SELECT == 'point' else np.array([gx(ctx, 0.0), ctx.cfg.PITCH_W/2])
        r = model.predict(img, imgsz=ctx.cfg.DET_IMGSZ, conf=ctx.cfg.ALL_DET_CONF, classes=[0], device=ctx.DET_DEV, verbose=False)[0]
        for (x0, y0, x1, y1), cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            fx_, fy_ = int(np.clip((x0+x1)/2, 0, ctx.W-1)), int(np.clip(y1-1, 0, ctx.H-1))
            if roi[fy_, fx_] == 0 or (y1 - y0) < ctx.cfg.MIN_PERSON_H_PX: continue
            gxy = cal.ray_ground(np.array([[(x0 + x1)/2, y1]]))[0][:2]
            cands.append(dict(box=[float(x0), float(y0), float(x1), float(y1)], conf=float(cf), yellow=yellow_fraction(ctx, ymask, (x0, y0, x1, y1)), source='yolo-nearest-goal', goal_dist=float(np.linalg.norm(gxy - goal_xy))))
        near = [c for c in cands if c['goal_dist'] <= ctx.cfg.GK_MAX_GOAL_DIST]
        if not near: raise RuntimeError(f'target not found: no person within {ctx.cfg.GK_MAX_GOAL_DIST} m of ' + (f'TARGET_XY {ctx.cfg.TARGET_XY}' if ctx.cfg.GK_SELECT == 'point' else f'the {ctx.GOAL_WORD} goal centre')
                                        + f' in {ctx.NA}/{ctx.NB} (check cfg.CAM_PAIR / cfg.GOAL_SIDE / cfg.TARGET_XY / cfg.GK_MAX_GOAL_DIST / cfg.ALL_DET_CONF)')
        return min(near, key=lambda c: c['goal_dist']), cands, ymask
    if model is not None:
        r = model.predict(img, imgsz=ctx.cfg.DET_IMGSZ, conf=ctx.cfg.DET_CONF, classes=[0], device=ctx.DET_DEV, verbose=False)[0]
        for (x0, y0, x1, y1), cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            fx_, fy_ = int(np.clip((x0+x1)/2, 0, ctx.W-1)), int(np.clip(y1-1, 0, ctx.H-1))
            if roi[fy_, fx_] == 0: continue
            cands.append(dict(box=[float(x0), float(y0), float(x1), float(y1)], conf=float(cf), yellow=yellow_fraction(ctx, ymask, (x0, y0, x1, y1)), source='yolo'))
    good = [c for c in cands if c['yellow'] >= ctx.cfg.YEL_MIN_FRAC]
    if good: return max(good, key=lambda c: c['yellow']), cands, ymask
    # ---- fallback: yellow blob on the pitch
    m = cv2.morphologyEx(cv2.bitwise_and(ymask, roi), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    ok = [i for i in range(1, n) if 15 <= st[i, cv2.CC_STAT_AREA] <= 3000 and st[i, cv2.CC_STAT_HEIGHT] <= 80]
    if not ok:
        raise RuntimeError('goalkeeper not found: neither YOLO nor the yellow blob fallback produced a candidate (check cfg.YEL_HSV_* / cfg.DET_CONF)')
    i = max(ok, key=lambda k: st[k, cv2.CC_STAT_AREA]); x, y, w, h, a = st[i]
    Hp = 3.0*h; cx = x + w/2; top = y - 0.12*Hp
    c = dict(box=[cx - 0.25*Hp, top, cx + 0.25*Hp, top + Hp], conf=0.0, yellow=float(a)/(w*h), source='colour-blob')
    return c, cands + [c], ymask


def detect_target(ctx):
    """Notebook cell 11."""

    t0 = time.time(); ctx.det_model = load_yolo(ctx, ctx.cfg.DET_MODEL); ctx.pose_model = load_yolo(ctx, ctx.cfg.POSE_MODEL)
    print(f'models loaded in {time.time()-t0:.1f}s')
    if ctx.RUN_GK:

        ctx.gk = {}
        for name, im, roi, cal in ((ctx.NA, ctx.img5, ctx.ROI5, ctx.cal5), (ctx.NB, ctx.img6, ctx.ROI6, ctx.cal6)):
            best, cands, ymask = detect_goalkeeper(ctx, im, roi, ctx.det_model, cal); ctx.gk[name] = best
            print(f"{name}: {len(cands)} candidate(s) on the pitch")
            for c in cands: print('    box', np.round(c['box'], 1), f"conf={c['conf']:.2f} yellow={c['yellow']:.2f} src={c['source']}" + (f" dist_to_goal={c['goal_dist']:.1f} m" if 'goal_dist' in c else '') + ('   <== goalkeeper' if c is best else ''))
        fig, ax = plt.subplots(1, 4, figsize=(20, 5.5))
        for k, (name, im) in enumerate(((ctx.NA, ctx.img5), (ctx.NB, ctx.img6))):
            b = ctx.gk[name]['box']; vis = im.copy(); cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 1)
            ax[2*k].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)); ax[2*k].set_title(f"{name} full frame ({ctx.gk[name]['source']})"); ax[2*k].axis('off')
            cx, cy = (b[0]+b[2])/2, (b[1]+b[3])/2; x0, y0, x1, y1 = int(max(cx-60, 0)), int(max(cy-80, 0)), int(min(cx+60, ctx.W)), int(min(cy+80, ctx.H))
            ax[2*k+1].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)[y0:y1, x0:x1], extent=(x0, x1, y1, y0), interpolation='lanczos'); ax[2*k+1].set_title(f'{name} zoom, box h = {b[3]-b[1]:.0f} px')
        plt.tight_layout(); savefig(ctx, fig, 'goalkeeper_detection.png'); _show(ctx)
