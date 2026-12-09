"""3D stage, section 3: pitch model and calibration overlay.
Source: 3d-reconstruction.ipynb cell(s) 9.
"""
import cv2
import matplotlib.pyplot as plt
import numpy as np
from .setup import _show, savefig


def seg(p, q, n=80): return np.linspace(np.asarray(p, float), np.asarray(q, float), n)


def pitch_polylines(ctx):
    L, Wd = ctx.cfg.PITCH_L, ctx.cfg.PITCH_W; y0, y1 = ctx.cfg.PEN_Y; g0, g1 = ctx.cfg.GA_Y; px, gx = ctx.cfg.PEN_X, ctx.cfg.GA_X
    cy = Wd/2; th0 = np.arccos((px - ctx.cfg.SPOT_X)/ctx.cfg.ARC_R); th = np.linspace(-th0, th0, 120)
    arc = np.c_[ctx.cfg.SPOT_X + ctx.cfg.ARC_R*np.cos(th), cy + ctx.cfg.ARC_R*np.sin(th), np.zeros_like(th)]
    pa, pb = cy - ctx.cfg.GOAL_HALF, cy + ctx.cfg.GOAL_HALF; h = ctx.cfg.GOAL_H
    P = {
     'outline':     np.vstack([seg((0,0,0),(L,0,0)), seg((L,0,0),(L,Wd,0)), seg((L,Wd,0),(0,Wd,0)), seg((0,Wd,0),(0,0,0))]),
     'halfway':     seg((L/2,0,0),(L/2,Wd,0)),
     'penalty_box': np.vstack([seg((0,y0,0),(px,y0,0)), seg((px,y0,0),(px,y1,0)), seg((px,y1,0),(0,y1,0))]),
     'goal_area':   np.vstack([seg((0,g0,0),(gx,g0,0)), seg((gx,g0,0),(gx,g1,0)), seg((gx,g1,0),(0,g1,0))]),
     'arc':         arc,
     'spot':        np.vstack([seg((ctx.cfg.SPOT_X-.3,cy,0),(ctx.cfg.SPOT_X+.3,cy,0),5)]),
     'goal':        np.vstack([seg((0,pa,0),(0,pa,h)), seg((0,pa,h),(0,pb,h)), seg((0,pb,h),(0,pb,0))]),
    }
    if ctx.GOAL_RIGHT: P = {k: np.c_[L - v[:, 0], v[:, 1], v[:, 2]] for k, v in P.items()}   # model is written for the X = 0 goal; mirror it to X = L
    return P


def p16(p): return (int(round(p[0]*16)), int(round(p[1]*16)))


def draw_poly(img, calib, pts3, color, thick=1):
    uv, z = calib.project(pts3); ok = (z > 0.5) & np.all(np.abs(uv) < 1e5, 1)
    for a in range(len(uv) - 1):
        if ok[a] and ok[a+1]:
            cv2.line(img, p16(uv[a]), p16(uv[a+1]), color, thick, cv2.LINE_AA, 4)


def overlay_pitch(ctx, img, calib, thick=2):
    o = img.copy()
    for k, p in ctx.PITCH.items(): draw_poly(o, calib, p, ctx.COL[k], thick)
    return o


def pitch_mask(ctx, calib, margin):
    L, Wd, m = ctx.cfg.PITCH_L, ctx.cfg.PITCH_W, margin
    ring = np.vstack([seg((-m,-m,0),(L+m,-m,0),200), seg((L+m,-m,0),(L+m,Wd+m,0),200), seg((L+m,Wd+m,0),(-m,Wd+m,0),200), seg((-m,Wd+m,0),(-m,-m,0),200)])
    uv, z = calib.project(ring); uv = np.clip(uv, -3e4, 3e4)
    mk = np.zeros((ctx.H, ctx.W), np.uint8); cv2.fillPoly(mk, [np.round(uv).astype(np.int32)], 255); return mk


def pitch_overlay(ctx):
    """Notebook cell 9."""
    ctx.PITCH = pitch_polylines(ctx)
    ctx.COL = {'outline': (255,255,0), 'halfway': (255,255,0), 'penalty_box': (0,255,255), 'goal_area': (255,0,255),
           'arc': (0,165,255), 'spot': (0,0,255), 'goal': (0,0,255)}   # BGR
    if ctx.RUN_GK:

        fig, ax = plt.subplots(1, 2, figsize=(22, 6.5))
        for a, im, c in zip(ax, (ctx.img5, ctx.img6), (ctx.cal5, ctx.cal6)):
            a.imshow(cv2.cvtColor(overlay_pitch(ctx, im, c), cv2.COLOR_BGR2RGB)); a.set_title(f'{c.name}: projected pitch model (cyan = penalty box, magenta = goal area, orange = arc, red = goal)'); a.axis('off')
        plt.tight_layout(); savefig(ctx, fig, 'calibration_overlay.png'); _show(ctx)
    if ctx.RUN_GK:
        ctx.ROI5 = pitch_mask(ctx, ctx.cal5, ctx.cfg.PITCH_ROI_MARGIN); ctx.ROI6 = pitch_mask(ctx, ctx.cal6, ctx.cfg.PITCH_ROI_MARGIN)
