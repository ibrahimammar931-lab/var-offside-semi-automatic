"""3D stage, section 14b: team kits painted per body part.
Source: 3d-reconstruction.ipynb cell(s) 41.
"""
import cv2
import numpy as np
from .multihmr import _player_fg, kit_vertex_colors, mhmr_parts


# =============== 14b. Team kits (v21): every body painted in its team's colours ===============
# Each player -> the kit of TEAM_KITS whose shirt + shorts colours are closest (Lab) to his own pixels in his boxes (both cameras: shirt band
# 20-45 % of the box height, shorts band 45-60 %, grass removed), unless KIT_OVERRIDE names one (player id or event uid). Body meshes are
# recoloured by region (shirt, shorts, socks, boots, skin, hair); the fallback tube mannequins of step 15 use the same palette.
def _lab(rgb): return cv2.cvtColor(np.uint8([[rgb[::-1]]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)


def _band_lab(im, box, f0, f1):
    fg, (X0, Y0), _ = _player_fg(im, box)
    if fg is None: return None
    x0, y0, x1, y1 = box; h = y1 - y0; ya, yb = int(y0 + f0*h - Y0), int(y0 + f1*h - Y0); xa, xb = int(x0 + 0.2*(x1 - x0) - X0), int(x1 - 0.2*(x1 - x0) - X0)
    sub = im[Y0:Y0 + fg.shape[0], X0:X0 + fg.shape[1]][max(0, ya):yb, max(0, xa):xb]; m = fg[max(0, ya):yb, max(0, xa):xb].astype(bool)
    if m.sum() < 6: return None
    return np.median(cv2.cvtColor(sub, cv2.COLOR_BGR2LAB)[m].astype(float), 0)


def _event_uid_of(ctx, r):
    ev = ctx.globals().get('EVENT')
    if ev is None or r.get('foot') is None: return None
    best = None
    for q in list(ev.get('players', [])) + list(ev.get('all_defenders', [])):
        d = np.hypot(q['x'] - r['foot'][0], q['y'] - r['foot'][1])
        if d < ctx.cfg.EVENT_MATCH_MAX_M and (best is None or d < best[0]): best = (d, str(q['uid']))
    return best[1] if best else None


def assign_kit(ctx, r):
    for key in (r['id'], _event_uid_of(ctx, r)):
        if key is not None and str(key) in ctx.cfg.KIT_OVERRIDE: return ctx.cfg.KIT_OVERRIDE[str(key)], 'override'
    kits = {k: (_lab(v['shirt']), _lab(v['shorts'])) for k, v in ctx.cfg.TEAM_KITS.items()}; cost = {k: [] for k in kits}
    for im, bk in ((ctx.img5, 'box5'), (ctx.img6, 'box6')):
        b = r.get(bk)
        if b is None: continue
        sh, so = _band_lab(im, b, 0.20, 0.45), _band_lab(im, b, 0.45, 0.60)
        for k, (ks, kso) in kits.items():
            c = (np.linalg.norm(sh - ks) if sh is not None else 0) + 0.5*(np.linalg.norm(so - kso) if so is not None else 0)
            if sh is not None or so is not None: cost[k].append(c)
    cost = {k: np.mean(v) for k, v in cost.items() if v}
    if not cost: return None, 'no pixels'
    k = min(cost, key=cost.get); srt = sorted(cost.values())
    return k, f"colour (cost {srt[0]:.0f} vs next {srt[1]:.0f})" if len(srt) > 1 else 'colour'


def team_kits(ctx):
    """Notebook cell 41."""

    if ctx.RUN_GK and ctx.cfg.RECONSTRUCT_ALL and ctx.cfg.MESH_COLORS == 'team' and ctx.cfg.TEAM_KITS:
        flip_ = np.linalg.det(ctx.cal5.R) < 0; by_kit = {}
        for r in [r for r in ctx.PLAYERS if r['ok']]:
            k, why = assign_kit(ctx, r)
            if k is None: print(f"{r['id']}: kit not decided ({why}), colours kept"); continue
            kit = ctx.cfg.TEAM_KITS[k]; pal = dict(r['palette']); pal.update(shirt=tuple(kit['shirt']), shorts=tuple(kit['shorts']), socks=tuple(kit['socks']),
                                                                          boots=tuple(kit.get('boots', ctx.cfg.KIT_BOOTS)), skin=tuple(ctx.cfg.KIT_SKIN), head=tuple(ctx.cfg.KIT_HAIR), hair=tuple(ctx.cfg.KIT_HAIR))
            r['palette'] = pal; r['kit'] = k; by_kit.setdefault(k, []).append(f"{r['id']}" + (f" ({why})" if why == 'override' else ''))
            if r.get('mesh_mhmr') is not None:
                r['parts'] = mhmr_parts(ctx, r['mesh_mhmr'], ctx.MHMR['faces'], pal, flip_); r['mesh_vcol'] = kit_vertex_colors(ctx, r['mesh_mhmr'], pal); r['scene_mesh'] = None
        for k, ids in by_kit.items(): print(f"kit {k}: {', '.join(ids)}")
        print("wrong team for someone? -> cfg.KIT_OVERRIDE = {'<id>': '<kit name>'}")
