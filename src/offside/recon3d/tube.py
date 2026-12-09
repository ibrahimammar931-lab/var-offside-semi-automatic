"""3D stage, section 15: tube mannequin for players without a body mesh.
Source: 3d-reconstruction.ipynb cell(s) 43.
"""
import numpy as np
from .mesh import build_mannequin
from .natural import natural_skeleton


def tube_mannequins(ctx):
    """Notebook cell 43."""
    if ctx.RUN_GK and ctx.cfg.RECONSTRUCT_ALL and ctx.cfg.NATURAL_MANNEQUIN:
        _todo = [r for r in ctx.PLAYERS if r['ok'] and r.get('mesh_mhmr') is None]      # only players without a body mesh (step 14)
        if ctx.cfg.MANNEQUIN_MODEL == 'multihmr2': print(f'tube mannequin for {len(_todo)} player(s) without a body mesh' + (': ' + ', '.join(r['id'] for r in _todo) if _todo else ''))
        for r in _todo:
            try:
                Xn, why = natural_skeleton(ctx, r)
                if Xn is None: print(f"{r['id']}: natural mannequin skipped ({why}), measured one kept"); continue
                # same place as the measured player: pelvis over the measured pelvis, and (event mode) the forward-most legal part (no arms) at
                # the same X as in the measured mannequin, so the picture always agrees with the offside decision and the wall
                mp_ = np.nanmean(np.asarray(r['X_draw'], float)[[11, 12]], 0)
                if np.all(np.isfinite(mp_)): Xn[:, :2] += mp_[:2] - np.nanmean(Xn[[11, 12], :2], 0)
                if ctx.cfg.EVENT_MODE and ctx.globals().get('EVENT') is not None and r.get('parts'):
                    sd_ = int(ctx.EVENT['direction']); legal = lambda parts: [V for n, c, V, F in parts if not any(k in n for k in ('arm', 'glove'))]
                    ext = lambda parts: max(float(np.max(sd_*V[:, 0])) for V in legal(parts)) if legal(parts) else None
                    e0, e1 = ext(r['parts']), ext(build_mannequin(ctx, Xn, r['palette'], soft=()))
                    if e0 is not None and e1 is not None: Xn[:, 0] += sd_*(e0 - e1)
                r['X_draw_measured'] = r['X_draw']; r['X_draw'] = Xn; r['soft'] = set()
                r['parts'] = build_mannequin(ctx, r['X_draw'], r['palette'], soft=())
                L = lambda a, b: np.linalg.norm(Xn[a] - Xn[b])
                print(f"{r['id']}: natural mannequin {why}; thighs {L(11, 13):.2f}/{L(12, 14):.2f} m, shins {L(13, 15):.2f}/{L(14, 16):.2f} m, "
                      f"head {Xn[0, 2]:.2f} m, pelvis {np.linalg.norm(np.nanmean(Xn[[11, 12], :2], 0) - np.nanmean(r['X_draw_measured'][[11, 12], :2], 0)):.2f} m from the measured one (horizontal)")
            except Exception as e: print(f"{r['id']}: natural mannequin failed ({type(e).__name__}: {e}), measured one kept")
        ctx.OK = [r for r in ctx.PLAYERS if r['ok']]
