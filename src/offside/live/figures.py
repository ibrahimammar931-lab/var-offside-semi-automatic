"""Live offside: picture of every event, kick contact sheets (sections 6-7).
Source: pass-frames.ipynb cell(s) 16, 18.
"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from ..common.context import NB_DEFAULT
from .data import find_video
from ..common.plotting import show


def draw_pitch(ctx, ax):
    L, Wd = ctx.cfg.PITCH_L, ctx.cfg.PITCH_W
    for xs, ys in (([0, L, L, 0, 0], [0, 0, Wd, Wd, 0]), ([L / 2, L / 2], [0, Wd]), ([0, 16.5, 16.5, 0], [13.84, 13.84, 54.16, 54.16]),
                   ([L, L - 16.5, L - 16.5, L], [13.84, 13.84, 54.16, 54.16])):
        ax.plot(xs, ys, c="white", lw=1)
    ax.add_patch(plt.Circle((L / 2, Wd / 2), 9.15, fill=False, color="white", lw=1))
    ax.set_facecolor("#2e7d32"); ax.set_xlim(-3, L + 3); ax.set_ylim(Wd + 3, -3); ax.set_aspect("equal")


def event_pictures(ctx):
    """Notebook cell 16."""

    COLS = {"team_a": "#1f6feb", "team_b": "#f2b705"}
    for c in ctx.CHECKS:
        if not any(e["id"] == c["id"] for e in ctx.EVENTS):
            continue
        fig, ax = plt.subplots(figsize=(12, 8)); draw_pitch(ctx, ax)
        for q in c["players"].values():
            col = COLS.get(q["team"], "gray"); mk = "D" if q["role"] == "goalkeeper" else "o"
            ax.scatter(q["x"], q["y"], s=120, c=col, marker=mk, edgecolors="k", zorder=3)
            ax.text(q["x"], q["y"] - 1.6, str(q["uid"]), color="white", ha="center", fontsize=8)
        r = c["players"][c["receiver"]]; ps = c["players"].get(c["passer"])
        ax.scatter(r["x"], r["y"], s=420, facecolors="none", edgecolors="red", lw=2, zorder=4)
        if ps:
            ax.annotate("", (r["x"], r["y"]), (c["ball_x"], c["ball_y"]), arrowprops=dict(arrowstyle="->", color="white", lw=1.5, ls="--"))
        ax.scatter(c["ball_x"], c["ball_y"], s=60, c="white", edgecolors="k", zorder=5)
        ax.axvline(c["line_x"], c="red" if c["status"].startswith("OFF") else "orange", lw=2, ls="--")
        ax.set_title(f"{c['id']}  kick frame {c['tau']:.2f}  |  receiver {c['receiver']}: {c['status']}  "
                     f"(margin {c['margin']:+.2f} m, line = {c['line_source']})")
        fig.savefig(Path(ctx.cfg.OUT_DIR) / f"{c['id']}_tracking.png", dpi=110, bbox_inches="tight"); show(); plt.close(fig)


def contact_sheet(ctx, path, center, green=None, red=None, half=NB_DEFAULT, cols=6, tile_w=300):
    if half is NB_DEFAULT: half = ctx.cfg.SHEET_HALF
    import cv2
    want = list(range(max(0, center - half), center + half + 1)); frames = {}
    cap = cv2.VideoCapture(str(path))
    for _ in range(want[0]): cap.grab()                                     # sequential: exact frame numbers
    for i in range(want[0], want[-1] + 1):
        ok, fr = cap.read()
        if not ok: break
        frames[i] = fr
    cap.release()
    tiles = []
    for i in want:
        if i not in frames: continue
        im = frames[i]; h, w = im.shape[:2]; im = cv2.resize(im, (tile_w, int(h * tile_w / w)))
        cv2.putText(im, f"#{i}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(im, f"#{i}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        if red is not None and i == red: cv2.rectangle(im, (0, 0), (im.shape[1] - 1, im.shape[0] - 1), (0, 0, 255), 4)
        if green is not None and i == green: cv2.rectangle(im, (4, 4), (im.shape[1] - 5, im.shape[0] - 5), (0, 200, 0), 3)
        tiles.append(im)
    if not tiles: return None
    th, tw = tiles[0].shape[:2]
    rows_ = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
    return np.vstack([np.hstack(r + [np.zeros((th, tw, 3), np.uint8)] * (cols - len(r))) for r in rows_])


def sheet_cams(ctx, ev):
    """v2.1: the kick camera(s), not the 3D pair"""
    kc = ev.get("kick_cams") or []
    if not kc:
        return []
    out = [(kc[0]["cam"], kc[0]["video_frame"], kc[0]["why"])]
    if ctx.cfg.SHEET_CAMS >= 2:
        partner = next((b if a == kc[0]["cam"] else a for a, b in ctx.cfg.CAM_PAIR_PREF if kc[0]["cam"] in (a, b)), None)
        k2 = next((k for k in kc if k["cam"] == partner), None)
        if partner is not None:
            out.append((partner, k2["video_frame"] if k2 else int(ev["kick_frame"] - ctx.CAM_OFF.get(partner, 0)),
                        k2["why"] if k2 else "facing camera"))
    return out


def contact_sheets(ctx):
    """Notebook cell 18."""

    for ev in ctx.EVENTS:
        todo = sheet_cams(ctx, ev)
        if not todo:
            print(f"{ev['id']}: passer not boxed in any camera near the kick -> no contact sheet (3D pair {ev.get('camera_pair')})"); continue
        for cam, kick_v, why in todo:
            v = find_video(ctx, cam)
            if v is None:
                print(f"{ev['id']}: video {ctx.cfg.VIDEO_NAMES[cam]} not found -> no contact sheet"); continue
            off = int(ctx.CAM_OFF.get(cam, 0))
            sheet = contact_sheet(ctx, v, kick_v, green=kick_v)
            if sheet is None: continue
            import cv2; cv2.imwrite(str(Path(ctx.cfg.OUT_DIR) / f"{ev['id']}_kick_sheet_cam{cam}.jpg"), sheet)
            plt.figure(figsize=(15, 2.2 * sheet.shape[0] / 170)); plt.imshow(sheet[..., ::-1]); plt.axis("off")
            plt.title(f"{ev['id']} cam{cam} ({why}; sync shift {off:+d}): green = kick frame used {kick_v} (ball change of direction)"
                      + f" | 3D pair {ev.get('camera_pair')}")
            show()
