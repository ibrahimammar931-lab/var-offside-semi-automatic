"""Step 2 pictures: pitch layout, snapshot, 2D match animation (sections K, L).
Source: detection-tracking-fusion2d.ipynb cell(s) 62, 64, 66, 67.
"""
from ..common.plotting import show_html, show_video
from matplotlib.animation import FFMpegWriter
from matplotlib.animation import FuncAnimation
from matplotlib.animation import PillowWriter
import functools
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from ..common.context import NB_DEFAULT
from ..common.plotting import show


def draw_pitch(ctx, ax, length=NB_DEFAULT, width=NB_DEFAULT):
    if length is NB_DEFAULT: length = ctx.PITCH_LENGTH
    if width is NB_DEFAULT: width = ctx.PITCH_WIDTH
    ax.set_xlim(-5, length + 5)
    ax.set_ylim(-5, width + 5)
    ax.set_aspect("equal")
    ax.set_facecolor("#236c3c")  # Professional pitch green
    lw, wh = 1.6, "white"

    # Outer boundary & halfway line
    ax.plot([0, length, length, 0, 0], [0, 0, width, width, 0], color=wh, lw=lw)
    ax.plot([length / 2, length / 2], [0, width], color=wh, lw=lw)

    # Centre circle & spot
    ax.add_patch(plt.Circle((length / 2, width / 2), 9.15, fill=False, color=wh, lw=lw))
    ax.plot(length / 2, width / 2, "o", color=wh, ms=4)

    # Penalty areas (16.5m deep, 40.32m wide)
    pa_w, pa_d = 40.32, 16.5
    pa_y0 = (width - pa_w) / 2
    ax.plot([0, pa_d, pa_d, 0], [pa_y0, pa_y0, pa_y0 + pa_w, pa_y0 + pa_w], color=wh, lw=lw)
    ax.plot([length, length - pa_d, length - pa_d, length], [pa_y0, pa_y0, pa_y0 + pa_w, pa_y0 + pa_w], color=wh, lw=lw)

    # Goal areas (5.5m deep, 18.32m wide)
    ga_w, ga_d = 18.32, 5.5
    ga_y0 = (width - ga_w) / 2
    ax.plot([0, ga_d, ga_d, 0], [ga_y0, ga_y0, ga_y0 + ga_w, ga_y0 + ga_w], color=wh, lw=lw)
    ax.plot([length, length - ga_d, length - ga_d, length], [ga_y0, ga_y0, ga_y0 + ga_w, ga_y0 + ga_w], color=wh, lw=lw)

    # Penalty spots & arcs
    ax.plot(11.0, width / 2, "o", color=wh, ms=3.5)
    ax.plot(length - 11.0, width / 2, "o", color=wh, ms=3.5)
    ax.add_patch(mpatches.Arc((11.0, width / 2), 18.3, 18.3, theta1=-53, theta2=53, color=wh, lw=lw))
    ax.add_patch(mpatches.Arc((length - 11.0, width / 2), 18.3, 18.3, theta1=127, theta2=233, color=wh, lw=lw))

    # Goal frames
    gw, gy0 = 7.32, (width - 7.32) / 2
    ax.plot([-2.0, 0], [gy0, gy0], color=wh, lw=2)
    ax.plot([-2.0, 0], [gy0 + gw, gy0 + gw], color=wh, lw=2)
    ax.plot([-2.0, -2.0], [gy0, gy0 + gw], color=wh, lw=2)
    ax.plot([length, length + 2.0], [gy0, gy0], color=wh, lw=2)
    ax.plot([length, length + 2.0], [gy0 + gw, gy0 + gw], color=wh, lw=2)
    ax.plot([length + 2.0, length + 2.0], [gy0, gy0 + gw], color=wh, lw=2)

    ax.set_xticks([])
    ax.set_yticks([])
    return ax


def pitch_layout(ctx):
    """Notebook cell 62."""

    fig, ctx.ax = plt.subplots(figsize=(14, 9))
    draw_pitch(ctx, ctx.ax)
    ctx.ax.set_title("Pitch Verification OK ✓", fontsize=13, color="white", fontweight="bold")
    plt.tight_layout()
    plt.savefig(str(ctx.OUTPUT_DIR / "pitch_check.png"), dpi=100, facecolor="#236c3c")
    show()


def frame_snapshot(ctx):
    """Notebook cell 64."""
    fig, ctx.ax = plt.subplots(figsize=(14, 9))
    draw_pitch(ctx, ctx.ax)

    f0 = ctx.frames[0]
    f0p = ctx.fused_smooth[ctx.fused_smooth["frame_idx"] == f0]
    f0b = ctx.ball_full[ctx.ball_full["frame_idx"] == f0]

    for _, row in f0p.iterrows():
        c = ctx.ROLE_COLORS.get(row["role"], "#9CA3AF")
        m = ctx.ROLE_MARKERS.get(row["role"], "o")
        x = row.get("world_x_smooth", row["world_x"])
        y = row.get("world_y_smooth", row["world_y"])
        ctx.ax.plot(x, y, marker=m, color=c, ms=11, mec="white", mew=1.0, zorder=5)
        ctx.ax.annotate(f'{int(row["uid"])}', (x, y), fontsize=6, ha="center", va="bottom",
                    color="white", fontweight="bold", xytext=(0, 6), textcoords="offset points")

    for _, row in f0b.iterrows():
        bx = row.get("world_x_smooth", row["world_x"])
        by = row.get("world_y_smooth", row["world_y"])
        ctx.ax.plot(bx, by, "o", color="white", ms=8, mec="black", mew=1.8, zorder=10)

    legend_items = [
        plt.Line2D([0], [0], marker=ctx.ROLE_MARKERS[r], color="w", markerfacecolor=ctx.ROLE_COLORS[r],
                   ms=10, label=r.replace("_", " ").title())
        for r in ["team_a", "team_b", "goalkeeper", "referee", "ball"]
    ]
    ctx.ax.legend(handles=legend_items, loc="upper left", fontsize=10,
              facecolor="#184b29", edgecolor="white", labelcolor="white")
    ctx.ax.set_title(f"2D Snapshot — Frame {f0} (t = {f0 / ctx.FPS:.2f}s)", fontsize=13, color="white", fontweight="bold")
    plt.tight_layout()
    plt.savefig(str(ctx.OUTPUT_DIR / "frame0_snapshot.png"), dpi=150, facecolor="#236c3c")
    show()


def init(ctx):
    ctx.ax.clear()
    draw_pitch(ctx, ctx.ax)
    return []


def update(ctx, frame_idx):
    ctx.ax.clear()
    draw_pitch(ctx, ctx.ax)

    # Draw players
    if frame_idx in ctx.player_by_frame.groups:
        pf = ctx.player_by_frame.get_group(frame_idx)
        for _, row in pf.iterrows():
            c = ctx.ROLE_COLORS.get(row["role"], "#9CA3AF")
            m = ctx.ROLE_MARKERS.get(row["role"], "o")
            x = row.get("world_x_smooth", row["world_x"])
            y = row.get("world_y_smooth", row["world_y"])
            if np.isnan(x) or np.isnan(y):
                continue
            ctx.ax.plot(x, y, marker=m, color=c, ms=12, mec="white", mew=1.2, zorder=5)
            ctx.ax.annotate(f'{int(row["uid"])}', (x, y), fontsize=6, ha="center", va="bottom",
                        color="white", fontweight="bold", xytext=(0, 6), textcoords="offset points")

    # Draw ball
    if frame_idx in ctx.ball_by_frame.groups:
        bf = ctx.ball_by_frame.get_group(frame_idx).iloc[0]
        bx = bf.get("world_x_smooth", bf["world_x"])
        by = bf.get("world_y_smooth", bf["world_y"])
        if not (np.isnan(bx) or np.isnan(by)):
            ctx.ax.plot(bx, by, "o", color="white", ms=8, mec="black", mew=1.8, zorder=10)

    # Legend & clock
    ctx.ax.set_title(f"Match 2D Animation  |  Frame {frame_idx}  |  {frame_idx / ctx.FPS:.2f}s",
                 fontsize=13, color="white", fontweight="bold")
    return []


def animation(ctx):
    """Notebook cell 66."""
    ctx.player_by_frame = ctx.fused_smooth.groupby("frame_idx")
    ctx.ball_by_frame   = ctx.ball_full.groupby("frame_idx")

    fig, ctx.ax = plt.subplots(figsize=(14, 9))
    fig.set_facecolor("#236c3c")

    print(f"Rendering 2D animation ({len(ctx.frames)} frames @ {ctx.FPS} fps)...")
    anim = FuncAnimation(fig, functools.partial(update, ctx), frames=ctx.frames, init_func=functools.partial(init, ctx), interval=1000 / ctx.FPS, blit=False)

    ctx.mp4_path = ctx.OUTPUT_DIR / "match_2d_animation.mp4"
    try:
        anim.save(str(ctx.mp4_path), writer=FFMpegWriter(fps=ctx.FPS, bitrate=3000),
                  dpi=100, savefig_kwargs={"facecolor": "#236c3c"})
        print(f"✓ Video saved successfully: {ctx.mp4_path}")
    except Exception as e:
        print(f"FFmpeg not available ({e}), falling back to GIF...")
        gif_path = ctx.OUTPUT_DIR / "match_2d_animation.gif"
        anim.save(str(gif_path), writer=PillowWriter(fps=min(ctx.FPS, 15)),
                  dpi=80, savefig_kwargs={"facecolor": "#236c3c"})
        print(f"✓ GIF saved successfully: {gif_path}")

    plt.close(fig)
    print("Animation rendering complete ✓")


def show_animation(ctx):
    """Notebook cell 67."""
    try:
        if ctx.mp4_path.exists():
            show_video(str(ctx.mp4_path), embed=True, width=900)
        else:
            gif_path = ctx.OUTPUT_DIR / "match_2d_animation.gif"
            if gif_path.exists():
                show_html(f'<img src="{gif_path}" width="900">')
    except Exception as e:
        print(f"To view video, download {ctx.mp4_path.name} from Kaggle Output tab.")
