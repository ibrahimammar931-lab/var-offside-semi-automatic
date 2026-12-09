"""Pitch model and landmark catalogue.
Source: calibration01 cell 6 == calibration02 cell 4 (the two cells are the same code; only the
final print differs, see print_summary_03 / print_summary_04).

The notebooks build the constants (L, W, CY, ...) and the LANDMARKS dict as globals from cfg.PITCH_L / cfg.PITCH_W; here they are
attributes of one PitchModel built from the same two numbers. LANDMARKS keeps the notebook's insertion order.
"""
from __future__ import annotations

import numpy as np

from ..common.plotting import show


class PitchModel:
    def __init__(self, L: float, W: float):
        self.L, self.W = L, W
        self.CY = W / 2
        self.PEN_D, self.PEN_HW = 16.5, 40.32 / 2                 # penalty area: depth, half-width
        self.SIX_D, self.SIX_HW = 5.5, 18.32 / 2                  # goal area
        self.SPOT_D, self.R_CIRCLE = 11.0, 9.15                   # penalty spot distance, circle / arc radius
        self.GOAL_HW, self.GOAL_H = 3.66, 2.44                    # goal: half-width, crossbar height
        self.ARC_DY = float(np.sqrt(self.R_CIRCLE ** 2 - (self.PEN_D - self.SPOT_D) ** 2))      # arc meets the penalty-area line at y = CY ± ARC_DY

        self.LANDMARKS = {}                                       # name → dict(xyz=(x, y, z), group="L" | "R" | "center")
        L_, W_, CY = self.L, self.W, self.CY
        self.add_side("L")
        self.add("halfway_A", L_ / 2, 0);  self.add("halfway_B", L_ / 2, W_);  self.add("center_spot", L_ / 2, CY)
        self.add("circle_A", L_ / 2, CY - self.R_CIRCLE);  self.add("circle_B", L_ / 2, CY + self.R_CIRCLE)
        self.add("circle_L", L_ / 2 - self.R_CIRCLE, CY);  self.add("circle_R", L_ / 2 + self.R_CIRCLE, CY)
        self.add_side("R")

    def add(self, name, x, y, z=0.0, group="center"):
        self.LANDMARKS[name] = dict(xyz=(float(x), float(y), float(z)), group=group)

    def add_side(self, S):
        L, W, CY = self.L, self.W, self.CY
        PEN_D, PEN_HW, SIX_D, SIX_HW, SPOT_D, R_CIRCLE = self.PEN_D, self.PEN_HW, self.SIX_D, self.SIX_HW, self.SPOT_D, self.R_CIRCLE
        ARC_DY, GOAL_HW, GOAL_H = self.ARC_DY, self.GOAL_HW, self.GOAL_H
        add = self.add
        sx, d = (0.0, 1.0) if S == "L" else (L, -1.0)
        add(f"corner_{S}A", sx, 0, group=S);                          add(f"corner_{S}B", sx, W, group=S)
        add(f"pen_{S}_A_goal", sx, CY - PEN_HW, group=S);             add(f"pen_{S}_B_goal", sx, CY + PEN_HW, group=S)
        add(f"pen_{S}_A_out", sx + d * PEN_D, CY - PEN_HW, group=S);  add(f"pen_{S}_B_out", sx + d * PEN_D, CY + PEN_HW, group=S)
        add(f"six_{S}_A_goal", sx, CY - SIX_HW, group=S);             add(f"six_{S}_B_goal", sx, CY + SIX_HW, group=S)
        add(f"six_{S}_A_out", sx + d * SIX_D, CY - SIX_HW, group=S);  add(f"six_{S}_B_out", sx + d * SIX_D, CY + SIX_HW, group=S)
        add(f"pen_spot_{S}", sx + d * SPOT_D, CY, group=S)
        add(f"arc_{S}_A", sx + d * PEN_D, CY - ARC_DY, group=S);      add(f"arc_{S}_B", sx + d * PEN_D, CY + ARC_DY, group=S)
        add(f"arc_{S}_tip", sx + d * (SPOT_D + R_CIRCLE), CY, group=S)
        add(f"post_{S}_A_base", sx, CY - GOAL_HW, group=S);           add(f"post_{S}_B_base", sx, CY + GOAL_HW, group=S)
        add(f"post_{S}_A_top", sx, CY - GOAL_HW, GOAL_H, group=S);    add(f"post_{S}_B_top", sx, CY + GOAL_HW, GOAL_H, group=S)

    def pitch_polylines(self, n=90):
        # all pitch lines as (N, 2) arrays in meters
        L, W, CY = self.L, self.W, self.CY
        R_CIRCLE, PEN_D, PEN_HW, SIX_D, SIX_HW, SPOT_D = self.R_CIRCLE, self.PEN_D, self.PEN_HW, self.SIX_D, self.SIX_HW, self.SPOT_D
        P = [np.array([[0, 0], [L, 0], [L, W], [0, W], [0, 0]], float), np.array([[L / 2, 0], [L / 2, W]], float)]
        t = np.linspace(0, 2 * np.pi, 2 * n)
        P.append(np.c_[L / 2 + R_CIRCLE * np.cos(t), CY + R_CIRCLE * np.sin(t)])
        for sx, d in ((0.0, 1.0), (L, -1.0)):
            for D, HW in ((PEN_D, PEN_HW), (SIX_D, SIX_HW)):
                P.append(np.array([[sx, CY - HW], [sx + d * D, CY - HW], [sx + d * D, CY + HW], [sx, CY + HW]], float))
            a = np.arccos((PEN_D - SPOT_D) / R_CIRCLE); t = np.linspace(-a, a, n) + (0 if d > 0 else np.pi)
            P.append(np.c_[sx + d * SPOT_D + R_CIRCLE * np.cos(t), CY + R_CIRCLE * np.sin(t)])
        return P

    def goal_frames(self):
        # goal posts + crossbar as (N, 3) arrays
        L, CY, GOAL_HW, GOAL_H = self.L, self.CY, self.GOAL_HW, self.GOAL_H
        return [np.array([[sx, CY - GOAL_HW, 0], [sx, CY - GOAL_HW, GOAL_H], [sx, CY + GOAL_HW, GOAL_H], [sx, CY + GOAL_HW, 0]], float) for sx in (0.0, L)]

    def show_template(self):
        import matplotlib.pyplot as plt
        L, W, CY, LANDMARKS = self.L, self.W, self.CY, self.LANDMARKS
        fig, ax = plt.subplots(figsize=(15, 10)); ax.set_facecolor("#2e7d32")
        for pl in self.pitch_polylines(): ax.plot(pl[:, 0], pl[:, 1], color="white", lw=1.4)
        col = dict(L="#ffd54f", R="#4fc3f7", center="#ff8a80")
        for n, d in LANDMARKS.items():
            x, y, z = d["xyz"]
            ax.scatter([x], [y], s=28 if z == 0 else 46, color=col[d["group"]], marker="o" if z == 0 else "^", zorder=3, edgecolor="k", lw=.5)
            ax.annotate(n, (x, y), textcoords="offset points", xytext=(4, -9 if z == 0 else 6), fontsize=6.5, color="white")
        ax.set_xlim(-9, L + 9); ax.set_ylim(W + 7, -7); ax.set_aspect("equal")
        ax.text(L / 2, -4, "side A  (y = 0)", ha="center", color="k", fontsize=11); ax.text(L / 2, W + 5, "side B  (y = %g)" % W, ha="center", color="k", fontsize=11)
        ax.text(-8, CY, "goal L\n(x = 0)", va="center", ha="left", color="k", fontsize=11); ax.text(L + 8, CY, "goal R\n(x = %g)" % L, va="center", ha="right", color="k", fontsize=11)
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_title(f"{len(LANDMARKS)} landmarks   (yellow = group L, blue = group R, red = centre)")
        plt.tight_layout(); show()

    # ---- the two notebooks' closing prints of this cell
    def print_summary_03(self):
        print(len(self.LANDMARKS), "landmarks;", sum(d["xyz"][2] == 0 for d in self.LANDMARKS.values()), "on the ground")

    def print_summary_04(self):
        print(len(self.LANDMARKS), "landmarks;", sum(d["xyz"][2] == 0 for d in self.LANDMARKS.values()), "on the ground,", sum(d["xyz"][2] > 0 for d in self.LANDMARKS.values()), "elevated (goal-post tops)")
