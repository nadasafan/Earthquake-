"""Figure 1: window geometry of the clip-based protocol and the station-matched design."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "manuscript" / "figures"
POS, NEG, ARR, LTA = "#D55E00", "#0072B2", "#333333", "#BDBDBD"


def bar(ax, x0, x1, y, h, color, alpha=0.85, hatch=None, label=None):
    ax.add_patch(Rectangle((x0, y - h / 2), x1 - x0, h, facecolor=color, edgecolor="none" if hatch is None else color,
                           alpha=alpha, hatch=hatch, fill=hatch is None, lw=0.8, label=label))


def bracket(ax, x0, x1, y, text, color="#333333"):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="<->", mutation_scale=7, color=color, lw=0.8))
    ax.text((x0 + x1) / 2, y + 0.07, text, ha="center", va="bottom", fontsize=7.5, color=color)


def panel_clip(ax):
    ax.set_xlim(-5, 245)
    ax.set_ylim(-0.45, 1.75)
    ax.plot([0, 240], [0.0, 0.0], color="#666666", lw=1.0)
    bar(ax, 0, 100, 0.0, 0.12, LTA, alpha=0.6)
    ax.text(50, -0.12, "LTA warm-up (100 s): no onset possible", ha="center", va="top", fontsize=7, color="#555555")
    t_on = 200
    ax.axvline(t_on, color=ARR, lw=1.0, ls="--")
    ax.text(t_on - 2, 1.72, "first STA/LTA onset $t_{on}$", fontsize=7.5, va="top", ha="right")
    bar(ax, 60, 90, 1.05, 0.16, POS)
    bracket(ax, 60, 210, 1.3, r"$t_{on} \in [s,\ s+150\ \mathrm{s}]$ $\Rightarrow$ $y=1$", POS)
    ax.text(75, 0.92, "30 s window, start $s$", ha="center", va="top", fontsize=7, color=POS)
    bar(ax, 10, 40, 0.68, 0.16, NEG)
    ax.text(43, 0.68, "$y=0$: $t_{on}>s+150$ s, or no onset in the clip", ha="left", va="center", fontsize=7, color=NEG)
    bracket(ax, 0, 89, 0.22, "window starts s = 0, 1, …, 89 s (90 windows)", "#555555")
    ax.set_xticks([0, 60, 89, 100, 200, 210, 240])
    ax.set_xlabel("Time in the 240 s clip (s)")
    ax.set_yticks([])
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.set_title("A. Clip-based protocol (label defined by the detector)", fontsize=9, loc="left", fontweight="bold")


def panel_segment(ax):
    ax.set_xlim(-72, 7)
    ax.set_ylim(-0.2, 2.1)
    ax.plot([-70, 5], [-0.05, -0.05], color="#666666", lw=1.0)
    bar(ax, -70, -20, 0.6, 0.18, NEG, alpha=0.35)
    ax.text(-45, 0.80, "same-segment negatives (30 s windows)", ha="center", fontsize=7.5, color=NEG)
    ax.text(-45, 0.40, "no catalogue arrival in the 10 min before or 5 min after,\nno STA/LTA trigger within ±5 min",
            ha="center", va="top", fontsize=7, color=NEG)
    ax.axvline(0, color=ARR, lw=1.0)
    ax.text(0.6, 2.05, "origin $t_0$", fontsize=7.5, va="top")
    ax.axvline(-1.2, color=POS, lw=1.0, ls="--")
    ax.text(-1.8, 2.05, "predicted P $t_P$", fontsize=7.5, va="top", ha="right", color=POS)
    bar(ax, -2.2, -1.37, 1.05, 0.18, POS)
    ax.text(-3.0, 1.05, "positive", ha="right", va="center", fontsize=7.5, color=POS)
    bracket(ax, -11.4, -1.4, 1.4, "", "#555555")
    ax.text(-12, 1.4, "10 min screen: no other arrival\nor trigger before the window end", ha="right",
            va="center", fontsize=7, color="#555555")
    ax.set_xticks([-70, -60, -50, -40, -30, -20, -10, 0, 5])
    ax.set_xlabel("Time relative to origin (min)")
    ax.set_yticks([])
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.set_title("B. Station-matched design (label from the catalogue)", fontsize=9, loc="left", fontweight="bold")


def panel_leads(ax):
    ax.set_xlim(-100, 22)
    ax.set_ylim(-0.6, 4.6)
    ax.axvline(0, color=POS, lw=1.0, ls="--")
    ax.text(1, 4.45, "$t_P$", fontsize=8, color=POS, va="top")
    for row, g in enumerate((0, 10, 30, 60)):
        y = 3.6 - row
        bar(ax, -g - 30, -g, y, 0.5, POS, alpha=0.9 if g == 10 else 0.45)
        ax.text(-g - 31, y, f"g = {g} s" + (" (primary)" if g == 10 else ""), ha="right", va="center", fontsize=7.5)
    ax.axvspan(-10, 0, color="#F4E1D2", alpha=0.7, zorder=0)
    ax.text(-5, 1.1, "arrival\nuncertainty", ha="center", va="center", fontsize=6.5, color="#6B3A1F",
            rotation=90)
    ax.set_xticks([-90, -60, -30, -10, 0, 20])
    ax.set_xlabel("Time relative to $t_P$ (s)")
    ax.set_yticks([])
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.set_title("C. Lead g of the positive window", fontsize=9, loc="left", fontweight="bold")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(11.0, 5.6))
    grid = fig.add_gridspec(2, 5, height_ratios=[1, 1], hspace=0.65, wspace=0.6)
    panel_clip(fig.add_subplot(grid[0, :]))
    panel_segment(fig.add_subplot(grid[1, :3]))
    panel_leads(fig.add_subplot(grid[1, 3:]))
    fig.savefig(OUT / "figure1_design.pdf", bbox_inches="tight")
    fig.savefig(OUT / "figure1_design.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
