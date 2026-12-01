"""Figure 1: Kazakhstan/Kyrgyzstan arrival-lead curve."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "phase3b_arrival_curve.csv"
OUT = ROOT / "manuscript" / "figures"
MODELS = [
    ("M1_raw", "#0072B2", "M1 raw 120-sample TCN"),
    ("M2_gbm", "#E69F00", "M2 gradient-boosted features"),
    ("M3_z3000", "#009E73", "M3 z-scored 3,000-sample TCN"),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SRC)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.axhspan(0.48, 0.52, color="#BDBDBD", alpha=0.45, zorder=0)
    ax.axvline(0, color="#333333", lw=0.8, ls="--")
    ax.axvspan(-12, 0, color="#F4E1D2", alpha=0.55, zorder=0)
    for prefix, color, label in MODELS:
        sub = df[df["model"].str.startswith(prefix)].copy()
        sub["g_plot"] = sub["g"]
        sub = sub.sort_values("g_plot")
        ax.plot(sub["g_plot"], sub["auc"], color=color, marker="o", ms=3.5, lw=1.2, label=label)
        ax.fill_between(sub["g_plot"], sub["boot_p2.5"], sub["boot_p97.5"], color=color, alpha=0.18, linewidth=0)
    ax.set_xlabel("Lead g (s) between window end and predicted P arrival")
    ax.set_ylabel("ROC-AUC")
    ax.set_xticks([-10, -5, 0, 2, 5, 10, 20, 30, 60])
    ax.set_xlim(-12, 64)
    ax.set_ylim(0.45, 1.01)
    ax.annotate("predicted P arrival", xy=(0, 0.96), xytext=(8, 0.96), fontsize=8, color="#333333")
    ax.text(-11.5, 0.90, "window contains\nthe arrival", fontsize=8, color="#6B3A1F", va="top")
    ax.axvline(10, color="#0072B2", lw=0.6, ls=":")
    ax.text(11.2, 0.545, "primary lead\ng = 10 s", fontsize=8, color="#0072B2")
    handles, labels = ax.get_legend_handles_labels()
    note = plt.Line2D([], [], linestyle="none", marker=None)
    handles.append(note)
    labels.append("Contamination extends to about 2–5 s;\nall models are inside the margin from g = 5 s")
    ax.legend(handles, labels, frameon=False, fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(OUT / "figure1_arrival_lead.pdf")
    fig.savefig(OUT / "figure1_arrival_lead.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
