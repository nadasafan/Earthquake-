"""Figure 5: ROC-AUC against lead in four regions."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "multiregion_g_curve.csv"
OUT = ROOT / "manuscript" / "figures"
REGIONS = [
    ("kazakhstan_kyrgyzstan", "Kazakhstan/Kyrgyzstan"),
    ("northern_chile", "Chile"),
    ("anza_california", "Anza"),
    ("turkey", "Turkey"),
]
MODELS = [
    ("M1", "#0072B2", "M1"),
    ("M2_tcn", "#009E73", "M2 TCN"),
    ("M2_gbm", "#E69F00", "M2 gradient boosting"),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SRC)
    df = df[(df.experiment == "within") & (df.model.isin([m[0] for m in MODELS]))]
    fig, axes = plt.subplots(1, 4, figsize=(11.2, 3.4), sharey=True)
    letters = "ABCD"
    for ax, (key, title), letter in zip(axes, REGIONS, letters):
        sub = df[df.region == key]
        ax.axhspan(0.48, 0.52, color="#BDBDBD", alpha=0.45, zorder=0)
        ax.axvline(0, color="#333333", lw=0.6, ls="--")
        for model, color, label in MODELS:
            part = sub[sub.model == model].sort_values("g")
            ax.plot(part["g"], part["auc"], color=color, marker="o", ms=3, lw=1.1, label=label)
            ax.fill_between(part["g"], part["boot_p2.5"], part["boot_p97.5"], color=color, alpha=0.16, linewidth=0)
        ax.text(0.02, 0.98, f"{letter}. {title}", transform=ax.transAxes, fontsize=8, fontweight="bold", va="top")
        ax.set_xlabel("Lead g (s)")
        ax.set_xticks([0, 10, 30, 60])
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_ylim(0.35, 0.95)
    axes[-1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "figure5_auc_lead.pdf")
    fig.savefig(OUT / "figure5_auc_lead.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
