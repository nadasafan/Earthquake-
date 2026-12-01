"""Figure 3: paired AUC difference from the best control."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "multiregion_paired.csv"
OUT = ROOT / "manuscript" / "figures"
ORDER = [
    ("zeroshot", "M1", "northern_chile", "Zero-shot Chile M1"),
    ("zeroshot", "M1", "anza_california", "Zero-shot Anza M1"),
    ("zeroshot", "M1", "turkey", "Zero-shot Turkey M1"),
    ("loso", "M1", "northern_chile", "LORO Chile M1"),
    ("loso", "M1", "anza_california", "LORO Anza M1"),
    ("loso", "M1", "turkey", "LORO Turkey M1"),
    ("loso", "M1", "kazakhstan_kyrgyzstan", "LORO KZ M1"),
    ("pooled", "M1", "all", "Pooled M1"),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SRC)
    best = df[df["best_control"].astype(str).str.lower().isin(["true", "1"])].copy()
    rows = []
    for exp, model, region, label in ORDER:
        hit = best[(best.experiment == exp) & (best.model == model) & (best.region == region)]
        if exp == "pooled" and region == "all":
            hit = best[(best.experiment == "pooled") & (best.model == "M1") & (best.region == "all")]
        if hit.empty:
            continue
        rows.append((label, hit.iloc[0]))
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.axvline(0, color="#333333", lw=0.8)
    ax.axvline(0.03, color="#333333", lw=0.8, ls=":")
    ys = list(range(len(rows)))
    for y, (label, r) in enumerate(rows):
        ax.errorbar(
            r.delta,
            y,
            xerr=[[r["delta"] - r["delta_p2.5"]], [r["delta_p97.5"] - r["delta"]]],
            fmt="o",
            color="#0072B2",
            ms=4,
            lw=1,
            capsize=2,
        )
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for lab, _ in rows])
    ax.set_xlabel("Paired difference in ROC-AUC from the best control")
    ax.set_ylim(-0.6, len(rows) - 0.4)
    fig.tight_layout()
    fig.savefig(OUT / "figure3_transfer.pdf")
    fig.savefig(OUT / "figure3_transfer.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
