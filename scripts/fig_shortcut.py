"""Figure 3: the station-amplitude shortcut in the clip-based protocol."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "manuscript" / "figures"
POS, NEG = "#D55E00", "#0072B2"
MODELS = [("station", "Station identity"), ("log_rms", "Window log-RMS"), ("tcn_raw", "TCN raw"),
          ("tcn_z", "TCN z-scored")]


def full_auc(path: Path, split: str) -> dict:
    df = pd.read_csv(path)
    df = df[df.split == split].set_index("model")
    alias = {"station": "station_onehot", "log_rms": "log_rms", "tcn_raw": "tcn_raw", "tcn_z": "tcn_zscore"}
    return {k: (df.loc[v, "auc"], df.loc[v, "boot_p2.5"], df.loc[v, "boot_p97.5"]) for k, v in alias.items()}


def balanced_auc(path: Path) -> dict:
    df = pd.read_csv(path).set_index("model")
    alias = {"station": ["station", "station_onehot"], "log_rms": ["log_rms"], "tcn_raw": ["tcn_raw"],
             "tcn_z": ["tcn_z", "tcn_zscore"]}
    out = {}
    for k, names in alias.items():
        name = next(n for n in names if n in df.index)
        out[k] = (df.loc[name, "auc_mean"], df.loc[name, "auc_p2.5"], df.loc[name, "auc_p97.5"])
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(RES / "phase1e_window_meta.csv", usecols=["station", "split", "positive", "rms"])
    t1 = meta[meta.split == "T1_future"].copy()
    t1["log10_rms"] = np.log10(t1.rms.clip(lower=1e-6))
    rates = t1.groupby("station").agg(rate=("positive", "mean"), med=("rms", "median"))
    order = rates.sort_values("med").index.tolist()

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.8), gridspec_kw={"width_ratios": [1.35, 1.0, 1.25]})

    ax = axes[0]
    for i, st in enumerate(order):
        for label, color, dx in ((0, NEG, -0.18), (1, POS, 0.18)):
            vals = t1[(t1.station == st) & (t1.positive == label)].log10_rms.to_numpy()
            if len(vals) == 0:
                continue
            bp = ax.boxplot(vals, positions=[i + dx], widths=0.3, patch_artist=True, showfliers=False,
                            medianprops={"color": "black", "lw": 0.8}, whiskerprops={"lw": 0.7},
                            capprops={"lw": 0.7})
            bp["boxes"][0].set(facecolor=color, alpha=0.75, lw=0.6)
        ax.text(i, 5.25, f"{rates.loc[st, 'rate']:.2f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, fontsize=8)
    ax.set_ylabel("log$_{10}$ window RMS (counts)")
    ax.set_ylim(1.4, 5.6)
    ax.plot([], [], color=NEG, lw=6, alpha=0.75, label="negative windows")
    ax.plot([], [], color=POS, lw=6, alpha=0.75, label="positive windows")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax.text(-0.14, 1.04, "A", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")

    ax = axes[1]
    t2 = pd.read_csv(RES / "phase1e_t2_station_rates.csv").set_index("station")
    ax.scatter(rates.med, rates.rate, s=34, color="#333333", label="17 later clusters", zorder=3)
    ax.scatter(t2.median_rms, t2.positive_rate, s=34, facecolor="white", edgecolor="#333333",
               label="35 clusters (second set)", zorder=3)
    for st in rates.index:
        ax.annotate(st, (rates.loc[st, "med"], rates.loc[st, "rate"]), xytext=(4, 3), textcoords="offset points",
                    fontsize=7)
    ax.annotate("BAET", (t2.loc["BAET", "median_rms"], t2.loc["BAET", "positive_rate"]), xytext=(4, 3),
                textcoords="offset points", fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel("Median window RMS at the station (counts)")
    ax.set_ylabel("Fraction of positive windows")
    ax.set_ylim(-0.05, 1.08)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    ax.text(-0.18, 1.04, "B", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")

    ax = axes[2]
    sets = [
        ("17 clusters,\nall windows", full_auc(RES / "phase1e_model_auc.csv", "T1_future")),
        ("17 clusters,\nstation-balanced", balanced_auc(RES / "phase1e_station_balanced.csv")),
        ("35 clusters,\nall windows", full_auc(RES / "phase1e_t2_model_auc.csv", "T2_datasete_test")),
        ("35 clusters,\nstation-balanced", balanced_auc(RES / "phase1e_t2_station_balanced.csv")),
    ]
    colors = ["#999999", "#E69F00", "#0072B2", "#009E73"]
    width = 0.19
    for j, (key, label) in enumerate(MODELS):
        xs = np.arange(len(sets)) + (j - 1.5) * width
        vals = np.array([s[1][key] for s in sets], dtype=float)
        ax.bar(xs, vals[:, 0], width=width, color=colors[j], label=label)
        ax.errorbar(xs, vals[:, 0], yerr=[vals[:, 0] - vals[:, 1], vals[:, 2] - vals[:, 0]], fmt="none",
                    ecolor="black", elinewidth=0.6, capsize=1.5)
    ax.axhline(0.5, color="#333333", lw=0.7, ls="--")
    ax.set_xticks(range(len(sets)))
    ax.set_xticklabels([s[0] for s in sets], fontsize=7)
    ax.set_ylabel("ROC-AUC")
    ax.set_ylim(0.4, 1.02)
    ax.legend(frameon=False, fontsize=7, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.17))
    ax.text(-0.16, 1.04, "C", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")

    fig.tight_layout()
    fig.savefig(OUT / "figure3_shortcut.pdf")
    fig.savefig(OUT / "figure3_shortcut.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
