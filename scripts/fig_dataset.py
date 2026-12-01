"""Figure 2: the station-matched dataset (Kazakhstan/Kyrgyzstan) by split."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "phase3b_event_table.csv"
OUT = ROOT / "manuscript" / "figures"
SPLITS = [("train", "#0072B2", "training"), ("validation", "#009E73", "validation"), ("test", "#D55E00", "test")]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SRC)
    df = df[df.n_positive_windows > 0].copy()
    df["origin_time"] = pd.to_datetime(df.origin_time, utc=True, format="ISO8601")
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), gridspec_kw={"width_ratios": [1.0, 1.25, 1.0]})

    ax = axes[0]
    for split, color, label in SPLITS:
        part = df[df.split == split]
        ax.scatter(part.epicentral_distance_km, part.magnitude, s=6, color=color, alpha=0.55, lw=0,
                   label=f"{label} ({part.event_id.nunique()} events)")
    ax.set_xlabel("Epicentral distance (km)")
    ax.set_ylabel("Magnitude")
    ax.set_xlim(0, 410)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right", markerscale=2)
    ax.text(-0.16, 1.04, "A", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")

    ax = axes[1]
    events = df.drop_duplicates("event_id").copy()
    events["month"] = events.origin_time.dt.tz_localize(None).dt.to_period("M").dt.to_timestamp()
    months = pd.date_range(events.month.min(), events.month.max(), freq="MS")
    bottom = np.zeros(len(months))
    for split, color, label in SPLITS:
        counts = events[events.split == split].groupby("month").size().reindex(months, fill_value=0).to_numpy()
        ax.bar(months, counts, width=25, bottom=bottom, color=color, label=label, align="edge")
        bottom += counts
    ax.set_ylabel("Events per month")
    ax.set_ylim(0, bottom.max() * 1.08)
    ax.set_xlabel("Origin time")
    ax.tick_params(axis="x", labelrotation=30, labelsize=7.5)
    ax.text(-0.14, 1.04, "B", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")

    ax = axes[2]
    stations = df.groupby("station").size().sort_values().index.tolist()
    left = np.zeros(len(stations))
    for split, color, label in SPLITS:
        counts = df[df.split == split].groupby("station").size().reindex(stations, fill_value=0).to_numpy()
        ax.barh(stations, counts, left=left, color=color, label=label)
        left += counts
    ax.set_xlabel("Pairs with a positive window")
    ax.text(-0.25, 1.04, "C", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")

    fig.tight_layout()
    fig.savefig(OUT / "figure2_dataset.pdf")
    fig.savefig(OUT / "figure2_dataset.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
