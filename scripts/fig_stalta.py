"""Figure 7: STA/LTA as a trigger on the station-matched segments (Kazakhstan/Kyrgyzstan).

Also writes results/phase3b_stalta_by_station.csv and results/phase3b_stalta_by_distance.csv.
Negative-stretch duration per pair is 50 min (20–70 min before the origin), as in phase3b_v9_rest.py."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "manuscript" / "figures"
HOURS_PER_PAIR = 50 / 60
MAG = [("3<=M<4", "3 ≤ M < 4", "#56B4E9"), ("M>=4", "M ≥ 4", "#D55E00")]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(RES / "phase3b_stalta_pairs.csv")
    d["mag_bin"] = np.where(d.mag >= 4, "M>=4", "3<=M<4")
    edges = np.arange(0, 450, 50)
    d["dist_bin"] = pd.cut(d.distance_km, edges, right=False)

    by_station = d.groupby("station").agg(n_pairs=("pair_id", "size"), n_detected=("detected", "sum"),
                                          n_false=("n_neg_triggers", "sum")).reset_index()
    by_station["fraction_detected"] = by_station.n_detected / by_station.n_pairs
    by_station["false_triggers_per_hour"] = by_station.n_false / (by_station.n_pairs * HOURS_PER_PAIR)
    by_station.to_csv(RES / "phase3b_stalta_by_station.csv", index=False)

    rows = []
    for (mb, db), g in d.groupby(["mag_bin", "dist_bin"], observed=True):
        lo, hi = wilson(int(g.detected.sum()), len(g))
        rows.append({"mag_bin": mb, "dist_lo_km": db.left, "dist_hi_km": db.right, "n": len(g),
                     "n_detected": int(g.detected.sum()), "fraction_detected": g.detected.mean(),
                     "wilson_lo": lo, "wilson_hi": hi})
    by_dist = pd.DataFrame(rows)
    by_dist.to_csv(RES / "phase3b_stalta_by_distance.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), gridspec_kw={"width_ratios": [1.0, 1.1, 1.1]})

    ax = axes[0]
    lags = d.loc[d.detected == 1, "lag_s"].dropna()
    ax.hist(lags, bins=np.arange(-10, 62, 2), color="#777777", edgecolor="white", lw=0.4)
    ax.axvline(0, color="#D55E00", lw=1.0, ls="--")
    ax.axvline(lags.median(), color="black", lw=1.0)
    ax.text(lags.median() + 1.5, ax.get_ylim()[1] * 0.92, f"median {lags.median():.1f} s", fontsize=7.5)
    ax.text(-1.0, ax.get_ylim()[1] * 0.92, "predicted P", fontsize=7.5, color="#D55E00", ha="right")
    ax.set_xlabel("Trigger time − predicted P arrival (s)")
    ax.set_ylabel("Detected event–station pairs")
    ax.text(-0.16, 1.04, "A", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")

    ax = axes[1]
    for key, label, color in MAG:
        part = by_dist[(by_dist.mag_bin == key) & (by_dist.n >= 20)]
        x = (part.dist_lo_km + part.dist_hi_km) / 2
        ax.plot(x, part.fraction_detected, marker="o", ms=4, color=color, lw=1.2, label=label)
        ax.fill_between(x, part.wilson_lo, part.wilson_hi, color=color, alpha=0.18, lw=0)
    ax.set_xlabel("Epicentral distance (km, 50 km bins)")
    ax.set_ylabel("Fraction of pairs detected")
    ax.set_ylim(0, 1)
    ax.set_xlim(0, 400)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.text(-0.16, 1.04, "B", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")

    ax = axes[2]
    st = by_station.sort_values("fraction_detected")
    y = np.arange(len(st))
    ax.barh(y, st.fraction_detected, color="#0072B2", height=0.6, label="fraction detected")
    ax.set_yticks(y)
    ax.set_yticklabels(st.station, fontsize=8)
    ax.set_xlabel("Fraction of pairs detected", color="#0072B2")
    ax.set_xlim(0, 0.6)
    twin = ax.twiny()
    twin.plot(st.false_triggers_per_hour, y, "D", color="#E69F00", ms=5, label="false triggers per hour")
    twin.set_xlabel("False triggers per hour (20–70 min before origin)", color="#E69F00", fontsize=8)
    twin.set_xlim(0, max(14, st.false_triggers_per_hour.max() * 1.1))
    ax.text(-0.2, 1.04, "C", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")

    fig.tight_layout()
    fig.savefig(OUT / "figure7_stalta.pdf")
    fig.savefig(OUT / "figure7_stalta.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
