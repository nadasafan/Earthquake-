"""Write main-text tables 6–7 and supplementary tables S1–S8 from results files."""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TAB = ROOT / "manuscript" / "tables"
SUP = ROOT / "manuscript" / "supplement"
TAB.mkdir(parents=True, exist_ok=True)
SUP.mkdir(parents=True, exist_ok=True)


def fmt(x, n=3):
    return f"{float(x):.{n}f}".replace("-", "−")


def ci(point, lo, hi, n=3):
    return f"{fmt(point, n)} ({fmt(lo, n)}–{fmt(hi, n)})"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    loss = pd.read_csv(RES / "multiregion_loss_counts.csv")
    funnel = pd.read_csv(RES / "paper_multiregion" / "table_A_funnel.csv")
    rows = []
    for _, r in funnel.iterrows():
        region = r["Region"]
        key = {
            "Northern Chile (C1)": "northern_chile",
            "Anza (AZ)": "anza_california",
            "Turkey (KO)": "turkey",
        }[region]
        part = loss[loss.region == key].set_index("reason")["n"]
        unreadable = int(part.get("unreadable_or_bad_rate", 0))
        outside = int(part.get("positive_window_not_in_file", 0))
        other = unreadable + outside
        requested = int(r["Requested"])
        http = int(r["HTTP 404"])
        stalta = int(r["STA/LTA drop"])
        windows = int(r["Windows"])
        if requested != http + other + stalta + windows:
            raise SystemExit(f"funnel does not add up for {region}")
        rows.append(
            {
                "Region": region,
                "Candidate pairs": f"{requested:,}",
                "HTTP 404": f"{http:,}",
                "Other exclusions": f"{other:,}",
                "Readable": f"{int(r['Readable']):,}",
                "Removed by STA/LTA": f"{stalta:,}",
                "Windows": f"{windows:,}",
                "Test groups": str(int(r["Test groups"])),
            }
        )
    t6 = pd.DataFrame(rows)
    (TAB / "table6.md").write_text(
        md_table(t6)
        + "\n\nTable 6. Multi-region data funnel at g = 10 s. Other exclusions are unreadable or wrong-rate files plus windows that fell outside the file. Each candidate pair is in exactly one of HTTP 404, other exclusions, STA/LTA removal, or kept windows.\n",
        encoding="utf-8",
    )
    t6.to_csv(SUP / "table6_funnel.csv", index=False)

    b = pd.read_csv(RES / "paper_multiregion" / "table_B_within_primary.csv")
    names = {
        "northern_chile": "Chile",
        "anza_california": "Anza",
        "turkey": "Turkey",
        "M1": "M1",
        "M2_tcn": "M2 TCN",
        "M2_gbm": "M2 gradient boosting",
    }
    brows = []
    for _, r in b.iterrows():
        brows.append(
            {
                "Region": names[r["Region"]],
                "Model": names[r["Model"]],
                "AUC (95% CI)": ci(r["AUC"], r["AUC_lo"], r["AUC_hi"]),
                "Best control": r["Best_control"],
                "Paired difference (95% CI)": ci(r["Delta"], r["Delta_lo"], r["Delta_hi"]),
                "Minimum effect": "yes" if bool(r["Min_effect"]) else "no",
                "Test groups": str(int(r["n_groups"])),
                "Positives": str(int(r["n_pos"])),
            }
        )
    ctrl = pd.read_csv(RES / "multiregion_controls.csv")
    g10 = ctrl[(ctrl.g == 10) & (ctrl.experiment == "within")].copy()
    outside = g10[(g10.auc - 0.5).abs() > 0.02]
    crows = []
    for _, r in outside.iterrows():
        crows.append(
            {
                "Region": names.get(r["region"], r["region"]),
                "Control": r["model"].replace("_", " "),
                "AUC (95% CI)": ci(r["auc"], r["boot_p2.5"], r["boot_p97.5"]),
                "Outside ±0.02 margin": "yes",
            }
        )
    (TAB / "table7.md").write_text(
        md_table(pd.DataFrame(brows))
        + "\n\nTable 7. Within-region ROC-AUC at g = 10 s. The interval is a group bootstrap of the seed-averaged score. The paired difference is the model minus its best control. Minimum effect requires a difference of at least 0.03 and a lower interval bound above zero.\n\n"
        + md_table(pd.DataFrame(crows))
        + "\n\nControls at g = 10 s whose AUC is outside the ±0.02 margin around 0.5. Calendar controls are hour of day and day of week. The exploratory baselines “minutes from segment start to window end” and “minutes from window end to origin” were not run for Chile or Anza.\n",
        encoding="utf-8",
    )

    # Supplement
    s1 = RES / "phase0_cluster_event_table.csv"
    s2 = RES / "phase3b_event_table.csv"
    s3 = RES / "phase3b_stalta_bins.csv"
    for src, dest in (
        (s1, SUP / "S1_cluster_events.csv"),
        (s2, SUP / "S2_events.csv"),
        (s3, SUP / "S3_stalta_bins.csv"),
    ):
        if src.exists():
            shutil.copyfile(src, dest)
        else:
            dest.write_text("MISSING\n", encoding="utf-8")

    controls = g10.copy()
    controls.to_csv(SUP / "S4_controls_g10.csv", index=False)
    d = pd.read_csv(RES / "paper_multiregion" / "table_D_transfer.csv")
    for col in ("Delta", "Delta_lo", "Delta_hi"):
        d[col] = d[col].apply(lambda v: "n/a — defined on the pooled set only" if pd.isna(v) else f"{float(v):.3f}")
    d.to_csv(SUP / "S5_transfer.csv", index=False)
    strata = pd.read_csv(RES / "multiregion_strata.csv")
    small = strata[strata.n_pos < 20].copy()
    small.to_csv(SUP / "S6_strata_under_20_positives.csv", index=False)
    curve = pd.read_csv(RES / "paper_multiregion" / "table_C_g_curves.csv")
    g0 = curve[curve.g == 0][["region", "model", "auc", "boot_p2.5", "boot_p97.5", "n_groups"]]
    g0.to_csv(SUP / "S7_g0_detection.csv", index=False)
    shutil.copyfile(RES / "phase3b_arrival_curve.csv", SUP / "S8_arrival_lead_curve.csv")

    parts = ["# Supplementary tables", ""]
    def add_csv(title, path, note):
        parts.append(f"## {title}")
        parts.append("")
        parts.append(note)
        parts.append("")
        df = pd.read_csv(path)
        # Keep supplement documents readable: full tables for S3–S8 and previews plus the CSV for S1–S2.
        show = df if len(df) <= 80 else df.head(20)
        parts.append(md_table(show.astype(str)))
        if len(df) > 80:
            parts.append("")
            parts.append(f"The full table has {len(df)} rows and is in `{path.name}`.")
        parts.append("")

    if (SUP / "S1_cluster_events.csv").exists() and (SUP / "S1_cluster_events.csv").stat().st_size > 20:
        add_csv("Table S1. Cluster-level clip events", SUP / "S1_cluster_events.csv", "One row per clip cluster. Source: `results/phase0_cluster_event_table.csv`.")
    else:
        parts.append("## Table S1\n\n⟦MISSING: cluster-level clip-event table⟧\n")
    if (SUP / "S2_events.csv").exists() and (SUP / "S2_events.csv").stat().st_size > 20:
        add_csv("Table S2. Station-matched events", SUP / "S2_events.csv", "881 events. Source: `results/phase3b_event_table.csv`.")
    else:
        parts.append("## Table S2\n\n⟦MISSING: event table⟧\n")
    add_csv("Table S3. STA/LTA hit rates by magnitude and distance", SUP / "S3_stalta_bins.csv", "Source: `results/phase3b_stalta_bins.csv`. Hits are onsets inside [predicted P − 10 s, predicted P + 60 s] on 3,071 readable segments.")
    add_csv("Table S4. Within-region controls at g = 10 s", SUP / "S4_controls_g10.csv", "Calendar controls are hour of day and day of week. The baselines “minutes from segment start to window end” and “minutes from window end to origin” were not run for Chile or Anza. Source: `results/multiregion_controls.csv`.")
    add_csv("Table S5. Transfer", SUP / "S5_transfer.csv", "Paired-difference cells that are blank in `table_D_transfer.csv` are marked n/a — defined on the pooled set only. No row is duplicated. Source: `results/paper_multiregion/table_D_transfer.csv`.")
    add_csv("Table S6. Strata with fewer than 20 positives", SUP / "S6_strata_under_20_positives.csv", "Source: `results/multiregion_strata.csv`. These cells are not interpreted.")
    add_csv("Table S7. Detection AUC at g = 0 s", SUP / "S7_g0_detection.csv", "Four regions and M1, M2 TCN and M2 gradient boosting. Source: `results/paper_multiregion/table_C_g_curves.csv`.")
    add_csv("Table S8. Kazakhstan/Kyrgyzstan arrival-lead curve", SUP / "S8_arrival_lead_curve.csv", "Source: `results/phase3b_arrival_curve.csv`.")
    (SUP / "supplement.md").write_text("\n".join(parts), encoding="utf-8")
    print("tables written", len(outside), "controls outside margin")
    print(outside[["region", "model", "auc"]].to_string(index=False))


if __name__ == "__main__":
    main()
