"""Shortcut-audit figure and the Phase 1e number manifest. No retraining."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(r"D:\SEEPS")
OUT = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)


def flatten_csv(path, group):
    df = pd.read_csv(path)
    rows = []
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    id_cols = [c for c in df.columns if c not in num_cols]
    for i, rec in df.iterrows():
        key = "|".join(str(rec[c]) for c in id_cols) if id_cols else str(i)
        for col in num_cols:
            val = rec[col]
            if pd.isna(val):
                continue
            rows.append({
                "number_id": f"{group}.{key}.{col}",
                "group": group,
                "quantity": col,
                "keys": key,
                "value": float(val),
                "source_file": path.name,
                "notebook_section": "5" if not str(group).startswith("T2") else "5-T2",
            })
    return rows


def median_rms_rows():
    meta = pd.read_csv(OUT / "phase1e_window_meta.csv", usecols=["station", "split", "rms"])
    rows = []
    for (split, station), g in meta.groupby(["split", "station"]):
        rows.append({
            "number_id": f"1e.median_rms.{split}.{station}",
            "group": "1e_median_rms",
            "quantity": "median_rms",
            "keys": f"{split}|{station}",
            "value": float(g.rms.median()),
            "source_file": "phase1e_window_meta.csv",
            "notebook_section": "5",
        })
    return rows


def scalar_rows():
    """Numbers stated in phase1e_summary.md that are not a single CSV column."""
    diag_path = OUT / "phase1e_summary.json"
    # Avoid loading the whole nested dump twice; read only what the summary cites
    # from the smaller dedicated tables already flattened, plus these scalars.
    import json
    diag = json.loads(diag_path.read_text(encoding="utf-8"))["diagnostic"]
    wanted = {
        "T1_auc_clip_has_onset": diag["T1_auc_clip_has_onset"],
        "train_auc_clip_has_onset": diag["train_auc_clip_has_onset"],
        "T1_score_variance_fraction_between_clips_tcn_raw": diag["T1_score_variance_fraction_between_clips_tcn_raw"],
        "T1_score_variance_fraction_between_clips_tcn_zscore": diag["T1_score_variance_fraction_between_clips_tcn_zscore"],
        "T1_score_variance_fraction_between_clips_log_rms": diag["T1_score_variance_fraction_between_clips_log_rms"],
        "frac_windows_stalta_max_eq_0": diag["frac_windows_stalta_max_eq_0"],
        "mixed_clusters_train": diag["mixed_clusters_train"],
        "mixed_clusters_T1": diag["mixed_clusters_T1"],
        "clusters_train": diag["clusters_train"],
        "clusters_T1": diag["clusters_T1"],
    }
    arr = diag["arrival"]
    for k, v in arr.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            wanted[f"arrival.{k}"] = v
    rows = []
    for k, v in wanted.items():
        rows.append({
            "number_id": f"1e.diagnostic.{k}",
            "group": "1e_diagnostic",
            "quantity": k,
            "keys": "",
            "value": float(v),
            "source_file": "phase1e_summary.json",
            "notebook_section": "5",
        })
    # Cell 93 published protocol, station-confounded. Source is the original run, reproduced by the retrain.
    rows.append({
        "number_id": "published.cell93.T1.roc_auc",
        "group": "published_protocol_station_confounded",
        "quantity": "roc_auc",
        "keys": "cell93",
        "value": 0.9667,
        "source_file": "Earthquake_complete_SEEPS_ORIGINAL_BACKUP.ipynb",
        "notebook_section": "4",
    })
    rows.append({
        "number_id": "published.cell93.T1.accuracy",
        "group": "published_protocol_station_confounded",
        "quantity": "accuracy",
        "keys": "cell93",
        "value": 0.9539,
        "source_file": "Earthquake_complete_SEEPS_ORIGINAL_BACKUP.ipynb",
        "notebook_section": "4",
    })
    rows.append({
        "number_id": "published.cell93.T1.class1_f1",
        "group": "published_protocol_station_confounded",
        "quantity": "class1_f1",
        "keys": "cell93",
        "value": 0.9655,
        "source_file": "Earthquake_complete_SEEPS_ORIGINAL_BACKUP.ipynb",
        "notebook_section": "4",
    })
    return rows


def write_manifest():
    files = [
        ("1e_model_auc", "phase1e_model_auc.csv"),
        ("1e_station_rates", "phase1e_station_rates.csv"),
        ("1e_station_balanced", "phase1e_station_balanced.csv"),
        ("1e_reweighted_auc", "phase1e_reweighted_auc.csv"),
        ("1e_within_station", "phase1e_within_station_auc.csv"),
        ("1e_same_cluster", "phase1e_same_cluster_auc.csv"),
        ("1e_onset_proximity", "phase1e_onset_proximity.csv"),
        ("1e_within_clip", "phase1e_within_clip_auc.csv"),
        ("1e_early_arrival", "phase1e_early_arrival_auc.csv"),
        ("1e_permutation", "phase1e_permutation_auc.csv"),
        ("1e_permutation_independent", "phase1e_permutation_independent.csv"),
    ]
    rows = []
    for group, name in files:
        rows.extend(flatten_csv(OUT / name, group))
    rows.extend(median_rms_rows())
    rows.extend(scalar_rows())
    for group, name in (
        ("T2_model_auc", "phase1e_t2_model_auc.csv"),
        ("T2_station_rates", "phase1e_t2_station_rates.csv"),
        ("T2_within_station", "phase1e_t2_within_station_auc.csv"),
        ("T2_station_balanced", "phase1e_t2_station_balanced.csv"),
    ):
        path = OUT / name
        if path.exists() and path.stat().st_size > 0:
            rows.extend(flatten_csv(path, group))
    phase3b_files = [
        ("phase3b_model", "phase3b_model_summary.csv"),
        ("phase3b_baseline", "phase3b_baseline_by_g.csv"),
        ("phase3b_dayoffset", "phase3b_dayoffset_auc.csv"),
        ("phase3b_loso_m1", "phase3b_loso_m1.csv"),
        ("phase3b_loso_m2", "phase3b_loso_m2.csv"),
        ("phase3b_by_station", "phase3b_by_station.csv"),
        ("phase3b_by_stratum", "phase3b_by_stratum.csv"),
        ("phase3b_incremental", "phase3b_incremental_auc.csv"),
        ("phase3b_arrival_curve", "phase3b_arrival_curve.csv"),
        ("phase3b_stalta_bins", "phase3b_stalta_bins.csv"),
        ("phase3b_event_prevalence", "phase3b_event_prevalence.csv"),
    ]
    multiregion_files = [
        ("multiregion_model", "multiregion_model_summary.csv"),
        ("multiregion_controls", "multiregion_controls.csv"),
        ("multiregion_paired", "multiregion_paired.csv"),
        ("multiregion_strata", "multiregion_strata.csv"),
        ("multiregion_power", "multiregion_power.csv"),
        ("multiregion_counts", "multiregion_counts.csv"),
        ("multiregion_primary", "multiregion_primary_table.csv"),
    ]
    for group, name in phase3b_files:
        path = OUT / name
        if path.exists() and path.stat().st_size > 0:
            for row in flatten_csv(path, group):
                row["notebook_section"] = "9"
                rows.append(row)
    for group, name in multiregion_files:
        path = OUT / name
        if path.exists() and path.stat().st_size > 0:
            for row in flatten_csv(path, group):
                row["notebook_section"] = "10"
                rows.append(row)
    loso_json = OUT / "phase3b_loso_logrms.json"
    if loso_json.exists():
        obj = json.loads(loso_json.read_text(encoding="utf-8"))
        for key, val in obj.items():
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                continue
            rows.append({
                "number_id": f"phase3b_loso_logrms.{key}",
                "group": "phase3b_loso_logrms",
                "quantity": key,
                "keys": "pooled",
                "value": float(val),
                "source_file": "phase3b_loso_logrms.json",
                "notebook_section": "9",
            })
    stalta_json = OUT / "phase3b_stalta_summary.json"
    if stalta_json.exists():
        obj = json.loads(stalta_json.read_text(encoding="utf-8"))
        for key, val in obj.items():
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                continue
            rows.append({
                "number_id": f"phase3b_stalta.{key}",
                "group": "phase3b_stalta",
                "quantity": key,
                "keys": "readable_pairs",
                "value": float(val),
                "source_file": "phase3b_stalta_summary.json",
                "notebook_section": "13",
            })
    for number_id, keys, value in (
        ("phase3b.plan_commit", "analysis_plan", "ecdfb4dada70c13589967a1196cebcf39ad806b0"),
        ("phase3b.amendment_commit", "analysis_plan_amendments", "e4b5cf5993c087737462e22690901067790b5338"),
    ):
        rows.append({
            "number_id": number_id,
            "group": "phase3b_commits",
            "quantity": "git_commit",
            "keys": keys,
            "value": value,
            "source_file": "results/analysis_plan.md",
            "notebook_section": "9",
        })
    man = pd.DataFrame(rows)
    man.to_csv(OUT / "paper_number_manifest.csv", index=False)
    # Re-read and check every Phase 1e model-AUC value against its source.
    src = pd.read_csv(OUT / "phase1e_model_auc.csv")
    back = pd.read_csv(OUT / "paper_number_manifest.csv")
    for rec in src.itertuples(index=False):
        hit = back[(back.group == "1e_model_auc") & (back.quantity == "auc") & back["keys"].str.startswith(str(rec.model) + "|")]
        assert len(hit) == 1, rec.model
        assert abs(float(hit.iloc[0].value) - float(rec.auc)) < 1e-12
    print("manifest rows", len(man), "model-auc check passed", flush=True)
    return man


def shortcut_figure():
    rates = pd.read_csv(OUT / "phase1e_station_rates.csv")
    t1 = rates[rates.split == "T1_future"].sort_values("positive_rate", ascending=False)
    meta = pd.read_csv(OUT / "phase1e_window_meta.csv", usecols=["station", "split", "rms"])
    med = meta[meta.split == "T1_future"].groupby("station").rms.median()
    model = pd.read_csv(OUT / "phase1e_model_auc.csv").set_index("model")
    bal = pd.read_csv(OUT / "phase1e_station_balanced.csv").set_index("model")
    order = ["station_onehot", "log_rms", "tcn_raw", "tcn_zscore"]
    bal_key = {"station_onehot": "station", "log_rms": "log_rms", "tcn_raw": "tcn_raw", "tcn_zscore": "tcn_z"}
    labels = ["Station only", "log-RMS", "Raw TCN", "Z-scored TCN"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3))
    x = np.arange(len(t1))
    axes[0].bar(x, t1.positive_rate.to_numpy(), color="0.25", width=0.7)
    axr = axes[0].twinx()
    axr.plot(x, [med[s] for s in t1.station], "o", color="C1", ms=7)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(t1.station)
    axes[0].set_ylabel("Positive rate")
    axes[0].set_ylim(0, 1.08)
    axr.set_ylabel("Median window RMS")
    axes[0].set_title("Future set (17 clusters)")

    xpos = np.arange(len(order))
    w = 0.36
    unres = np.array([model.loc[m, "auc"] for m in order])
    unres_lo = unres - np.array([model.loc[m, "boot_p2.5"] for m in order])
    unres_hi = np.array([model.loc[m, "boot_p97.5"] for m in order]) - unres
    bals = np.array([bal.loc[bal_key[m], "auc_mean"] for m in order])
    bal_lo = bals - np.array([bal.loc[bal_key[m], "auc_p2.5"] for m in order])
    bal_hi = np.array([bal.loc[bal_key[m], "auc_p97.5"] for m in order]) - bals
    axes[1].bar(xpos - w / 2, unres, w, yerr=np.vstack([unres_lo, unres_hi]),
                color="0.25", label="All windows", capsize=2, error_kw={"lw": 0.8})
    axes[1].bar(xpos + w / 2, bals, w, yerr=np.vstack([bal_lo, bal_hi]),
                color="C0", label="Balanced subsample", capsize=2, error_kw={"lw": 0.8})
    axes[1].axhline(0.5, color="0.45", lw=0.8)
    axes[1].set_xticks(xpos)
    axes[1].set_xticklabels(labels, rotation=12)
    axes[1].set_ylim(0.35, 1.05)
    axes[1].set_ylabel("ROC-AUC")
    axes[1].legend(frameon=False, loc="upper right")
    axes[1].set_title("Shortcut audit")
    fig.tight_layout()
    dest = FIG / "phase1e_shortcut_audit.png"
    fig.savefig(dest, dpi=140)
    plt.close(fig)
    print("figure", dest, flush=True)
    return dest


if __name__ == "__main__":
    shortcut_figure()
    write_manifest()
