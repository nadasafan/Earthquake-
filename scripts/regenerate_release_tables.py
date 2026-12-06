"""Reprint Tables 1-14 and S1-S3 from cached result files.

Does not train, download, or edit results/numbers_used.csv or
results/v13_manifest.csv. A number that is not in those two files is reported.
A cached value that would have to be changed is not changed.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
V14 = ROOT / "results_v14"
OUT = RES / "release_tables"
CANNOT = {
    1: "No saved result file holds the original backbone comparison (TCN, GRU, Transformer). SEEPS_Complete.ipynb defines the comparison and was not executed on the cached windows.",
    2: "No saved result file holds the original backbone configuration table. results/paper_derived_quantities.json has the revised TCN parameter count only.",
    4: "No saved classification-report file holds the original quantitative performance summary.",
    5: "No saved classification-report file holds the original 8,640-window temporal generalization report.",
    12: "Table 12 is a qualitative capability comparison. It has no numeric source file.",
    13: "The original EWC table is not stored. results/components/CL/cl_metrics.csv is a later clip-protocol check, not that table, so it is not copied into Table 13.",
    14: "The original reinforcement-learning versus fixed-threshold table is not stored. results/components/R/run2/policy_costs.csv is a later component test, not that table.",
}


def iso_t(value):
    text = "" if pd.isna(value) else str(value)
    if "T" in text or " " not in text:
        return text
    return text.replace(" ", "T", 1)


def write_cannot(number, reason):
    path = OUT / f"table_{number:02d}_not_regenerated.txt"
    path.write_text(reason + "\n", encoding="utf-8")
    print(f"CANNOT table {number}: {reason}")


def numeric_cells(df):
    found = []
    skip = ("id", "event", "pair", "cluster", "station", "network", "emsc", "usgs", "hash", "commit")
    for col in df.columns:
        name = str(col).lower()
        if any(part in name for part in skip):
            continue
        for value in df[col].tolist():
            text = "" if pd.isna(value) else str(value).strip()
            if text == "" or "_" in text or ":" in text or "|" in text:
                continue
            try:
                number = float(text)
            except (TypeError, ValueError):
                continue
            if abs(number) >= 1e8:
                continue
            found.append((str(col), number))
    return found


def load_reference():
    used = pd.read_csv(RES / "numbers_used.csv", dtype=str)
    manifest = pd.read_csv(RES / "v13_manifest.csv", dtype=str)
    allowed = set()
    for series in (used["number"], manifest["value"]):
        for value in series.tolist():
            try:
                allowed.add(float(value))
            except (TypeError, ValueError):
                continue
    return allowed


def covered(numbers, allowed):
    missing = []
    for col, number in numbers:
        if any(abs(number - item) <= 1e-12 * max(1.0, abs(number)) for item in allowed):
            continue
        missing.append(f"{col}={number:.12g}")
    return missing


def copy_table(number, source, columns=None):
    df = pd.read_csv(source)
    if columns is not None:
        df = df[columns]
    dest = OUT / f"table_{number:02d}.csv"
    df.to_csv(dest, index=False)
    print(f"table {number} rows {len(df)} from {source.relative_to(ROOT)}")
    return df


def write_s1():
    src = V14 / "S1_clusters.csv"
    df = pd.read_csv(src)
    original_dates = df[["start_utc", "end_utc"]].copy()
    df["start_utc"] = df["start_utc"].map(iso_t)
    df["end_utc"] = df["end_utc"].map(iso_t)
    changed = int((original_dates["start_utc"].map(iso_t) != original_dates["start_utc"].astype(str)).sum())
    changed += int((original_dates["end_utc"].map(iso_t) != original_dates["end_utc"].astype(str)).sum())
    other = [c for c in df.columns if c not in ("start_utc", "end_utc")]
    source = pd.read_csv(src)
    if not df[other].astype(str).equals(source[other].astype(str)):
        raise SystemExit("S1 non-date columns differ from the cached table")
    for dest in (RES / "S1_clusters.csv", V14 / "S1_clusters.csv"):
        df.to_csv(dest, index=False)
    for dest in (RES / "S1_clusters.xlsx", V14 / "S1_clusters.xlsx"):
        df.to_excel(dest, index=False)
    print(f"S1 rows {len(df)} date fields rewritten to ISO T: {changed}")
    return df


def copy_named(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    print(f"copied {dest.relative_to(ROOT)}")


def print_tree():
    import subprocess

    listed = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    rows = []
    for name in listed.decode("utf-8").split("\0"):
        if not name or name.endswith(".mseed") or name.startswith(".venv/"):
            continue
        path = ROOT / name
        if not path.is_file():
            continue
        rows.append((path.stat().st_size, name.replace("\\", "/")))
    rows.sort(key=lambda item: item[1])
    lines = [f"{size}\t{name}" for size, name in rows]
    over = [name for size, name in rows if size > 50 * 1024 * 1024]
    text = "\n".join(lines) + f"\n\nfiles {len(rows)} over_50MB {len(over)}\n"
    if over:
        text += "\n".join(over) + "\n"
    (RES / "release_tree.tsv").write_text(text, encoding="utf-8")
    print(f"tree files {len(rows)} over_50MB {len(over)}")
    for name in over:
        print("OVER_50MB", name)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    copy_named(RES / "paper_multiregion" / "numbers_used.csv", RES / "numbers_used.csv")
    copy_named(V14 / "numbers_used_v14.csv", RES / "numbers_used_v14.csv")
    copy_named(V14 / "section_multiregion.md", RES / "section_multiregion.md")
    for name in ("S2_event_station.csv", "S2_event_station.xlsx", "S3_stalta_bins.csv", "S3_stalta_bins.xlsx"):
        copy_named(V14 / name, RES / name)

    for number, reason in CANNOT.items():
        write_cannot(number, reason)

    tables = {
        3: copy_table(3, RES / "phase3b_catalogue_excluded.csv"),
        6: copy_table(6, RES / "phase1e_model_auc.csv"),
        7: copy_table(7, RES / "phase1e_station_rates.csv"),
        8: copy_table(8, RES / "phase1e_station_balanced.csv"),
        9: copy_table(9, RES / "phase3b_model_summary.csv"),
    }
    manifest = pd.read_csv(RES / "v13_manifest.csv")
    tables[10] = manifest[manifest.section == "auc"].copy()
    tables[10].to_csv(OUT / "table_10.csv", index=False)
    print(f"table 10 rows {len(tables[10])} from results/v13_manifest.csv section=auc")
    delay = manifest[manifest.section.isin(["delay", "false_alarm", "threshold"])].copy()
    tables[11] = delay
    delay.to_csv(OUT / "table_11.csv", index=False)
    print(f"table 11 rows {len(delay)} from results/v13_manifest.csv delay, false_alarm, threshold")

    losses = pd.read_csv(RES / "phase3b_pair_losses.csv")
    losses.to_csv(OUT / "table_03_pair_losses.csv", index=False)
    s1 = write_s1()
    s2 = pd.read_csv(RES / "S2_event_station.csv")
    s3 = pd.read_csv(RES / "S3_stalta_bins.csv")
    s2.to_csv(OUT / "S2_event_station.csv", index=False)
    s3.to_csv(OUT / "S3_stalta_bins.csv", index=False)

    allowed = load_reference()
    differences = []
    for number, frame in list(tables.items()) + [("S1", s1), ("S2", s2), ("S3", s3), ("pair_losses", losses)]:
        missing = covered(numeric_cells(frame), allowed)
        if missing:
            differences.append((number, missing))
    report = [f"reference numeric values {len(allowed)}"]
    if not differences:
        report.append("PASS")
    else:
        report.append("DIFFERENCES numbers absent from results/numbers_used.csv and results/v13_manifest.csv")
        for number, missing in differences:
            report.append(f"table {number} absent {len(missing)}")
            report.extend(f"  {item}" for item in missing)
    text = "\n".join(report) + "\n"
    (OUT / "comparison.txt").write_text(text, encoding="utf-8")
    print(text)
    print_tree()


if __name__ == "__main__":
    main()
