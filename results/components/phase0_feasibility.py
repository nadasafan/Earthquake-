"""Phase 0 feasibility counts. Reads saved tables only. Writes results/components/phase0_feasibility.csv."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"D:\SEEPS\results")
OUT = ROOT / "components" / "phase0_feasibility.csv"

pairs = pd.read_csv(ROOT / "phase3b_pairs.csv")
wins = pd.read_csv(ROOT / "phase3b_windows.csv")
losses = set(pd.read_csv(ROOT / "phase3b_pair_losses.csv").pair_id.astype(str))
meta = pd.read_csv(ROOT / "phase1e_window_meta.csv")
sta = pd.read_csv(ROOT / "phase0_stalta_event_index.csv", parse_dates=["t0"])

pairs["pair_id"] = pairs["pair_id"].astype(str)
kept = pairs[(pairs["catalogue_excluded"] == False) & (~pairs["pair_id"].isin(losses))].copy()
kept["origin"] = pd.to_datetime(kept["origin"], utc=True, format="ISO8601")

rows = []

def add(row_type, **kw):
    rec = {"row_type": row_type}
    rec.update(kw)
    rows.append(rec)

# Station-matched events that retain a window, with stations present in those windows.
wins["pos_g10"] = ((wins["kind"] == "pos_g10") & (wins["label"] == 1)).astype(int)
sm = (
    wins.groupby(["event_id", "split"], as_index=False)
    .agg(
        n_stations=("station", "nunique"),
        stations=("station", lambda s: ",".join(sorted(set(s)))),
        n_windows=("pair_id", "size"),
        n_positive_windows=("pos_g10", "sum"),
        n_positive_all_leads=("label", lambda s: int((s == 1).sum())),
        n_groups=("group_id", "nunique"),
    )
)
origins = kept.groupby("event_id").origin.min()
sm["origin"] = sm.event_id.map(origins)

for split, g in sm.groupby("split"):
    add(
        "station_matched_split",
        split=split,
        n_events=int(g.event_id.nunique()),
        n_groups=int(wins.loc[wins.split == split, "group_id"].nunique()),
        n_positive_windows=int(g.n_positive_windows.sum()),
        n_positive_all_leads=int(g.n_positive_all_leads.sum()),
        n_windows=int(g.n_windows.sum()),
        note="n_positive_windows counts kind pos_g10 only; the four leads together are n_positive_all_leads",
    )

test = sm[sm.split == "test"]
add("station_matched_test_stations", key="test_events_ge_2_stations", n_events=int((test.n_stations >= 2).sum()))
add("station_matched_test_stations", key="test_events_ge_3_stations", n_events=int((test.n_stations >= 3).sum()))
add("station_matched_test_stations", key="test_events_eq_1_station", n_events=int((test.n_stations == 1).sum()))
add("station_matched_all", key="events_with_a_window", n_events=int(sm.event_id.nunique()))

# Same counts on successfully fetched pairs, in case a station has data but no kept window.
pair_sta = (
    kept.groupby(["event_id", "split"], as_index=False)
    .agg(n_stations=("station", "nunique"), stations=("station", lambda s: ",".join(sorted(set(s)))))
)
ptest = pair_sta[pair_sta.split == "test"]
add("fetched_pairs_test_stations", key="test_events_ge_2_stations", n_events=int((ptest.n_stations >= 2).sum()))
add("fetched_pairs_test_stations", key="test_events_ge_3_stations", n_events=int((ptest.n_stations >= 3).sum()))

# Chronological thirds of station-matched training events.
train_events = (
    sm[sm.split == "train"]
    .sort_values(["origin", "event_id"])
    .reset_index(drop=True)
)
thirds = np.array_split(np.arange(len(train_events)), 3)
for i, idx in enumerate(thirds):
    part = train_events.iloc[idx]
    task = "ABC"[i]
    n_pos = int(part.n_positive_windows.sum())
    n_ev = int(len(part))
    add(
        "station_matched_task",
        task=task,
        split="train",
        n_events=n_ev,
        n_positive_windows=n_pos,
        note="underpowered" if (n_pos < 100 or n_ev < 25) else "meets_minimum",
        t_min=str(part.origin.min()),
        t_max=str(part.origin.max()),
    )
    train_events.loc[idx, "task"] = task

# Clip protocol T1: clusters ordered by first sample time.
cluster_t = sta.groupby("event_id", as_index=False).t0.min().rename(columns={"t0": "t0_min"})
clip = meta.merge(cluster_t, on="event_id", how="left")
for split, g in clip.groupby("split"):
    add(
        "clip_split",
        split=split,
        n_events=int(g.event_id.nunique()),
        n_positive_windows=int(g.positive.sum()),
        n_windows=int(len(g)),
    )
train_c = (
    clip[clip.split == "train_past"]
    .groupby("event_id", as_index=False)
    .agg(t0_min=("t0_min", "min"), n_positive_windows=("positive", "sum"), n_windows=("positive", "size"))
    .sort_values(["t0_min", "event_id"])
    .reset_index(drop=True)
)
for i, idx in enumerate(np.array_split(np.arange(len(train_c)), 3)):
    part = train_c.iloc[idx]
    n_pos = int(part.n_positive_windows.sum())
    n_ev = int(len(part))
    add(
        "clip_task",
        task="ABC"[i],
        split="train_past",
        n_events=n_ev,
        n_positive_windows=n_pos,
        n_windows=int(part.n_windows.sum()),
        note="underpowered" if (n_pos < 100 or n_ev < 25) else "meets_minimum",
        t_min=str(part.t0_min.min()),
        t_max=str(part.t0_min.max()),
    )

# One row per station-matched event: stations that have a saved window.
for rec in sm.sort_values(["split", "origin", "event_id"]).itertuples(index=False):
    add(
        "event",
        split=rec.split,
        event_id=rec.event_id,
        n_stations=int(rec.n_stations),
        stations=rec.stations,
        n_positive_windows=int(rec.n_positive_windows),
        n_positive_all_leads=int(rec.n_positive_all_leads),
        n_windows=int(rec.n_windows),
        n_groups=int(rec.n_groups),
        origin=str(rec.origin),
        task=getattr(rec, "task", "") if rec.split == "train" else "",
    )

out = pd.DataFrame(rows)
out.to_csv(OUT, index=False)
summary = out[out.row_type != "event"]
print(summary.to_string(index=False))
print("rows", len(out), "path", OUT)
