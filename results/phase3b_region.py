"""Parameterized Phase 3b design. No waveform requests.

build_design reproduces the Kazakhstan/Kyrgyzstan pair rules when called with
the original catalogue arrivals, magnitude floor, distance cap, lead and group
gap. reproduce_kazakhstan compares that call to the saved run.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\SEEPS")
OUT = ROOT / "results"

EXPECTED = {
    "primary_pairs": 3746,
    "positives": 2212,
    "events": 881,
    "groups": 753,
}


def as_utc(series):
    if pd.api.types.is_datetime64_any_dtype(series):
        out = pd.to_datetime(series, utc=True)
    else:
        out = pd.to_datetime(series, utc=True, format="ISO8601")
    return out


class UF:
    def __init__(self, items):
        self.p = {i: i for i in items}

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def build_design(arrivals, mag_floor=3.0, distance_cap_km=400.0, lead_s=0.0, group_gap_min=30.0):
    """Catalogue pairs, exclusions, groups and the chronological split.

    arrivals columns: event_id, origin, mag, network, station, distance_km, t_p.
    lead_s is how many seconds before the predicted arrival the positive window ends.
    The catalogue screen uses that window end. group_gap_min links origins.
    Requested intervals still overlap-link pairs at the same station.
    """
    geo = arrivals.copy()
    geo["origin"] = as_utc(geo["origin"])
    geo["t_p"] = as_utc(geo["t_p"])
    geo["mag"] = pd.to_numeric(geo["mag"], errors="coerce")
    geo["distance_km"] = pd.to_numeric(geo["distance_km"], errors="coerce")
    geo["event_id"] = geo["event_id"].astype(str)
    geo = geo.dropna(subset=["origin", "t_p", "mag", "distance_km"]).copy()

    primary = geo[(geo.mag >= mag_floor) & (geo.distance_km <= distance_cap_km)].copy()
    primary["window_end"] = primary["t_p"] - pd.Timedelta(seconds=float(lead_s))
    primary["catalogue_excluded"] = False
    for (net, sta), g in primary.groupby(["network", "station"]):
        pool = geo[(geo.network == net) & (geo.station == sta)].sort_values("t_p")
        tp = pool.t_p.map(lambda t: int(pd.Timestamp(t).value)).to_numpy()
        eid = pool.event_id.to_numpy()
        flags = []
        for rec in g.itertuples(index=False):
            lo = int((rec.window_end - pd.Timedelta(minutes=10)).value)
            hi = int(pd.Timestamp(rec.window_end).value)
            i0 = np.searchsorted(tp, lo, side="left")
            i1 = np.searchsorted(tp, hi, side="left")
            flags.append(any(e != rec.event_id for e in eid[i0:i1]))
        primary.loc[g.index, "catalogue_excluded"] = flags
    kept = primary[~primary.catalogue_excluded].copy()

    events = kept.groupby("event_id").origin.min().sort_values()
    uf = UF(list(events.index))
    ids = events.index.to_numpy()
    ts = events.map(lambda t: int(pd.Timestamp(t).value)).to_numpy()
    gap_ns = int(group_gap_min * 60 * 1_000_000_000)
    for i in range(len(ids)):
        j = i + 1
        while j < len(ids) and (ts[j] - ts[i]) <= gap_ns:
            uf.union(ids[i], ids[j])
            j += 1
    kept["req_start"] = kept["origin"] - pd.Timedelta(minutes=75)
    kept["req_end"] = kept[["origin", "t_p"]].apply(
        lambda r: max(r.origin + pd.Timedelta(minutes=5), r.t_p + pd.Timedelta(seconds=60)),
        axis=1,
    )
    for (net, sta), g in kept.groupby(["network", "station"]):
        recs = list(g.sort_values("req_start").itertuples(index=False))
        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                if recs[j].req_start >= recs[i].req_end:
                    break
                uf.union(recs[i].event_id, recs[j].event_id)
    kept["group_raw"] = [uf.find(e) for e in kept.event_id]
    order = kept.groupby("group_raw").origin.min().sort_values()
    rename = {g: f"G{i:04d}" for i, g in enumerate(order.index)}
    kept["group_id"] = kept.group_raw.map(rename)
    kept["pair_id"] = kept.event_id + "_" + kept.network + "." + kept.station

    gtime = kept.groupby("group_id").origin.min().sort_values()
    n = len(gtime)
    n_train = int(np.floor(0.60 * n))
    n_val = int(np.floor(0.20 * n))
    split_of = {}
    for i, gid in enumerate(gtime.index):
        if i < n_train:
            split_of[gid] = "train"
        elif i < n_train + n_val:
            split_of[gid] = "validation"
        else:
            split_of[gid] = "test"
    stamps = [(pd.Timestamp(t), gid) for gid, t in gtime.items()]
    embargo = set()
    for i in range(len(stamps)):
        for j in range(i + 1, len(stamps)):
            if stamps[j][0] - stamps[i][0] > pd.Timedelta(minutes=10):
                break
            if split_of[stamps[i][1]] != split_of[stamps[j][1]]:
                embargo.add(stamps[i][1])
                embargo.add(stamps[j][1])
    kept["split"] = ["embargo" if g in embargo else split_of[g] for g in kept.group_id]
    test_groups = int(kept.loc[kept.split == "test", "group_id"].nunique())
    return {
        "primary": primary,
        "kept": kept,
        "n_primary_pairs": int(len(primary)),
        "n_primary_events": int(primary.event_id.nunique()),
        "n_kept_pairs": int(len(kept)),
        "n_kept_events": int(kept.event_id.nunique()),
        "n_groups": int(kept.group_id.nunique()),
        "n_test_groups": test_groups,
        "n_embargo": int(len(embargo)),
        "n_catalogue_excluded": int(primary.catalogue_excluded.sum()),
    }


def _components(df):
    return {frozenset(g.event_id.astype(str).unique()) for _, g in df.groupby("group_id")}


def reproduce_kazakhstan():
    """Recompute the locked design and compare it to the saved Kazakhstan run."""
    arrivals = pd.read_csv(OUT / "phase3b_travel_cache.csv")
    design = build_design(arrivals, mag_floor=3.0, distance_cap_km=400.0, lead_s=0.0, group_gap_min=30.0)
    saved = pd.read_csv(OUT / "phase3b_pairs.csv", usecols=["pair_id", "event_id", "group_id"])
    saved["event_id"] = saved.event_id.astype(str)
    kept = design["kept"]
    same_pairs = set(kept.pair_id) == set(saved.pair_id.astype(str))
    same_groups = _components(kept) == _components(saved.assign(event_id=saved.event_id.astype(str)))
    wins = pd.read_csv(OUT / "phase3b_windows.csv", usecols=["pair_id", "event_id", "group_id", "kind"])
    pos = wins[wins.kind == "pos_g0"]
    counts = {
        "primary_pairs": design["n_primary_pairs"],
        "positives": int(len(pos)),
        "events": int(pos.event_id.nunique()),
        "groups": int(pos.group_id.nunique()),
    }
    match = counts == EXPECTED and same_pairs and same_groups
    report = {
        "counts": counts,
        "expected": EXPECTED,
        "match": match,
        "same_kept_pairs": same_pairs,
        "same_group_partition": same_groups,
        "n_kept_pairs": design["n_kept_pairs"],
        "n_kept_events": design["n_kept_events"],
        "n_groups_after_catalogue_exclusion": design["n_groups"],
        "n_test_groups_after_catalogue_exclusion": design["n_test_groups"],
        "n_catalogue_excluded": design["n_catalogue_excluded"],
        "parameters": {
            "catalogue": "EMSC results/phase0_emsc_m15_wide.txt via phase3b_travel_cache.csv",
            "stations": "QZ.TLG QZ.BTLS QZ.SHLS KC.TARG KR.JNKS KR.ARLS KR.BAET",
            "period": "[2023-01-01, 2025-01-01)",
            "mag_floor": 3.0,
            "distance_cap_km": 400.0,
            "lead_s": 0.0,
            "group_gap_min": 30.0,
        },
    }
    (OUT / "phase3b_region_replay.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if not match:
        raise SystemExit(1)
    return report


if __name__ == "__main__":
    reproduce_kazakhstan()
