"""Cut one common clock per event for the station-graph rerun.

Amendment 3. g = 10 s. t_ref is the earliest predicted P among the event's
paired stations, minus g. The positive window is the 30 s that ends at t_ref.
Negatives are the same stations on the 30 s grid from 70 minutes before t_ref
until 20 minutes before t_ref. This script writes samples and counts. It does
not train and it does not read a test score.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import UTCDateTime, read

ROOT = Path(r"D:\SEEPS")
RES = ROOT / "results"
SEG = ROOT / "continuous" / "phase3b"
OUT = RES / "components" / "GNN" / "run2"
sys.path.insert(0, str(RES))
import phase3b_train as p3  # noqa: E402

G_SECONDS = 10
MIN_TEST_POS = 40


def as_utc(value):
    t = pd.Timestamp(value)
    if t.tzinfo is None:
        return t.tz_localize("UTC")
    return t.tz_convert("UTC")


def load_trace(path):
    if not path.exists():
        return None
    try:
        stream = read(str(path))
        stream.merge(method=1, fill_value=None)
    except Exception:
        return None
    if len(stream) != 1 or abs(float(stream[0].stats.sampling_rate) - p3.SR) > 0.01:
        return None
    trace = stream[0]
    if np.ma.is_masked(trace.data):
        return None
    return trace


def cut(trace, t_start):
    i0 = int(round((UTCDateTime(t_start.to_pydatetime()) - trace.stats.starttime) * p3.SR))
    i1 = i0 + p3.WIN
    if i0 < 0 or i1 > trace.stats.npts:
        return None
    raw = np.asarray(trace.data[i0:i1], dtype=np.float64)
    if raw.shape[0] != p3.WIN or not np.isfinite(raw).all():
        return None
    return raw


def to_120(raw):
    return np.interp(p3.GRID120, p3.GRID3000, raw).astype(np.float32)


def arrival_index():
    geo = pd.read_csv(RES / "phase3b_all_arrivals.csv")
    geo["t_ns"] = geo.t_p.map(lambda t: int(as_utc(t).value))
    out = {}
    for (net, sta), part in geo.groupby(["network", "station"], sort=False):
        part = part.sort_values("t_ns")
        out[(net, sta)] = (part.t_ns.to_numpy(), part.event_id.astype(str).to_numpy())
    return out


def contaminated(index, net, sta, event_id, t_start):
    found = index.get((net, sta))
    if found is None:
        return False
    times, events = found
    lo = int((t_start - pd.Timedelta(minutes=10)).value)
    hi = int((t_start + pd.Timedelta(seconds=30) + pd.Timedelta(minutes=5)).value)
    i0 = int(np.searchsorted(times, lo, side="left"))
    i1 = int(np.searchsorted(times, hi, side="left"))
    return bool(np.any(events[i0:i1] != str(event_id)))


def negative_starts(t_ref):
    start = t_ref - pd.Timedelta(minutes=70)
    out = []
    for k in range(100):
        ts = start + pd.Timedelta(seconds=30 * k)
        if ts + pd.Timedelta(seconds=30) > t_ref - pd.Timedelta(minutes=20):
            break
        out.append(ts)
    return out


def append_sample(meta_rows, waves, recs, raws, event_id, split, t_ref, t_start, kind):
    n = len(recs)
    for rec, raw in zip(recs, raws):
        rms = float(np.sqrt(np.mean(raw * raw)))
        meta_rows.append({
            "event_id": event_id,
            "group_id": rec.group_id,
            "network": rec.network,
            "station": rec.station,
            "split": split,
            "mag": rec.mag,
            "stratum_m4": int(rec.stratum_m4),
            "distance_km": rec.distance_km,
            "kind": kind,
            "label": int(kind == "pos_aligned"),
            "t_ref": t_ref.isoformat(),
            "t_start": t_start.isoformat(),
            "n_stations": n,
            "rms": rms,
            "log_rms": float(np.log(max(rms, 1e-12))),
            "valid": 1,
        })
        waves.append(to_120(raw))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_csv(RES / "phase3b_pairs.csv")
    pairs["t_p"] = pairs.t_p.map(as_utc)
    index = arrival_index()
    meta_rows = []
    waves = []
    skips = []
    n_events = 0
    for event_id, part in pairs.groupby("event_id", sort=False):
        n_events += 1
        split = str(part.split.iloc[0])
        t_ref = part.t_p.min() - pd.Timedelta(seconds=G_SECONDS)
        t_pos = t_ref - pd.Timedelta(seconds=30)
        stations = []
        for rec in part.itertuples(index=False):
            trace = load_trace(SEG / f"{rec.network}.{rec.station}_{rec.event_id}.mseed")
            if trace is None:
                continue
            if contaminated(index, rec.network, rec.station, event_id, t_pos):
                continue
            if cut(trace, t_pos) is None:
                continue
            stations.append((rec, trace))
        if len(stations) < 2:
            skips.append({"event_id": event_id, "split": split, "reason": "fewer_than_2_stations", "n": len(stations)})
            continue
        recs = [rec for rec, _ in stations]
        raws = [cut(trace, t_pos) for _, trace in stations]
        append_sample(meta_rows, waves, recs, raws, event_id, split, t_ref, t_pos, "pos_aligned")
        n_neg = 0
        for ts in negative_starts(t_ref):
            raws = []
            ok = True
            for rec, trace in stations:
                if contaminated(index, rec.network, rec.station, event_id, ts):
                    ok = False
                    break
                raw = cut(trace, ts)
                if raw is None:
                    ok = False
                    break
                raws.append(raw)
            if not ok:
                continue
            append_sample(meta_rows, waves, recs, raws, event_id, split, t_ref, ts, "neg_aligned")
            n_neg += 1
        if n_events % 25 == 0:
            print("events", n_events, "windows", len(meta_rows), "last_neg", n_neg, flush=True)
    meta = pd.DataFrame(meta_rows)
    x = np.stack(waves).astype(np.float32) if waves else np.zeros((0, p3.N120), np.float32)
    mmap = np.memmap(OUT / "X120.dat", dtype=np.float32, mode="w+", shape=x.shape)
    mmap[:] = x
    mmap.flush()
    del mmap
    meta.to_csv(OUT / "meta.csv", index=False)
    pd.DataFrame(skips).to_csv(OUT / "skipped_events.csv", index=False)
    counts = []
    if len(meta):
        groups = meta.groupby(["split", "event_id", "t_start", "kind"], sort=False).n_stations.first().reset_index()
        for (split, kind, nsta), part in groups.groupby(["split", "kind", "n_stations"]):
            counts.append({
                "split": split, "kind": kind, "n_stations": int(nsta),
                "n_groups": int(len(part)),
            })
    count_frame = pd.DataFrame(counts)
    count_frame.to_csv(OUT / "sample_counts.csv", index=False)
    test_pos = 0
    if len(count_frame):
        test_pos = int(count_frame[(count_frame.split == "test") & (count_frame.kind == "pos_aligned")].n_groups.sum())
    under = test_pos < MIN_TEST_POS
    (OUT / "power.txt").write_text(
        f"test_positive_groups {test_pos}\n"
        f"threshold {MIN_TEST_POS}\n"
        f"status {'underpowered' if under else 'powered'}\n"
        "A test AUC on fewer than 40 positive groups is not used for the Amendment 3 decision.\n",
        encoding="utf-8",
    )
    (OUT / "ready.json").write_text(json.dumps({
        "windows": int(len(meta)),
        "test_positive_groups": test_pos,
        "underpowered": under,
        "g_seconds": G_SECONDS,
    }), encoding="utf-8")
    print(count_frame.to_string(index=False))
    print("test_positive_groups", test_pos, "underpowered", under, flush=True)


if __name__ == "__main__":
    main()
