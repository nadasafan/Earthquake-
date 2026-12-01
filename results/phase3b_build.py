"""Build the Phase 3b station-matched windows. Rules are results/analysis_plan.md,
commit ecdfb4dada70c13589967a1196cebcf39ad806b0. Does not train a TCN.
"""
import json
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import UTCDateTime, read
from obspy.geodetics import gps2dist_azimuth, kilometers2degrees
from obspy.signal.trigger import classic_sta_lta, trigger_onset
from obspy.taup import TauPyModel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(r"D:\SEEPS")
OUT = ROOT / "results"
SEG = ROOT / "continuous" / "phase3b"
SEG.mkdir(parents=True, exist_ok=True)
PLAN = "ecdfb4dada70c13589967a1196cebcf39ad806b0"

T0 = pd.Timestamp("2023-01-01", tz="UTC")
T1 = pd.Timestamp("2025-01-01", tz="UTC")
MAG = 3.0
CAP_KM = 400.0
SR = 100
NSTA, NLTA, TRIG_ON, TRIG_OFF = 500, 10000, 1.5, 0.5
STATIONS = [
    ("QZ", "TLG"), ("QZ", "BTLS"), ("QZ", "SHLS"),
    ("KC", "TARG"), ("KR", "JNKS"), ("KR", "ARLS"), ("KR", "BAET"),
]
SEED = 0
N_BOOT = 1000


def log(msg):
    print(msg, flush=True)


def load_emsc():
    df = pd.read_csv(OUT / "phase0_emsc_m15_wide.txt", sep="|")
    df.columns = [str(c).lstrip("#") for c in df.columns]
    df["origin"] = pd.to_datetime(df["Time"], utc=True, format="mixed")
    df["mag"] = pd.to_numeric(df["Magnitude"], errors="coerce")
    df["lat"] = pd.to_numeric(df["Latitude"], errors="coerce")
    df["lon"] = pd.to_numeric(df["Longitude"], errors="coerce")
    df["depth_km"] = pd.to_numeric(df["Depth/km"], errors="coerce")
    df["event_id"] = df["EventID"].astype(str)
    df = df.dropna(subset=["origin", "mag", "lat", "lon"]).copy()
    df = df[(df.origin >= T0) & (df.origin < T1)].copy()
    return df.reset_index(drop=True)


def load_coords():
    meta = pd.read_csv(OUT / "phase0_station_metadata.csv")
    out = {}
    for net, sta in STATIONS:
        hit = meta[(meta.network == net) & (meta.station == sta)]
        if len(hit) != 1:
            raise RuntimeError(f"missing metadata {net}.{sta}")
        r = hit.iloc[0]
        out[(net, sta)] = {
            "lat": float(r.latitude), "lon": float(r.longitude),
            "start": pd.Timestamp(r.start),
            "end": pd.Timestamp(r.end) if pd.notna(r.end) and str(r.end) not in ("None", "") else pd.Timestamp("2100-01-01", tz="UTC"),
        }
        if out[(net, sta)]["start"].tzinfo is None:
            out[(net, sta)]["start"] = out[(net, sta)]["start"].tz_localize("UTC")
        if out[(net, sta)]["end"].tzinfo is None:
            out[(net, sta)]["end"] = out[(net, sta)]["end"].tz_localize("UTC")
    return out


def first_p(model, cache, depth, deg):
    key = (round(float(depth), 1), round(float(deg), 2))
    if key not in cache:
        try:
            arr = model.get_travel_times(
                source_depth_in_km=max(float(depth), 0.0),
                distance_in_degree=float(deg),
                phase_list=["p", "P", "Pn", "Pg", "Pdiff"],
            )
            cache[key] = (float(min(arr, key=lambda a: a.time).time), str(min(arr, key=lambda a: a.time).name)) if arr else (None, None)
        except Exception:
            cache[key] = (None, None)
    return cache[key]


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


def build_pairs():
    dest = OUT / "phase3b_pairs.csv"
    if dest.exists():
        df = pd.read_csv(dest)
        if "plan_commit" in df.columns and str(df.plan_commit.iloc[0]) == PLAN:
            log(f"pairs cache {len(df)}")
            return df
    travel_cache = OUT / "phase3b_travel_cache.csv"
    if travel_cache.exists():
        geo = pd.read_csv(travel_cache)
        geo["origin"] = as_utc(geo["origin"])
        geo["t_p"] = as_utc(geo["t_p"])
        log(f"travel cache {len(geo)}")
    else:
        emsc = load_emsc()
        coords = load_coords()
        model = TauPyModel(model="iasp91")
        cache = {}
        log(f"catalogue rows in window {len(emsc)}")
        rows = []
        t_start = time.perf_counter()
        for rec in emsc.itertuples(index=False):
            if not np.isfinite(rec.depth_km) or rec.depth_km < 0:
                continue
            for (net, sta), co in coords.items():
                if not (co["start"] <= rec.origin < co["end"]):
                    continue
                dist_m, _, _ = gps2dist_azimuth(float(rec.lat), float(rec.lon), co["lat"], co["lon"])
                dist_km = dist_m / 1000.0
                deg = kilometers2degrees(dist_km)
                travel, phase = first_p(model, cache, rec.depth_km, deg)
                if travel is None:
                    continue
                rows.append({
                    "event_id": rec.event_id, "origin": rec.origin.isoformat(),
                    "mag": float(rec.mag), "eq_lat": float(rec.lat), "eq_lon": float(rec.lon),
                    "depth_km": float(rec.depth_km), "network": net, "station": sta,
                    "distance_km": dist_km, "travel_s": travel, "phase": phase,
                })
        geo = pd.DataFrame(rows)
        geo["origin"] = pd.to_datetime(geo["origin"], utc=True, format="ISO8601")
        geo["t_p"] = geo["origin"] + pd.to_timedelta(geo["travel_s"], unit="s")
        log(f"travel times {len(geo)} in {(time.perf_counter()-t_start)/60:.1f} min, cache {len(cache)}")
        geo.to_csv(travel_cache, index=False)

    geo[["event_id", "network", "station", "t_p", "distance_km"]].to_csv(
        OUT / "phase3b_all_arrivals.csv", index=False
    )
    primary = geo[(geo.mag >= MAG) & (geo.distance_km <= CAP_KM)].copy()
    primary["catalogue_excluded"] = False
    # Catalogue exclusion: another event's arrival in [t_p - 10 min, t_p).
    for (net, sta), g in primary.groupby(["network", "station"]):
        pool = geo[(geo.network == net) & (geo.station == sta)].sort_values("t_p")
        tp = pool.t_p.map(lambda t: int(pd.Timestamp(t).value)).to_numpy()
        eid = pool.event_id.to_numpy()
        flags = []
        for rec in g.itertuples(index=False):
            lo = int((rec.t_p - pd.Timedelta(minutes=10)).value)
            hi = int(rec.t_p.value)
            i0 = np.searchsorted(tp, lo, side="left")
            i1 = np.searchsorted(tp, hi, side="left")
            flags.append(any(e != rec.event_id for e in eid[i0:i1]))
        primary.loc[g.index, "catalogue_excluded"] = flags
    kept = primary[~primary.catalogue_excluded].copy()
    log(f"primary pairs {len(primary)} catalogue-excluded {int(primary.catalogue_excluded.sum())} kept {len(kept)}")

    # Groups on kept events.
    events = kept.groupby("event_id").origin.min().sort_values()
    uf = UF(list(events.index))
    ids = events.index.to_numpy()
    ts = events.map(lambda t: int(pd.Timestamp(t).value)).to_numpy()
    for i in range(len(ids)):
        j = i + 1
        while j < len(ids) and (ts[j] - ts[i]) <= 30 * 60 * 1_000_000_000:
            uf.union(ids[i], ids[j])
            j += 1
    # Segment overlap at the same station: requested intervals.
    kept["req_start"] = kept["origin"] - pd.Timedelta(minutes=75)
    kept["req_end"] = kept[["origin", "t_p"]].apply(
        lambda r: max(r.origin + pd.Timedelta(minutes=5), r.t_p + pd.Timedelta(seconds=60)), axis=1
    )
    for (net, sta), g in kept.groupby(["network", "station"]):
        gg = g.sort_values("req_start")
        recs = list(gg.itertuples(index=False))
        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                if recs[j].req_start >= recs[i].req_end:
                    break
                uf.union(recs[i].event_id, recs[j].event_id)
    kept["group_id"] = [uf.find(e) for e in kept.event_id]
    # Compact group ids in time order
    order = kept.groupby("group_id").origin.min().sort_values()
    rename = {g: f"G{i:04d}" for i, g in enumerate(order.index)}
    kept["group_id"] = kept.group_id.map(rename)
    kept["plan_commit"] = PLAN
    kept["pair_id"] = kept.event_id + "_" + kept.network + "." + kept.station
    # Chronological split on these groups, then embargo.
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
    kept["split"] = [ "embargo" if g in embargo else split_of[g] for g in kept.group_id ]
    kept["stratum_m4"] = kept.mag >= 4.0
    log(f"groups {n} embargo {len(embargo)} splits {kept.groupby('split').group_id.nunique().to_dict()}")
    kept.to_csv(dest, index=False)
    primary.loc[primary.catalogue_excluded, ["event_id", "network", "station", "mag", "distance_km"]].assign(
        reason="other_arrival_within_10min_before_window_end"
    ).to_csv(OUT / "phase3b_catalogue_excluded.csv", index=False)
    return kept


def pair_path(row):
    return SEG / f"{row.network}.{row.station}_{row.event_id}.mseed"


def fetch(url, dest, timeout=180):
    last = "not_tried"
    for wait in (0, 2, 8, 30):
        if wait:
            time.sleep(wait)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SEEPS-phase3b/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                blob = r.read()
            dest.write_bytes(blob)
            read(str(dest))
            return "ok", len(blob)
        except urllib.error.HTTPError as e:
            last = f"http_{e.code}"
            if e.code in (204, 400, 404):
                return last, 0
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
    return last, 0


def cover_request(url_start, url_end, dest):
    if dest.exists() and dest.stat().st_size > 200:
        try:
            read(str(dest))
            return "cached", dest.stat().st_size
        except Exception:
            dest.unlink(missing_ok=True)
    q = urllib.parse.urlencode({
        "network": dest.name.split(".")[0],
        "station": dest.name.split(".")[1].split("_")[0],
        "location": "*",
        "channel": "HHZ",
        "starttime": url_start,
        "endtime": url_end,
        "nodata": "404",
    })
    # network/station are taken from the filename only when the caller passes them.
    return None


def download_pairs(pairs):
    log_path = OUT / "phase3b_download_log.csv"
    rows = []
    done = {}
    if log_path.exists():
        prev = pd.read_csv(log_path)
        rows = prev.to_dict("records")
        done = {r["pair_id"]: r["status"] for r in rows}
    n_ok = sum(1 for s in done.values() if s in ("ok", "cached"))
    fails = 0
    finished = {"ok", "cached", "http_204", "http_400", "http_404"}
    new_n = 0
    for i, rec in enumerate(pairs.itertuples(index=False), start=1):
        if done.get(rec.pair_id) in finished:
            continue
        dest = pair_path(rec)
        start = pd.Timestamp(rec.req_start)
        end = pd.Timestamp(rec.req_end)
        if start.tzinfo is None:
            start = start.tz_localize("UTC")
        if end.tzinfo is None:
            end = end.tz_localize("UTC")
        status, nbytes = "skip", 0
        if dest.exists() and dest.stat().st_size > 200:
            try:
                read(str(dest))
                status, nbytes = "cached", dest.stat().st_size
            except Exception:
                dest.unlink(missing_ok=True)
        if status != "cached":
            q = urllib.parse.urlencode({
                "network": rec.network, "station": rec.station, "location": "*",
                "channel": "HHZ",
                "starttime": start.strftime("%Y-%m-%dT%H:%M:%S"),
                "endtime": end.strftime("%Y-%m-%dT%H:%M:%S"),
                "nodata": "404",
            })
            url = "https://service.iris.edu/fdsnws/dataselect/1/query?" + q
            status, nbytes = fetch(url, dest)
        rows.append({"pair_id": rec.pair_id, "status": status, "bytes": nbytes, "path": str(dest)})
        done[rec.pair_id] = status
        new_n += 1
        if status in ("ok", "cached"):
            n_ok += 1
            fails = 0
        elif status in ("http_204", "http_400", "http_404"):
            pass
        else:
            fails += 1
        if new_n % 25 == 0 or i == len(pairs):
            log(f"download {i}/{len(pairs)} ok {n_ok} last {rec.station} {status}")
            pd.DataFrame(rows).to_csv(log_path, index=False)
        if fails >= 8 and n_ok == 0:
            pd.DataFrame(rows).to_csv(log_path, index=False)
            raise RuntimeError("first downloads all failed; stopping")
    pd.DataFrame(rows).to_csv(log_path, index=False)
    log(f"download done ok {n_ok} of {len(pairs)}")
    return pd.read_csv(log_path)


def trace_of(path):
    st = read(str(path))
    st.merge(method=1, fill_value=None)
    if len(st) != 1:
        return None
    tr = st[0]
    if abs(float(tr.stats.sampling_rate) - SR) > 0.01:
        return None
    if np.ma.is_masked(tr.data):
        return None
    return tr


def window_samples(tr, t_start):
    """30 s starting at t_start. Returns None if the file does not cover it."""
    i0 = int(round((UTCDateTime(pd.Timestamp(t_start).to_pydatetime()) - tr.stats.starttime) * SR))
    i1 = i0 + 30 * SR
    if i0 < 0 or i1 > tr.stats.npts:
        return None
    return np.asarray(tr.data[i0:i1], dtype=np.float64)


def triggers(tr):
    x = np.asarray(tr.data, dtype=np.float64)
    if len(x) < NLTA + NSTA:
        return []
    cft = classic_sta_lta(x, NSTA, NLTA)
    on = trigger_onset(cft, TRIG_ON, TRIG_OFF)
    t0 = pd.Timestamp(tr.stats.starttime.datetime, tz="UTC")
    return [t0 + pd.Timedelta(seconds=float(a[0]) / SR) for a in on]


def as_utc(series):
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, utc=True)
    return pd.to_datetime(series, utc=True, format="ISO8601")


def in_interval(times, lo, hi):
    if not times:
        return False
    lo_n = int(pd.Timestamp(lo).tz_convert("UTC").value)
    hi_n = int(pd.Timestamp(hi).tz_convert("UTC").value)
    return any(lo_n <= int(pd.Timestamp(t).tz_convert("UTC").value) < hi_n for t in times)


def build_windows(pairs, dlog):
    status = dict(zip(dlog.pair_id, dlog.status))
    # Arrivals at each station for negative-window catalogue checks, from all pairs' travel table
    # Reuse phase3b geometry stored on the kept pairs only is not enough: a small event can
    # contaminate a negative. Reload the full travel table if present, else the kept pairs.
    geo_path = OUT / "phase3b_all_arrivals.csv"
    if geo_path.exists():
        geo = pd.read_csv(geo_path)
        geo["t_p"] = as_utc(geo["t_p"])
    else:
        geo = None
    win_rows = []
    loss = []
    n = 0
    for rec in pairs.itertuples(index=False):
        n += 1
        stt = status.get(rec.pair_id, "missing")
        if stt not in ("ok", "cached"):
            loss.append({"pair_id": rec.pair_id, "reason": f"download_{stt}"})
            continue
        tr = trace_of(pair_path(rec))
        if tr is None:
            loss.append({"pair_id": rec.pair_id, "reason": "unreadable_or_bad_rate"})
            continue
        trig = triggers(tr)
        t_p = pd.Timestamp(rec.t_p)
        if t_p.tzinfo is None:
            t_p = t_p.tz_localize("UTC")
        origin = pd.Timestamp(rec.origin)
        if origin.tzinfo is None:
            origin = origin.tz_localize("UTC")
        if in_interval(trig, t_p - pd.Timedelta(minutes=10), t_p):
            loss.append({"pair_id": rec.pair_id, "reason": "stalta_in_10min_before_window_end"})
            continue
        pos = window_samples(tr, t_p - pd.Timedelta(seconds=30))
        if pos is None:
            loss.append({"pair_id": rec.pair_id, "reason": "positive_window_not_in_file"})
            continue
        rms = float(np.sqrt(np.mean(pos * pos)))
        base = {
            "pair_id": rec.pair_id, "event_id": rec.event_id, "group_id": rec.group_id,
            "network": rec.network, "station": rec.station, "split": rec.split,
            "mag": rec.mag, "stratum_m4": int(rec.stratum_m4), "distance_km": rec.distance_km,
        }
        win_rows.append({**base, "kind": "pos_g0", "label": 1,
                         "t_start": (t_p - pd.Timedelta(seconds=30)).isoformat(),
                         "rms": rms, "log_rms": float(np.log(max(rms, 1e-12)))})
        for g in (10, 30, 60):
            ts = t_p - pd.Timedelta(seconds=g + 30)
            w = window_samples(tr, ts)
            if w is None:
                continue
            r = float(np.sqrt(np.mean(w * w)))
            win_rows.append({**base, "kind": f"pos_g{g}", "label": 1,
                             "t_start": ts.isoformat(), "rms": r,
                             "log_rms": float(np.log(max(r, 1e-12)))})
        # Same-segment negatives. Catalogue screen uses arrivals of other events at this
        # station that we already computed; stored later if geo is None we screen only STA/LTA
        # and a second pass fills catalogue. geo is built below on first need from pairs file's
        # sibling. Here we screen STA/LTA always, and catalogue if geo is loaded.
        neg_lo = origin - pd.Timedelta(minutes=70)
        for k in range(100):
            ts = neg_lo + pd.Timedelta(seconds=30 * k)
            te = ts + pd.Timedelta(seconds=30)
            if te > origin - pd.Timedelta(minutes=20):
                break
            if in_interval(trig, ts - pd.Timedelta(minutes=5), te + pd.Timedelta(minutes=5)):
                continue
            w = window_samples(tr, ts)
            if w is None:
                continue
            r = float(np.sqrt(np.mean(w * w)))
            win_rows.append({**base, "kind": "neg_segment", "label": 0,
                             "t_start": ts.isoformat(), "rms": r,
                             "log_rms": float(np.log(max(r, 1e-12)))})
        if n % 50 == 0:
            log(f"windows {n}/{len(pairs)} kept_pos {sum(w['kind']=='pos_g0' for w in win_rows)}")
    pd.DataFrame(loss).to_csv(OUT / "phase3b_pair_losses.csv", index=False)
    wins = pd.DataFrame(win_rows)
    wins.to_csv(OUT / "phase3b_windows_raw.csv", index=False)
    log(f"raw windows {len(wins)} losses {len(loss)}")
    return wins


def screen_negative_catalogue(wins):
    """Drop same-segment negatives with another event's arrival in [start-10 min, end+5 min)."""
    geo = pd.read_csv(OUT / "phase3b_all_arrivals.csv")
    geo["t_p"] = as_utc(geo["t_p"])
    keep = np.ones(len(wins), dtype=bool)
    dropped = 0
    wins = wins.reset_index(drop=True)
    neg = wins.kind == "neg_segment"
    for (net, sta), g in wins[neg].groupby(["network", "station"]):
        pool = geo[(geo.network == net) & (geo.station == sta)].sort_values("t_p")
        tp = pool.t_p.map(lambda t: int(pd.Timestamp(t).value)).to_numpy()
        eid = pool.event_id.to_numpy()
        for i, rec in g.iterrows():
            ts = pd.Timestamp(rec.t_start)
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            lo = int((ts - pd.Timedelta(minutes=10)).value)
            hi = int((ts + pd.Timedelta(seconds=30) + pd.Timedelta(minutes=5)).value)
            i0 = int(np.searchsorted(tp, lo, side="left"))
            i1 = int(np.searchsorted(tp, hi, side="left"))
            if any(e != rec.event_id for e in eid[i0:i1]):
                keep[i] = False
                dropped += 1
    out = wins.loc[keep].copy()
    log(f"negatives dropped for a nearby arrival {dropped}")
    out.to_csv(OUT / "phase3b_windows.csv", index=False)
    return out


def write_all_arrivals():
    """Every event-station arrival already computed lives only inside build_pairs' local frame.
    Recompute the compact arrival table once and cache it. Uses the same travel-time cache.
    """
    dest = OUT / "phase3b_all_arrivals.csv"
    if dest.exists() and dest.stat().st_size > 0:
        log("arrivals cache present")
        return
    emsc = load_emsc()
    coords = load_coords()
    model = TauPyModel(model="iasp91")
    cache = {}
    rows = []
    for rec in emsc.itertuples(index=False):
        if not np.isfinite(rec.depth_km) or rec.depth_km < 0:
            continue
        for (net, sta), co in coords.items():
            if not (co["start"] <= rec.origin < co["end"]):
                continue
            dist_m, _, _ = gps2dist_azimuth(float(rec.lat), float(rec.lon), co["lat"], co["lon"])
            dist_km = dist_m / 1000.0
            if dist_km > 800:
                continue
            travel, phase = first_p(model, cache, rec.depth_km, kilometers2degrees(dist_km))
            if travel is None:
                continue
            rows.append({
                "event_id": rec.event_id, "network": net, "station": sta,
                "t_p": (rec.origin + pd.Timedelta(seconds=float(travel))).isoformat(),
                "distance_km": dist_km,
            })
    pd.DataFrame(rows).to_csv(dest, index=False)
    log(f"arrivals {len(rows)}")


def download_day_offsets(wins):
    pos = wins[wins.kind == "pos_g0"]
    log_path = OUT / "phase3b_day_offset_log.csv"
    rows = []
    win_rows = []
    n_ok = 0
    for i, rec in enumerate(pos.itertuples(index=False), start=1):
        t_pos = pd.Timestamp(rec.t_start)
        if t_pos.tzinfo is None:
            t_pos = t_pos.tz_localize("UTC")
        for off, name in ((-2, "neg_day_m2"), (-1, "neg_day_m1"), (1, "neg_day_p1"), (2, "neg_day_p2")):
            ts = t_pos + pd.Timedelta(days=off)
            dest = SEG / f"{rec.network}.{rec.station}_{rec.event_id}_d{off:+d}.mseed"
            if dest.exists() and dest.stat().st_size > 100:
                try:
                    tr_cached = trace_of(dest)
                    if tr_cached is not None and window_samples(tr_cached, ts) is not None:
                        status, nbytes = "cached", dest.stat().st_size
                    else:
                        dest.unlink(missing_ok=True)
                        status = "retry"
                except Exception:
                    dest.unlink(missing_ok=True)
                    status = "retry"
            else:
                status = "retry"
            if status == "retry":
                # Two seconds of pad on each side. The requested clock second can
                # start before the fractional window, and a bare 30 s file then
                # ends before the window does. The cut itself stays 30 s.
                q = urllib.parse.urlencode({
                    "network": rec.network, "station": rec.station, "location": "*",
                    "channel": "HHZ",
                    "starttime": (ts - pd.Timedelta(seconds=2)).strftime("%Y-%m-%dT%H:%M:%S"),
                    "endtime": (ts + pd.Timedelta(seconds=32)).strftime("%Y-%m-%dT%H:%M:%S"),
                    "nodata": "404",
                })
                status, nbytes = fetch("https://service.iris.edu/fdsnws/dataselect/1/query?" + q, dest, timeout=60)
            rows.append({"pair_id": rec.pair_id, "offset_days": off, "status": status, "bytes": nbytes})
            if status not in ("ok", "cached"):
                continue
            tr = trace_of(dest)
            if tr is None:
                continue
            w = window_samples(tr, ts)
            if w is None:
                continue
            # Catalogue screen is applied in screen_day_offsets.
            r = float(np.sqrt(np.mean(np.asarray(w) * np.asarray(w))))
            win_rows.append({
                "pair_id": rec.pair_id, "event_id": rec.event_id, "group_id": rec.group_id,
                "network": rec.network, "station": rec.station, "split": rec.split,
                "mag": rec.mag, "stratum_m4": rec.stratum_m4, "distance_km": rec.distance_km,
                "kind": name, "label": 0, "t_start": ts.isoformat(),
                "rms": r, "log_rms": float(np.log(max(r, 1e-12))),
            })
            n_ok += 1
        if i % 50 == 0:
            log(f"day-offset positives {i}/{len(pos)} windows {n_ok}")
            pd.DataFrame(rows).to_csv(log_path, index=False)
    pd.DataFrame(rows).to_csv(log_path, index=False)
    extra = pd.DataFrame(win_rows)
    extra.to_csv(OUT / "phase3b_day_offset_windows_raw.csv", index=False)
    log(f"day-offset raw windows {len(extra)}")
    return extra


def screen_day_offsets(extra):
    if extra is None or len(extra) == 0:
        return extra
    geo = pd.read_csv(OUT / "phase3b_all_arrivals.csv")
    geo["t_p"] = as_utc(geo["t_p"])
    keep = []
    dropped = 0
    for i, rec in extra.iterrows():
        ts = pd.Timestamp(rec.t_start)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        te = ts + pd.Timedelta(seconds=30)
        lo, hi = ts - pd.Timedelta(minutes=30), te + pd.Timedelta(minutes=30)
        pool = geo[(geo.network == rec.network) & (geo.station == rec.station)]
        hit = pool[(pool.t_p >= lo) & (pool.t_p < hi)]
        if len(hit):
            dropped += 1
            continue
        keep.append(i)
    out = extra.loc[keep].copy()
    log(f"day-offset dropped for a nearby arrival {dropped} kept {len(out)}")
    return out


def auc(y, s):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    if len(y) < 2 or len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def boot(y, s, groups, n=N_BOOT):
    point = auc(y, s)
    rng = np.random.default_rng(SEED)
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in uniq}
    draws = []
    for _ in range(n):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        take = np.concatenate([idx[g] for g in chosen])
        draws.append(auc(y[take], s[take]))
    draws = np.array([d for d in draws if d is not None], dtype=float)
    if len(draws) == 0:
        return point, None, None
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi)


def onehot(stations, cols):
    m = np.zeros((len(stations), len(cols)))
    eye = {s: i for i, s in enumerate(cols)}
    for i, s in enumerate(stations):
        j = eye.get(s)
        if j is not None:
            m[i, j] = 1.0
    return m


def baselines(wins, tag):
    train = wins[wins.split == "train"]
    test = wins[wins.split == "test"]
    rows = []
    if len(train) == 0 or len(test) == 0 or train.label.nunique() < 2 or test.label.nunique() < 2:
        log(f"baselines {tag} skipped, train {len(train)} test {len(test)}")
        return rows
    ytr = train.label.to_numpy()
    yte = test.label.to_numpy()
    gte = test.group_id.to_numpy()
    cols = sorted(train.station.unique())
    specs = {
        "station_onehot": (onehot(train.station, cols), onehot(test.station, cols)),
        "log_rms": (train.log_rms.to_numpy().reshape(-1, 1), test.log_rms.to_numpy().reshape(-1, 1)),
    }
    tstamp = as_utc(test.t_start)
    ttr = as_utc(train.t_start)
    hour_tr = np.column_stack([
        np.sin(2 * np.pi * (ttr.dt.hour + ttr.dt.minute / 60) / 24),
        np.cos(2 * np.pi * (ttr.dt.hour + ttr.dt.minute / 60) / 24),
    ])
    hour_te = np.column_stack([
        np.sin(2 * np.pi * (tstamp.dt.hour + tstamp.dt.minute / 60) / 24),
        np.cos(2 * np.pi * (tstamp.dt.hour + tstamp.dt.minute / 60) / 24),
    ])
    specs["hour_of_day"] = (hour_tr, hour_te)
    dow_tr = np.eye(7)[ttr.dt.dayofweek.to_numpy()]
    dow_te = np.eye(7)[tstamp.dt.dayofweek.to_numpy()]
    specs["day_of_week"] = (dow_tr, dow_te)
    for name, (xa, xb) in specs.items():
        clf = LogisticRegression(max_iter=500, random_state=SEED)
        clf.fit(xa, ytr)
        score = clf.decision_function(xb)
        point, lo, hi = boot(yte, score, gte)
        rows.append({"set": tag, "model": name, "auc": point, "boot_p2.5": lo, "boot_p97.5": hi,
                     "n_test_windows": int(len(test)), "n_test_groups": int(test.group_id.nunique()),
                     "n_test_pos": int(yte.sum()), "ci_covers_0.5": bool(lo is not None and lo <= 0.5 <= hi)})
        log(f"  {tag} {name} {point}")
    return rows


def power(wins):
    from scipy.stats import norm
    test = wins[wins.split == "test"]
    if test.group_id.nunique() < 2 or test.label.nunique() < 2:
        return []
    y = test.label.to_numpy()
    groups = test.group_id.to_numpy()
    rows = []
    rng = np.random.default_rng(SEED)
    for target in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
        delta = np.sqrt(2) * float(norm.ppf(target))
        hit = 0
        used = 0
        for _ in range(200):
            score = rng.normal(loc=np.where(y == 1, delta, 0.0), scale=1.0)
            # 400-draw bootstrap, fresh rng stream
            point, lo, hi = boot_power(y, score, groups, rng)
            if lo is None:
                continue
            used += 1
            if lo > 0.5:
                hit += 1
        rows.append({"target_auc": target, "n_sim_used": used, "power_ci_above_0.5": hit / used if used else None,
                     "n_test_groups": int(test.group_id.nunique()), "n_test_windows": int(len(test))})
        log(f"power {target} {rows[-1]['power_ci_above_0.5']}")
    return rows


def boot_power(y, s, groups, rng, n=400):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in uniq}
    draws = []
    for _ in range(n):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        take = np.concatenate([idx[g] for g in chosen])
        draws.append(auc(y[take], s[take]))
    draws = np.array([d for d in draws if d is not None], dtype=float)
    if len(draws) == 0:
        return None, None, None
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(np.median(draws)), float(lo), float(hi)


def rms_match_weights(test):
    """Weights that match the negative log-RMS histogram to the positives.

    Ten quantile bins within each station and calendar month. A positive in a
    bin with no negative gets weight 0. Negatives outside a positive bin, and
    windows in a station-month that has only one class, stay at weight 0 so
    they do not enter the matched comparison.
    """
    t = as_utc(test.t_start)
    month = t.dt.strftime("%Y-%m")
    frame = test.reset_index(drop=True)
    frame["month"] = month.to_numpy()
    w = np.zeros(len(frame))
    covered = 0
    pos_n = int((frame.label == 1).sum())
    for _, g in frame.groupby(["station", "month"]):
        pos_i = g.index[g.label == 1].to_numpy()
        neg_i = g.index[g.label == 0].to_numpy()
        if len(pos_i) == 0 or len(neg_i) == 0:
            continue
        edges = np.quantile(frame.loc[pos_i, "log_rms"].to_numpy(), np.linspace(0, 1, 11))
        for k in range(1, len(edges)):
            if edges[k] <= edges[k - 1]:
                edges[k] = np.nextafter(edges[k - 1], np.inf)
        edges[0], edges[-1] = -np.inf, np.inf
        bp = np.digitize(frame.loc[pos_i, "log_rms"].to_numpy(), edges[1:-1])
        bn = np.digitize(frame.loc[neg_i, "log_rms"].to_numpy(), edges[1:-1])
        for b in range(10):
            ip = pos_i[bp == b]
            inn = neg_i[bn == b]
            if len(ip) == 0:
                continue
            if len(inn) == 0:
                continue
            w[ip] = 1.0
            w[inn] = len(ip) / len(inn)
            covered += len(ip)
    return frame, w, covered / max(pos_n, 1)


def rms_matched_auc(wins):
    """Evaluation weights on the test split only. Not a trained parameter."""
    test = wins[wins.split == "test"].copy()
    if len(test) == 0 or test.label.nunique() < 2:
        return None
    frame, w, frac = rms_match_weights(test)
    y = frame.label.to_numpy()
    s = frame.log_rms.to_numpy()
    if np.sum(w[y == 1]) <= 0 or np.sum(w[y == 0]) <= 0:
        return {"auc_reweighted": None, "frac_pos_covered": 0.0, "n_test": int(len(frame))}
    point = float(roc_auc_score(y, s, sample_weight=w))
    rng = np.random.default_rng(SEED)
    groups = frame.group_id.to_numpy()
    uniq = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in uniq}
    draws = []
    for _ in range(1000):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        take = np.concatenate([idx[g] for g in chosen])
        if w[take].sum() <= 0 or len(np.unique(y[take])) < 2:
            continue
        draws.append(roc_auc_score(y[take], s[take], sample_weight=w[take]))
    draws = np.asarray(draws, dtype=float)
    lo, hi = (None, None) if len(draws) == 0 else np.percentile(draws, [2.5, 97.5])
    return {
        "auc_reweighted": point,
        "boot_p2.5": None if lo is None else float(lo),
        "boot_p97.5": None if hi is None else float(hi),
        "ci_covers_0.5": bool(lo is not None and lo <= 0.5 <= hi),
        "frac_pos_covered": frac,
        "n_test": int(len(frame)),
    }


def _j(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def finish(pairs, both):
    both.to_csv(OUT / "phase3b_windows.csv", index=False)
    primary = both[both.kind.isin(["pos_g0", "neg_segment"])].copy()
    day = both[both.kind.isin(["pos_g0", "neg_day_m2", "neg_day_m1", "neg_day_p1", "neg_day_p2"])].copy()
    base_rows = baselines(primary, "same_segment") + baselines(day, "day_offset")
    pd.DataFrame(base_rows).to_csv(OUT / "phase3b_baseline_auc.csv", index=False)
    pow_rows = power(primary)
    pd.DataFrame(pow_rows).to_csv(OUT / "phase3b_power.csv", index=False)
    matched = rms_matched_auc(primary)
    (OUT / "phase3b_rms_matched.json").write_text(json.dumps(matched, indent=2, default=_j), encoding="utf-8")
    summary = {
        "plan_commit": PLAN,
        "n_pairs_downloaded_attempted": int(len(pairs)),
        "n_groups": int(pairs.group_id.nunique()),
        "windows_by_kind": both.kind.value_counts().to_dict(),
        "groups_by_split": pairs.groupby("split").group_id.nunique().to_dict(),
        "pairs_by_station": pairs.groupby("station").size().to_dict(),
        "primary_windows_by_split": primary.groupby("split").size().to_dict() if len(primary) else {},
        "primary_pos_by_split": primary[primary.label == 1].groupby("split").size().to_dict() if len(primary) else {},
        "test_groups_with_windows": int(primary.loc[primary.split == "test", "group_id"].nunique()) if len(primary) else 0,
        "m4_pairs": int(pairs.stratum_m4.sum()),
        "rms_matched": matched,
    }
    (OUT / "phase3b_summary.json").write_text(json.dumps(summary, indent=2, default=_j), encoding="utf-8")
    log("SUMMARY " + json.dumps(summary, default=_j))


def main():
    win_path = OUT / "phase3b_windows.csv"
    if win_path.exists() and not (OUT / "phase3b_summary.json").exists():
        kinds = set(pd.read_csv(win_path, usecols=["kind"])["kind"].unique())
        if {"pos_g0", "neg_segment", "neg_day_m2"} <= kinds:
            log("resuming from saved windows")
            both = pd.read_csv(win_path)
            pairs = pd.read_csv(OUT / "phase3b_pairs.csv")
            finish(pairs, both)
            return
    pairs = build_pairs()
    if not (OUT / "phase3b_all_arrivals.csv").exists():
        write_all_arrivals()
    # req_start may be a string after cache reload
    pairs["origin"] = as_utc(pairs["origin"])
    pairs["t_p"] = as_utc(pairs["t_p"])
    pairs["req_start"] = as_utc(pairs["req_start"])
    pairs["req_end"] = as_utc(pairs["req_end"])
    dlog = download_pairs(pairs)
    wins = build_windows(pairs, dlog)
    wins = screen_negative_catalogue(wins)
    extra = download_day_offsets(wins)
    extra = screen_day_offsets(extra)
    if extra is not None and len(extra):
        both = pd.concat([wins, extra], ignore_index=True)
    else:
        both = wins
    finish(pairs, both)


if __name__ == "__main__":
    main()
