"""Choose regions by catalogue pair counts. No waveform requests.

Selection rule, fixed before the counts are read:
- Three candidate regions, each a different tectonic setting from northern Tien Shan.
  IRIS/EarthScope station service is queried for 100 Hz HHZ in 2023-2024.
  Networks with that channel are used: AZ (Anza, southern California, transform),
  C1 (northern Chile, subduction), KO (Turkey, Anatolian faults).
  CI, CX and AK are not candidates: CI.PAS HHZ on this service ends in 2006,
  CX returns no stations, and AK has only three 100 Hz HHZ stations.
- Stations are up to seven IRIS channels with sample rate at least 99 Hz (HHZ,
  else BHZ), operating in the period, spread by farthest-point sampling.
- Catalogue is USGS, minimum magnitude 1.6, type earthquake, box around the
  stations expanded by 6 degrees. Primary stratum is M >= 3 and distance <= 400 km.
- Catalogue exclusion and the 30-minute group rule are build_design with lead 0
  for this count (the same screen that produced the Kazakhstan pair count).
- A region is eligible when its chronological test has at least 30 groups after
  that catalogue exclusion.
- Period first tried: [2023-01-01, 2025-01-01). If fewer than two regions are
  eligible, the period becomes [2018-01-01, 2025-01-01) and the counts are
  recomputed. Eligible regions are locked. A region under 30 test groups is dropped.
"""
import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from obspy.geodetics import gps2dist_azimuth, kilometers2degrees
from obspy.taup import TauPyModel

import phase3b_region as reg

ROOT = Path(r"D:\SEEPS")
OUT = ROOT / "results"
CAT_DIR = OUT / "region_catalogues"
CAT_DIR.mkdir(parents=True, exist_ok=True)
UA = "SEEPS-phase3b/1.0"

REGIONS = [
    {
        "name": "anza_california",
        "tectonic": "transform",
        "network": "AZ",
        "channel": "HHZ",
        "minlat": 32.5, "maxlat": 34.8, "minlon": -117.8, "maxlon": -115.2,
    },
    {
        "name": "northern_chile",
        "tectonic": "subduction",
        "network": "C1",
        "channel": "HHZ",
        "minlat": -30.0, "maxlat": -18.0, "minlon": -72.0, "maxlon": -68.0,
    },
    {
        "name": "turkey",
        "tectonic": "anatolian_fault",
        "network": "KO",
        "channel": "HHZ",
        "minlat": 36.0, "maxlat": 42.5, "minlon": 26.0, "maxlon": 44.0,
    },
]


def http_text(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=180) as resp:
        return resp.read().decode("utf-8", errors="replace")


def station_table(spec, t0, t1):
    params = {
        "network": spec["network"],
        "channel": spec["channel"],
        "level": "channel",
        "format": "text",
        "minlatitude": spec["minlat"],
        "maxlatitude": spec["maxlat"],
        "minlongitude": spec["minlon"],
        "maxlongitude": spec["maxlon"],
        "starttime": t0,
        "endtime": t1,
        "includerestricted": "false",
        "nodata": "404",
    }
    url = "https://service.earthscope.org/fdsnws/station/1/query?" + urllib.parse.urlencode(params)
    try:
        text = http_text(url)
    except Exception as exc:
        print(f"station query failed {spec['name']} {exc}", flush=True)
        return pd.DataFrame()
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    if not lines:
        return pd.DataFrame()
    rows = []
    for ln in lines:
        parts = ln.split("|")
        if len(parts) < 17:
            continue
        try:
            rate = float(parts[14])
        except ValueError:
            continue
        if rate < 99:
            continue
        rows.append({
            "network": parts[0],
            "station": parts[1],
            "location": parts[2],
            "channel": parts[3],
            "lat": float(parts[4]),
            "lon": float(parts[5]),
            "sample_rate": rate,
            "start": parts[15],
            "end": parts[16],
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["start"] = pd.to_datetime(df["start"], utc=True, format="ISO8601")
    df["end"] = pd.to_datetime(df["end"], utc=True, format="ISO8601", errors="coerce")
    # One channel row per station: the one covering the most of the period.
    period_start = pd.Timestamp(t0, tz="UTC")
    period_end = pd.Timestamp(t1, tz="UTC")
    df["overlap"] = (
        df["end"].fillna(period_end).clip(upper=period_end)
        - df["start"].clip(lower=period_start)
    ).dt.total_seconds()
    df = df.sort_values("overlap", ascending=False).groupby(["network", "station"], as_index=False).head(1)
    return df.reset_index(drop=True)


def farthest(df, k=7):
    if df.empty:
        return df
    if len(df) <= k:
        return df.reset_index(drop=True)
    lat = df.lat.to_numpy()
    lon = df.lon.to_numpy()
    chosen = [int(np.argmin((lat - lat.mean()) ** 2 + (lon - lon.mean()) ** 2))]
    while len(chosen) < k:
        best, best_d = None, -1.0
        for i in range(len(df)):
            if i in chosen:
                continue
            d = min((lat[i] - lat[j]) ** 2 + (lon[i] - lon[j]) ** 2 for j in chosen)
            if d > best_d:
                best, best_d = i, d
        chosen.append(best)
    return df.iloc[chosen].reset_index(drop=True)


def fetch_catalogue(spec, stations, t0, t1):
    pad = 6.0
    params = {
        "format": "csv",
        "starttime": t0,
        "endtime": t1,
        "minmagnitude": "1.6",
        "eventtype": "earthquake",
        "minlatitude": spec["minlat"] - pad,
        "maxlatitude": spec["maxlat"] + pad,
        "minlongitude": spec["minlon"] - pad,
        "maxlongitude": spec["maxlon"] + pad,
        "orderby": "time-asc",
    }
    url = "https://earthquake.usgs.gov/fdsnws/event/1/query?" + urllib.parse.urlencode(params)
    dest = CAT_DIR / f"{spec['name']}_{t0[:4]}_{t1[:4]}.csv"
    if not dest.exists():
        print(f"catalogue {spec['name']}", flush=True)
        text = http_text(url)
        dest.write_text(text, encoding="utf-8")
    df = pd.read_csv(dest)
    df = df[df["type"] == "earthquake"].copy()
    df["origin"] = pd.to_datetime(df["time"], utc=True, format="ISO8601")
    df["depth_km"] = pd.to_numeric(df["depth"], errors="coerce")
    df["mag"] = pd.to_numeric(df["mag"], errors="coerce")
    df["lat"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["lon"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["event_id"] = df["id"].astype(str)
    df = df.dropna(subset=["origin", "mag", "lat", "lon", "depth_km"])
    df = df[df.depth_km >= 0].copy()
    return df.reset_index(drop=True)


def arrivals_for(spec, stations, catalogue, t0, t1):
    cache_path = CAT_DIR / f"{spec['name']}_{t0[:4]}_{t1[:4]}_travel.csv"
    if cache_path.exists():
        geo = pd.read_csv(cache_path)
        geo["origin"] = reg.as_utc(geo["origin"])
        geo["t_p"] = reg.as_utc(geo["t_p"])
        return geo
    model = TauPyModel(model="iasp91")
    cache = {}
    rows = []
    period_start = pd.Timestamp(t0, tz="UTC")
    period_end = pd.Timestamp(t1, tz="UTC")
    stas = []
    for rec in stations.itertuples(index=False):
        end = rec.end if pd.notna(rec.end) else period_end
        stas.append((rec.network, rec.station, float(rec.lat), float(rec.lon), rec.start, end))
    n = 0
    for ev in catalogue.itertuples(index=False):
        n += 1
        for net, sta, slat, slon, start, end in stas:
            if not (start <= ev.origin < end):
                continue
            dist_m, _, _ = gps2dist_azimuth(float(ev.lat), float(ev.lon), slat, slon)
            dist_km = dist_m / 1000.0
            if dist_km > 800:
                continue
            deg = round(kilometers2degrees(dist_km), 2)
            depth = round(float(ev.depth_km), 1)
            key = (depth, deg)
            if key not in cache:
                try:
                    arr = model.get_travel_times(
                        source_depth_in_km=max(depth, 0.0),
                        distance_in_degree=float(deg),
                        phase_list=["p", "P", "Pn", "Pg", "Pdiff"],
                    )
                    cache[key] = (float(min(arr, key=lambda a: a.time).time), str(min(arr, key=lambda a: a.time).name)) if arr else (None, None)
                except Exception:
                    cache[key] = (None, None)
            travel, phase = cache[key]
            if travel is None:
                continue
            rows.append({
                "event_id": ev.event_id,
                "origin": ev.origin.isoformat(),
                "mag": float(ev.mag),
                "network": net,
                "station": sta,
                "distance_km": dist_km,
                "travel_s": travel,
                "phase": phase,
                "t_p": (ev.origin + pd.Timedelta(seconds=float(travel))).isoformat(),
            })
        if n % 2000 == 0:
            print(f"  {spec['name']} events {n} arrivals {len(rows)} cache {len(cache)}", flush=True)
    geo = pd.DataFrame(rows)
    geo.to_csv(cache_path, index=False)
    geo["origin"] = reg.as_utc(geo["origin"])
    geo["t_p"] = reg.as_utc(geo["t_p"])
    print(f"travel {spec['name']} {len(geo)}", flush=True)
    return geo


def expected_power(kept, n_sim=60, n_boot=200):
    """Power at window AUC 0.55. One positive and 10 negatives per test pair.

    If the test has more than 2,000 pairs, a seed-0 sample of 2,000 is used.
    That sample has fewer groups, so the reported power is a lower bound.
    """
    from math import sqrt
    from sklearn.metrics import roc_auc_score

    test = kept[kept.split == "test"]
    if test.group_id.nunique() < 2:
        return None, 0
    if len(test) > 2000:
        rng_s = np.random.default_rng(0)
        test = test.sample(n=2000, random_state=0)
    shift = 0.12566134685507402 * sqrt(2)
    groups = np.repeat(test.group_id.to_numpy(), 11)
    y = np.tile(np.array([1] + [0] * 10, dtype=int), len(test))
    uniq = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(n_sim):
        score = rng.normal(0.0, 1.0, size=len(y))
        score[y == 1] += shift
        draws = []
        for _b in range(n_boot):
            chosen = rng.choice(uniq, size=len(uniq), replace=True)
            take = np.concatenate([idx[g] for g in chosen])
            yy = y[take]
            if yy.min() == yy.max():
                continue
            draws.append(roc_auc_score(yy, score[take]))
        if draws and float(np.percentile(draws, 2.5)) > 0.5:
            hits += 1
    return hits / n_sim, int(test.group_id.nunique())


def summarize_region(spec, t0, t1):
    channels = station_table(spec, t0, t1)
    if channels.empty and spec["channel"] == "HHZ":
        alt = dict(spec)
        alt["channel"] = "BHZ"
        channels = station_table(alt, t0, t1)
        spec = alt
    stations = farthest(channels, 7)
    stations.to_csv(CAT_DIR / f"{spec['name']}_stations.csv", index=False)
    print(f"{spec['name']} stations {len(stations)} channel {spec.get('channel')}", flush=True)
    if stations.empty:
        return {"name": spec["name"], "eligible": False, "reason": "no 100 Hz channel"}
    catalogue = fetch_catalogue(spec, stations, t0, t1)
    geo = arrivals_for(spec, stations, catalogue, t0, t1)
    design = reg.build_design(geo, mag_floor=3.0, distance_cap_km=400.0, lead_s=0.0, group_gap_min=30.0)
    power, power_groups = expected_power(design["kept"])
    row = {
        "name": spec["name"],
        "tectonic": spec["tectonic"],
        "network": spec["network"],
        "channel": spec["channel"],
        "period_start": t0,
        "period_end": t1,
        "stations": " ".join(stations.network + "." + stations.station),
        "n_stations": int(len(stations)),
        "n_catalogue_events": int(catalogue.event_id.nunique()),
        "n_candidate_pairs": design["n_primary_pairs"],
        "n_after_catalogue_exclusion": design["n_kept_pairs"],
        "n_events_after_exclusion": design["n_kept_events"],
        "n_groups": design["n_groups"],
        "n_test_groups": design["n_test_groups"],
        "n_catalogue_excluded_pairs": design["n_catalogue_excluded"],
        "expected_power_auc_0.55": power,
        "power_uses_n_test_groups": power_groups,
        "eligible": bool(design["n_test_groups"] >= 30),
    }
    print(json.dumps(row), flush=True)
    return row


def main():
    periods = [("2023-01-01", "2025-01-01"), ("2018-01-01", "2025-01-01")]
    rows = []
    for t0, t1 in periods:
        rows = [summarize_region(dict(spec), t0, t1) for spec in REGIONS]
        n_ok = sum(1 for r in rows if r.get("eligible"))
        print(f"period {t0} eligible {n_ok}", flush=True)
        if n_ok >= 2:
            break
    pd.DataFrame(rows).to_csv(OUT / "phase3b_region_candidates.csv", index=False)
    print("SURVEY_DONE", flush=True)


if __name__ == "__main__":
    main()
