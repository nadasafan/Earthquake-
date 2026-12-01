"""Feasibility only for v6 section 3b.1.

Downloads at most CAP_SECONDS of HHZ per station from IRIS, and only to check
that dataselect returns samples. Waveforms go to D:\\SEEPS\\continuous\\feasibility_probe,
outside results/. Catalogue counts use the cached EMSC file. No model is trained.
"""
import json
import traceback
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import UTCDateTime, read
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth

ROOT = Path(r"D:\SEEPS")
OUT = ROOT / "results"
PROBE = ROOT / "continuous" / "feasibility_probe"
PROBE.mkdir(parents=True, exist_ok=True)

# This pass does not download a day. One minute per station is the cap.
CAP_SECONDS = 60
STATIONS = [
    ("QZ", "TLG"),
    ("QZ", "BTLS"),
    ("QZ", "SHLS"),
    ("KC", "TARG"),
    ("KR", "JNKS"),
    ("KR", "ARLS"),
    ("KR", "BAET"),
]
MAG_FLOORS = (2.0, 3.0, 4.0)
DIST_CAPS_KM = (200.0, 400.0, 800.0)
# Independent-event merge, fixed before looking at the counts' usefulness.
MERGE_SECONDS = 60.0
MERGE_KM = 100.0


def fetch_text(url, timeout=90):
    req = urllib.request.Request(url, headers={"User-Agent": "SEEPS-phase3b-feasibility/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read().decode("utf-8", errors="replace")


def load_emsc():
    df = pd.read_csv(OUT / "phase0_emsc_m15_wide.txt", sep="|")
    df.columns = [str(c).lstrip("#") for c in df.columns]
    df["origin"] = pd.to_datetime(df["Time"], utc=True, format="mixed")
    df["mag"] = pd.to_numeric(df["Magnitude"], errors="coerce")
    df["lat"] = pd.to_numeric(df["Latitude"], errors="coerce")
    df["lon"] = pd.to_numeric(df["Longitude"], errors="coerce")
    df["depth_km"] = pd.to_numeric(df["Depth/km"], errors="coerce")
    df = df.dropna(subset=["origin", "mag", "lat", "lon"]).copy()
    df["event_id"] = df["EventID"].astype(str)
    return df


def load_coords():
    coords = pd.read_csv(OUT / "phase0_station_metadata.csv")
    out = {}
    for net, sta in STATIONS:
        hit = coords[(coords.network == net) & (coords.station == sta)]
        if len(hit) != 1:
            raise RuntimeError(f"metadata missing for {net}.{sta}")
        out[(net, sta)] = (float(hit.iloc[0].latitude), float(hit.iloc[0].longitude))
    return out


def cluster_events(df):
    """Union-find on origin time and epicentre. Returns a cluster id per row."""
    origin = np.array([t.timestamp() for t in df["origin"]], dtype=np.float64)
    lat = df["lat"].to_numpy()
    lon = df["lon"].to_numpy()
    order = np.argsort(origin)
    parent = np.arange(len(df))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for ii, i in enumerate(order):
        ti = origin[i]
        k = ii + 1
        while k < len(order) and origin[order[k]] <= ti + MERGE_SECONDS:
            j = order[k]
            dist_m, _, _ = gps2dist_azimuth(float(lat[i]), float(lon[i]), float(lat[j]), float(lon[j]))
            if dist_m / 1000.0 <= MERGE_KM:
                union(i, j)
            k += 1
    roots = np.array([find(i) for i in range(len(df))])
    first = {}
    cid = np.empty(len(df), dtype=object)
    n = 0
    for i in order:
        r = int(roots[i])
        if r not in first:
            first[r] = f"C{n:04d}"
            n += 1
        cid[i] = first[r]
    return cid, n


def main():
    log = {
        "cap_seconds_per_station": CAP_SECONDS,
        "cap_note": "Feasibility pass. No multi-hour or full-day waveform was requested.",
        "probe_dir": str(PROBE),
    }
    inv = pd.read_csv(OUT / "phase0_windows_with_event_id.csv")
    inv["t0"] = pd.to_datetime(inv["t0"], utc=True)
    sta = pd.read_csv(OUT / "phase0_stalta_event_index.csv")
    sta["t0"] = pd.to_datetime(sta["t0"], utc=True)
    future = sta[sta.t0 >= pd.Timestamp("2024-02-15", tz="UTC")].copy()
    future_days = sorted(future.t0.dt.strftime("%Y-%m-%d").unique())
    log["future_cluster_days"] = future_days
    log["n_future_clips"] = int(len(future))
    log["n_future_clusters"] = int(future.event_id.nunique())
    log["future_t0_min"] = str(future.t0.min())
    log["future_t0_max"] = str(future.t0.max())

    # ----- IRIS availability extent and a 60 s dataselect -----
    avail_hosts = [
        "https://service.iris.edu/fdsnws/availability/1/extent",
        "https://service.earthscope.org/fdsnws/availability/1/extent",
    ]
    avail_rows = []
    for net, sta_code in STATIONS:
        for host in avail_hosts:
            url = f"{host}?network={net}&station={sta_code}&channel=HHZ&format=text&nodata=204"
            try:
                status, text = fetch_text(url)
                avail_rows.append({
                    "network": net, "station": sta_code, "host": host,
                    "http_status": status, "extent_text": text.strip()[:2000],
                })
                print("extent", net, sta_code, host, status, flush=True)
                break
            except Exception as e:
                avail_rows.append({
                    "network": net, "station": sta_code, "host": host,
                    "http_status": None, "extent_text": f"{type(e).__name__}: {e}",
                })
                print("extent FAIL", net, sta_code, host, e, flush=True)
    pd.DataFrame(avail_rows).to_csv(OUT / "phase3b_availability_extent.csv", index=False)

    # Coverage of the future-cluster days: count samples of availability, not waveforms.
    cover_rows = []
    day_start = min(future_days)
    day_end = max(future_days)
    cover_hosts = [
        "https://service.iris.edu/fdsnws/availability/1/query",
        "https://service.earthscope.org/fdsnws/availability/1/query",
    ]
    for net, sta_code in STATIONS:
        for host in cover_hosts:
            url = (
                f"{host}?network={net}&station={sta_code}&channel=HHZ"
                f"&starttime={day_start}T00:00:00&endtime={day_end}T23:59:59"
                "&format=text&nodata=204"
            )
            try:
                status, text = fetch_text(url, timeout=120)
                lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
                cover_rows.append({
                    "network": net, "station": sta_code, "host": host,
                    "window": f"{day_start}/{day_end}",
                    "http_status": status, "n_availability_rows": len(lines),
                    "text_head": "\n".join(lines[:8]),
                })
                print("cover", net, sta_code, host, len(lines), flush=True)
                break
            except Exception as e:
                cover_rows.append({
                    "network": net, "station": sta_code, "host": host,
                    "window": f"{day_start}/{day_end}",
                    "http_status": None, "n_availability_rows": 0,
                    "text_head": f"{type(e).__name__}: {e}",
                })
                print("cover FAIL", net, sta_code, host, e, flush=True)
    pd.DataFrame(cover_rows).to_csv(OUT / "phase3b_availability_future_days.csv", index=False)

    # ObsPy's "IRIS" short name now redirects to EarthScope, and service discovery
    # failed there on this machine. Ask the dataselect URL directly, still capped
    # at CAP_SECONDS, and record every host that was tried.
    hosts = [
        "https://service.iris.edu/fdsnws/dataselect/1/query",
        "https://service.earthscope.org/fdsnws/dataselect/1/query",
    ]
    log["iris_client"] = "skipped; direct dataselect URL after Client('IRIS') discovery failure"
    log["dataselect_hosts"] = hosts
    probe_rows = []
    for net, sta_code in STATIONS:
        local = inv[(inv.network == net) & (inv.station == sta_code)].sort_values("t0")
        if len(local) == 0:
            probe_rows.append({"network": net, "station": sta_code, "status": "no_local_clip", "npts": 0})
            continue
        t0 = pd.Timestamp(local.iloc[0].t0)
        if t0.tzinfo is None:
            t0 = t0.tz_localize("UTC")
        t1 = t0 + pd.Timedelta(seconds=CAP_SECONDS)
        start = t0.strftime("%Y-%m-%dT%H:%M:%S")
        end = t1.strftime("%Y-%m-%dT%H:%M:%S")
        got = False
        for host in hosts:
            url = (
                f"{host}?network={net}&station={sta_code}&location=*&channel=HHZ"
                f"&starttime={start}&endtime={end}&nodata=404"
            )
            dest = PROBE / f"{net}.{sta_code}.HHZ_{start.replace(':','-')}_{CAP_SECONDS}s.mseed"
            row = {
                "network": net, "station": sta_code, "host": host,
                "request_start": start, "request_seconds": CAP_SECONDS, "dest": str(dest),
            }
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "SEEPS-phase3b-feasibility/1.0"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    blob = r.read()
                    ctype = r.headers.get("Content-Type", "")
                dest.write_bytes(blob)
                stream = read(str(dest))
                tr0 = stream[0]
                row.update({
                    "status": "ok",
                    "http_content_type": ctype,
                    "npts": int(sum(t.stats.npts for t in stream)),
                    "sr": float(tr0.stats.sampling_rate),
                    "location": str(tr0.stats.location),
                    "bytes": len(blob),
                })
                got = True
                print("probe", net, sta_code, host, row["npts"], row["bytes"], flush=True)
                probe_rows.append(row)
                break
            except Exception as e:
                row["status"] = f"{type(e).__name__}: {e}"
                print("probe FAIL", net, sta_code, host, row["status"], flush=True)
            probe_rows.append(row)
        if not got:
            pass
    pd.DataFrame(probe_rows).to_csv(OUT / "phase3b_dataselect_probe.csv", index=False)

    # ----- Catalogue counts per station -----
    emsc = load_emsc()
    print("emsc rows", len(emsc), "mags", emsc.mag.min(), emsc.mag.max(), flush=True)
    coords = load_coords()
    # Distances once, for every event-station pair. 1845 * 7 is small.
    dist = {key: np.empty(len(emsc), dtype=np.float64) for key in coords}
    for i, rec in enumerate(emsc.itertuples(index=False)):
        for key, (slat, slon) in coords.items():
            metres, _, _ = gps2dist_azimuth(float(rec.lat), float(rec.lon), slat, slon)
            dist[key][i] = metres / 1000.0
        if (i + 1) % 400 == 0:
            print(f"  dist {i+1}", flush=True)
    emsc["cluster_id"], n_clusters_all = cluster_events(emsc)
    print("spacetime clusters in full cached catalogue", n_clusters_all, flush=True)

    future_day_set = set(future_days)
    t2_lo = pd.Timestamp("2024-03-03", tz="UTC")
    t2_hi = pd.Timestamp("2024-12-29", tz="UTC")  # T2 clips run through 2024-12-28
    windows = {
        "future_cluster_calendar_days": emsc.origin.dt.strftime("%Y-%m-%d").isin(future_day_set).to_numpy(),
        "from_2024-02-15_through_T2_end": (
            (emsc.origin >= pd.Timestamp("2024-02-15", tz="UTC")) & (emsc.origin < t2_hi)
        ).to_numpy(),
        "cached_catalogue_2023-01-01_to_2025-01-15": np.ones(len(emsc), dtype=bool),
    }
    count_rows = []
    for wname, mask in windows.items():
        for mag in MAG_FLOORS:
            mag_ok = mask & (emsc.mag.to_numpy() >= mag)
            for cap in DIST_CAPS_KM:
                near_any = np.zeros(len(emsc), dtype=bool)
                per_sta = {}
                for key in coords:
                    near = mag_ok & (dist[key] <= cap)
                    per_sta[key] = near
                    near_any |= near
                ids = emsc.loc[near_any, "event_id"]
                cids = emsc.loc[near_any, "cluster_id"]
                count_rows.append({
                    "window": wname,
                    "mag_floor": mag,
                    "distance_cap_km": cap,
                    "station": "ANY",
                    "n_catalogue_ids": int(ids.nunique()),
                    "n_independent_60s_100km": int(cids.nunique()),
                })
                for (net, sta_code), near in per_sta.items():
                    count_rows.append({
                        "window": wname,
                        "mag_floor": mag,
                        "distance_cap_km": cap,
                        "station": f"{net}.{sta_code}",
                        "n_catalogue_ids": int(emsc.loc[near, "event_id"].nunique()),
                        "n_independent_60s_100km": int(emsc.loc[near, "cluster_id"].nunique()),
                    })
    counts = pd.DataFrame(count_rows)
    counts.to_csv(OUT / "phase3b_event_counts.csv", index=False)
    print(counts[counts.station == "ANY"].to_string(index=False), flush=True)
    log["emsc_file"] = "results/phase0_emsc_m15_wide.txt"
    log["emsc_rows"] = int(len(emsc))
    log["emsc_mag_min"] = float(emsc.mag.min())
    log["emsc_mag_max"] = float(emsc.mag.max())
    log["probe_ok"] = int(sum(1 for r in probe_rows if r.get("status") == "ok"))
    log["probe_n"] = len(probe_rows)
    (OUT / "phase3b_feasibility_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print("done", log["probe_ok"], "/", log["probe_n"], flush=True)


if __name__ == "__main__":
    main()
