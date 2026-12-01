"""Fetch public station metadata and earthquake catalogues for Phase 0 matching.
Writes only under results/. Does not modify source data.
"""
import json
import os
import traceback
import urllib.request

import pandas as pd

OUT = r"D:\SEEPS\results"
os.makedirs(OUT, exist_ok=True)

# Broad box around the northern Tien Shan / Almaty region.
START = "2023-01-01"
END = "2025-01-15"
MINLAT, MAXLAT = 40.0, 46.5
MINLON, MAXLON = 72.0, 82.0
MINMAG = 2.0

def fetch(url, dest, timeout=120):
    print("GET", url[:180], flush=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "SEEPS-phase0-audit/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
        with open(dest, "wb") as f:
            f.write(data)
        print("  wrote", dest, "bytes", len(data), flush=True)
        return True, len(data), None
    except Exception as e:
        print("  FAIL", type(e).__name__, e, flush=True)
        return False, 0, f"{type(e).__name__}: {e}"

log = {}

usgs = (
    "https://earthquake.usgs.gov/fdsnws/event/1/query?"
    f"format=csv&starttime={START}&endtime={END}"
    f"&minlatitude={MINLAT}&maxlatitude={MAXLAT}&minlongitude={MINLON}&maxlongitude={MAXLON}"
    f"&minmagnitude={MINMAG}&orderby=time-asc"
)
ok, n, err = fetch(usgs, os.path.join(OUT, "phase0_usgs_comcat.csv"), timeout=180)
log["usgs"] = {"ok": ok, "bytes": n, "error": err, "url": usgs}

emsc = (
    "https://www.seismicportal.eu/fdsnws/event/1/query?"
    f"format=text&starttime={START}&endtime={END}"
    f"&minlatitude={MINLAT}&maxlatitude={MAXLAT}&minlongitude={MINLON}&maxlongitude={MAXLON}"
    f"&minmagnitude={MINMAG}&limit=20000"
)
ok, n, err = fetch(emsc, os.path.join(OUT, "phase0_emsc.txt"), timeout=180)
log["emsc"] = {"ok": ok, "bytes": n, "error": err, "url": emsc}

# ISC fdsnws (often slow / restricted)
isc = (
    "https://www.isc.ac.uk/fdsnws/event/1/query?"
    f"format=text&starttime={START}&endtime={END}"
    f"&minlatitude={MINLAT}&maxlatitude={MAXLAT}&minlongitude={MINLON}&maxlongitude={MAXLON}"
    f"&minmagnitude={MINMAG}&limit=20000"
)
ok, n, err = fetch(isc, os.path.join(OUT, "phase0_isc.txt"), timeout=90)
log["isc"] = {"ok": ok, "bytes": n, "error": err}

# KNDC public pages are not a standard FDSN service; record the attempt.
kndc_urls = [
    "http://www.kndc.kz/index.php?option=com_content&view=article&id=2&Itemid=3",
    "https://www.kndc.kz/",
]
log["kndc"] = []
for u in kndc_urls:
    ok, n, err = fetch(u, os.path.join(OUT, "phase0_kndc_probe.html"), timeout=30)
    log["kndc"].append({"url": u, "ok": ok, "bytes": n, "error": err})
    if ok:
        break

# Station metadata via ObsPy FDSN clients
from obspy.clients.fdsn import Client
from obspy import UTCDateTime

stations_wanted = ["TARG", "TLG", "ARLS", "JNKS", "BTLS", "SHLS", "BAET"]
networks_try = ["KC", "QZ", "KR", "KN", "KZ", "II", "IU"]
providers = ["IRIS", "GFZ", "ODC", "ETH", "USGS"]
sta_rows = []
provider_errors = {}
for prov in providers:
    try:
        client = Client(prov, timeout=40)
    except Exception as e:
        provider_errors[prov] = f"client init {type(e).__name__}: {e}"
        continue
    for net in networks_try:
        for sta in stations_wanted:
            try:
                inv = client.get_stations(
                    network=net, station=sta, level="station",
                    starttime=UTCDateTime("2020-01-01"),
                    endtime=UTCDateTime("2026-01-01"),
                )
                for network in inv:
                    for station in network:
                        sta_rows.append({
                            "provider": prov,
                            "network": network.code,
                            "station": station.code,
                            "latitude": station.latitude,
                            "longitude": station.longitude,
                            "elevation_m": station.elevation,
                            "site": station.site.name if station.site else "",
                            "start": str(station.start_date),
                            "end": str(station.end_date),
                        })
                        print(f"  HIT {prov} {network.code}.{station.code} {station.latitude:.3f} {station.longitude:.3f}", flush=True)
            except Exception as e:
                key = f"{prov}:{net}.{sta}"
                provider_errors[key] = f"{type(e).__name__}: {e}"

sta_df = pd.DataFrame(sta_rows)
if len(sta_df):
    sta_df.drop_duplicates(subset=["network", "station", "latitude", "longitude"]).to_csv(
        os.path.join(OUT, "phase0_station_metadata.csv"), index=False
    )
else:
    pd.DataFrame(columns=["provider", "network", "station", "latitude", "longitude"]).to_csv(
        os.path.join(OUT, "phase0_station_metadata.csv"), index=False
    )
log["station_hits"] = int(len(sta_df))
log["station_unique"] = int(sta_df.drop_duplicates(["network", "station"]).shape[0]) if len(sta_df) else 0
# keep a short sample of errors, not thousands of identical 204s
err_types = {}
for k, v in provider_errors.items():
    err_types[v] = err_types.get(v, 0) + 1
log["station_error_types"] = err_types

with open(os.path.join(OUT, "phase0_catalogue_fetch_log.json"), "w", encoding="utf-8") as f:
    json.dump(log, f, indent=2)
print("DONE", json.dumps({k: log[k] for k in log if k != "station_error_types"}, default=str)[:2000])
print("error types", err_types)
