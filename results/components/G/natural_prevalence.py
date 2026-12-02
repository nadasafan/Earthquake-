"""Catalogue prevalence for 2024-02-15 through 2024-12-28. Local files only."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\SEEPS\results")
OUT = ROOT / "components" / "G" / "natural_prevalence.csv"
NOTE = (
    "0.75 positive windows per station-hour in prevalence.csv comes from the "
    "requested-segment design: one g=10 window per kept pair and a fixed segment "
    "length. It is not this catalogue rate. "
    "station_day rows list days with at least one event; events_per_station_day "
    "in station_summary divides by all 318 days from 2024-02-15 through 2024-12-28. "
    "Counts use the stored EMSC and USGS files, which were fetched for magnitude "
    "at least 2 inside latitude 40-46.5 and longitude 72-82. A 400 km radius that "
    "leaves that box is not fully covered. The two catalogues are not merged."
)
START = pd.Timestamp("2024-02-15", tz="UTC")
END = pd.Timestamp("2024-12-29", tz="UTC")
DAYS = int((END - START) / pd.Timedelta(days=1))


def km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    h = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(h))


def load_events():
    em = pd.read_csv(ROOT / "phase0_emsc.txt", sep="|")
    em = pd.DataFrame({
        "catalogue": "EMSC",
        "time": pd.to_datetime(em["Time"], utc=True, format="ISO8601"),
        "lat": em["Latitude"],
        "lon": em["Longitude"],
        "mag": em["Magnitude"],
    })
    us = pd.read_csv(ROOT / "phase0_usgs_comcat.csv")
    us = pd.DataFrame({
        "catalogue": "USGS",
        "time": pd.to_datetime(us["time"], utc=True, format="ISO8601"),
        "lat": us["latitude"],
        "lon": us["longitude"],
        "mag": us["mag"],
    })
    both = pd.concat([em, us], ignore_index=True)
    return both[(both.mag >= 3) & (both.time >= START) & (both.time < END)].copy()


def main():
    stations = pd.read_csv(ROOT / "phase0_station_metadata.csv")
    events = load_events()
    rows = []
    for cat, ev in events.groupby("catalogue"):
        for sta in stations.itertuples(index=False):
            dist = km(sta.latitude, sta.longitude, ev.lat.to_numpy(), ev.lon.to_numpy())
            near = ev[dist <= 400].copy()
            near["day"] = near.time.dt.floor("D")
            daily = near.groupby("day").size()
            rows.append({
                "row_type": "station_summary",
                "catalogue": cat,
                "station": f"{sta.network}.{sta.station}",
                "n_events": int(len(near)),
                "n_days": DAYS,
                "events_per_station_day": len(near) / DAYS,
                "note": NOTE,
            })
            for day, n in daily.items():
                rows.append({
                    "row_type": "station_day",
                    "catalogue": cat,
                    "station": f"{sta.network}.{sta.station}",
                    "day": str(day.date()),
                    "n_events": int(n),
                    "n_days": 1,
                    "events_per_station_day": int(n),
                    "note": NOTE,
                })
    pd.DataFrame(rows).to_csv(OUT, index=False)
    summary = pd.DataFrame(rows)
    print(summary[summary.row_type == "station_summary"].to_string(index=False))
    print("days", DAYS, "rows", len(summary))


if __name__ == "__main__":
    main()
