"""Fetch multi-region segments. No setting is chosen here.

Pair tables are built from the saved travel caches at lead g = 10 s before the
first HTTP request. The first request time is written into the provenance file
before that request is sent.
"""
import hashlib
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

import pandas as pd
from obspy import read

import phase3b_region as reg

ROOT = Path(r"D:\SEEPS")
OUT = ROOT / "results"
SEG = ROOT / "continuous" / "multiregion"
PROV = OUT / "multiregion_provenance.md"
MANIFEST = OUT / "multiregion_fetch_manifest.csv"
UA = "SEEPS-phase3b/1.0"
HOST = "https://service.iris.edu/fdsnws/dataselect/1/query"
ORDER = ("northern_chile", "anza_california", "turkey")
FINISHED = {"ok", "cached", "http_204", "http_400", "http_404"}


def log(msg):
    print(msg, flush=True)


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def mark_first_request():
    text = PROV.read_text(encoding="utf-8")
    if "NOT YET" not in text:
        return
    when = stamp()
    # The amendment commit is 2026-11-28 21:03:19 +0200. Refuse an earlier stamp.
    if when < "2026-11-28T21:03:19":
        raise RuntimeError(f"request stamp {when} is not later than the amendment commit")
    PROV.write_text(text.replace("NOT YET", when), encoding="utf-8")
    log(f"FIRST_REQUEST {when}")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_pairs(name):
    dest = OUT / f"multiregion_pairs_{name}.csv"
    if dest.exists():
        df = pd.read_csv(dest)
        log(f"pairs {name} cached {len(df)}")
        return df
    geo = pd.read_csv(OUT / "region_catalogues" / f"{name}_2023_2025_travel.csv")
    design = reg.build_design(geo, mag_floor=3.0, distance_cap_km=400.0, lead_s=10.0, group_gap_min=30.0)
    kept = design["kept"].copy()
    kept["region"] = name
    kept.to_csv(dest, index=False)
    log(
        f"pairs {name} primary {design['n_primary_pairs']} kept {design['n_kept_pairs']} "
        f"events {design['n_kept_events']} groups {design['n_groups']} test {design['n_test_groups']}"
    )
    return kept


def fetch(url, dest):
    last = "not_tried"
    for wait in (0, 2, 8, 30):
        if wait:
            time.sleep(wait)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=300) as resp:
                blob = resp.read()
            dest.write_bytes(blob)
            read(str(dest))
            return "ok", len(blob)
        except urllib.error.HTTPError as exc:
            last = f"http_{exc.code}"
            if exc.code in (204, 400, 404):
                return last, 0
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
    return last, 0


def download(pairs):
    rows = []
    done = {}
    if MANIFEST.exists():
        prev = pd.read_csv(MANIFEST)
        rows = prev.to_dict("records")
        done = {r["pair_id"]: r["status"] for r in rows}
    first_marked = "NOT YET" not in PROV.read_text(encoding="utf-8")
    n_new = 0
    for i, rec in enumerate(pairs.itertuples(index=False), start=1):
        if done.get(rec.pair_id) in FINISHED:
            continue
        dest_dir = SEG / rec.region
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"{rec.network}.{rec.station}_{rec.event_id}.mseed"
        start = pd.Timestamp(rec.req_start)
        end = pd.Timestamp(rec.req_end)
        if start.tzinfo is None:
            start = start.tz_localize("UTC")
        if end.tzinfo is None:
            end = end.tz_localize("UTC")
        q = urllib.parse.urlencode({
            "network": rec.network,
            "station": rec.station,
            "location": "*",
            "channel": "HHZ",
            "starttime": start.strftime("%Y-%m-%dT%H:%M:%S"),
            "endtime": end.strftime("%Y-%m-%dT%H:%M:%S"),
            "nodata": "404",
        })
        url = HOST + "?" + q
        status, nbytes = "skip", 0
        requested_at = ""
        if dest.exists() and dest.stat().st_size > 200:
            try:
                read(str(dest))
                status, nbytes = "cached", dest.stat().st_size
            except Exception:
                dest.unlink(missing_ok=True)
        if status != "cached":
            if not first_marked:
                mark_first_request()
                first_marked = True
            requested_at = stamp()
            status, nbytes = fetch(url, dest)
        digest = sha256(dest) if status in ("ok", "cached") and dest.exists() else ""
        rows.append({
            "region": rec.region,
            "pair_id": rec.pair_id,
            "network": rec.network,
            "station": rec.station,
            "event_id": rec.event_id,
            "channel": "HHZ",
            "location": "*",
            "starttime": start.strftime("%Y-%m-%dT%H:%M:%S"),
            "endtime": end.strftime("%Y-%m-%dT%H:%M:%S"),
            "url": url,
            "requested_at": requested_at,
            "status": status,
            "bytes": nbytes,
            "sha256": digest,
            "path": str(dest),
        })
        done[rec.pair_id] = status
        n_new += 1
        if n_new % 20 == 0:
            pd.DataFrame(rows).to_csv(MANIFEST, index=False)
            log(f"download {rec.region} {i}/{len(pairs)} last {status}")
    pd.DataFrame(rows).to_csv(MANIFEST, index=False)
    return pd.read_csv(MANIFEST)


def readable_report(manifest):
    rows = []
    for rec in manifest.itertuples(index=False):
        if rec.status not in ("ok", "cached"):
            rows.append({"region": rec.region, "pair_id": rec.pair_id, "readable": 0, "reason": rec.status})
            continue
        try:
            st = read(str(rec.path))
            st.merge(method=1, fill_value=None)
            ok = len(st) == 1 and abs(float(st[0].stats.sampling_rate) - 100) <= 0.01
            reason = "ok" if ok else "bad_trace"
        except Exception as exc:
            ok, reason = False, type(exc).__name__
        rows.append({"region": rec.region, "pair_id": rec.pair_id, "readable": int(ok), "reason": reason})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "multiregion_readable.csv", index=False)
    for region, g in df.groupby("region"):
        log(f"readable {region} {int(g.readable.sum())} of {len(g)}")
    return df


def main():
    frames = [build_pairs(name) for name in ORDER]
    pairs = pd.concat(frames, ignore_index=True)
    log(f"kept pairs to fetch {len(pairs)}")
    manifest = download(pairs)
    readable_report(manifest)
    log("FETCH_DONE")


if __name__ == "__main__":
    main()
