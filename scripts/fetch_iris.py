"""Write the IRIS request manifest from saved request tables.

The default command does not download waveforms and does not read credentials.
``--clips`` is the separate command that rebuilds the 935 train clips and the
212 test clips from data/clips_manifest.csv.

Multi-region sha256 values are copied from results/multiregion_fetch_manifest.csv.
They are not recomputed, because those waveform files are not part of this package.
Kazakhstan and Kyrgyzstan segment requests are listed from results/phase3b_pairs.csv.
That fetch did not save a sha256.
"""
from __future__ import annotations

import hashlib
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "iris_request_manifest.csv"


def relative_waveform(path):
    text = "" if pd.isna(path) else str(path).replace("\\", "/")
    marker = "/continuous/"
    if marker in text:
        return "continuous/" + text.split(marker, 1)[1]
    return ""


def main() -> None:
    multi = pd.read_csv(RES / "multiregion_fetch_manifest.csv")
    multi_out = pd.DataFrame(
        {
            "region": multi["region"],
            "network": multi["network"],
            "station": multi["station"],
            "channel": multi["channel"],
            "location": multi["location"],
            "starttime": multi["starttime"],
            "endtime": multi["endtime"],
            "status": multi["status"],
            "sha256": multi["sha256"],
            "relative_path": multi["path"].map(relative_waveform),
            "source_table": "results/multiregion_fetch_manifest.csv",
        }
    )
    pairs = pd.read_csv(RES / "phase3b_pairs.csv")
    kz = pd.DataFrame(
        {
            "region": "kazakhstan_kyrgyzstan",
            "network": pairs["network"],
            "station": pairs["station"],
            "channel": "HHZ",
            "location": "*",
            "starttime": pairs["req_start"],
            "endtime": pairs["req_end"],
            "status": "sha256_not_saved",
            "sha256": "",
            "relative_path": "",
            "source_table": "results/phase3b_pairs.csv",
        }
    )
    out = pd.concat([multi_out, kz], ignore_index=True)
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT.name} rows {len(out)} multi {len(multi_out)} kazakhstan {len(kz)}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_clips(manifest: Path) -> None:
    """Download the clip files named in the manifest. No credentials."""
    table = pd.read_csv(manifest, dtype=str).fillna("")
    host = "https://service.iris.edu/fdsnws/dataselect/1/query"
    for rec in table.itertuples(index=False):
        dest = ROOT / rec.folder / rec.filename
        if dest.is_file() and sha256(dest) == rec.sha256:
            print(f"keep {rec.folder}/{rec.filename}")
            continue
        query = urllib.parse.urlencode(
            {
                "network": rec.iris_network,
                "station": rec.iris_station,
                "location": rec.iris_location,
                "channel": rec.iris_channel,
                "starttime": rec.iris_starttime,
                "endtime": rec.iris_endtime,
                "nodata": "404",
            }
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(host + "?" + query, dest)
        got = sha256(dest)
        if got != rec.sha256:
            raise SystemExit(f"sha256 mismatch {rec.filename}")
        print(f"fetched {rec.folder}/{rec.filename}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--clips":
        source = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data" / "clips_manifest.csv"
        fetch_clips(source)
    else:
        main()
