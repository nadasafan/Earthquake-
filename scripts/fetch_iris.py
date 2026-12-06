"""Write the IRIS request manifest from saved request tables.

Does not download waveforms and does not read credentials.
Multi-region sha256 values are copied from results/multiregion_fetch_manifest.csv.
They are not recomputed, because the waveform files are not part of this package.
Kazakhstan and Kyrgyzstan requests are listed from results/phase3b_pairs.csv.
That fetch did not save a sha256.
"""
from __future__ import annotations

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


if __name__ == "__main__":
    main()
