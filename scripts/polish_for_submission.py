"""Submission clean-up of manuscript/manuscript.md: resolve the Chile marker to the pipeline table,
format Table 7, and replace editorial wording with journal prose."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAN = ROOT / "manuscript" / "manuscript.md"


def sub(text: str, old: str, new: str) -> str:
    if old not in text:
        raise SystemExit(f"anchor not found: {old[:70]}")
    return text.replace(old, new, 1)


def main() -> None:
    t = MAN.read_text(encoding="utf-8")
    t = sub(
        t,
        "was 0.014 (−0.012 to 0.040) ⟦CHECK: text says −0.012 to 0.040; table_B_within_primary.csv and multiregion_paired.csv round to −0.010 to 0.046; multiregion_chile_m1_extra_paired.csv seed 0 with 200 draws rounds to −0.012 to 0.040⟧.",
        "was 0.014 (−0.010 to 0.046).",
    )
    old_rows = t[t.index("| Chile | M1 | 0.531"): t.index("| Turkey | M2 gradient boosting |")]
    old_rows += t[t.index("| Turkey | M2 gradient boosting |"):].split("\n", 1)[0]
    new_rows = "\n".join([
        "| Chile | M1 | 0.531 (0.493–0.570) | log-RMS | 0.014 (−0.010 to 0.046) | no | 96 |",
        "| Chile | M2 TCN | 0.518 (0.496–0.545) | log-RMS | 0.002 (−0.039 to 0.050) | no | 96 |",
        "| Chile | M2 gradient boosting | 0.542 (0.486–0.601) | log-RMS | 0.026 (−0.038 to 0.092) | no | 96 |",
        "| Anza | M1 | 0.504 (0.451–0.557) | station one-hot | −0.024 (−0.081 to 0.035) | no | 44 |",
        "| Anza | M2 TCN | 0.507 (0.444–0.569) | station one-hot | −0.020 (−0.082 to 0.041) | no | 44 |",
        "| Anza | M2 gradient boosting | 0.481 (0.420–0.546) | station one-hot | −0.046 (−0.107 to 0.020) | no | 44 |",
        "| Turkey | M1 | 0.502 (0.473–0.533) | log-RMS | −0.006 (−0.049 to 0.038) | no | 82 |",
        "| Turkey | M2 TCN | 0.508 (0.482–0.538) | log-RMS | 0.000 (−0.036 to 0.037) | no | 82 |",
        "| Turkey | M2 gradient boosting | 0.485 (0.437–0.532) | log-RMS | −0.022 (−0.073 to 0.027) | no | 82 |",
    ])
    t = sub(t, old_rows, new_rows)
    t = sub(
        t,
        " The Chile M1 interval in the prose is marked because a 200-draw file gives a different interval.",
        "",
    )
    t = sub(
        t,
        "(results/phase3b_stalta_summary.json). That population is not the clip-protocol set named above.",
        "In the stretch from 70 to 20 min before the origin, the same detector fires 15,683 times in 2,559 hours, or 6.13 triggers per hour; hit rates by magnitude and distance are in Supplementary Table S3. This population differs from the 521 catalogue-matched clips of the clip protocol.",
    )
    t = sub(t, "\nThird, whether the null result holds", "\nA further open question is whether the null result holds")
    t = sub(
        t,
        "Event catalogues are public from EMSC and USGS ComCat ⟦CHECK: provenance.md does not name a national catalogue beyond this⟧.",
        "Event catalogues are public from EMSC (Kazakhstan and Kyrgyzstan) and USGS ComCat (Chile, Anza and Turkey).",
    )
    t = sub(
        t,
        "Zenodo: ⟦DOI to be inserted after the release; leave this marker until I give you the DOI⟧. Source repository: ⟦URL: git remote -v returned no remote⟧. Release tag: manuscript-v3-supervisor.",
        "Zenodo: ⟦DOI⟧. Source repository: ⟦URL⟧.",
    )
    t = sub(
        t,
        "⟦AUTHORS TO CONFIRM roles⟧ Draft from the original manuscript, with placeholders replaced by names and with \"supplied the seismic dataset\" removed: Nada Safan",
        "⟦AUTHORS TO CONFIRM roles⟧ Nada Safan",
    )
    MAN.write_text(t, encoding="utf-8")
    print("polished")


if __name__ == "__main__":
    main()
