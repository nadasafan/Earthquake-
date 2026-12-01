# OPEN_ITEMS

Items left for the authors. The manuscript keeps a marker for each of these.

1. Zenodo DOI. Marker in Code availability: ⟦DOI to be inserted after the release; leave this marker until I give you the DOI⟧.
2. Repository URL. `git remote -v` returned no remote, so the GitHub address https://github.com/nadasafan/Earthquake- was not used. Marker: ⟦URL: git remote -v returned no remote⟧.
3. Author roles. The contributions paragraph is the original draft with the names filled in and with "supplied the seismic dataset" removed. Marker: ⟦AUTHORS TO CONFIRM roles⟧.
4. AI statement. Marker: ⟦AUTHORS TO CONFIRM the AI statement⟧. The draft sentence is in Use of AI tools.
5. Competing interests. Marker: ⟦AUTHORS TO CONFIRM⟧.
6. Host-institution computing acknowledgement. Marker: ⟦AUTHOR TO CONFIRM: the original manuscript thanks the host institution’s high-performance computing facility; keep that sentence only if it applies to this work.⟧
7. Catalogue line. USGS ComCat is the catalogue named for Chile, Anza and Turkey in `results/analysis_plan_multiregion.md`. Provenance does not name AFAD or CSN. Marker: ⟦CHECK: provenance.md does not name a national catalogue beyond this⟧.
8. Chile M1 paired interval at g = 10 s (decided for submission, still to confirm). Prose and Table 7 now both use `results/paper_multiregion/table_B_within_primary.csv`: 0.014 (−0.010 to 0.046). `results/multiregion_paired.csv` gives 0.014 (−0.012 to 0.040) for the same row (M1 vs log-RMS); the M2 rows of the two files agree. Both intervals include zero, so no conclusion changes. Likely cause: `results/multiregion_posthoc.py` uses 1,000 bootstrap draws, while `results/multiregion_posthoc_finish.py`, which last wrote `multiregion_paired.csv`, uses 200 (Methods now states this, after Eq. 12). Confirm which bootstrap run is canonical.
9. Future work. The master has no three-question list and does not contain the sentence about the seismic response of the medium. The six checks from the master are kept, and the supplied third-question sentence is appended. Questions 1 and 2 were not invented.
10. Journal layout. The manuscript is not reordered to the journal's Methods-last format. That decision is for the supervisors.
11. Keyword. Section 6.0 requires the keyword "earthquake forecasting". It is outside the four contexts in the wording rule and was left as specified.

Release tag written in the manuscript: manuscript-v3-supervisor.
