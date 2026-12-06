# Departures from the v15 release plan

No analysis result and no reported number was edited. S1 date strings changed format only.

1. Zenodo was not published. The plan says the author publishes. A personal token also cannot set record access: the API returns "You don't have permissions to manage record access." A throwaway draft, record 24893469, was created while checking that and was deleted (HTTP 204). The earlier concept 10.5281/zenodo.24729864 is already a tombstone.

2. There is no `src/` directory. Model, split, bootstrap, delay, and replication code stays in `results/`. Moving it would change the commands that wrote the saved results.

3. Tables 1, 2, 4, 5, 12, 13 and 14 cannot be regenerated. The reasons are in `results/release_tables/table_*_not_regenerated.txt`. The original EWC run, the test-set operating point, and the original occlusion attribution are not stored as those tables. `SEEPS_Complete.ipynb` still contains the original class definitions. Re-running it needs clip waveforms and weights that are not in this package.

4. Tables 3, 6, 7, 8, 9, S1, S2 and S3 were copied from their own cached files. Their numbers are not all present in `results/numbers_used.csv` or `results/v13_manifest.csv`. Nothing in those copies was rewritten except the S1 timestamps. The full absent-value list is `results/release_tables/comparison.txt`. Tables 10 and 11 are slices of `results/v13_manifest.csv`, and every numeric cell in them is in that file.

5. S1 `start_utc` and `end_utc` now use ISO 8601 with `T`. The other S1 columns match the cached table. This was applied to `results/S1_clusters.csv`, `results/S1_clusters.xlsx`, and the `results_v14` copies.

6. Kazakhstan and Kyrgyzstan waveform sha256 values were never saved. `results/iris_request_manifest.csv` leaves `sha256` empty for those 3,492 requests and copies the 5,863 multi-region hashes from `results/multiregion_fetch_manifest.csv` without recomputing them. `scripts/fetch_iris.py` does not download.

7. Anza has a g = 10 s replication. `results/v13_chile.py` runs tau = 3 s for northern Chile and Turkey only. Anza at tau = 3 s was not run.

8. `train/` and `test/` held 1,147 tracked miniSEED clips (935 and 212). They are removed from the index for this tag and ignored by `*.mseed`. The files remain on disk. `results/components/GNN/run2/X120.dat` (120,749,280 bytes) is removed from the index and ignored. No tracked file in the tagged tree is over 50 MB. Local caches under `continuous/` are already gitignored; they are not in the tag.

9. `results/multiregion_fetch_manifest.csv` still contains absolute `D:\SEEPS` paths. It was not edited. The release manifest stores a relative path. Several analysis scripts also hard-code `D:\SEEPS`. The release commands use the directory that contains the script.

10. The clean environment is `.venv`, Python 3.13, with `requirements.txt` installed, including torch 2.11.0, scikit-learn 1.8.0, ObsPy 1.5.0 and SeisBench 0.10.2. `.\.venv\Scripts\python.exe scripts\regenerate_release_tables.py` completed. It did not print PASS. It printed the absent-number list described in item 4, and the seven tables that cannot be regenerated.

11. `train_events.csv` is the phase 0 event table plus one column, `file`, copied from `filename`. No other field was changed. `Earthquake__ORIGINAL.ipynb` cells 57, 91 and 101 select that column. The column lookup was checked on `D:\SEEPS` for all 935 clips; the training loops were not run.
