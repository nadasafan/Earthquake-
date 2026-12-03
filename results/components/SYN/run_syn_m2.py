"""Retest the synthetic control with the 3,000-sample, 1-20 Hz encoder.

M1 rows in synthetic_auc.csv are not rewritten. They are tagged
"input band excludes injected wavelet" because 120 samples over 30 s
have a Nyquist frequency of 2 Hz and the injected wavelet is 2-8 Hz.

X3000 is the phase3b trace after the 1-20 Hz bandpass. The wavelet is
added on that trace, so the encoder can see it. This is a synthetic
positive control and says nothing about real earthquakes.
"""
from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(r"D:\SEEPS")
RES = ROOT / "results"
OUT = RES / "components" / "SYN"
sys.path.insert(0, str(RES / "components" / "SYN"))
sys.path.insert(0, str(RES / "components" / "GNN"))

import run_gnn  # noqa: E402
import run_syn as syn  # noqa: E402

TAG = "input band excludes injected wavelet"
MODES = ("G0", "G1", "G2", "G3")
M2_NOTE = (
    "synthetic positive control. M2 input is 3000 samples of the 1-20 Hz trace. "
    "The 2-8 Hz wavelet is inside that band."
)


def tag_m1():
    (OUT / "m1_tag.txt").write_text(
        TAG + "\n"
        "The deposited M1 AUCs in synthetic_auc.csv are unchanged. "
        "120 samples over 30 s have Nyquist frequency 2 Hz. "
        "The injected wavelet is 2-8 Hz, so that input band excludes it.\n",
        encoding="utf-8",
    )
    path = OUT / "m1_result.txt"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if TAG not in text:
        path.write_text(text.rstrip() + "\n" + TAG + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tag_m1()
    torch.set_num_threads(2)
    groups, used, full = syn.load_catalog()
    base = np.array(full[used], dtype=np.float32)
    del full
    stations = pd.read_csv(RES / "phase0_station_metadata.csv")
    loc = {(r.network, r.station): (float(r.latitude), float(r.longitude)) for r in stations.itertuples(index=False)}
    packet = syn.unit_packet()
    frame = syn.window_table(groups)
    te = frame.role.to_numpy() == "test"
    yte = frame.y.to_numpy()[te]
    group_te = frame.group_index.to_numpy()[te]
    rng = np.random.default_rng(0)
    packed = {role: [g for g in groups if g["role"] == role] for role in ("train", "validation", "test")}
    y_group = np.array([g["y"] for g in packed["test"]])
    g_ids = np.array([g["index"] for g in packed["test"]])
    out_csv = OUT / "synthetic_auc_m2.csv"
    done = set()
    rows = []
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        rows = prev.to_dict("records")
        done = set(zip(prev.model.astype(str), prev.snr.astype(float), prev.seed.astype(str)))
    # G0 seeds 0 and 1 at SNR 1 are already deposited. Seeds 2-4 are not run.
    # G1 and G3 use seeds 0 and 1 only. G2 uses seed 0 only, after those two.
    plan = (("G1", (0, 1)), ("G3", (0, 1)), ("G2", (0,)))
    order = (1.0,)
    stop = datetime(2026, 12, 4, 16, 0, tzinfo=timezone.utc)
    for snr in order:
        if ("matched_filter", float(snr), "na") in done and all(
            (mode, float(snr), str(seed)) in done for mode, seeds in plan for seed in seeds
        ):
            print("skip snr", snr, flush=True)
            continue
        print("snr", snr, flush=True)
        waves = base.copy()
        covered, clipped = syn.inject(waves, groups, loc, packet, snr)
        print("full packet", covered, "clipped moveout", clipped, flush=True)
        if ("matched_filter", float(snr), "na") not in done:
            matched = syn.matched_filter(waves, packet)
            point, lo, hi = syn.boot_auc(yte, matched[frame.local.to_numpy()][te], group_te, rng)
            rows.append(record("matched_filter", snr, "window", "na", point, lo, hi))
            log_rms = np.log(np.sqrt(np.mean(waves.astype(np.float64) ** 2, axis=1)) + 1e-8)
            work = frame.copy()
            for name in ("station_onehot", "log_rms", "hour", "day"):
                point, lo, hi = syn.boot_auc(yte, syn.work_score(work, log_rms, name), group_te, rng)
                rows.append(record(name, snr, "window", "na", point, lo, hi))
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            print("controls", snr, "matched", rows[-5]["auc"], flush=True)
        for mode, seeds in plan:
            seed_scores = []
            for seed in seeds:
                if datetime.now(timezone.utc) >= stop:
                    (OUT / "m2_not_completed.txt").write_text(
                        "not completed\nfinished rows are in synthetic_auc_m2.csv\n",
                        encoding="utf-8",
                    )
                    print("not completed", flush=True)
                    return
                key = (mode, float(snr), str(seed))
                path = OUT / f"m2_{mode}_snr{snr}_seed{seed}.npz"
                if key in done and path.exists():
                    seed_scores.append(np.load(path)["test"])
                    print("skip", mode, snr, seed, flush=True)
                    continue
                t0 = time.perf_counter()
                net, val_auc = run_gnn.fit_mode(mode, packed, waves, seed)
                scores = run_gnn.predict(net, packed["test"], waves, seed)
                np.savez(path, test=scores, val_auc=val_auc)
                point = syn.safe_auc(y_group, scores)
                rows.append(record(mode, snr, "group", str(seed), point, np.nan, np.nan))
                pd.DataFrame(rows).to_csv(out_csv, index=False)
                seed_scores.append(scores)
                print("m2", mode, "snr", snr, "seed", seed, "auc", point, "val", val_auc,
                      "minutes", (time.perf_counter() - t0) / 60, flush=True)
                del net
            if len(seed_scores) == len(seeds) and len(seeds) > 1 and (mode, float(snr), "mean_0_1") not in done:
                mean = np.mean(np.vstack(seed_scores), axis=0)
                point, lo, hi = syn.boot_auc(y_group, mean, g_ids, rng)
                rows.append(record(mode, snr, "group", "mean_0_1", point, lo, hi))
                pd.DataFrame(rows).to_csv(out_csv, index=False)
                print("m2 mean of seeds 0 and 1", mode, snr, point, lo, hi, flush=True)
        del waves
    print("done", flush=True)


def record(model, snr, level, seed, auc, lo, hi):
    return {
        "model": model, "snr": snr, "level": level, "seed": seed,
        "auc": auc, "auc_p2.5": lo, "auc_p97.5": hi,
        "label": syn.LABEL, "note": M2_NOTE,
    }


if __name__ == "__main__":
    main()
