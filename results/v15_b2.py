"""Score the published PhaseNet picker on the existing tau = 3 s windows.

Does not train and does not rewrite any earlier manifest row.
The threshold uses train and validation negatives only.
"""
import time

import numpy as np
import pandas as pd
import torch

import seisbench
import seisbench.models as sbm
import v13_common as C
import v13_train as T
from v13_prepare import file_for, index_of, load_trace

WEIGHTS_NAME = "instance"
MODEL_NAME = "B2_PhaseNet"
N_IN = 3001
BATCH = 64
P_INDEX = 0


def load_phasenet():
    model = sbm.PhaseNet.from_pretrained(WEIGHTS_NAME)
    model.eval()
    if tuple(model.labels)[P_INDEX] != "P":
        raise SystemExit(f"P channel is not index {P_INDEX}: {model.labels}")
    if int(model.in_samples) != N_IN:
        raise SystemExit(f"PhaseNet input length changed: {model.in_samples}")
    return model


def cut_window(tr, raw, t_start):
    i0 = index_of(tr, t_start, n=N_IN)
    if i0 is not None:
        return np.asarray(raw[i0:i0 + N_IN], dtype=np.float32), 0
    i0 = index_of(tr, t_start, n=C.WIN)
    if i0 is None:
        return None, 0
    chunk = np.asarray(raw[i0:i0 + C.WIN], dtype=np.float32)
    return np.pad(chunk, (0, 1), mode="edge"), 1


def max_p(model, chunks):
    out = np.empty(len(chunks), dtype=np.float64)
    for s in range(0, len(chunks), BATCH):
        batch = chunks[s:s + BATCH]
        x = np.zeros((len(batch), 3, N_IN), dtype=np.float32)
        for i, chunk in enumerate(batch):
            x[i, 0] = chunk
        xt = torch.from_numpy(x)
        with torch.no_grad():
            xt = model.annotate_batch_pre(xt, {})
            prob = model(xt)
        out[s:s + len(batch)] = prob[:, P_INDEX, :].amax(dim=-1).numpy()
    return out


def score_frame(model, frame):
    dest = C.V13 / "scores" / f"{MODEL_NAME}_tau3.npy"
    if dest.exists():
        saved = np.load(dest)
        if len(saved) == len(frame):
            C.log(f"{MODEL_NAME} frame scores cached")
            return saved
    scores = np.full(len(frame), np.nan, dtype=np.float64)
    padded = 0
    missing = 0
    t0 = time.perf_counter()
    groups = frame.groupby(["network", "station", "event_id"], sort=False)
    n_groups = groups.ngroups
    for n_done, ((net, sta, eid), g) in enumerate(groups, start=1):
        if C.past_hard_stop():
            raise SystemExit("hard stop during PhaseNet scoring")
        path = file_for(net, sta, eid)
        tr = load_trace(path) if path.exists() else None
        if tr is None:
            missing += len(g)
            continue
        raw = np.asarray(tr.data, dtype=np.float32)
        chunks = []
        idx = []
        for i, t_start in zip(g.index.to_numpy(), g["t_start"].to_numpy()):
            chunk, was_padded = cut_window(tr, raw, t_start)
            if chunk is None:
                missing += 1
                continue
            padded += was_padded
            chunks.append(chunk)
            idx.append(int(i))
        if chunks:
            scores[np.array(idx, dtype=int)] = max_p(model, chunks)
        if n_done % 200 == 0:
            C.log(f"phasenet files {n_done}/{n_groups} {(time.perf_counter()-t0)/60:.1f} min")
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.save(dest, scores)
    C.log(f"phasenet frame missing {missing} padded {padded} finite {int(np.isfinite(scores).sum())}")
    return scores


def add_auc(rows, y, s, groups, model):
    point, lo, hi = C.boot_auc(y, s, groups)
    rows.append(C.row("auc", "roc_auc", "point", point, tau=3, model=model, text=f"seisbench {seisbench.__version__}; weights {WEIGHTS_NAME}"))
    rows.append(C.row("auc", "roc_auc", "ci_low", lo, tau=3, model=model))
    rows.append(C.row("auc", "roc_auc", "ci_high", hi, tau=3, model=model))
    rows.append(C.row("auc", "roc_auc", "n", int(len(y)), tau=3, model=model))
    rows.append(C.row("auc", "roc_auc", "n_pos", int(np.sum(y)), tau=3, model=model))
    rows.append(C.row("auc", "roc_auc", "n_groups", int(pd.unique(groups).size), tau=3, model=model))
    return point, lo, hi


def score_scan(model, test_pos):
    dest = C.V13 / "scores" / f"{MODEL_NAME}_tau3_scan.npy"
    if dest.exists():
        saved = np.load(dest)
        if saved.shape == (len(test_pos), len(T.OFFSETS)):
            C.log(f"{MODEL_NAME} scan cached")
            return saved
    scan = np.full((len(test_pos), len(T.OFFSETS)), -np.inf, dtype=np.float64)
    t0 = time.perf_counter()
    for n_done, rec in enumerate(test_pos.itertuples(index=False), start=1):
        if C.past_hard_stop():
            raise SystemExit("hard stop during PhaseNet scan")
        path = file_for(rec.network, rec.station, rec.event_id)
        tr = load_trace(path) if path.exists() else None
        if tr is None:
            continue
        raw = np.asarray(tr.data, dtype=np.float32)
        t_p = pd.Timestamp(rec.t_p)
        if t_p.tzinfo is None:
            t_p = t_p.tz_localize("UTC")
        chunks = []
        ks = []
        for k, off in enumerate(T.OFFSETS):
            t_end = t_p + pd.Timedelta(seconds=int(off))
            t_start = t_end - pd.Timedelta(seconds=30)
            chunk, _pad = cut_window(tr, raw, t_start)
            if chunk is None:
                continue
            chunks.append(chunk)
            ks.append(k)
        if chunks:
            scan[n_done - 1, np.array(ks, dtype=int)] = max_p(model, chunks)
        if n_done % 50 == 0:
            C.log(f"phasenet scan {n_done}/{len(test_pos)} {(time.perf_counter()-t0)/60:.1f} min")
    np.save(dest, scan)
    return scan


def write_rows(frame, scores, scan, test_pos):
    y = frame["label"].to_numpy().astype(int)
    groups = frame["group_id"].to_numpy()
    te = frame["split"].to_numpy() == "test"
    if not np.isfinite(scores[te]).all():
        raise SystemExit("PhaseNet left a non-finite test score")
    m3 = np.load(C.V13 / "scores" / "M3_tau3_mean.npy")
    if len(m3) != len(frame):
        raise SystemExit("M3 scores do not match the tau = 3 frame")
    rows = []
    point, lo, hi = add_auc(rows, y[te], scores[te], groups[te], MODEL_NAME)
    diff, dlo, dhi = C.boot_diff(y[te], m3[te], scores[te], groups[te])
    for stat, value in (("point", diff), ("ci_low", dlo), ("ci_high", dhi)):
        rows.append(C.row("paired", "difference", stat, value, tau=3, model="M3_minus_B2_PhaseNet", text=MODEL_NAME))
    neg = frame["kind"].to_numpy() == "neg_segment"
    tv = neg & frame["split"].isin(["train", "validation"]).to_numpy()
    te_neg = neg & te
    thr, hours, n_al = T.rate_threshold(scores[tv], 1.0)
    rows.append(C.row("threshold", "per_hour", "score", thr, tau=3, model=MODEL_NAME))
    rows.append(C.row("threshold", "train_val_hours", "hours", hours, tau=3, model=MODEL_NAME))
    rows.append(C.row("threshold", "train_val_alarms", "count", n_al, tau=3, model=MODEL_NAME))
    te_hours = float(te_neg.sum()) * 30.0 / 3600.0
    te_al = int(np.sum(scores[te_neg] > thr))
    rows.append(C.row("false_alarm", "same_segment", "per_hour", te_al / te_hours if te_hours else float("nan"), tau=3, model=MODEL_NAME))
    rows.append(C.row("false_alarm", "same_segment", "alarms", te_al, tau=3, model=MODEL_NAME))
    rows.append(C.row("false_alarm", "same_segment", "hours", te_hours, tau=3, model=MODEL_NAME))
    delays = []
    alerted = []
    for i in range(len(scan)):
        delay, flag = T.first_delay(scan[i], thr)
        delays.append(delay)
        alerted.append(flag)
    delays = np.asarray(delays, dtype=float)
    alerted = np.asarray(alerted, dtype=int)
    rows.append(C.row("delay", "alert", "median_s", float(np.median(delays)), tau=3, model=MODEL_NAME))
    rows.append(C.row("delay", "alert", "q25_s", float(np.percentile(delays, 25)), tau=3, model=MODEL_NAME))
    rows.append(C.row("delay", "alert", "q75_s", float(np.percentile(delays, 75)), tau=3, model=MODEL_NAME))
    rows.append(C.row("delay", "alert", "fraction", float(np.mean(alerted)), tau=3, model=MODEL_NAME))
    for limit in (10, 30, 60):
        hit = float(np.mean((alerted == 1) & (delays <= limit)))
        rows.append(C.row("delay", "hit_rate", f"within_{limit}s", hit, tau=3, model=MODEL_NAME))
    old = pd.read_csv(C.OUT / "v13_delays.csv")
    new = test_pos[["pair_id", "group_id"]].copy()
    new["delay_B2"] = delays
    new["alerted_B2"] = alerted
    merged = old.merge(new, on=["pair_id", "group_id"], how="inner")
    if len(merged) != len(old):
        raise SystemExit(f"delay join {len(merged)} of {len(old)}")
    gap = merged["delay_M3"].to_numpy() - merged["delay_B2"].to_numpy()
    med, glo, ghi = C.boot_median(gap, merged["group_id"].to_numpy())
    rows.append(C.row("delay", "paired_difference", "median_s", med, tau=3, model="M3_minus_B2_PhaseNet"))
    rows.append(C.row("delay", "paired_difference", "ci_low", glo, tau=3, model="M3_minus_B2_PhaseNet"))
    rows.append(C.row("delay", "paired_difference", "ci_high", ghi, tau=3, model="M3_minus_B2_PhaseNet"))
    merged.to_csv(C.OUT / "v15_b2_delays.csv", index=False)
    rows.append(C.row("status", "B2_EQTransformer", "not_run", 1, text="published weights take 6000 samples, longer than the 30 s window"))
    rows.append(C.row("software", "seisbench", "version_recorded", 1, text=seisbench.__version__))
    rows.append(C.row("software", "phasenet_weights", "name_recorded", 1, text=WEIGHTS_NAME))
    C.manifest_add(rows)
    C.log(f"phasenet auc {point} [{lo}, {hi}] paired {diff} [{dlo}, {dhi}]")
    C.log(f"phasenet delay median {float(np.median(delays))} M3_minus_B2 {med} [{glo}, {ghi}]")


def main():
    print(f"seisbench {seisbench.__version__}", flush=True)
    print(f"PhaseNet weights {WEIGHTS_NAME}", flush=True)
    if C.past_hard_stop():
        C.manifest_add([C.row("status", MODEL_NAME, "not_run", 1, tau=3, text="hard stop")])
        return
    model = load_phasenet()
    frame = T.read_table(C.V13 / "frame_tau3.csv")
    scores = score_frame(model, frame)
    test_pos = frame[(frame["split"] == "test") & (frame["kind"] == "positive")].reset_index(drop=True)
    scan = score_scan(model, test_pos)
    write_rows(frame, scores, scan, test_pos)


if __name__ == "__main__":
    main()
