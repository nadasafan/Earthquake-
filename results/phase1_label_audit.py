"""Phase 1 items 1a-1c. Reads Phase 0 onset table; writes only under results/."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

OUT = r"D:\SEEPS\results"
SR, WINDOW, HORIZON, MAX_LEN = 100, 3000, 12000, 60000
SPLIT = pd.Timestamp("2024-02-15")

sta = pd.read_csv(os.path.join(OUT, "phase0_stalta_event_index.csv") if False else rf"{OUT}\phase0_stalta_event_index.csv",
                  parse_dates=["t0"])

rows = []
for rec in sta.itertuples(index=False):
    ev = int(rec.event_index)
    sig_len = min(int(rec.npts), MAX_LEN)
    split = "T1_future" if pd.Timestamp(rec.t0) >= SPLIT else "train_past"
    for s in range(0, sig_len - WINDOW - HORIZON, SR):
        has = ev >= 0
        positive = has and (s <= ev <= s + WINDOW + HORIZON)
        if positive:
            inside = s <= ev < s + WINDOW
            kind = "pos_onset_inside_window" if inside else "pos_onset_after_window_end"
        elif not has:
            kind = "neg_no_onset_in_clip"
        elif ev < s:
            kind = "neg_post_onset_coda"
        elif ev > s + WINDOW + HORIZON:
            kind = "neg_pre_onset_gt_120s"
        else:
            kind = "neg_other"
        rows.append((
            rec.filename, rec.event_id, rec.station, split, s / SR, ev,
            int(positive), kind, float(rec.trigger_time_s) if has else np.nan,
        ))

w = pd.DataFrame(rows, columns=[
    "filename", "event_id", "station", "split", "start_s", "event_index",
    "positive", "kind", "onset_s",
])
assert (w.kind == "neg_other").sum() == 0

# ---- 1a / 1b counts per split ----
order_kinds = [
    "pos_onset_inside_window",
    "pos_onset_after_window_end",
    "neg_post_onset_coda",
    "neg_no_onset_in_clip",
    "neg_pre_onset_gt_120s",
]
parts = [("all", w)] + [(name, w[w.split == name]) for name in ("train_past", "T1_future")]
count_rows = []
for name, df in parts:
    n = len(df)
    n_pos = int(df.positive.sum())
    n_neg = n - n_pos
    inside = int((df.kind == "pos_onset_inside_window").sum())
    after = int((df.kind == "pos_onset_after_window_end").sum())
    coda = int((df.kind == "neg_post_onset_coda").sum())
    quiet = int((df.kind == "neg_no_onset_in_clip").sum())
    early = int((df.kind == "neg_pre_onset_gt_120s").sum())
    count_rows.append({
        "split": name,
        "n_windows": n,
        "n_clusters": int(df.event_id.nunique()),
        "n_clips": int(df.filename.nunique()),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "positive_fraction": n_pos / n,
        "pos_onset_inside_30s_window": inside,
        "pos_onset_strictly_after_window_end": after,
        "frac_positives_that_contain_onset": inside / n_pos if n_pos else None,
        "frac_positives_onset_after_window_end": after / n_pos if n_pos else None,
        "neg_i_post_onset_coda": coda,
        "neg_ii_clip_with_no_onset": quiet,
        "neg_iii_pre_onset_gt_120s_before_onset": early,
        "frac_neg_coda": coda / n_neg if n_neg else None,
        "frac_neg_no_onset_clip": quiet / n_neg if n_neg else None,
        "frac_neg_early_pre_onset": early / n_neg if n_neg else None,
        "frac_neg_coda_or_no_onset_clip": (coda + quiet) / n_neg if n_neg else None,
    })
counts = pd.DataFrame(count_rows)
counts.to_csv(rf"{OUT}\phase1_1a_1b_counts.csv", index=False)

# Clips: does any positive window contain the onset?
clip_rows = []
for (fn, split, eid, onset), g in w.groupby(["filename", "split", "event_id", "onset_s"], dropna=False):
    pos = g[g.positive == 1]
    clip_rows.append({
        "filename": fn,
        "split": split,
        "event_id": eid,
        "onset_s": onset,
        "has_onset": bool(pd.notna(onset)),
        "n_pos": int(len(pos)),
        "n_pos_containing_onset": int((pos.kind == "pos_onset_inside_window").sum()) if len(pos) else 0,
        "n_neg_coda": int((g.kind == "neg_post_onset_coda").sum()),
        "n_neg_early": int((g.kind == "neg_pre_onset_gt_120s").sum()),
    })
clips = pd.DataFrame(clip_rows)
clips.to_csv(rf"{OUT}\phase1_clip_onset_geometry.csv", index=False)

# Onset-time distribution (one row per clip that has an onset)
on = sta.loc[sta.event_index >= 0, ["filename", "event_id", "station", "t0", "trigger_time_s", "event_index"]].copy()
on["split"] = np.where(on.t0 >= SPLIT, "T1_future", "train_past")
bins = list(range(0, 250, 10))
on["onset_bin_s"] = pd.cut(on.trigger_time_s, bins=bins, right=False)
hist = on.groupby(["split", "onset_bin_s"], observed=False).size().rename("n_clips").reset_index()
hist_all = on.groupby("onset_bin_s", observed=False).size().rename("n_clips").reset_index()
hist_all.insert(0, "split", "all")
hist = pd.concat([hist_all, hist], ignore_index=True)
hist.to_csv(rf"{OUT}\phase1_onset_histogram.csv", index=False)

def pct(series):
    qs = [0, 5, 10, 25, 50, 75, 90, 95, 100]
    return {f"p{q}": float(np.percentile(series, q)) for q in qs}

onset_summary = {
    "n_clips_with_onset": int(len(on)),
    "n_clips_without_onset": int((sta.event_index < 0).sum()),
    "onset_s_all": pct(on.trigger_time_s),
    "onset_s_train": pct(on.loc[on.split == "train_past", "trigger_time_s"]),
    "onset_s_T1": pct(on.loc[on.split == "T1_future", "trigger_time_s"]),
    "frac_onsets_in_90_to_150s": float(((on.trigger_time_s >= 90) & (on.trigger_time_s < 150)).mean()),
    "frac_onsets_after_119s_never_inside_a_window": float((on.trigger_time_s >= 119).mean()),
    "clips_with_onset_whose_positives_include_an_inside_window": int(((clips.has_onset) & (clips.n_pos_containing_onset > 0)).sum()),
    "clips_with_onset_and_no_window_contains_it": int(((clips.has_onset) & (clips.n_pos > 0) & (clips.n_pos_containing_onset == 0)).sum()),
}

# Among no-onset clips, how many clusters still have an onset on another station?
no_on = sta.loc[sta.event_index < 0, "event_id"]
clusters_with_onset = set(sta.loc[sta.event_index >= 0, "event_id"])
onset_summary["no_onset_clips"] = int(len(no_on))
onset_summary["no_onset_clips_in_a_cluster_that_has_an_onset_elsewhere"] = int(no_on.isin(clusters_with_onset).sum())
onset_summary["no_onset_clips_in_a_cluster_with_no_onset_anywhere"] = int((~no_on.isin(clusters_with_onset)).sum())

# ---- 1c position-only, fit on train clusters, score T1. No onset time used. ----
train = w[w.split == "train_past"]
test = w[w.split == "T1_future"]
# empirical P(y=1 | integer second), train only
rate = train.groupby(train.start_s.round().astype(int)).positive.mean()
base = float(train.positive.mean())

def lookup(starts):
    keys = starts.round().astype(int)
    return keys.map(rate).fillna(base).to_numpy(dtype=float)

# logistic on offset, and on offset + offset^2
lr1 = LogisticRegression(max_iter=200)
lr1.fit(train[["start_s"]], train.positive)
lr2 = LogisticRegression(max_iter=200)
X2_tr = np.column_stack([train.start_s, train.start_s ** 2])
lr2.fit(X2_tr, train.positive)

scores = {
    "empirical_rate_by_offset": (
        lookup(train.start_s), lookup(test.start_s),
    ),
    "logistic_offset": (
        lr1.predict_proba(train[["start_s"]])[:, 1],
        lr1.predict_proba(test[["start_s"]])[:, 1],
    ),
    "logistic_offset_and_square": (
        lr2.predict_proba(X2_tr)[:, 1],
        lr2.predict_proba(np.column_stack([test.start_s, test.start_s ** 2]))[:, 1],
    ),
    "raw_offset_seconds": (
        train.start_s.to_numpy(dtype=float),
        test.start_s.to_numpy(dtype=float),
    ),
}

def safe_auc(y, s):
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, s))

def safe_ap(y, s):
    if len(np.unique(y)) < 2:
        return None
    return float(average_precision_score(y, s))

# cluster bootstrap of the FIXED test scores (model not refit)
rng = np.random.default_rng(0)
test = test.copy()
test["score_lookup"] = scores["empirical_rate_by_offset"][1]
test["score_lr"] = scores["logistic_offset"][1]
test["score_lr2"] = scores["logistic_offset_and_square"][1]
clusters = test.event_id.unique()
# pre-index windows by cluster
groups = {c: test[test.event_id == c] for c in clusters}

def boot_auc(col, n=1000):
    vals = []
    for _ in range(n):
        draw = rng.choice(clusters, size=len(clusters), replace=True)
        parts = [groups[c] for c in draw]
        b = pd.concat(parts, ignore_index=True)
        a = safe_auc(b.positive.to_numpy(), b[col].to_numpy())
        if a is not None:
            vals.append(a)
    arr = np.asarray(vals)
    return {
        "n_boot": int(len(arr)),
        "auc_p2.5": float(np.percentile(arr, 2.5)),
        "auc_p50": float(np.percentile(arr, 50)),
        "auc_p97.5": float(np.percentile(arr, 97.5)),
    }

pos_rows = []
boot = {}
for name, (str_, ste) in scores.items():
    pos_rows.append({
        "model": name,
        "features": "window start offset in the clip only",
        "fit_on": "127 train clusters (onset time not a feature)",
        "train_roc_auc": safe_auc(train.positive.to_numpy(), str_),
        "T1_roc_auc": safe_auc(test.positive.to_numpy(), ste),
        "train_pr_auc": safe_ap(train.positive.to_numpy(), str_),
        "T1_pr_auc": safe_ap(test.positive.to_numpy(), ste),
        "T1_positive_fraction": float(test.positive.mean()),
        "train_positive_fraction": float(train.positive.mean()),
    })
boot["empirical_rate_by_offset"] = boot_auc("score_lookup")
boot["logistic_offset"] = boot_auc("score_lr")
boot["logistic_offset_and_square"] = boot_auc("score_lr2")
for row in pos_rows:
    b = boot.get(row["model"])
    if b:
        row.update(b)

pos = pd.DataFrame(pos_rows)
pos.to_csv(rf"{OUT}\phase1_1c_position_baseline.csv", index=False)

# positive rate by offset, train and T1
rate_tbl = []
for split_name, df in (("train_past", train), ("T1_future", test)):
    g = df.groupby(df.start_s.round().astype(int)).positive.agg(["mean", "sum", "count"])
    g = g.reset_index().rename(columns={"start_s": "start_s", "mean": "positive_rate", "sum": "n_pos", "count": "n"})
    g.insert(0, "split", split_name)
    rate_tbl.append(g)
rates = pd.concat(rate_tbl, ignore_index=True)
rates.to_csv(rf"{OUT}\phase1_positive_rate_by_offset.csv", index=False)

# logistic coefficients for the write-up
coef = {
    "logistic_offset_coef_per_second": float(lr1.coef_[0, 0]),
    "logistic_offset_intercept": float(lr1.intercept_[0]),
    "logistic_quad_coef_offset": float(lr2.coef_[0, 0]),
    "logistic_quad_coef_offset2": float(lr2.coef_[0, 1]),
    "logistic_quad_intercept": float(lr2.intercept_[0]),
    "n_distinct_train_offsets": int(rate.shape[0]),
    "train_rate_min": float(rate.min()),
    "train_rate_max": float(rate.max()),
    "T1_rate_min": float(test.groupby(test.start_s.round().astype(int)).positive.mean().min()),
    "T1_rate_max": float(test.groupby(test.start_s.round().astype(int)).positive.mean().max()),
}

summary = {
    "counts": counts.to_dict(orient="records"),
    "onset": onset_summary,
    "position": pos.to_dict(orient="records"),
    "coef": coef,
    "n_windows_check": int(len(w)),
    "neg_sum_check": {
        name: int(counts.loc[counts.split == name, ["neg_i_post_onset_coda", "neg_ii_clip_with_no_onset", "neg_iii_pre_onset_gt_120s_before_onset"]].sum(axis=1).iloc[0])
        for name in counts.split
    },
}
with open(rf"{OUT}\phase1_1abc.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, default=str)

print(counts.to_string(index=False))
print("--- onset ---")
print(json.dumps(onset_summary, indent=2))
print("--- position ---")
print(pos.to_string(index=False))
print("--- coef ---")
print(coef)
