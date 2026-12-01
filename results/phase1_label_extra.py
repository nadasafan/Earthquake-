"""Extra 1a/1b diagnostics: lead time of positives, and a clip-level score that is not the 1c model."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

OUT = r"D:\SEEPS\results"
w = pd.read_csv(rf"{OUT}\phase1_clip_onset_geometry.csv")
# rebuild window table lightly from the geometry file? We didn't save windows.
# Recompute lead from the same loop is already in memory if we re-read onsets.
# Faster: reconstruct from phase1 is not saved at window level. Re-loop is 1s.
import json
sta = pd.read_csv(rf"{OUT}\phase0_stalta_event_index.csv", parse_dates=["t0"])
SR, WINDOW, HORIZON, MAX_LEN = 100, 3000, 12000, 60000
SPLIT = pd.Timestamp("2024-02-15")
print("min event_index among triggers", int(sta.loc[sta.event_index >= 0, "event_index"].min()))
print("max event_index", int(sta.event_index.max()))

leads = []  # (split, lead_s) for positives only
y = []
clip_score = []  # 1 if clip has onset
split = []
for rec in sta.itertuples(index=False):
    ev = int(rec.event_index)
    sig_len = min(int(rec.npts), MAX_LEN)
    sp = "T1_future" if pd.Timestamp(rec.t0) >= SPLIT else "train_past"
    has = ev >= 0
    for s in range(0, sig_len - WINDOW - HORIZON, SR):
        positive = has and (s <= ev <= s + WINDOW + HORIZON)
        y.append(int(positive))
        clip_score.append(int(has))
        split.append(sp)
        if positive:
            lead = (ev - (s + WINDOW)) / SR
            leads.append((sp, lead))

lead = pd.DataFrame(leads, columns=["split", "lead_s"])
# lead < 0: onset inside window (window end is after onset)
bins = [-1e9, 0, 10, 30, 60, 120, 1e9]
labels = ["inside_window_lead<0", "0_to_10s_after_end", "10_to_30s", "30_to_60s", "60_to_120s", ">120s"]
lead["bin"] = pd.cut(lead.lead_s, bins=bins, right=False, labels=labels)
rows = []
for name, df in [("all", lead), ("train_past", lead[lead.split == "train_past"]), ("T1_future", lead[lead.split == "T1_future"])]:
    vc = df["bin"].value_counts().reindex(labels).fillna(0).astype(int)
    rec = {"split": name, "n_positive": int(len(df)), "lead_s_p50": float(df.lead_s.median()), "lead_s_p25": float(df.lead_s.quantile(0.25)), "lead_s_p75": float(df.lead_s.quantile(0.75))}
    for lab, n in vc.items():
        rec[str(lab)] = int(n)
        rec["frac_" + str(lab)] = float(n / len(df)) if len(df) else None
    rows.append(rec)
out = pd.DataFrame(rows)
out.to_csv(rf"{OUT}\phase1_1a_lead_time.csv", index=False)
print(out.to_string(index=False))

y = np.asarray(y)
clip_score = np.asarray(clip_score)
split = np.asarray(split)
for name, m in [("all", np.ones(len(y), dtype=bool)), ("train_past", split == "train_past"), ("T1_future", split == "T1_future")]:
    print(name, "AUC of clip-has-onset (NOT a valid test-time feature)", round(roc_auc_score(y[m], clip_score[m]), 4),
          "accuracy", round(((clip_score[m] == y[m]).mean()), 4))
