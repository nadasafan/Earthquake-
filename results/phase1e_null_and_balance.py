"""Follow-up for Phase 1e. Independent cluster-label null, and the station-balanced
evaluation on the four T1 stations that have both classes. Does not refit the
published models except one TCN trained on independent cluster bits.
"""
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# reuse the network definition
import importlib.util
spec = importlib.util.spec_from_file_location("p1e", r"D:\SEEPS\results\phase1e_controls.py")
p1e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p1e)

OUT = Path(r"D:\SEEPS\results")
SEED = 0
meta = pd.read_csv(OUT / "phase1e_window_meta.csv")
scores = pd.read_csv(OUT / "phase1e_t1_scores.csv")
tr = meta.split == "train_past"
te = meta.split == "T1_future"
ytr = meta.loc[tr, "positive"].to_numpy()
yte = scores.positive.to_numpy()
assert len(yte) == int(te.sum())

def auc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, s))

# STA/LTA only where the 100 s LTA has reached the window end (start >= 70 s)
sub = scores.start_s >= 70
print("stalta AUC on start>=70", auc(yte[sub], scores.loc[sub, "stalta_max"]), "n", int(sub.sum()), "pos", int(yte[sub].sum()))
print("stalta AUC all", auc(yte, scores.stalta_max))

# Four stations with both classes on T1
both = ["ARLS", "BTLS", "JNKS", "SHLS"]
m4 = scores.station.isin(both).to_numpy()
print("four-station TCN raw", auc(yte[m4], scores.p_tcn_raw[m4]),
      "z", auc(yte[m4], scores.p_tcn_z[m4]),
      "logrms", auc(yte[m4], scores.p_log_rms[m4]),
      "station", auc(yte[m4], scores.p_station[m4]))

rng = np.random.default_rng(SEED)
k = 32  # min T1 class count among the four stations (BTLS has 32 positives)
draws = {name: [] for name in ("station", "log_rms", "tcn_raw", "tcn_z")}
col = {"station": "p_station", "log_rms": "p_log_rms", "tcn_raw": "p_tcn_raw", "tcn_z": "p_tcn_z"}
groups = {}
for st in both:
    idx = np.flatnonzero(scores.station.to_numpy() == st)
    groups[st] = (idx[yte[idx] == 1], idx[yte[idx] == 0])
for _ in range(200):
    take = []
    for st, (ip, inn) in groups.items():
        take.append(rng.choice(ip, k, replace=False))
        take.append(rng.choice(inn, k, replace=False))
    take = np.concatenate(take)
    for name, c in col.items():
        draws[name].append(auc(yte[take], scores[c].to_numpy()[take]))
bal_rows = []
for name, vals in draws.items():
    v = np.array(vals, dtype=float)
    bal_rows.append({
        "stations": "ARLS,BTLS,JNKS,SHLS",
        "k_per_class": k,
        "n_rep": 200,
        "model": name,
        "auc_mean": float(v.mean()),
        "auc_p2.5": float(np.percentile(v, 2.5)),
        "auc_p97.5": float(np.percentile(v, 97.5)),
    })
pd.DataFrame(bal_rows).to_csv(OUT / "phase1e_station_balanced.csv", index=False)
print(pd.DataFrame(bal_rows).to_string(index=False))

# Independent cluster bits, logistic, 200 draws.
# Every window in a cluster receives one Bernoulli bit, probability = training positive rate.
base = float(ytr.mean())
train = meta.loc[tr, ["event_id", "log_rms", "station"]].reset_index(drop=True)
stations = sorted(meta.station.unique())
eye = {s: i for i, s in enumerate(stations)}
def onehot(vals):
    m = np.zeros((len(vals), len(stations)))
    for i, s in enumerate(vals):
        m[i, eye[s]] = 1
    return m
xtr_r = train.log_rms.to_numpy().reshape(-1, 1)
xte_r = scores.log_rms.to_numpy().reshape(-1, 1)
xtr_s = onehot(train.station.to_numpy())
xte_s = onehot(scores.station.to_numpy())
clusters = train.event_id.to_numpy()
uniq = np.unique(clusters)
rng = np.random.default_rng(1)
rows = []
store = {"log_rms": [], "station_onehot": [], "agree": []}
for i in range(200):
    bits = {c: int(rng.random() < base) for c in uniq}
    yp = np.array([bits[c] for c in clusters])
    store["agree"].append(float(np.mean(yp == ytr)))
    if len(np.unique(yp)) < 2:
        continue
    for key, xa, xb in (("log_rms", xtr_r, xte_r), ("station_onehot", xtr_s, xte_s)):
        clf = LogisticRegression(max_iter=400, random_state=SEED)
        clf.fit(xa, yp)
        store[key].append(auc(yte, clf.decision_function(xb)))
for key in ("log_rms", "station_onehot"):
    v = np.array(store[key], dtype=float)
    rows.append({
        "null": "independent_bernoulli_bit_per_cluster",
        "model": key,
        "n_perm": int(len(v)),
        "auc_mean": float(v.mean()),
        "auc_p2.5": float(np.percentile(v, 2.5)),
        "auc_p50": float(np.percentile(v, 50)),
        "auc_p97.5": float(np.percentile(v, 97.5)),
        "mean_train_label_agreement": float(np.mean(store["agree"])),
    })
print(pd.DataFrame(rows).to_string(index=False))

# One TCN on one such draw
bits = {c: int(rng.random() < base) for c in uniq}
yp = np.array([bits[c] for c in clusters], dtype=np.int64)
print("tcn null agreement", float(np.mean(yp == ytr)), "pos rate", float(yp.mean()))
X = np.load(OUT / "phase1e_Xraw.npy")
Xtr = X[tr.to_numpy()]
Xte = X[te.to_numpy()]
print("training null TCN", flush=True)
net, losses = p1e.train_tcn(Xtr, yp, SEED)
pred = p1e.predict(net, Xte)
a = auc(yte, pred)
print("independent-bit TCN T1 AUC", a, flush=True)
rows.append({
    "null": "independent_bernoulli_bit_per_cluster",
    "model": "tcn_raw_one_draw",
    "n_perm": 1,
    "auc_mean": a,
    "auc_p2.5": None,
    "auc_p50": None,
    "auc_p97.5": None,
    "mean_train_label_agreement": float(np.mean(yp == ytr)),
    "losses_last": losses[-1],
})
pd.DataFrame(rows).to_csv(OUT / "phase1e_permutation_independent.csv", index=False)
torch.save(net.state_dict(), OUT / "phase1e_tcn_raw_independent_bit.pt")
print("saved", flush=True)
