"""Multi-station graphs on co-recorded g=10 windows. Test scores are written after validation selection."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(r"D:\SEEPS")
RES = ROOT / "results"
OUT = RES / "components" / "GNN"
sys.path.insert(0, str(RES))
sys.path.insert(0, str(RES / "components"))
from phase1e_controls import TCNWithSafeAttention  # noqa: E402
from station_gnn import StationGNN, distance_adjacency, shuffled_adjacency  # noqa: E402

EPOCHS = 15
SEEDS = (0, 1, 2, 3, 4)
MODES = ("G0", "G0b", "G1", "G2", "G3", "G4")


def km(a, b):
    r = 6371.0
    p1, p2 = np.radians(a[0]), np.radians(b[0])
    dphi = np.radians(b[0] - a[0])
    dl = np.radians(b[1] - a[1])
    h = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2 * r * np.arcsin(np.sqrt(h)))


def auc(y, s):
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, s))


class GraphNet(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.tcn = TCNWithSafeAttention()
        self.gnn = StationGNN(64, learnable=(mode == "G2")) if mode in ("G1", "G2", "G3", "G4") else None

    def embed(self, waves):
        x = torch.from_numpy(np.ascontiguousarray(waves)).unsqueeze(1)
        z = self.tcn.block3(self.tcn.block2(self.tcn.block1(x)))
        return self.tcn.attention(z).squeeze(-1)

    def score_group(self, hidden, dist, generator):
        if self.mode == "G0":
            logits = self.tcn.classifier(hidden)
            return (logits[:, 1] - logits[:, 0]).mean()
        if self.mode == "G0b":
            logits = self.tcn.classifier(hidden)
            return (logits[:, 1] - logits[:, 0]).max()
        if self.mode == "G4":
            adj = torch.zeros(hidden.shape[0], hidden.shape[0])
        elif self.mode == "G3":
            adj = shuffled_adjacency(distance_adjacency(dist), generator)
        else:
            adj = None
        logits = self.gnn(hidden, None if adj is not None else dist, adjacency=adj)
        return logits[1] - logits[0]


def load_groups():
    meta = pd.read_csv(ROOT / "continuous" / "phase3b_cache" / "meta.csv")
    x = np.memmap(ROOT / "continuous" / "phase3b_cache" / "X120.dat", dtype=np.float32, mode="r", shape=(len(meta), 120))
    use = meta[(meta.valid == 1) & (meta.kind.isin(["pos_g10", "neg_segment"]))].copy()
    use["t_start"] = pd.to_datetime(use["t_start"], utc=True, format="ISO8601")
    stations = pd.read_csv(RES / "phase0_station_metadata.csv")
    loc = {(r.network, r.station): (r.latitude, r.longitude) for r in stations.itertuples(index=False)}
    names = sorted(loc)
    groups = []
    for (split, gid, _), g in use.groupby(["split", "group_id", "t_start"], sort=False):
        rows = g.index.to_numpy()
        sta = list(zip(g.network, g.station))
        n = len(rows)
        dist = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                if sta[i] in loc and sta[j] in loc:
                    dist[i, j] = dist[j, i] = km(loc[sta[i]], loc[sta[j]])
        groups.append({
            "split": split, "group_id": gid, "rows": rows, "y": int(g.kind.iloc[0] == "pos_g10"),
            "n": n, "dist": dist, "stations": sta, "log_rms": g.log_rms.to_numpy(dtype=np.float64),
            "hour": int(g.t_start.iloc[0].hour), "dow": int(g.t_start.iloc[0].dayofweek),
            "present": np.array([1.0 if name in sta else 0.0 for name in names]),
        })
    by = {s: [g for g in groups if g["split"] == s] for s in ("train", "validation", "test")}
    idsets = {s: {g["group_id"] for g in by[s]} for s in by}
    assert idsets["train"].isdisjoint(idsets["validation"])
    assert idsets["train"].isdisjoint(idsets["test"])
    assert idsets["validation"].isdisjoint(idsets["test"])
    print({k: len(v) for k, v in by.items()}, flush=True)
    return x, by, names


def run_epoch(net, groups, xmem, opt, generator, train):
    if train:
        rng = np.random.default_rng()
        y = np.array([g["y"] for g in groups])
        pos = np.flatnonzero(y == 1)
        neg = np.flatnonzero(y == 0)
        take = rng.choice(neg, size=len(pos), replace=len(neg) < len(pos))
        order = np.concatenate([pos, take])
        rng.shuffle(order)
    else:
        order = np.arange(len(groups))
    total, seen = 0.0, 0
    scores = np.zeros(len(groups))
    net.train(train)
    grad = torch.enable_grad() if train else torch.no_grad()
    with grad:
        return _epoch_body(net, groups, xmem, opt, generator, train, order)


def _epoch_body(net, groups, xmem, opt, generator, train, order):
    total, seen = 0.0, 0
    scores = np.zeros(len(groups))
    for start in range(0, len(order), 32):
        batch = order[start:start + 32]
        rows = np.concatenate([groups[i]["rows"] for i in batch])
        waves = np.array(xmem[rows], dtype=np.float32)
        if train:
            opt.zero_grad()
        hidden = net.embed(waves)
        offset = 0
        pred_list = []
        target_list = []
        for local, i in enumerate(batch):
            n = groups[i]["n"]
            h = hidden[offset:offset + n]
            offset += n
            pred = net.score_group(h, groups[i]["dist"], generator)
            scores[i] = float(pred.detach())
            pred_list.append(pred)
            target_list.append(float(groups[i]["y"]))
        pred_t = torch.stack(pred_list)
        target_t = torch.tensor(target_list)
        loss = nn.functional.binary_cross_entropy_with_logits(pred_t, target_t)
        if train:
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            _epoch_body.last_grad = float(grad_norm)
            opt.step()
        total += float(loss.detach()) * len(batch)
        seen += len(batch)
    y = np.array([g["y"] for g in groups])
    return scores, auc(y, scores)


def fit_mode(mode, groups, xmem, seed):
    torch.manual_seed(seed)
    net = GraphNet(mode)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    generator = torch.Generator()
    generator.manual_seed(seed)
    best = {k: v.detach().clone() for k, v in net.state_dict().items()}
    best_auc = -1.0
    train = [g for g in groups["train"]]
    val = [g for g in groups["validation"] if g["n"] >= 2]
    for epoch in range(EPOCHS):
        run_epoch(net, train, xmem, opt, generator, train=True)
        scores, val_auc = run_epoch(net, val, xmem, opt, generator, train=False)
        print(mode, "seed", seed, "epoch", epoch + 1, "val", val_auc, "score_std", float(np.std(scores)), "grad", getattr(_epoch_body, "last_grad", None), flush=True)
        if np.isfinite(val_auc) and val_auc > best_auc:
            best_auc = val_auc
            best = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best)
    return net, best_auc


def predict(net, groups, xmem, seed):
    generator = torch.Generator()
    generator.manual_seed(seed)
    scores, _ = run_epoch(net, groups, xmem, opt=None, generator=generator, train=False)
    return scores


def control_matrix(groups, names):
    rows, y, gid = [], [], []
    for g in groups:
        rms = np.zeros(len(names))
        # log_rms follows the station order in the group, not `names`; store the mean and the set.
        rows.append(np.concatenate([g["present"], [g["log_rms"].mean(), g["hour"] / 23, g["dow"] / 6, g["n"]]]))
        y.append(g["y"])
        gid.append(g["group_id"])
    return np.vstack(rows), np.array(y), np.array(gid)


def max_corr(waves):
    best = 0.0
    centered = waves - waves.mean(axis=1, keepdims=True)
    norm = np.sqrt((centered ** 2).sum(axis=1)) + 1e-8
    for i in range(len(waves)):
        for j in range(i + 1, len(waves)):
            for lag in range(-10, 11):
                if lag < 0:
                    a, b = centered[i, -lag:], centered[j, :lag]
                    na, nb = norm[i], norm[j]
                elif lag > 0:
                    a, b = centered[i, :-lag], centered[j, lag:]
                    na, nb = norm[i], norm[j]
                else:
                    a, b = centered[i], centered[j]
                    na, nb = norm[i], norm[j]
                best = max(best, abs(float(np.dot(a, b) / (na * nb))))
    return best


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    xmem, groups, names = load_groups()
    global EPOCHS, SEEDS, MODES
    if os.environ.get("GNN_SMOKE") == "1":
        EPOCHS, SEEDS, MODES = 2, (0, 2), ("G0",)
        for split in groups:
            pos = [g for g in groups[split] if g["y"] == 1][:300]
            neg = [g for g in groups[split] if g["y"] == 0][:300]
            groups[split] = pos + neg
    test = [g for g in groups["test"] if g["n"] >= 2]
    val = [g for g in groups["validation"] if g["n"] >= 2]
    y_te = np.array([g["y"] for g in test])
    c_te = np.array([g["group_id"] for g in test])
    store = {}
    val_auc = {}
    for mode in MODES:
        acc = []
        vacc = []
        for seed in SEEDS:
            net, va = fit_mode(mode, groups, xmem, seed)
            acc.append(predict(net, test, xmem, seed))
            vacc.append(va)
            if mode == "G1" and seed == 0:
                torch.save(net.state_dict(), OUT / "g1_seed0.pt")
                dropout(net, test, xmem, seed)
        store[mode] = np.mean(np.vstack(acc), axis=0)
        val_auc[mode] = float(np.mean(vacc))
    # controls and handcrafted baseline
    xtr, ytr, _ = control_matrix([g for g in groups["train"] if g["n"] >= 2], names)
    xva, yva, _ = control_matrix(val, names)
    xte, _, _ = control_matrix(test, names)
    pieces = {
        "station_set": (0, len(names)),
        "log_rms": (len(names), len(names) + 1),
        "hour": (len(names) + 1, len(names) + 2),
        "day": (len(names) + 2, len(names) + 3),
    }
    for name, (a, b) in pieces.items():
        pred, pred_va = [], []
        for seed in SEEDS:
            clf = LogisticRegression(max_iter=500, random_state=seed)
            clf.fit(xtr[:, a:b], ytr)
            pred.append(clf.predict_proba(xte[:, a:b])[:, 1])
            pred_va.append(auc(yva, clf.predict_proba(xva[:, a:b])[:, 1]))
        store[name] = np.mean(np.vstack(pred), axis=0)
        val_auc[name] = float(np.mean(pred_va))
    hand, hand_va = [], []
    feat = {}
    for split, subset in (("train", [g for g in groups["train"] if g["n"] >= 2]), ("validation", val), ("test", test)):
        feat[split] = np.array([max_corr(np.array(xmem[g["rows"]])) for g in subset]).reshape(-1, 1)
    y_hand = {"train": np.array([g["y"] for g in groups["train"] if g["n"] >= 2]), "validation": np.array([g["y"] for g in val])}
    for seed in SEEDS:
        gbm = GradientBoostingClassifier(n_estimators=50, max_depth=2, random_state=seed)
        gbm.fit(feat["train"], y_hand["train"])
        hand.append(gbm.predict_proba(feat["test"])[:, 1])
        hand_va.append(auc(y_hand["validation"], gbm.predict_proba(feat["validation"])[:, 1]))
    store["handcrafted_xcorr_gbm"] = np.mean(np.vstack(hand), axis=0)
    val_auc["handcrafted_xcorr_gbm"] = float(np.mean(hand_va))
    rng = np.random.default_rng(0)
    rows, paired = [], []
    for name, scores in store.items():
        point, lo, hi = boot(y_te, scores, c_te, rng)
        rows.append({"model": name, "eval": "test_at_least_2_stations", "auc": point, "boot_p2.5": lo, "boot_p97.5": hi, "validation_auc": val_auc[name]})
    for nbin, lo_n, hi_n in (("1", 1, 1), ("2", 2, 2), ("3+", 3, 99)):
        for mode in ("G0", "G1"):
            if mode not in store:
                continue
            # station-count curve uses the same test scores restricted by n
            mask = np.array([lo_n <= g["n"] <= hi_n for g in test])
            if mask.sum() < 20 or len(np.unique(y_te[mask])) < 2:
                rows.append({"model": mode, "eval": "n_stations_" + nbin, "auc": None, "n": int(mask.sum())})
                continue
            point, lo, hi = boot(y_te[mask], store[mode][mask], c_te[mask], rng)
            rows.append({"model": mode, "eval": "n_stations_" + nbin, "auc": point, "boot_p2.5": lo, "boot_p97.5": hi, "n": int(mask.sum())})
    best_control = max(("station_set", "log_rms", "hour", "day"), key=lambda n: val_auc[n])
    for left in ("G1", "G2"):
        for right in ("G0", "G3", best_control):
            lo, hi, mean = paired_boot(y_te, store[left], store[right], c_te, rng)
            paired.append({"contrast": f"{left} minus {right}", "auc_diff_mean": mean, "diff_p2.5": lo, "diff_p97.5": hi, "beats": bool(mean >= 0.03 and lo > 0)})
    pd.DataFrame(rows).to_csv(OUT / "gnn_auc.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT / "gnn_paired.csv", index=False)
    report(rows, paired, val_auc)


def report(rows, paired, val_auc):
    """Write the figure and the decision from tables that are already computed."""
    best_control = max(("station_set", "log_rms", "hour", "day"), key=lambda n: val_auc[n])
    fig, ax = plt.subplots(figsize=(8, 4))
    show = pd.DataFrame(rows)
    show = show[show["eval"] == "test_at_least_2_stations"]
    ax.bar(show.model, show.auc)
    ax.tick_params(axis="x", rotation=90)
    ax.set_ylabel("AUC")
    ax.set_title("multi-station test, at least 2 stations")
    fig.tight_layout()
    fig.savefig(OUT / "fig14_auc.png", dpi=120)
    plt.close(fig)
    passed = False
    for model in ("G1", "G2"):
        need = {f"{model} minus G0", f"{model} minus G3", f"{model} minus {best_control}"}
        got = {r["contrast"] for r in paired if bool(r["beats"]) is True or r["beats"] == "True"}
        if need <= got:
            passed = True
    reason = "credited" if passed else "no evidence that inter-station coupling improves the classification beyond averaging single-station scores"
    payload = {"id": "GNN", "passed": passed, "reason": reason, "numbers": {"best_control": best_control, "validation_auc": val_auc}}
    (OUT / "decision_GNN.json").write_text(json.dumps(payload), encoding="utf-8")
    print("done", passed, best_control, flush=True)


def boot(y, s, clusters, rng, n=1000):
    ids = pd.unique(clusters)
    groups = {cid: np.flatnonzero(clusters == cid) for cid in ids}
    keys = list(groups)
    point = auc(y, s)
    draws = []
    for _ in range(n):
        idx = np.concatenate([groups[keys[i]] for i in rng.choice(len(keys), size=len(keys), replace=True)])
        draws.append(auc(y[idx], s[idx]))
    draws = np.array([d for d in draws if np.isfinite(d)])
    lo, hi = np.percentile(draws, [2.5, 97.5]) if len(draws) else (np.nan, np.nan)
    return point, float(lo), float(hi)


def paired_boot(y, a, b, clusters, rng, n=1000):
    ids = pd.unique(clusters)
    groups = {cid: np.flatnonzero(clusters == cid) for cid in ids}
    keys = list(groups)
    draws = []
    for _ in range(n):
        idx = np.concatenate([groups[keys[i]] for i in rng.choice(len(keys), size=len(keys), replace=True)])
        draws.append(auc(y[idx], a[idx]) - auc(y[idx], b[idx]))
    draws = np.array([d for d in draws if np.isfinite(d)])
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)), float(np.mean(draws))


def dropout(net, test, xmem, seed):
    rows = []
    stations = sorted({st for g in test for st in g["stations"]})
    for station in stations:
        kept = []
        for g in test:
            if station not in g["stations"] or g["n"] < 2:
                continue
            idx = [i for i, st in enumerate(g["stations"]) if st != station]
            if not idx:
                continue
            kept.append({**g, "rows": g["rows"][idx], "n": len(idx), "dist": g["dist"][np.ix_(idx, idx)], "stations": [g["stations"][i] for i in idx]})
        if len(kept) < 20:
            continue
        scores = predict(net, kept, xmem, seed)
        y = np.array([g["y"] for g in kept])
        rows.append({"dropped_station": ".".join(map(str, station)), "n_groups": len(kept), "auc": auc(y, scores), "model": "G1_seed0"})
    pd.DataFrame(rows).to_csv(OUT / "dropout.csv", index=False)


if __name__ == "__main__":
    main()
