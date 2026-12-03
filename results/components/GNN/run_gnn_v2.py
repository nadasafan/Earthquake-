"""Train run 2 of the station graph on the common-clock samples.

Amendment 3. The decision uses epoch 15. The max-validation checkpoint is
stored and is not the decision. decision_GNN.json is not written.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(r"D:\SEEPS\results\components\GNN")))
import run_gnn as g

OUT = g.OUT / "run2"
MODES = ("G0", "G1", "G2", "G3", "G4")
CONTROLS = ("station_set", "log_rms", "hour", "day")
STOP = datetime(2026, 12, 4, 16, 0, tzinfo=timezone.utc)


def past_stop():
    return datetime.now(timezone.utc) >= STOP


def load():
    meta = pd.read_csv(OUT / "meta.csv")
    xmem = np.memmap(OUT / "X120.dat", dtype=np.float32, mode="r", shape=(len(meta), 120))
    meta["t_start"] = pd.to_datetime(meta.t_start, utc=True, format="ISO8601")
    stations = pd.read_csv(g.RES / "phase0_station_metadata.csv")
    loc = {(r.network, r.station): (r.latitude, r.longitude) for r in stations.itertuples(index=False)}
    names = sorted(loc)
    groups = []
    for (_, event_id, _, _), part in meta.groupby(["split", "event_id", "t_start", "kind"], sort=False):
        rows = part.index.to_numpy()
        sta = list(zip(part.network, part.station))
        n = len(rows)
        dist = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                if sta[i] in loc and sta[j] in loc:
                    dist[i, j] = dist[j, i] = g.km(loc[sta[i]], loc[sta[j]])
        t = part.t_start.iloc[0]
        groups.append({
            "split": part.split.iloc[0],
            "event_id": event_id,
            "rows": rows,
            "y": int(part.kind.iloc[0] == "pos_aligned"),
            "n": n,
            "dist": dist,
            "stations": sta,
            "log_rms": part.log_rms.to_numpy(dtype=np.float64),
            "hour": int(t.hour),
            "dow": int(t.dayofweek),
            "present": np.array([1.0 if name in sta else 0.0 for name in names]),
        })
    by = {s: [item for item in groups if item["split"] == s] for s in ("train", "validation", "test")}
    print({k: (len(v), int(sum(i["y"] for i in v))) for k, v in by.items()}, flush=True)
    return xmem, by, names


def fit_both(mode, groups, xmem, seed):
    torch.manual_seed(seed)
    net = g.GraphNet(mode)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    generator = torch.Generator()
    generator.manual_seed(seed)
    best = {k: v.detach().clone() for k, v in net.state_dict().items()}
    best_auc, best_epoch = -1.0, 0
    train = list(groups["train"])
    val = list(groups["validation"])
    for epoch in range(g.EPOCHS):
        g.run_epoch(net, train, xmem, opt, generator, train=True)
        scores, val_auc = g.run_epoch(net, val, xmem, opt, generator, train=False)
        print(mode, "seed", seed, "epoch", epoch + 1, "val", val_auc,
              "score_std", float(np.std(scores)), "grad", getattr(g._epoch_body, "last_grad", None), flush=True)
        if np.isfinite(val_auc) and val_auc > best_auc:
            best_auc = float(val_auc)
            best_epoch = epoch + 1
            best = {k: v.detach().clone() for k, v in net.state_dict().items()}
    last = {k: v.detach().clone() for k, v in net.state_dict().items()}
    return net, best, last, best_auc, best_epoch


def score_of(net, state, groups, xmem, seed):
    net.load_state_dict(state)
    generator = torch.Generator()
    generator.manual_seed(seed)
    scores, _ = g.run_epoch(net, groups, xmem, opt=None, generator=generator, train=False)
    return scores


def control_scores(groups, names):
    def matrix(part):
        rows = []
        for item in part:
            rows.append(np.concatenate([item["present"], [item["log_rms"].mean(), item["hour"] / 23, item["dow"] / 6]]))
        return np.vstack(rows)

    pieces = {
        "station_set": (0, len(names)),
        "log_rms": (len(names), len(names) + 1),
        "hour": (len(names) + 1, len(names) + 2),
        "day": (len(names) + 2, len(names) + 3),
    }
    x = {split: matrix(groups[split]) for split in groups}
    ytr = np.array([item["y"] for item in groups["train"]])
    out = {}
    val_auc = {}
    for name, (a, b) in pieces.items():
        pred, pred_va = [], []
        for seed in g.SEEDS:
            clf = LogisticRegression(max_iter=500, random_state=seed)
            clf.fit(x["train"][:, a:b], ytr)
            pred.append(clf.predict_proba(x["test"][:, a:b])[:, 1])
            pred_va.append(g.auc(np.array([item["y"] for item in groups["validation"]]), clf.predict_proba(x["validation"][:, a:b])[:, 1]))
        out[name] = np.mean(np.vstack(pred), axis=0)
        val_auc[name] = float(np.mean(pred_va))
    return out, val_auc


def decide(store, val_auc, y, clusters):
    rng = np.random.default_rng(0)
    rows, paired = [], []
    for name, pack in store.items():
        for which in ("epoch15", "best"):
            point, lo, hi = g.boot(y, pack[which], clusters, rng)
            rows.append({
                "model": name, "checkpoint": which, "eval": "test",
                "auc": point, "boot_p2.5": lo, "boot_p97.5": hi,
                "validation_auc": val_auc[name][which],
            })
    for left in ("G1", "G2"):
        for right in ("G0", "G3", *CONTROLS):
            lo, hi, mean = g.paired_boot(y, store[left]["epoch15"], store[right]["epoch15"], clusters, rng)
            paired.append({
                "contrast": f"{left} minus {right}",
                "checkpoint": "epoch15",
                "auc_diff_mean": mean, "diff_p2.5": lo, "diff_p97.5": hi,
                "beats": bool(mean >= 0.03 and lo > 0),
            })
    pd.DataFrame(rows).to_csv(OUT / "gnn_auc_v2.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT / "gnn_paired_v2.csv", index=False)
    passed = False
    for model in ("G1", "G2"):
        need = {f"{model} minus {other}" for other in ("G0", "G3", *CONTROLS)}
        got = {r["contrast"] for r in paired if r["beats"]}
        if need <= got:
            passed = True
    reason = (
        "credited on epoch 15 against G0, G3 and every control"
        if passed else
        "no evidence that inter-station coupling improves the classification beyond averaging single-station scores"
    )
    payload = {
        "id": "GNN", "version": 2, "checkpoint": "epoch15", "passed": passed, "reason": reason,
        "numbers": {"validation_auc": val_auc},
    }
    (OUT / "decision_GNN_v2.json").write_text(json.dumps(payload), encoding="utf-8")
    print(reason, flush=True)


def main():
    power = (OUT / "power.txt").read_text(encoding="utf-8")
    if "status underpowered" in power:
        print(power, flush=True)
        payload = {
            "id": "GNN", "version": 2, "passed": False,
            "reason": "underpowered", "numbers": {"power": power},
        }
        (OUT / "decision_GNN_v2.json").write_text(json.dumps(payload), encoding="utf-8")
        return
    torch.set_num_threads(2)
    xmem, groups, names = load()
    test = groups["test"]
    val = groups["validation"]
    y = np.array([item["y"] for item in test])
    clusters = np.array([item["event_id"] for item in test])
    finished = []
    for mode in MODES:
        for seed in g.SEEDS:
            path = OUT / f"scores_{mode}_seed{seed}.npz"
            if path.exists():
                finished.append(f"{mode}:{seed}")
                continue
            if past_stop():
                (OUT / "not_completed.txt").write_text(
                    "not completed\nfinished seeds: " + ", ".join(finished) + "\n",
                    encoding="utf-8",
                )
                print("not completed", finished, flush=True)
                return
            net, best, last, best_auc, best_epoch = fit_both(mode, groups, xmem, seed)
            np.savez(
                path,
                test_epoch15=score_of(net, last, test, xmem, seed),
                test_best=score_of(net, best, test, xmem, seed),
                val_epoch15=score_of(net, last, val, xmem, seed),
                val_best=score_of(net, best, val, xmem, seed),
                best_auc=best_auc, best_epoch=best_epoch,
            )
            finished.append(f"{mode}:{seed}")
            print("saved", mode, seed, "best_epoch", best_epoch, flush=True)
            del net, best, last
    store = {}
    val_auc = {}
    yva = np.array([item["y"] for item in val])
    for mode in MODES:
        acc = {which: [] for which in ("epoch15", "best")}
        vacc = {which: [] for which in ("epoch15", "best")}
        for seed in g.SEEDS:
            z = np.load(OUT / f"scores_{mode}_seed{seed}.npz")
            for which, key in (("epoch15", "test_epoch15"), ("best", "test_best")):
                acc[which].append(z[key])
            for which, key in (("epoch15", "val_epoch15"), ("best", "val_best")):
                vacc[which].append(g.auc(yva, z[key]))
        store[mode] = {which: np.mean(np.vstack(acc[which]), axis=0) for which in acc}
        val_auc[mode] = {which: float(np.mean(vacc[which])) for which in vacc}
    controls, control_val = control_scores(groups, names)
    for name, scores in controls.items():
        store[name] = {"epoch15": scores, "best": scores}
        val_auc[name] = {"epoch15": control_val[name], "best": control_val[name]}
    decide(store, val_auc, y, clusters)


if __name__ == "__main__":
    main()
