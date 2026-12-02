"""Continual learning on cluster-disjoint chronological thirds of the clip training set."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(r"D:\SEEPS")
RES = ROOT / "results"
OUT = RES / "components" / "CL"
sys.path.insert(0, str(RES))
from phase1e_controls import TCNWithSafeAttention  # noqa: E402

EPOCHS = 15
BATCH = 64
LAMBDAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)
SEEDS = (0, 1, 2, 3, 4)
FISHER_WINDOWS = 2048


def auc(y, s):
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, s))


def predict(net, x):
    net.eval()
    out = np.empty(len(x), dtype=np.float64)
    with torch.no_grad():
        for i in range(0, len(x), 2048):
            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + 2048])).unsqueeze(1)
            out[i:i + len(xb)] = torch.softmax(net(xb), 1)[:, 1].numpy()
    return out


def fisher_diag(net, x, y, seed):
    rng = np.random.default_rng(seed)
    take = rng.choice(len(x), size=min(FISHER_WINDOWS, len(x)), replace=False)
    acc = {name: torch.zeros_like(param) for name, param in net.named_parameters()}
    crit = nn.CrossEntropyLoss()
    net.train()
    batches = 0
    for i in range(0, len(take), BATCH):
        idx = take[i:i + BATCH]
        xb = torch.from_numpy(np.ascontiguousarray(x[idx])).unsqueeze(1)
        yb = torch.from_numpy(np.ascontiguousarray(y[idx].astype(np.int64)))
        net.zero_grad()
        crit(net(xb), yb).backward()
        for name, param in net.named_parameters():
            if param.grad is not None:
                acc[name] += param.grad.detach().pow(2)
        batches += 1
    for name in acc:
        acc[name] /= max(batches, 1)
    return acc


def train_task(net, x, y, seed, replay=None, fisher=None, star=None, lam=0.0):
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    for _ in range(EPOCHS):
        order = rng.permutation(len(x))
        for start in range(0, len(order), BATCH):
            idx = order[start:start + BATCH]
            xb = x[idx]
            yb = y[idx]
            if replay is not None:
                rx, ry = replay
                take = rng.integers(0, len(rx), size=max(1, len(idx) // 10))
                xb = np.concatenate([xb, rx[take]])
                yb = np.concatenate([yb, ry[take]])
            xt = torch.from_numpy(np.ascontiguousarray(xb)).unsqueeze(1)
            yt = torch.from_numpy(np.ascontiguousarray(yb.astype(np.int64)))
            opt.zero_grad()
            loss = crit(net(xt), yt)
            if fisher is not None and lam:
                penalty = torch.zeros(())
                for name, param in net.named_parameters():
                    penalty = penalty + (fisher[name] * (param - star[name]).pow(2)).sum()
                loss = loss + lam * penalty
            loss.backward()
            opt.step()
    return net


def snapshot(net):
    return {name: param.detach().clone() for name, param in net.named_parameters()}


def new_net(seed):
    torch.manual_seed(seed)
    return TCNWithSafeAttention()


def replay_buffer(parts, rate, seed):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for x, y in parts:
        n = max(1, int(round(rate * len(x))))
        take = rng.choice(len(x), size=min(n, len(x)), replace=False)
        xs.append(x[take])
        ys.append(y[take])
    return np.concatenate(xs), np.concatenate(ys)


def evaluate(net, splits):
    return {name: predict(net, pack[0]) for name, pack in splits.items()}


def choose_lambda(tasks, hold_x, hold_y):
    best_lam, best = None, -1.0
    a_x, a_y = tasks["A"]
    b_x, b_y = tasks["B"]
    for lam in LAMBDAS:
        net = new_net(0)
        train_task(net, a_x, a_y, seed=0)
        fish = fisher_diag(net, a_x, a_y, seed=0)
        star = snapshot(net)
        train_task(net, b_x, b_y, seed=0, fisher=fish, star=star, lam=lam)
        score = auc(hold_y, predict(net, hold_x))
        print("lambda", lam, "holdout AUC", score, flush=True)
        if score > best:
            best, best_lam = score, lam
    return best_lam, best


def logistic_scores(train_x, train_y, splits, seed):
    clf = LogisticRegression(max_iter=500, random_state=seed)
    clf.fit(train_x, train_y)
    return {name: clf.predict_proba(pack[2])[:, 1] for name, pack in splits.items()}


def boot_auc(y, s, clusters, rng, n=1000):
    y = np.asarray(y).astype(int)
    s = np.asarray(s)
    clusters = np.asarray(clusters)
    ids = pd.unique(clusters)
    groups = {cid: np.flatnonzero(clusters == cid) for cid in ids}
    point = auc(y, s)
    draws = []
    keys = list(groups)
    for _ in range(n):
        chosen = rng.choice(len(keys), size=len(keys), replace=True)
        idx = np.concatenate([groups[keys[i]] for i in chosen])
        draws.append(auc(y[idx], s[idx]))
    draws = np.array([d for d in draws if np.isfinite(d)])
    if len(draws) == 0:
        return point, np.nan, np.nan
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    meta = pd.read_csv(RES / "phase1e_window_meta.csv")
    stamp = meta.filename.str.extract(r"(\d{4}-\d{2}-\d{2})T(\d{2})_(\d{2})_(\d{2}\.\d+)")
    meta["t"] = pd.to_datetime(stamp[0] + "T" + stamp[1] + ":" + stamp[2] + ":" + stamp[3], utc=True)
    tr = (meta.split == "train_past").to_numpy()
    te = (meta.split == "T1_future").to_numpy()
    order = meta.loc[tr].groupby("event_id").t.min().sort_values()
    assert len(order) == 127
    thirds = {"A": set(order.index[:43]), "B": set(order.index[43:85]), "C": set(order.index[85:])}
    assert thirds["A"].isdisjoint(thirds["B"]) and thirds["B"].isdisjoint(thirds["C"]) and thirds["A"].isdisjoint(thirds["C"])
    assert set(meta.loc[te, "event_id"]).isdisjoint(set(order.index))
    x_all = np.load(RES / "phase1e_Xraw.npy", mmap_mode="r")
    stations = sorted(meta.station.unique())
    eye = {st: i for i, st in enumerate(stations)}

    def design(mask):
        rows = meta.loc[mask]
        sta = np.zeros((len(rows), len(stations)), dtype=np.float64)
        for i, st in enumerate(rows.station.to_numpy()):
            sta[i, eye[st]] = 1.0
        feat = np.concatenate([sta, rows.log_rms.to_numpy().reshape(-1, 1)], axis=1)
        return (
            np.asarray(x_all[mask], dtype=np.float32),
            rows.positive.to_numpy().astype(np.int64),
            feat,
            rows.event_id.to_numpy(),
        )

    masks = {}
    for name, ids in thirds.items():
        masks[name] = tr & meta.event_id.isin(ids).to_numpy()
    masks["test"] = te
    splits = {name: design(mask) for name, mask in masks.items()}
    for name in ("A", "B", "C"):
        n_pos = int(splits[name][1].sum())
        n_ev = int(pd.unique(splits[name][3]).size)
        print(name, "pos", n_pos, "events", n_ev, flush=True)
        if n_pos < 100 or n_ev < 25:
            raise RuntimeError("clip task underpowered")
    hold_ids = list(order.index[:43])[-8:]
    hold_mask = tr & meta.event_id.isin(hold_ids).to_numpy()
    fit_mask = masks["A"] & ~hold_mask
    hold = design(hold_mask)
    fit = design(fit_mask)
    chosen, hold_auc = choose_lambda({"A": fit[:2], "B": splits["B"][:2]}, hold[0], hold[1])
    print("chosen lambda", chosen, flush=True)
    (OUT / "lambda_selection.csv").write_text(
        "lambda,holdout_auc,note\n%f,%s,selected on seed 0 using the last 8 clusters of task A; those clusters stay in the reported task A\n" % (chosen, hold_auc),
        encoding="utf-8",
    )

    stored = {}

    def remember(method, seed, stage, scores):
        stored[(method, seed, stage)] = scores

    for seed in SEEDS:
        print("seed", seed, flush=True)
        net = new_net(seed)
        train_task(net, *splits["A"][:2], seed=seed)
        stage_a = evaluate(net, splits)
        remember("static", seed, "A", stage_a)
        remember("naive", seed, "A", stage_a)
        train_task(net, *splits["B"][:2], seed=seed + 100)
        remember("naive", seed, "B", evaluate(net, splits))
        train_task(net, *splits["C"][:2], seed=seed + 200)
        remember("naive", seed, "C", evaluate(net, splits))
        net_e = new_net(seed)
        train_task(net_e, *splits["A"][:2], seed=seed)
        remember("ewc", seed, "A", evaluate(net_e, splits))
        fish_a = fisher_diag(net_e, *splits["A"][:2], seed)
        star_a = snapshot(net_e)
        train_task(net_e, *splits["B"][:2], seed=seed + 100, fisher=fish_a, star=star_a, lam=chosen)
        remember("ewc", seed, "B", evaluate(net_e, splits))
        fish_b = fisher_diag(net_e, *splits["B"][:2], seed)
        star_b = snapshot(net_e)
        fish_ab = {k: 0.5 * (fish_a[k] + fish_b[k]) for k in fish_a}
        train_task(net_e, *splits["C"][:2], seed=seed + 200, fisher=fish_ab, star=star_b, lam=chosen)
        remember("ewc", seed, "C", evaluate(net_e, splits))
        for rate, name in ((0.05, "replay05"), (0.10, "replay10")):
            net_r = new_net(seed)
            train_task(net_r, *splits["A"][:2], seed=seed)
            remember(name, seed, "A", evaluate(net_r, splits))
            buf = replay_buffer([splits["A"][:2]], rate, seed)
            train_task(net_r, *splits["B"][:2], seed=seed + 100, replay=buf)
            remember(name, seed, "B", evaluate(net_r, splits))
            buf = replay_buffer([splits["A"][:2], splits["B"][:2]], rate, seed)
            train_task(net_r, *splits["C"][:2], seed=seed + 200, replay=buf)
            remember(name, seed, "C", evaluate(net_r, splits))
        net_j = new_net(seed)
        xj = np.concatenate([splits[k][0] for k in ("A", "B", "C")])
        yj = np.concatenate([splits[k][1] for k in ("A", "B", "C")])
        train_task(net_j, xj, yj, seed=seed)
        remember("joint", seed, "C", evaluate(net_j, splits))
        remember("control_naive", seed, "A", logistic_scores(splits["A"][2], splits["A"][1], splits, seed))
        remember("control_naive", seed, "B", logistic_scores(splits["B"][2], splits["B"][1], splits, seed))
        remember("control_naive", seed, "C", logistic_scores(splits["C"][2], splits["C"][1], splits, seed))
        remember("control_joint", seed, "C", logistic_scores(
            np.concatenate([splits[k][2] for k in ("A", "B", "C")]),
            np.concatenate([splits[k][1] for k in ("A", "B", "C")]),
            splits, seed,
        ))

    rows = []
    rng = np.random.default_rng(0)
    methods = ("static", "naive", "ewc", "replay05", "replay10", "joint", "control_naive", "control_joint")
    stages = {"static": ("A",), "joint": ("C",), "control_joint": ("C",)}
    for method in methods:
        for stage in stages.get(method, ("A", "B", "C")):
            for split in ("A", "B", "C", "test"):
                stack = [stored[(method, seed, stage)][split] for seed in SEEDS]
                mean = np.mean(np.vstack(stack), axis=0)
                point, lo, hi = boot_auc(splits[split][1], mean, splits[split][3], rng)
                rows.append({
                    "method": method, "stage": stage, "eval_split": split, "setting": "clip_T1",
                    "auc": point, "boot_p2.5": lo, "boot_p97.5": hi,
                    "lambda": chosen if method == "ewc" else None,
                    "note": "Fisher uses 2048 windows. Station-matched sequence is not completed.",
                })
    matrix = pd.DataFrame(rows)
    matrix.to_csv(OUT / "accuracy_matrix.csv", index=False)
    metrics, paired = summarise(matrix, stored, splits, rng)
    metrics.to_csv(OUT / "cl_metrics.csv", index=False)
    paired.to_csv(OUT / "cl_paired.csv", index=False)
    try:
        heatmaps(matrix)
    except Exception as exc:
        (OUT / "fig12_error.txt").write_text(str(exc), encoding="utf-8")
    decision(metrics, paired)
    print("done", flush=True)


def cell(matrix, method, stage, split):
    hit = matrix[(matrix.method == method) & (matrix.stage == stage) & (matrix.eval_split == split)]
    return float(hit.auc.iloc[0])


def summarise(matrix, stored, splits, rng):
    metric_rows = []
    paired_rows = []
    for method in ("naive", "ewc", "replay05", "replay10"):
        forget = []
        for task, stage in (("A", "A"), ("B", "B")):
            after = cell(matrix, method, stage, task)
            final = cell(matrix, method, "C", task)
            control = cell(matrix, "control_naive", stage, task)
            interpretable = bool(after - control >= 0.03)
            forget.append(after - final)
            metric_rows.append({
                "method": method, "task": task, "auc_after_learning": after, "auc_at_end": final,
                "forgetting": after - final, "control_auc": control,
                "interpretable": interpretable,
                "guard": "not interpretable: the model had not learned more than the control" if not interpretable else "interpretable",
            })
        metric_rows.append({
            "method": method, "task": "mean_AB", "forgetting": float(np.mean(forget)),
            "bwt": float(-np.mean(forget)),
            "forward_transfer_B": cell(matrix, method, "A", "B") - cell(matrix, "control_naive", "A", "B"),
            "forward_transfer_C": cell(matrix, method, "B", "C") - cell(matrix, "control_naive", "B", "C"),
        })
    for method in ("ewc", "replay05", "replay10"):
        for task in ("A", "B"):
            lo, hi, mean = paired_forgetting(stored, splits, method, task, rng)
            paired_rows.append({
                "setting": "clip_T1", "task": task, "contrast": f"naive minus {method}",
                "forgetting_reduction_mean": mean, "reduction_p2.5": lo, "reduction_p97.5": hi,
                "note": "positive means the named method forgets less than naive",
            })
    return pd.DataFrame(metric_rows), pd.DataFrame(paired_rows)


def paired_forgetting(stored, splits, method, task, rng, n=1000):
    stage = task
    y = splits[task][1]
    clusters = splits[task][3]
    ids = pd.unique(clusters)
    groups = {cid: np.flatnonzero(clusters == cid) for cid in ids}
    keys = list(groups)

    def mean_scores(which, st):
        return np.mean(np.vstack([stored[(which, seed, st)][task] for seed in SEEDS]), axis=0)

    naive_after, naive_end = mean_scores("naive", stage), mean_scores("naive", "C")
    other_after, other_end = mean_scores(method, stage), mean_scores(method, "C")
    draws = []
    for _ in range(n):
        idx = np.concatenate([groups[keys[i]] for i in rng.choice(len(keys), size=len(keys), replace=True)])
        naive_f = auc(y[idx], naive_after[idx]) - auc(y[idx], naive_end[idx])
        other_f = auc(y[idx], other_after[idx]) - auc(y[idx], other_end[idx])
        if np.isfinite(naive_f) and np.isfinite(other_f):
            draws.append(naive_f - other_f)
    draws = np.array(draws)
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)), float(draws.mean())


def heatmaps(matrix):
    methods = ("naive", "ewc", "replay10", "joint", "control_naive")
    fig, axes = plt.subplots(1, 5, figsize=(12, 3))
    for ax, method in zip(axes, methods):
        part = matrix[matrix.method == method]
        stages = list(dict.fromkeys(part.stage))
        splits = ["A", "B", "C", "test"]
        grid = np.full((len(stages), len(splits)), np.nan)
        for i, stage in enumerate(stages):
            for j, split in enumerate(splits):
                hit = part[(part.stage == stage) & (part.eval_split == split)]
                if len(hit):
                    grid[i, j] = hit.auc.iloc[0]
        im = ax.imshow(grid, vmin=0.4, vmax=1.0, cmap="viridis")
        ax.set_xticks(range(4), splits)
        ax.set_yticks(range(len(stages)), stages)
        ax.set_title(method)
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02)
    fig.savefig(OUT / "fig12_accuracy_matrices.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def decision(metrics, paired):
    usable = metrics[metrics.task.isin(["A", "B"])].copy()
    wins = 0
    for _, row in paired.iterrows():
        guard = usable[(usable.method == row.contrast.split()[-1]) & (usable.task == row.task)]
        if len(guard) and bool(guard.interpretable.iloc[0]) and float(row["reduction_p2.5"]) > 0:
            wins += 1
    ewc_f = float(metrics[(metrics.method == "ewc") & (metrics.task == "mean_AB")].forgetting.iloc[0])
    rep_f = float(metrics[(metrics.method == "replay10") & (metrics.task == "mean_AB")].forgetting.iloc[0])
    if abs(rep_f - ewc_f) <= 0.02:
        compare = "replay is equal to EWC"
    elif rep_f < ewc_f:
        compare = "replay is better than EWC"
    else:
        compare = "EWC forgets less than replay"
    passed = bool(wins > 0)
    reason = (
        f"clip setting comparisons with a positive lower bound and an interpretable task: {wins}. "
        + compare + ". Station-matched sequence is not completed."
    )
    if not passed:
        reason = "not interpretable: the model had not learned more than the control. " + reason
    payload = {"id": "CL", "passed": passed, "reason": reason, "numbers": {"interpretable_wins": wins, "ewc_forgetting": ewc_f, "replay10_forgetting": rep_f}}
    (OUT / "decision_CL.json").write_text(json.dumps(payload), encoding="utf-8")


def score_missing_lambdas():
    """Score λ = 1 and λ = 10 on the same task-A holdout used by the finished run."""
    torch.set_num_threads(4)
    meta = pd.read_csv(RES / "phase1e_window_meta.csv")
    stamp = meta.filename.str.extract(r"(\d{4}-\d{2}-\d{2})T(\d{2})_(\d{2})_(\d{2}\.\d+)")
    meta["t"] = pd.to_datetime(stamp[0] + "T" + stamp[1] + ":" + stamp[2] + ":" + stamp[3], utc=True)
    tr = (meta.split == "train_past").to_numpy()
    order = meta.loc[tr].groupby("event_id").t.min().sort_values()
    assert len(order) == 127
    thirds = {"A": set(order.index[:43]), "B": set(order.index[43:85]), "C": set(order.index[85:])}
    x_all = np.load(RES / "phase1e_Xraw.npy", mmap_mode="r")

    def design(mask):
        rows = meta.loc[mask]
        return np.asarray(x_all[mask], dtype=np.float32), rows.positive.to_numpy().astype(np.int64)

    masks = {name: tr & meta.event_id.isin(ids).to_numpy() for name, ids in thirds.items()}
    hold_ids = list(order.index[:43])[-8:]
    hold_mask = tr & meta.event_id.isin(hold_ids).to_numpy()
    fit = design(masks["A"] & ~hold_mask)
    hold = design(hold_mask)
    task_b = design(masks["B"])
    found = []
    for lam in (1.0, 10.0):
        net = new_net(0)
        train_task(net, *fit, seed=0)
        fish = fisher_diag(net, *fit, seed=0)
        star = snapshot(net)
        train_task(net, *task_b, seed=0, fisher=fish, star=star, lam=lam)
        score = auc(hold[1], predict(net, hold[0]))
        found.append((lam, score))
        print("lambda", lam, "holdout AUC", score, flush=True)
    known = [(100.0, 0.9435178919656716), (1000.0, 0.943342242939224), (10000.0, 0.9404688913786128)]
    best_lam, best_auc = max(known + found, key=lambda item: item[1])
    lines = ["lambda,holdout_auc,note"]
    note = "same holdout: last 8 clusters of task A, seed 0; those clusters stay in the reported task A"
    for lam, score in found + known:
        lines.append(f"{lam:.1f},{score},{note}")
    (OUT / "lambda_selection.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("best lambda", best_lam, "auc", best_auc, "retrain" if best_lam != 100.0 else "keep 100", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "missing-lambda":
        score_missing_lambdas()
    else:
        main()
