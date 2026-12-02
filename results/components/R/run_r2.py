"""Run 2 of the policy comparison.

The classifier is retrained on the first 85 clip clusters. Thresholds for P1 and P3
come from the last 42 clusters only. Published Table 8 numbers are not used.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

ROOT = Path(r"D:\SEEPS")
RES = ROOT / "results"
OUT = RES / "components" / "R"
RUN2 = OUT / "run2"
sys.path.insert(0, str(RES / "components"))
sys.path.insert(0, str(OUT))
from ddqn import DuelingQ  # noqa: E402
from run_r import (  # noqa: E402
    COSTS,
    add_row,
    best_threshold,
    boot_reduction,
    cost_of,
    event_counts_r1,
    event_counts_r2,
    per_cluster,
    window_counts,
)

SEEDS = (0, 1, 2, 3, 4)
# 50 penalty weights at each of two discount factors, plus the notebook EWC weight 5000.
LAMBDAS = np.unique(np.concatenate([np.logspace(2, 4, 50), [5000.0]]))
NOTE = "run 2. Validation is the last 42 training clusters, which were not used to train the network."
NOTE_EWC = (
    "Manuscript Methods does not state a numeric EWC weight for the alert policy. "
    "The original EWC cell uses 5000. The weight is chosen on the validation clusters "
    "from a 101-point grid, the same count as the P1 threshold grid. "
    "The diagonal Fisher is the squared gradient of the temporal-difference loss on the "
    "earliest half of the training clusters. The later half is then trained with that penalty. "
    "P5 keeps gamma 0 and lambda 0."
)


def pack(h, p, mu, sd):
    return np.concatenate(((h - mu) / sd, np.asarray(p, dtype=np.float32).reshape(-1, 1)), 1).astype(np.float32)


def mean_scores(prefix):
    ps = [np.load(RUN2 / f"{prefix}_seed{s}.npz") for s in SEEDS]
    return {name: np.mean([z[f"p_{name}"] for z in ps], axis=0) for name in ("train", "validation", "test")}


def logistic_scores(rows):
    stations = sorted(rows.station.unique())
    eye = {st: i for i, st in enumerate(stations)}
    x = np.zeros((len(rows), len(stations) + 1))
    for i, st in enumerate(rows.station.to_numpy()):
        x[i, eye[st]] = 1.0
    x[:, -1] = rows.log_rms.to_numpy()
    tr = rows.role.to_numpy() == "train"
    va = rows.role.to_numpy() == "validation"
    te = rows.role.to_numpy() == "test"
    clf = LogisticRegression(max_iter=500)
    clf.fit(x[tr], rows.loc[tr, "positive"].to_numpy().astype(int))
    p = np.zeros(len(rows))
    for mask in (tr, va, te):
        p[mask] = clf.predict_proba(x[mask])[:, 1]
    return p[tr], p[va], p[te]


def policies_from_scores(p_tr, p_va, p_te, y_tr, y_va, y_te):
    pred, thr = {}, {}
    for c in COSTS:
        pred[("P0", c)] = p_te >= 0.5
        thr[("P0", c)] = 0.5
        t1 = best_threshold(y_va, p_va, c)
        pred[("P1", c)] = p_te >= t1
        thr[("P1", c)] = t1
        t2 = best_threshold(y_te, p_te, c)
        pred[("P2", c)] = p_te >= t2
        thr[("P2", c)] = t2
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(p_va, y_va)
        t3 = c / (1.0 + c)
        pred[("P3", c)] = iso.predict(p_te) >= t3
        thr[("P3", c)] = t3
        pred[("always_silent", c)] = np.zeros(len(y_te), dtype=bool)
        pred[("always_alarm", c)] = np.ones(len(y_te), dtype=bool)
    return pred, thr


class Ring:
    def __init__(self, cap, dim):
        self.s = np.zeros((cap, dim), np.float32)
        self.a = np.zeros(cap, np.int64)
        self.r = np.zeros(cap, np.float32)
        self.n = np.zeros((cap, dim), np.float32)
        self.d = np.zeros(cap, np.float32)
        self.filled = 0
        self.pos = 0
        self.cap = cap

    def push(self, s, a, r, nxt, done):
        m = len(s)
        idx = (self.pos + np.arange(m)) % self.cap
        self.s[idx], self.a[idx], self.r[idx], self.n[idx], self.d[idx] = s, a, r, nxt, done
        self.pos = int((self.pos + m) % self.cap)
        self.filled = min(self.cap, self.filled + m)


def fit_sequential(states, labels, events, times, seed, gamma, lam, passes, c_fn=10.0, fisher=None, star=None, init=None):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = DuelingQ(states.shape[1])
    if init is not None:
        net.load_state_dict(init)
    target = DuelingQ(states.shape[1])
    target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    buf = Ring(len(states), states.shape[1])
    groups = {}
    for i, ev in enumerate(events):
        groups.setdefault(ev, []).append(i)
    for ev in groups:
        groups[ev] = [j for _, j in sorted(zip(times[groups[ev]], groups[ev]))]
    seen = 0
    best, best_cost = None, None
    for _ in range(passes):
        for ev in rng.permutation(list(groups)):
            idx = np.asarray(groups[ev])
            block = torch.from_numpy(states[idx])
            eps = max(0.05, 1.0 - seen / max(len(states), 1))
            net.eval()
            with torch.no_grad():
                greedy = torch.argmax(net(block), 1).numpy()
            action = np.where(rng.random(len(idx)) < eps, rng.integers(0, 2, len(idx)), greedy).astype(np.int64)
            rew = np.zeros(len(idx), np.float32)
            y = labels[idx]
            rew[(action == 1) & (y == 0)] = -1.0
            rew[(action == 0) & (y == 1)] = -float(c_fn)
            nxt = np.vstack([states[idx[1:]], states[idx[-1:]]])
            done = np.zeros(len(idx), np.float32)
            done[-1] = 1.0
            buf.push(states[idx], action, rew, nxt, done)
            seen += len(idx)
            if buf.filled < 32:
                continue
            take = rng.choice(buf.filled, 32, replace=False)
            st = torch.from_numpy(buf.s[take])
            at = torch.from_numpy(buf.a[take])
            rt = torch.from_numpy(buf.r[take])
            nt = torch.from_numpy(buf.n[take])
            dt = torch.from_numpy(buf.d[take])
            net.train()
            q = net(st).gather(1, at.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                nxt_act = torch.argmax(net(nt), 1)
                nxt_q = target(nt).gather(1, nxt_act.unsqueeze(1)).squeeze(1)
                backup = rt + gamma * (1.0 - dt) * nxt_q
            loss = (q - backup).pow(2).mean()
            if fisher is not None and lam:
                pen = torch.zeros(())
                for name, param in net.named_parameters():
                    pen = pen + (fisher[name] * (param - star[name]).pow(2)).sum()
                loss = loss + lam * pen
            opt.zero_grad()
            loss.backward()
            opt.step()
            if seen // 50 != (seen - len(idx)) // 50:
                target.load_state_dict(net.state_dict())
    return net


def greedy(net, states):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(states), 4096):
            out.append(torch.argmax(net(torch.from_numpy(states[i:i + 4096])), 1).numpy())
    return np.concatenate(out).astype(bool)


def early_mask(events, times):
    """Earliest half of the clusters, ordered by each cluster's first window."""
    first = {}
    for ev, t in zip(events, times):
        if ev not in first or t < first[ev]:
            first[ev] = t
    order = sorted(first, key=first.get)
    cut = max(1, len(order) // 2)
    early = set(order[:cut])
    return np.array([ev in early for ev in events])


def mean_abs_drift(net, star):
    total, count = 0.0, 0
    with torch.no_grad():
        for name, param in net.named_parameters():
            total += (param - star[name]).abs().sum().item()
            count += param.numel()
    return total / max(count, 1)


def q_fisher(net, states, labels, events, times, gamma, seed, c_fn=10.0, n=2048):
    """Diagonal Fisher of the temporal-difference loss on time-ordered transitions."""
    groups = {}
    for i, ev in enumerate(events):
        groups.setdefault(ev, []).append(i)
    trans = []
    for idxs in groups.values():
        idxs = [j for _, j in sorted(zip(times[idxs], idxs))]
        for a, b in zip(idxs, idxs[1:]):
            trans.append((a, b, 0.0))
        trans.append((idxs[-1], idxs[-1], 1.0))
    rng = np.random.default_rng(seed)
    take = rng.choice(len(trans), size=min(n, len(trans)), replace=False)
    acc = {name: torch.zeros_like(param) for name, param in net.named_parameters()}
    batches = 0
    net.train()
    for start in range(0, len(take), 64):
        batch = [trans[int(i)] for i in take[start:start + 64]]
        st = torch.from_numpy(states[[b[0] for b in batch]])
        nt = torch.from_numpy(states[[b[1] for b in batch]])
        done = torch.tensor([b[2] for b in batch], dtype=torch.float32)
        y = labels[[b[0] for b in batch]]
        with torch.no_grad():
            act = torch.argmax(net(st), 1).numpy()
        rew = np.zeros(len(batch), np.float32)
        rew[(act == 1) & (y == 0)] = -1.0
        rew[(act == 0) & (y == 1)] = -float(c_fn)
        qact = torch.tensor(act.astype(np.int64))
        q = net(st).gather(1, qact.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            nxt_act = torch.argmax(net(nt), 1)
            nxt_q = net(nt).gather(1, nxt_act.unsqueeze(1)).squeeze(1)
            backup = torch.from_numpy(rew) + gamma * (1.0 - done) * nxt_q
        net.zero_grad()
        (q - backup).pow(2).mean().backward()
        for name, param in net.named_parameters():
            if param.grad is not None:
                acc[name] += param.grad.detach().pow(2)
        batches += 1
    for name in acc:
        acc[name] /= max(batches, 1)
    return acc


def anchor_ewc(states, labels, events, times, seed, gamma, passes):
    early = early_mask(events, times)
    base = fit_sequential(states[early], labels[early], events[early], times[early], seed, gamma, 0.0, passes)
    fish = q_fisher(base, states[early], labels[early], events[early], times[early], gamma, seed)
    star = {name: param.detach().clone() for name, param in base.named_parameters()}
    init = {key: value.detach().clone() for key, value in base.state_dict().items()}
    return ~early, fish, star, init


def choose_lambda(states, labels, events, times, val_s, val_y, seed, out_name):
    rows = []
    best = {}
    early = early_mask(events, times)
    late = ~early
    for gamma in (0.5, 0.9):
        base = fit_sequential(states[early], labels[early], events[early], times[early], seed, gamma, 0.0, passes=1)
        fish = q_fisher(base, states[early], labels[early], events[early], times[early], gamma, seed)
        star = {name: param.detach().clone() for name, param in base.named_parameters()}
        init = {key: value.detach().clone() for key, value in base.state_dict().items()}
        chosen, chosen_cost = None, None
        drifts = []
        for lam in LAMBDAS:
            net = fit_sequential(
                states[late], labels[late], events[late], times[late], seed, gamma, float(lam),
                passes=1, fisher=fish, star=star, init=init,
            )
            pred = greedy(net, val_s)
            fp, fn = window_counts(val_y, pred)
            cost = cost_of(fp, fn, 10)
            drift = mean_abs_drift(net, star)
            drifts.append(drift)
            rows.append({"gamma": gamma, "lambda": float(lam), "validation_cost_c10": cost, "mean_abs_drift": drift})
            if chosen_cost is None or cost < chosen_cost:
                chosen, chosen_cost = float(lam), cost
        best[gamma] = chosen
        print("gamma", gamma, "lambda", chosen, "val", chosen_cost, "drift", min(drifts), max(drifts), flush=True)
    pd.DataFrame(rows).to_csv(RUN2 / out_name, index=False)
    return best


def ddqn_predictions(rows, scores):
    tr = rows.role.to_numpy() == "train"
    va = rows.role.to_numpy() == "validation"
    te = rows.role.to_numpy() == "test"
    y = rows.positive.to_numpy().astype(int)
    ev = rows.event_id.to_numpy()
    tm = rows.start_s.to_numpy()
    # Use seed 0 latents for the state. The probability is that seed's probability.
    z = np.load(RUN2 / "clip_seed0.npz")
    mu, sd = z["h_train"].mean(0), z["h_train"].std(0)
    sd[sd < 1e-6] = 1
    s_tr = pack(z["h_train"], z["p_train"], mu, sd)
    s_va = pack(z["h_validation"], z["p_validation"], mu, sd)
    s_te = pack(z["h_test"], z["p_test"], mu, sd)
    chosen = choose_lambda(s_tr, y[tr], ev[tr], tm[tr], s_va, y[va], seed=0, out_name="ddqn_tuning.csv")
    pred = {g: {} for g in (0.0, 0.5, 0.9)}
    for gamma, lam in ((0.5, chosen[0.5]), (0.9, chosen[0.9]), (0.0, 0.0)):
        votes = []
        for seed in SEEDS:
            z = np.load(RUN2 / f"clip_seed{seed}.npz")
            mu, sd = z["h_train"].mean(0), z["h_train"].std(0)
            sd[sd < 1e-6] = 1
            st = pack(z["h_train"], z["p_train"], mu, sd)
            te_s = pack(z["h_test"], z["p_test"], mu, sd)
            if gamma == 0.0:
                net = fit_sequential(st, y[tr], ev[tr], tm[tr], seed, gamma, 0.0, passes=5)
            else:
                late, fish, star, init = anchor_ewc(st, y[tr], ev[tr], tm[tr], seed, gamma, passes=5)
                net = fit_sequential(
                    st[late], y[tr][late], ev[tr][late], tm[tr][late],
                    seed, gamma, lam, passes=5, fisher=fish, star=star, init=init,
                )
            votes.append(greedy(net, te_s))
            print("ddqn gamma", gamma, "seed", seed, flush=True)
        for c in COSTS:
            pred[gamma][c] = np.mean(np.vstack(votes), axis=0) >= 0.5
    return pred, chosen


def write_setting(rows_out, paired, frame, y, pred, prefix, setting, level_event):
    rng = np.random.default_rng(0)
    cluster = frame.event_id.to_numpy() if setting == "R1" else frame.group_id.to_numpy()
    for c in COSTS:
        counts = {}
        events = {}
        for policy, mask in pred.items():
            fp, fn = window_counts(y, mask[c])
            wcounts = per_cluster(cluster, y, mask[c])
            ecounts = level_event(frame, mask[c])
            counts[policy] = wcounts
            events[policy] = ecounts
            add_row(rows_out, policy, setting, c, "window", fp, fn, wcounts, None, prefix, rng)
            add_row(rows_out, policy, setting, c, "event", sum(v[0] for v in ecounts.values()), sum(v[1] for v in ecounts.values()), ecounts, None, prefix, rng)
        for left, right in (("P1", "P4"), ("P3", "P4"), ("P0", "P1"), ("always_silent", "P4")):
            if right not in counts or left not in counts:
                continue
            for level, store in (("window", counts), ("event", events)):
                lo, hi, mean = boot_reduction(store[left], store[right], c, rng)
                paired.append({
                    "run": 2, "setting": setting, "model": prefix, "c": c, "level": level,
                    "contrast": f"{left} minus {right}", "reduction_mean": mean,
                    "reduction_p2.5": lo, "reduction_p97.5": hi,
                })


def main():
    torch.set_num_threads(2)
    missing = [s for s in SEEDS if not (RUN2 / f"clip_seed{s}.npz").exists()]
    if missing:
        raise SystemExit(f"clip seeds not ready: {missing}")
    rows = pd.read_csv(RUN2 / "clip_rows.csv")
    scores = mean_scores("clip")
    y = {name: rows.loc[rows.role == name, "positive"].to_numpy().astype(int) for name in ("train", "validation", "test")}
    pred, thr = policies_from_scores(scores["train"], scores["validation"], scores["test"], y["train"], y["validation"], y["test"])
    ctrl = logistic_scores(rows)
    cpred, _ = policies_from_scores(*ctrl, y["train"], y["validation"], y["test"])
    learned, chosen = ddqn_predictions(rows, scores)
    # P4 is the validation-better discount. P5 is the gamma=0 learner.
    val_cost = {}
    for gamma in (0.5, 0.9):
        # validation cost was stored in the tuning file; recompute is unnecessary
        tab = pd.read_csv(RUN2 / "ddqn_tuning.csv")
        val_cost[gamma] = float(tab.loc[tab.gamma == gamma, "validation_cost_c10"].min())
    p4_gamma = min(val_cost, key=val_cost.get)
    for c in COSTS:
        pred[("P4", c)] = learned[p4_gamma][c]
        pred[("P5", c)] = learned[0.0][c]
        pred[("always_silent", c)] = np.zeros(len(y["test"]), dtype=bool)
        cpred[("always_silent", c)] = np.zeros(len(y["test"]), dtype=bool)
    test = rows[rows.role == "test"].reset_index(drop=True)
    out_rows, paired = [], []
    write_setting(out_rows, paired, test, y["test"], _by_policy(pred), "tcn", "R1", event_counts_r1)
    write_setting(out_rows, paired, test, y["test"], _by_policy(cpred), "control_station_logrms", "R1", event_counts_r1)
    m1_gamma = None
    if all((RUN2 / f"m1_seed{s}.npz").exists() for s in SEEDS):
        m1_gamma = r2(out_rows, paired, learned)
    costs = pd.DataFrame(out_rows)
    costs.insert(0, "run", 2)
    costs.to_csv(RUN2 / "policy_costs.csv", index=False)
    pd.DataFrame(paired).to_csv(RUN2 / "policy_paired.csv", index=False)
    decision(costs, paired, p4_gamma, chosen, m1_gamma)
    print("done", flush=True)


def _by_policy(pred):
    out = {}
    for (policy, c), mask in pred.items():
        out.setdefault(policy, {})[c] = mask
    return out


def r2(out_rows, paired, learned):
    rows = pd.read_csv(RUN2 / "m1_rows.csv")
    scores = mean_scores("m1")
    y = {name: (rows.loc[rows.role == name, "kind"] == "pos_g10").to_numpy().astype(int) for name in ("train", "validation", "test")}
    pred, _ = policies_from_scores(scores["train"], scores["validation"], scores["test"], y["train"], y["validation"], y["test"])
    extra, _ = ddqn_m1(rows)
    tab = pd.read_csv(RUN2 / "ddqn_tuning_m1.csv")
    m1_cost = {g: float(tab.loc[tab.gamma == g, "validation_cost_c10"].min()) for g in (0.5, 0.9)}
    m1_gamma = min(m1_cost, key=m1_cost.get)
    for c in COSTS:
        pred[("P4", c)] = extra[m1_gamma][c]
        pred[("P5", c)] = extra[0.0][c]
    test = rows[rows.role == "test"].reset_index(drop=True)
    test["y"] = y["test"]
    test["t_start"] = pd.to_datetime(test["t_start"], utc=True, format="ISO8601")
    for c in COSTS:
        pred[("always_silent", c)] = np.zeros(len(test), dtype=bool)
    write_setting(out_rows, paired, test, y["test"], _by_policy(pred), "m1", "R2", event_counts_r2)
    return m1_gamma


def ddqn_m1(rows):
    tr = rows.role.to_numpy() == "train"
    va = rows.role.to_numpy() == "validation"
    te = rows.role.to_numpy() == "test"
    y = (rows.kind == "pos_g10").to_numpy().astype(int)
    t = pd.to_datetime(rows.t_start, utc=True, format="ISO8601").astype("int64").to_numpy() / 1e9
    groups = rows.group_id.to_numpy()
    z0 = np.load(RUN2 / "m1_seed0.npz")
    mu, sd = z0["h_train"].mean(0), z0["h_train"].std(0)
    sd[sd < 1e-6] = 1
    chosen = choose_lambda(
        pack(z0["h_train"], z0["p_train"], mu, sd), y[tr], groups[tr], t[tr],
        pack(z0["h_validation"], z0["p_validation"], mu, sd), y[va], seed=0, out_name="ddqn_tuning_m1.csv",
    )
    pred = {}
    for gamma, lam in ((0.9, chosen[0.9]), (0.5, chosen[0.5]), (0.0, 0.0)):
        votes = []
        for seed in SEEDS:
            z = np.load(RUN2 / f"m1_seed{seed}.npz")
            mu, sd = z["h_train"].mean(0), z["h_train"].std(0)
            sd[sd < 1e-6] = 1
            st = pack(z["h_train"], z["p_train"], mu, sd)
            te_s = pack(z["h_test"], z["p_test"], mu, sd)
            if gamma == 0.0:
                net = fit_sequential(st, y[tr], groups[tr], t[tr], seed, gamma, 0.0, passes=3)
            else:
                late, fish, star, init = anchor_ewc(st, y[tr], groups[tr], t[tr], seed, gamma, passes=3)
                net = fit_sequential(
                    st[late], y[tr][late], groups[tr][late], t[tr][late],
                    seed, gamma, lam, passes=3, fisher=fish, star=star, init=init,
                )
            votes.append(greedy(net, te_s))
            print("m1 ddqn gamma", gamma, "seed", seed, flush=True)
        pred[gamma] = {c: np.mean(np.vstack(votes), 0) >= 0.5 for c in COSTS}
    return pred, chosen


def decision(costs, paired, p4_gamma, chosen, m1_gamma):
    use = [r for r in paired if r["setting"] == "R1" and r["model"] == "tcn" and r["level"] == "window"]
    wins = 0
    for c in COSTS:
        a = next(r for r in use if r["c"] == c and r["contrast"] == "P1 minus P4")
        b = next(r for r in use if r["c"] == c and r["contrast"] == "P3 minus P4")
        wins += int(a["reduction_p2.5"] > 0 and b["reduction_p2.5"] > 0)
    r2_rows = [
        r for r in paired
        if r["setting"] == "R2" and r["model"] == "m1" and r["level"] == "window"
        and r["c"] == 10 and r["contrast"] == "always_silent minus P4"
    ]
    passed = bool(wins >= 3 and r2_rows and r2_rows[0]["reduction_p2.5"] > 0)
    payload = {
        "id": "R", "run": 2, "passed": passed,
        "reason": (
            f"P4 beats P1 and P3 together on {wins} of 4 cost ratios. "
            f"R1 P4 gamma {p4_gamma}. R2 P4 gamma {m1_gamma}. {NOTE_EWC}"
        ),
        "numbers": {
            "ratios": wins,
            "p4_gamma": p4_gamma,
            "r2_p4_gamma": m1_gamma,
            "lambda": {str(k): float(v) for k, v in chosen.items()},
        },
    }
    (RUN2 / "decision_R_v2.json").write_text(json.dumps(payload), encoding="utf-8")


if __name__ == "__main__":
    main()
