"""Structural-equation checks. Synthetic cells are not evidence about earthquakes."""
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
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import f1_score

ROOT = Path(r"D:\SEEPS")
RES = ROOT / "results"
OUT = RES / "components" / "SC"
sys.path.insert(0, str(RES))
sys.path.insert(0, str(RES / "components"))
from phase1e_controls import TCNWithSafeAttention  # noqa: E402
from scm import acyclicity, fit_linear_scm  # noqa: E402

EDGE = 0.1
CELLS = [(d, n, noise) for d in (8, 16) for n in (1000, 10000) for noise in (0.2, 0.5, 1.0)]


def sample_dag(rng, d):
    order = rng.permutation(d)
    w = np.zeros((d, d))
    for a in range(d):
        for b in range(a + 1, d):
            if rng.random() < 0.25:
                src, dst = int(order[a]), int(order[b])
                w[src, dst] = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.5))
    return w


def simulate(w, n, noise, rng, kind):
    d = w.shape[0]
    if kind == "gaussian":
        err = rng.normal(scale=noise, size=(n, d))
    else:
        err = rng.exponential(scale=noise, size=(n, d)) - noise
    return err @ np.linalg.inv(np.eye(d) - w)


def skeleton(w, tol=EDGE):
    present = np.abs(w) > tol
    np.fill_diagonal(present, False)
    undirected = present | present.T
    return present, undirected


def shd(true_w, est_w):
    _, true_u = skeleton(true_w, tol=0)
    _, est_u = skeleton(est_w)
    count = 0
    d = true_w.shape[0]
    for i in range(d):
        for j in range(i + 1, d):
            if true_u[i, j] == est_u[i, j]:
                if true_u[i, j]:
                    same = (true_w[i, j] != 0 and est_w[i, j] != 0 and abs(est_w[i, j]) > EDGE) or (
                        true_w[j, i] != 0 and abs(est_w[j, i]) > EDGE
                    )
                    if not same:
                        count += 1
            else:
                count += 1
    return count


def orientation_accuracy(true_w, est_w):
    present, _ = skeleton(true_w, tol=0)
    hits, total = 0, 0
    d = true_w.shape[0]
    for i in range(d):
        for j in range(d):
            if i != j and present[i, j]:
                total += 1
                hits += int(abs(est_w[i, j]) > EDGE and abs(est_w[j, i]) <= EDGE)
    return hits / total if total else np.nan


def edge_f1(true_w, est_w):
    _, true_u = skeleton(true_w, tol=0)
    _, est_u = skeleton(est_w)
    d = true_w.shape[0]
    y = [true_u[i, j] for i in range(d) for j in range(i + 1, d)]
    s = [est_u[i, j] for i in range(d) for j in range(i + 1, d)]
    if sum(y) == 0 or sum(s) == 0:
        return 0.0
    return float(f1_score(y, s))


def correlation_graph(x, rng):
    c = np.corrcoef(x, rowvar=False)
    d = c.shape[0]
    w = np.zeros_like(c)
    for i in range(d):
        for j in range(i + 1, d):
            if abs(c[i, j]) > EDGE:
                if rng.random() < 0.5:
                    w[i, j] = c[i, j]
                else:
                    w[j, i] = c[i, j]
    return w


def partial_graph(x, rng):
    cov = np.cov(x, rowvar=False)
    try:
        prec = np.linalg.pinv(cov)
    except np.linalg.LinAlgError:
        prec = np.eye(cov.shape[0])
    d = prec.shape[0]
    w = np.zeros((d, d))
    for i in range(d):
        for j in range(i + 1, d):
            scale = np.sqrt(abs(prec[i, i] * prec[j, j])) + 1e-8
            value = -prec[i, j] / scale
            if abs(value) > EDGE:
                if rng.random() < 0.5:
                    w[i, j] = value
                else:
                    w[j, i] = value
    return w


def recovery():
    rows = []
    lingam_ok = False
    try:
        import lingam  # noqa: F401
        lingam_ok = True
    except Exception:
        lingam_ok = False
    for d, n, noise in CELLS:
        for rep in range(50):
            rng = np.random.default_rng(1000 * d + n + int(noise * 1000) + rep)
            true = sample_dag(rng, d)
            kind = "gaussian" if rep < 25 else "exponential"
            x = simulate(true, n, noise, rng, kind)
            est = fit_linear_scm(x)
            corr = correlation_graph(x, rng)
            part = partial_graph(x, rng)
            rows.append({
                "d": d, "n": n, "noise": noise, "distribution": kind, "rep": rep,
                "method": "scm", "shd": shd(true, est), "orientation_accuracy": orientation_accuracy(true, est),
                "edge_f1": edge_f1(true, est), "acyclicity": acyclicity(est),
            })
            rows.append({
                "d": d, "n": n, "noise": noise, "distribution": kind, "rep": rep,
                "method": "correlation_random_orientation", "shd": shd(true, corr),
                "orientation_accuracy": orientation_accuracy(true, corr), "edge_f1": edge_f1(true, corr),
            })
            rows.append({
                "d": d, "n": n, "noise": noise, "distribution": kind, "rep": rep,
                "method": "partial_correlation_random_orientation", "shd": shd(true, part),
                "orientation_accuracy": orientation_accuracy(true, part), "edge_f1": edge_f1(true, part),
            })
        print("cell", d, n, noise, flush=True)
    frame = pd.DataFrame(rows)
    frame["lingam_installed"] = lingam_ok
    frame["granger"] = "not applicable: these synthetic latents are not a time series"
    frame["note"] = "synthetic positive control for the graph estimator; not evidence about earthquakes"
    frame.to_csv(OUT / "recovery.csv", index=False)
    return frame


def latent_matrix():
    meta = pd.read_csv(RES / "phase1e_window_meta.csv", usecols=["split", "event_id", "positive", "station", "log_rms"])
    tr = (meta.split == "train_past").to_numpy()
    x = np.asarray(np.load(RES / "phase1e_Xraw.npy", mmap_mode="r")[tr])
    net = TCNWithSafeAttention()
    net.load_state_dict(torch.load(RES / "phase1e_tcn_raw_seed0.pt", map_location="cpu", weights_only=True))
    net.eval()
    h = np.empty((len(x), 64), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(x), 2048):
            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + 2048])).unsqueeze(1)
            z = net.block3(net.block2(net.block1(xb)))
            h[i:i + len(xb)] = net.attention(z).squeeze(-1).numpy()
    pca = PCA(n_components=16, random_state=0)
    z = pca.fit_transform(h)
    return meta.loc[tr].reset_index(drop=True), z.astype(np.float64)


def stability(meta, z):
    ids = meta.event_id.to_numpy()
    uniq = pd.unique(ids)
    groups = {cid: np.flatnonzero(ids == cid) for cid in uniq}
    full = fit_linear_scm(z)
    present, _ = skeleton(full)
    rng = np.random.default_rng(0)
    keys = list(groups)
    counts = np.zeros_like(present, dtype=float)
    for _ in range(200):
        chosen = rng.choice(len(keys), size=len(keys), replace=True)
        idx = np.concatenate([groups[keys[i]] for i in chosen])
        est = fit_linear_scm(z[idx])
        got, _ = skeleton(est)
        counts += got
    freq = counts / 200
    edges = np.argwhere(present)
    stable = int(sum(freq[i, j] >= 0.8 for i, j in edges))
    share = stable / len(edges) if len(edges) else np.nan
    pd.DataFrame([{
        "classifier_seed": 0, "bootstrap_events": 200, "latent": "16 principal components of the 64-d attention vector",
        "n_edges_full_sample": int(len(edges)), "n_stable_at_80": stable, "share_stable": share,
        "note": "Only seed-0 classifier weights are stored, so the five-seed repeat is not completed.",
    }]).to_csv(OUT / "stability.csv", index=False)
    return full, share


def intervene(z, w, j, delta):
    w_do = w.copy()
    w_do[:, j] = 0.0
    u = delta * w_do[j].copy()
    u[j] = delta
    return u @ np.linalg.inv(np.eye(w.shape[0]) - w_do)


def counterfactual(meta, z, w):
    y = meta.positive.to_numpy().astype(int)
    clf = LogisticRegression(max_iter=500, random_state=0)
    clf.fit(z, y)
    base = clf.predict_proba(z)[:, 1]
    sd = z.std(axis=0)
    actual, predicted = [], []
    rng = np.random.default_rng(1)
    shuffled = w.copy()
    off = ~np.eye(w.shape[0], dtype=bool)
    shuffled[off] = rng.permutation(w[off])
    pred_s = []
    for j in range(z.shape[1]):
        changed = z.copy()
        changed[:, j] += sd[j]
        actual.append(float((clf.predict_proba(changed)[:, 1] - base).mean()))
        delta = intervene(z, w, j, sd[j])
        predicted.append(float((clf.predict_proba(z + delta)[:, 1] - base).mean()))
        delta_s = intervene(z, shuffled, j, sd[j])
        pred_s.append(float((clf.predict_proba(z + delta_s)[:, 1] - base).mean()))
    actual, predicted, pred_s = map(np.array, (actual, predicted, pred_s))
    point = spearman(predicted, actual)
    point_s = spearman(pred_s, actual)
    ids = meta.event_id.to_numpy()
    uniq = pd.unique(ids)
    groups = {cid: np.flatnonzero(ids == cid) for cid in uniq}
    keys = list(groups)
    draws, draws_s = [], []
    for _ in range(200):
        idx = np.concatenate([groups[keys[i]] for i in rng.choice(len(keys), size=len(keys), replace=True)])
        a_b, p_b, s_b = [], [], []
        base_b = clf.predict_proba(z[idx])[:, 1]
        for j in range(z.shape[1]):
            changed = z[idx].copy()
            changed[:, j] += sd[j]
            a_b.append((clf.predict_proba(changed)[:, 1] - base_b).mean())
            p_b.append((clf.predict_proba(z[idx] + intervene(z, w, j, sd[j]))[:, 1] - base_b).mean())
            s_b.append((clf.predict_proba(z[idx] + intervene(z, shuffled, j, sd[j]))[:, 1] - base_b).mean())
        draws.append(spearman(np.array(p_b), np.array(a_b)))
        draws_s.append(spearman(np.array(s_b), np.array(a_b)))
    draws, draws_s = np.array(draws), np.array(draws_s)
    red = draws - draws_s
    pd.DataFrame([{
        "spearman_scm": point, "spearman_scm_p2.5": float(np.nanpercentile(draws, 2.5)),
        "spearman_scm_p97.5": float(np.nanpercentile(draws, 97.5)),
        "spearman_shuffled": point_s, "reduction_p2.5": float(np.nanpercentile(red, 2.5)),
        "reduction_p97.5": float(np.nanpercentile(red, 97.5)),
        "head": "logistic regression on the 16 principal components, fit on train_past",
        "note": "model-internal dependence, not a cause of an earthquake",
    }]).to_csv(OUT / "counterfactual.csv", index=False)
    return float(np.nanpercentile(red, 2.5))


def spearman(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(pd.Series(a).corr(pd.Series(b), method="spearman"))


def permutation(meta, z):
    y = meta.positive.to_numpy().astype(float)
    ids = meta.event_id.to_numpy()
    uniq = pd.unique(ids)
    mapping = {cid: y[ids == cid][0] for cid in uniq}
    rng = np.random.default_rng(2)
    false_edges = 0
    for _ in range(50):
        perm = dict(zip(uniq, rng.permutation([mapping[c] for c in uniq])))
        yp = np.array([perm[c] for c in ids])
        data = np.concatenate([z, yp.reshape(-1, 1)], axis=1)
        est = fit_linear_scm(data)
        label = np.abs(est[-1, :-1]).max() if est.shape[0] else 0
        incoming = np.abs(est[:-1, -1]).max() if est.shape[0] else 0
        false_edges += int(max(label, incoming) > EDGE)
    rate = false_edges / 50
    pd.DataFrame([{"permutations": 50, "false_edge_rate": rate, "threshold": EDGE}]).to_csv(OUT / "permutation.csv", index=False)
    return rate


def coefficient(y, score, x):
    reg = LinearRegression()
    reg.fit(np.column_stack([y, x]), score)
    return float(reg.coef_[0])


def adjusted(path_scores, y, station, log_rms, clusters, setting):
    stations = sorted(pd.unique(station))
    eye = {st: i for i, st in enumerate(stations)}
    x = np.zeros((len(y), len(stations) + 1))
    for i, st in enumerate(station):
        x[i, eye[st]] = 1.0
    x[:, -1] = log_rms
    unadj = coefficient(y, path_scores, np.zeros((len(y), 0))) if False else float(LinearRegression().fit(y.reshape(-1, 1), path_scores).coef_[0])
    adj = coefficient(y, path_scores, x)
    ids = pd.unique(clusters)
    folds = np.array_split(ids, 5)
    sy = np.zeros(len(y))
    ss = np.zeros(len(y))
    for fold in folds:
        hold = np.isin(clusters, fold)
        reg_y = LinearRegression().fit(x[~hold], y[~hold])
        reg_s = LinearRegression().fit(x[~hold], path_scores[~hold])
        sy[hold] = y[hold] - reg_y.predict(x[hold])
        ss[hold] = path_scores[hold] - reg_s.predict(x[hold])
    dml = float(LinearRegression().fit(sy.reshape(-1, 1), ss).coef_[0])
    rng = np.random.default_rng(3)
    groups = {cid: np.flatnonzero(clusters == cid) for cid in ids}
    keys = list(groups)
    ratios, uns, adjs, dmls = [], [], [], []
    for _ in range(200):
        idx = np.concatenate([groups[keys[i]] for i in rng.choice(len(keys), size=len(keys), replace=True)])
        u = float(LinearRegression().fit(y[idx].reshape(-1, 1), path_scores[idx]).coef_[0])
        a = coefficient(y[idx], path_scores[idx], x[idx])
        ratios.append(a / u if u else np.nan)
        uns.append(u)
        adjs.append(a)
        dmls.append(dml_coef(y[idx], path_scores[idx], x[idx], clusters[idx]))
    ratios, uns, adjs, dmls = map(np.asarray, (ratios, uns, adjs, dmls))
    return {
        "setting": setting, "unadjusted": unadj, "adjusted_station_log_rms": adj, "double_ml": dml,
        "adjusted_over_unadjusted": adj / unadj if unadj else np.nan,
        "ratio_p2.5": float(np.nanpercentile(ratios, 2.5)), "ratio_p97.5": float(np.nanpercentile(ratios, 97.5)),
        "unadjusted_p2.5": float(np.nanpercentile(uns, 2.5)), "unadjusted_p97.5": float(np.nanpercentile(uns, 97.5)),
        "adjusted_p2.5": float(np.nanpercentile(adjs, 2.5)), "adjusted_p97.5": float(np.nanpercentile(adjs, 97.5)),
        "double_ml_p2.5": float(np.nanpercentile(dmls, 2.5)), "double_ml_p97.5": float(np.nanpercentile(dmls, 97.5)),
    }


def dml_coef(y, score, x, clusters):
    ids = pd.unique(clusters)
    folds = np.array_split(ids, 5)
    sy = np.zeros(len(y))
    ss = np.zeros(len(y))
    for fold in folds:
        hold = np.isin(clusters, fold)
        if int(hold.sum()) == 0 or int((~hold).sum()) < 2:
            continue
        reg_y = LinearRegression().fit(x[~hold], y[~hold])
        reg_s = LinearRegression().fit(x[~hold], score[~hold])
        sy[hold] = y[hold] - reg_y.predict(x[hold])
        ss[hold] = score[hold] - reg_s.predict(x[hold])
    return float(LinearRegression().fit(sy.reshape(-1, 1), ss).coef_[0])


def effects():
    t1 = pd.read_csv(RES / "phase1e_t1_scores.csv")
    rows = [adjusted(t1.p_tcn_raw.to_numpy(), t1.positive.to_numpy().astype(float), t1.station.to_numpy(), t1.log_rms.to_numpy(), t1.event_id.to_numpy(), "clip_T1")]
    meta = pd.read_csv(ROOT / "continuous" / "phase3b_cache" / "meta.csv", usecols=["event_id", "group_id", "station", "log_rms", "kind"])
    z = np.load(RES / "phase3b_scores" / "M1_raw_g10_seed0.npz")
    part = meta.loc[z["te"]].copy()
    score = np.mean([np.load(RES / "phase3b_scores" / f"M1_raw_g10_seed{s}.npz")["te_s"] for s in range(5)], axis=0)
    rows.append(adjusted(score, (part.kind == "pos_g10").to_numpy().astype(float), part.station.to_numpy(), part.log_rms.to_numpy(), part.group_id.to_numpy(), "station_matched_g10"))
    pd.DataFrame(rows).to_csv(OUT / "adjusted_effect.csv", index=False)


def decision(frame, share, reduction_lo, false_rate):
    wins = 0
    for (d, n, noise), g in frame.groupby(["d", "n", "noise"]):
        scm = g[g.method == "scm"].sort_values("rep")
        corr = g[g.method == "correlation_random_orientation"].sort_values("rep")
        diff = scm.orientation_accuracy.to_numpy() - corr.orientation_accuracy.to_numpy()
        if np.nanpercentile(diff, 2.5) > 0:
            wins += 1
    passed = bool(wins >= 6 and share >= 0.5 and reduction_lo > 0 and false_rate <= 0.05)
    reason = (
        f"orientation beats correlation in {wins} of 12 cells; stable-edge share {share}; "
        f"counterfactual reduction lower bound {reduction_lo}; permutation false-edge rate {false_rate}. "
        "These are model-internal dependencies, not causes of earthquakes."
    )
    payload = {"id": "SC", "passed": passed, "reason": reason, "numbers": {"cells_won": wins, "share_stable": share, "false_edge_rate": false_rate}}
    (OUT / "decision_SC.json").write_text(json.dumps(payload), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(8, 4))
    labels, vals = [], []
    for (d, n, noise), g in frame.groupby(["d", "n", "noise"]):
        labels.append(f"d{d} n{n} s{noise}")
        vals.append(g[g.method == "scm"].orientation_accuracy.mean())
    ax.bar(range(len(vals)), vals)
    ax.set_xticks(range(len(vals)), labels, rotation=90, fontsize=7)
    ax.set_ylabel("orientation accuracy")
    ax.set_title("synthetic positive control")
    fig.tight_layout()
    fig.savefig(OUT / "fig13_orientation.png", dpi=120)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    effects()
    frame = recovery()
    meta, z = latent_matrix()
    _, share = stability(meta, z)
    w = fit_linear_scm(z)
    reduction_lo = counterfactual(meta, z, w)
    false_rate = permutation(meta, z)
    decision(frame, share, reduction_lo, false_rate)
    print("done", flush=True)


if __name__ == "__main__":
    main()
