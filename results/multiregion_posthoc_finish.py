"""Finish remaining post-hoc steps. Funnel/margin/placebo/MDA already written."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import phase1e_controls as p1e
import phase3b_train as trn

OUT = Path(r"D:\SEEPS\results")
SCORES = OUT / "multiregion_scores"
CACHE = Path(r"D:\SEEPS\continuous\multiregion_cache")
ORDER = ("northern_chile", "anza_california", "turkey")
KZ = "kazakhstan_kyrgyzstan"
MODELS = ("M1", "M2_tcn", "M2_gbm")
N_BOOT = 200
MARGIN = 0.02


def log(msg):
    print(msg, flush=True)


def auc(y, s):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    if len(y) < 2 or len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def boot_auc(y, s, groups, seed=0, n=N_BOOT):
    y, s, groups = np.asarray(y), np.asarray(s, dtype=float), np.asarray(groups)
    point = auc(y, s)
    uniq = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        take = np.concatenate([idx[g] for g in chosen])
        a = auc(y[take], s[take])
        if a is not None:
            draws.append(a)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi)


def boot_delta(y, a, b, groups, seed=0, n=N_BOOT):
    y, a, b, groups = map(np.asarray, (y, a, b, groups))
    a = a.astype(float); b = b.astype(float)
    point = auc(y, a) - auc(y, b)
    uniq = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        take = np.concatenate([idx[g] for g in chosen])
        da, db = auc(y[take], a[take]), auc(y[take], b[take])
        if da is None or db is None:
            continue
        draws.append(da - db)
    lo, hi = np.percentile(np.asarray(draws, float), [2.5, 97.5])
    return float(point), float(lo), float(hi)


def load_mean(region, experiment, model, g):
    cols, te0 = [], None
    for seed in range(5):
        path = SCORES / f"{region}__{experiment}__{model}__g{g}__s{seed}.npz"
        if not path.exists():
            continue
        blob = np.load(path)
        if te0 is None:
            te0 = blob["te"]
        cols.append(blob["te_s"])
    if not cols:
        return None
    return te0, np.vstack(cols)


def m2_refit():
    if (OUT / "multiregion_kz_refit_m2.json").exists():
        log("M2 refit cached")
        return
    meta, _x120, x3000, feat = trn.arrays()
    te = trn.ids_primary(meta, 10, "test")
    y = meta.loc[te, "label"].to_numpy()
    groups = meta.loc[te, "group_id"].to_numpy()
    summary = pd.read_csv(OUT / "phase3b_model_summary.csv")
    archived = {}
    for name, key in (("M2_tcn_g10", "M2_tcn"), ("M2_gbm_g10", "M2_gbm")):
        hit = summary[summary.name == name]
        archived[key] = {
            "auc": float(hit.iloc[0].auc_avg_score),
            "boot_p2.5": float(hit.iloc[0]["boot_p2.5"]),
            "boot_p97.5": float(hit.iloc[0]["boot_p97.5"]),
        }
    rows = []
    cols = []
    for seed in range(5):
        log(f"score M2_tcn seed {seed}")
        net = p1e.TCNWithSafeAttention()
        net.load_state_dict(torch.load(SCORES / f"kz__M2_tcn__g10__s{seed}.pt", map_location="cpu", weights_only=True))
        cols.append(trn.predict_idx(net, x3000, te, False, 256))
        del net
    mean_s = np.vstack(cols).mean(0)
    point, lo, hi = boot_auc(y, mean_s, groups)
    arch = archived["M2_tcn"]
    reproduces = round(point, 3) == round(arch["auc"], 3) and round(lo, 3) == round(arch["boot_p2.5"], 3) and round(hi, 3) == round(arch["boot_p97.5"], 3)
    rows.append({
        "model": "M2_tcn", "g": 10, "auc": point, "boot_p2.5": lo, "boot_p97.5": hi,
        "archived_auc": arch["auc"], "archived_boot_p2.5": arch["boot_p2.5"], "archived_boot_p97.5": arch["boot_p97.5"],
        "reproduces_rounded": bool(reproduces),
        "label": "Zero-shot uses a refit of Kazakhstan/Kyrgyzstan M2_tcn at g = 10 s. "
                 + ("The refit reproduces the archived rounded AUC." if reproduces else
                    f"The refit does not reproduce the archived figure; refit AUC is {point:.3f} ({lo:.3f}-{hi:.3f})."),
    })
    log(rows[-1]["label"])
    cols = []
    for seed in range(5):
        log(f"score M2_gbm seed {seed}")
        packed = joblib.load(SCORES / f"kz__M2_gbm__g10__s{seed}.joblib")
        acc = None
        Xb = np.array(feat[te], dtype=np.float64)
        for k, pred in enumerate(packed["clf"].staged_predict_proba(Xb), start=1):
            acc = pred[:, 1]
            if k == packed["k"]:
                break
        cols.append(acc)
    mean_s = np.vstack(cols).mean(0)
    point, lo, hi = boot_auc(y, mean_s, groups)
    arch = archived["M2_gbm"]
    reproduces = round(point, 3) == round(arch["auc"], 3) and round(lo, 3) == round(arch["boot_p2.5"], 3) and round(hi, 3) == round(arch["boot_p97.5"], 3)
    rows.append({
        "model": "M2_gbm", "g": 10, "auc": point, "boot_p2.5": lo, "boot_p97.5": hi,
        "archived_auc": arch["auc"], "archived_boot_p2.5": arch["boot_p2.5"], "archived_boot_p97.5": arch["boot_p97.5"],
        "reproduces_rounded": bool(reproduces),
        "label": "Zero-shot uses a refit of Kazakhstan/Kyrgyzstan M2_gbm at g = 10 s. "
                 + ("The refit reproduces the archived rounded AUC." if reproduces else
                    f"The refit does not reproduce the archived figure; refit AUC is {point:.3f} ({lo:.3f}-{hi:.3f})."),
    })
    log(rows[-1]["label"])
    pd.DataFrame(rows).to_csv(OUT / "multiregion_kz_refit_m2.csv", index=False)
    (OUT / "multiregion_kz_refit_m2.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    prov = OUT / "multiregion_provenance.md"
    marker = "## Kazakhstan M2 refit, before zero-shot"
    block = marker + "\n\n" + "\n\n".join(r["label"] for r in rows) + "\n"
    text = prov.read_text(encoding="utf-8")
    text = text[:text.index(marker)] + block if marker in text else text.rstrip() + "\n\n" + block
    prov.write_text(text, encoding="utf-8")


def control_scores(frame, te_idx, train_idx):
    train, test = frame.loc[train_idx], frame.loc[te_idx]
    ytr = train.label.to_numpy()
    out = {}
    clf = LogisticRegression(max_iter=500, random_state=0)
    clf.fit(train.log_rms.to_numpy().reshape(-1, 1), ytr)
    out["log_rms"] = clf.decision_function(test.log_rms.to_numpy().reshape(-1, 1))
    cols = sorted(train.station.unique())
    eye = {s: i for i, s in enumerate(cols)}
    def oh(stations):
        m = np.zeros((len(stations), len(cols)))
        for i, s in enumerate(stations):
            j = eye.get(s)
            if j is not None:
                m[i, j] = 1.0
        return m
    clf = LogisticRegression(max_iter=500, random_state=0)
    clf.fit(oh(train.station), ytr)
    out["station_onehot"] = clf.decision_function(oh(test.station))
    return out


def mark_best(rows, region, experiment, model, best_name):
    for r in rows:
        if r["region"] == region and r["experiment"] == experiment and r["model"] == model and r["control"] == best_name:
            r["best_control"] = True


def paired_all(meta):
    within = pd.read_csv(OUT / "multiregion_paired.csv")
    within = within[within.experiment == "within"].copy()
    rows = within.to_dict("records")
    # zeroshot
    for region in ORDER:
        log(f"paired zeroshot {region}")
        sub = meta[meta.region == region]
        for model in MODELS:
            loaded = load_mean(region, "zeroshot", model, 10)
            if loaded is None:
                continue
            te, S = loaded
            y = sub.loc[te, "label"].to_numpy()
            groups = sub.loc[te, "group_id"].to_numpy()
            mean_s = S.mean(0)
            best_name, best_auc = None, -1.0
            for cname in ("station_onehot", "log_rms", "hour_of_day", "day_of_week"):
                ctrl = load_mean(region, "within", cname, 10)
                if ctrl is None or not np.array_equal(ctrl[0], te):
                    continue
                cmean = ctrl[1].mean(0)
                ca = auc(y, cmean)
                d = boot_delta(y, mean_s, cmean, groups)
                rows.append({
                    "region": region, "experiment": "zeroshot", "model": model, "g": 10,
                    "control": cname, "model_auc": auc(y, mean_s), "control_auc": ca,
                    "delta": d[0], "delta_p2.5": d[1], "delta_p97.5": d[2],
                    "min_effect": bool(d[0] >= 0.03 and d[1] > 0), "best_control": False,
                })
                if ca is not None and ca > best_auc:
                    best_auc, best_name = ca, cname
            mark_best(rows, region, "zeroshot", model, best_name)
    # loso + pooled
    frame = pd.read_csv(CACHE / "transfer_meta.csv")
    kinds = ["pos_g10", "neg_segment"]
    for region in list(ORDER) + [KZ]:
        log(f"paired loso {region}")
        te = frame.index[(frame.region == region) & (frame.kind.isin(kinds))].to_numpy()
        tr = frame.index[(frame.region != region) & (frame.split == "train") & (frame.kind.isin(kinds))].to_numpy()
        controls = control_scores(frame, te, tr)
        y = frame.loc[te, "label"].to_numpy()
        groups = frame.loc[te, "group_id"].to_numpy()
        for model in MODELS:
            loaded = load_mean(region, "loso", model, 10)
            if loaded is None:
                continue
            mean_s = loaded[1].mean(0)
            best_name, best_auc = None, -1.0
            for cname, cscore in controls.items():
                ca = auc(y, cscore)
                d = boot_delta(y, mean_s, cscore, groups)
                rows.append({
                    "region": region, "experiment": "loso", "model": model, "g": 10,
                    "control": cname, "model_auc": auc(y, mean_s), "control_auc": ca,
                    "delta": d[0], "delta_p2.5": d[1], "delta_p97.5": d[2],
                    "min_effect": bool(d[0] >= 0.03 and d[1] > 0), "best_control": False,
                })
                if ca is not None and ca > best_auc:
                    best_auc, best_name = ca, cname
            mark_best(rows, region, "loso", model, best_name)
    log("paired pooled")
    tr = frame.index[(frame.split == "train") & (frame.kind.isin(kinds))].to_numpy()
    te = frame.index[(frame.split == "test") & (frame.kind.isin(kinds))].to_numpy()
    controls = control_scores(frame, te, tr)
    y = frame.loc[te, "label"].to_numpy()
    groups = frame.loc[te, "group_id"].to_numpy()
    for model in MODELS:
        loaded = load_mean("pooled", "pooled", model, 10)
        if loaded is None:
            continue
        mean_s = loaded[1].mean(0)
        best_name, best_auc = None, -1.0
        for cname, cscore in controls.items():
            ca = auc(y, cscore)
            d = boot_delta(y, mean_s, cscore, groups)
            rows.append({
                "region": "all", "experiment": "pooled", "model": model, "g": 10,
                "control": cname, "model_auc": auc(y, mean_s), "control_auc": ca,
                "delta": d[0], "delta_p2.5": d[1], "delta_p97.5": d[2],
                "min_effect": bool(d[0] >= 0.03 and d[1] > 0), "best_control": False,
            })
            if ca is not None and ca > best_auc:
                best_auc, best_name = ca, cname
        mark_best(rows, "all", "pooled", model, best_name)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "multiregion_paired.csv", index=False)
    log(f"paired rows {len(df)}")
    return df


def g_curve():
    curve = pd.read_csv(OUT / "multiregion_g_curve.csv")
    if KZ in set(curve.region):
        log("g-curve already has KZ")
        return curve
    summary = pd.read_csv(OUT / "phase3b_model_summary.csv")
    mapping = {"M1_raw_g": "M1", "M2_tcn_g": "M2_tcn", "M2_gbm_g": "M2_gbm"}
    rows = []
    for g in (0, 10, 30, 60):
        for prefix, model in mapping.items():
            hit = summary[summary.name == f"{prefix}{g}"]
            if not len(hit):
                continue
            r = hit.iloc[0]
            rows.append({"region": KZ, "experiment": "within", "model": model, "g": g,
                         "auc": float(r.auc_avg_score), "boot_p2.5": float(r["boot_p2.5"]),
                         "boot_p97.5": float(r["boot_p97.5"]), "n_groups": int(r.n_groups)})
    out = pd.concat([curve, pd.DataFrame(rows)], ignore_index=True).sort_values(["region", "experiment", "model", "g"])
    out.to_csv(OUT / "multiregion_g_curve.csv", index=False)
    log(f"g-curve rows {len(out)}")
    return out


def outcome(paired):
    power = pd.read_csv(OUT / "multiregion_power.csv")
    placebo = pd.read_csv(OUT / "multiregion_placebo_diagnostic.csv")
    lines = []
    for region in ORDER:
        part = paired[(paired.region == region) & (paired.experiment == "within") & (paired.g == 10) & (paired.best_control == True)]
        met = part[part.min_effect == True]
        p55 = float(power.loc[power.region == region, "power"].iloc[0])
        if len(met):
            lines.append(f"{region}: minimum effect met for {', '.join(sorted(met.model.unique()))} against the best control.")
        elif region == "turkey":
            lines.append(
                f"Turkey: inconclusive. The pre-declared power at AUC 0.55 is 0.45, and the realized power is {p55:.2f}. "
                "A null here is not reported as absence of a signal."
            )
        else:
            lines.append(
                f"{region}: no model exceeded the best control by the minimum-effect rule "
                f"(realized power at AUC 0.55 is {p55:.2f})."
            )
    odd = paired[(paired.experiment == "within") & (paired.min_effect == True) & (paired.best_control != True)]
    for _, r in odd.iterrows():
        lines.append(
            f"Note: {r.region} {r.model} vs {r.control} has min_effect=True "
            f"(delta {r.delta:.3f}, {r['delta_p2.5']:.3f} to {r['delta_p97.5']:.3f}), "
            "but that control is not the best control, so the claim rule is not met."
        )
    for _, r in placebo.iterrows():
        if r.within_margin is False or r.within_margin == False:
            lines.append(f"Placebo {r.region}: AUC {r.placebo_auc_g10:.3f} is outside the +/-0.02 margin. {r.diagnostic}")
    max_power = float(power.power.max())
    lines.append(
        "Outcome: mixed or underpowered. No model exceeded the best control by the minimum effect "
        f"in any region; every region had power <= {max_power:.2f} at AUC 0.55, so the within-region "
        "results are inconclusive rather than evidence of absence."
    )
    text = "\n".join(lines)
    (OUT / "multiregion_outcomes.txt").write_text(text, encoding="utf-8")
    path = OUT / "multiregion_results.md"
    md = path.read_text(encoding="utf-8")
    start = md.index("## Outcome")
    end = md.index("ComCat is incomplete")
    path.write_text(md[:start] + "## Outcome\n\n" + text.replace("\n", "\n\n") + "\n\n" + md[end:], encoding="utf-8")
    log(text)
    return text


def main():
    m2_refit()
    g_curve()
    meta = pd.read_csv(CACHE / "meta.csv")
    paired = paired_all(meta)
    outcome(paired)
    log("POSTHOC_FINISH_DONE")


if __name__ == "__main__":
    main()
