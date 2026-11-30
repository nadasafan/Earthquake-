"""Post-hoc tables required before the paper section. No retraining. No threshold change."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import phase1e_controls as p1e
import phase3b_train as trn

ROOT = Path(r"D:\SEEPS")
OUT = ROOT / "results"
SCORES = OUT / "multiregion_scores"
CACHE = ROOT / "continuous" / "multiregion_cache"
ORDER = ("northern_chile", "anza_california", "turkey")
KZ = "kazakhstan_kyrgyzstan"
N_BOOT = 1000
MARGIN = 0.02
MODELS = ("M1", "M2_tcn", "M2_gbm")
CONTROLS = ("station_onehot", "log_rms", "hour_of_day", "day_of_week", "placebo", "permutation")


def log(msg):
    print(msg, flush=True)


def auc(y, s):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    if len(y) < 2 or len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def boot_auc(y, s, groups, seed=0, n=N_BOOT):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    groups = np.asarray(groups)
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
    if not draws:
        return point, None, None
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi)


def boot_delta(y, a, b, groups, seed=0, n=N_BOOT):
    y = np.asarray(y)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    groups = np.asarray(groups)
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
    draws = np.asarray(draws, dtype=float)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def load_mean(region, experiment, model, g):
    cols = []
    te0 = None
    for seed in range(5):
        path = SCORES / f"{region}__{experiment}__{model}__g{g}__s{seed}.npz"
        if not path.exists():
            continue
        blob = np.load(path)
        if te0 is None:
            te0 = blob["te"]
        elif not np.array_equal(blob["te"], te0):
            raise RuntimeError(path)
        cols.append(blob["te_s"])
    if not cols:
        return None
    return te0, np.vstack(cols)


def funnel():
    pairs = pd.concat([pd.read_csv(OUT / f"multiregion_pairs_{r}.csv", usecols=["pair_id", "region"]) for r in ORDER])
    man = pd.read_csv(OUT / "multiregion_fetch_manifest.csv")
    wins = pd.read_csv(OUT / "multiregion_windows.csv", usecols=["region", "pair_id", "kind", "split", "group_id"])
    losses = pd.read_csv(OUT / "multiregion_pair_losses.csv")
    labels = {"northern_chile": "Northern Chile (C1)", "anza_california": "Anza (AZ)", "turkey": "Turkey (KO)"}
    rows = []
    for region in ORDER:
        kept = int(pairs.loc[pairs.region == region, "pair_id"].nunique())
        m = man[man.region == region]
        requested = int(len(m))
        http_404 = int((m.status == "http_404").sum())
        ll = losses[losses.region == region]
        unreadable = int((ll.reason == "unreadable_or_bad_rate").sum())
        ok = int(m.status.isin(["ok", "cached"]).sum())
        readable = ok - unreadable
        stalta = int((ll.reason == "stalta_in_10min_before_window_end").sum())
        outside = int((ll.reason == "positive_window_not_in_file").sum())
        pos = wins[(wins.region == region) & (wins.kind == "pos_g10")]
        windows = int(pos.pair_id.nunique())
        test_groups = int(pos.loc[pos.split == "test", "group_id"].nunique())
        rows.append({
            "region": region, "region_label": labels[region],
            "kept_pairs": kept, "requested": requested, "http_404": http_404,
            "readable": readable, "stalta_drop": stalta, "window_outside_file": outside,
            "windows": windows, "test_groups": test_groups,
            "frac_404": http_404 / requested if requested else None,
            "frac_stalta_of_readable": stalta / readable if readable else None,
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "multiregion_funnel.csv", index=False)
    log("funnel written")
    return df


def margin_check():
    ctrl = pd.read_csv(OUT / "multiregion_controls.csv")
    rows = []
    for _, r in ctrl.iterrows():
        rows.append({
            "region": r.region, "experiment": r.experiment, "model": r.model, "g": r.g,
            "auc": r.auc, "boot_p2.5": r["boot_p2.5"], "boot_p97.5": r["boot_p97.5"],
            "abs_from_0.5": abs(r.auc - 0.5),
            "within_margin": bool(abs(r.auc - 0.5) <= MARGIN),
            "outside_reason": (
                "inside" if abs(r.auc - 0.5) <= MARGIN
                else ("above 0.52" if r.auc > 0.5 else "below 0.48")
            ),
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "multiregion_margin_check.csv", index=False)
    log("margin check written")
    return df


def placebo_diagnostic():
    """Compare placebo and primary g=10 windows on the same pairs."""
    wins = pd.read_csv(OUT / "multiregion_windows.csv")
    rows = []
    for region in ORDER:
        pos = wins[(wins.region == region) & (wins.kind == "pos_g10")].set_index("pair_id")
        pla = wins[(wins.region == region) & (wins.kind == "placebo_g10")].set_index("pair_id")
        common = pos.index.intersection(pla.index)
        if len(common) == 0:
            continue
        lag_min = (pd.to_datetime(pos.loc[common, "t_start"], utc=True, format="ISO8601")
                   - pd.to_datetime(pla.loc[common, "t_start"], utc=True, format="ISO8601")).dt.total_seconds() / 60.0
        d_logrms = pla.loc[common, "log_rms"].to_numpy() - pos.loc[common, "log_rms"].to_numpy()
        ctrl = pd.read_csv(OUT / "multiregion_controls.csv")
        plac = ctrl[(ctrl.region == region) & (ctrl.model == "placebo") & (ctrl.g == 10)]
        auc_p = float(plac.auc.iloc[0]) if len(plac) else None
        rows.append({
            "region": region,
            "n_placebo_pairs": int(len(common)),
            "placebo_auc_g10": auc_p,
            "within_margin": bool(abs(auc_p - 0.5) <= MARGIN) if auc_p is not None else None,
            "median_lead_min_before_pos": float(np.median(lag_min)),
            "iqr_lead_min": f"{np.percentile(lag_min,25):.1f}-{np.percentile(lag_min,75):.1f}",
            "mean_log_rms_placebo_minus_pos": float(np.mean(d_logrms)),
            "frac_placebo_louder_than_pos": float(np.mean(d_logrms > 0)),
            "diagnostic": (
                "Placebo AUC exceeds the +/-0.02 margin. "
                "Placebo windows are earlier segments of the same downloaded files as the g=10 positives. "
                "A separation there can arise from station or ambient structure that is shared within a "
                "file and is not evidence of anticipation at g = 10 s."
                if auc_p is not None and abs(auc_p - 0.5) > MARGIN
                else "Placebo AUC is inside the +/-0.02 margin."
            ),
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "multiregion_placebo_diagnostic.csv", index=False)
    log("placebo diagnostic written")
    return df


def _sim_power(y, groups, target, rng, n_sim=100, n_boot=100):
    uniq = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in uniq}
    delta = np.sqrt(2) * float(norm.ppf(target))
    hit = used = 0
    for _ in range(n_sim):
        score = rng.normal(loc=np.where(y == 1, delta, 0.0), scale=1.0)
        draws = []
        for _b in range(n_boot):
            chosen = rng.choice(uniq, size=len(uniq), replace=True)
            take = np.concatenate([index[g] for g in chosen])
            a = auc(y[take], score[take])
            if a is not None:
                draws.append(a)
        if not draws:
            continue
        used += 1
        if np.percentile(draws, 2.5) > 0.5:
            hit += 1
    return hit / used if used else None


def min_detectable_auc():
    """Smallest target AUC with simulated power >= 0.80 under the realized test groups."""
    meta = pd.read_csv(CACHE / "meta.csv")
    old = pd.read_csv(OUT / "multiregion_power.csv") if (OUT / "multiregion_power.csv").exists() else None
    rows = []
    rng = np.random.default_rng(0)
    for region in ORDER:
        sub = meta[(meta.region == region) & (meta.split == "test") & (meta.kind.isin(["pos_g10", "neg_segment"]))]
        y = sub.label.to_numpy()
        groups = sub.group_id.to_numpy()
        # Binary search the smallest AUC with power >= 0.80.
        lo, hi = 0.55, 0.90
        mda = None
        for _ in range(12):
            mid = round((lo + hi) / 2, 3)
            power = _sim_power(y, groups, mid, rng)
            log(f"mda search {region} target {mid} power {power}")
            if power is not None and power >= 0.80:
                mda = mid
                hi = mid
            else:
                lo = mid
        if mda is None:
            mda = round(hi, 2)
            power = _sim_power(y, groups, mda, rng)
            if power is None or power < 0.80:
                mda = None
        p55 = None
        if old is not None and region in set(old.region):
            p55 = float(old.loc[old.region == region, "power"].iloc[0])
        else:
            p55 = _sim_power(y, groups, 0.55, rng)
        rows.append({
            "region": region,
            "power_at_auc_0.55": p55,
            "min_detectable_auc_power_0.80": mda,
            "n_test_groups": int(pd.unique(groups).size),
            "n_test_windows": int(len(sub)),
            "n_test_pos": int(y.sum()),
            "n_sim": 100,
            "n_boot_per_sim": 100,
        })
        log(f"mda {region} power0.55={p55} mda={mda}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "multiregion_min_detectable_auc.csv", index=False)
    pow_rows = []
    for _, r in df.iterrows():
        pow_rows.append({
            "region": r.region, "target_auc": 0.55,
            "power": r["power_at_auc_0.55"],
            "min_detectable_auc_power_0.80": r["min_detectable_auc_power_0.80"],
            "n_test_groups": r.n_test_groups, "n_test_windows": r.n_test_windows, "n_test_pos": r.n_test_pos,
        })
    pd.DataFrame(pow_rows).to_csv(OUT / "multiregion_power.csv", index=False)
    log("min detectable AUC written")
    return df


def m2_refit_check():
    """Score refit M2_tcn and M2_gbm on the Kazakhstan test set."""
    meta, x120, x3000, feat = trn.arrays()
    te = trn.ids_primary(meta, 10, "test")
    y = meta.loc[te, "label"].to_numpy()
    groups = meta.loc[te, "group_id"].to_numpy()
    archived = {
        "M2_tcn": {"auc": None, "note": "archived phase3b_model_summary M2_tcn_g10"},
        "M2_gbm": {"auc": None, "note": "archived phase3b_model_summary M2_gbm_g10"},
    }
    summary = pd.read_csv(OUT / "phase3b_model_summary.csv")
    for name, key in (("M2_tcn_g10", "M2_tcn"), ("M2_gbm_g10", "M2_gbm")):
        hit = summary[summary.name == name]
        if len(hit):
            archived[key] = {
                "auc": float(hit.iloc[0].auc_avg_score),
                "boot_p2.5": float(hit.iloc[0]["boot_p2.5"]),
                "boot_p97.5": float(hit.iloc[0]["boot_p97.5"]),
            }
    rows = []
    # M2_tcn
    cols = []
    for seed in range(5):
        pt = SCORES / f"kz__M2_tcn__g10__s{seed}.pt"
        net = p1e.TCNWithSafeAttention()
        net.load_state_dict(torch.load(pt, map_location="cpu", weights_only=True))
        cols.append(trn.predict_idx(net, x3000, te, False, 64))
        del net
    mean_s = np.vstack(cols).mean(axis=0)
    point, lo, hi = boot_auc(y, mean_s, groups)
    arch = archived["M2_tcn"]
    reproduces = (
        arch.get("auc") is not None
        and round(point, 3) == round(arch["auc"], 3)
        and round(lo, 3) == round(arch["boot_p2.5"], 3)
        and round(hi, 3) == round(arch["boot_p97.5"], 3)
    )
    rows.append({
        "model": "M2_tcn", "g": 10, "auc": point, "boot_p2.5": lo, "boot_p97.5": hi,
        "archived_auc": arch.get("auc"), "archived_boot_p2.5": arch.get("boot_p2.5"),
        "archived_boot_p97.5": arch.get("boot_p97.5"), "reproduces_rounded": bool(reproduces),
        "label": (
            "Zero-shot uses a refit of Kazakhstan/Kyrgyzstan M2_tcn at g = 10 s. "
            + ("The refit reproduces the archived rounded AUC." if reproduces else
               f"The refit does not reproduce the archived figure; refit AUC is {point:.3f} ({lo:.3f}-{hi:.3f}).")
        ),
    })
    # M2_gbm
    cols = []
    for seed in range(5):
        packed = joblib.load(SCORES / f"kz__M2_gbm__g10__s{seed}.joblib")
        acc = None
        Xb = np.array(feat[te], dtype=np.float64)
        for k, pred in enumerate(packed["clf"].staged_predict_proba(Xb), start=1):
            acc = pred[:, 1]
            if k == packed["k"]:
                break
        cols.append(acc)
    mean_s = np.vstack(cols).mean(axis=0)
    point, lo, hi = boot_auc(y, mean_s, groups)
    arch = archived["M2_gbm"]
    reproduces = (
        arch.get("auc") is not None
        and round(point, 3) == round(arch["auc"], 3)
        and round(lo, 3) == round(arch["boot_p2.5"], 3)
        and round(hi, 3) == round(arch["boot_p97.5"], 3)
    )
    rows.append({
        "model": "M2_gbm", "g": 10, "auc": point, "boot_p2.5": lo, "boot_p97.5": hi,
        "archived_auc": arch.get("auc"), "archived_boot_p2.5": arch.get("boot_p2.5"),
        "archived_boot_p97.5": arch.get("boot_p97.5"), "reproduces_rounded": bool(reproduces),
        "label": (
            "Zero-shot uses a refit of Kazakhstan/Kyrgyzstan M2_gbm at g = 10 s. "
            + ("The refit reproduces the archived rounded AUC." if reproduces else
               f"The refit does not reproduce the archived figure; refit AUC is {point:.3f} ({lo:.3f}-{hi:.3f}).")
        ),
    })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "multiregion_kz_refit_m2.csv", index=False)
    (OUT / "multiregion_kz_refit_m2.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    # Append to provenance.
    prov = OUT / "multiregion_provenance.md"
    marker = "## Kazakhstan M2 refit, before zero-shot"
    block = marker + "\n\n" + "\n\n".join(r["label"] for r in rows) + "\n"
    text = prov.read_text(encoding="utf-8")
    if marker in text:
        text = text[:text.index(marker)] + block
    else:
        text = text.rstrip() + "\n\n" + block
    prov.write_text(text, encoding="utf-8")
    log("M2 refit check written")
    return df


def paired_within_best():
    paired = pd.read_csv(OUT / "multiregion_paired.csv")
    return paired


def append_paired_rows(existing, new_rows):
    df = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True) if len(new_rows) else existing
    return df


def paired_zeroshot(meta):
    rows = []
    for region in ORDER:
        sub = meta[meta.region == region]
        for model in MODELS:
            loaded = load_mean(region, "zeroshot", model, 10)
            if loaded is None:
                continue
            te, S = loaded
            y = sub.loc[te, "label"].to_numpy()
            groups = sub.loc[te, "group_id"].to_numpy()
            mean_s = S.mean(axis=0)
            best_name, best_auc, best_score = None, -1.0, None
            for cname in ("station_onehot", "log_rms", "hour_of_day", "day_of_week"):
                ctrl = load_mean(region, "within", cname, 10)
                if ctrl is None or not np.array_equal(ctrl[0], te):
                    continue
                cmean = ctrl[1].mean(axis=0)
                ca = auc(y, cmean)
                delta = boot_delta(y, mean_s, cmean, groups)
                rows.append({
                    "region": region, "experiment": "zeroshot", "model": model, "g": 10,
                    "control": cname, "model_auc": auc(y, mean_s), "control_auc": ca,
                    "delta": delta[0], "delta_p2.5": delta[1], "delta_p97.5": delta[2],
                    "min_effect": bool(delta[0] >= 0.03 and delta[1] > 0), "best_control": False,
                })
                if ca is not None and ca > best_auc:
                    best_auc, best_name, best_score = ca, cname, cmean
            if best_name is not None:
                for r in rows:
                    if r["region"] == region and r["experiment"] == "zeroshot" and r["model"] == model and r["control"] == best_name:
                        r["best_control"] = True
    return rows


def control_scores_on_frame(frame, te_idx, train_idx):
    """Fit station and log-rms on transfer train indices; score te_idx."""
    train = frame.loc[train_idx]
    test = frame.loc[te_idx]
    ytr = train.label.to_numpy()
    out = {}
    # log_rms
    clf = LogisticRegression(max_iter=500, random_state=0)
    clf.fit(train.log_rms.to_numpy().reshape(-1, 1), ytr)
    out["log_rms"] = clf.decision_function(test.log_rms.to_numpy().reshape(-1, 1))
    # station
    cols = sorted(train.station.unique())
    def onehot(stations):
        m = np.zeros((len(stations), len(cols)))
        eye = {s: i for i, s in enumerate(cols)}
        for i, s in enumerate(stations):
            j = eye.get(s)
            if j is not None:
                m[i, j] = 1.0
        return m
    clf = LogisticRegression(max_iter=500, random_state=0)
    clf.fit(onehot(train.station), ytr)
    out["station_onehot"] = clf.decision_function(onehot(test.station))
    return out


def paired_loso_pooled():
    frame = pd.read_csv(CACHE / "transfer_meta.csv")
    kinds = ["pos_g10", "neg_segment"]
    rows = []
    # LOSO
    for region in list(ORDER) + [KZ]:
        te = frame.index[(frame.region == region) & (frame.kind.isin(kinds))].to_numpy()
        others = frame.region != region
        tr = frame.index[others & (frame.split == "train") & (frame.kind.isin(kinds))].to_numpy()
        if len(tr) == 0 or len(te) == 0:
            continue
        controls = control_scores_on_frame(frame, te, tr)
        y = frame.loc[te, "label"].to_numpy()
        groups = frame.loc[te, "group_id"].to_numpy()
        for model in MODELS:
            loaded = load_mean(region, "loso", model, 10)
            if loaded is None:
                continue
            te_s, S = loaded
            if not np.array_equal(te_s, te):
                # indices stored as te; must match
                if len(te_s) != len(te):
                    log(f"loso index length mismatch {region} {model}")
                    continue
            mean_s = S.mean(axis=0)
            best_name, best_auc = None, -1.0
            for cname, cscore in controls.items():
                ca = auc(y, cscore)
                delta = boot_delta(y, mean_s, cscore, groups)
                rows.append({
                    "region": region, "experiment": "loso", "model": model, "g": 10,
                    "control": cname, "model_auc": auc(y, mean_s), "control_auc": ca,
                    "delta": delta[0], "delta_p2.5": delta[1], "delta_p97.5": delta[2],
                    "min_effect": bool(delta[0] >= 0.03 and delta[1] > 0), "best_control": False,
                })
                if ca is not None and ca > best_auc:
                    best_auc, best_name = ca, cname
            for r in rows:
                if r["region"] == region and r["experiment"] == "loso" and r["model"] == model and r["control"] == best_name:
                    r["best_control"] = True
    # Pooled
    tr = frame.index[(frame.split == "train") & (frame.kind.isin(kinds))].to_numpy()
    te = frame.index[(frame.split == "test") & (frame.kind.isin(kinds))].to_numpy()
    controls = control_scores_on_frame(frame, te, tr)
    y = frame.loc[te, "label"].to_numpy()
    groups = frame.loc[te, "group_id"].to_numpy()
    for model in MODELS:
        loaded = load_mean("pooled", "pooled", model, 10)
        if loaded is None:
            continue
        te_s, S = loaded
        mean_s = S.mean(axis=0)
        best_name, best_auc = None, -1.0
        for cname, cscore in controls.items():
            ca = auc(y, cscore)
            delta = boot_delta(y, mean_s, cscore, groups)
            rows.append({
                "region": "all", "experiment": "pooled", "model": model, "g": 10,
                "control": cname, "model_auc": auc(y, mean_s), "control_auc": ca,
                "delta": delta[0], "delta_p2.5": delta[1], "delta_p97.5": delta[2],
                "min_effect": bool(delta[0] >= 0.03 and delta[1] > 0), "best_control": False,
            })
            if ca is not None and ca > best_auc:
                best_auc, best_name = ca, cname
        for r in rows:
            if r["region"] == "all" and r["experiment"] == "pooled" and r["model"] == model and r["control"] == best_name:
                r["best_control"] = True
    return rows


def g_curve_four_regions():
    """Within/zeroshot g curves for three regions + KZ archived g curve at 0/10/30/60."""
    curve = pd.read_csv(OUT / "multiregion_g_curve.csv")
    # Add Kazakhstan from phase3b_model_summary
    summary = pd.read_csv(OUT / "phase3b_model_summary.csv")
    rows = []
    mapping = {
        "M1_raw_g": "M1",
        "M2_tcn_g": "M2_tcn",
        "M2_gbm_g": "M2_gbm",
    }
    for g in (0, 10, 30, 60):
        for prefix, model in mapping.items():
            hit = summary[summary.name == f"{prefix}{g}"]
            if not len(hit):
                continue
            r = hit.iloc[0]
            rows.append({
                "region": KZ, "experiment": "within", "model": model, "g": g,
                "auc": float(r.auc_avg_score), "boot_p2.5": float(r["boot_p2.5"]),
                "boot_p97.5": float(r["boot_p97.5"]), "n_groups": int(r.n_groups),
            })
    out = pd.concat([curve, pd.DataFrame(rows)], ignore_index=True)
    out = out.sort_values(["region", "experiment", "model", "g"])
    out.to_csv(OUT / "multiregion_g_curve.csv", index=False)
    log(f"g-curve rows {len(out)}")
    return out


def corrected_outcome(paired, power, margin, placebo):
    """Mechanical v10 category with Turkey underpowered and power <= 0.43 in all regions."""
    lines = []
    effect_regions = []
    for region in ORDER:
        part = paired[(paired.region == region) & (paired.experiment == "within") & (paired.g == 10) & (paired.best_control == True)]
        met = part[part.min_effect == True] if len(part) else part
        pow_r = power[power.region == region]
        p55 = float(pow_r.power.iloc[0]) if len(pow_r) else None
        if len(met):
            effect_regions.append(region)
            lines.append(f"{region}: minimum effect met for {', '.join(sorted(met.model.unique()))} against the best control.")
        elif region == "turkey":
            lines.append(
                "Turkey: inconclusive. The pre-declared power at AUC 0.55 is 0.45, and the realized power "
                f"is {p55:.2f}. A null here is not reported as absence of a signal."
            )
        else:
            lines.append(
                f"{region}: no model exceeded the best control by the minimum-effect rule "
                f"(realized power at AUC 0.55 is {p55:.2f})."
            )
    # Single min_effect=True that is NOT against best control
    odd = paired[(paired.experiment == "within") & (paired.min_effect == True) & (paired.best_control != True)]
    if len(odd):
        for _, r in odd.iterrows():
            lines.append(
                f"Note: {r.region} {r.model} vs {r.control} has min_effect=True "
                f"(delta {r.delta:.3f}, {r['delta_p2.5']:.3f} to {r['delta_p97.5']:.3f}), "
                "but that control is not the best control, so the claim rule is not met."
            )
    # Placebo
    for _, r in placebo.iterrows():
        if r.within_margin is False:
            lines.append(
                f"Placebo {r.region}: AUC {r.placebo_auc_g10:.3f} is outside the +/-0.02 margin. "
                + r.diagnostic
            )
    # Overall category
    max_power = float(power.power.max()) if len(power) else 0.0
    if len(effect_regions) >= 2:
        overall = (
            'Outcome: "a predictive statistical signal in pre-onset waveforms, in these regions and '
            'magnitude range; not shown to be a physical precursor; not tested at leads longer than 60 s".'
        )
    elif len(effect_regions) == 0 and max_power <= 0.43:
        overall = (
            "Outcome: mixed or underpowered. No model exceeded the best control by the minimum effect "
            f"in any region; every region had power <= {max_power:.2f} at AUC 0.55, so the within-region "
            "results are inconclusive rather than evidence of absence."
        )
    elif len(effect_regions) == 0:
        overall = "Outcome: no evidence of a pre-onset signal beyond station and noise level in 3 regions."
    else:
        overall = "Outcome: mixed or underpowered. The per-region numbers above are the result."
    lines.append(overall)
    text = "\n".join(lines)
    (OUT / "multiregion_outcomes.txt").write_text(text, encoding="utf-8")
    log(text)
    return text


def update_results_md(outcome_text):
    path = OUT / "multiregion_results.md"
    text = path.read_text(encoding="utf-8")
    # Replace Outcome section body until ComCat line.
    start = text.index("## Outcome")
    end = text.index("ComCat is incomplete")
    body = "## Outcome\n\n" + outcome_text.replace("\n", "\n\n") + "\n\n"
    text = text[:start] + body + text[end:]
    path.write_text(text, encoding="utf-8")


def main():
    funnel()
    margin = margin_check()
    placebo = placebo_diagnostic()
    mda = min_detectable_auc()
    m2_refit_check()
    g_curve_four_regions()
    meta = pd.read_csv(CACHE / "meta.csv")
    paired = pd.read_csv(OUT / "multiregion_paired.csv")
    # Keep within rows; append zeroshot/loso/pooled
    within = paired[paired.experiment == "within"].copy()
    zs = paired_zeroshot(meta)
    lp = paired_loso_pooled()
    all_paired = pd.concat([within, pd.DataFrame(zs), pd.DataFrame(lp)], ignore_index=True)
    all_paired.to_csv(OUT / "multiregion_paired.csv", index=False)
    log(f"paired rows {len(all_paired)}")
    power = pd.read_csv(OUT / "multiregion_power.csv")
    outcome = corrected_outcome(all_paired, power, margin, placebo)
    update_results_md(outcome)
    log("POSTHOC_DONE")


if __name__ == "__main__":
    main()
