"""Within-region, zero-shot, leave-one-region-out, then pooled.

Does not start until results/multiregion_readable.csv exists and every kept
pair has a window row or a loss row. No threshold, window, stratum, or model
is chosen from a test score. Primary lead remains g = 10 s.
"""
import json
import os
import time
import traceback
from datetime import datetime, timedelta, timezone

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

import phase1e_controls as p1e
import phase3b_train as trn

TZ = timezone(timedelta(hours=2))
STOP_AT = datetime(2026, 12, 2, 12, 0, tzinfo=TZ)
POOLED_AT = datetime(2026, 12, 1, 18, 0, tzinfo=TZ)
ORDER = ("northern_chile", "anza_california", "turkey")
KZ = "kazakhstan_kyrgyzstan"
ROOT = trn.ROOT
OUT = trn.OUT
SCORES = OUT / "multiregion_scores"
CACHE = ROOT / "continuous" / "multiregion_cache"
WINS = OUT / "multiregion_windows.csv"
LOSS = OUT / "multiregion_pair_losses.csv"
READABLE = OUT / "multiregion_readable.csv"
UNFINISHED = []
MARGIN = 0.02
N_BOOT = 1000


def log(msg):
    print(msg, flush=True)


def now():
    return datetime.now(TZ)


def stopped():
    return now() >= STOP_AT


def note(msg):
    UNFINISHED.append(msg)
    log("UNFINISHED " + msg)


def pair_ids(path):
    if not path.exists() or path.stat().st_size == 0:
        return set()
    return set(pd.read_csv(path, usecols=["pair_id"]).pair_id.astype(str))


def ready():
    if not READABLE.exists():
        return False
    have = pair_ids(WINS) | pair_ids(LOSS)
    need = set()
    for name in ORDER:
        need.update(pair_ids(OUT / f"multiregion_pairs_{name}.csv"))
    return need <= have and len(need) > 0


def wait_ready():
    while not ready():
        if stopped():
            note("training never started: the hard stop arrived before the readable-count file")
            return False
        log("waiting for readable counts and finished windows")
        time.sleep(60)
    log("readable counts are on disk; training may start")
    return True


def build_memmap():
    meta_path = CACHE / "meta.csv"
    ready_path = CACHE / "ready.json"
    if ready_path.exists() and meta_path.exists() and (CACHE / "X120.dat").exists():
        meta = pd.read_csv(meta_path)
        log(f"memmap cached {len(meta)}")
        return meta
    wins = pd.read_csv(WINS)
    n = len(wins)
    log(f"stacking {n} windows")
    x120 = np.memmap(CACHE / "X120.dat", dtype=np.float32, mode="w+", shape=(n, trn.N120))
    x3000 = np.memmap(CACHE / "X3000.dat", dtype=np.float32, mode="w+", shape=(n, trn.WIN))
    feat = np.memmap(CACHE / "feat.dat", dtype=np.float32, mode="w+", shape=(n, len(trn.FEAT_NAMES)))
    cursor = 0
    for (region, pair_id), g in wins.groupby(["region", "pair_id"], sort=False):
        blob = np.load(CACHE / region / f"{pair_id}.npz")
        k = len(g)
        if blob["x120"].shape[0] != k:
            raise RuntimeError(f"row mismatch {region} {pair_id} csv {k} npz {blob['x120'].shape[0]}")
        x3000[cursor:cursor + k] = blob["x3000"]
        x120[cursor:cursor + k] = blob["x120"]
        feat[cursor:cursor + k] = blob["feat"]
        cursor += k
        del blob
        if cursor % 20000 < k:
            log(f"stacked {cursor}/{n}")
    if cursor != n:
        raise RuntimeError(f"stacked {cursor} of {n}")
    x120.flush(); x3000.flush(); feat.flush()
    del x120, x3000, feat
    wins["valid"] = 1
    wins.to_csv(meta_path, index=False)
    ready_path.write_text(json.dumps({"n": n}), encoding="utf-8")
    log("memmap ready")
    return wins


def arrays(meta):
    n = len(meta)
    x120 = np.memmap(CACHE / "X120.dat", dtype=np.float32, mode="r", shape=(n, trn.N120))
    x3000 = np.memmap(CACHE / "X3000.dat", dtype=np.float32, mode="r", shape=(n, trn.WIN))
    feat = np.memmap(CACHE / "feat.dat", dtype=np.float32, mode="r", shape=(n, len(trn.FEAT_NAMES)))
    return x120, x3000, feat


def score_path(region, experiment, model, g, seed):
    return SCORES / f"{region}__{experiment}__{model}__g{g}__s{seed}.npz"


def save_score(region, experiment, model, g, seed, te, te_s):
    SCORES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(score_path(region, experiment, model, g, seed), te=np.asarray(te), te_s=np.asarray(te_s, dtype=np.float32))


def train_until(X, tr, y_tr, va, y_va, seed, z, batch, monitor=None):
    """Same loop as phase3b_train.train_tcn. Returns None if the hard stop hits."""
    if stopped():
        return None, None
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = p1e.TCNWithSafeAttention()
    opt = torch.optim.Adam(net.parameters(), trn.LR)
    crit = torch.nn.CrossEntropyLoss()
    mon = va if monitor is None else monitor
    y_mon = y_va if monitor is None else trn.train_tcn.y_mon
    best_auc, best_state, wait, best_ep = -1.0, None, 0, 0
    inf_batch = 256 if X.shape[1] == trn.N120 else max(batch, 32)
    t0 = time.perf_counter()
    for ep in range(trn.EPOCHS):
        if stopped():
            log("    hard stop before the next epoch; this seed is not saved")
            return None, None
        net.train()
        local = trn.balanced_local(y_tr, rng)
        for s in range(0, len(local), batch):
            sl = local[s:s + batch]
            xb = np.array(X[tr[sl]], dtype=np.float32)
            if z:
                xb = trn.zscore_rows(xb)
            xt = torch.from_numpy(np.ascontiguousarray(xb)).unsqueeze(1)
            yt = torch.from_numpy(y_tr[sl].astype(np.int64))
            opt.zero_grad()
            loss = crit(net(xt), yt)
            loss.backward()
            opt.step()
        score = trn.predict_idx(net, X, mon, z, inf_batch)
        cur = trn.auc(y_mon, score)
        if cur is not None and cur > best_auc + 1e-4:
            best_auc = cur
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            best_ep = ep + 1
            wait = 0
        else:
            wait += 1
        log(f"    epoch {ep+1:02d} val {None if cur is None else round(cur, 4)} best {best_auc:.4f}")
        if wait >= trn.PATIENCE:
            break
    if best_state is None:
        log("    no validation score to keep")
        return None, None
    net.load_state_dict(best_state)
    log(f"    kept epoch {best_ep} in {(time.perf_counter()-t0)/60:.1f} min")
    return net, best_ep


def ids_for(meta, g, split):
    return trn.ids_primary(meta, g, split)


def run_tcn(region, experiment, model, X, meta, g, z, batch, use_monitor, tr, va, te, y_tr=None, y_va=None):
    if len(tr) == 0 or len(va) == 0 or len(te) == 0:
        note(f"{region} {experiment} {model} g={g} has an empty split")
        return
    ytr = meta.loc[tr, "label"].to_numpy().astype(np.int64) if y_tr is None else np.asarray(y_tr)
    yva = meta.loc[va, "label"].to_numpy().astype(np.int64) if y_va is None else np.asarray(y_va)
    mon = trn.monitor_subset(meta, va) if use_monitor else None
    if mon is not None:
        trn.train_tcn.y_mon = meta.loc[mon, "label"].to_numpy().astype(np.int64) if y_va is None else trn.y_va_for_monitor(meta, mon, y_va, va)
    else:
        trn.train_tcn.y_mon = yva
    inf_b = 256 if X.shape[1] == trn.N120 else 64
    for seed in trn.SEEDS:
        dest = score_path(region, experiment, model, g, seed)
        if dest.exists():
            log(f"{region} {model} g={g} seed {seed} cached")
            continue
        if stopped():
            note(f"{region} {experiment} {model} g={g} stopped before seed {seed}")
            return
        log(f"{region} {experiment} {model} g={g} seed {seed} tr {len(tr)} te {len(te)}")
        net, ep = train_until(X, tr, ytr, va, yva, seed, z, batch, mon)
        if net is None:
            note(f"{region} {experiment} {model} g={g} stopped during seed {seed}")
            return
        te_s = trn.predict_idx(net, X, te, z, inf_b)
        save_score(region, experiment, model, g, seed, te, te_s)
        log(f"  test auc {trn.auc(meta.loc[te, 'label'].to_numpy(), te_s)}")
        del net


def run_gbm(region, experiment, model, feat, meta, g, tr, va, te):
    if len(tr) == 0 or len(va) == 0 or len(te) == 0:
        note(f"{region} {experiment} {model} g={g} has an empty split")
        return
    yte = meta.loc[te, "label"].to_numpy()
    for seed in trn.SEEDS:
        dest = score_path(region, experiment, model, g, seed)
        if dest.exists():
            continue
        if stopped():
            note(f"{region} {experiment} {model} g={g} stopped before seed {seed}")
            return
        log(f"{region} {model} g={g} seed {seed}")
        _ep, te_s, _va, _day = trn.gbm_fit(feat, meta, tr, va, te, np.array([], dtype=int), seed)
        save_score(region, experiment, model, g, seed, te, te_s)
        log(f"  test auc {trn.auc(yte, te_s)}")


def run_controls(region, meta):
    sub = meta[meta.region == region]
    for g in trn.GS:
        tr = ids_for(sub, g, "train")
        te = ids_for(sub, g, "test")
        train = sub.loc[tr]
        test = sub.loc[te]
        ytr = train.label.to_numpy()
        yte = test.label.to_numpy()
        if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
            note(f"{region} controls g={g} skipped, one class")
            continue
        ttr = trn.as_utc(train.t_start)
        tte = trn.as_utc(test.t_start)
        cols = sorted(train.station.unique())

        def onehot(stations, cols=cols):
            m = np.zeros((len(stations), len(cols)))
            eye = {s: i for i, s in enumerate(cols)}
            for i, s in enumerate(stations):
                j = eye.get(s)
                if j is not None:
                    m[i, j] = 1.0
            return m

        specs = {
            "station_onehot": (onehot(train.station), onehot(test.station)),
            "log_rms": (train.log_rms.to_numpy().reshape(-1, 1), test.log_rms.to_numpy().reshape(-1, 1)),
            "hour_of_day": (
                np.column_stack([np.sin(2 * np.pi * (ttr.dt.hour + ttr.dt.minute / 60) / 24),
                                 np.cos(2 * np.pi * (ttr.dt.hour + ttr.dt.minute / 60) / 24)]),
                np.column_stack([np.sin(2 * np.pi * (tte.dt.hour + tte.dt.minute / 60) / 24),
                                 np.cos(2 * np.pi * (tte.dt.hour + tte.dt.minute / 60) / 24)]),
            ),
            "day_of_week": (np.eye(7)[ttr.dt.dayofweek.to_numpy()], np.eye(7)[tte.dt.dayofweek.to_numpy()]),
        }
        for name, (xa, xb) in specs.items():
            if score_path(region, "within", name, g, 0).exists():
                continue
            clf = LogisticRegression(max_iter=500, random_state=0)
            clf.fit(xa, ytr)
            save_score(region, "within", name, g, 0, te, clf.decision_function(xb))
            log(f"control {region} g={g} {name}")


def run_placebo_perm(region, X, meta):
    sub = meta[meta.region == region]
    tr = trn.take(sub, ["placebo_g10", "neg_segment"], "train")
    va = trn.take(sub, ["placebo_g10", "neg_segment"], "validation")
    te = trn.take(sub, ["placebo_g10", "neg_segment"], "test")
    if len(tr) and len(va) and len(te):
        run_tcn(region, "within", "placebo", X, sub, 10, False, 64, False, tr, va, te)
    else:
        note(f"{region} placebo split empty")
    tr = ids_for(sub, 10, "train")
    va = ids_for(sub, 10, "validation")
    te = ids_for(sub, 10, "test")
    if len(tr) == 0 or len(va) == 0 or len(te) == 0:
        note(f"{region} permutation split empty")
        return
    # One donor-group permutation per seed, with the same offsets as the Kazakhstan run.
    for seed in trn.SEEDS:
        dest = score_path(region, "within", "permutation", 10, seed)
        if dest.exists():
            continue
        if stopped():
            note(f"{region} permutation stopped before seed {seed}")
            return
        ytr_s = trn.permute_labels(sub, tr, 1000 + seed)
        yva_s = trn.permute_labels(sub, va, 2000 + seed)
        trn.train_tcn.y_mon = yva_s
        log(f"{region} permutation seed {seed}")
        net, _ep = train_until(X, tr, ytr_s, va, yva_s, seed, False, 64, None)
        if net is None:
            note(f"{region} permutation stopped during seed {seed}")
            return
        te_s = trn.predict_idx(net, X, te, False, 256)
        save_score(region, "within", "permutation", 10, seed, te, te_s)
        del net


def within_region(meta, x120, x3000, feat):
    for region in ORDER:
        if stopped():
            note("within-region stopped before " + region)
            return
        sub = meta[meta.region == region]
        run_controls(region, meta)
        for model, X, z, batch, monitor in (
            ("M1", x120, False, 64, False),
            ("M2_tcn", x3000, False, 32, True),
        ):
            tr, va, te = ids_for(sub, 10, "train"), ids_for(sub, 10, "validation"), ids_for(sub, 10, "test")
            run_tcn(region, "within", model, X, sub, 10, z, batch, monitor, tr, va, te)
        tr, va, te = ids_for(sub, 10, "train"), ids_for(sub, 10, "validation"), ids_for(sub, 10, "test")
        run_gbm(region, "within", "M2_gbm", feat, sub, 10, tr, va, te)
        run_placebo_perm(region, x120, meta)
        for g in (0, 30, 60):
            if stopped():
                note(f"{region} g-curve stopped before g={g}")
                break
            for model, X, z, batch, monitor in (
                ("M1", x120, False, 64, False),
                ("M2_tcn", x3000, False, 32, True),
            ):
                tr, va, te = ids_for(sub, g, "train"), ids_for(sub, g, "validation"), ids_for(sub, g, "test")
                run_tcn(region, "within", model, X, sub, g, z, batch, monitor, tr, va, te)
            tr, va, te = ids_for(sub, g, "train"), ids_for(sub, g, "validation"), ids_for(sub, g, "test")
            run_gbm(region, "within", "M2_gbm", feat, sub, g, tr, va, te)
        try:
            write_report(meta)
        except Exception:
            log("report checkpoint failed\n" + traceback.format_exc())


def fit_kz_frozen():
    """Refit the Kazakhstan g=10 M1 and M2. The archived run stored scores only."""
    meta, x120, x3000, feat = trn.arrays()
    tr = trn.ids_primary(meta, 10, "train")
    va = trn.ids_primary(meta, 10, "validation")
    te = trn.ids_primary(meta, 10, "test")
    ytr = meta.loc[tr, "label"].to_numpy().astype(np.int64)
    yva = meta.loc[va, "label"].to_numpy().astype(np.int64)
    for model, X, z, batch, monitor in (
        ("M1", x120, False, 64, False),
        ("M2_tcn", x3000, False, 32, True),
    ):
        mon = trn.monitor_subset(meta, va) if monitor else None
        for seed in trn.SEEDS:
            dest = SCORES / f"kz__{model}__g10__s{seed}.pt"
            if dest.exists():
                continue
            if stopped():
                note(f"Kazakhstan refit stopped before {model} seed {seed}")
                return
            if mon is None:
                trn.train_tcn.y_mon = yva
            else:
                trn.train_tcn.y_mon = meta.loc[mon, "label"].to_numpy().astype(np.int64)
            log(f"kz refit {model} seed {seed}")
            net, _ep = train_until(X, tr, ytr, va, yva, seed, z, batch, mon)
            if net is None:
                note(f"Kazakhstan refit stopped during {model} seed {seed}")
                return
            torch.save(net.state_dict(), dest)
            del net
        if model == "M1":
            report_kz_refit()
    for seed in trn.SEEDS:
        dest = SCORES / f"kz__M2_gbm__g10__s{seed}.joblib"
        if dest.exists():
            continue
        if stopped():
            note(f"Kazakhstan GBM refit stopped before seed {seed}")
            return
        rng = np.random.default_rng(seed)
        local = trn.balanced_local(ytr, rng)
        rows = tr[local]
        clf = GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=3, subsample=1.0, random_state=seed)
        clf.fit(np.array(feat[rows], dtype=np.float64), ytr[local])
        best_k, best_a = 1, -1.0
        Xva = np.array(feat[va], dtype=np.float64)
        for k, pred in enumerate(clf.staged_predict_proba(Xva), start=1):
            cur = trn.auc(yva, pred[:, 1])
            if cur is not None and cur > best_a + 1e-4:
                best_a, best_k = cur, k
        joblib.dump({"clf": clf, "k": best_k}, dest)
        log(f"kz gbm seed {seed} trees {best_k}")
    del te


def update_stage_counts():
    """Replace the stage-count table. Does not change a screen or a threshold."""
    start, end = "<!-- stage-counts -->", "<!-- /stage-counts -->"
    prov = OUT / "multiregion_provenance.md"
    text = prov.read_text(encoding="utf-8") if prov.exists() else ""
    if start not in text or end not in text:
        log("stage-count markers missing from provenance")
        return
    pairs = pd.concat([pd.read_csv(OUT / f"multiregion_pairs_{name}.csv", usecols=["pair_id", "region"]) for name in ORDER])
    man = pd.read_csv(OUT / "multiregion_fetch_manifest.csv") if (OUT / "multiregion_fetch_manifest.csv").exists() else pd.DataFrame()
    wins = pd.read_csv(WINS, usecols=["region", "pair_id", "kind", "split", "group_id"]) if WINS.exists() else pd.DataFrame()
    losses = pd.read_csv(LOSS) if LOSS.exists() and LOSS.stat().st_size else pd.DataFrame(columns=["region", "pair_id", "reason"])
    labels = {"northern_chile": "Northern Chile (C1)", "anza_california": "Anza (AZ)", "turkey": "Turkey (KO)"}
    rows = ["| Region | Kept pairs | Requested | HTTP 404 | Readable | Dropped by STA/LTA | Windows | Test groups | Closed |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for region in ORDER:
        kept = int(pairs.loc[pairs.region == region, "pair_id"].nunique())
        m = man[man.region == region] if len(man) else man
        requested = int(len(m))
        http_404 = int((m.status == "http_404").sum()) if requested else 0
        ll = losses[losses.region == region] if len(losses) else losses
        ww = wins[wins.region == region] if len(wins) else wins
        done = set()
        if len(ww):
            done.update(ww.pair_id.astype(str))
        if len(ll):
            done.update(ll.pair_id.astype(str))
        closed = requested == kept and kept > 0 and len(done) >= kept
        if not closed:
            rows.append(f"| {labels[region]} | {kept} | {requested} | {http_404} | open | open | open | open | no |")
            continue
        unreadable = int((ll.reason == "unreadable_or_bad_rate").sum()) if len(ll) else 0
        ok = int(m.status.isin(["ok", "cached"]).sum())
        readable = ok - unreadable
        stalta = int((ll.reason == "stalta_in_10min_before_window_end").sum()) if len(ll) else 0
        pos = ww[ww.kind == "pos_g10"] if len(ww) else ww
        windows = int(pos.pair_id.nunique()) if len(pos) else 0
        test_groups = int(pos.loc[pos.split == "test", "group_id"].nunique()) if len(pos) else 0
        rows.append(f"| {labels[region]} | {kept} | {requested} | {http_404} | {readable} | {stalta} | {windows} | {test_groups} | yes |")
    block = "\n".join(rows)
    text = text[:text.index(start)] + start + "\n" + block + "\n" + text[text.index(end):]
    prov.write_text(text, encoding="utf-8")
    log("stage counts written")


def report_kz_refit():
    """Score the refit M1 on the Kazakhstan test set. No new-region score is written before this."""
    dest = OUT / "multiregion_kz_refit_m1.json"
    if dest.exists():
        return json.loads(dest.read_text(encoding="utf-8"))
    missing = [s for s in trn.SEEDS if not (SCORES / f"kz__M1__g10__s{s}.pt").exists()]
    if missing:
        note("Kazakhstan M1 refit is incomplete; zero-shot is not started")
        return None
    meta, x120, _x3000, _feat = trn.arrays()
    te = trn.ids_primary(meta, 10, "test")
    y = meta.loc[te, "label"].to_numpy()
    groups = meta.loc[te, "group_id"].to_numpy()
    cols = []
    for seed in trn.SEEDS:
        net = p1e.TCNWithSafeAttention()
        net.load_state_dict(torch.load(SCORES / f"kz__M1__g10__s{seed}.pt", map_location="cpu", weights_only=True))
        cols.append(trn.predict_idx(net, x120, te, False, 256))
        del net
    scores = np.vstack(cols)
    mean_s = scores.mean(axis=0)
    seed_aucs = [trn.auc(y, scores[i]) for i in range(scores.shape[0])]
    point, lo, hi = trn.boot_auc(y, mean_s, groups, seed=0, n=N_BOOT)
    reproduces = round(point, 3) == 0.510 and round(lo, 3) == 0.502 and round(hi, 3) == 0.519
    if reproduces:
        label = "Zero-shot uses a refit of the Kazakhstan/Kyrgyzstan M1 at g = 10 s. The refit reproduces AUC 0.510 (0.502-0.519)."
    else:
        label = (
            "Zero-shot uses a refit of the Kazakhstan/Kyrgyzstan M1 at g = 10 s. "
            "The refit does not reproduce AUC 0.510 (0.502-0.519). "
            f"The refit AUC is {point:.3f} ({lo:.3f}-{hi:.3f}). "
            "Zero-shot is labelled as this refit, not as the archived run."
        )
    rec = {
        "model": "M1", "g": 10, "auc": point, "boot_p2.5": lo, "boot_p97.5": hi,
        "auc_seed_mean": float(np.mean(seed_aucs)), "n_seeds": int(scores.shape[0]),
        "archived_auc": 0.5102068054927562,
        "archived_boot_p2.5": 0.5020375881109392,
        "archived_boot_p97.5": 0.5191606756868693,
        "reproduces_rounded": bool(reproduces),
        "label": label,
    }
    dest.write_text(json.dumps(rec), encoding="utf-8")
    prov = OUT / "multiregion_provenance.md"
    marker = "## Kazakhstan M1 refit, before zero-shot"
    block = marker + "\n\n" + label + "\n\n" + (
        f"Refit AUC of the mean score {point:.6f}, bootstrap {lo:.6f} to {hi:.6f}, "
        f"seed-mean AUC {float(np.mean(seed_aucs)):.6f}. "
        "The archived figure is 0.510207 (0.502038-0.519161).\n"
    )
    text = prov.read_text(encoding="utf-8")
    if marker in text:
        text = text[:text.index(marker)] + block
    else:
        text = text.rstrip() + "\n\n" + block
    prov.write_text(text, encoding="utf-8")
    log(label)
    return rec


def zeroshot(meta, x120, x3000, feat):
    fit_kz_frozen()
    refit = report_kz_refit()
    if refit is None:
        note("zero-shot not scored: the Kazakhstan M1 refit check is missing")
        return
    bundles = {
        "M1": (x120, False, 256),
        "M2_tcn": (x3000, False, 64),
    }
    for region in ORDER:
        sub = meta[meta.region == region]
        for g in trn.GS:
            if stopped():
                note(f"zero-shot stopped at {region} g={g}")
                return
            for model, (X, z, inf_b) in bundles.items():
                te = ids_for(sub, g, "test")
                for seed in trn.SEEDS:
                    dest = score_path(region, "zeroshot", model, g, seed)
                    pt = SCORES / f"kz__{model}__g10__s{seed}.pt"
                    if dest.exists() or not pt.exists():
                        if not pt.exists() and not dest.exists():
                            note(f"zero-shot missing frozen {model} seed {seed}")
                        continue
                    net = p1e.TCNWithSafeAttention()
                    net.load_state_dict(torch.load(pt, map_location="cpu", weights_only=True))
                    te_s = trn.predict_idx(net, X, te, z, inf_b)
                    save_score(region, "zeroshot", model, g, seed, te, te_s)
                    del net
            te = ids_for(sub, g, "test")
            for seed in trn.SEEDS:
                dest = score_path(region, "zeroshot", "M2_gbm", g, seed)
                src = SCORES / f"kz__M2_gbm__g10__s{seed}.joblib"
                if dest.exists() or not src.exists():
                    continue
                packed = joblib.load(src)
                acc = None
                Xb = np.array(feat[te], dtype=np.float64)
                for k, pred in enumerate(packed["clf"].staged_predict_proba(Xb), start=1):
                    acc = pred[:, 1]
                    if k == packed["k"]:
                        break
                save_score(region, "zeroshot", "M2_gbm", g, seed, te, acc)


def build_transfer_cache(meta):
    """g=10 windows for the four regions, one memmap. Built only for LOSO and pooled."""
    path_meta = CACHE / "transfer_meta.csv"
    path_x = CACHE / "transfer_X120.dat"
    path_f = CACHE / "transfer_feat.dat"
    path_w = CACHE / "transfer_X3000.dat"
    if path_meta.exists() and path_x.exists():
        frame = pd.read_csv(path_meta)
        n = len(frame)
        return frame, np.memmap(path_x, dtype=np.float32, mode="r", shape=(n, trn.N120)), np.memmap(path_w, dtype=np.float32, mode="r", shape=(n, trn.WIN)), np.memmap(path_f, dtype=np.float32, mode="r", shape=(n, len(trn.FEAT_NAMES)))
    kz_meta, kz_x, kz_w, kz_f = trn.arrays()
    kz = kz_meta[(kz_meta.valid == 1) & (kz_meta.kind.isin(["pos_g10", "neg_segment"]))].copy()
    kz["region"] = KZ
    kz["group_id"] = KZ + ":" + kz.group_id.astype(str)
    kz["src_index"] = kz.index
    kz["src"] = "kz"
    new = meta[meta.kind.isin(["pos_g10", "neg_segment"])].copy()
    new["src_index"] = new.index
    new["src"] = "new"
    cols = ["region", "pair_id", "event_id", "group_id", "network", "station", "split", "mag", "distance_km", "kind", "label", "t_start", "log_rms", "valid", "src", "src_index"]
    frame = pd.concat([kz[cols], new[cols]], ignore_index=True)
    n = len(frame)
    log(f"transfer cache rows {n}")
    x120 = np.memmap(path_x, dtype=np.float32, mode="w+", shape=(n, trn.N120))
    x3000 = np.memmap(path_w, dtype=np.float32, mode="w+", shape=(n, trn.WIN))
    feat = np.memmap(path_f, dtype=np.float32, mode="w+", shape=(n, len(trn.FEAT_NAMES)))
    x_new, w_new, f_new = arrays(meta)
    for src, x_s, w_s, f_s in (("kz", kz_x, kz_w, kz_f), ("new", x_new, w_new, f_new)):
        idx = frame.index[frame.src == src].to_numpy()
        src_idx = frame.loc[idx, "src_index"].to_numpy().astype(int)
        for s in range(0, len(idx), 4000):
            sl = idx[s:s + 4000]
            take = src_idx[s:s + 4000]
            x120[sl] = np.array(x_s[take])
            x3000[sl] = np.array(w_s[take])
            feat[sl] = np.array(f_s[take])
        log(f"transfer copied {src}")
    x120.flush(); x3000.flush(); feat.flush()
    frame.to_csv(path_meta, index=False)
    del x120, x3000, feat
    frame = pd.read_csv(path_meta)
    return frame, np.memmap(path_x, dtype=np.float32, mode="r", shape=(n, trn.N120)), np.memmap(path_w, dtype=np.float32, mode="r", shape=(n, trn.WIN)), np.memmap(path_f, dtype=np.float32, mode="r", shape=(n, len(trn.FEAT_NAMES)))


def loso(meta):
    if stopped():
        note("leave-one-region-out not started")
        return
    frame, x120, x3000, feat = build_transfer_cache(meta)
    held = list(ORDER) + [KZ]
    for region in held:
        if stopped():
            note("leave-one-region-out stopped before holding out " + region)
            return
        te = frame.index[(frame.region == region) & (frame.kind.isin(["pos_g10", "neg_segment"]))].to_numpy()
        others = frame.region != region
        tr = frame.index[others & (frame.split == "train") & (frame.kind.isin(["pos_g10", "neg_segment"]))].to_numpy()
        va = frame.index[others & (frame.split == "validation") & (frame.kind.isin(["pos_g10", "neg_segment"]))].to_numpy()
        run_tcn(region, "loso", "M1", x120, frame, 10, False, 64, False, tr, va, te)
        run_tcn(region, "loso", "M2_tcn", x3000, frame, 10, False, 32, True, tr, va, te)
        run_gbm(region, "loso", "M2_gbm", feat, frame, 10, tr, va, te)


def region_batch(meta, tr, rng):
    sub = meta.loc[tr]
    regions = [r for r in sub.region.unique()]
    pos = {r: sub.index[(sub.region == r) & (sub.label == 1)].to_numpy() for r in regions}
    neg = {r: sub.index[(sub.region == r) & (sub.label == 0)].to_numpy() for r in regions}
    if any(len(pos[r]) == 0 or len(neg[r]) == 0 for r in regions):
        return None
    n_pos = min(len(pos[r]) for r in regions)
    parts = []
    for r in regions:
        parts.append(rng.choice(pos[r], size=n_pos, replace=False))
        parts.append(rng.choice(neg[r], size=n_pos, replace=len(neg[r]) < n_pos))
    idx = np.concatenate(parts)
    rng.shuffle(idx)
    return idx


def train_balanced(X, meta, tr, va, y_va, seed, z, batch, monitor=None):
    if stopped():
        return None
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = p1e.TCNWithSafeAttention()
    opt = torch.optim.Adam(net.parameters(), trn.LR)
    crit = torch.nn.CrossEntropyLoss()
    mon = va if monitor is None else monitor
    y_mon = y_va if monitor is None else trn.train_tcn.y_mon
    best_auc, best_state, wait, best_ep = -1.0, None, 0, 0
    inf_batch = 256 if X.shape[1] == trn.N120 else max(batch, 32)
    for ep in range(trn.EPOCHS):
        if stopped():
            return None
        idx = region_batch(meta, tr, rng)
        if idx is None:
            return None
        net.train()
        y_all = meta.loc[idx, "label"].to_numpy().astype(np.int64)
        for s in range(0, len(idx), batch):
            sl = idx[s:s + batch]
            xb = np.array(X[sl], dtype=np.float32)
            if z:
                xb = trn.zscore_rows(xb)
            xt = torch.from_numpy(np.ascontiguousarray(xb)).unsqueeze(1)
            yt = torch.from_numpy(y_all[s:s + len(sl)].astype(np.int64))
            opt.zero_grad()
            loss = crit(net(xt), yt)
            loss.backward()
            opt.step()
        cur = trn.auc(y_mon, trn.predict_idx(net, X, mon, z, inf_batch))
        if cur is not None and cur > best_auc + 1e-4:
            best_auc = cur
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            best_ep = ep + 1
            wait = 0
        else:
            wait += 1
        log(f"    pooled epoch {ep+1:02d} val {None if cur is None else round(cur, 4)}")
        if wait >= trn.PATIENCE:
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    log(f"    pooled kept epoch {best_ep}")
    return net


def pooled(meta):
    if now() >= POOLED_AT:
        note("pooled region-balanced model skipped: not finished by Tue 1 Dec 2026 18:00 UTC+2")
        return
    if stopped():
        note("pooled model not started")
        return
    frame, x120, x3000, feat = build_transfer_cache(meta)
    kinds = ["pos_g10", "neg_segment"]
    tr = frame.index[(frame.split == "train") & (frame.kind.isin(kinds))].to_numpy()
    va = frame.index[(frame.split == "validation") & (frame.kind.isin(kinds))].to_numpy()
    te = frame.index[(frame.split == "test") & (frame.kind.isin(kinds))].to_numpy()
    yva = frame.loc[va, "label"].to_numpy().astype(np.int64)
    mon = trn.monitor_subset(frame, va)
    for seed in trn.SEEDS:
        dest = score_path("pooled", "pooled", "M1", 10, seed)
        if dest.exists():
            continue
        if now() >= POOLED_AT or stopped():
            note("pooled M1 not finished by the pooled deadline")
            return
        trn.train_tcn.y_mon = frame.loc[mon, "label"].to_numpy().astype(np.int64)
        net = train_balanced(x120, frame, tr, va, yva, seed, False, 64, None)
        if net is None:
            note("pooled M1 stopped during seed " + str(seed))
            return
        save_score("pooled", "pooled", "M1", 10, seed, te, trn.predict_idx(net, x120, te, False, 256))
        del net
    for seed in trn.SEEDS:
        dest = score_path("pooled", "pooled", "M2_tcn", 10, seed)
        if dest.exists():
            continue
        if now() >= POOLED_AT or stopped():
            note("pooled M2 TCN not finished by the pooled deadline")
            return
        trn.train_tcn.y_mon = frame.loc[mon, "label"].to_numpy().astype(np.int64)
        net = train_balanced(x3000, frame, tr, va, yva, seed, False, 32, mon)
        if net is None:
            note("pooled M2 TCN stopped during seed " + str(seed))
            return
        save_score("pooled", "pooled", "M2_tcn", 10, seed, te, trn.predict_idx(net, x3000, te, False, 64))
        del net
    ytr = frame.loc[tr, "label"].to_numpy().astype(np.int64)
    for seed in trn.SEEDS:
        dest = score_path("pooled", "pooled", "M2_gbm", 10, seed)
        if dest.exists():
            continue
        if now() >= POOLED_AT or stopped():
            note("pooled GBM not finished by the pooled deadline")
            return
        rng = np.random.default_rng(seed)
        idx = region_batch(frame, tr, rng)
        clf = GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=3, subsample=1.0, random_state=seed)
        clf.fit(np.array(feat[idx], dtype=np.float64), frame.loc[idx, "label"].to_numpy().astype(np.int64))
        best_k, best_a = 1, -1.0
        Xva = np.array(feat[va], dtype=np.float64)
        for k, pred in enumerate(clf.staged_predict_proba(Xva), start=1):
            cur = trn.auc(yva, pred[:, 1])
            if cur is not None and cur > best_a + 1e-4:
                best_a, best_k = cur, k
        acc = None
        for k, pred in enumerate(clf.staged_predict_proba(np.array(feat[te], dtype=np.float64)), start=1):
            acc = pred[:, 1]
            if k == best_k:
                break
        save_score("pooled", "pooled", "M2_gbm", 10, seed, te, acc)
    del ytr


def load_mean(region, experiment, model, g):
    packs = []
    te0 = None
    for seed in trn.SEEDS:
        path = score_path(region, experiment, model, g, seed)
        if not path.exists():
            continue
        blob = np.load(path)
        if te0 is None:
            te0 = blob["te"]
        elif not np.array_equal(blob["te"], te0):
            raise RuntimeError(f"index mismatch {path}")
        packs.append(blob["te_s"])
    if not packs:
        return None
    return te0, np.vstack(packs)


def boot_delta(y, a, b, groups):
    point_a, point_b = trn.auc(y, a), trn.auc(y, b)
    if point_a is None or point_b is None:
        return None
    point = point_a - point_b
    uniq = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(N_BOOT):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        take = np.concatenate([idx[g] for g in chosen])
        da, db = trn.auc(y[take], a[take]), trn.auc(y[take], b[take])
        if da is None or db is None:
            continue
        draws.append(da - db)
    draws = np.asarray(draws, dtype=float)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def power_rows(meta):
    from scipy.stats import norm
    rows = []
    rng = np.random.default_rng(0)
    for region in ORDER:
        sub = meta[(meta.region == region) & (meta.split == "test") & (meta.kind.isin(["pos_g10", "neg_segment"]))]
        y = sub.label.to_numpy()
        groups = sub.group_id.to_numpy()
        if sub.group_id.nunique() < 2 or len(np.unique(y)) < 2:
            rows.append({"region": region, "target_auc": 0.55, "power": None, "n_test_groups": int(sub.group_id.nunique()), "n_test_windows": int(len(sub))})
            continue
        delta = np.sqrt(2) * float(norm.ppf(0.55))
        hit = used = 0
        uniq = np.unique(groups)
        index = {g: np.flatnonzero(groups == g) for g in uniq}
        for sim_i in range(200):
            score = rng.normal(loc=np.where(y == 1, delta, 0.0), scale=1.0)
            draws = []
            for _b in range(400):
                chosen = rng.choice(uniq, size=len(uniq), replace=True)
                take = np.concatenate([index[g] for g in chosen])
                draws.append(trn.auc(y[take], score[take]))
            draws = [d for d in draws if d is not None]
            if not draws:
                continue
            used += 1
            if np.percentile(draws, 2.5) > 0.5:
                hit += 1
            if sim_i == 0 or (sim_i + 1) % 40 == 0:
                log(f"power {region} sim {sim_i+1} hit {hit}/{used}")
        rows.append({
            "region": region, "target_auc": 0.55, "power": hit / used if used else None,
            "n_sim": used, "n_test_groups": int(len(uniq)), "n_test_windows": int(len(sub)),
            "n_test_events": int(sub.event_id.nunique()),
            "n_test_pos_events": int(sub.loc[sub.label == 1, "event_id"].nunique()),
        })
        log(f"power {region} {rows[-1]['power']}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "multiregion_power.csv", index=False)
    return df


def write_counts(meta):
    readable = pd.read_csv(READABLE)
    rows = []
    losses = pd.read_csv(LOSS) if LOSS.exists() and LOSS.stat().st_size else pd.DataFrame(columns=["region", "reason"])
    man = pd.read_csv(OUT / "multiregion_fetch_manifest.csv")
    for region in ORDER:
        r = readable[readable.region == region]
        sub = meta[meta.region == region]
        pos = sub[sub.kind == "pos_g10"]
        test = sub[(sub.split == "test") & (sub.kind.isin(["pos_g10", "neg_segment"]))]
        rows.append({
            "region": region,
            "readable_files": int(r.readable.sum()) if len(r) else 0,
            "fetch_rows": int(len(r)),
            "pairs_with_primary_window": int(pos.pair_id.nunique()),
            "test_groups": int(test.group_id.nunique()),
            "test_events": int(test.event_id.nunique()),
            "test_pos_events": int(test.loc[test.label == 1, "event_id"].nunique()) if len(test) else 0,
            "test_windows": int(len(test)),
            "loss_pairs": int((losses.region == region).sum()) if "region" in losses.columns else 0,
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "multiregion_counts.csv", index=False)
    man.status.value_counts().rename_axis("status").reset_index(name="n").to_csv(OUT / "multiregion_fetch_status.csv", index=False)
    if len(losses):
        losses.groupby(["region", "reason"]).size().reset_index(name="n").to_csv(OUT / "multiregion_loss_counts.csv", index=False)
    log("counts " + df.to_json(orient="records"))
    return df


def collect_tables(meta):
    control_names = ["station_onehot", "log_rms", "hour_of_day", "day_of_week", "placebo", "permutation"]
    same_window = ["station_onehot", "log_rms", "hour_of_day", "day_of_week", "permutation"]
    model_rows, control_rows, paired_rows, strata_rows = [], [], [], []
    experiments = ("within", "zeroshot", "loso", "pooled")
    models = ("M1", "M2_tcn", "M2_gbm")
    regions = list(ORDER) + [KZ, "pooled"]
    for region in regions:
        for experiment in experiments:
            for model in list(models) + control_names:
                for g in trn.GS:
                    loaded = load_mean(region, experiment, model, g)
                    if loaded is None:
                        continue
                    te, S = loaded
                    y = meta.loc[te, "label"].to_numpy() if experiment != "loso" and experiment != "pooled" and region in ORDER else None
                    # LOSO and pooled indices refer to the transfer frame, not `meta`.
                    if experiment in ("loso", "pooled"):
                        continue
                    groups = meta.loc[te, "group_id"].to_numpy()
                    mean_s = S.mean(axis=0)
                    seed_aucs = [trn.auc(y, S[i]) for i in range(S.shape[0])]
                    point, lo, hi = trn.boot_auc(y, mean_s, groups, seed=0, n=N_BOOT)
                    row = {
                        "region": region, "experiment": experiment, "model": model, "g": g,
                        "auc": point, "boot_p2.5": lo, "boot_p97.5": hi,
                        "auc_seed_mean": float(np.mean(seed_aucs)),
                        "auc_seed_std": float(np.std(seed_aucs, ddof=1)) if len(seed_aucs) > 1 else 0.0,
                        "n_seeds": int(S.shape[0]), "n_test": int(len(te)), "n_pos": int(np.sum(y)),
                        "n_groups": int(pd.unique(groups).size),
                        "n_events": int(meta.loc[te, "event_id"].nunique()),
                    }
                    if model in control_names:
                        row["within_margin"] = abs(point - 0.5) <= MARGIN if point is not None else None
                        control_rows.append(row)
                    else:
                        model_rows.append(row)
                    if model in models and g in (0, 10):
                        block = meta.loc[te, ["mag", "distance_km", "group_id"]].copy()
                        block["y"] = y
                        block["s"] = mean_s
                        block["mag_stratum"] = np.where(block.mag >= 4, "M>=4", "3<=M<4")
                        block["dist_stratum"] = np.where(block.distance_km <= 200, "0-200 km", "200-400 km")
                        for col in ("mag_stratum", "dist_stratum"):
                            for key, gdf in block.groupby(col):
                                sp, slo, shi = trn.boot_auc(gdf.y.to_numpy(), gdf.s.to_numpy(), gdf.group_id.to_numpy(), seed=0, n=N_BOOT)
                                strata_rows.append({
                                    "region": region, "experiment": experiment, "model": model, "g": g,
                                    "stratum": key, "auc": sp, "boot_p2.5": slo, "boot_p97.5": shi,
                                    "n": int(len(gdf)), "n_pos": int(gdf.y.sum()), "n_groups": int(gdf.group_id.nunique()),
                                })
    # Paired differences on the within-region primary models, same test windows.
    for region in ORDER:
        for model in models:
            loaded = load_mean(region, "within", model, 10)
            if loaded is None:
                continue
            te, S = loaded
            y = meta.loc[te, "label"].to_numpy()
            groups = meta.loc[te, "group_id"].to_numpy()
            mean_s = S.mean(axis=0)
            best_name, best_auc = None, -1.0
            for cname in same_window:
                ctrl = load_mean(region, "within", cname, 10)
                if ctrl is None or not np.array_equal(ctrl[0], te):
                    continue
                cmean = ctrl[1].mean(axis=0)
                ca = trn.auc(y, cmean)
                delta = boot_delta(y, mean_s, cmean, groups)
                if delta is None or ca is None:
                    continue
                paired_rows.append({
                    "region": region, "experiment": "within", "model": model, "g": 10,
                    "control": cname, "model_auc": trn.auc(y, mean_s), "control_auc": ca,
                    "delta": delta[0], "delta_p2.5": delta[1], "delta_p97.5": delta[2],
                    "min_effect": bool(delta[0] >= 0.03 and delta[1] > 0),
                })
                if ca > best_auc:
                    best_auc, best_name = ca, cname
            if best_name is not None:
                for row in paired_rows:
                    if row["region"] == region and row["model"] == model and row["control"] == best_name and "best" not in row:
                        row["best_control"] = True
    model_df = pd.DataFrame(model_rows)
    control_df = pd.DataFrame(control_rows)
    paired_df = pd.DataFrame(paired_rows)
    strata_df = pd.DataFrame(strata_rows)
    model_df.to_csv(OUT / "multiregion_model_summary.csv", index=False)
    control_df.to_csv(OUT / "multiregion_controls.csv", index=False)
    paired_df.to_csv(OUT / "multiregion_paired.csv", index=False)
    strata_df.to_csv(OUT / "multiregion_strata.csv", index=False)
    return model_df, control_df, paired_df, strata_df


def transfer_tables():
    """LOSO and pooled scores index the transfer frame, not the within-region meta."""
    path = CACHE / "transfer_meta.csv"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    rows = []
    for region in list(ORDER) + [KZ]:
        for model in ("M1", "M2_tcn", "M2_gbm"):
            loaded = load_mean(region, "loso", model, 10)
            if loaded is None:
                continue
            te, S = loaded
            y = frame.loc[te, "label"].to_numpy()
            groups = frame.loc[te, "group_id"].to_numpy()
            point, lo, hi = trn.boot_auc(y, S.mean(axis=0), groups, seed=0, n=N_BOOT)
            rows.append({"region": region, "experiment": "loso", "model": model, "g": 10,
                         "auc": point, "boot_p2.5": lo, "boot_p97.5": hi, "n_seeds": int(S.shape[0]),
                         "n_test": int(len(te)), "n_pos": int(y.sum()), "n_groups": int(pd.unique(groups).size)})
    for model in ("M1", "M2_tcn", "M2_gbm"):
        loaded = load_mean("pooled", "pooled", model, 10)
        if loaded is None:
            continue
        te, S = loaded
        mean_s = S.mean(axis=0)
        for region in list(frame.region.unique()) + ["all"]:
            mask = np.ones(len(te), dtype=bool) if region == "all" else (frame.loc[te, "region"].to_numpy() == region)
            if mask.sum() < 2:
                continue
            y = frame.loc[te, "label"].to_numpy()[mask]
            groups = frame.loc[te, "group_id"].to_numpy()[mask]
            point, lo, hi = trn.boot_auc(y, mean_s[mask], groups, seed=0, n=N_BOOT)
            rows.append({"region": region, "experiment": "pooled", "model": model, "g": 10,
                         "auc": point, "boot_p2.5": lo, "boot_p97.5": hi, "n_seeds": int(S.shape[0]),
                         "n_test": int(mask.sum()), "n_pos": int(y.sum()), "n_groups": int(pd.unique(groups).size)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "multiregion_transfer.csv", index=False)
    return df


def outcome_sentences(paired, controls):
    """Mechanical rule from the committed plan. A Turkey null stays inconclusive."""
    lines = []
    effect_regions = []
    no_effect = []
    needed = {"station_onehot", "log_rms", "hour_of_day", "day_of_week", "placebo", "permutation"}
    for region in ORDER:
        if "best_control" not in getattr(paired, "columns", []):
            part = paired.iloc[0:0]
        else:
            part = paired[(paired.region == region) & (paired.experiment == "within") & (paired.g == 10) & (paired.best_control == True)]
        if part.empty:
            if region == "turkey":
                lines.append("Turkey: inconclusive. The primary comparison is not complete, and a null in Turkey is not reported as absence of a signal.")
            else:
                lines.append(f"{region}: unfinished. The primary comparison is not complete.")
            continue
        ctrl = controls[(controls.region == region) & (controls.experiment == "within") & (controls.g == 10)] if len(controls) else pd.DataFrame()
        have = set(ctrl.model) if len(ctrl) else set()
        controls_ok = needed <= have and bool((ctrl.within_margin == True).all())
        met = part[part.min_effect == True]
        names = ", ".join(sorted(met.model.unique())) if len(met) else ""
        if controls_ok and len(met):
            effect_regions.append(region)
            lines.append(f"{region}: minimum effect met for {names}, and the controls are inside the margin.")
        elif not needed <= have:
            lines.append(f"{region}: unfinished. Not every control has been saved.")
        elif not controls_ok and len(met):
            lines.append(f"{region}: the minimum-effect comparison is met for {names}, and at least one control is outside the margin, so the pre-declared claim is not met.")
        elif region == "turkey":
            lines.append("Turkey: inconclusive. The pre-declared power at AUC 0.55 is 0.45, so this null is not reported as absence of a signal.")
        else:
            no_effect.append(region)
            lines.append(f"{region}: the minimum effect is not met against the best control.")
    comparable = [r for r in ORDER if r != "turkey"]
    if len(effect_regions) >= 2:
        lines.append('Outcome: "a predictive statistical signal in pre-onset waveforms, in these regions and magnitude range; not shown to be a physical precursor; not tested at leads longer than 60 s". Regions: ' + ", ".join(effect_regions) + ".")
    elif len(effect_regions) == 0 and len(no_effect) == len(comparable):
        lines.append(f"Outcome: no evidence of a pre-onset signal beyond station and noise level in {len(no_effect)} regions.")
    else:
        lines.append("Outcome: mixed or underpowered. The per-region numbers above are the result.")
    return lines


def md_table(df):
    if df is None or len(df) == 0:
        return "_none_"
    show = df.copy()
    for col in show.columns:
        if pd.api.types.is_float_dtype(show[col]):
            show[col] = show[col].map(lambda v: "" if pd.isna(v) else f"{float(v):.4f}")
    header = "| " + " | ".join(map(str, show.columns)) + " |"
    rule = "| " + " | ".join("---" for _ in show.columns) + " |"
    body = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in show.itertuples(index=False)]
    return "\n".join([header, rule, *body])


def write_report(meta):
    model_df, control_df, paired_df, strata_df = collect_tables(meta) if meta is not None else (pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    transfer = transfer_tables()
    lines = ["# Multi-region results", ""]
    prov = (OUT / "multiregion_provenance.md").read_text(encoding="utf-8") if (OUT / "multiregion_provenance.md").exists() else ""
    lines.append("Provenance is in `results/multiregion_provenance.md`. The first waveform request is later than the plan commit and the amendment commit.")
    lines.append("")
    refit_path = OUT / "multiregion_kz_refit_m1.json"
    if refit_path.exists():
        refit = json.loads(refit_path.read_text(encoding="utf-8"))
        lines.append("## Kazakhstan refit label for zero-shot")
        lines.append("")
        lines.append(refit["label"])
        lines.append("")
    if (OUT / "multiregion_counts.csv").exists():
        lines.append("## Readable segments and test counts")
        lines.append("")
        counts = pd.read_csv(OUT / "multiregion_counts.csv")
        lines.append(md_table(counts))
        lines.append("")
    lines.append("## Outcome")
    lines.append("")
    sentences = outcome_sentences(paired_df, control_df) if len(paired_df) or len(control_df) else ["Outcome: unfinished. No primary comparison has been saved."]
    for s in sentences:
        lines.append(s)
        lines.append("")
    lines.append("ComCat is incomplete below magnitude 3 in Chile and in Turkey. That incompleteness weakens the small-event exclusion. It is a limitation.")
    lines.append("")
    lines.append("## Primary table, g = 10 s, within region")
    lines.append("")
    if len(model_df):
        primary = model_df[(model_df.experiment == "within") & (model_df.g == 10)].copy()
        primary.to_csv(OUT / "multiregion_primary_table.csv", index=False)
        show = primary[["region", "model", "auc", "boot_p2.5", "boot_p97.5", "n_seeds", "n_test", "n_pos", "n_groups", "n_events"]].copy()
        lines.append(md_table(show))
    else:
        lines.append("No within-region model row has been saved.")
    lines.append("")
    lines.append("## Paired difference against the controls, g = 10 s")
    lines.append("")
    if len(paired_df):
        lines.append(md_table(paired_df))
    lines.append("")
    lines.append("## AUC against lead")
    lines.append("")
    lines.append("g = 0 is the detection-at-arrival check.")
    lines.append("")
    if len(model_df):
        curve = model_df[model_df.experiment.isin(["within", "zeroshot"])][["region", "experiment", "model", "g", "auc", "boot_p2.5", "boot_p97.5", "n_groups"]].sort_values(["region", "experiment", "model", "g"])
        curve.to_csv(OUT / "multiregion_g_curve.csv", index=False)
        lines.append(md_table(curve))
    lines.append("")
    if len(control_df):
        lines.append("## Controls")
        lines.append("")
        lines.append(md_table(control_df))
        lines.append("")
    if len(strata_df):
        lines.append("## Strata")
        lines.append("")
        lines.append(md_table(strata_df))
        lines.append("")
    if len(transfer):
        lines.append("## Leave-one-region-out and pooled")
        lines.append("")
        lines.append(md_table(transfer))
        lines.append("")
    if (OUT / "multiregion_power.csv").exists():
        lines.append("## Power")
        lines.append("")
        lines.append(md_table(pd.read_csv(OUT / "multiregion_power.csv")))
        lines.append("")
    lines.append("## Unfinished")
    lines.append("")
    if UNFINISHED:
        for item in UNFINISHED:
            lines.append(f"- {item}")
    else:
        lines.append("- None recorded by the runner.")
    lines.append("")
    text = "\n".join(lines)
    (OUT / "multiregion_results.md").write_text(text, encoding="utf-8")
    (OUT / "multiregion_outcomes.txt").write_text("\n".join(sentences), encoding="utf-8")
    log("wrote multiregion_results.md")
    return sentences


def write_notebook():
    import nbformat
    nb_path = ROOT / "Earthquake_complete_SEEPS.ipynb"
    nb = nbformat.read(nb_path, as_version=4)
    title = "## 10. Multi-region evaluation"
    if any(title in "".join(c.source) for c in nb.cells if c.cell_type == "markdown"):
        log("notebook section already present")
        return
    for cell in nb.cells:
        if cell.cell_type != "markdown":
            continue
        src = "".join(cell.source) if isinstance(cell.source, list) else cell.source
        src = src.replace("## 12. Limitations", "## 13. Limitations")
        src = src.replace("## 11. Mapping", "## 12. Mapping")
        src = src.replace("## 10. Export", "## 11. Export")
        cell.source = src
    md = nbformat.v4.new_markdown_cell(
        title + "\n\n"
        "Within-region M1 and M2 at lead g = 10 s, with g = 0 kept as the detection-at-arrival check. "
        "The outcome sentence is the one selected by the committed rule. "
        "Turkey was declared underpowered before any of these waveforms were requested; a null there is inconclusive.\n"
    )
    code = nbformat.v4.new_code_cell(
        "from pathlib import Path\n"
        "import pandas as pd\n"
        "from IPython.display import display, Markdown\n"
        "OUT = Path('results')\n"
        "display(Markdown((OUT / 'multiregion_outcomes.txt').read_text(encoding='utf-8')))\n"
        "display(Markdown('### Primary table, g = 10 s'))\n"
        "display(pd.read_csv(OUT / 'multiregion_primary_table.csv'))\n"
        "display(Markdown('### AUC against lead. g = 0 is detection at arrival.'))\n"
        "display(pd.read_csv(OUT / 'multiregion_g_curve.csv'))\n"
        "display(Markdown('### Paired differences'))\n"
        "display(pd.read_csv(OUT / 'multiregion_paired.csv'))\n"
        "display(Markdown('### Counts'))\n"
        "display(pd.read_csv(OUT / 'multiregion_counts.csv'))\n"
    )
    insert_at = 0
    for i, cell in enumerate(nb.cells):
        src = "".join(cell.source) if isinstance(cell.source, list) else cell.source
        if "## 11. Export" in src:
            insert_at = i
            break
    nb.cells[insert_at:insert_at] = [md, code]
    nbformat.write(nb, nb_path)
    log("notebook section 10 inserted")


def update_manifest():
    import phase1e_section2_assets as assets
    assets.write_manifest()


def main():
    SCORES.mkdir(parents=True, exist_ok=True)
    if not wait_ready():
        write_report(None)
        return
    readable = pd.read_csv(READABLE)
    log("readable before training " + readable.groupby("region").readable.sum().astype(int).to_json())
    update_stage_counts()
    meta = build_memmap()
    write_counts(meta)
    if not (OUT / "multiregion_power.csv").exists():
        power_rows(meta)
    x120, x3000, feat = arrays(meta)
    try:
        within_region(meta, x120, x3000, feat)
        if not stopped():
            zeroshot(meta, x120, x3000, feat)
        else:
            note("zero-shot not started")
        if not stopped():
            loso(meta)
        else:
            note("leave-one-region-out not started")
        pooled(meta)
    except Exception:
        note("runner raised:\n" + traceback.format_exc())
        raise
    finally:
        try:
            write_report(meta)
            write_notebook()
            update_manifest()
        except Exception:
            log(traceback.format_exc())


if __name__ == "__main__":
    main()
