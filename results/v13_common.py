"""Shared pieces for the post-arrival detection run. Rules: results/v13_plan.md."""
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(r"D:\SEEPS")
OUT = ROOT / "results"
CACHE3B = ROOT / "continuous" / "phase3b_cache"
SEG = ROOT / "continuous" / "phase3b"
V13 = ROOT / "continuous" / "v13_cache"
MANIFEST = OUT / "v13_manifest.csv"
PLAN_HASH = "885a059125716aa630c4dc510bc61316dbef4da6"
CAIRO = ZoneInfo("Africa/Cairo")
HARD_STOP = datetime(2026, 12, 7, 12, 0, tzinfo=CAIRO)
SR = 100
WIN = 3000
N120 = 120
SEEDS = (0, 1, 2, 3, 4)
TAUS = (1, 2, 3, 5, 10)
PRIMARY_TAU = 3
N_BOOT = 1000
BOOT_SEED = 0
MANIFEST_COLS = ["section", "item", "tau_s", "model", "stratum", "statistic", "value", "text"]


def past_hard_stop():
    return datetime.now(CAIRO) >= HARD_STOP


def log(msg):
    print(msg, flush=True)


def as_utc(series):
    return pd.to_datetime(series, utc=True)


def dist_bin(km):
    km = np.asarray(km, dtype=float)
    out = np.full(km.shape, "gt400", dtype=object)
    out[km <= 400] = "200_400"
    out[km <= 200] = "100_200"
    out[km <= 100] = "le100"
    return out


def mag_bin(mag):
    return np.where(np.asarray(mag, dtype=float) >= 4.0, "ge4", "lt4")


def roc_auc(y, s):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    if len(y) < 2 or len(np.unique(y)) < 2:
        return None
    if not np.isfinite(s).all():
        return None
    return float(roc_auc_score(y, s))


def group_index(groups):
    groups = np.asarray(groups)
    uniq = pd.unique(groups)
    return [np.flatnonzero(groups == g) for g in uniq]


def _take(idx, chosen):
    return np.concatenate([idx[j] for j in chosen])


def boot_auc(y, s, groups, n=N_BOOT, seed=BOOT_SEED):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    point = roc_auc(y, s)
    idx = group_index(groups)
    rng = np.random.default_rng(seed)
    draws = []
    n_g = len(idx)
    for _ in range(n):
        chosen = rng.integers(0, n_g, size=n_g)
        sl = _take(idx, chosen)
        draws.append(roc_auc(y[sl], s[sl]))
    draws = np.array([d for d in draws if d is not None], dtype=float)
    if len(draws) == 0 or point is None:
        return point, None, None
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi)


def boot_diff(y, s_a, s_b, groups, n=N_BOOT, seed=BOOT_SEED):
    y = np.asarray(y)
    s_a = np.asarray(s_a, dtype=float)
    s_b = np.asarray(s_b, dtype=float)
    aa = roc_auc(y, s_a)
    bb = roc_auc(y, s_b)
    point = None if aa is None or bb is None else float(aa - bb)
    idx = group_index(groups)
    rng = np.random.default_rng(seed)
    draws = []
    n_g = len(idx)
    for _ in range(n):
        chosen = rng.integers(0, n_g, size=n_g)
        sl = _take(idx, chosen)
        aa = roc_auc(y[sl], s_a[sl])
        bb = roc_auc(y[sl], s_b[sl])
        if aa is None or bb is None:
            continue
        draws.append(aa - bb)
    draws = np.array(draws, dtype=float)
    if len(draws) == 0 or point is None:
        return point, None, None
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi)


def boot_median(values, groups, n=N_BOOT, seed=BOOT_SEED):
    values = np.asarray(values, dtype=float)
    point = float(np.median(values))
    idx = group_index(groups)
    rng = np.random.default_rng(seed)
    n_g = len(idx)
    draws = np.empty(n, dtype=float)
    for i in range(n):
        chosen = rng.integers(0, n_g, size=n_g)
        sl = _take(idx, chosen)
        draws[i] = np.median(values[sl])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi)


def manifest_add(rows):
    """Upsert rows. value is numeric. text is optional."""
    new = pd.DataFrame(rows)
    for col in MANIFEST_COLS:
        if col not in new.columns:
            new[col] = "" if col != "value" else np.nan
    new = new[MANIFEST_COLS]
    new["tau_s"] = new["tau_s"].fillna("").astype(str).replace("nan", "")
    new["model"] = new["model"].fillna("").astype(str)
    new["stratum"] = new["stratum"].fillna("").astype(str)
    new["text"] = new["text"].fillna("").astype(str)
    keys = ["section", "item", "tau_s", "model", "stratum", "statistic"]
    if MANIFEST.exists():
        old = pd.read_csv(MANIFEST, dtype={"tau_s": str, "text": str})
        old["tau_s"] = old["tau_s"].fillna("").astype(str).replace("nan", "")
        for col in ("model", "stratum", "item", "section", "statistic", "text"):
            old[col] = old[col].fillna("").astype(str)
        keyed = old.merge(new[keys].drop_duplicates(), on=keys, how="left", indicator=True)
        old = old.loc[keyed["_merge"].to_numpy() == "left_only"].copy()
        both = pd.concat([old, new], ignore_index=True)
    else:
        both = new
    both.to_csv(MANIFEST, index=False)


def row(section, item, statistic, value, tau="", model="", stratum="", text=""):
    return {
        "section": section,
        "item": item,
        "tau_s": "" if tau == "" else str(tau),
        "model": model,
        "stratum": stratum,
        "statistic": statistic,
        "value": value,
        "text": text,
    }


def read_manifest():
    df = pd.read_csv(MANIFEST, dtype={"tau_s": str, "text": str})
    df["tau_s"] = df["tau_s"].fillna("").astype(str).replace("nan", "")
    for col in ("model", "stratum", "item", "section", "statistic", "text"):
        df[col] = df[col].fillna("").astype(str)
    return df


def lookup(df, section, item, statistic, tau="", model="", stratum=""):
    m = (
        (df.section == section)
        & (df.item == item)
        & (df.statistic == statistic)
        & (df.tau_s == str(tau) if tau != "" else df.tau_s == "")
        & (df.model == model)
        & (df.stratum == stratum)
    )
    hit = df.loc[m]
    if len(hit) != 1:
        return None
    return hit.iloc[0]


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")
