"""Exploratory arrival-contamination curve (v9 section 2.2).

Trains M1, M3 z3000, and the gradient-boosted model at leads that the
chronological run did not cover: g in {-10, -5, 2, 5, 20}. Negative g means
the 30 s window ends after the predicted arrival and therefore contains it.
The g in {0, 10, 30, 60} scores already exist and are copied into the curve table.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import read
from scipy.signal import sosfiltfilt

import phase3b_train as trn

NEW_G = (-10, -5, 2, 5, 20)
OLD_G = (0, 10, 30, 60)
CURVE = trn.CACHE / "curve"
MODELS = (
    ("M1_raw", False, 64, False, "x120"),
    ("M3_z3000", True, 32, True, "x3000"),
    ("M2_gbm", None, None, None, "feat"),
)


def tag_of(g):
    return f"g{g}" if g >= 0 else f"gm{-g}"


class Cat:
    """Index into the original memmap, then into the extra rows."""

    def __init__(self, base, extra, start):
        self.base = base
        self.extra = extra
        self.start = int(start)
        self.shape = (self.start + len(extra), base.shape[1])

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            idx = np.arange(self.shape[0])[idx]
        idx = np.atleast_1d(np.asarray(idx, dtype=np.int64))
        out = np.empty((len(idx), self.shape[1]), dtype=np.float32)
        old = idx < self.start
        if old.any():
            out[old] = np.asarray(self.base[idx[old]], dtype=np.float32)
        new = ~old
        if new.any():
            out[new] = np.asarray(self.extra[idx[new] - self.start], dtype=np.float32)
        return out


def build_extra(base):
    CURVE.mkdir(parents=True, exist_ok=True)
    meta_path = CURVE / "extra_meta.csv"
    if meta_path.exists() and (CURVE / "ready.json").exists():
        extra = pd.read_csv(meta_path)
        trn.log(f"curve cache {len(extra)} valid {(extra.valid == 1).sum()}")
        return extra
    pos = base[(base.valid == 1) & (base.kind == "pos_g0")].copy()
    rows = []
    for rec in pos.itertuples(index=False):
        t0 = pd.Timestamp(rec.t_start)
        if t0.tzinfo is None:
            t0 = t0.tz_localize("UTC")
        for g in NEW_G:
            rows.append({
                "pair_id": rec.pair_id, "event_id": rec.event_id, "group_id": rec.group_id,
                "network": rec.network, "station": rec.station, "split": rec.split,
                "mag": rec.mag, "stratum_m4": rec.stratum_m4, "distance_km": rec.distance_km,
                "kind": f"pos_g{g}", "label": 1,
                "t_start": (t0 - pd.Timedelta(seconds=int(g))).isoformat(),
                "rms": np.nan, "log_rms": np.nan, "valid": 0,
            })
    extra = pd.DataFrame(rows)
    n = len(extra)
    x120 = np.memmap(CURVE / "X120.dat", dtype=np.float32, mode="w+", shape=(n, trn.N120))
    x3000 = np.memmap(CURVE / "X3000.dat", dtype=np.float32, mode="w+", shape=(n, trn.WIN))
    feat = np.memmap(CURVE / "feat.dat", dtype=np.float32, mode="w+", shape=(n, len(trn.FEAT_NAMES)))
    t0 = time.perf_counter()
    n_ok = 0
    n_file = 0
    extra["_path"] = [
        str(trn.SEG / f"{r.network}.{r.station}_{r.event_id}.mseed")
        for r in extra.itertuples(index=False)
    ]
    for path, g in extra.groupby("_path", sort=False):
        n_file += 1
        p = Path(path)
        if not p.exists():
            continue
        try:
            st = read(str(p))
            st.merge(method=1, fill_value=None)
        except Exception:
            continue
        if len(st) != 1 or abs(float(st[0].stats.sampling_rate) - trn.SR) > 0.01:
            continue
        trace = st[0]
        if np.ma.is_masked(trace.data):
            continue
        for i, rec in g.iterrows():
            raw = trn.cut_window(trace, rec.t_start)
            if raw is None:
                continue
            try:
                filtered = sosfiltfilt(trn.SOS, raw).astype(np.float32)
                fv = trn.featurize(raw, filtered)
            except Exception:
                continue
            if not np.isfinite(fv).all() or not np.isfinite(filtered).all():
                continue
            x120[i] = np.interp(trn.GRID120, trn.GRID3000, raw).astype(np.float32)
            x3000[i] = filtered
            feat[i] = fv
            extra.at[i, "valid"] = 1
            extra.at[i, "log_rms"] = float(fv[0])
            extra.at[i, "rms"] = float(np.exp(fv[0]))
            n_ok += 1
        if n_file % 400 == 0:
            trn.log(f"curve files {n_file} windows {n_ok} {(time.perf_counter() - t0) / 60:.1f} min")
    x120.flush()
    x3000.flush()
    feat.flush()
    del x120, x3000, feat
    extra = extra.drop(columns=["_path"])
    extra.to_csv(meta_path, index=False)
    (CURVE / "ready.json").write_text(
        json.dumps({"n": n, "valid": int((extra.valid == 1).sum())}), encoding="utf-8"
    )
    trn.log(f"curve extract valid {int((extra.valid == 1).sum())} of {n} in {(time.perf_counter() - t0) / 60:.1f} min")
    return extra


def combined():
    base = pd.read_csv(trn.CACHE / "meta.csv")
    extra = build_extra(base)
    n0 = len(base)
    extra.index = np.arange(n0, n0 + len(extra))
    meta = pd.concat([base, extra], axis=0)
    x120_b, x3000_b, feat_b = trn.arrays()[1:]
    n_ex = len(extra)
    x120 = Cat(x120_b, np.memmap(CURVE / "X120.dat", dtype=np.float32, mode="r", shape=(n_ex, trn.N120)), n0)
    x3000 = Cat(x3000_b, np.memmap(CURVE / "X3000.dat", dtype=np.float32, mode="r", shape=(n_ex, trn.WIN)), n0)
    feat = Cat(feat_b, np.memmap(CURVE / "feat.dat", dtype=np.float32, mode="r", shape=(n_ex, len(trn.FEAT_NAMES))), n0)
    return meta, {"x120": x120, "x3000": x3000, "feat": feat}


def one_row(name, g, meta):
    packs = trn.load_seeds(name)
    if len(packs) < len(trn.SEEDS):
        return None
    te = packs[0]["te"]
    for p in packs[1:]:
        if not np.array_equal(p["te"], te):
            raise RuntimeError(f"{name} seed index mismatch")
    score = np.mean([p["te_s"] for p in packs], axis=0)
    y = meta.loc[te, "label"].to_numpy()
    groups = meta.loc[te, "group_id"].to_numpy()
    point, lo, hi = trn.boot_auc(y, score, groups)
    return {
        "g": g, "model": name, "auc": point, "boot_p2.5": lo, "boot_p97.5": hi,
        "abs_from_0.5": abs(point - 0.5), "within_margin": abs(point - 0.5) <= trn.MARGIN,
        "n_test": int(len(te)), "n_pos": int(y.sum()), "n_groups": int(pd.unique(groups).size),
        "exploratory": True,
    }


def write_curve(meta):
    rows = []
    summary = pd.read_csv(trn.OUT / "phase3b_model_summary.csv")
    want = {
        0: ["M1_raw_g0", "M3_z3000_g0", "M2_gbm_g0"],
        10: ["M1_raw_g10", "M3_z3000_g10", "M2_gbm_g10"],
        30: ["M1_raw_g30", "M3_z3000_g30", "M2_gbm_g30"],
        60: ["M1_raw_g60", "M3_z3000_g60", "M2_gbm_g60"],
    }
    for g, names in want.items():
        for name in names:
            rec = summary[summary.name == name].iloc[0]
            auc_v = float(rec["auc_avg_score"])
            rows.append({
                "g": g, "model": name, "auc": auc_v,
                "boot_p2.5": float(rec["boot_p2.5"]), "boot_p97.5": float(rec["boot_p97.5"]),
                "abs_from_0.5": abs(auc_v - 0.5),
                "within_margin": abs(auc_v - 0.5) <= trn.MARGIN,
                "n_test": int(rec["n_test"]), "n_pos": int(rec["n_pos"]), "n_groups": int(rec["n_groups"]),
                "exploratory": g != 10,
            })
    for g in NEW_G:
        tag = tag_of(g)
        for prefix, *_ in MODELS:
            row = one_row(f"{prefix}_{tag}", g, meta)
            if row is not None:
                rows.append(row)
    df = pd.DataFrame(rows).sort_values(["model", "g"])
    df.to_csv(trn.OUT / "phase3b_arrival_curve.csv", index=False)
    trn.log(f"curve rows {len(df)}")
    return df


def main():
    meta, arrays = combined()
    for g in NEW_G:
        tag = tag_of(g)
        trn.log(f"train g={g} kind pos_g{g}")
        trn.run_waveform(f"M1_raw_{tag}", arrays["x120"], meta, g, False, 64, False)
        trn.run_waveform(f"M3_z3000_{tag}", arrays["x3000"], meta, g, True, 32, True)
        trn.run_gbm(f"M2_gbm_{tag}", arrays["feat"], meta, g)
    write_curve(meta)
    trn.log("CURVE_DONE")


if __name__ == "__main__":
    main()
