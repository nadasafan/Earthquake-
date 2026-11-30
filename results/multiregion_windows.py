"""Build multi-region windows from files already on disk. Does not train.

The primary window ends 10 s before the iasp91 arrival, the lead fixed in
results/analysis_plan_multiregion.md. A pair is dropped when a STA/LTA onset
falls in the 10 minutes before that window end, the same screen the Kazakhstan
build applied at its own primary window end. g = 0, 30 and 60 are cut from
pairs that keep a g = 10 window. No request parameter is changed here.
"""
import hashlib
import os
import subprocess
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="Discarding nonzero nanoseconds")

import numpy as np
import pandas as pd
from obspy import UTCDateTime, read
from obspy.signal.trigger import classic_sta_lta, trigger_onset
from scipy.signal import butter, sosfiltfilt
from scipy.stats import kurtosis

ROOT = Path(r"D:\SEEPS")
OUT = ROOT / "results"
CACHE = ROOT / "continuous" / "multiregion_cache"
SR = 100
WIN = 3000
N120 = 120
NSTA, NLTA, TRIG_ON, TRIG_OFF = 500, 10000, 1.5, 0.5
GRID120 = np.linspace(0, 1, N120)
GRID3000 = np.linspace(0, 1, WIN)
SOS = butter(4, [1.0, 20.0], btype="bandpass", fs=SR, output="sos")
FREQS = np.fft.rfftfreq(WIN, d=1.0 / SR)
BAND = (FREQS >= 1.0) & (FREQS <= 20.0)
ORDER = ("northern_chile", "anza_california", "turkey")
WINS_PATH = OUT / "multiregion_windows.csv"
LOSS_PATH = OUT / "multiregion_pair_losses.csv"


def log(msg):
    print(msg, flush=True)


def as_utc(value):
    t = pd.Timestamp(value)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return t.tz_convert("UTC")


def trace_of(path):
    st = read(str(path))
    st.merge(method=1, fill_value=None)
    if len(st) != 1:
        return None
    tr = st[0]
    if abs(float(tr.stats.sampling_rate) - SR) > 0.01:
        return None
    if np.ma.is_masked(tr.data):
        return None
    return tr


def window_samples(tr, t_start):
    i0 = int(round((UTCDateTime(pd.Timestamp(t_start).to_pydatetime()) - tr.stats.starttime) * SR))
    i1 = i0 + WIN
    if i0 < 0 or i1 > tr.stats.npts:
        return None
    x = np.asarray(tr.data[i0:i1], dtype=np.float64)
    if x.shape[0] != WIN or not np.isfinite(x).all():
        return None
    return x


def triggers(tr):
    x = np.asarray(tr.data, dtype=np.float64)
    if len(x) < NLTA + NSTA:
        return []
    cft = classic_sta_lta(x, NSTA, NLTA)
    on = trigger_onset(cft, TRIG_ON, TRIG_OFF)
    t0 = pd.Timestamp(tr.stats.starttime.datetime, tz="UTC")
    return [t0 + pd.Timedelta(seconds=float(a[0]) / SR) for a in on]


def in_interval(times, lo, hi):
    if not times:
        return False
    lo_n = int(as_utc(lo).value)
    hi_n = int(as_utc(hi).value)
    return any(lo_n <= int(as_utc(t).value) < hi_n for t in times)


def featurize(raw, filtered):
    rms = float(np.sqrt(np.mean(raw * raw)))
    spec = np.abs(np.fft.rfft(filtered)) ** 2
    band = spec[BAND]
    total = float(band.sum()) + 1e-12
    p = band / total
    ent = float(-np.sum(p * np.log(p + 1e-12)) / np.log(len(p)))
    dom = float(FREQS[BAND][int(np.argmax(band))])
    powers = []
    for lo, hi in ((1.0, 5.0), (5.0, 10.0), (10.0, 20.0)):
        m = (FREQS >= lo) & (FREQS < hi)
        powers.append(float(spec[m].sum()) / total)
    cft = classic_sta_lta(np.asarray(filtered, dtype=np.float64), 50, 500)
    return np.array([
        np.log(max(rms, 1e-12)),
        float(kurtosis(filtered, fisher=True, bias=False)),
        ent, dom, powers[0], powers[1], powers[2], float(cft[-1]),
    ], dtype=np.float32)


def pack_window(raw):
    filtered = sosfiltfilt(SOS, raw).astype(np.float32)
    feat = featurize(raw, filtered)
    if not np.isfinite(feat).all() or not np.isfinite(filtered).all():
        return None
    x120 = np.interp(GRID120, GRID3000, raw).astype(np.float32)
    return x120, filtered, feat


def load_done():
    done = set()
    if WINS_PATH.exists():
        done.update(pd.read_csv(WINS_PATH, usecols=["pair_id"]).pair_id.astype(str))
    if LOSS_PATH.exists():
        done.update(pd.read_csv(LOSS_PATH, usecols=["pair_id"]).pair_id.astype(str))
    return done


def append_rows(path, rows):
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def catalogue_index():
    frames = []
    for name in ORDER:
        geo = pd.read_csv(OUT / "region_catalogues" / f"{name}_2023_2025_travel.csv",
                          usecols=["event_id", "network", "station", "t_p"])
        frames.append(geo)
    geo = pd.concat(frames, ignore_index=True)
    geo["t_p"] = pd.to_datetime(geo["t_p"], utc=True, format="ISO8601")
    out = {}
    for (net, sta), g in geo.groupby(["network", "station"], sort=False):
        g = g.sort_values("t_p")
        out[(net, sta)] = (
            g.t_p.map(lambda t: int(pd.Timestamp(t).value)).to_numpy(),
            g.event_id.astype(str).to_numpy(),
        )
    return out


def arrival_hit(ns_arr, eid, event_id, start, end):
    if ns_arr is None or len(ns_arr) == 0:
        return False
    lo = int((start - pd.Timedelta(minutes=10)).value)
    hi = int((end + pd.Timedelta(minutes=5)).value)
    i0 = int(np.searchsorted(ns_arr, lo, side="left"))
    i1 = int(np.searchsorted(ns_arr, hi, side="left"))
    return any(e != event_id for e in eid[i0:i1])


def placebo_time(rec, arr, t_pos):
    latest = t_pos - pd.Timedelta(minutes=15)
    ns, eid = arr.get((rec.network, rec.station), (None, None))
    cands = []
    t = latest
    for _ in range(120):
        if ns is None or not arrival_hit(ns, eid, str(rec.event_id), t, t + pd.Timedelta(seconds=30)):
            cands.append(t)
        t = t - pd.Timedelta(seconds=30)
    if not cands:
        return None
    digest = hashlib.md5(str(rec.pair_id).encode()).hexdigest()
    rng = np.random.default_rng(int(digest[:8], 16))
    return cands[int(rng.integers(len(cands)))]


def base_row(rec, kind, label, t_start, feat):
    mag = float(rec.mag)
    dist = float(rec.distance_km)
    return {
        "region": rec.region,
        "pair_id": rec.pair_id,
        "event_id": rec.event_id,
        "group_id": f"{rec.region}:{rec.group_id}",
        "network": rec.network,
        "station": rec.station,
        "split": rec.split,
        "mag": mag,
        "stratum_m4": int(mag >= 4.0),
        "distance_km": dist,
        "mag_stratum": "M>=4" if mag >= 4.0 else "3<=M<4",
        "dist_stratum": "0-200 km" if dist <= 200.0 else "200-400 km",
        "kind": kind,
        "label": label,
        "t_start": as_utc(t_start).isoformat(),
        "log_rms": float(feat[0]),
    }


def process_pair(rec, status, path, arr):
    if status not in ("ok", "cached"):
        return [], [{"pair_id": rec.pair_id, "region": rec.region, "reason": f"download_{status}"}], None
    try:
        tr = trace_of(path)
    except Exception as exc:
        return [], [{"pair_id": rec.pair_id, "region": rec.region, "reason": type(exc).__name__}], None
    if tr is None:
        return [], [{"pair_id": rec.pair_id, "region": rec.region, "reason": "unreadable_or_bad_rate"}], None
    t_p = as_utc(rec.t_p)
    origin = as_utc(rec.origin)
    window_end = t_p - pd.Timedelta(seconds=10)
    trig = triggers(tr)
    if in_interval(trig, window_end - pd.Timedelta(minutes=10), window_end):
        return [], [{"pair_id": rec.pair_id, "region": rec.region, "reason": "stalta_in_10min_before_window_end"}], None
    cuts = [("pos_g10", 1, t_p - pd.Timedelta(seconds=40))]
    for g, kind in ((0, "pos_g0"), (30, "pos_g30"), (60, "pos_g60")):
        cuts.append((kind, 1, t_p - pd.Timedelta(seconds=g + 30)))
    neg_lo = origin - pd.Timedelta(minutes=70)
    ns, eid = arr.get((rec.network, rec.station), (None, None))
    for k in range(100):
        ts = neg_lo + pd.Timedelta(seconds=30 * k)
        te = ts + pd.Timedelta(seconds=30)
        if te > origin - pd.Timedelta(minutes=20):
            break
        if in_interval(trig, ts - pd.Timedelta(minutes=5), te + pd.Timedelta(minutes=5)):
            continue
        if ns is not None and arrival_hit(ns, eid, str(rec.event_id), ts, te):
            continue
        cuts.append(("neg_segment", 0, ts))
    rows, x120, x3000, feat = [], [], [], []
    primary_ok = False
    for kind, label, ts in cuts:
        raw = window_samples(tr, ts)
        if raw is None:
            continue
        packed = pack_window(raw)
        if packed is None:
            continue
        a, b, c = packed
        if kind == "pos_g10":
            primary_ok = True
        rows.append(base_row(rec, kind, label, ts, c))
        x120.append(a)
        x3000.append(b)
        feat.append(c)
    if not primary_ok:
        return [], [{"pair_id": rec.pair_id, "region": rec.region, "reason": "positive_window_not_in_file"}], None
    pos = next(r for r in rows if r["kind"] == "pos_g10")
    pick = placebo_time(rec, arr, as_utc(pos["t_start"]))
    if pick is not None:
        raw = window_samples(tr, pick)
        if raw is not None:
            packed = pack_window(raw)
            if packed is not None:
                a, b, c = packed
                rows.append(base_row(rec, "placebo_g10", 1, pick, c))
                x120.append(a)
                x3000.append(b)
                feat.append(c)
    blob = {
        "x120": np.stack(x120),
        "x3000": np.stack(x3000),
        "feat": np.stack(feat),
    }
    return rows, [], blob


def load_pairs():
    frames = [pd.read_csv(OUT / f"multiregion_pairs_{name}.csv") for name in ORDER]
    pairs = pd.concat(frames, ignore_index=True)
    pairs["pair_id"] = pairs.pair_id.astype(str)
    return pairs


def pid_alive(pid):
    out = subprocess.check_output(["tasklist", "/FI", f"PID eq {pid}"], text=True, errors="ignore")
    return str(pid) in out.split()


def acquire_lock():
    lock = OUT / "multiregion_windows.lock"
    if lock.exists():
        pid = lock.read_text(encoding="utf-8").strip()
        if pid_alive(pid):
            raise SystemExit(f"window builder already running as pid {pid}")
    lock.write_text(str(os.getpid()), encoding="utf-8")
    return lock


def main():
    lock = acquire_lock()
    CACHE.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs()
    arr = catalogue_index()
    log(f"pairs {len(pairs)} catalogue stations {len(arr)}")
    while True:
        done = load_done()
        if not (OUT / "multiregion_fetch_manifest.csv").exists():
            time.sleep(15)
            continue
        man = pd.read_csv(OUT / "multiregion_fetch_manifest.csv")
        man["pair_id"] = man.pair_id.astype(str)
        status = dict(zip(man.pair_id, man.status))
        paths = dict(zip(man.pair_id, man.path))
        pending = pairs[pairs.pair_id.map(lambda p: p in status and p not in done)]
        if pending.empty:
            if set(pairs.pair_id) <= set(status):
                log(f"WINDOWS_DONE pairs {len(pairs)} done {len(done)}")
                return
            time.sleep(20)
            continue
        win_buf, loss_buf = [], []
        n = 0
        for rec in pending.itertuples(index=False):
            rows, losses, blob = process_pair(rec, status.get(rec.pair_id), paths.get(rec.pair_id), arr)
            if blob is not None:
                dest = CACHE / rec.region
                dest.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(dest / f"{rec.pair_id}.npz", **blob)
            win_buf.extend(rows)
            loss_buf.extend(losses)
            n += 1
            if n % 10 == 0:
                append_rows(WINS_PATH, win_buf)
                append_rows(LOSS_PATH, loss_buf)
                win_buf, loss_buf = [], []
                log(f"windows {rec.region} batch {n} this pass {len(pending)}")
        append_rows(WINS_PATH, win_buf)
        append_rows(LOSS_PATH, loss_buf)
        log(f"pass wrote {n}")


if __name__ == "__main__":
    try:
        main()
    finally:
        lock_path = OUT / "multiregion_windows.lock"
        if lock_path.exists() and lock_path.read_text(encoding="utf-8").strip() == str(os.getpid()):
            lock_path.unlink()
