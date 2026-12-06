"""Write the v13 tables, figures and section from results/v13_manifest.csv only."""
import numpy as np
import pandas as pd

import v13_common as C

BANNED = ("predict", "precursor")


def fmt(value, digits=3):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "not run"
    return f"{float(value):.{digits}f}"


def get(df, section, item, statistic, tau="", model="", stratum=""):
    hit = C.lookup(df, section, item, statistic, tau=tau, model=model, stratum=stratum)
    if hit is None:
        return None
    value = hit["value"]
    if pd.isna(value):
        return None
    return float(value)


def text_of(df, section, item, statistic, tau="", model="", stratum=""):
    hit = C.lookup(df, section, item, statistic, tau=tau, model=model, stratum=stratum)
    if hit is None:
        return ""
    return str(hit["text"])


def interval(df, model, tau, stratum=""):
    point = get(df, "auc", "roc_auc", "point", tau=tau, model=model, stratum=stratum)
    lo = get(df, "auc", "roc_auc", "ci_low", tau=tau, model=model, stratum=stratum)
    hi = get(df, "auc", "roc_auc", "ci_high", tau=tau, model=model, stratum=stratum)
    if point is None:
        return "not run"
    return f"{point:.3f} ({lo:.3f}–{hi:.3f})"


def write_tables(df):
    lines = ["# Post-arrival detection tables", "", "Every value is read from `results/v13_manifest.csv`.", ""]
    lines.append("## 3.1 ROC-AUC")
    lines.append("")
    lines.append("| Tau (s) | Model | AUC (95% interval) | Seeds mean | Seed sd |")
    lines.append("| ---: | --- | --- | ---: | ---: |")
    models = ["M3", "M1", "M2_raw", "M2_z", "M2_GBM", "station_onehot", "log_rms", "hour_of_day", "day_of_week", "B1", "B2_PhaseNet", "B2_EQTransformer", "M3_placebo", "M3_permutation"]
    auc = df[(df.section == "auc") & (df.item == "roc_auc") & (df.statistic == "point") & (df.stratum == "")]
    seen = set()
    for _, r in auc.iterrows():
        seen.add((r.tau_s, r.model))
    for tau, model in sorted(seen, key=lambda x: (x[0], x[1])):
        if model not in models and not str(model).startswith("M"):
            continue
        sm = get(df, "auc", "roc_auc", "seed_mean", tau=tau, model=model)
        sd = get(df, "auc", "roc_auc", "seed_sd", tau=tau, model=model)
        extra = "" if sm is None else f"{sm:.3f}"
        sd_s = "" if sd is None else f"{sd:.3f}"
        lines.append(f"| {tau} | {model} | {interval(df, model, tau)} | {extra} | {sd_s} |")
    lines.append("")
    lines.append("Paired ROC-AUC difference against the best control and against B1. The best control was locked on the validation groups at tau = 3 s.")
    lines.append("")
    lines.append("| Tau (s) | Comparison | Difference | 95% interval |")
    lines.append("| ---: | --- | ---: | --- |")
    paired = df[(df.section == "paired") & (df.item == "difference") & (df.statistic == "point")].copy()
    if len(paired):
        paired["tau_n"] = pd.to_numeric(paired.tau_s, errors="coerce")
        paired = paired.sort_values(["tau_n", "model"])
        for _, r in paired.iterrows():
            lo = get(df, "paired", "difference", "ci_low", tau=r.tau_s, model=r.model)
            hi = get(df, "paired", "difference", "ci_high", tau=r.tau_s, model=r.model)
            who = text_of(df, "paired", "difference", "point", tau=r.tau_s, model=r.model)
            lines.append(f"| {r.tau_s} | {r.model} ({who}) | {float(r.value):.3f} | {lo:.3f}–{hi:.3f} |")
    else:
        lines.append("| | not run | | |")
    lines.append("")
    lines.append("## 3.2 Alert time")
    lines.append("")
    lines.append("Delay is the alert time minus the iasp91 P arrival. A pair with no alert is entered as +60 s. Hit rates count only pairs that alerted.")
    lines.append("")
    lines.append("| Model | Median (s) | Q25 | Q75 | Hit ≤10 s | Hit ≤30 s | Hit ≤60 s | Fraction alerted |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for model in ("M3", "B1", "B2_PhaseNet", "B2_EQTransformer", "log_rms", "station_onehot", "hour_of_day", "day_of_week"):
        med = get(df, "delay", "alert", "median_s", tau=3, model=model)
        if med is None:
            lines.append(f"| {model} | not run | | | | | | |")
            continue
        q1 = get(df, "delay", "alert", "q25_s", tau=3, model=model)
        q3 = get(df, "delay", "alert", "q75_s", tau=3, model=model)
        h10 = get(df, "delay", "hit_rate", "within_10s", tau=3, model=model)
        h30 = get(df, "delay", "hit_rate", "within_30s", tau=3, model=model)
        h60 = get(df, "delay", "hit_rate", "within_60s", tau=3, model=model)
        frac = get(df, "delay", "alert", "fraction", tau=3, model=model)
        lines.append(f"| {model} | {med:.2f} | {q1:.2f} | {q3:.2f} | {h10:.3f} | {h30:.3f} | {h60:.3f} | {frac:.3f} |")
    dmed = get(df, "delay", "paired_difference", "median_s", tau=3, model="M3_minus_B1")
    dlo = get(df, "delay", "paired_difference", "ci_low", tau=3, model="M3_minus_B1")
    dhi = get(df, "delay", "paired_difference", "ci_high", tau=3, model="M3_minus_B1")
    if dmed is None:
        lines.append("")
        lines.append("Paired delay difference: not run.")
    else:
        lines.append("")
        lines.append(f"Median of (M3 delay − B1 delay): {dmed:.2f} s (95% interval {dlo:.2f} to {dhi:.2f}).")
    b2med = get(df, "delay", "paired_difference", "median_s", tau=3, model="M3_minus_B2_PhaseNet")
    b2lo = get(df, "delay", "paired_difference", "ci_low", tau=3, model="M3_minus_B2_PhaseNet")
    b2hi = get(df, "delay", "paired_difference", "ci_high", tau=3, model="M3_minus_B2_PhaseNet")
    if b2med is not None:
        lines.append(f"Median of (M3 delay − PhaseNet delay): {b2med:.2f} s (95% interval {b2lo:.2f} to {b2hi:.2f}).")
    lines.append("")
    lines.append("## 3.3 False alarms per hour")
    lines.append("")
    lines.append("| Model | Same-segment test | Day-offset test |")
    lines.append("| --- | ---: | ---: |")
    for model in ("M3", "B1", "B2_PhaseNet", "B2_EQTransformer", "log_rms", "station_onehot", "hour_of_day", "day_of_week"):
        a = get(df, "false_alarm", "same_segment", "per_hour", tau=3, model=model)
        b = get(df, "false_alarm", "day_offset", "per_hour", tau=3, model=model)
        lines.append(f"| {model} | {fmt(a)} | {fmt(b)} |")
    lines.append("")
    lines.append("## 3.4 Strata and leave-one-station-out")
    lines.append("")
    lines.append("| Stratum | AUC (95% interval) | Windows | Positives |")
    lines.append("| --- | --- | ---: | ---: |")
    strata = df[(df.section == "auc") & (df.model == "M3") & (df.tau_s == "3") & (df.statistic == "point") & (df.stratum != "")]
    for _, r in strata.sort_values("stratum").iterrows():
        n = get(df, "auc", "roc_auc", "n", tau=3, model="M3", stratum=r.stratum)
        npos = get(df, "auc", "roc_auc", "n_pos", tau=3, model="M3", stratum=r.stratum)
        lines.append(f"| {r.stratum} | {interval(df, 'M3', '3', r.stratum)} | {'' if n is None else int(n)} | {'' if npos is None else int(npos)} |")
    if strata.empty:
        lines.append("| not run | | | |")
    lines.append("")
    lines.append("| Held-out station | AUC | Windows | Positives |")
    lines.append("| --- | ---: | ---: | ---: |")
    loso = df[(df.section == "loso") & (df.statistic == "point")]
    if loso.empty:
        lines.append("| not run | | | |")
    for _, r in loso.sort_values("stratum").iterrows():
        n = get(df, "loso", "roc_auc", "n", tau=3, model="M3", stratum=r.stratum)
        npos = get(df, "loso", "roc_auc", "n_pos", tau=3, model="M3", stratum=r.stratum)
        lines.append(f"| {r.stratum} | {fmt(r.value)} | {'' if n is None else int(n)} | {'' if npos is None else int(npos)} |")
    lines.append("")
    lines.append("## 3.5 Placebo and permutation")
    lines.append("")
    lines.append(f"Placebo AUC: {interval(df, 'M3_placebo', '3')}.")
    lines.append(f"Permutation AUC: {interval(df, 'M3_permutation', '3')}.")
    lines.append("")
    lines.append("## Criteria")
    lines.append("")
    overall = text_of(df, "criterion", "overall", "code", tau=3)
    lines.append(f"Overall: {overall or 'incomplete'}.")
    for item in ("c1_auc", "c1_interval", "c2_delay", "c3_placebo", "c3_permutation", "c3", "c4", "c4_loso_ge_5"):
        value = get(df, "criterion", item, "pass", tau=3)
        if value is None and item != "c4":
            continue
        lines.append(f"- {item}: {fmt(value, 0)}")
    nbin = get(df, "criterion", "c4_distance_bins", "count", tau=3)
    nsta = get(df, "criterion", "c4_loso_stations", "count", tau=3)
    lines.append(f"- distance bins at or above 0.60: {fmt(nbin, 0)}")
    lines.append(f"- stations at or above 0.60 under leave-one-station-out: {fmt(nsta, 0)}")
    lines.append("## Other regions, tau = 3 s")
    lines.append("")
    lines.append("Each region uses the multi-region split already stored with its segments. A missing row was not run.")
    lines.append("")
    lines.append("| Region | Model | AUC (95% interval) |")
    lines.append("| --- | --- | --- |")
    rep = df[(df.section == "replication") & (df.item == "roc_auc") & (df.statistic == "point")]
    if len(rep) == 0:
        lines.append("| not run | | |")
    else:
        for _, r in rep.sort_values(["stratum", "model"]).iterrows():
            lo = get(df, "replication", "roc_auc", "ci_low", tau=3, model=r.model, stratum=r.stratum)
            hi = get(df, "replication", "roc_auc", "ci_high", tau=3, model=r.model, stratum=r.stratum)
            if lo is None:
                lines.append(f"| {r.stratum} | {r.model} | {float(r.value):.3f} |")
            else:
                lines.append(f"| {r.stratum} | {r.model} | {float(r.value):.3f} ({lo:.3f}–{hi:.3f}) |")
    lines.append("")
    diffs = df[(df.section == "replication") & (df.item == "difference") & (df.statistic == "point")]
    if len(diffs) == 0:
        lines.append("Paired difference on another region: not run.")
    else:
        for _, r in diffs.sort_values(["stratum", "model"]).iterrows():
            lo = get(df, "replication", "difference", "ci_low", tau=3, model=r.model, stratum=r.stratum)
            hi = get(df, "replication", "difference", "ci_high", tau=3, model=r.model, stratum=r.stratum)
            who = text_of(df, "replication", "difference", "point", tau=3, model=r.model, stratum=r.stratum)
            lines.append(f"{r.stratum}, {r.model} ({who}): {float(r.value):.3f} (95% interval {lo:.3f}–{hi:.3f}).")
    lines.append("")
    path = C.OUT / "v13_tables.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_figures(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    auc = df[(df.section == "auc") & (df.item == "roc_auc") & (df.statistic == "point") & (df.stratum == "")].copy()
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    if len(auc):
        for model, g in auc.groupby("model"):
            g = g.copy()
            g["tau_n"] = pd.to_numeric(g.tau_s, errors="coerce")
            g = g.dropna(subset=["tau_n"]).sort_values("tau_n")
            if g.empty:
                continue
            lo = []
            hi = []
            for _, r in g.iterrows():
                lo.append(get(df, "auc", "roc_auc", "ci_low", tau=r.tau_s, model=model))
                hi.append(get(df, "auc", "roc_auc", "ci_high", tau=r.tau_s, model=model))
            y = g.value.to_numpy(dtype=float)
            lo = np.array([np.nan if v is None else v for v in lo], dtype=float)
            hi = np.array([np.nan if v is None else v for v in hi], dtype=float)
            ax.errorbar(g.tau_n, y, yerr=np.vstack([y - lo, hi - y]), marker="o", capsize=3, label=model)
        ax.axhline(0.5, color="0.5", lw=0.8)
        ax.set_xlabel("Seconds of the arrival inside the 30 s window")
        ax.set_ylabel("ROC-AUC")
        ax.legend(fontsize=7, ncol=2)
    ax.set_title("Post-arrival detection")
    fig.tight_layout()
    fig.savefig(C.OUT / "v13_auc_vs_tau.png", dpi=140)
    plt.close(fig)

    delay_path = C.OUT / "v13_delays.csv"
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    if delay_path.exists():
        delays = pd.read_csv(delay_path)
        for name, label in (("delay_M3", "M3"), ("delay_B1", "STA/LTA")):
            if name in delays.columns:
                ax.hist(delays[name], bins=np.arange(-10.5, 61.5, 2), histtype="step", density=True, label=label)
        ax.set_xlabel("Alert time minus iasp91 P arrival (s)")
        ax.set_ylabel("Density")
        ax.legend()
    ax.set_title("Alert-time distribution")
    fig.tight_layout()
    fig.savefig(C.OUT / "v13_alert_times.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    curve = df[(df.section == "curve") & (df.item == "operating_point")]
    if len(curve):
        for model, g in curve.groupby("model"):
            xs, ys = [], []
            for stratum, sg in g.groupby("stratum"):
                far = sg.loc[sg.statistic == "test_far_per_hour", "value"]
                hit = sg.loc[sg.statistic == "hit_within_60s", "value"]
                if len(far) and len(hit):
                    xs.append(float(far.iloc[0]))
                    ys.append(float(hit.iloc[0]))
            order = np.argsort(xs)
            ax.plot(np.array(xs)[order], np.array(ys)[order], marker="o", label=model)
        ax.set_xlabel("False alarms per hour on test negatives")
        ax.set_ylabel("Hit rate within 60 s")
        ax.legend()
    ax.set_title("False-alarm rate and hit rate")
    fig.tight_layout()
    fig.savefig(C.OUT / "v13_far_hit.png", dpi=140)
    plt.close(fig)


def write_section(df):
    n_pos = get(df, "inventory", "positives", "count", tau=3, stratum="all")
    n_overlap = get(df, "overlap", "after_drop", "count")
    n_before = get(df, "overlap", "before_drop", "count", tau=3)
    g_tr = get(df, "split", "phase3b_groups", "count", stratum="train")
    g_va = get(df, "split", "phase3b_groups", "count", stratum="validation")
    g_te = get(df, "split", "phase3b_groups", "count", stratum="test")
    p_te = get(df, "inventory", "positives", "count", tau=3, stratum="split:test")
    p_tr = get(df, "inventory", "positives", "count", tau=3, stratum="split:train")
    p_va = get(df, "inventory", "positives", "count", tau=3, stratum="split:validation")
    d80 = get(df, "power", "detectable_difference", "power_0.80", tau=3)
    d95 = get(df, "power", "detectable_difference", "power_0.95", tau=3)
    n_win = get(df, "power", "n_test_windows", "count", tau=3)
    chosen = text_of(df, "validation", "best_control", "code", tau=3)
    auc_m3 = interval(df, "M3", "3")
    auc_b1 = interval(df, "B1", "3")
    auc_sta = interval(df, "station_onehot", "3")
    auc_rms = interval(df, "log_rms", "3")
    diff_c = get(df, "paired", "difference", "point", tau=3, model="M3_minus_best_control")
    lo_c = get(df, "paired", "difference", "ci_low", tau=3, model="M3_minus_best_control")
    hi_c = get(df, "paired", "difference", "ci_high", tau=3, model="M3_minus_best_control")
    diff_b = get(df, "paired", "difference", "point", tau=3, model="M3_minus_B1")
    lo_b = get(df, "paired", "difference", "ci_low", tau=3, model="M3_minus_B1")
    hi_b = get(df, "paired", "difference", "ci_high", tau=3, model="M3_minus_B1")
    med_m = get(df, "delay", "alert", "median_s", tau=3, model="M3")
    q1_m = get(df, "delay", "alert", "q25_s", tau=3, model="M3")
    q3_m = get(df, "delay", "alert", "q75_s", tau=3, model="M3")
    med_b = get(df, "delay", "alert", "median_s", tau=3, model="B1")
    q1_b = get(df, "delay", "alert", "q25_s", tau=3, model="B1")
    q3_b = get(df, "delay", "alert", "q75_s", tau=3, model="B1")
    dmed = get(df, "delay", "paired_difference", "median_s", tau=3, model="M3_minus_B1")
    dlo = get(df, "delay", "paired_difference", "ci_low", tau=3, model="M3_minus_B1")
    dhi = get(df, "delay", "paired_difference", "ci_high", tau=3, model="M3_minus_B1")
    h10 = get(df, "delay", "hit_rate", "within_10s", tau=3, model="M3")
    h30 = get(df, "delay", "hit_rate", "within_30s", tau=3, model="M3")
    h60 = get(df, "delay", "hit_rate", "within_60s", tau=3, model="M3")
    hb10 = get(df, "delay", "hit_rate", "within_10s", tau=3, model="B1")
    hb30 = get(df, "delay", "hit_rate", "within_30s", tau=3, model="B1")
    hb60 = get(df, "delay", "hit_rate", "within_60s", tau=3, model="B1")
    far_m = get(df, "false_alarm", "same_segment", "per_hour", tau=3, model="M3")
    far_b = get(df, "false_alarm", "same_segment", "per_hour", tau=3, model="B1")
    far_md = get(df, "false_alarm", "day_offset", "per_hour", tau=3, model="M3")
    plac = interval(df, "M3_placebo", "3")
    perm = interval(df, "M3_permutation", "3")
    nbin = get(df, "criterion", "c4_distance_bins", "count", tau=3)
    nsta = get(df, "criterion", "c4_loso_stations", "count", tau=3)
    overall = text_of(df, "criterion", "overall", "code", tau=3) or "incomplete"
    failed = []
    labels = {
        "c1_interval": "the ROC-AUC criterion",
        "c2_delay": "the alert-time criterion",
        "c3": "the placebo or permutation criterion",
        "c4": "the stratum or station criterion",
    }
    for key, label in labels.items():
        value = get(df, "criterion", key, "pass", tau=3)
        if value == 0:
            failed.append(label)
    if overall == "not_established" and failed:
        decision = "The result is not established. The failed part is " + "; ".join(failed) + "."
    elif overall == "positive":
        decision = "All four criteria hold. The classifier alerts earlier than STA/LTA at the same false-alarm rate. This is detection after the P arrival."
    else:
        decision = "The four criteria are not all scored yet, so the result is incomplete rather than a finding."
    # Inventory by distance and magnitude, tau 3.
    bits = []
    for stratum in ("distance:le100", "distance:100_200", "distance:200_400", "magnitude:lt4", "magnitude:ge4"):
        n = get(df, "inventory", "positives", "count", tau=3, stratum=stratum)
        bits.append(f"{stratum} {fmt(n, 0)}")
    stations = df[(df.section == "inventory") & (df.item == "positives") & (df.tau_s == "3") & (df.stratum.str.startswith("station:"))]
    sta_txt = ", ".join(f"{r.stratum.split(':',1)[1]} {int(r.value)}" for _, r in stations.sort_values("stratum").iterrows())
    same_control = chosen == "B1"
    if same_control:
        paired_sentence = (
            f"B1 is also the best control, so both paired differences equal {fmt(diff_c)} "
            f"(95% interval {fmt(lo_c)} to {fmt(hi_c)})."
        )
    else:
        paired_sentence = (
            f"The paired difference from the best control ({chosen or 'not run'}) is {fmt(diff_c)} "
            f"(95% interval {fmt(lo_c)} to {fmt(hi_c)}). The paired difference from B1 is {fmt(diff_b)} "
            f"(95% interval {fmt(lo_b)} to {fmt(hi_b)})."
        )
    prose = f"""## Post-arrival detection

A 30 s waveform that ends a few seconds after the catalogue P arrival is compared with earlier noise on the same trace. The arrival time is the iasp91 time stored for each Phase 3b pair. This is detection after that arrival, not a forecast.

Segments already on disk run from 70 min before the origin to 5 min after it, at 100 Hz on the vertical component of seven stations. A positive window ends 1, 2, 3, 5 or 10 s after the iasp91 P arrival. The primary window ends 3 s after it, so it contains the first 3 s of the arrival. Negatives are the Phase 3b same-segment windows, 20 to 70 min before the origin, and the day-offset windows. Another catalogue arrival inside the positive window drops that pair. At 3 s the overlap count was {fmt(n_before, 0)} before the drop and {fmt(n_overlap, 0)} after it. The Phase 3b split was kept: {fmt(g_tr, 0)} train, {fmt(g_va, 0)} validation and {fmt(g_te, 0)} test groups. Positives at 3 s are {fmt(p_tr, 0)}, {fmt(p_va, 0)} and {fmt(p_te, 0)} in those splits ({fmt(n_pos, 0)} in total; {sta_txt}). Bins: {"; ".join(bits)}.

The primary model is the Phase 3b temporal convolutional network on 120 raw samples, each window standardised. Five seeds are averaged. Epochs stop on validation ROC-AUC only. Controls with no waveform shape are a station indicator, log root-mean-square, hour of day and day of week. B1 is the maximum classic short-term to long-term ratio in the window (500 and 10,000 samples) on the long segment. The best of the station indicator, the log root-mean-square and B1 is chosen on validation ROC-AUC only. That choice was {chosen or "not run"}. Before training, a simulation on the {fmt(n_win, 0)} test windows put the detectable paired difference at {fmt(d80)} for power 0.80 and {fmt(d95)} for power 0.95. Scores were independent Gaussians and the control was centred at 0.5. On this grid the two powers fall on the same step.

Test ROC-AUC is {auc_m3} for the primary model, {auc_sta} for the station control, {auc_rms} for log root-mean-square, and {auc_b1} for B1. {paired_sentence} Intervals are 1,000-draw group bootstraps.

The alert threshold is fixed on train and validation same-segment negatives at a rate of at most one false alarm per hour. Test groups are not used. A 30 s window then steps by 1 s, ending from 10 s before the iasp91 P arrival to 60 s after it. The alert time is the end of the first window above the threshold. A pair that never crosses it counts as +60 s in the median and is not a hit. The primary median delay is {fmt(med_m, 2)} s (quarter {fmt(q1_m, 2)}, three-quarter {fmt(q3_m, 2)}). The STA/LTA median is {fmt(med_b, 2)} s (quarter {fmt(q1_b, 2)}, three-quarter {fmt(q3_b, 2)}). The median paired difference is {fmt(dmed, 2)} s (95% interval {fmt(dlo, 2)} to {fmt(dhi, 2)}). Hit rates within 10, 30 and 60 s are {fmt(h10)}, {fmt(h30)} and {fmt(h60)} for the primary model and {fmt(hb10)}, {fmt(hb30)} and {fmt(hb60)} for STA/LTA. Test false alarms per hour are {fmt(far_m)} (primary, same segment), {fmt(far_b)} (STA/LTA, same segment) and {fmt(far_md)} (primary, day offset). The STA/LTA day-offset rate was not run: those files are 34 s long and lack the 100 s long-term average.

The placebo ROC-AUC, from windows ending at least 15 min earlier, is {plac}. Label permutation gives {perm}. Primary ROC-AUC is at least 0.60 in {fmt(nbin, 0)} distance bins. Leave-one-station-out ROC-AUC is at least 0.60 for {fmt(nsta, 0)} of 7 stations. {decision} Thresholds were not changed afterwards. Other models and lags are in the tables; a missing entry was not run.

{replication_prose(df)}

{b2_prose(df)}
"""
    path = C.OUT / "v13_section.md"
    path.write_text(prose, encoding="utf-8")
    words = len(prose.split())
    C.log(f"section words {words}")
    return path, words


def replication_prose(df):
    names = {"northern_chile": "Northern Chile", "turkey": "Turkey"}
    bits = []
    rep = df[(df.section == "replication") & (df.item == "roc_auc") & (df.statistic == "point") & (df.model == "M3")]
    for _, r in rep.sort_values("stratum").iterrows():
        label = names.get(r.stratum, r.stratum)
        diff = get(df, "replication", "difference", "point", tau=3, model="M3_minus_B1", stratum=r.stratum)
        lo = get(df, "replication", "difference", "ci_low", tau=3, model="M3_minus_B1", stratum=r.stratum)
        hi = get(df, "replication", "difference", "ci_high", tau=3, model="M3_minus_B1", stratum=r.stratum)
        sentence = (
            f"On {label} the same 120-sample model has ROC-AUC {float(r.value):.3f} "
            f"and the paired difference from B1 is {fmt(diff)} (95% interval {fmt(lo)} to {fmt(hi)})."
        )
        if lo is None or not (lo > 0.03):
            sentence += " The lower bound is not above 0.03."
        bits.append(sentence)
    if not bits:
        return "The repeat on another region was not run."
    return " ".join(bits) + " The Kazakhstan criteria are unchanged."


def b2_prose(df):
    point = get(df, "auc", "roc_auc", "point", tau=3, model="B2_PhaseNet")
    if point is None:
        return ""
    diff = get(df, "paired", "difference", "point", tau=3, model="M3_minus_B2_PhaseNet")
    lo = get(df, "paired", "difference", "ci_low", tau=3, model="M3_minus_B2_PhaseNet")
    hi = get(df, "paired", "difference", "ci_high", tau=3, model="M3_minus_B2_PhaseNet")
    med = get(df, "delay", "alert", "median_s", tau=3, model="B2_PhaseNet")
    h10 = get(df, "delay", "hit_rate", "within_10s", tau=3, model="B2_PhaseNet")
    h30 = get(df, "delay", "hit_rate", "within_30s", tau=3, model="B2_PhaseNet")
    h60 = get(df, "delay", "hit_rate", "within_60s", tau=3, model="B2_PhaseNet")
    version = text_of(df, "software", "seisbench", "version_recorded")
    weights = text_of(df, "software", "phasenet_weights", "name_recorded")
    return (
        f"PhaseNet, SeisBench {version}, weights {weights}, scored on the same tau = 3 s windows, "
        f"has ROC-AUC {interval(df, 'B2_PhaseNet', '3')}. "
        f"The paired difference, primary model minus PhaseNet, is {fmt(diff)} "
        f"(95% interval {fmt(lo)} to {fmt(hi)}). "
        f"Its median alert time is {fmt(med, 2)} s, with hit rates {fmt(h10)}, {fmt(h30)} and {fmt(h60)} "
        f"within 10, 30 and 60 s. "
        f"EQTransformer was not scored: its published weights take 6,000 samples, longer than the 30 s window. "
        f"The earlier criteria are unchanged."
    )


def forbid(paths):
    bad = []
    for path in paths:
        text = path.read_text(encoding="utf-8").lower()
        for word in BANNED:
            if word in text:
                bad.append(f"{path.name}: {word}")
    if bad:
        raise SystemExit("banned wording: " + ", ".join(bad))


def main():
    df = C.read_manifest()
    table = write_tables(df)
    write_figures(df)
    section, words = write_section(df)
    forbid([table, section, C.OUT / "v13_deviations.md"])
    C.log(f"wrote {table.name} and {section.name} ({words} words)")


if __name__ == "__main__":
    main()
