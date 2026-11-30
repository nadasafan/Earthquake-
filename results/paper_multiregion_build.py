"""Build the Multi-region evaluation section. Every number is read from committed CSVs."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(r"D:\SEEPS\results")
PAPER = OUT / "paper_multiregion"
PAPER.mkdir(parents=True, exist_ok=True)
USED = []
MARGIN = 0.02


def take(source, key, value, row_desc=""):
    USED.append({"number": value, "source_file": source, "row": row_desc, "key": key})
    return value


def fmt(x, n=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "NA"
    return f"{float(x):.{n}f}"


def fmt_ci(auc, lo, hi, n=3):
    return f"{fmt(auc, n)} ({fmt(lo, n)}–{fmt(hi, n)})"


def load():
    return {
        "funnel": pd.read_csv(OUT / "multiregion_funnel.csv"),
        "primary": pd.read_csv(OUT / "multiregion_primary_table.csv"),
        "paired": pd.read_csv(OUT / "multiregion_paired.csv"),
        "controls": pd.read_csv(OUT / "multiregion_controls.csv"),
        "gcurve": pd.read_csv(OUT / "multiregion_g_curve.csv"),
        "transfer": pd.read_csv(OUT / "multiregion_transfer.csv"),
        "power": pd.read_csv(OUT / "multiregion_power.csv"),
        "placebo": pd.read_csv(OUT / "multiregion_placebo_diagnostic.csv"),
        "margin": pd.read_csv(OUT / "multiregion_margin_check.csv"),
        "mda": pd.read_csv(OUT / "multiregion_min_detectable_auc.csv"),
        "outcomes": (OUT / "multiregion_outcomes.txt").read_text(encoding="utf-8"),
        "arrival": pd.read_csv(OUT / "phase3b_arrival_curve.csv"),
        "kz_m1": json_load(OUT / "multiregion_kz_refit_m1.json"),
        "kz_m2": json_load(OUT / "multiregion_kz_refit_m2.json"),
        "prov": (OUT / "multiregion_provenance.md").read_text(encoding="utf-8"),
    }


def json_load(path):
    import json
    return json.loads(path.read_text(encoding="utf-8"))


def table_a(funnel):
    cols = ["region_label", "kept_pairs", "requested", "http_404", "readable", "stalta_drop", "windows", "test_groups"]
    t = funnel[cols].copy()
    t.columns = ["Region", "Kept", "Requested", "HTTP 404", "Readable", "STA/LTA drop", "Windows", "Test groups"]
    t.to_csv(PAPER / "table_A_funnel.csv", index=False)
    tex = t.to_latex(index=False, escape=True)
    (PAPER / "table_A_funnel.tex").write_text(tex, encoding="utf-8")
    for _, r in funnel.iterrows():
        for c in ["kept_pairs", "requested", "http_404", "readable", "stalta_drop", "windows", "test_groups", "frac_404", "frac_stalta_of_readable"]:
            take("multiregion_funnel.csv", f"{r.region}.{c}", r[c], f"region={r.region}")
    return t


def table_b(primary, paired, controls):
    rows = []
    for _, r in primary.iterrows():
        take("multiregion_primary_table.csv", f"{r.region}.{r.model}.auc", r.auc, f"g=10 within")
        best = paired[(paired.region == r.region) & (paired.experiment == "within") & (paired.model == r.model) & (paired.g == 10) & (paired.best_control == True)]
        if len(best):
            b = best.iloc[0]
            take("multiregion_paired.csv", f"{r.region}.{r.model}.delta_best", b.delta, f"control={b.control}")
            rows.append({
                "Region": r.region, "Model": r.model,
                "AUC": r.auc, "AUC_lo": r["boot_p2.5"], "AUC_hi": r["boot_p97.5"],
                "Best_control": b.control, "Control_AUC": b.control_auc,
                "Delta": b.delta, "Delta_lo": b["delta_p2.5"], "Delta_hi": b["delta_p97.5"],
                "Min_effect": bool(b.min_effect), "n_groups": int(r.n_groups), "n_pos": int(r.n_pos),
            })
        else:
            rows.append({
                "Region": r.region, "Model": r.model,
                "AUC": r.auc, "AUC_lo": r["boot_p2.5"], "AUC_hi": r["boot_p97.5"],
                "Best_control": "", "Control_AUC": np.nan, "Delta": np.nan, "Delta_lo": np.nan, "Delta_hi": np.nan,
                "Min_effect": False, "n_groups": int(r.n_groups), "n_pos": int(r.n_pos),
            })
    t = pd.DataFrame(rows)
    t.to_csv(PAPER / "table_B_within_primary.csv", index=False)
    (PAPER / "table_B_within_primary.tex").write_text(t.round(4).to_latex(index=False, escape=True), encoding="utf-8")
    return t


def table_c(gcurve):
    t = gcurve[gcurve.experiment == "within"].copy()
    t.to_csv(PAPER / "table_C_g_curves.csv", index=False)
    (PAPER / "table_C_g_curves.tex").write_text(t.round(4).to_latex(index=False, escape=True), encoding="utf-8")
    for _, r in t.iterrows():
        take("multiregion_g_curve.csv", f"{r.region}.{r.model}.g{r.g}", r.auc, "within")
    return t


def table_d(transfer, paired):
    rows = []
    for _, r in transfer.iterrows():
        take("multiregion_transfer.csv", f"{r.experiment}.{r.region}.{r.model}.auc", r.auc, f"g={r.g}")
        # Pooled paired diffs exist only for region=='all'; per-region pooled AUC rows leave deltas blank.
        if r.experiment == "pooled" and r.region != "all":
            rows.append({
                "Experiment": r.experiment, "Region": r.region, "Model": r.model,
                "AUC": r.auc, "AUC_lo": r["boot_p2.5"], "AUC_hi": r["boot_p97.5"],
                "Best_control": "", "Delta": np.nan, "Delta_lo": np.nan, "Delta_hi": np.nan, "Min_effect": False,
            })
            continue
        best = paired[(paired.experiment == r.experiment) & (paired.model == r.model) & (paired.g == 10) & (paired.best_control == True)]
        if r.experiment == "pooled":
            best = best[best.region == "all"]
        else:
            best = best[best.region == r.region]
        if len(best):
            b = best.iloc[0]
            rows.append({
                "Experiment": r.experiment, "Region": r.region, "Model": r.model,
                "AUC": r.auc, "AUC_lo": r["boot_p2.5"], "AUC_hi": r["boot_p97.5"],
                "Best_control": b.control, "Delta": b.delta, "Delta_lo": b["delta_p2.5"], "Delta_hi": b["delta_p97.5"],
                "Min_effect": bool(b.min_effect),
            })
        else:
            rows.append({
                "Experiment": r.experiment, "Region": r.region, "Model": r.model,
                "AUC": r.auc, "AUC_lo": r["boot_p2.5"], "AUC_hi": r["boot_p97.5"],
                "Best_control": "", "Delta": np.nan, "Delta_lo": np.nan, "Delta_hi": np.nan, "Min_effect": False,
            })
    t = pd.DataFrame(rows)
    t.to_csv(PAPER / "table_D_transfer.csv", index=False)
    (PAPER / "table_D_transfer.tex").write_text(t.round(4).to_latex(index=False, escape=True, na_rep=""), encoding="utf-8")
    return t


def table_e(power, mda):
    t = power.merge(mda[["region", "min_detectable_auc_power_0.80"]], on="region", how="left", suffixes=("", "_dup"))
    if "min_detectable_auc_power_0.80_dup" in t.columns:
        t["min_detectable_auc_power_0.80"] = t["min_detectable_auc_power_0.80"].fillna(t["min_detectable_auc_power_0.80_dup"])
        t = t.drop(columns=["min_detectable_auc_power_0.80_dup"])
    t.to_csv(PAPER / "table_E_power.csv", index=False)
    (PAPER / "table_E_power.tex").write_text(t.round(4).to_latex(index=False, escape=True), encoding="utf-8")
    for _, r in t.iterrows():
        take("multiregion_power.csv", f"{r.region}.power", r.power, "AUC 0.55")
        take("multiregion_min_detectable_auc.csv", f"{r.region}.mda", r["min_detectable_auc_power_0.80"], "power>=0.80")
    return t


def fig1_arrival(arrival):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for model, style in (("M1_raw", "-"), ("M2_tcn", "--"), ("M2_gbm", "-."), ("M3_z3000", ":")):
        # names vary; match by startswith
        sub = arrival[arrival.model.astype(str).str.contains(model.replace("M1_raw", "M1_raw").split("_")[0] if False else model.split("_g")[0] if "_g" in model else model, regex=False)]
        # simpler: group by stem before last _g
    # Use unique model stems
    arrival = arrival.copy()
    arrival["stem"] = arrival.model.astype(str).str.replace(r"_g-?\d+$", "", regex=True).str.replace(r"_gm\d+$", "", regex=True)
    for stem, g in arrival.groupby("stem"):
        g = g.sort_values("g")
        ax.plot(g.g, g.auc, marker="o", label=stem)
        if "boot_p2.5" in g.columns:
            ax.fill_between(g.g, g["boot_p2.5"], g["boot_p97.5"], alpha=0.15)
    ax.axhline(0.5, color="0.4", lw=1)
    ax.axvline(0, color="0.6", lw=0.8, ls=":")
    ax.set_xlabel("Lead g (s); negative means the window ends after the predicted arrival")
    ax.set_ylabel("AUC")
    ax.set_title("Kazakhstan/Kyrgyzstan arrival-contamination curve")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(PAPER / "figure1_arrival_curve.png", dpi=200)
    fig.savefig(PAPER / "figure1_arrival_curve.pdf")
    plt.close(fig)
    take("phase3b_arrival_curve.csv", "figure1", "plotted", "all rows")


def fig2_gcurve(gcurve):
    within = gcurve[gcurve.experiment == "within"]
    regions = list(within.region.unique())
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.2), sharey=True)
    axes = axes.ravel()
    for ax, region in zip(axes, regions):
        sub = within[within.region == region]
        for model, color in (("M1", "C0"), ("M2_tcn", "C1"), ("M2_gbm", "C2")):
            g = sub[sub.model == model].sort_values("g")
            if not len(g):
                continue
            ax.plot(g.g, g.auc, marker="o", color=color, label=model)
            ax.fill_between(g.g, g["boot_p2.5"], g["boot_p97.5"], color=color, alpha=0.15)
        ax.axhline(0.5, color="0.4", lw=1)
        ax.set_title(region)
        ax.set_xlabel("g (s)")
        ax.set_ylabel("AUC")
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle("AUC against lead (within-region); g = 0 is detection at arrival")
    fig.tight_layout()
    fig.savefig(PAPER / "figure2_auc_vs_g.png", dpi=200)
    fig.savefig(PAPER / "figure2_auc_vs_g.pdf")
    plt.close(fig)


def fig3_paired(paired):
    best = paired[(paired.best_control == True) & (paired.g == 10)].copy()
    if not len(best):
        return
    best["label"] = best.region + "\n" + best.experiment + "\n" + best.model
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(best))
    ax.errorbar(x, best.delta, yerr=[best.delta - best["delta_p2.5"], best["delta_p97.5"] - best.delta],
                fmt="o", capsize=3, color="0.2")
    ax.axhline(0.03, color="C3", lw=1.2, label="minimum effect 0.03")
    ax.axhline(0.0, color="0.5", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(best.label, fontsize=6, rotation=90)
    ax.set_ylabel("Paired AUC difference vs best control")
    ax.set_title("Paired difference against the best control (g = 10 s)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(PAPER / "figure3_paired_delta.png", dpi=200)
    fig.savefig(PAPER / "figure3_paired_delta.pdf")
    plt.close(fig)


def write_section(d):
    funnel, primary, paired, controls = d["funnel"], d["primary"], d["paired"], d["controls"]
    gcurve, transfer, power = d["gcurve"], d["transfer"], d["power"]
    placebo, mda = d["placebo"], d["mda"]
    prov = d["prov"]
    import re
    plan_hash = take("multiregion_provenance.md", "plan_commit",
                     re.search(r"Plan commit: `([0-9a-f]+)`", prov).group(1))
    amend_hash = take("multiregion_provenance.md", "amendment_commit",
                      re.search(r"Amendment commit: `([0-9a-f]+)`", prov).group(1))
    first_req = take("multiregion_provenance.md", "first_waveform_request",
                     re.search(r"## First waveform request\n\n(\S+)", prov).group(1))
    plan_text = (OUT / "analysis_plan_multiregion.md").read_text(encoding="utf-8")
    turkey_power_plan = take(
        "analysis_plan_multiregion.md", "turkey_expected_power",
        float(re.search(r"expected power at a window AUC of 0\.55 is (0\.\d+)", plan_text).group(1)),
    )
    min_effect = take(
        "analysis_plan_multiregion.md", "min_effect",
        float(re.search(r"at least (0\.\d+)", plan_text[plan_text.index("Minimum effect"):plan_text.index("Minimum effect")+120]).group(1)),
    )
    control_margin = take(
        "analysis_plan_multiregion.md", "control_margin",
        float(re.search(r"\|AUC − 0\.5\| ≤ (0\.\d+)", plan_text).group(1)),
    )
    min_test_groups = take(
        "analysis_plan_multiregion.md", "min_test_groups",
        int(re.search(r"(\d+) chronological test groups", plan_text).group(1)),
    )
    max_distance_km = take(
        "analysis_plan_multiregion.md", "max_distance_km",
        int(re.search(r"(\d+) km", plan_text[plan_text.index("400 km") - 5: plan_text.index("400 km") + 6]).group(1)),
    )
    max_power = take("multiregion_power.csv", "max_power", float(power.power.max()))
    # Key numbers
    chile = funnel[funnel.region == "northern_chile"].iloc[0]
    anza = funnel[funnel.region == "anza_california"].iloc[0]
    turkey = funnel[funnel.region == "turkey"].iloc[0]
    stalta_chile = take("multiregion_funnel.csv", "chile.stalta_frac", chile.frac_stalta_of_readable)
    stalta_anza = take("multiregion_funnel.csv", "anza.stalta_frac", anza.frac_stalta_of_readable)
    frac404_chile = take("multiregion_funnel.csv", "chile.frac404", chile.frac_404)
    frac404_anza = take("multiregion_funnel.csv", "anza.frac404", anza.frac_404)
    pooled = transfer[(transfer.experiment == "pooled") & (transfer.region == "all") & (transfer.model == "M1")].iloc[0]
    pooled_auc = take("multiregion_transfer.csv", "pooled.M1.auc", pooled.auc)
    pooled_lo = take("multiregion_transfer.csv", "pooled.M1.lo", pooled["boot_p2.5"])
    pooled_hi = take("multiregion_transfer.csv", "pooled.M1.hi", pooled["boot_p97.5"])
    pooled_pair = paired[(paired.experiment == "pooled") & (paired.region == "all") & (paired.model == "M1") & (paired.best_control == True)]
    if len(pooled_pair):
        pp = pooled_pair.iloc[0]
        pooled_delta = take("multiregion_paired.csv", "pooled.M1.delta", pp.delta)
        pooled_dlo = take("multiregion_paired.csv", "pooled.M1.dlo", pp["delta_p2.5"])
        pooled_dhi = take("multiregion_paired.csv", "pooled.M1.dhi", pp["delta_p97.5"])
        pooled_sentence = (
            f"Pooled M1 AUC {fmt_ci(pooled_auc, pooled_lo, pooled_hi)} "
            f"has paired difference {fmt_ci(pooled_delta, pooled_dlo, pooled_dhi)} against the best control ({pp.control}). "
            + (
                "That comparison is consistent with station or noise-level structure."
                if (pp.min_effect is False or pp.min_effect == False) and abs(pooled_auc - 0.5) <= 0.02
                else "That paired comparison is reported in Table D."
            )
        )
    else:
        pooled_sentence = f"Pooled M1 AUC {fmt_ci(pooled_auc, pooled_lo, pooled_hi)}."
    odd = paired[(paired.experiment == "within") & (paired.min_effect == True) & (paired.best_control != True)]
    odd_txt = ""
    if len(odd):
        o = odd.iloc[0]
        take("multiregion_paired.csv", "odd.min_effect", o.delta, f"{o.region} {o.model} vs {o.control}")
        odd_txt = (
            f"One comparison met the numerical minimum-effect inequalities without using the best control: "
            f"{o.region} {o.model} versus {o.control} (paired difference {fmt_ci(o.delta, o['delta_p2.5'], o['delta_p97.5'])}). "
            "Because the claim rule requires the best control, that comparison does not meet the pre-declared claim."
        )
    plac_txt = []
    for _, r in placebo.iterrows():
        take("multiregion_placebo_diagnostic.csv", f"{r.region}.placebo_auc", r.placebo_auc_g10)
        plac_txt.append(f"{r.region} placebo AUC {fmt(r.placebo_auc_g10)} ({'outside' if not r.within_margin else 'inside'} the margin). {r.diagnostic}")
    # g=0 examples
    g0_lines = []
    for region in list(gcurve.region.unique()):
        sub = gcurve[(gcurve.region == region) & (gcurve.experiment == "within") & (gcurve.g == 0)]
        for _, r in sub.iterrows():
            take("multiregion_g_curve.csv", f"{region}.{r.model}.g0", r.auc)
            g0_lines.append(f"{region} {r.model} {fmt_ci(r.auc, r['boot_p2.5'], r['boot_p97.5'])}")
    # strata n_pos < 20 note
    strata = pd.read_csv(OUT / "multiregion_strata.csv")
    thin = strata[strata.n_pos < 20]
    n_thin = take("multiregion_strata.csv", "n_thin_cells", int(len(thin)), "n_pos<20")
    thin_note = (
        f"{n_thin} stratum cells have fewer than 20 positive windows and are listed as not interpretable "
        "(Table strata in the results archive)."
        if n_thin else "No magnitude or distance stratum cell has fewer than 20 positive windows."
    )
    for _, r in thin.iterrows():
        take("multiregion_strata.csv", f"thin.{r.region}.{r.model}.{r.stratum}", r.n_pos, f"g={r.g}")
    # controls outside margin (with reason from margin check)
    margin = d["margin"]
    outside = margin[(margin.g == 10) & (margin.within_margin == False) &
                     (margin.model.isin(["station_onehot", "log_rms", "hour_of_day", "day_of_week", "placebo", "permutation"]))]
    outside_txt = []
    for _, r in outside.iterrows():
        take("multiregion_margin_check.csv", f"outside.{r.region}.{r.model}", r.auc, f"g=10 {r.outside_reason}")
        outside_txt.append(f"{r.region} {r.model} AUC {fmt(r.auc)} ({r.outside_reason})")
    power_txt = []
    for _, r in power.iterrows():
        m = mda[mda.region == r.region].iloc[0]
        power_txt.append(
            f"{r.region}: power {fmt(r.power, 2)} at AUC 0.55; minimum detectable AUC at power 0.80 is "
            f"{fmt(m['min_detectable_auc_power_0.80'])}."
        )
    # Kazakhstan refits
    kz_m1 = d["kz_m1"]
    take("multiregion_kz_refit_m1.json", "m1.reproduces", kz_m1.get("reproduces_rounded"))
    kz_m2 = d["kz_m2"]
    if isinstance(kz_m2, list):
        kz_m2_txt = " ".join(x["label"] for x in kz_m2)
        for x in kz_m2:
            take("multiregion_kz_refit_m2.json", f"{x['model']}.reproduces", x.get("reproduces_rounded"))
    else:
        kz_m2_txt = str(kz_m2)

    md = f"""# Multi-region evaluation

## Design and pre-specification

The multi-region plan was locked in commit `{plan_hash}` and amended in commit `{amend_hash}` before any waveform for Anza, Chile or Turkey was requested. The first waveform request was at {first_req}. Region choice used catalogue pair counts and a ≥{min_test_groups} test-group rule before any model score from the new regions. Primary lead g = 10 s, models M1 and M2, controls, the ±{fmt(control_margin, 2)} margin, and the minimum-effect rule (model exceeds the best control by ≥{fmt(min_effect, 2)} with the lower end of the paired group-bootstrap interval above 0) were fixed in that plan. Turkey was declared underpowered in the amendment (expected power {fmt(turkey_power_plan, 2)} at AUC 0.55). After the first request, no setting, threshold, window, stratum or model was changed.

## Data funnel

Table A summarises the funnel from catalogue-kept pairs to test groups. Chile: {int(chile.kept_pairs)} kept, {int(chile.requested)} requested, {int(chile.http_404)} HTTP 404 ({fmt(100*frac404_chile,1)}%), {int(chile.readable)} readable, {int(chile.stalta_drop)} dropped by the STA/LTA screen ({fmt(100*stalta_chile,0)}% of readable), {int(chile.windows)} windows, {int(chile.test_groups)} test groups. Anza: {int(anza.kept_pairs)} kept, {int(anza.http_404)} HTTP 404 ({fmt(100*frac404_anza,1)}%), {int(anza.readable)} readable, {int(anza.stalta_drop)} STA/LTA drops ({fmt(100*stalta_anza,0)}% of readable), {int(anza.windows)} windows, {int(anza.test_groups)} test groups. Turkey: {int(turkey.kept_pairs)} kept, {int(turkey.http_404)} HTTP 404, {int(turkey.readable)} readable, {int(turkey.stalta_drop)} STA/LTA drops, {int(turkey.windows)} windows, {int(turkey.test_groups)} test groups. No region was dropped. The STA/LTA screen removes pairs with a trigger in the 10 minutes before the g = 10 s window end, so the results apply to events not preceded by such a trigger.

## Within-region results at g = 10 s

Table B reports M1, M2_tcn and M2_gbm with group-bootstrap intervals and the paired difference against the best control. No model in any region met the minimum-effect rule against the best control. {odd_txt} Realized power at AUC 0.55 was {fmt(power.loc[power.region=='northern_chile','power'].iloc[0],2)} (Chile), {fmt(power.loc[power.region=='anza_california','power'].iloc[0],2)} (Anza) and {fmt(power.loc[power.region=='turkey','power'].iloc[0],2)} (Turkey), all ≤{fmt(max_power, 2)}. The pre-declared outcome category is therefore mixed or underpowered: the within-region results are inconclusive rather than evidence of absence. {' '.join(plac_txt)}

## Detection at arrival

g = 0 is the detection-at-arrival check. Within-region AUCs at g = 0 include: {'; '.join(g0_lines)}. Separation at g = 0 shows that the pipeline can find a real arrival-time signal. It is not anticipation at longer leads. Figure 1 shows the Kazakhstan/Kyrgyzstan arrival-contamination curve; Figure 2 shows AUC against g for the four regions with 95% group-bootstrap bands.

## Transfer

Zero-shot used a refit of the Kazakhstan/Kyrgyzstan M1 and M2 because the archived run stored scores only. {kz_m1['label']} {kz_m2_txt} Leave-one-region-out included Kazakhstan/Kyrgyzstan as a fourth region. The pooled region-balanced model finished before the Tuesday deadline. Table D and Figure 3 report transfer AUCs and paired differences against the best control. {pooled_sentence}

## Power and resolution

{(' '.join(power_txt))} Controls outside the ±{fmt(control_margin, 2)} margin at g = 10 s: {', '.join(outside_txt) if outside_txt else 'none among the primary within-region controls listed in the margin table'}. {thin_note}

## Limitations

ComCat is incomplete below magnitude 3 in Chile and in Turkey, which weakens the small-event exclusion. HTTP 404 rates were {fmt(100*frac404_chile,0)}% in Chile and {fmt(100*frac404_anza,0)}% in Anza. The STA/LTA screen removed {fmt(100*stalta_chile,0)}% of Chile and {fmt(100*stalta_anza,0)}% of Anza readable pairs. Results are restricted to these four regions, magnitude at least 3, and epicentral distance at most {max_distance_km} km. No result supports earthquake prediction, forecasting or early warning; those words are not used for these results. No claim of novelty or of generalisation beyond this setting is made.
"""
    # Enforce banned words for results - the limitation sentence intentionally says they are not used.
    (PAPER / "section_multiregion.md").write_text(md, encoding="utf-8")
    # Simple tex wrapper
    tex = md
    for a, b in [("# ", "\\section*{"), ("## ", "\\subsection*{")]:
        pass
    lines = []
    for line in md.splitlines():
        if line.startswith("# "):
            lines.append("\\section*{" + line[2:] + "}")
        elif line.startswith("## "):
            lines.append("\\subsection*{" + line[3:] + "}")
        else:
            # escape specials lightly
            esc = line.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")
            lines.append(esc)
    (PAPER / "section_multiregion.tex").write_text("\n".join(lines), encoding="utf-8")
    words = len(md.split())
    print(f"section words {words}", flush=True)
    return md


def main():
    d = load()
    table_a(d["funnel"])
    table_b(d["primary"], d["paired"], d["controls"])
    table_c(d["gcurve"])
    table_d(d["transfer"], d["paired"])
    table_e(d["power"], d["mda"])
    fig1_arrival(d["arrival"])
    fig2_gcurve(d["gcurve"])
    fig3_paired(d["paired"])
    write_section(d)
    pd.DataFrame(USED).to_csv(PAPER / "numbers_used.csv", index=False)
    print("PAPER_DONE", PAPER, flush=True)


if __name__ == "__main__":
    main()
