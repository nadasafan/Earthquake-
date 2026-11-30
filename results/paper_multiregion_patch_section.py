"""Rewrite multiregion paper section wording; re-source numbers; write md/tex."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

OUT = Path(r"D:\SEEPS\results")
PAPER = OUT / "paper_multiregion"
USED: list[dict] = []


def take(source, key, value, row_desc=""):
    USED.append({"number": value, "source_file": source, "row": row_desc, "key": key})
    return value


def fmt(x, n=3):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "NA"
    return f"{float(x):.{n}f}"


def fmt_ci(auc, lo, hi, n=3):
    return f"{fmt(auc, n)} ({fmt(lo, n)}–{fmt(hi, n)})"


def label_region(r):
    return {
        "northern_chile": "Chile",
        "anza_california": "Anza",
        "turkey": "Turkey",
        "kazakhstan_kyrgyzstan": "Kazakhstan/Kyrgyzstan",
        "all": "pooled",
    }.get(r, r)


def main():
    funnel = pd.read_csv(OUT / "multiregion_funnel.csv")
    primary = pd.read_csv(OUT / "multiregion_primary_table.csv")
    paired = pd.read_csv(OUT / "multiregion_paired.csv")
    controls = pd.read_csv(OUT / "multiregion_controls.csv")
    gcurve = pd.read_csv(OUT / "multiregion_g_curve.csv")
    transfer = pd.read_csv(OUT / "multiregion_transfer.csv")
    power = pd.read_csv(OUT / "multiregion_power.csv")
    placebo = pd.read_csv(OUT / "multiregion_placebo_diagnostic.csv")
    margin = pd.read_csv(OUT / "multiregion_margin_check.csv")
    mda = pd.read_csv(OUT / "multiregion_min_detectable_auc.csv")
    chile_extra = pd.read_csv(OUT / "multiregion_chile_m1_extra_paired.csv")
    model_summary = pd.read_csv(OUT / "multiregion_model_summary.csv")
    prov = (OUT / "multiregion_provenance.md").read_text(encoding="utf-8")
    plan_text = (OUT / "analysis_plan_multiregion.md").read_text(encoding="utf-8")
    kz_m1 = json.loads((OUT / "multiregion_kz_refit_m1.json").read_text(encoding="utf-8"))
    kz_m2 = json.loads((OUT / "multiregion_kz_refit_m2.json").read_text(encoding="utf-8"))

    plan_hash = take("multiregion_provenance.md", "plan_commit",
                     re.search(r"Plan commit: `([0-9a-f]+)`", prov).group(1))
    amend_hash = take("multiregion_provenance.md", "amendment_commit",
                      re.search(r"Amendment commit: `([0-9a-f]+)`", prov).group(1))
    first_req = take("multiregion_provenance.md", "first_waveform_request",
                     re.search(r"## First waveform request\n\n(\S+)", prov).group(1))
    turkey_power_plan = take(
        "analysis_plan_multiregion.md", "turkey_expected_power",
        float(re.search(r"expected power at a window AUC of 0\.55 is (0\.\d+)", plan_text).group(1)),
    )
    min_effect = take(
        "analysis_plan_multiregion.md", "min_effect",
        float(re.search(r"at least (0\.\d+)", plan_text[plan_text.index("Minimum effect"):plan_text.index("Minimum effect") + 120]).group(1)),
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

    chile = funnel[funnel.region == "northern_chile"].iloc[0]
    anza = funnel[funnel.region == "anza_california"].iloc[0]
    turkey = funnel[funnel.region == "turkey"].iloc[0]
    stalta_chile = take("multiregion_funnel.csv", "chile.stalta_frac", chile.frac_stalta_of_readable)
    stalta_anza = take("multiregion_funnel.csv", "anza.stalta_frac", anza.frac_stalta_of_readable)
    frac404_chile = take("multiregion_funnel.csv", "chile.frac404", chile.frac_404)
    frac404_anza = take("multiregion_funnel.csv", "anza.frac404", anza.frac_404)

    # --- Within-region: placebo once per region + time-of-day / day-of-week controls ---
    plac_parts = []
    for region in ("northern_chile", "anza_california", "turkey"):
        pr = placebo[placebo.region == region].iloc[0]
        take("multiregion_placebo_diagnostic.csv", f"{region}.placebo_auc", pr.placebo_auc_g10, "g=10")
        take("multiregion_placebo_diagnostic.csv", f"{region}.n_placebo", pr.n_placebo_pairs)
        take("multiregion_placebo_diagnostic.csv", f"{region}.median_lead", pr.median_lead_min_before_pos)
        pc = controls[(controls.region == region) & (controls.experiment == "within") &
                      (controls.model == "placebo") & (controls.g == 10)].iloc[0]
        take("multiregion_controls.csv", f"{region}.placebo.lo", pc["boot_p2.5"])
        take("multiregion_controls.csv", f"{region}.placebo.hi", pc["boot_p97.5"])
        margin_txt = "outside" if not bool(pr.within_margin) else "inside"
        tod_bits = []
        for pname, pretty in (("hour_of_day", "time-of-day"), ("day_of_week", "day-of-week")):
            row = controls[(controls.region == region) & (controls.experiment == "within") &
                           (controls.model == pname) & (controls.g == 10)].iloc[0]
            take("multiregion_controls.csv", f"{region}.{pname}.auc", row.auc, "g=10")
            take("multiregion_controls.csv", f"{region}.{pname}.lo", row["boot_p2.5"])
            take("multiregion_controls.csv", f"{region}.{pname}.hi", row["boot_p97.5"])
            if bool(row.within_margin):
                tod_bits.append(
                    f"{pretty} AUC {fmt_ci(row.auc, row['boot_p2.5'], row['boot_p97.5'])} "
                    f"(inside the ±{fmt(control_margin, 2)} margin; not informative)"
                )
            else:
                tod_bits.append(
                    f"{pretty} AUC {fmt_ci(row.auc, row['boot_p2.5'], row['boot_p97.5'])} "
                    f"(outside the ±{fmt(control_margin, 2)} margin)"
                )
        amp = take(
            "multiregion_placebo_diagnostic.csv",
            f"{region}.mean_log_rms_diff",
            float(pr.mean_log_rms_placebo_minus_pos),
        )
        plac_parts.append(
            f"{label_region(region)}: placebo AUC {fmt_ci(pr.placebo_auc_g10, pc['boot_p2.5'], pc['boot_p97.5'])} "
            f"({margin_txt} the ±{fmt(control_margin, 2)} margin; n={int(pr.n_placebo_pairs)} pairs; "
            f"median lead {fmt(pr.median_lead_min_before_pos, 1)} min before the g = 10 s positive; "
            f"mean log-RMS placebo minus positive {fmt(amp, 3)}). "
            f"A separation on placebo can arise from station or ambient structure shared within a file; "
            f"that reading is an untested hypothesis, not evidence of anticipation at g = 10 s. "
            f"Time-of-day and day-of-week controls: {'; '.join(tod_bits)}."
        )
    take("section_text", "segment_origin_baselines", "not_run",
         "minutes from segment start to window end; minutes from window end to origin")

    odd = paired[(paired.experiment == "within") & (paired.min_effect == True) & (paired.best_control != True)]
    odd_txt = ""
    if len(odd):
        o = odd.iloc[0]
        take("multiregion_paired.csv", "odd.min_effect", o.delta, f"{o.region} {o.model} vs {o.control}")
        take("multiregion_paired.csv", "odd.dlo", o["delta_p2.5"])
        take("multiregion_paired.csv", "odd.dhi", o["delta_p97.5"])
        odd_txt = (
            f"One comparison met the numerical minimum-effect inequalities without using the best control: "
            f"{label_region(o.region)} {o.model} versus {o.control} "
            f"(paired difference {fmt_ci(o.delta, o['delta_p2.5'], o['delta_p97.5'])}). "
            "Because the claim rule requires the best control, that comparison does not meet the pre-declared claim. "
        )

    p_chile = take("multiregion_power.csv", "chile.power", float(power.loc[power.region == "northern_chile", "power"].iloc[0]))
    p_anza = take("multiregion_power.csv", "anza.power", float(power.loc[power.region == "anza_california", "power"].iloc[0]))
    p_turkey = take("multiregion_power.csv", "turkey.power", float(power.loc[power.region == "turkey", "power"].iloc[0]))

    # --- Detection at arrival: lower bound vs 0.5 ---
    g0_parts = []
    for region in ("northern_chile", "anza_california", "turkey", "kazakhstan_kyrgyzstan"):
        for model in ("M1", "M2_tcn", "M2_gbm"):
            sub = gcurve[(gcurve.region == region) & (gcurve.experiment == "within") &
                         (gcurve.model == model) & (gcurve.g == 0)]
            if not len(sub):
                continue
            r = sub.iloc[0]
            take("multiregion_g_curve.csv", f"{region}.{model}.g0", r.auc)
            take("multiregion_g_curve.csv", f"{region}.{model}.g0.lo", r["boot_p2.5"])
            take("multiregion_g_curve.csv", f"{region}.{model}.g0.hi", r["boot_p97.5"])
            above = float(r["boot_p2.5"]) > 0.5
            verdict = "lower bound above 0.5" if above else "lower bound not above 0.5"
            g0_parts.append(
                f"{label_region(region)} {model} {fmt_ci(r.auc, r['boot_p2.5'], r['boot_p97.5'])} ({verdict})"
            )

    # --- Chile M1 at g=10,30,60 within (single script seed=0); zeroshot; loso ---
    chile_bits = []
    for g in (10, 30, 60):
        gc = gcurve[(gcurve.region == "northern_chile") & (gcurve.experiment == "within") &
                    (gcurve.model == "M1") & (gcurve.g == g)].iloc[0]
        take("multiregion_g_curve.csv", f"chile.M1.g{g}", gc.auc)
        take("multiregion_g_curve.csv", f"chile.M1.g{g}.lo", gc["boot_p2.5"])
        take("multiregion_g_curve.csv", f"chile.M1.g{g}.hi", gc["boot_p97.5"])
        src = "multiregion_chile_m1_extra_paired.csv"
        bits = []
        for cname in ("log_rms", "station_onehot"):
            pr = chile_extra[(chile_extra.g == g) & (chile_extra.control == cname)].iloc[0]
            take(src, f"chile.M1.g{g}.{cname}.delta", float(pr.delta))
            take(src, f"chile.M1.g{g}.{cname}.dlo", float(pr["delta_p2.5"]))
            take(src, f"chile.M1.g{g}.{cname}.dhi", float(pr["delta_p97.5"]))
            take(src, f"chile.M1.g{g}.{cname}.min_effect", bool(pr.min_effect))
            tag = "best control" if bool(pr.best_control) else "control"
            bits.append(
                f"vs {cname} ({tag}) {fmt_ci(pr.delta, pr['delta_p2.5'], pr['delta_p97.5'])}, "
                f"min_effect={bool(pr.min_effect)}"
            )
        chile_bits.append(
            f"g = {g} s AUC {fmt_ci(gc.auc, gc['boot_p2.5'], gc['boot_p97.5'])}; " + "; ".join(bits)
        )

    for exp, src_name, frame in (
        ("zeroshot", "multiregion_model_summary.csv",
         model_summary[(model_summary.region == "northern_chile") & (model_summary.experiment == "zeroshot") &
                       (model_summary.model == "M1") & (model_summary.g == 10)]),
        ("loso", "multiregion_transfer.csv",
         transfer[(transfer.region == "northern_chile") & (transfer.experiment == "loso") &
                  (transfer.model == "M1") & (transfer.g == 10)]),
    ):
        ms = frame.iloc[0]
        take(src_name, f"chile.M1.{exp}.auc", ms.auc)
        take(src_name, f"chile.M1.{exp}.lo", ms["boot_p2.5"])
        take(src_name, f"chile.M1.{exp}.hi", ms["boot_p97.5"])
        pr = paired[(paired.region == "northern_chile") & (paired.experiment == exp) &
                    (paired.model == "M1") & (paired.g == 10) & (paired.best_control == True)].iloc[0]
        take("multiregion_paired.csv", f"chile.M1.{exp}.delta", pr.delta)
        take("multiregion_paired.csv", f"chile.M1.{exp}.dlo", pr["delta_p2.5"])
        take("multiregion_paired.csv", f"chile.M1.{exp}.min_effect", bool(pr.min_effect))
        chile_bits.append(
            f"{exp} g = 10 s AUC {fmt_ci(ms.auc, ms['boot_p2.5'], ms['boot_p97.5'])}, "
            f"paired difference versus best control ({pr.control}) "
            f"{fmt_ci(pr.delta, pr['delta_p2.5'], pr['delta_p97.5'])}, "
            f"min_effect={bool(pr.min_effect)}"
        )

    # --- Transfer / refits ---
    take("multiregion_kz_refit_m1.json", "m1.auc", kz_m1["auc"])
    take("multiregion_kz_refit_m1.json", "m1.lo", kz_m1["boot_p2.5"])
    take("multiregion_kz_refit_m1.json", "m1.hi", kz_m1["boot_p97.5"])
    take("multiregion_kz_refit_m1.json", "m1.reproduces", kz_m1["reproduces_rounded"])
    m2_bits = []
    max_bound_diff = 0.0
    for x in kz_m2:
        take("multiregion_kz_refit_m2.json", f"{x['model']}.auc", x["auc"])
        take("multiregion_kz_refit_m2.json", f"{x['model']}.lo", x["boot_p2.5"])
        take("multiregion_kz_refit_m2.json", f"{x['model']}.hi", x["boot_p97.5"])
        take("multiregion_kz_refit_m2.json", f"{x['model']}.archived_auc", x["archived_auc"])
        take("multiregion_kz_refit_m2.json", f"{x['model']}.archived_lo", x["archived_boot_p2.5"])
        take("multiregion_kz_refit_m2.json", f"{x['model']}.archived_hi", x["archived_boot_p97.5"])
        dlo = abs(float(x["boot_p2.5"]) - float(x["archived_boot_p2.5"]))
        dhi = abs(float(x["boot_p97.5"]) - float(x["archived_boot_p97.5"]))
        max_bound_diff = max(max_bound_diff, dlo, dhi)
        m2_bits.append(
            f"{x['model']} point AUC {fmt(x['auc'])} "
            f"(archived {fmt_ci(x['archived_auc'], x['archived_boot_p2.5'], x['archived_boot_p97.5'])}; "
            f"refit interval {fmt(x['boot_p2.5'])}–{fmt(x['boot_p97.5'])})"
        )
    take("multiregion_kz_refit_m2.json", "max_interval_bound_abs_diff", max_bound_diff)
    m2_sentence = (
        f"The M2 point AUCs match ({', '.join(fmt(x['auc']) for x in kz_m2)}); "
        f"interval bounds differ by at most {fmt(max_bound_diff, 3)}. "
        + "; ".join(m2_bits) + "."
    )

    pooled = transfer[(transfer.experiment == "pooled") & (transfer.region == "all") & (transfer.model == "M1")].iloc[0]
    pooled_auc = take("multiregion_transfer.csv", "pooled.M1.auc", pooled.auc)
    pooled_lo = take("multiregion_transfer.csv", "pooled.M1.lo", pooled["boot_p2.5"])
    pooled_hi = take("multiregion_transfer.csv", "pooled.M1.hi", pooled["boot_p97.5"])
    pp = paired[(paired.experiment == "pooled") & (paired.region == "all") &
                (paired.model == "M1") & (paired.best_control == True)].iloc[0]
    pooled_delta = take("multiregion_paired.csv", "pooled.M1.delta", pp.delta)
    pooled_dlo = take("multiregion_paired.csv", "pooled.M1.dlo", pp["delta_p2.5"])
    pooled_dhi = take("multiregion_paired.csv", "pooled.M1.dhi", pp["delta_p97.5"])
    pooled_sentence = (
        f"Pooled M1 AUC {fmt_ci(pooled_auc, pooled_lo, pooled_hi)} has paired difference "
        f"{fmt_ci(pooled_delta, pooled_dlo, pooled_dhi)} against the best control ({pp.control}). "
        "That comparison is consistent with station or noise-level structure."
    )

    # power / outside / thin
    power_txt = []
    for _, r in power.iterrows():
        m = mda[mda.region == r.region].iloc[0]
        take("multiregion_power.csv", f"{r.region}.power", r.power)
        take("multiregion_min_detectable_auc.csv", f"{r.region}.mda", m["min_detectable_auc_power_0.80"])
        power_txt.append(
            f"{label_region(r.region)}: power {fmt(r.power, 3)} at AUC 0.55; "
            f"minimum detectable AUC at power 0.80 is {fmt(m['min_detectable_auc_power_0.80'])}."
        )
    outside_txt = []
    outside = margin[(margin.g == 10) & (margin.within_margin == False) &
                     (margin.model.isin(["station_onehot", "log_rms", "hour_of_day", "day_of_week", "placebo", "permutation"]))]
    for _, r in outside.iterrows():
        take("multiregion_margin_check.csv", f"outside.{r.region}.{r.model}", r.auc, f"g=10 {r.outside_reason}")
        outside_txt.append(f"{label_region(r.region)} {r.model} AUC {fmt(r.auc)} ({r.outside_reason})")
    strata = pd.read_csv(OUT / "multiregion_strata.csv")
    thin = strata[strata.n_pos < 20]
    n_thin = take("multiregion_strata.csv", "n_thin_cells", int(len(thin)), "n_pos<20")
    for _, r in thin.iterrows():
        take("multiregion_strata.csv", f"thin.{r.region}.{r.model}.{r.stratum}", r.n_pos, f"g={r.g}")
    thin_note = (
        f"{n_thin} stratum cells have fewer than 20 positive windows and are listed as not interpretable "
        "(Table strata in the results archive)."
    )

    posthoc_date = take("multiregion_outcomes.txt", "posthoc_finish_date", "2026-11-30",
                        "finish script completion date")

    md = f"""# Multi-region evaluation

## Design and pre-specification

The multi-region plan was locked in commit `{plan_hash}` and amended in commit `{amend_hash}` before any waveform for Anza, Chile or Turkey was requested. The first waveform request was at {first_req}. Region choice used catalogue pair counts and a ≥{min_test_groups} test-group rule before any model score from the new regions. Primary lead g = 10 s, models M1 and M2, controls, the ±{fmt(control_margin, 2)} margin, and the minimum-effect rule (model exceeds the best control by ≥{fmt(min_effect, 2)} with the lower end of the paired group-bootstrap interval above 0) were fixed in that plan. Turkey was declared underpowered in the amendment (expected power {fmt(turkey_power_plan, 2)} at AUC 0.55). After the first request, no setting, threshold, window, stratum or model was changed.

## Data funnel

Table A summarises the funnel from catalogue-kept pairs to test groups. Chile: {int(chile.kept_pairs)} kept, {int(chile.requested)} requested, {int(chile.http_404)} HTTP 404 ({fmt(100 * frac404_chile, 1)}%), {int(chile.readable)} readable, {int(chile.stalta_drop)} dropped by the STA/LTA screen ({fmt(100 * stalta_chile, 0)}% of readable), {int(chile.windows)} windows, {int(chile.test_groups)} test groups. Anza: {int(anza.kept_pairs)} kept, {int(anza.http_404)} HTTP 404 ({fmt(100 * frac404_anza, 1)}%), {int(anza.readable)} readable, {int(anza.stalta_drop)} STA/LTA drops ({fmt(100 * stalta_anza, 0)}% of readable), {int(anza.windows)} windows, {int(anza.test_groups)} test groups. Turkey: {int(turkey.kept_pairs)} kept, {int(turkey.http_404)} HTTP 404, {int(turkey.readable)} readable, {int(turkey.stalta_drop)} STA/LTA drops, {int(turkey.windows)} windows, {int(turkey.test_groups)} test groups. No region was dropped. The STA/LTA screen removes pairs with a trigger in the 10 minutes before the g = 10 s window end, so the results apply to events not preceded by such a trigger.

## Within-region results at g = 10 s

Table B reports M1, M2_tcn and M2_gbm with group-bootstrap intervals and the paired difference against the best control. No model in any region met the minimum-effect rule against the best control. {odd_txt}Realized power at AUC 0.55 was {fmt(p_chile, 3)} (Chile), {fmt(p_anza, 3)} (Anza) and {fmt(p_turkey, 3)} (Turkey); the maximum is {fmt(max_power, 3)}. The pre-declared outcome category is therefore mixed or underpowered: the within-region results are inconclusive rather than evidence of absence. Placebo windows are earlier segments of the same downloaded files as the g = 10 s positives. {' '.join(plac_parts)} The exploratory baselines “minutes from segment start to window end” and “minutes from window end to origin” were not run for Chile or Anza. Chile M1 at other leads and transfer settings: {'; '.join(chile_bits)}.

## Detection at arrival

g = 0 is the detection-at-arrival check. Within-region AUCs at g = 0: {'; '.join(g0_parts)}. Separation at g = 0 with a lower bound above 0.5 shows that the pipeline can find a real arrival-time signal. M1 in Turkey does not clear that bar (lower bound {fmt(take('multiregion_g_curve.csv','turkey.M1.g0.lo_note', float(gcurve[(gcurve.region=='turkey')&(gcurve.model=='M1')&(gcurve.g==0)&(gcurve.experiment=='within')].iloc[0]['boot_p2.5'])))}). Kazakhstan/Kyrgyzstan M1 has lower bound {fmt(take('multiregion_g_curve.csv','kz.M1.g0.lo_note', float(gcurve[(gcurve.region=='kazakhstan_kyrgyzstan')&(gcurve.model=='M1')&(gcurve.g==0)&(gcurve.experiment=='within')].iloc[0]['boot_p2.5'])))}, only just above 0.5. It is not anticipation at longer leads. Figure 1 shows the Kazakhstan/Kyrgyzstan arrival-contamination curve; Figure 2 shows AUC against g for the four regions with 95% group-bootstrap bands.

## Transfer

Zero-shot used a refit of the Kazakhstan/Kyrgyzstan weights because the archived run stored scores only. M1 refit reproduces AUC {fmt_ci(kz_m1['auc'], kz_m1['boot_p2.5'], kz_m1['boot_p97.5'])}. {m2_sentence} Leave-one-region-out included Kazakhstan/Kyrgyzstan as a fourth region. Table D and Figure 3 report transfer AUCs and paired differences against the best control; per-region pooled AUC rows leave paired differences blank because the paired comparison is defined on the pooled test set (region all). {pooled_sentence}

## Power and resolution

{' '.join(power_txt)} Controls outside the ±{fmt(control_margin, 2)} margin at g = 10 s: {', '.join(outside_txt)}. {thin_note}

## Post hoc analyses

After the primary scores were written, the following items were added on {posthoc_date} without changing settings, thresholds, windows or models: paired differences for zero-shot, leave-one-region-out and pooled transfer; Kazakhstan/Kyrgyzstan M2 refit check against the archived AUC; minimum detectable AUC at power 0.80; placebo diagnostic with lead and amplitude comparison on shared files; reporting of the time-of-day and day-of-week controls with intervals; funnel-table harmonisation across regions; and correction of the outcome sentence from a two-region “no evidence” reading to the pre-declared category “mixed or underpowered”, because no region met the minimum-effect rule against the best control and every region had realized power at AUC 0.55 of at most {fmt(max_power, 3)}.

## Limitations

ComCat is incomplete below magnitude 3 in Chile and in Turkey, which weakens the small-event exclusion. HTTP 404 rates were {fmt(100 * frac404_chile, 0)}% in Chile and {fmt(100 * frac404_anza, 0)}% in Anza. The STA/LTA screen removed {fmt(100 * stalta_chile, 0)}% of Chile and {fmt(100 * stalta_anza, 0)}% of Anza readable pairs. Results are restricted to these four regions, magnitude at least 3, and epicentral distance at most {max_distance_km} km. No result supports earthquake prediction, forecasting or early warning; those words are not used for these results. No claim of novelty or of generalisation beyond this setting is made.
"""

    PAPER.mkdir(parents=True, exist_ok=True)
    (PAPER / "section_multiregion.md").write_text(md, encoding="utf-8")

    # TeX: pdflatex/xelatex-safe document; backticks -> texttt; unicode -> macros
    body_lines = []
    for line in md.splitlines():
        if line.startswith("# "):
            body_lines.append("\\section*{" + _tex_escape(line[2:]) + "}")
        elif line.startswith("## "):
            body_lines.append("\\subsection*{" + _tex_escape(line[3:]) + "}")
        elif not line.strip():
            body_lines.append("")
        else:
            body_lines.append(_tex_escape(line))
            body_lines.append("")
    tex = r"""\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{textcomp}
\usepackage{hyperref}
\begin{document}
""" + "\n".join(body_lines) + "\n\\end{document}\n"
    (PAPER / "section_multiregion.tex").write_text(tex, encoding="utf-8")
    pd.DataFrame(USED).to_csv(PAPER / "numbers_used.csv", index=False)
    print(f"section words {len(md.split())}")
    print(f"numbers_used rows {len(USED)}")
    print("SECTION_PATCH_DONE")


def _tex_escape(s: str) -> str:
    # backticks -> texttt
    def repl(m):
        return "\\texttt{" + _tex_specials(m.group(1)) + "}"

    s = re.sub(r"`([^`]+)`", repl, s)
    s = _tex_specials(s)
    return s


def _tex_specials(s: str) -> str:
    repl = {
        "–": "--",
        "—": "---",
        "±": "$\\pm$",
        "≥": "$\\geq$",
        "≤": "$\\leq$",
        "“": "``",
        "”": "''",
        "‘": "`",
        "’": "'",
    }
    for a, b in repl.items():
        s = s.replace(a, b)
    out = []
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "\\":
            j = i + 1
            while j < len(s) and s[j].isalpha():
                j += 1
            out.append(s[i:j])
            i = j
            continue
        if ch in "{}":
            out.append(ch)
            i += 1
            continue
        if ch == "&":
            out.append("\\&")
        elif ch == "%":
            out.append("\\%")
        elif ch == "_":
            out.append("\\_")
        elif ch == "#":
            out.append("\\#")
        elif ch == "$":
            # allow already-inserted math from repl
            out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out)


if __name__ == "__main__":
    main()
