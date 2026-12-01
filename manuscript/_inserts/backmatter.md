## Code and data availability

**Data availability.** Waveforms are public from the IRIS Data Management Center (networks KC, KR and QZ in Kazakhstan and Kyrgyzstan; C1 in northern Chile; AZ in southern California; KO in Turkey) through the data-selection service. Event catalogues are public from EMSC and USGS ComCat. Derived window tables, the cluster table (Supplementary Table S1) and the event table (Supplementary Table S2) are in the Zenodo archive. Raw waveforms are not redistributed; the archive contains a fetch script and a manifest of request parameters and checksums.

**Code availability.** The code, the analysis plans (commits ecdfb4d, e4b5cf5, 17d4052 and 76685bb), the results manifest and the notebook that regenerates every table and figure are deposited at Zenodo: ⟦DOI to be inserted after the release; leave this marker until I give you the DOI⟧. Source repository: ⟦URL of the repository used for this work — `git remote -v` returned no remote⟧. Release tag: manuscript-v3-supervisor.

## Acknowledgements

Waveform data were obtained from the IRIS Data Management Center and the network operators of KC, KR, QZ, C1, AZ and KO. ⟦AUTHOR TO CONFIRM: the original acknowledgement of the host institution’s computing facility applies to this work.⟧

## Funding

This research received no external funding.

## Author contributions

⟦AUTHORS TO CONFIRM roles⟧ Draft from the original manuscript, with the placeholders replaced by name and with “supplied the seismic dataset” removed until the authors confirm it: Nada Safan conceived the research idea, designed the study, developed and implemented the proposed framework, conducted all numerical experiments, analyzed the results, and prepared the original manuscript draft. Gamal F. El-Hady contributed to the research methodology, provided technical guidance, and reviewed the experimental analysis. Hamdy M. Mousa provided domain expertise in seismology and contributed to the interpretation of the results. All authors reviewed, revised, and approved the final version of the manuscript.

## Competing interests

The authors declare no competing interests. ⟦AUTHORS TO CONFIRM⟧

## Use of AI tools

⟦Draft for the authors to confirm or edit; do not delete the marker: "AI-assisted tools were used for code development and for language editing. The authors designed the study, checked every result against the output files, and take responsibility for the content." — follow the journal's AI policy; the authors decide the final wording.⟧

## Figure legends

**Fig. 1** Class separation as a function of the lead before the predicted P arrival (Kazakhstan/Kyrgyzstan, station-matched test). ROC-AUC of three models (raw 120-sample TCN, gradient-boosted features, z-scored 3,000-sample TCN) against the lead g between the window end and the predicted first P arrival, with 95% group-bootstrap intervals (165 test groups, 46,890 windows, 522 positives). The grey band is the ±0.02 margin around 0.5. For g < 0 the window contains the arrival. Contamination extends to about 2–5 s; from g = 5 s all models are inside the margin. g = 10 s is the primary lead. Data: `results/phase3b_arrival_curve.csv`; script `scripts/fig1_arrival.py`.

**Fig. 2** ROC-AUC against lead in four regions (Kazakhstan/Kyrgyzstan, Chile, Anza, Turkey) for M1, M2 (TCN) and M2 (gradient boosting), with 95% group-bootstrap intervals. The grey band is the ±0.02 margin. Test groups: Kazakhstan/Kyrgyzstan 165, Chile 96, Anza 44, Turkey 82 (Table 6 for the three new regions). Placebo and permutation levels are not drawn, because they are not in the lead-curve file. Data: `results/multiregion_g_curve.csv`; script `scripts/fig2_auc_lead.py`.

**Fig. 3** Paired difference in AUC from the best control (with 95% group-bootstrap interval) for zero-shot, leave-one-region-out and pooled transfer. The dotted line is the pre-specified minimum effect (0.03); the solid line is zero. Data: `results/multiregion_paired.csv`; script `scripts/fig3_transfer.py`.
