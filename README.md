# SEEPS — Self-Evolving Earthquake Perception System

Reproducibility code for the manuscript:

> **SEEPS: a self-evolving earthquake perception system integrating residual dilated temporal convolutional networks, causal reasoning, and reinforcement-based continual learning.**

SEEPS is a modular framework for short-term earthquake perception that combines:

- a **residual dilated temporal convolutional network (TCN)** with squeeze-and-excitation attention,
- a **hybrid encoder** fusing learned and statistical waveform features,
- a **reinforcement-learning alert policy** regularised by **elastic weight consolidation (EWC)** for continual adaptation, and
- a **structural-causal interpretability** module.

All experiments run on continuous vertical-component (HHZ) waveform recordings sampled at 100 Hz from the Almaty regional seismic network (2023–2024).

---

## Repository contents

| File | Description |
|------|-------------|
| `Earthquake_complete_SEEPS.ipynb` | End-to-end notebook: feature extraction, training, and all reported experiments. |
| `requirements.txt` | Python dependencies. |
| `README.md` | This file. |

---

## Data layout

The notebook expects a data folder (set by `DATA_DIR` in the configuration cell) containing:

```
DATA_DIR/
├── train/                 # Mini-SEED (.mseed) waveform files
└── train_events.csv       # columns: file, event_index
```

- On **Google Colab**, `DATA_DIR` defaults to `"/content/drive/MyDrive/Data"` after mounting Google Drive.
- **Locally**, it falls back to `./data`, or to the path in the `SEEPS_DATA_DIR` environment variable.

The 935 manually verified analysis windows used in the paper are available from the corresponding author on reasonable request, subject to the data-sharing policy of the Institute of Seismology of the Republic of Kazakhstan.

---

## How to run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Open `Earthquake_complete_SEEPS.ipynb` (Jupyter or Google Colab).
3. Set `DATA_DIR` in the **Configuration** cell to point at your data folder.
4. Run the cells in order.

---

## Key experiments and reported results

The headline numbers in the manuscript are produced by the clearly-labelled cells near the end of the notebook. All are computed under a strict **leakage-free temporal split** (train on the past, test on a disjoint future of 8,640 windows).

| Experiment | Reported result |
|------------|-----------------|
| **Temporal generalisation** | accuracy **0.954**, pre-quake F1 **0.966**, ROC-AUC **0.967** (confusion matrix 2,668 / 276 / 122 / 5,574) |
| **Deep-learning backbone comparison** | 1D-CNN F1 0.508 · BiLSTM 0.840 · Transformer 0.819 · SEEPS-TCN 0.808 (identical 15 k subset, same future test set) |
| **EWC continual learning** | forgetting of the old period: naive **0.190** vs EWC **0.006** F1 → EWC reduces forgetting by **0.185** F1 |
| **RL alert policy** | operational cost ↓ **20.0%** (1,870 → 1,496); false alarms ↓ **57.5%** (650 → 276) at constant detection (10:1 miss-to-false-alarm cost) |
| **Structural-causal attribution (v2)** | predictive signal **localised** to the pre-onset interval; strongest segment z = **2.63**, p = **0.035**; top-3 segments carry **66.2%** of causal effect |

> A fixed random seed is set for the reported temporal-generalisation cell. An earlier, unseeded run is retained above it for transparency and is **not** the reported result.

### Generated figures
Running the experiment cells writes the evaluation figures used in the paper to `DATA_DIR`:
`fig_roc.png`, `fig_pr.png`, `fig_confusion.png`, `fig_calibration.png`, `fig_rl_policy.png`, `fig_scm_attribution_v2.png`.

---

## Notes on scope

The StationGNN component models multi-station coupling and therefore requires genuinely multi-station data; on the single-station dataset used here it reduces to the identity and is retained as a proposed extension, not an empirically validated result. This is stated explicitly in the manuscript.

---

## Citation

If you use this code, please cite the manuscript (full reference to be added upon publication).

## License

Released under the MIT License (see `LICENSE`).
