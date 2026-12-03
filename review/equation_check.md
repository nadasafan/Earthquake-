# Equation check

Source: `manuscript/manuscript_v4_9.md`, subsection "Formal definitions", lines 620–690. Each row is one displayed equation, including (5) and (7), which are stated in the sentence rather than in a display. A library routine is cited only where its source was read. Nothing here is filled from an unstated default.

| Eq | Verdict | Implementing expression |
|---|---|---|
| (1) | MISMATCH | `classic_sta_lta` / `trigger_onset`; squares, onset at `>= 1.5`, past samples only |
| (2) | MISMATCH | `s <= ev <= s + WINDOW + HORIZON` (closed on the right) |
| (3) | MATCH | `rms_amp > quantile(0.90)` |
| (4) | MATCH | window of 3,000 samples starting at `t_P - g - 30 s` |
| (5) | MATCH | `t_ref = min(t_P) - 10 s`; every station window ends there |
| (6) | MATCH | `roc_auc_score` (trapezoidal ROC area) |
| (7) | MATCH | mean of the five seed scores, then AUC |
| (8) | MATCH | `AUC_m - AUC_c`, margin `0.02`, credit `delta >= 0.03` and lower bound `> 0` |
| (9) | MATCH | `c * fn + fp`. The Bayes sentence after the display does not match; see below |
| (10) | MISMATCH | MSE, no `1/2` on the EWC term, dueling mean, double-Q; target is multiplied by `(1 - done)` |
| (11) | MATCH | `lam * sum F (theta - star)^2`, no `1/2`; forgetting is AUC after the task minus AUC after stage C |
| (12) | MISMATCH | least-squares scale is `1/(2n)`; diagonal is fixed at 0; `h` is an 8-term truncation |
| (13) | MISMATCH | cross-fit by cluster, but the slope includes an intercept |
| (14) | MISMATCH | symmetric normalisation matches; the layer is a residual, not `sigma(A-hat H W)` |
| (15) | MATCH | `p_gate * tpr` |
| (16) | MISMATCH | amplitude is `SNR` times the window RMS; the delay is not epicentral distance over velocity |

## (1) MISMATCH

Calls: `results/phase1e_controls.py` line 263, `results/phase3b_build.py` lines 32 and 369–370, `results/components/G/run_g.py` lines 19 and 34–35, and `Earthquake__ORIGINAL.ipynb` (`nsta = 500`, `nlta = 10000`, `trigger_on = 1.5`, `trigger_off = 0.5`).

The characteristic function that `classic_sta_lta` implements is the Python reference in the same module, `classic_sta_lta_py` (`obspy/signal/trigger.py` lines 215–234). It averages squares, not absolute values, over the current sample and the preceding samples only:

```215:227:C:\Users\CM\AppData\Local\Programs\Python\Python313\Lib\site-packages\obspy\signal\trigger.py
    sta = np.cumsum(a ** 2, dtype=np.float64)
    lta = sta.copy()
    sta[nsta:] = sta[nsta:] - sta[:-nsta]
    sta /= nsta
    lta[nlta:] = lta[nlta:] - lta[:-nlta]
    lta /= nlta
    sta[:nlta - 1] = 0
```

The window is causal. `sta[:nlta - 1] = 0`, so the ratio is 0 until 10,000 samples are available. The manuscript formula does not say that.

The onset test is `charfct >= thres1`, and the off state is the complement of `charfct >= thres2` (`obspy/signal/trigger.py` lines 402–403: `ind1 = np.where(charfct >= thres1)[0]` and `ind2 = np.where(charfct >= thres2)[0]`). With the project thresholds this is on at `R >= 1.5` and still on while `R >= 0.5`. The display says on at `R(t) > 1.5` and off when `R(t) < 0.5`. The off inequality matches. The on inequality does not.

Corrected display:

```latex
R(t)=\frac{\frac{1}{N_s}\sum_{k=0}^{N_s-1}x(t-k)^{2}}{\frac{1}{N_l}\sum_{k=0}^{N_l-1}x(t-k)^{2}},\qquad N_s=500,\; N_l=10{,}000,
```

with `R(t)=0` for `t<N_l-1`, an onset at the first `t` with `R(t)\ge 1.5`, and the trigger kept while `R(t)\ge 0.5`.

## (2) MISMATCH

`results/phase1e_controls.py` lines 41 and 269–271:

```271:271:results/phase1e_controls.py
            positive = has and (s <= ev <= s + WINDOW + HORIZON)
```

`WINDOW = 3000`, `HORIZON = 12000`, and `s` advances by `SR = 100` samples. At 100 Hz the right-hand bound is 150 s, and the comparison is `<=`, so the sample at exactly `t_w + 150 s` is positive. Equation (2) is half-open on the right (`t_on < t_w + 150 s`).

Corrected display:

```latex
y_w=\mathbb{1}\left[t_w\le t_{\mathrm{on}}\le t_w+150\ \mathrm{s}\right].
```

## (3) MATCH

The comparison is strict `>`. The threshold is the 0.90 quantile of clip `rms_amp`:

- `Earthquake__ORIGINAL.ipynb`: `threshold = df['rms_amp'].quantile(0.90)` and `1 if x > RMS_THRESHOLD else 0`, with `RMS_THRESHOLD = 44392.19`.
- `results/phase0_local_audit.py` lines 175–178: `lab["rms_amp"].quantile(0.90)` and `lab["rms_amp"] > 44392.19`.
- `results/phase0_finish.py` line 206: `lab["rms_amp"].quantile(0.90)`.
- `results/components/G/run_g.py` lines 20–21 and 123: stored thresholds `44392.192` and `45351.846`, tested with `lab.rms_amp > thr`.

The root-mean-square is `np.sqrt(np.mean(signal ** 2))` in the notebook and `np.sqrt(np.mean(np.square(w)))` in `results/phase1e_controls.py` line 282, which is the display. The station-matched onset test is an onset in `[t_start, t_start+30 s)` (`results/components/G/run_g.py` lines 66–69 and 115–117). On a clip row, `pass_stalta` is "the file has any onset" (line 100), and the row is the whole clip.

## (4) MATCH

`results/phase3b_build.py` lines 356–362 and 436–437. For lead `g`, `t_start = t_p - (g + 30 s)` and the cut is `tr.data[i0:i0 + 30*SR]` with `SR = 100`. The 3,000 samples start at `t_P - g - 30 s` and run up to, but not including, the sample at `t_P - g`. The end of the window is `t_P - g`, not the start.

## (5) MATCH

`results/components/GNN/build_aligned.py` lines 26 and 138–139:

```138:139:results/components/GNN/build_aligned.py
        t_ref = part.t_p.min() - pd.Timedelta(seconds=G_SECONDS)
        t_pos = t_ref - pd.Timedelta(seconds=30)
```

`G_SECONDS = 10`. The positive cut starts at `t_ref - 30 s`, so it ends at `t_ref`. `t_ref` is the earliest predicted P among the event's pair rows, minus 10 s.

## (6) MATCH

The repository does not write the indicator sum. It calls `sklearn.metrics.roc_auc_score` (`results/phase1e_controls.py` lines 48–54; the same call is used by `results/phase3b_train.py`). That function integrates the ROC curve with the trapezoidal rule (`sklearn/metrics/_ranking.py`, `auc`, `area = direction * trapezoid(y, x)`). For a binary label this is the probability in (6), and a tie is the diagonal step of that curve, which is the half-credit term.

## (7) MATCH

`results/phase3b_train.py` lines 52 and 770–774. `SEEDS = (0, 1, 2, 3, 4)`. The reported AUC is `boot_auc(y, S.mean(axis=0), groups)`, the AUC of the mean score. `auc_mean` on the next line is the mean of the five per-seed AUCs and is stored separately.

## (8) MATCH

Paired difference, same resampled groups, `results/multiregion_train.py` lines 782–800:

```786:797:results/multiregion_train.py
    point = point_a - point_b
    ...
        draws.append(da - db)
```

The percentile interval is `np.percentile(draws, [2.5, 97.5])` (line 799).

Margin: line 39 `MARGIN = 0.02`, line 908 `abs(point - 0.5) <= MARGIN`.

Credit: line 950 `delta[0] >= 0.03 and delta[1] > 0`, where `delta[1]` is the 2.5 percentile. The same two numbers are used for the graph decision at `results/components/GNN/run_gnn_v2.py` line 145: `mean >= 0.03 and lo > 0`.

## (9) MATCH

`results/components/R/run_r.py` lines 45–54:

```53:54:results/components/R/run_r.py
def cost_of(fp, fn, c):
    return float(c * fn + fp)
```

`fp` and `fn` are counts (`window_counts`, lines 45–49). This is `FP + c*FN`.

The sentence after the display does not match the code. It says policy P3 alerts when the calibrated probability satisfies `p > 1/(1+c)`. `results/components/R/run_r2.py` lines 89–92 set `t3 = c / (1.0 + c)` and alert when `iso.predict(p_te) >= t3`. For `c = 10` the code threshold is `10/11`, not `1/11`, and the comparison is `>=`.

Corrected sentence, not a replacement of (9):

```latex
\hat p \ge \frac{c}{1+c}.
```

## (10) MISMATCH

Checked against `results/components/ddqn.py` and the run that scores the reported policies, `results/components/R/run_r2.py`.

- Reward matches. `run_r2.py` lines 146–147: false alarm `(action == 1) & (y == 0)` gets `-1.0`; miss `(action == 0) & (y == 1)` gets `-c_fn`; every other case stays 0. The same rule is `reward` in `ddqn.py` lines 66–72.
- Dueling aggregation matches. `ddqn.py` line 23: `value + advantage - advantage.mean(dim=-1, keepdim=True)`, which is subtraction of the mean over the two actions.
- Double-Q action selection matches. `run_r2.py` lines 164–166: the next action is `argmax` of the online net, and the value is taken from the target net.
- The temporal-difference loss is the mean square, not Huber. Line 167: `(q - backup).pow(2).mean()`.
- The EWC term has no factor `1/2`. Lines 168–172: `loss = loss + lam * pen` with `pen = sum fisher[name] * (param - star[name]).pow(2)`. `q_fisher` (lines 245–251) is the mean of those squared gradients. The Fisher is computed on the earlier half of the clusters (`early_mask`, lines 190–199, cut at `len(order) // 2`).

The target differs from the display. Line 166:

```166:166:results/components/R/run_r2.py
                backup = rt + gamma * (1.0 - dt) * nxt_q
```

`dt` is 1 on the last window of an event and 0 otherwise (lines 149–150). The display adds `gamma * Q` on every transition.

Corrected display:

```latex
y=r+\gamma(1-d)\,Q_{\theta^{-}}\!\left(s',\arg\max_{a'}Q_{\theta}(s',a')\right),\qquad
\mathcal L(\theta)=\mathbb{E}\left[\big(Q_{\theta}(s,a)-y\big)^{2}\right]+\lambda\sum_{i}F_{i}\left(\theta_{i}-\theta^{*}_{i}\right)^{2}.
```

`Q(s,a)=V(s)+A(s,a)-\frac{1}{|\mathcal A|}\sum_{a'}A(s,a')` matches the code and is unchanged. The square is a mean square; there is no Huber loss and no `1/2` on the penalty.

## (11) MATCH

`results/components/CL/run_cl.py` lines 89–94:

```89:94:results/components/CL/run_cl.py
            loss = crit(net(xt), yt)
            if fisher is not None and lam:
                penalty = torch.zeros(())
                for name, param in net.named_parameters():
                    penalty = penalty + (fisher[name] * (param - star[name]).pow(2)).sum()
                loss = loss + lam * penalty
```

`L_new` is `CrossEntropyLoss`. The penalty is `lambda` times the sum of `F_i (theta_i - theta*_i)^2`. There is no `1/2`. `F_i` is the mean squared gradient of that cross-entropy on up to 2,048 windows (`FISHER_WINDOWS = 2048`, lines 49–68).

Forgetting of task A, lines 309–316:

```311:316:results/components/CL/run_cl.py
        for task, stage in (("A", "A"), ("B", "B")):
            after = cell(matrix, method, stage, task)
            final = cell(matrix, method, "C", task)
            ...
            forget.append(after - final)
```

For task A this is the AUC on A after stage A minus the AUC on A after stage C. Stage C is the last task. The same subtraction is also stored for task B. The AUC in the matrix is the bootstrap point of the seed-averaged score (`cell`, lines 301–303).

## (12) MISMATCH

`results/components/scm.py` lines 11–20 and 43–50.

The least-squares scale matches `1/(2n)`. With `xtx = X.T @ X / n` and `resid = (I-W)^T xtx (I-W)`, `trace(resid) = (1/n) ||X-XW||_F^2`, so `0.5 * trace(resid) = (1/(2n)) ||X-XW||_F^2`.

The other three pieces differ.

- The diagonal is not a free penalised entry. `_unpack` (lines 29–32) writes zeros on the diagonal and the optimiser never sees those entries (`_pack` drops them, lines 23–26).
- The penalty that is summed is `np.sum(np.sqrt(w * w + 1e-8))` over the whole matrix, including those fixed zeros. A zero diagonal adds `d * sqrt(1e-8)` and nothing that depends on a diagonal parameter.
- `acyclicity` (lines 11–20) is the power series of `tr(exp(W o W)) - d` through `k = 8` (`for k in range(1, 9)`), not the matrix exponential. The return value is not constrained to zero: the objective adds `0.5 * rho * h^2 + alpha * h` (line 50).

Corrected objective, with `W_{ii}=0` fixed:

```latex
\min_{W}\ \frac{1}{2n}\lVert X-XW\rVert_{F}^{2}+\lambda_{1}\sum_{ij}\sqrt{W_{ij}^{2}+10^{-8}}+\alpha\,h(W)+\frac{\rho}{2}h(W)^{2},
```

```latex
h(W)=\operatorname{tr}\!\left(\sum_{k=0}^{8}\frac{(W\circ W)^{k}}{k!}\right)-d.
```

## (13) MISMATCH

`results/components/SC/run_sc.py` lines 313–332 and 356–369.

Folds are clusters. `ids = pd.unique(clusters)` is split into five contiguous blocks with `np.array_split(ids, 5)`. For each block the fit uses the other blocks. In the clip call the cluster id is `event_id`; in the station-matched call it is `group_id` (lines 374–379).

The nuisance models are `sklearn.linear_model.LinearRegression` with its default `fit_intercept=True` (`sklearn/linear_model/_base.py` line 590). The columns are one indicator per station and then `log_rms` (`run_sc.py` lines 314–319). `reg_y` predicts the label and `reg_s` predicts the score.

The coefficient is not the ratio in (13). Line 332 (and line 369) is

```332:332:results/components/SC/run_sc.py
    dml = float(LinearRegression().fit(sy.reshape(-1, 1), ss).coef_[0])
```

With the default intercept, `coef_[0]` is the slope after subtracting the means of the two residual vectors:

```latex
\hat\beta=\frac{\sum_{j}(\tilde y_{j}-\bar{\tilde y})(\tilde s_{j}-\bar{\tilde s})}{\sum_{j}(\tilde y_{j}-\bar{\tilde y})^{2}},\qquad
\tilde y_{j}=y_{j}-\hat g(z_{j}),\quad \tilde s_{j}=s_{j}-\hat m(z_{j}).
```

Equation (13) has no subtracted means.

## (14) MISMATCH

Normalisation matches. `results/components/station_gnn.py` lines 12–18:

```15:18:results/components/station_gnn.py
    filled = adjacency + eye
    degree = filled.sum(dim=-1).clamp(min=1e-6)
    scale = degree.pow(-0.5)
    return scale.unsqueeze(1) * filled * scale.unsqueeze(0)
```

This is `\tilde D^{-1/2}(A+I)\tilde D^{-1/2}`, with self-loops added before the degree.

The layer is not `H' = sigma(A-hat H W_g)`. `forward` (lines 67–73) is

```67:73:results/components/station_gnn.py
        hidden = torch.relu(self.encoder(features))
        ...
        mixed = symmetric_normalize(adjacency) @ hidden
        updated = torch.relu(self.message(mixed)) + hidden
        return self.head(updated.mean(dim=0))
```

`encoder` and `message` are `Linear` maps (`__init__`, lines 51–52). The graph step is `ReLU(W_m \hat A H) + H`, then a mean over stations and a linear head. The returned object is one logit vector, not `H'`.

Variants, from `distance_adjacency` (lines 21–27), `adjacency` (lines 56–62), and `results/components/GNN/run_gnn.py` lines 62–75. The reported run calls this class (`results/components/GNN/run_gnn_v2.py`).

- G1: `A_{ij}=\exp(-d_{ij}/s)` for `i\neq j`, with `s` the median of the strictly positive entries of `d`, and `A_{ii}=0`. `d` is the haversine distance between stations in kilometres (`run_gnn.py` lines 34–40), not an epicentral distance.
- G2: `A_{ij}=\mathrm{sigmoid}((W_q h_i)\cdot(W_q h_j))` for `i\neq j`, diagonal set to 0. `W_q` is `Linear(hidden, hidden, bias=False)`.
- G3: every strictly positive off-diagonal weight of the G1 kernel is moved, values unchanged, onto a random subset of the off-diagonal positions of the same size (`shuffled_adjacency`, lines 30–45).
- G4: `adj = torch.zeros(...)` (`run_gnn.py` line 70). After `A+I` only the self-loops remain.

Corrected layer, writing `H_0` for the ReLU encoder output:

```latex
H'=\operatorname{ReLU}(W_{m}\hat A H_{0})+H_{0},\qquad
\hat A=\tilde D^{-1/2}(A+I)\tilde D^{-1/2},\qquad
H_{0}=\operatorname{ReLU}(W_{e}X).
```

G1, as executed:

```latex
A_{ij}=\exp(-d_{ij}/s)\ \text{for}\ i\neq j,\quad A_{ii}=0,\quad s=\operatorname{median}\{d_{ab}:d_{ab}>0\}.
```

## (15) MATCH

`results/components/G/run_g.py` lines 301–312. `tpr` is the mean of `score >= threshold` on the `pos_g10` rows. `p_gate` is the mean of (onset inside the 30 s window and `rms > 45351.846`) on those same rows. `end_to_end_product` is `p_gate * tpr`. The column `end_to_end_joint_boot` is the mean of the joint event `pred and gate` and is not equation (15).

## (16) MISMATCH

`results/components/SYN/run_syn.py`. The same `inject` is used by `results/components/SYN/run_syn_m2.py`.

Amplitude. The packet is 2 s of Gaussian noise passed through a zero-phase 4th-order Butterworth band-pass at 2–8 Hz, then divided by its own RMS (lines 66–71). It is added as `packet * (snr * rms)` (line 164), where

```163:164:results/components/SYN/run_syn.py
            rms = float(np.sqrt(np.mean(block[i] * block[i])) + 1e-8)
            block[i, start:start + len(packet)] += packet * (snr * rms)
```

`rms` is the RMS of the window being modified, plus `1e-8` outside the square root. `SNR` is the multiplier of that RMS. The values used are `(0.1, 0.25, 0.5, 1.0, 2.0)` (line 53).

Delay. It is not epicentral distance over velocity. `moveout` (lines 120–140) projects each station's offset from the mean station onto one random horizontal direction, divides by `v = rng.uniform(3.0, 8.0)`, and subtracts the median of those delays. The velocity range 3–8 km/s matches the display. The packet centre is placed `LEAD_S = 10` s before the end of the 30 s window (line 151) and then moved by that delay. If the shift would put any sample of the packet outside the window, the centre is clipped back inside (lines 159–161).

Corrected injection, with `u` the unit-RMS packet and `\delta_i` the centred projected delay:

```latex
\tilde x_i(t)=x_i(t)+\mathrm{SNR}\,\big(\mathrm{RMS}(x_i)+10^{-8}\big)\,u(t-t_{\mathrm{end}}+10\ \mathrm{s}-\delta_i),
```

```latex
\delta_i=\frac{p_i}{v}-\operatorname{median}_{j}\frac{p_j}{v},\qquad v\sim\mathrm{Uniform}(3,8)\ \mathrm{km\,s^{-1}}.
```

`p_i` is the horizontal projection, in kilometres, of station `i` from the mean of the stations in the group. `t_end` is the end of the 30 s window.
