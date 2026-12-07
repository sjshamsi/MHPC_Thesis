# Results: U(1)-symmetric Walrus processor on `planetswe`

Running report (PLAN.md §9). Each result says where its numbers come from. The day-by-day record is `LOG.md`; the background is `OVERVIEW.md`; a plain-language reading of the variants and of these results is `EXPLAINED.md`.

Setup for everything below:
- model: H512 / L6 / M768, 16 heads (`head_dim` 32), PT9 substrate settings, `drop_path` 0, one P100;
- data: `planetswe`, $256 \times 512$, 40 initial conditions $\times$ 3 files of 1,008 steps; train IC00–31, valid IC32–35;
- variants: PLAN.md §8.1 (A Walrus baseline, D U(1) without norms or residuals, G its generic control).

---

## 1. Cost

Source: `logs/timing_pt9_L6_gc0_{A,D,G}_*.out` (40 micro-batches of 2; time averaged over the logged batches 11, 21, 31 and checked against wall time between batches 11 and 31).

| Variant | Time per micro-batch | GPU memory | Parameters (total) | Processor parameters |
| --- | --- | --- | --- | --- |
| A | 0.95 s | 5.6 GB | 63,381,764 | 16,161,792 |
| D | 0.88 s | 6.9 GB | 55,874,180 | 8,654,208 |
| G | 0.88 s | 6.9 GB | 64,524,932 | 17,304,960 |

- Encoder and decoder: $63{,}381{,}764 - 16{,}161{,}792 = 47{,}219{,}972$, shared by all variants.
- A PT9-style epoch (2,000 micro-batches) is about $2000 \times 0.95\,\text{s} \approx 32$ min of training.
- G has twice D's processor parameters; keep this in mind in every D-against-G comparison.

---

## 2. Q1: initialisation

Source: `diagnostics/results/planetswe_init.jsonl` (jobs 19586367–69), figures `planetswe_init_by_block.png` and `planetswe_init_by_sigma.png`, table `planetswe_init_by_sigma.csv`. One training batch of 2 samples; hidden state $(T, B, C, H, W, D) = (6, 2, 512, 33, 32, 1)$, so 1,056 spatial tokens per frame. $\sigma_w$ grid 0.5, 0.69, 0.96, 1.33, 1.85, 2.6, 3.6, 5.

Last-block values (block 6):

| $\sigma_w$ | D order parameter | G order parameter | D $\lvert C \rvert_{\text{rot}}$ | G $\lvert C \rvert_{\text{rot}}$ | D grad norm |
| --- | --- | --- | --- | --- | --- |
| 0.5 | 0.000 | 0.000 | 1.000 | 0.47 | $4 \times 10^{-8}$ |
| 0.69 | 0.0003 | 0.0003 | 1.000 | 0.49 | $6.5 \times 10^{-5}$ |
| 0.96 | 0.33 | 0.31 | 1.000 | 0.48 | $2.5 \times 10^{-3}$ |
| 1.33 | 1.53 | 1.40 | 1.000 | 0.24 | $1.8 \times 10^{-3}$ |
| 1.85 | 3.24 | 2.94 | 1.000 | 0.19 | $1.3 \times 10^{-3}$ |
| 2.6 | 6.15 | 5.74 | 1.000 | 0.08 | $9.2 \times 10^{-4}$ |
| 3.6 | 11.4 | 11.8 | 1.000 | 0.13 | $6.8 \times 10^{-4}$ |
| 5 | 22.1 | 22.9 | 1.000 | 0.07 | $5.2 \times 10^{-4}$ |

Findings:
- There is a transition. Below it the signal dies with depth; above it the order parameter settles at a non-zero value (at $\sigma_w = 0.96$ it stays at 0.32–0.33 from block 2 to block 6). $\sigma_c$ lies between 0.69 and 0.96.
- The mean-field estimate agrees. Measured averaging fractions: $\alpha_t = 0.99$–$1.00$ in every block; $\alpha_s$ rises from 0.37 (block 1) to 0.97 (block 6). Then $\sigma_c = [\alpha_t (1 + \alpha_s)]^{-1/8}$ gives $1.37^{-1/8} = 0.96$ to $1.97^{-1/8} = 0.92$.
- The protected phase survives exactly in D: rotating the processor input by 1 rad gives $|C| = 1.000$ and $\arg C = 1.000$ against the unrotated run at every block and every $\sigma_w$. In G it is lost: $|C|$ falls to about 0.5 after one block and to 0.07–0.48 by block 6, with $\arg C$ near 0.
- Gradients reach block 1 without norms or residuals: above the transition the per-block gradient norm changes little with depth (D at 1.33: $2.8 \times 10^{-3}$ at block 1, $1.8 \times 10^{-3}$ at block 6). Below it they vanish.
- Attention does not collapse: normalised entropy 0.94–0.97 in space and 0.74–0.84 in time (lowest single head 0.24).
- Tokens do collapse (risk 2): token similarity at block 6 is 0.97–1.00 in D and G at every $\sigma_w$, against 0.35 at the processor input. The rise in $\alpha_s$ is the same effect. A's blocks are close to the identity at initialisation (layer-scale), so A keeps 0.35. This is the main open risk for training.
- Different samples become less alike with larger $\sigma_w$ (D, block 6: two-sample $|C|$ = 0.97 at 0.96, 0.91 at 1.33, 0.71 at 1.85, 0.37 at 2.6).
- Below the transition the near-1 token similarity and two-sample $|C|$ are meaningless, because the states are almost zero.

Choice for training, fixed before any training: $\sigma_w = 1.33$ for D, the first grid value clearly in the broken phase, with flat gradients and samples still distinguishable. G at the same value; by the same criteria it is also G's own best, so one G run serves both rules in PLAN.md §8.1.

---

## 3. Q2: short training runs

A, D ($\sigma_w = 1.33$) and G ($\sigma_w = 1.33$), 6 epochs each, warm-up and cool-down 1 epoch each per optimiser step (`train_variant.sh`). All three completed on 2026-12-07.

How the runs went:
- First jobs (2026-12-06 16:17): 19586461 (A), 19586462 (D), 19586463 (G).
  - D crashed at its epoch-5 rollout validation because Ulysses had no ffmpeg; fixed by building it (`build_ffmpeg.sh`).
  - A and G hit their 5 h limit (slow /scratch from epoch 2–3).
- Resumed with the per-step LR fix (commit 637fdb0): 19588574 (D, from epoch 4), 19588660 (A, from epoch 3), 19588661 (G, from epoch 5). Each logged the expected scheduler position (2000, 1500 and 2500 optimiser steps).
- The resume is exact: D's replayed epoch 5 gave training loss 23.3228, identical to the crashed run's epoch 5.
- No NaN or Inf in any run (`debug_mode` on).
- GPU time: first jobs 2:51 + 5:02 + 5:02, resumes 1:27 + 3:04 + 0:42, so about 18.1 GPU-hours on P100.

Sources:
- `logs/train_*_{19586461,19586462,19586463,19588574,19588660,19588661}.out`: training loss is the mean over the epoch's micro-batches;
- `valid_loss_dict_epoch*_rank0.pkl` and `rollout_valid_loss_dict_epoch*_rank0.pkl` under each run's `viz/loss_dicts/`: VRMSE, mean (and median, std) over samples;
- persistence: `diagnostics/persistence_floor.py`, output `diagnostics/results/planetswe_persistence.json`.
- Test-split scores were also written at epoch 6; they are kept aside for the final report and not used here.

### 3.1 Training loss

| Epoch | A | D | G |
| --- | --- | --- | --- |
| 1 | 33.06 | 52.64 | 51.84 |
| 2 | 15.86 | 28.94 | 27.50 |
| 3 | 13.93 | 25.22 | 23.84 |
| 4 | 13.32 | 24.21 | 22.93 |
| 5 | 12.71 | 23.32 | 22.13 |
| 6 | 12.38 | 22.73 | 21.58 |

### 3.2 One-step validation VRMSE

40 random stride-1 windows from the 12 validation files.

| | Epoch | full | height | velocity $\theta$ | velocity $\phi$ | full / persistence |
| --- | --- | --- | --- | --- | --- | --- |
| persistence | | 0.0283 | 0.0148 | 0.0490 | 0.0210 | 1 |
| A | 2 | 0.0061 | 0.0036 | 0.0096 | 0.0051 | 0.22 |
| A | 4 | 0.0056 | 0.0032 | 0.0090 | 0.0047 | 0.20 |
| A | 6 | 0.0052 | 0.0030 | 0.0084 | 0.0044 | 0.18 |
| D | 2 | 0.0111 | 0.0060 | 0.0179 | 0.0093 | 0.39 |
| D | 4 | 0.0101 | 0.0056 | 0.0163 | 0.0084 | 0.36 |
| D | 6 | 0.0097 | 0.0053 | 0.0157 | 0.0081 | 0.34 |
| G | 2 | 0.0105 | 0.0057 | 0.0170 | 0.0088 | 0.37 |
| G | 4 | 0.0095 | 0.0052 | 0.0154 | 0.0080 | 0.34 |
| G | 6 | 0.0092 | 0.0050 | 0.0149 | 0.0077 | 0.33 |

- Persistence copies the last input frame. It is computed on 40 random windows with seed 0 (0.0283) and on 400 with seed 1 (0.0272), not on Walrus's exact 40 windows; the two agree to 4%.
- Velocity components: the persistence script labels them 0 and 1; they are matched to $\theta$ and $\phi$ by size (component 0 has the larger error in every model and in persistence).
- Ratio column: e.g. D at epoch 6, $0.0097 / 0.0283 = 0.34$.

Margin rule (PLAN.md §8.4): meant to be fixed before looking at results, but set after seeing the interim numbers. A variant "trains" if its one-step full VRMSE is at most half of persistence's. All three pass with ratios 0.18–0.34, so the conclusion does not depend on where the line sits between about 0.4 and 1.

### 3.3 Reading

- D trains. Without norms, residuals or layer-scale it learns a one-step map about 3 times better than persistence, stably, and keeps improving to the last epoch.
- G is ahead of D throughout, by a steady 5–6% in both training loss and one-step VRMSE (epoch 6: $0.0092$ against $0.0097$). G has twice D's processor parameters (EXPLAINED.md §1.4). So there is no evidence here that the symmetry helps training at this depth, and no clear evidence that it hurts.
- A is far ahead at one step: $0.0052$, 46% below D.
- None of the runs had converged, and the learning rate was the likely limit. With `lr_scheduler_per_step=True`, the schedule's offset (128) counts optimiser steps, so the rate fell from $2 \times 10^{-4}$ at the end of epoch 1 to $1.36 \times 10^{-5}$ (6.8% of the peak) at the end of epoch 2 and $5.6 \times 10^{-6}$ (2.8%) at the end of epoch 5. The training loss still fell 2.5% in epoch 6, and the one-step VRMSE 3–7% between epochs 4 and 6. Details and charts: `notebooks/short_runs_train_more.ipynb`.

---

## 4. Q3: rollouts (exploratory)

Walrus's rollout validation at epochs 5 and 6: 65 steps from $t = 6$ (`max_rollout_steps` 60 plus the 5 extra context steps Walrus adds for a causal model, `training.py:574`), one trajectory per validation file (12), stride 1. Full-field VRMSE by step bin, mean over the 12 trajectories (std over trajectories in brackets):

| | Epoch | step 1 | step 2 | steps 3–8 | steps 9–22 | steps 23–64 | all 65 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| persistence | | 0.028 | 0.055 | 0.145 | 0.355 | 0.628 | 0.508 |
| A | 5 | 0.006 | 0.011 | 0.032 | 0.109 | 0.430 (0.095) | 0.316 (0.066) |
| A | 6 | 0.006 | 0.011 | 0.030 | 0.106 | 0.453 (0.100) | 0.330 (0.069) |
| D | 5 | 0.010 | 0.019 | 0.052 | 0.153 | 0.473 (0.080) | 0.354 (0.060) |
| D | 6 | 0.010 | 0.019 | 0.050 | 0.146 | 0.460 (0.084) | 0.344 (0.063) |
| G | 5 | 0.010 | 0.018 | 0.048 | 0.138 | 0.435 (0.078) | 0.326 (0.059) |
| G | 6 | 0.010 | 0.018 | 0.046 | 0.132 | 0.420 (0.080) | 0.314 (0.060) |

By field, all 65 steps, epoch 6:

| | height | velocity $\theta$ | velocity $\phi$ |
| --- | --- | --- | --- |
| A | 0.178 | 0.475 | 0.337 |
| D | 0.181 | 0.567 | 0.283 |
| G | 0.163 | 0.513 | 0.266 |

Observations:
- All three stay below persistence over all 65 steps.
- A's one-step lead disappears with horizon. A's error is about half of D's and G's up to step 8, similar to them by steps 9–22, and over steps 23–64 it is between G and D (A 0.453, D 0.460, G 0.420). A also got worse there from epoch 5 to 6 (0.430 to 0.453), while D and G improved.
- G has the lowest long-horizon error of the three at epoch 6; D is the highest, mainly through velocity $\theta$.
Paired comparison, epoch 6:
- Source: the per-batch lines `rollout_valid: planetswe, Batch j/12 ... Field-time-averaged VRMSE` in the epoch-6 logs (19588660, 19588574, 19588661). Each batch is one trajectory, and the value is its full-field VRMSE averaged over the 65 steps; their means reproduce the "all 65" column above (A 0.330, D 0.344, G 0.314).
- The validation sampler is seeded (`RandomSampler`, seed 0), so batch $j$ is the same trajectory in every run. The per-trajectory errors of D and G correlate at 0.93, which confirms the alignment.
- Paired differences over the 12 trajectories (difference of means, standard deviation of the differences, $t = ar d / (s_d/\sqrt{12})$):

| Pair | Mean difference | sd | $t$ | First is worse in |
| --- | --- | --- | --- | --- |
| D − G | +0.030 | 0.023 | +4.6 | 12 / 12 |
| A − G | +0.016 | 0.056 | +1.0 | 7 / 12 |
| D − A | +0.014 | 0.053 | +0.9 | 6 / 12 |

- So G's rollouts are better than D's on every trajectory, a robust result even allowing for the 12 trajectories coming from only 4 initial conditions (a sign test gives $2 \times 2^{-12} \approx 5 \times 10^{-4}$). A cannot be distinguished from either.
- The parameter-count caveat still applies: G has twice D's processor parameters.

- Caveats:
  - Only 12 trajectories from 4 validation initial conditions, so the samples are correlated; the spread between trajectories (std 0.08–0.10 over steps 23–64) is about twice the gaps between the models, and the standard error of a mean is about $0.08/\sqrt{12} \approx 0.02$–$0.03$. Unpaired, the gaps look within noise; the paired comparison above shows the D-against-G gap is not.
  - Not yet done: longer rollouts, the unstable count, spectra, phase and amplitude errors, and the order parameter during rollouts (PLAN.md §8.5).

### 4.1 Long rollouts: 505 steps from the epoch-6 checkpoints

Jobs 19589769 (A), 19589770 (D), 19589771 (G), `eval_rollout.sh <variant> <sigma_w> 6 500`: the 12 validation trajectories rolled out for $500 + 5 = 505$ steps from $t = 6$, raw predictions saved. Per-step VRMSE from `diagnostics/rollout_analysis.py` (outputs `diagnostics/results/planetswe_rollout505_{A,D,G,persistence}.npz`, shape (12 trajectories, 505 steps, 3 fields)); the per-trajectory 505-step means reproduce the values Walrus logs. Persistence copies frame $t = 5$ of each validation file.

Median over the 12 trajectories of the full-field VRMSE:

| Step | 1 | 10 | 65 | 100 | 200 | 300 | 400 | 505 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| persistence | 0.027 | 0.236 | 0.676 | 0.707 | 0.716 | 0.732 | 0.753 | 0.808 |
| A | 0.005 | 0.055 | 0.744 | 1.49 | 124 | $2.4 \times 10^4$ | $2.7 \times 10^6$ | $6.1 \times 10^8$ |
| D | 0.010 | 0.081 | 0.598 | 0.720 | 0.747 | 0.783 | 0.775 | 0.825 |
| G | 0.009 | 0.077 | 0.581 | 0.725 | 0.739 | 0.790 | 0.790 | 0.813 |

First step at which a trajectory's full VRMSE reaches 1 ("unstable", as in the Walrus paper):
- A: all 12, at steps 64–119 (65, 72, 101, 85, 64, 85, 83, 84, 119, 68, 74, 102). After that the error grows exponentially, by a factor of about 160 per 100 steps (median, steps 200–500: $\ln$ slope 0.050 per step).
- D: 4 of 12 touch 1 at some point (steps 61, 122, 270, 500); 2 end above 1; the largest final value is 1.22.
- G: 3 of 12 touch 1 (steps 99, 369, 501); 2 end above 1; the largest final value is 1.14.

D against G, paired per trajectory, mean full VRMSE over each range of steps:

| Steps | D − G | $t$ | D worse in |
| --- | --- | --- | --- |
| 1–65 | +0.031 | +4.5 | 12 / 12 |
| 66–200 | +0.016 | +2.0 | 9 / 12 |
| 201–505 | +0.010 | +1.6 | 9 / 12 |

Observations:
- Walrus (A) is the best model for about 10 steps and then diverges on every trajectory. D and G never diverge: after about 100 steps they level off at a median of 0.78 over steps 101–505, slightly above persistence (0.75). So from about step 100 on, they are no better than copying the last input frame, but they stay bounded.
- The boundedness is shared by D and G, so it does not come from the U(1) symmetry. Both have radial tanh at the input of every sub-block and no residual, so each block's output is bounded whatever its input. Variant B (Walrus weights without norms or residuals) or E (D plus a residual) would show whether removing the residual path is what matters.
- G's lead over D shrinks with horizon and is not clear beyond step 65.
- Caveats: these are 6-epoch models trained with a learning rate that collapsed after epoch 1 (§3.3), and the published Walrus models are far larger and trained far longer. A's divergence may be specific to this under-trained, small model.

By field (median over the 12 trajectories, at steps 65 / 100 / 300 / 505):

| Run | height | velocity_x | velocity_y |
| --- | --- | --- | --- |
| persistence | 0.39 / 0.40 / 0.45 / 0.53 | 1.03 / 1.05 / 1.06 / 1.10 | 0.62 / 0.63 / 0.69 / 0.74 |
| A | 0.36 / 0.42 / 0.49 / 0.53 | 0.98 / 1.08 / 1.06 / 1.08 | 0.66 / 1.69 / $5.9 \times 10^4$ / $1.1 \times 10^9$ |
| D | 0.32 / 0.40 / 0.45 / 0.51 | 0.99 / 1.10 / 1.07 / 1.13 | 0.53 / 0.64 / 0.71 / 0.75 |
| G | 0.29 / 0.40 / 0.45 / 0.52 | 0.93 / 1.05 / 1.06 / 1.11 | 0.49 / 0.64 / 0.72 / 0.75 |

- A's divergence is entirely in velocity_y (the meridional velocity). Its height and velocity_x stay as good as D's and G's for all 505 steps. The videos show velocity_y breaking into saturated stripes from about step 90.
- velocity_x is near 1 for every model and for persistence from step 65 on, so the full-field "VRMSE ≥ 1" count above is partly driven by velocity_x and should be read with that in mind.

Videos of the 505-step rollouts (trajectories 0, 1, 11; made afterwards on CPU with `diagnostics/make_long_videos.py`, jobs 19589869–71): `/scratch/sshamsi/u1_logs/u1_eval_<variant>_..._ep6_r500.../0/viz/planetswe/rollout_video/epochep6_r500_batch<j>_planetswe.mp4`, 505 frames at 16 fps (32 s). Frame $n$ is rollout step $n + 1$.
