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

Jobs 19586461 (A), 19586462 (D, $\sigma_w = 1.33$), 19586463 (G, $\sigma_w = 1.33$), started 2026-12-06 16:17; 6 epochs each, warm-up and cool-down 1 epoch each per optimiser step (`train_variant.sh`). Interim, written 20:40 while A and G were still running.

What happened to the runs:
- D crashed at its epoch-5 rollout validation because Ulysses has no ffmpeg (Walrus writes a video of each rollout). Epochs 1–5 trained; the last checkpoint is after epoch 4. ffmpeg has since been built (`build_ffmpeg.sh`) and G's epoch-5 videos were written with it.
- A and G slowed down from epoch 2–3 (A to 2–5 s per micro-batch), most likely from /scratch load. A will stop at its 5 h limit during epoch 4; G may just miss the end of epoch 6.
- No NaN or Inf in any run (`debug_mode` on).

Sources: `logs/train_*_1958646{1,2,3}.out` (training loss = mean over the epoch's micro-batches); `viz/loss_dicts/valid_loss_dict_epoch*_rank0.pkl` and `rollout_valid_loss_dict_epoch5_rank0.pkl` under each run folder (VRMSE, mean over samples); persistence from `diagnostics/persistence_floor.py`, output `diagnostics/results/planetswe_persistence.json`.

Training loss:

| Epoch | A | D | G |
| --- | --- | --- | --- |
| 1 | 33.06 | 52.64 | 51.84 |
| 2 | 15.86 | 28.94 | 27.50 |
| 3 | | 25.22 | 23.84 |
| 4 | | 24.21 | 22.93 |
| 5 | | 23.32 | 22.13 |

Short validation, one-step VRMSE (40 random stride-1 windows from the 12 validation files):

| | full | height | velocity $\theta$ | velocity $\phi$ |
| --- | --- | --- | --- | --- |
| persistence | 0.0283 | 0.0148 | 0.0490 | 0.0210 |
| A, epoch 2 | 0.0061 | 0.0036 | 0.0096 | 0.0051 |
| D, epoch 2 | 0.0111 | 0.0060 | 0.0179 | 0.0093 |
| D, epoch 4 | 0.0101 | 0.0056 | 0.0163 | 0.0084 |
| G, epoch 2 | 0.0105 | 0.0057 | 0.0170 | 0.0088 |
| G, epoch 4 | 0.0095 | 0.0052 | 0.0154 | 0.0080 |

- Persistence copies the last input frame. It is computed on 40 random windows with seed 0 (0.0283) and on 400 with seed 1 (0.0272), not on Walrus's exact 40 windows; the two agree to 4%, so the floor is about 0.027–0.028.
- Velocity components: the persistence script labels them 0 and 1; they are matched to $\theta$ and $\phi$ here by size (component 0 has the larger error in every model and in persistence).
- Ratio to persistence (full): A 0.22 at epoch 2; D 0.36, G 0.34 at epoch 4.

Margin rule (PLAN.md §8.4): it was meant to be fixed before looking at results and was not; it is set here after seeing them. A variant "trains" if its one-step full VRMSE is at most half of persistence's (ratio $\le 0.5$). All three pass by a wide margin, so the conclusion does not depend on where the line is drawn between about 0.4 and 1.

Reading so far:
- D trains: without norms or residuals it learns a one-step map about 2.8 times better than persistence, stably.
- G is ahead of D at every epoch, by about 5% in VRMSE (0.0095 against 0.0101 at epoch 4) and 5% in training loss. G has twice D's processor parameters (EXPLAINED.md §1.4), so this is not yet evidence against the symmetry, but there is no evidence for it either.
- A is far ahead: after 2 epochs it is 40% below D and G after 4.

G's epoch-5 rollout (60 steps from $t = 6$, one per validation file), full VRMSE by step bin against persistence:

| Steps | 1 | 2 | 3–8 | 9–22 | 23–60 | all |
| --- | --- | --- | --- | --- | --- | --- |
| persistence | 0.028 | 0.055 | 0.145 | 0.355 | 0.620 | 0.491 |
| G, epoch 5 | 0.010 | 0.018 | 0.048 | 0.138 | 0.435 | 0.326 |

- G stays below persistence for all 60 steps, but the ratio grows from 0.36 at step 1 to 0.70 over steps 23–60. D has no rollout numbers (the crash); A's come only if it reaches epoch 5.

---

## 4. Q3: rollouts

Not started.
