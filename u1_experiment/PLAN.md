# Experiment plan: a U(1)-symmetric "mini-Walrus" on one Well dataset

- For: Claude Code running on the Ulysses cluster, in the user's Walrus repository.
- Owner: Shoaib (the user). This is an exploratory side experiment for a PhD application (UvA AMLab, PI Nabil Iqbal). It is separate from the user's MHPC thesis, which runs on CINECA Leonardo.
- History:
  - Drafted without access to any cluster, then reviewed against the code on Leonardo on 2026-12-06. §2 holds context from the Leonardo sessions that you would otherwise not have.
  - Revised on Ulysses on 2026-12-06, after setting up, timing the model and reading the Iqbal paper and its code. The revision fixed the setup facts (§1), the training settings (PT9 substrate, §8.2) and the U(1) design (§4.2, §7, §8.1).
  - Revised again the same day, by the user's decision: the dataset is now `planetswe`, chosen for its rollout stability (§6), and the model is H512/L6/M768 with 16 heads (`head_dim` 32), a nudge from the smallest grid shape H416/L6/M768 (§8.2). TRL2D and the H768/L12/M1360 timing stay in §1 as history.
  - Where a revision changed an earlier choice, the text says so.

---

## 0. Ground rules

1. Work in isolation.
   - Work in the clone at `/home/sshamsi/Walrus_Side/walrus_u1`, on branch `u1-symmetry-experiment` (§1.1).
   - Do not push anywhere unless the user asks.
2. Ask before changing existing code.
   - New files for this experiment (under `u1_experiment/`, and `walrus/models/u1/` once agreed) are the deliverable.
   - Any edit to an existing file under `walrus/` (models, trainer, `train.py`, data modules, configs) needs its own question first. Say what the exact change is and why, offer an alternative that needs no code change if there is one, and wait for a yes. Mentioning it in passing ("I'll add a flag ...") is not enough.
3. Ask before long GPU jobs.
   - GPUs on Ulysses are free for the user, but queue time and fair share are not.
   - Smoke tests of a few minutes are fine.
   - Before submitting the main training jobs, show the user the job list, the estimated GPU-hours, and the partition. Wait for a yes.
4. Write everything down in `u1_experiment/` on the new branch:
   - `PLAN.md`: a copy of this file, so the plan is versioned with the work. Update the copy whenever this file changes;
   - `NOTES.md`: reading notes, reasoning and Ulysses facts (step 1, §5);
   - `LOG.md`: what was run, when, the job IDs, and the outcome;
   - `RESULTS.md`: the final report (§9).
5. Your own reasoning is wanted.
   - Some details may still be wrong. Check them against the code and the papers.
   - Where you disagree with the plan, say so in `NOTES.md`, with your reason, before proceeding.

---

## 1. Setting up on Ulysses (done on 2026-12-06)

Everything in this section has been done and checked. Details and job IDs are in `u1_experiment/LOG.md` and `NOTES.md`.

### 1.1 Repository and branch

- Repository: https://github.com/sjshamsi/MHPC_Thesis, branch `addseed` at commit `5a3090c` (it adds seeding: a `seed` key in `walrus/configs/config.yaml`). On Leonardo the clone is called `Public_Thesis`.
- Clone on Ulysses: `/home/sshamsi/Walrus_Side/walrus_u1`, on the new branch `u1-symmetry-experiment`.
- Git on Ulysses:
  - the system `git` is 1.8.3; use `module load git/2.27` (or `git/2.18`, which has no `git switch`, so use `git checkout -b`);
  - the repository is private, so clone over SSH. The GitHub key is `~/.ssh/Uly2GH`, which SSH does not try by default. Either set `GIT_SSH_COMMAND="ssh -i ~/.ssh/Uly2GH -o IdentitiesOnly=yes"` (needs the newer git), or add a `Host github.com` entry with that `IdentityFile` to `~/.ssh/config`.

### 1.2 The machine

- Only the `gpu2` partition is usable:
  - `gpu2` nodes `cn11-*`: 2 Tesla P100 16 GB each, driver 525.85.05; 8 nodes were usable (2 drained) on 2026-12-06;
  - `gpu1` nodes `gn05-*`: 2 Tesla K20m 4.7 GB each, driver 460.56 (CUDA 11.2). `torch 2.5.1` reports "driver too old", and 4.7 GB is too small anyway;
  - `power9` nodes have V100s, but they are POWER9 and cannot run the x86 environment.
- Time limit: 12 h per job on `gpu2`. Longer training needs chained jobs with `auto_resume`, as the PT9 scripts do.
- Memory: `gpu2` nodes have 55,935 MB (2 nodes) or 63,999 MB of usable RAM. Slurm's `G` is GiB, so `--mem=64G` (65,536 MB) can never be scheduled. Use at most `--mem=54G` to fit every node. 48G is enough: the timing runs peaked at 21 to 30 GB host RAM (`sacct` `MaxRSS`). Memory is enforced by cgroups, with no swap.
- Internet: the login node has it, compute nodes do not. Use `WANDB_MODE=offline` in jobs and `wandb sync` from the login node.
- The P100 is older than Ampere: no bf16 and no flash attention. Keep fp32 for every variant (`trainer.enable_amp=False`, as in the thesis runs).
- Storage:
  - `/home`: 200 GB quota, backed up daily;
  - `/scratch`: 5 TB quota, not backed up. No purge policy was found on the SISSA HPC page (last modified 2024-10-28) or elsewhere. Data and run outputs live here.

### 1.3 Python environment

- No suitable Python module exists (only 3.6 and 3.8), so the environment is a conda environment made with the user's Miniforge: `$HOME/sw/envs/walrus_u1`, Python 3.11.7.
- `wandb==0.28.0` comes from conda-forge, because pip tries to build it from source and needs Go. `pyproject.toml` is unchanged.
- `torch==2.5.1+cu124` works on the P100 with driver 525.85.05, so the CUDA 11.8 fallback is not needed.
- Recreate from the repository root (package list in `u1_experiment/environment_freeze.txt`):

```bash
M=$HOME/sw/miniforge3
E=$HOME/sw/envs/walrus_u1
$M/bin/conda create -y -p $E python=3.11.7 pip
$M/bin/conda install -y -p $E -c conda-forge wandb=0.28.0
module load git/2.27
source $M/bin/activate $E
PYTHONNOUSERSITE=1 python -m pip install --prefer-binary -e ".[test]"
```

- In jobs, call `$HOME/sw/envs/walrus_u1/bin/python` directly, with `PYTHONNOUSERSITE=1` and `PYTHONPATH` unset.

### 1.4 Datasets

`planetswe` (the dataset for the experiment, §6):
- Download started 2026-12-06 from the login node: `the-well-download --base-path /scratch/sshamsi/the_well --dataset planetswe` (log in `u1_experiment/logs/download_planetswe.log`). The Walrus override is `data.well_base_path=/scratch/sshamsi/the_well/datasets/`, with the data config `Leonardo_planetswe`.
- From the dataset card: 185.8 GB; 40 trajectories of 3 model years, each 3,024 time steps of $256 \times 512$ (latitude $\times$ longitude; a "day" is 24 steps and a "year" 1,008); fields `height` (scalar) and `velocity` (vector); boundary conditions "spherical".
- Space: the scratch quota is about 4.8 TB, with 17.6 GB used before the download, so it fits easily.
- Downloaded and checked on 2026-12-06 (178 GB on disk; every file opens with `h5py`). Each trajectory is stored as 3 files of 1,008 steps (one model year each), named `planetswe_IC<nn>_s<1,2,3>.hdf5`. Splits: train 96 files (initial conditions 00–31), valid 12 files (32–35), test 12 files (36–39). Fields `height` $(1, 1008, 256, 512)$ and `velocity` $(1, 1008, 256, 512, 2)$; grid `equiangular`; boundary conditions periodic in longitude (`phi_periodic`) and open in latitude (`theta_open`).
- When the download finishes, check and record: files and trajectories per split, the time steps and grid, and how the boundary conditions appear in the files (presumably periodic in longitude; check what the latitude edges are).

`turbulent_radiative_layer_2D` (the earlier choice, kept as a fallback):
- Downloaded with `the-well-download --base-path /scratch/sshamsi/the_well --dataset turbulent_radiative_layer_2D`, so the Walrus override is `data.well_base_path=/scratch/sshamsi/the_well/datasets/`.
- Checked with `h5py`: 6.7 GB; 9 files per split, one per cooling time $t_\text{cool} \in \{0.03, \dots, 3.16\}$; 72 train, 9 valid and 9 test trajectories; 101 time steps on a $128 \times 384$ grid; fields `density`, `pressure` and `velocity`; periodic in $x$, open in $y$.
- The data config `Leonardo_turbulent_radiative_layer_2D` only names the dataset, so the override above is all it needs.
- Optional second dataset, only if long rollouts turn out to matter (§6), and only if the user agrees (about 26 GB): one `gray_scott_reaction_diffusion` "gliders" file. Download it from the login node:

```bash
URL=https://sdsc-users.flatironinstitute.org/~polymathic/data/the_well/datasets/gray_scott_reaction_diffusion
DEST=/scratch/sshamsi/the_well/datasets/gray_scott_reaction_diffusion
FILE=gray_scott_reaction_diffusion_gliders_F_0.014_k_0.054.hdf5
mkdir -p $DEST/data/train $DEST/data/valid $DEST/data/test
wget -c -O $DEST/stats.yaml        $URL/stats.yaml
wget -c -O $DEST/data/train/$FILE  $URL/data/train/$FILE   # 21 GB, 160 trajectories
wget -c -O $DEST/data/valid/$FILE  $URL/data/valid/$FILE   # 2.6 GB, 20 trajectories
wget -c -O $DEST/data/test/$FILE   $URL/data/test/$FILE    # 2.6 GB
```

### 1.5 Tests that have passed

Scripts are in `u1_experiment/`; submit from the repository root.

1. CPU unit tests on the login node: 5 passed in 159 s (`OMP_NUM_THREADS=1 python -m pytest tests/test_import.py tests/test_trainer.py -x -q -W ignore -p no:cacheprovider`).
2. End-to-end test on the real data, a tiny model (`smoke_test.sh`): exit 0 on CPU (63 s) and on a P100 (53 s), with training, validation, rollout validation, test, rollout test and a checkpoint. Run outputs go to `/scratch/sshamsi/u1_logs/`.
3. Timing with the PT9 settings on TRL2D at the earlier model size, H768 with 12 blocks and `mlp_dim` 1360 (`timing_pt9.sh <blocks> <gradient_checkpointing_freq>`; 40 micro-batches of 2; original Walrus blocks; one P100). These numbers are history now: the dataset and model have changed, so the timing must be redone at H512/L6/M768 on `planetswe` before estimating the budget (§8.2).

   | Blocks | Gradient checkpointing | Parameters | Seconds per micro-batch | Peak GPU memory |
   | --- | --- | --- | --- | --- |
   | 4 | off | 83,935,556 | 0.93 | 5.4 GB |
   | 12 | off | 134,297,540 | 2.48 | 12.6 GB |
   | 12 | every block | 134,297,540 | 3.11 | 3.6 GB |
   | 16 | every block | 159,478,532 | 4.08 | 4.2 GB |

   - Per block: $(134{,}297{,}540 - 83{,}935{,}556)/8 = 6{,}295{,}248$ parameters. Outside the blocks (mostly encoder and decoder): 58,754,564.
   - The two 12-block runs logged identical losses, so gradient checkpointing does not change results, and seeding reproduces across nodes.
   - Gradient checkpointing (`model.gradient_checkpointing_freq`) recomputes activations to save GPU memory. It is unrelated to saving model checkpoints (`checkpoint.checkpoint_frequency`).
   - The logged lines fall between optimiser steps, so the optimiser time is not included.

---

## 2. Context carried over from the Leonardo sessions

These facts were learned while working with the user and the code on Leonardo. Treat them as background and check anything that matters.

### 2.1 Working with the user

- The user wants to understand each change and often edits code themselves. Explain step by step; don't do large changes silently.
- Ask before changing existing code (rule 0.2). This came from an incident: a trainer option added without asking had to be rolled back.
- Write code that is easy to read:
  - short functions with one clear job, plain `for` loops, one step per line, full variable names;
  - no nested comprehensions, lambdas or `:=`, and no long method chains;
  - simple tools (`.split()` rather than regular expressions);
  - where something can't be simpler, a comment saying what it does, with an example value.
- In markdown files and notebook text:
  - write all maths in LaTeX, `$...$` inline and `$$...$$` for display, never as unicode symbols;
  - don't use bold, use tables only when really needed, and prefer bullet points.
- For a number that matters, show how you got it (a command, a file, a line of code), not just the number.

### 2.2 Facts about this codebase

Code-level facts that this experiment depends on. Checked on Leonardo on 2026-12-06, and the model-code facts checked again on Ulysses on the same day.

- Entry point: `walrus/train.py`, configured with Hydra from `walrus/configs/`. Most config groups have a `README.md`; read the relevant one before changing configs.
- `distribution=local` runs a single process on one GPU with a plain `python train.py ...`, with no `torchrun` needed.
- `trainer.prediction_type=delta` is the default. The model predicts the change $u_{t+1} - u_t$, and the trainer adds it to the last input frame. So every rollout step is $u_{t+1} = u_t + f(u_{t-k}, \dots, u_t)$: a residual connection at the level of the field, across rollout steps. It stays on even in the processor variants that have no residuals.
- With `causal_in_time=False`, the processor keeps only the last time step before the decoder (`x = x[-1:]` in `isotropic_model.py`). The PT9 runs, and so this experiment, use `causal_in_time=True`.
- Between processor blocks, `isotropic_model.py` only rolls the tokens along periodic axes (from line 363). This is spatial and commutes with any rotation of the channels.
- `RMSGroupNorm` (`walrus/models/shared_utils/normalization.py`, lines 96–99) does not normalise over groups of channels, despite its name and docstring. It reshapes to $(B, G, C/G, H, W, D)$ and calls `F.rms_norm` over the last three dimensions, so each channel is divided by its own RMS over space, and `num_groups` has no effect. The Walrus paper (§3.1) describes it as "GroupNorm implemented as RMSNorm over each group", so code and paper disagree. With `affine=False` every output channel has spatial RMS exactly 1, and its U(1) equivariance error is 0.34 (§4.2).
- Space block (`walrus/models/spatial_blocks/full_attention.py`, `FullAttention`):
  - one fused `nn.Linear` with bias (line 54) produces the FF, Q, K and V inputs;
  - the FF uses SwiGLU (line 56), so `ff_out` takes `mlp_dim // 2` inputs (line 57);
  - `q_norm` and `k_norm` are `nn.LayerNorm(head_dim)` with affine weights and biases (lines 77–78);
  - `attn_out` has no bias (line 67);
  - the attention and FF branches run in parallel on the same normed input: `x = drop_path(attn_out + ff_out) + input` (lines 134–135);
  - layer-scale is built into the init: `kaiming_uniform_` with `a = sqrt(5)/1e-6` makes the output weights about $10^{-6}$ times smaller.
- Time block (`walrus/models/temporal_blocks/axial_time_attention.py`, `AxialTimeAttention`):
  - `input_head` and `output_head` are $1 \times 1$ `Conv3d` layers with biases (lines 34–35);
  - Q, K and V are split per head, after the heads are formed, by `tensor_split(3, dim=-1)` (line 87);
  - `qnorm` and `knorm` are LayerNorms;
  - the default `bias_type: 'rel'` adds a T5-style relative-position bias to the attention scores, and with `causal_in_time=True` it also masks future steps;
  - there is no feed-forward branch: the value path is linear layer, attention average, linear layer.
- Space RoPE (`walrus/models/shared_utils/lr_rope_temporary.py`):
  - `rotate_half` pairs adjacent channels $(0,1), (2,3), \dots$ (line 47), the same pairing as U(1), and the frequencies are repeated per pair (line 350);
  - `RotaryEmbedding(head_dim // 4)` per axis, three axes, starting at index 0, so the first $3/4$ of each head is rotated;
  - pairs stay whole only if `head_dim // 4` is even, i.e. `head_dim` is a multiple of 8.
- Drop-path: the rate grows linearly from 0 to `model.drop_path` over the blocks (`isotropic_model.py` line 81). timm's `DropPath` sets a sample's whole branch output to zero (and rescales the rest).
- Encoder and decoder: hMLP-style, with stride adjusted to hit a target internal resolution (`vstride`). `model.projection_dim` and `model.intermediate_dim` set their widths.
- Patch jittering (`model.jitter_patches=True` by default) randomly shifts the input before tokenisation each step.
- The PT9 substrate (`Runs/PT9_2d/pt9_substrate.py`) is the standard set of settings for this experiment (§8.2). Notable pins:
  - `optimizer=adam optimizer.lr=2.e-4`, `trainer.grad_acc_steps=4`, `trainer.clip_gradient=10`, `data.module_parameters.batch_size=2`;
  - `data.module_parameters.n_steps_input=6`, `min_dt_stride=1`, `max_dt_stride=5`, `max_samples=2000`;
  - `lr_scheduler=inv_sqrt_w_sqrt_ramps`, `model.drop_path=0.05`, `trainer.enable_amp=False`;
  - `model.projection_dim=48`, `model.intermediate_dim=352`, `model.groups=16`, `model.override_dimensionality=3`, `data/field_index_map_override=full_well_field_index`;
  - `++model.use_periodic_fixed_jitter=True` and `++model.input_field_drop=0.0`, as in upstream's pretraining script;
  - `trainer.max_rollout_steps=60`, `trainer.rollout_val_frequency=5`, `trainer.val_frequency=2`, `trainer.short_validation_length=20`;
  - `++trainer.debug_mode=True`. Its only effect is to cap every validation and test pass at `short_validation_length` batches. Without it, the last epoch runs full validation and full-trajectory rollouts on every validation trajectory, which takes much longer. Use it while training, and run full validation separately on the checkpoints that matter;
  - `seed=0`. On `addseed`, weight init and every random draw in epoch $e$ on rank $r$ are functions of (seed, $r$, $e$).
- A short test pass runs at the end of every finished run, and there is no setting to skip it. Don't use its `test/...` scores to compare variants (§6).
- `data.module_parameters.max_samples` caps the number of micro-batches per rank per epoch, so it fixes the epoch length.
- Outputs go to `experiment_dir/<run name>/<n>/`:
  - `checkpoints/` (with `best` and `last` links);
  - `viz/loss_dicts/*.pkl` (per-epoch train, validation and rollout losses, and time logs);
  - `viz/<dataset>/rollout_losses/epoch_*/` (`.npy` per-step rollout losses).
  - `Tools/run_logs/readers.py` and `plots.py` in the repo read these; use them rather than writing new readers.
- W&B: use `logger=wandb logger.wandb_project_name=u1-symmetry-experiment`, so the thesis dashboards stay clean, with `WANDB_MODE=offline` on Ulysses (§1.2). `logger=none` is fine for smoke tests.
- `data_workers` defaults to 14. Multi-GPU FSDP runs on Leonardo hit a rare hang in DataLoader workers around checkpoint saves. A single-GPU run is unlikely to see it, but if a run goes silent, suspect the DataLoader workers and try fewer of them. The timing runs used 8 workers on 10 CPUs.

---

## 3. Motivation (why this experiment exists)

### 3.1 The idea from Iqbal et al. (2026)

Iqbal, Keller, Song, Miyato & Welling, "Spontaneous symmetry breaking and Goldstone modes for deep information propagation" (arXiv:2605.14685; code: https://github.com/nabiliqbal/ssb-goldstone-deep-info-prop).

How the hidden layers are built:
- Hidden neurons are grouped in pairs, each read as a 2D arrow (a complex number).
- Each hidden layer is $z^{l+1} = W\, \phi(z^l)$ (paper eq. 4): the radial nonlinearity, then a linear map made of $2 \times 2$ blocks $\begin{pmatrix} w_1 & w_2 \\ -w_2 & w_1 \end{pmatrix}$, i.e. multiplication by a complex number (scale and rotate). It has no bias.
- The nonlinearity is a radial tanh. It squashes each arrow's length with tanh and keeps its direction: $\phi(z) = \tanh(|z|)\, z/|z|$.
- So every hidden layer is U(1)-equivariant: rotating every pair by the same angle at the input rotates the output by the same angle.
- The input and output layers are ordinary `nn.Linear` layers with bias, and break the symmetry. The task (MNIST, Fashion-MNIST) has no symmetry. The symmetry is purely an internal design tool.

The two phases:
- Unbroken phase ($\sigma_w < 1$): arrow lengths shrink to zero with depth, and information is lost.
- Symmetry-broken phase ($\sigma_w > 1$): lengths settle at a non-zero value, the order parameter $c^\star$. At small $c$, $c^{l+1} = \sigma_w^2 c^l$ (eq. 9).
- Here $\sigma_w$ is the initial weight scale, $\sigma_w = \mathrm{std} \cdot \sqrt{N}$, with std the standard deviation of $w_1$ and $w_2$ and $N$ the number of real features (`std_scan.py`).

The Goldstone mode: in the broken phase, the phase $\varphi$ of the covariance between two inputs' representations is exactly conserved from layer to layer (eq. 11). Its magnitude still decays, but slowly, over "many tens of layers" (eq. 12). Information and gradients travel along this flat direction through great depth. One component of the input–output Jacobian equals an order parameter, so it stays $O(1)$ at any depth in the broken phase (eq. 7).

What the paper shows:
- 100-layer MLPs train without LayerNorm, BatchNorm or skip connections, but only for $\sigma_w > 1$. The control, with the same radial tanh but generic weights, stays near chance (Fig. 3).
- $O(k)$ generalisations (blocks of $k$ neurons) do better and give a rank floor of $k$.
- U(1) RNNs and GRUs remember longer. In the U(1) GRU, the gates are real functions of the invariant $|h|$ (eq. 14).
- A preliminary U(1) convolutional RNN shows long-lived vortices.

What the paper does not do: transformers. Footnote 3 notes that in transformers different neurons are related by permutation symmetry, and the authors leave that open.

### 3.2 Why Walrus

Walrus (McCabe et al., arXiv:2511.15684) is a 1.3B-parameter space-time-factorised transformer that emulates physical fields autoregressively, trained on The Well (arXiv:2412.00568).

Stabilisers. Walrus relies on exactly the tools the SSB approach might replace or complement:
- a normalisation layer at the start of every block (`RMSGroupNorm`; see §2.2 for what it really does);
- QK-normalisation (LayerNorm on q and k per head) in both space and time attention, "to improve training stability" (paper §3.1, citing Dehghani et al. 2023);
- residual connections;
- layer-scale initialisation (output projections scaled by about $10^{-6}$);
- drop-path.

Symmetry enters only through the data:
- 2D data embedded in 3D, with $90^\circ$ rotation and reflection augmentation that transforms vector and tensor fields correctly;
- patch jittering (random shifts before tokenisation), which cancels aliasing in expectation. It reduced median long-horizon VRMSE by 54%, and cut datasets with unstable rollouts from 10 to 3.

Iqbal's conclusion contrasts this "task/data symmetry" use of equivariance with his "internal symmetry as an information-propagation tool".

Rollouts. Walrus's weak point is error building up over long autoregressive rollouts. A rollout applies the same learned step many times, which is analogous to depth.

### 3.3 The questions (keep them small)

- Q1 (initialisation): if the processor's hidden channels are made U(1)-equivariant, is there a transition in $\sigma_w$, with non-zero mean pair length deep in the processor above it? Where does it sit for a full Walrus block (it need not be at $\sigma_w = 1$; §4.3)? Do gradients reach the first block without normalisation or residuals?
- Q2 (trainability): does a U(1) processor without normalisation and without residual connections train on one Well dataset, where the same processor with unconstrained (generic) weights fails? How do both compare with the ordinary Walrus processor with its stabilisers?
- Q3 (rollouts, exploratory): on that dataset's validation trajectories, how does rollout error grow with the number of steps for each variant? Does the field blur (lose high-wavenumber energy) or blow up? Is there a systematic position (phase) drift of moving structures?

A "yes" to Q2 alone would be interesting. Q3 is a bonus: with the short training planned here, rollout errors may be dominated by undertraining, so treat Q3 results as indicative only. A clean "no" is also a valid, reportable result.

---

## 4. Background reasoning (check it; don't trust it)

### 4.1 Why pairing helps (toy)

- Scalar network: $x \mapsto \tanh(2x)$ sends $0.5$ and $0.8$ to the same fixed point, $0.957$. The difference shrinks about $\times 0.17$ per layer, so the input is forgotten.
- Arrow version: a complex weight (scale 2, rotate $\alpha$), then radial tanh. Lengths $0.5$ and $0.8$ both go to $0.957$, but the $40^\circ$ angle between them is kept exactly.
- With an ordinary $2 \times 2$ real matrix instead, the angles are pulled to the matrix's preferred direction, and the $40^\circ$ gap dies ($40^\circ \to 25^\circ \to 14^\circ \to 8^\circ \dots$).

The symmetry is what keeps the angle direction flat.

A general fact, for any U(1)-equivariant map $f$, attention included: differentiating $f(e^{i\alpha} z) = e^{i\alpha} f(z)$ at $\alpha = 0$ gives $J_f \cdot (i z) = i f(z)$. The Jacobian along the global-rotation direction has the size of the output, so this gradient path cannot vanish while the output is non-zero. This is the reasoning behind the paper's eq. 7.

### 4.2 Making a Walrus block U(1)-equivariant, piece by piece

The global rotation $R(\theta)$ rotates every channel pair $(2i, 2i+1)$ of every token by the same $\theta$. The guiding rule: make each sub-block look like the paper's layer, $W\, \phi(z)$ with bias-free U(1) $W$, and keep Walrus's structure wherever it is already equivariant. The code facts behind each item are in §2.2.

Needs changing:
- Linear projections (time `input_head` and `output_head` as $1 \times 1$ maps over channels; space fused FF+QKV, `ff_out`, `attn_out`): use bias-free U(1) layers.
  - A real linear map commutes with $R(\theta)$ exactly when each $2 \times 2$ block is $\begin{pmatrix} a & -b \\ b & a \end{pmatrix}$ (Schur's lemma for $SO(2)$).
  - A bias $b$ would need $R(\theta) b = b$ for all $\theta$, so $b = 0$. All of these layers have biases except `attn_out`.
  - Every split must fall on whole pairs. At `hidden_dim` 512, `mlp_dim` 768 and 16 heads (`head_dim` 32), the fused split (768, 512, 512, 512), the heads, and the time block's q, k, v split within each head's 96 channels (at 32 and 64) are all even.
- Block input (the `norm1` slot of both sub-blocks):
  - In the no-norm variants (D, E, G), put the radial tanh $\phi$ here. Without it, the time sub-block and the space attention path are linear in the values (softmax weights are bounded and sum to 1), so nothing caps the signal on those paths (§4.3, risk 7).
  - `RMSGroupNorm` is not equivariant, even without its affine weight (it divides each channel by its own spatial RMS; measured error 0.34). Variant C uses a `U1RMSNorm` instead: for each pair, $z \mapsto g_p\, z / \sqrt{\langle |z|^2 \rangle_\text{space} + \epsilon}$, with one learnable scalar $g_p$ per pair and no bias.
- SwiGLU: not equivariant, because element-wise gating bends arrows.
  - Replace it with $\phi$ on all `mlp_dim` channels; then `ff_out` takes `mlp_dim` inputs (768, no halving). The FF path becomes $W_2\, \phi(W_1\, \phi(x))$, two paper-style layers.
  - Optional ablation: a phase-invariant gate in the style of the paper's U(1) GRU (eq. 14). Split the FF channels into value pairs $u$ and gate pairs $g$, and output $u \odot \sigma(a |g| + b)$ with real $a$, $b$ acting on the invariant $|g|$. This is closer to Walrus's gated FF, but it does not saturate, so it may not give the broken-phase fixed point.
- QK LayerNorm (space and time): not equivariant, because it subtracts the channel mean (which depends on direction) and has per-channel affine weights.
  - Replace it with a per-head RMS normalisation with no per-channel affine, times one learnable scalar per head (initialised to 1): $q \mapsto s_h \sqrt{d}\, q / \|q\|$, and the same for $k$. This is equivariant because $\|R q\| = \|q\|$.
  - Keep a q/k normalisation rather than removing it. Its job is to bound the attention logits (Dehghani et al. 2023), which is a different failure from signal propagation through depth; removing it would mix the two in the D-against-G test.
  - This is cosine attention with a learned scale (as in Swin V2). It matches the original logit scale at initialisation (unit RMS per channel, then the usual $1/\sqrt{d}$). The attention pattern also no longer depends on the overall amplitude.
- Drop-path: set it to 0 in every variant. In a block without a residual, `DropPath` zeroes a sample's whole representation, and with bias-free U(1) layers that zero stays zero all the way to the decoder. Using 0 everywhere, A included, keeps the comparison fair. This is the one PT9 setting changed for every variant.
- Layer-scale init (about $10^{-6}$ on output projections): equivariant, but it must be off in the no-residual variants. Without a residual, multiplying each block's output by $10^{-6}$ kills the signal. Use the $\sigma_w$ init (§7) when residuals are off.

Already equivariant, unchanged:
- Attention score $q \cdot k$: invariant. The real dot product over pairs equals $\mathrm{Re}(\bar{q} \cdot k)$, which does not change when q and k rotate together.
- Softmax-weighted sum of $v$: equivariant. A weighted average (with real weights) of rotated arrows is the rotated average.
- Heads: equivariant if each head holds whole pairs, so `head_dim` must be even.
- Space RoPE: equivariant. It rotates adjacent pairs, the same pairing as U(1), and rotations in the same plane commute. The rotated slice is the first $3/4$ of each head, so `head_dim` must be a multiple of 8 (32 is: 8 channels per axis). Test it directly (§7, test 4).
- Time block relative-position bias and causal mask: they act on the scores, which are invariant.
- Residual connection: equivariant (arrow + arrow). It is an ablation switch, not a symmetry problem.
- The periodic roll between blocks: spatial, so it commutes with the channel rotation.

Left ordinary on purpose:
- Encoder and decoder (hMLP, vstride). They play the role of Iqbal's `linear_in` and `linear_out`, turning physical fields into arrows and back.
- Patch jittering: leave it on in all variants. It is a spatial operation, unrelated to the channel-pair symmetry; turning it off would confound the comparison. An optional jitter-off ablation is allowed if time permits.
- Delta prediction and the input/output normalisation.

### 4.3 Why symmetric pieces might not be enough (the main risks)

1. Averaging shortens arrows. Attention averages value arrows across tokens. Arrows pointing different ways partly cancel, which pushes lengths towards 0, back into the unbroken phase. So the critical $\sigma_w$ for a whole block need not be 1.
   - A rough mean-field estimate (my own, linearised at small amplitude, with $\phi(z) \approx z$ and independent branches). Let $\alpha$ be the fraction of value power that survives the attention average: 1 if the attended tokens agree, smaller if they differ.
     - Time sub-block gain: $\sigma_w^4\, \alpha_t$ (two linear layers and one average).
     - Space sub-block gain: $\sigma_w^4 (1 + \alpha_s)$ (FF plus attention, run in parallel and summed).
     - Whole block: $\sigma_w^8\, \alpha_t (1 + \alpha_s)$, so the transition is at $\sigma_c = \big[\alpha_t (1 + \alpha_s)\big]^{-1/8}$.
     - Examples: $\alpha_t = \alpha_s = 1$ gives 0.92; $\alpha_t = 1, \alpha_s = 0$ gives 1.0; $\alpha_t = \alpha_s = 0.25$ gives 1.16. Consecutive frames are similar, so $\alpha_t$ is probably near 1, but $\alpha_s$ is unknown.
   - The parallel FF branch is a per-token path that does not average, which helps keep lengths up. It is also a difference from the paper's setup; note it in the report.
   - The §8.3 diagnostics decide where the transition really is.
2. Two kinds of information.
   - The protected angle is shared by all tokens of a sample: one global rotation per sample. Attention never mixes samples, so each sample keeps its own U(1), and the paper's two-input argument should carry over (to be measured, §8.3).
   - It distinguishes inputs, not tokens within an input.
   - Tokens becoming alike (rank collapse; Dong et al. 2021; Noci et al. 2022) is not obviously prevented. The paper's rank floor is on the representation, not on tokens. The parallel FF branch helps here too, since Dong et al. show that per-token MLPs slow rank collapse.
3. Lengths get pinned. In the broken phase all pair lengths settle near one value, so amplitude information can't sit in lengths deep in the network (at least at initialisation). Physical fields need amplitudes, so they must be carried by relative phases and by which channels are active.
4. Errors persist, too. Along a flat direction, errors neither grow nor shrink. That may mean slow drift instead of blow-up, but also no self-correction.
5. Equal width means fewer parameters. A U(1) linear layer $N \to N$ has $N^2/2$ free parameters, against $N^2$. At H512/M768, an original block has 2,693,632 parameters, and a U(1) block about 1.44 M (the FF output layer grows from 384 to 768 inputs without SwiGLU, but is halved). So the 6-block processor goes from about 16.2 M to about 8.7 M; the encoder and decoder do not change. These are my counts from the layer shapes (the same formula gives exactly the measured 6,295,248 per block at H768/M1360); report the printed counts (§7, test 6), processor-only and total.
6. Walrus isn't recurrent in latent space. Each rollout step re-encodes the predicted field, so the symmetric processor acts within a step (depth), not across steps. Across steps there is already a residual at the field level, because Walrus predicts deltas (§2.2). Q3 therefore tests indirect effects only. A latent-recurrent emulator would test memory across steps directly; that is out of scope, but mention it in `RESULTS.md` as a next step.
7. Linear paths. The time sub-block and the space attention branch have no nonlinearity on the values. Without a $\phi$ at the block input, those paths scale linearly with the input, so nothing caps them. With one $\sigma_w$ for all layers, a stable non-zero length would then need gain above 1 at small amplitude but below 1 at large amplitude. By the estimate in risk 1, that leaves only about $0.92 < \sigma_w < 1$ if averaging loses nothing, against "any $\sigma_w > 1$" in the paper. The $\phi$ at each sub-block input (§4.2) removes this risk.
8. Depth. 6 blocks is about 24 linear layers in series, against the paper's 100 hidden layers. The D-against-G gap may be small or absent at this depth, especially if G happens to sit near its own critical point. Deeper D and G runs (§8.2) and the $\sigma_w$ sweep are how to see the effect, if there is one.

---

## 5. Step 1: download, read, and reason (before writing code)

Status on 2026-12-06: the Iqbal paper (§1–4) and its code, and the Walrus paper's §3.1, have been read; the design in §4.2 and §7 is based on them. The other papers have not been re-read.

1. Download the papers into `u1_experiment/papers/` (gitignored; 2605.14685 and 2511.15684 are already there). Use `https://arxiv.org/pdf/<id>`, one request every few seconds, from the login node. Copies also exist on the user's laptop at `~/Projects/CVs_and_Applications/PhD_UvA_Symmetries_DL/literature/`. To extract text, `pypdf` is installed in the environment.
   - Papers, and what to read in each:
     - 2605.14685, Iqbal et al. 2026, "Spontaneous symmetry breaking and Goldstone modes for deep information propagation": all of §1–3, the appendix on RNNs and the conv-RNN, the conclusion, footnote 3.
     - 2511.15684, McCabe et al., "Walrus": §3 (architecture, normalisation, patch jittering, augmentation), App. B, rollout results.
     - 2412.00568, "The Well": the card for `planetswe`.
     - 1611.01232, Schoenholz et al. 2017, "Deep Information Propagation": the "edge of chaos" baseline the SSB paper extends.
     - 2103.03404, Dong et al. 2021, "Attention is Not All You Need: Pure Attention Loses Rank Doubly Exponentially with Depth": rank collapse.
     - 2206.03126, Noci et al. 2022, "Signal Propagation in Transformers ... Rank Collapse": rank collapse, query/key gradients.
     - 2302.05442, Dehghani et al. 2023, "Scaling Vision Transformers to 22 Billion Parameters": QK normalisation and why it is needed.
     - 2111.09883, Liu et al. 2022, "Swin Transformer V2": scaled cosine attention, the basis of the head-RMS q/k normalisation in §4.2.
     - 2302.10322, He et al. 2023, "Deep Transformers without Shortcuts": the existing "no skips, no norms" transformer baseline.
     - 2505.24333, Giorlandino & Goldt 2025, "Two failure modes of deep transformers ...": rank and entropy collapse, phase diagrams at init.
     - 2503.10622, Zhu et al. 2025, "Transformers without Normalization" (DyT): a tanh-based norm replacement; the $\phi$ at the block input is a radial cousin of it.
     - 2104.09864, Su et al., "RoFormer": RoPE as pairwise rotation.
     - 2305.13035, Alabdulmohsin et al. 2023, "Getting ViT in Shape": the user's thesis method (shape-optimal scaling). Only if relevant to interpreting depth effects.
     - 2608.14308, Neogi & Iqbal 2026, "Information Spreading in Diffusion Models from Effective Field Theory": context only (the PI's other line; its conclusion asks about transformers).
     - 2410.13821, Miyato et al., "Artificial Kuramoto Oscillatory Neurons": context, the group's oscillator and attention work.
     - 2306.09827, Eilers & Jiang 2023, "Building Blocks for a Complex-Valued Transformer Architecture": a complex attention toolbox.
     - 2607.22351, IQ-JEPA 2026 (Hermitian, U(1)-equivariant attention for ultrasound): U(1)-equivariant attention, used for a data symmetry.
2. Iqbal's code is cloned at `u1_experiment/ref/ssb-goldstone/` (commit `18bb671`, gitignored). It has no licence: do not copy its code into the Walrus repo. Write your own implementation, which is a few lines, and cite the paper. Facts taken from it: `U1Linear` assembles the weight from `w1` and `w2` with `std`; `RadialTanh` uses $\tanh(r)/(r + \epsilon)$; the generic control is `U1Block(U1_linear_layers=False)`, which keeps `RadialTanh`; $\sigma_w = \mathrm{std} \cdot \sqrt{N}$ with $N$ the number of real features.
3. Read the Walrus code paths you will touch. Section 2.2 summarises them; confirm anything you rely on.
   - `walrus/models/isotropic_model.py` (encoder, processor blocks, decoder; jitter; forward);
   - `walrus/models/spatiotemporal_blocks/space_time_split.py`;
   - `walrus/models/spatial_blocks/full_attention.py`;
   - `walrus/models/temporal_blocks/axial_time_attention.py`;
   - `walrus/models/shared_utils/normalization.py`;
   - `walrus/models/shared_utils/lr_rope_temporary.py`;
   - `walrus/configs/model/{isotropic_model,debug}.yaml` and `walrus/configs/model/processor/`;
   - `walrus/configs/data/Leonardo_planetswe.yaml`;
   - `walrus/configs/trainer/defaults.yaml` (rollout validation: `rollout_val_frequency`, `short_validation_length`, `max_rollout_steps`; VRMSE);
   - `walrus/trainer/training.py` (`rollout_model`, `validation_loop`, `rollout_losses/*.npy`).
4. Write `u1_experiment/NOTES.md`:
   - (a) a half-page summary of the mechanism in your own words;
   - (b) any errors you find in §2–§4 of this plan;
   - (c) the exact list of modules you will add, and of any existing files you would need to change, with the reason for each (rule 0.2). §7 is the proposal; confirm it with the user;
   - (d) the dataset and why (§6), plus the Ulysses facts from §1.2;
   - (e) the run list, with estimated GPU-hours based on the timing run (§1.5, test 3, and §8.2).

   Stop and show the user (c) and (e) before step 2.

---

## 6. The dataset

Use `planetswe` (download in §1.4). The user chose it over the earlier `turbulent_radiative_layer_2D` for its rollout stability. Reasons:
- Rollouts: the dataset card says the system "becomes stable making this a good system for exploring long run stability of models". A dataset whose rollouts can stay stable leaves room to see differences between variants, rather than all of them blowing up.
- Long trajectories: 3,024 steps each, stored as three 1,008-step files, so one rollout can run up to about 1,000 steps within a file (TRL2D allowed at most about 95). PT9 validates over 60 steps during training (`trainer.max_rollout_steps=60`); re-evaluate the checkpoints that matter over much longer rollouts, several hundred steps.
- It is a flow with moving structures (rotating shallow water with Earth-like topography and daily and annual forcing), so the phase-drift metric (§8.5) applies, along longitude.
- It is in the user's PT9 mixture, so the thesis models have trained on it.
- A data config already exists (`Leonardo_planetswe`) and works with a `well_base_path` override.

Its costs:
- 185.8 GB to download (it fits; §1.4), and $256 \times 512$ is about 2.7 times the pixels of TRL2D. Whether that means more tokens depends on how the encoder's stride adapts; the new timing run (§8.2) will tell.
- Only 40 trajectories in total. The validation split has 4 initial conditions (12 files, 3 segments each), so it is small, and segments of the same initial condition are not independent. Report spread across the 4 initial conditions, not just means.
- The forcing has a daily (24-step) and annual (1,008-step) cycle. With `n_steps_input` 6, the model cannot see where in the cycle it is from a short window alone, which may limit long rollouts for every variant equally.
- The grid is latitude $\times$ longitude on a sphere, so cells near the poles are much smaller than at the equator. Keep this in mind when reading spectra (§8.5).

The earlier choice, `turbulent_radiative_layer_2D`, stays downloaded as a fallback. If long rollouts on a simpler system are ever needed, the Gray–Scott gliders file (§1.4) is another option. Ask the user before switching.

Use one dataset only. Train on its train split and evaluate on its validation split. Don't use the test split to compare variants; at most, evaluate the single best variant on it at the very end. Walrus runs a short test pass automatically at the end of every run, so its `test/...` numbers will exist: ignore them in the comparison. With so few validation trajectories, report spread across trajectories, not just means.

---

## 7. Step 2: implement (new files; don't break the original model)

Agreed with the user on 2026-12-06:
- the block design in §4.2 for D, and the same for G with unconstrained weights (radial tanh kept);
- `drop_path` 0 in every variant;
- the code layout below (new files only, under `walrus/models/u1/`, plus two new config files);
- the fast path (§8.2): code and unit tests first, then timing, init diagnostics, and short runs of A, D and G in parallel, before any full-length runs or B and C.

Layout:
- `walrus/models/u1/layers.py`: `U1Linear`, `RadialTanh`, `U1RMSNorm`, `HeadRMSNorm`.
- `walrus/models/u1/space_block.py`: a configurable copy of `FullAttention`.
- `walrus/models/u1/time_block.py`: a configurable copy of `AxialTimeAttention`.
- New Hydra files `walrus/configs/model/processor/space_mixing/u1_full_attention.yaml` and `walrus/configs/model/processor/time_mixing/u1_axial_time_attention.yaml`, selected with `model/processor/space_mixing=u1_full_attention` and so on.
- Alternative that adds nothing under `walrus/`: keep the modules in `u1_experiment/models/` and set `_target_` and the flags from the command line. It works, but the run commands get long.
- No existing file changes. Variant A runs on the existing classes.

The layers:
- `U1Linear`: bias-free, with the weight assembled from $(w_1, w_2)$ blocks. Applied over channels, so it also replaces the time block's $1 \times 1$ convolutions.
  - Init in the no-residual variants: $w_1, w_2 \sim \mathcal{N}(0, \mathrm{std}^2)$ with $\mathrm{std} = \sigma_w / \sqrt{N_\text{in}}$, where $N_\text{in}$ is the number of real input channels (512, or 768 for `ff_out`). One $\sigma_w$ for the whole processor, as in the paper. With this convention one layer multiplies the mean square of its input by $\sigma_w^2$, for U(1) and generic weights alike.
  - Init in the residual variants with layer-scale (C): the same variances as the real layers they replace, with the $10^{-6}$ layer-scale on the output layers.
- `RadialTanh`: $\tanh(r)/r$ per pair. Make it safe as $r \to 0$, with an epsilon or a series expansion.
- `U1RMSNorm`: one RMS per pair over $|z|^2$ and over space; one learnable scalar per pair; no bias. Do not reuse `RMSGroupNorm` (§4.2).
- `HeadRMSNorm`: $s_h \sqrt{d}\, q / \|q\|$ per head, with one learnable scalar $s_h$ per head and no per-channel affine.

Flags on both blocks:
- `weights`: `u1`, `generic` (unconstrained real, bias-free, same std convention) or `original` (Walrus's layers with biases);
- `block_input`: `rms_group_norm`, `u1_rms_norm`, `radial_tanh`, `elementwise_tanh` or `none`;
- `ff_activation` (space block): `swiglu`, `radial_tanh`, `elementwise_tanh` or `invariant_gate`;
- `qk_norm`: `layernorm` or `head_rms`;
- `use_residual`, `use_layer_scale`, `init_sigma_w`.
- The blocks accept and ignore the `norm_layer` argument that `SpaceTimeSplitBlock` passes. `channel_mixing` stays identity.

Unit tests (`u1_experiment/tests/`, pytest). All must pass before any training.
1. Each U(1) module: $\|f(Rx) - R f(x)\| / \|R f(x)\| < 10^{-5}$ in fp32, for random global rotations of the channel pairs (all tokens, all positions, the same angle).
2. A whole stack of U(1) processor blocks, without encoder or decoder: the same test. For a deep stack, allow up to about $10^{-4}$ and note it.
3. Negative controls, each with relative error of order 1:
   - the original Walrus block;
   - `RMSGroupNorm` with `affine=False` (expected about 0.3);
   - the generic control G.
4. RoPE commutes with the global rotation, tested directly, at `head_dim` 32.
5. Faithful copies: the configurable blocks in A settings (`weights=original`, `block_input=rms_group_norm`, `swiglu`, `layernorm`, residual and layer-scale on), loaded with the same weights as `FullAttention` and `AxialTimeAttention`, give identical outputs.
6. The parameter count for each variant, printed, processor-only and total.

---

## 8. Step 3: experiments

### 8.1 Variants

All variants share the encoder and decoder, the data, the PT9 settings (§8.2), the number of steps and the seed handling. `drop_path` is 0 in every variant (§4.2).

| ID | Weights | Block input | FF | Q/K | Residual | Layer-scale | Role |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | original | `RMSGroupNorm` | SwiGLU | LayerNorm | yes | yes | Walrus baseline, existing code |
| B | original, with biases | none | SwiGLU | LayerNorm | no | no | plain control; expected to fail at depth |
| C | U(1) | `U1RMSNorm` | $\phi$ | head RMS | yes | yes | "symmetric, with stabilisers" |
| D | U(1) | $\phi$ | $\phi$ | head RMS | no | no | the key test |
| G | generic, bias-free | $\phi$ | $\phi$ | head RMS | no | no | the control for D: only the weight constraint differs |
| E (optional) | U(1) | $\phi$ | $\phi$ | head RMS | yes | no | separates symmetry from residual |
| G2 (optional) | generic, bias-free | element-wise tanh | element-wise tanh | head RMS | no | no | generic weights and a generic nonlinearity |

- D against G is the main comparison, as in the paper's Fig. 3. G keeps the radial tanh, following the paper's control (`U1Block(U1_linear_layers=False)`). The earlier version of this plan used an element-wise tanh for G, which changed two things at once; that is now G2.
- B differs from D in several ways at once (weight structure, SwiGLU, biases, QK LayerNorm, parameter count), so a D-versus-B gap alone can't be credited to the symmetry.
- For D and G, choose $\sigma_w$ from the init diagnostics (§8.3), then train the best one or two values. Fix the rule for choosing G's $\sigma_w$ before seeing any training result: train G at D's chosen value, and also at G's own best value by the same diagnostic.
- Variant F (parameter-matched D, $\sqrt{2}$ wider) would need a width near $512\sqrt{2} \approx 724$ that keeps `head_dim` a multiple of 8 with 16 heads, such as 640 or 768. Add it only if D and G differ.

### 8.2 Scale and budget

- Model, chosen by the user: `hidden_dim` 512, 6 processor blocks, `mlp_dim` 768, 16 heads (`head_dim` 32).
  - This is a nudge from the smallest grid shape, H416/L6/M768, which was trained for 100 epochs on the PT9 mixture (`Runs/PT9_2d/corner_runs_report.ipynb`). With 16 heads, H416 gives `head_dim` 26, which breaks the U(1) RoPE rule (§4.2). H512 is a grid width and gives `head_dim` 32.
  - H512/L6/M768 itself was not one of the two trained grid shapes, so check its rollouts with the baseline run (step 1 below) before building on it.
  - Processor parameters with the original blocks: 2,693,632 per block, about 16.2 M for 6 blocks (my count from the layer shapes, §4.3 risk 5). The encoder and decoder add more; the timing run prints the total.
- Settings: the PT9 substrate (§2.2) on one GPU, with only these changes: `distribution=local`, `server=local`, `data=Leonardo_planetswe` with `data.well_base_path=/scratch/sshamsi/the_well/datasets/`, `drop_path` 0, the model shape above, and logger `wandb` offline with project `u1-symmetry-experiment`. `u1_experiment/timing_pt9.sh` is the template; it still has the TRL2D data and the H768 shape, so update it first.
- Depth: 6 blocks for the main comparison, as in the grid shape. At 6 blocks the D-against-G effect may be too small to see (§4.3, risk 8). If the init diagnostics or the first runs show no difference, propose deeper D and G runs (for example 12 or 24 blocks at the same width) to the user. The narrower model makes depth cheaper than it was at H768.
- Precision: fp32 for all variants.
- Seeds: 1 for the first pass; 2–3 for D and G if the first pass shows a difference.
- Cost, measured on 2026-12-06 on `planetswe` (one P100, PT9 settings, see `LOG.md`): 0.95 s per micro-batch of 2 for A, 0.88 s for D and G; GPU memory 5.6–6.9 GB, so no gradient checkpointing. A PT9-style epoch of 2,000 micro-batches is $2000 \times 0.95\,\text{s} \approx 32$ min of training. Rollout validation costs about 0.6 s per step per batch, so 60 steps $\times$ 20 batches is about 13 min. Init diagnostics (§8.3) on `planetswe`: $\sigma_c$ between 0.69 and 0.96; D keeps the rotated-input phase exactly, G does not; token similarity reaches 0.97–1.00 by block 6 in D and G (rank collapse at init); $\sigma_w = 1.33$ chosen for D and G.
- Cost (history): before measuring, the plan said: not yet measured. The H768/L12 timing on TRL2D (§1.5) no longer applies. First redo the timing run on `planetswe` at H512/L6/M768 (original blocks, a few minutes on one P100), check GPU memory and whether gradient checkpointing is needed, and then estimate:
  - seconds per micro-batch of 2 and per optimiser step (4 micro-batches);
  - minutes per PT9-style epoch of 2,000 micro-batches;
  - samples per 12 h job.
- Order of work (the user chose the fast path; the earlier order, a 12 h A baseline alone first, is dropped):
  1. Timing run, init diagnostics (§8.3), then short runs of A, D and G in parallel, a few hours each on one GPU each. Decide on full-length runs, and on B and C, after seeing them. The original first step, kept for reference: the baseline: variant A for one 12 h job, with rollout validation at 60 steps. Check that its rollouts are sensible before building the variants. Ask before submitting the baseline (rule 0.3).
  2. Init diagnostics (§8.3) for D, G and the others: minutes each.
  3. B, C, D, G at 6 blocks, one seed, the same length as A. Up to 16 GPUs exist on `gpu2`, so these can run in parallel when the queue allows.
  4. Optional: deeper D and G, second $\sigma_w$ for D and G, a 3-value learning-rate sweep, extra seeds, E and G2.
  5. Ask the user before each launch, with the job list and GPU-hours (rule 0.3).

### 8.3 Diagnostics at initialisation (cheap; do before training)

For each variant, depth and $\sigma_w$, with one batch of real data, record per processor block:
- the mean pair length of hidden states, U(1)'s order parameter. For ordinary blocks, report it anyway, pairing channels $(2i, 2i+1)$;
- token similarity: the mean cosine similarity between different tokens of the same sample (1 means rank collapse);
- two-input overlap: $|C|$ and $\arg C$, where $C = \sum \bar{z}_a z_b / (\|z_a\| \|z_b\|)$, for pairs of different samples, and for a sample against its globally rotated hidden input (a sanity check);
- the attention entropy per head, in space and time (near 0 means attention has collapsed onto one token; near $\log n$ means uniform);
- the measured averaging fractions $\alpha_t$ and $\alpha_s$ (§4.3, risk 1), to test the mean-field estimate;
- the gradient norm per block for one backward pass.

Sweep $\sigma_w$ on a log grid of about 8 values from 0.5 to 5 for D and G. These diagnostics cost almost nothing, and the transition for a Walrus block may not sit at 1 (§4.3, risk 1). Plot the quantities against block index. This answers Q1.

### 8.4 Training

Use the existing Walrus trainer and Hydra configs, with new `model/processor/...` config files (§7). Use `++trainer.debug_mode=True` during training (§2.2). Record:
- the loss curve;
- the short validation VRMSE;
- any NaN or Inf events;
- step time.

Also compute two reference floors once, on the same validation windows:
- persistence ($u_{t+1} = u_t$, which is what a model that outputs a zero delta does);
- the encoder and decoder alone, without processor blocks, if the model allows `processor_blocks=0` (check first).

A variant "trains" only if it clearly beats persistence. Define the margin before looking at the results.

### 8.5 Rollout evaluation on the validation split (Q3, exploratory)

Use Walrus's rollout validation (`rollout_model` / `validation_loop`), with `max_rollout_steps` 60 during training and several hundred steps when re-evaluating chosen checkpoints (§6). For each variant, save:
1. VRMSE against rollout step (median and interquartile range over trajectories), on log-linear axes, with persistence as a reference curve. Fit $\log(\mathrm{VRMSE})$ against step: a straight line means exponential growth.
2. The count of unstable rollouts ($\mathrm{VRMSE} \ge 1$, as in the Walrus paper).
3. Blurring: the power spectrum of predicted and true fields at a few rollout steps. Report the ratio in the top third of wavenumbers. On the latitude–longitude grid only longitude is periodic, so use 1D spectra along longitude for each latitude row, averaged over a band of latitudes away from the poles, rather than a radial average. (Spherical harmonics would be the exact choice; the longitude spectra are simpler and enough here.)
4. Phase and position drift, along longitude: per wavenumber $k$, the phase difference between the Fourier coefficients of prediction and truth, against rollout step. Separately, the amplitude ratio $|\hat{u}_\text{pred}| / |\hat{u}_\text{true}|$. Classical numerics calls these dispersion and dissipation errors.
5. The hidden-state order parameter during the rollout: mean pair length per block at steps 1, 30 and 60, and at the longest re-evaluated step. Does the trained U(1) model stay in the broken phase?

---

## 9. Step 4: report (`u1_experiment/RESULTS.md`)

- Setup: dataset, resolution, model sizes and parameter counts (processor-only and total), steps, precision, seeds, GPU type and GPU-hours used.
- Q1: the initialisation plots and a one-paragraph reading, including where the $\sigma_w$ transition sits, compared with the estimate in §4.3.
- Q2: final training loss and short-validation VRMSE for each variant, with the persistence floor, plus curves. Lead with D against G.
- Q3: the rollout plots and numbers (VRMSE growth, unstable counts, spectra, phase and amplitude errors), marked as exploratory.
- What surprised you, and what you think explains it. Keep the evidence separate from your interpretation.
- Threats to validity: one dataset, short training, few seeds, nine validation trajectories, parameter mismatch, hyper-parameters tuned for A only, and the differences from the paper's setup (parallel attention and FF, field-level residual from delta prediction, attention, a block input nonlinearity, q/k normalisation).
- The one sentence the user could honestly say about this experiment in a PhD letter or interview, e.g. "In a small test on X, a U(1) processor without normalisation or residuals [trained / did not train] at depth 6 where the same network with generic weights [did / did not], and its rollout error grew [faster / slower] than ...". The user decides whether to use it.
- Next steps:
  - a latent-recurrent emulator, where the symmetric state is carried across time steps;
  - $O(k)$ instead of U(1);
  - aligning the internal phase with a physical phase (Fourier modes of periodic fields);
  - He et al.-style and DyT baselines.

---

## 10. Caveats to keep in mind when interpreting

- Iqbal's evidence:
  - covers MLPs and RNNs on small benchmarks only;
  - the transformer adaptation here is this plan's own reasoning, not a published method;
  - expect rough edges.
- "Trains without norms or skips" is not the same as "better". The paper's claim is trainability, not beating standard architectures. Variant A may well win on accuracy, and that is fine.
- Walrus hyper-parameters (learning rate, warm-up, weight decay) were tuned for the standard architecture. If D, G or B fails, try a small learning-rate sweep (e.g. 3 values) for each before concluding, and report that you did.
- U(1) blocks at the same width have half the parameters (§4.3, risk 5).
- The global angle is not physical. Only relative angles carry information, and the encoder and decoder set the frame.
- Patch jittering stays on in all variants. Iqbal's mechanism doesn't obviously address aliasing, so don't present U(1) as a replacement for jittering.
- Training budget: one P100 for 12 h is far less training than the 100-epoch, 4-GPU PT9 runs (§8.2). Rollout quality may be limited by that, not by the architecture.
- Small validation set and short rollouts: report uncertainty (spread over trajectories and seeds), not just means. Rollout steps from one trajectory are correlated, not independent samples.

---

## 11. Pointers

- Iqbal code: https://github.com/nabiliqbal/ssb-goldstone-deep-info-prop (commit `18bb671`, 1 Jul 2026), cloned at `u1_experiment/ref/ssb-goldstone/`.
- On the user's laptop (ask the user to copy them over if useful):
  - `PhD_UvA_Symmetries_DL/transformers_notes.md` (the piece-by-piece table, related work, and §7's plain-language reasoning);
  - `PhD_UvA_Symmetries_DL/notebooks/ssb_goldstone_explorer.ipynb` (Colab notebook: toy model, init diagnostics, gradient profiles, a first U(1)-attention toy; the diagnostics in §8.3 mirror its Parts 3, 4 and 8);
  - `PhD_UvA_Symmetries_DL/literature/` (PDFs of most papers above).
- Walrus paper facts used here:
  - §3.1: QK-norm in space and time blocks "to improve training stability", and the description of `RMSGroupNorm`;
  - §3.2: patch jittering, median long-horizon VRMSE −54%, datasets with unstable rollouts down from 10 to 3;
  - the augmentation section: tensor transformation laws ($u \mapsto Ru$ for vectors, $T \mapsto R T R^\top$ for rank-2 tensors).
- In the repository: `Tools/run_logs/` (readers and plots for run outputs), `Runs/PT9_2d/pt9_substrate.py` (the thesis's fixed training overrides).
- In `u1_experiment/`: `LOG.md`, `NOTES.md`, `smoke_test.sh`, `check_gpu.sh`, `timing_pt9.sh`, `environment_freeze.txt`.
