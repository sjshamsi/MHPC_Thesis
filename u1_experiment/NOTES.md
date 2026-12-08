# Notes

## Ulysses facts (checked 2026-12-06)

- Login node: `login2`, glibc 2.17.
- GPU node tested: `cn11-10` (partition `gpu2`), 2 Tesla P100 16 GB, driver 525.85.05 (`nvidia-smi` in job 19581263).
- The other `gpu2` nodes and all `gpu1` nodes have untyped GPUs in `sinfo`; their GPU models are not yet checked.
- `gpu1` and `gpu2` have a 12 h time limit.
- The tested compute node has no internet (`curl` to `api.wandb.ai` gave "No route to host"), so use `WANDB_MODE=offline` and `wandb sync` from the login node.
- P100 is older than Ampere: no bf16, no flash attention. The A100-based GPU-hour estimates in `PLAN.md` do not apply.

## Environment

- `kaleido` 0.2.1 (installed 2026-12-08) lets plotly save static PNGs. Use 0.2.1, not 1.x: 1.x needs a Chrome install, and plotly here is 5.24.

- Location: `$HOME/sw/envs/walrus_u1`, Python 3.11.7, made with the Miniforge in `$HOME/sw/miniforge3`.
- Exact package list: `u1_experiment/environment_freeze.txt`.
- `torch==2.5.1+cu124` works with the 525.85.05 driver on the P100, so the CUDA 11.8 fallback in `PLAN.md` §1.3 is not needed there.
- `wandb==0.28.0` comes from conda-forge, because pip tried to build it from source and found no Go compiler. `pyproject.toml` is unchanged.

To recreate it, from the repository root:

```bash
M=$HOME/sw/miniforge3
E=$HOME/sw/envs/walrus_u1
$M/bin/conda create -y -p $E python=3.11.7 pip
$M/bin/conda install -y -p $E -c conda-forge wandb=0.28.0
module load git/2.27
source $M/bin/activate $E
PYTHONNOUSERSITE=1 python -m pip install --prefer-binary -e ".[test]"
```

## Git on Ulysses

- The system `git` is 1.8.3.1; load `git/2.27` or `git/2.18`. With 2.18, use `git checkout -b`, as `git switch` is missing.
- The GitHub key is `~/.ssh/Uly2GH`, which SSH does not try by default.
- `planetswe`: /scratch/sshamsi/the_well/datasets/planetswe (178 GB). 40 initial conditions $\times$ 3 files of 1,008 steps; valid = IC32–35, test = IC36–39.

## Evaluating rollouts: what VRMSE can and cannot tell us (discussion 2026-12-08)

The question (from the user): the long-rollout VRMSE goes flat near persistence for every model. Are the models just converging to "something good enough" for VRMSE, so the architectures can't be told apart?

What we found (RESULTS.md §4.2, `diagnostics/rollout_decomposition.py` on the 505-step epoch-6 rollouts):
- One-step VRMSE is not order 1: it is 0.003–0.016, a third of persistence (0.028) or better.
- Split each field's error into correlation $r$, amplitude ratio $s = \sigma_p / \sigma_t$ and normalised bias $b$:
  $$\mathrm{VRMSE}^2 = b^2 + (s - r)^2 + (1 - r^2).$$
  - Predicting the spatial mean ($s = 0$) gives 1. A realistic field unrelated to the truth ($s = 1$, $r = 0$) gives $\sqrt{2}$.
  - D and G keep $s$ within 1–5% of 1 at every step: they don't blur, they decorrelate.
- PlanetSWE has a large predictable slow part (the forced, seasonal pattern). The truth of a different trajectory at the same step already has $r \approx 0.7$ in height, and the trajectory's own time mean scores VRMSE about 0.29 (height), 0.73 (velocity_x), 0.45 (velocity_y).
- Every model falls behind that time mean after about 40–60 steps (persistence after 22–37). After that, all models sit between "climatology" and "unrelated trajectory", and VRMSE mostly measures the shared slow pattern: ratios between models are 1.00–1.03 at step 200.
- Before that the models differ clearly: height VRMSE relative to G is A 0.59 / D 1.09 at step 1, A 0.75 / D 1.14 at step 10, A 1.27 / D 1.11 at step 65; G beats D on 12/12 trajectories over steps 1–65.

So, the user's worry holds for the long-horizon plateau but not for the comparisons we've made.

How to evaluate from now on:
- Pointwise error (VRMSE) only up to about 60 steps, and the one-step error.
- Useful horizon: per trajectory, the first step at which the model's VRMSE exceeds a seasonal climatology's. A single number per trajectory that separates the models.
- Anomaly correlation, $\mathrm{ACC} = \mathrm{corr}(p - c, t - c)$ with $c$ the climatology: the standard skill score of weather forecasting. It removes the shared slow pattern that keeps VRMSE flat. Weather centres call a forecast useful while ACC stays above 0.6.
- Beyond the useful horizon, compare statistics, not pointwise error: amplitude $s$, bias, longitude spectra, and stability (blow-up).
- The climatology is seasonal, from the training set (`diagnostics/climatology.py`): every file `planetswe_ICnn_s<k>` covers the same model-time span for segment $k$ (s1: $t = 252$–$1259$, s2: $1260$–$2267$, s3: $2268$–$3275$), so the climatology of segment $k$ at frame $i$ is the mean of frame $i$ over the 32 training ICs. The trajectory's own time mean, used in the first check, is optimistic because it uses the future.

Follow-up the same day, with the seasonal training climatology and ACC (RESULTS.md §4.2, notebook section 6):
- The seasonal climatology is much weaker than each trajectory's own time mean (height VRMSE 0.45 against 0.29): every trajectory carries a slow, IC-specific pattern for the whole rollout, and persistence keeps it. That shared slow part is what makes every long-horizon score flatten.
- Against it, the useful horizons are longer than the 40–60 steps above (median height / velocity_x / velocity_y: A 88 / 52 / 61, D 145 / 45 / 79, G 146 / 53 / 80, persistence 182 / 26 / 61), and the height horizons are bimodal, so use the distribution, not just the median.
- ACC drops below 0.6 at steps A 81 / 48 / 59, D 119 / 42 / 65, G 119 / 46 / 68. G's ACC lead over D is clear over steps 1–65 and gone after.
- So ACC confirms the VRMSE picture: compare architectures over the first ~65–120 steps, by useful horizon and ACC crossing, and by stability; not by long-horizon pointwise scores.

Do we still roll out to 200 steps? Yes:
- It is cheap: about 7–12 min per checkpoint on a P100 (505 steps took 17–29 min).
- A's blow-up started between steps 64 and 119, so stability needs more than 65 steps; 200 covers that window with margin. (Some of D's and G's trajectories first touched VRMSE 1 at steps 270–500, but that is mostly velocity_x sitting near 1 for every model.)
- Skill is scored over the first ~60 steps and with the useful horizon; steps beyond that are used only for stability and statistics.
