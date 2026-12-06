# Notes

## Ulysses facts (checked 2026-12-06)

- Login node: `login2`, glibc 2.17.
- GPU node tested: `cn11-10` (partition `gpu2`), 2 Tesla P100 16 GB, driver 525.85.05 (`nvidia-smi` in job 19581263).
- The other `gpu2` nodes and all `gpu1` nodes have untyped GPUs in `sinfo`; their GPU models are not yet checked.
- `gpu1` and `gpu2` have a 12 h time limit.
- The tested compute node has no internet (`curl` to `api.wandb.ai` gave "No route to host"), so use `WANDB_MODE=offline` and `wandb sync` from the login node.
- P100 is older than Ampere: no bf16, no flash attention. The A100-based GPU-hour estimates in `PLAN.md` do not apply.

## Environment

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
