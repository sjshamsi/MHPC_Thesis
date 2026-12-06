"""The fixed substrate shared by every PT9_2d generator (SCALING_STRATEGY_2D.md §4.1).

SCALING_STRATEGY_2D.md, the plan this module implements, lives in the old repo
(MHPC_Thesis_Private, LeonardoRunScripts/PT9_2d/); the § references below point there.

Every pretraining run of the 2D plan must hold these overrides identical, so they live
here once and each generator adds only what it varies: shape, seed, duration,
data_workers, logging cadence. Change a pin here, regenerate every script, and never
hand-edit a generated `.sh`.

Two pins are not in SCALING_STRATEGY_2D.md §4.1's listing but are set by upstream's
canonical pretraining script (walrus/run_scripts/pretrain_example_distributed_walrus.sh):
`++model.use_periodic_fixed_jitter=True` and `++model.input_field_drop=0.0`. Without them
runs would train with the class defaults (False, 0.1).

One evaluation pin is ours, not upstream's: `++trainer.debug_mode=True`. Its only effect
(walrus/trainer/training.py, every `full=... not self.debug_mode`) is to cap every
validation and test pass at short_validation_length batches per dataset. Without it, the
epoch that reaches max_epoch runs *full* valid one-step + full-trajectory rollout
validation over all nine valid splits (~378 k windows, ~2 200 trajectories), and the
test pass after training does the same over the test splits. That would add hours to a
3-epoch roofline and distort its timing. Full-split scores come from re-evaluating
chosen checkpoints (§3.4 spot-check, §5.3b), not from the end of every training run.

Seed: `seed=0` is pinned below; a generator that varies it (or `optimizer.lr`, as the LR
probes do) must replace that entry rather than append a second one. On the addseed branch every random draw of epoch e on rank r
is a function of (seed, r, e), so a chain link that resumes replays the uninterrupted run
(Docs/determinism.md); keep data_workers and the GPU count fixed within a chain.

The capped test pass still runs once at the end of every finished run (no setting skips
it) and logs `test/...` to W&B. SCALING_STRATEGY_2D.md §3.5 reserves the test split for
the final §8 numbers, so don't use those scores to compare runs.

Layout: this module is shared; each run family lives in its own subdirectory
(e.g. Runs/PT9_2d/NoiseFloor/) with its generator, the generated scripts and its
submit wrapper. Generated scripts log to EXPERIMENT_DIR: SLURM output in
slurm/<job-name>/, Hydra's per-launch output in <job-name>/hydra/, so
Tools/slurm/cleanup_run.sh finds both.
"""

import os
from typing import List

EXPERIMENT_DIR = "/leonardo_work/ICT26_MHPC_0/sshamsi/logs"
WALRUS_DIR = "/leonardo/home/userexternal/sshamsi0/Public_Thesis/walrus"
VENV_ACTIVATE = "/leonardo_work/ICT26_MHPC_0/sshamsi/pyenvs/env2/bin/activate"
DATA_CONFIG = "Leonardo_pretrain9_2d"
# Prefix for run names and W&B projects. get_experiment_name does not encode the data
# config, so without it a PT9 run could resolve to the same folder as a smallest7 run of
# the same shape and silently resume into it (SCALING_STRATEGY_2D.md §4.1).
PREFIX = "p9"

# The nine pretraining datasets in Leonardo_pretrain9_2d.yaml; generators assert the
# composed config resolves to exactly these.
PRETRAIN_DATASETS = [
    "acoustic_scattering_discontinuous",
    "acoustic_scattering_inclusions",
    "acoustic_scattering_maze",
    "euler_multi_quadrants_openBC",
    "euler_multi_quadrants_periodicBC",
    "gray_scott_reaction_diffusion",
    "planetswe",
    "rayleigh_benard",
    "shear_flow",
]

HEADS = 16

# override_dimensionality=3 -> include_d=[3]: one encoder/decoder pair. Correct only
# because this mixture is 2D-only; =2 crashes (forward() always looks up embed["3"]),
# and =0 would build a second pair that 2D data never uses. The 2D+3D plan needs =0.
SUBSTRATE: List[str] = [
    "distribution=fsdp",
    "model=isotropic_model",
    "trainer=defaults",
    "server=leonardo",
    f"data={DATA_CONFIG}",
    "data/field_index_map_override=full_well_field_index",
    "optimizer=adam",
    "optimizer.lr=2.e-4",
    "trainer.enable_amp=False",
    "trainer.grad_acc_steps=4",
    "trainer.clip_gradient=10",
    # Per-epoch avg/max gradient norm and fraction of clipped steps, to W&B and one .out line
    # (Docs/lr_resume_and_grad_logging.md). Logging only: training is identical. Runs made
    # before 2026-12-06 have no gradient logs.
    "trainer.gradient_log_level=1",
    "trainer.prediction_type=delta",
    "data.module_parameters.batch_size=2",
    "data.module_parameters.n_steps_input=6",
    "data.module_parameters.n_steps_output=1",
    "data.module_parameters.min_dt_stride=1",
    "data.module_parameters.max_dt_stride=5",
    "data.module_parameters.max_samples=2000",
    "model.projection_dim=48",
    "model.intermediate_dim=352",
    "model.groups=16",
    "model.override_dimensionality=3",
    "model.drop_path=0.05",
    "model/processor/space_mixing=full_spatial_attention",
    f"model.processor.space_mixing.num_heads={HEADS}",
    f"model.processor.time_mixing.num_heads={HEADS}",
    "model.causal_in_time=True",
    "model.jitter_patches=True",
    "++model.use_periodic_fixed_jitter=True",
    "++model.input_field_drop=0.0",
    "lr_scheduler=inv_sqrt_w_sqrt_ramps",
    "trainer.short_validation_length=20",
    "trainer.val_frequency=2",
    "trainer.rollout_val_frequency=5",
    "trainer.max_rollout_steps=60",
    "trainer.video_validation=False",
    "++trainer.skip_spectral_metrics=True",
    "++trainer.debug_mode=True",  # caps validation and test passes; see the module docstring
    # Pinned rather than left to the config default, so the scripts say what they ran. Runs
    # made before the addseed branch were unseeded (Docs/determinism.md section 4).
    "seed=0",
    "checkpoint=defaults",
    "experiment=defaults",
    "finetuning_mods=defaults",
    f"++experiment_dir={EXPERIMENT_DIR}",
]


def shape_overrides(hidden_dim: int, depth: int, mlp: int, gc_freq: int) -> List[str]:
    return [
        f"model.hidden_dim={hidden_dim}",
        f"model.processor_blocks={depth}",
        f"model.processor.space_mixing.mlp_dim={mlp}",
        f"model.gradient_checkpointing_freq={gc_freq}",
    ]


SBATCH_HEADER = """#!/bin/bash -l
#SBATCH --job-name={job_name}
#SBATCH --time={time}
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --account=ICT26_MHPC_0
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --output={experiment_dir}/slurm/{job_name}/%j.out
#SBATCH --error={experiment_dir}/slurm/{job_name}/%j.err

{description}
# Generated by {generator} -- do not hand-edit, regenerate instead.

set -euo pipefail

export OMP_NUM_THREADS=${{SLURM_CPUS_ON_NODE}}
export HDF5_USE_FILE_LOCKING=FALSE
export HYDRA_FULL_ERROR=1
export NCCL_DEBUG=WARN
export WANDB_MODE=offline
export WANDB_DIR={experiment_dir}
export AUTO_RESUME=${{AUTO_RESUME:-True}}

module purge
module load python/3.11.7
module load cuda/12.6
source {venv_activate}

cd {walrus_dir}
"""

TORCHRUN = """
srun python -u `which torchrun` \\
    --nnodes=$SLURM_JOB_NUM_NODES \\
    --nproc_per_node=$SLURM_GPUS_PER_NODE \\
    --rdzv_id=$SLURM_JOB_ID \\
    --rdzv_backend=c10d \\
    --rdzv_endpoint=$SLURMD_NODENAME:29500 \\
        train.py \\
            hydra.run.dir={experiment_dir}/{job_name}/hydra/$SLURM_JOB_ID \\
{overrides}
"""


# Seconds of log silence before the watchdog fires. Healthy PT9 grid runs never go quieter than
# ~185 s (H768/L12/M1360 at log_interval=200, measured 2026-11-13); NCCL's timeout is 1800 s.
WATCHDOG_IDLE = 600


def watchdog(job_name: str, idle: int = WATCHDOG_IDLE) -> str:
    """Bash (for render_script's pre_train) that turns a silent hang into stack dumps.

    If the job's .out stops growing for `idle` seconds, SIGABRT every train.py process except
    torchrun: the training ranks *and* their DataLoader workers. PYTHONFAULTHANDLER=1 makes each
    print every thread's Python stack to .err before dying, so a hang ends in ~`idle` s with a
    record of where each process was stuck, instead of NCCL's 30-min timeout with none. The job
    then fails and the next chain link resumes from the last checkpoint.

    Ported from the old repo's PT9_2d/Determinism generator, where it caught the DataLoader
    worker frozen in torch.set_num_threads (mydocs/dataloader_fork_hang/README.md §4.3).
    """
    log = f"{EXPERIMENT_DIR}/slurm/{job_name}/$SLURM_JOB_ID.out"
    return f'''
# Hang watchdog (pt9_substrate.watchdog): {idle} s without log output -> SIGABRT -> stack dumps in .err
export PYTHONFAULTHANDLER=1
ulimit -c 0  # SIGABRT would otherwise try to core-dump every (100+ GB) training process
(
    last=-1; idle=0
    while sleep 30; do
        size=$(stat -c %s "{log}" 2>/dev/null || echo 0)
        if [ "$size" = "$last" ]; then idle=$((idle + 30)); else idle=0; last=$size; fi
        if [ "$idle" -ge {idle} ]; then
            echo "WATCHDOG: no log output for ${{idle}} s, dumping stacks (SIGABRT)" >&2
            for pid in $(pgrep -u "$USER" -f train.py); do
                grep -qa torchrun /proc/$pid/cmdline || kill -ABRT "$pid" 2>/dev/null || true
            done
            idle=0
        fi
    done
) &
'''


def render_script(
    job_name: str,
    time: str,
    description: str,
    generator: str,
    overrides: List[str],
    pre_train: str = "",
    post_train: str = "",
) -> str:
    """Full sbatch script. `overrides` are Hydra CLI overrides, one per line."""
    header = SBATCH_HEADER.format(
        job_name=job_name,
        time=time,
        experiment_dir=EXPERIMENT_DIR,
        description=description,
        generator=generator,
        venv_activate=VENV_ACTIVATE,
        walrus_dir=WALRUS_DIR,
    )
    lines = " \\\n".join(f"            {o}" for o in overrides)
    torchrun = TORCHRUN.format(experiment_dir=EXPERIMENT_DIR, job_name=job_name, overrides=lines)
    return header + pre_train + torchrun + post_train


def write_script(script_dir: str, filename: str, job_name: str, body: str) -> str:
    path = os.path.join(script_dir, filename)
    with open(path, "w") as f:
        f.write(body)
    os.chmod(path, 0o755)
    # SLURM will not create the per-job log directory itself.
    os.makedirs(os.path.join(EXPERIMENT_DIR, "slurm", job_name), exist_ok=True)
    return path


def write_run_all(script_dir: str, filename: str, lines: List[str]) -> str:
    """Submit wrapper: runs `lines` (typically sbatch calls) from the family's directory."""
    path = os.path.join(script_dir, filename)
    with open(path, "w") as f:
        f.write('#!/bin/bash -l\nset -euo pipefail\ncd "$(dirname "$0")"\n' + "\n".join(lines) + "\n")
    os.chmod(path, 0o755)
    return path


def check_composes(overrides: List[str]):
    """Compose a generated script's full override list exactly as train.py would see it.

    Catches a typo in any key (e.g. checkpoint.checkpoint_frequency), which Hydra would
    otherwise reject only after the job has waited in the queue. Shell-level syntax is
    undone first: quotes bash would strip, and the $AUTO_RESUME / $STAGE_DIR variables
    bash would expand. Returns the composed config so the caller can assert on it.
    """
    from hydra import compose, initialize_config_dir

    shell_free = [
        o.replace("$AUTO_RESUME", "True")
        .replace("$STAGE_DIR", "/scratch_local/compose_check")
        .replace("'", "")
        .replace('"', "")
        for o in overrides
    ]
    with initialize_config_dir(config_dir=f"{WALRUS_DIR}/configs", version_base=None):
        return compose(config_name="config", overrides=shell_free)
