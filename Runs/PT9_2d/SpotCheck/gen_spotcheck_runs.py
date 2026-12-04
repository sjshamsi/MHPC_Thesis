"""Full-validation spot-check of the PT9 grid corners (SCALING_STRATEGY_2D.md §3.4).

Question: can the capped validation readings the grid logs (short_validation_length=20:
160 one-step windows and 80 rollout trajectories per dataset) stand in for full-split scores
when fitting scaling laws?

Every job re-scores one saved checkpoint in validation_mode, over the whole valid split.
The trick is to keep `++trainer.debug_mode=True` (capped mode, so the loaders keep the same fixed
seed-0 shuffle that training's capped validation used) but raise the cap above any dataset's
batch count. The loop then runs to the end of every loader, and the first 20 batches per rank
are exactly the capped subset W&B logged during training. One run gives the full score and
the embedded capped score under the same jitter draws, the per-item VRMSE of both is in the
log ("Batch j/N, Rank r: Field-time-averaged VRMSE").

Some things do not depend on `seed` in these runs. The windows (validation samplers have their own
fixed seed 0, dt is fixed at 1 for valid, rotation is train-only). What does depend on seeds? The patch
jitter and the periodic roll (torch / numpy global RNGs, seeded once by train.py at
seed + 1_000_003 * rank). Their positions in the random sequence also depend on which passes
ran before, so repeats meant to be compared draw-for-draw must run the same
validation_mode_loops: the step_100 repeats below are all rollout-only.

Jobs (`trainer.validation_mode_loops` skips the test split, which §3.5 reserves):
  * step_20, 40, 60, 80, 100 of both corners do full one-step + full rollout valid, seed 0.
  * step_100 of both corners do rollout valid only, seeds 0, 0, 1, 2
    (seed 0 twice gives GPU float floor over 65 steps and seeds 1, 2 give us jitter noise).
  * a smoke job (debug QOS, cap 2) that every other job waits on (afterok).

Checkpoint paths contain "[Space-Adapt-]", which Hydra would parse as a list, so the jobs
reach them through bracket-free symlinks under p9_spotcheck/checkpoints/.

    python Runs/PT9_2d/SpotCheck/gen_spotcheck_runs.py
    bash Runs/PT9_2d/SpotCheck/run_p9_spotcheck.sh
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pt9_substrate import (  # noqa: E402
    EXPERIMENT_DIR,
    PREFIX,
    PRETRAIN_DATASETS,
    SUBSTRATE,
    check_composes,
    render_script,
    shape_overrides,
    watchdog,
    write_script,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
GENERATOR = "Runs/PT9_2d/SpotCheck/gen_spotcheck_runs.py"
OUT_DIR = f"{EXPERIMENT_DIR}/{PREFIX}_spotcheck"
RUN_SUFFIX = "_E100-wellp-delta-Isotr[Space-Adapt-]-AdamW-0.0002/0/checkpoints"

CORNERS = [(416, 6, 768), (768, 12, 1360)]
STEPS = [20, 40, 60, 80, 100]
REPEAT_STEP, REPEAT_SEEDS = 100, [("seed0a", 0), ("seed0b", 0), ("seed1", 1), ("seed2", 2)]
FULL_CAP = 1_000_000  # > the largest loader (GS one-step: 119,400 windows / 4 ranks / 2 = 14,925)
DATA_WORKERS = 10
TIME_FULL, TIME_ROLLOUT = "12:00:00", "02:30:00"  # estimates: ~4-5 h and ~45 min


def replace(overrides, key, value):
    """Swap the substrate's `key=...` entry (Hydra rejects a key given twice)."""
    hits = [i for i, o in enumerate(overrides) if o.split("=", 1)[0] == key]
    assert len(hits) == 1, (key, hits)
    out = list(overrides)
    out[hits[0]] = f"{key}={value}"
    return out


def link_checkpoints(shape: str) -> str:
    src = f"{EXPERIMENT_DIR}/{PREFIX}_grid_{shape}{RUN_SUFFIX}"
    assert os.path.isdir(src), src
    link = f"{OUT_DIR}/checkpoints/{shape}"
    os.makedirs(os.path.dirname(link), exist_ok=True)
    if not os.path.islink(link):
        os.symlink(src, link, target_is_directory=True)
    assert os.path.realpath(link) == os.path.realpath(src), link
    return link


def job(hidden, depth, mlp, step, tag, seed, loops, cap):
    shape = f"H{hidden}_L{depth}_M{mlp}"
    ckpt = f"{link_checkpoints(shape)}/step_{step}"
    assert os.path.isdir(ckpt), ckpt
    job_name = f"{PREFIX}_spot_{shape}_step{step}_{tag}"
    overrides = (
        replace(replace(SUBSTRATE, "trainer.short_validation_length", cap), "seed", seed)
        + shape_overrides(hidden, depth, mlp, 0)
        + [
            f"name={job_name}",
            "logger=none",
            "trainer.max_epoch=100",  # only labels the pass as epoch 101 (max_epoch + 1)
            f"data_workers={DATA_WORKERS}",
            "validation_mode=True",
            "auto_resume=False",
            f"folder_override={OUT_DIR}/{shape}/step{step}_{tag}",
            f"checkpoint.load_checkpoint_path={ckpt}",
            f"'++trainer.validation_mode_loops=[{','.join(loops)}]'",
        ]
    )
    cfg = check_composes(overrides)
    assert sorted(cfg.data.module_parameters.well_dataset_info) == sorted(PRETRAIN_DATASETS)
    m = cfg.model
    assert (m.hidden_dim, m.processor_blocks, m.processor.space_mixing.mlp_dim) == (hidden, depth, mlp)
    assert cfg.trainer.debug_mode and cfg.trainer.short_validation_length == cap and cfg.seed == seed
    assert list(cfg.trainer.validation_mode_loops) == loops and cfg.validation_mode
    return job_name, overrides


def main():
    jobs = []  # (job_name, overrides, time)
    for h, l, m in CORNERS:
        for step in STEPS:
            name, ov = job(h, l, m, step, "full_seed0", 0, ["valid", "rollout_valid"], FULL_CAP)
            jobs.append((name, ov, TIME_FULL))
        for tag, seed in REPEAT_SEEDS:
            name, ov = job(h, l, m, REPEAT_STEP, f"rollout_{tag}", seed, ["rollout_valid"], FULL_CAP)
            jobs.append((name, ov, TIME_ROLLOUT))
    smoke_name, smoke_ov = job(416, 6, 768, 20, "smoke", 0, ["valid", "rollout_valid"], 2)

    for name, ov, time in [(smoke_name, smoke_ov, "00:30:00")] + jobs:
        body = render_script(
            job_name=name,
            time=time,
            description=(
                "# PT9 full-validation spot-check (SCALING_STRATEGY_2D.md 3.4): re-scores one grid\n"
                f"# checkpoint in validation_mode; see {GENERATOR} for the design."
            ),
            generator=GENERATOR,
            overrides=ov,
            pre_train=watchdog(name),
        )
        if name == smoke_name:
            body = body.replace("--qos=normal", "--qos=boost_qos_dbg")
        write_script(SCRIPT_DIR, f"{name}.sh", name, body)

    run_all = os.path.join(SCRIPT_DIR, f"run_{PREFIX}_spotcheck.sh")
    with open(run_all, "w") as f:
        f.write('#!/bin/bash -l\nset -euo pipefail\ncd "$(dirname "$0")"\n')
        f.write(f"smoke=$(sbatch --parsable {smoke_name}.sh)\necho \"smoke: $smoke\"\n")
        for name, _, _ in jobs:
            f.write(f"sbatch --dependency=afterok:$smoke {name}.sh\n")
    os.chmod(run_all, 0o755)
    print(f"Generated 1 smoke + {len(jobs)} spot-check scripts in {SCRIPT_DIR}; outputs under {OUT_DIR}")


if __name__ == "__main__":
    main()
