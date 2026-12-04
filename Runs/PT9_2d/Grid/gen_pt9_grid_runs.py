"""Generate the PT9 Tier 2 grid sweep (SCALING_STRATEGY_2D.md §7.1): 4 x 4 x 4 = 64 shapes.

The grid is neither of the plan's two candidates. It is the WALRUS authors' grid (§7.1b)
with the hidden and MLP axes swapped, so the MLP is never narrower than the width
(mlp/hidden 1.0-3.3, against their 0.31-1.0):

    hidden_dim       {416, 512, 608, 768}     head_dim 26 / 32 / 38 / 48 at 16 heads
    processor_blocks {6, 8, 10, 12}
    mlp_dim          {768, 928, 1088, 1360}

Shape rules from the model code, all met: hidden_dim divisible by 16 (num_heads and
model.groups), mlp_dim even (the gated MLP projects back from mlp_dim // 2). 54-134 M
parameters with one encoder/decoder pair, 44-79 % of it the fixed encoder/decoder.
smoke_shapes.sh runs a real forward/backward of every (hidden, mlp) pair on GPU.

Every run: the §4.1 substrate (pt9_substrate.py, lr 2e-4, no Tier 1 check), max_epoch=100
(10-epoch cooldown = 10 % of the run; Choshen fit window epochs [15, 90], §7.3), and
checkpoints every 5 epochs, so any fitted point can be re-scored later (§3.4 spot-check).
At ~12.4 bytes/param that is 20 checkpoints/run, ~1.3 TB for the grid on $WORK; keep
step_* until the spot-check is done.

Cost: old-repo PT9 runs took ~19 min (464/10/1120) to ~23 min (768/12/2048) of training
per epoch, nearly flat in shape, plus validation: ~0.4 node-h/epoch, ~40 h/run,
~2 600 node-h for the grid. Jobs are capped at 24 h, so each run is CHAIN links with
--dependency=singleton that auto-resume; a link starting after the run finished does a
capped test pass and exits. Stop a run with `scancel -n <job_name>`.

Hang watchdog (pt9_substrate.watchdog): if a job's log is silent for 600 s, every training
process gets SIGABRT and prints its Python stack to .err; the link fails and the next one
resumes. Added 2026-11-13 after job 62484647 (H768) hung at an epoch boundary for 30 min.

Open items, to settle once the two first-batch corners have a few checkpoints and before
submitting run_p9_grid_rest.sh (noted 2026-10-28):
  1. Spot-check: re-score saved step_* checkpoints with full rollout validation against the
     capped W&B readings (Runs/spotcheck_validation/; its checkpoint path is still hardcoded
     to the old noise-floor runs and needs to become a parameter).
  2. hidden_dim 416 and 608: head_dim 26 and 38 are not multiples of 8. smoke_shapes.sh showed
     ~2x the memory and slower steps than 512/768 (likely fp32 attention falling back to the
     plain kernel). If the corners' time per epoch confirms a real cost, switch to e.g.
     {384, 512, 640, 768} and regenerate.
  3. max_epoch: 100 is ~40 h/run, ~2 600 node-h for the grid. Re-check from the corners'
     curves (saturation) and measured cost whether fewer epochs (plan band [50, 100]) suffice.

Submission, two stages:
    python Runs/PT9_2d/Grid/gen_pt9_grid_runs.py     # ~3 min: composes + builds all 64
    bash Runs/PT9_2d/Grid/run_p9_grid_first.sh       # the two extreme corners (~80 node-h)
    bash Runs/PT9_2d/Grid/run_p9_grid_rest.sh        # the other 62, once those look right
"""

import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pt9_substrate import (  # noqa: E402
    EXPERIMENT_DIR,
    HEADS,
    PREFIX,
    PRETRAIN_DATASETS,
    SUBSTRATE,
    check_composes,
    render_script,
    shape_overrides,
    watchdog,
    write_run_all,
    write_script,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
GENERATOR = "Runs/PT9_2d/Grid/gen_pt9_grid_runs.py"
WANDB_PROJECT = f"{PREFIX}_grid"

GRID = {
    "hidden_dim": [416, 512, 608, 768],
    "processor_blocks": [6, 8, 10, 12],
    "mlp_dim": [768, 928, 1088, 1360],
}
FIRST = [(416, 6, 768), (768, 12, 1360)]  # cheapest and most expensive corners
EPOCHS = 100
CHECKPOINT_FREQUENCY = 5
GC_FREQ = 0  # the largest shape is smaller than the 768/12/2048 anchor, which ran without it
DATA_WORKERS = 10
TIME_CAP = "24:00:00"
CHAIN = 3


def n_params(cfg) -> int:
    """Build the model on the meta device: catches any shape the constructor rejects."""
    import torch
    from hydra.utils import instantiate

    n_states = max(cfg.data.field_index_map_override.values()) + 1
    with torch.device("meta"):
        model = instantiate(cfg.model, n_states=n_states)
    return sum(p.numel() for p in model.parameters())


def main():
    first, rest = [], []
    for hidden, depth, mlp in itertools.product(*GRID.values()):
        assert hidden % HEADS == 0 and hidden % 16 == 0 and mlp % 2 == 0, (hidden, mlp)
        job_name = f"{PREFIX}_grid_H{hidden}_L{depth}_M{mlp}_E{EPOCHS}"
        overrides = (
            SUBSTRATE
            + shape_overrides(hidden, depth, mlp, GC_FREQ)
            + [
                f"name={job_name}",
                f'logger.wandb_project_name="{WANDB_PROJECT}"',
                "trainer.log_interval=200",
                f"trainer.max_epoch={EPOCHS}",
                f"data_workers={DATA_WORKERS}",
                f"checkpoint.checkpoint_frequency={CHECKPOINT_FREQUENCY}",
                "auto_resume=$AUTO_RESUME",
            ]
        )
        cfg = check_composes(overrides)
        m = cfg.model
        assert sorted(cfg.data.module_parameters.well_dataset_info) == sorted(PRETRAIN_DATASETS)
        assert (m.hidden_dim, m.processor_blocks, m.processor.space_mixing.mlp_dim) == (hidden, depth, mlp)
        assert (cfg.trainer.max_epoch, cfg.checkpoint.checkpoint_frequency) == (EPOCHS, CHECKPOINT_FREQUENCY)
        assert cfg.trainer.debug_mode
        params = n_params(cfg)
        body = render_script(
            job_name=job_name,
            time=TIME_CAP,
            description=(
                f"# SCALING_STRATEGY_2D.md 7.1 (Tier 2 grid): shape {hidden}/{depth}/{mlp}, "
                f"{params / 1e6:.1f} M params,\n# max_epoch={EPOCHS}, on the PT9 mixture. "
                f"Part of a {CHAIN}-link chain; see {GENERATOR}."
            ),
            generator=GENERATOR,
            overrides=overrides,
            pre_train=watchdog(job_name),
        )
        filename = f"{job_name}.sh"
        write_script(SCRIPT_DIR, filename, job_name, body)
        lines = [f"sbatch --dependency=singleton {filename}"] * CHAIN
        (first if (hidden, depth, mlp) in FIRST else rest).extend(lines)
        print(f"{job_name}: {params / 1e6:.1f} M params")

    write_run_all(SCRIPT_DIR, f"run_{PREFIX}_grid_first.sh", first)
    write_run_all(SCRIPT_DIR, f"run_{PREFIX}_grid_rest.sh", rest)
    n = len(first + rest) // CHAIN
    print(f"Generated {n} grid scripts in {SCRIPT_DIR} (all compose and build; {CHAIN}-link chains); "
          f"logs under {EXPERIMENT_DIR}/slurm/")


if __name__ == "__main__":
    main()
