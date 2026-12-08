"""
Resuming from a checkpoint must not change the learning-rate schedule.

This test trains the same tiny model twice:
  A: 3 epochs uninterrupted.
  B: 1 epoch, then a second main() call that auto-resumes from B/last and trains to epoch 3.
The learning rate saved in each epoch's checkpoint must be the same in A and B.

The scheduler steps at the end of each epoch, before the checkpoint is saved, so a checkpoint already holds the next epoch's learning rate. On resume, train.py builds a new scheduler, whose constructor takes one more step.

`InverseSqrtLinearRamps` computes each learning rate from the current one, so that extra step applies the epoch's factor a secondtime. `InverseSqrtLinearWarmupSqrtCooldown` computes it from the epoch number alone, so it is the control case and passes either way.

All epochs stay inside the 10-epoch warmup of both schedulers. The first half of run B uses max_epoch=1 while run A uses 3, and warmup is the only phase that does not depend on max_epoch.

For speed, we use model=debug, data=test (2-trajectory dummy dataset) whixh come from conftest.py's default_conf and are already tiny. SPEED_OVERRIDES cut batches per epoch and validation length. None of them change the learning rate, which the scheduler only updates once per epoch (trainer.lr_scheduler_per_step=False).

The tests after the first one (added 2026-12, Docs/lr_resume_and_grad_logging.md) record the learning rate at every optimizer step and use a short schedule (SHORT_SCHEDULE) that goes through warm-up, decay and cool-down in 6 epochs of 2 optimizer steps each:
  - a run killed after epoch 2, 4 or 5 and resumed must use the same learning rate at every
    later step as the uninterrupted run, for per-epoch and per-step schedules;
  - a checkpoint from before the step count was saved must still resume correctly;
  - a finished run extended to more epochs (the 30-epoch LR probes continued to 100) must
    use the same learning rate at every step as a run that was always that long.
"""

import os.path as osp
import pathlib
import shutil

import pytest
import torch
from hydra import compose, initialize

from walrus.train import CONFIG_DIR, CONFIG_NAME, main

SCHEDULERS = [
    pytest.param({"lr_scheduler": "inv_sqrt_w_linear_ramps"}, id="linear_ramps"),
    pytest.param({"lr_scheduler": "inv_sqrt_w_sqrt_ramps"}, id="sqrt_ramps"),
]

SPEED_OVERRIDES = [
    "data.module_parameters.max_samples=2",     # 2 micro-batches per epoch instead of 8
    "trainer.grad_acc_steps=1",                 # so those 2 micro-batches give 2 optimizer steps (default 4: none)
    "data_workers=0",                           # load batches in the main process: no worker start-up
    "++trainer.debug_mode=True",                # cap validation/test at short_validation_length batches
    "trainer.short_validation_length=1",
    "trainer.max_rollout_steps=2",
    "++trainer.skip_spectral_metrics=True",
]


def run(overrides):
    cfg_dir = osp.relpath(CONFIG_DIR, pathlib.Path(__file__).resolve().parent)
    with initialize(config_path=str(cfg_dir)):
        main(compose(config_name=CONFIG_NAME, overrides=overrides))


def saved_lrs(step_dir: pathlib.Path):
    """Learning rate of each optimizer param group, as saved in a local checkpoint."""
    sd = torch.load(step_dir / "full_checkpoint.pt", weights_only=False)
    return [group["lr"] for group in sd["app"]["optimizer"]["param_groups"]]


@pytest.mark.parametrize("conf", SCHEDULERS, indirect=True)
def test_resume_keeps_lr_schedule(tmp_path: pathlib.Path, conf):
    # Without a cap, torch starts one thread per core of the (large) login node, and their
    # combined CPU time trips the login node's 600 CPU-second per-process limit.
    torch.set_num_threads(2)
    base = conf + [
        "+model.include_d=[2]",
        "checkpoint.checkpoint_frequency=1",
        *SPEED_OVERRIDES,
    ]
    dir_a, dir_b = tmp_path / "A", tmp_path / "B"

    # A: uninterrupted
    run(base + [f"checkpoint.save_dir={dir_a}", "trainer.max_epoch=3"])
    # B: stop after epoch 1, then resume to epoch 3
    run(base + [f"checkpoint.save_dir={dir_b}", "trainer.max_epoch=1"])
    run(base + [f"checkpoint.save_dir={dir_b}", "trainer.max_epoch=3"])

    for step in ["step_1", "step_2", "step_3"]:
        lr_a, lr_b = saved_lrs(dir_a / step), saved_lrs(dir_b / step)
        ratios = [b / a for a, b in zip(lr_a, lr_b)]
        assert lr_b == pytest.approx(lr_a), (
            f"{step}: resumed lr {lr_b} != uninterrupted lr {lr_a} (ratio {ratios})"
        )


# Short schedule for the tests below: 2 warm-up epochs, decay until epoch 4, 2 cool-down epochs.
# Per-step, every length is multiplied by max_samples / grad_acc_steps = 2 optimizer steps.
# The warm-up must not be 1 epoch: with 1, the rate the old code reused when extending a
# finished run happens to equal the right one, and test_extended_finished_run_matches_longer_run
# would pass without the fix.
SHORT_SCHEDULE = [
    "lr_scheduler=inv_sqrt_w_sqrt_ramps",
    "lr_scheduler.warmup_epochs=2",
]
COOLDOWN_EPOCHS = 2
EPOCHS = 6
STEPS_PER_EPOCH = 2  # data.module_parameters.max_samples=2 with trainer.grad_acc_steps=1
PER_STEP = ["trainer.lr_scheduler_per_step=True"]
MODES = [pytest.param([], id="per_epoch"), pytest.param(PER_STEP, id="per_step")]


def base_overrides(conf, mode, cooldown_epochs=COOLDOWN_EPOCHS):
    return conf + [
        "+model.include_d=[2]",
        "checkpoint.checkpoint_frequency=1",
        *SPEED_OVERRIDES,
        *SHORT_SCHEDULE,
        f"lr_scheduler.cooldown_epochs={cooldown_epochs}",
        *mode,
    ]


def record_step_lrs(monkeypatch):
    """Make AdamW record the learning rate (first param group) at every optimizer step.

    Returns the list the rates are appended to.
    """
    lrs = []
    original_step = torch.optim.AdamW.step

    def recording_step(optimizer, *args, **kwargs):
        lrs.append(optimizer.param_groups[0]["lr"])
        return original_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", recording_step)
    return lrs


def saved_scheduler_steps(step_dir: pathlib.Path):
    """The LR scheduler's step count saved in a checkpoint's metadata (None if absent)."""
    metadata = torch.load(step_dir / "metadata.pt", weights_only=False)
    return metadata.get("lr_scheduler_steps")


def copy_as_killed_run(finished_dir: pathlib.Path, epoch: int, killed_dir: pathlib.Path):
    """Make killed_dir look like a run that was killed right after `epoch`: only that
    epoch's checkpoint, with `last` pointing at it, which is what auto-resume loads."""
    killed_dir.mkdir()
    shutil.copytree(finished_dir / f"step_{epoch}", killed_dir / f"step_{epoch}")
    (killed_dir / "last").symlink_to(killed_dir / f"step_{epoch}", target_is_directory=True)


@pytest.mark.parametrize("mode", MODES)
def test_killed_run_continues_lr_schedule(tmp_path: pathlib.Path, conf, monkeypatch, mode):
    torch.set_num_threads(2)  # see test_resume_keeps_lr_schedule
    base = base_overrides(conf, mode) + [f"trainer.max_epoch={EPOCHS}"]
    lrs = record_step_lrs(monkeypatch)

    run(base + [f"checkpoint.save_dir={tmp_path / 'A'}"])
    uninterrupted = list(lrs)
    assert len(uninterrupted) == EPOCHS * STEPS_PER_EPOCH

    # After epoch 2: end of warm-up. After 4: end of decay. After 5: inside the cool-down.
    for killed_after in [2, 4, 5]:
        killed_dir = tmp_path / f"B{killed_after}"
        copy_as_killed_run(tmp_path / "A", killed_after, killed_dir)
        lrs.clear()
        run(base + [f"checkpoint.save_dir={killed_dir}"])
        expected = uninterrupted[killed_after * STEPS_PER_EPOCH :]
        assert lrs == pytest.approx(expected), (
            f"resumed after epoch {killed_after}: lrs {lrs} != uninterrupted {expected}"
        )
        for epoch in range(killed_after + 1, EPOCHS + 1):
            step = f"step_{epoch}"
            assert saved_scheduler_steps(killed_dir / step) == saved_scheduler_steps(tmp_path / "A" / step)


def test_checkpoint_without_step_count_resumes(tmp_path: pathlib.Path, conf, monkeypatch):
    """Checkpoints saved before the step count was added: train.py estimates it from the
    completed epochs. Per-step, that is epochs x max_samples / grad_acc_steps."""
    torch.set_num_threads(2)
    base = base_overrides(conf, PER_STEP) + [f"trainer.max_epoch={EPOCHS}"]
    lrs = record_step_lrs(monkeypatch)

    run(base + [f"checkpoint.save_dir={tmp_path / 'A'}"])
    uninterrupted = list(lrs)
    assert saved_scheduler_steps(tmp_path / "A" / "step_4") == 4 * STEPS_PER_EPOCH

    killed_dir = tmp_path / "B"
    copy_as_killed_run(tmp_path / "A", 4, killed_dir)
    metadata_file = killed_dir / "step_4" / "metadata.pt"
    metadata = torch.load(metadata_file, weights_only=False)
    del metadata["lr_scheduler_steps"]
    torch.save(metadata, metadata_file)

    lrs.clear()
    run(base + [f"checkpoint.save_dir={killed_dir}"])
    assert lrs == pytest.approx(uninterrupted[4 * STEPS_PER_EPOCH :])


def test_extended_finished_run_matches_longer_run(tmp_path: pathlib.Path, conf, monkeypatch):
    """The LR-probe workflow: a run scheduled for 4 epochs with a 1-epoch cool-down follows
    the 6-epoch schedule exactly up to epoch 4. Rerunning it with max_epoch=6 and the
    normal cool-down must then continue as if it had always been a 6-epoch run.

    Before the fix, epoch 5 reused the lr saved in the epoch-4 checkpoint, which came from
    the short run's cool-down."""
    torch.set_num_threads(2)
    base = base_overrides(conf, [])
    lrs = record_step_lrs(monkeypatch)

    run(base + [f"checkpoint.save_dir={tmp_path / 'A'}", f"trainer.max_epoch={EPOCHS}"])
    uninterrupted = list(lrs)

    short_run = base_overrides(conf, [], cooldown_epochs=1) + ["trainer.max_epoch=4"]
    lrs.clear()
    run(short_run + [f"checkpoint.save_dir={tmp_path / 'B'}"])
    assert lrs == pytest.approx(uninterrupted[: 4 * STEPS_PER_EPOCH])

    lrs.clear()
    run(base + [f"checkpoint.save_dir={tmp_path / 'B'}", f"trainer.max_epoch={EPOCHS}"])
    assert lrs == pytest.approx(uninterrupted[4 * STEPS_PER_EPOCH :])
