"""Gradient-norm logging (trainer.gradient_log_level), added 2026-12.

See Docs/lr_resume_and_grad_logging.md. With gradient_log_level=1 each epoch's train logs get avg_grad_norm, max_grad_norm and (when clipping is on) clipped_fraction, and the .out log gets one line. Before 2026-12 the average was never accumulated under FSDP, so it logged 0.

The unit tests check GradNormStats on hand-picked norms. The end-to-end tests train the tiny debug model for one epoch (as in test_lr_resume.py) and read the logs that train_one_epoch returns.
"""

import logging
import os.path as osp
import pathlib

import pytest
import torch
from hydra import compose, initialize

from walrus.train import CONFIG_DIR, CONFIG_NAME, main
from walrus.trainer.training import GradNormStats, Trainer

SPEED_OVERRIDES = [
    "+model.include_d=[2]",
    "data.module_parameters.max_samples=4",  # 4 micro-batches = 4 optimizer steps
    "trainer.grad_acc_steps=1",
    "data_workers=0",
    "++trainer.debug_mode=True",
    "trainer.short_validation_length=1",
    "trainer.max_rollout_steps=2",
    "++trainer.skip_spectral_metrics=True",
    "trainer.max_epoch=1",
]
GRAD_KEYS = ["avg_grad_norm", "max_grad_norm", "clipped_fraction"]


# ---- GradNormStats on known values ----


def test_stats_with_clipping():
    stats = GradNormStats(device="cpu", clip_value=10.0)
    for norm in [1.0, 3.0, 12.0, 4.0]:
        stats.add(torch.tensor(norm))
    logs = stats.summary()
    assert logs["avg_grad_norm"] == pytest.approx(5.0)
    assert logs["max_grad_norm"] == pytest.approx(12.0)
    assert logs["clipped_fraction"] == pytest.approx(0.25)  # only 12 > 10
    line = stats.describe(epoch=3, max_epoch=100)
    assert line == "Epoch 3/100: gradient norm avg 5, max 12, clipped 1/4 optimizer steps (clip 10)"


def test_stats_without_clipping():
    stats = GradNormStats(device="cpu", clip_value=0)
    stats.add(torch.tensor(2.0))
    stats.add(torch.tensor(4.0))
    logs = stats.summary()
    assert logs == {"avg_grad_norm": pytest.approx(3.0), "max_grad_norm": pytest.approx(4.0)}
    assert "no clipping" in stats.describe(epoch=1, max_epoch=1)


def test_stats_with_no_steps():
    stats = GradNormStats(device="cpu", clip_value=10.0)
    assert stats.summary() == {}
    assert "not recorded" in stats.describe(epoch=1, max_epoch=1)


# ---- End to end: one epoch of the debug model ----


def train_one_epoch_logs(conf, monkeypatch, save_dir, extra_overrides):
    """Train one epoch from scratch, checkpointing to save_dir, and return its train logs.

    Each run needs its own save_dir: otherwise a second run would auto-resume from the
    first one's finished checkpoint and train nothing."""
    torch.set_num_threads(2)  # the login node's per-process CPU limit; see test_lr_resume.py
    recorded = []
    original = Trainer.train_one_epoch

    def recording_train_one_epoch(trainer, *args, **kwargs):
        loss, train_logs = original(trainer, *args, **kwargs)
        recorded.append(dict(train_logs))
        return loss, train_logs

    monkeypatch.setattr(Trainer, "train_one_epoch", recording_train_one_epoch)
    cfg_dir = osp.relpath(CONFIG_DIR, pathlib.Path(__file__).resolve().parent)
    with initialize(config_path=str(cfg_dir)):
        overrides = conf + SPEED_OVERRIDES + extra_overrides + [f"checkpoint.save_dir={save_dir}"]
        main(compose(config_name=CONFIG_NAME, overrides=overrides))
    assert len(recorded) == 1
    return recorded[0]


def test_logging_off_by_default(conf, monkeypatch, tmp_path):
    logs = train_one_epoch_logs(conf, monkeypatch, tmp_path / "run", ["trainer.gradient_log_level=0"])
    for key in GRAD_KEYS:
        assert key not in logs


def test_logged_values_and_out_line(conf, monkeypatch, tmp_path, caplog):
    with caplog.at_level(logging.INFO):
        logs = train_one_epoch_logs(
            conf, monkeypatch, tmp_path / "run", ["trainer.gradient_log_level=1", "trainer.clip_gradient=1e6"]
        )
    assert 0 < logs["avg_grad_norm"] <= logs["max_grad_norm"]
    assert logs["clipped_fraction"] == 0.0  # nothing reaches a clip value of 1e6
    assert "gradient norm avg" in caplog.text
    assert "clipped 0/4 optimizer steps" in caplog.text


def test_tiny_clip_value_clips_every_step(conf, monkeypatch, tmp_path):
    logs = train_one_epoch_logs(
        conf, monkeypatch, tmp_path / "run", ["trainer.gradient_log_level=1", "trainer.clip_gradient=1e-8"]
    )
    assert logs["clipped_fraction"] == 1.0


def test_norm_from_clipping_matches_separate_computation(conf, monkeypatch, tmp_path):
    """With clipping on, the logged norm is the one clip_grad_norm_ returns. With clipping
    off, it is computed separately. A clip value no step reaches leaves the gradients
    unchanged, and runs are seeded, so both must log the same norms."""
    with_clipping = train_one_epoch_logs(
        conf, monkeypatch, tmp_path / "A", ["trainer.gradient_log_level=1", "trainer.clip_gradient=1e6"]
    )
    without_clipping = train_one_epoch_logs(
        conf, monkeypatch, tmp_path / "B", ["trainer.gradient_log_level=1", "trainer.clip_gradient=0"]
    )
    assert "clipped_fraction" not in without_clipping
    for key in ["avg_grad_norm", "max_grad_norm"]:
        assert without_clipping[key] == pytest.approx(with_clipping[key], rel=1e-5)
