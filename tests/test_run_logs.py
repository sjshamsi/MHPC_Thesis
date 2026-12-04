"""Tests for Tools/run_logs, using tiny fake log files written to a temporary folder."""

import pathlib
import pickle
import sys

import pandas as pd
import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "Tools" / "run_logs"))
import plots as pl  # noqa: E402
import readers as rl  # noqa: E402


def write_pickle(folder, name, data):
    path = folder / "viz" / "loss_dicts" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as file:
        pickle.dump(data, file)
    return path


@pytest.fixture
def run_folder(tmp_path):
    """A fake run with one-step, rollout and test pickles."""
    write_pickle(tmp_path, "valid_loss_dict_epoch4_rank0.pkl", {
        "valid_rayleigh_benard/full_VRMSE_T=all_mean": torch.tensor(0.5),
        "valid_rayleigh_benard/velocity_x_VRMSE_T=all_median": torch.tensor(0.25),
        "valid_new_dataset/full_PearsonR_T=all_std": torch.tensor(0.1),
        "not_a_score": 3.0,  # should be skipped
    })
    write_pickle(tmp_path, "test_loss_dict_epoch4_rank0.pkl", {"test_rayleigh_benard/full_VRMSE_T=all_mean": torch.tensor(9.0)})
    # Rollout ranges 0:1, 1:2 and 2:8 with means 1, 2 and 3: the mean over steps 1-8 is (1 + 2 + 6 * 3) / 8.
    write_pickle(tmp_path, "rollout_valid_loss_dict_epoch5_rank0.pkl", {
        "rollout_valid_rayleigh_benard/full_VRMSE_T=0:1_mean": torch.tensor(1.0),
        "rollout_valid_rayleigh_benard/full_VRMSE_T=1:2_mean": torch.tensor(2.0),
        "rollout_valid_rayleigh_benard/full_VRMSE_T=2:8_mean": torch.tensor(3.0),
        "rollout_valid_rayleigh_benard/full_VRMSE_T=all_median": torch.tensor(2.5),
    })
    curve = torch.tensor([1.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0])
    write_pickle(tmp_path, "rollout_valid_time_logs_epoch5_rank0.pkl", {"rayleigh_benard": {
        "rollout_valid_rayleigh_benard/full_VRMSE_rollout_mean": curve,
        "rollout_valid_rayleigh_benard/full_VRMSE_rollout_median": curve / 2,
        "rollout_valid_rayleigh_benard/full_VRMSE_rollout_std": curve * 0,
    }})
    return tmp_path


def test_read_loss_dicts(run_folder):
    scores = rl.read_loss_dicts(run_folder, "fake", splits=["valid"])
    assert set(scores["run"]) == {"fake"}
    assert len(scores) == 3  # the non-score key is skipped
    row = scores[scores["field"] == "velocity_x"].iloc[0]
    assert (row["dataset"], row["metric"], row["steps"], row["statistic"], row["value"]) == ("RB", "VRMSE", "all", "median", 0.25)
    assert "new_dataset" in set(scores["dataset"])  # no short name, so it keeps its full name
    assert set(scores["epoch"]) == {4}


def test_test_splits_only_when_asked(run_folder):
    assert "test" not in set(rl.read_loss_dicts(run_folder, "fake")["split"])
    assert "test" in set(rl.read_loss_dicts(run_folder, "fake", include_test=True)["split"])


def test_epoch_override(run_folder):
    scores = rl.read_loss_dicts(run_folder, "fake", splits=["valid"], epoch=100)
    assert set(scores["epoch"]) == {100}


def test_time_logs_and_step_averages(run_folder):
    curves = rl.read_time_logs(run_folder, "fake")
    assert curves["step"].max() == 8 and set(curves["statistic"]) == {"mean", "median", "std"}
    up_to_8 = rl.average_up_to_step(curves, 8)
    assert set(up_to_8["statistic"]) == {"mean", "median curve"}  # std is dropped, median is renamed
    from_curve = up_to_8[up_to_8["statistic"] == "mean"]["value"].item()
    from_ranges = rl.combine_ranges_mean(rl.read_loss_dicts(run_folder, "fake", splits=["rollout_valid"]), 8)["value"].item()
    assert from_curve == pytest.approx(21 / 8) and from_ranges == pytest.approx(21 / 8)
    with pytest.raises(ValueError):
        rl.combine_ranges_mean(rl.read_loss_dicts(run_folder, "fake", splits=["rollout_valid"]), 5)


def test_overall_counts_datasets(run_folder):
    scores = rl.read_loss_dicts(run_folder, "fake", splits=["valid"])
    result = rl.overall(scores[scores["metric"] == "VRMSE"])
    assert result["value"].item() == 0.5 and result["n_datasets"].item() == 1


OUT_JOB_1 = """\
[2026-01-01 10:00:00,000][walrus][INFO] - Run experiment fake
[2026-01-01 10:00:01,000][walrus.trainer.training][INFO] - Epoch 1/3: starting training
[2026-01-01 10:00:02,000][walrus.trainer.training][INFO] - Epoch    1, Batch 1/50, Rank   0, SyncStep: False:
\t Data: rayleigh_benard                 , loss  3.0000, mem 11.50 GB, total_time 0.500s, data 0.0020s, fwd 0.200s, bw 0.300s, opt 0.000s
something the reader doesn't know about
[2026-01-01 10:10:01,000][walrus.trainer.training][INFO] - Epoch 1/3: training loss 9.5000
[2026-01-01 10:10:02,000][walrus.trainer.training][INFO] - Epoch 1/3: starting rollout valid validation
[2026-01-01 10:10:03,000][walrus.trainer.training][INFO] - rollout_valid: rayleigh_benard, Batch 1/2, Rank   1: Field-time-averaged VRMSE  1.2345, mem  1.50 GB, total_time 7.000s, model 6.9000s
[2026-01-01 10:12:02,000][walrus.trainer.training][INFO] - Epoch 1/3: rollout valid loss 0.75
[2026-01-01 10:12:03,000][walrus.trainer.training][INFO] - Epoch 2/3: starting training
"""

OUT_JOB_2 = """\
[2026-01-02 10:00:01,000][walrus.trainer.training][INFO] - Epoch 2/3: starting training
[2026-01-02 10:20:01,000][walrus.trainer.training][INFO] - Epoch 2/3: training loss 8.0000
[2026-01-02 10:20:02,000][walrus.trainer.training][INFO] - Epoch 3/3: starting rollout test validation
[2026-01-02 10:20:03,000][walrus.trainer.training][INFO] - rollout_test: rayleigh_benard, Batch 1/2, Rank   0: Field-time-averaged VRMSE  9.9999, mem  1.50 GB, total_time 7.000s, model 6.9000s
"""


@pytest.fixture
def out_folder(tmp_path):
    (tmp_path / "100.out").write_text(OUT_JOB_1)
    (tmp_path / "200.out").write_text(OUT_JOB_2)
    return tmp_path


def test_read_out_files(out_folder):
    tables = rl.read_out_files(out_folder, "fake")
    phases, batches, scores = tables["phases"], tables["batches"], tables["scores"]
    assert set(phases["max_epoch"]) == {3}  # not fixed at 100
    batch = batches.iloc[0]
    assert (batch["dataset"], batch["loss"], batch["mem_GB"], batch["fwd_s"]) == ("RB", 9.0, 11.5, 0.2)  # the printed loss is squared
    score = scores.iloc[0]
    assert (score["epoch"], score["kind"], score["rank"], score["vrmse"]) == (1, "rollout_valid", 1, 1.2345)
    assert "rollout_test" not in set(scores["kind"]) and "rollout test" not in set(phases["phase"])
    with_test = rl.read_out_files(out_folder, "fake", include_test=True)
    assert "rollout_test" in set(with_test["scores"]["kind"])


def test_newest_job_and_durations(out_folder):
    phases = rl.read_out_files(out_folder, "fake")["phases"]
    starts = phases[(phases["phase"] == "training") & (phases["event"] == "start")]
    assert sorted(starts["job"]) == ["100", "100", "200"]  # epoch 2 was started by both jobs
    newest = rl.newest_job_only(starts, ["run", "epoch"])
    assert set(newest[newest["epoch"] == 2]["job"]) == {"200"}
    durations = rl.phase_durations(phases).set_index(["job", "epoch", "phase"])["minutes"]
    assert durations[("100", 1, "training")] == 10.0
    assert ("100", 2, "training") not in durations.index  # stopped partway through, so it has no end


def test_helpers():
    assert rl.step_range_label("2:8") == "3-8" and rl.step_range_label("0:1") == "1"
    assert rl.sorted_step_ranges(["all", "8:22", "0:1", "2:8"]) == ["0:1", "2:8", "8:22", "all"]
    assert rl.number_after("loss  2.42, mem 13.1 GB", "mem") == 13.1
    assert pd.isna(rl.number_after("no number here", "mem"))
    assert rl.split_field_and_metric("velocity_x_VRMSE") == ("velocity_x", "VRMSE")


def test_plots_build(run_folder):
    scores = rl.read_loss_dicts(run_folder, "fake", splits=["valid"])
    one = scores[(scores["field"] == "full") & (scores["metric"] == "VRMSE")]
    assert len(pl.plot_by_dataset(one, statistics=("mean",)).data) == 1
    two_runs = pd.concat([one, one.assign(run="other", value=0.7)])
    over = pl.plot_over_epochs(pd.concat([two_runs, two_runs.assign(epoch=6)]), statistics=("mean",))
    assert len(over.data) == 2
