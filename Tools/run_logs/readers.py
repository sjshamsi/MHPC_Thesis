"""Read a run's logs into tidy pandas tables.

Every reader takes a path and a `run` label that you choose, such as "H768 grid" or "H768 ft-RB e100".
The label goes into a `run` column, so tables from different runs can be joined with pd.concat() and
compared. Our functions are general and do not guesses what kind of run a folder holds and we can decide
when you use them.

The kind of run sources we use:
    - loss-dict pickles (viz/loss_dicts/*_loss_dict_epoch*_rank0.pkl) has summary scores
    - time-log pickles (viz/loss_dicts/*_time_logs_epoch*_rank0.pkl) has one value per rollout step
    - SLURM .out files have training loss, logged batches, phase times and per-batch validation scores
    - SLURM .err files have warnings and errors
    - sacct: how each job ended
    - checkpoints/step_*/metadata.pt have our custom FLOPs and tokens count culminations
    - offline W&B files (wandb/offline-run-*-<id>/run-<id>.wandb) has everything sent to W&B

Test scores (splits with "test" in their name) are skipped unless you pass include_test=True,
because we keep them for the final results.

See README.md in this folder for what each table contains and what can be plotted from it.
"""

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

# Short names for the datasets we use. A dataset that isn't listed keeps its full name.
SHORT = {
    "acoustic_scattering_discontinuous": "AD",
    "acoustic_scattering_inclusions": "AI",
    "acoustic_scattering_maze": "AM",
    "euler_multi_quadrants_openBC": "EMQ-O",
    "euler_multi_quadrants_periodicBC": "EMQ-P",
    "gray_scott_reaction_diffusion": "GS",
    "planetswe": "PS",
    "rayleigh_benard": "RB",
    "shear_flow": "SF",
}

# Metric names the trainer uses. Used to split names like "velocity_x_VRMSE", where the field
# also contains "_". A metric that isn't listed is split at the last "_".
METRICS = ["VRMSE", "NRMSE", "MAE", "PearsonR", "MSE", "NMSE", "RMSE", "VMSE", "NMAE", "LInfinity"]

# The columns that describe a score, in the order the tables use.
SCORE_COLUMNS = ["run", "split", "epoch", "dataset", "field", "metric", "steps", "statistic"]


# ---------------------------------------------------------------- small helpers

def text_between(text, start, end):
    """
    Return the text between start and end, with spaces removed from both ends.

    Example: text_between("Epoch 60/100", "Epoch ", "/") gives "60".
    Raises ValueError if start isn't in the text.
    """
    if start not in text:
        raise ValueError(f"{start!r} isn't in {text[:80]!r}")
    text_after_start = text.split(start, 1)[1]  # 1 = only split at the first match
    return text_after_start.split(end, 1)[0].strip()


def number_after(text, label):
    """
    Return the number that follows label, or NaN if there isn't one.

    Example: number_after("loss  2.42, mem 13.1 GB", "mem") gives 13.1.
    """
    position = text.find(label)
    if position == -1:
        return np.nan
    rest = text[position + len(label):].lstrip()
    digits = ""
    for character in rest:
        if character in "0123456789.-+eE":
            digits += character
        else:
            break
    # Remove a trailing "e" or "E" that belongs to the next word, such as "1.5e" in "1.5ep".
    while digits and digits[-1] in "eE+-":
        digits = digits[:-1]
    try:
        return float(digits)
    except ValueError:
        return np.nan


def short_name(dataset, short_names=None):
    """The dataset's short name, such as "RB", or its full name if it doesn't have one."""
    if short_names is None:
        short_names = SHORT
    return short_names.get(dataset, dataset)


def is_test_split(split):
    """True for splits that hold test scores, such as "test" or "rollout_test"."""
    return "test" in split


def newest_job_only(df, keys):
    """Keep only the newest job's rows for each group of keys.

    If a job is stopped partway through an epoch, the next job repeats it. Example:
    newest_job_only(phases, ["run", "epoch", "phase"]). Job numbers increase over time.
    """
    job_number = pd.to_numeric(df["job"], errors="coerce")
    newest = job_number.groupby([df[k] for k in keys]).transform("max")
    return df[job_number == newest]


def step_range_label(steps):
    """Turn a loss-dict step range into rollout steps: "2:8" -> "3-8", "0:1" -> "1", "all" -> "all".

    Python counts from 0 and leaves out the end, so "2:8" covers steps 3 to 8.
    """
    if ":" not in steps:
        return steps
    start, end = steps.split(":")
    first = int(start) + 1
    if first == int(end):
        return end
    return f"{first}-{end}"


def sorted_step_ranges(steps_values):
    """Sort step ranges by their first step, with "all" last. Example: ["2:8", "all", "0:1"] -> ["0:1", "2:8", "all"]."""
    ranges = [s for s in set(steps_values) if ":" in s]
    others = sorted(s for s in set(steps_values) if ":" not in s)
    return sorted(ranges, key=lambda s: int(s.split(":")[0])) + others


# ---------------------------------------------------------------- finding files

def pickle_info(path):
    """
    Read a pickle's split, kind and epoch from its name.

    Example: "rollout_valid_loss_dict_epoch100_rank0.pkl" gives
    {"split": "rollout_valid", "kind": "loss_dict", "epoch": 100, "rank": 0}. Returns None for other files.
    """
    stem = Path(path).stem
    for kind in ["loss_dict", "time_logs"]:
        marker = f"_{kind}_epoch"
        if marker in stem:
            split, ending = stem.split(marker)
            epoch, _, rank = ending.partition("_rank")
            if epoch.isdigit():
                return {"split": split, "kind": kind, "epoch": int(epoch), "rank": int(rank) if rank.isdigit() else None}
    return None


def inventory(folder):
    """
    List the log files in a folder and its subfolders, without interpreting them.

    Shows pickles (with their split and epoch), .out and .err files, checkpoint metadata and W&B
    folders. Use it to see what a new run has, before deciding what to plot.
    """
    folder = Path(folder)
    rows = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        row = {"path": str(path.relative_to(folder)), "kind": None, "split": None, "epoch": None,
               "size_MB": round(path.stat().st_size / 1e6, 3)}
        info = pickle_info(path) if path.suffix == ".pkl" else None
        if info is not None:
            row.update(kind=info["kind"], split=info["split"], epoch=info["epoch"])
        elif path.suffix in (".out", ".err"):
            row["kind"] = path.suffix[1:]
        elif path.name == "metadata.pt":
            row["kind"] = "checkpoint metadata"
        elif path.suffix == ".wandb":
            row["kind"] = "wandb offline"
        else:
            continue  # leave out everything else, such as model weights and images
        rows.append(row)
    return pd.DataFrame(rows, columns=["path", "kind", "split", "epoch", "size_MB"])


def find_pickles(folder, kind, splits=None, epochs=None, include_test=False):
    """
    Find a run's pickles of one kind ("loss_dict" or "time_logs"), sorted by split and epoch.

    folder can be the run folder or its viz/loss_dicts folder.
    """
    folder = Path(folder)
    if (folder / "viz" / "loss_dicts").is_dir():
        folder = folder / "viz" / "loss_dicts"
    found = []
    for path in folder.glob("*.pkl"):
        info = pickle_info(path)
        if info is None or info["kind"] != kind:
            continue
        if is_test_split(info["split"]) and not include_test:
            continue
        if splits is not None and info["split"] not in splits:
            continue
        if epochs is not None and info["epoch"] not in epochs:
            continue
        found.append((info["split"], info["epoch"], path))
    return [path for _, _, path in sorted(found)]


# ---------------------------------------------------------------- loss-dict pickles

def split_score_name(name, split, metrics=None):
    """
    Split a loss-dict name into its parts. Returns None if the name doesn't follow the pattern.

    Example: split_score_name("rollout_valid_rayleigh_benard/velocity_x_VRMSE_T=2:8_median", "rollout_valid")
    gives {"dataset": "rayleigh_benard", "field": "velocity_x", "metric": "VRMSE", "steps": "2:8",
    "statistic": "median"}.
    """
    if "/" not in name or "_T=" not in name:
        return None
    dataset_part, score_part = name.split("/", 1)
    field_and_metric, steps_and_statistic = score_part.split("_T=", 1)
    steps, _, statistic = steps_and_statistic.rpartition("_")
    field, metric = split_field_and_metric(field_and_metric, metrics)
    return {"dataset": dataset_part.removeprefix(f"{split}_"), "field": field, "metric": metric,
            "steps": steps, "statistic": statistic}


def split_field_and_metric(text, metrics=None):
    """Split "velocity_x_VRMSE" into ("velocity_x", "VRMSE"), using the known metric names."""
    for metric in metrics or METRICS:
        if text.endswith(f"_{metric}"):
            return text[: -len(metric) - 1], metric
    field, _, metric = text.rpartition("_")
    return field, metric


def as_number(value):
    """Turn a tensor or number into a plain float."""
    if hasattr(value, "item"):
        return float(value.item())
    return float(value)


def read_loss_dict(path, run, epoch=None, short_names=None):
    """
    Read one loss-dict pickle into a table with one row per score.

    Columns: run, split, epoch, dataset, field, metric, steps, statistic, value, dataset_full.
    epoch overrides the epoch in the filename. Validation-only runs, such as spot-checks, save their
    files as max_epoch + 1 (for example 101), so pass the checkpoint's real epoch here.
    """
    info = pickle_info(path)
    split = info["split"]
    loss_dict = pd.read_pickle(path)
    rows = []
    for name, value in loss_dict.items():
        parts = split_score_name(name, split)
        if parts is None:
            continue  # skip anything that isn't a score, such as extra keys added later
        rows.append({
            "run": run,
            "split": split,
            "epoch": epoch if epoch is not None else info["epoch"],
            "dataset": short_name(parts["dataset"], short_names),
            "field": parts["field"],
            "metric": parts["metric"],
            "steps": parts["steps"],
            "statistic": parts["statistic"],
            "value": as_number(value),
            "dataset_full": parts["dataset"],
        })
    return pd.DataFrame(rows, columns=SCORE_COLUMNS + ["value", "dataset_full"])


def read_loss_dicts(folder, run, splits=None, epochs=None, include_test=False, epoch=None, short_names=None):
    """Read all of a run's loss-dict pickles into one table. See read_loss_dict for the columns.

    splits: only these splits, such as ["valid"] or ["rollout_valid"]. Default: all except test.
    epochs: only these epochs, as written in the filenames.
    epoch: override the epoch of every file (for a validation-only run with one checkpoint).
    """
    tables = [read_loss_dict(path, run, epoch, short_names)
              for path in find_pickles(folder, "loss_dict", splits, epochs, include_test)]
    if not tables:
        return pd.DataFrame(columns=SCORE_COLUMNS + ["value", "dataset_full"])
    return pd.concat(tables, ignore_index=True)


# ---------------------------------------------------------------- time-log pickles

def read_time_log(path, run, epoch=None, short_names=None, metrics=None):
    """
    Read one time-log pickle into a table with one row per curve and rollout step.

    Columns: run, split, epoch, dataset, field, metric, statistic, step, value, dataset_full.
    Steps are numbered from 1. Each curve summarises the rollouts at each step, so averaging a
    "mean" curve over steps gives an exact mean, but averaging a "median" curve doesn't give a median.
    """
    info = pickle_info(path)
    split = info["split"]
    time_logs = pd.read_pickle(path)  # {dataset: {curve name: tensor with one value per step}}
    frames = []
    for dataset, curves in time_logs.items():
        for name, values in curves.items():
            # Example name: "rollout_valid_rayleigh_benard/velocity_x_VRMSE_rollout_median"
            if "/" not in name or "_rollout_" not in name:
                continue
            score_part = name.split("/", 1)[1]
            field_and_metric, statistic = score_part.rsplit("_rollout_", 1)
            field, metric = split_field_and_metric(field_and_metric, metrics)
            values = np.asarray(values.numpy() if hasattr(values, "numpy") else values, dtype=float)
            frames.append(pd.DataFrame({
                "run": run,
                "split": split,
                "epoch": epoch if epoch is not None else info["epoch"],
                "dataset": short_name(dataset, short_names),
                "field": field,
                "metric": metric,
                "statistic": statistic,
                "step": np.arange(1, len(values) + 1),
                "value": values,
                "dataset_full": dataset,
            }))
    columns = ["run", "split", "epoch", "dataset", "field", "metric", "statistic", "step", "value", "dataset_full"]
    if not frames:
        return pd.DataFrame(columns=columns)
    return pd.concat(frames, ignore_index=True)[columns]


def read_time_logs(folder, run, splits=None, epochs=None, include_test=False, epoch=None, short_names=None):
    """Read all of a run's time-log pickles into one table. See read_time_log for the columns."""
    tables = [read_time_log(path, run, epoch, short_names)
              for path in find_pickles(folder, "time_logs", splits, epochs, include_test)]
    if not tables:
        return pd.DataFrame(columns=["run", "split", "epoch", "dataset", "field", "metric", "statistic", "step",
                                     "value", "dataset_full"])
    return pd.concat(tables, ignore_index=True)


# ---------------------------------------------------------------- summaries

def overall(scores, field="full"):
    """
    Average over the datasets, giving each dataset equal weight.

    Works on a loss-dict table (or one from average_up_to_step). Adds n_datasets, the number of
    datasets averaged, so you can check that every epoch and run has all of them. Example: the mean
    of the 9 datasets' mean rollout VRMSE over all steps is $f_\text{up}$.
    """
    selected = scores[scores["field"] == field]
    keys = [c for c in selected.columns if c not in ("dataset", "dataset_full", "value")]
    grouped = selected.groupby(keys, dropna=False)["value"]
    result = grouped.mean().rename("value").to_frame()
    result["n_datasets"] = grouped.size()
    return result.reset_index()


def average_up_to_step(time_logs, last_step, first_step=1):
    """
    Average each time-log curve over steps first_step to last_step.

    For "mean" curves, this is exact: the mean over rollouts of each rollout's average error over those
    steps. For "median" curves, it's only an approximation of a median, because a different rollout
    can be in the middle at each step, so the statistic is renamed "median curve". "std" curves are dropped.
    """
    selected = time_logs[(time_logs["step"] >= first_step) & (time_logs["step"] <= last_step)]
    selected = selected[selected["statistic"].isin(["mean", "median"])]
    keys = [c for c in selected.columns if c not in ("step", "value")]
    result = selected.groupby(keys, dropna=False)["value"].mean().reset_index()
    result["statistic"] = result["statistic"].replace({"median": "median curve"})
    result["steps"] = f"{first_step - 1}:{last_step}"  # same style as the loss-dict ranges
    return result


def combine_ranges_mean(scores, last_step):
    """
    Combine loss-dict step ranges into one mean over steps 1 to last_step.

    Each range's mean is weighted by its number of steps. Only means can be combined like this.
    last_step must be the end of a range, such as 8 or 22 for ranges 0:1, 1:2, 2:8, 8:22 and 22:64.
    """
    means = scores[(scores["statistic"] == "mean") & (scores["steps"].str.contains(":"))].copy()
    means["start"] = means["steps"].str.split(":").str[0].astype(int)
    means["end"] = means["steps"].str.split(":").str[1].astype(int)
    ends = sorted(means["end"].unique())
    if last_step not in ends:
        raise ValueError(f"last_step must be the end of a range: one of {ends}")
    means = means[means["end"] <= last_step]
    means["weighted"] = means["value"] * (means["end"] - means["start"])
    keys = [c for c in means.columns if c not in ("steps", "value", "start", "end", "weighted")]
    grouped = means.groupby(keys, dropna=False)
    result = (grouped["weighted"].sum() / last_step).rename("value").reset_index()
    result["steps"] = f"0:{last_step}"
    return result


# ---------------------------------------------------------------- SLURM .out files

def phase_from_message(message):
    """
    Split a phase message into (phase, event, value).

    Examples: "starting rollout valid validation" -> ("rollout valid", "start", NaN),
    "training loss 7.6969" -> ("training", "end", 7.6969). Returns None for other messages.
    """
    if message.startswith("starting "):
        return message.removeprefix("starting ").removesuffix(" validation"), "start", np.nan
    if " loss " in message:
        phase, _, value = message.partition(" loss ")
        return phase, "end", number_after(" " + value, " ")
    return None


def epoch_and_max(text):
    """Read "60/100" into (60, 100). Returns None if the text isn't like that."""
    epoch, _, max_epoch = text.strip().partition("/")
    if epoch.isdigit() and max_epoch.isdigit():
        return int(epoch), int(max_epoch)
    return None


def read_out_file(path, run, include_test=False, epoch=None, short_names=None):
    """
    Read one SLURM .out file into 3 tables, returned as a dictionary:

    - "phases": one row per phase line. Columns: run, job, time, epoch, max_epoch, phase, event, value.
      phase is "training", "valid", "rollout valid", "test", ...; event is "start" or "end";
      value is the loss printed at the end. "checkpoint" rows mark when a checkpoint was saved.
    - "batches": one row per logged training micro-batch. Columns: run, job, time, epoch, batch,
      n_batches, rank, sync_step, dataset, printed_loss, loss, mem_GB, avg_batch_s, data_s, fwd_s, bw_s, opt_s.
      The trainer prints the square root of the batch's loss, so loss = printed_loss ** 2.
    - "scores": one row per validation batch. Columns: run, job, time, epoch, kind, dataset, batch,
      n_batches, rank, vrmse, mem_GB, total_s, model_s. For rollouts, each row is one rollout.

    Validation lines don't show their epoch, so they get the epoch of the last "starting" line.
    epoch overrides every epoch in the file (for a validation-only run). Lines that aren't recognised
    are skipped. Test scores are skipped unless include_test=True.
    """
    path = Path(path)
    job = path.stem
    phases, batches, scores = [], [], []
    current_epoch = None
    header = None  # the first line of a training batch, waiting for its "Data:" line

    with open(path, errors="replace") as file:  # errors="replace" stops unreadable characters from causing an error
        for line in file:
            time = None
            if line.startswith("["):
                try:
                    time = pd.Timestamp(text_between(line, "[", ","))  # "[2026-11-17 07:25:34,239][..." -> 2026-11-17 07:25:34
                except ValueError:
                    time = None

            # "... - Epoch 60/100: starting training" or "... - Epoch 60/100: training loss 7.6969"
            if " - Epoch " in line and "/" in line.split(" - Epoch ", 1)[1].split(":", 1)[0]:
                after = line.split(" - Epoch ", 1)[1]
                numbers = epoch_and_max(after.split(":", 1)[0])
                parsed = phase_from_message(after.split(": ", 1)[1].strip()) if numbers and ": " in after else None
                if parsed is not None:
                    phase, event, value = parsed
                    if event == "start":
                        current_epoch = numbers[0]
                    if is_test_split(phase.replace(" ", "_")) and not include_test:
                        continue
                    phases.append({"run": run, "job": job, "time": time,
                                   "epoch": epoch if epoch is not None else numbers[0], "max_epoch": numbers[1],
                                   "phase": phase, "event": event, "value": value})
                    continue

            # Training batch, line 1: "... - Epoch   60, Batch 201/2000, Rank   3, SyncStep: False:"
            if ", Batch " in line and "SyncStep" in line and " - Epoch" in line:
                try:
                    header = {"run": run, "job": job, "time": time,
                              "epoch": epoch if epoch is not None else int(text_between(line, " - Epoch", ",")),
                              "batch": int(text_between(line, "Batch ", "/")),
                              "n_batches": int(text_between(line, "Batch ", ",").split("/")[1]),
                              "rank": int(text_between(line, "Rank", ",")),
                              "sync_step": "SyncStep: True" in line}
                except ValueError:
                    header = None
                continue

            # Training batch, line 2: "\t Data: rayleigh_benard, loss 2.42, mem 13.1 GB, total_time 0.6s, data 0.003s, ..."
            if line.lstrip().startswith("Data:") and header is not None:
                dataset = text_between(line, "Data:", ",")
                printed_loss = number_after(line, " loss ")
                batches.append({
                    **header,  # ** copies everything from the header line into this row
                    "dataset": short_name(dataset, short_names),
                    "printed_loss": printed_loss,
                    "loss": printed_loss ** 2,
                    "mem_GB": number_after(line, " mem "),
                    "avg_batch_s": number_after(line, " total_time "),  # average over the last log_interval batches
                    "data_s": number_after(line, " data "),
                    "fwd_s": number_after(line, " fwd "),
                    "bw_s": number_after(line, " bw "),
                    "opt_s": number_after(line, " opt "),
                })
                header = None
                continue

            # "... - rollout_valid: rayleigh_benard, Batch 1/20, Rank   2: Field-time-averaged VRMSE  1.7214, mem ..."
            if "Field-time-averaged VRMSE" in line and "] - " in line:
                kind = text_between(line, "] - ", ":")
                if is_test_split(kind) and not include_test:
                    continue
                try:
                    batch_text = text_between(line, "Batch ", ",")
                    scores.append({
                        "run": run, "job": job, "time": time,
                        "epoch": epoch if epoch is not None else current_epoch,
                        "kind": kind,
                        "dataset": short_name(text_between(line, f"{kind}: ", ","), short_names),
                        "batch": int(batch_text.split("/")[0]),
                        "n_batches": int(batch_text.split("/")[1]),
                        "rank": int(text_between(line, "Rank", ":")),
                        "vrmse": number_after(line, "VRMSE"),
                        "mem_GB": number_after(line, " mem "),
                        "total_s": number_after(line, " total_time "),
                        "model_s": number_after(line, " model "),
                    })
                except ValueError:
                    pass
                continue

            if "Save checkpoint" in line and current_epoch is not None:
                phases.append({"run": run, "job": job, "time": time,
                               "epoch": epoch if epoch is not None else current_epoch, "max_epoch": np.nan,
                               "phase": "checkpoint", "event": "saved", "value": np.nan})

    return {"phases": pd.DataFrame(phases), "batches": pd.DataFrame(batches), "scores": pd.DataFrame(scores)}


def read_out_files(paths, run, include_test=False, epoch=None, short_names=None):
    """Read several .out files (a list, or a folder of them) and join their tables. See read_out_file."""
    if isinstance(paths, (str, Path)) and Path(paths).is_dir():
        paths = sorted(Path(paths).glob("*.out"))
    parts = [read_out_file(path, run, include_test, epoch, short_names) for path in sorted(paths)]
    tables = {}
    for name in ["phases", "batches", "scores"]:
        frames = [p[name] for p in parts if len(p[name]) > 0]
        tables[name] = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return tables


def phase_durations(phases):
    """
    Minutes spent in each phase of each epoch, using the first GPU to print each line.

    Columns: run, job, epoch, phase, minutes. A phase without an end line (a job stopped partway
    through it) is left out. Use newest_job_only() to keep one row for epochs that were repeated.
    """
    keys = ["run", "job", "epoch", "phase"]
    starts = phases[phases["event"] == "start"].groupby(keys)["time"].min()
    ends = phases[phases["event"] == "end"].groupby(keys)["time"].min()
    minutes = ((ends - starts).dt.total_seconds() / 60).dropna()
    return minutes.rename("minutes").reset_index()


def read_err_file(path):
    """
    Count the warning and error lines in a SLURM .err file.

    Columns: kind (error or warning), text, count. Also shows the last lines of a crash, such as
    "srun: error: ... Exited with exit code 1", which explain how a job ended.
    """
    rows = {}
    with open(path, errors="replace") as file:
        for line in file:
            text = line.strip()
            lowered = text.lower()
            if "error" in lowered or "traceback" in lowered or "signal" in lowered or "killed" in lowered \
                    or "cancelled" in lowered or "time limit" in lowered:
                kind = "error"
            elif "warning" in lowered:
                kind = "warning"
            else:
                continue
            rows[(kind, text)] = rows.get((kind, text), 0) + 1
    table = pd.DataFrame([{"kind": k, "text": t, "count": n} for (k, t), n in rows.items()],
                         columns=["kind", "text", "count"])
    return table.sort_values(["kind", "count"], ascending=[True, False]).reset_index(drop=True)


def read_jobs(job_ids):
    """
    Ask SLURM how each job ended. Columns: job, state, start, end, elapsed.

    Returns an empty table if sacct isn't available (for example, on a laptop).
    """
    columns = ["job", "state", "start", "end", "elapsed"]
    try:
        output = subprocess.run(
            ["sacct", "-X", "-n", "-P", "-j", ",".join(str(j) for j in job_ids), "-o", "JobID,State,Start,End,Elapsed"],
            capture_output=True, text=True, check=True,
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        return pd.DataFrame(columns=columns)
    rows = [dict(zip(columns, text_line.split("|"))) for text_line in output.strip().splitlines()]
    return pd.DataFrame(rows, columns=columns)


# ---------------------------------------------------------------- checkpoint metadata

def read_metadata(run_folder, run):
    """
    Read FLOPs and tokens from every checkpoint's metadata.pt (checkpoints/step_*/metadata.pt).

    Columns: run, epoch, flops, recompute_flops, tokens, val_loss. flops is the useful training FLOPs
    so far (the sum of the granular counts); recompute_flops is the extra from gradient checkpointing.
    val_loss is the overall one-step validation loss (MAE) when the checkpoint was saved.
    """
    import torch  # only needed here, so importing this module stays quick

    rows = []
    for path in sorted(Path(run_folder).glob("checkpoints/step_*/metadata.pt")):
        metadata = torch.load(path, weights_only=False)
        counts = metadata.get("flop_accountant", {})
        rows.append({
            "run": run,
            "epoch": metadata.get("epoch"),
            "flops": sum(counts.get("cumulative_granular_flops", {}).values()),
            "recompute_flops": counts.get("cumulative_recompute_flops", np.nan),
            "tokens": counts.get("cumulative_tokens", np.nan),
            "val_loss": metadata.get("val_loss", np.nan),
        })
    return pd.DataFrame(rows, columns=["run", "epoch", "flops", "recompute_flops", "tokens", "val_loss"]).sort_values("epoch")


# ---------------------------------------------------------------- offline W&B files

def read_wandb_offline(wandb_folder, run_id, run, keys=None, include_test=False):
    """
    Read everything a run logged to W&B, from its offline files, oldest segment first.

    wandb_folder holds the offline-run-<date>-<run_id> folders (each restarted job adds one).
    keys: only these keys. Default: keys without a "/" (the run-wide numbers such as lr, train,
    valid, param_norm, timings and FLOPs), which leaves out the thousands of per-dataset scores.
    Columns: run, segment, step, key, value. step is the epoch.

    This uses wandb's internal file reader, which isn't a public API. If a new wandb version breaks
    it, the error says so. Then read the synced run with wandb.Api() instead.
    """
    try:
        from wandb.proto import wandb_internal_pb2
        from wandb.sdk.internal import datastore
    except ImportError as error:
        raise ImportError(f"Couldn't import wandb's offline file reader (wandb {_wandb_version()}): {error}. "
                          "Read the synced run with wandb.Api() instead.") from error

    rows = []
    segments = sorted(Path(wandb_folder).glob(f"offline-run-*-{run_id}"))  # the date in the name sorts them by time
    for segment in segments:
        for file in segment.glob("run-*.wandb"):
            store = datastore.DataStore()
            store.open_for_scan(str(file))
            while True:
                try:
                    data = store.scan_data()
                except Exception as error:  # a file cut short by a killed job ends with a partial block
                    print(f"Stopped reading {file.name} early ({type(error).__name__}); the job was probably killed.")
                    break
                if data is None:
                    break
                record = wandb_internal_pb2.Record()
                record.ParseFromString(data)
                if record.WhichOneof("record_type") != "history":
                    continue
                for item in record.history.item:
                    key = item.key or "/".join(item.nested_key)
                    if key.startswith("_"):
                        continue  # W&B's own fields, such as _step and _timestamp
                    if keys is None and "/" in key:
                        continue
                    if keys is not None and key not in keys:
                        continue
                    if not include_test and (key.startswith("test") or key.startswith("rollout_test")):
                        continue  # test scores, such as "test" or "rollout_test_rayleigh_benard/..."
                    try:
                        value = json.loads(item.value_json)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(value, (int, float)):
                        rows.append({"run": run, "segment": segment.name, "step": record.history.step.num,
                                     "key": key, "value": float(value)})
    return pd.DataFrame(rows, columns=["run", "segment", "step", "key", "value"])


def _wandb_version():
    try:
        import wandb
        return wandb.__version__
    except ImportError:
        return "not installed"
