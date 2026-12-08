"""Per-trajectory, per-step VRMSE of long rollouts from the eval_rollout.sh dumps, plus persistence.

Usage:
  python rollout_analysis.py model <dump_folder> <output.npz>
  python rollout_analysis.py persistence <valid_folder> <steps> <output.npz>
  python rollout_analysis.py skill <dump_folder> <valid_folder> <climatology_folder> <output.npz>

model: reads ypred_*_<j>.npy and yref_*_<j>.npy (shape (1, T, 256, 512, 3)) for every
trajectory j and saves vrmse with shape (trajectories, T, 3), trajectories in the order j.
persistence: for every validation file, copies frame t = 5 for targets t = 6, 7, ...
(the same set-up as Walrus's rollout validation) and saves vrmse (files, steps, 3) and the
file names. The model's trajectory order (a seeded random sampler) is not the file order, so
compare persistence with the models through means over trajectories, not trajectory by
trajectory.

skill: per trajectory, step and field, for the model, for persistence and for the seasonal
climatology (climatology.py), all matched to the same validation file, which is found by
comparing the dump's first true frame with frame 6 of each validation file. Saved arrays
(trajectories, steps, 3 fields):
  <name>_vrmse, <name>_r (correlation), <name>_s (std ratio), <name>_b (normalised bias),
  <name>_acc (anomaly correlation), for name in model, persistence; climatology_vrmse;
  and files (the validation file of each trajectory).
With p the prediction, t the truth and c the climatology at that frame, over space:
  r = corr(p, t), s = std(p) / std(t), b = (mean(p) - mean(t)) / std(t),
  VRMSE^2 = b^2 + (s - r)^2 + 1 - r^2 (population variances),
  ACC = corr(p - c, t - c), the centred anomaly correlation used in weather forecasting.
The "useful horizon" of a trajectory is the first step at which the model's VRMSE exceeds the
climatology's (computed in the notebook from these arrays).

VRMSE per frame and field: sqrt(mean((x - y)^2) / (var(y) + 1e-7)) over space, with the
unbiased variance as in the_well.benchmark.metrics.VRMSE. Non-finite predictions give inf.
"""

import os
import re
import sys

import h5py
import numpy as np

N_INPUT = 6
EPSILON = 1e-7


def frame_vrmse(prediction, target):
    """VRMSE of each field (last axis) for one frame of shape (H, W, fields)."""
    scores = []
    for field in range(target.shape[-1]):
        x = prediction[..., field].astype(np.float64)
        y = target[..., field].astype(np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            error = np.mean((x - y) ** 2)
        variance = np.var(y, ddof=1)
        if not np.isfinite(error):
            scores.append(np.inf)
        else:
            scores.append(float(np.sqrt(error / (variance + EPSILON))))
    return scores


def trajectory_indices(folder):
    indices = []
    pattern = re.compile(r"ypred_.*_(\d+)\.npy$")
    for name in os.listdir(folder):
        found = pattern.match(name)
        if found:
            indices.append(int(found.group(1)))
    indices.sort()
    return indices


def dump_path(folder, kind, index):
    for name in os.listdir(folder):
        if name.startswith(kind + "_") and name.endswith(f"_{index}.npy"):
            return os.path.join(folder, name)
    raise FileNotFoundError(f"{kind} {index} in {folder}")


def model_scores(folder):
    results = []
    for index in trajectory_indices(folder):
        prediction = np.load(dump_path(folder, "ypred", index), mmap_mode="r")[0]
        target = np.load(dump_path(folder, "yref", index), mmap_mode="r")[0]
        per_step = []
        for t in range(target.shape[0]):
            per_step.append(frame_vrmse(np.asarray(prediction[t]), np.asarray(target[t])))
        results.append(per_step)
        print(f"trajectory {index}: {target.shape[0]} steps", flush=True)
    return np.array(results)


def file_fields(handle, t):
    height = handle["t0_fields/height"][0, t]
    velocity = handle["t1_fields/velocity"][0, t]
    return np.stack([height, velocity[..., 0], velocity[..., 1]], axis=-1)


def persistence_scores(folder, steps):
    names = sorted(os.listdir(folder))
    results = []
    used = []
    for name in names:
        if not name.endswith(".hdf5"):
            continue
        with h5py.File(os.path.join(folder, name), "r") as handle:
            last_input = file_fields(handle, N_INPUT - 1)
            per_step = []
            for k in range(steps):
                per_step.append(frame_vrmse(last_input, file_fields(handle, N_INPUT + k)))
        results.append(per_step)
        used.append(name)
        print(f"{name}: {steps} steps", flush=True)
    return np.array(results), used


def correlation(x, y):
    x = x - x.mean()
    y = y - y.mean()
    denominator = np.sqrt(np.mean(x * x) * np.mean(y * y))
    if not np.isfinite(denominator) or denominator == 0:
        return 0.0
    return float(np.mean(x * y) / denominator)


def skill_stats(prediction, truth, climatology):
    """vrmse, r, s, b and acc for one field of one frame (2D arrays)."""
    p = prediction.astype(np.float64)
    t = truth.astype(np.float64)
    c = climatology.astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        t_std = t.std()
        error = np.mean((p - t) ** 2)
        if not np.isfinite(error):
            return [np.inf, 0.0, np.inf, np.inf, 0.0]
        vrmse = float(np.sqrt(error) / t_std)
        r = correlation(p, t)
        s = float(p.std() / t_std)
        b = float((p.mean() - t.mean()) / t_std)
        acc = correlation(p - c, t - c)
    return [vrmse, r, s, b, acc]


def climatology_vrmse(climatology, truth):
    return float(np.sqrt(np.mean((climatology.astype(np.float64) - truth) ** 2)) / truth.astype(np.float64).std())


def match_file(first_truth, valid_folder):
    """The validation file whose frame 6 equals the dump's first true frame (height only)."""
    best = None
    best_error = np.inf
    for name in sorted(os.listdir(valid_folder)):
        if not name.endswith(".hdf5"):
            continue
        with h5py.File(os.path.join(valid_folder, name), "r") as handle:
            frame = handle["t0_fields/height"][0, N_INPUT]
        error = float(np.mean((frame - first_truth[..., 0]) ** 2))
        if error < best_error:
            best = name
            best_error = error
    return best, best_error


def segment_of(name):
    return int(re.search(r"_s(\d+)\.hdf5$", name).group(1))


def skill_scores(dump_folder, valid_folder, climatology_folder):
    climatologies = {}
    names = []
    results = {"model": [], "persistence": [], "climatology": []}
    for index in trajectory_indices(dump_folder):
        prediction = np.load(dump_path(dump_folder, "ypred", index), mmap_mode="r")[0]
        target = np.load(dump_path(dump_folder, "yref", index), mmap_mode="r")[0]
        name, error = match_file(np.asarray(target[0]), valid_folder)
        names.append(name)
        segment = segment_of(name)
        if segment not in climatologies:
            path = os.path.join(climatology_folder, f"planetswe_train_s{segment}.npy")
            climatologies[segment] = np.load(path, mmap_mode="r")
        climatology = climatologies[segment]
        with h5py.File(os.path.join(valid_folder, name), "r") as handle:
            last_input = file_fields(handle, N_INPUT - 1)
        model_rows = []
        persistence_rows = []
        climatology_rows = []
        for t in range(target.shape[0]):
            truth = np.asarray(target[t])
            guess = np.asarray(prediction[t])
            normal = np.asarray(climatology[N_INPUT + t])
            model_fields = []
            persistence_fields = []
            climatology_fields = []
            for field in range(truth.shape[-1]):
                model_fields.append(skill_stats(guess[..., field], truth[..., field], normal[..., field]))
                persistence_fields.append(skill_stats(last_input[..., field], truth[..., field], normal[..., field]))
                climatology_fields.append(climatology_vrmse(normal[..., field], truth[..., field]))
            model_rows.append(model_fields)
            persistence_rows.append(persistence_fields)
            climatology_rows.append(climatology_fields)
        results["model"].append(model_rows)
        results["persistence"].append(persistence_rows)
        results["climatology"].append(climatology_rows)
        print(f"trajectory {index}: {name} (match error {error:.2e}), {target.shape[0]} steps", flush=True)
    arrays = {"files": np.array(names), "climatology_vrmse": np.array(results["climatology"])}
    for name in ["model", "persistence"]:
        values = np.array(results[name])
        for position, quantity in enumerate(["vrmse", "r", "s", "b", "acc"]):
            arrays[f"{name}_{quantity}"] = values[..., position]
    return arrays


def main():
    mode = sys.argv[1]
    if mode == "model":
        scores = model_scores(sys.argv[2])
        np.savez(sys.argv[3], vrmse=scores)
    elif mode == "skill":
        arrays = skill_scores(sys.argv[2], sys.argv[3], sys.argv[4])
        np.savez(sys.argv[5], **arrays)
        scores = arrays["model_vrmse"]
    elif mode == "persistence":
        scores, names = persistence_scores(sys.argv[2], int(sys.argv[3]))
        np.savez(sys.argv[4], vrmse=scores, files=np.array(names))
    else:
        raise ValueError(mode)
    print("saved", scores.shape)


if __name__ == "__main__":
    main()
