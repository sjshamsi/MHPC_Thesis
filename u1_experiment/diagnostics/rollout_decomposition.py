"""Split the long-rollout VRMSE into correlation, amplitude and bias, and add two reference
predictions, to see whether long-horizon errors still separate the models.

Usage:
  python rollout_decomposition.py <output.npz> <A dump folder> <D dump folder> <G dump folder>

For a prediction p and truth t of one field at one step (statistics over space, population
variance), with s = std(p) / std(t), r = corr(p, t) and b = (mean(p) - mean(t)) / std(t):

  VRMSE^2 = b^2 + (s - r)^2 + (1 - r^2)

So a prediction equal to the spatial mean everywhere (s = 0) scores 1, and a realistic field
(s = 1) that is unrelated to the truth (r = 0) scores sqrt(2).

Reference predictions, made from the truth in the dumps (identical across the three runs):
  climatology: the trajectory's own mean over the 505 steps, at every step (an optimistic
    baseline, since it uses the future);
  other: the truth of a different trajectory at the same step (realistic but unrelated; the
    12 trajectories are paired j -> (j + 6) mod 12).
Saved arrays have shape (12 trajectories, 505 steps, 3 fields), keys <name>_<r|s|b|vrmse>.
"""

import os
import re
import sys

import numpy as np

STEPS = 505
FIELDS = 3


def dump_path(folder, kind, index):
    for name in os.listdir(folder):
        if name.startswith(kind + "_") and name.endswith(f"_{index}.npy"):
            return os.path.join(folder, name)
    raise FileNotFoundError(f"{kind} {index} in {folder}")


def trajectory_indices(folder):
    indices = []
    pattern = re.compile(r"ypred_.*_(\d+)\.npy$")
    for name in os.listdir(folder):
        found = pattern.match(name)
        if found:
            indices.append(int(found.group(1)))
    indices.sort()
    return indices


def frame_stats(prediction, truth):
    """r, s, b and VRMSE for one field of one frame (2D arrays)."""
    p = prediction.astype(np.float64)
    t = truth.astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        p_mean = p.mean()
        t_mean = t.mean()
        p_std = p.std()
        t_std = t.std()
        if not np.isfinite(p_std) or p_std == 0:
            r = 0.0
        else:
            r = float(np.mean((p - p_mean) * (t - t_mean)) / (p_std * t_std))
        s = float(p_std / t_std)
        b = float((p_mean - t_mean) / t_std)
        error = np.mean((p - t) ** 2)
    if np.isfinite(error):
        vrmse = float(np.sqrt(error) / t_std)
    else:
        vrmse = np.inf
    return r, s, b, vrmse


def empty():
    return np.zeros((12, STEPS, FIELDS, 4))


def score_trajectory(result, j, predictions, truth):
    for k in range(STEPS):
        for f in range(FIELDS):
            result[j, k, f] = frame_stats(np.asarray(predictions[k, ..., f]), np.asarray(truth[k, ..., f]))


def main():
    output = sys.argv[1]
    folders = {"A": sys.argv[2], "D": sys.argv[3], "G": sys.argv[4]}
    results = {"A": empty(), "D": empty(), "G": empty(), "climatology": empty(), "other": empty()}
    indices = trajectory_indices(folders["D"])
    truths = {}
    for j in indices:
        truths[j] = np.load(dump_path(folders["D"], "yref", j), mmap_mode="r")[0]
    for j in indices:
        truth = truths[j]
        for name, folder in folders.items():
            prediction = np.load(dump_path(folder, "ypred", j), mmap_mode="r")[0]
            score_trajectory(results[name], j, prediction, truth)
        mean_field = np.asarray(truth[:STEPS]).astype(np.float64).mean(axis=0)
        climatology = np.broadcast_to(mean_field, truth[:STEPS].shape)
        score_trajectory(results["climatology"], j, climatology, truth)
        score_trajectory(results["other"], j, truths[indices[(j + 6) % len(indices)]], truth)
        print(f"trajectory {j} done", flush=True)
    arrays = {}
    for name, values in results.items():
        arrays[name + "_r"] = values[..., 0]
        arrays[name + "_s"] = values[..., 1]
        arrays[name + "_b"] = values[..., 2]
        arrays[name + "_vrmse"] = values[..., 3]
    np.savez(output, **arrays)
    print("saved", output)


if __name__ == "__main__":
    main()
