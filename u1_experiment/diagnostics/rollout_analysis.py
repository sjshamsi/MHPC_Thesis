"""Per-trajectory, per-step VRMSE of long rollouts from the eval_rollout.sh dumps, plus persistence.

Usage:
  python rollout_analysis.py model <dump_folder> <output.npz>
  python rollout_analysis.py persistence <valid_folder> <steps> <output.npz>

model: reads ypred_*_<j>.npy and yref_*_<j>.npy (shape (1, T, 256, 512, 3)) for every
trajectory j and saves vrmse with shape (trajectories, T, 3), trajectories in the order j.
persistence: for every validation file, copies frame t = 5 for targets t = 6, 7, ...
(the same set-up as Walrus's rollout validation) and saves vrmse (files, steps, 3) and the
file names. The model's trajectory order (a seeded random sampler) is not the file order, so
compare persistence with the models through means over trajectories, not trajectory by
trajectory.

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


def main():
    mode = sys.argv[1]
    if mode == "model":
        scores = model_scores(sys.argv[2])
        np.savez(sys.argv[3], vrmse=scores)
    elif mode == "persistence":
        scores, names = persistence_scores(sys.argv[2], int(sys.argv[3]))
        np.savez(sys.argv[4], vrmse=scores, files=np.array(names))
    else:
        raise ValueError(mode)
    print("saved", scores.shape)


if __name__ == "__main__":
    main()
