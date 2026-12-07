"""Persistence baseline u_{t+k} = u_t on the planetswe validation split, scored with VRMSE.

Matches Walrus's validation (walrus/data/multidatamodule.py, stride 1):
- short validation: random one-step windows; the predictor copies the last input frame;
- rollout validation: one trajectory per validation file, inputs t = 0..5, targets t = 6..70 (65 steps),
  the predictor copies frame 5 for every target. Scores are averaged in the same step bins
  as the loss dicts (0:1, 1:2, 2:8, 8:22, 22:64 and all).

VRMSE per sample and field: sqrt(mean((x - y)^2) / (var(y) + 1e-7)) over space, as in
the_well.benchmark.metrics.VRMSE. "full" is the mean over the fields height, velocity
component 0 and velocity component 1.

Usage: python persistence_floor.py <valid_folder> <output.json> [number_of_random_windows]
"""

import glob
import json
import random
import sys

import h5py
import numpy as np

N_INPUT = 6
# Walrus rolls out max_rollout_steps + (n_input - 1) = 60 + 5 = 65 steps for a causal model
# (walrus/trainer/training.py:574).
ROLLOUT_STEPS = 65
BINS = [("0:1", 0, 1), ("1:2", 1, 2), ("2:8", 2, 8), ("8:22", 8, 22), ("22:64", 22, 64)]
FIELDS = ["height", "velocity_0", "velocity_1"]


def frame(handle, t):
    """Fields at time t as a dict of (256, 512) float64 arrays."""
    height = handle["t0_fields/height"][0, t].astype(np.float64)
    velocity = handle["t1_fields/velocity"][0, t].astype(np.float64)
    return {"height": height, "velocity_0": velocity[..., 0], "velocity_1": velocity[..., 1]}


def vrmse(prediction, target):
    error = np.mean((prediction - target) ** 2)
    variance = np.var(target, ddof=1)
    return float(np.sqrt(error / (variance + 1e-7)))


def score(prediction, target):
    scores = {}
    total = 0.0
    for name in FIELDS:
        scores[name] = vrmse(prediction[name], target[name])
        total += scores[name]
    scores["full"] = total / len(FIELDS)
    return scores


def mean_scores(score_list):
    result = {}
    for name in FIELDS + ["full"]:
        values = []
        for scores in score_list:
            values.append(scores[name])
        result[name] = float(np.mean(values))
    return result


def one_step_windows(paths, count, seed):
    generator = random.Random(seed)
    score_list = []
    for _ in range(count):
        path = generator.choice(paths)
        with h5py.File(path, "r") as handle:
            steps = handle["t0_fields/height"].shape[1]
            t = generator.randint(N_INPUT, steps - 1)
            score_list.append(score(frame(handle, t - 1), frame(handle, t)))
    return mean_scores(score_list)


def rollout_scores(path):
    """Per-step scores of the persistence rollout for one file."""
    per_step = []
    with h5py.File(path, "r") as handle:
        last_input = frame(handle, N_INPUT - 1)
        for k in range(ROLLOUT_STEPS):
            per_step.append(score(last_input, frame(handle, N_INPUT + k)))
    return per_step


def bin_scores(per_step_by_file):
    result = {}
    for label, start, end in BINS + [("all", 0, ROLLOUT_STEPS)]:
        score_list = []
        for per_step in per_step_by_file:
            for scores in per_step[start:end]:
                score_list.append(scores)
        result[label] = mean_scores(score_list)
    return result


def per_step_means(per_step_by_file):
    """Mean over files of each field's score at each rollout step (lists of length ROLLOUT_STEPS)."""
    result = {}
    for name in FIELDS + ["full"]:
        result[name] = []
    for k in range(ROLLOUT_STEPS):
        score_list = []
        for per_step in per_step_by_file:
            score_list.append(per_step[k])
        means = mean_scores(score_list)
        for name in FIELDS + ["full"]:
            result[name].append(means[name])
    return result


def main():
    folder = sys.argv[1]
    output = sys.argv[2]
    count = 400
    if len(sys.argv) > 3:
        count = int(sys.argv[3])
    paths = sorted(glob.glob(f"{folder}/*.hdf5"))
    results = {"files": len(paths)}
    results["one_step_40_seed0"] = one_step_windows(paths, 40, 0)
    results[f"one_step_{count}_seed1"] = one_step_windows(paths, count, 1)
    per_step_by_file = []
    for path in paths:
        per_step_by_file.append(rollout_scores(path))
    results["rollout"] = bin_scores(per_step_by_file)
    results["rollout_per_step"] = per_step_means(per_step_by_file)
    with open(output, "w") as handle:
        json.dump(results, handle, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
