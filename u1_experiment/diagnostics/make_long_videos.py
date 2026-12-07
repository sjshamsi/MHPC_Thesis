"""Rollout videos from the eval_rollout.sh dumps, with the_well's make_video (the function Walrus
calls during training), so they look like the training-run videos but cover the whole rollout.

Usage:
  python make_long_videos.py <dump_folder> <output_folder> <label> <trajectory> [<trajectory> ...]

For each trajectory j it reads ypred_*_<j>.npy and yref_*_<j>.npy (shape (1, T, 256, 512, 3)) and
writes <output_folder>/planetswe/rollout_video/epoch<label>_batch<j>_planetswe.mp4.
Colour limits come from the true fields (0.1 and 99.9 percentiles), as in make_video, so a
prediction that blows up shows as saturated colour rather than rescaling the plot.
Needs ffmpeg on PATH (~/.local/bin/ffmpeg on Ulysses).
"""

import os
import sys

import numpy as np
import torch
from the_well.benchmark.metrics import make_video
from the_well.data.datasets import WellDataset

DATA = "/scratch/sshamsi/the_well/datasets"
FIELD_NAMES = ["height", "velocity_x", "velocity_y"]
SIZE_MULTIPLIER = 0.4  # Walrus's default video_size_multiplier, as in the training videos


def planetswe_metadata():
    dataset = WellDataset(well_base_path=DATA, well_dataset_name="planetswe", well_split_name="valid")
    return dataset.metadata


def dump_path(folder, kind, index):
    for name in os.listdir(folder):
        if name.startswith(kind + "_") and name.endswith(f"_{index}.npy"):
            return os.path.join(folder, name)
    raise FileNotFoundError(f"{kind} {index} in {folder}")


def main():
    folder = sys.argv[1]
    output = sys.argv[2]
    label = sys.argv[3]
    trajectories = []
    for value in sys.argv[4:]:
        trajectories.append(int(value))
    metadata = planetswe_metadata()
    for index in trajectories:
        prediction = np.load(dump_path(folder, "ypred", index))[0]
        target = np.load(dump_path(folder, "yref", index))[0]
        # Diverged predictions can reach inf; clip so the colour maps and errors stay finite.
        prediction = np.nan_to_num(prediction, nan=0.0, posinf=1e30, neginf=-1e30)
        make_video(torch.from_numpy(prediction), torch.from_numpy(target), metadata, output, f"{label}_batch{index}",
                   field_name_overrides=FIELD_NAMES, size_multiplier=SIZE_MULTIPLIER)
        print(f"trajectory {index}: {target.shape[0]} frames done", flush=True)


if __name__ == "__main__":
    main()
