"""Seasonal climatology of planetswe from the training set, for scoring rollouts.

Usage:
  python climatology.py <train_folder> <output_folder> <frames>

Every file planetswe_ICnn_s<k>.hdf5 covers the same span of model time for a given segment k
(s1: t = 252-1259, s2: 1260-2267, s3: 2268-3275 for every initial condition), so frame i of
segment k sits at the same point of the forcing cycle in every file. The climatology of
segment k at frame i is the mean of frame i over the 32 training initial conditions:

  c_k(i) = (1 / 32) * sum over n of u(IC n, segment k, frame i)

Saved as <output_folder>/planetswe_train_s<k>.npy, shape (frames, 256, 512, 3), float32,
fields height, velocity_x, velocity_y. A rollout from frame 5 (inputs 0-5) predicts frames
6, 7, ..., so rollout step m (counting from 1) is frame 5 + m.
"""

import os
import re
import sys

import h5py
import numpy as np


def segment_files(folder):
    """Training files grouped by segment number."""
    groups = {}
    pattern = re.compile(r"planetswe_IC\d+_s(\d+)\.hdf5$")
    for name in sorted(os.listdir(folder)):
        found = pattern.match(name)
        if found:
            groups.setdefault(int(found.group(1)), []).append(os.path.join(folder, name))
    return groups


def read_frames(path, frames):
    with h5py.File(path, "r") as handle:
        height = handle["t0_fields/height"][0, :frames]
        velocity = handle["t1_fields/velocity"][0, :frames]
    return height, velocity


def main():
    train = sys.argv[1]
    output = sys.argv[2]
    frames = int(sys.argv[3])
    os.makedirs(output, exist_ok=True)
    for segment, paths in sorted(segment_files(train).items()):
        total = np.zeros((frames, 256, 512, 3))
        for path in paths:
            height, velocity = read_frames(path, frames)
            total[..., 0] += height
            total[..., 1:] += velocity
            print(f"segment {segment}: {os.path.basename(path)}", flush=True)
        climatology = (total / len(paths)).astype(np.float32)
        np.save(os.path.join(output, f"planetswe_train_s{segment}.npy"), climatology)
        print(f"segment {segment}: mean of {len(paths)} files saved", flush=True)


if __name__ == "__main__":
    main()
