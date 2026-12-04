#!/bin/bash -l
#SBATCH --job-name=p9_grid_smoke_shapes
#SBATCH --time=00:30:00
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --account=ICT26_MHPC_0
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=8
#SBATCH --output=/leonardo_work/ICT26_MHPC_0/sshamsi/logs/slurm/%x/%j.out
#SBATCH --error=/leonardo_work/ICT26_MHPC_0/sshamsi/logs/slurm/%x/%j.err

# One real forward + backward + AdamW step for every (hidden, mlp) pair of the PT9 grid,
# at depth 12, on one batch of each PT9 dataset (see smoke_shapes.py).
#
# Usage (submit.sh creates the --output folder, which SLURM won't):
#   Tools/slurm/submit.sh Runs/PT9_2d/Grid/smoke_shapes.sh
# Expect "ALL SHAPES OK" at the end of the .out file.

set -euo pipefail

export OMP_NUM_THREADS=8
export HDF5_USE_FILE_LOCKING=FALSE
export HYDRA_FULL_ERROR=1

module purge
module load python/3.11.7
module load cuda/12.6
source /leonardo_work/ICT26_MHPC_0/sshamsi/pyenvs/env2/bin/activate

cd /leonardo/home/userexternal/sshamsi0/Public_Thesis
python -u -W ignore Runs/PT9_2d/Grid/smoke_shapes.py
