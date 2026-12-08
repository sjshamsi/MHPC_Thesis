#!/bin/bash
#SBATCH --job-name=u1_skill
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=u1_experiment/logs/skill_%x_%j.out

# Skill scores (VRMSE, correlation, amplitude, bias, anomaly correlation; persistence and
# climatology matched per trajectory) for saved rollouts, CPU only.
# Arguments: eval run name prefix (u1_eval_<variant>_s<sigma>_ep<epoch>_r<steps>), output tag.
# Run from the repository root, e.g.
#   sbatch -p regular1 u1_experiment/score_skill.sh u1_eval_D_s1.33_ep6_r500 rollout505_D
# Output: u1_experiment/diagnostics/results/planetswe_skill_<tag>.npz
# Needs the climatology from diagnostics/climatology.py in /scratch/$USER/u1_logs/climatology.

RUN_PREFIX=$1
TAG=$2
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 HDF5_USE_FILE_LOCKING=FALSE
unset PYTHONPATH
RUN=$(ls -d /scratch/$USER/u1_logs/${RUN_PREFIX}-*/0)
$HOME/sw/envs/walrus_u1/bin/python u1_experiment/diagnostics/rollout_analysis.py skill \
  "$RUN/viz/planetswe/full_trajectory_dumps" \
  /scratch/$USER/the_well/datasets/planetswe/data/valid \
  /scratch/$USER/u1_logs/climatology \
  u1_experiment/diagnostics/results/planetswe_skill_${TAG}.npz
