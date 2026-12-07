#!/bin/bash
#SBATCH --job-name=u1_video
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=u1_experiment/logs/video_%x_%j.out

# Videos of the 505-step rollouts (eval_rollout.sh had video_validation=False), CPU only.
# Arguments: variant, sigma_w, then trajectory numbers. Run from the repository root, e.g.
#   sbatch -p regular1 -J vidD u1_experiment/make_long_videos.sh D 1.33 0 1 11
# Output: <eval run>/0/viz/planetswe/rollout_video/epochep6_r500_batch<j>_planetswe.mp4

VARIANT=$1
SIGMA=$2
shift 2
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 PATH=$HOME/.local/bin:$PATH
unset PYTHONPATH
RUN=$(ls -d /scratch/$USER/u1_logs/u1_eval_${VARIANT}_s${SIGMA}_ep6_r500*/0)
$HOME/sw/envs/walrus_u1/bin/python u1_experiment/diagnostics/make_long_videos.py \
  "$RUN/viz/planetswe/full_trajectory_dumps" "$RUN/viz" ep6_r500 "$@"
