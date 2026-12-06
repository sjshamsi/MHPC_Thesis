#!/bin/bash
#SBATCH --job-name=u1_smoke
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=u1_experiment/logs/smoke_%j.out

# End-to-end test from PLAN.md section 1.5, test 2. Run from the repository root.
# On a GPU:           sbatch -p gpu2 u1_experiment/smoke_test.sh u1_smoke_gpu
# On the login node:  bash u1_experiment/smoke_test.sh u1_smoke_cpu

NAME=${1:-u1_smoke}
PYTHON=$HOME/sw/envs/walrus_u1/bin/python
DATA=/scratch/$USER/the_well/datasets/
LOGS=/scratch/$USER/u1_logs
export PYTHONNOUSERSITE=1 WANDB_MODE=disabled HDF5_USE_FILE_LOCKING=FALSE
unset PYTHONPATH

cd walrus
$PYTHON train.py \
  server=local distribution=local logger=none \
  data=Leonardo_turbulent_radiative_layer_2D data.well_base_path=$DATA \
  model=isotropic_model model/processor/space_mixing=full_spatial_attention \
  model.hidden_dim=64 model.processor_blocks=2 model.groups=8 \
  model.projection_dim=16 model.intermediate_dim=32 \
  model.processor.space_mixing.num_heads=4 model.processor.time_mixing.num_heads=4 \
  model.processor.space_mixing.mlp_dim=128 \
  trainer=debug trainer.short_validation_length=1 trainer.max_rollout_steps=3 trainer.grad_acc_steps=1 \
  ++trainer.debug_mode=True ++trainer.skip_spectral_metrics=True \
  data.module_parameters.batch_size=1 data.module_parameters.max_samples=3 \
  data_workers=0 name=$NAME ++experiment_dir=$LOGS hydra.run.dir=$LOGS/hydra/$NAME
