#!/bin/bash
#SBATCH --job-name=u1_timing_pt9
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=u1_experiment/logs/timing_pt9_%x_%j.out

# Timing and memory run with the PT9 substrate (Runs/PT9_2d/pt9_substrate.py) on one GPU,
# at the experiment's shape: hidden_dim 512, 16 heads (head_dim 32), mlp_dim 768,
# original Walrus blocks, on planetswe.
# Arguments: number of processor blocks, gradient_checkpointing_freq (0 = off), and
# optionally a variant of PLAN.md 8.1 (default A = original blocks), e.g. D:
#   sbatch -p gpu2 -J L6_gc0_D u1_experiment/timing_pt9.sh 6 0 D
# Run from the repository root:
#   sbatch -p gpu2 -J L6_gc0 u1_experiment/timing_pt9.sh 6 0
# (Earlier runs used TRL2D at hidden_dim 768, mlp_dim 1360; see LOG.md.)
#
# Differences from the PT9 scripts (everything else is copied from pt9_substrate.py):
#   distribution=local and server=local instead of fsdp and leonardo, so no torchrun;
#   the planetswe data config with its path on /scratch;
#   drop_path 0 (agreed for all variants);
#   one epoch, 40 micro-batches, short validation and a 3-step rollout, logger off,
#   so the run only measures step time and memory.

BLOCKS=$1
CHECKPOINT_FREQ=$2
VARIANT=${3:-A}
NAME=u1_timing_pt9_L${BLOCKS}_gc${CHECKPOINT_FREQ}_${VARIANT}
PYTHON=$HOME/sw/envs/walrus_u1/bin/python
DATA=/scratch/$USER/the_well/datasets/
LOGS=/scratch/$USER/u1_logs
export PYTHONNOUSERSITE=1 WANDB_MODE=disabled HDF5_USE_FILE_LOCKING=FALSE HYDRA_FULL_ERROR=1
unset PYTHONPATH

# Hydra allows one choice per config group, so A selects the original space block here
# and the other variants select theirs through VARIANT_ARGS.
if [ "$VARIANT" = "A" ]; then
  VARIANT_ARGS="model/processor/space_mixing=full_spatial_attention"
else
  # The variant's block settings, one Hydra override per line (walrus/models/u1/variants.py).
  VARIANT_ARGS=$($PYTHON -m walrus.models.u1.variants $VARIANT | tr '\n' ' ')
fi

hostname
nvidia-smi --query-gpu=name,memory.total --format=csv

cd walrus
$PYTHON train.py \
  hydra.run.dir=$LOGS/hydra/$NAME \
  distribution=local \
  model=isotropic_model \
  trainer=defaults \
  server=local \
  data=Leonardo_planetswe \
  data.well_base_path=$DATA \
  data/field_index_map_override=full_well_field_index \
  optimizer=adam \
  optimizer.lr=2.e-4 \
  trainer.enable_amp=False \
  trainer.grad_acc_steps=4 \
  trainer.clip_gradient=10 \
  trainer.prediction_type=delta \
  data.module_parameters.batch_size=2 \
  data.module_parameters.n_steps_input=6 \
  data.module_parameters.n_steps_output=1 \
  data.module_parameters.min_dt_stride=1 \
  data.module_parameters.max_dt_stride=5 \
  data.module_parameters.max_samples=40 \
  model.projection_dim=48 \
  model.intermediate_dim=352 \
  model.groups=16 \
  model.override_dimensionality=3 \
  model.drop_path=0.0 \
  model.processor.space_mixing.num_heads=16 \
  model.processor.time_mixing.num_heads=16 \
  model.causal_in_time=True \
  model.jitter_patches=True \
  ++model.use_periodic_fixed_jitter=True \
  ++model.input_field_drop=0.0 \
  lr_scheduler=inv_sqrt_w_sqrt_ramps \
  trainer.short_validation_length=1 \
  trainer.val_frequency=2 \
  trainer.rollout_val_frequency=5 \
  trainer.max_rollout_steps=3 \
  trainer.video_validation=False \
  ++trainer.skip_spectral_metrics=True \
  ++trainer.debug_mode=True \
  seed=0 \
  checkpoint=defaults \
  experiment=defaults \
  finetuning_mods=defaults \
  ++experiment_dir=$LOGS \
  model.hidden_dim=512 \
  model.processor_blocks=$BLOCKS \
  model.processor.space_mixing.mlp_dim=768 \
  model.gradient_checkpointing_freq=$CHECKPOINT_FREQ \
  $VARIANT_ARGS \
  name=$NAME \
  logger=none \
  trainer.log_interval=10 \
  trainer.max_epoch=1 \
  data_workers=8
