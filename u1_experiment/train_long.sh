#!/bin/bash
#SBATCH --job-name=u1_long
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=u1_experiment/logs/train_%x_%j.out

# Long training run of one variant on planetswe (40 epochs agreed 2026-12-07),
# H512 / L6 / M768, 16 heads, PT9 substrate settings on one GPU.
# Arguments: variant (A B C D G E G2), sigma_w (ignored by A and B), number of epochs.
# Run from the repository root, e.g.
#   sbatch -p gpu2 -J LD u1_experiment/train_long.sh D 1.33 40
# A run longer than the 12 h limit is a chain of jobs with the same arguments
# (sbatch --dependency=afterany:<previous>); each resumes from the run's "last" checkpoint
# (the per-epoch LR resume is exact on this branch). A job whose run already has its
# final checkpoint exits at once, so spare links in a chain cost nothing.
#
# Differences from the PT9 scripts (everything else as in pt9_substrate.py):
#   distribution=local, server=local (one GPU, no torchrun);
#   planetswe only, with its path on /scratch;
#   drop_path 0 (agreed for all variants);
#   W&B offline, project u1-symmetry-experiment.
# Same as PT9, unlike the short runs (train_variant.sh): the schedule steps once per epoch
# with 10 warm-up and 10 cool-down epochs; checkpoints every 5 epochs; no videos during
# training; spectral metrics skipped; gradient logging on. Rollout validation (capped,
# 12 trajectories, 65 steps) every 5 epochs, one-step validation every 2.

VARIANT=$1
SIGMA=$2
EPOCHS=$3
NAME=u1_${VARIANT}_s${SIGMA}_e${EPOCHS}
PYTHON=$HOME/sw/envs/walrus_u1/bin/python
DATA=/scratch/$USER/the_well/datasets/
LOGS=/scratch/$USER/u1_logs
export PYTHONNOUSERSITE=1 WANDB_MODE=offline HDF5_USE_FILE_LOCKING=FALSE HYDRA_FULL_ERROR=1
export WANDB_DIR=$LOGS/wandb
mkdir -p $WANDB_DIR
unset PYTHONPATH

FINAL="$LOGS/${NAME}-plane-delta-Isotr[Space-Adapt-]-AdamW-0.0002/0/checkpoints/step_${EPOCHS}"
if [ -d "$FINAL" ]; then
  echo "run already finished ($FINAL exists); nothing to do"
  exit 0
fi

# Hydra allows one choice per config group, so A selects the original space block here
# and the other variants select theirs (and their flags) through the variants module.
if [ "$VARIANT" = "A" ]; then
  VARIANT_ARGS="model/processor/space_mixing=full_spatial_attention"
else
  VARIANT_ARGS=$($PYTHON -m walrus.models.u1.variants $VARIANT $SIGMA | tr '\n' ' ')
fi

hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "variant $VARIANT, sigma_w $SIGMA, epochs $EPOCHS"
echo "variant overrides: $VARIANT_ARGS"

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
  data.module_parameters.max_samples=2000 \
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
  lr_scheduler.warmup_epochs=10 \
  lr_scheduler.cooldown_epochs=10 \
  trainer.lr_scheduler_per_step=False \
  trainer.gradient_log_level=1 \
  trainer.short_validation_length=20 \
  trainer.val_frequency=2 \
  trainer.rollout_val_frequency=5 \
  trainer.max_rollout_steps=60 \
  trainer.video_validation=False \
  ++trainer.skip_spectral_metrics=True \
  ++trainer.debug_mode=True \
  seed=0 \
  checkpoint=defaults \
  checkpoint.checkpoint_frequency=5 \
  experiment=defaults \
  finetuning_mods=defaults \
  ++experiment_dir=$LOGS \
  model.hidden_dim=512 \
  model.processor_blocks=6 \
  model.processor.space_mixing.mlp_dim=768 \
  model.gradient_checkpointing_freq=0 \
  $VARIANT_ARGS \
  name=$NAME \
  logger=wandb \
  logger.wandb_project_name=u1-symmetry-experiment \
  trainer.max_epoch=$EPOCHS \
  data_workers=8
