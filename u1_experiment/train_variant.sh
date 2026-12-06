#!/bin/bash
#SBATCH --job-name=u1_train
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --output=u1_experiment/logs/train_%x_%j.out

# Short training run of one variant (PLAN.md 8.1, fast path in 8.2) on planetswe,
# H512 / L6 / M768, 16 heads, PT9 substrate settings on one GPU.
# Arguments: variant (A B C D G E G2), sigma_w (ignored by A and B), number of epochs.
# Run from the repository root, e.g.
#   sbatch -p gpu2 -J D_s1.33 u1_experiment/train_variant.sh D 1.33 6
#
# Differences from the PT9 scripts (everything else as in pt9_substrate.py):
#   distribution=local, server=local (one GPU, no torchrun);
#   planetswe only, with its path on /scratch;
#   drop_path 0 (agreed for all variants);
#   short runs: the schedule's warm-up and cool-down are 1 epoch each instead of 10,
#     applied per optimiser step (lr_scheduler_per_step), so the learning rate reaches
#     2e-4 after 500 steps rather than staying in warm-up for the whole run;
#   checkpoints every 2 epochs; W&B offline, project u1-symmetry-experiment.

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
  lr_scheduler.warmup_epochs=1 \
  lr_scheduler.cooldown_epochs=1 \
  trainer.lr_scheduler_per_step=True \
  trainer.short_validation_length=20 \
  trainer.val_frequency=2 \
  trainer.rollout_val_frequency=5 \
  trainer.max_rollout_steps=60 \
  ++trainer.debug_mode=True \
  seed=0 \
  checkpoint=defaults \
  checkpoint.checkpoint_frequency=2 \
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
