#!/bin/bash
#SBATCH --job-name=u1_eval
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=u1_experiment/logs/eval_%x_%j.out

# Long rollouts from a trained checkpoint (PLAN.md 8.5, Q3), validation split only.
# Arguments: variant, sigma_w (as in the training run's name), epoch of the checkpoint,
# number of rollout steps. Run from the repository root, e.g.
#   sbatch -p gpu2 -J evalD u1_experiment/eval_rollout.sh D 1.33 6 500
#
# Same model and data settings as train_variant.sh. Differences:
#   validation_mode=True: no training; the trainer runs validate() once;
#   only the rollout_valid pass (12 validation trajectories, stride 1, inputs t = 0..5);
#   max_rollout_steps as given, for both the trainer and the data module (the data module
#     truncates the reference trajectory at its own max_rollout_steps, default 100; the trainer
#     rolls out max_rollout_steps + 5 steps for a causal model with 6 input frames);
#   the model weights come from <training run>/checkpoints/step_<epoch>; the output goes
#     to a new run folder (u1_eval_...), so the training run is not touched;
#   raw predictions and references saved as .npy for every trajectory
#     (dump_prediction_to_disk, num_detailed_logs 13 because the count is checked after
#     each trajectory), for per-trajectory and spectral analysis;
#   no videos (make them afterwards on CPU with make_long_videos.sh); debug_mode off.
#   Validation mode needs an existing run to read from: checkpoint_override points it at
#     the training run's checkpoint folder, and prioritize_resume=False makes it load
#     step_<epoch> rather than "last" (Walrus/utils/experiment_utils.py).

VARIANT=$1
SIGMA=$2
EPOCH=$3
STEPS=$4
TRAIN_NAME=u1_${VARIANT}_s${SIGMA}_e6
NAME=u1_eval_${VARIANT}_s${SIGMA}_ep${EPOCH}_r${STEPS}
PYTHON=$HOME/sw/envs/walrus_u1/bin/python
DATA=/scratch/$USER/the_well/datasets/
LOGS=/scratch/$USER/u1_logs
CHECKPOINT="$LOGS/${TRAIN_NAME}-plane-delta-Isotr[Space-Adapt-]-AdamW-0.0002/0/checkpoints/step_${EPOCH}"
export PYTHONNOUSERSITE=1 WANDB_MODE=offline HDF5_USE_FILE_LOCKING=FALSE HYDRA_FULL_ERROR=1
export WANDB_DIR=$LOGS/wandb
mkdir -p $WANDB_DIR
unset PYTHONPATH

if [ ! -d "$CHECKPOINT" ]; then
  echo "checkpoint not found: $CHECKPOINT"
  exit 1
fi

if [ "$VARIANT" = "A" ]; then
  VARIANT_ARGS="model/processor/space_mixing=full_spatial_attention"
else
  VARIANT_ARGS=$($PYTHON -m walrus.models.u1.variants $VARIANT $SIGMA | tr '\n' ' ')
fi

hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "variant $VARIANT, sigma_w $SIGMA, checkpoint epoch $EPOCH, rollout steps $STEPS"
echo "checkpoint: $CHECKPOINT"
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
  trainer.max_rollout_steps=$STEPS \
  ++data.module_parameters.max_rollout_steps=$((STEPS + 5)) \
  ++trainer.debug_mode=False \
  ++trainer.validation_mode_loops=[rollout_valid] \
  ++trainer.dump_prediction_to_disk=True \
  ++trainer.num_detailed_logs=13 \
  trainer.video_validation=False \
  ++validation_mode=True \
  seed=0 \
  checkpoint=defaults \
  "checkpoint.load_checkpoint_path='$CHECKPOINT'" \
  ++checkpoint.prioritize_resume=False \
  "++checkpoint_override='$(dirname "$CHECKPOINT")'" \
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
  trainer.max_epoch=6 \
  data_workers=8
