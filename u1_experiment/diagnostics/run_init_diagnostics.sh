#!/bin/bash
#SBATCH --job-name=u1_init_diag
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=u1_experiment/logs/init_diag_%x_%j.out

# Diagnostics at initialisation (PLAN.md 8.3) for one variant over a sigma_w grid.
# Model and data settings are the PT9 substrate pins (as in timing_pt9.sh), with
# drop_path 0 as agreed for all variants.
# Arguments: variant (A B C D G E G2), data config, size (full | tiny), output file,
# then the sigma_w values (ignored by A and B, which have no init_sigma_w).
# Run from the repository root, e.g.
#   sbatch -p gpu2 -J diag_D u1_experiment/diagnostics/run_init_diagnostics.sh \
#       D Leonardo_planetswe full /scratch/$USER/u1_diag/planetswe.jsonl 0.5 0.69 0.96 1.33 1.85 2.6 3.6 5
#   bash u1_experiment/diagnostics/run_init_diagnostics.sh \
#       D Leonardo_turbulent_radiative_layer_2D tiny /tmp/out.jsonl 1.0      (CPU test)

VARIANT=$1
DATA_CONFIG=$2
SIZE=$3
OUTPUT=$4
shift 4
SIGMAS=$(echo "$@" | tr ' ' ',')

ROOT=$(pwd)
PYTHON=$HOME/sw/envs/walrus_u1/bin/python
DATA=/scratch/$USER/the_well/datasets/
HYDRA_DIR=/scratch/$USER/u1_logs/hydra/init_diag_${VARIANT}_$(date +%s)
export PYTHONNOUSERSITE=1 WANDB_MODE=disabled HDF5_USE_FILE_LOCKING=FALSE HYDRA_FULL_ERROR=1
unset PYTHONPATH

if [ "$SIZE" = "full" ]; then
  # H512 / L6 / M768, 16 heads (head_dim 32): the experiment's model (PLAN.md 8.2).
  SIZE_ARGS="model.hidden_dim=512 model.processor_blocks=6 model.processor.space_mixing.mlp_dim=768
    model.processor.space_mixing.num_heads=16 model.processor.time_mixing.num_heads=16
    model.projection_dim=48 model.intermediate_dim=352 model.groups=16 data_workers=4"
else
  # Tiny model for CPU tests; head_dim 32.
  SIZE_ARGS="model.hidden_dim=64 model.processor_blocks=3 model.processor.space_mixing.mlp_dim=96
    model.processor.space_mixing.num_heads=2 model.processor.time_mixing.num_heads=2
    model.projection_dim=16 model.intermediate_dim=32 model.groups=8 data_workers=0"
  export OMP_NUM_THREADS=4
fi

# Variant A uses Walrus's original blocks and configs; the others use the U(1) blocks.
if [ "$VARIANT" = "A" ]; then
  VARIANT_ARGS="model/processor/space_mixing=full_spatial_attention"
else
  VARIANT_ARGS=$($PYTHON -m walrus.models.u1.variants $VARIANT | tr '\n' ' ')
fi

hostname
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null

$PYTHON $ROOT/u1_experiment/diagnostics/init_diagnostics.py \
  hydra.run.dir=$HYDRA_DIR \
  hydra.output_subdir=null \
  distribution=local \
  model=isotropic_model \
  trainer=defaults \
  server=local \
  data=$DATA_CONFIG \
  data.well_base_path=$DATA \
  data/field_index_map_override=full_well_field_index \
  trainer.enable_amp=False \
  trainer.prediction_type=delta \
  data.module_parameters.batch_size=2 \
  data.module_parameters.n_steps_input=6 \
  data.module_parameters.n_steps_output=1 \
  data.module_parameters.min_dt_stride=1 \
  data.module_parameters.max_dt_stride=5 \
  model.override_dimensionality=3 \
  model.drop_path=0.0 \
  model.causal_in_time=True \
  model.jitter_patches=True \
  ++model.use_periodic_fixed_jitter=True \
  ++model.input_field_drop=0.0 \
  model.gradient_checkpointing_freq=0 \
  seed=0 \
  logger=none \
  $VARIANT_ARGS \
  $SIZE_ARGS \
  ++diag.variant=$VARIANT \
  "++diag.sigmas=[$SIGMAS]" \
  ++diag.angle=1.0 \
  ++diag.output=$OUTPUT
