#!/bin/bash -l
#SBATCH --job-name=test_determinism
#SBATCH --time=00:30:00
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --account=ICT26_MHPC_0
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --output=/leonardo_work/ICT26_MHPC_0/sshamsi/logs/slurm/%x/%j.out
#SBATCH --error=/leonardo_work/ICT26_MHPC_0/sshamsi/logs/slurm/%x/%j.err

# Determinism on GPU under fsdp (1 node x 4 GPUs), the setup tests/test_determinism.py can't
# cover. Docs/determinism.md describes the seeding. Six launches of a tiny PT9 model, 2 epochs:
#   A       uninterrupted
#   B       uninterrupted, then its step_2 is set aside (step_2_first) and last/best point to
#   B (re)  step_1: a job killed after epoch 1. The relaunch auto-resumes and redoes epoch 2.
#   V0a/V0b/V1  validation_mode on B's step_2 at seed 0, 0, 1 (capped valid + test)
# check_determinism.py then judges:
#   resume: |B_resumed - B_first| <= 2 |A - B_first|, i.e. a resumed epoch adds nothing beyond
#           the GPU float noise between two uninterrupted same-seed runs (bitwise identity is
#           out of reach: SDPA backward, indexed-weight backward and NCCL reduction order);
#   eval:   seed 0 twice agrees more closely than seed 0 vs seed 1 (the jitter follows `seed`).
# Every epoch boundary forks DataLoader workers next to an async checkpoint save, so a clean
# finish is also a (weak) check of the fork-before-save fix in Trainer.train.
#
# Each launch costs 5-7 min (2 min of it start-up), so the six don't fit the debug QOS's 30 min:
# PHASE=train runs A, B, B (re) and judges the resume; PHASE=eval runs V0a/V0b/V1 on the same
# RUN's checkpoints and judges both. Usage (submit.sh creates the --output folder):
#   j=$(Tools/slurm/submit.sh --parsable Runs/test_determinism/test_determinism.sh)
#   Tools/slurm/submit.sh --dependency=afterok:$j --export=ALL,PHASE=eval,RUN=$j \
#       Runs/test_determinism/test_determinism.sh
# Expect "ALL PASS" at the end of the eval job's .out file ("PASS resume" after train).

set -uo pipefail

export OMP_NUM_THREADS=8
export HDF5_USE_FILE_LOCKING=FALSE
export HYDRA_FULL_ERROR=1
export NCCL_DEBUG=WARN
export WANDB_MODE=offline

module purge
module load python/3.11.7
module load cuda/12.6
source /leonardo_work/ICT26_MHPC_0/sshamsi/pyenvs/env2/bin/activate

REPO=/leonardo/home/userexternal/sshamsi0/Public_Thesis
TEST_DIR=$REPO/Runs/test_determinism
PHASE=${PHASE:-train}
RUN=${RUN:-$SLURM_JOB_ID}  # the train job's id; eval reuses its checkpoints
ROOT=/leonardo_work/ICT26_MHPC_0/sshamsi/logs/test_determinism/$RUN
mkdir -p "$ROOT"
mapfile -t OVERRIDES < <(grep -vE '^\s*(#|$)' "$TEST_DIR/overrides.txt")

launch() {  # launch <tag> <extra overrides...>; logs to $ROOT/<tag>.log
    local tag=$1; shift
    echo "=== $tag: $* ==="
    srun python -u "$(which torchrun)" \
        --nnodes=$SLURM_JOB_NUM_NODES \
        --nproc_per_node=$SLURM_GPUS_PER_NODE \
        --rdzv_id=${SLURM_JOB_ID}_$tag \
        --rdzv_backend=c10d \
        --rdzv_endpoint=$SLURMD_NODENAME:29500 \
            train.py "${OVERRIDES[@]}" "$@" hydra.run.dir="$ROOT/hydra/$tag" \
        2>&1 | tee "$ROOT/$tag.log"
    local status=${PIPESTATUS[0]}
    if [[ $status -ne 0 ]]; then
        echo "FAIL: launch $tag exited with $status (log: $ROOT/$tag.log)"
        exit 1
    fi
}

cd "$REPO/walrus"
if [[ $PHASE == train ]]; then
launch A name=det_A folder_override="$ROOT/A" auto_resume=False seed=0
launch B name=det_B folder_override="$ROOT/B" auto_resume=False seed=0

# Emulate a job killed after epoch 1: keep the epoch-2 result aside, resume from step_1.
# `best` can be a real directory (a copy) rather than a link, so replace it outright.
CK=$ROOT/B/checkpoints
mv "$CK/step_2" "$CK/step_2_first"
for link in last best; do rm -rf "${CK:?}/$link"; ln -s "$CK/step_1" "$CK/$link"; done
launch B_resumed name=det_B folder_override="$ROOT/B" auto_resume=True seed=0
else
CK=$ROOT/B/checkpoints
for v in V0a:0 V0b:0 V1:1; do
    launch "${v%%:*}" name=det_V validation_mode=True auto_resume=False \
        folder_override="$ROOT/${v%%:*}" checkpoint.load_checkpoint_path="$CK/step_2" seed="${v##*:}"
done
fi

cd "$REPO"
python -W ignore "$TEST_DIR/check_determinism.py" "$ROOT" "$PHASE"
