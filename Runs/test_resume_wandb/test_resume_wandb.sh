#!/bin/bash -l
#SBATCH --job-name=test_resume_wandb
#SBATCH --time=00:25:00
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --account=ICT26_MHPC_0
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=8
#SBATCH --output=/leonardo_work/ICT26_MHPC_0/sshamsi/logs/slurm/%x/%j.out
#SBATCH --error=/leonardo_work/ICT26_MHPC_0/sshamsi/logs/slurm/%x/%j.err

# Regression test for checkpoint auto-resume, W&B offline-run continuation, the
# final-epoch clamp and saving each epoch's W&B row when a job is killed (see
# get_or_create_wandb_run_id in walrus/train.py, and wandb.log(..., step=epoch),
# the per-epoch commit and `epoch = min(epoch, self.max_epoch)` in Trainer.train()
# in walrus/trainer/training.py).
#
# Runs a tiny config seven times in a row under the same experiment name, back to
# back in this one job:
#   phase 1: auto_resume=False, trainer.max_epoch=1  -> fresh run
#   phase 2: auto_resume=True,  trainer.max_epoch=2  -> resume to epoch 2
#   phase 3: auto_resume=True,  trainer.max_epoch=3  -> resume to epoch 3
#   phase 4: auto_resume=True,  trainer.max_epoch=4  -> resume to epoch 4
#   phase 5: auto_resume=True,  trainer.max_epoch=4  -> already finished: resumes at
#            epoch 5 > max_epoch, so the training loop never runs and only the final
#            test validation does (this is what the clamp is for. Without it the
#            test is logged at epoch 5, one past the last trained epoch).
#   phase 6: auto_resume=True,  trainer.max_epoch=6  -> resumes from epoch 4, finishes
#            epoch 5, then is killed with SIGKILL partway through epoch 6, like a job
#            that hits its time limit or crashes. Its epochs are longer (800 batches,
#            logging every batch), so W&B writes enough to its file before the kill.
#   phase 7: auto_resume=True,  trainer.max_epoch=6  -> resumes from epoch 5 and finishes.
# Each phase is a fresh process picking up the checkpoint the previous one left
# behind, which is what happens when a real job times out and is resubmitted.
#
# The W&B check reads the offline .wandb files. Epoch 5's row must be in phase 6's
# file: W&B keeps a step's row open until a later step is logged, so without the
# per-epoch commit the row is lost when the job is killed during epoch 6. (This is how
# the corner runs lost epochs 72, 1 and 54.) Together, the files must hold every epoch
# from 1 to 6.
#
# For speed: data=debug (active_matter, max_samples=8 micro-batches per epoch),
# model=debug (hidden_dim=8, 1 processor block), trainer=debug (no image/video
# validation), plus trainer.debug_mode=True, which caps every validation, test and
# rollout pass at short_validation_length batches instead of the full sets.
#
# Usage (submit.sh creates the --output folder, which SLURM won't):
#   Tools/slurm/submit.sh Runs/test_resume_wandb/test_resume_wandb.sh
#
# Should check online on wandb.ai afterwards

set -uo pipefail
# No -e: each phase's exit status is checked explicitly so failures are reported.

export OMP_NUM_THREADS=${SLURM_CPUS_ON_NODE}
export HDF5_USE_FILE_LOCKING=FALSE
export HYDRA_FULL_ERROR=1
export NCCL_DEBUG=WARN
export WANDB_MODE=offline
export WANDB_DIR=/leonardo_work/ICT26_MHPC_0/sshamsi/logs

module purge
module load python/3.11.7
module load cuda/12.6
source /leonardo_work/ICT26_MHPC_0/sshamsi/pyenvs/env2/bin/activate

cd /leonardo/home/userexternal/sshamsi0/Public_Thesis/walrus

EXPERIMENT_DIR=/leonardo_work/ICT26_MHPC_0/sshamsi/logs
TEST_LOG_DIR=$EXPERIMENT_DIR/test_resume_wandb
mkdir -p "$TEST_LOG_DIR"

COMMON_ARGS=(distribution=ddp server=leonardo data=debug model=debug trainer=debug
    ++experiment_dir=$EXPERIMENT_DIR name=test_resume_wandb
    logger.wandb_project_name=walrus_leonardo_test data_workers=2
    ++trainer.debug_mode=True
    trainer.short_validation_length=2
    trainer.max_rollout_steps=4
    ++trainer.skip_spectral_metrics=True)

# One fresh run, three resumes, a resubmission of the finished run (clamp test),
# a run killed partway through an epoch, and its resubmission.
MAX_EPOCHS=(1 2 3 4 4 6 6)
RESUME_FROM=(0 1 2 3 4 4 5)  # the checkpoint epoch each phase should resume from (phase 1 doesn't resume)
CLAMP_PHASE=5
KILL_PHASE=6
KILLED_EPOCH=6               # phase 6 is killed while training this epoch
LONG_EPOCH_ARGS=(data.module_parameters.max_samples=800 trainer.log_interval=1)
KILL_AFTER_BYTES=65536       # how much W&B must write during epoch 6 before the kill
KILL_WAIT_SECONDS=300        # kill anyway if it hasn't written that much by then
PHASE_LOGS=()
KILL_RESULT="not run"
KILL_DIR=""

run_phase() {
    # Arguments: phase number, max_epoch, auto_resume, then any extra Hydra overrides.
    local phase_num=$1 max_epoch=$2 auto_resume=$3
    shift 3
    # Each phase gets its own port, so a killed phase can't block the next one.
    srun python -u `which torchrun` \
        --nnodes=$SLURM_JOB_NUM_NODES \
        --nproc_per_node=$SLURM_GPUS_PER_NODE \
        --rdzv_id=${SLURM_JOB_ID}_phase${phase_num} \
        --rdzv_backend=c10d \
        --rdzv_endpoint=$SLURMD_NODENAME:$((29500 + phase_num)) \
            train.py "${COMMON_ARGS[@]}" auto_resume=$auto_resume trainer.max_epoch=$max_epoch "$@" \
            hydra.run.dir=$TEST_LOG_DIR/hydra/${SLURM_JOB_ID}_phase${phase_num}
}

wandb_dirs() {
    # This test's offline W&B folders, oldest first. Needs WANDB_ID.
    ls -dtr "$WANDB_DIR"/wandb/offline-run-*-"$WANDB_ID" 2>/dev/null
}

for i in "${!MAX_EPOCHS[@]}"; do
    phase_num=$((i + 1))
    max_epoch=${MAX_EPOCHS[$i]}
    extra_args=()
    if [[ $phase_num -eq 1 ]]; then
        auto_resume=False
        label="fresh run"
    elif [[ $phase_num -eq $CLAMP_PHASE ]]; then
        auto_resume=True
        label="resubmit of a finished run (clamp test)"
    elif [[ $phase_num -eq $KILL_PHASE ]]; then
        auto_resume=True
        label="killed partway through epoch $KILLED_EPOCH"
        extra_args=("${LONG_EPOCH_ARGS[@]}")
    else
        auto_resume=True
        label="resume (simulated resubmission $((phase_num - 1)))"
    fi
    phase_log="$TEST_LOG_DIR/phase${phase_num}_${SLURM_JOB_ID}.log"
    PHASE_LOGS+=("$phase_log")

    echo
    echo "=== Phase $phase_num: $label, max_epoch=$max_epoch ==="

    if [[ $phase_num -ne $KILL_PHASE ]]; then
        run_phase $phase_num $max_epoch $auto_resume "${extra_args[@]}" 2>&1 | tee "$phase_log"
        phase_status=${PIPESTATUS[0]}
        if [[ $phase_status -ne 0 ]]; then
            echo "FAIL: phase $phase_num training run itself failed (exit $phase_status) - see $phase_log"
            exit 1
        fi
        if [[ $phase_num -eq 1 ]]; then
            EXP_FOLDER_1="$(grep -m1 -oP '(?<=Using default experiment folder ).+' "$phase_log")"
            WANDB_ID=$(cat "$EXP_FOLDER_1/wandb_run_id.txt" 2>/dev/null)
        fi
        continue
    fi

    # Phase 6: start it in the background, then kill it partway through epoch 6.
    dirs_before=$(wandb_dirs)
    run_phase $phase_num $max_epoch $auto_resume "${extra_args[@]}" > "$phase_log" 2>&1 &
    SRUN_PID=$!
    start_line="Epoch $KILLED_EPOCH/$max_epoch: starting training"  # epoch 5 is finished, including its W&B logs
    done_line="Epoch $KILLED_EPOCH/$max_epoch: training loss"      # epoch 6 finished: too late for the test

    # 1. Wait until epoch 6 starts.
    while kill -0 $SRUN_PID 2>/dev/null && ! grep -q "$start_line" "$phase_log"; do
        sleep 2
    done
    # 2. Wait until W&B has written KILL_AFTER_BYTES more to this phase's file, so the
    #    block holding epoch 5's row can reach the disk, as in a real job that has been
    #    running for a while. Stop waiting if epoch 6 finishes or KILL_WAIT_SECONDS pass.
    KILL_DIR=$(comm -13 <(echo "$dirs_before" | sort) <(wandb_dirs | sort) | tail -1)  # the folder this phase created
    KILL_FILE=$(ls "$KILL_DIR"/run-*.wandb 2>/dev/null | head -1)
    start_size=$(stat -c %s "$KILL_FILE" 2>/dev/null || echo 0)
    KILL_RESULT="killed during epoch $KILLED_EPOCH"
    waited=0
    while kill -0 $SRUN_PID 2>/dev/null; do
        size=$(stat -c %s "$KILL_FILE" 2>/dev/null || echo 0)
        if grep -q "$done_line" "$phase_log"; then
            KILL_RESULT="too late: epoch $KILLED_EPOCH finished before the kill"
            break
        elif [[ $((size - start_size)) -ge $KILL_AFTER_BYTES ]]; then
            break
        elif [[ $waited -ge $KILL_WAIT_SECONDS ]]; then
            KILL_RESULT="killed during epoch $KILLED_EPOCH, but W&B only wrote $((size - start_size)) bytes first"
            break
        fi
        sleep 1
        waited=$((waited + 1))
    done
    # 3. Kill every process in the job step at once (torchrun, the trainer and W&B's own
    #    process), as SLURM does at a time limit, with SIGKILL so nothing can tidy up.
    STEP_ID=$(squeue -h -s -j "$SLURM_JOB_ID" -o %i | grep -E "^${SLURM_JOB_ID}\.[0-9]+$" | sort -t. -k2 -n | tail -1)
    if kill -0 $SRUN_PID 2>/dev/null && [[ -n "$STEP_ID" ]]; then
        echo "Killing job step $STEP_ID with SIGKILL ($KILL_RESULT)"
        scancel --signal=KILL "$STEP_ID"
    elif kill -0 $SRUN_PID 2>/dev/null; then
        KILL_RESULT="could not find the job step to kill"
        kill -9 $SRUN_PID
    else
        KILL_RESULT="phase $KILL_PHASE ended before it could be killed"
    fi
    wait $SRUN_PID
    echo "Phase $KILL_PHASE exit status: $? (expected to be non-zero, as it was killed)"
    cat "$phase_log"
done

echo
echo "=== Verifying continuation ==="
STATUS=0
N_PHASES=${#MAX_EPOCHS[@]}
FINAL_EPOCH=${MAX_EPOCHS[$((N_PHASES - 1))]}
CLAMP_LOG="${PHASE_LOGS[$((CLAMP_PHASE - 1))]}"
CLAMP_EPOCH=${MAX_EPOCHS[$((CLAMP_PHASE - 1))]}
LAST_PHASE_LOG="${PHASE_LOGS[$((N_PHASES - 1))]}"

EXP_FOLDERS=()
for phase_log in "${PHASE_LOGS[@]}"; do
    EXP_FOLDERS+=("$(grep -m1 -oP '(?<=Using default experiment folder ).+' "$phase_log")")
done
EXP_FOLDER_1="${EXP_FOLDERS[0]}"

FOLDERS_CONSISTENT=1
for i in "${!EXP_FOLDERS[@]}"; do
    if [[ -z "${EXP_FOLDERS[$i]}" ]]; then
        echo "FAIL: could not determine experiment folder for phase $((i + 1))."
        STATUS=1
        FOLDERS_CONSISTENT=0
    elif [[ "${EXP_FOLDERS[$i]}" != "$EXP_FOLDER_1" ]]; then
        echo "FAIL: phase $((i + 1)) used a different experiment folder (${EXP_FOLDERS[$i]}) than phase 1 ($EXP_FOLDER_1)."
        STATUS=1
        FOLDERS_CONSISTENT=0
    fi
done
if [[ $FOLDERS_CONSISTENT -eq 1 ]]; then
    echo "PASS: all $N_PHASES phases used the same experiment folder: $EXP_FOLDER_1"
fi

if [[ -n "$EXP_FOLDER_1" && ( -L "$EXP_FOLDER_1/checkpoints/last" || -d "$EXP_FOLDER_1/checkpoints/last" ) ]]; then
    echo "PASS: checkpoints/last exists in the experiment folder."
else
    echo "FAIL: checkpoints/last not found under $EXP_FOLDER_1."
    STATUS=1
fi

for i in "${!MAX_EPOCHS[@]}"; do
    phase_num=$((i + 1))
    if [[ $phase_num -eq 1 ]]; then
        continue
    fi
    resume_epoch=${RESUME_FROM[$i]}
    phase_log="${PHASE_LOGS[$i]}"
    if grep -q "Resume from checkpoint" "$phase_log" && grep -q "Resume from epoch $resume_epoch " "$phase_log"; then
        echo "PASS: phase $phase_num log shows checkpoint resume from epoch $resume_epoch."
    else
        echo "FAIL: phase $phase_num log does not show expected checkpoint-resume from epoch $resume_epoch."
        STATUS=1
    fi
done

# Clamp test: phase 5 resubmits a finished run. It must not train, and its final
# test validation must be logged at the last trained epoch, not one past it.
if grep -q "starting training" "$CLAMP_LOG"; then
    echo "FAIL: phase $CLAMP_PHASE trained, but the run had already reached max_epoch=$CLAMP_EPOCH."
    STATUS=1
else
    echo "PASS: phase $CLAMP_PHASE did not train (run already finished)."
fi
if grep -q "Epoch $CLAMP_EPOCH/$CLAMP_EPOCH: starting test validation" "$CLAMP_LOG"; then
    echo "PASS: phase $CLAMP_PHASE ran the test validation at epoch $CLAMP_EPOCH (clamp works)."
elif grep -q "Epoch $((CLAMP_EPOCH + 1))/$CLAMP_EPOCH: starting test validation" "$CLAMP_LOG"; then
    echo "FAIL: phase $CLAMP_PHASE ran the test validation at epoch $((CLAMP_EPOCH + 1)), one past max_epoch (clamp missing)."
    STATUS=1
else
    echo "FAIL: no 'starting test validation' line found in $CLAMP_LOG."
    STATUS=1
fi

# The killed phase and its resubmission.
if [[ "$KILL_RESULT" == "killed during epoch $KILLED_EPOCH" ]]; then
    echo "PASS: phase $KILL_PHASE was killed partway through epoch $KILLED_EPOCH."
else
    echo "FAIL: phase $KILL_PHASE kill didn't go as planned: $KILL_RESULT."
    STATUS=1
fi
if grep -q "Epoch $FINAL_EPOCH/$FINAL_EPOCH: starting test validation" "$LAST_PHASE_LOG"; then
    echo "PASS: phase $N_PHASES finished the run and ran the test validation at epoch $FINAL_EPOCH."
else
    echo "FAIL: phase $N_PHASES didn't reach the test validation at epoch $FINAL_EPOCH."
    STATUS=1
fi

WANDB_ID=""
if [[ -n "$EXP_FOLDER_1" && -f "$EXP_FOLDER_1/wandb_run_id.txt" ]]; then
    WANDB_ID=$(cat "$EXP_FOLDER_1/wandb_run_id.txt")
    N_OFFLINE_DIRS=$(wandb_dirs | wc -l)
    if [[ "$N_OFFLINE_DIRS" -eq "$N_PHASES" ]]; then
        echo "PASS: all $N_PHASES phases wrote a W&B offline run sharing id $WANDB_ID."
    else
        echo "FAIL: expected $N_PHASES offline-run dirs sharing id $WANDB_ID, found $N_OFFLINE_DIRS."
        STATUS=1
    fi

    # Read which epochs (W&B steps) each offline file holds.
    python - "$KILL_DIR" "$((KILLED_EPOCH - 1))" "$FINAL_EPOCH" $(wandb_dirs) <<'EOF'
import sys
from pathlib import Path
from wandb.proto import wandb_internal_pb2 as pb
from wandb.sdk.internal import datastore

kill_dir, finished_epoch, final_epoch, dirs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]

def saved_steps(folder):
    """The W&B steps (epochs) with a saved history row in a folder's .wandb file."""
    store = datastore.DataStore()
    store.open_for_scan(str(next(Path(folder).glob("run-*.wandb"))))
    steps = set()
    while (data := store.scan_data()) is not None:
        record = pb.Record()
        record.ParseFromString(data)
        if record.WhichOneof("record_type") == "history":
            steps.add(record.history.step.num)
    return steps

all_steps = set()
for folder in dirs:
    steps = saved_steps(folder)
    all_steps |= steps
    print(f"   {Path(folder).name}: steps {sorted(steps)}")

failed = False
if kill_dir and finished_epoch in saved_steps(kill_dir):
    print(f"PASS: the killed phase's W&B file has epoch {finished_epoch}, the last epoch it finished.")
else:
    print(f"FAIL: the killed phase's W&B file is missing epoch {finished_epoch}, the last epoch it finished.")
    failed = True
missing = sorted(set(range(1, final_epoch + 1)) - all_steps)
if missing:
    print(f"FAIL: no W&B file has epochs {missing}.")
    failed = True
else:
    print(f"PASS: together, the W&B files have every epoch from 1 to {final_epoch}.")
sys.exit(1 if failed else 0)
EOF
    if [[ $? -ne 0 ]]; then
        STATUS=1
    fi
else
    echo "FAIL: wandb_run_id.txt not found under $EXP_FOLDER_1."
    STATUS=1
fi

echo
if [[ "$STATUS" -eq 0 ]]; then
    echo "ALL CHECKS PASSED."
else
    echo "SOME CHECKS FAILED - see above, and inspect the phase logs under $TEST_LOG_DIR."
fi

if [[ -n "$WANDB_ID" ]]; then
    echo
    echo "To confirm on wandb.ai too, from the login node (needs wandb < 0.30 for --append):"
    echo "  cd $WANDB_DIR && wandb sync --sync-all --append --include-offline --include-globs=\"run-$WANDB_ID.wandb\""
    echo "  (--sync-all scans ./wandb relative to the current directory, hence the cd;"
    echo "  --include-globs limits the sync to this test's runs; --append attaches each"
    echo "  phase's history to the existing run id instead of creating a new run.)"
    echo "  Then open project walrus_leonardo_test and check run id $WANDB_ID:"
    echo "  it should be a SINGLE run whose epoch metric rises from 1 to $FINAL_EPOCH"
    echo "  without restarting or skipping an epoch (not $N_PHASES separate runs). Phase $CLAMP_PHASE"
    echo "  adds no new epoch: its test results go to step $CLAMP_EPOCH, which W&B may drop as a repeat."
fi
exit $STATUS
