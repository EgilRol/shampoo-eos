#!/usr/bin/env bash
# Cohen-style setting: CIFAR-10, all 10 classes, 500 per class (5,000 examples, 8x8), tanh MLP 5x64 -> 10,
# squared error. Exponent-1/2 Shampoo vs GD. 3000 updates, curvature every 10 updates. One H100 per task,
# float64, deterministic XLA GPU ops. Submit everything with: bash submit_5k.sh  (not sbatch on this file)
# 20 array tasks:
#   0-3    GD          lr * lambda_max(H_0) = 0.49 1.01 1.50 1.90       (lambda_max(H_0) = 28.84)
#   4-15   EMA Shampoo beta in BETAS (outer) x EMA_LRS (inner); lr * lambda_max(S_0) = 0.099 0.198 0.395 0.791
#          (lambda_max(S_0) = 9886, the same for every beta since L_0 = A_0)
#   16-19  frozen P from task 15's run (EMA beta 0.99, lr 8e-5) at SRC_STEP; lr = FROZEN_TARGETS / lambda_max(S_0)
#          with the frozen P, measured in-job by calibrate.py (cached in OUTPUT_ROOT/calibration/)
# The step-0 values come from calibrate.py on CPU (2026-12-07, seed 0):
#   calibrate.py --data.classes 0 1 2 3 4 5 6 7 8 9 --data.n-per-class 500 --model.d-out 10 opt:shampoo --opt.lr 1
# Each task resumes from its latest checkpoint and exits if complete; extend with STEPS=6000 bash submit_5k.sh.
# Dry run: DRY_RUN=1 TASK_ID=16 bash sweep_5k.sh
# Overrides: STEPS, EIG_EVERY, CKPT_EVERY, SEED, SRC_STEP, OUTPUT_ROOT, PYTHON_BIN, WANDB_PROJECT.
#SBATCH --job-name=shampoo-eos-5k
#SBATCH --output=logs/%A_%a.log
#SBATCH --error=logs/%A_%a.log
#SBATCH --open-mode=append
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_sham_lab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-19
#SBATCH --no-requeue

set -euo pipefail
GD_LRS=(0.017 0.035 0.052 0.066)
BETAS=(0.9 0.95 0.99)
EMA_LRS=(1e-5 2e-5 4e-5 8e-5)
FROZEN_TARGETS=(0.1 0.2 0.4 0.8)
SRC_TASK=15  # EMA beta 0.99, lr 8e-5: the frozen source (submit_5k.sh makes tasks 16-19 wait for it)
DATA_ARGS=(--data.classes 0 1 2 3 4 5 6 7 8 9 --data.n-per-class 500 --model.d-out 10)

TASK_ID="${SLURM_ARRAY_TASK_ID:-${TASK_ID:?Set TASK_ID outside Slurm}}"
if ! [[ "$TASK_ID" =~ ^[0-9]+$ ]] || (( TASK_ID >= 20 )); then
  echo "TASK_ID must be an integer in [0, 19], got: $TASK_ID" >&2
  exit 2
fi
STEPS="${STEPS:-3000}"
SEED="${SEED:-0}"
SRC_STEP="${SRC_STEP:-1500}"
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
[[ -f "$REPO_ROOT/train.py" ]] || { echo "No train.py in $REPO_ROOT; submit from the repo root" >&2; exit 2; }
PYTHON_BIN="${PYTHON_BIN:-/n/netscratch/kempner_sham_lab/Everyone/erolstad/venvs/jax/bin/python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/n/netscratch/kempner_sham_lab/Everyone/erolstad/shampoo_eos/runs_cifar10_5k}"

ema_run_id() {  # beta index, lr index
  echo "shampoo-ema${BETAS[$1]}-lr${EMA_LRS[$2]}-seed${SEED}"
}

if (( TASK_ID < 4 )); then
  METHOD=gd
  LR="${GD_LRS[TASK_ID]}"
  RUN_ID="gd-lr${LR}-seed${SEED}"
  OPT_ARGS=(opt:gd --opt.lr "$LR")
elif (( TASK_ID < 16 )); then
  METHOD=ema
  BI=$(( (TASK_ID - 4) / 4 ))
  LI=$(( (TASK_ID - 4) % 4 ))
  LR="${EMA_LRS[LI]}"
  RUN_ID="$(ema_run_id "$BI" "$LI")"
  OPT_ARGS=(opt:shampoo --opt.lr "$LR" --opt.variant ema --opt.beta "${BETAS[BI]}" --opt.ridge-rel 1e-4)
else
  METHOD=frozen
  TARGET="${FROZEN_TARGETS[TASK_ID - 16]}"
  SRC_ID="$(ema_run_id $(( (SRC_TASK - 4) / 4 )) $(( (SRC_TASK - 4) % 4 )))"
  SRC_DIR="$OUTPUT_ROOT/$SRC_ID"
  RUN_ID="shampoo-frozen-from-${SRC_ID}-t${SRC_STEP}-target${TARGET}-seed${SEED}"
  FROZEN_ARGS=(--opt.variant frozen --opt.frozen-from "$SRC_DIR" --opt.frozen-step "$SRC_STEP")
  CAL_FILE="$OUTPUT_ROOT/calibration/frozen-${SRC_ID}-t${SRC_STEP}-seed${SEED}.json"
fi
RUN_DIR="$OUTPUT_ROOT/$RUN_ID"

LATEST_STEP="$(ls "$RUN_DIR/ckpts" 2>/dev/null | sed -n 's/^\([0-9][0-9]*\)\.npz$/\1/p' | sort -n | tail -1 || true)"
LOAD_ARGS=()
if [[ -n "$LATEST_STEP" ]]; then
  if (( LATEST_STEP >= STEPS )); then
    echo "$RUN_ID is already complete at step $LATEST_STEP/$STEPS"
    exit 0
  fi
  LOAD_ARGS=(--load-checkpoint "$RUN_DIR/ckpts/$LATEST_STEP.npz")
fi

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  # One folder per job, logs/<submit date>_<job>/task_<n>.log, as in cbs-long-runs.
  JOB_ID="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}"
  SUBMITTED="$(squeue -h -j "$SLURM_JOB_ID" -o %V 2>/dev/null | head -1 || true)"
  JOB_DATE="${JOB_DATE:-$(date -d "${SUBMITTED:-now}" +%Y_%m_%d 2>/dev/null || date +%Y_%m_%d)}"
  JOB_LOG_DIR="$REPO_ROOT/logs/${JOB_DATE}_$JOB_ID"
  mkdir -p "$JOB_LOG_DIR"
  if [[ -f "$REPO_ROOT/logs/${JOB_ID}_${TASK_ID}.log" ]]; then
    mv "$REPO_ROOT/logs/${JOB_ID}_${TASK_ID}.log" "$JOB_LOG_DIR/task_${TASK_ID}.log"
  fi
fi

cd "$REPO_ROOT"
# cuda, not a fallback list: a task that lands without a GPU fails instead of silently running on CPU.
export JAX_PLATFORMS="${JAX_PLATFORMS:-cuda}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_deterministic_ops=true"

if [[ "$METHOD" == frozen ]]; then
  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    LR="<target ${TARGET} / lambda_max(S_0) from $CAL_FILE>"
  else
    [[ -f "$SRC_DIR/config.yaml" ]] || { echo "No source run at $SRC_DIR (task $SRC_TASK)" >&2; exit 2; }
    if [[ ! -f "$CAL_FILE" ]]; then  # deterministic, so concurrent tasks write identical files
      mkdir -p "$(dirname "$CAL_FILE")"
      TMP="$CAL_FILE.$TASK_ID.tmp"
      "$PYTHON_BIN" -u calibrate.py --seed "$SEED" "${DATA_ARGS[@]}" opt:shampoo --opt.lr 1 "${FROZEN_ARGS[@]}" | tail -1 > "$TMP"
      mv "$TMP" "$CAL_FILE"
    fi
    LR="$("$PYTHON_BIN" -c 'import json,sys; print(f"{float(sys.argv[2]) / json.load(open(sys.argv[1]))["lam_S0"]:.3g}")' "$CAL_FILE" "$TARGET")"
    echo "frozen calibration: $(cat "$CAL_FILE")"
  fi
  OPT_ARGS=(opt:shampoo --opt.lr "$LR" "${FROZEN_ARGS[@]}")
fi

WANDB_ARGS=()
[[ -n "${WANDB_PROJECT:-}" ]] && WANDB_ARGS=(--wandb-project "$WANDB_PROJECT" --wandb-entity "${WANDB_ENTITY:-harvardml}")
CMD=("$PYTHON_BIN" -u "$REPO_ROOT/train.py" --output-root "$OUTPUT_ROOT" --run-id "$RUN_ID"
     --steps "$STEPS" --seed "$SEED" --eig-every "${EIG_EVERY:-10}" --ckpt-every "${CKPT_EVERY:-100}"
     "${DATA_ARGS[@]}" "${LOAD_ARGS[@]}" "${WANDB_ARGS[@]}" "${OPT_ARGS[@]}")
echo "task=$TASK_ID run=$RUN_ID method=$METHOD lr=$LR steps=$STEPS resume_from=${LATEST_STEP:-none} output=$RUN_DIR commit=$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
if [[ "${DRY_RUN:-0}" == 1 ]]; then printf 'command='; printf '%q ' "${CMD[@]}"; printf '\n'; exit 0; fi
exec "${CMD[@]}"
