#!/usr/bin/env bash
# First full-batch Shampoo edge-of-stability sweep on CIFAR-4 (1000 examples, 8x8, tanh MLP 5x64).
# Exponent 1/2 on each side. Same seed (init) and data for every method. One H100 per task, float64
# (full-rate FP64 on H100; no TF32), deterministic XLA GPU ops so resume and offline replay are bit-exact.
# 4 methods x 4 learning rates = 16 array tasks, task = 4 * method_idx + lr_idx:
#   method 0 gd                 GD_LRS
#   method 1 shampoo instantaneous, 2 shampoo accumulated, 3 shampoo ema (beta 0.99)   SHAMPOO_LRS
# (All Shampoo variants share P_0 = (A_0, D_0) and therefore one grid: only the history differs.)
# Each task resumes from its latest checkpoint and exits if already complete. Extend finished
# 1000-update runs to 3000 without restarting: STEPS=3000 sbatch sweep.sh
# Submit from the repository root: sbatch sweep.sh
# Dry run: DRY_RUN=1 TASK_ID=5 bash sweep.sh
# Overrides: STEPS, EIG_EVERY, CKPT_EVERY, SEED, OUTPUT_ROOT, PYTHON_BIN, WANDB_PROJECT (unset: no W&B).
#SBATCH --job-name=shampoo-eos
#SBATCH --output=logs/%A_%a.log
#SBATCH --error=logs/%A_%a.log
#SBATCH --open-mode=append
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_sham_lab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-15
#SBATCH --no-requeue

set -euo pipefail
METHODS=(gd instantaneous accumulated ema)
GD_LRS=(0.02 0.04 0.06 0.08)  # lr * lambda_max(H_0) = 0.47 0.94 1.41 1.88 (lambda_max(H_0) = 23.4)
SHAMPOO_LRS=(1e-5 3e-5 1e-4 3e-4)  # lr * lambda_max(S_0) = 0.10 0.31 1.04 3.11 (lambda_max(S_0) = 1.04e4)
TASK_ID="${SLURM_ARRAY_TASK_ID:-${TASK_ID:?Set TASK_ID outside Slurm}}"
if ! [[ "$TASK_ID" =~ ^[0-9]+$ ]] || (( TASK_ID >= 16 )); then
  echo "TASK_ID must be an integer in [0, 15], got: $TASK_ID" >&2
  exit 2
fi
METHOD="${METHODS[TASK_ID / 4]}"
STEPS="${STEPS:-1000}"
SEED="${SEED:-0}"
if [[ "$METHOD" == gd ]]; then
  LR="${GD_LRS[TASK_ID % 4]}"
  RUN_ID="gd-lr${LR}-seed${SEED}"
  OPT_ARGS=(opt:gd --opt.lr "$LR")
else
  LR="${SHAMPOO_LRS[TASK_ID % 4]}"
  OPT_ARGS=(opt:shampoo --opt.lr "$LR" --opt.variant "$METHOD" --opt.beta 0.99 --opt.ridge-rel 1e-4)
  TAG="$METHOD"; [[ "$METHOD" != ema ]] || TAG=ema0.99
  RUN_ID="shampoo-${TAG}-lr${LR}-seed${SEED}"
fi

# Under sbatch, BASH_SOURCE is Slurm's spool copy, so take the repo from the submit dir.
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
[[ -f "$REPO_ROOT/train.py" ]] || { echo "No train.py in $REPO_ROOT; submit from the repo root" >&2; exit 2; }
PYTHON_BIN="${PYTHON_BIN:-/n/netscratch/kempner_sham_lab/Everyone/erolstad/venvs/jax/bin/python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/n/netscratch/kempner_sham_lab/Everyone/erolstad/shampoo_eos/runs}"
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
WANDB_ARGS=()
[[ -n "${WANDB_PROJECT:-}" ]] && WANDB_ARGS=(--wandb-project "$WANDB_PROJECT" --wandb-entity "${WANDB_ENTITY:-harvardml}")
CMD=("$PYTHON_BIN" -u "$REPO_ROOT/train.py" --output-root "$OUTPUT_ROOT" --run-id "$RUN_ID"
     --steps "$STEPS" --seed "$SEED" --eig-every "${EIG_EVERY:-50}" --ckpt-every "${CKPT_EVERY:-50}"
     "${LOAD_ARGS[@]}" "${WANDB_ARGS[@]}" "${OPT_ARGS[@]}")

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  # One folder per job, logs/<submit date>_<job>/task_<n>.log, as in cbs-long-runs. Slurm keeps
  # writing to the moved file, since it is on the same filesystem.
  JOB_ID="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}"
  SUBMITTED="$(squeue -h -j "$SLURM_JOB_ID" -o %V 2>/dev/null | head -1 || true)"
  JOB_DATE="${JOB_DATE:-$(date -d "${SUBMITTED:-now}" +%Y_%m_%d 2>/dev/null || date +%Y_%m_%d)}"
  JOB_LOG_DIR="$REPO_ROOT/logs/${JOB_DATE}_$JOB_ID"
  mkdir -p "$JOB_LOG_DIR"
  if [[ -f "$REPO_ROOT/logs/${JOB_ID}_${TASK_ID}.log" ]]; then
    mv "$REPO_ROOT/logs/${JOB_ID}_${TASK_ID}.log" "$JOB_LOG_DIR/task_${TASK_ID}.log"
  fi
fi
echo "task=$TASK_ID run=$RUN_ID method=$METHOD lr=$LR steps=$STEPS resume_from=${LATEST_STEP:-none} output=$RUN_DIR commit=$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
if [[ "${DRY_RUN:-0}" == 1 ]]; then printf 'command='; printf '%q ' "${CMD[@]}"; printf '\n'; exit 0; fi
cd "$REPO_ROOT"
# cuda, not a fallback list: a task that lands without a GPU fails instead of silently running on CPU.
export JAX_PLATFORMS=cuda OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_deterministic_ops=true"
exec "${CMD[@]}"
