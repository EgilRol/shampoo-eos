#!/usr/bin/env bash
# Frozen-preconditioner Shampoo: P fixed to a source run's P_t (its L_t, R_t including G_t, and its
# ridges) and used from w_0 for the whole run. Same seed (init) and data as the source.
# One H100 per task, float64, deterministic XLA GPU ops. 4 learning rates = 4 array tasks.
# Default source: EMA Shampoo lr 1e-4 at t = 500 (on its edge-of-stability plateau). With that frozen P,
# lambda_max(S_0) = 6.25e4 at w_0, so lr * lambda_max(S_0) = 0.31 0.62 1.25 1.87 for the grid below
# (lr = 1e-4 diverges within 6 updates). Change SRC_RUN/SRC_STEP -> recalibrate LRS from the step-0 row.
# Submit from the repository root: sbatch sweep_frozen.sh    Extend: STEPS=3000 sbatch sweep_frozen.sh
# Dry run: DRY_RUN=1 TASK_ID=0 bash sweep_frozen.sh
# Overrides: SRC_RUN (run id under OUTPUT_ROOT, or a path), SRC_STEP, STEPS, EIG_EVERY, CKPT_EVERY, SEED,
#   OUTPUT_ROOT, PYTHON_BIN, WANDB_PROJECT.
#SBATCH --job-name=shampoo-eos-frozen
#SBATCH --output=logs/%A_%a.log
#SBATCH --error=logs/%A_%a.log
#SBATCH --open-mode=append
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_sham_lab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --no-requeue

set -euo pipefail
LRS=(5e-6 1e-5 2e-5 3e-5)
TASK_ID="${SLURM_ARRAY_TASK_ID:-${TASK_ID:?Set TASK_ID outside Slurm}}"
if ! [[ "$TASK_ID" =~ ^[0-9]+$ ]] || (( TASK_ID >= ${#LRS[@]} )); then
  echo "TASK_ID must be an integer in [0, $(( ${#LRS[@]} - 1 ))], got: $TASK_ID" >&2
  exit 2
fi
METHOD=frozen
LR="${LRS[TASK_ID]}"
STEPS="${STEPS:-1000}"
SEED="${SEED:-0}"
SRC_RUN="${SRC_RUN:-shampoo-ema0.99-lr1e-4-seed0}"
SRC_STEP="${SRC_STEP:-500}"

# Under sbatch, BASH_SOURCE is Slurm's spool copy, so take the repo from the submit dir.
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
[[ -f "$REPO_ROOT/train.py" ]] || { echo "No train.py in $REPO_ROOT; submit from the repo root" >&2; exit 2; }
PYTHON_BIN="${PYTHON_BIN:-/n/netscratch/kempner_sham_lab/Everyone/erolstad/venvs/jax/bin/python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/n/netscratch/kempner_sham_lab/Everyone/erolstad/shampoo_eos/runs}"
[[ "$SRC_RUN" == */* ]] && SRC_DIR="$SRC_RUN" || SRC_DIR="$OUTPUT_ROOT/$SRC_RUN"
[[ -f "$SRC_DIR/config.yaml" ]] || { echo "No source run at $SRC_DIR" >&2; exit 2; }
RUN_ID="shampoo-frozen-from-$(basename "$SRC_DIR")-t${SRC_STEP}-lr${LR}-seed${SEED}"
OPT_ARGS=(opt:shampoo --opt.lr "$LR" --opt.variant frozen --opt.frozen-from "$SRC_DIR" --opt.frozen-step "$SRC_STEP")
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
