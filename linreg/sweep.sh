#!/usr/bin/env bash
# Statistic-component ablation of population-gradient, exponent-1/2 EMA Shampoo on the linear-regression model
# of shampoo-eos.tex (linreg/run.py). Closed-form numpy, float64, CPU; one cell (B, lr) takes ~5 s, so one job
# runs the whole grid (JOBS cells in parallel) and then writes the figures into the repo (figures/linreg_<SWEEP>/).
# Grid: BATCHES x LR_RATIOS, lr = ratio * eta_crit(B) (noise-only equilibrium threshold of the tex). Fixed:
# N=8, cond(S0)=cond(S1)=10, sigma2=1, R(W_0)=10, beta=0.99, seed 0 (covariances and W_0 shared by every cell).
# At W_0 the mean/sampling trace ratio is ~B/N^2, so B=4, 32, 256 start sampling-, balanced- and mean-dominated.
# Submit from the repository root: sbatch linreg/sweep.sh     (or run directly: bash linreg/sweep.sh, ~1-2 min)
# Dry run: DRY_RUN=1 bash linreg/sweep.sh
# Overrides: SWEEP (output/figure name), BATCHES, LR_RATIOS, STEPS, BETA, N, COND0, COND1, SIGMA2, INIT_LOSS, SEED,
#   OUTPUT_ROOT, JOBS, PYTHON_BIN. Completed cells are skipped unless FORCE=1 (a rerun overwrites the cell).
#SBATCH --job-name=shampoo-linreg-ablation
#SBATCH --output=logs/%j.log
#SBATCH --error=logs/%j.log
#SBATCH --open-mode=append
#SBATCH --partition=shared
#SBATCH --account=sham_lab
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --no-requeue

set -euo pipefail
SWEEP="${SWEEP:-base}"
BATCHES=(${BATCHES:-4 32 256})
LR_RATIOS=(${LR_RATIOS:-0.25 0.5 0.9 1.1 2 4})
STEPS="${STEPS:-3000}"
BETA="${BETA:-0.99}"
JOBS="${JOBS:-${SLURM_CPUS_PER_TASK:-2}}"

# Under sbatch, BASH_SOURCE is Slurm's spool copy, so take the repo from the submit dir.
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
[[ -f "$REPO_ROOT/linreg/run.py" ]] || { echo "No linreg/run.py in $REPO_ROOT; submit from the repo root" >&2; exit 2; }
PYTHON_BIN="${PYTHON_BIN:-/n/netscratch/kempner_sham_lab/Everyone/erolstad/venvs/jax/bin/python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/n/netscratch/kempner_sham_lab/Everyone/erolstad/shampoo_eos/linreg_ablation}/$SWEEP"

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  # One folder per job, logs/<submit date>_<job>/task_0.log, as in cbs-long-runs.
  SUBMITTED="$(squeue -h -j "$SLURM_JOB_ID" -o %V 2>/dev/null | head -1 || true)"
  JOB_DATE="${JOB_DATE:-$(date -d "${SUBMITTED:-now}" +%Y_%m_%d 2>/dev/null || date +%Y_%m_%d)}"
  JOB_LOG_DIR="$REPO_ROOT/logs/${JOB_DATE}_$SLURM_JOB_ID"
  mkdir -p "$JOB_LOG_DIR"
  [[ -f "$REPO_ROOT/logs/$SLURM_JOB_ID.log" ]] && mv "$REPO_ROOT/logs/$SLURM_JOB_ID.log" "$JOB_LOG_DIR/task_0.log"
fi

PROBLEM_ARGS=(--problem.n "${N:-8}" --problem.cond0 "${COND0:-10}" --problem.cond1 "${COND1:-10}"
              --problem.sigma2 "${SIGMA2:-1}" --problem.init-loss "${INIT_LOSS:-10}" --problem.seed "${SEED:-0}")
CMDS=()
for B in "${BATCHES[@]}"; do
  for R in "${LR_RATIOS[@]}"; do
    RUN_ID="B${B}-r${R}-seed${SEED:-0}"
    if [[ "${FORCE:-0}" != 1 ]] && grep -qs '"status": "completed"' "$OUTPUT_ROOT/$RUN_ID/status.json"; then
      echo "skip $RUN_ID (completed)"; continue
    fi
    CMDS+=("$(printf '%q ' "$PYTHON_BIN" -u "$REPO_ROOT/linreg/run.py" --output-root "$OUTPUT_ROOT" --run-id "$RUN_ID" \
              --batch "$B" --lr-ratio "$R" --beta "$BETA" --steps "$STEPS" "${PROBLEM_ARGS[@]}")")
  done
done
PLOT=("$PYTHON_BIN" "$REPO_ROOT/linreg/plot_ablation.py" --root "$OUTPUT_ROOT" --name "linreg_$SWEEP")
echo "sweep=$SWEEP cells_to_run=${#CMDS[@]} jobs=$JOBS output=$OUTPUT_ROOT commit=$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf 'command=%s\n' "${CMDS[@]}"; printf 'plot='; printf '%q ' "${PLOT[@]}"; printf '\n'; exit 0
fi
cd "$REPO_ROOT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUTPUT_ROOT"
# Each cell prints its block at the end, so parallel output does not interleave within a cell.
printf '%s\n' "${CMDS[@]}" | xargs -P "$JOBS" -I{} sh -c 'out=$({} 2>&1); s=$?; printf "%s\n" "$out"; exit $s'
"${PLOT[@]}"
