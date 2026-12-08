#!/usr/bin/env bash
# Statistic-component ablation of population-gradient, exponent-1/2 EMA Shampoo on the linear-regression model
# of shampoo-eos.tex. One H100, float64, deterministic XLA GPU ops (as sweep.sh). The job runs, in order:
#   0. linreg/check.py      only with RUN_CHECK=1: closed-form checks (Monte Carlo L_B, R_B; decomposition;
#                           kappa_* at W = 0); stops the job on failure. Run it once after changing problem.py.
#   1. linreg/run.py        the whole grid as one jitted program (scan over steps, vmap over cells x variants)
#   2. linreg/plot_ablation.py   figures into the repo: figures/linreg_<SWEEP>/
# Grid: batch sizes x LR_RATIOS, lr = ratio * eta_crit(B) (noise-only equilibrium threshold of the tex). Fixed:
# N=64, cond(S0)=cond(S1)=10, sigma2=1, R(W_0)=10, beta=0.99, seed 0 (covariances and W_0 shared by every cell).
# Batch sizes: BATCH_RATIOS = B/N^2 (default 1/16 1/2 4 -> B = 256 2048 16384 at N=64), because at W_0 the
# mean/sampling trace ratio is ~B/N^2: the three start sampling-, balanced- and mean-dominated for any N.
# BATCHES (absolute B) overrides BATCH_RATIOS.
# Submit from the repository root: sbatch linreg/sweep.sh      Dry run: DRY_RUN=1 bash linreg/sweep.sh
# Settings: the block at the top of the script body; any of them can be overridden from the environment, as can
#   OUTPUT_ROOT and PYTHON_BIN. Rerunning the same SWEEP overwrites its cells.
#SBATCH --job-name=shampoo-linreg-ablation
#SBATCH --output=logs/%j.log
#SBATCH --error=logs/%j.log
#SBATCH --open-mode=append
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_sham_lab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --no-requeue

set -euo pipefail
# ---- experiment settings (each can be overridden from the environment, e.g. STEPS=200 sbatch ...) ----
SWEEP="${SWEEP:-base}"                 # name of this launch: outputs in <OUTPUT_ROOT>/<SWEEP>/, figures in figures/linreg_<SWEEP>/
STEPS="${STEPS:-3000}"                 # optimizer updates per run
BETA="${BETA:-0.99}"                   # EMA parameter of the statistics
N="${N:-64}"                           # W is N x N
BATCH_RATIOS="${BATCH_RATIOS:-0.0625 0.5 4}"  # B / N^2 (-> B = 256 2048 16384 at N = 64)
BATCHES="${BATCHES:-}"                 # absolute batch sizes; overrides BATCH_RATIOS when set
LR_RATIOS="${LR_RATIOS:-0.25 0.5 0.9 0.95 1.02 1.05 1.1 1.2 1.5 2 4}"  # lr / eta_crit(B)
LRS="${LRS:-}"                         # absolute learning rates for every B; overrides LR_RATIOS when set
# Columns of the over-training figures (summaries always use every cell): values of LR_RATIOS, or of LRS for an
# absolute sweep; empty = all. Default: 6 ratios, or all columns when LRS is set.
if [[ -z "${PLOT_COLS+set}" ]]; then PLOT_COLS="0.25 0.5 0.9 1.1 2 4"; [[ -n "$LRS" ]] && PLOT_COLS=""; fi
COND0="${COND0:-10}"; COND1="${COND1:-10}"     # condition numbers of S0, S1
SIGMA2="${SIGMA2:-1}"                  # label-noise variance
INIT_LOSS="${INIT_LOSS:-10}"           # excess loss R(W_0)
SEED="${SEED:-0}"                      # covariances and W_0
RUN_CHECK="${RUN_CHECK:-0}"            # 1: run linreg/check.py first
# -------------------------------------------------------------------------------------------------------
BATCH_ARGS=(--batch-ratios $BATCH_RATIOS)
[[ -n "$BATCHES" ]] && BATCH_ARGS=(--batches $BATCHES)
LR_ARGS=(--lr-ratios $LR_RATIOS)
[[ -n "$LRS" ]] && LR_ARGS=(--lrs $LRS)
COL_ARGS=()
[[ -n "$PLOT_COLS" ]] && COL_ARGS=(--cols $PLOT_COLS)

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

CHECK=("$PYTHON_BIN" -u "$REPO_ROOT/linreg/check.py")
RUN=("$PYTHON_BIN" -u "$REPO_ROOT/linreg/run.py" --output-root "$OUTPUT_ROOT"
     "${BATCH_ARGS[@]}" "${LR_ARGS[@]}" --steps "$STEPS" --beta "$BETA"
     --problem.n "$N" --problem.cond0 "$COND0" --problem.cond1 "$COND1" --problem.sigma2 "$SIGMA2"
     --problem.init-loss "$INIT_LOSS" --problem.seed "$SEED")
PLOT=("$PYTHON_BIN" "$REPO_ROOT/linreg/plot_ablation.py" --root "$OUTPUT_ROOT" --name "linreg_$SWEEP" "${COL_ARGS[@]}")
echo "sweep=$SWEEP steps=$STEPS N=$N ${BATCH_ARGS[*]} ${LR_ARGS[*]} output=$OUTPUT_ROOT commit=$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  CMDS=(RUN PLOT); [[ "$RUN_CHECK" == 1 ]] && CMDS=(CHECK RUN PLOT)
  for c in "${CMDS[@]}"; do declare -n a="$c"; printf '%s=' "${c,,}"; printf '%q ' "${a[@]}"; printf '\n'; done
  exit 0
fi
cd "$REPO_ROOT"
# cuda, not a fallback list: a job that lands without a GPU fails instead of silently running on CPU.
export JAX_PLATFORMS=cuda OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_deterministic_ops=true"
mkdir -p "$OUTPUT_ROOT"
if [[ "$RUN_CHECK" == 1 ]]; then "${CHECK[@]}"; fi
"${RUN[@]}"
"${PLOT[@]}"
