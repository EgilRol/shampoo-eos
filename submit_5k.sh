#!/usr/bin/env bash
# Submits the whole 5k-example sweep with one command: bash submit_5k.sh
#   job 1: sweep_5k.sh tasks 0-15 (GD, EMA x beta)
#   job 2: sweep_5k.sh tasks 16-19 (frozen P), held by Slurm until the source run (task 15) succeeds
# Environment overrides (STEPS, SRC_STEP, OUTPUT_ROOT, ...) are passed to both jobs. Re-running this
# script resumes or extends every run; completed tasks exit at once. If task 15 fails, job 2 stays
# pending with reason DependencyNeverSatisfied: scancel it, fix, and re-run this script.
# DRY_RUN=1 bash submit_5k.sh prints the two sbatch commands without submitting.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ -n "$(git status --porcelain -- '*.py' '*.sh')" ]]; then
  echo "warning: uncommitted changes to code; tasks read the checkout when they start" >&2
fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  echo "sbatch --parsable --array=0-15 sweep_5k.sh"
  echo "sbatch --parsable --array=16-19 --dependency=afterok:<job1>_15 sweep_5k.sh"
  exit 0
fi
MAIN="$(sbatch --parsable --array=0-15 sweep_5k.sh)"
MAIN="${MAIN%%;*}"
sleep 1
FROZEN="$(sbatch --parsable --array=16-19 --dependency="afterok:${MAIN}_15" sweep_5k.sh)"
FROZEN="${FROZEN%%;*}"
echo "submitted GD + EMA: $MAIN (tasks 0-15); frozen: $FROZEN (tasks 16-19, after ${MAIN}_15)"
