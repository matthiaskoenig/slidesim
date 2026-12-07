#!/usr/bin/env bash
#SBATCH --job-name=slidesim-array
#SBATCH --nodes=1
#SBATCH --ntasks=1
# A job array of voxel runs, one GPU per task (docs/slurm.md): task i runs the i-th run of LIST
# (counted from 0) with run.sbatch.
# Usage: array.sbatch LIST, or the environment variable LIST.
# LIST holds one run per line, `STUDY OUT [PRECISION [VOXEL_UM]]` as the arguments of
# run.sbatch; a relative STUDY is relative to the list's directory, and `#` starts a comment
# line. Submit it with scripts/slurm/submit.sh array LIST, which sizes the array to the list.
set -euo pipefail

REPO="${SLIDESIM_REPO:-$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)}"
LIST="$(realpath "${1:-${LIST:-}}")"
TASK="${SLURM_ARRAY_TASK_ID:?not a task of a job array}"

# The runs: the lines that are neither empty nor comments (submit.sh counts the same).
mapfile -t runs < <(grep -vE '^[[:space:]]*(#|$)' "$LIST")
[[ "$TASK" -lt "${#runs[@]}" ]] ||
  { echo "error: task $TASK, but $LIST holds ${#runs[@]} runs" >&2; exit 2; }
read -r -a run <<<"${runs[$TASK]}"
[[ "${run[0]}" == /* ]] || run[0]="$(dirname "$LIST")/${run[0]}"
echo "task $TASK of $LIST: ${run[*]}"
exec bash "$REPO/scripts/slurm/run.sbatch" "${run[@]}"
