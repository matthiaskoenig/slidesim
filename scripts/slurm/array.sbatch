#!/usr/bin/env bash
#SBATCH --job-name=voxstrata-array
#SBATCH --nodes=1
#SBATCH --ntasks=1
# A job array of voxel runs, one GPU per task (docs/slurm.md): task i runs the i-th run of LIST
# (counted from 0) with run.sbatch.
# Usage: array.sbatch LIST, or the environment variable VOXSTRATA_LIST.
# LIST holds one run per line, `STUDY OUT [PRECISION [VOXEL_UM [VESSELS]]]` as the arguments of
# run.sbatch, split at blanks (so no blanks in the paths); a relative STUDY is relative to the
# list's directory, `#` starts a comment line, and carriage returns are dropped. Submit it with
# scripts/slurm/submit.sh array LIST, which sizes the array to the list.
set -euo pipefail

REPO="${VOXSTRATA_REPO:-$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)}"
# shellcheck source=SCRIPTDIR/lib.sh
. "$REPO/scripts/slurm/lib.sh"
LIST="${1:-${VOXSTRATA_LIST:-}}"
[[ -n "$LIST" ]] || { echo "usage: array.sbatch LIST (or VOXSTRATA_LIST)" >&2; exit 2; }
LIST="$(realpath "$LIST")"
TASK="${SLURM_ARRAY_TASK_ID:?not a task of a job array}"

read_list "$LIST"
[[ "$TASK" -lt "${#RUNS[@]}" ]] ||
  { echo "error: task $TASK, but $LIST holds ${#RUNS[@]} runs" >&2; exit 2; }
read -r -a run <<<"${RUNS[$TASK]}"
[[ "${run[0]}" == /* ]] || run[0]="$(dirname "$LIST")/${run[0]}"
echo "task $TASK of $LIST: ${run[*]}"
exec bash "$REPO/scripts/slurm/run.sbatch" "${run[0]}" "${run[1]}" "${run[2]:--}" "${run[3]:--}" \
  "${run[4]:--}"
