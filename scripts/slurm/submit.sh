#!/usr/bin/env bash
# Submits a job of scripts/slurm with the partition, GRES, CPUs, memory and time of the site
# settings (scripts/slurm/site.env), which #SBATCH lines cannot read. Prints the job ID.
# Usage:
#   scripts/slurm/submit.sh build
#   scripts/slurm/submit.sh run STUDY OUT [PRECISION [VOXEL_UM]]
#   scripts/slurm/submit.sh array LIST
# STUDY is a study/1 file of a voxels scene; OUT the run's output directory, relative ones
# under RUNS_DIR; PRECISION single or double (the study's voxel.precision on the GPU, `-` keeps
# the study's); VOXEL_UM the voxel edge in um (`-` keeps the scene's). LIST holds one run per
# line, `STUDY OUT [PRECISION [VOXEL_UM]]`, its relative studies relative to the list's directory
# (array.sbatch). GPU chooses the card (a name of the site's GPU_<name>_PARTITION), and any
# setting of the site can be overridden from the environment, for example
#   GPU=h100 RUN_TIME=02:00:00 scripts/slurm/submit.sh run study.json my-run
set -euo pipefail

usage() {
  sed -n '4,7s/^# //p' "${BASH_SOURCE[0]}" >&2
  exit 2
}

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=SCRIPTDIR/lib.sh
. "$REPO/scripts/slurm/lib.sh"
site_load "$REPO"
site_sbatch_common
mkdir -p "$LOG_DIR" "$RUNS_DIR"
# The jobs find the repository and the site settings by these (lib.sh).
export SLIDESIM_REPO="$REPO" SLIDESIM_SITE="$SITE"

kind="${1:-}"
[[ $# -gt 0 ]] && shift
case "$kind" in
  build)
    [[ $# -eq 0 ]] || usage
    site_check BUILD_PARTITION
    sbatch "${SBATCH_COMMON[@]}" --partition="$BUILD_PARTITION" --cpus-per-task="$BUILD_CPUS" \
      --mem="$BUILD_MEM" --time="$BUILD_TIME" --output="$LOG_DIR/%x-%j.out" \
      "$REPO/scripts/slurm/build.sbatch"
    ;;
  run)
    [[ $# -ge 2 && $# -le 4 ]] || usage
    [[ -f "$1" ]] || { echo "error: no study $1" >&2; exit 2; }
    site_sbatch_gpu
    study="$(realpath "$1")"
    shift
    sbatch "${SBATCH_COMMON[@]}" "${SBATCH_GPU[@]}" --output="$LOG_DIR/%x-%j.out" \
      "$REPO/scripts/slurm/run.sbatch" "$study" "$@"
    ;;
  array)
    [[ $# -eq 1 ]] || usage
    [[ -f "$1" ]] || { echo "error: no list $1" >&2; exit 2; }
    site_sbatch_gpu
    list="$(realpath "$1")"
    # The runs: the lines that are neither empty nor comments (array.sbatch reads the same).
    count="$(grep -cvE '^[[:space:]]*(#|$)' "$list" || true)"
    [[ "$count" -gt 0 ]] || { echo "error: no runs in $list" >&2; exit 2; }
    sbatch "${SBATCH_COMMON[@]}" "${SBATCH_GPU[@]}" --array="0-$((count - 1))%$ARRAY_PARALLEL" \
      --output="$LOG_DIR/%x-%A_%a.out" "$REPO/scripts/slurm/array.sbatch" "$list"
    ;;
  *) usage ;;
esac
