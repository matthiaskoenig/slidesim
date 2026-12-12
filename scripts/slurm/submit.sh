#!/usr/bin/env bash
# Submits a job of scripts/slurm with the partition, GRES, CPUs, memory and time of the site
# settings (scripts/slurm/site.env), which #SBATCH lines cannot read. Prints the job ID.
# Usage:
#   scripts/slurm/submit.sh build
#   scripts/slurm/submit.sh run STUDY OUT [PRECISION [VOXEL_UM [VESSELS]]]
#   scripts/slurm/submit.sh array LIST
# STUDY is a study/1 file of a voxels scene; OUT the run's output directory, relative ones
# under RUNS_DIR; PRECISION single or double (the study's voxel.precision on the GPU, `-` keeps
# the study's); VOXEL_UM the voxel edge in um (`-` keeps the scene's); VESSELS the directory of
# the vessel set the scene's mesh.path names, relative ones under VESSELS_DIR (`-` keeps the
# scene's). LIST holds one run per line, `STUDY OUT [PRECISION [VOXEL_UM [VESSELS]]]` (no blanks
# in the paths), its relative studies relative to the list's directory (array.sbatch). GPU
# chooses the card: a name of the site's GPU_<name>_PARTITION, a list of them (`l40s,a100`) or
# `any`, one GPU of whichever card frees first. Any setting of the site can be overridden from
# the environment, for example
#   GPU=h100 RUN_TIME=02:00:00 scripts/slurm/submit.sh run study.json my-run
# Every argument is checked before anything is submitted.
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
export VOXSTRATA_REPO="$REPO" VOXSTRATA_SITE="$SITE"

kind="${1:-}"
[[ $# -gt 0 ]] && shift
case "$kind" in
  build)
    [[ $# -eq 0 ]] || usage
    for var in BUILD_PARTITION BUILD_CPUS BUILD_MEM BUILD_TIME DEPS_MARCH; do
      site_check "$var"
    done
    # One build at a time (singleton: after any other job of this name of the user): two would
    # write the same installation and targets.
    sbatch "${SBATCH_COMMON[@]}" --partition="$BUILD_PARTITION" --cpus-per-task="$BUILD_CPUS" \
      --mem="$BUILD_MEM" --time="$BUILD_TIME" --dependency=singleton \
      --output="$LOG_DIR/%x-%j.out" "$REPO/scripts/slurm/build.sbatch"
    ;;
  run)
    [[ $# -ge 2 && $# -le 5 ]] || usage
    check_run "$1" "${3:-}" "${4:-}" "${5:-}"
    site_sbatch_gpu
    # Every argument, so that nothing of the submitting shell's environment fills a gap.
    sbatch "${SBATCH_COMMON[@]}" "${SBATCH_GPU[@]}" --output="$LOG_DIR/%x-%j.out" \
      "$REPO/scripts/slurm/run.sbatch" "$(realpath "$1")" "$2" "${3:--}" "${4:--}" "${5:--}"
    ;;
  array)
    [[ $# -eq 1 ]] || usage
    list="$(realpath "$1")"
    read_list "$list"
    [[ ${#RUNS[@]} -gt 0 ]] || { echo "error: no runs in $list" >&2; exit 2; }
    for line in "${RUNS[@]}"; do
      read -r -a run <<<"$line"
      [[ ${#run[@]} -ge 2 && ${#run[@]} -le 5 ]] ||
        { echo "error: $list: not STUDY OUT [PRECISION [VOXEL_UM [VESSELS]]]: $line" >&2; exit 2; }
      [[ "${run[0]}" == /* ]] || run[0]="$(dirname "$list")/${run[0]}"
      check_run "${run[0]}" "${run[2]:-}" "${run[3]:-}" "${run[4]:-}"
    done
    site_check ARRAY_PARALLEL
    site_sbatch_gpu
    sbatch "${SBATCH_COMMON[@]}" "${SBATCH_GPU[@]}" \
      --array="0-$((${#RUNS[@]} - 1))%$ARRAY_PARALLEL" --output="$LOG_DIR/%x-%A_%a.out" \
      "$REPO/scripts/slurm/array.sbatch" "$list"
    ;;
  *) usage ;;
esac
