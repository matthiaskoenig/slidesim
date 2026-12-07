#!/usr/bin/env bash
# Copies a finished run from the cluster to a directory of this machine (docs/slurm.md): the
# store result.zarr, summary.json, run.log, the GPU's log and the study that ran. rsync resumes
# an interrupted copy and skips what is there already, so it can be run again.
# Usage: scripts/slurm/fetch.sh HOST:RUN_DIR LOCAL_DIR [--no-store]
# HOST is an ssh host (an alias of ~/.ssh/config), RUN_DIR the run's output directory on the
# cluster; the run lands in LOCAL_DIR/<the run directory's name>. --no-store leaves out
# result.zarr: the summary and the logs only.
set -euo pipefail

usage() {
  sed -n '5p' "${BASH_SOURCE[0]}" | sed 's/^# //' >&2
  exit 2
}
[[ $# -eq 2 || $# -eq 3 ]] || usage
src="${1%/}"
dest="$2"
[[ "$src" == *:* ]] || usage
name="$(basename "${src#*:}")"
exclude=()
case "${3:-}" in
  "") ;;
  # The pattern is anchored at the top of the transfer, the run directory's parent.
  --no-store) exclude=(--exclude="/$name/result.zarr") ;;
  *) usage ;;
esac
mkdir -p "$dest"
rsync -a --partial --info=progress2 "${exclude[@]}" "$src" "$dest/"
echo "fetched into $dest/$name"
