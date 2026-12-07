#!/usr/bin/env bash
# Copies a finished run from the cluster to a directory of this machine (docs/slurm.md): the
# store result.zarr, summary.json, run.log, the GPU's log and the study that ran. rsync resumes
# an interrupted copy and skips what is there already, so it can be run again.
# Usage: scripts/slurm/fetch.sh HOST:RUN_DIR LOCAL_DIR [--no-store] [--delete]
# HOST is an ssh host (an alias of ~/.ssh/config), RUN_DIR the run's output directory on the
# cluster; the run lands in LOCAL_DIR/<the run directory's name>. --no-store leaves out
# result.zarr: the summary and the logs only. A fetch again adds and updates files but keeps
# local ones the cluster no longer has (the chunks of an earlier run into the same directory, for
# one); --delete removes them, so the local copy is the cluster's.
set -euo pipefail

usage() {
  sed -n '5p' "${BASH_SOURCE[0]}" | sed 's/^# //' >&2
  exit 2
}
[[ $# -ge 2 ]] || usage
src="$1"
dest="$2"
shift 2
[[ "$src" == *:?* ]] || usage
# The run directory itself, not its content: no trailing slashes.
while [[ "$src" == */ && "${src#*:}" != / ]]; do src="${src%/}"; done
name="$(basename "${src#*:}")"
options=(-a --partial)
for arg in "$@"; do
  case "$arg" in
    # The pattern is anchored at the top of the transfer, the run directory's parent.
    --no-store) options+=(--exclude="/$name/result.zarr") ;;
    --delete) options+=(--delete) ;;
    *) usage ;;
  esac
done
# The progress of the whole transfer where rsync has it (3.1 and later), else per file.
version="$(rsync --version | sed -n '1s/^rsync *version v\{0,1\}\([0-9]*\)\.\([0-9]*\).*/\1 \2/p')"
read -r major minor <<<"${version:-0 0}"
if ((major > 3 || (major == 3 && minor >= 1))); then
  options+=(--info=progress2)
else
  options+=(--progress)
fi
mkdir -p "$dest"
rsync "${options[@]}" "$src" "$dest/"
echo "fetched into $dest/$name"
