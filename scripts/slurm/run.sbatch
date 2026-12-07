#!/usr/bin/env bash
#SBATCH --job-name=slidesim-run
#SBATCH --nodes=1
#SBATCH --ntasks=1
# One voxel run of slidesim on one GPU (docs/slurm.md).
# Usage: run.sbatch STUDY OUT [PRECISION [VOXEL_UM]], or the same as the environment variables
# SLIDESIM_STUDY, SLIDESIM_OUT, SLIDESIM_PRECISION and SLIDESIM_VOXEL_UM; SLIDESIM_DEVICE
# (default cuda) is the run's --device.
# STUDY is a study/1 file of a voxels scene; OUT the output directory, a relative one under the
# site's RUNS_DIR; PRECISION single or double sets the study's voxel.precision, VOXEL_UM the
# scene's voxel edge in um (`-` or empty keeps the file's). Writes OUT/input/ (the study and scene
# that ran, derive_study.py), OUT/result.zarr and OUT/summary.json (slidesim), OUT/nvidia-smi.txt
# and OUT/gpu.csv (the card, and its memory and load every second), and at the end OUT/run.log,
# the job's log. A run into the OUT of an earlier one first removes all of these but the store,
# which slidesim replaces once the study passes its checks. Submit it with
# scripts/slurm/submit.sh run, which adds the site's partition, GRES, CPUs, memory and time.
set -euo pipefail

REPO="${SLIDESIM_REPO:-$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)}"
# shellcheck source=SCRIPTDIR/lib.sh
. "$REPO/scripts/slurm/lib.sh"
site_load "$REPO"

STUDY="${1:-${SLIDESIM_STUDY:-}}"
OUT="${2:-${SLIDESIM_OUT:-}}"
PRECISION="${3:-${SLIDESIM_PRECISION:-}}"
VOXEL_UM="${4:-${SLIDESIM_VOXEL_UM:-}}"
DEVICE="${SLIDESIM_DEVICE:-cuda}"
[[ -n "$STUDY" && -n "$OUT" ]] || {
  echo "usage: run.sbatch STUDY OUT [PRECISION [VOXEL_UM]]" >&2
  exit 2
}
check_run "$STUDY" "$PRECISION" "$VOXEL_UM"
[[ "$OUT" == /* ]] || OUT="$RUNS_DIR/$OUT"
[[ "$PRECISION" != - ]] || PRECISION=
[[ "$VOXEL_UM" != - ]] || VOXEL_UM=

site_modules
site_env
mkdir -p "$OUT"
# Nothing of an earlier run in OUT is reported as this one's: its summary, logs and input go.
rm -rf "$OUT/summary.json" "$OUT/run.log" "$OUT/gpu.csv" "$OUT/nvidia-smi.txt" "$OUT/input"

# The job's log (Slurm's StdOut of this job) copied beside the store when the job ends, however
# it ends.
# shellcheck disable=SC2329 # run by the trap below
copy_log() {
  local job="${SLURM_JOB_ID:-}" log
  # A task of an array by its array and task IDs: one task's own job ID is that of the whole
  # array, for which scontrol shows every task.
  [[ -z "${SLURM_ARRAY_JOB_ID:-}" ]] || job="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
  log="$(scontrol show job "$job" 2>/dev/null | sed -n 's/^ *StdOut=//p')" || true
  [[ -n "$log" && -f "$log" ]] || return 0
  # A failed copy must not fail a good run: the log stays where Slurm wrote it.
  cp "$log" "$OUT/run.log" || echo "warning: could not copy $log to $OUT/run.log" >&2
}
SAMPLER=
LOCAL_DIR=
# shellcheck disable=SC2329 # run by the trap below, and after the run
stop_sampler() {
  [[ -z "$SAMPLER" ]] || kill "$SAMPLER" 2>/dev/null || true
  SAMPLER=
}
# shellcheck disable=SC2329 # run by the trap below
drop_local() {
  [[ -z "$LOCAL_DIR" ]] || rm -rf "$LOCAL_DIR"
}
trap 'stop_sampler; drop_local; copy_log' EXIT

echo "slidesim run on $(hostname) at $(date -Is): job ${SLURM_JOB_ID:-none}," \
  "$(git -C "$REPO" rev-parse --short HEAD) of $REPO"
echo "study $STUDY, out $OUT, precision ${PRECISION:-of the study}," \
  "voxel ${VOXEL_UM:-of the scene} um, device $DEVICE"

derive=(python3 "$REPO/scripts/slurm/derive_study.py" "$STUDY" "$OUT/input")
[[ -z "$PRECISION" ]] || derive+=(--precision "$PRECISION")
[[ -z "$VOXEL_UM" ]] || derive+=(--voxel-um "$VOXEL_UM")
study="$("${derive[@]}")"

if [[ "$DEVICE" != cpu ]] && command -v nvidia-smi >/dev/null; then
  nvidia-smi | tee "$OUT/nvidia-smi.txt"
  # The card's memory and load every second while the run lasts (MiB and %).
  nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu \
    --format=csv,nounits -l 1 >"$OUT/gpu.csv" &
  SAMPLER=$!
fi

threads="${SLURM_CPUS_PER_TASK:-$(nproc)}"
echo "CPUs: $threads asked for, $(nproc) granted to the job"
# RUN_LOCAL=1: the run writes to the node's local disk ($TMPDIR, which Slurm may remove at the
# job's end) and its store is copied to OUT after it; a job killed at its time limit loses it.
target="$OUT"
if [[ "${RUN_LOCAL:-0}" == 1 ]]; then
  target="$(mktemp -d "${TMPDIR:-/tmp}/slidesim-run.XXXXXXXX")"
  LOCAL_DIR="$target"
  echo "the run writes to $target, then copies to $OUT"
fi
status=0
# The host's peak (Maximum resident set size) by GNU time where the node has it.
timer=()
[[ ! -x /usr/bin/time ]] || timer=(/usr/bin/time -v)
"${timer[@]}" "$SLIDESIM_BIN" run "$study" --out "$target" --device "$DEVICE" \
  --threads "$threads" || status=$?
stop_sampler
if [[ -n "$LOCAL_DIR" ]]; then
  start=$SECONDS
  rm -rf "$OUT/result.zarr"
  # The store and the summary, whatever the run left of them.
  for item in result.zarr summary.json; do
    [[ ! -e "$LOCAL_DIR/$item" ]] || cp -a "$LOCAL_DIR/$item" "$OUT/" || status=1
  done
  echo "copied the run from $LOCAL_DIR to $OUT in $((SECONDS - start)) s"
  rm -rf "$LOCAL_DIR"
  LOCAL_DIR=
fi

# The run's figures: the phases of summary.json and the card's most memory used.
[[ ! -f "$OUT/summary.json" ]] || python3 - "$OUT" <<'PY' || true
import csv, json, os, sys

out = sys.argv[1]
s = json.load(open(os.path.join(out, "summary.json")))
phases = ", ".join(f"{k} {v:.1f} s" for k, v in s["phases"].items())
residual = max(t["residual"] for t in s["transport"])
print(f"summary: {s['device']['used']} in {s['device']['precision']}, grid {s['grid']['dims']},")
print(f"  phases: {phases}; largest balance residual {residual:.3e}")
gpu = os.path.join(out, "gpu.csv")
if os.path.exists(gpu):
    with open(gpu) as f:
        rows = [r for r in csv.reader(f, skipinitialspace=True)][1:]
    used = [float(r[1]) for r in rows if len(r) > 2]
    if used:
        print(f"  the card's most memory used: {max(used):.0f} of {rows[0][2]} MiB (nvidia-smi)")
PY
echo "run exit $status at $(date -Is)"
exit "$status"
