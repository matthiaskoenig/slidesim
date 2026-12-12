#!/usr/bin/env bash
#SBATCH --job-name=voxstrata-run
#SBATCH --nodes=1
#SBATCH --ntasks=1
# One voxel run of voxstrata on one GPU (docs/slurm.md).
# Usage: run.sbatch STUDY OUT [PRECISION [VOXEL_UM [VESSELS]]], or the same as the environment
# variables VOXSTRATA_STUDY, VOXSTRATA_OUT, VOXSTRATA_PRECISION, VOXSTRATA_VOXEL_UM and
# VOXSTRATA_VESSELS; VOXSTRATA_DEVICE (default cuda) is the run's --device.
# STUDY is a study/1 file of a voxels scene; OUT the output directory, a relative one under the
# site's RUNS_DIR; PRECISION single or double sets the study's voxel.precision, VOXEL_UM the
# scene's voxel edge in um, VESSELS the directory of its vessel set, a relative one under the
# site's VESSELS_DIR (`-` or empty keeps the file's). Writes OUT/input/ (the study and scene
# that ran, derive_study.py), OUT/result.zarr and OUT/summary.json (voxstrata), OUT/nvidia-smi.txt
# and OUT/gpu.csv (the card, and its memory and load every second), and at the end OUT/run.log,
# the job's log. A run into the OUT of an earlier one first removes all of these but the store,
# which voxstrata replaces once the study passes its checks. Submit it with
# scripts/slurm/submit.sh run, which adds the site's partition, GRES, CPUs, memory and time.
set -euo pipefail

REPO="${VOXSTRATA_REPO:-$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)}"
# shellcheck source=SCRIPTDIR/lib.sh
. "$REPO/scripts/slurm/lib.sh"
site_load "$REPO"

STUDY="${1:-${VOXSTRATA_STUDY:-}}"
OUT="${2:-${VOXSTRATA_OUT:-}}"
PRECISION="${3:-${VOXSTRATA_PRECISION:-}}"
VOXEL_UM="${4:-${VOXSTRATA_VOXEL_UM:-}}"
VESSELS="${5:-${VOXSTRATA_VESSELS:-}}"
DEVICE="${VOXSTRATA_DEVICE:-cuda}"
[[ -n "$STUDY" && -n "$OUT" ]] || {
  echo "usage: run.sbatch STUDY OUT [PRECISION [VOXEL_UM [VESSELS]]]" >&2
  exit 2
}
check_run "$STUDY" "$PRECISION" "$VOXEL_UM" "$VESSELS"
[[ "$OUT" == /* ]] || OUT="$RUNS_DIR/$OUT"
[[ "$PRECISION" != - ]] || PRECISION=
[[ "$VOXEL_UM" != - ]] || VOXEL_UM=
if [[ "$VESSELS" =~ ^(-|)$ ]]; then VESSELS=; else VESSELS="$(vessels_dir "$VESSELS")"; fi

site_modules
site_env
# OUT is a run's directory: new, empty, or holding what a run leaves there. Anything else (`/`, a
# directory of one's own) is refused, since a run removes the earlier run's files from it.
if [[ -d "$OUT" && -n "$(ls -A "$OUT")" ]] &&
  ! [[ -e "$OUT/result.zarr" || -e "$OUT/summary.json" || -e "$OUT/run.log" || -e "$OUT/input" ]]; then
  echo "error: $OUT holds files but no run: give a new or a run's directory" >&2
  exit 2
fi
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
# shellcheck disable=SC2329 # run by the trap below, and after the run
stop_sampler() {
  [[ -z "$SAMPLER" ]] || kill "$SAMPLER" 2>/dev/null || true
  SAMPLER=
}
trap 'stop_sampler; copy_log' EXIT

echo "voxstrata run on $(hostname) at $(date -Is): job ${SLURM_JOB_ID:-none}," \
  "$(git -C "$REPO" rev-parse --short HEAD) of $REPO"
echo "study $STUDY, out $OUT, precision ${PRECISION:-of the study}," \
  "voxel ${VOXEL_UM:-of the scene} um, vessels ${VESSELS:-of the scene}, device $DEVICE"

derive=(python3 "$REPO/scripts/slurm/derive_study.py" "$STUDY" "$OUT/input")
[[ -z "$PRECISION" ]] || derive+=(--precision "$PRECISION")
[[ -z "$VOXEL_UM" ]] || derive+=(--voxel-um "$VOXEL_UM")
[[ -z "$VESSELS" ]] || derive+=(--vessels "$VESSELS")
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
status=0
# The host's peak (Maximum resident set size) by GNU time where the node has it.
timer=()
[[ ! -x /usr/bin/time ]] || timer=(/usr/bin/time -v)
${timer[@]+"${timer[@]}"} "$VOXSTRATA_BIN" run "$study" --out "$OUT" --device "$DEVICE" \
  --threads "$threads" || status=$?
stop_sampler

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
