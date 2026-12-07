#!/usr/bin/env bash
#SBATCH --job-name=slidesim-run
#SBATCH --nodes=1
#SBATCH --ntasks=1
# One voxel run of slidesim on one GPU (docs/slurm.md).
# Usage: run.sbatch STUDY OUT [PRECISION [VOXEL_UM]], or the same as the environment variables
# STUDY, OUT, PRECISION and VOXEL_UM; DEVICE (default cuda) is the run's --device.
# STUDY is a study/1 file of a voxels scene; OUT the output directory, a relative one under the
# site's RUNS_DIR; PRECISION single or double sets the study's voxel.precision, VOXEL_UM the
# scene's voxel edge in um (`-` or empty keeps the file's). Writes OUT/input/ (the study and scene
# that ran, derive_study.py), OUT/result.zarr and OUT/summary.json (slidesim), OUT/nvidia-smi.txt
# and OUT/gpu.csv (the card, and its memory and load every second), and at the end OUT/run.log,
# the job's log. Submit it with scripts/slurm/submit.sh run, which adds the site's partition,
# GRES, CPUs, memory and time.
set -euo pipefail

REPO="${SLIDESIM_REPO:-$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)}"
# shellcheck source=SCRIPTDIR/lib.sh
. "$REPO/scripts/slurm/lib.sh"
site_load "$REPO"

STUDY="${1:-${STUDY:-}}"
OUT="${2:-${OUT:-}}"
PRECISION="${3:-${PRECISION:-}}"
VOXEL_UM="${4:-${VOXEL_UM:-}}"
DEVICE="${DEVICE:-cuda}"
[[ -n "$STUDY" && -n "$OUT" ]] || {
  echo "usage: run.sbatch STUDY OUT [PRECISION [VOXEL_UM]]" >&2
  exit 2
}
[[ "$OUT" == /* ]] || OUT="$RUNS_DIR/$OUT"
[[ "$PRECISION" != - ]] || PRECISION=
[[ "$VOXEL_UM" != - ]] || VOXEL_UM=

site_modules
site_env
mkdir -p "$OUT"

# The job's log (Slurm's StdOut of this job) copied beside the store when the job ends, however
# it ends.
# shellcheck disable=SC2329 # run by the trap below
copy_log() {
  local job="${SLURM_JOB_ID:-}" log
  # A task of an array by its array and task IDs: one task's own job ID is that of the whole
  # array, for which scontrol shows every task.
  [[ -z "${SLURM_ARRAY_JOB_ID:-}" ]] || job="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
  log="$(scontrol show job "$job" 2>/dev/null | sed -n 's/^ *StdOut=//p')" || true
  [[ -z "$log" || ! -f "$log" ]] || cp "$log" "$OUT/run.log"
}
SAMPLER=
# shellcheck disable=SC2329 # run by the trap below, and after the run
stop_sampler() {
  [[ -z "$SAMPLER" ]] || kill "$SAMPLER" 2>/dev/null || true
  SAMPLER=
}
trap 'stop_sampler; copy_log' EXIT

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
status=0
/usr/bin/time -v "$SLIDESIM_BIN" run "$study" --out "$OUT" --device "$DEVICE" \
  --threads "$threads" || status=$?
stop_sampler

# The run's figures: the phases of summary.json and the card's most memory used.
python3 - "$OUT" <<'PY' || true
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
