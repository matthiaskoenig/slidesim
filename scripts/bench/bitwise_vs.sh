#!/usr/bin/env bash
# The check of a change which is not to change the numbers: this tree against the commit REV, on a
# lobule and on ring1, one process and one thread each, byte for byte.
#
# Builds `voxstrata` (release) of this tree, in its target directory (`cargo metadata`, so also
# CARGO_TARGET_DIR), and of REV, in a git worktree of its own, target/bitwise/worktrees/<REV>,
# with the target directory target/bitwise/target. The worktree is kept for the next check
# against REV, and made again where it is not a clean checkout of REV (an interrupted
# `git worktree add`, or a `cargo clean` which deleted it). Runs both on each study, shortened to
# END seconds with outputs at 0, END/2 and END, and compares:
# - result.zarr: every file, chunks and metadata, byte for byte;
# - summary.json without what depends on how it ran: the phases, the seconds of the cells, the
#   threads and the partition (one process here; a REV before it has none) (jq `del`), as JSON
#   values.
# Prints one line per study and part, `identical` or what differs, and exits 1 if anything does.
#
# With RTOL set, a part which differs is compared again by the example `compare_runs` of voxstrata
# (`simulation::compare`, built with this tree's binary) within that relative tolerance: each
# number of summary.json relative to the largest magnitude in the element of the outermost array
# on its path (in no array, in the subtree of its top-level key), each array of result.zarr to its
# largest magnitude, the integers, the structure and the mesh exactly (the same keys skipped). It
# prints `within RTOL (largest <x>)`, or the deviations and fails; a part compare_runs cannot read
# is an error. Unset, the parts must be identical byte for byte.
#
# Both binaries get VOXSTRATA_THREADS=1 (a REV before the threads ignores it). Every run goes
# through `run_sim` of scripts/lib/proc.sh: confined to the CPUs PROC_CPUS (0-9) at nice 10, with
# a wall-clock limit, and taken down with the script however it ends.
#
# Usage: scripts/bench/bitwise_vs.sh <rev>
#
# Settings (environment variables, defaults in brackets):
#   LOBULE      the lobule study [testdata/studies/lobules/spt_flow.study.json]
#   RING1       the ring1 study [testdata/studies/lobules/ring1_spt.study.json]
#   END         time.end of the runs (s) [120]
#   OUT         output folder of the runs [target/bitwise/<REV>]
#   LIMIT       wall-clock limit of each run, a `timeout` duration [30m]
#   PROC_CPUS   the CPUs of the runs and the builds, for taskset [0-9]
#   CARGO_BUILD_JOBS  the jobs of each build [the number of CPUs of PROC_CPUS]
#   PETSC_ENV   env.sh of the PETSc/libCEED install [deps/install/native-opt/env.sh]
#   RTOL        the relative tolerance of a part which differs [empty: byte for byte]
# shellcheck source=scripts/lib/proc.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib/proc.sh"
set -euo pipefail

if [[ $# != 1 ]]; then
    echo "usage: scripts/bench/bitwise_vs.sh <rev>" >&2
    exit 2
fi
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
rev=$(git -C "$ROOT" rev-parse --verify --quiet "$1^{commit}") ||
    { echo "not a commit: $1" >&2; exit 2; }
short=${rev:0:9}
LOBULE=$(realpath -m "${LOBULE:-$ROOT/testdata/studies/lobules/spt_flow.study.json}")
RING1=$(realpath -m "${RING1:-$ROOT/testdata/studies/lobules/ring1_spt.study.json}")
END=${END:-120}
OUT=$(realpath -m "${OUT:-$ROOT/target/bitwise/$short}")
LIMIT=${LIMIT:-30m}
RTOL=${RTOL:-}
PETSC_ENV=${PETSC_ENV:-$ROOT/deps/install/native-opt/env.sh}

# The number of CPUs of the taskset list `$1` (for example 0-4,6).
cpu_count() {
    local count=0 part
    for part in ${1//,/ }; do
        if [[ $part == *-* ]]; then
            count=$((count + ${part#*-} - ${part%-*} + 1))
        else
            count=$((count + 1))
        fi
    done
    echo "$count"
}
JOBS=${CARGO_BUILD_JOBS:-$(cpu_count "$PROC_CPUS")}

# shellcheck source=/dev/null
source "$PETSC_ENV"

# The binaries: this tree's, and REV's from its worktree.
(cd "$ROOT" && taskset -c "$PROC_CPUS" nice -n 10 cargo build --quiet --release --locked \
    -j "$JOBS" -p voxstrata --bin voxstrata ${RTOL:+--example compare_runs})
target=$(cd "$ROOT" && cargo metadata --format-version 1 --no-deps | jq -r .target_directory)
worktree=$ROOT/target/bitwise/worktrees/$short
# Forget worktrees whose folder is gone, then make this one again unless it is a clean checkout
# of REV.
git -C "$ROOT" worktree prune
if [[ ! -d $worktree ]] || [[ $(git -C "$worktree" rev-parse HEAD 2>/dev/null) != "$rev" ]] ||
    [[ -n $(git -C "$worktree" status --porcelain 2>&1) ]]; then
    git -C "$ROOT" worktree remove --force "$worktree" 2>/dev/null || rm -rf "$worktree"
    git -C "$ROOT" worktree prune
    git -C "$ROOT" worktree add --quiet --force --detach "$worktree" "$rev"
fi
(cd "$worktree" && CARGO_TARGET_DIR=$ROOT/target/bitwise/target taskset -c "$PROC_CPUS" \
    nice -n 10 cargo build --quiet --release --locked -j "$JOBS" -p voxstrata)
declare -A binary=(
    [new]=$target/release/voxstrata
    [old]=$ROOT/target/bitwise/target/release/voxstrata
)

# A path of the study `$1`: `$2` as it is if absolute, else from the folder of the study.
of_study() {
    if [[ $2 == /* ]]; then echo "$2"; else realpath -m "$(dirname "$1")/$2"; fi
}

# summary.json `$1` without the wall times and the threads.
results_of() {
    jq -S 'del(.phases, .threads, .partition, .cells.seconds)' "$1"
}

# The part `$2` of the old run against `$3` of the new one, which differ, within RTOL: prints
# `$1 within RTOL (largest <x>)`, or the deviations and fails.
within() {
    local report code=0
    report=$("$target/release/examples/compare_runs" "$2" "$3" --rtol "$RTOL") || code=$?
    case $code in
        0) echo "$1 within RTOL (largest ${report##* })" ;;
        1)
            echo "$1 differs beyond RTOL $RTOL:"
            echo "$report" | tail -20
            return 1
            ;;
        *)
            echo "$1: compare_runs failed (status $code), see its error above" >&2
            return 1
            ;;
    esac
}

status=0
mkdir -p "$OUT"
for name in lobule ring1; do
    source_study=$([[ $name == lobule ]] && echo "$LOBULE" || echo "$RING1")
    study=$OUT/$name.study.json
    scene=$(of_study "$source_study" "$(jq -r .scene "$source_study")")
    model=$(jq -r '.cells.model // empty' "$source_study")
    model=${model:+$(of_study "$source_study" "$model")}
    jq --arg scene "$scene" --arg model "$model" --argjson end "$END" '
        .scene = $scene | .time.end = $end | .time.outputs = [0, $end / 2, $end]
        | if $model != "" then .cells.model = $model else . end' "$source_study" >"$study"
    for side in old new; do
        dir=$OUT/${name}_$side
        rm -rf "$dir"
        mkdir -p "$dir"
        run_sim "$LIMIT" env VOXSTRATA_THREADS=1 "${binary[$side]}" run "$study" --out "$dir" \
            >"$dir/run.log" 2>&1 || {
            echo "$name: the run of $side failed (status $?, 124: over $LIMIT)" >&2
            tail -20 "$dir/run.log" >&2
            exit 1
        }
    done
    old=$OUT/${name}_old
    new=$OUT/${name}_new
    # The run information (run/zarr.json: when, on how many threads, how long) differs alike.
    if differs=$(diff -rq -x run "$old/result.zarr" "$new/result.zarr"); then
        files=$(find "$new/result.zarr" -type f | wc -l)
        echo "$name: result.zarr identical ($files files)"
    elif [[ -n $RTOL ]]; then
        within "$name: result.zarr" "$old/result.zarr" "$new/result.zarr" || status=1
    else
        echo "$name: result.zarr differs:"
        echo "$differs" | head -20
        status=1
    fi
    if diff -q <(results_of "$old/summary.json") <(results_of "$new/summary.json") >/dev/null
    then
        echo "$name: summary.json identical (without phases, threads, partition and seconds)"
    elif [[ -n $RTOL ]]; then
        within "$name: summary.json" "$old/summary.json" "$new/summary.json" || status=1
    else
        echo "$name: summary.json differs:"
        diff <(results_of "$old/summary.json") <(results_of "$new/summary.json") | head -20
        status=1
    fi
done
exit "$status"
