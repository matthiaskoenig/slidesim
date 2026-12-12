#!/usr/bin/env bash
# Split-step study of the driven coupling in the three regimes of uptake: the SPT examples
# testdata/studies/lobules/spt_capacity.study.json, spt_intermediate.study.json and
# spt_flow.study.json (f_metabolism 1, 10 and 100) on the batched path, at several split steps
# and budgets of passes, each against a reference of the driven coupling at a small split step
# and transport step with converged passes. The results are in
# docs/results/2026-11-driven-coupling.md (milestone 4's study of the Strang splitting, with an
# earlier version of this script, in docs/results/2026-11-m4-split-step.md; the runs of the
# Strang splitting of the results page were made with this script at 3d766f3, its STRANG).
#
# The setups (those of milestone 4, one process each, the transport step min(DT_MAX, split
# step)):
# - lobule: the study as it is (its mesh, one refinement), shortened to END;
# - coarse: the same study on a coarser mesh of the lobule (the scene's wall and interior sizes
#   COARSE_SIZE, COARSE_REFINEMENTS refinements), so that its cells are fewer and the run long
#   enough for the necrosis of the capacity-limited regime, END_COARSE;
# - lobules7: the same study on the 7 lobules of testdata/studies/lobules/ring1.scene.json (one
#   refinement), shortened to END7: the first minutes, while the substrate front enters, are the
#   worst case of the coupling there (milestone 4).
#
# The runs, per setup and regime (names <setup>_<regime>_...):
# - _s<split>_b<budget>: the driven coupling at each split step of SPLITS with each budget of
#   BUDGETS: a number N runs at most N passes per split step (and up to the safe passes of the
#   library where the remainder would take more than an element holds), `conv` passes until the
#   fixed point, up to CONVERGED;
# - _ref: the reference, the driven coupling at the split step REF_SPLIT, transport step REF_DT,
#   budget `conv`;
# - _extract (lobule only): the reference's settings over EXTRACT_END with outputs every
#   EXTRACT_EVERY, for the extraction ratio of the lobule while the cells fill (short intervals,
#   over which the clearance of the cells changes little);
# The output intervals are multiples of every split step: the split steps of a run are equal
# steps from one output to the next, so another interval would shorten them.
# The binary is the example driven_run (`voxstrata run` with the limits of the passes set,
# never a setting of a study). The cells write SIM_Vmax in addition, for the clearance of each
# cell (scripts/bench/split_step.py).
#
# Every run goes through `run_sim` of scripts/lib/proc.sh: confined to the CPUs PROC_CPUS (0-9)
# at nice 10, with a wall-clock limit, one run at a time, and taken down with the script however
# it ends.
#
# Prints per run the phases of summary.json (s), the passes, the wall time and the load average
# before and after (uptime), then per setup and regime the comparison of
# scripts/bench/split_step.py. The run folders keep summary.json, the field and cell outputs,
# run.log and wall.txt (the wall time and the loads).
#
# Settings (environment variables, defaults in brackets):
#   STUDIES             the setups to run: lobule, coarse, lobules7 [lobule coarse]
#   REGIMES             the regimes: capacity, intermediate, flow [capacity intermediate flow]
#   SPLITS              split steps (s) [120 60 30]
#   BUDGETS             budgets of passes: numbers and conv [1 2 3 conv]
#   CONVERGED           the most passes of the budget conv [100]
#   REF_SPLIT           split step of the reference (s) [5]
#   REF_DT              transport step of the reference (s) [2]
#   DT_MAX              largest transport step (s): time.dt = min(DT_MAX, split step) [10]
#   END, EVERY          simulated time and output interval of lobule (s) [3600, 600]
#   END_COARSE, EVERY_COARSE  the same of coarse (s) [14400, 1800]
#   END7, EVERY7        the same of lobules7 (s) [1200, 240]
#   EXTRACT_END, EXTRACT_EVERY  the same of the run _extract (s) [600, 30]; EXTRACT_END 0: none
#   COARSE_SIZE         wall and interior size of the coarse mesh (um) [15 60]
#   COARSE_REFINEMENTS  refinements of the coarse mesh [0]
#   LIMIT               wall-clock limit of each run, a `timeout` duration [20m]
#   OUT                 output folder of the runs [target/bench/split_step]
#   REF_RUN             0: no reference runs, those in OUT are used [1]
#   SKIP_DONE           1: runs whose summary.json is in OUT are not run again [0]
#   COMPARE             1: only the comparison of the runs in OUT, no runs [0]
#   PROC_CPUS           the CPUs of the runs and the build, for taskset [0-9]
#   PETSC_ENV           env.sh of the PETSc/libCEED install [deps/install/native-opt/env.sh]
#   DRIVEN_RUN          the driven_run binary [target/release/examples/driven_run, built]
# shellcheck source=scripts/lib/proc.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib/proc.sh"
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
STUDIES=${STUDIES:-lobule coarse}
REGIMES=${REGIMES:-capacity intermediate flow}
SPLITS=${SPLITS:-120 60 30}
BUDGETS=${BUDGETS:-1 2 3 conv}
CONVERGED=${CONVERGED:-100}
REF_SPLIT=${REF_SPLIT:-5}
REF_DT=${REF_DT:-2}
DT_MAX=${DT_MAX:-10}
END=${END:-3600}
EVERY=${EVERY:-600}
END_COARSE=${END_COARSE:-14400}
EVERY_COARSE=${EVERY_COARSE:-1800}
END7=${END7:-1200}
EVERY7=${EVERY7:-240}
EXTRACT_END=${EXTRACT_END:-600}
EXTRACT_EVERY=${EXTRACT_EVERY:-30}
COARSE_SIZE=${COARSE_SIZE:-15 60}
COARSE_REFINEMENTS=${COARSE_REFINEMENTS:-0}
LIMIT=${LIMIT:-20m}
OUT=$(realpath -m "${OUT:-$ROOT/target/bench/split_step}")
REF_RUN=${REF_RUN:-1}
SKIP_DONE=${SKIP_DONE:-0}
COMPARE=${COMPARE:-0}
PETSC_ENV=${PETSC_ENV:-$ROOT/deps/install/native-opt/env.sh}
DRIVEN_RUN=${DRIVEN_RUN:-}

lobules=$ROOT/testdata/studies/lobules
model=$ROOT/testdata/models/spt_liver_cell.xml
mkdir -p "$OUT"
read -r wall_um interior_um <<<"$COARSE_SIZE"
jq --argjson wall "$wall_um" --argjson interior "$interior_um" \
    '.mesh.size.wall_um = $wall | .mesh.size.interior_um = $interior' \
    "$lobules/scene.json" >"$OUT/coarse.scene.json"

# setting <setup>: the scene, simulated time, output interval and refinements of a setup
# (refinements "keep": those of the study file).
setting() {
    case $1 in
    lobule) echo "$lobules/scene.json $END $EVERY keep" ;;
    extract) echo "$lobules/scene.json $EXTRACT_END $EXTRACT_EVERY keep" ;;
    coarse) echo "$OUT/coarse.scene.json $END_COARSE $EVERY_COARSE $COARSE_REFINEMENTS" ;;
    lobules7) echo "$lobules/ring1.scene.json $END7 $EVERY7 keep" ;;
    *)
        echo "unknown setup $1 (lobule, coarse, lobules7)" >&2
        exit 1
        ;;
    esac
}

# limits <budget>: the options of driven_run for a budget of passes.
limits() {
    case $1 in
    conv) echo "--max-passes $CONVERGED --safe-passes $CONVERGED" ;;
    *) echo "--max-passes $1" ;;
    esac
}

# run <setup> <regime> <name> <split> <dt> <budget>: one run into OUT/<name>, a line of the
# table.
run() {
    local scene end every level dir=$OUT/$3 path=$OUT/$3.study.json
    read -r scene end every level < <(setting "$1")
    if [[ $SKIP_DONE == 1 && -f $dir/summary.json && -f $dir/wall.txt ]]; then
        return
    fi
    jq --arg scene "$scene" --arg model "$model" --argjson split "$4" --argjson dt "$5" \
        --argjson end "$end" --argjson every "$every" --arg level "$level" --arg budget "$6" \
        '.scene = $scene | .cells.model = $model | .cells.split_step = $split | .time.dt = $dt
         | .time.end = $end | .time.outputs = [range(0; $end + 1; $every)]
         | if (.time.outputs | last) != $end then .time.outputs += [$end] else . end
         | if $level == "keep" then . else .mesh.refinements = ($level | tonumber) end
         | .cells.outputs += ["SIM_Vmax"]' \
        "$lobules/spt_$2.study.json" >"$path"
    rm -rf "$dir"
    mkdir -p "$dir"
    echo "$6" >"$dir/budget.txt"
    local load0 load1 start wall
    load0=$(uptime | sed 's/.*load average: //; s/,.*//')
    start=$(date +%s.%N)
    # shellcheck disable=SC2046 # the options of the limits
    run_sim "$LIMIT" mpiexec -n 1 --bind-to none "$DRIVEN_RUN" $(limits "$6") "$path" \
        --out "$dir" >"$dir/run.log" 2>&1 ||
        { echo "run $3 failed (status $?, 124: over $LIMIT)" >&2; tail -5 "$dir/run.log" >&2; return 0; }
    wall=$(echo "$(date +%s.%N) - $start" | bc)
    load1=$(uptime | sed 's/.*load average: //; s/,.*//')
    echo "$wall $load0 $load1" >"$dir/wall.txt"
    jq -r '[.phases.setup, .phases.transport, .phases.exchange, .phases.cells, .phases.output,
            .cells.passes.total, .cells.passes.max, .cells.halvings, .cells.guarded,
            .cells.unconverged] | map(tostring) | join(" ")' "$dir/summary.json" |
        awk -v run="$3" -v sp="$4" -v dt="$5" -v b="$6" -v wall="$wall" -v l0="$load0" \
            -v l1="$load1" '{
            printf "%-28s %5s %3s %4s %6.1f %9.1f %8.1f %7.1f %6.1f %6d %3d %3d %3d %3d %7.1f %6s %6s\n",
                run, sp, dt, b, $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, wall, l0, l1 }'
}

if [[ $COMPARE != 1 ]]; then
    # shellcheck source=/dev/null
    source "$PETSC_ENV"
    if [[ -z $DRIVEN_RUN ]]; then
        (cd "$ROOT" && taskset -c "$PROC_CPUS" nice -n 10 cargo build --quiet --release -j 10 \
            -p voxstrata --example driven_run)
        DRIVEN_RUN=$ROOT/target/release/examples/driven_run
    fi
    printf '%-28s %5s %3s %4s %6s %9s %8s %7s %6s %6s %3s %3s %3s %3s %7s %6s %6s\n' run split \
        dt bud setup transport exchange cells output passes max hlv grd unc wall_s load0 load1
    for study in $STUDIES; do
        setting "$study" >/dev/null
        for regime in $REGIMES; do
            for split in $SPLITS; do
                for budget in $BUDGETS; do
                    run "$study" "$regime" "${study}_${regime}_s${split}_b$budget" "$split" \
                        "$((split < DT_MAX ? split : DT_MAX))" "$budget"
                done
            done
            [[ $REF_RUN == 0 ]] ||
                run "$study" "$regime" "${study}_${regime}_ref" "$REF_SPLIT" "$REF_DT" conv
            if [[ $study == lobule && $EXTRACT_END != 0 ]]; then
                run extract "$regime" "${study}_${regime}_extract" "$REF_SPLIT" "$REF_DT" conv
            fi
        done
    done
fi

for study in $STUDIES; do
    for regime in $REGIMES; do
        echo
        echo "## $study, $regime"
        echo
        runs=()
        for split in $SPLITS; do
            for budget in $BUDGETS; do
                runs+=("$OUT/${study}_${regime}_s${split}_b$budget")
            done
        done
        python3 "$ROOT/scripts/bench/split_step.py" "$OUT/${study}_${regime}_ref" "${runs[@]}"
        if [[ -f $OUT/${study}_${regime}_extract/summary.json ]]; then
            python3 "$ROOT/scripts/bench/split_step.py" --extraction "$OUT/${study}_${regime}_extract"
        fi
    done
done
echo "runs: $OUT"
