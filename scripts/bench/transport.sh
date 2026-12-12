#!/usr/bin/env bash
# Transport benchmark: a study (by default the baseline study of milestone 2 on the real field,
# testdata/studies/m2_real_slide/baseline.study.json) at REFINEMENTS refinements, on each process
# count of NPS, with PETSc's -log_view. Prints per run:
# - the steps (TSStep events of -log_view), the transport phase of summary.json, its seconds per
#   step, and the other phases;
# - the KSPSetUp events of -log_view (the setups of the smoothers, where their eigenvalue
#   estimates run): their count, time and share of the transport;
# - per field, the builds of its multigrid preconditioner by their reason (summary.json), the
#   eigenvalue estimates of its Chebyshev smoothers (one line of
#   `-<field>_mg_levels_<l>_esteig_ksp_converged_reason` each), and the Newton and Krylov
#   iterations of its solves;
# - for a study with cells (the driven coupling), the work of the solver per pass number and per
#   split step: the passes of that number, and per linked field the builds by reason, the
#   restores which put a multigrid back, the restarts of BDF2, the steps, and the Newton and
#   Krylov iterations (`driven_run --pass-counters`, not a contract).
#
# Input of the default study: the scene of the end to end run of milestone 2 on the real slide,
# E2E/scene/scene.json. Without it, make it first (slides and slideviz required, see the script):
#   SLIDEVIZ_DATA=<slides> STEPS=scene scripts/e2e/m2_real_slide.sh
#
# Every voxstrata run goes through `run_sim` of scripts/lib/proc.sh: confined to the CPUs PROC_CPUS
# (0-9) at nice 10, with a wall-clock limit, and taken down with the script however it ends.
#
# Settings (environment variables, defaults in brackets):
#   E2E            output folder of scripts/e2e/m2_real_slide.sh [target/e2e/m2_real_slide]
#   STUDY          the study, for example testdata/studies/lobules/spt_intermediate.study.json
#                  (its scene and cell model found from its folder) [the baseline of milestone 2
#                  on E2E/scene/scene.json]
#   END            time.end of the runs (s), with outputs at 0 and END only [that of the study]
#   OUT            output folder of the runs [E2E/bench/transport]
#   NAME           the name of the runs in OUT [baseline_r<REFINEMENTS>_<fixed|adaptive>, or
#                  <study name>_r<REFINEMENTS>_<fixed|adaptive> with STUDY]
#   NPS            process counts, at most 4 each [1 4]
#   REFINEMENTS    mesh refinements [1; with STUDY, its mesh.refinements]
#   ADAPTIVE       1 for adaptive steps, 0 for fixed steps (time.adaptive) [0; with STUDY, its
#                  time.adaptive]
#   LIMIT          wall-clock limit of each run, a `timeout` duration [1h]
#   PROC_CPUS      the CPUs of the runs and the build, for taskset [0-9]
#   MPIEXEC_FLAGS  extra mpiexec flags, e.g. --oversubscribe []
#   PETSC_ARGS     extra PETSc options of the runs, e.g. "-S_pc_use_amat false" []
#   PETSC_ENV      env.sh of the PETSc/libCEED install [deps/install/native-opt/env.sh]
#   VOXSTRATA       the voxstrata binary, e.g. of an earlier commit, run as `voxstrata run`
#                  (without the counters per pass) [unset: DRIVEN_RUN]
#   DRIVEN_RUN     the driven_run binary, `voxstrata run` with the counters per pass
#                  [target/release/examples/driven_run, built by the script]
# shellcheck source=scripts/lib/proc.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib/proc.sh"
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
E2E=$(realpath -m "${E2E:-$ROOT/target/e2e/m2_real_slide}")
STUDY=${STUDY:+$(realpath -m "$STUDY")}
END=${END:-}
OUT=$(realpath -m "${OUT:-$E2E/bench/transport}")
NPS=${NPS:-1 4}
LIMIT=${LIMIT:-1h}
REFINEMENTS=${REFINEMENTS:-}
ADAPTIVE=${ADAPTIVE:-}
MPIEXEC_FLAGS=${MPIEXEC_FLAGS:-}
PETSC_ARGS=${PETSC_ARGS:-}
PETSC_ENV=${PETSC_ENV:-$ROOT/deps/install/native-opt/env.sh}
VOXSTRATA=${VOXSTRATA:-}
DRIVEN_RUN=${DRIVEN_RUN:-}

# A path of the study: as it is if absolute, else from the folder of the study.
of_study() {
    if [[ $1 == /* ]]; then echo "$1"; else realpath -m "$(dirname "$STUDY")/$1"; fi
}
if [[ -n $STUDY ]]; then
    source_study=$STUDY
    scene=$(of_study "$(jq -r .scene "$STUDY")")
    model=$(jq -r '.cells.model // empty' "$STUDY")
    model=${model:+$(of_study "$model")}
    # The study's own refinements and steps, unless set.
    REFINEMENTS=${REFINEMENTS:-$(jq -r '.mesh.refinements // 0' "$STUDY")}
    ADAPTIVE=${ADAPTIVE:-$(jq -r 'if .time.adaptive then 1 else 0 end' "$STUDY")}
    name=$(basename "$STUDY" .study.json)
else
    source_study=$ROOT/testdata/studies/m2_real_slide/baseline.study.json
    scene=$E2E/scene/scene.json
    model=
    REFINEMENTS=${REFINEMENTS:-1}
    ADAPTIVE=${ADAPTIVE:-0}
    name=baseline
fi
NAME=${NAME:-${name}_r${REFINEMENTS}_$([[ $ADAPTIVE == 1 ]] && echo adaptive || echo fixed)}
if [[ ! -f $scene ]]; then
    echo "no scene $scene" >&2
    if [[ -z $STUDY ]]; then
        echo "make it with" >&2
        echo "  SLIDEVIZ_DATA=<slides> STEPS=scene $ROOT/scripts/e2e/m2_real_slide.sh" >&2
    fi
    exit 1
fi
# shellcheck source=/dev/null
source "$PETSC_ENV"
if [[ -z $VOXSTRATA && -z $DRIVEN_RUN ]]; then
    (cd "$ROOT" && taskset -c "$PROC_CPUS" nice -n 10 cargo build --quiet --release \
        -j "${CARGO_BUILD_JOBS:-10}" -p voxstrata --example driven_run)
    DRIVEN_RUN=$ROOT/target/release/examples/driven_run
fi

mkdir -p "$OUT"
adaptive=$([[ $ADAPTIVE == 1 ]] && echo true || echo false)
study=$OUT/$NAME.study.json
jq --arg scene "$scene" --arg model "$model" --argjson level "$REFINEMENTS" \
    --argjson adaptive "$adaptive" --arg end "$END" '
    .scene = $scene | .mesh.refinements = $level | .time.adaptive = $adaptive
    | if $model != "" then .cells.model = $model else . end
    | if $end != "" then .time.end = ($end | tonumber) | .time.outputs = [0, .time.end]
      else . end' "$source_study" >"$study"

# The eigenvalue estimates of the smoothers of every level but the coarse one, per field.
fields=$(jq -r '.fields[].id' "$study")
estimates=()
for id in $fields; do
    for ((level = 1; level <= REFINEMENTS; level++)); do
        estimates+=("-${id}_mg_levels_${level}_esteig_ksp_converged_reason")
    done
done

for np in $NPS; do
    dir=$OUT/${NAME}_np$np
    mkdir -p "$dir"
    counters=$dir/pass_counters.json
    rm -f "$counters"
    if [[ -n $VOXSTRATA ]]; then
        cmd=("$VOXSTRATA" run "$study" --out "$dir")
    else
        cmd=("$DRIVEN_RUN" --pass-counters "$counters" "$study" --out "$dir")
    fi
    # shellcheck disable=SC2086 # MPIEXEC_FLAGS and PETSC_ARGS are lists of flags
    run_sim "$LIMIT" mpiexec -n "$np" --bind-to none $MPIEXEC_FLAGS "${cmd[@]}" -- \
        -log_view ":$dir/log_view.txt" "${estimates[@]}" $PETSC_ARGS \
        >"$dir/run.log" 2>&1 || {
        echo "run np$np failed (status $?, 124: over $LIMIT)" >&2
        tail -20 "$dir/run.log" >&2
        exit 1
    }
    echo "== $NAME on $np processes (load average $(cut -d' ' -f1-3 /proc/loadavg))"
    printf '%-9s %6s %12s %12s %9s %9s %9s\n' processes steps transport_s s_per_step setup_s \
        pressure_s output_s
    steps=$(awk '$1 == "TSStep" { n += $2 } END { print n + 0 }' "$dir/log_view.txt")
    jq -r --arg np "$np" --argjson steps "$steps" '.phases as $p
        | [$np, $steps, $p.transport, $p.transport / $steps, $p.setup, $p.pressure, $p.output]
        | "\(.[0]) \(.[1]) \(.[2]) \(.[3]) \(.[4]) \(.[5]) \(.[6])"' "$dir/summary.json" |
        awk '{ printf "%-9s %6d %12.2f %12.4f %9.2f %9.2f %9.2f\n", $1, $2, $3, $4, $5, $6, $7 }'

    # KSPSetUp: the events, the largest time of a process, and its share of the transport.
    transport=$(jq .phases.transport "$dir/summary.json")
    awk -v transport="$transport" '$1 == "KSPSetUp" {
        printf "KSPSetUp: %d events, %.3f s, %.1f %% of the transport\n", $2, $4,
            100 * $4 / transport }' "$dir/log_view.txt"

    printf '%-10s %8s %13s %15s %6s %10s %8s %8s\n' field initial out_of_range repeated_shift \
        sink estimates newton krylov
    for id in $fields; do
        n_est=$(grep -c "Linear ${id}_mg_levels_[0-9]*_esteig_ solve" "$dir/run.log" || true)
        iterations="- -"
        if [[ -f $counters ]]; then
            iterations=$(jq -r --arg id "$id" \
                '.total[$id] // empty | "\(.nonlinear_iterations) \(.linear_iterations)"' \
                "$counters")
        fi
        jq -r --arg id "$id" --arg est "$n_est" --arg it "${iterations:-- -}" '
            .fields[$id].preconditioner_builds as $b
            | "\($id) \($b.initial) \($b.out_of_range) \($b.repeated_shift) \($b.sink) \($est)"
              + " \($it)"' "$dir/summary.json" |
            awk '{ printf "%-10s %8s %13s %15s %6s %10s %8s %8s\n", $1, $2, $3, $4, $5, $6, $7,
                $8 }'
    done

    if [[ -f $counters && $(jq '. != null' "$counters") == true ]]; then
        echo "per pass, over $(jq .split_steps "$counters") split steps; per linked field the" \
            "builds (initial/out_of_range/repeated_shift/sink), restores, restarts, steps," \
            "newton, krylov:"
        jq -r '.passes | to_entries[] | .key as $k | .value
            | "pass \($k + 1): \(.count) passes" + (.fields | to_entries | map(.key as $id
              | .value | "; \($id) \(.initial)/\(.out_of_range)/\(.repeated_shift)/\(.sink)"
                + " \(.restores) \(.restarts) \(.steps) \(.nonlinear_iterations)"
                + " \(.linear_iterations)") | join(""))' "$counters"
        jq -r '.split_steps as $n | def per: . / $n * 100 | round / 100;
            "per split step" + (.total | to_entries | map(.key as $id | .value
              | "; \($id) builds \(.initial + .out_of_range + .repeated_shift + .sink | per),"
                + " restores \(.restores | per), restarts \(.restarts | per),"
                + " steps \(.steps | per)") | join(""))' "$counters"
    fi
done
echo "logs: $OUT"
