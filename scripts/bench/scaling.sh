#!/usr/bin/env bash
# The scaling study: a study on every combination of processes (ranks) and threads within the
# cores, each process bound to CPUs of its own, with the stepping time (transport, exchange and
# cells), the whole run and every phase of summary.json.
#
# Usage:
#   scripts/bench/scaling.sh --study <file> [--end <s>] --ranks 1,2,4 --threads 1,2,5
#       --max-cores N [--mpi openmpi|mpich] [--cpus <list>] [--repeats R] [--max-load L]
#       [--max-wait <s>] [--limit <duration>] [--dry-run] --out <dir> [-- <PETSc options>]
#
#   --study     the study; its scene and cell model are found from its folder
#   --end       time.end of the runs (s), with outputs at 0 and END [that of the study]
#   --ranks     the process counts, comma-separated
#   --threads   the threads per process (`slidesim run --threads`), comma-separated
#   --max-cores the cores a run may use: a combination of ranks x threads over it is refused
#   --mpi       the mpiexec: openmpi (`--bind-to none`) or mpich (`-bind-to none`) [openmpi]
#   --cpus      the CPUs of the study, for taskset [the CPUs this script may run on]
#   --repeats   runs per combination, of which the least stepping time counts [3]
#   --max-load  discard a run whose 1-minute load average at its end (its own processes
#               included) is above L, and run it again (at most 3 times as often as R); wait
#               before each run until the load is at most L minus the run's ranks x threads,
#               polling every 30 s for at most --max-wait seconds [no limit]
#   --max-wait  [14400]
#   --limit     wall-clock limit of each run, a `timeout` duration [2h]
#   --dry-run   print the CPUs and the command of each combination, run nothing
#   --out       the folder of the runs (<out>/r<ranks>_t<threads>/run<k>), scaling.csv and
#               scaling.md
#   after --     PETSc options of every run (beside the script's -log_view)
#
# The binding: mpiexec binds nothing (`--bind-to none`) and each process binds itself before it
# starts slidesim (`taskset -cp` on its own PID, by its rank: OMPI_COMM_WORLD_RANK of Open MPI,
# PMI_RANK of MPICH), so it works alike with either MPI. The physical cores of --cpus are taken in
# the order of their first CPU (`lscpu -p=CPU,CORE,SOCKET`). If ranks x threads fits the cores,
# process i gets one hardware thread of each of the cores i*threads .. (i+1)*threads - 1, so no
# two threads of the run share a core; otherwise each process gets whole cores of its own, as
# few as hold its threads, and of them the first hardware thread of each core before the second
# (the hyperthreads). A combination which does not give each process cores of its own is
# refused. The threads of a process are not bound one by one: they share its CPUs, one CPU per
# thread. Each process writes the CPUs it got to cpus.<rank> in its run folder.
#
# scaling.csv: one row per run, discarded ones too (status), with the CPUs of each process, the
# 1-minute load average at the start and the end, the wall time of the whole run (s, mpiexec
# included), the stepping time (transport + exchange + cells), every phase of summary.json, and
# the counters of the run: the split steps and passes of the driven coupling, the steps of the
# cells, and from PETSc's -log_view the time steps (TSStep), the linear solves (KSPSolve), the
# products with a matrix (MatMult) and the flops of all processes.
# scaling.md: per combination the least stepping time of its kept runs, its speedup and parallel
# efficiency against 1 x 1 (or the combination of the fewest cores), the whole run and the
# phases of that run, the load range of the kept runs, and whether its result.zarr and
# summary.json (without the times, threads and partition) are the same bits as those of the
# fewest threads at its process count; then the refused combinations.
#
# Every run goes through `run_sim` of scripts/lib/proc.sh: confined to --cpus at nice 10, with a
# wall-clock limit, and taken down with the script however it ends.
#
# Environment: SLIDESIM (the binary [target/release/slidesim, built by the script]), MPIEXEC
# [mpiexec], MPIEXEC_FLAGS (more flags of mpiexec, e.g. --oversubscribe), PETSC_ENV (env.sh of
# the PETSc install, sourced if set [deps/install/native-opt/env.sh]), CARGO_BUILD_JOBS,
# SCALING_TOPOLOGY (a file in the format of `lscpu -p=CPU,CORE,SOCKET`, in place of lscpu).
# shellcheck source=scripts/lib/proc.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib/proc.sh"
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PHASES=(setup pressure transport exchange cells output)

usage() {
    sed -n '/^# Usage:/,/^#   after --/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
    [[ -n ${1:-} ]] && echo "usage: $1" >&2
    exit 2
}

study='' end='' ranks='' threads='' max_cores='' cpus='' max_load='' out=''
mpi=openmpi repeats=3 max_wait=14400 limit=2h dry=0
petsc_args=()
while (($#)); do
    case $1 in
    --study | --end | --ranks | --threads | --max-cores | --mpi | --cpus | --repeats | \
        --max-load | --max-wait | --limit | --out)
        (($# >= 2)) || usage "$1 needs a value"
        name=${1#--}
        printf -v "${name//-/_}" '%s' "$2"
        shift 2
        ;;
    --dry-run)
        dry=1
        shift
        ;;
    --)
        shift
        petsc_args=("$@")
        break
        ;;
    *) usage "unknown argument $1" ;;
    esac
done
[[ -n $study && -n $ranks && -n $threads && -n $max_cores && -n $out ]] ||
    usage "--study, --ranks, --threads, --max-cores and --out are required"
[[ $mpi == openmpi || $mpi == mpich ]] || usage "--mpi is openmpi or mpich, not $mpi"
for n in ${ranks//,/ } ${threads//,/ } $max_cores $repeats; do
    [[ $n =~ ^[1-9][0-9]*$ ]] || usage "not a positive count: $n"
done
study=$(realpath -m "$study")
out=$(realpath -m "$out")
MPIEXEC=${MPIEXEC:-mpiexec}
MPIEXEC_FLAGS=${MPIEXEC_FLAGS:-}
bind_none=$([[ $mpi == openmpi ]] && echo --bind-to || echo -bind-to)

# A CPU list (`0-2,5`) as its CPUs, one per line.
cpu_list() {
    tr ',' '\n' <<<"$1" |
        awk -F- 'NF { lo = $1 + 0; hi = $2 == "" ? lo : $2 + 0
                      for (c = lo; c <= hi; c++) print c }'
}
[[ -n $cpus ]] || cpus=$(awk '/^Cpus_allowed_list/ { print $2 }' /proc/self/status)

# The physical cores of --cpus, in the order of their first CPU: cores[i] holds its CPUs.
declare -A core_of=()
while IFS=, read -r cpu core socket; do
    [[ $cpu == \#* || -z $cpu ]] && continue
    core_of[$cpu]=$socket:$core
done < <(if [[ -n ${SCALING_TOPOLOGY:-} ]]; then cat "$SCALING_TOPOLOGY"; else
    lscpu -p=CPU,CORE,SOCKET; fi)
cores=()
declare -A index_of=()
while read -r cpu; do
    key=${core_of[$cpu]:-}
    [[ -n $key ]] || { echo "CPU $cpu is not in the topology" >&2; exit 2; }
    if [[ -z ${index_of[$key]:-} ]]; then
        index_of[$key]=${#cores[@]}
        cores+=("$cpu")
    else
        i=${index_of[$key]}
        cores[i]+=" $cpu"
    fi
done < <(cpu_list "$cpus" | sort -n)
n_cpus=$(cpu_list "$cpus" | wc -l)

# binding <ranks> <threads>: the CPUs of each process, comma-separated, the processes separated
# by spaces; or why not, and status 1.
binding() {
    local r=$1 t=$2 i j next=0 sets=() set pus cpu
    if ((r * t <= ${#cores[@]})); then
        for ((i = 0; i < r; i++)); do
            set=
            for ((j = i * t; j < (i + 1) * t; j++)); do set+=,${cores[j]%% *}; done
            sets+=("${set#,}")
        done
    else
        for ((i = 0; i < r; i++)); do
            # Whole cores until they hold the threads; their CPUs by hardware thread, then core.
            pus=()
            while ((${#pus[@]} < t && next < ${#cores[@]})); do
                j=0
                for cpu in ${cores[next]}; do
                    pus+=("$j $cpu")
                    j=$((j + 1))
                done
                next=$((next + 1))
            done
            if ((${#pus[@]} < t)); then
                echo "$r x $t: the ${#cores[@]} cores of $n_cpus CPUs do not give each process" \
                    "cores of its own"
                return 1
            fi
            set=$(printf '%s\n' "${pus[@]}" | sort -s -n -k1,1 | head -"$t" | cut -d' ' -f2 |
                sort -n | paste -sd,)
            sets+=("$set")
        done
    fi
    echo "${sets[*]}"
}

# The combinations within the cores, with the CPUs of their processes.
combos=()
declare -A sets_of=()
refused=()
for r in ${ranks//,/ }; do
    for t in ${threads//,/ }; do
        if ((r * t > max_cores)); then
            refused+=("$r x $t = $((r * t)) cores > --max-cores $max_cores")
            echo "refused: ${refused[-1]}" >&2
        elif bound=$(binding "$r" "$t"); then
            combos+=("$r $t")
            sets_of["$r $t"]=$bound
        else
            refused+=("$bound")
            echo "refused: $bound" >&2
        fi
    done
done
((${#combos[@]})) || { echo "no combination within the cores" >&2; exit 2; }

# The script of each process: bind itself by its rank, record its CPUs, start the command.
# shellcheck disable=SC2016 # expanded by the shell of each process
BIND='rank=${OMPI_COMM_WORLD_RANK:-${PMI_RANK:-0}}; read -ra sets <<<"$1"; dir=$2; shift 2; '\
'taskset -cp "${sets[rank]}" $$ >/dev/null || exit 1; '\
'grep -m1 ^Cpus_allowed_list: /proc/$$/status | cut -f2 >"$dir/cpus.$rank"; exec "$@"'

# run_command <ranks> <threads> <dir>: the command of a run, in the array cmd.
run_command() {
    local r=$1 t=$2 dir=$3
    # shellcheck disable=SC2206 # MPIEXEC_FLAGS is a list of flags
    cmd=("$MPIEXEC" -n "$r" "$bind_none" none $MPIEXEC_FLAGS bash -c "$BIND" bind
        "${sets_of["$r $t"]}" "$dir" "$SLIDESIM" run "$out/study.json" --out "$dir" --threads
        "$t" -- -log_view ":$dir/log_view.txt" "${petsc_args[@]}")
}

if ((dry)); then
    SLIDESIM=${SLIDESIM:-$ROOT/target/release/slidesim}
    for combo in "${combos[@]}"; do
        read -r r t <<<"$combo"
        echo "$r x $t: CPUs ${sets_of[$combo]}"
        run_command "$r" "$t" "$out/r${r}_t$t/run1"
        echo "  PROC_CPUS=$cpus run_sim $limit ${cmd[*]}"
    done
    exit 0
fi

if [[ -n ${PETSC_ENV-$ROOT/deps/install/native-opt/env.sh} ]]; then
    # shellcheck source=/dev/null
    source "${PETSC_ENV-$ROOT/deps/install/native-opt/env.sh}"
fi
if [[ -z ${SLIDESIM:-} ]]; then
    (cd "$ROOT" && taskset -c "$cpus" nice -n 10 cargo build --quiet --release \
        -j "${CARGO_BUILD_JOBS:-$n_cpus}" -p slidesim)
    SLIDESIM=$ROOT/target/release/slidesim
fi

# The study, with its paths absolute and its end and outputs set.
of_study() {
    if [[ $1 == /* ]]; then echo "$1"; else realpath -m "$(dirname "$study")/$1"; fi
}
mkdir -p "$out"
scene=$(of_study "$(jq -r .scene "$study")")
model=$(jq -r '.cells.model // empty' "$study")
model=${model:+$(of_study "$model")}
jq --arg scene "$scene" --arg model "$model" --arg end "$end" '
    .scene = $scene
    | if $model != "" then .cells.model = $model else . end
    | if $end != "" then .time.end = ($end | tonumber) | .time.outputs = [0, .time.end]
      else . end' "$study" >"$out/study.json"

load() { cut -d' ' -f1 /proc/loadavg; }
above() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a > b) }'; }

# wait_load <cores>: until the load leaves room for a run of that many cores.
wait_load() {
    [[ -n $max_load ]] || return 0
    local room waited=0
    room=$(awk -v l="$max_load" -v c="$1" 'BEGIN { print l - c }')
    while above "$(load)" "$room"; do
        if ((waited >= max_wait)); then
            echo "the load stayed above $room for $max_wait s" >&2
            exit 1
        fi
        echo "load $(load) above $room: waiting" >&2
        sleep 30
        waited=$((waited + 30))
    done
}

csv=$out/scaling.csv
columns="ranks,threads,cores,run,status,load_start,load_end,wall_s,stepping_s"
for phase in "${PHASES[@]}"; do columns+=,${phase}_s; done
columns+=",split_steps,passes,cell_steps,ts_steps,ksp_solves,mat_mults,flop,cpus"
echo "$columns" >"$csv"

# The runs, the combinations in turn within each repeat, so that a change of the machine's load
# falls on every combination alike.
PROC_CPUS=$cpus
for ((k = 1; k <= repeats; k++)); do
    for combo in "${combos[@]}"; do
        read -r r t <<<"$combo"
        for ((attempt = 1; ; attempt++)); do
            dir=$out/r${r}_t$t/run$k
            rm -rf "$dir"
            mkdir -p "$dir"
            run_command "$r" "$t" "$dir"
            wait_load $((r * t))
            load_start=$(load)
            started=$EPOCHREALTIME
            run_sim "$limit" "${cmd[@]}" >"$dir/run.log" 2>&1 || {
                echo "$r x $t, run $k failed (status $?, 124: over $limit)" >&2
                tail -20 "$dir/run.log" >&2
                exit 1
            }
            wall=$(awk -v a="$started" -v b="$EPOCHREALTIME" 'BEGIN { printf "%.3f", b - a }')
            load_end=$(load)
            status=kept
            if [[ -n $max_load ]] && above "$load_end" "$max_load"; then status=discarded; fi
            counters=$(awk '$1 == "TSStep" { ts = $2 } $1 == "KSPSolve" { ksp = $2 }
                $1 == "MatMult" { mult = $2 } $1 == "Flops:" { flop = $5 }
                END { printf "%s,%s,%s,%s", ts, ksp, mult, flop }' \
                "$dir/log_view.txt" 2>/dev/null || echo ",,,")
            jq -r --argjson r "$r" --argjson t "$t" --argjson k "$k" --arg status "$status" \
                --arg ls "$load_start" --arg le "$load_end" --argjson wall "$wall" \
                --arg counters "$counters" --arg cpus "${sets_of[$combo]}" '
                def ms: . * 1000 | round / 1000;
                .phases as $p
                | [$r, $t, $r * $t, $k, $status, $ls, $le, $wall,
                   ($p.transport + $p.exchange + $p.cells | ms)]
                  + ([$p.setup, $p.pressure, $p.transport, $p.exchange, $p.cells, $p.output]
                     | map(ms))
                  + [.cells.split_steps // "", .cells.passes.total // "", .cells.steps // ""]
                  + ($counters | split(",")) + ["\"" + $cpus + "\""]
                | map(tostring) | join(",")' "$dir/summary.json" >>"$csv"
            echo "$r x $t, run $k: wall $wall s, load $load_start to $load_end, $status" >&2
            [[ $status == kept ]] && break
            if ((attempt >= 3)); then
                echo "$r x $t, run $k: discarded 3 times (load above $max_load)" >&2
                exit 1
            fi
        done
    done
done

# The comparable part of a summary.json: without the times, the threads and the partition.
numbers() { jq -S 'del(.phases, .threads, .partition, .cells.seconds)' "$1"; }

# scaling.md: per combination its least kept run.
md=$out/scaling.md
{
    echo "# Scaling: $(basename "$study")${end:+, $end s}"
    echo
    echo "- Machine: $(lscpu | sed -n 's/^Model name: *//p' | head -1), CPUs $cpus" \
        "(${#cores[@]} cores, $n_cpus hardware threads); $("$MPIEXEC" --version 2>&1 | head -1)"
    echo "- slidesim: $SLIDESIM ($(git -C "$ROOT" describe --always --dirty 2>/dev/null || echo ?))"
    echo "- Each process bound to CPUs of its own (\`taskset\` by rank, mpiexec \`--bind-to" \
        "none\`): one hardware thread per core while ranks x threads fits the cores. The least" \
        "stepping time (transport + exchange + cells) of $repeats runs${max_load:+, runs above" \
        "a load of $max_load discarded}; times in s."
    echo
    echo "| ranks x threads | cores | stepping | speedup | efficiency | whole run |" \
        "$(printf '%s | ' "${PHASES[@]}")load | same bits as fewest threads |"
    echo "|$(printf ' --- |%.0s' $(seq 1 $((8 + ${#PHASES[@]}))))"
    base=
    for combo in "${combos[@]}"; do
        read -r r t <<<"$combo"
        best=$(awk -F, -v r="$r" -v t="$t" '$1 == r && $2 == t && $5 == "kept"' "$csv" |
            sort -t, -k9,9g | head -1)
        loads=$(awk -F, -v r="$r" -v t="$t" '$1 == r && $2 == t && $5 == "kept" { print $7 }' \
            "$csv" | sort -g | sed -n '1p;$p' | uniq | paste -sd' ')
        if [[ -z $base ]]; then
            # 1 x 1 if it ran, else the combination of the fewest cores.
            base=$(awk -F, '$5 == "kept"' "$csv" | sort -t, -k3,3n -k9,9g | head -1)
            one=$(awk -F, '$5 == "kept" && $1 == 1 && $2 == 1' "$csv" | sort -t, -k9,9g | head -1)
            base=${one:-$base}
        fi
        t0=$(tr ',' '\n' <<<"$threads" | sort -n | head -1)
        k=$(cut -d, -f4 <<<"$best")
        k0=$(awk -F, -v r="$r" -v t="$t0" '$1 == r && $2 == t && $5 == "kept"' "$csv" |
            sort -t, -k9,9g | head -1 | cut -d, -f4)
        same="-"
        if [[ -n $k0 && $t != "$t0" ]]; then
            a=$out/r${r}_t$t0/run$k0 b=$out/r${r}_t$t/run$k
            if diff -rq "$a/result.zarr" "$b/result.zarr" >/dev/null &&
                diff -q <(numbers "$a/summary.json") <(numbers "$b/summary.json") >/dev/null; then
                same=same
            else
                same=differs
            fi
        fi
        awk -F, -v base="$base" -v loads="${loads/ / to }" -v same="$same" '
            { split(base, b, ","); speedup = b[9] / $9; eff = speedup * b[3] / $3 * 100
              printf "| %s x %s | %s | %.2f | %.2f | %.0f %% | %.2f |", $1, $2, $3, $9, speedup,
                  eff, $8
              for (i = 10; i <= 15; i++) printf " %.2f |", $i
              printf " %s | %s |\n", loads, same }' <<<"$best"
    done
    if ((${#refused[@]})); then
        echo
        echo "Refused:"
        printf -- '- %s\n' "${refused[@]}"
    fi
} >"$md"
echo "results: $csv and $md"
