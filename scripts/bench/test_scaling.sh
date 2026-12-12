#!/usr/bin/env bash
# The test of scripts/bench/scaling.sh, without MPI, PETSc or voxstrata: a topology of its own
# (SCALING_TOPOLOGY, in the format of `lscpu -p=CPU,CORE,SOCKET`), a stand-in mpiexec which starts
# its ranks with the rank variables of Open MPI and MPICH, and a stand-in voxstrata which writes a
# summary.json and a result.zarr. Takes a few seconds and exits nonzero on any failure.
#
# - the refusals: 4 processes of 5 threads over 10 cores; 2 of 5 on 5 cores of 2 hardware threads
#   (no cores of their own); no combination left; a missing argument;
# - the dry run of combinations within the cores: the commands of Open MPI and MPICH, and the CPUs
#   of each process, one hardware thread per physical core first;
# - a run: each process on its CPUs, the threads passed, scaling.csv with a row per run and
#   scaling.md with the least of the runs per combination, its speedup and its bits against one
#   thread, and the runs under scripts/lib/proc.sh (no process left).
set -uo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SCALING=$ROOT/scripts/bench/scaling.sh
DIR=$(mktemp -d "${TMPDIR:-/tmp}/test_scaling.XXXXXX")
trap 'rm -rf "$DIR"' EXIT
failures=0

fail() {
    echo "FAIL: $*" >&2
    failures=$((failures + 1))
}

# expect <name> <status> <regex> <cmd...>: the status of the command and a line of its output
# (stdout and stderr) matching the extended regular expression.
expect() {
    local name=$1 status=$2 regex=$3 out got
    shift 3
    out=$("$@" 2>&1)
    got=$?
    if [[ $got != "$status" ]]; then
        fail "$name: status $got, expected $status"
        echo "$out" | tail -20 >&2
    elif ! grep -qE -- "$regex" <<<"$out"; then
        fail "$name: no line matching /$regex/ in:"
        echo "$out" | tail -20 >&2
    else
        echo "ok: $name"
    fi
}

# A CPU list (`0-2,5`) as its CPUs, comma-separated (`0,1,2,5`).
expand() {
    tr ',' '\n' <<<"$1" |
        awk -F- '{ lo = $1 + 0; hi = $2 == "" ? lo : $2 + 0
                   for (c = lo; c <= hi; c++) print c }' |
        paste -sd,
}

# Ten CPUs on five cores of two hardware threads each (CPUs 2i and 2i+1 on core i), as CPUs 0-9
# of the machine of the results page.
cat >"$DIR/topology" <<'EOF'
# CPU,Core,Socket
0,0,0
1,0,0
2,1,0
3,1,0
4,2,0
5,2,0
6,3,0
7,3,0
8,4,0
9,4,0
EOF
export SCALING_TOPOLOGY=$DIR/topology
cat >"$DIR/study.json" <<'EOF'
{"scene": "scene.json", "time": {"end": 600, "dt": 10, "outputs": [0, 300, 600]}}
EOF
dry=("$SCALING" --study "$DIR/study.json" --end 60 --cpus 0-9 --max-cores 10 --out "$DIR/dry"
    --dry-run)

expect "4 x 5 over 10 cores refused" 2 'refused: 4 x 5 = 20 cores > --max-cores 10' \
    "${dry[@]}" --ranks 4 --threads 5
expect "2 x 5 without cores of their own refused" 2 \
    'refused: 2 x 5: .*cores of its own' "${dry[@]}" --ranks 2 --threads 5
expect "nothing left to run" 2 'no combination within the cores' "${dry[@]}" --ranks 4 \
    --threads 5,4
expect "missing --study" 2 'usage:' "$SCALING" --ranks 1 --threads 1 --max-cores 10 --out "$DIR/x"
expect "unknown MPI" 2 'usage:' "${dry[@]}" --ranks 1 --threads 1 --mpi lam
expect "4 x 5 refused beside a combination which runs" 0 'refused: 4 x 5' "${dry[@]}" \
    --ranks 1,4 --threads 5
expect "1 x 5 on one hardware thread of each core" 0 '^1 x 5: CPUs 0,2,4,6,8$' "${dry[@]}" \
    --ranks 1 --threads 5
expect "1 x 10 on both hardware threads of five cores" 0 '^1 x 10: CPUs 0,1,2,3,4,5,6,7,8,9$' \
    "${dry[@]}" --ranks 1 --threads 10
expect "1 x 7 on all five cores, physical first" 0 '^1 x 7: CPUs 0,1,2,3,4,6,8$' "${dry[@]}" \
    --ranks 1 --threads 7
expect "2 x 2 on cores of their own" 0 '^2 x 2: CPUs 0,2 4,6$' "${dry[@]}" --ranks 2 --threads 2
expect "4 x 1 on cores of their own" 0 '^4 x 1: CPUs 0 2 4 6$' "${dry[@]}" --ranks 4 --threads 1
# Two NUMA nodes of 4 cores of one hardware thread, numbered alternately (node 0: CPUs 0, 2, 4,
# 6; node 1: CPUs 1, 3, 5, 7), as on many machines of two sockets.
printf '# CPU,Core,Socket,Node\n' >"$DIR/numa"
for cpu in 0 1 2 3 4 5 6 7; do
    echo "$cpu,$cpu,$((cpu % 2)),$((cpu % 2))" >>"$DIR/numa"
done
numa=(env SCALING_TOPOLOGY="$DIR/numa" "$SCALING" --study "$DIR/study.json" --cpus 0-7
    --max-cores 8 --out "$DIR/dry" --dry-run)
expect "2 x 4, a NUMA node each" 0 '^2 x 4: CPUs 0,2,4,6 1,3,5,7$' "${numa[@]}" --ranks 2 \
    --threads 4
expect "2 x 2, both in the first node" 0 '^2 x 2: CPUs 0,2 4,6$' "${numa[@]}" --ranks 2 \
    --threads 2
expect "4 x 2, two per node" 0 '^4 x 2: CPUs 0,2 4,6 1,3 5,7$' "${numa[@]}" --ranks 4 \
    --threads 2
expect "1 x 8 over both nodes" 0 '^1 x 8: CPUs 0,1,2,3,4,5,6,7$' "${numa[@]}" --ranks 1 \
    --threads 8
expect "the command of Open MPI" 0 \
    'mpiexec -n 2 --bind-to none .*voxstrata run .*/study\.json --out .* --threads 2' \
    "${dry[@]}" --ranks 2 --threads 2
expect "the command of MPICH" 0 'mpiexec -n 2 -bind-to none ' "${dry[@]}" --ranks 2 \
    --threads 2 --mpi mpich
expect "the runs under proc.sh" 0 'run_sim ' "${dry[@]}" --ranks 1 --threads 1

# A run on stand-ins, on the first four CPUs this test may use, as two cores of two.
mapfile -t cpus < <(expand "$(awk '/^Cpus_allowed_list/ { print $2 }' /proc/self/status)" |
    tr ',' '\n' | head -4)
if ((${#cpus[@]} < 4)); then
    echo "skip: the run needs 4 CPUs, this test may use ${#cpus[@]}"
else
    printf '# CPU,Core,Socket\n%s,0,0\n%s,0,0\n%s,1,0\n%s,1,0\n' "${cpus[@]}" >"$DIR/topology4"
    # The stand-in mpiexec: `-n <r>`, flags, then the command, started r times with the rank
    # variables of both MPIs.
    cat >"$DIR/mpiexec" <<'EOF'
#!/usr/bin/env bash
[[ $1 == -n ]] || { echo "fake mpiexec: -n first" >&2; exit 2; }
n=$2
shift 2
while [[ $1 == -* ]]; do shift 2; done
for ((rank = 0; rank < n; rank++)); do
    OMPI_COMM_WORLD_RANK=$rank PMI_RANK=$rank "$@" &
done
status=0
for ((rank = 0; rank < n; rank++)); do wait -n || status=$?; done
exit "$status"
EOF
    # The stand-in voxstrata: `run <study> --out <dir> --threads <t> -- ...`. Each process writes
    # its CPUs and threads; process 0 a summary.json whose transport falls with the threads and
    # is 1 s longer in the first run of a combination, and a result.zarr the same on any number
    # of threads unless FAKE_DIFFER is set. The marker keeps a process for the check of proc.sh.
    cat >"$DIR/voxstrata" <<'EOF'
#!/usr/bin/env bash
out=$4 threads=$6
rank=${OMPI_COMM_WORLD_RANK:-0}
echo "$(awk '/^Cpus_allowed_list/ { print $2 }' /proc/self/status) $threads" >"$out/fake.$rank"
sleep 0.2
[[ $rank == 0 ]] || exit 0
first=$([[ $out == */run1 ]] && echo 1 || echo 0)
jq -n --argjson t "$threads" --argjson first "$first" '{phases: {setup: 1, pressure: 0.5,
    transport: (8 / $t + $first), exchange: 0.25, cells: (4 / $t), output: 0.1},
    threads: {count: $t, source: "cli"}, cells: {split_steps: 10, seconds: {mean: 1, max: 1}}}' \
    >"$out/summary.json"
mkdir -p "$out/result.zarr"
echo "${FAKE_DIFFER:+$threads}" >"$out/result.zarr/data"
[[ $threads != "${FAKE_FAIL:-}" ]] || exit 3
EOF
    chmod +x "$DIR/mpiexec" "$DIR/voxstrata"
    cpu_csv=$(IFS=,; echo "${cpus[*]}")
    # shellcheck disable=SC2054 # the lists of --ranks and --threads
    run=(env SCALING_TOPOLOGY="$DIR/topology4" MPIEXEC="$DIR/mpiexec" VOXSTRATA="$DIR/voxstrata"
        PETSC_ENV= "$SCALING" --study "$DIR/study.json" --end 60 --ranks 1,2 --threads 1,2
        --max-cores 4 --cpus "$cpu_csv" --repeats 2)
    expect "a run" 0 'scaling.md' "${run[@]}" --out "$DIR/run"
    csv=$DIR/run/scaling.csv md=$DIR/run/scaling.md
    rows=$(($(wc -l <"$csv") - 1))
    [[ $rows == 8 ]] || fail "scaling.csv: $rows runs, expected 8"
    header=ranks,threads,cores,run,status,load_start,load_end,wall_s,stepping_s,
    head -1 "$csv" | grep -q "^$header" ||
        fail "scaling.csv: header $(head -1 "$csv")"
    # 2 x 2: the second run (transport 8 / 2) is the least: stepping 4 + 0.25 + 2, against
    # 8 + 0.25 + 4 on 1 x 1.
    grep -qE '^\| 2 x 2 \| 4 \| 6\.25 \| 1\.96 \| 49 % \|' "$md" ||
        { fail "scaling.md: no row 2 x 2 with stepping 6.25, speedup 1.96, 49 %"; cat "$md" >&2; }
    grep -qE '^\| 1 x 1 \| 1 \| 12\.25 \| 1\.00 \| 100 % \|.*\| - \|$' "$md" ||
        fail "scaling.md: no row 1 x 1 with stepping 12.25"
    grep -qE '^\| 2 x 2 \|.*\| same \|$' "$md" ||
        fail "scaling.md: 2 x 2 not the same bits as 2 x 1"
    # A table: every row of it with as many cells as its header.
    awk -F'|' '/^\|/ { if (n == "") n = NF; else if (NF != n) bad = 1 } END { exit bad }' "$md" ||
        fail "scaling.md: rows of differing widths"
    # 2 x 2 exceeds the two cores: each process on both hardware threads of a core of its own.
    mask=none threads=none
    read -r mask threads <"$DIR/run/r2_t2/run2/fake.1"
    [[ $(expand "$mask") == "${cpus[2]},${cpus[3]}" ]] ||
        fail "2 x 2, process 1: CPUs $mask, expected ${cpus[2]},${cpus[3]}"
    mask=none
    read -r mask _ <"$DIR/run/r1_t2/run1/fake.0"
    [[ $(expand "$mask") == "${cpus[0]},${cpus[2]}" ]] ||
        fail "1 x 2: CPUs $mask, expected ${cpus[0]},${cpus[2]} (a hardware thread of each core)"
    [[ $threads == 2 ]] || fail "2 x 2, process 1: $threads threads, expected 2"
    expect "results which differ by the threads" 0 'scaling.md' env FAKE_DIFFER=1 "${run[@]}" \
        --out "$DIR/differ"
    grep -qE '^\| 1 x 2 \|.*\| differs \|$' "$DIR/differ/scaling.md" ||
        fail "scaling.md: 1 x 2 not marked as differing from 1 x 1"
    # A failed run (1 x 2 exits 3): recorded, its repeats skipped, the study goes on, the tables
    # are written, and the status is 1.
    expect "a failed run ends nothing but its combination" 1 '1 x 2, run 1 failed' \
        env FAKE_FAIL=2 "${run[@]}" --threads 1,2 --out "$DIR/failed"
    [[ $(grep -c ',failed,' "$DIR/failed/scaling.csv") == 2 ]] ||
        fail "scaling.csv: not one failed row for each of 1 x 2 and 2 x 2"
    [[ $(grep -c ',kept,' "$DIR/failed/scaling.csv") == 4 ]] ||
        fail "scaling.csv: not 2 kept runs for each of 1 x 1 and 2 x 1"
    grep -qE '^\| 1 x 2 \| 2 \| failed \|' "$DIR/failed/scaling.md" ||
        { fail "scaling.md: 1 x 2 not marked failed"; cat "$DIR/failed/scaling.md" >&2; }
    grep -qE '^\| 2 x 1 \| 2 \| 12\.25 \|' "$DIR/failed/scaling.md" ||
        fail "scaling.md: no row 2 x 1 beside the failed ones"
    awk -F'|' '/^\|/ { if (n == "") n = NF; else if (NF != n) bad = 1 } END { exit bad }' \
        "$DIR/failed/scaling.md" || fail "scaling.md with failed runs: rows of differing widths"
    left=$(pgrep -f "$DIR/voxstrata" || true)
    [[ -z $left ]] || fail "processes left: $left"
fi

if ((failures)); then
    echo "$failures failures" >&2
    exit 1
fi
echo "all scaling checks passed"
