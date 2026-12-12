#!/usr/bin/env bash
# The store of the vessel tree example of the site (the page docs/viewer/vessels, docs/viewer.md,
# The vessel tree example): `voxstrata run` of testdata/studies/vessels/vessels_10_ged.study.json
# (553,482 tetrahedra, 300 s, 7 output times) on 16 processes of 1 thread, packed as the asset
# of a GitHub release which the docs workflow downloads. The run is about 5 min on 16 cores of a
# large machine and about an hour on a CI runner, so it is made once here and not on every deploy
# of the site. A new store means a new release and a new pin in .github/workflows/docs.yml.
#
# Usage: PROC_CPUS=<16 free CPUs, e.g. 64-79> scripts/examples/vessels_ged.sh <out dir>
#
# 1. builds the optimized native dependencies (scripts/deps/build-native.sh opt) unless
#    deps/install/native-opt exists, and the release voxstrata against them;
# 2. runs the study on 16 processes of 1 thread (`mpiexec -n 16 --bind-to none ... --threads 1`)
#    on the CPUs PROC_CPUS at nice 10, at most 3 h (scripts/lib/proc.sh, run_sim), into
#    <out dir>/run (result.zarr, summary.json, run.log);
# 3. checks the run: the store complete with its 7 times, summary.json of 1 thread a process
#    and of more than one process (a halo of the partition: one process has none, ratio 1);
# 4. packs result.zarr into <out dir>/vessels-ged-<short sha>.result.zarr.tar, a tar which is
#    the same bytes for the same store (names sorted, mtime 2026-12-02 00:00Z, owner and group
#    0, modes rw-rw-r-- and rwxrwxr-x), and prints its sha256, the release command for a
#    maintainer (its notes in <out dir>/vessels-ged-<short sha>.notes.md) and the lines of the
#    docs workflow to pin.
#
# The commit is the one checked out, which must be clean: the release names it. Needs Open MPI
# (mpiexec), jq, a Rust toolchain, 16 free cores and about 24 GB (1.3 GB a process at its peak).
# No process it starts outlives it (scripts/lib/proc.sh).
# shellcheck source=scripts/lib/proc.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib/proc.sh"
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
USAGE="usage: PROC_CPUS=<16 CPUs> scripts/examples/vessels_ged.sh <out dir>"
OUT="$(realpath -m "${1:?$USAGE}")"
STUDY=testdata/studies/vessels/vessels_10_ged.study.json
NP=16
TIMES=7
REPO=matthiaskoenig/voxstrata

cd "$ROOT"
cpus="$(taskset -c "$PROC_CPUS" nproc)"
[[ "$cpus" -ge "$NP" ]] || {
  echo "PROC_CPUS=$PROC_CPUS is $cpus CPUs, the run takes $NP: set PROC_CPUS to $NP free CPUs" >&2
  exit 2
}
[[ -z "$(git status --porcelain)" ]] ||
  { echo "the working tree is not clean: the release names the commit checked out" >&2; exit 2; }
sha="$(git rev-parse HEAD)"
short="$(git rev-parse --short=7 HEAD)"
name="vessels-ged-$short"
[[ ! -e "$OUT/run" ]] || { echo "$OUT/run exists: another <out dir>, or remove it" >&2; exit 2; }
mkdir -p "$OUT"

echo "== build ($short)"
[[ -f deps/install/native-opt/env.sh ]] || scripts/deps/build-native.sh opt
# shellcheck source=/dev/null
. deps/install/native-opt/env.sh
taskset -c "$PROC_CPUS" nice -n 10 cargo build --quiet --release --locked -p voxstrata

echo "== run: $NP processes of 1 thread on CPUs $PROC_CPUS"
mkdir -p "$OUT/run"
start="$(date +%s)"
HWLOC_COMPONENTS=-gl run_sim 3h mpiexec -n "$NP" --bind-to none target/release/voxstrata run \
  "$STUDY" --out "$OUT/run" --threads 1 > "$OUT/run/run.log" 2>&1 ||
  { echo "the run failed: $OUT/run/run.log" >&2; tail -20 "$OUT/run/run.log" >&2; exit 1; }
echo "$(($(date +%s) - start)) s"

echo "== check"
STORE="$OUT/run/result.zarr"
# shellcheck disable=SC2016 # $n is jq's, of --argjson
complete='.attributes | .version == "result/4" and .complete and .written == $n
  and (.times | length) == $n'
jq -e --argjson n "$TIMES" "$complete" "$STORE/zarr.json" >/dev/null ||
  { echo "the store is not complete with $TIMES times: $STORE/zarr.json" >&2; exit 1; }
SUMMARY="$OUT/run/summary.json"
jq -e '.threads.count == 1 and .partition.imbalance.halo > 1' "$SUMMARY" >/dev/null || {
  echo "summary.json is not of 1 thread a process on several processes: $SUMMARY" >&2
  exit 1
}
halo="$(jq .partition.imbalance.halo "$SUMMARY")"
echo "complete, $TIMES times; 1 thread a process, the halo's imbalance $halo"

echo "== pack"
TAR="$OUT/$name.result.zarr.tar"
LC_ALL=C tar --sort=name --mtime='2026-12-02 00:00Z' --owner=0 --group=0 --numeric-owner \
  --mode=ug=rwX,o=rX -cf "$TAR" -C "$OUT/run" result.zarr
bytes="$(stat -c %s "$TAR")"
sum="$(sha256sum "$TAR" | cut -d' ' -f1)"
store_bytes="$(du -sb "$STORE" | cut -f1)"
[[ "$store_bytes" -le 200000000 ]] ||
  echo "warning: the store is $store_bytes bytes, over the 200 MB the docs workflow allows" >&2
echo "$TAR"
echo "the tar: $bytes bytes, sha256 $sum; the store: $store_bytes bytes of files (du -sb)"

notes="The store of the vessel tree example of the site (docs/viewer.md, The vessel tree example), \
data only: \`result.zarr\` of \`voxstrata run\` of \`$STUDY\` at commit $sha, on $NP processes of \
1 thread, packed by \`scripts/examples/vessels_ged.sh\`:

    mpiexec -n $NP --bind-to none target/release/voxstrata run $STUDY --out <dir> --threads 1

against Open MPI and the native dependencies of \`scripts/deps/build-native.sh opt\`.

\`$name.result.zarr.tar\`: $bytes bytes, sha256 \`$sum\`; the store in it: $store_bytes bytes of
files (\`du -sb result.zarr\`)."
NOTES="$OUT/$name.notes.md"
printf '%s\n' "$notes" > "$NOTES"
# quoted for the shell, so that the command can be pasted
printf -v tar_q '%q' "$TAR"
printf -v notes_q '%q' "$NOTES"
cat <<EOF

== release (a maintainer)
gh release create example-$name $tar_q --repo $REPO --target $sha --prerelease \\
  --title 'Example store: vessel tree, gadoxetate ($short)' --notes-file $notes_q

== the pin in .github/workflows/docs.yml (job example, step "Fetch the vessel tree example")
VESSELS_URL: https://github.com/$REPO/releases/download/example-$name/$name.result.zarr.tar
VESSELS_SHA256: $sum
EOF
