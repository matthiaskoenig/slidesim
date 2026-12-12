#!/usr/bin/env bash
#SBATCH --job-name=voxstrata-build
#SBATCH --nodes=1
#SBATCH --ntasks=1
# Builds the optimized native dependencies (scripts/deps/build-native.sh opt: PETSc, PT-Scotch,
# Mmg and libCEED into deps/install/native-opt, again only where they changed) and the release
# voxstrata CLI, on the CPUs of one node. The CLI needs no CUDA to build: it loads libcuda and
# libnvrtc when a run starts, so the same binary runs on every GPU of the cluster and on the CPU.
# Then removes the dependencies' build trees (deps/build), keeping the installation, the sources,
# the cargo caches and targets. Submit it with scripts/slurm/submit.sh build (the site's
# partition, CPUs, memory and time). It needs no network: scripts/slurm/setup.sh, which submits
# it, fetched what it needs.
set -euo pipefail

REPO="${VOXSTRATA_REPO:-$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)}"
# shellcheck source=SCRIPTDIR/lib.sh
. "$REPO/scripts/slurm/lib.sh"
site_load "$REPO"
site_modules
site_env
cd "$REPO"
# The tools of the build (docs/installation.md), on the compute node, which may lack some the
# login node has (m4, for one): a missing one is named here, not deep in a configure script.
for tool in mpicc cmake m4 make pkg-config git python3 cargo; do
  command -v "$tool" >/dev/null ||
    { echo "error: no $tool on $(hostname): add its module to MODULES in $SITE" >&2; exit 2; }
done
python3 -c 'import sys; sys.exit(sys.version_info < (3, 9))' ||
  { echo "error: $(python3 --version) is older than 3.9: add a Python module to MODULES" >&2
    exit 2; }
JOBS="${SLURM_CPUS_PER_TASK:-$(nproc)}"
export JOBS
echo "voxstrata build on $(hostname) at $(date -Is): $(git rev-parse --short HEAD) of $REPO," \
  "$JOBS jobs"
echo "compilers: $(mpicc --version | head -1), $(rustc --version)"

# The dependencies are built again only where what they are built from changed: their versions,
# the scripts and patches of the native build, the -march, and the compiler, MPI and CMake the
# modules resolve to (a stamp in the installation, which the build log shows).
first_line() { { "$@" 2>&1 || true; } | head -1 || true; }
toolchain="$(first_line mpicc --version); $(first_line mpicc -show); $(first_line mpiexec --version);"
toolchain+=" $(first_line cmake --version); -march=$DEPS_MARCH"
echo "toolchain of the dependencies: $toolchain"
mapfile -t patches < <(find scripts/deps/patches -name '*.patch' ! -name '*-wasi-*' | sort)
stamp="$({
  cat deps/versions.env scripts/deps/build-native.sh scripts/deps/fetch.sh scripts/deps/lib.sh \
    "${patches[@]}"
  echo "$toolchain"
} | sha256sum | cut -d' ' -f1)"
stamp_file=deps/install/native-opt/slurm-build.stamp
start=$SECONDS
if [[ -f "$stamp_file" && "$(cat "$stamp_file")" == "$stamp" ]]; then
  echo "the dependencies in deps/install/native-opt are up to date"
else
  DEPS_MARCH="$DEPS_MARCH" scripts/deps/build-native.sh opt
  echo "$stamp" >"$stamp_file"
fi
deps_s=$((SECONDS - start))

start=$SECONDS
# shellcheck source=/dev/null
. deps/install/native-opt/env.sh
# Offline: compute nodes may have no network. setup.sh fetched the crates of this checkout; after
# a git pull it must run again (it fetches, then submits this build).
export CARGO_NET_OFFLINE=true
cargo build --release --locked --offline -p voxstrata -j "$JOBS" || {
  echo "error: the build of voxstrata failed; if a crate is missing offline, run" \
    "scripts/slurm/setup.sh again after a git pull: it fetches the crates and the sources" >&2
  exit 1
}
cli_s=$((SECONDS - start))

# The binary finds PETSc, PT-Scotch and libCEED by its RUNPATH, and MPI and the C++ runtime by
# the modules: every library resolved under them.
if ldd "$VOXSTRATA_BIN" | grep 'not found'; then
  echo "error: $VOXSTRATA_BIN misses libraries" >&2
  exit 1
fi
"$VOXSTRATA_BIN" --version
rm -rf deps/build
echo "built $VOXSTRATA_BIN: the dependencies in ${deps_s} s, the CLI in ${cli_s} s"
