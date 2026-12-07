#!/usr/bin/env bash
#SBATCH --job-name=slidesim-build
#SBATCH --nodes=1
#SBATCH --ntasks=1
# Builds the optimized native dependencies (scripts/deps/build-native.sh opt: PETSc, PT-Scotch,
# Mmg and libCEED into deps/install/native-opt) and the release slidesim CLI, on the CPUs of one
# node. The CLI needs no CUDA to build: it loads libcuda and libnvrtc when a run starts, so the
# same binary runs on every GPU of the cluster and on the CPU. Then removes the dependencies'
# build trees (deps/build), keeping the installation, the sources, the cargo caches and targets.
# Submit it with scripts/slurm/submit.sh build (the site's partition, CPUs, memory and time);
# scripts/slurm/setup.sh fetched what it needs.
set -euo pipefail

REPO="${SLIDESIM_REPO:-$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)}"
# shellcheck source=SCRIPTDIR/lib.sh
. "$REPO/scripts/slurm/lib.sh"
site_load "$REPO"
site_modules
site_env
cd "$REPO"
JOBS="${SLURM_CPUS_PER_TASK:-$(nproc)}"
export JOBS
echo "slidesim build on $(hostname) at $(date -Is): $(git rev-parse --short HEAD) of $REPO," \
  "$JOBS jobs"
echo "compilers: $(mpicc --version | head -1), $(rustc --version)"

start=$SECONDS
MARCH="$DEPS_MARCH" scripts/deps/build-native.sh opt
deps_s=$((SECONDS - start))

start=$SECONDS
# shellcheck source=/dev/null
. deps/install/native-opt/env.sh
cargo build --release --locked -p slidesim -j "$JOBS"
cli_s=$((SECONDS - start))

# The binary finds PETSc, PT-Scotch and libCEED by its RUNPATH, and MPI and the C++ runtime by
# the modules: every library resolved under them.
if ldd "$SLIDESIM_BIN" | grep 'not found'; then
  echo "error: $SLIDESIM_BIN misses libraries" >&2
  exit 1
fi
"$SLIDESIM_BIN" --version
rm -rf deps/build
echo "built $SLIDESIM_BIN: the dependencies in ${deps_s} s, the CLI in ${cli_s} s"
