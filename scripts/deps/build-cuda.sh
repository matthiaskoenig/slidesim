#!/usr/bin/env bash
# Build the optional optimized native GPU dependencies from the sources staged by fetch.sh.
set -euo pipefail

usage() {
  cat <<'HELP'
Usage: scripts/deps/build-cuda.sh [all|ceed|petsc]
CUDA_ARCH        Required compute capability, for example 89 or sm_89.
CUDA_HOST_CXX    Host C++ compiler supported by nvcc (default: g++).
CUDA_DIR         Toolkit prefix (default: inferred from nvcc on PATH).
CUDA_PREFIX      GPU installation (default: deps/install/native-cuda).
CUDA_CEED_DIR    GPU libCEED installation (default: CUDA_PREFIX).
PETSC_CPU_DIR    Existing build-native.sh opt prefix for Mmg, Scotch, BLAS and LAPACK.
DEPS_SRC         Pinned source trees (default: deps/src).
CUDA_BUILD_DIR   Parent of fresh build trees (default: deps/build/cuda).
JOBS             Maximum parallel build jobs (default: nproc).
HELP
}
component=${1:-all}
case "$component" in
  -h|--help) usage; exit 0 ;;
  all|ceed|petsc) ;;
  *) usage >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { usage >&2; exit 2; }
arch=${CUDA_ARCH:-}
arch=${arch#sm_}
[[ "$arch" =~ ^[0-9]+$ ]] || { usage >&2; exit 2; }
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
DEPS_SRC=$(realpath -m "${DEPS_SRC:-$root/deps/src}")
DEPS_PATCHES="$root/scripts/deps/patches"
# shellcheck source=SCRIPTDIR/lib.sh
. "$root/scripts/deps/lib.sh"
prefix=$(realpath -m "${CUDA_PREFIX:-$root/deps/install/native-cuda}")
ceed_prefix=$(realpath -m "${CUDA_CEED_DIR:-$prefix}")
cpu=$(realpath -m "${PETSC_CPU_DIR:-$root/deps/install/native-opt}")
build=$(realpath -m "${CUDA_BUILD_DIR:-$root/deps/build/cuda}")
jobs=${JOBS:-$(nproc)}
[[ "$cpu" != "$prefix" && "$cpu" != "$ceed_prefix" ]] ||
  { echo 'GPU and CPU installations require separate prefixes' >&2; exit 2; }
if [[ -n ${CUDA_DIR:-} ]]; then
  cuda=$(realpath "$CUDA_DIR")
  nvcc="$cuda/bin/nvcc"
else
  nvcc=$(command -v nvcc) || { echo 'nvcc missing from PATH' >&2; exit 2; }
  cuda=$(dirname "$(dirname "$nvcc")")
fi
host_cxx=$(command -v "${CUDA_HOST_CXX:-g++}") || { echo 'CUDA host compiler missing' >&2; exit 2; }
[[ -x "$nvcc" ]] || { echo "missing $nvcc" >&2; exit 2; }
fp='-ffp-contract=off -fno-fast-math'
opt="-O3 -DNDEBUG -march=native $fp"
mkdir -p "$build"
if [[ "$component" != petsc ]]; then
  ceed_build=$(mktemp -d "$build/libceed.XXXXXXXX")
  cp -a "$DEPS_SRC/libceed/." "$ceed_build/"
  ceed_args=(prefix="$ceed_prefix" OPT="$opt" CC=mpicc CXX="$host_cxx" CUDA_DIR="$cuda"
    CUDA_ARCH="sm_$arch" NVCC="$nvcc"
    NVCCFLAGS="-ccbin $host_cxx -O3 -Xcompiler=-fPIC -std=c++14 --fmad=false -arch=sm_$arch")
  # Explicitly adding /usr/include as a system include breaks libstdc++'s include_next.
  if [[ "$cuda" == /usr ]]; then
    ceed_args+=('CUDA_CPPFLAGS=-DCEED_CUDA_DIR=\"/usr\"')
  fi
  # libCEED silently skips CUDA when its toolkit library discovery fails.
  backends=$(make -s -C "$ceed_build" info-backends "${ceed_args[@]}")
  grep -Fq '/gpu/cuda/gen' <<<"$backends" || { echo 'libCEED lacks CUDA' >&2; exit 1; }
  make -C "$ceed_build" -j"$jobs" install "${ceed_args[@]}"
fi
if [[ "$component" != ceed ]]; then
  [[ -f "$cpu/lib/libf2clapack.a" && -f "$cpu/lib/libf2cblas.a" ]] ||
    { echo "missing native-opt dependencies in $cpu" >&2; exit 2; }
  petsc_build=$(mktemp -d "$build/petsc.XXXXXXXX")
  cp -a "$DEPS_SRC/petsc/." "$petsc_build/"
  apply_patches petsc "$petsc_build" native
  (
    cd "$petsc_build"
    unset PETSC_DIR PETSC_ARCH
    cuda_args=(--with-cuda=1 --with-cudac="$nvcc" --with-cuda-arch="$arch"
      CUDAFLAGS="-ccbin=$host_cxx --fmad=false" CUDAOPTFLAGS=-O3)
    # PETSc probes Debian multiarch libraries on the default compiler search path.
    if [[ "$cuda" != /usr ]]; then cuda_args+=(--with-cuda-dir="$cuda"); fi
    ./configure --prefix="$prefix" --with-cc=mpicc --with-cxx=mpicxx --with-fc=0 \
      --with-debugging=0 --with-shared-libraries=1 --with-make-np="$jobs" \
      --with-blaslapack-lib="$cpu/lib/libf2clapack.a $cpu/lib/libf2cblas.a" \
      --with-mmg-dir="$cpu" --with-ptscotch-dir="$cpu" \
      COPTFLAGS="$opt" CXXOPTFLAGS="$opt" "${cuda_args[@]}"
    make -j"$jobs" all
    make install
  )
  # The 3D Mmg bindings read headers relative to PETSC_DIR, including an external Mmg build.
  [[ -d "$cpu/include/mmg" ]] || { echo "missing Mmg headers in $cpu" >&2; exit 2; }
  cp -a "$cpu/include/mmg" "$prefix/include/"
  for feature in CUDA MMG PTSCOTCH; do
    grep -q "^#define PETSC_HAVE_$feature 1$" "$prefix/include/petscconf.h" ||
      { echo "PETSc lacks $feature" >&2; exit 1; }
  done
  cat > "$prefix/env.sh" <<ENV
export PETSC_DIR="$prefix"
export CEED_DIR="$ceed_prefix"
export PKG_CONFIG_PATH="$prefix/lib/pkgconfig:$ceed_prefix/lib/pkgconfig\${PKG_CONFIG_PATH:+:\$PKG_CONFIG_PATH}"
export LD_LIBRARY_PATH="$prefix/lib:$ceed_prefix/lib:$cpu/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
ENV
fi
