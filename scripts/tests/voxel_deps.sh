#!/usr/bin/env bash
# Dependency check of the voxel engine: crates/voxel is free of PETSc, libCEED and Mmg, whose
# finite element stack it does not use, so that it builds where they are not installed. It reads
# the vessel sets through `vessels` without that crate's feature `mesh` (the mesher's domain),
# which would bring them in through `mesher`.
#
# Fails, naming the crate, if the normal dependencies of `voxel` hold one of petsc, mesher, ceed
# or mmg (any crate whose name contains one), and fails if `vessels` does not build without its
# default features. Exits nonzero on any failure.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

tree=$(cargo tree -p voxel -e normal --prefix none --format '{p}')
found=$(grep -E '^[^ ]*(petsc|mesher|ceed|mmg)' <<<"$tree" | sort -u || true)
if [[ -n "$found" ]]; then
  echo "crates/voxel depends on the finite element stack, it must not:" >&2
  while read -r crate; do echo "  $crate" >&2; done <<<"$found"
  echo "see 'cargo tree -p voxel -e normal -i <crate>' for the path" >&2
  exit 1
fi
cargo check -p vessels --no-default-features --quiet
echo "voxel is free of petsc, mesher, ceed and mmg; vessels builds without the feature mesh"
