#!/usr/bin/env bash
# Dependency check of the voxel engine: crates/voxel depends on none of the finite element stack
# (petsc, ceed, mmg, mesher, pde, parallel, cells, simulation, mesh and their -sys crates), so that
# it builds where PETSc, libCEED and Mmg are not installed. It reads the vessel sets through
# `vessels` without that crate's feature `mesh` (the mesher's domain), which would bring them in
# through `mesher`.
#
# Fails, naming the crate, if the normal dependencies of `voxel` hold one of the workspace crates
# petsc, petsc-sys, ceed, ceed-sys, mmg-sys, mesher, mesh, pde, parallel, cells or simulation, or
# any crate whose name contains petsc, ceed or mmg; and fails if `vessels` does not build without
# its default features. Exits nonzero on any failure.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

tree=$(cargo tree -p voxel -e normal --prefix none --format '{p}')
forbidden='^([^ ]*(petsc|ceed|mmg)[^ ]*|mesher|mesh|pde|parallel|cells|simulation) '
found=$(grep -E "$forbidden" <<<"$tree" | sort -u || true)
if [[ -n "$found" ]]; then
  echo "crates/voxel depends on the finite element stack, it must not:" >&2
  while read -r crate; do echo "  $crate" >&2; done <<<"$found"
  echo "see 'cargo tree -p voxel -e normal -i <crate>' for the path" >&2
  exit 1
fi
cargo check -p vessels --no-default-features --quiet
echo "voxel is free of the finite element stack; vessels builds without the feature mesh"
