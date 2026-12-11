#!/usr/bin/env bash
# Dependency check of the voxel engine: crates/voxel depends on none of the finite element stack
# (petsc, ceed, mmg, mesher, pde, parallel, cells, simulation, mesh and their -sys crates), so that
# it builds where PETSc, libCEED and Mmg are not installed. It reads the vessel sets through
# `vessels` without that crate's feature `mesh` (the mesher's domain), which would bring them in
# through `mesher`. The lobule geometry (crates/lobules), which the voxel engine cuts its grid
# from, is free of the stack too.
#
# Fails, naming the crate, if the normal dependencies of `voxel` or of `lobules` hold a crate of
# the families petsc, ceed or mmg (a name that is one of them or starts with it and `-` or `_`:
# petsc, petsc-sys, ceed, ceed-sys, mmg-sys) or one of the workspace crates mesher, mesh, pde,
# parallel, cells or simulation, each name matched whole (not `meshx` nor `cellsy`); and fails if
# `vessels` does not build without its default features. Exits nonzero on any failure.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

forbidden='^((petsc|ceed|mmg)([-_][A-Za-z0-9_-]+)?|mesher|mesh|pde|parallel|cells|simulation)$'
for root in voxel lobules; do
  # One crate per line, its name alone.
  names=$(cargo tree -p "$root" -e normal --prefix none --format '{p}' | cut -d' ' -f1 | sort -u)
  found=$(grep -E "$forbidden" <<<"$names" || true)
  if [[ -n "$found" ]]; then
    echo "crates/$root depends on the finite element stack, it must not:" >&2
    while read -r crate; do echo "  $crate" >&2; done <<<"$found"
    echo "see 'cargo tree -p $root -e normal -i <crate>' for the path" >&2
    exit 1
  fi
done
cargo check -p vessels --no-default-features --quiet
echo "voxel and lobules are free of the finite element stack;" \
  "vessels builds without the feature mesh"
