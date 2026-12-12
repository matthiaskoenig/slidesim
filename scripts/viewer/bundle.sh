#!/usr/bin/env bash
# Assembles a viewer's page of the site with a result/4 store into the viewer's folder of a site
# (site/viewer), which a static server serves:
#
# - the page of docs/viewer/<page> (index.html; `app`, the viewer's page, `app3d`, the page of
#   the 3D example, `vessels`, that of the vessel tree example, or `voxel`, the voxel viewer's
#   page on a result/5 store) in <page>/, the viewer on
#   `example/result.zarr` by default;
# - the viewer, built here (`npm run build --prefix viewer`), in <page>/viewer/;
# - the store, copied to <page>/example/result.zarr;
# - for the page voxel, any further stores given as <name>=<result.zarr>, each copied to
#   <page>/<name>/result.zarr (the runs its page offers, `?store=<name>/result.zarr`);
# - the colour scheme and styles every page loads from the folder above it, docs/viewer/page.js
#   and docs/viewer/page.css, as the site's build puts them there.
#
# Usage: scripts/viewer/bundle.sh <viewer dir> <page> <result.zarr> [<name>=<result.zarr> ...]
# Needs: the viewer's packages (npm ci --prefix viewer). The docs workflow bundles the store of
# testdata/studies/lobules/viewer_example.study.json (a run of `voxstrata run`) with the page app,
# that of testdata/studies/lobules3d/viewer_example.study.json with the page app3d and that of
# testdata/studies/vessels/vessels_10_ged.study.json (the asset of a release,
# scripts/examples/vessels_ged.sh) with the page vessels into site/viewer after the site is
# built; the end-to-end tests bundle synthetic stores. No process
# it starts outlives it (scripts/lib/proc.sh).
# shellcheck source=scripts/lib/proc.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib/proc.sh"
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
USAGE="usage: scripts/viewer/bundle.sh <viewer dir> <page> <result.zarr> [<name>=<result.zarr> ...]"
DIR="${1:?$USAGE}"
PAGE="${2:?$USAGE}"
STORE="${3:?$USAGE}"
shift 3
RUNS=("$@")
[[ "$PAGE" =~ ^[a-z0-9]+$ && -f "$ROOT/docs/viewer/$PAGE/index.html" ]] ||
  { echo "no page docs/viewer/$PAGE/index.html (app, app3d, vessels or voxel)" >&2; exit 2; }
[[ -f "$STORE/zarr.json" ]] || { echo "no store at $STORE (no zarr.json)" >&2; exit 2; }
# the page voxel shows result/5 stores of the voxel engine, the others a result/4 store
if [[ "$PAGE" == voxel ]]; then
  for store in "$STORE" "${RUNS[@]#*=}"; do
    [[ -f "$store/zarr.json" ]] || { echo "no store at $store (no zarr.json)" >&2; exit 2; }
    grep -q '"contract": *"result/5"' "$store/zarr.json" || {
      # a store written before the rename holds its record under the old key
      if grep -q '"slidesim"' "$store/zarr.json"; then # voxstrata-rename: keep
        old="result/3, written by slidesim: rerun it with voxstrata" # voxstrata-rename: keep
        echo "no result/5 store at $store: $old" >&2
      else
        echo "no result/5 store at $store (another contract in zarr.json: rerun the study)" >&2
      fi
      exit 2
    }
  done
  for run in "${RUNS[@]}"; do
    name="${run%%=*}"
    [[ "$run" == *=* && "$name" =~ ^[a-z0-9][a-z0-9-]*$ && "$name" != example &&
      "$name" != viewer ]] || {
      echo "not <name>=<result.zarr> of a name of a-z, 0-9 and -, nor example or viewer: $run" >&2
      exit 2
    }
  done
else
  grep -q '"version": *"result/4"' "$STORE/zarr.json" || {
    if grep -q '"version": *"result/2"' "$STORE/zarr.json"; then # voxstrata-rename: keep
      old="result/2, written by slidesim: rerun it with voxstrata" # voxstrata-rename: keep
      echo "no result/4 store at $STORE: $old" >&2
    else
      echo "no result/4 store at $STORE (another version in zarr.json: rerun the study)" >&2
    fi
    exit 2
  }
  [[ ${#RUNS[@]} -eq 0 ]] || { echo "only the page voxel takes further stores" >&2; exit 2; }
fi
[[ -d "$ROOT/viewer/node_modules" ]] ||
  { echo "no viewer/node_modules: run npm ci --prefix viewer" >&2; exit 2; }

# in the background, waited for: a signal reaches the traps of proc.sh at once, which end the
# build's processes too
npm run build --prefix "$ROOT/viewer" --silent >/dev/null &
wait "$!"
OUT="$DIR/$PAGE"
mkdir -p "$OUT/example"
rm -rf "$OUT/viewer" "$OUT/example/result.zarr"
cp -R "$ROOT/viewer/dist" "$OUT/viewer"
cp "$ROOT/docs/viewer/$PAGE/index.html" "$OUT/"
cp "$ROOT/docs/viewer/page.js" "$ROOT/docs/viewer/page.css" "$DIR/"
cp -R "$STORE" "$OUT/example/result.zarr"
for run in "${RUNS[@]}"; do
  name="${run%%=*}"
  rm -rf "${OUT:?}/$name"
  mkdir -p "$OUT/$name"
  cp -R "${run#*=}" "$OUT/$name/result.zarr"
done
echo "the viewer's page $PAGE in $OUT ($(du -sh "$OUT" | cut -f1))"
