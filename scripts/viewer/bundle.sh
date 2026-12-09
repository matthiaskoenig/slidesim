#!/usr/bin/env bash
# Assembles a viewer's page of the site with a result/2 store into the viewer's folder of a site
# (site/viewer), which a static server serves:
#
# - the page of docs/viewer/<page> (index.html; `app`, the viewer's page, `app3d`, the page of
#   the 3D example, `vessels`, that of the vessel tree example, or `voxel`, the voxel viewer's
#   page on a result/3 store) in <page>/, the viewer on
#   `example/result.zarr` by default;
# - the viewer, built here (`npm run build --prefix viewer`), in <page>/viewer/;
# - the store, copied to <page>/example/result.zarr;
# - the colour scheme and styles every page loads from the folder above it, docs/viewer/page.js
#   and docs/viewer/page.css, as the site's build puts them there.
#
# Usage: scripts/viewer/bundle.sh <viewer dir> <page> <result.zarr>
# Needs: the viewer's packages (npm ci --prefix viewer). The docs workflow bundles the store of
# testdata/studies/lobules/viewer_example.study.json (a run of `slidesim run`) with the page app,
# that of testdata/studies/lobules3d/viewer_example.study.json with the page app3d and that of
# testdata/studies/vessels/vessels_10_ged.study.json (the asset of a release,
# scripts/examples/vessels_ged.sh) with the page vessels into site/viewer after the site is
# built; the end-to-end tests bundle synthetic stores. No process
# it starts outlives it (scripts/lib/proc.sh).
# shellcheck source=scripts/lib/proc.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib/proc.sh"
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
USAGE="usage: scripts/viewer/bundle.sh <viewer dir> <page> <result.zarr>"
DIR="${1:?$USAGE}"
PAGE="${2:?$USAGE}"
STORE="${3:?$USAGE}"
[[ "$PAGE" =~ ^[a-z0-9]+$ && -f "$ROOT/docs/viewer/$PAGE/index.html" ]] ||
  { echo "no page docs/viewer/$PAGE/index.html (app, app3d, vessels or voxel)" >&2; exit 2; }
[[ -f "$STORE/zarr.json" ]] || { echo "no store at $STORE (no zarr.json)" >&2; exit 2; }
# the page voxel shows a result/3 store of the voxel engine, the others a result/2 store
if [[ "$PAGE" == voxel ]]; then
  grep -q '"contract": *"result/3"' "$STORE/zarr.json" || {
    echo "no result/3 store at $STORE (another contract in zarr.json: rerun the study)" >&2
    exit 2
  }
else
  grep -q '"version": *"result/2"' "$STORE/zarr.json" || {
    echo "no result/2 store at $STORE (another version in zarr.json: rerun the study)" >&2
    exit 2
  }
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
echo "the viewer's page $PAGE in $OUT ($(du -sh "$OUT" | cut -f1))"
