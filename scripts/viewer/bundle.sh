#!/usr/bin/env bash
# Assembles the viewer's page of the site with a result/2 store into a folder a static server
# serves:
#
# - the page of docs/viewer/<page> (index.html; `app`, the default, or `app3d`, the page of the 3D
#   example), the viewer on `example/result.zarr` by default;
# - the viewer, built here (`npm run build --prefix viewer`), in viewer/;
# - the store, copied to example/result.zarr.
#
# Usage: scripts/viewer/bundle.sh <out dir> <result.zarr> [<page>]
# Needs: the viewer's packages (npm ci --prefix viewer). The docs workflow bundles the store of
# testdata/studies/lobules/viewer_example.study.json (a run of `slidesim run`) into
# site/viewer/app and that of testdata/studies/lobules3d/viewer_example.study.json with the page
# app3d into site/viewer/app3d after the site is built; the end-to-end tests bundle synthetic
# stores. No process it starts outlives it (scripts/lib/proc.sh).
# shellcheck source=scripts/lib/proc.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib/proc.sh"
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
USAGE="usage: scripts/viewer/bundle.sh <out dir> <result.zarr> [<page>]"
OUT="${1:?$USAGE}"
STORE="${2:?$USAGE}"
PAGE="${3:-app}"
[[ -f "$ROOT/docs/viewer/$PAGE/index.html" ]] ||
  { echo "no page docs/viewer/$PAGE/index.html (app or app3d)" >&2; exit 2; }
[[ -f "$STORE/zarr.json" ]] || { echo "no result/2 store at $STORE (no zarr.json)" >&2; exit 2; }
grep -q '"version": *"result/2"' "$STORE/zarr.json" || {
  echo "no result/2 store at $STORE (another version in zarr.json: rerun the study)" >&2
  exit 2
}
[[ -d "$ROOT/viewer/node_modules" ]] ||
  { echo "no viewer/node_modules: run npm ci --prefix viewer" >&2; exit 2; }

# in the background, waited for: a signal reaches the traps of proc.sh at once, which end the
# build's processes too
npm run build --prefix "$ROOT/viewer" --silent >/dev/null &
wait "$!"
mkdir -p "$OUT/example"
rm -rf "$OUT/viewer" "$OUT/example/result.zarr"
cp -R "$ROOT/viewer/dist" "$OUT/viewer"
cp "$ROOT/docs/viewer/$PAGE/index.html" "$OUT/"
cp -R "$STORE" "$OUT/example/result.zarr"
echo "the viewer's page in $OUT ($(du -sh "$OUT" | cut -f1))"
