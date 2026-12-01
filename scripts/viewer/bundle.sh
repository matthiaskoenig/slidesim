#!/usr/bin/env bash
# Assembles the viewer's page of the site with a result/2 store into a folder a static server
# serves:
#
# - the page of docs/viewer/app (index.html), the viewer on `example/result.zarr` by default;
# - the viewer, built here (`npm run build --prefix viewer`), in viewer/;
# - the store, copied to example/result.zarr.
#
# Usage: scripts/viewer/bundle.sh <out dir> <result.zarr>
# Needs: the viewer's packages (npm ci --prefix viewer). The docs workflow bundles the store of
# testdata/studies/lobules/viewer_example.study.json (a run of `slidesim run`) into
# site/viewer/app after the site is built; the end-to-end tests bundle a synthetic store. No
# process it starts outlives it (scripts/lib/proc.sh).
# shellcheck source=scripts/lib/proc.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib/proc.sh"
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${1:?usage: scripts/viewer/bundle.sh <out dir> <result.zarr>}"
STORE="${2:?usage: scripts/viewer/bundle.sh <out dir> <result.zarr>}"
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
cp "$ROOT/docs/viewer/app/index.html" "$OUT/"
cp -R "$STORE" "$OUT/example/result.zarr"
echo "the viewer's page in $OUT ($(du -sh "$OUT" | cut -f1))"
