#!/usr/bin/env bash
# Assembles the live page, the lobule demo, with the browser build into a site a static server
# serves, as the documentation's site has it: the page in <site>/demo/lobule/ with
#
# - the page of docs/demo/lobule (index.html), its simulation worker worker.mjs and its service
#   worker coi.js, which makes the page cross-origin isolated;
# - the viewer, built here (`npm run build --prefix viewer`), in viewer/: the page is the viewer
#   in live mode, `<voxstrata-viewer live="./">`;
# - the JavaScript glue wasm/js/voxstrata.mjs with its kernel pool (pool.mjs, kernel-worker.mjs)
#   and sbmlsim-core's compile.mjs and kernel.mjs in sbmlsim-core/;
# - voxstrata.wasm, sbmlsim-core's compiler.wasm and mathlib.wasm;
# - the SBML of the SPT cell model (testdata/models/spt_liver_cell.xml);
#
# and the colour scheme and styles the page loads from the viewer's folder of the site,
# docs/viewer/page.js and docs/viewer/page.css, in <site>/viewer/, as the site's build puts them
# there.
#
# Usage: scripts/wasm/bundle.sh <site dir>
# Needs: scripts/wasm/build.sh (or build.sh --browser) first, and the viewer's packages
# (npm ci --prefix viewer). The docs workflow bundles into a folder of its own and adds its
# demo/lobule to the site after the site is built; locally a folder under target/ is ignored by
# git. No process it starts outlives it (scripts/lib/proc.sh): the end-to-end tests run it with a
# time limit.
# shellcheck source=scripts/lib/proc.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib/proc.sh"
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SITE="${1:?usage: scripts/wasm/bundle.sh <site dir>}"
OUT="$SITE/demo/lobule"
JS="$ROOT/deps/install/sbmlsim-js"
files=(
  "$ROOT/target/wasm/voxstrata.wasm"
  "$JS/compiler.wasm"
  "$JS/mathlib.wasm"
  "$ROOT/wasm/js/sbmlsim-core/compile.mjs"
  "$ROOT/wasm/js/sbmlsim-core/kernel.mjs"
)
for file in "${files[@]}"; do
  [[ -f "$file" ]] || { echo "no $file: run scripts/wasm/build.sh" >&2; exit 2; }
done
[[ -d "$ROOT/viewer/node_modules" ]] ||
  { echo "no viewer/node_modules: run npm ci --prefix viewer" >&2; exit 2; }

# in the background, waited for: a signal reaches the traps of proc.sh at once, which end the
# build's processes too
npm run build --prefix "$ROOT/viewer" --silent >/dev/null &
wait "$!"
mkdir -p "$OUT/sbmlsim-core" "$SITE/viewer"
rm -rf "$OUT/viewer"
cp -R "$ROOT/viewer/dist" "$OUT/viewer"
cp "$ROOT"/docs/demo/lobule/{index.html,worker.mjs,coi.js} "$OUT/"
cp "$ROOT"/wasm/js/{voxstrata.mjs,pool.mjs,kernel-worker.mjs} "$OUT/"
cp "$ROOT/wasm/js/sbmlsim-core/compile.mjs" "$ROOT/wasm/js/sbmlsim-core/kernel.mjs" "$OUT/sbmlsim-core/"
cp "$ROOT/target/wasm/voxstrata.wasm" "$JS/compiler.wasm" "$JS/mathlib.wasm" "$OUT/"
cp "$ROOT/testdata/models/spt_liver_cell.xml" "$OUT/"
cp "$ROOT/docs/viewer/page.js" "$ROOT/docs/viewer/page.css" "$SITE/viewer/"
echo "the lobule demo in $OUT ($(du -sh "$OUT" | cut -f1))"
