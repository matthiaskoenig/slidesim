#!/usr/bin/env bash
# Assembles the live page, the lobule demo, with the browser build into a folder a static server
# serves:
#
# - the page of docs/demo/lobule (index.html), its simulation worker worker.mjs and its service
#   worker coi.js, which makes the page cross-origin isolated;
# - the viewer, built here (`npm run build --prefix viewer`), in viewer/: the page is the viewer
#   in live mode, `<slidesim-viewer live="./">`;
# - the JavaScript glue wasm/js/slidesim.mjs with its kernel pool (pool.mjs, kernel-worker.mjs)
#   and sbmlsim-core's compile.mjs and kernel.mjs in sbmlsim-core/;
# - slidesim.wasm, sbmlsim-core's compiler.wasm and mathlib.wasm;
# - the SBML of the SPT cell model (testdata/models/spt_liver_cell.xml).
#
# Usage: scripts/wasm/bundle.sh <out dir>
# Needs: scripts/wasm/build.sh (or build.sh --browser) first, and the viewer's packages
# (npm ci --prefix viewer). The docs workflow bundles into site/demo/lobule after the site is
# built; locally a folder under target/ is ignored by git.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${1:?usage: scripts/wasm/bundle.sh <out dir>}"
JS="$ROOT/deps/install/sbmlsim-js"
files=(
  "$ROOT/target/wasm/slidesim.wasm"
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

npm run build --prefix "$ROOT/viewer" --silent >/dev/null
mkdir -p "$OUT/sbmlsim-core"
rm -rf "$OUT/viewer"
cp -R "$ROOT/viewer/dist" "$OUT/viewer"
cp "$ROOT"/docs/demo/lobule/{index.html,worker.mjs,coi.js} "$OUT/"
cp "$ROOT"/wasm/js/{slidesim.mjs,pool.mjs,kernel-worker.mjs} "$OUT/"
cp "$ROOT/wasm/js/sbmlsim-core/compile.mjs" "$ROOT/wasm/js/sbmlsim-core/kernel.mjs" "$OUT/sbmlsim-core/"
cp "$ROOT/target/wasm/slidesim.wasm" "$JS/compiler.wasm" "$JS/mathlib.wasm" "$OUT/"
cp "$ROOT/testdata/models/spt_liver_cell.xml" "$OUT/"
echo "the lobule demo in $OUT ($(du -sh "$OUT" | cut -f1))"
