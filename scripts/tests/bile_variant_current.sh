#!/usr/bin/env bash
# Freshness check of the generated cell model testdata/models/gdeobdtpa_liver_bile.xml: it is
# scripts/models/bile_variant.py's output from testdata/models/gdeobdtpa_liver.xml, byte for byte,
# as the schemas are the contracts' (`schemas_are_current`). An edit of the plain model or of the
# script without regenerating the variant fails here, naming the command that regenerates it.
# Needs uv (the script's python-libsbml, pinned as in its header). Exits nonzero on any failure.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

plain=testdata/models/gdeobdtpa_liver.xml
variant=testdata/models/gdeobdtpa_liver_bile.xml
regenerate=(uv run --no-project --with python-libsbml==5.20.4 python3 scripts/models/bile_variant.py)
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
"${regenerate[@]}" "$plain" "$scratch/variant.xml"
if ! cmp -s "$scratch/variant.xml" "$variant"; then
  echo "$variant is not scripts/models/bile_variant.py's output from $plain; regenerate it:" >&2
  echo "  ${regenerate[*]} $plain $variant" >&2
  diff -u "$variant" "$scratch/variant.xml" | head -40 >&2 || true
  exit 1
fi
echo "$variant is current"
