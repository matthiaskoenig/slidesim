#!/usr/bin/env bash
# The setup of voxstrata on a Slurm cluster (docs/slurm.md), on the login node: installs
# rustup with the toolchain of rust-toolchain.toml and wasi-sdk into VOXSTRATA_PREFIX of the site
# settings (scripts/slurm/site.env), fetches the pinned sources of the native dependencies and the
# crates, then submits the build job (build.sbatch). Only downloads run here; the build runs on a
# compute node, which needs no network. Running it again skips what is there, fetches what a git
# pull changed and submits a new build: run it after every pull.
# Usage: scripts/slurm/setup.sh [--no-build]
set -euo pipefail

BUILD=1
case "${1:-}" in
  "") ;;
  --no-build) BUILD=0 ;;
  *) echo "usage: $0 [--no-build]" >&2; exit 2 ;;
esac

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=SCRIPTDIR/lib.sh
. "$REPO/scripts/slurm/lib.sh"
site_load "$REPO"
site_env
mkdir -p "$VOXSTRATA_PREFIX" "$RUNS_DIR" "$LOG_DIR" "$XDG_CACHE_HOME"

# rustup, without a default toolchain and without touching the shell's profile: the scripts put
# CARGO_HOME/bin on PATH themselves. rustup-init is checked against the sha256 rustup publishes.
if [[ ! -x "$CARGO_HOME/bin/rustup" ]]; then
  echo "==> rustup into $CARGO_HOME (RUSTUP_HOME $RUSTUP_HOME)"
  tmp="$(mktemp -d "$VOXSTRATA_PREFIX/rustup-init.XXXXXXXX")"
  url=https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init
  curl -fsSL -o "$tmp/rustup-init" "$url"
  sha256="$(curl -fsSL "$url.sha256" | cut -d' ' -f1)"
  echo "$sha256  $tmp/rustup-init" | sha256sum --check --quiet
  chmod +x "$tmp/rustup-init"
  "$tmp/rustup-init" -y --no-modify-path --profile minimal --default-toolchain none
  rm -rf "$tmp"
fi
# The toolchain of rust-toolchain.toml, which the repository's cargo calls use.
echo "==> Rust toolchain of rust-toolchain.toml"
(cd "$REPO" && rustup toolchain install && rustc --version)

# wasi-sdk at the version and sha256 of deps/versions.env: bindgen uses its libclang for the
# native bindings too (docs/installation.md). Unpacked beside its place and moved there whole, with
# a stamp of what it is, so that neither a broken download nor a version bump leaves a wrong one.
# shellcheck source=SCRIPTDIR/../../deps/versions.env
. "$REPO/deps/versions.env"
wasi_stamp="wasi-sdk $WASI_SDK_VERSION $WASI_SDK_SHA256"
if [[ "$(cat "$WASI_SDK_PATH/voxstrata.stamp" 2>/dev/null || true)" != "$wasi_stamp" ]]; then
  echo "==> wasi-sdk $WASI_SDK_VERSION into $WASI_SDK_PATH"
  tmp="$(mktemp -d "$VOXSTRATA_PREFIX/wasi-sdk.XXXXXXXX")"
  releases=https://github.com/WebAssembly/wasi-sdk/releases/download
  curl -fsSL -o "$tmp/wasi-sdk.tar.gz" \
    "$releases/wasi-sdk-${WASI_SDK_VERSION%%.*}/wasi-sdk-${WASI_SDK_VERSION}-x86_64-linux.tar.gz"
  echo "$WASI_SDK_SHA256  $tmp/wasi-sdk.tar.gz" | sha256sum --check --quiet
  mkdir "$tmp/wasi-sdk"
  tar xzf "$tmp/wasi-sdk.tar.gz" --strip-components=1 -C "$tmp/wasi-sdk"
  echo "$wasi_stamp" >"$tmp/wasi-sdk/voxstrata.stamp"
  rm -rf "$WASI_SDK_PATH"
  mv "$tmp/wasi-sdk" "$WASI_SDK_PATH"
  rm -rf "$tmp"
fi

# The pinned sources of PETSc, libCEED and their packages, and the crates: the build job then
# needs no network.
echo "==> sources of the native dependencies"
"$REPO/scripts/deps/fetch.sh"
echo "==> crates"
(cd "$REPO" && cargo fetch --locked)

if [[ "$BUILD" == 1 ]]; then
  "$REPO/scripts/slurm/submit.sh" build
fi
