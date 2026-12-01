#!/usr/bin/env bash
# The checks before a push: what CI runs (.github/workflows/ci.yml) and what it leaves to a
# local run, against the native-check dependencies.
#
# 1. the format, the process hygiene of the scripts (scripts/tests/proc_kill.sh), the lint of the
#    workflows of CI (actionlint, with uvx), the tests of the Python scripts (pytest, with uvx)
#    and Clippy;
# 2. the full test suite (the default profile of .config/nextest.toml; CI runs the profile ci,
#    the fast tests), the doctests and the API docs without warnings (`cargo doc`, broken or
#    private links fail);
# 3. the heavy quality sweeps of the mesher, ignored in the debug test run, in a release build:
#    the 2D one (quality_sweep_heavy: rings 2 to 4, about 30 meshes) and the 3D meshes of more
#    than 10^5 tetrahedra (tests/volume.rs: the default one-lobule slab, rings 1, the specs at the
#    edge of the contract);
# 4. the test of the scaling study's script (scripts/bench/test_scaling.sh, on stand-ins), and
#    ShellCheck and Ruff on the scripts and the strict build of the documentation (zensical, as
#    the job docs of CI), when uvx is there;
# 5. the browser build when its prerequisites are there (deps/install/wasi and wasi-sdk, see
#    docs/development.md): scripts/wasm/build.sh, the format and Clippy of its crates, the tests
#    of wasm/host and, when the packages of wasm/js are installed (npm ci --prefix wasm/js), its
#    type check and its Node tests;
# 6. the viewer when its packages are installed (npm ci --prefix viewer): its lint, its type check
#    and its unit and end-to-end tests (Playwright's Chromium: cd viewer && npx playwright install
#    chromium), among them those against stores of the release build of slidesim and those of
#    the live page on the browser build of 5, and its timing gates (the Playwright project perf,
#    on the machine's GPU where it has one; not in CI).
#
# Usage: scripts/check.sh [--ci]
#   --ci: only what the job check of CI runs, as it runs it (1, the profile ci with the doctests
#   and the API docs, debug builds with line tables only).
# Every step runs through `run_sim` of scripts/lib/proc.sh: on the CPUs PROC_CPUS (default 0-9)
# at nice 10, with a wall-clock limit, and no process left behind when the script ends. The tests
# run on 4 threads (TEST_THREADS); the tests which start mpiexec run alone, on at most 4
# processes, within PROC_CPUS (no binding by mpiexec: test-support's `Mpiexec::command` passes
# `--bind-to none`, and run_sim tells Open MPI not to bind).
# shellcheck source=scripts/lib/proc.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib/proc.sh"
set -euo pipefail

CI_ONLY=0
case "${1:-}" in
  "") ;;
  --ci) CI_ONLY=1 ;;
  *) echo "usage: scripts/check.sh [--ci]" >&2; exit 2 ;;
esac

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
TEST_THREADS="${TEST_THREADS:-4}"

# The timeouts of the tests on a loaded machine: a run of a program in a test (test-support's
# `timeout`) gets 5 min times the 1-minute load per CPU when it starts. nextest's slow-timeout
# and the limit of each step are backstops for a hang in a test's own process, and the load may
# rise while the suite runs: their factor is the load per CPU of PROC_CPUS now, rounded up, and
# at least 3 (CHECK_TIMEOUT_SCALE overrides it). The runs get the same least factor, and at most
# a minute less than nextest's limit of a test (10 periods), so that their own kill comes first.
cpus=0
IFS=, read -ra ranges <<<"$PROC_CPUS"
for range in "${ranges[@]}"; do
  cpus=$((cpus + ${range#*-} - ${range%-*} + 1))
done
read -r load _ </proc/loadavg
CHECK_TIMEOUT_SCALE="${CHECK_TIMEOUT_SCALE:-$(awk -v l="$load" -v n="$cpus" \
  'BEGIN { s = int(l / n); if (s < l / n) s++; if (s < 3) s = 3; print s }')}"
echo "==> backstop timeouts times $CHECK_TIMEOUT_SCALE (load $load on $cpus CPUs)"
export SLIDESIM_TEST_TIMEOUT_SCALE=$CHECK_TIMEOUT_SCALE
export SLIDESIM_TEST_TIMEOUT_MAX=$((600 * CHECK_TIMEOUT_SCALE - 60))
LIMIT="${LIMIT:-$((60 * CHECK_TIMEOUT_SCALE))m}"
# .config/nextest.toml with each slow-timeout period scaled (terminate-after counts periods).
NEXTEST_CONFIG=target/check/nextest.toml
mkdir -p target/check
CHECK_TIMEOUT_SCALE=$CHECK_TIMEOUT_SCALE perl -pe \
  's/period = "(\d+)s"/"period = \"" . $1 * $ENV{CHECK_TIMEOUT_SCALE} . "s\""/e' \
  .config/nextest.toml >"$NEXTEST_CONFIG"
STARTED=$SECONDS

# step <name> <cmd...>: the command through run_sim, with its name and wall time.
step() {
  local name=$1 start=$SECONDS
  shift
  echo "==> $name"
  run_sim "$LIMIT" "$@"
  echo "    $name: $((SECONDS - start)) s"
}

[[ -f deps/install/native-check/env.sh ]] ||
  { echo "no deps/install/native-check: run scripts/deps/build-native.sh check" >&2; exit 2; }
# shellcheck source=/dev/null
. deps/install/native-check/env.sh

if [[ "$CI_ONLY" == 1 ]]; then
  # As the env of .github/workflows/ci.yml (its own artifacts beside those of the full debuginfo).
  export CARGO_PROFILE_DEV_DEBUG=line-tables-only
fi

step format cargo fmt --all --check
step "process hygiene" bash scripts/tests/proc_kill.sh
# The workflows of CI: an invalid one (a YAML error, an unknown key or expression) runs no job.
command -v uvx >/dev/null || { echo "no uvx: it runs the workflow lint (actionlint)" >&2; exit 2; }
step "workflow lint" uvx --from actionlint-py==1.7.12.25 actionlint .github/workflows/*.yml
step "script tests" uvx --with numpy --with matplotlib pytest -q scripts/tests/test_render_vtu.py
step clippy cargo clippy --workspace --all-targets -- -D warnings
if [[ "$CI_ONLY" == 1 ]]; then
  step "tests (profile ci)" cargo nextest run --workspace --config-file "$NEXTEST_CONFIG" \
    --profile ci --no-tests=pass --test-threads "$TEST_THREADS"
else
  step "tests (full suite)" cargo nextest run --workspace --config-file "$NEXTEST_CONFIG" \
    --test-threads "$TEST_THREADS"
fi
step doctests cargo test --doc --workspace
step rustdoc env RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --workspace --quiet

if [[ "$CI_ONLY" == 0 ]]; then
  step "scaling script" bash scripts/bench/test_scaling.sh
  step "heavy mesher sweep" cargo test --release --locked -p mesher --test lobules -- \
    --ignored --exact quality_sweep_heavy
  step "heavy 3D mesher sweep" cargo test --release --locked -p mesher --test volume -- \
    --ignored --exact lobule_3d_quality_heavy ring_1_faces_are_tagged_and_connected \
    edge_specs_mesh_or_refuse --nocapture --test-threads 1

  if command -v uvx >/dev/null; then
    mapfile -t shell_scripts < <(git ls-files '*.sh')
    mapfile -t python_scripts < <(git ls-files '*.py')
    step shellcheck uvx --from shellcheck-py shellcheck -x "${shell_scripts[@]}"
    step ruff uvx ruff check "${python_scripts[@]}"
    # As the job docs of .github/workflows/docs.yml: --strict fails on any warning, such as a
    # link to a page outside the site (docs/superpowers is excluded from it).
    step "docs build" uvx --from zensical==0.1.3 zensical build --clean --strict
  else
    echo "==> shellcheck, ruff and the docs build skipped: no uvx"
  fi

  WASI_SDK_PATH="${WASI_SDK_PATH:-$HOME/opt/wasi-sdk}"
  if [[ -f deps/install/wasi/env.sh && -x "$WASI_SDK_PATH/bin/clang" ]]; then
    export WASI_SDK_PATH
    step "browser build" bash scripts/wasm/build.sh
    step "format of the browser build" cargo fmt --manifest-path crates/slidesim-wasm/Cargo.toml \
      --check
    step "format of the host" cargo fmt --manifest-path wasm/host/Cargo.toml --check
    (
      # shellcheck source=/dev/null
      . deps/install/wasi/env.sh
      step "clippy of the browser crates" env CARGO_TARGET_DIR=target/wasm cargo clippy --locked \
        --target wasm32-wasip1 -p simulation -p cells -p maps --no-default-features --lib -- \
        -D warnings
      step "clippy of slidesim-wasm" env CARGO_TARGET_DIR=target/wasm cargo clippy --locked \
        --target wasm32-wasip1 --manifest-path crates/slidesim-wasm/Cargo.toml --release \
        --all-features -- -D warnings
    )
    step "clippy of the host" env CARGO_TARGET_DIR=target/wasm/host cargo clippy \
      --manifest-path wasm/host/Cargo.toml --all-targets --locked -- -D warnings
    # Open MPI's hwloc without its GL probe (the X server), as in CI.
    step "host tests" env CARGO_TARGET_DIR=target/wasm/host HWLOC_COMPONENTS=-gl cargo test \
      --manifest-path wasm/host/Cargo.toml --locked
    if [[ -d wasm/js/node_modules ]]; then
      step "type check of slidesim.d.ts" npm run typecheck --prefix wasm/js
      step "Node tests" env HWLOC_COMPONENTS=-gl npm test --prefix wasm/js
    else
      echo "==> tests of wasm/js skipped: no wasm/js/node_modules (npm ci --prefix wasm/js)"
    fi
  else
    echo "==> browser build skipped: no deps/install/wasi or no wasi-sdk at $WASI_SDK_PATH"
  fi

  if [[ -d viewer/node_modules ]]; then
    # zarr_source_matches_slidesim_run and renders_a_slidesim_run read stores of
    # target/release/slidesim, which the job viewer of CI lacks; e2e/live.spec.ts bundles the
    # browser build of 5 (the job wasm of CI runs it); the timing gates are local only.
    step "release build of slidesim" cargo build --release --locked -p slidesim
    step "lint of the viewer" npm run lint --prefix viewer
    step "type check of the viewer" npm run typecheck --prefix viewer
    step "viewer tests" env HWLOC_COMPONENTS=-gl npm test --prefix viewer
    step "viewer end-to-end tests" env HWLOC_COMPONENTS=-gl npm run e2e --prefix viewer
    step "viewer timing gates" env HWLOC_COMPONENTS=-gl npm run e2e:perf --prefix viewer
  else
    echo "==> viewer checks skipped: no viewer/node_modules (npm ci --prefix viewer)"
  fi
fi

echo "all checks passed in $((SECONDS - STARTED)) s"
