#!/usr/bin/env bash
# The checks of voxstrata, in two tiers (docs/development.md, Tests):
#
# - `--fast`, the checks of each development task, a few minutes with a warm build: 1 and 2
#   below with the fast tests (the profile fast of .config/nextest.toml, what CI runs), ShellCheck
#   and Ruff, the strict build of the documentation (a second or two; it fails on a broken link
#   or anchor), and the lint, the type check and the unit tests of the viewer when its packages
#   are installed;
# - without an option, the checks before a pull request: what CI runs (.github/workflows/ci.yml)
#   and what it leaves to a local run, against the native-check dependencies:
#
# 1. the format, the width of the comments rustfmt does not rewrap
#    (scripts/tests/comment_width.py), the process hygiene of the scripts
#    (scripts/tests/proc_kill.sh), the CPUs of the tests in .config/nextest.toml
#    (scripts/tests/nextest_config.py), no old name outside the records
#    (scripts/rename/voxstrata.py --check), the lint of the workflows of CI (actionlint, with
#    ShellCheck on their scripts), the tests of the Python scripts (pytest), the generated cell
#    model of the bile phase against its generator (scripts/tests/bile_variant_current.sh), Clippy
#    and the dependencies of the voxel engine and of the lobule geometry, free of the finite
#    element stack (PETSc, libCEED, Mmg, the mesher, pde, parallel, cells, simulation;
#    scripts/tests/voxel_deps.sh);
# 2. the full test suite (the default profile of .config/nextest.toml; CI runs the profile ci,
#    the fast tests, those which take several CPUs alone), the doctests and the API docs without
#    warnings (`cargo doc`, broken or private links fail);
# 3. the heavy quality sweeps of the mesher, ignored in the debug test run, in a release build:
#    the 2D one (quality_sweep_heavy_*: rings 1 to 4, 22 meshes) and the 3D meshes of more than
#    10^5 tetrahedra (tests/volume.rs: the default one-lobule slab, a tall cylinder, rings 1, the
#    specs at the edge of the contract), its tests beside each other, and the sweeps beside the
#    steps 4 to 6;
# 4. the test of the scaling study's script (scripts/bench/test_scaling.sh, on stand-ins),
#    ShellCheck and Ruff on the scripts and the strict build of the documentation (zensical, as
#    the job docs of CI);
# 5. the browser build when its prerequisites are there (deps/install/wasi and wasi-sdk, see
#    docs/development.md): scripts/wasm/build.sh, the format and Clippy of its crates, the tests
#    of wasm/host and, when the packages of wasm/js are installed (npm ci --prefix wasm/js), its
#    type check and its Node tests;
# 6. the viewer when its packages are installed (npm ci --prefix viewer): its lint, its type check
#    and its unit and end-to-end tests (Playwright's Chromium: cd viewer && npx playwright install
#    chromium), among them those against stores of the release build of voxstrata and those of
#    the live page on the browser build of 5, and its timing gates (the Playwright project perf,
#    on the machine's GPU where it has one; not in CI).
#
# Usage: scripts/check.sh [--fast | --ci]
#   --ci: only what the job check of CI runs, as it runs it (1, the profile ci with the doctests
#   and the API docs, debug builds with line tables only, 4 test threads).
#   --fast: see above.
# It needs uv (uvx runs actionlint, ShellCheck, pytest, Ruff and zensical at pinned versions or
# their latest) and the native-check dependencies.
# Every step runs through `run_sim` of scripts/lib/proc.sh: on the CPUs PROC_CPUS (default 0-9)
# at nice 10, with a wall-clock limit, and no process left behind when the script ends. nextest
# runs on as many test threads as PROC_CPUS has CPUs (4 with --ci; TEST_THREADS overrides it), each
# test taking as many as it has processes and threads (`threads-required` of .config/nextest.toml),
# within PROC_CPUS (no binding by mpiexec: test-support's `Mpiexec::command` passes
# `--bind-to none`, and run_sim tells Open MPI not to bind).
# shellcheck source=scripts/lib/proc.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib/proc.sh"
set -euo pipefail

CI_ONLY=0
FAST=0
case "${1:-}" in
  "") ;;
  --ci) CI_ONLY=1 ;;
  --fast) FAST=1 ;;
  *) echo "usage: scripts/check.sh [--fast | --ci]" >&2; exit 2 ;;
esac

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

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
# As many test threads as CPUs; with --ci the 4 of a CI runner, as CI runs it.
if [[ "$CI_ONLY" == 1 ]]; then
  TEST_THREADS="${TEST_THREADS:-4}"
else
  TEST_THREADS="${TEST_THREADS:-$cpus}"
fi
read -r load _ </proc/loadavg
CHECK_TIMEOUT_SCALE="${CHECK_TIMEOUT_SCALE:-$(awk -v l="$load" -v n="$cpus" \
  'BEGIN { s = int(l / n); if (s < l / n) s++; if (s < 3) s = 3; print s }')}"
echo "==> backstop timeouts times $CHECK_TIMEOUT_SCALE (load $load on $cpus CPUs)"
export VOXSTRATA_TEST_TIMEOUT_SCALE=$CHECK_TIMEOUT_SCALE
export VOXSTRATA_TEST_TIMEOUT_MAX=$((600 * CHECK_TIMEOUT_SCALE - 60))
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

command -v uvx >/dev/null || { echo "no uvx: install uv (docs/development.md)" >&2; exit 2; }
[[ -f deps/install/native-check/env.sh ]] ||
  { echo "no deps/install/native-check: run scripts/deps/build-native.sh check" >&2; exit 2; }
# shellcheck source=/dev/null
. deps/install/native-check/env.sh

if [[ "$CI_ONLY" == 1 ]]; then
  # As the env of .github/workflows/ci.yml (its own artifacts beside those of the full debuginfo).
  export CARGO_PROFILE_DEV_DEBUG=line-tables-only
fi

step format cargo fmt --all --check
# rustfmt wraps code at 100 columns and never rewraps a comment, so a comment past the limit
# passes `cargo fmt --check` (scripts/tests/comment_width.py).
step "comment width" python3 scripts/tests/comment_width.py
# No old name outside the records (scripts/rename/voxstrata.py; it lists what it finds).
step "rename check" python3 scripts/rename/voxstrata.py --check
step "process hygiene" bash scripts/tests/proc_kill.sh
# The lists of the tests on several CPUs (scripts/tests/nextest_config.py); before the full
# suite also every name in them a test of the built binaries.
if [[ "$CI_ONLY" == 0 && "$FAST" == 0 ]]; then
  step "nextest config" python3 scripts/tests/nextest_config.py --list
else
  step "nextest config" python3 scripts/tests/nextest_config.py
fi
# The workflows of CI: an invalid one (a YAML error, an unknown key or expression) runs no job.
# ShellCheck checks the scripts of their steps, as on the runners of CI, which have it.
step "workflow lint" uvx --from actionlint-py==1.7.12.25 --with shellcheck-py==0.11.0.1 \
  actionlint .github/workflows/*.yml
step "script tests" uvx --with numpy --with matplotlib pytest -q scripts/tests
# The generated bile variant of the gadoxetate cell model is its generator's output.
step "generated cell model" bash scripts/tests/bile_variant_current.sh
step clippy cargo clippy --workspace --all-targets -- -D warnings
# The voxel engine and the lobule geometry stay free of the finite element stack
# (scripts/tests/voxel_deps.sh).
step "voxel dependencies" bash scripts/tests/voxel_deps.sh
if [[ "$CI_ONLY" == 1 ]]; then
  step "tests (profile ci)" cargo nextest run --workspace --config-file "$NEXTEST_CONFIG" \
    --profile ci --no-tests=pass --test-threads "$TEST_THREADS"
elif [[ "$FAST" == 1 ]]; then
  step "tests (profile fast)" cargo nextest run --workspace --config-file "$NEXTEST_CONFIG" \
    --profile fast --no-tests=pass --test-threads "$TEST_THREADS"
else
  step "tests (full suite)" cargo nextest run --workspace --config-file "$NEXTEST_CONFIG" \
    --test-threads "$TEST_THREADS"
fi
step doctests cargo test --doc --workspace
step rustdoc env RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --workspace --quiet

mapfile -t shell_scripts < <(git ls-files '*.sh' '*.sbatch')
mapfile -t python_scripts < <(git ls-files '*.py')
# Ruff at one version for its lint and its format: a new release must not change either unseen
ruff=(uvx --from ruff==0.17.6 ruff)
if [[ "$FAST" == 1 ]]; then
  step shellcheck uvx --from shellcheck-py==0.11.0.1 shellcheck -x "${shell_scripts[@]}"
  step ruff "${ruff[@]}" check "${python_scripts[@]}"
  step "ruff format" "${ruff[@]}" format --check "${python_scripts[@]}"
  # As the full check below: zensical checks every link and its anchor, --strict fails on one.
  step "docs build" uvx --from zensical==0.1.3 zensical build --clean --strict
  if [[ -d viewer/node_modules ]]; then
    step "lint of the viewer" npm run lint --prefix viewer
    step "type check of the viewer" npm run typecheck --prefix viewer
    step "viewer tests" env HWLOC_COMPONENTS=-gl npm test --prefix viewer
  else
    echo "==> viewer checks skipped: no viewer/node_modules (npm ci --prefix viewer)"
  fi
elif [[ "$CI_ONLY" == 0 ]]; then
  step "scaling script" bash scripts/bench/test_scaling.sh
  # The ignored tests of the 2D and the 3D sweep, in release, with what they print of each mesh:
  # on 4 test threads, the longest first (their priority in .config/nextest.toml), they take as
  # long as the slab of one lobule alone, about 4 min. They run in the background on 4 of the
  # CPUs of PROC_CPUS, beside the steps below, which mostly wait for one process (Node, the
  # browser); their output goes to a file, shown at the end.
  SWEEPS_LOG=target/check/heavy-mesher-sweeps.log
  step "heavy mesher sweeps" cargo nextest run --cargo-profile release --locked -p mesher \
    --config-file "$NEXTEST_CONFIG" --test-threads "$((TEST_THREADS < 4 ? TEST_THREADS : 4))" \
    --run-ignored only \
    --success-output immediate -E 'binary_id(mesher::lobules) | binary_id(mesher::volume)' \
    >"$SWEEPS_LOG" 2>&1 &
  sweeps=$!
  echo "==> heavy mesher sweeps in the background (output in $SWEEPS_LOG)"

  step shellcheck uvx --from shellcheck-py==0.11.0.1 shellcheck -x "${shell_scripts[@]}"
  step ruff "${ruff[@]}" check "${python_scripts[@]}"
  step "ruff format" "${ruff[@]}" format --check "${python_scripts[@]}"
  # As the job docs of .github/workflows/docs.yml: --strict fails on any warning, such as a
  # link to a page outside the site (docs/superpowers is excluded from it).
  step "docs build" uvx --from zensical==0.1.3 zensical build --clean --strict

  WASI_SDK_PATH="${WASI_SDK_PATH:-$HOME/opt/wasi-sdk}"
  if [[ -f deps/install/wasi/env.sh && -x "$WASI_SDK_PATH/bin/clang" ]]; then
    export WASI_SDK_PATH
    step "browser build" bash scripts/wasm/build.sh
    step "format of the browser build" cargo fmt --manifest-path crates/voxstrata-wasm/Cargo.toml \
      --check
    step "format of the host" cargo fmt --manifest-path wasm/host/Cargo.toml --check
    (
      # shellcheck source=/dev/null
      . deps/install/wasi/env.sh
      step "clippy of the browser crates" env CARGO_TARGET_DIR=target/wasm cargo clippy --locked \
        --target wasm32-wasip1 -p simulation -p cells -p maps --no-default-features --lib -- \
        -D warnings
      step "clippy of voxstrata-wasm" env CARGO_TARGET_DIR=target/wasm cargo clippy --locked \
        --target wasm32-wasip1 --manifest-path crates/voxstrata-wasm/Cargo.toml --release \
        --all-features -- -D warnings
    )
    step "clippy of the host" env CARGO_TARGET_DIR=target/wasm/host cargo clippy \
      --manifest-path wasm/host/Cargo.toml --all-targets --locked -- -D warnings
    # Open MPI's hwloc without its GL probe (the X server), as in CI.
    step "host tests" env CARGO_TARGET_DIR=target/wasm/host HWLOC_COMPONENTS=-gl cargo test \
      --manifest-path wasm/host/Cargo.toml --locked
    if [[ -d wasm/js/node_modules ]]; then
      step "type check of voxstrata.d.ts" npm run typecheck --prefix wasm/js
      step "Node tests" env HWLOC_COMPONENTS=-gl npm test --prefix wasm/js
    else
      echo "==> tests of wasm/js skipped: no wasm/js/node_modules (npm ci --prefix wasm/js)"
    fi
  else
    echo "==> browser build skipped: no deps/install/wasi or no wasi-sdk at $WASI_SDK_PATH"
  fi

  if [[ -d viewer/node_modules ]]; then
    # zarr_source_matches_voxstrata_run and renders_a_voxstrata_run read stores of
    # target/release/voxstrata, which the job viewer of CI lacks; e2e/live.spec.ts bundles the
    # browser build of 5 (the job wasm of CI runs it); the timing gates are local only.
    step "release build of voxstrata" cargo build --release --locked -p voxstrata
    step "lint of the viewer" npm run lint --prefix viewer
    step "type check of the viewer" npm run typecheck --prefix viewer
    step "viewer tests" env HWLOC_COMPONENTS=-gl npm test --prefix viewer
    step "viewer end-to-end tests" env HWLOC_COMPONENTS=-gl npm run e2e --prefix viewer
    step "viewer timing gates" env HWLOC_COMPONENTS=-gl npm run e2e:perf --prefix viewer
  else
    echo "==> viewer checks skipped: no viewer/node_modules (npm ci --prefix viewer)"
  fi

  status=0
  wait "$sweeps" || status=$?
  cat "$SWEEPS_LOG"
  if [[ "$status" != 0 ]]; then
    echo "heavy mesher sweeps failed (status $status)" >&2
    exit "$status"
  fi
fi

echo "all checks passed in $((SECONDS - STARTED)) s"
