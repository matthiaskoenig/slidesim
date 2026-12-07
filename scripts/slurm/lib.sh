# Functions shared by the scripts of scripts/slurm (sourced, not run).
# shellcheck shell=bash

# Reads the site settings: SLIDESIM_SITE, else scripts/slurm/site.env of the repository `repo`
# (site.env.example documents them). Fails while a setting the scripts use still holds a
# <placeholder> of the example.
site_load() { # <repo>
  local repo="$1" var
  SITE="${SLIDESIM_SITE:-$repo/scripts/slurm/site.env}"
  [[ -f "$SITE" ]] || {
    echo "error: no site settings at $SITE: copy scripts/slurm/site.env.example there and" \
      "fill it in, or set SLIDESIM_SITE" >&2
    return 2
  }
  # shellcheck source=SCRIPTDIR/site.env.example
  . "$SITE"
  for var in SLIDESIM_PREFIX RUNS_DIR LOG_DIR MODULES; do
    site_check "$var"
  done
}

# Fails where the setting `var` is unset or still holds a <placeholder> of the example.
site_check() { # <var>
  local var="$1"
  [[ -n "${!var+set}" ]] || { echo "error: $var is not set in $SITE" >&2; return 2; }
  [[ "${!var}" != *"<"*">"* ]] ||
    { echo "error: $var in $SITE still holds a placeholder: ${!var}" >&2; return 2; }
}

# Loads the modules of the site, after `module purge`, and prints them.
site_modules() {
  [[ -n "$MODULES" ]] || return 0
  if ! declare -F module >/dev/null && [[ -n "$MODULE_INIT" ]]; then
    # shellcheck source=/dev/null
    . "$MODULE_INIT"
  fi
  declare -F module >/dev/null ||
    { echo "error: no module command: set MODULE_INIT in $SITE" >&2; return 2; }
  # Lmod and the scripts of some modules read unset variables: not under `set -u`.
  set +u
  module purge
  # shellcheck disable=SC2086 # MODULES is a list of module names
  module load $MODULES
  set -u
  module list 2>&1
}

# Exports the tools and caches under SLIDESIM_PREFIX: rustup and cargo, wasi-sdk (whose libclang
# bindgen uses, docs/installation.md), the build targets, the PTX cache of the GPU kernels and
# the cache of the compiled cell models. Nothing goes to the home directory.
site_env() {
  export RUSTUP_HOME="$SLIDESIM_PREFIX/rustup"
  export CARGO_HOME="$SLIDESIM_PREFIX/cargo"
  export PATH="$CARGO_HOME/bin:$PATH"
  export WASI_SDK_PATH="$SLIDESIM_PREFIX/wasi-sdk"
  export CARGO_TARGET_DIR="$SLIDESIM_PREFIX/target"
  export XDG_CACHE_HOME="$SLIDESIM_PREFIX/cache"
  export SBMLSIM_C_CACHE="$XDG_CACHE_HOME/sbmlsim/c"
  # shellcheck disable=SC2034 # the binary the jobs run
  SLIDESIM_BIN="$CARGO_TARGET_DIR/release/slidesim"
  # The compilers of the modules, not the system's `cc`: the C of the build's crates, and the
  # cell models a run on the CPU compiles.
  export CC="${CC:-gcc}" CXX="${CXX:-g++}"
}

# The sbatch options of every job: the account and the QOS where the site names them.
site_sbatch_common() {
  SBATCH_COMMON=(--parsable)
  [[ -z "$SLURM_ACCOUNT" ]] || SBATCH_COMMON+=(--account="$SLURM_ACCOUNT")
  [[ -z "$SLURM_QOS" ]] || SBATCH_COMMON+=(--qos="$SLURM_QOS")
}

# The sbatch options of a job on one GPU of the kind GPU names: its partition and GRES, and the
# CPUs, memory and time of a run.
site_sbatch_gpu() {
  local partition="GPU_${GPU}_PARTITION" gres="GPU_${GPU}_GRES"
  site_check "$partition"
  site_check "$gres"
  # shellcheck disable=SC2034 # the options submit.sh passes
  SBATCH_GPU=(--partition="${!partition}" --gres="${!gres}" --cpus-per-task="$RUN_CPUS"
    --mem="$RUN_MEM" --time="$RUN_TIME")
}
