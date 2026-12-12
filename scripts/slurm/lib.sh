# Functions shared by the scripts of scripts/slurm (sourced, not run).
# shellcheck shell=bash

# Reads the site settings: VOXSTRATA_SITE, else scripts/slurm/site.env of the repository `repo`
# (site.env.example documents them). Fails while a setting the scripts use still holds a
# <placeholder> of the example.
site_load() { # <repo>
  local repo="$1" var
  SITE="${VOXSTRATA_SITE:-$repo/scripts/slurm/site.env}"
  [[ -f "$SITE" ]] || {
    echo "error: no site settings at $SITE: copy scripts/slurm/site.env.example there and" \
      "fill it in, or set VOXSTRATA_SITE" >&2
    return 2
  }
  # The downloads of setup.sh (rustup-init, wasi-sdk) and the dependency builds are for x86_64.
  [[ "$(uname -m)" == x86_64 ]] || {
    echo "error: scripts/slurm supports x86_64 Linux only, not $(uname -m) on $(hostname)" >&2
    return 2
  }
  # shellcheck source=SCRIPTDIR/site.env.example
  . "$SITE"
  for var in VOXSTRATA_PREFIX RUNS_DIR LOG_DIR MODULES; do
    site_check "$var"
  done
  # The optional settings: empty where the site leaves them out.
  MODULE_INIT="${MODULE_INIT:-}"
  SLURM_ACCOUNT="${SLURM_ACCOUNT:-}"
  SLURM_QOS="${SLURM_QOS:-}"
  VESSELS_DIR="${VESSELS_DIR:-$VOXSTRATA_PREFIX/vessels}"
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

# Exports the tools and caches under VOXSTRATA_PREFIX: rustup and cargo, wasi-sdk (whose libclang
# bindgen uses, docs/installation.md), the build targets, the PTX cache of the GPU kernels, the
# driver's cache of their machine code and the cache of the compiled cell models. Nothing goes to
# the home directory.
site_env() {
  export RUSTUP_HOME="$VOXSTRATA_PREFIX/rustup"
  export CARGO_HOME="$VOXSTRATA_PREFIX/cargo"
  export PATH="$CARGO_HOME/bin:$PATH"
  export WASI_SDK_PATH="$VOXSTRATA_PREFIX/wasi-sdk"
  export CARGO_TARGET_DIR="$VOXSTRATA_PREFIX/target"
  export XDG_CACHE_HOME="$VOXSTRATA_PREFIX/cache"
  export SBMLSIM_C_CACHE="$XDG_CACHE_HOME/sbmlsim/c"
  # The CUDA driver's cache of the kernels it compiles from PTX (else ~/.nv/ComputeCache).
  export CUDA_CACHE_PATH="$XDG_CACHE_HOME/nv/ComputeCache"
  # shellcheck disable=SC2034 # the binary the jobs run
  VOXSTRATA_BIN="$CARGO_TARGET_DIR/release/voxstrata"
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

# The sbatch options of a job on one GPU: the partition and GRES of the card GPU names, and the
# CPUs, memory and time of a run. GPU may also list several cards (`l40s,a100`) or be `any`, every
# card of the site: the job then names all their partitions and asks for one GPU of any type,
# and runs on whichever frees first. Fails where RUN_MEM is more than RUN_CPUS times
# MAX_MEM_PER_CPU (MB) of the site, which Slurm would refuse or meet with more CPUs.
site_sbatch_gpu() {
  local var name names=() partitions=() gres
  if [[ "${GPU:-}" == any ]]; then
    for var in $(compgen -v | grep -E '^GPU_[A-Za-z0-9_]+_PARTITION$'); do
      name="${var#GPU_}"
      names+=("${name%_PARTITION}")
    done
  else
    IFS=, read -r -a names <<<"${GPU:-}"
  fi
  [[ ${#names[@]} -gt 0 ]] || { echo "error: GPU names no card of $SITE" >&2; return 2; }
  for name in "${names[@]}"; do
    [[ "$name" =~ ^[A-Za-z0-9_]+$ ]] ||
      { echo "error: GPU: '$name' is not a card name (letters, digits, _)" >&2; return 2; }
    var="GPU_${name}_PARTITION"
    site_check "$var"
    [[ " ${partitions[*]} " == *" ${!var} "* ]] || partitions+=("${!var}")
  done
  if [[ ${#names[@]} -eq 1 ]]; then
    var="GPU_${names[0]}_GRES"
    site_check "$var"
    gres="${!var}"
  else
    gres=gpu:1
  fi
  for var in RUN_CPUS RUN_MEM RUN_TIME; do
    site_check "$var"
  done
  if [[ -n "${MAX_MEM_PER_CPU:-}" ]]; then
    local mem_mb
    mem_mb="$(slurm_mb "$RUN_MEM")" || return 2
    [[ "$mem_mb" -le $((RUN_CPUS * MAX_MEM_PER_CPU)) ]] || {
      echo "error: RUN_MEM $RUN_MEM is more than RUN_CPUS $RUN_CPUS times MAX_MEM_PER_CPU" \
        "$MAX_MEM_PER_CPU MB: ask for less memory or more CPUs" >&2
      return 2
    }
  fi
  local IFS=,
  # shellcheck disable=SC2034 # the options submit.sh passes
  SBATCH_GPU=(--partition="${partitions[*]}" --gres="$gres" --cpus-per-task="$RUN_CPUS"
    --mem="$RUN_MEM" --time="$RUN_TIME")
}

# A memory size of Slurm (a number with K, M, G or T, M without) in MB, on stdout.
slurm_mb() { # <size>
  local size="$1" number unit
  [[ "$size" =~ ^([0-9]+)([KkMmGgTt]?)$ ]] ||
    { echo "error: memory size $size: a whole number with K, M, G or T" >&2; return 2; }
  number="${BASH_REMATCH[1]}"
  unit="${BASH_REMATCH[2]^^}"
  case "$unit" in
    K) echo $((number / 1024)) ;;
    M | "") echo "$number" ;;
    G) echo $((number * 1024)) ;;
    T) echo $((number * 1024 * 1024)) ;;
  esac
}

# Fails unless the arguments of a run are valid: STUDY a file, PRECISION single, double, `-` or
# empty, VOXEL_UM a positive number, `-` or empty, VESSELS a directory (`vessels_dir`), `-` or
# empty.
check_run() { # <study> [precision] [voxel_um] [vessels]
  local study="$1" precision="${2:-}" voxel="${3:-}" vessels="${4:-}"
  [[ -f "$study" ]] || { echo "error: no study $study" >&2; return 2; }
  [[ "$vessels" =~ ^(-|)$ || -d "$(vessels_dir "$vessels")" ]] ||
    { echo "error: no vessel set $(vessels_dir "$vessels")" >&2; return 2; }
  [[ "$precision" =~ ^(single|double|-|)$ ]] ||
    { echo "error: precision $precision: single, double or -" >&2; return 2; }
  [[ "$voxel" =~ ^(-|)$ || "$voxel" =~ ^[0-9]+([.][0-9]*)?([eE][+-]?[0-9]+)?$ ]] ||
    { echo "error: voxel size $voxel: a number of um, or -" >&2; return 2; }
  [[ "$voxel" =~ ^(-|)$ ]] || awk -v v="$voxel" 'BEGIN { exit !(v > 0) }' ||
    { echo "error: voxel size $voxel: must be positive" >&2; return 2; }
}

# The directory of the vessel set `vessels` on stdout: a relative one under the site's
# VESSELS_DIR.
vessels_dir() { # <vessels>
  if [[ "$1" == /* ]]; then echo "$1"; else echo "$VESSELS_DIR/$1"; fi
}

# The runs of the list `list` into the array RUNS: its lines without carriage returns, less the
# empty ones and the comments. A line is `STUDY OUT [PRECISION [VOXEL_UM [VESSELS]]]`, split at
# blanks (paths with blanks are not supported), its relative STUDY relative to the list's
# directory.
read_list() { # <list>
  local list="$1" line
  RUNS=()
  [[ -f "$list" ]] || { echo "error: no list ${list:-(LIST unset)}" >&2; return 2; }
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line//$'\r'/}"
    [[ "$line" =~ ^[[:space:]]*(#|$) ]] || RUNS+=("$line")
  done <"$list"
}
