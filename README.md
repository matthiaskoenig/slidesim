# voxstrata

voxstrata simulates spatial PDE-ODE systems on real tissue geometry. The geometry and the local
parameters come from whole-slide scans and spatial transcriptomics, preprocessed by slideviz.
On this geometry, PDEs describe transport (diffusion, perfusion along the sinusoids, advection),
and every mesh element carries an SBML ODE network which supplies local sources and sinks and
which changes coefficients of the PDEs. voxstrata solves on triangles in 2D and on tetrahedra in
3D. It meshes ideal liver lobules in 3D itself, their vessel walls cut by Mmg's level-set mode.
The results are explored in a web viewer, which shows a 3D result on an axis-aligned slice.

Documentation: https://matthiaskoenig.github.io/voxstrata/ (built from `docs/` with Zensical:
`uvx --from zensical==0.1.3 zensical build --clean --strict`), with the results of the milestones
on real slides.

## Requirements

- Rust: the toolchain of `rust-toolchain.toml` (rustup installs it on the first `cargo` call in
  the repository), and [cargo-nextest](https://nexte.st) 0.9.145 or later for the tests
  (`cargo install cargo-nextest --locked`).
- An MPI with `mpicc` and `mpiexec`, and a C compiler behind `mpicc`: Open MPI
  (`apt install openmpi-bin libopenmpi-dev`) or MPICH (`apt install mpich libmpich-dev`); CI tests
  both. Not the MPICH package of Ubuntu 24.04, whose `mpiexec` runs every process alone.
- For the native dependencies: git, curl, make, cmake, m4, python3, pkg-config and a C++
  compiler (Mmg's CMake project enables C++). bison and flex are built from pinned tarballs.
- [wasi-sdk](https://github.com/WebAssembly/wasi-sdk), the version `WASI_SDK_VERSION` of
  `deps/versions.env`: bindgen uses its clang and libclang for the bindings of every target,
  native ones included. It is looked for in `~/opt/wasi-sdk`; set `WASI_SDK_PATH` to its
  directory if it is elsewhere. For example (the sha256 `WASI_SDK_SHA256` of
  `deps/versions.env`):

  ```bash
  . deps/versions.env
  curl -fsSLO "https://github.com/WebAssembly/wasi-sdk/releases/download/wasi-sdk-${WASI_SDK_VERSION%%.*}/wasi-sdk-${WASI_SDK_VERSION}-x86_64-linux.tar.gz"
  echo "$WASI_SDK_SHA256  wasi-sdk-${WASI_SDK_VERSION}-x86_64-linux.tar.gz" | sha256sum --check
  mkdir -p ~/opt/wasi-sdk
  tar xzf "wasi-sdk-${WASI_SDK_VERSION}-x86_64-linux.tar.gz" --strip-components=1 -C ~/opt/wasi-sdk
  ```

## Build

Build the pinned native dependencies (PETSc with PT-Scotch and Mmg, and libCEED, versions and
sha256 in `deps/versions.env`) into `deps/install/native-check` (`-O2` with PETSc's debugging
checks, for the tests and CI), `native-debug` (`-O0`, for gdb sessions) or `native-opt` (`-O3
-march=native`, without PETSc's debugging), then voxstrata against them:

```bash
scripts/deps/build-native.sh check   # or: debug, opt
. deps/install/native-check/env.sh   # PETSC_DIR, CEED_DIR, PKG_CONFIG_PATH, LD_LIBRARY_PATH
cargo build --workspace              # with native-opt: cargo build --release
```

The `voxstrata` binary has an absolute RUNPATH into the installation it was built against
(`deps/install/native-<mode>/lib`, for PETSc, PT-Scotch and libCEED; Mmg is part of
`libpetsc.so`): it runs without `env.sh`, but not after `deps/install` is moved or removed.

## Test

```bash
scripts/check.sh --fast         # after each change: lint, the fast tests, the viewer's unit tests
scripts/check.sh                # before a pull request: lint, the full suite, the heavy sweeps, wasm
. deps/install/native-check/env.sh
cargo nextest run --workspace   # one process per test; some start mpiexec
cargo test --doc --workspace    # doctests, among them compile_fail tests of the bindings
```

`.config/nextest.toml` gives each test which starts `mpiexec` or threads the CPUs it takes at once
(`threads-required`), so that on as many test threads as CPUs the tests never take more CPUs than
there are (MPI processes stall when other tests take their CPUs), starts the longest tests first
and ends a test which hangs after ten minutes. CI runs its profile `ci`, the fast tests, those on
several CPUs alone; the slow ones run locally (see [Development](docs/development.md#tests)).

## Run

```bash
target/debug/voxstrata run testdata/studies/tissue_oxygen/study.json --out out
mpiexec -n 2 target/debug/voxstrata run testdata/studies/tissue_oxygen/study.json --out out
```

`out` gets `<field id>_<index>.vtu` per output time (for ParaView), `summary.json` and
`result.zarr` (the store `result/4` for viewers: the mesh, 2D or 3D, and every field and cell value
per output time with its range, Zarr v3); outputs of an earlier run there are removed first.
`voxstrata run --help` describes them.

`summary.json` has, per field and output time, the mass balance over the interval since the
output time before (`mass_balance`, each term its mean rate there: the rate of change of the
amount, sources, advective and diffusive inflow per boundary tag, the `advection_defect` of the
velocity, with cells their `exchange` and the `resupply` of the Dirichlet tags, and the
`positivity`, what setting values within the solver tolerance below zero to zero added); the
terms add up to the change of the amount exactly, up to the residuals of the linear solves.

A study with a `perfusion` section solves the Darcy flow first (maps named by the study are read
from the scene) and also writes `pressure.vtu` and `velocity.vtu`; `summary.json` then has the flow
through each pressure tag (`perfusion.tag_flows`). A part of the mesh which no pressure tag reaches
(an island bounded by walls alone) has pressure 0 and no flow; `perfusion.pressure_islands` counts
these parts and gives their area. `testdata/studies/lobule_toy` is an example:

```bash
target/debug/voxstrata run testdata/studies/lobule_toy/study.json --out out
```

A study with a `cells` section runs an SBML cell model on every coarse element of the mesh (the
mesh before its refinements), coupled to the fields by the driven coupling: per split step
`cells.split_step`, the linked fields step with what the cells exchange as sinks and sources of
each element, the cells follow the blood of their element over the step, the passes repeat until
the two agree, and the rest is given back to the fields exactly. The model is translated to C
and compiled with `$CC` (or `cc`) at the start of the run,
cached in `$SBMLSIM_C_CACHE` (default `$XDG_CACHE_HOME/sbmlsim/c` or `~/.cache/sbmlsim/c`). The
run also writes `cells_<index>.vtu` (the states, the outputs and the parameters of every element
as cell data), and `summary.json` gets the steps of the cells and the amounts they exchanged and
hold (`cells`). `testdata/studies/cells_toy` has examples, a linear model (`cells.study.json`)
and a larger one with two linked fields (`spt.study.json`):

```bash
target/debug/voxstrata run testdata/studies/cells_toy/spt.study.json --out out
```

PETSc options follow `--`. The solvers of a field take the prefix `<field id>_`, for example
`-oxygen_ts_monitor` (the time steps of the field `oxygen`), `-oxygen_ksp_monitor` (the
residuals of its linear solves) or `-oxygen_ksp_rtol 1e-8`:

```bash
target/debug/voxstrata run testdata/studies/tissue_oxygen/study.json --out out -- -oxygen_ts_monitor
```

Use `--no-vtu` or `--no-zarr` before `--` to disable a result format. Both flags together
write only `summary.json`, including the mass balances and solver statistics. Files belonging
to a disabled format are preserved.

Optional CUDA builds are described in [Development](docs/development.md#native-cuda-build).
For batched cells, `-- -cells_ceed /gpu/cuda/gen` selects GPU integration while transport
continues on the CPU. `-ceed` selects the libCEED backend for the PDE operators. CUDA PETSc
algebra is selected separately with `-mat_type aijcusparse -dm_vec_type cuda
-dm_mat_type aijcusparse`. These are explicit choices: the default remains CPU execution.
Pass `-use_gpu_aware_mpi 0` with an MPI installation that lacks CUDA support.
Benchmark the complete run, because limiter and coupling calculations still use host memory.

Experimental device AFC is selected per field, for example `-S_afc_ceed /gpu/cuda/ref`, with
CUDA PETSc vectors and matrices and one visible GPU per MPI rank. It accelerates the convex
limiter and Newton matrix assembly; short runs can be slower because of kernel compilation.
See [Development](docs/development.md#native-cuda-build) for setup and restrictions.

Precedence of the options, lowest first: voxstrata's defaults (`-ksp_rtol` of
`solver.linear_rtol`, 1e-10 unless the study sets it, and solvers which do not converge are
errors), `solver.petsc_options` of the study, the options after `--`.

## License

voxstrata is MIT licensed (`LICENSE`).

### Third-party licenses

The native dependencies are linked into voxstrata (`deps/versions.env` pins their versions):

- PETSc: BSD-2-Clause.
- libCEED: BSD-2-Clause.
- PT-Scotch (Scotch): CeCILL-C.
- Mmg: LGPL-3.0-or-later, linked statically into PETSc (with the patches of
  `scripts/deps/patches`); voxstrata's build from source is the way to relink it with another or
  a modified Mmg.
- f2cblaslapack (PETSc's C translation of the reference BLAS and LAPACK): LAPACK's modified BSD
  license.

bison and flex are build tools of PT-Scotch only and are not linked. MPI, and the compression
libraries Scotch uses, come from the system.

The cell models run on [sbmlsim-core](https://github.com/matthiaskoenig/sbmlsim-core) (MIT),
whose engine links SUNDIALS (BSD-3-Clause) and parts of SuiteSparse (KLU and BTF:
LGPL-2.1-or-later; AMD and COLAMD: BSD-3-Clause); its
[licenses page](https://matthiaskoenig.github.io/sbmlsim-core/licenses/) has the details.
voxstrata itself stays MIT.
