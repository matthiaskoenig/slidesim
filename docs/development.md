# Development

How voxstrata is tested, measured and changed. The toolchain and the build of the native
dependencies are in [Installation](installation.md).

## Repository

| Path | Content |
| --- | --- |
| `crates/petsc-sys`, `crates/ceed-sys`, `crates/mmg-sys` | `bindgen` bindings of PETSc, libCEED and Mmg's 3D library (linked through PETSc, which carries Mmg) |
| `crates/petsc`, `crates/ceed` | thin safe wrappers of the calls voxstrata uses |
| `crates/contracts` | `scene/1` and `study/1` (serde), and their JSON Schemas in `schemas/` |
| `crates/mesh` | gmsh files and generated meshes to DMPlex with tags, refinement, partitioning, partition-independent element ids |
| `crates/mesher` | tagged polygons and ideal lobules to a graded, adapted triangle mesh (spade, Mmg through PETSc) |
| `crates/maps` | Zarr v3 maps: windowed reads, bilinear samples and gradients |
| `crates/pde` | P1 discretization, libCEED operators (QFunctions in `crates/pde/qfunctions/`), multigrid, transport, Darcy flow, mass balance, exchange with cells |
| `crates/cells` | cell models per element: the engine path and the batched path, natively (feature `native`); the batched kernel of sbmlsim-core in the browser build |
| `crates/simulation` | a study as a simulation in memory: setup, the coupled runs of fields and cells, stepped from output time to output time, the summary and the VTU outputs |
| `crates/voxstrata` | the command line: `voxstrata run` over `crates/simulation`, `voxstrata mesh` |
| `crates/voxstrata-wasm` | the browser build: voxstrata in `wasm32-wasip1`, a reactor with a C ABI over its memory (not a member of the native workspace) |
| `wasm/host` | a wasmtime host of the browser build and its agreement tests with the native build (a workspace of its own) |
| `wasm/js` | the live API of the browser build: the JavaScript glue `voxstrata.mjs`, its kernel pool (`pool.mjs`, `kernel-worker.mjs`), its TypeScript declarations, its Node tests and the benchmark of the pool (`bench/`) |
| `docs/demo/lobule` | the page of the [lobule demo](demo.md), the viewer in live mode, with its simulation worker and its service worker |
| `docs/viewer/app`, `docs/viewer/app3d` | the [viewer](viewer.md)'s pages of the site, on their example results by default (2D and 3D) |
| `viewer` | the viewer of results (Vue 3, Vite, TypeScript): its source of `result/4` stores (`src/source/`), its WebGPU renderer (`src/gpu/`), its live mode (`src/live/`), the scripts of its test data and server (`scripts/`), its unit tests (`test/`) and its end-to-end tests (`e2e/`) |
| `crates/test-support` | helpers of the tests, among them runs under `mpiexec` |
| `testdata/` | meshes, maps, models, contracts and example studies of the tests |
| `scripts/deps/` | the builds of the dependencies, native (`build-native.sh`) and wasm32-wasip1 (`build-wasi.sh`, with its smoke test `wasi-smoke/`), and their patches (`patches/`, each explained in its `README.md`) |
| `scripts/wasm/` | the build of the browser build and of what its tests need (`build.sh`), and the bundle of the lobule demo (`bundle.sh`) |
| `scripts/viewer/` | the bundle of a viewer's page of the site with a store (`bundle.sh`) |
| `scripts/check.sh` | the checks, in two tiers: `--fast` after each change, and the full one before a pull request (what CI runs, the full test suite, the heavy mesher sweeps and the browser build's tests) |
| `scripts/e2e/`, `scripts/bench/` | the end-to-end runs on real slides, and the benchmarks |
| `spike/petsc-wasm/`, `spike/mmg/RESULT.md` | the spikes of milestone 0 (PETSc and libCEED from Rust in `wasm32-wasip1`) and milestone 4 (Mmg through `DMAdaptMetric`, natively and in `wasm32-wasip1`: its result; the code is in the history) |
| `docs/` | these pages; `docs/superpowers/` holds the design documents and plans of the milestones, which are not part of the site |

## Native CUDA build

On a Linux NVIDIA host with the CUDA toolkit, build the optimized native dependencies once.
The CUDA build reuses their MPI, Mmg, PT-Scotch, BLAS and LAPACK installation. Set
`CUDA_ARCH` to the GPU's compute capability without the decimal point. This example uses
an Ada GPU (8.9) and the Debian toolkit with GCC 12 as the nvcc host compiler.

```bash
scripts/deps/build-native.sh opt
CUDA_DIR=/usr CUDA_ARCH=89 CUDA_HOST_CXX=/usr/bin/g++-12 JOBS=8 scripts/deps/build-cuda.sh
. deps/install/native-cuda/env.sh
CARGO_TARGET_DIR=target/cuda cargo build --release -p voxstrata
CUDA_VISIBLE_DEVICES=0 target/cuda/release/voxstrata run \
  testdata/studies/lobules/spt_quick.study.json --out out-cuda -- \
  -cells_ceed /gpu/cuda/gen
```

This selects the CUDA backend for batched cells and retains CPU transport. To test CUDA
PETSc algebra as well, add `-mat_type aijcusparse -dm_vec_type cuda -dm_mat_type aijcusparse`.
With an MPI installation that lacks CUDA support, also pass `-use_gpu_aware_mpi 0`;
otherwise PETSc's device-pointer MPI probe can fail during initialization. The PDE limiter
and coupling still use host arrays, so CUDA algebra needs end-to-end measurements.
`-ceed /gpu/cuda/gen` separately selects CUDA for the libCEED PDE operators.

For large runs, the experimental per-field option `-S_afc_ceed /gpu/cuda/ref` keeps the convex
limiter and limited Newton matrix assembly on the GPU. It requires CUDA PETSc vectors and
matrices as above. Set `CUDA_VISIBLE_DEVICES` to exactly one GPU per MPI rank; the solver
rejects multiple visible devices for this path. Add `-P_afc_ceed /gpu/cuda/ref` for field `P`,
or put `-afc_ceed /gpu/cuda/ref` in `solver.petsc_options` to apply it to every field. The CPU
reference backend `/cpu/self/ref/serial` runs the same kernels for validation. Omitting
`-afc_ceed` preserves the existing implementation. The FCT limiter retains its host implementation.

First use compiles device kernels. Small runs can be slower, so measure the complete study.
Step bounds, coupling and some multigrid operations still access host memory. The native
pointer interoperability synchronizes at library boundaries; each rank uses its assigned GPU.

The CUDA build needs wasi-sdk like every other build (see [Installation](installation.md)):
bindgen in `crates/ceed-sys` and `crates/petsc-sys` uses its clang, so set `WASI_SDK_PATH` when
it is not in `~/opt/wasi-sdk`. The test `crates/pde/tests/device_interop.rs` runs its PETSc and
libCEED array handoffs on the GPU with `VOXSTRATA_TEST_CUDA_INTEROP=1`; with an MPI that is not
GPU-aware, also set `PETSC_OPTIONS="-use_gpu_aware_mpi 0"`:

```bash
PETSC_OPTIONS="-use_gpu_aware_mpi 0" VOXSTRATA_TEST_CUDA_INTEROP=1 CUDA_VISIBLE_DEVICES=0 \
  CARGO_TARGET_DIR=target/cuda cargo test --release -p pde --test device_interop
```

`CUDA_PREFIX` selects the GPU installation, `CUDA_BUILD_DIR` its scratch directory, and
`PETSC_CPU_DIR` the existing CPU installation. Keep that CPU installation available at its
original path for the shared PT-Scotch libraries. With an existing CUDA-enabled libCEED, set
`CUDA_CEED_DIR` to its prefix and run `scripts/deps/build-cuda.sh petsc`. To build libCEED
alone, run `scripts/deps/build-cuda.sh ceed`. The latter installs into `CUDA_CEED_DIR`,
which defaults to `CUDA_PREFIX`. The CPU and browser builds keep their own prefixes.

## Tests

The checks come in two tiers:

```bash
scripts/check.sh --fast  # each development task: 2 to 4 min with a warm build
scripts/check.sh         # before a pull request: 15 to 20 min on 10 CPUs; --ci: as CI
```

Both need `uvx` ([uv](https://docs.astral.sh/uv/)), which runs the Python tools at their pinned
versions. `--fast` runs the format, the process hygiene of the scripts, the check of the CPUs of
the tests (below), the lint of the workflows of CI (actionlint, with ShellCheck on the scripts of
their steps), the tests of the Python scripts (pytest), Clippy, the fast tests (the profile `fast`
of `.config/nextest.toml`, the tests CI runs, below), the doctests and the API docs, ShellCheck and
Ruff, the strict build of the documentation (which fails on a broken link or anchor), and the
lint, the type check and the unit tests of the [viewer](#the-viewer) when its packages are
installed. Run it after each change. The full check, before a pull request (and
before a push to `main`), runs what CI runs and what CI leaves out: the format, the process
hygiene of the scripts, the check of the CPUs of the tests, actionlint and the tests of the Python
scripts (as the job `check` of CI, also with `--ci`), Clippy, the full test suite, the doctests,
the heavy quality sweeps of the mesher in a release build (in the background, beside the steps
after them), ShellCheck and Ruff, the browser build with its Clippy and its tests when its
prerequisites are there (below),
and the checks of the viewer, among them its end-to-end tests and its timing gates (the Playwright
project `perf`, `npm run e2e:perf`, local only), when its packages are installed. Every step runs
through `run_sim` of `scripts/lib/proc.sh` (CPUs 0-9 at nice 10, a time limit, no process left
behind); nextest runs on as many test threads as `PROC_CPUS` has CPUs (`TEST_THREADS` overrides
it). The single commands:

```bash
. deps/install/native-check/env.sh
cargo nextest run --workspace   # one process per test; some start mpiexec
cargo test --doc --workspace    # doctests, among them compile_fail tests
```

The voxel engine's CUDA tests skip without a GPU; on a machine with one, `VOXSTRATA_REQUIRE_CUDA=1`
makes them fail instead. Before a pull request which touches the engine's GPU code, also run them
with `VOXSTRATA_POISON_FREED=1 VOXSTRATA_REQUIRE_CUDA=1 cargo nextest run -p voxel`: every buffer of
the engine is then set to all ones when it is freed, so a kernel which reads a buffer after its
free fails its test instead of reading what the memory still held.

To check the engine's device memory accesses, run the CUDA test binaries under NVIDIA's
compute-sanitizer on hu-gpu, `/usr/local/cuda-13.0/bin/compute-sanitizer` (2025.3.1; the older
one of Ubuntu's package does not run with driver 580): build them with
`cargo test -p voxel --no-run`, then, from `crates/voxel`, run each binary cargo prints as
`Executable` (not through cargo, which the sanitizer would watch instead) on one free card with
`VOXSTRATA_REQUIRE_CUDA=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<card>
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 99 <binary> --test-threads=1`,
for the binaries sweep_cuda, perfusion_cuda, run_cuda, device_plan, observe_cuda, cells_cuda,
bile_cuda, exit_cuda, residual and perfusion and the library's (about 1.5 h together); then
`--tool racecheck` and `--tool synccheck` on sweep_cuda and observe_cuda and `--tool initcheck` on
sweep_cuda, device_plan and run_cuda. The ignored (heavy) tests stay out. With one card the
sanitizer counts one error in cells_cuda, the `CUDA_ERROR_INVALID_DEVICE` of
`the_cells_refuse_a_bile_on_another_card`'s look for a second card (it then skips); under
initcheck `the_device_plan_peaks_within_100_bytes_per_voxel` fails, as initcheck's own device
memory raises the peak it measures (115 bytes per voxel against 86.5 without). Racecheck takes hours
on a perfusion at 400 um: limit it to the kernels under test with
`--kernel-name 'regex=^(sums|groups)$'` or leave the solver's out with `--kernel-name-exclude`
(`--kernel-regex kns=a|b` matches the text `a|b` and checks no kernel).

`.config/nextest.toml` gives each test its CPUs (`threads-required`): one, or for a test which
starts `mpiexec` or runs on several threads the most processes times threads it runs at once, so
that on as many test threads as CPUs the tests never take more CPUs than there are (MPI processes
stall when other tests take their CPUs). On the runners of CI (the profile `ci`) these tests run
alone. A new test which starts `mpiexec` or threads joins the list of its count and that of the
profile `ci`: `scripts/tests/nextest_config.py` (in both tiers, and in CI) checks that the lists
agree and that every test which calls the helpers that start processes or threads (test_support's
`parallel*` and `on_threads*`, `Mpiexec`, `voxstrata_parallel*`, `Parallel::new` with more than
one thread, the CLI on several threads, and the fns of its file which call them) is in them;
before the full suite it also checks that every name in them is a test. nextest starts the
longest tests first (`priority`), so that none of them is left to run alone at the end, and ends
a test which hangs after ten minutes. A test which runs
a program (a test under `mpiexec`, the `voxstrata` binary) kills it after 5 min times the
1-minute load of the machine per CPU of the test when the run starts, rounded up, at most 9 min
(`test_support::timeout`; `VOXSTRATA_TEST_TIMEOUT_SCALE`, a whole number, raises the factor, and
`VOXSTRATA_TEST_TIMEOUT_MAX`, in seconds, sets the most), so that a hang ends with all its
processes before nextest ends the test, and a loaded machine slows the runs without failing
them; the program also gets a signal when its test ends (`PR_SET_PDEATHSIG`: TERM for `mpiexec`,
which ends its processes, KILL for others), so none outlives a test nextest ended.
`scripts/check.sh` runs nextest with a copy of its configuration whose `slow-timeout` periods,
and the time limit of each step, it scales by the load per CPU of `PROC_CPUS` when it starts, at
least by 3 (`CHECK_TIMEOUT_SCALE` overrides it): these are backstops for a hang in a test's own
process, and the load may rise while the suite runs. It gives the runs the same least factor and
at most a minute less than nextest's limit of a test, and prints the factor first. The tests run
on one thread each: `Threads::from_options(Some(1), ..)` in the tests of the library,
`VOXSTRATA_THREADS=1` in those which run the CLI, unless a test is about the threads; the browser
build takes the default. The tests build with the profile `test` of `Cargo.toml`, the workspace at
opt-level 2 and its dependencies at 3, with the debug assertions and the overflow checks of a
debug build (`cargo build` stays unoptimized; `CARGO_PROFILE_TEST_OPT_LEVEL=0 cargo nextest run
...` builds the tests unoptimized, for a debugger), and run against the `native-check` build
(`-O2` with PETSc's debugging checks).

The default profile is the full suite. `scripts/check.sh --fast` runs the profile `fast`
(`cargo nextest run --workspace --profile fast`) and CI the profile `ci`, which inherits its
tests: they leave out, by the filter of the profile `fast` in `.config/nextest.toml`, the tests
which only the full suite runs:

- the runs on 3 processes (`parallel_on_3_processes`): every test binary with one also runs the
  same test on 2 processes, the parallel code path with its communication and agreement; and the
  runs alike of the driven coupling on 3 and 4 processes, the same bytes from run to run
  (`runs_on_three_processes_are_reproducible`, `runs_on_four_processes_are_reproducible`), which
  sample the order in which messages arrive and rely on it varying by itself from run to run
  (on idle cores, each process bound to its own, it can stay the same);
- the tests which take more than 10 s on a CI runner: the quality sweeps of the mesher
  (`quality_sweep_rings_0`, `_rings_1`, `_radius_limits`), the runs on the generated lobule
  (every test named `*_on_generated_lobule`: `coupled_conservation_on_generated_lobule`,
  `driven_converges_on_generated_lobule`, `cells_parallel_matches_one_on_generated_lobule`;
  `mesh_override_matches_generated`, `simulation_matches_cli` (the library against the CLI),
  `lobule_spt_runs`, `output_bytes_equal_across_threads`, `driven_bitwise_across_threads`) and on
  the slide field (`slide_field_*`), `result_is_partition_independent`, the convergence orders
  of the flow on the tagged mesh and of its conservative velocity and the bound of the multigrid
  iterations, the emulated and the partitioned CPU sweeps of set 10 against the one-card sweep
  (of `voxel::emulate` the sweeps in double and in single and the passes counted where the values
  differ, `the_partitioned_cpu_sweep_equals_the_whole_bit_for_bit` and
  `a_partitioned_sweep_with_a_volume_source_equals_the_whole_bit_for_bit`; the sweep in single in
  its first steps, the twin of 2 cuts and the box with a volume source stay), and the 2-process
  runs of the mesh, the flow and the multigrid.

They were about 567 s of the 915 s of test time on a CI runner when last measured, before the
bytes of the driven coupling on 1 and 4 threads (about 80 s locally) joined and before the tests
were optimized, most of it in tests which run alone on a CI runner. CI keeps the contracts and
schemas, the mesher's fixture and small meshes, the toy lobule and the SPT toy study end to end
through the CLI, and the 2-process runs of the other crates on both MPI implementations. A test
which grows beyond 10 s on a CI runner joins the filter.

The tests are the acceptance of each milestone: manufactured solutions with their convergence rates,
conservation of the mass balances, agreement across 1, 2 and 3 processes within 1e-10 at tight test
settings (fixed transport steps; on the generated lobule also the linear solves and the cells to
1e-12, see [Running a study](usage.md)), the cell paths against each other and against sbmlsim-core,
and end-to-end runs of the CLI on the [example studies](examples.md). The compiled cell models of
the tests go to a cache directory of the test binary in the temporary directory, not to the cache of
the user.

The JSON Schemas in `schemas/` are generated from the contracts; a test fails when they are
stale:

```bash
cargo run -p contracts --example write-schemas
```

The bile phase's variant of the gadoxetate cell model, `testdata/models/gdeobdtpa_liver_bile.xml`,
is generated from `gdeobdtpa_liver.xml`; `scripts/tests/bile_variant_current.sh` (in
`scripts/check.sh` and CI) fails when it is stale and prints the command that regenerates it:

```bash
uv run --no-project --with python-libsbml==5.20.4 python3 scripts/models/bile_variant.py \
  testdata/models/gdeobdtpa_liver.xml testdata/models/gdeobdtpa_liver_bile.xml
```

## Lint

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
```

The shell scripts and the Python of the scripts are kept clean of ShellCheck's and Ruff's
findings, the Python in Ruff's format, the workflows of CI clean of actionlint's (with ShellCheck
on the scripts of their steps), and the tests of the Python scripts pass (the last two also in the
job `check` of CI; `scripts/check.sh` runs them all, in both tiers):

```bash
git ls-files '*.sh' | xargs uvx --from shellcheck-py==0.11.0.1 shellcheck -x
git ls-files '*.py' | xargs uvx --from ruff==0.17.6 ruff check
git ls-files '*.py' | xargs uvx --from ruff==0.17.6 ruff format --check
uvx --from actionlint-py==1.7.12.25 --with shellcheck-py==0.11.0.1 \
    actionlint .github/workflows/*.yml
uvx --with numpy --with matplotlib pytest -q scripts/tests
```

## WebAssembly dependencies

The browser build links PETSc (with Mmg) and libCEED compiled for `wasm32-wasip1` with wasi-sdk,
as static libraries in `deps/install/wasi`:

```bash
scripts/deps/build-wasi.sh       # into deps/install/wasi
scripts/deps/wasi-smoke/run.sh   # in wasmtime: Mmg adapts a square, and prints nothing itself
```

Both builds, native and wasm, copy the sources and apply the patches of `scripts/deps/patches`;
its `README.md` gives the reason and the upstream status of each patch, and the configure lines
of the wasm build. Both compile `__FILE__` relative to `deps/build` (the wasm build all its
paths, `-ffile-prefix-map`), so that PETSc's tracebacks carry no path of the machine which built
them, and `build.sh` does the same for the Rust sources of `voxstrata.wasm`.

## The browser build

`crates/voxstrata-wasm` is voxstrata for `wasm32-wasip1` (its crate documentation lists the
exports, [Contracts](contracts.md#live-api) the arrays). The cells run on the batched kernel of
sbmlsim-core (`kernel/2`, see [Cell models](methods/cells.md#kernel-path)), which the host
compiles from the SBML of the study and links to voxstrata; the engine path needs native code and
is refused. The build reads no files: the inputs are JSON, a scene whose mesh or maps are files
needs its mesh in the inputs. The crates choose by the feature `native` of `cells` and
`simulation` (on by default; off in the browser build) and by `target_os = "wasi"` for Zarr's
files (`maps`, `result.zarr`). MPI is PETSc's MPIUNI there, one process: every MPI call of the
Rust code goes through a function of `crates/petsc-sys/shim.c`, since MPIUNI defines them as
macros.

```bash
scripts/wasm/build.sh                     # target/wasm/voxstrata.wasm and what the tests need
CARGO_TARGET_DIR=target/wasm/host cargo test --manifest-path wasm/host/Cargo.toml
```

`build.sh` builds sbmlsim-core's `compiler.wasm` and `mathlib.wasm` at
`SBMLSIM_CORE_KERNEL_REV` of `deps/versions.env` from a clean checkout of that revision
(`deps/src/sbmlsim-core`) into `deps/install/sbmlsim-js`, compiles the kernel of the SPT model
with that compiler in Node (`scripts/wasm/compile_kernel.mjs`, as a page compiles it), builds the
native `voxstrata` (`deps/install/native-check`, or `NATIVE_DEPS`) and `voxstrata.wasm`, linked by
wasi-sdk's `wasm-ld` against its wasi-libc with an imported memory (`--import-memory`, from
`crates/voxstrata-wasm/build.rs`; `scripts/wasm/memory_section.mjs` records the minimum of the
import in the custom section `voxstrata.memory`), and writes their paths to
`target/wasm/artifacts.env`.

The tests of `wasm/host` run `voxstrata.wasm` in wasmtime as a page runs it: the kernel
instantiated with voxstrata's memory (which the host creates, `env.memory`) and mathlib,
voxstrata's imports `voxstrata_kernel.init`, `voxstrata_kernel.advance` and `voxstrata_kernel.assign`
bound to it. `lobule_matches_native` runs the SPT study of an hour on the lobule
(`testdata/studies/lobules/spt_1h.study.json`) natively and in wasm on the native mesh: the mesh
arrays agree bitwise, the fields within 1e-5 of their maximum and the cell values within
`1e-4 |y| + 1e-8` (measured: about 1e-14 relative; the math functions of mathlib and of the C
library differ in the last bits). `rule_outputs_match_native` does the same for the targets of
assignment rules which read a state (`necrosis_trigger` of the SPT model, its threshold lowered
so that it moves within the hour), evaluated by the kernel's `sbmlsim_kernel_assign`.
`cell_failure_matches_native` makes a cell fail (a pole in the SPT model's import rate): the error
names the same element, centroid and time as the native one. The others check the lobule meshed in
wasm against the mesher's bounds and twice the same, the refusals of the engine path and of a file
scene, and a cap of the memory (an error naming it, the host lives on).
`lobule_3d_runs_in_the_browser_build` (`tests/lobule3d.rs`) runs the tracer of the small 3D
lobule (`lobules3d/small.study.json`) natively and in wasm: on the native mesh, the mesh arrays and
the times bitwise and the fields within 1e-5 of their maximum (measured: bitwise equal); meshed in
wasm (Mmg's `mmg3d` and its level-set mode), the native mesh bit for bit with its quality, and the
same run. `slab_fits_the_browser` meshes the lobule demo's default slab
(`lobules3d/slab_h75.scene.json`) in wasm, 32,035 tetrahedra, and runs the demo's study on it to
its second output time within a memory of 2 GiB (its peak printed, 1804 MiB), so that it runs in a
browser which refuses to grow a memory to the 4 GiB of wasm32 (some phones and tablets);
`tall_slab_fits_the_address_space` does so with the demo's other slab, part A's of 150 um
(`slab.scene.json`, 63,974 tetrahedra), within the 4 GiB of wasm32 (3658 MiB: two fields at about
24 kB per tetrahedron each). `mmg_allows_itself_the_address_space` reads the memory Mmg
allows itself in wasm (`voxstrata_mmg_memory_limit` of `voxstrata-probe.wasm`): all of the address
space, so that the host's cap is the limit which holds. `slab_past_the_cap_names_it` runs the
150 um slab under a cap of 3 GiB, and under 160 MiB, where Mmg's own allocation fails in the
mesher: both errors name the cap and what failed. These three runs of the slabs take up to 3.7 GiB
of wasm memory each and run one at a time (an exclusive lock of `target/tmp/wasm-host-slabs.lock`,
whichever runner and however many runs of the tests), so that the 16 GB of a CI runner hold them.
`mesher_wall_times` (ignored) prints the time of the mesher in wasm.

The JavaScript glue `wasm/js/voxstrata.mjs` implements the live API
([Contracts](contracts.md#live-api)) over the exports of `voxstrata.wasm`: WASI preview 1 over
nothing (no files, stdout and stderr kept for the messages of a trap), the kernel compiled from
the SBML with sbmlsim-core's `compileKernel` and bound late to voxstrata's imports, one instance
per simulation. Its tests:

```bash
scripts/wasm/build.sh                     # also wasm/js/sbmlsim-core/ and the host's dump
npm ci --prefix wasm/js
npm test --prefix wasm/js
npm run typecheck --prefix wasm/js         # tsc of voxstrata.d.ts (TypeScript of the lock)
```

`test/node.test.mjs` runs the SPT study of 30 min on the generated lobule in Node (every mass
balance closes within 1e-8 of its largest term), the same study on the native mesher's `mesh.json`
against the wasmtime host (`target/wasm/host/debug/dump`, `wasm/host/src/bin/dump.rs`): every array
of every output time bitwise equal; the refusals of the engine path and of a file scene, a memory
cap (an `Error` naming it, then the next simulation runs), a trap (the simulation unusable after it,
another untouched) and an error which is not a trap. `slab_meshes_in_node` meshes the lobule demo's
150 um slab in Node with the demo's study under a cap of 4 GiB: 63,974 tetrahedra, its tags, finite
fields and cells at its second output time, and a memory past 2 GiB. The lobule demo, which runs the
browser build in a page, is tested with the viewer ([live mode](#live-mode)).

The kernel pool (`wasm/js/pool.mjs`, `createKernelPool` of `voxstrata.mjs`, typed in
`voxstrata.d.ts`; [Contracts](contracts.md#live-api)) runs the cells of a split step on Web Workers
of `kernel-worker.mjs` and the simulation's thread together. The points of a call of
`voxstrata_kernel.advance` lie in a `SharedArrayBuffer`, every participant takes chunks of them,
and each worker advances its chunks on a kernel instance of its own. Every point is an independent
integration, so the numbers are bitwise those of one thread for every pool size and chunk. The
pool needs `SharedArrayBuffer` (a cross-origin isolated page) and a thread which may block in
`Atomics.wait` (a worker, or Node's main thread; never a page's thread). The transport stays
serial. `test/pool.test.mjs` runs the pool in Node on worker threads (the adapter
`test/node-worker.mjs`): pools of 1, 2 and 3 workers with chunks of 3 and 17 points bitwise equal
to the run without a pool (`pool_matches_single_thread`), a worker which throws and one which
stalls give an `Error` which names it, calls below `minPoints` stay on the simulation's thread,
a pool serves one simulation at a time, and its buffer grows for a larger simulation.

The tests use at most 4 kernel workers. On a shared machine, cap them and the benchmark as the
scripts cap theirs (`PROC_CPUS`, default `0-9`, at nice 10):

```bash
taskset -c 0-9 nice -n 10 npm test --prefix wasm/js
taskset -c 0-9 nice -n 10 node wasm/js/bench/pool.mjs --workers 1,2,4 --rings 2 --end 1800
```

`wasm/js/bench/pool.mjs` runs the SPT study on the generated lobule (`--rings` 0, 1 or 2) without
a pool and with pools of the given numbers of kernel workers, and prints the wall time, the
speedup and the phases (`summary().phases`); its numbers are in
[the browser on all cores](results/2026-11-browser-multicore.md).

Lint of the browser build's paths (the crates without `native`, for the wasm target):

```bash
. deps/install/wasi/env.sh
CARGO_TARGET_DIR=target/wasm cargo clippy --target wasm32-wasip1 -p simulation -p cells -p maps \
  --no-default-features --lib -- -D warnings
CARGO_TARGET_DIR=target/wasm cargo clippy --target wasm32-wasip1 \
  --manifest-path crates/voxstrata-wasm/Cargo.toml --release -- -D warnings
```

## The viewer

`viewer/` is the viewer of results, a package of its own with the tooling of sbmlsim-web (Vue 3.5,
Vite 8, TypeScript 5.9, vue-tsc, vitest, Playwright, eslint with typescript-eslint and
eslint-plugin-vue, prettier; the exact versions in its lock). It reads `result/4` stores
([Contracts](contracts.md#result4)) over HTTP with `zarrita`: `openZarrResult(url)` in
`src/source/zarr.ts` gives a `ResultSource` (`src/source/types.ts`) with the root attributes, the
mesh (its dimension, vertices, cells, the tags of the cells and those of the facets), the times and
the cell ids, and reads one output time of one field or cell value as its one chunk, and its extent
(`extent(layer, t)`, the smallest and the largest value) as another. `scripts/fixture-result.ts`
writes the synthetic stores of the tests, `writeFixtureResult` a 2D one and `fixtureBox3d` the
tetrahedra of a box (a cube, a slab, a block of any side, turned, with a cavity). A store still
being written opens with the times written so far, and `refresh()` reads its root attributes
again.

`createRenderer(canvas)` in `src/gpu/renderer.ts` draws a mesh with WebGPU (only: without it,
it rejects with a message naming the browsers which have it): the fine triangles coloured by
nodal values (P1, linear within each triangle, the colour looked up per pixel) or by one value
per triangle (cell values, flat, through `geometry.ts` `perTriangle`), through a 256-entry
colormap (`colormap.ts`: viridis, cividis, magma, a diverging map and grey) with its entries at
the texel centres; then the mesh edges and the outlines of tags, all 4x multisampled. The vertices
go to the GPU relative to the scene's centre in f32, and the view (`view.ts`: fit, zoom about a
point, pan, um to CSS px and back) carries the offset, so that a scene in a slide's frame (about
3e4 um) keeps its precision zoomed in to single triangles. The canvas's backing store follows its
size in device pixels. The renderer keeps what it draws on the CPU, and a lost device is acquired
again and everything drawn again without a reload.

Under a result of a slide scene, the renderer draws the slide pyramid first
([Viewer](viewer.md#slides)). `openSlide(url)` in `src/source/slide.ts` reads OME-Zarr 0.4 (Zarr
v2, the bioformats2raw layout) and 0.5 (Zarr v3) with zarrita, places the levels in the slide
frame (coarser levels by the pyramid's geometry) and reads a tile as its chunks.
`src/gpu/slide-pass.ts` plans each frame (the visible tiles of the level of the view, coarser or
finer loaded tiles standing in for missing ones) and keeps the tiles as textures with an apron of
their neighbours' edges in a cache bounded by bytes (`lru.ts`); `slide-loader.ts` loads the tiles
the view wants, six at a time, nearest the centre first, and cancels those it leaves. The slide's
quads go to the GPU relative to the view's centre, and the view moves the origin of the mesh's
vertices to its centre when it is zoomed in far from it (`View.recentre`), so that slide and mesh
stay within a small fraction of a device pixel of each other also at the corners of a slide.

```bash
npm ci --prefix viewer
npm run lint --prefix viewer        # eslint and prettier
npm run typecheck --prefix viewer   # vue-tsc
npm test --prefix viewer            # vitest
(cd viewer && npx playwright install chromium)
npm run e2e --prefix viewer         # Playwright: Chromium with WebGPU on SwiftShader
```

The tests serve their stores from a static HTTP server of Node's `http` (`scripts/serve.ts`), so
that the source reads them as the viewer does. `scripts/fixture-result.ts` writes a small
synthetic store with zarrita, following the contract: the mesh and times are read back bitwise,
one output time of one field is exactly one request, and a store with 2 of 4 times written
refuses the later ones until a refresh finds them. `zarr_source_matches_voxstrata_run` runs the
default lobule with the SPT model for 3 outputs (`target/release/voxstrata`, with the native
dependencies' `env.sh` sourced) and compares every array of the source bitwise with the store
read by zarrita from the file system; it is skipped without that binary, as in CI.

The end-to-end tests (`e2e/`, Playwright) drive the renderer on a page of the Vite dev server
(`e2e/harness/render.html`) in headless Chromium with WebGPU on SwiftShader, Chromium's CPU
implementation of Vulkan. It takes the flags `--enable-unsafe-webgpu
--use-webgpu-adapter=swiftshader --use-angle=swiftshader --enable-features=Vulkan
--use-vulkan=swiftshader` (`playwright.config.ts`). Without the last three, the first frame
presented to a canvas ends the GPU instance. A machine with a GPU needs only
`--use-angle=swiftshader` and `--enable-features=Vulkan`; one without a GPU, such as a CI runner,
needs `--use-vulkan=swiftshader` too. The dev server listens on port 5181, or on the one
`VOXSTRATA_VIEWER_PORT` names: worktrees that run their tests at the same time each set a port of
their own (a taken port fails the run, it never tests another worktree's pages). The tests compare
the pixels of screenshots with the colormap: a linear field at device-pixel ratios 1 and 2 and
with a range narrower than its values, flat cell values, edges and tags (also across a change of
store), a lost device (restored, or not), `destroy()`, a change of the device-pixel ratio, and a
store of `voxstrata run` (skipped without the binary). The perfusion's tests (`e2e/flow2d.spec.ts`,
on `e2e/harness/flow2d.html`) hold the pressure lines and flow arrows of the 2D view
(`src/gpu/flow2d-overlay.ts`, their geometry by `flow2d.ts` on a worker, `flow2d.worker.ts`) to the
CPU's geometry: a linear pressure drawn as straight lines evenly spaced where its levels are, a
uniform velocity as parallel equal arrows along it, none for a velocity of zero, the arrows thinned
as the view zooms out, the lines and arrows of a slice at the CPU's, and nothing moved with them
off. The slide tests (`e2e/slide.spec.ts`) use synthetic pyramids of `scripts/fixture-slide.ts` in
both layouts: marks at known micrometres under mesh vertices at the corners of a slide-sized scene,
at every level, within 0.15 device px; the pixels across tile borders equal to the source pixels,
their means, and the apron's share; the requests of only the visible tiles; brightness, contrast and
opacity; and the slide's controls and refusals in the app. They keep screenshots on a neutral
background in `test-results/` for a look by eye. `e2e/site.spec.ts` bundles the viewer's page of the
site (`scripts/viewer/bundle.sh`, below) with a synthetic store as its example and serves it as
GitHub Pages would: the page opens its example, the store and the slide of `?result=` and `?slide=`
(the slide's tiles drawn), takes the colour scheme of its own site's palette of the documentation
(not another project site's of the origin), inside the element's shadow root too, fills the page
below its header, and holds at 390 px without horizontal scroll. There are no console errors in any
of them.

The viewer's page of the site (`docs/viewer/app/index.html`, `<voxstrata-viewer
result="example/result.zarr">`) gets the viewer's build in `viewer/` and its example beside it
from `scripts/viewer/bundle.sh <viewer dir> app <result.zarr>`, which the docs workflow runs on
the store of `testdata/studies/lobules/viewer_example.study.json` into `site/viewer`
([Viewer](viewer.md#building-it-locally)). The page of the 3D example
(`docs/viewer/app3d/index.html`) gets them from
`scripts/viewer/bundle.sh <viewer dir> app3d <result.zarr>`, on the store of
`testdata/studies/lobules3d/viewer_example.study.json`. Both load their colour scheme (the
documentation's palette, else the system's) and their styles from the
folder above them, `docs/viewer/page.js` and `docs/viewer/page.css`, which the site's build and
`bundle.sh` put there. `the 3D example opens in the 3D view` checks that the page of the 3D
example opens its store in the 3D view cut at mid-height, the 2D slice one click away and kept by a
reload, and `site_3d_example_opens` that `?view=2d` opens it on the slice at mid-height: on the 3D
fixture, or on a store of that study which `VOXSTRATA_VIEWER_SITE3D_STORE` names (its `result.zarr`).

The 3D view (`src/gpu3d/`, [Viewer](viewer.md#the-3d-view)) draws with its own renderer,
`createRenderer3d` of `renderer3d.ts`, on the device and the frame loop the 2D renderer shares:
the boundary surface of the tetrahedra (`boundary.ts`, on a worker) lit, cut by the plane of the
GPU's slice (`src/slice/gpu-slice.ts`, shared with the 2D view), whose cut face it colours as the
2D renderer colours a slice, its edges and the walls' tints and outlines (`lines3d.ts`), and the
picks of points (a pass of one texel per pick). The iso mode extracts the iso-surfaces on the GPU
(`iso-pass.ts`, marching tetrahedra over the slicer's tetrahedra, against the CPU's `iso.ts` in
`e2e/iso.spec.ts`), cell values averaged to the vertices first (`average-pass.ts`, by the table of
`average.ts` made on a worker once per mesh; frames are drawn without the iso-surfaces until it
is there; the same dispatch finds the span of the averages, read back when a panel's levels draw
nothing, for the note which says why), and draws them (`iso-draw.ts`) under the boundary drawn
as a see-through shell. Its vertex buffer grows with the triangles asked for and shrinks again
after a few extractions far below it; a buffer or face table the device has not the memory for
is not grown (the extraction told incomplete, or its faces drawn twice), and an extraction which
fails is a notice, not an error of the viewer. The volume mode resamples the nodal values (cell
values averaged first) into an r32float 3D texture over the mesh's box (`volume-pass.ts`, against
the CPU's `resample.ts` in `e2e/volume.spec.ts`), on a grid of voxels shared by the panels of the
mesh in the mode (`shared-volume.ts`; `gridFor`: 64 voxels per tetrahedron, at least 2^23, for
their number within 256 MiB), and ray marches it per pixel (`volume-draw.ts`,
`shaders/volume.wgsl`: trilinear by `textureLoad`, missing voxels left out, front to back, the
clip's kept side only, its density per mean chord of the mesh's box; at half the resolution while
the view moves), outlined by the boundary's feature edges
(`boundary.ts` `featuresOf`) depth-tested against the boundary and the cut face drawn into the
depth buffer alone (the cut face at the nearest depth: nothing of the kept body is in front of
it).
The camera is an orbit (`orbit.ts`), which the panels share (`src/ui/orbit-link.ts`).
`e2e/render3d.spec.ts` drives the renderer on its harness page against the 2D renderer's slice
and the colormap; `e2e/shell3d.spec.ts` the 3D view in the app (the switch, the camera and its
URL, the clip, pins, the layout at 1280 and 390 px, and a block of 1e5 um: its cut face the field
of the plane, a pick on the plane, and the walls of a cavity under its top face hidden at the
overview). The local gates `e2e/view3d.perf.ts` (the project `perf`, on the machine's GPU,
`e2e/gpu-browser.ts`) hold a frame of a turn of the seven lobules (451,779 tetrahedra) under 16
ms, the median of 60, timed from the start of its work to the GPU having done it
(`renderer3dStats().frameMs`), on a store of
`testdata/studies/lobules3d/perfusion.study.json` at `VOXSTRATA_PERF_LOBULES7` (default
`~/results/voxstrata/lobules7-h150-174a949/result.zarr`; without it the gate is skipped, saying so),
a move of the clip on 10^6 tetrahedra under 100 ms, in the iso mode on 10^6 tetrahedra a change
of a level and a new time (its values loaded before) under 200 ms each, and in the volume mode on
10^6 tetrahedra a new time under 500 ms at opacity 100 % and 5 % (its values resampled and its
cloud drawn) and a frame of a turn at 5 % under 33 ms, at 2e6 tetrahedra too; they print a turn in
the volume mode of the seven lobules, and all of them at 2e6 tetrahedra.

### Live mode

`<voxstrata-viewer live="<url>">` is the viewer of a run in the browser: the page of the
[lobule demo](demo.md) (`docs/demo/lobule/index.html`, `live="./"`). `src/live/run.ts` fetches
and compiles the modules of the bundle at that URL once, keeps the simulation worker
(`docs/demo/lobule/worker.mjs`, whose protocol is unchanged) across runs with its kernel pool,
and stops a run by terminating it; `src/live/isolation.ts` makes the page cross-origin isolated
with the service worker `coi.js` (one reload, guarded in `sessionStorage`). `createLiveSource` in
`src/source/live.ts` is a `ResultSource` of the worker's frames: `written()` grows with each,
`refresh()` has nothing to do, and the time bar covers the frames computed so far (on the newest
until the user scrubs back). Every frame stays in memory, at most 1 GB of them
(`LIVE_MAX_BYTES`): a run which would keep more is refused at its mesh. The panel
(`src/ui/LivePanel.vue`) holds the scene (the 2D lobule of its parameters, or a 3D slab of
`src/live/study.ts`: `?scene=slab3d`, 75 µm high, and `?scene=slab3d150`, 150 µm, which
`test/live-study.test.ts` holds to `testdata/studies/lobules3d/slab_h75.scene.json` and
`slab.scene.json`; the study of `src/live/demo.study.json`, which
the memory tests of the browser build run too), the parameters, Run and Stop, the mode, the
timing and the totals (the amounts in mol with an SI prefix, `formatAmount` of `src/ui/format.ts`,
per µm in 2D; the inflow in µm²/s in 2D, µm³/s in 3D), whose terms it shows
before the first frame (`PENDING_TOTALS`), so that it keeps its size. A 3D run opens on its slice
(`?slice=`), as a stored 3D result does.

`npm run build --prefix viewer` builds the viewer as `dist/voxstrata-viewer.js` (and its chunks),
which `scripts/wasm/bundle.sh <site dir>` places in `viewer/` beside the page and the browser
build in `<site dir>/demo/lobule/`, and the colour scheme and styles the page shares with the
viewer's pages (`docs/viewer/page.js`, `docs/viewer/page.css`) in `<site dir>/viewer/`, as on the
documentation's site:

```bash
scripts/wasm/build.sh --browser
npm ci --prefix viewer
scripts/wasm/bundle.sh target/wasm/site
node viewer/scripts/serve.ts target/wasm/site 8000   # http://127.0.0.1:8000/demo/lobule/
```

`e2e/live.spec.ts` bundles the site once for its tests (`e2e/live-site.ts`; skipped without the
browser build; `bundle.sh` runs under `scripts/lib/proc.sh`, so a time limit ends the build with
it), serves it without isolation headers, as GitHub Pages, and runs it in headless Chromium with
`?workers=2` for the CPU rules: 5 min on the kernel pool after at most one reload, the time bar over
all 6 frames, the page's L2 norm of S and sum of squares of S bitwise those of the same run in Node,
the totals in the shell's number format, more than 50 colours on the canvas for S and 20 for
`protein`, and the probe at a vertex and in a cell equal to the values of the Node run; a Stop which
ends the simulation worker with its kernel workers, the frames computed kept, the slider following
the newest frame until scrubbed back, and a new run after it; an error of voxstrata with its message,
then a run on the same worker; `?coi=0` and blocked service workers on one core without a reload,
bitwise as Node; a service worker whose install fails, which settles at once and is not tried again
on the next load; kernel workers which do not start and kernel workers which refuse the attach, both
on one core with the reason shown, bitwise as Node and not tried again; a Stop while voxstrata loads;
and the page at 390 px without horizontal scroll and at 1280 px, with nothing of the panel (its
totals too, from before the run through its loading, held there) nor the header's count, the time
bar or the legend moving while the frames come in. `live_slab_first_frame` opens `?scene=slab3d`:
the slab's fixed parameters shown and disabled, its first frame drawn in the 3D view, cut at
mid-height (the time from Run to it recorded, not gated on SwiftShader), the status naming its
tetrahedra, the 150 um slab chosen with its height, mesh and memory in the hint and its scene in
the address, and back to the 2D lobule with its inputs as they were. `3D follows a growing run`
turns the slab's view while it runs: the next frame is drawn in that view, its camera and its
address unchanged, and the 2D slice is one click away. The local gates `e2e/live-slab.perf.ts` (the
project `perf`, not in CI) take that first frame within 60 s on the machine's GPU, and run the
150 um slab to its end in Chromium and in Playwright's Firefox (`npx playwright install firefox`;
without it that run is skipped): its wasm memory past 2 GiB and within 4 GiB, its last frame in
the 3D view (in Firefox without WebGPU, as on Linux, the viewer's note instead), its wall time and
peak printed and a screenshot kept; `VOXSTRATA_PERF_TALL_MINUTES` (default 2) sets its minutes.
There are no console errors.

## CI

`.github/workflows/ci.yml` runs on every push to `main` (each to its end) and every pull request
(a newer push to a pull request cancels its running run): the format, the process hygiene of the
scripts, Clippy, the fast tests (the profile `ci`, [above](#tests)) and the doctests, on Ubuntu
24.04 with Open MPI and on Ubuntu 22.04 with MPICH, against the `native-check` dependencies,
which it caches (the key covers `deps/versions.env` but for the revision of sbmlsim-core, the build
scripts and the patches; saved right after their build), with the Cargo registry and the
dependencies' build artifacts in the target directory (rust-cache, keyed by the native
dependencies). The full suite, the heavy quality sweeps of the mesher (`quality_sweep_heavy_*`:
rings 1 to 4, 22 meshes; and the 3D meshes of more than 10^5 tetrahedra in `tests/volume.rs`;
ignored in the debug test run, in a release build) and ShellCheck and Ruff run locally, in
`scripts/check.sh`. Beside the job `check`, the job `wasm` runs the
browser build on Ubuntu 24.04: the native dependencies from the cache of the Open MPI leg (built
there on a miss), the wasi dependencies, sbmlsim-core's artifacts and the target directories
cached, `scripts/wasm/build.sh`, the format and Clippy of the browser build's crates, the tests
of `wasm/host`, the type check of `voxstrata.d.ts`, the Node tests of `wasm/js` and the
end-to-end tests of the viewer's [live mode](#live-mode) on that browser build. The job `viewer`
runs the lint, the type check, the unit tests and the end-to-end tests of the
[viewer](#the-viewer) in Node 24; the tests against a store of `voxstrata run` need the native
build and run in `scripts/check.sh`, those of the live page run in the job `wasm`.
The Cargo caches (rust-cache of both jobs, and the whole `target` of the job `wasm` under the
exact key of its dependencies, locks, toolchain, Cargo configuration, `build.sh` and the
workflow) are saved by runs on `main` only, when their key is new; pull requests restore
`main`'s entries and save none of their own, which keeps the repository's 10 GB of caches for
`main`. So the first run after a change of a lock, of the toolchain or of the workflow compiles
the dependencies from scratch until `main` has run with it. The dependency builds (native,
wasi, sbmlsim-core's artifacts) are saved by every run on a miss.
`.github/workflows/docs.yml` builds these pages (below), and in a job of its own the browser build
(`build.sh --browser`, the wasi dependencies from the cache of the job `wasm`), whose bundle with
the viewer's build goes to `demo/lobule/` of the site. Its job `example` builds the native
voxstrata in release (the native dependencies from the cache of the Open MPI leg of the job
`check`, under the same key, built there on a miss; rust-cache saved by `main`), runs the
viewer's example (`testdata/studies/lobules/viewer_example.study.json`, about 10 s) and bundles
its store with the viewer's page (`scripts/viewer/bundle.sh`) into `viewer/app/` of the site, and
the 3D example (`testdata/studies/lobules3d/viewer_example.study.json`, on 2 processes of 2
threads, within a step timeout of 20 min, its store at most 200 MB, which the step summary
reports) into `viewer/app3d/`.

Before a pull request is merged, check on its CI run that `fixture_mesh_is_stable`
(`crates/mesher/tests/mesher.rs`) and its 3D twin `straight_lobule_is_a_prism`
(`crates/mesher/tests/volume.rs`) passed on both legs of the job `check`: they compare the hash
of the mesher's mesh of a fixture with the stored `FIXTURE_HASH` (triangles, Mmg through PETSc's
`DMAdaptMetric`) and `FIXTURE_HASH_3D` (tetrahedra, Mmg's own mmg3d and mmg3dls), so a green leg
means the meshes of that image (its compiler, its libm, MPI and the PETSc and Mmg builds) are bit
for bit the stored ones. Both legs run them in the test step; whether the images agree with each
other and with a local build is known only from that run.

## Benchmarks and end-to-end runs

These need the slides, which are not in the repository, and run on the optimized build
(`native-opt`, `cargo build --release`).

- `scripts/e2e/m2_real_slide.sh`: the chain from a slide pair through slideviz to the four
  perfusion studies of milestone 2 and their analysis and figures
  ([results](results/2026-11-m2-real-slide.md#reproduce)).
- `scripts/bench/transport.sh`: the transport of the milestone 2 baseline (or of any study,
  `STUDY`) on each process count of `NPS` (1 and 4 by default, at most 4) with `-log_view`,
  seconds per step and the phases of `summary.json`, the KSPSetUp events, per field the builds of
  the multigrid by reason, the eigenvalue estimates of the smoothers and the iterations, and with
  cells the work of the solver per pass of the driven coupling
  ([performance](results/2026-11-m3-performance.md), [parallel](results/2026-11-parallel.md)).
- `scripts/bench/coupled.sh`: the batched SPT studies of cells and fields, shortened, with
  `-log_view`, the Krylov iterations per solve, the phases and the load of the machine; its
  default case, one coarse lobule for 1 h, runs in seconds and needs no slide
  ([performance](results/2026-11-m4-performance.md)). It starts every simulation through
  `run_sim` of `scripts/lib/proc.sh`: a wall-clock limit, CPUs 0-9 at nice 10, and no process
  left behind when the script ends, however it ends.
- `scripts/bench/split_step.sh`: the three regime examples of SPT on one lobule at several split
  steps and budgets of passes of the driven coupling against a reference at 5 s, on the lobule's
  mesh (1 h) and a coarser mesh (4 h, with necrosis), through the example `driven_run` (the
  limits of the passes set), compared by `scripts/bench/split_step.py` (uptake, necrotic share
  and Dice, output states, passes, fallbacks, minima, cost, the extraction of the lobule and the
  penetration length); about 2 h, no slide needed
  ([driven coupling](results/2026-11-driven-coupling.md)).
- `scripts/bench/bitwise_vs.sh <rev>`: the check of a change which is not to change the
  numbers: this tree against the commit `<rev>` (built in a worktree of its own under
  `target/bitwise/`), a lobule and a ring1 run of 2 min on one process and one thread each,
  their `result.zarr` compared byte for byte and their `summary.json` without the wall times and
  the threads; it exits 1 if anything differs. No slide needed. With `RTOL` set (for example
  `RTOL=1e-12`), a part which differs is compared again within that relative tolerance by the
  example `compare_runs` of `voxstrata` (`cargo run --release -p voxstrata --example compare_runs
  -- <run_a> <run_b> --rtol <r>`, also on its own): each number of `summary.json` relative to the
  largest magnitude in the element of the outermost array on its path (the whole of
  `fields.S.mass_balance[2]`, so that the noise of a flux which is zero up to rounding counts
  against the largest term of its balance) or, in no array, in the subtree of its top-level key,
  each array of `result.zarr` relative to its largest magnitude, integers, the structure and the
  mesh exactly; it prints `within RTOL (largest <x>)` or the deviations, and fails above `RTOL`
  (and on a part it cannot read, as an error). The yardstick of a change which may
  move 2D values by rounding only.
- The example `cpu_step_timing` of `voxel` (`cargo build --release -p voxel --example
  cpu_step_timing`): the step of the voxel transport on the CPU (the whole grid), the mean of
  `--steps` steps after `--warm`, and a hash of the state that tells whether two builds step the
  same bits. To compare a change of the sweep (`transport/sweep.rs`, `transport/plan.rs`, the
  wells) with its base, build the example once per tree, uninstrumented and each in its own
  target dir. Then run the builds alternately on a quiet machine, the order reversed every other
  round, for at least 5 rounds, and compare the medians. Use 4 idle cores of one NUMA node of
  hu-gpu under `nice -n 10 taskset`, for example set 10 beads and trees at `--voxel-um 400` on 4
  threads; the runs of a build spread by about 1 ms there. A loaded workstation gives outliers of
  several times the step. No slide needed.
- `scripts/bench/scaling.sh`: the scaling study, a study on every combination of processes
  (`--ranks`) and threads per process (`--threads`) within `--max-cores`, each run repeated
  (`--repeats`, the least stepping time counts) and each process bound to CPUs of its own; it
  writes `scaling.csv` (every run: the phases, the stepping time, the whole run, the load, the
  CPUs of each process and the counters of `summary.json` and `-log_view`) and `scaling.md`
  (the speedup and parallel efficiency of the stepping time, and whether the results have the
  bits of the fewest threads), and refuses the combinations over the cores
  ([parallel](results/2026-11-parallel.md#the-stand-in-acceptance)).
  `scripts/bench/test_scaling.sh` checks it on stand-ins (`scripts/check.sh` runs it). No slide
  needed.

All of these scripts source `scripts/lib/proc.sh` and start every `voxstrata` and `mpiexec` run
through its `run_sim <limit> <cmd...>`: a wall-clock limit (`LIMIT`), the CPUs `PROC_CPUS` (default
`0-9`, so at most 10 CPUs) at nice 10, and at most 4 MPI processes by default. The script runs in
a session of its own and takes down every process it started when it ends, however it ends:
normally, by an error, by TERM, INT or HUP, or by KILL of the script or of the shell which started
it; it needs no exec bit (`bash script.sh` works as well). `scripts/tests/proc_kill.sh` checks
this with a dummy script (no voxstrata needed, a few seconds): it stops the script in each of
these ways, and its wrapper also while the script is still starting, checks that no process of
it remains within 15 s, and checks the exit status of a normal run, a failing command and a
time-limit hit, and of a run started by `bash` without the exec bit. CI runs it. The scaling study
takes its CPUs from `--cpus` (default: those it may run on) in place of `PROC_CPUS`, and its
processes from `--ranks`.

### The scaling study on a large machine

The targets of the design's Goal 6 are for a machine of 32 cores or more: ring1 and rings 2
reach a parallel efficiency of at least 50 % in stepping time at 32 cores, and processes x
threads is no slower than processes alone at the same cores. One command per study, from the
repository root, on the optimized build (`scripts/deps/build-native.sh opt`; the script builds
`voxstrata` itself unless `VOXSTRATA` names one):

```bash
L=testdata/studies/lobules
mkdir -p scaling
# rings 2: the 19 lobules of two rings, with the cells and the split step of ring1.
jq '.mesh.rings = 2' $L/ring1.scene.json >scaling/rings2.scene.json
jq --arg scene "$PWD/scaling/rings2.scene.json" \
    --arg model "$PWD/testdata/models/spt_liver_cell.xml" \
    '.scene = $scene | .cells.model = $model' $L/ring1_spt_batched.study.json \
    >scaling/rings2_spt_batched.study.json
for study in $L/spt_intermediate.study.json $L/ring1_spt_batched.study.json \
    scaling/rings2_spt_batched.study.json; do
  scripts/bench/scaling.sh --study "$study" --end 600 --ranks 1,2,4,8,16,32 \
      --threads 1,2,4,8,16,32 --max-cores 32 --out "scaling/$(basename "$study" .study.json)"
done
```

Add `--mpi mpich` for MPICH, and `--cpus <list>` to keep the study to some CPUs. Each process
binds itself by its rank to cores of its own (`taskset`, with `mpiexec --bind-to none`), within
one NUMA node where they fit (the nodes filled in turn): one hardware thread of each of its cores
while ranks x threads fits the cores of `--cpus`, so no two threads of the run share a core, else
an equal share of the cores with the hyperthreads last. A run which fails (out of memory, over
`--limit`) is recorded as failed, the study goes on, and the script ends with status 1. The 21
combinations within 32 cores, 3 runs each, take a few hours per study.
`scaling/<study>/scaling.md` is the table for the
[results](results/2026-11-parallel.md#the-large-machine); `scaling.csv` has every run.

## Contributing

Work happens on branches and reaches `main` through pull requests, which CI must pass;
`scripts/check.sh --fast` passes after each change and `scripts/check.sh` before every pull
request. The commit
messages follow the conventional style of the history (`feat(pde): ...`, `fix(mesh): ...`,
`perf: ...`, `docs: ...`, `test: ...`). Every commit keeps `cargo fmt --check`, Clippy and the
tests clean.

- No model-specific or tissue-specific code in the crates: tags, maps, fields and models are data
  of the contracts. Liver names belong in the scenes, studies, test data and these pages.
- C code (the QFunctions, the dependencies, the generated cell models) is compiled with
  `-ffp-contract=off -fno-fast-math`, so that the numbers are the same on every target.
- A milestone starts with a design in `docs/superpowers/specs/` and a plan in
  `docs/superpowers/plans/`, and ends with its results in `docs/results/`.

## Documentation

These pages are built with [Zensical](https://zensical.org/) from `docs/` and `zensical.toml`
into the gitignored `site/`; the strict build, as the job docs of CI runs it, is a step of
`scripts/check.sh` (a link to a page outside the site, such as `docs/superpowers`, fails it):

```bash
uvx --from zensical==0.1.3 zensical build --clean --strict
uvx --from zensical==0.1.3 zensical serve      # a preview on http://localhost:8000
```

The workflow `docs` builds them on every pull request and every push to `main`, and publishes
them from `main` to [GitHub Pages](https://matthiaskoenig.github.io/voxstrata/).

A new results document goes into `docs/results/` with its figures in a folder of the same name,
gets an entry in the "Results" section of the `nav` in `zensical.toml` and a row in
`docs/results/index.md`.
