# Development

How slidesim is tested, measured and changed. The toolchain and the build of the native
dependencies are in [Installation](installation.md).

## Repository

| Path | Content |
| --- | --- |
| `crates/petsc-sys`, `crates/ceed-sys` | `bindgen` bindings of PETSc and libCEED |
| `crates/petsc`, `crates/ceed` | thin safe wrappers of the calls slidesim uses |
| `crates/contracts` | `scene/1` and `study/1` (serde), and their JSON Schemas in `schemas/` |
| `crates/mesh` | gmsh files and generated meshes to DMPlex with tags, refinement, partitioning, partition-independent element ids |
| `crates/mesher` | tagged polygons and ideal lobules to a graded, adapted triangle mesh (spade, Mmg through PETSc) |
| `crates/maps` | Zarr v3 maps: windowed reads, bilinear samples and gradients |
| `crates/pde` | P1 discretization, libCEED operators (QFunctions in `crates/pde/qfunctions/`), multigrid, transport, Darcy flow, mass balance, exchange with cells |
| `crates/cells` | cell models per element: the engine path and the batched path, natively (feature `native`); the batched kernel of sbmlsim-core in the browser build |
| `crates/simulation` | a study as a simulation in memory: setup, the coupled runs of fields and cells, stepped from output time to output time, the summary and the VTU outputs |
| `crates/slidesim` | the command line: `slidesim run` over `crates/simulation`, `slidesim mesh` |
| `crates/slidesim-wasm` | the browser build: slidesim in `wasm32-wasip1`, a reactor with a C ABI over its memory (not a member of the native workspace) |
| `wasm/host` | a wasmtime host of the browser build and its agreement tests with the native build (a workspace of its own) |
| `wasm/js` | the live API of the browser build: the JavaScript glue `slidesim.mjs`, its kernel pool (`pool.mjs`, `kernel-worker.mjs`), its TypeScript declarations, its Node and browser tests and the benchmark of the pool (`bench/`) |
| `docs/demo/lobule` | the page of the [lobule demo](demo.md) |
| `crates/test-support` | helpers of the tests, among them runs under `mpiexec` |
| `testdata/` | meshes, maps, models, contracts and example studies of the tests |
| `scripts/deps/` | the builds of the dependencies, native (`build-native.sh`) and wasm32-wasip1 (`build-wasi.sh`, with its smoke test `wasi-smoke/`), and their patches (`patches/`, each explained in its `README.md`) |
| `scripts/wasm/` | the build of the browser build and of what its tests need (`build.sh`), and the bundle of the lobule demo (`bundle.sh`) |
| `scripts/check.sh` | the checks before a push: what CI runs, the full test suite, the heavy mesher sweep and the browser build's tests |
| `scripts/e2e/`, `scripts/bench/` | the end-to-end runs on real slides, and the benchmarks |
| `spike/petsc-wasm/`, `spike/mmg/RESULT.md` | the spikes of milestone 0 (PETSc and libCEED from Rust in `wasm32-wasip1`) and milestone 4 (Mmg through `DMAdaptMetric`, natively and in `wasm32-wasip1`: its result; the code is in the history) |
| `docs/` | these pages; `docs/superpowers/` holds the design documents and plans of the milestones, which are not part of the site |

## Tests

Before every push, run

```bash
scripts/check.sh        # 20 to 30 min on 10 CPUs; --ci: what the job check of CI runs, as it does
```

It runs what CI runs and what CI leaves out: the format, the process hygiene of the scripts,
Clippy, the full test suite, the doctests, the heavy quality sweep of the mesher in a release
build, ShellCheck and Ruff (with `uvx`), and the browser build with its Clippy and its tests
when its prerequisites are there (below). Every step runs through `run_sim` of
`scripts/lib/proc.sh` (CPUs 0-9 at nice 10, a time limit, no process left behind); the tests run
on 4 threads. The single commands:

```bash
. deps/install/native-check/env.sh
cargo nextest run --workspace   # one process per test; some start mpiexec
cargo test --doc --workspace    # doctests, among them compile_fail tests
```

`.config/nextest.toml` runs the tests which start `mpiexec` alone, because MPI processes stall
when other tests take their CPUs, and ends a test which hangs after ten minutes. The tests which
compare runs on several threads (`*_across_threads`, and the pool of `crates/parallel`) are its
test group `across-threads`, one at a time: each takes as many CPUs as it has threads. The other
tests run on one thread each: `Threads::from_options(Some(1), ..)` in the tests of the library,
`SLIDESIM_THREADS=1` in those which run the CLI, unless a test is about the threads; the browser
build takes the default. The tests run against the `native-check` build (`-O2` with PETSc's
debugging checks).

The default profile is the full suite. CI runs the profile `ci`
(`cargo nextest run --workspace --profile ci`), which leaves out, by the filter of the profile in
`.config/nextest.toml`, the tests which only a local run runs:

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
  iterations, and the 2-process runs of the mesh, the flow and the multigrid.

They were about 567 s of the 915 s of test time on a CI runner when last measured, before the
bytes of the driven coupling on 1 and 4 threads (about 80 s locally) joined, most of it in tests
which run alone. CI keeps the contracts and schemas, the mesher's fixture and small
meshes, the toy lobule and the SPT toy study end to end through the CLI, and the 2-process runs
of the other crates on both MPI implementations. A test which grows beyond 10 s on a CI runner
joins the filter.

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

## Lint

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
```

The shell scripts and the Python of the scripts are kept clean of ShellCheck's and Ruff's
findings (not run in CI; `scripts/check.sh` runs them):

```bash
git ls-files '*.sh' | xargs uvx --from shellcheck-py shellcheck -x
git ls-files '*.py' | xargs uvx ruff check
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
them, and `build.sh` does the same for the Rust sources of `slidesim.wasm`.

## The browser build

`crates/slidesim-wasm` is slidesim for `wasm32-wasip1` (its crate documentation lists the
exports, [Contracts](contracts.md#live-api) the arrays). The cells run on the batched kernel of
sbmlsim-core (`kernel/2`, see [Cell models](methods/cells.md#kernel-path)), which the host
compiles from the SBML of the study and links to slidesim; the engine path needs native code and
is refused. The build reads no files: the inputs are JSON, a scene whose mesh or maps are files
needs its mesh in the inputs. The crates choose by the feature `native` of `cells` and
`simulation` (on by default; off in the browser build) and by `target_os = "wasi"` for Zarr's
files (`maps`, `result.zarr`). MPI is PETSc's MPIUNI there, one process: every MPI call of the
Rust code goes through a function of `crates/petsc-sys/shim.c`, since MPIUNI defines them as
macros.

```bash
scripts/wasm/build.sh                     # target/wasm/slidesim.wasm and what the tests need
CARGO_TARGET_DIR=target/wasm/host cargo test --manifest-path wasm/host/Cargo.toml
```

`build.sh` builds sbmlsim-core's `compiler.wasm` and `mathlib.wasm` at
`SBMLSIM_CORE_KERNEL_REV` of `deps/versions.env` from a clean checkout of that revision
(`deps/src/sbmlsim-core`) into `deps/install/sbmlsim-js`, compiles the kernel of the SPT model
with that compiler in Node (`scripts/wasm/compile_kernel.mjs`, as a page compiles it), builds the
native `slidesim` (`deps/install/native-check`, or `NATIVE_DEPS`) and `slidesim.wasm`, linked by
wasi-sdk's `wasm-ld` against its wasi-libc with an imported memory (`--import-memory`, from
`crates/slidesim-wasm/build.rs`; `scripts/wasm/memory_section.mjs` records the minimum of the
import in the custom section `slidesim.memory`), and writes their paths to
`target/wasm/artifacts.env`.

The tests of `wasm/host` run `slidesim.wasm` in wasmtime as a page runs it: the kernel
instantiated with slidesim's memory (which the host creates, `env.memory`) and mathlib,
slidesim's imports `slidesim_kernel.init`, `slidesim_kernel.advance` and `slidesim_kernel.assign`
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
scene, and a cap of the memory (an error naming it, the host lives on). `mesher_wall_times`
(ignored) prints the time of the mesher in wasm.

The JavaScript glue `wasm/js/slidesim.mjs` implements the live API
([Contracts](contracts.md#live-api)) over the exports of `slidesim.wasm`: WASI preview 1 over
nothing (no files, stdout and stderr kept for the messages of a trap), the kernel compiled from
the SBML with sbmlsim-core's `compileKernel` and bound late to slidesim's imports, one instance
per simulation. Its tests:

```bash
scripts/wasm/build.sh                     # also wasm/js/sbmlsim-core/ and the host's dump
npm ci --prefix wasm/js
npx --prefix wasm/js playwright install chromium
npm test --prefix wasm/js
npm run typecheck --prefix wasm/js         # tsc of slidesim.d.ts (TypeScript of the lock)
```

`test/node.test.mjs` runs the SPT study of 30 min on the generated lobule in Node (every mass
balance closes within 1e-8 of its largest term), the same study on the native mesher's `mesh.json`
against the wasmtime host (`target/wasm/host/debug/dump`, `wasm/host/src/bin/dump.rs`): every
array of every output time bitwise equal; the refusals of the engine path and of a file scene,
a memory cap (an `Error` naming it, then the next simulation runs), a trap (the simulation
unusable after it, another untouched) and an error which is not a trap. `test/browser.test.mjs`
serves the demo's bundle (`scripts/wasm/bundle.sh`, without isolation headers, as GitHub Pages)
and runs it in headless Chromium (Playwright), with `?workers=2` or `3` for the CPU rules: 10 min
with a drawing which is not uniform, no console errors, and the page's L2 norm of S equal to that
of the same run in Node bitwise; the page isolated by its service worker after at most one reload
and running on the kernel pool, bitwise as Node; `?coi=0` and blocked service workers on one
core without a reload; a service worker whose install fails, which settles at once and is not
tried again on the next load; kernel workers which do not start and kernel workers which refuse
the attach, both on one core with the reason shown, bitwise as Node and not tried again; and a
Stop which ends the simulation worker with its kernel workers.

The kernel pool (`wasm/js/pool.mjs`, `createKernelPool` of `slidesim.mjs`, typed in
`slidesim.d.ts`; [Contracts](contracts.md#live-api)) runs the cells of a split step on Web Workers
of `kernel-worker.mjs` and the simulation's thread together. The points of a call of
`slidesim_kernel.advance` lie in a `SharedArrayBuffer`, every participant takes chunks of them,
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
  --manifest-path crates/slidesim-wasm/Cargo.toml --release -- -D warnings
```

## CI

`.github/workflows/ci.yml` runs on every push to `main` (each to its end) and every pull request (a
newer push to a pull request cancels its running run): the format, the process hygiene of the
scripts, Clippy, the fast tests (the profile `ci`, [above](#tests)) and the doctests, on Ubuntu
24.04 with Open MPI and on Ubuntu 22.04 with MPICH, against the `native-check` dependencies, which
it caches (the key covers `deps/versions.env` but for the revision of sbmlsim-core, the build
scripts and the patches; saved right after their build), with the Cargo registry and the
dependencies' build artifacts in the target directory (rust-cache, keyed by the native
dependencies). The full suite, the heavy quality sweep of the mesher (`quality_sweep_heavy`:
rings 2 to 4, about 30 meshes, ignored in the debug test run, in a release build) and ShellCheck
and Ruff run locally, in `scripts/check.sh`. Beside the job `check`, the job `wasm` runs the
browser build on Ubuntu 24.04: the native dependencies from the cache of the Open MPI leg (built
there on a miss), the wasi dependencies, sbmlsim-core's artifacts and the target directories
cached, `scripts/wasm/build.sh`, the format and Clippy of the browser build's crates, the tests
of `wasm/host`, the type check of `slidesim.d.ts` and the Node and browser tests of `wasm/js`.
The Cargo caches (rust-cache of both jobs, and the whole `target` of the job `wasm` under the
exact key of its dependencies, locks, toolchain, Cargo configuration, `build.sh` and the
workflow) are saved by runs on `main` only, when their key is new; pull requests restore
`main`'s entries and save none of their own, which keeps the repository's 10 GB of caches for
`main`. So the first run after a change of a lock, of the toolchain or of the workflow compiles
the dependencies from scratch until `main` has run with it. The dependency builds (native,
wasi, sbmlsim-core's artifacts) are saved by every run on a miss.
`.github/workflows/docs.yml` builds these pages (below), and in a job of its own the browser build
(`build.sh --browser`, the wasi dependencies from the cache of the job `wasm`), whose bundle goes
to `demo/lobule/` of the site.

Before a pull request is merged, check on its CI run that `fixture_mesh_is_stable`
(`crates/mesher/tests/mesher.rs`) passed on both legs of the job `check`: it compares the hash of
the mesher's mesh of a fixture with the stored `FIXTURE_HASH`, so a green leg means the mesh of
that image (its compiler, MPI and PETSc build) is bit for bit the stored one. Both legs run it in
the test step; whether the images agree with each other and with a local build is known only
from that run.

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
  the threads; it exits 1 if anything differs. No slide needed.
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

All of these scripts source `scripts/lib/proc.sh` and start every `slidesim` and `mpiexec` run
through its `run_sim <limit> <cmd...>`: a wall-clock limit (`LIMIT`), the CPUs `PROC_CPUS` (default
`0-9`, so at most 10 CPUs) at nice 10, and at most 4 MPI processes by default. The script runs in
a session of its own and takes down every process it started when it ends, however it ends:
normally, by an error, by TERM, INT or HUP, or by KILL of the script or of the shell which started
it; it needs no exec bit (`bash script.sh` works as well). `scripts/tests/proc_kill.sh` checks
this with a dummy script (no slidesim needed, a few seconds): it stops the script in each of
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
`slidesim` itself unless `SLIDESIM` names one):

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
`scripts/check.sh` passes before every push. The commit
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
into the gitignored `site/`:

```bash
uvx --from zensical==0.1.3 zensical build --clean --strict
uvx --from zensical==0.1.3 zensical serve      # a preview on http://localhost:8000
```

The workflow `docs` builds them on every pull request and every push to `main`, and publishes
them from `main` to [GitHub Pages](https://matthiaskoenig.github.io/slidesim/).

A new results document goes into `docs/results/` with its figures in a folder of the same name,
gets an entry in the "Results" section of the `nav` in `zensical.toml` and a row in
`docs/results/index.md`.
