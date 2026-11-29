# slidesim: the transport and the cells in parallel - Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** remove the transport's solver waste, then run the cells, the transport and the output
on rayon threads inside every MPI process. The browser uses the same Rust on Web Workers through
a `wasm32-wasip1-threads` build. Results are bitwise identical for every thread count.

**Architecture:**
- One persistent rayon pool per process. PETSc stays on the owning thread.
- Our threaded loops run on raw slices of PETSc's arrays, in fixed blocks and a fixed order:
  - AFC node gathers;
  - COO values;
  - a SeqAIJ mat-vec installed with `MatSetOperation`;
  - vector ops installed with `VecSetOperation`, with fixed-block reductions.
- The browser build adds shared memory and wasi-threads `thread-spawn` on pre-started Workers. It
  replaces the JS kernel pool.

**Tech Stack:**
- Rust 1.100.0 with rayon 1.x / rayon-core 1.13;
- PETSc v3.26.1, libCEED v1.1.2, MPI (Open MPI, MPICH in CI);
- cargo-nextest, zarrs;
- wasi-sdk 34.0 (`wasm32-wasip1` and `wasm32-wasip1-threads`), wasmtime in `wasm/host`;
- Node 24, Playwright, the viewer (Vue 3.5, Vite 8).

**Spec:** `docs/superpowers/specs/2026-11-29-slidesim-parallel-design.md` (binding).

## Global Constraints

- **Machine.** At most 10 CPUs on this shared machine: `taskset -c 0-9 nice -n 10`,
  `CARGO_BUILD_JOBS=10`, nextest `--test-threads 3`, and MPI -n at most 4. Tests use at most 4
  threads and 2 processes in CI. Small, short runs. No process, thread or Worker outlives its
  launcher (`scripts/lib/proc.sh`). Check `pgrep -fa 'slidesim|mpiexec|node|chrom'` after each
  run.
- **Commits.** Conventional commits. No agent attribution anywhere: no `Co-Authored-By`, no
  "Generated with", in commits, PRs or docs. Never the em dash. Never hand-edit CHANGELOG or
  generated files: `cargo run -p contracts --example write-schemas` regenerates the schemas.
- **Dependencies.** Our own libraries at their latest release (sbmlsim-core 0.46.0 now, the next
  release once it exists).
- **No backwards compatibility.** `createKernelPool`, the `pool` option and `?workers=` are
  removed, not kept beside `threads`.
- **Numbers.** Only three switches may change them, each once and each measured against the
  reference metrics: Task 2 (solver), Task 5 (AFC gather order) and Task 7 (fixed-block
  reductions). Every other task keeps every field and cell array bitwise identical to its parent
  commit at 1 thread.
- **Reproducibility.** At a fixed process count, results are bitwise identical for 1, 2, 3 and 4
  threads.
- **PETSc** is called only from the thread that owns the `Problem`.
- **Units and contracts.** Units um, s, mM. A contract change (`summary.json` fields, `study/1`
  options) is made at the root: contracts, schemas, docs and every consumer.
- **Branches and PRs.**
  - Tasks 1-9: branch `feat/parallel` from main. Its PR targets main.
  - Tasks 10-12: branch `feat/parallel-wasm`, from main once `feat/viewer-v1` and `feat/parallel`
    are merged.
  - Task 13 waits for the sbmlsim-core 0.47.0 release.
  - Merging follows the user's standing permission: the final review is clean and CI is green.

## Review Focus

1. **A rayon thread entering PETSc.** Any PETSc call from a pool thread must fail the debug
   assertion, not corrupt memory: Task 3 test `petsc_call_off_owner_thread_panics`.
2. **A panic or an error inside a pool thread**, for example a failing cell block. It becomes the
   same named error as on one thread and never aborts or hangs the process. On several processes
   it is agreed collectively: Task 4 test `failing_cell_block_names_the_cell_on_threads`.
3. **Oversubscription under MPI.** Unbound `mpiexec -n 4` on 10 CPUs must not start 40 threads:
   Task 3 test `default_threads_divides_overlapping_masks`.
4. **Bitwise drift that appears only at 3 threads or with uneven blocks**, from a reduction or a
   scatter that crept in: Tasks 4-7 tests `*_bitwise_across_threads` with 1, 2, 3 and 4 threads,
   and a forced block size of 7 where the spec says the block size is irrelevant.
5. **A browser page calling `threads > 1` on its main thread**, or a page without isolation. It
   gets a named error or the build without threads, never a hang: Task 11 test
   `main_thread_refuses_threads` and Task 12 test `live_page_without_isolation_runs_one_thread`.

---

### Task 1: Measure the solver waste (phase 1, part 1)

**Files:**
- Modify:
  - `crates/pde/src/problem.rs`, to count the rebuilds by reason;
  - `crates/simulation/src/summary.rs`, or the file that writes summary.json;
  - `crates/contracts/src/result.rs`, or the summary contract, then regenerate the schemas.
- Create: `scripts/bench/transport.sh` (a `-log_view` run of a study at a given process count,
  under proc.sh) and `docs/results/2026-11-parallel.md` (its first section).
- Test: `crates/pde/tests/coupling_terms.rs`, `crates/slidesim/tests/driven.rs`.

**Interfaces:**
- Produces:
  - `Problem::preconditioner_builds_by_reason() -> BuildReasons { out_of_range, repeated_shift,
    sink }`;
  - summary.json `fields.<id>.preconditioner_builds: { out_of_range, repeated_shift, sink }`;
  - `scripts/bench/transport.sh <study> <end> <np> [petsc options]`, which writes `-log_view`
    and summary.json to an output directory.

- [ ] Step 1: tests.
  - `builds_by_reason_sum_to_builds`: the counts by reason add up to `preconditioner_builds()`.
  - `sink_change_beyond_range_counts_as_sink`: the existing coupling-terms scenario of a sink
    twice as large adds 1 to `sink`.
  - `summary_reports_builds_by_reason`: a 10 min lobule run writes the three counts.

  Run them and expect failures.
- [ ] Step 2: implement the counts and the summary fields, and regenerate the schemas.
- [ ] Step 3: measure the lobule and ring1 in the three regimes:
  - the builds per split step and per pass, by reason;
  - the `KSPSetUp` events of the smoothers (count and time);
  - the BDF2 restarts per pass.

  Write the measurement to the results page: where the 22 % comes from. State the phase 1 goal
  as at least half of the removable part, as a ledger ruling with its number.
- [ ] Step 4: commit `feat(pde): the preconditioner builds by reason in summary.json` and
  `bench: the transport's PETSc log, measured`.

### Task 2: Remove the waste (phase 1, part 2; switch 1)

**Files:**
- Modify: `crates/pde/src/problem.rs`, `crates/pde/src/multigrid.rs`, their doc comments, and
  `docs/results/2026-11-parallel.md`.
- Test: `crates/pde/tests/{multigrid,coupling_terms,advection,high_peclet,verification}.rs`,
  `crates/slidesim/tests/driven.rs`.

**Interfaces:**
- Consumes: Task 1's measurement.
- Produces: the new default of `Problem` (which preconditioner, which bounds, which rebuild rule),
  overridable by `solver.petsc_options` as before.

- [ ] Step 1: candidates from the measurement, each tried through study `petsc_options` or a
  constant first:
  - a changed rebuild rule;
  - bounds kept or set by Gershgorin;
  - GMRES with Jacobi or ILU(0)/block Jacobi without multigrid;
  - SNES lagging.

  Table the transport time, Krylov and Newton iterations, and the reference metrics per regime.
- [ ] Step 2: make the winner the default. The tests that pin the old behaviour change with it:
  the iteration counts in `multigrid.rs` tests and the rebuild tests in `coupling_terms.rs`.
- [ ] Step 3: run the accuracy gates and expect them to pass:
  - `driven_non_negative` for `f_metabolism` 1, 10 and 100 on 2 processes;
  - the regime agreement tests;
  - the manufactured-solution orders in `verification.rs`;
  - `high_peclet`;
  - the driven-coupling goal metrics against their references (the scripts of
    `docs/results/2026-11-driven-coupling.md`), each within a tenth of its margin or ruled.
- [ ] Step 4: `bash scripts/check.sh`, CPU-capped. Commit `perf(pde): <the change>, the
  transport <x> % faster at unchanged accuracy`.

### Task 3: The thread pool, the output and the PETSc thread rule

**Files:**
- Create: `crates/simulation/src/threads.rs`.
- Modify:
  - `crates/slidesim/src/main.rs` (`--threads`);
  - `crates/simulation/src/{lib.rs,result.rs}`: `one_thread()` replaced by the pool's count at
    `result.rs:514`;
  - `crates/petsc/src/lib.rs` (the owner check);
  - the summary contract, then regenerate the schemas;
  - `docs/usage.md` and `docs/development.md`.
- Test: `crates/simulation/tests/simulation.rs`, `crates/petsc/tests/` (new file
  `threads.rs`), `crates/slidesim/tests/cli.rs`.

**Interfaces:**
- Produces:
  - `pub struct Parallel` (cheap clone, holds `Arc<rayon::ThreadPool>`), with
    `Parallel::threads() -> usize` and `Parallel::run<R: Send>(&self, f: impl FnOnce() -> R +
    Send) -> R`. Later tasks take a `&Parallel`.
  - `pub fn default_threads(mask: usize, ranks_on_node: usize, masks_overlap: bool) -> usize`.
  - `Parallel::from_options(cli: Option<usize>, env: Option<&str>, comm: &Comm) ->
    Result<Parallel>`. The CLI wins over `SLIDESIM_THREADS`, which wins over the default.
  - `petsc::owner_thread_check()`, called at the entry of the safe wrappers in debug builds.
  - summary.json `threads: { count, source: "cli" | "env" | "default" }`.

- [ ] Step 1: tests.
  - `default_threads_divides_overlapping_masks`: (10, 4, true) gives 2, and (10, 4, false) gives
    10.
  - `cli_threads_beat_env`.
  - `summary_records_threads`.
  - `petsc_call_off_owner_thread_panics` (debug only, `#[cfg(debug_assertions)]`).
  - `output_bytes_independent_of_threads`: the result.zarr chunks of a 5 min lobule run on 1 and
    4 threads are byte-identical.
- [ ] Step 2: implement:
  - the pool, built once in the simulation, with `num_threads(1).use_current_thread()` for 1;
  - the masks from `sched_getaffinity`, compared across the node's ranks with
    `MPI_Comm_split_type` and an allgather;
  - the CLI option and the env variable;
  - the zarrs concurrent target;
  - the owner check.
- [ ] Step 3: `cargo nextest run --workspace`, CPU-capped. Commit `feat(simulation): one rayon pool
  per process, --threads, the output on its threads`.

### Task 4: The batched cells on threads

**Files:**
- Modify: `crates/cells/src/batched.rs`, `crates/cells/src/lib.rs`, `crates/ceed/src/lib.rs` (only
  if a per-thread `Ceed` needs it).
- Test: `crates/cells/tests/batched.rs`, `crates/slidesim/tests/driven.rs`.

**Interfaces:**
- Consumes: `Parallel` (Task 3).
- Produces: `BatchedCells::new(..., parallel: &Parallel)`. Each pool thread owns one `Batch`, with
  its own `Ceed` and `QFunction`, created lazily and kept for the run. Points go in fixed blocks of
  `CELL_BLOCK` (a constant, overridable in tests).

- [ ] Step 1: tests.
  - `batched_cells_bitwise_across_threads`: 1, 2, 3 and 4 threads give equal states, counts and
    exchanges, compared as bytes.
  - `batched_cells_independent_of_block_size`: block 7 against the default.
  - `failing_cell_block_names_the_cell_on_threads`: the existing failing-cell scenario on 3
    threads gives the same error text as on 1.
  - `driven_bitwise_across_threads`: the lobule for 10 min on 1 process and 1 and 4 threads,
    all fields and cells as bytes. Run it on 2 processes too.
- [ ] Step 2: implement the per-thread batches and block dispatch through `Parallel::run` with
  `par_chunks`. A panic in a block is caught and converted into the error path.
- [ ] Step 3: nextest, CPU-capped. Commit `feat(cells): the batched cells on the process's threads`.

### Task 5: AFC on threads, node-centric (switch 2)

**Files:**
- Modify: `crates/pde/src/afc.rs` and `crates/pde/src/operators.rs` (`Rc<Edges>`, `PointData` and
  `Shared` to `Arc` where the loops read them).
- Test: `crates/pde/tests/{positivity,advection,high_peclet,verification}.rs`, plus a new unit
  test module in `afc.rs`.

**Interfaces:**
- Consumes: `Parallel`.
- Produces:
  - `Afc::new(..., parallel: &Parallel)`;
  - a node-to-edge CSR built once per mesh (`NodeEdges { offsets, edges }`);
  - edge fluxes in one array per edge, and the nodes gathering them in CSR order.

- [ ] Step 1: tests.
  - `afc_bitwise_across_threads`: limiter sums and limited fluxes on 1, 2, 3 and 4 threads, as
    bytes.
  - `afc_independent_of_block_size`: block 7 against the default.
  - `afc_gather_matches_scatter_to_rounding`: the new order against the old one at 1e-14
    relative, a one-time check kept as a test.
  - The positivity, convergence-order and high-Peclet tests keep their bounds.
- [ ] Step 2: implement the gathers and replace the edge scatter for every thread count.
- [ ] Step 3: run the accuracy gates of Task 2 Step 3 and record the switch in the results page.
  Commit `perf(pde): the flux correction on threads, gathered per node`.

### Task 6: The limited reassembly and the mat-vec on threads

**Files:**
- Modify:
  - `crates/pde/src/problem.rs` (`reassemble_limited`) and the COO value loop;
  - `crates/petsc/src/matrix.rs`, or wherever `Matrix` lives: `set_operation` and
    `seq_aij_arrays`;
  - `crates/pde/src/multigrid.rs`, which installs the multiply on the level matrices.
- Test: `crates/petsc/tests/threads.rs`, `crates/pde/tests/multigrid.rs`.

**Interfaces:**
- Consumes: `Parallel`.
- Produces:
  - `Matrix::set_mult(&mut self, parallel: &Parallel)`, which installs `MATOP_MULT` and
    `MATOP_MULT_ADD` on the `MATSEQAIJ` matrix or on both blocks of an MPIAIJ;
  - the COO values computed by element block in parallel.

- [ ] Step 1: tests.
  - `threaded_mat_mult_equals_petsc`: `MatMult` and `MatMultAdd` of the level matrices of ring1's
    mesh, on 1 and 2 processes, are bitwise equal to PETSc's own kernel.
  - `coo_values_bitwise_unchanged`: the COO value array equals the serial one as bytes.
  - `transport_bitwise_across_threads`: a transport-only problem stepped on 1, 2, 3 and 4 threads.
  - `driven_bitwise_against_parent`: the 10 min lobule at 1 thread equals Task 5's head as bytes.
- [ ] Step 2: verify that MPIAIJ's multiply calls the blocks' operations. If it does not, install
  the operation on the MPIAIJ and do the scatter through PETSc's `VecScatter` of the matrix, as
  PETSc does. Implement it.
- [ ] Step 3: measure the COO insertion's share and record it (the threshold of 10 % for Task 8).
  Commit `perf(pde): the limited reassembly and the mat-vec on threads`.

### Task 7: The vector ops on threads (phase 5; switch 3)

**Files:**
- Create: `crates/pde/src/vecops.rs`.
- Modify: `crates/petsc/src/vector.rs` (`set_operation`); the creation of the transport's vectors
  in `crates/pde/src/problem.rs`.
- Test: `crates/petsc/tests/threads.rs`, `crates/pde/tests/verification.rs`.

**Interfaces:**
- Produces:
  - `pub const REDUCTION_BLOCK: usize`;
  - `install_vec_ops(v: &mut Vector, parallel: &Parallel)` for dot, mdot, norm, axpy, aypx,
    waxpy, maxpy, pointwise mult, scale, set and copy. Reductions sum fixed blocks in block order,
    and on several processes PETSc's `MPI_Allreduce` is kept.

- [ ] Step 1: tests.
  - `vec_ops_bitwise_across_threads`: each op on 1, 2, 3 and 4 threads, as bytes.
  - `vec_duplicate_keeps_ops`: a `VecDuplicate` of a vector with the ops installed uses them, by
    a counter in debug builds.
  - `reduction_matches_petsc_to_rounding`: within 1e-14 relative of PETSc's dot and norm.
  - `driven_bitwise_across_threads` (Task 4) still passes.
- [ ] Step 2: implement. If `vec_duplicate_keeps_ops` fails, register a Vec type that derives
  from the standard one and keeps the ops, and create the transport's vectors with it.
- [ ] Step 3: run the accuracy gates of Task 2 Step 3, record the switch, and commit `perf(pde):
  the vector ops of the transport on threads, reductions in fixed blocks`.

### Task 8: The MPI imbalance (phase 4)

**Files:**
- Modify: `crates/mesh/src/lib.rs` (partition weights, the PT-Scotch check). Also
  `crates/pde/src/problem.rs` if COO is still above 10 %: owned interior rows written directly,
  COO for the interface rows.
- Test: `crates/mesh/tests/`, `crates/slidesim/tests/driven.rs`.

**Interfaces:**
- Produces: summary.json `partition: { partitioner, imbalance }` (the max/min of the owned rows
  and of the halo sizes).

- [ ] Step 1: measure ring1 at 1, 2 and 4 processes × 1 thread with binding, at a quiet time
  (load under 2):
  - `MatSetValuesCOO`, its remote share, the scatter imbalance;
  - the partitioner used;
  - the owned rows and the halo per process.
- [ ] Step 2: tests.
  - `partition_reports_partitioner_and_imbalance`.
  - `ptscotch_is_used_when_built`.
  - If the direct write is built: `direct_rows_bitwise_equal_coo` (the assembled matrix as bytes
    equals the COO one).
- [ ] Step 3: implement the fix the measurement points to, and record Goal 5's numbers. Commit
  `perf(mesh): <the fix>`.

### Task 9: The scaling study, the results page and the native PR

**Files:**
- Create: `scripts/bench/scaling.sh`.
- Modify: `docs/results/2026-11-parallel.md`, `docs/development.md` (the large-machine command),
  `docs/usage.md` (`--threads`, `SLIDESIM_THREADS`, the summary fields), `zensical.toml`.

**Interfaces:**
- Produces: `scripts/bench/scaling.sh --study <file> --end <s> --ranks 1,2,4 --threads 1,2,5
  --max-cores N [--mpi openmpi|mpich] --out <dir>`. It writes `scaling.csv` and `scaling.md`
  with the stepping time, the whole run and every phase. It refuses combinations over the cores
  and runs under proc.sh.

- [ ] Step 1: run the stand-in acceptance:
  - ring1 at 1 and 5 threads (and 10, reported) on 1 process: Goal 2;
  - 2×2 against 4×1;
  - the lobule at 1 to 5 threads.

  Write the tables and the serial parts (setup, meshing, pressure) to the results page.
- [ ] Step 2: `uvx --from zensical==0.1.3 zensical build --clean --strict` and `bash
  scripts/check.sh`, CPU-capped. Expect both to pass.
- [ ] Step 3: commit `docs: the parallel transport and cells, measured`. Push `feat/parallel` and
  open the PR against main with the results and the test evidence.

### Task 10: The threads build of the C dependencies and of slidesim.wasm (phase 3)

**Files:**
- Modify:
  - `scripts/deps/build-wasi.sh`, for a second sysroot target `wasm32-wasip1-threads` with
    `-pthread` (PETSc, libCEED, Mmg, f2cblaslapack);
  - `scripts/wasm/build.sh`, for both artifacts: `slidesim.wasm` and `slidesim-threads.wasm`,
    the latter with `--shared-memory --max-memory=2147483648` and the threads reactor
    `crt1-reactor.o`;
  - `deps/versions.env` (cache keys), the CI workflows (both builds, both cached);
  - `wasm/host`, so the wasmtime host runs the threads build with wasi-threads.
- Test: `wasm/host/tests/agreement.rs`.

**Interfaces:**
- Produces: `target/wasm/slidesim-threads.wasm`, exporting `wasi_thread_start`, importing
  `wasi.thread-spawn` and a shared `env.memory`, with the `slidesim.memory` section recording the
  minimum and the maximum.

- [ ] Step 1: tests.
  - `threads_build_matches_plain_build`: the wasmtime host on both artifacts, 1 and 3 threads,
    with fields and cells bitwise equal.
  - The existing agreement tests against native pass for both.
- [ ] Step 2: verify the reactor link: `_initialize` runs once, each thread gets its stack and
  TLS, and the C deps configure against the threads sysroot. Implement both builds.
- [ ] Step 3: commit `build(wasm): a threads build of slidesim.wasm and its C dependencies`.

### Task 11: Threads in the JavaScript API; the kernel pool removed

**Files:**
- Modify: `wasm/js/slidesim.mjs` (wasi-threads host, Worker pre-start, `threads` option),
  `wasm/js/slidesim.d.ts`, `wasm/js/bench/pool.mjs` (renamed `bench/threads.mjs`),
  `scripts/wasm/bundle.sh`, `docs/contracts.md` and `docs/usage.md` (the JS API lines).
- Create: `wasm/js/thread-worker.mjs`. It instantiates slidesim-threads.wasm on the shared
  memory and its own kernel and mathlib on a private memory, then calls `wasi_thread_start`.
- Delete: `wasm/js/pool.mjs`, `wasm/js/kernel-worker.mjs`, `wasm/js/test/pool.test.mjs`.
- Test: `wasm/js/test/threads.test.mjs` (in the `npm test` list), `wasm/js/test/node.test.mjs`.

**Interfaces:**
- Produces:
  - `createSimulation({ ..., threads?: number, spawn?: () => WorkerLike })`. `threads` is the
    total, and the default is 1 in the library (the pages pass `hardwareConcurrency`).
  - `summary().threads`.
  - The error `"threads > 1 needs a Worker or Node: the threads wait with Atomics.wait, which a
    page's main thread may not"` on a browser main thread.
  - The library picks the threads artifact when `threads > 1` and `crossOriginIsolated` (or Node),
    else the plain one.

- [ ] Step 1: tests.
  - `threads_match_one_thread`: 1, 2 and 3 threads, bitwise.
  - `threads_match_wasmtime`: bitwise against the dump.
  - `thread_worker_error_is_named`: a spawn whose Worker throws gives a named error within
    10 s.
  - `main_thread_refuses_threads`: simulated by a global with `window` and without
    `WorkerGlobalScope`.
  - `threads_end_with_free`: no Worker alive after `free()`.

  Run them and expect failures.
- [ ] Step 2: implement, and remove the pool, its tests and every reference to it.
- [ ] Step 3: `npm test --prefix wasm/js` and `npm run typecheck --prefix wasm/js`, CPU-capped,
  with at most 4 threads. Commit `feat(wasm)!: threads in the JavaScript API, the kernel pool
  removed`.

### Task 12: The viewer's live mode on threads; the browser acceptance and the PR

**Files:**
- Modify: `viewer/src/live/*` (`?threads=N`; the mode text in threads), `viewer/e2e/live.spec.ts`,
  `docs/demo/lobule/*`, `docs/demo.md`, `docs/results/2026-11-parallel.md` (the browser numbers),
  `docs/results/2026-11-browser-multicore.md` (a line that the pool is superseded).

**Interfaces:**
- Consumes: Task 11's `threads`.
- Produces: the URL parameter `?threads=N` (the total, default `hardwareConcurrency`), replacing
  `?workers=N`.

- [ ] Step 1: e2e tests.
  - `live_threads_match_node`: `?threads=3` gives the L2 norm of S bitwise as Node.
  - `live_page_without_isolation_runs_one_thread`: `?coi=0` runs the plain build with mode
    "1 thread".
  - `stop_ends_every_thread`: the live Worker count drops to 0.
  - The existing live tests move from `?workers=` to `?threads=`.
- [ ] Step 2: implement. Measure Goal 3 in Chromium (`threads=1` and `threads=5`, median of 3) and
  write the results page.
- [ ] Step 3: the viewer e2e, `npm test --prefix wasm/js`, the zensical build and `bash
  scripts/check.sh`, CPU-capped. Review the live page by eye at 1280 and 390. Commit
  `feat(viewer)!: the live mode on threads`. Push `feat/parallel-wasm` and open the PR against
  main.

### Task 13: The engine cells on threads (gated on sbmlsim-core 0.47.0)

Starts only once sbmlsim-core 0.47.0 with `Stepper: Send` is released (open question in the
spec: who releases it).

**Files:**
- Modify: `Cargo.toml` and `Cargo.lock` (sbmlsim-core 0.47.0, every pin: `deps/versions.env`,
  `wasm/host`, `crates/slidesim-wasm`), and `crates/cells/src/engine.rs`.
- Test: `crates/cells/tests/engine.rs`.

**Interfaces:**
- Produces: `EngineCells::new(..., parallel: &Parallel)`. The steppers are advanced in fixed
  blocks on the pool.

- [ ] Step 1: tests.
  - `engine_cells_bitwise_across_threads`: 1, 2, 3 and 4 threads.
  - `engine_failing_cell_names_the_cell_on_threads`.
- [ ] Step 2: bump and implement. Run check.sh, CPU-capped. Commit `build: sbmlsim-core 0.47.0`
  and `feat(cells): the engine cells on the process's threads`. Then push and open the PR.
