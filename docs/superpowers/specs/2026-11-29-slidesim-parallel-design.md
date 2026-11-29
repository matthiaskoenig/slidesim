# slidesim: the transport and the cells in parallel, natively and in the browser

Status: approach approved by the user on 2026-11-29 ("go ahead with the revised plan"). The user's
instructions were "transport in parallel; things should be parallelized as much as possible
(natively rayon) and webworkers. This will be run on larger machine." Every decision below that
the user did not state is marked as a ruling, with what it costs if wrong.

## Intent

slidesim runs on a larger machine next: many cores, probably several NUMA domains. Today one
process is serial inside. MPI splits the mesh, and the cells balance across the processes, but no
thread runs anywhere in a process. In the browser the cells run on the kernel pool and the
transport runs on one thread. The transport is now 63 to 70 % of a native run and 44 to 60 % of a
browser run, so it bounds every speedup the cells get.

The user wants everything parallel that can be: the transport and the cells, natively with rayon
threads next to MPI, and in the browser with Web Workers. One code path should serve both.

## The measured profile

Measured on 2026-11-29 at ae86cc5 (main with the kernel pool): release build, PETSc 3.26.1,
libCEED `/cpu/self/opt`. The machine is shared (`taskset -c 0-5`, another job loading it at about
5), so the MPI numbers are noisy. The logs are local evidence and are not committed. They are in
the session scratchpad, under `profile/`:
- the `-log_view` outputs: `int1`, `r1_np1`, `r1_np2` and `r1_np4`;
- the callgrind outputs `cg2/cg.out` (restricted to `Problem::step`) and `cg/cg.out`;
- the V8 profiles: `prof/*.cpuprofile`.

Problem sizes:
- **Lobule** (`spt_intermediate`): 5,902 coarse triangles. The fine level has 11,950 DOFs, the
  coarse one 3,021, so the multigrid has 2 levels.
- **Ring1** (7 lobules): the fine level has 82,508 DOFs and the coarse one 20,692.

Solver behaviour per solve:
- 1.2 to 1.5 Krylov iterations (GMRES with Eisenstat-Walker, a PCMG V-cycle, Chebyshev(2)/Jacobi
  smoothers, coarse LU).
- 1.8 to 2.4 Newton iterations.
- About 69 TS steps per split step on the lobule: 12 per field per pass, at 2.87 passes on
  average.
- No fallbacks.

Phases, native, 1 process (s):

| run | wall | transport | cells | other |
|---|---|---|---|---|
| lobule, 3600 s | 29.0 | 20.4 (70 %) | 6.4 (22 %) | 2.2 |
| ring1, 600 s | 64.4 | 40.6 (63 %) | 11.2 (17 %) | 12.6 (setup 6.2, pressure 2.7, output 2.6) |

The transport, by share (native `-log_view` and callgrind; the V8 profile in Node agrees):

| part | lobule | ring1 | wasm (Node) |
|---|---|---|---|
| Chebyshev eigenvalue estimate (GMRES, `KSPSetUp`), redone after every Jacobian change | 22 % | 21 % | in the mat-vecs |
| AFC limiter and fluxes (Rust, `Afc::assemble`, `fluxes_of`, `Rooms::of`) | about 24 % | | 23 % |
| limited reassembly (Rust) and `MatSetValuesCOO` | 9-14 % | 14 % (COO) | 15 % |
| sparse mat-vecs on AIJ: residual, smoothers, GMRES | 25-30 % | 27 % | 31 % |
| PETSc vector ops | 15-20 % | | 17 % |
| coarse LU solve | 5.5 % | 7 % | 7 % |
| libCEED applies | under 1 % | | 1 % |

The levels are assembled into AIJ once (`crates/pde/src/multigrid.rs`), so libCEED does not matter
in the transport. The wasm transport is 1.1 times the native one.

Ring1 over 600 s on MPI:

| processes | wall | transport | cells | speedup (wall / transport / cells) |
|---|---|---|---|---|
| 1 | 64.4 | 40.6 | 11.2 | 1 |
| 2 | 40.8 | 26.9 | 5.8 | 1.58 / 1.51 / 1.95 |
| 4 | 29.7 | 19.3 | 3.3 | 2.17 / 2.11 / 3.40 |

The cells scale almost linearly. The transport does not:
- the Jacobian evaluations take 8.9, 6.1 and 5.5 s;
- `MatSetValuesCOO` takes 5.4, 3.1 and 3.6 s;
- Krylov iterations rise from 1.5 to 1.8 per solve, and Jacobians from 787 to 953 (block LU in
  place of the exact coarse LU);
- `VecScatterEnd` takes 5 % at 4 processes, with a max/min imbalance of 9.3.

What the profile decides:
- About a fifth of the transport is waste, the eigenvalue estimate, and no thread count fixes
  waste. It goes first.
- About 70 % of the transport can be threaded: the AFC loops, the reassembly and the mat-vecs.
- The vector ops are the serial part that remains, at about 15-20 %.
- The problems are small (12k and 82k DOFs), so the overhead of a thread matters. Blocks have to
  be large and the threads persistent.

## Goals

1. **Phase 1, the waste.** The transport is at least 25 % faster on the lobule and on ring1 at
   the same thread count, and the run stays as accurate:
   - every goal of the driven-coupling spec still holds against its reference: S uptake and P
     given back within 1 %, necrotic share within 0.01, Dice >= 0.99, and output states within
     5 % of the reference's largest value;
   - the regime examples stay within their tolerances: their agreement numbers in
     `docs/results/2026-11-driven-coupling.md` move by at most a tenth of the margin to the
     spec's bound, or the change is reported and ruled.
2. **Phase 2, threads natively.** Ring1 on 1 process with 8 threads against the same process on
   1 thread, both after phase 1:
   - the cells at least 6 times faster;
   - the transport at least 2.5 times;
   - the wall time at least 3 times.

   On 2 processes × 4 threads, the wall time is no slower than on 8 processes × 1 thread. The
   lobule on 1 to 8 threads is never slower than on 1.
3. **Phase 3, threads in the browser.** On the default lobule in Chromium with 4 threads, against
   1 thread of the same build, the whole run is at least 2 times faster. Today the kernel pool
   gives 1.40: 2.57 s to 1.84 s.
4. **Bitwise reproducibility.** At a fixed number of processes, every field and cell array is
   bitwise identical for every thread count, 1 to N. This holds natively and in the browser. The
   browser builds with and without threads are bitwise equal to each other. They are equal to
   native wherever the agreement tests say so today.
5. **Phase 4, MPI.** On ring1 at 4 processes, `MatSetValuesCOO` and the Jacobian evaluation take
   at most 40 % of their time on 1 process. The scatter imbalance is below 2. All of this is
   measured on a quiet machine.
6. **The large machine.** A scaling study runs there with one documented command over processes
   × threads with binding. It writes a table that the results page takes up.

## Non-goals

- A GPU backend (libCEED or PETSc on CUDA or HIP).
- Our own MPI over SharedArrayBuffer in the browser, to split the domain across wasm instances.
- Threaded PETSc internals (PETSc with OpenMP or Kokkos). PETSc stays a serial library that one
  thread per process calls.
- Changing the numerics beyond phase 1: the AFC scheme, BDF2 with the BDF1 fallback, and the
  driven coupling stay as they are.

## Anti-goals

- Results that change with the thread count, the block size or the scheduling.
- Two parallel code paths for the same work: a rayon path natively and a JS pool in the browser.
  The browser threads run the same Rust code as native, and `pool.mjs` goes.
- Small runs (the lobule, tests, CI) that get slower than on one thread.
- A thread default that oversubscribes the machine under MPI, for example 4 processes each
  starting one thread per core.

## Approaches (decided in the conversation)

| | Natively | In the browser |
|---|---|---|
| **Picked** | **A. MPI × rayon:** MPI keeps the domain split, and rayon threads compute inside each process. PETSc is called from one thread only. | **1. A wasm threads build** (`wasm32-wasip1-threads`, shared memory): the rayon threads are Web Workers running the same Rust code. A build without threads, from the same code, serves pages that are not isolated. |
| Rejected | B. More MPI processes only. It works today, but it does not thread anything. The coarse solve and the halos grow with the process count, and the browser gains nothing. | 2. A domain split over worker instances, with PETSc on our own MPI layer. It partitions the way native does, but it is a reimplementation of MPI and large and fragile. |

The user also chose to remove the waste first, before threading, because it helps native and the
browser alike.

## Design

### Phase 1: the solver waste (measurement decides)

The candidates are measured on the lobule and on ring1 in all three regimes, against the
driven-coupling references:

1. **Chebyshev bounds that are not re-estimated after every Jacobian change.** The multigrid is
   rebuilt only when the shift leaves its factor of 2 (`problem.rs`). Today the AFC weights change
   the limited operator in every Newton iteration, and PETSc then runs a new GMRES estimate (10
   iterations).
   - (a) Estimate at the build of a shift, then fix the bounds (`KSPChebyshevSetEigenvalues`)
     until the next build.
   - (b) A Gershgorin bound of the Jacobi-scaled operator, computed in the reassembly.
2. **No multigrid at all.** With 1.2 to 1.5 iterations per solve, the systems are dominated by
   their mass matrix. Candidates:
   - GMRES with Jacobi;
   - GMRES with SOR or ILU(0) on one process, block Jacobi with ILU(0) on several;
   - Chebyshev-preconditioned GMRES with fixed bounds.
   The cost of a solve is the work per iteration times the iterations. The rarely needed large
   steps (diffusion-dominated after a fallback) must still converge.
3. **SNES lagging** (`-snes_lag_jacobian`, `-snes_lag_preconditioner`), if the nonlinear solves
   keep their convergence.

Ruling: the winner becomes the default of `Problem` (problem.rs and multigrid.rs), and its
documentation and tests change with it. The study's `petsc_options` can still choose any other.
Cost if wrong: one option string, which a study can override.

Ruling: the eigenvalue estimate moves out of the per-iteration path even if multigrid stays,
because its 21-22 % buys nothing that a reused bound does not. Cost if wrong: a few more Krylov
iterations where the operator changes fast, and the tests of the advection solves catch a
stagnation.

Phase 1 changes the numbers once. That is the only phase that may: each later phase keeps them
bitwise.

### Phase 2: rayon natively

- **One thread pool per process.** It starts once in `simulation` and persists, so no thread is
  created per step.
  - The thread count comes from `slidesim run --threads N` or from `SLIDESIM_THREADS`.
  - Ruling: the default is `available_parallelism()` divided by the processes of this node
    (`MPI_Comm_split_type(MPI_COMM_TYPE_SHARED)`). On Linux, `available_parallelism` honours the
    affinity mask, so `taskset` and the MPI binding are respected. Cost if wrong: under an
    unusual launcher the user passes `--threads`.
  - summary.json records the threads used.
- **PETSc from one thread.** Every PETSc call stays on the thread that owns the `Problem`. rayon
  runs only Rust loops on raw slices borrowed from PETSc arrays (`VecGetArray`,
  `MatSeqAIJGetArray`), between a PETSc call and the next. PETSc is built `--with-pthread=0` and
  is never entered from a pool thread. Ruling: no thread-safety layer around PETSc. Cost if wrong:
  none, as long as the rule holds. A debug assertion checks the calling thread at the PETSc
  wrapper boundary.
- **Fixed blocks, fixed order.** Each threaded loop works on blocks whose boundaries depend on the
  problem only, never on the thread count. Each block computes into its own output range. No
  output value is summed across threads.
  - **AFC:** node-centric. Each node gathers its incident edges in the fixed order of a node-to-
    edge CSR, both for the limiter sums (P+, P-, Q+, Q-) and for the limited fluxes. The edge
    fluxes are computed per edge and stored, and each node reads them, so there are no atomic or
    scattered adds.
  - **Limited reassembly:** row-centric. Each row writes its own CSR values directly into the
    local AIJ arrays: the diagonal and off-diagonal blocks of MPIAIJ. A map from the COO entries
    to CSR positions is built once per sparsity. That replaces `MatSetValuesCOO` on the hot path,
    and PETSc sees only `MatAssemblyBegin/End` (no stash: every row is local) and the state bump.
  - **Mat-vec:** `MatMult` of the seq blocks of the level matrices, the fine one and the coarse
    ones, becomes our threaded row-parallel CSR multiply. Each row is a sequential sum.
    - It is installed with `MatSetOperation(MATOP_MULT / MATOP_MULT_ADD)` on the `MATSEQAIJ`
      blocks.
    - PETSc's MPIAIJ multiply keeps the halo scatter (begin, diagonal block, end, off-diagonal
      block multiply-add), so the distribution stays PETSc's.
    - The coarse LU, interpolation and restriction stay PETSc's. Phase 1 may remove the
      multigrid, and then only the fine level remains.
  - Ruling: the gather order is used for every thread count, 1 included. So the code path is
    single, and phase 2 changes no numbers against itself. Against phase 1 the sums of the AFC
    may change their order once, which the phase 2 change records. Cost if wrong: a one-time
    change of the last bits, which the agreement tests are regenerated for.
- **The cells.**
  - Batched, the default: `BatchedCells` splits its points into fixed blocks. Each pool thread
    has its own `Batch`, with its own `Ceed` and `QFunction`, because `ceed::Ceed` holds an
    `Rc<Handle>` and a libCEED object is not used across threads. Points are independent, so the
    result is the same for any assignment of blocks to threads.
  - Engine: `sbmlsim_engine::Stepper` is not `Send` today. It holds a `Box<dyn ModelFns>` and
    CVODE/IDA memory as raw pointers (`crates/engine/src/stepper.rs`,
    `crates/engine/src/solver.rs` in sbmlsim-core 0.46.0).
    - Ruling: sbmlsim-core gains `Send` for `Stepper`: a `ModelFns: Send` bound, and
      `unsafe impl Send` with the reason that SUNDIALS memory is plain heap memory owned by one
      stepper.
    - This is a small public change, released as sbmlsim-core 0.47.0. Until then the engine path
      runs on one thread.
    - Cost if wrong: the engine path, which has no coupled use today, stays serial.
  - The balance across processes (`balance.rs`) stays. Within a process, dynamic block
    scheduling (`par_iter` over blocks) evens out the stiff points.
- **Rust types.** `Rc` becomes `Arc` where a value crosses into the pool: `Rc<Edges>` in AFC, and
  `PointData` and `Shared` in `operators.rs` if the loops read them. A `RefCell` that the hot
  loops touch is replaced by plain borrows passed in. Anything that stays on the owning thread
  keeps its `Rc`.

### Phase 3: the wasm threads build

- **Targets.**
  - `slidesim.wasm` is built for `wasm32-wasip1-threads`: atomics, bulk memory, `--shared-memory`,
    `--import-memory`, and a maximum memory.
  - Every C dependency is rebuilt against wasi-sdk 34's `wasm32-wasip1-threads` sysroot with
    `-pthread`, because `wasm-ld` refuses to mix objects without atomics into a shared memory:
    PETSc (still `--with-pthread=0 --with-mpi=0`), libCEED, Mmg and f2cblaslapack.
  - The build without threads stays `wasm32-wasip1` from the same Rust and C sources. CI builds
    both.
  - Ruling: the maximum memory is 2 GiB, set at link time and recorded in the existing
    `slidesim.memory` section. Cost if wrong: a scene that needs more fails with a clear
    out-of-memory error; a larger maximum is one link flag.
- **Threads in JS.** The JS host (`slidesim.mjs`) implements wasi-threads `thread-spawn`, the
  import Rust's std uses on this target.
  - Ruling: `createSimulation({ threads })` pre-starts `threads - 1` Workers asynchronously and
    awaits them before the first step. `thread-spawn` then hands a ready Worker its start
    argument synchronously. A Worker cannot be started synchronously in the browser, and rayon
    blocks while its pool comes up. Cost if wrong: none; it is how wasm-bindgen-rayon and
    Emscripten pools work.
  - Each Worker instantiates `slidesim.wasm` on the shared memory and calls `wasi_thread_start`.
  - Each Worker also instantiates its own sbmlsim-core kernel and mathlib on a private memory, as
    `kernel-worker.mjs` does today. Ruling: kernels keep private memories and copy their block in
    and out. The kernels are built `wasm32-unknown-unknown` without atomics and cannot import a
    shared memory, and changing that is a kernel contract change for copies that cost little.
    Cost if wrong: the copies, a few arrays per block.
- **The kernel import from a thread.** `slidesim_kernel.advance` resolves in the calling Worker's
  instance, so a rayon thread calls its own kernel. `KernelCells` splits its points into the same
  fixed blocks as the native batched path.
- **Removed:** `wasm/js/pool.mjs`, `wasm/js/kernel-worker.mjs`, `createKernelPool` and the `pool`
  option of `createSimulation`. They are replaced by the `threads` option, with no compatibility
  kept.
  - The demo and the viewer's live mode pass `threads` from `?workers=N` (renamed `?threads=N`).
    The default is `hardwareConcurrency`.
  - The isolation through `coi.js` and the fallback stay. Without isolation the page loads the
    build without threads.
- **rayon without threads.** rayon-core 1.13 falls back to the current thread when the global
  pool cannot spawn (`default_global_registry`, `registry.rs:208-226`), but only for the global
  pool. Ruling: slidesim builds its pool with `ThreadPoolBuilder`. On a target without threads, or
  with `threads: 1`, it uses `num_threads(1).use_current_thread()`, so no spawn is attempted. Cost
  if wrong: none.
- **The state of the instance.** `thread_local! STATE` in `crates/slidesim-wasm/src/lib.rs` stays
  on the owning thread. The pool threads never enter the C ABI functions, only the Rust loops the
  owner hands them.

### Phase 4: the MPI imbalance

- Measure first, on a quiet machine with binding: whether `MatSetValuesCOO` gets entries for rows
  of other processes, which go through the stash and communicate, and where the scatter imbalance
  of 9.3 comes from (the partitioner: PT-Scotch or `simple`, vertex weights, the halo sizes).
- Expected fixes:
  - phase 2's row-local assembly, which already removes the stash;
  - partitioning weighted by the work per vertex and its edges;
  - a check that PT-Scotch is used.
- Ruling: the fix goes where the cause is, and the goal of Goals 5 is checked by the study.

### Phase 5: the vector ops (only if they bound the speedup)

If after phase 2 the PETSc vector ops are more than 25 % of the transport at 8 threads, a design
note decides between two options. Otherwise this phase is dropped.
- Our own threaded vector ops behind `VecSetOperation`, which needs deterministic reductions in
  fixed blocks.
- A Krylov loop of our own on raw arrays for the transport solves.

### Benchmarks, the scaling study and the results page

- `scripts/bench/scaling.sh` takes a study, the processes and the threads, for example `--ranks
  1,2,4,8 --threads 1,2,4,8 --max-cores N`. It runs every combination within the cores, with
  binding: Open MPI `--map-by ppr:<r>:node:PE=<t> --bind-to core`, and MPICH `-bind-to
  core:<t>`.
  - It writes a CSV and a Markdown table of wall time and phases.
  - It refuses combinations over the cores and runs under `scripts/lib/proc.sh`.
- The command for the large machine is documented in `docs/development.md`, with the lobule,
  ring1 and rings 2 studies.
- The results page is `docs/results/<date>-parallel.md`. It has:
  - phase 1: the candidates, the winner and the accuracy table;
  - phase 2 on this machine (at most 10 CPUs), and the browser numbers;
  - the large-machine table, once the user has run it.

## Tests

- **Bitwise, natively:** the lobule and ring1 for 10 min, on 1, 2, 3 and 4 threads and on 1 and
  2 processes. Within each process count, every field and cell array is bitwise equal across the
  thread counts. Also with a forced block size of 7, against the default.
- **Bitwise, in the browser:** in Node, the threads build with 1, 2 and 3 threads is bitwise equal
  to the build without threads and to the wasmtime dump. In Chromium, the demo with `?threads=3`
  is bitwise equal to Node (L2 norm of S). The existing agreement tests against native stay.
- **Phase 1 accuracy:** the driven-coupling goal tests and the regime agreement tests keep their
  bounds. The manufactured-solution tests of the transport keep their convergence orders.
- **PETSc stays on its thread:** a debug assertion at the `petsc` crate's entry points. One test
  runs a threaded step in debug mode.
- **Small runs:** a benchmark test records the lobule on 1 and 4 threads. A slowdown is reported,
  not failed, because CI timing is noisy. The results page has the numbers.
- **Error paths:** a cell block that fails on a pool thread gives the same error as on one thread,
  naming the cell. A panic on a pool thread becomes an error, never an abort. In the browser, a
  Worker that fails to start gives a named error, and the page falls back to 1 thread, as the
  kernel pool does today.
- **CPU rules:** tests use at most 4 threads and 2 processes in CI and at most 10 CPUs locally. No
  thread or Worker outlives its simulation.

## Verified while writing this design

- rayon-core 1.13 is in the lockfile. Its global-pool fallback for targets without threads exists
  and covers only the global pool (`registry.rs:208-226`).
- `Stepper` is not `Send`: it holds `Box<dyn ModelFns>` and raw SUNDIALS pointers, and has no
  `unsafe impl`. `Ceed` holds `Rc<Handle>`, and `Correction` holds `Rc<Edges>`.
- Every level is assembled into AIJ, and the Chebyshev bounds are renewed when the level operator
  changes (`multigrid.rs`).
- `slidesim.wasm` is a reactor with an imported memory. The kernel runs on that memory in the
  main instance and on private memories in the pool (`scripts/wasm/build.sh`, `pool.mjs`).

## To verify in phase 3 (before its plan is final)

- Rust std on `wasm32-wasip1-threads` linked by wasi-sdk 34's `wasm-ld` as a reactor, with the
  threads sysroot. Also how `_initialize` and `wasi_thread_start` interact for a reactor: the
  constructors run once, and each thread gets its TLS and stack.
- PETSc, libCEED, Mmg and f2cblaslapack configured against the threads sysroot.
- The `thread-spawn` handshake with pre-started Workers in Chromium, Firefox and Safari.
- `MatSetOperation` on `MATSEQAIJ` blocks inside MPIAIJ, and that MPIAIJ's multiply calls the
  blocks' operations. This also needs verifying for phase 2.

## Left to the builder

The block sizes (fixed per problem, at least a few thousand rows or points), the module layout of
the threaded kernels in `pde` and `cells`, the JS message protocol of the thread Workers, the
wording of options and messages, and the order of the work within each phase.
