# slidesim: the transport and the cells in parallel, natively and in the browser

Status: approach approved by the user on 2026-11-29 ("go ahead with the revised plan"), revised
after the builder check. The user's instructions were "transport in parallel; things should be
parallelized as much as possible (natively rayon) and webworkers. This will be run on larger
machine." Every decision below that the user did not state is marked as a ruling, with what it
costs if wrong.

## Intent

slidesim runs on a larger machine next: many cores, probably several NUMA domains. Today one
process is serial inside. MPI splits the mesh, and the cells balance across the processes, but no
thread runs anywhere in a process. In the browser the cells run on the kernel pool and the
transport runs on one thread. The transport is now 63 to 70 % of a native run and 44 to 60 % of a
browser run, so it bounds every speedup the cells get.

The user wants everything parallel that can be: the transport, the cells and the output, natively
with rayon threads next to MPI, and in the browser with Web Workers. One code path should serve
both.

## The measured profile

Measured on 2026-11-29 on the branch head ae86cc5 of `feat/browser-multicore`. Its tree is the
one main has as the squash 92c2ae7. Release build, PETSc 3.26.1, libCEED `/cpu/self/opt`. The
machine is shared (`taskset -c 0-5`, another job loading it at about 5), so the MPI numbers are
noisy. The logs are local evidence and are not committed. They are in the session scratchpad,
under `profile/`:
- the `-log_view` outputs: `int1`, `r1_np1`, `r1_np2` and `r1_np4`;
- the callgrind outputs `cg2/cg.out` (restricted to `Problem::step`) and `cg/cg.out`;
- the V8 profiles: `prof/*.cpuprofile`.

Problem sizes:
- **Lobule** (`spt_intermediate`): 5,902 coarse triangles. The fine level has 11,950 DOFs, the
  coarse one 3,021, so the multigrid has 2 levels.
- **Ring1** (7 lobules): the fine level has 82,508 DOFs and the coarse one 20,692.

Solver behaviour per solve:
- 1.2 to 1.5 Krylov iterations. The solver is GMRES with Eisenstat-Walker and a PCMG V-cycle,
  with Chebyshev(2)/Jacobi smoothers. The coarse solver is LU on one process and PCGAMG on
  several (`multigrid.rs:206-211`).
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
| `KSPSetUp`, almost all of it the Chebyshev eigenvalue estimate (GMRES) | 22 % | 21 % | in the mat-vecs |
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
- Krylov iterations rise from 1.5 to 1.8 per solve, and Jacobians from 787 to 953, with PCGAMG as
  the coarse solver in place of the exact LU;
- `VecScatterEnd` takes 5 % at 4 processes, with a max/min imbalance of 9.3.

Where the 22 % comes from is open. The preconditioner and the smoothers work on the low-order
level matrices. Their eigenvalues are estimated again only when the multigrid is rebuilt, by the
shift and sink rule of `Problem::jacobian`:
- a shift that leaves the preconditioner's range, or one that two stages in a row have;
- a sink that moved the diagonal beyond `SINK_RANGE` (1.25);
- the shift and sink rule is in `problem.rs:2506-2556`, the setup flag in `ts.rs:459-471`, and
  the count in `preconditioner_builds`.

The Jacobian of the Krylov method changes in every Newton iteration (the limiter's derivative),
but it does not trigger an estimate by itself. Candidates for the 22 %:
- many rebuilds, for example after the restart of every pass, or every new sink of the coupling;
- an estimate that PETSc repeats because the preconditioner's matrix state changes;
- or the estimate's 10 GMRES iterations being expensive next to solves of 1.2 iterations.

Phase 1 measures this before it changes anything.

What the profile decides:
- A fifth of the transport is spent around `KSPSetUp`. No thread count fixes that, so it goes
  first, once its cause is known.
- About 70 % of the transport can be threaded: the AFC loops, the reassembly values, the mat-vecs
  and the vector ops.
- The problems are small (12k and 82k DOFs), so the overhead of a thread matters. Blocks have to
  be large and the threads persistent.

## Goals

The speed goals are on the **stepping time**: transport, cells and exchange over the split steps,
from summary.json `phases`. The whole run is reported alongside. Setup, meshing (Mmg) and the
pressure solve stay serial. They are measured and reported, and if they bound the whole run, the
results page says so. Ruling: stepping time, because the serial setup and meshing would hide the
parallel speedup of a short benchmark run, and they grow more slowly than the simulated time. Cost
if wrong: a long run's wall time gains a little less than the stepping time shows.

**Acceptance runs on this machine.** Ruling: the acceptance numbers are stand-ins scaled to this
machine's cap. That is 10 CPUs, 5 physical P-cores with hyperthreading, shared with other jobs,
and MPI -n at most 4. The large-machine numbers are targets that the user checks with
`scripts/bench/scaling.sh`, and the plan does not block on them. Cost if wrong: an effect that
appears only beyond 10 CPUs (memory bandwidth, NUMA) is found by the user's study, not by the
acceptance.

1. **Phase 1, the waste.** Its goal comes out of its first measurement: what the time around
   `KSPSetUp` is made of, and how much of it can go without losing accuracy. Ruling: the goal is
   to remove at least half of the measured removable part. Accuracy is unchanged:
   - every goal of the driven-coupling spec holds against its reference: S uptake and P given back
     within 1 %, necrotic share within 0.01, Dice >= 0.99, and output states within 5 % of the
     reference's largest value;
   - the regime examples stay within their bounds. Their agreement numbers in
     `docs/results/2026-11-driven-coupling.md` move by at most a tenth of the margin to the
     spec's bound, or the change is reported and ruled.

   Cost if wrong: a smaller gain than the 22 % suggests.
2. **Phase 2 and 5, threads natively, stand-in.** Ring1 on 1 process, stepping time, at 5 threads
   against 1 thread of the same build:
   - the cells at least 4 times faster;
   - the transport at least 2.5 times, after phase 5;
   - the stepping time at least 2.5 times.

   10 threads, the hyperthreads, are measured and reported, not gated. On 2 processes × 2 threads
   the stepping time is no slower than on 4 processes × 1 thread. The lobule on 1 to 5 threads is
   never slower than on 1.
3. **Phase 3, threads in the browser, stand-in.** The default lobule in Chromium with `threads=5`
   in total, against `threads=1`, gets a stepping time at least 2 times faster. The baseline is
   today's pool: `?workers=4` is 5 threads in total and makes the whole run 1.40 times faster
   (2.57 s to 1.84 s, `docs/results/2026-11-browser-multicore.md`).
4. **Reproducibility.** At a fixed number of processes, every field and cell array is bitwise
   identical for every thread count, 1 to N. This holds natively and in the browser. The browser
   builds with and without threads are bitwise equal to each other, and equal to native wherever
   the agreement tests say so today.

   Ruling: only three switches may change the numbers, each once:
   - phase 1's solver change;
   - the first fixed-order AFC sums of phase 2;
   - the fixed-block reductions of phase 5.

   Each is measured against the reference metrics of Goal 1. Cost if wrong: none; any other change
   of the numbers is a defect.
5. **Phase 4, MPI, stand-in.** On ring1 at 4 processes, on a quiet window of this machine:
   - `MatSetValuesCOO` plus the Jacobian evaluation take at most 40 % of their time on 1
     process;
   - the scatter imbalance (max/min) is below 2.
6. **The large machine, target.** A scaling study runs there with one documented command over
   processes × threads with binding, and it writes a table that the results page takes up. The
   targets for the user to check are:
   - ring1 and rings 2 reach a parallel efficiency of at least 50 % in stepping time at 32 cores;
   - processes × threads is no slower than processes alone at the same cores.

## Non-goals

- A GPU backend (libCEED or PETSc on CUDA or HIP).
- Our own MPI over SharedArrayBuffer in the browser, to split the domain across wasm instances.
- Threaded PETSc internals (PETSc with OpenMP or Kokkos). Our threads run Rust loops on PETSc's
  arrays, and one thread per process calls PETSc.
- Parallel setup, meshing (Mmg) or pressure solve inside a process.
- Changing the numerics beyond the three switches: the AFC scheme, BDF2 with the BDF1 fallback,
  and the driven coupling stay as they are.

## Anti-goals

- Results that change with the thread count or the scheduling.
- Two parallel code paths for the same work: a rayon path natively and a JS pool in the browser.
  The browser threads run the same Rust code as native, and `pool.mjs` goes.
- Small runs (the lobule, tests, CI) that get slower than on one thread.
- A thread default that oversubscribes the machine under MPI.

## Approaches (decided in the conversation)

| | Natively | In the browser |
|---|---|---|
| **Picked** | **A. MPI × rayon:** MPI keeps the domain split, and rayon threads compute inside each process. PETSc is called from one thread only. | **1. A wasm threads build** (`wasm32-wasip1-threads`, shared memory): the rayon threads are Web Workers running the same Rust code. A build without threads, from the same code, serves pages that are not isolated. |
| Rejected | B. More MPI processes only. It works today, but it does not thread anything. The coarse solve and the halos grow with the process count, and the browser gains nothing. | 2. A domain split over worker instances, with PETSc on our own MPI layer. It partitions the way native does, but it is a reimplementation of MPI and large and fragile. |

The user also chose to remove the waste first, before threading, because it helps native and the
browser alike.

## Design

### Phase 1: the solver waste (measured first)

1. **Measure.** For the lobule and ring1 in the three regimes, per split step and per pass:
   - the multigrid rebuilds (`preconditioner_builds`) and their reason: the shift out of range, a
     shift two stages in a row have, or a sink beyond `SINK_RANGE`;
   - the eigenvalue estimates PETSc runs (the `KSPSetUp` events of the smoothers) and their cost;
   - the restarts of BDF2 per pass.

   The measurement says where the 22 % comes from.
2. **Candidates**, chosen by what the measurement shows:
   - fewer rebuilds: the sink and shift rule tuned, with the pass restarts no longer counted as
     new stages;
   - bounds kept across rebuilds whose operator moved little (`KSPChebyshevSetEigenvalues`), or a
     Gershgorin bound of the Jacobi-scaled level matrix;
   - no multigrid on these mass-dominated systems: GMRES with Jacobi, or SOR/ILU(0) on one process
     and block Jacobi with ILU(0) on several. The cost is the work per iteration times the
     iterations, and the rare diffusion-dominated large steps must still converge.
   - SNES lagging, if the nonlinear solves keep their convergence.

Ruling: the winner becomes the default of `Problem` (problem.rs and multigrid.rs), and its
documentation and tests change with it. A study's `petsc_options` can still choose any other.
Cost if wrong: one option string, which a study can override.

### Phase 2: rayon natively

- **One thread pool per process.** It starts once in `simulation` and persists, so no thread is
  created per step.
  - The thread count comes from `slidesim run --threads N` or from `SLIDESIM_THREADS`.
  - Ruling: the default is the process's affinity mask (`available_parallelism()`, which honours
    the mask on Linux). The default is divided by the processes of the node
    (`MPI_Comm_split_type(MPI_COMM_TYPE_SHARED)`) only when their masks overlap, as with an
    unbound `mpiexec` or `taskset` around all of them. A process bound to its own cores uses its
    mask as it is. Cost if wrong: under an unusual launcher the user passes `--threads`.
  - summary.json records the threads used.
- **The output in parallel.** Ruling: zarrs' `with_concurrent_target` follows the thread count in
  place of `one_thread()` (`crates/simulation/src/result.rs:514`), natively. Cost if wrong: none;
  the chunk bytes do not depend on it.
- **PETSc from one thread.** Every PETSc call stays on the thread that owns the `Problem`. rayon
  runs only Rust loops on raw slices borrowed from PETSc arrays (`VecGetArray`,
  `MatSeqAIJGetArray`), between one PETSc call and the next.
  - The wasi PETSc build is `--with-pthread=0`. The native configure does not pass that option
    (`build-native.sh:81-88`), and this design does not depend on it either way.
  - Ruling: no thread-safety layer around PETSc. A debug assertion checks the calling thread at
    the `petsc` crate's boundary. Cost if wrong: none, as long as the rule holds.
- **Fixed order, independent of the thread count.**
  - **AFC: node-centric gathers.** Each node gathers its incident edges in the fixed order of a
    node-to-edge CSR, for the limiter sums (P+, P-, Q+, Q-) and for the limited fluxes. The edge
    fluxes are computed per edge and stored, and the nodes read them. There are no atomic or
    scattered adds.
    - A node's sums depend on its CSR order only, so they are independent of the block size as
      well as of the thread count.
    - This order replaces today's edge scatter for every thread count, 1 included: the second of
      the three switches.
  - **Limited reassembly: COO values in parallel.**
    - Ruling: the COO value array is computed in parallel over fixed element blocks. Each element
      writes its own entries, as today, so the values are bitwise today's.
    - `MatSetValuesCOO` keeps the insertion. It covers remote rows too, which it sends through its
      PetscSF.
    - If COO insertion is still above 10 % of the transport after phase 2, phase 4 writes the
      owned interior rows directly into the local AIJ arrays and keeps COO only for the interface
      rows.
    - Cost if wrong: the serial COO insertion stays the bound until phase 4.
  - **Mat-vec.** `MatMult` and `MatMultAdd` of the `MATSEQAIJ` blocks of the level matrices (the
    diagonal and off-diagonal blocks of MPIAIJ, and the seq matrix on one process) become our
    threaded row-parallel CSR multiply.
    - It is installed with `MatSetOperation`. PETSc's MPIAIJ multiply keeps the halo scatter.
    - Ruling: each row sums in the order of PETSc's own SeqAIJ kernel, so the mat-vec is bitwise
      today's. Cost if wrong: none; a test pins it.
    - The coarse LU, PCGAMG, interpolation and restriction stay PETSc's.
- **The cells.**
  - Batched, the default: `BatchedCells` splits its points into fixed blocks. Each pool thread
    has its own `Batch`, with its own `Ceed` and `QFunction`, because `ceed::Ceed` holds an
    `Rc<Handle>` and a libCEED object is not used across threads. Points are independent, so the
    result is the same for any assignment.
  - Engine: `sbmlsim_engine::Stepper` is not `Send` in sbmlsim-core 0.46.0. It holds a
    `Box<dyn ModelFns>` and CVODE/IDA memory as raw pointers (`crates/engine/src/stepper.rs`,
    `crates/engine/src/solver.rs`).
    - Ruling: sbmlsim-core gains `Send` for `Stepper`: a `ModelFns: Send` bound, and an
      `unsafe impl Send` with the reason that SUNDIALS memory is plain heap memory owned by one
      stepper.
    - The engine path is threaded in a last task, which waits for the release of sbmlsim-core
      0.47.0 (open question below). Until then it runs on one thread.
    - Cost if wrong: the engine path, which has no coupled use today, stays serial.
  - The balance across processes (`balance.rs`) stays. Within a process, dynamic scheduling over
    the fixed blocks evens out the stiff points.
- **Rust types.** `Rc` becomes `Arc` where a value crosses into the pool: `Rc<Edges>` in AFC, and
  `PointData` and `Shared` in `operators.rs` if the loops read them. A `RefCell` that the hot
  loops touch is replaced by plain borrows passed in. Anything that stays on the owning thread
  keeps its `Rc`.

### Phase 5: the vector ops (planned)

The vector ops are 15 to 20 % of the transport. With the rest threaded, they bound the transport
at 5 threads, so this phase is planned, not conditional.
- Our threaded vector ops are installed with `VecSetOperation`: dot, mdot, norm, axpy, aypx,
  waxpy, maxpy, pointwise mult, scale, set and copy.
- On several processes they replace the local part, and PETSc keeps the `MPI_Allreduce`.
- Ruling: the element-wise ops are trivially independent of the threads. A reduction is summed in
  fixed blocks of one constant size (`REDUCTION_BLOCK`, one constant for every vector). The block
  sums are added in block order, so the result depends on that constant and never on the thread
  count.
  - This is the third switch. It changes the numbers once, against PETSc's serial sums.
  - Cost if wrong: none; the switch is measured like the others.
- The work vectors of a KSP come from `VecDuplicate`, so whether a duplicate keeps the overridden
  operations is verified. If it does not, slidesim registers its own Vec type derived from the
  standard one, which keeps them by construction.

### Phase 4: the MPI imbalance

- Measure first, on a quiet window with binding:
  - the share of `MatSetValuesCOO` in remote entries through its PetscSF;
  - where the scatter imbalance of 9.3 comes from: the partitioner (PT-Scotch or `simple`),
    vertex weights and halo sizes.
- Fixes, where the cause is:
  - the direct write of owned interior rows, if COO insertion is still above 10 % (see phase 2);
  - partitioning weighted by the work per vertex and its edges;
  - a check that PT-Scotch is used.

### Phase 3: the wasm threads build

Ruling: phase 3 builds on main after the viewer PR (`feat/viewer-v1`) is merged. The live page is
then the viewer (`viewer/src/live`, with `docs/demo/lobule` as the viewer in live mode), so phase
3 changes those pages and their Playwright tests. Cost if wrong: phase 3 waits for that merge.

- **Targets.**
  - `slidesim.wasm` is built for `wasm32-wasip1-threads`: atomics, bulk memory, `--shared-memory`,
    `--import-memory`, and a maximum memory.
  - Every C dependency is rebuilt against wasi-sdk 34's `wasm32-wasip1-threads` sysroot with
    `-pthread`, because `wasm-ld` refuses objects without atomics in a shared memory: PETSc (still
    `--with-pthread=0 --with-mpi=0`), libCEED, Mmg and f2cblaslapack.
  - The build without threads stays `wasm32-wasip1` from the same Rust and C sources. CI builds
    both.
  - Ruling: the maximum memory is 4 GiB, the whole address space of wasm32, as the build without
    threads may use (a shared memory needs a declared maximum; V8 grows a shared wasm32 memory to
    4 GiB), set at link time (`--max-memory=4294967296`) and recorded in the existing
    `slidesim.memory` section. Cost if wrong: a browser which refuses that much fails the growth
    with a clear out-of-memory error.
- **Threads in JS.** The JS host (`slidesim.mjs`) implements wasi-threads `thread-spawn`, the
  import Rust's std uses on this target.
  - Ruling: `createSimulation({ threads })` counts the threads in total, the simulation's own
    included. It pre-starts `threads - 1` Workers asynchronously and awaits them before the first
    step. `thread-spawn` then hands a ready Worker its start argument synchronously. A Worker
    cannot be started synchronously, and rayon blocks while its pool comes up. Cost if wrong:
    none; it is how wasm-bindgen-rayon and Emscripten pools work.
  - Ruling: `threads > 1` works in a Worker and in Node only. On the browser main thread
    `createSimulation` throws an error that names the reason: the threads block with
    `Atomics.wait`, which a page's main thread may not do. `threads: 1` works everywhere. The API
    docs line says so. Cost if wrong: none; a page runs its simulation in a Worker anyway.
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
  - The viewer's live mode and the demo page take `?threads=N` in place of `?workers=N`, with N as
    the total. The default is `hardwareConcurrency`.
  - The isolation through `coi.js` and the fallback stay. Without isolation the page loads the
    build without threads.
- **rayon without threads.** rayon-core 1.13 falls back to the current thread when the global
  pool cannot spawn (`default_global_registry`, `registry.rs:208-226`), but only for the global
  pool. Ruling: slidesim builds its pool with `ThreadPoolBuilder`. On a target without threads,
  or with `threads: 1`, it uses `num_threads(1).use_current_thread()`, so no spawn is attempted.
  Cost if wrong: none.
- **The state of the instance.** `thread_local! STATE` in `crates/slidesim-wasm/src/lib.rs` stays
  on the owning thread. The pool threads never enter the C ABI functions, only the Rust loops the
  owner hands them.

### Benchmarks, the scaling study and the results page

- `scripts/bench/scaling.sh` takes a study, the processes and the threads, for example `--ranks
  1,2,4,8 --threads 1,2,4,8 --max-cores N`. It runs every combination within the cores, with
  binding: Open MPI `--map-by ppr:<r>:node:PE=<t> --bind-to core`, and MPICH `-bind-to
  core:<t>`.
  - It writes a CSV and a Markdown table of the stepping time, the whole run and every phase.
  - It refuses combinations over the cores, and runs under `scripts/lib/proc.sh`.
- The command for the large machine is documented in `docs/development.md`, with the lobule,
  ring1 and rings 2 studies.
- The results page is `docs/results/<date>-parallel.md`. It has:
  - phase 1: the measurement, the candidates, the winner and the accuracy table;
  - the three switches against the reference metrics;
  - the stand-in acceptance on this machine and the browser numbers;
  - the serial parts (setup, meshing and pressure) and whether they bound the run;
  - the large-machine table, once the user has run it.

## Tests

- **Bitwise across threads, natively:** the lobule and ring1 for 10 min, on 1, 2, 3 and 4 threads
  and on 1 and 2 processes. Within each process count, every field and cell array is bitwise
  equal across the thread counts.
- **Block size:** the AFC gathers and the cells are bitwise equal with a forced block size of 7
  and the default. Reductions are not part of this test: they depend on `REDUCTION_BLOCK` by
  design.
- **Unchanged parts:** the threaded mat-vec equals PETSc's `MatMult` bitwise on the level
  matrices. The threaded COO values equal today's.
- **Bitwise in the browser:**
  - in Node, the threads build with 1, 2 and 3 threads is bitwise equal to the build without
    threads and to the wasmtime dump;
  - in Chromium, the live page with `?threads=3` is bitwise equal to Node (L2 norm of S);
  - the existing agreement tests against native stay.
- **The switches:** after each, the driven-coupling goal tests and the regime agreement tests
  keep their bounds, and the manufactured-solution tests of the transport keep their convergence
  orders.
- **PETSc stays on its thread:** a debug assertion at the `petsc` crate's entry points, and one
  test that runs a threaded step in debug mode.
- **The main thread in the browser:** `createSimulation({threads: 2})` on a page's main thread
  throws the named error, and `threads: 1` runs there.
- **Small runs:** a benchmark records the lobule on 1 and 4 threads. A slowdown is reported, not
  failed, because CI timing is noisy, and the results page has the numbers.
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
- Every level is assembled into AIJ. The multigrid is rebuilt by the shift and sink rule
  (`problem.rs:2506-2556`), and the preconditioner is set up again only then (`ts.rs:459-471`).
- The coarse solver is LU on one process and PCGAMG on several (`multigrid.rs:206-211`).
- The native PETSc configure does not pass `--with-pthread=0` (`build-native.sh:81-88`), and the
  wasi one does.
- The writer uses one thread for zarrs (`result.rs:514`).
- `slidesim.wasm` is a reactor with an imported memory. The kernel runs on that memory in the
  main instance and on private memories in the pool (`scripts/wasm/build.sh`, `pool.mjs`).

## To verify in their phases

- Phase 1: the cause of the 22 % around `KSPSetUp`.
- Phase 2:
  - `MatSetOperation` on the `MATSEQAIJ` blocks inside MPIAIJ, and that MPIAIJ's multiply calls
    the blocks' operations;
  - the order of PETSc's SeqAIJ row sum.
- Phase 5: whether `VecDuplicate` keeps operations set by `VecSetOperation`.
- Phase 3:
  - Rust std on `wasm32-wasip1-threads` linked by wasi-sdk 34's `wasm-ld` as a reactor, with the
    threads sysroot;
  - how `_initialize` and `wasi_thread_start` interact: the constructors run once, and each
    thread gets its TLS and stack;
  - the C dependencies against the threads sysroot;
  - the pre-started Worker handshake in Chromium, Firefox and Safari.

## Open question for the user

- The release of sbmlsim-core 0.47.0 with `Stepper: Send`. May Claude merge and release it, as for
  the driven coupling, or does the user release it? Only the engine cell path needs it, and that
  path is threaded in a last task gated on the release.

## Left to the builder

- The block sizes: fixed per problem, at least a few thousand rows or points.
- `REDUCTION_BLOCK`.
- The module layout of the threaded kernels in `pde` and `cells`.
- The JS message protocol of the thread Workers.
- The wording of options and messages.
- The order of work within each task.
