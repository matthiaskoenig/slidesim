# slidesim: the browser simulation on all cores

Status: decided by rulings while the user was away (2026-11-29). The user's instruction was "The
JS wasm example should use all the cores (webworkers for efficient simulation)". Every decision
below that the user did not state is marked as a ruling, with what it costs if wrong.

## Intent

The lobule demo runs the whole simulation in one Web Worker. A laptop has 4 to 16 cores, and
the demo uses one. The user wants the browser example to use all cores, so live simulations of
larger lobules (more rings of neighbours, finer meshes) stay interactive. The JavaScript API is
the one other browser users build on, so the speedup belongs in `slidesim.mjs`. It must not be a
trick of the demo page.

## Goals

1. On a cross-origin isolated page, `createSimulation` integrates the cell models of every split
   step on a pool of Web Workers, one per core by default.
2. Results are bitwise identical to the single-threaded run, for every pool size and every chunk
   size. This includes Node, the wasmtime host and the native agreement tests.
3. The demo page on GitHub Pages is cross-origin isolated and uses the pool. A page that is not
   isolated runs as today, on one thread, and the demo shows which mode is running. Ruling:
   Chromium is the tested browser (Playwright). Firefox and Safari get the pool where their
   service worker isolation works. Otherwise they fall back automatically: the pool is used only
   when `crossOriginIsolated` is true and its start handshake succeeds. Cost if wrong: Safari
   users may run on one core.
4. The speedup is measured and documented: the phase breakdown (cells, transport, exchange) of
   the default lobule and of a large lobule, with wall times for 1, 2, 4 and `hardwareConcurrency`
   workers.

## Non-goals

- Parallel transport (PETSc in wasm stays MPIUNI, one process). The transport is the serial
  part. If the measurement shows the transport dominates the browser time, the documentation
  says so and a later design takes it on.
- WebAssembly threads in slidesim.wasm, a shared wasm memory, or a rebuild of the C dependencies
  with atomics.
- Any change to sbmlsim-core or to the kernel/2 contract.

## Anti-goals

- Results that depend on the number of workers or on scheduling.
- A page that breaks, or reloads in a loop, where the service worker is not available (a private
  window, `file://`, a browser without service workers).
- Main-thread jank: the page thread still only draws.

## Constraints

- GitHub Pages cannot set response headers. A `SharedArrayBuffer` needs `crossOriginIsolated`,
  which needs `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy:
  require-corp` (or `credentialless`).
- slidesim.wasm calls the kernel through a synchronous import (`slidesim_kernel.advance`). The
  simulation worker can only wait for other workers by blocking (`Atomics.wait`), and blocking is
  allowed in workers. It is never allowed on the page thread.
- `slidesim.mjs` stays plain ESM without Node APIs and runs in browsers, workers and Node 22.
- The pool must follow the CPU rules of this machine in tests (at most 4 workers in tests).

## Facts the design rests on

- The kernel is a separate wasm instance on slidesim's memory (`instantiateKernel` in
  `wasm/js/sbmlsim-core/kernel.mjs`). `advance(n, state, parameters, control, counts, context,
  scratch)` integrates n independent points. Every point is an independent adaptive integration
  with its own control and counts, so a point's numbers do not depend on which other points share
  its call (`crates/cells/src/kernel.rs` `advance_local`).
- The driven coupling calls `advance` once per pass of a split step on all local points
  (`crates/simulation/src/coupled/driven.rs`). Its passes and the transport between them are
  sequential.

## Approaches

| Approach | What it does | Trade-off |
|---|---|---|
| **A. A kernel pool behind the synchronous import, data through a SharedArrayBuffer** | The import copies the point arrays into a shared buffer, wakes the workers, blocks on `Atomics.wait`, copies the results back. Every worker has its own kernel instance with its own private memory. | Needs cross-origin isolation, through a service worker on GitHub Pages. Nothing changes in Rust, the C deps or sbmlsim-core. The copies are a few arrays per pass, small next to the integration. |
| B. slidesim.wasm with a shared memory, kernels in workers on that memory | No copies: the workers' kernel instances run on slidesim's shared memory. | slidesim.wasm, PETSc, libCEED and Mmg are rebuilt with atomics. sbmlsim-core's kernels would have to import a shared memory, which is a new kernel contract. Also needs isolation. Saves only the copies. |
| C. An asynchronous step, without SharedArrayBuffer | The Rust coupling is split into resumable phases around each cell advance, so that JS can `await` the workers. Alternatively, JSPI (`WebAssembly.Suspending`) suspends the synchronous import. | Works without isolation. The split restructures the coupled loop with its passes, checkpoints and retakes into a state machine. JSPI is not available in every browser. |
| D. Several simulations in parallel (parameter sweeps) | One simulation per worker. | Does not make one live simulation faster, which is what the user asked for. |

**Ruling: approach A.** It is the only approach that leaves the numerics, the Rust code and the
sbmlsim-core contract untouched. Bitwise identity then follows from per-point independence. B
costs a dependency rebuild and a contract change to save copies that do not matter. C is a large
restructuring for browsers that A handles with a fallback. Cost if wrong: if isolation turns out
to be unworkable on the hosted site, the pool only runs in Node and on isolated deployments, and
C becomes necessary.

## Design

### Pool (`wasm/js/pool.mjs`, new, exported through `slidesim.mjs`)

- `createKernelPool({ workers, spawn, kernelUrl? })` starts `workers` Web Workers. `spawn` is a
  factory that makes one worker: in browsers `new Worker(new URL("./kernel-worker.mjs",
  import.meta.url), { type: "module" })`, in Node a `worker_threads` adapter supplied by the
  test. Ruling: the factory is injected, so `slidesim.mjs` stays free of Node APIs.
- Each worker (`wasm/js/kernel-worker.mjs`) receives the compiled kernel `WebAssembly.Module` and
  the mathlib module, then instantiates them on its own private memory. It also receives the
  shared control buffer. It sizes its private memory for the largest chunk and grows it when a
  call needs more.
- Shared state: one `SharedArrayBuffer` for the data, grown (reallocated and re-posted) when a
  call has more points than it holds, and one `Int32Array` control block for the generation
  counter, the next-chunk counter, the done counter and the failed count.
- One call of the import `advance(n, ...)`:
  1. The simulation worker copies `state`, `parameters`, `control` and `counts` for the n points
     and the read-only `context` into the shared buffer.
  2. It sets the chunk counter to 0, bumps the generation and `Atomics.notify`s the workers.
  3. Each worker takes chunks by `Atomics.add` on the chunk counter (dynamic scheduling, because
     stiff points near the necrotic front cost more). For each chunk it copies the chunk's slices
     into its private memory, calls its kernel's `advance` on the chunk with its own scratch,
     copies `next`, `control` and `counts` back into the shared buffer, and adds the chunk's
     failed count.
  4. The simulation worker also takes chunks, so all cores compute. It then waits on the done
     counter with `Atomics.wait`, copies the results into slidesim's memory, and returns the
     summed failed count.
- Chunking (ruling). `workers` counts the kernel workers. The participants are `workers + 1`,
  because the simulation worker computes too.
  - The chunk size is the option `chunk`. Its default is `max(8, ceil(n / (4 × participants)))`,
    so each participant takes about four chunks.
  - A call with fewer than `minPoints` points (option, default 64) runs on the local kernel,
    because waking the pool costs more than it saves.
  - Both options exist so the tests can force the pool path and vary the chunking. Any chunking
    gives the same numbers.
- Attaching a simulation (ruling): the pool is created without a kernel.
  - `createSimulation` compiles the kernel as today, then calls the pool's internal
    `attach(kernelModule, mathlibModule, description)`. That posts the modules and the
    per-point layout (`scratch_per_point`, state and parameter counts) to every worker. The
    workers instantiate and confirm.
  - `Simulation.free()` detaches. A pool holds one simulation at a time. Attaching while
    another simulation is attached throws.
- `pool.stats()` (public) gives the calls, the pooled calls, the local calls, the points and the
  seconds spent in pooled calls.
- `init` and `assign` stay on the local kernel instance. They run once per setup and per output,
  and they are cheap.
- Errors: a trap or exception in a worker is written into the control block with an abort flag.
  - The other workers stop taking chunks.
  - The waiting simulation worker throws an `Error` that names the worker and the message.
  - Afterwards the simulation is unusable, the same as after a local trap today.
  - The pool is broken: a later `attach` throws, and the caller makes a new pool (ruling).
  - No wait is unbounded. The simulation worker waits in slices, and 60 s without chunk
    progress turn into an error (ruling), which also covers a worker that died silently.
- `pool.terminate()` ends all workers. `createSimulation` never creates or ends a pool: the
  caller owns its lifetime.

### API

- `createSimulation({..., pool})` takes an optional pool. Without one, it runs as today.
  Ruling: one pool can serve consecutive simulations, so the demo keeps its pool across runs.
  Several simulations cannot share one pool at the same time: a second concurrent user gets an
  error.
- `slidesim.d.ts` types the pool and the new option.
- `Simulation.summary()` (or `stats`) reports the workers used and the time spent in the pool.

### Demo (`docs/demo/lobule`)

- A service worker (`coi.js`, our own, about 40 lines, scoped to the demo directory) adds COOP
  `same-origin` and COEP `require-corp` to the demo's responses. On the first visit, once it
  controls the page, the page reloads once. A guard in `sessionStorage` stops a second reload, so
  a page where the service worker cannot take control stays single-threaded and never loops.
  Ruling: our own small file instead of vendoring coi-serviceworker. Same behaviour, no
  third-party code, and a scope limited to the demo.
- All demo resources are same-origin, so `require-corp` blocks nothing. Any cross-origin resource
  found during implementation is removed or served same-origin.
- The simulation worker creates the pool: `navigator.hardwareConcurrency - 1` kernel workers
  (ruling: the simulation worker computes too; the page thread draws). The pool is created only
  when `crossOriginIsolated` is true.
  - A worker-count control (1 to `hardwareConcurrency`) and the running mode ("4 cores" or
    "1 core: page not cross-origin isolated") are shown next to the timing.
  - The URL parameter `?workers=N` sets the count. The tests use it to stay within the CPU cap.
  - The URL parameter `?coi=0` skips the service worker, for the fallback test.
  - The pool is kept across runs and replaced after an error.
- The Run button is enabled only once the isolation state is settled: the service worker
  controls the page, or it is not available, or its reload already happened. The existing
  Playwright tests wait for the enabled button and pass `?workers=2`.
- `scripts/wasm/bundle.sh` copies `coi.js`, `pool.mjs` and `kernel-worker.mjs`.

### Measurement and documentation

- The wasm phase breakdown (`Phases`) is exposed to JS through `Simulation.summary()`. If the
  wasm summary does not carry it yet, the Rust wasm entry adds it. That is not a numerical change.
  The "cells" phase is the wall time around the kernel call and includes the pool. The demo shows
  cells, transport and the total.
- A Node benchmark script (`wasm/js/bench/pool.mjs`) runs the default lobule and a large one
  (rings 2) with 1, 2 and 4 workers and prints the wall times and the phase breakdown. Results go
  into `docs/demo.md` and `docs/development.md`. The expected speedup is bounded by Amdahl:
  1 / (transport share + cells share / workers).

## Tests

- Node: `pool_matches_single_thread`: the default lobule for 10 min with pools of 1, 2 and 3
  workers, `minPoints: 1`, and the chunk sizes 3 and 17. `pool.stats()` must show pooled calls. Every field and cell array is bitwise equal to the run without a
  pool. Also bitwise equal to the wasmtime dump, through the existing test.
- Node: `pool_reports_worker_error`: a kernel worker that throws gives an `Error` from `step()`
  that names the worker, and does not hang (bounded by the timeout).
- Node: `small_calls_stay_local`: fewer points than the threshold do not touch the pool
  (counted).
- Playwright (Chromium): the bundle served with its service worker. The page reaches
  `crossOriginIsolated === true` after one reload, runs with the pool (3 workers in the test),
  and its L2 norm of S is bitwise equal to Node. A second Playwright test serves the bundle
  without the service worker and checks that the page runs single-threaded, shows the mode, and
  does not reload more than once.
- The existing tests stay green, changed only by `?workers=2` and by waiting for the enabled Run
  button: `lobule_demo_runs_in_chromium`,
  `stop_while_loading_cancels_the_run` (stopping must also end the pool's workers, because the
  demo terminates the simulation worker, which owns the pool's workers), and the host agreement
  tests.

## Left to the builder

The shared buffer layout, the worker message protocol, how `kernel-worker.mjs` is located in the
bundle, the Node `worker_threads` adapter in the tests, and the wording on the demo page.
