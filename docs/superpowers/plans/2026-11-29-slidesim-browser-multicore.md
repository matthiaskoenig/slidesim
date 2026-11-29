# Browser multi-core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The JavaScript/wasm simulation integrates the cell models of every split step on a pool
of Web Workers. Its results are bitwise identical to one thread, and the hosted lobule demo uses
all cores.

**Architecture:** A kernel pool behind the synchronous `slidesim_kernel.advance` import. Point
data moves through a SharedArrayBuffer, and every worker has a private kernel instance. The pool
schedules chunks dynamically with Atomics. A service worker of our own makes the demo
cross-origin isolated on GitHub Pages. Nothing changes in the numerics, in the C dependencies or
in sbmlsim-core.

**Tech Stack:** plain ESM JavaScript (browsers, workers, Node 22 `worker_threads` in tests), the
Rust wasm entry `crates/slidesim-wasm` (summary only), Playwright Chromium, the bash bundle
scripts.

**Spec:** `docs/superpowers/specs/2026-11-29-slidesim-browser-multicore-design.md`

## Global Constraints

- Results with a pool are bitwise identical to the run without one, for every worker count and
  every chunk size.
- `wasm/js/slidesim.mjs` and `pool.mjs` use no Node APIs. The Node worker adapter lives in the
  tests only.
- No change to sbmlsim-core, the kernel/2 contract, the C dependencies, or the numerics in Rust.
- Defaults: kernel workers `hardwareConcurrency - 1` in the demo; `chunk` default
  `max(8, ceil(n / (4 × (workers + 1))))`; `minPoints` default 64; stall timeout 60 s.
- Local runs on this machine: at most 10 CPUs (`taskset -c 0-9 nice -n 10`), at most 4 workers in
  tests, no process outliving its launcher (`scripts/lib/proc.sh`).
- Conventional commits. No attribution lines. No em dash. Never hand-edit CHANGELOG or generated
  files.
- Branch `feat/browser-multicore` from the head of `feat/driven-coupling`. The PR targets
  `feat/driven-coupling` and is never merged by an agent.

## Review Focus

1. A worker that throws or dies in the middle of a pooled call: `step()` must throw a named error
   within the timeout and never hang. A later `attach` on that pool throws (Task 2 test
   `pool_reports_worker_error`).
2. Calls that are larger than the shared buffer or a worker's private memory (a bigger scene after
   a small one on the same pool): the buffers grow and results stay bitwise equal (Task 2 test
   `pool_grows_for_a_larger_simulation`).
3. Stopping the demo mid-run terminates the simulation worker, and its kernel workers must end
   with it (Task 3: extend `stop_while_loading_cancels_the_run` to count the workers).
4. A page without isolation never reload-loops, and still runs (Task 3 test
   `demo_runs_single_threaded_without_isolation`).
5. Two simulations on one pool at the same time: the second `attach` throws a clear error
   (Task 2 test `pool_holds_one_simulation`).

---

### Task 1: The baseline - phase breakdown in JS and a Node benchmark

**Files:**
- Modify: `crates/slidesim-wasm/src/lib.rs` (only if the wasm summary lacks the phases)
- Create: `wasm/js/bench/pool.mjs`
- Modify: `wasm/js/slidesim.d.ts` (the summary type)
- Test: `wasm/js/test/node.test.mjs`

**Interfaces:**
- Produces: `Simulation.summary().phases` with at least `cells`, `transport` and `exchange`
  seconds (the names the native summary.json uses). `wasm/js/bench/pool.mjs [--workers 1,2,4]
  [--rings 1|2]` prints a table of wall time and phases. Before Task 2 it runs without workers.

- [ ] Step 1: test `summary_reports_phases`. After a 10 min default lobule run in Node,
  `summary().phases.cells > 0` and `phases.transport > 0`. Run `npm test --prefix wasm/js`;
  expect it to fail if the phases are missing.
- [ ] Step 2: carry the phases into the wasm summary, using the same struct the CLI writes.
- [ ] Step 3: write the benchmark: the default lobule and rings 2, 30 min of simulated time.
- [ ] Step 4: run it under `taskset -c 0-3 nice -n 10 node wasm/js/bench/pool.mjs` and record the
  baseline (wall time, cells share) in the report.
- [ ] Step 5: commit `feat(wasm): the phases of a run in the summary of the JavaScript API` and
  `bench(wasm): the lobule in Node, wall time and phases`.

### Task 2: The kernel pool

**Files:**
- Create: `wasm/js/pool.mjs`, `wasm/js/kernel-worker.mjs`, `wasm/js/test/node-worker.mjs` (the
  `worker_threads` adapter)
- Modify: `wasm/js/slidesim.mjs`, `wasm/js/slidesim.d.ts`, `wasm/js/bench/pool.mjs`
- Test: `wasm/js/test/pool.test.mjs` (added to the `npm test` list)

**Interfaces:**
- Consumes: `instantiateKernel` and the kernel description from `sbmlsim-core/kernel.mjs`.
- Produces:
  - `createKernelPool({ workers: number, spawn: () => WorkerLike, chunk?: number, minPoints?:
    number, stallSeconds?: number }): Promise<KernelPool>`, exported from `slidesim.mjs`.
  - `KernelPool.stats(): { calls, pooled, local, points, seconds }` and
    `KernelPool.terminate(): void`.
  - `createSimulation({ ..., pool?: KernelPool })`.
  - `WorkerLike` is `{ postMessage, terminate, addEventListener("message" | "error") }`, the Web
    Worker surface.

- [ ] Step 1: write the tests, all on the default lobule for 10 min unless stated:
  - `pool_matches_single_thread`: workers 1, 2 and 3, `minPoints: 1`, chunk 3 and 17. Every
    field and cell array is bitwise equal to the run without a pool (compare the Float64Array
    bytes), and `stats().pooled > 0`.
  - `small_calls_stay_local`: the default `minPoints` with a scene below it gives
    `stats().pooled === 0` and the same bytes.
  - `pool_reports_worker_error`: a spawn whose worker throws on the first chunk. `step()` throws
    an Error naming the worker within `stallSeconds: 5`, and a later `createSimulation` with that
    pool throws "broken".
  - `pool_holds_one_simulation`: a second `createSimulation` on an attached pool throws, and it
    succeeds after `free()`.
  - `pool_grows_for_a_larger_simulation`: a small scene, then rings 2 on the same pool, bitwise
    equal to no pool.
  Run them and expect a failure (no `createKernelPool`).
- [ ] Step 2: implement `pool.mjs` and `kernel-worker.mjs` as in the spec's Pool section. Waits
  use `Atomics.wait` in slices of 100 ms on the simulation worker. Each kernel worker blocks in
  `Atomics.wait` on the generation word in its own loop, and messages are used only for attach and
  terminate. The import's local path stays the existing bound kernel.
- [ ] Step 3: wire `pool` into `createSimulation` (`attach` after compiling the kernel, `detach`
  in `free`), and type it in `slidesim.d.ts`. Run `npm run typecheck --prefix wasm/js`.
- [ ] Step 4: run `npm test --prefix wasm/js` (it includes `node_matches_wasmtime`) under
  `taskset -c 0-9 nice -n 10`. Expect all to pass, then `pgrep -fa node` empty of test leftovers.
- [ ] Step 5: extend the benchmark with `--workers 1,2,4`, run it, and record the speedup per
  worker count with the cells share.
- [ ] Step 6: commit `feat(wasm): a pool of kernel workers for the cells of a split step` and
  `bench(wasm): ...`.

### Task 3: The demo on all cores

**Files:**
- Create: `docs/demo/lobule/coi.js`
- Modify: `docs/demo/lobule/{index.html,demo.mjs,worker.mjs}`, `scripts/wasm/bundle.sh`,
  `wasm/js/test/browser.test.mjs`

**Interfaces:**
- Consumes: `createKernelPool`, `KernelPool.stats`, `summary().phases`.
- Produces: the demo URL parameters `?workers=N` and `?coi=0`, and the mode text in the page.

- [ ] Step 1: tests in `browser.test.mjs`:
  - `demo_uses_the_pool_when_isolated`: `?workers=3`. After at most one reload
    `crossOriginIsolated` is true, the mode text says 4 cores, the run uses the pool
    (stats posted by the worker, `pooled > 0`), and the L2 norm of S is bitwise equal to Node.
  - `demo_runs_single_threaded_without_isolation`: `?coi=0`. No reload, the mode says 1 core, the
    run completes, and the result is bitwise the same.
  - Existing tests: they pass `?workers=2` and wait for the enabled Run button.
    `stop_while_loading_cancels_the_run` also checks that no kernel worker of the stopped run
    keeps running (the worker count reported by the page drops to 0).
  Run and expect failures.
- [ ] Step 2: write `coi.js` (a service worker that adds COOP `same-origin` and COEP
  `require-corp` to every response in its scope, plus `Cross-Origin-Resource-Policy:
  same-origin`). Register it from the page and reload once under a `sessionStorage` guard. Enable
  Run once the isolation state is settled.
- [ ] Step 3: in `worker.mjs`, create the pool when `crossOriginIsolated` is true, with
  `new Worker(new URL("./kernel-worker.mjs", import.meta.url), { type: "module" })`. Keep it
  across runs and replace it after an error. Post the mode, the worker count and the stats with
  the frames. In the page, show the mode, the worker-count control, and cells/transport seconds
  next to the timing.
- [ ] Step 4: `bundle.sh` copies `coi.js`, `pool.mjs` and `kernel-worker.mjs`. Build with
  `scripts/wasm/build.sh --browser` and `scripts/wasm/bundle.sh`, then run `npm test --prefix
  wasm/js`. Expect all to pass.
- [ ] Step 5: check the page by eye in Chromium (screenshot at 1280 and 390 px wide). The mode
  text, the control and the timing must align with the existing controls.
- [ ] Step 6: commit `feat(demo): the lobule demo on all cores, isolated by its own service
  worker`.

### Task 4: Docs, the measured speedup, and the PR

**Files:**
- Modify: `docs/demo.md`, `docs/development.md`, `docs/methods/index.md` (if it lists the browser
  build), and a results page `docs/results/2026-11-browser-multicore.md` (added to
  `zensical.toml`)

- [ ] Step 1: write the results page. It holds the benchmark table (1, 2 and 4 workers; default
  and rings 2; wall time and phases), the Amdahl bound from the transport share, and what that
  means for larger lobules.
- [ ] Step 2: `docs/demo.md` says how the demo uses the cores, what isolation is, and the
  fallback. `docs/development.md` documents the pool API, the tests and the CPU-capped commands.
- [ ] Step 3: run `uvx --from zensical==0.1.3 zensical build --clean --strict` and
  `bash scripts/check.sh` (CPU-capped). Expect both to pass.
- [ ] Step 4: commit `docs: the browser on all cores`. Push `feat/browser-multicore` and open the
  PR against `feat/driven-coupling` with gh-axi: a summary, the speedup table and the test
  evidence, with no attribution lines. Do not merge.
