// The kernel pool of the live API (`createKernelPool` of `voxstrata.d.ts`, exported through
// `voxstrata.mjs`): Web Workers which integrate the cell models of a split step behind the
// synchronous import `voxstrata_kernel.advance`, so that a simulation uses every core.
//
// Plain ECMAScript without dependencies and without APIs of Node. The caller gives `spawn`, which
// starts one worker running `kernel-worker.mjs` (a module Web Worker in a browser, a worker thread
// behind the adapter of `test/node-worker.mjs` in Node), and owns the pool's lifetime:
// `createSimulation` attaches its kernel and `Simulation.free()` detaches it, one simulation at a
// time, and `terminate()` ends the workers.
//
// Every worker has its own kernel instance (the compiled kernel module and mathlib of the
// simulation, posted at attach) on a private memory. The thread of the simulation (which may
// block: a worker, or Node's main thread) and the kernel workers share two SharedArrayBuffers:
//
// - the control block, an `Int32Array` of `CONTROL_WORDS` words and `MESSAGE_BYTES` bytes of the
//   message of a failed worker behind them (the indices are the constants below), never
//   reallocated;
// - the data, a `Float64Array` of the points of a call: the context (`t1`, `rtol`, `atol`,
//   `h_min`, `attempts`) at 0, then from `DATA_POINTS` the states, the parameters, the controls
//   and the counts of the `n` points of the call, each array behind the one before, one point
//   after the other, as `kernel/2` lays them out. It is reallocated larger when a call has more
//   points than it holds and posted to the workers again (with the version `VERSION` names).
//
// A call `advance(n, ...)` of `n >= minPoints` points:
//
// 1. The simulation thread waits until no worker is inside the previous call (`ACTIVE` is 0),
//    copies the context and the points into the data, writes `N`, `CHUNK`, `CHUNKS` and zeroes
//    `NEXT`, `DONE`, `FAILED`, `INVALID`, `ABORT`, then sets `COMMAND` to `RUN`, bumps `GENERATION`
//    and notifies the workers, which block in `Atomics.wait` on `GENERATION`.
// 2. Each participant (the workers and the simulation thread) takes chunks by `Atomics.add` on
//    `NEXT` until they run out (dynamic scheduling: the stiff points near a front cost more). A
//    worker copies the chunk into its memory, advances it and copies the states, the controls and
//    the counts back into the data; the simulation thread advances its chunks in place, in
//    voxstrata's memory. Each chunk adds its failed points to `FAILED` (or sets `INVALID` when the
//    kernel refused it) and counts itself in `DONE`.
// 3. The simulation thread waits on `DONE` in slices of 100 ms until every chunk is done, sets
//    `COMMAND` to `IDLE`, copies the chunks of the workers back into voxstrata's memory and gives
//    the failed points (-1 when a chunk was refused).
//
// A worker enters a call only after it counted itself in `ACTIVE` and saw `COMMAND` `RUN`, and the
// simulation thread writes the data only while `ACTIVE` is 0 and `COMMAND` is not `RUN`, so a
// worker that wakes late never reads a call half written. Every point is an independent
// integration (`advance_local` of crates/cells), so the numbers do not depend on the workers or
// the chunks: bitwise those of one thread.
//
// A worker which throws writes its message behind the control block and its number into `ABORT`;
// the others stop taking chunks, the simulation thread throws an `Error` naming the worker (which
// becomes the trap of the simulation) and the pool is broken: `attach` throws from then on, and
// the caller makes a new pool. No wait is unbounded: `stallSeconds` (60) without a finished chunk
// is an error as well, which covers a worker that died silently.
//
// The messages, used for the setup, the attach and a new data buffer only (a call, the detach
// and the stop go through the control block):
//
// - to a worker: `{type: "setup", control, index}`; `{type: "attach", kernel, mathlib, layout,
//   generation, data, version}`; `{type: "data", data, version, generation}`;
// - from a worker: `{type: "ready"}` (after setup), `{type: "attached"}`, `{type: "error",
//   message}` (when setup or attach failed).
//
// After `attached` a worker blocks in its loop on `GENERATION` and leaves it for `COMMAND`
// `DETACH` or `STOP`, or when the data's `VERSION` is newer than its buffer (to receive the new
// buffer, whose message was posted before; it then enters the loop again).

/** The words of the control block. */
export const GENERATION = 0;
export const COMMAND = 1;
export const ACTIVE = 2;
export const N = 3;
export const CHUNK = 4;
export const CHUNKS = 5;
export const NEXT = 6;
export const DONE = 7;
export const FAILED = 8;
export const INVALID = 9;
/** 0, the number (from 1) of the worker which failed, or -1 while it writes its message. */
export const ABORT = 10;
export const MESSAGE_LENGTH = 11;
export const VERSION = 12;
export const CONTROL_WORDS = 16;

/** The bytes of the message of a failed worker, behind the words of the control block. */
export const MESSAGE_BYTES = 1024;

/** The values of `COMMAND`. */
export const IDLE = 0;
export const RUN = 1;
export const DETACH = 2;
export const STOP = 3;

/** The `f64` of the context, and where the arrays of the points begin in the data. */
export const CONTEXT = 5;
export const DATA_POINTS = 8;

/** The offsets (in `f64`) of the arrays of `n` points of `layout` in the data. */
export function dataOffsets(layout, n) {
  const state = DATA_POINTS;
  const parameters = state + n * layout.states;
  const control = parameters + n * layout.parameters;
  const counts = control + n * layout.control;
  return { state, parameters, control, counts, end: counts + n * layout.counts };
}

/** The slice of one wait, in ms. */
const SLICE_MS = 100;

/** The state of each pool, out of reach of its users. */
const internals = new WeakMap();

/** The pool's thread may block: `Atomics.wait` is allowed (a worker, or Node's main thread). */
function checkBlocking() {
  if (typeof SharedArrayBuffer !== "function") {
    throw new Error(
      "the kernel pool needs SharedArrayBuffer: serve the page cross-origin isolated " +
        "(Cross-Origin-Opener-Policy and Cross-Origin-Embedder-Policy)",
    );
  }
  try {
    Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 1, 0);
  } catch {
    throw new Error(
      "the kernel pool needs a thread which may block in Atomics.wait: create it in a worker, " +
        "not on the page's thread",
    );
  }
}

/** The text of what a worker reported in an `error` event. */
function eventText(event) {
  return event?.message || event?.error?.message || String(event?.error ?? "an error event");
}

/** A kernel pool (see `KernelPool` in `voxstrata.d.ts`). */
class KernelPool {
  stats() {
    return { ...internals.get(this).stats };
  }

  terminate() {
    internals.get(this).terminate();
  }
}

/** The state of a pool and what its simulation thread does with it. */
class Pool {
  constructor({ workers, spawn, chunk, minPoints, stallSeconds }) {
    this.count = workers;
    this.spawn = spawn;
    this.chunk = chunk;
    this.minPoints = minPoints;
    this.stallMs = stallSeconds * 1000;
    const control = new SharedArrayBuffer(CONTROL_WORDS * 4 + MESSAGE_BYTES);
    this.controlBuffer = control;
    this.ctl = new Int32Array(control, 0, CONTROL_WORDS);
    this.message = new Uint8Array(control, CONTROL_WORDS * 4, MESSAGE_BYTES);
    /** The data and its version (0: none yet). */
    this.data = null;
    this.dataBuffer = null;
    /** The workers, each `{worker, pending}` (`pending` the awaited reply of setup or attach). */
    this.workers = [];
    /** The `Error` which broke the pool, `null` while it works. */
    this.broken = null;
    this.terminated = false;
    /** Whether a simulation holds the pool, and the layout of its kernel once attached. */
    this.held = false;
    this.layout = null;
    this.stats = { calls: 0, pooled: 0, local: 0, points: 0, seconds: 0 };
  }

  /** Starts the workers and waits for each to be set up. */
  async start() {
    try {
      for (let index = 0; index < this.count; index++) {
        const worker = this.spawn();
        if (
          !worker ||
          typeof worker.postMessage !== "function" ||
          typeof worker.terminate !== "function" ||
          typeof worker.addEventListener !== "function"
        ) {
          throw new TypeError(
            "spawn must give a worker with postMessage, terminate and addEventListener",
          );
        }
        const entry = { worker, pending: null };
        this.workers.push(entry);
        worker.addEventListener("message", (event) => this.#receive(index, event.data));
        worker.addEventListener("error", (event) => {
          if (typeof event?.preventDefault === "function") event.preventDefault();
          this.#workerError(index, eventText(event));
        });
      }
      await this.#all("setup", (index) => ({ type: "setup", control: this.controlBuffer, index }));
    } catch (error) {
      this.terminate();
      throw error;
    }
  }

  /** The name of worker `index` in messages. */
  #name(index) {
    return `kernel worker ${index + 1} of ${this.count}`;
  }

  #receive(index, data) {
    const entry = this.workers[index];
    if (!entry.pending) {
      // An error the pool did not wait for: the worker failed outside of a call.
      if (data?.type === "error") this.#workerError(index, data.message);
      return;
    }
    const { resolve, reject } = entry.pending;
    entry.pending = null;
    if (data?.type === "error") reject(new Error(`${this.#name(index)} failed: ${data.message}`));
    else resolve(data);
  }

  #workerError(index, text) {
    const error = new Error(`${this.#name(index)} failed: ${text}`);
    if (!this.broken && !this.terminated) this.broken = error;
    const entry = this.workers[index];
    if (entry?.pending) {
      entry.pending.reject(error);
      entry.pending = null;
    }
  }

  /** Posts `message(index)` to every worker and waits for every reply, at most `stallSeconds`. */
  async #all(what, message) {
    const replies = this.workers.map(
      (entry, index) =>
        new Promise((resolve, reject) => {
          entry.pending = { resolve, reject };
          entry.worker.postMessage(message(index));
        }),
    );
    let timer;
    const seconds = this.stallMs / 1000;
    const timeout = new Promise((_, reject) => {
      timer = setTimeout(
        () => reject(new Error(`the kernel workers did not answer the ${what} in ${seconds} s`)),
        this.stallMs,
      );
    });
    try {
      await Promise.race([Promise.all(replies), timeout]);
    } finally {
      clearTimeout(timer);
      for (const entry of this.workers) entry.pending = null;
    }
  }

  /** Throws when the pool cannot take a simulation, else holds it for one. */
  hold() {
    if (this.terminated) throw new Error("the kernel pool was terminated");
    if (this.broken) {
      throw new Error(
        `the kernel pool is broken (${this.broken.message}): create a new pool`,
        { cause: this.broken },
      );
    }
    if (this.held) {
      throw new Error("the kernel pool holds a simulation: free it first, or use another pool");
    }
    this.held = true;
  }

  /** Gives the workers the kernel of the held simulation. */
  async attach(kernelModule, mathlibModule, description) {
    const layout = {
      states: description.state_ids.length,
      parameters: description.parameter_ids.length,
      control: description.control,
      counts: description.counts,
      scratch: description.scratch_per_point,
    };
    for (const [key, value] of Object.entries(layout)) {
      if (!Number.isInteger(value) || value < 0) {
        throw new Error(`the kernel description has no valid ${key} (${value})`);
      }
    }
    const generation = Atomics.load(this.ctl, GENERATION);
    const version = Atomics.load(this.ctl, VERSION);
    try {
      await this.#all("attach", () => ({
        type: "attach",
        kernel: kernelModule,
        mathlib: mathlibModule,
        layout,
        generation,
        data: this.dataBuffer,
        version,
      }));
    } catch (error) {
      this.broken ??= error;
      throw error;
    }
    if (this.broken) throw this.broken;
    this.layout = layout;
  }

  /** Releases the pool from its simulation: the workers leave their loop and drop the kernel. */
  release() {
    if (!this.held) return;
    this.held = false;
    if (!this.layout) return;
    this.layout = null;
    if (this.broken || this.terminated) return;
    try {
      this.#waitIdle();
    } catch {
      return; // the pool is broken now
    }
    this.#command(DETACH);
  }

  /** Sets `COMMAND` to `command` and wakes the workers. */
  #command(command) {
    Atomics.store(this.ctl, COMMAND, command);
    Atomics.add(this.ctl, GENERATION, 1);
    Atomics.notify(this.ctl, GENERATION);
  }

  /** Breaks the pool with `error`: the workers stop taking chunks. */
  #fail(error) {
    Atomics.compareExchange(this.ctl, ABORT, 0, -2);
    Atomics.store(this.ctl, COMMAND, IDLE);
    this.broken ??= error;
    return error;
  }

  /** Waits until `ctl[word]` satisfies `ready`, in slices, at most `stallMs` without progress. */
  #wait(word, ready, what) {
    let value = Atomics.load(this.ctl, word);
    let since = performance.now();
    while (!ready(value)) {
      const abort = Atomics.load(this.ctl, ABORT);
      if (abort > 0) {
        const length = Atomics.load(this.ctl, MESSAGE_LENGTH);
        const text = new TextDecoder().decode(this.message.slice(0, length));
        throw this.#fail(new Error(`${this.#name(abort - 1)} failed: ${text}`));
      }
      Atomics.wait(this.ctl, word, value, SLICE_MS);
      const next = Atomics.load(this.ctl, word);
      if (next !== value) {
        value = next;
        since = performance.now();
      } else if (performance.now() - since > this.stallMs) {
        throw this.#fail(
          new Error(
            `the kernel pool made no progress within ${this.stallMs / 1000} s (${what}): a ` +
              "kernel worker stopped answering",
          ),
        );
      }
    }
  }

  /** Waits until no worker is inside a call. */
  #waitIdle() {
    this.#wait(ACTIVE, (active) => active === 0, "the workers leaving the last call");
  }

  /** Makes the data hold at least `length` f64, posting a larger buffer to the workers. */
  #reserve(length) {
    if (this.data && this.data.length >= length) return;
    const capacity = Math.max(length, 2 * (this.data?.length ?? 0));
    this.dataBuffer = new SharedArrayBuffer(capacity * 8);
    this.data = new Float64Array(this.dataBuffer);
    const version = Atomics.load(this.ctl, VERSION) + 1;
    const generation = Atomics.load(this.ctl, GENERATION);
    for (const { worker } of this.workers) {
      worker.postMessage({ type: "data", data: this.dataBuffer, version, generation });
    }
    Atomics.store(this.ctl, VERSION, version);
  }

  /**
   * The import `voxstrata_kernel.advance` of a simulation with the pool: the call on `local` (the
   * kernel on voxstrata's memory) below `minPoints`, else on the pool.
   */
  advance(local, memory, n, state, parameters, control, counts, context, scratch) {
    if (this.broken) throw this.broken;
    const layout = this.layout;
    const pointers = [state, parameters, control, counts, context, scratch].map((p) => p >>> 0);
    const lengths = [
      n * layout.states,
      n * layout.parameters,
      n * layout.control,
      n * layout.counts,
      CONTEXT,
      n * layout.scratch,
    ];
    const bytes = memory.buffer.byteLength;
    const valid = pointers.every((p, i) => p % 8 === 0 && p + 8 * lengths[i] <= bytes);
    if (n < this.minPoints || !valid || this.terminated) {
      // A small call, one the kernel refuses with -1 (changing nothing), or one after the
      // caller terminated the pool under its simulation.
      const failed = local.advance(n, state, parameters, control, counts, context, scratch);
      this.stats.calls += 1;
      this.stats.local += 1;
      return failed;
    }
    const started = performance.now();
    const failed = this.#pooled(local, memory, n, pointers);
    this.stats.calls += 1;
    this.stats.pooled += 1;
    this.stats.points += n;
    this.stats.seconds += (performance.now() - started) / 1000;
    return failed;
  }

  #pooled(local, memory, n, [state, parameters, control, counts, context, scratch]) {
    const { ctl } = this;
    const layout = this.layout;
    this.#waitIdle();
    const at = dataOffsets(layout, n);
    this.#reserve(at.end);
    const data = this.data;
    const f64 = new Float64Array(memory.buffer);
    const copyIn = (pointer, length, offset) =>
      data.set(f64.subarray(pointer / 8, pointer / 8 + length), offset);
    copyIn(context, CONTEXT, 0);
    copyIn(state, n * layout.states, at.state);
    copyIn(parameters, n * layout.parameters, at.parameters);
    copyIn(control, n * layout.control, at.control);
    copyIn(counts, n * layout.counts, at.counts);
    const participants = this.count + 1;
    const chunk = this.chunk ?? Math.max(8, Math.ceil(n / (4 * participants)));
    const chunks = Math.ceil(n / chunk);
    for (const [word, value] of [
      [N, n],
      [CHUNK, chunk],
      [CHUNKS, chunks],
      [NEXT, 0],
      [DONE, 0],
      [FAILED, 0],
      [INVALID, 0],
      [ABORT, 0],
      [MESSAGE_LENGTH, 0],
    ]) {
      Atomics.store(ctl, word, value);
    }
    this.#command(RUN);

    // The simulation thread takes chunks as well, advancing them in place.
    const mine = new Uint8Array(chunks);
    try {
      for (;;) {
        if (Atomics.load(ctl, ABORT) !== 0) break;
        const k = Atomics.add(ctl, NEXT, 1);
        if (k >= chunks) break;
        const start = k * chunk;
        const m = Math.min(chunk, n - start);
        const result = local.advance(
          m,
          state + 8 * start * layout.states,
          parameters + 8 * start * layout.parameters,
          control + 8 * start * layout.control,
          counts + 8 * start * layout.counts,
          context,
          scratch + 8 * start * layout.scratch,
        );
        if (result < 0) Atomics.store(ctl, INVALID, 1);
        else Atomics.add(ctl, FAILED, result);
        mine[k] = 1;
        Atomics.add(ctl, DONE, 1);
      }
    } catch (error) {
      throw this.#fail(error);
    }
    this.#wait(DONE, (done) => done >= chunks, "the chunks of a call");
    Atomics.store(ctl, COMMAND, IDLE);

    // The chunks of the workers back into voxstrata's memory: what advance writes.
    const written = [
      [at.state, layout.states, state],
      [at.control, layout.control, control],
      [at.counts, layout.counts, counts],
    ];
    for (let k = 0; k < chunks; k++) {
      if (mine[k]) continue;
      const start = k * chunk;
      const end = Math.min(start + chunk, n);
      for (const [offset, width, pointer] of written) {
        const from = data.subarray(offset + start * width, offset + end * width);
        f64.set(from, pointer / 8 + start * width);
      }
    }
    return Atomics.load(ctl, INVALID) !== 0 ? -1 : Atomics.load(ctl, FAILED);
  }

  terminate() {
    if (this.terminated) return;
    this.terminated = true;
    // The workers in their loop leave it; terminate ends them, also one that does not.
    this.#command(STOP);
    for (const { worker } of this.workers) worker.terminate();
  }
}

/**
 * Creates a kernel pool (see `createKernelPool` in `voxstrata.d.ts`).
 *
 * @param {import("./voxstrata.d.ts").KernelPoolOptions} options
 * @returns {Promise<import("./voxstrata.d.ts").KernelPool>}
 */
export async function createKernelPool(options) {
  if (options === null || typeof options !== "object") {
    throw new TypeError("createKernelPool needs its options");
  }
  const { workers, spawn, chunk, minPoints = 64, stallSeconds = 60 } = options;
  if (!Number.isInteger(workers) || workers < 1) {
    throw new RangeError(`workers must be an integer of at least 1, got ${workers}`);
  }
  if (typeof spawn !== "function") {
    throw new TypeError("createKernelPool needs spawn, which starts one kernel worker");
  }
  if (chunk !== undefined && (!Number.isInteger(chunk) || chunk < 1)) {
    throw new RangeError(`chunk must be an integer of at least 1, got ${chunk}`);
  }
  if (!Number.isInteger(minPoints) || minPoints < 1) {
    throw new RangeError(`minPoints must be an integer of at least 1, got ${minPoints}`);
  }
  if (typeof stallSeconds !== "number" || !(stallSeconds > 0) || !Number.isFinite(stallSeconds)) {
    throw new RangeError(`stallSeconds must be a positive number, got ${stallSeconds}`);
  }
  checkBlocking();
  const state = new Pool({ workers, spawn, chunk, minPoints, stallSeconds });
  await state.start();
  const pool = new KernelPool();
  internals.set(pool, state);
  return pool;
}

/**
 * The internal side of `pool` for `createSimulation`: holds it for one simulation (throws when it
 * is broken, terminated or held) and gives `attach`, the `advance` of the import and `release`.
 *
 * @param {unknown} pool
 */
export function holdPool(pool) {
  const state = internals.get(/** @type {object} */ (pool));
  if (!state) throw new TypeError("pool must be a KernelPool of createKernelPool");
  state.hold();
  return state;
}
