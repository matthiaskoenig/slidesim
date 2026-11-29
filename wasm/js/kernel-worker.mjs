// A kernel worker of the pool of `pool.mjs` (which documents the control block, the data and the
// messages): the kernel of the attached simulation with mathlib on a private memory, which
// advances the chunks of the calls it takes.
//
// A module Web Worker in a browser (`new Worker(url, { type: "module" })`), or a worker thread of
// Node behind the adapter of `test/node-worker.mjs`, which gives it the same `self`. Plain
// ECMAScript without APIs of Node. It talks over `self.onmessage` and `self.postMessage` for the
// setup, the attach and a new data buffer only; a call, the detach and the stop are the control
// block: the worker blocks in `Atomics.wait` on the generation in its loop, so the thread of the
// simulation can wait for it synchronously.

import { instantiateKernel } from "./sbmlsim-core/kernel.mjs";
import {
  ABORT,
  ACTIVE,
  CHUNK,
  CHUNKS,
  COMMAND,
  CONTEXT,
  CONTROL_WORDS,
  DONE,
  FAILED,
  GENERATION,
  IDLE,
  INVALID,
  MESSAGE_BYTES,
  MESSAGE_LENGTH,
  N,
  NEXT,
  RUN,
  VERSION,
  dataOffsets,
} from "./pool.mjs";

/** The bytes of a wasm page. */
const PAGE = 65536;

/** Where the context lies in the private memory, and the first array of a chunk behind it. */
const CONTEXT_AT = 64;
const POINTS_AT = 128;

/** The control block, its message bytes and the number (from 0) of this worker. */
let ctl = null;
let messageBytes = null;
let index = -1;

/** The data of the pool and its version. */
let data = null;
let version = 0;

/** The attached kernel on its private memory, its layout and a view of the memory. */
let kernel = null;
let layout = null;
let memory = null;
let f64 = null;

/** Makes the private memory hold a chunk of `m` points. */
function reserve(m) {
  const { states, parameters, control, counts, scratch } = layout;
  const perPoint = states + parameters + control + counts + scratch;
  const bytes = POINTS_AT + 8 * m * perPoint;
  const missing = Math.ceil((bytes - memory.buffer.byteLength) / PAGE);
  if (missing > 0) memory.grow(missing);
  if (f64.buffer !== memory.buffer) f64 = new Float64Array(memory.buffer);
}

/** Advances chunk `k` of the call: its points copied in, advanced, the results copied back. */
function advanceChunk(k, n, chunk) {
  const start = k * chunk;
  const m = Math.min(chunk, n - start);
  reserve(m);
  const at = dataOffsets(layout, n);
  // The arrays of the chunk in the private memory, in f64, behind the context.
  const state = POINTS_AT / 8;
  const parameters = state + m * layout.states;
  const control = parameters + m * layout.parameters;
  const counts = control + m * layout.control;
  const scratch = counts + m * layout.counts;
  const copyIn = (offset, width, to) =>
    f64.set(data.subarray(offset + start * width, offset + (start + m) * width), to);
  f64.set(data.subarray(0, CONTEXT), CONTEXT_AT / 8);
  copyIn(at.state, layout.states, state);
  copyIn(at.parameters, layout.parameters, parameters);
  copyIn(at.control, layout.control, control);
  copyIn(at.counts, layout.counts, counts);
  const failed = kernel.advance(
    m,
    8 * state,
    8 * parameters,
    8 * control,
    8 * counts,
    CONTEXT_AT,
    8 * scratch,
  );
  const copyOut = (from, width, offset) =>
    data.set(f64.subarray(from, from + m * width), offset + start * width);
  copyOut(state, layout.states, at.state);
  copyOut(control, layout.control, at.control);
  copyOut(counts, layout.counts, at.counts);
  return failed;
}

/** Writes the message of `error` behind the control block and this worker into `ABORT`. */
function abort(error) {
  if (Atomics.compareExchange(ctl, ABORT, 0, -1) === 0) {
    const text = error instanceof Error ? error.message : String(error);
    const bytes = new TextEncoder().encode(text).subarray(0, MESSAGE_BYTES);
    messageBytes.set(bytes);
    Atomics.store(ctl, MESSAGE_LENGTH, bytes.length);
    Atomics.store(ctl, ABORT, index + 1);
  }
  Atomics.notify(ctl, DONE);
}

/** Takes chunks of the call until they run out or a participant failed. */
function work() {
  const n = Atomics.load(ctl, N);
  const chunk = Atomics.load(ctl, CHUNK);
  const chunks = Atomics.load(ctl, CHUNKS);
  for (;;) {
    if (Atomics.load(ctl, ABORT) !== 0) return;
    const k = Atomics.add(ctl, NEXT, 1);
    if (k >= chunks) return;
    let failed;
    try {
      failed = advanceChunk(k, n, chunk);
    } catch (error) {
      abort(error);
      return;
    }
    if (failed < 0) Atomics.store(ctl, INVALID, 1);
    else Atomics.add(ctl, FAILED, failed);
    Atomics.add(ctl, DONE, 1);
    Atomics.notify(ctl, DONE);
  }
}

/**
 * The loop of an attached worker from the generation `seen`: it blocks until the generation
 * changes and runs the call of a `RUN`. It returns for `DETACH` or `STOP` (true: the kernel is
 * dropped) and for a data newer than its own (false: the message of the new data waits).
 */
function loop(seen) {
  for (;;) {
    Atomics.wait(ctl, GENERATION, seen);
    Atomics.add(ctl, ACTIVE, 1);
    let command;
    try {
      seen = Atomics.load(ctl, GENERATION);
      command = Atomics.load(ctl, COMMAND);
      if (command === RUN) {
        if (Atomics.load(ctl, VERSION) !== version) return false;
        work();
      }
    } finally {
      Atomics.sub(ctl, ACTIVE, 1);
      Atomics.notify(ctl, ACTIVE);
    }
    if (command !== RUN && command !== IDLE) return true;
  }
}

/** Runs the loop from `generation` and drops the kernel when it ends for good. */
function serve(generation) {
  if (loop(generation)) {
    kernel = null;
    layout = null;
    memory = null;
    f64 = null;
  }
}

/** Handles a message of the pool. */
async function receive(message) {
  switch (message?.type) {
    case "setup": {
      const words = new Int32Array(message.control, 0, CONTROL_WORDS);
      ctl = words;
      messageBytes = new Uint8Array(message.control, CONTROL_WORDS * 4, MESSAGE_BYTES);
      index = message.index;
      self.postMessage({ type: "ready" });
      return;
    }
    case "attach": {
      layout = message.layout;
      memory = new WebAssembly.Memory({ initial: 1 });
      f64 = new Float64Array(memory.buffer);
      kernel = await instantiateKernel({ wasm: message.kernel, mathlib: message.mathlib, memory });
      if (message.data && message.version > version) {
        data = new Float64Array(message.data);
        version = message.version;
      }
      self.postMessage({ type: "attached" });
      serve(message.generation);
      return;
    }
    case "data": {
      if (message.version > version) {
        data = new Float64Array(message.data);
        version = message.version;
      }
      if (kernel) serve(message.generation);
      return;
    }
    default:
      throw new Error(`a kernel worker got the message ${JSON.stringify(message?.type)}`);
  }
}

/** Tells the pool that this worker failed, with the message of `error`. */
function report(error) {
  const text = error instanceof Error ? error.message : String(error);
  self.postMessage({ type: "error", message: text });
}

self.onmessage = (event) => {
  receive(event.data).catch(report);
};

// A message which cannot be read here (a Module or a SharedArrayBuffer of another agent cluster,
// a page which is not cross-origin isolated) is an error the pool names, not a silent stall.
self.onmessageerror = () => {
  report(
    new Error(
      "a message of the pool could not be read (a WebAssembly.Module or SharedArrayBuffer " +
        "which this worker cannot receive: is the page cross-origin isolated?)",
    ),
  );
};
