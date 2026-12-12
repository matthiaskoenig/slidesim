// The Node adapter of a kernel worker, for the tests and the benchmark: `nodeSpawn()` gives the
// `spawn` of `createKernelPool`, which starts `kernel-worker.mjs` on a worker thread of
// `node:worker_threads` behind the surface of a Web Worker (`postMessage`, `terminate`,
// `addEventListener("message" | "error")`).
//
// This file is both sides: imported on the thread of the pool it exports `nodeSpawn`; as the
// entry of a worker thread it gives the worker the global `self` of a Web Worker
// (`self.postMessage`, `self.onmessage`, `self.onmessageerror`) over `parentPort` and then imports
// kernel-worker.mjs.
// `nodeSpawn({ fault: "advance" })` makes workers whose kernel throws in every advance, the
// trap of a kernel worker in the tests; `nodeSpawn({ fault: "hang" })` workers whose kernel never
// returns from an advance, a worker which stops answering without an error.

import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";

/** The marker of a worker thread of this adapter in its `workerData`. */
const MARK = "voxstrata-kernel-worker";

/**
 * The `spawn` of a kernel pool on worker threads of Node.
 *
 * @param {{fault?: "advance" | "hang"}} [options] `fault: "advance"`: the kernel of the worker
 *   throws in every advance; `"hang"`: it blocks in every advance, forever
 * @returns {() => {postMessage: (message: unknown, transfer?: Transferable[]) => void,
 *   terminate: () => void, addEventListener: (type: string, listener: (event: any) => void) =>
 *   void}}
 */
export function nodeSpawn({ fault } = {}) {
  if (fault !== undefined && fault !== "advance" && fault !== "hang") {
    throw new TypeError(`no fault ${fault}`);
  }
  return () => {
    const worker = new Worker(new URL(import.meta.url), { workerData: { [MARK]: true, fault } });
    let terminated = false;
    return {
      postMessage: (message, transfer) => worker.postMessage(message, transfer),
      terminate: () => {
        terminated = true;
        void worker.terminate();
      },
      addEventListener(type, listener) {
        if (type === "message") {
          worker.on("message", (data) => listener({ data }));
        } else if (type === "error") {
          worker.on("error", (error) => listener({ message: error.message, error }));
          worker.on("exit", (code) => {
            if (!terminated) listener({ message: `the worker thread exited with code ${code}` });
          });
        }
      },
    };
  };
}

/**
 * Replaces the advance of every kernel `WebAssembly.instantiate` gives: by one which throws
 * (`fault` "advance") or one which blocks forever in `Atomics.wait` (`fault` "hang").
 */
function injectFault(fault) {
  const hang = new Int32Array(new SharedArrayBuffer(4));
  const instantiate = WebAssembly.instantiate;
  WebAssembly.instantiate = async function (...args) {
    const result = await instantiate.apply(WebAssembly, args);
    const instance = result instanceof WebAssembly.Instance ? result : result.instance;
    if (!("sbmlsim_kernel_advance" in instance.exports)) return result;
    const exports = {
      ...instance.exports,
      sbmlsim_kernel_advance: () => {
        if (fault === "hang") Atomics.wait(hang, 0, 0);
        throw new Error("an injected fault in the kernel");
      },
    };
    return result instanceof WebAssembly.Instance
      ? { exports }
      : { ...result, instance: { exports } };
  };
}

if (!isMainThread && workerData?.[MARK]) {
  // The messages which arrive while kernel-worker.mjs loads wait for its `self.onmessage`.
  const early = [];
  let receive = (data) => early.push(data);
  parentPort.on("message", (data) => receive(data));
  globalThis.self = {
    postMessage: (message, transfer) => parentPort.postMessage(message, transfer),
    onmessage: null,
    onmessageerror: null,
  };
  parentPort.on("messageerror", (error) => globalThis.self.onmessageerror?.({ error }));
  if (workerData.fault) injectFault(workerData.fault);
  await import(new URL("../kernel-worker.mjs", import.meta.url).href);
  receive = (data) => globalThis.self.onmessage?.({ data });
  for (const data of early.splice(0)) receive(data);
}
