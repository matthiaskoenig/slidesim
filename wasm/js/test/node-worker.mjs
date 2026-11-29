// The Node adapter of a kernel worker, for the tests and the benchmark: `nodeSpawn()` gives the
// `spawn` of `createKernelPool`, which starts `kernel-worker.mjs` on a worker thread of
// `node:worker_threads` behind the surface of a Web Worker (`postMessage`, `terminate`,
// `addEventListener("message" | "error")`).
//
// This file is both sides: imported on the thread of the pool it exports `nodeSpawn`; as the
// entry of a worker thread it gives the worker the global `self` of a Web Worker
// (`self.postMessage`, `self.onmessage`) over `parentPort` and then imports kernel-worker.mjs.
// `nodeSpawn({ fault: "advance" })` makes workers whose kernel throws in every advance, the
// trap of a kernel worker in the tests.

import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";

/** The marker of a worker thread of this adapter in its `workerData`. */
const MARK = "slidesim-kernel-worker";

/**
 * The `spawn` of a kernel pool on worker threads of Node.
 *
 * @param {{fault?: "advance"}} [options] `fault: "advance"`: the kernel of the worker throws in
 *   every advance
 * @returns {() => {postMessage: (message: unknown, transfer?: Transferable[]) => void,
 *   terminate: () => void, addEventListener: (type: string, listener: (event: any) => void) =>
 *   void}}
 */
export function nodeSpawn({ fault } = {}) {
  if (fault !== undefined && fault !== "advance") throw new TypeError(`no fault ${fault}`);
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

/** Makes the kernel of every instance `WebAssembly.instantiate` gives throw in its advance. */
function injectAdvanceFault() {
  const instantiate = WebAssembly.instantiate;
  WebAssembly.instantiate = async function (...args) {
    const result = await instantiate.apply(WebAssembly, args);
    const instance = result instanceof WebAssembly.Instance ? result : result.instance;
    if (!("sbmlsim_kernel_advance" in instance.exports)) return result;
    const exports = {
      ...instance.exports,
      sbmlsim_kernel_advance: () => {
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
  };
  if (workerData.fault === "advance") injectAdvanceFault();
  await import(new URL("../kernel-worker.mjs", import.meta.url).href);
  receive = (data) => globalThis.self.onmessage?.({ data });
  for (const data of early.splice(0)) receive(data);
}
