// The simulation of the lobule demo, off the page's thread: for each run the page posts the
// compiled modules, the SBML text, the scene and study and the kernel workers it asks for; the
// worker creates the simulation with slidesim.mjs and posts the mesh, then every output time with
// all fields and cell values, then the end. The page keeps the worker across runs and stops a run
// by terminating it, also in the middle of a step, which ends its kernel workers too.
//
// On a cross-origin isolated page the cells of each split step run on a kernel pool (pool.mjs):
// the kernel workers and this worker together. The pool is kept across runs, made anew for
// another number of workers and after an error. Without isolation, or when the pool does not
// start, the run is on this worker alone. Every message of a run carries its mode: the cores
// (`workers + 1`), the kernel workers, why there are none (`reason`, `null` on the pool or for
// one core chosen) and the error of a pool which did not start (`detail`).

import { createKernelPool, createSimulation } from "./slidesim.mjs";

/** The kernel pool and its workers, `null` without one. */
let pool = null;
let poolWorkers = 0;

const spawn = () => new Worker(new URL("./kernel-worker.mjs", import.meta.url), { type: "module" });

function dropPool() {
  pool?.terminate();
  pool = null;
  poolWorkers = 0;
}

/** Makes the pool of `workers` kernel workers (none for 0) and gives the mode of the run. */
async function preparePool(workers) {
  if (!self.crossOriginIsolated) {
    dropPool();
    return { cores: 1, workers: 0, reason: "page not cross-origin isolated" };
  }
  if (workers < 1) {
    dropPool();
    return { cores: 1, workers: 0, reason: null };
  }
  if (pool && poolWorkers === workers) return { cores: workers + 1, workers, reason: null };
  dropPool();
  try {
    pool = await createKernelPool({ workers, spawn });
    poolWorkers = workers;
    return { cores: workers + 1, workers, reason: null };
  } catch (error) {
    dropPool();
    const message = error instanceof Error ? error.message : String(error);
    return { cores: 1, workers: 0, reason: "the kernel workers did not start", detail: message };
  }
}

/** The calls of the pool since `before`, `null` without a pool. */
function poolStats(before) {
  if (!pool) return null;
  const now = pool.stats();
  const stats = {};
  for (const key of Object.keys(now)) stats[key] = now[key] - before[key];
  return stats;
}

self.onmessage = async ({ data }) => {
  const started = performance.now();
  let sim;
  try {
    const { slidesim, compiler, mathlib, sbml, scene, study, workers } = data;
    const mode = await preparePool(workers);
    const before = pool?.stats();
    sim = await createSimulation({
      slidesim,
      compiler,
      mathlib,
      sbml,
      scene,
      study,
      ...(pool ? { pool } : {}),
    });
    const meta = sim.meta;
    const mesh = sim.mesh;
    self.postMessage({
      type: "mesh",
      mode,
      meta,
      times: sim.times,
      vertices: mesh.vertices,
      triangles: mesh.triangles,
      element: mesh.element,
      tags: mesh.tags,
      cellIds: sim.cellIds,
      quality: sim.meshQuality(),
      seconds: (performance.now() - started) / 1000,
    });
    for (let index = 0; index !== null; index = sim.step()) {
      const fields = {};
      for (const { id } of meta.fields) fields[id] = sim.field(id);
      const cells = {};
      for (const name of meta.cell_values) cells[name] = sim.cellValues(name);
      const transfer = [...Object.values(fields), ...Object.values(cells)].map((a) => a.buffer);
      self.postMessage(
        {
          type: "frame",
          mode,
          stats: poolStats(before),
          index,
          time: sim.time,
          fields,
          cells,
          summary: sim.summary(),
          seconds: (performance.now() - started) / 1000,
        },
        transfer,
      );
    }
    self.postMessage({
      type: "done",
      mode,
      stats: poolStats(before),
      seconds: (performance.now() - started) / 1000,
    });
  } catch (error) {
    // A pool which served a failed run may be broken: the next run makes a new one.
    try {
      sim?.free();
    } catch {}
    sim = null;
    dropPool();
    self.postMessage({ type: "error", message: error instanceof Error ? error.message : String(error) });
  } finally {
    sim?.free();
  }
};
