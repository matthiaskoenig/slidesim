// The simulation of the lobule demo, off the page's thread: for each run the page posts the
// compiled modules, the SBML text, the scene and study and the kernel workers it asks for; the
// worker creates the simulation with voxstrata.mjs and posts the mesh, then every output time with
// all fields and cell values, then the end; each output time and the end with the bytes of the
// simulation's wasm memory (its peak so far). The page keeps the worker across runs and stops a
// run by terminating it, also in the middle of a step, which ends its kernel workers too.
//
// On a cross-origin isolated page the cells of each split step run on a kernel pool (pool.mjs):
// the kernel workers and this worker together. The pool is kept across runs, made anew for
// another number of workers and after an error. Without isolation, or when the pool does not
// start or cannot take the simulation (then the run is created again without it), the run is on
// this worker alone, and such a failure is remembered for that number of workers: later runs do
// not try it again, so a pool which hangs costs its stall (`STALL_SECONDS`) once. Every message
// of a run carries its mode: the cores (`workers + 1`), the kernel workers, why there are none
// (`reason`, `null` on the pool or for one core chosen) and the error of the pool (`detail`).

import { createKernelPool, createSimulation } from "./voxstrata.mjs";

/** The kernel pool and its workers, `null` without one. */
let pool = null;
let poolWorkers = 0;

/**
 * The longest wait for the kernel workers, in s: their start, the attach and a chunk of a call
 * (a chunk of the largest lobule of the page takes well under a second).
 */
const STALL_SECONDS = 10;

/** The modes of the numbers of workers whose pool failed in this worker, by that number. */
const failed = new Map();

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
  if (failed.has(workers)) return failed.get(workers);
  try {
    pool = await createKernelPool({ workers, spawn, stallSeconds: STALL_SECONDS });
    poolWorkers = workers;
    return { cores: workers + 1, workers, reason: null };
  } catch (error) {
    dropPool();
    return poolFailed(workers, "the kernel workers did not start", error);
  }
}

/** Remembers that the pool of `workers` failed (`reason`, `error`) and gives the mode without it. */
function poolFailed(workers, reason, error) {
  const detail = error instanceof Error ? error.message : String(error);
  const mode = { cores: 1, workers: 0, reason, detail };
  failed.set(workers, mode);
  return mode;
}

/**
 * The simulation of `inputs` on the pool, if there is one. When the simulation cannot be
 * created with the pool but can without it, the pool was at fault (its attach failed): it is
 * dropped and remembered as failed, and `mode` becomes the mode without it.
 */
async function simulate(inputs, mode) {
  if (!pool) return { sim: await createSimulation({ ...inputs, pool }), mode };
  const workers = poolWorkers;
  try {
    return { sim: await createSimulation({ ...inputs, pool }), mode };
  } catch (error) {
    dropPool();
    const sim = await createSimulation(inputs);
    return { sim, mode: poolFailed(workers, "the kernel workers failed", error) };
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

/**
 * What does not change with time, where the run has it, as a result/4 store holds it: the flow,
 * the vessel trees (the tree of each segment widened to the page's `Uint32Array`) and the
 * properties, with the buffers to transfer. The worker does not read them again, so the
 * simulation's own arrays are transferred, not copied (they are detached here afterwards).
 */
function steady(sim) {
  const message = { properties: sim.properties.map((p) => ({ ...p })) };
  const arrays = message.properties.map((p) => p.values);
  if (sim.flow) {
    message.flow = { ...sim.flow };
    arrays.push(message.flow.pressure, message.flow.velocity);
  }
  if (sim.vessels) {
    const { start, end, radius, tree, trees } = sim.vessels;
    message.vessels = { start, end, radius, tree: Uint32Array.from(tree), trees: [...trees] };
    arrays.push(start, end, radius, message.vessels.tree);
  }
  return { message, transfer: arrays.map((a) => a.buffer) };
}

self.onmessage = async ({ data }) => {
  const started = performance.now();
  let sim;
  try {
    const { voxstrata, compiler, mathlib, sbml, scene, study, workers } = data;
    const prepared = await preparePool(workers);
    const before = pool?.stats();
    const created = await simulate({ voxstrata, compiler, mathlib, sbml, scene, study }, prepared);
    sim = created.sim;
    const mode = created.mode;
    const meta = sim.meta;
    const mesh = sim.mesh;
    const fixed = steady(sim);
    self.postMessage(
      {
        type: "mesh",
        mode,
        meta,
        times: sim.times,
        dimension: mesh.dimension,
        vertices: mesh.vertices,
        cells: mesh.cells,
        element: mesh.element,
        tags: mesh.tags,
        facets: mesh.facets,
        cellIds: sim.cellIds,
        quality: sim.meshQuality(),
        ...fixed.message,
        seconds: (performance.now() - started) / 1000,
      },
      fixed.transfer,
    );
    for (let index = 0; index !== null; index = sim.step()) {
      const fields = {};
      for (const { id } of meta.fields) fields[id] = sim.field(id);
      const cells = {};
      for (const name of meta.cell_values) cells[name] = sim.cellValues(name);
      // The totals of all output times so far: views of one buffer, transferred once.
      const totals = sim.totals();
      const transfer = [...Object.values(fields), ...Object.values(cells)].map((a) => a.buffer);
      if (totals.length > 0) transfer.push(totals[0].values.buffer);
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
          totals,
          memory: sim.memoryBytes,
          seconds: (performance.now() - started) / 1000,
        },
        transfer,
      );
    }
    self.postMessage({
      type: "done",
      mode,
      stats: poolStats(before),
      run: sim.runInfo(),
      memory: sim.memoryBytes,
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
