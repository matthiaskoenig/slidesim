// Benchmark of the lobule study in Node: wall time and the phases of the run (cells, transport,
// exchange, ...) without a kernel pool (the first row, always run) and with pools of kernel
// workers on worker threads (the adapter of test/node-worker.mjs).
//
//   node wasm/js/bench/pool.mjs [--workers 1,2,4] [--rings 0|1|2] [--end 1800]
//
// Each count of workers gets its own pool, created before and terminated after its run (its
// start is not in the wall time, as a page keeps its pool across runs). The shares are of the
// wall time, setup included; `speedup` is the wall time without a pool over the row's.

import { performance } from "node:perf_hooks";

import { createKernelPool, createSimulation, lobuleScene } from "../slidesim.mjs";
import { TAGS, modules, sptStudy } from "../test/artifacts.mjs";
import { nodeSpawn } from "../test/node-worker.mjs";

/** The value of the option `name` of the command line, or `fallback`. */
function option(name, fallback) {
  const at = process.argv.indexOf(`--${name}`);
  return at < 0 ? fallback : process.argv[at + 1];
}

const rings = Number(option("rings", "0"));
const end = Number(option("end", "1800"));
const workers = option("workers", "1,2,4")
  .split(",")
  .map(Number);
const counts = workers.every((n) => Number.isInteger(n) && n >= 1);
if (![0, 1, 2].includes(rings) || !(end > 0) || !counts) {
  console.error("usage: pool.mjs [--workers 1,2,4] [--rings 0|1|2] [--end seconds]");
  process.exit(2);
}

/** One run to its end: the wall time of createSimulation and all steps, and the phases (s). */
async function run(modulesOfRun, pool) {
  const started = performance.now();
  const study = await sptStudy(end, [0, end]);
  const sim = await createSimulation({
    ...modulesOfRun,
    scene: lobuleScene({ rings }, TAGS),
    study,
    ...(pool ? { pool } : {}),
  });
  try {
    while (sim.step() !== null);
    const wall = (performance.now() - started) / 1000;
    return { wall, phases: sim.summary().phases };
  } finally {
    sim.free();
  }
}

const m = await modules();
const columns = [
  "wall",
  "speedup",
  "cells",
  "transport",
  "exchange",
  "cells %",
  "transport %",
  "pooled",
];
console.log(`lobule rings ${rings}, ${end} s simulated, SPT study (times in s)`);
console.log(["workers", ...columns].map((c) => c.padStart(11)).join(" "));
// The run without a pool first: the baseline of the speedup.
let first = null;
for (const n of [0, ...workers]) {
  const pool = n === 0 ? null : await createKernelPool({ workers: n, spawn: nodeSpawn() });
  try {
    const { wall, phases } = await run(m, pool);
    first ??= wall;
    const share = (name) => ((100 * phases[name]) / wall).toFixed(1);
    const stats = pool?.stats();
    const row = [
      n === 0 ? "main" : String(n),
      wall.toFixed(2),
      (first / wall).toFixed(2),
      phases.cells.toFixed(2),
      phases.transport.toFixed(2),
      phases.exchange.toFixed(2),
      share("cells"),
      share("transport"),
      stats ? `${stats.pooled}/${stats.calls}` : "-",
    ];
    console.log(row.map((c) => c.padStart(11)).join(" "));
  } finally {
    pool?.terminate();
  }
}
