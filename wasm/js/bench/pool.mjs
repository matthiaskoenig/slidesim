// Benchmark of the lobule study in Node: wall time and the phases of the run (cells, transport,
// exchange, ...), the baseline against which the worker pool is measured.
//
//   node wasm/js/bench/pool.mjs [--workers 1,2,4] [--rings 0|1|2] [--end 1800]
//
// Before the worker pool exists `--workers` is ignored: one row per count, all "main".

import { performance } from "node:perf_hooks";

import { createSimulation, lobuleScene } from "../slidesim.mjs";
import { TAGS, modules, sptStudy } from "../test/artifacts.mjs";

/** The value of the option `name` of the command line, or `fallback`. */
function option(name, fallback) {
  const at = process.argv.indexOf(`--${name}`);
  return at < 0 ? fallback : process.argv[at + 1];
}

const rings = Number(option("rings", "0"));
const end = Number(option("end", "1800"));
const workers = option("workers", "1")
  .split(",")
  .map(Number);
if (![0, 1, 2].includes(rings) || !(end > 0) || workers.some((n) => !Number.isInteger(n) || n < 1)) {
  console.error("usage: pool.mjs [--workers 1,2,4] [--rings 0|1|2] [--end seconds]");
  process.exit(2);
}

/** One run to its end: the wall time of createSimulation and all steps, and the phases (s). */
async function run(modulesOfRun) {
  const started = performance.now();
  const study = await sptStudy(end, [0, end]);
  const sim = await createSimulation({
    ...modulesOfRun,
    scene: lobuleScene({ rings }, TAGS),
    study,
  });
  while (sim.step() !== null);
  const wall = (performance.now() - started) / 1000;
  const { phases } = sim.summary();
  sim.free();
  return { wall, phases };
}

const m = await modules();
const columns = ["wall", "cells", "transport", "exchange", "cells %", "transport %", "exchange %"];
console.log(`lobule rings ${rings}, ${end} s simulated, SPT study (times in s)`);
console.log(["workers", ...columns].map((c) => c.padStart(11)).join(" "));
// The pool does not exist yet: every requested count runs on the main thread.
for (const n of workers) {
  const { wall, phases } = await run(m);
  const share = (name) => ((100 * phases[name]) / wall).toFixed(1);
  const row = [
    n === 1 ? "main" : `main(${n})`,
    wall.toFixed(2),
    phases.cells.toFixed(2),
    phases.transport.toFixed(2),
    phases.exchange.toFixed(2),
    share("cells"),
    share("transport"),
    share("exchange"),
  ];
  console.log(row.map((c) => c.padStart(11)).join(" "));
}
