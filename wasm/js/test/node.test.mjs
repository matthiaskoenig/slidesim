// The JavaScript glue (voxstrata.mjs) in Node: the lobule study runs, agrees bit for bit with the
// wasmtime host of wasm/host, and refusals, errors and traps reach the caller as `Error`s.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";

import { createCompiler } from "../sbmlsim-core/compile.mjs";
import { createSimulation, lobuleScene } from "../voxstrata.mjs";
import {
  ROOT,
  TAGS,
  artifacts,
  balanceResidual,
  bits,
  diffusionStudy,
  modules,
  readJson,
  sptStudy,
} from "./artifacts.mjs";

/** An empty directory of the test `name` under target/tmp. */
function freshDir(name) {
  const dir = join(ROOT, "target/tmp/wasm-js", name);
  rmSync(dir, { recursive: true, force: true });
  mkdirSync(dir, { recursive: true });
  return dir;
}

/** Runs a program to its end (at most `seconds`), failing the test on a failure of it. */
function runProgram(program, args, seconds) {
  const result = spawnSync(program, args, {
    encoding: "utf8",
    timeout: seconds * 1000,
    killSignal: "SIGKILL",
    env: { ...process.env, HWLOC_COMPONENTS: "-gl" },
  });
  assert.equal(result.error, undefined, `${program}: ${result.error}`);
  assert.equal(result.status, 0, `${program} ${args.join(" ")}: ${result.stderr}`);
}

test("lobule_scene_has_the_callers_names_and_voxstrata_defaults", () => {
  assert.deepEqual(lobuleScene({}, TAGS), {
    version: "scene/1",
    dimension: 2,
    units: { length: "um" },
    mesh: {
      format: "lobules",
      centre: { tag: "central_wall" },
      corner: { tag: "portal_wall" },
      outer_tag: "field_cut",
      area_tag: "tissue",
      zonation: { map: "zonation" },
    },
  });
  const scene = lobuleScene(
    {
      lobuleRadiusUm: 250,
      rings: 1,
      jitter: 0.1,
      seed: 7,
      centreRadiusUm: 20,
      cornerRadiusUm: 15,
      wallSizeUm: 6,
      interiorSizeUm: 25,
    },
    TAGS,
  );
  assert.deepEqual(scene.mesh, {
    format: "lobules",
    lobule_radius_um: 250,
    rings: 1,
    jitter: 0.1,
    seed: 7,
    centre: { radius_um: 20, tag: "central_wall" },
    corner: { radius_um: 15, tag: "portal_wall" },
    outer_tag: "field_cut",
    area_tag: "tissue",
    size: { wall_um: 6, interior_um: 25 },
    zonation: { map: "zonation" },
  });
  assert.throws(() => lobuleScene({ radius: 3 }, TAGS), /no parameter radius/);
  assert.throws(() => lobuleScene({}, { ...TAGS, zonation: undefined }), /tags\.zonation/);
});

test("lobule_runs_in_node", async () => {
  const study = await sptStudy(1800, [0, 900, 1800]);
  const sim = await createSimulation({
    ...(await modules()),
    scene: lobuleScene({}, TAGS),
    study,
  });
  // Right after createSimulation: output index 0, the initial state.
  assert.deepEqual(Array.from(sim.times), [0, 900, 1800]);
  assert.equal(sim.time, sim.times[0]);
  assert.equal(sim.meta.written, 1);
  assert.equal(sim.meta.complete, false);
  const quality = sim.meshQuality();
  assert.ok(quality.min_angle_deg >= 20, JSON.stringify(quality));
  assert.match(sim.log(), /^mesh: \d+ triangles/);
  assert.equal(sim.meta.version, "result/4");
  assert.equal(sim.mesh.dimension, 2);
  assert.deepEqual(Object.keys(sim.mesh.tags), ["tissue"]);
  assert.deepEqual(Object.keys(sim.mesh.facets).sort(), [
    "central_wall",
    "field_cut",
    "portal_wall",
  ]);
  for (const edges of Object.values(sim.mesh.facets)) assert.equal(edges.length % 2, 0);
  const vertices = sim.mesh.vertices.length / 2;
  assert.equal(sim.mesh.cells.length / 3, sim.mesh.element.length);
  assert.ok(sim.cellIds.length > 0);
  const { fields, cell_values: cellValues } = sim.meta;

  const visited = [];
  for (let index = 0; ; ) {
    assert.equal(sim.time, sim.times[index]);
    assert.equal(sim.meta.written, index + 1);
    for (const { id } of fields) {
      const values = sim.field(id);
      assert.equal(values.length, vertices);
      assert.ok(values.every(Number.isFinite), `field ${id} at index ${index}`);
    }
    for (const name of cellValues) {
      const values = sim.cellValues(name);
      assert.equal(values.length, sim.cellIds.length);
      assert.ok(values.every(Number.isFinite), `cells ${name} at index ${index}`);
    }
    visited.push(index);
    const next = sim.step();
    if (next === null) break;
    assert.equal(next, index + 1);
    index = next;
  }
  assert.deepEqual(visited, [0, 1, 2]);
  assert.equal(sim.meta.complete, true);
  assert.equal(sim.step(), null, "done stays done");

  const summary = sim.summary();
  for (const { id } of fields) {
    const balances = summary.fields[id].mass_balance;
    assert.equal(balances.length, 3);
    assert.equal(balances[0], null);
    for (const balance of balances.slice(1)) {
      const { residual, scale } = balanceResidual(balance);
      assert.ok(
        Math.abs(residual) <= 1e-8 * scale,
        `field ${id}: residual ${residual} of ${scale}: ${JSON.stringify(balance)}`,
      );
    }
  }
  sim.free();
  for (const call of [() => sim.field("S"), () => sim.step(), () => sim.mesh, () => sim.time]) {
    assert.throws(call, /the simulation was freed: it is unusable/);
  }
  sim.free(); // twice is no error
});

test("slab_meshes_in_node", async () => {
  // The live demo's larger slab (part A's, one lobule 150 um high) meshed in Node with the demo's
  // study (S, P and the SPT cells: viewer/src/live/demo.study.json, which the page runs), within
  // the 4 GiB of wasm32: a 3D mesh of 63,974 tetrahedra as natively, its tags of tetrahedra and
  // of faces, and its fields and cells finite at the second output time, in a memory past 2 GiB.
  const study = await readJson("viewer/src/live/demo.study.json");
  study.time = { ...study.time, end: 60.0, outputs: [0.0, 60.0] };
  const sim = await createSimulation({
    ...(await modules()),
    scene: await readJson("testdata/studies/lobules3d/slab.scene.json"),
    study,
    memory: { maximumPages: 65536 },
  });
  const { mesh } = sim;
  assert.equal(mesh.dimension, 3);
  assert.equal(sim.meta.dimension, 3);
  const tetrahedra = mesh.cells.length / 4;
  assert.equal(tetrahedra, 63974);
  assert.equal(mesh.element.length, tetrahedra);
  assert.equal(mesh.vertices.length % 3, 0);
  assert.deepEqual(Object.keys(mesh.tags), ["tissue"]);
  assert.deepEqual(Object.keys(mesh.facets).sort(), ["central_wall", "field_cut", "portal_wall"]);
  for (const faces of Object.values(mesh.facets)) assert.equal(faces.length % 3, 0);
  assert.ok(sim.meshQuality().min_dihedral_deg > 0, JSON.stringify(sim.meshQuality()));
  assert.equal(sim.step(), 1);
  for (const { id } of sim.meta.fields) {
    const values = sim.field(id);
    assert.equal(values.length, mesh.vertices.length / 3);
    assert.ok(values.every(Number.isFinite), `field ${id}`);
  }
  assert.equal(sim.cellIds.length, tetrahedra);
  assert.ok(sim.cellValues("protein").every(Number.isFinite));
  // The groups of the store in 3D: the velocity of 3 components per tetrahedron, volumes.
  assert.equal(sim.meta.flow, true);
  assert.equal(sim.flow.velocity.length, 3 * tetrahedra);
  assert.equal(sim.flow.pressure.length, mesh.vertices.length / 3);
  const volume = sim.properties.find((p) => p.name === "mesh.volume");
  assert.equal(volume.units, "um^3");
  assert.ok(volume.values.every((v) => v > 0));
  assert.equal(sim.step(), null);
  // the memory's peak, past 2 GiB and within the cap
  assert.ok(sim.memoryBytes > 2 ** 31 && sim.memoryBytes <= 2 ** 32, String(sim.memoryBytes));
  sim.free();
  assert.throws(() => sim.memoryBytes, /the simulation was freed/);
});

test("result_groups_in_node", async () => {
  // What a store holds besides the output times, served by the browser build as `voxstrata run`
  // writes it: the flow, the properties, the totals and the run information, the root
  // attributes naming them; no vessel trees in a lobule scene.
  const study = await sptStudy(600, [0, 300, 600]);
  const sim = await createSimulation({ ...(await modules()), scene: lobuleScene({}, TAGS), study });
  const { meta, mesh } = sim;
  const [vertices, cells] = [mesh.vertices.length / 2, mesh.cells.length / 3];
  assert.deepEqual(
    [meta.flow, meta.vessels, meta.properties, meta.totals, meta.run],
    [true, undefined, true, true, true],
  );
  assert.equal(sim.vessels, null);
  assert.equal(sim.flow.pressure.length, vertices);
  assert.equal(sim.flow.velocity.length, 2 * cells);
  assert.ok(sim.flow.velocity.every(Number.isFinite));
  assert.strictEqual(sim.flow, sim.flow);
  const names = sim.properties.map((p) => p.name);
  assert.deepEqual(names.slice(0, 2), ["mesh.volume", "zonation"]);
  for (const p of sim.properties) {
    assert.equal(p.values.length, p.location === "cell" ? cells : vertices, p.name);
    assert.ok(p.units && p.description, p.name);
  }
  const zonation = sim.properties[1].values;
  assert.ok(Math.min(...zonation) >= 0 && Math.max(...zonation) <= 1);
  const first = sim.totals();
  const order = (totals) => totals.map((t) => t.name);
  assert.ok(order(first).includes("S.amount") && order(first).includes("S.inflow.portal_wall"));
  const amount = (totals) => totals.find((t) => t.name === "S.amount").values;
  assert.ok(Number.isFinite(amount(first)[0]) && Number.isNaN(amount(first)[1]));
  while (sim.step() !== null);
  const last = sim.totals();
  assert.deepEqual(order(last), order(first));
  // all of them from one call: views of one buffer, `[k, T]`
  assert.ok(last.every((t) => t.values.buffer === last[0].values.buffer));
  assert.equal(last[0].values.buffer.byteLength, 8 * last.length * sim.times.length);
  assert.ok(amount(last).every(Number.isFinite));
  assert.deepEqual(Array.from(amount(last)), sim.summary().fields.S.total_mass);
  const run = sim.runInfo();
  assert.equal(run.processes, 1);
  assert.equal(run.study_file, "study.json");
  assert.match(run.finished, /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$/);
  assert.ok(run.phases.transport > 0);
  sim.free();
});

test("summary_reports_phases", async () => {
  const study = await sptStudy(600, [0, 600]);
  const sim = await createSimulation({
    ...(await modules()),
    scene: lobuleScene({}, TAGS),
    study,
  });
  while (sim.step() !== null);
  const { phases } = sim.summary();
  for (const name of ["setup", "pressure", "transport", "exchange", "cells", "output"]) {
    assert.equal(typeof phases[name], "number", `phase ${name}`);
  }
  assert.ok(phases.cells > 0, `cells: ${phases.cells}`);
  assert.ok(phases.transport > 0, `transport: ${phases.transport}`);
  sim.free();
});

test("node_matches_wasmtime", async () => {
  const a = artifacts();
  assert.ok(a.VOXSTRATA_NATIVE && a.VOXSTRATA_HOST, "run scripts/wasm/build.sh");
  const dir = freshDir("node_matches_wasmtime");
  const scenePath = join(ROOT, "testdata/studies/lobules/scene.json");
  // The shared mesh: the native mesher's mesh.json, which both hosts run on.
  runProgram(a.VOXSTRATA_NATIVE, ["mesh", scenePath, "--out", join(dir, "mesh")], 120);
  const mesh = JSON.parse(readFileSync(join(dir, "mesh/mesh.json"), "utf8"));
  const scene = await readJson("testdata/studies/lobules/scene.json");
  const study = await sptStudy(1800, [0, 900, 1800]);
  writeFileSync(join(dir, "inputs.json"), JSON.stringify({ scene, study, mesh }));
  runProgram(
    a.VOXSTRATA_HOST,
    [
      a.VOXSTRATA_WASM,
      join(a.SBMLSIM_KERNELS, "spt_liver_cell"),
      a.SBMLSIM_MATHLIB,
      join(dir, "inputs.json"),
      join(dir, "wasmtime"),
    ],
    300,
  );
  const wasmtime = (name) => readFileSync(join(dir, "wasmtime", name));
  /** Asserts that the bytes of `array` (a typed array of Node) are those wasmtime wrote. */
  const same = (name, array) => {
    const expected = wasmtime(name);
    const actual = Buffer.from(array.buffer, array.byteOffset, array.byteLength);
    assert.ok(actual.equals(expected), `${name}: the bytes differ (${actual.length} vs ${expected.length})`);
  };

  const sim = await createSimulation({ ...(await modules()), scene, study, mesh });
  assert.equal(sim.meshQuality(), null, "a mesh of the inputs");
  assert.equal(sim.log(), wasmtime("log.txt").toString("utf8"));
  same("time", sim.times);
  same("mesh/vertices", sim.mesh.vertices);
  same("mesh/cells", sim.mesh.cells);
  same("mesh/element", sim.mesh.element);
  for (const [name, values] of Object.entries(sim.mesh.tags)) same(`mesh/tags/${name}`, values);
  for (const [name, values] of Object.entries(sim.mesh.facets)) same(`mesh/facets/${name}`, values);
  assert.ok(Object.keys(sim.mesh.facets).length > 0, "the walls are tags of the edges");
  same("cells/element", sim.cellIds);
  const { fields, cell_values: cellValues } = sim.meta;
  let compared = 0;
  for (let index = 0; index !== null; index = sim.step()) {
    const at = `outputs/${index}`;
    same(`${at}/time`, Float64Array.of(sim.time));
    assert.deepEqual(sim.meta, JSON.parse(wasmtime(`${at}/meta.json`)), `${at}/meta.json`);
    for (const { id } of fields) same(`${at}/fields/${id}`, sim.field(id));
    for (const name of cellValues) same(`${at}/cells/${name}`, sim.cellValues(name));
    compared += 1;
  }
  assert.equal(compared, 3);
  // After step() returned null: no step past the last output time (study/1 ends time.outputs
  // at time.end), so the time and every array are those of the last output, bitwise.
  const last = `outputs/${compared - 1}`;
  assert.equal(sim.time, sim.times[sim.times.length - 1]);
  same(`${last}/time`, Float64Array.of(sim.time));
  for (const { id } of fields) same(`${last}/fields/${id}`, sim.field(id));
  for (const name of cellValues) same(`${last}/cells/${name}`, sim.cellValues(name));
  assert.deepEqual(sim.meta, JSON.parse(wasmtime("meta.json")));
  // The summary but its wall times.
  const timeless = (summary) => {
    const { phases, cells, ...rest } = summary;
    const { seconds, ...counts } = cells;
    return { ...rest, cells: counts };
  };
  assert.deepEqual(timeless(sim.summary()), timeless(JSON.parse(wasmtime("summary.json"))));
  const S = sim.field("S");
  console.log(
    `node_matches_wasmtime: ${sim.mesh.cells.length / 3} triangles, ${cellValues.length} ` +
      `cell values, 3 output times bitwise equal; |S|^2 bits ${bits([S.reduce((s, v) => s + v * v, 0)])}`,
  );
  sim.free();
});

// The page's compiler.wasm compiles the kernel of the contract kernel/2 (sbmlsim-core 0.63.0)
// with the linked species of the SPT study driven (`compileKernel(sbml, { driven })`, as
// createSimulation compiles it), whose paths are parameters of each point and whose
// accumulators are states: the bytes of the kernel of scripts/wasm/build.sh, which the wasmtime
// host runs.
test("page_compiles_kernel_2", async () => {
  const a = artifacts();
  const { compiler, sbml } = await modules();
  const sbmlCompiler = await createCompiler({ compiler });
  const driven = sbmlCompiler.compileKernel(sbml, { driven: ["S_ext", "P_ext"] });
  const { model, state_ids: states, parameter_ids: parameters } = driven.description;
  assert.equal(driven.description.version, "kernel/2");
  assert.deepEqual(
    model.driven.map((d) => d.id),
    ["S_ext", "P_ext"],
  );
  for (const d of model.driven) {
    assert.equal(states[d.exchange], `${d.id}__exchange`);
    assert.equal(parameters[d.value], `${d.id}__value`);
    assert.equal(parameters[d.slope], `${d.id}__slope`);
    assert.equal(d.amount, false);
    assert.ok(!states.includes(d.id));
  }
  assert.equal(parameters[model.t_ref], "driven__t_ref");
  const built = readFileSync(join(a.SBMLSIM_KERNELS, "spt_liver_cell", "kernel.wasm"));
  assert.ok(Buffer.from(driven.wasm).equals(built), "kernel.wasm");
  const json = readFileSync(join(a.SBMLSIM_KERNELS, "spt_liver_cell", "kernel.json"), "utf8");
  assert.deepEqual(driven.description, JSON.parse(json), "kernel.json");
});

test("engine_solver_is_refused_in_the_browser", async () => {
  const study = await sptStudy(1800, [0, 1800]);
  study.cells.solver = "engine";
  await assert.rejects(
    createSimulation({ ...(await modules()), scene: lobuleScene({}, TAGS), study }),
    (error) => {
      assert.ok(error instanceof Error);
      assert.match(
        error.message,
        /cells\.solver "engine" needs native code; the browser build runs "batched"/,
      );
      return true;
    },
  );
});

test("file_scene_is_refused_in_the_browser", async () => {
  const scene = {
    version: "scene/1",
    dimension: 2,
    units: { length: "um" },
    mesh: { format: "gmsh", path: "lobule_toy.msh" },
  };
  await assert.rejects(
    createSimulation({ ...(await modules()), scene, study: diffusionStudy() }),
    /lobule_toy\.msh/,
  );
});

test("trap_is_an_error", async () => {
  const m = await modules();
  const maximumPages = 1024; // 64 MiB
  // 61 lobules (rings 4, the most) do not fit: the mesher's PETSc runs out of memory.
  await assert.rejects(
    createSimulation({
      ...m,
      scene: lobuleScene({ rings: 4 }, TAGS),
      study: diffusionStudy(),
      memory: { maximumPages },
    }),
    (error) => {
      assert.ok(error instanceof Error);
      assert.match(error.message, /needs more memory than its maximum of 1024 wasm pages \(64 MiB/);
      console.log(`rings 4 in 64 MiB: ${error.message.split("\n")[0]}`);
      return true;
    },
  );
  // One lobule with its cells does not fit in 50 MiB either: an allocation of Rust or libCEED
  // fails, a trap. Which allocation fails first depends on their order: PETSc's (an error, not a
  // trap) at some limits, such as 1024 pages once part A of the 3D lobules and the parallel plan
  // met; from 704 to 896 pages each of 13 limits 16 pages apart trapped, the limit is their middle.
  await assert.rejects(
    createSimulation({
      ...m,
      scene: lobuleScene({}, TAGS),
      study: await sptStudy(60, [0, 60]),
      memory: { maximumPages: 800 },
    }),
    (error) => {
      assert.ok(error instanceof Error);
      assert.match(error.message, /needs more memory than its maximum of 800 wasm pages \(50 MiB/);
      assert.match(error.message, /trapped in voxstrata_create/);
      return true;
    },
  );
  // The next createSimulation instantiates afresh and runs.
  const sim = await createSimulation({ ...m, scene: lobuleScene({}, TAGS), study: diffusionStudy() });
  assert.equal(sim.step(), 1);
  assert.ok(sim.field("S").some((v) => v > 0));
  sim.free();
});

test("trapped_simulation_is_unusable", async () => {
  const m = await modules();
  const sim = await createSimulation({ ...m, scene: lobuleScene({}, TAGS), study: diffusionStudy() });
  const other = await createSimulation({
    ...m,
    scene: lobuleScene({}, TAGS),
    study: diffusionStudy(),
  });
  // A host function which fails inside a call of voxstrata (the clock voxstrata reads as it steps)
  // traps that call.
  const now = performance.now;
  performance.now = () => {
    throw new Error("the clock failed");
  };
  try {
    assert.throws(
      () => sim.step(),
      (error) => {
        assert.ok(error instanceof Error);
        assert.match(error.message, /voxstrata\.wasm trapped in voxstrata_next_output \(the clock failed\)/);
        return true;
      },
    );
  } finally {
    performance.now = now;
  }
  // Every later call throws, the getters included.
  for (const call of [
    () => sim.step(),
    () => sim.field("S"),
    () => sim.summary(),
    () => sim.log(),
    () => sim.mesh,
    () => sim.times,
    () => sim.time,
    () => sim.meta,
    () => sim.cellIds,
  ]) {
    assert.throws(call, /the simulation is unusable: voxstrata\.wasm trapped before/);
  }
  sim.free();
  // Another simulation has its own instance: untouched.
  assert.equal(other.step(), 1);
  other.free();
});

test("error_is_not_a_trap", async () => {
  const sim = await createSimulation({
    ...(await modules()),
    scene: lobuleScene({}, TAGS),
    study: diffusionStudy(),
  });
  assert.throws(() => sim.field("nope"), (error) => {
    assert.ok(error instanceof Error);
    assert.match(error.message, /the study has no field 'nope'/);
    return true;
  });
  assert.throws(() => sim.cellValues("protein"), /the study has no cells|no value 'protein'/);
  assert.equal(sim.step(), 1, "the simulation goes on after an error");
  assert.equal(sim.step(), null);
  assert.ok(sim.field("S").some((v) => v > 0));
  sim.free();
});

test("oversized_raster_is_refused_by_name", async () => {
  // More than 2^28 pixels in level 0: refused before anything is written, naming the option. The
  // browser build writes no store: the context names the arrays in memory, not result.zarr.
  const study = { ...diffusionStudy(), result: { raster: { um_per_px: 0.01, levels: 1 } } };
  await assert.rejects(
    createSimulation({ ...(await modules()), scene: lobuleScene({}, TAGS), study }),
    (error) => {
      assert.ok(error instanceof Error);
      assert.match(error.message, /^cannot set up the result arrays: .*result\.raster\.um_per_px/);
      assert.doesNotMatch(error.message, /result\.zarr/);
      return true;
    },
  );
});

test("memory_option_is_checked", async () => {
  const m = await modules();
  const options = { ...m, scene: lobuleScene({}, TAGS), study: diffusionStudy() };
  for (const maximumPages of [0, 1.5, 65537, "1024"]) {
    await assert.rejects(createSimulation({ ...options, memory: { maximumPages } }), RangeError);
  }
  // Below the memory voxstrata imports: refused before it runs.
  await assert.rejects(
    createSimulation({ ...options, memory: { maximumPages: 1 } }),
    /needs at least \d+ wasm pages of memory, more than memory\.maximumPages 1/,
  );
});

test("compiled_module_runs_capped_simulations", async () => {
  // A page compiles voxstrata.wasm once and creates many simulations from it, each with the cap:
  // the memory is the host's (voxstrata imports it), so a compiled module is capped like bytes.
  const m = await modules();
  const voxstrata = await WebAssembly.compile(m.voxstrata);
  const options = { ...m, voxstrata, scene: lobuleScene({}, TAGS), study: diffusionStudy() };
  const memory = { maximumPages: 4096 }; // 256 MiB
  const first = await createSimulation({ ...options, memory });
  const second = await createSimulation({ ...options, memory });
  assert.equal(first.step(), 1);
  assert.equal(second.step(), 1);
  assert.equal(bits(first.field("S")), bits(second.field("S")));
  first.free();
  second.free();
  // The cap holds for a compiled module: 61 lobules do not fit in 64 MiB.
  await assert.rejects(
    createSimulation({
      ...options,
      scene: lobuleScene({ rings: 4 }, TAGS),
      memory: { maximumPages: 1024 },
    }),
    /needs more memory than its maximum of 1024 wasm pages \(64 MiB/,
  );
  // Without a cap too.
  const uncapped = await createSimulation(options);
  assert.equal(uncapped.step(), 1);
  uncapped.free();
});
