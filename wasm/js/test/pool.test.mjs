// The kernel pool in Node: the cells of a split step on worker threads (the adapter of
// node-worker.mjs), bitwise equal to one thread.

import assert from "node:assert/strict";
import { test } from "node:test";

import { createKernelPool, createSimulation, lobuleScene } from "../voxstrata.mjs";
import { TAGS, modules, sptStudy } from "./artifacts.mjs";
import { nodeSpawn } from "./node-worker.mjs";

/**
 * A mesh of the default lobule of `2 k` triangles: a strip from the central vein to the portal
 * vein (x from 30 to 200 um, y within +-10 um), so its cells are fewer than the default
 * `minPoints`.
 */
function stripMesh(k) {
  const [x0, x1, h] = [30, 200, 10];
  const vertices = [];
  const triangles = [];
  const edges = [];
  const edgeTags = [];
  for (let i = 0; i <= k; i++) {
    const x = x0 + ((x1 - x0) * i) / k;
    vertices.push([x, -h], [x, h]);
  }
  for (let i = 0; i < k; i++) {
    const [a, b, c, d] = [2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3];
    triangles.push([a, c, d], [a, d, b]);
    edges.push([a, c], [b, d]);
    edgeTags.push(1, 1);
  }
  edges.push([0, 1], [2 * k, 2 * k + 1]);
  edgeTags.push(0, 2);
  return {
    tags: [
      { name: "central_wall", value: 1, dim: 1 },
      { name: "field_cut", value: 1, dim: 1 },
      { name: "portal_wall", value: 1, dim: 1 },
      { name: "tissue", value: 1, dim: 2 },
    ],
    vertices,
    triangles,
    triangle_tags: triangles.map(() => 3),
    edges,
    edge_tags: edgeTags,
  };
}

/** The bytes of a typed array. */
const bytes = (array) => Buffer.from(array.buffer, array.byteOffset, array.byteLength);

/** The summary without its wall times. */
function timeless(summary) {
  const { phases, cells, ...rest } = summary;
  const { seconds, ...counts } = cells;
  return { ...rest, cells: counts };
}

/**
 * Runs a simulation to its end: the bytes of every field and cell array at every output time,
 * and the summary without its wall times.
 */
async function run({ params = {}, mesh, end = 600, pool }) {
  const sim = await createSimulation({
    ...(await modules()),
    scene: lobuleScene(params, TAGS),
    study: await sptStudy(end, [0, end]),
    ...(mesh ? { mesh } : {}),
    pool,
  });
  try {
    const outputs = [];
    const { fields, cell_values: cellValues } = sim.meta;
    for (let index = 0; index !== null; index = sim.step()) {
      const arrays = { time: bytes(Float64Array.of(sim.time)) };
      for (const { id } of fields) arrays[`fields/${id}`] = bytes(sim.field(id));
      for (const name of cellValues) arrays[`cells/${name}`] = bytes(sim.cellValues(name));
      outputs.push(arrays);
    }
    return { outputs, summary: timeless(sim.summary()), cells: sim.cellIds.length };
  } finally {
    sim.free();
  }
}

/** Asserts that two runs have the same bytes in every array and the same summary. */
function assertSame(actual, expected, what) {
  assert.equal(actual.outputs.length, expected.outputs.length, `${what}: the outputs`);
  actual.outputs.forEach((arrays, index) => {
    assert.deepEqual(Object.keys(arrays), Object.keys(expected.outputs[index]));
    for (const [name, value] of Object.entries(arrays)) {
      assert.ok(
        value.equals(expected.outputs[index][name]),
        `${what}: output ${index} ${name}: the bytes differ`,
      );
    }
  });
  assert.deepEqual(actual.summary, expected.summary, `${what}: the summary`);
}

/** Runs `body` with a pool of `options`, which it terminates in any case. */
async function withPool(options, body) {
  const pool = await createKernelPool({ spawn: nodeSpawn(), ...options });
  try {
    return await body(pool);
  } finally {
    pool.terminate();
  }
}

test("pool_matches_single_thread", async () => {
  const expected = await run({});
  for (const workers of [1, 2, 3]) {
    for (const chunk of [3, 17]) {
      await withPool({ workers, chunk, minPoints: 1 }, async (pool) => {
        const actual = await run({ pool });
        assertSame(actual, expected, `${workers} workers, chunk ${chunk}`);
        const stats = pool.stats();
        assert.ok(stats.pooled > 0, JSON.stringify(stats));
        assert.equal(stats.calls, stats.pooled + stats.local, JSON.stringify(stats));
        assert.ok(stats.points >= stats.pooled * expected.cells, JSON.stringify(stats));
        assert.ok(stats.seconds > 0, JSON.stringify(stats));
      });
    }
  }
});

test("null_pool_is_no_pool", async () => {
  // `pool: null` (as `pool: cond ? await createKernelPool(...) : null` gives it) runs as no pool.
  assertSame(await run({ end: 60, pool: null }), await run({ end: 60 }), "pool null");
});

test("small_calls_stay_local", async () => {
  const mesh = stripMesh(10);
  const expected = await run({ mesh });
  assert.ok(expected.cells < 64, `${expected.cells} cells`);
  await withPool({ workers: 2 }, async (pool) => {
    const actual = await run({ mesh, pool });
    assertSame(actual, expected, "below minPoints");
    const stats = pool.stats();
    assert.equal(stats.pooled, 0, JSON.stringify(stats));
    assert.ok(stats.local > 0, JSON.stringify(stats));
    assert.equal(stats.local, stats.calls, JSON.stringify(stats));
  });
});

test("pool_reports_worker_error", async () => {
  const pool = await createKernelPool({
    workers: 2,
    spawn: nodeSpawn({ fault: "advance" }),
    chunk: 1,
    minPoints: 1,
    stallSeconds: 5,
  });
  try {
    const sim = await createSimulation({
      ...(await modules()),
      scene: lobuleScene({}, TAGS),
      study: await sptStudy(600, [0, 600]),
      pool,
    });
    const started = performance.now();
    assert.throws(() => sim.step(), /kernel worker [12] of 2 failed: an injected fault/);
    const seconds = (performance.now() - started) / 1000;
    assert.ok(seconds < 5, `${seconds} s`);
    assert.throws(() => sim.step(), /the simulation is unusable/);
    sim.free();
    await assert.rejects(
      createSimulation({
        ...(await modules()),
        scene: lobuleScene({}, TAGS),
        study: await sptStudy(30, [0, 30]),
        pool,
      }),
      /the kernel pool is broken/,
    );
  } finally {
    pool.terminate();
  }
});

test("pool_reports_a_stalled_worker", async () => {
  // Workers whose kernel never returns: no error reaches the pool, only its stall timeout. The
  // timeout bounds the setup of the workers too, which took over 1 s on a loaded machine: 5 s,
  // as `pool_reports_worker_error`.
  const pool = await createKernelPool({
    workers: 2,
    spawn: nodeSpawn({ fault: "hang" }),
    chunk: 1,
    minPoints: 1,
    stallSeconds: 5,
  });
  try {
    const sim = await createSimulation({
      ...(await modules()),
      scene: lobuleScene({}, TAGS),
      study: await sptStudy(600, [0, 600]),
      pool,
    });
    const started = performance.now();
    assert.throws(() => sim.step(), /the kernel pool made no progress within 5 s/);
    const seconds = (performance.now() - started) / 1000;
    assert.ok(seconds >= 5 && seconds < 8, `${seconds} s`);
    sim.free();
    await assert.rejects(
      createSimulation({
        ...(await modules()),
        scene: lobuleScene({}, TAGS),
        study: await sptStudy(30, [0, 30]),
        pool,
      }),
      /the kernel pool is broken/,
    );
    const stats = pool.stats();
    assert.equal(stats.calls, stats.pooled + stats.local, JSON.stringify(stats));
  } finally {
    // The stuck threads end as well: else this test file would not exit.
    pool.terminate();
  }
});

test("pool_holds_one_simulation", async () => {
  await withPool({ workers: 1, minPoints: 1 }, async (pool) => {
    const options = async () => ({
      ...(await modules()),
      scene: lobuleScene({}, TAGS),
      study: await sptStudy(30, [0, 30]),
      mesh: stripMesh(10),
      pool,
    });
    const first = await createSimulation(await options());
    await assert.rejects(createSimulation(await options()), /the kernel pool holds a simulation/);
    first.free();
    const second = await createSimulation(await options());
    while (second.step() !== null);
    second.free();
    assert.ok(pool.stats().pooled > 0, JSON.stringify(pool.stats()));
  });
});

test("pool_grows_for_a_larger_simulation", async () => {
  // rings 2 (about 110 000 cells) for one split step: what matters is that the pool's buffer
  // grows past the cells of the small scene, not the length of the run.
  const large = { params: { rings: 2 }, end: 30 };
  const expectedSmall = await run({ mesh: stripMesh(10) });
  const expectedLarge = await run(large);
  await withPool({ workers: 3, minPoints: 1 }, async (pool) => {
    assertSame(await run({ mesh: stripMesh(10), pool }), expectedSmall, "the small scene");
    const pooled = pool.stats().pooled;
    assert.ok(pooled > 0, JSON.stringify(pool.stats()));
    assertSame(await run({ ...large, pool }), expectedLarge, "rings 2 after it");
    assert.ok(pool.stats().pooled > pooled, JSON.stringify(pool.stats()));
  });
});
