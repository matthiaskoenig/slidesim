// The lobule demo in headless Chromium (Playwright): the bundle of scripts/wasm/bundle.sh served
// statically (without the headers of cross-origin isolation, as GitHub Pages serves it: the
// demo's service worker coi.js adds them), runs through the page on the kernel pool and on one
// thread, and their results against the same run in Node.

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createReadStream, rmSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, normalize, sep } from "node:path";
import { after, before, test } from "node:test";

import { chromium } from "playwright";

import { createSimulation } from "../slidesim.mjs";
import { ROOT, bits, modules } from "./artifacts.mjs";

const TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".xml": "application/xml",
};

let server;
let browser;
let origin;

/** Serves the files of `dir` (GET only, no listings). */
function serve(dir) {
  return createServer((request, response) => {
    const path = decodeURIComponent(new URL(request.url, "http://localhost").pathname);
    let file = normalize(join(dir, path));
    if (!file.startsWith(dir + sep) && file !== dir) {
      response.writeHead(403).end();
      return;
    }
    try {
      if (statSync(file).isDirectory()) file = join(file, "index.html");
      statSync(file);
    } catch {
      response.writeHead(404).end();
      return;
    }
    response.writeHead(200, { "content-type": TYPES[extname(file)] ?? "application/octet-stream" });
    createReadStream(file).pipe(response);
  });
}

before(async () => {
  const dir = join(ROOT, "target/tmp/wasm-js/browser/lobule");
  rmSync(dir, { recursive: true, force: true });
  execFileSync(join(ROOT, "scripts/wasm/bundle.sh"), [dir], { stdio: "pipe" });
  server = serve(dir);
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  origin = `http://127.0.0.1:${server.address().port}`;
  browser = await chromium.launch({ headless: true });
});

after(async () => {
  await browser?.close();
  await new Promise((resolve) => (server ? server.close(resolve) : resolve()));
});

/** The number of distinct colours of the opaque pixels of the canvas. */
const canvasColours = () =>
  new Promise((resolve) => {
    const canvas = document.getElementById("field");
    const data = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
    const colours = new Set();
    for (let k = 0; k < data.length; k += 4) {
      if (data[k + 3] === 255) colours.add((data[k] << 16) | (data[k + 1] << 8) | data[k + 2]);
    }
    resolve(colours.size);
  });

/** The run of `inputs` (the scene and the study of a page) in Node, on one thread. */
const nodeRuns = new Map();
function nodeRun(inputs) {
  const key = JSON.stringify(inputs);
  if (!nodeRuns.has(key)) {
    nodeRuns.set(
      key,
      (async () => {
        const sim = await createSimulation({ ...(await modules()), ...inputs });
        while (sim.step() !== null);
        const l2 = sim.summary().fields.S.l2_norm.at(-1);
        let squares = 0;
        for (const v of sim.field("S")) squares += v * v;
        const time = sim.time;
        sim.free();
        return { time, l2, squares };
      })(),
    );
  }
  return nodeRuns.get(key);
}

/**
 * A new page of the demo at `index.html?<query>`, once its Start button is enabled (the isolation
 * settled, after the reload of the service worker's first visit). `errors` collects the console
 * errors, the page errors and the failed responses; `loads()` counts the documents the page
 * loaded; `workers` the URLs of every worker it started and `live` those still running (the
 * nested kernel workers too). `options` are those of the page's context. The page closes when
 * the test `t` ends, also when it fails, so that no kernel worker outlives it. `prepare(page)`
 * runs before the page loads.
 */
async function openDemo(t, query, options = {}, prepare = async () => {}) {
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 }, ...options });
  t.after(() => page.close());
  await prepare(page);
  const errors = [];
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(message.text());
  });
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("response", (response) => {
    if (response.status() >= 400) errors.push(`${response.status()} ${response.url()}`);
  });
  let loads = 0;
  page.on("framenavigated", (frame) => {
    if (frame === page.mainFrame()) loads += 1;
  });
  const workers = [];
  const live = new Set();
  page.on("worker", (worker) => {
    workers.push(new URL(worker.url()).pathname);
    live.add(worker);
    worker.on("close", () => live.delete(worker));
  });
  await page.goto(`${origin}/index.html?${query}`);
  await page.waitForSelector("#start:enabled", { timeout: 60_000 });
  return { page, errors, loads: () => loads, workers, live };
}

/** Runs the demo for `minutes` and gives `window.lobuleDemo` at its end. */
async function runDemo(page, minutes) {
  await page.fill("#minutes", String(minutes));
  await page.click("#start");
  await page.waitForFunction(
    () => window.lobuleDemo.done || !document.getElementById("error").hidden,
    null,
    { timeout: 200_000, polling: 250 },
  );
  assert.equal(await page.isHidden("#error"), true, await page.textContent("#error"));
  assert.equal(await page.textContent("#time"), `t = ${minutes * 60} s`);
  assert.match(
    await page.textContent("#status"),
    new RegExp(`^Done: ${minutes} min simulated in [\\d.]+ s\\.$`),
  );
  assert.match(
    await page.textContent("#phases"),
    /^cells [\d.e-]+ s, transport [\d.e-]+ s, total [\d.e-]+ s$/,
  );
  return page.evaluate(() => window.lobuleDemo);
}

/** The page's L2 norm of S and sum of squares against Node's, bit for bit. */
async function assertSameAsNode(demo, label) {
  const node = await nodeRun(demo.inputs);
  assert.equal(demo.frame.time, node.time);
  assert.equal(
    bits([demo.frame.l2]),
    bits([node.l2]),
    `${label}: L2 norm of S, page ${demo.frame.l2}, Node ${node.l2}`,
  );
  assert.equal(bits([demo.frame.squares]), bits([node.squares]));
  console.log(`${label}: page and Node L2 norm of S at ${node.time} s ${node.l2} (bits ${bits([node.l2])})`);
}

/** The workers of `urls` by file name: `{"worker.mjs": 1, "kernel-worker.mjs": 2}`. */
function count(urls) {
  const counts = {};
  for (const url of urls) {
    const name = url.slice(url.lastIndexOf("/") + 1);
    counts[name] = (counts[name] ?? 0) + 1;
  }
  return counts;
}

test("lobule_demo_runs_in_chromium", { timeout: 240_000 }, async (t) => {
  const { page, errors } = await openDemo(t, "workers=2");
  const demo = await runDemo(page, 10);
  assert.equal(demo.frame.time, 600);
  // Drawing settles on the next animation frame.
  await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => resolve())));
  const colours = await page.evaluate(canvasColours);
  assert.ok(colours > 50, `the canvas has ${colours} colours`);
  await page.selectOption("#show", "cell:protein");
  await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => resolve())));
  const cellColours = await page.evaluate(canvasColours);
  assert.ok(cellColours > 20, `the canvas of protein has ${cellColours} colours`);
  // Every total in one format: at most 3 significant digits, grouped in threes.
  for (const value of await page.locator("#totals dd").allTextContents()) {
    assert.match(value, /^-?\d{1,3}(\u202f\d{3})*(\.\d+)?( mM·µm²| µm²\/s)?$/, value);
    assert.ok(value.replace(/\D/g, "").replace(/^0+/, "").replace(/0+$/, "").length <= 4, value);
  }
  // The same run in Node: the L2 norm of S (slidesim's) and the sum of the squares of its nodal
  // values (the page's arithmetic) bit for bit.
  await assertSameAsNode(demo, "lobule demo");
  assert.deepEqual(errors, [], "no console errors");
});

test("demo_uses_the_pool_when_isolated", { timeout: 240_000 }, async (t) => {
  const { page, errors, loads, workers } = await openDemo(t, "workers=3");
  assert.ok(loads() <= 2, `${loads()} loads: at most one reload`);
  assert.equal(await page.evaluate(() => crossOriginIsolated), true);
  assert.equal(await page.textContent("#mode"), "4 cores");
  assert.equal(await page.inputValue("#cores"), "4");
  // A count being typed (here out of range) leaves the mode at the last valid one.
  await page.fill("#cores", "0");
  assert.equal(await page.textContent("#mode"), "4 cores");
  await page.fill("#cores", "4");
  const demo = await runDemo(page, 5);
  assert.equal(await page.textContent("#mode"), "4 cores");
  assert.deepEqual(demo.mode, { cores: 4, workers: 3, reason: null });
  assert.ok(demo.stats.pooled > 0, `pool stats ${JSON.stringify(demo.stats)}`);
  assert.equal(demo.stats.calls, demo.stats.pooled + demo.stats.local);
  assert.deepEqual(count(workers), { "worker.mjs": 1, "kernel-worker.mjs": 3 });
  await assertSameAsNode(demo, "lobule demo on 3 kernel workers");
  assert.ok(loads() <= 2, `${loads()} loads: at most one reload`);
  assert.deepEqual(errors, [], "no console errors");
});

test("demo_runs_single_threaded_without_isolation", { timeout: 240_000 }, async (t) => {
  const { page, errors, loads, workers } = await openDemo(t, "coi=0");
  assert.equal(await page.evaluate(() => crossOriginIsolated), false);
  assert.equal(await page.textContent("#mode"), "1 core: page not cross-origin isolated");
  assert.equal(await page.isDisabled("#cores"), true);
  const demo = await runDemo(page, 5);
  assert.equal(await page.textContent("#mode"), "1 core: page not cross-origin isolated");
  assert.deepEqual(demo.mode, { cores: 1, workers: 0, reason: "page not cross-origin isolated" });
  assert.equal(demo.stats, null);
  assert.deepEqual(count(workers), { "worker.mjs": 1 });
  await assertSameAsNode(demo, "lobule demo on one thread");
  assert.equal(loads(), 1, "no reload");
  assert.deepEqual(errors, [], "no console errors");
});

test("demo_settles_without_service_worker", { timeout: 60_000 }, async (t) => {
  // A browser without service workers (or one which refuses the registration): the page settles
  // on one thread without a reload.
  const { page, errors, loads } = await openDemo(t, "workers=2", { serviceWorkers: "block" });
  assert.equal(await page.evaluate(() => crossOriginIsolated), false);
  assert.equal(await page.textContent("#mode"), "1 core: page not cross-origin isolated");
  assert.equal(await page.textContent("#status"), "Ready.");
  await page.waitForTimeout(500);
  assert.equal(loads(), 1, "no reload");
  assert.deepEqual(errors, [], "no console errors");
});

test("demo_settles_when_the_service_worker_fails", { timeout: 60_000 }, async (t) => {
  // A service worker whose install fails: the page settles on one core at once, without a reload
  // or a wait, and its next load in the session does not try again.
  const started = Date.now();
  const { page, errors, loads } = await openDemo(t, "workers=2", {}, (page) =>
    page.context().route("**/coi.js", (route) =>
      route.fulfill({
        contentType: "text/javascript",
        body: 'self.addEventListener("install", (e) => e.waitUntil(Promise.reject(new Error("no"))));',
      }),
    ),
  );
  assert.ok(Date.now() - started < 5_000, `settled after ${Date.now() - started} ms`);
  assert.equal(loads(), 1, "no reload");
  assert.equal(await page.textContent("#mode"), "1 core: page not cross-origin isolated");
  assert.equal(await page.evaluate(() => sessionStorage.length), 1, "the guard is set");
  const again = Date.now();
  await page.reload();
  await page.waitForSelector("#start:enabled");
  assert.ok(Date.now() - again < 5_000, `settled again after ${Date.now() - again} ms`);
  assert.equal(await page.evaluate(() => crossOriginIsolated), false);
  assert.equal(await page.textContent("#mode"), "1 core: page not cross-origin isolated");
  assert.equal(loads(), 2, "only the test's reload");
  assert.deepEqual(errors, [], "no console errors");
});

test("demo_falls_back_when_the_pool_does_not_start", { timeout: 120_000 }, async (t) => {
  // Isolated, but the kernel workers cannot load: the run goes on one core and says why.
  const { page, errors } = await openDemo(t, "workers=2");
  let requests = 0;
  await page.context().route("**/kernel-worker.mjs", (route) => {
    requests += 1;
    return route.fulfill({ status: 404 });
  });
  const warnings = [];
  page.on("console", (message) => {
    if (message.type() === "warning") warnings.push(message.text());
  });
  assert.equal(await page.evaluate(() => crossOriginIsolated), true);
  const demo = await runDemo(page, 2);
  assert.equal(await page.textContent("#mode"), "1 core: the kernel workers did not start");
  assert.equal(demo.mode.cores, 1);
  assert.equal(demo.stats, null);
  assert.equal(warnings.length, 1, warnings.join("\n"));
  assert.match(warnings[0], /^lobule demo: the kernel workers did not start: kernel worker/);
  await assertSameAsNode(demo, "lobule demo after the pool failed");
  // The failure is remembered for 2 workers: the next run does not start them again.
  const seen = requests;
  assert.ok(seen >= 1 && seen <= 2, `${seen} requests of kernel-worker.mjs`);
  await runDemo(page, 1);
  assert.equal(await page.textContent("#mode"), "1 core: the kernel workers did not start");
  assert.equal(requests, seen, "no second start");
  for (const error of errors) assert.match(error, /kernel-worker\.mjs/);
});

test("demo_falls_back_when_the_pool_cannot_attach", { timeout: 120_000 }, async (t) => {
  // The kernel workers start but refuse the simulation's kernel (as a worker which cannot receive
  // the Module would): the run is created again without the pool, on one core, and says why.
  const { page, errors } = await openDemo(t, "workers=2");
  let requests = 0;
  await page.context().route("**/kernel-worker.mjs", (route) => {
    requests += 1;
    return route.fulfill({
      contentType: "text/javascript",
      body:
        'self.onmessage = ({ data }) => self.postMessage(data.type === "setup" ? ' +
        '{ type: "ready" } : { type: "error", message: "the attach is refused (test)" });',
    });
  });
  const warnings = [];
  page.on("console", (message) => {
    if (message.type() === "warning") warnings.push(message.text());
  });
  const demo = await runDemo(page, 2);
  assert.equal(await page.textContent("#mode"), "1 core: the kernel workers failed");
  assert.equal(demo.mode.cores, 1);
  assert.equal(demo.stats, null);
  assert.equal(warnings.length, 1, warnings.join("\n"));
  assert.match(warnings[0], /^lobule demo: the kernel workers failed: .*the attach is refused \(test\)/);
  await assertSameAsNode(demo, "lobule demo after the attach failed");
  // Remembered for 2 workers: the next run does not start them again.
  assert.equal(requests, 2);
  await runDemo(page, 1);
  assert.equal(await page.textContent("#mode"), "1 core: the kernel workers failed");
  assert.equal(requests, 2, "no second start");
  assert.deepEqual(errors, [], "no console errors");
});

test("stop_while_loading_cancels_the_run", { timeout: 120_000 }, async (t) => {
  const { page, errors, workers, live } = await openDemo(t, "workers=2");
  // slidesim.wasm arrives only when the test lets it: the run is still loading. The service
  // worker fetches it, so the route is the context's.
  let release;
  const released = new Promise((resolve) => (release = resolve));
  let fetched;
  const wasmFetched = new Promise((resolve) => (fetched = resolve));
  await page.context().route("**/slidesim.wasm", async (route) => {
    await released;
    await route.continue();
    fetched();
  });
  await page.click("#start");
  await page.waitForFunction(() => document.getElementById("status").textContent.startsWith("Loading"));
  assert.equal(await page.isEnabled("#stop"), true);
  await page.click("#stop");
  assert.equal(await page.textContent("#status"), "Stopped while loading slidesim.");
  assert.equal(await page.isEnabled("#start"), true);
  assert.equal(await page.isEnabled("#stop"), false);
  assert.equal(await page.isHidden("#progress"), true);
  assert.equal(await page.isEnabled("#minutes"), true);
  assert.equal(await page.isEnabled("#cores"), true);
  // The load finishes: the stopped run starts no worker.
  release();
  await wasmFetched;
  await page.waitForTimeout(500);
  assert.deepEqual(workers, []);
  assert.equal(await page.textContent("#status"), "Stopped while loading slidesim.");
  assert.equal(await page.isHidden("#time"), true, "no time before a frame");
  // A new run starts and draws, on the simulation worker and its 2 kernel workers.
  await page.fill("#minutes", "1");
  await page.click("#start");
  await page.waitForFunction(() => window.lobuleDemo.done, null, { timeout: 100_000 });
  assert.equal(await page.textContent("#time"), "t = 60 s");
  assert.deepEqual(count(workers), { "worker.mjs": 1, "kernel-worker.mjs": 2 });
  // Stopped while running, the simulation worker ends and its kernel workers with it.
  await page.fill("#minutes", "240");
  await page.click("#start");
  await page.waitForFunction(
    () => window.lobuleDemo.frame?.index >= 1 && window.lobuleDemo.stats?.pooled > 0,
    null,
    { timeout: 100_000 },
  );
  assert.equal(live.size, 3, "the simulation worker and 2 kernel workers run");
  await page.click("#stop");
  assert.match(await page.textContent("#status"), /^Stopped at t = \d+ s\.$/);
  const deadline = Date.now() + 10_000;
  while (live.size > 0 && Date.now() < deadline) await page.waitForTimeout(100);
  assert.equal(live.size, 0, `${live.size} workers still run after the stop`);
  assert.deepEqual(count(workers), { "worker.mjs": 1, "kernel-worker.mjs": 2 });
  assert.deepEqual(errors, []);
});
