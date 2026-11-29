# Viewer v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A WebGPU viewer (`viewer/`) that shows slidesim results on the mesh over time. It reads
from a result/1 store or from a live simulation in the browser, with the slide pyramid
underneath.

**Architecture:** Source interfaces (`ZarrSource`, `LiveSource`, `SlideSource`) feed a WebGPU
renderer of layer passes (slide tiles, mesh values, edges, tags, probe) inside a Vue 3 shell. A
small `scene/1` contract field ties a scene to its slide's frame. The lobule demo page becomes the
viewer in live mode.

**Tech Stack:** TypeScript 5.9, Vue 3.5, Vite 8, vue-tsc, vitest, Playwright, eslint
(typescript-eslint, eslint-plugin-vue), prettier, `zarrita` (pinned), WebGPU (WGSL). Rust contracts
crate for the scene field.

**Spec:** `docs/superpowers/specs/2026-11-29-slidesim-viewer-v1-design.md`

## Global Constraints

- The versions of sbmlsim-web (`~/git/sbmlsim-web/package.json`): vue 3.5.x, vite 8.x,
  typescript 5.9.x, vue-tsc 3.x, vitest 5.x, @playwright/test 1.65.x, eslint 10 with
  typescript-eslint 8.x and eslint-plugin-vue, prettier 3.x. `wasm/js` moves to the same
  TypeScript. Exact versions pinned in the lock.
- Units um, s, mM; the result/1 names of `docs/contracts.md`, unchanged except for the `slide`
  field of Task 1.
- WebGPU only, with an "unsupported" message elsewhere. Vertices relative to the scene centre in
  f32.
- No backwards compatibility: the lobule demo page is replaced, not kept beside the viewer.
- Light and dark themes come from tokens. Layouts hold from 390 px wide with no horizontal scroll.
  There are no console errors in any end-to-end test.
- Local runs: at most 10 CPUs (`taskset -c <cpus> nice -n 10`, the cpus each dispatch names), no
  process outliving its launcher (`scripts/lib/proc.sh`).
- Conventional commits, no attribution lines, no em dash, no hand-edited CHANGELOG or generated
  files (`cargo run -p contracts --example write-schemas` regenerates the schemas).
- Branch `feat/viewer-v1` from the head of `feat/browser-multicore`. The PR targets
  `feat/browser-multicore` and is never merged by an agent.

## Review Focus

1. A store that is still being written (`written` < length): the slider ends at `written`, a
   refresh extends it, and no NaN row is ever drawn (Task 2 test
   `zarr_source_reads_a_partial_store`, Task 4 e2e `partial_store_slider_ends_at_written`).
2. A slide whose level-0 pixel size does not match `scene.slide.um_per_px`, or a result without
   `slide` given `?slide=`: a clear message, and no misaligned drawing (Task 5 test
   `slide_mismatch_is_refused`).
3. A lost WebGPU device (tab in the background, driver reset): the view recovers without a reload
   (Task 3 test `device_loss_recovers`, which uses `device.destroy()`).
4. Fast scrubbing over many times of a remote store: requests are cancelled or bounded, and the
   drawn frame is always the one the slider shows (Task 4 test `scrub_draws_the_last_requested`).
5. A live run stopped mid-step, then started again: the old frames go, the pool is reused, and no
   worker leaks (Task 6 e2e `live_stop_and_restart`).

---

### Task 1: The slide frame in the contracts

**Files:**
- Modify: `crates/contracts/src/scene.rs`, `crates/contracts/src/result.rs`, the simulation's
  result writer (`crates/simulation/src/result.rs`), `schemas/` (regenerated), `docs/contracts.md`,
  the slide scenes under `testdata/studies/slide_fields/` (each gets its `slide`)

**Interfaces:**
- Produces: `scene/1` optional `slide: { name: string, um_per_px: number }` (`um_per_px` > 0,
  finite). It is copied verbatim into the result/1 root attrs as `slide`.

- [ ] Step 1: tests:
  - `slide_field_round_trips`: serde plus the schema, for a scene with and without it.
  - `invalid_slide_is_refused`: `um_per_px` of 0, negative or NaN.
  - `result_carries_the_slide`: a short `slidesim run` of a slide scene writes the attrs.
  Run them and expect failures.
- [ ] Step 2: implement it, and regenerate the schemas.
- [ ] Step 3: the three slide scenes get their slide name and level-0 pixel size. The pixel size
  comes from their provenance or the polygons README: write down where it came from, and the
  pixel-centre convention, in `docs/contracts.md`.
- [ ] Step 4: run `cargo nextest run -p contracts -p simulation -p slidesim`, fmt and clippy.
  Expect them to pass.
- [ ] Step 5: commit `feat(contracts)!: scene/1 and result/1 name the slide whose frame they use`.

### Task 2: The viewer package and the result source

**Files:**
- Create: `viewer/` (package.json, tsconfig, vite.config.ts, eslint and prettier config,
  `src/source/{types.ts,zarr.ts}`, `scripts/fixture-result.ts`, `test/zarr-source.test.ts`)
- Modify: `wasm/js/package.json` (TypeScript 5.9), `scripts/check.sh` (viewer lint, typecheck,
  test), `.github/workflows/ci.yml` (the viewer's fast checks), `docs/development.md`

**Interfaces:**
- Produces:
  - `interface ResultSource { meta: ResultMeta; mesh: Mesh; times: Float64Array;
    written(): number; field(id: string, t: number, signal?: AbortSignal): Promise<Float64Array>;
    cells(name: string, t: number, signal?: AbortSignal): Promise<Float64Array>;
    on(event: "change", fn: () => void): () => void; refresh(): Promise<void> }`.
  - `Mesh` is `{ vertices: Float64Array /* V*2 */, triangles: Uint32Array /* N*3 */, element:
    BigUint64Array | Uint32Array, tags: Record<string, { dim: 1 | 2, data: Uint32Array }> }`.
  - `openZarrResult(url: string): Promise<ResultSource>`.
  - `writeFixtureResult(dir, { vertices, triangles, times, written })` is test-only.

- [ ] Step 1: scaffold the package with the pinned versions, and get `npm run lint`,
  `npm run typecheck` and `npm test` running on an empty test.
- [ ] Step 2: tests:
  - `zarr_source_reads_the_mesh_and_times`;
  - `zarr_source_reads_one_time_of_one_field` (it fetches exactly one chunk, checked by counting
    requests through a fetch wrapper);
  - `zarr_source_reads_a_partial_store` (`written` 2 of 4; reading t = 3 rejects);
  - `zarr_source_matches_slidesim_run`, which is skipped without `target/release/slidesim`. It
    runs the default lobule for 3 outputs, and the arrays are bitwise equal to the store read with
    zarrita directly.
  Run them and expect failures.
- [ ] Step 3: implement `types.ts` and `zarr.ts`. Serve the fixtures over a local HTTP server in
  the tests, the way the viewer reads them.
- [ ] Step 4: bump `wasm/js` to TypeScript 5.9 and run its typecheck. Add the viewer to
  `scripts/check.sh` and its fast checks to CI. Run everything and expect it to pass.
- [ ] Step 5: commit `feat(viewer): the package, and the source of result/1 stores`.

### Task 3: The WebGPU renderer

**Files:**
- Create: `viewer/src/gpu/{device.ts,view.ts,colormap.ts,mesh-pass.ts,line-pass.ts,shaders/*.wgsl}`,
  `viewer/test/{view.test.ts,colormap.test.ts}`, `viewer/e2e/render.spec.ts`,
  `viewer/playwright.config.ts`

**Interfaces:**
- Consumes: `Mesh`, `ResultSource`.
- Produces:
  - `createRenderer(canvas): Promise<Renderer>`.
  - `Renderer`: `setMesh(mesh)`, `setValues(kind: "nodal" | "element", values: Float64Array)`,
    `setColormap(name, [lo, hi])`, `setOpacity(x)`, `setEdges(on)`, `setTags(names)`,
    `view: View` (`fit()`, `zoomAt(px, factor)`, `panBy(dx, dy)`, `toUm(px)`), `draw()`,
    `on("lost" | "restored")`.
  - `colormaps: Record<"viridis" | "cividis" | "magma" | "diverging" | "grey", Uint8Array>`.

- [ ] Step 1: unit tests:
  - `view_round_trips` (px to um and back, under zoom and pan, at device-pixel ratios 1 and 2);
  - `fit_frames_the_mesh`;
  - `colormap_tables_are_256_rgba`, plus their end colours against the reference values.
  Then the e2e tests in Chromium with WebGPU on SwiftShader (try `--enable-unsafe-webgpu
  --use-webgpu-adapter=swiftshader` and record what works on the runner):
  - `renders_a_nodal_field`: a fixture with a linear field, where the left edge pixel is the
    low colour and the right edge pixel is the high colour, within the tolerance of one table
    step;
  - `renders_cell_values_flat`;
  - `edges_and_tags_draw`;
  - `device_loss_recovers`.
  Run them and expect failures.
- [ ] Step 2: implement the device, the view (vertices relative to the scene centre), the
  colormap texture, the mesh pass (P1 interpolation in the fragment shader) and the line passes.
- [ ] Step 3: run `npm test`, then `npx playwright test` under the CPU cap. Expect them to pass.
  If SwiftShader WebGPU fails on the GitHub runner, the e2e tests run only in `scripts/check.sh`,
  and the report says so.
- [ ] Step 4: commit `feat(viewer): the WebGPU renderer of mesh values, edges and tags`.

### Task 4: The shell - time, legend, probe, time course

**Files:**
- Create: `viewer/src/ui/*.vue`, `viewer/src/App.vue`, `viewer/src/main.ts`,
  `viewer/src/element.ts` (the `<slidesim-viewer>` custom element), `viewer/src/theme.css`,
  `viewer/index.html`, `viewer/e2e/shell.spec.ts`

**Interfaces:**
- Consumes: `ResultSource` and `Renderer`.
- Produces: the app reads the URL parameters `?result=<url>` and `?slide=<url>`. `<slidesim-viewer
  result="..." slide="...">` takes the same as attributes.

- [ ] Step 1: e2e tests:
  - `open_draws_and_scrub_changes`: the fixture opens, the field draws, and moving the slider
    changes the pixels and the time text, with units;
  - `play_advances_and_stops_at_the_end`;
  - `range_modes`: auto per time, auto over all, and fixed values entered;
  - `probe_reads_the_data`: hovering a known vertex shows its stored value to 1e-6 relative;
  - `pinned_point_plots_its_time_course`: the plot has one point per written time, with values
    equal to the store's;
  - `partial_store_slider_ends_at_written`;
  - `scrub_draws_the_last_requested`: rapid slider moves with delayed responses end showing the
    last slider time;
  - `layout_at_390_px` (no horizontal scroll, controls reachable) and `dark_mode_tokens`;
  - no console errors in any of them.
  Run them and expect failures.
- [ ] Step 2: implement the shell. Plain Vue reactivity is enough. Bounded concurrency (4) with
  AbortController for loads.
- [ ] Step 3: run the e2e tests, then review the screenshots by eye at 1280 and 390 px, light and
  dark. Fix anything that looks off: alignment, clipping, blurry text, banding.
- [ ] Step 4: commit `feat(viewer): time bar, legend, probe and time course`.

### Task 5: The slide layer

**Files:**
- Create: `viewer/src/source/slide.ts`, `viewer/src/gpu/slide-pass.ts`,
  `viewer/scripts/fixture-slide.ts`, `viewer/test/slide-source.test.ts`, `viewer/e2e/slide.spec.ts`

**Interfaces:**
- Consumes: the result/1 attr `slide` (Task 1), `Renderer`.
- Produces:
  - `openSlide(url): Promise<SlideSource>`.
  - `SlideSource`: `levels: { um_per_px: number, shape: [rows, cols] }[]`, `channels`, `rgb`,
    `tile(level, row, col, signal?)`.
  - `Renderer.setSlide(source | null)` and `setSlideDisplay({ brightness, contrast, opacity })`.

- [ ] Step 1: tests.
  - Unit:
    - `reads_ome_zarr_04_bioformats2raw` (Zarr v2, blosc, series 0, a label-image series
      ignored, t and z of size 1 dropped);
    - `reads_ome_zarr_05` (Zarr v3, zstd);
    - `level_choice_follows_the_screen` (the finest level not finer than the screen pixel);
    - `slide_mismatch_is_refused` (level-0 pixel size against `slide.um_per_px`, and `?slide=` on
      a result without `slide`).
  - e2e:
    - `slide_under_mesh_aligned`: synthetic marks at known micrometres lie under the mesh vertices
      at those micrometres, within one screen pixel;
    - `no_seams_between_tiles`: pixel rows across tile borders equal the source pixels;
    - `only_visible_tiles_load` (request count).
  Run them and expect failures.
- [ ] Step 2: implement the reader for both layouts, the tile cache (an LRU bounded by bytes), and
  the slide pass with the display controls. Register the blosc and zstd codecs with zarrita.
- [ ] Step 3: run the tests and expect them to pass. Do a by-eye check with a synthetic slide at
  1280 px.
- [ ] Step 4: write down the local real-slide check (a static server with CORS, `?slide=`) in
  `docs/viewer.md`.
- [ ] Step 5: commit `feat(viewer): the slide pyramid under the mesh, OME-Zarr 0.4 and 0.5`.

### Task 6: Live mode, and the lobule demo becomes the viewer

**Files:**
- Create: `viewer/src/source/live.ts`, `viewer/src/ui/LivePanel.vue`, `viewer/e2e/live.spec.ts`
- Modify: `docs/demo/lobule/*` (now the viewer's live page; the old Canvas2D drawing is removed),
  `scripts/wasm/bundle.sh`, `wasm/js/test/browser.test.mjs` (its tests move to the viewer's e2e
  or follow the new page)

**Interfaces:**
- Consumes: the demo worker (`worker.mjs`, which already posts mesh, frames and stats) and the
  kernel pool and isolation of the browser multi-core plan.
- Produces:
  - `createLiveSource(worker): ResultSource`, where `written()` grows with the frames and
    `refresh` is a no-op.
  - The live panel holds the lobule parameters, start and stop, and the mode and cores.

- [ ] Step 1: e2e tests:
  - `live_run_fills_the_time_bar` (5 min, `?workers=2`; the L2 norm of S at the last frame is
    bitwise equal to the Node run, as today's test checks);
  - `live_stop_and_restart`;
  - `live_page_without_isolation_runs_single_threaded`.
  Also `stop_while_loading_cancels_the_run` carried over.
  Run them and expect failures.
- [ ] Step 2: implement it. The worker keeps its protocol. The bundle builds the viewer
  (`npm run build`) and places it with the wasm artifacts.
- [ ] Step 3: run `npm test --prefix wasm/js`, the viewer e2e tests and the bundle build. Expect
  them to pass. Review the live page by eye at 1280 and 390 px while a run streams in, checking for
  layout jumps.
- [ ] Step 4: commit `feat(demo)!: the lobule demo is the viewer in live mode`.

### Task 7: The site, docs, and the PR

**Files:**
- Modify: `.github/workflows/docs.yml` (a job that builds the native slidesim against the native
  deps cache of `ci.yml` and runs the example; the viewer page with the example store),
  `docs/viewer.md` (new), `docs/demo.md`, `docs/index.md` (the milestone row), `zensical.toml`, a
  viewer study file `testdata/studies/lobules/viewer_example.study.json` (the default lobule, 30
  min, outputs every minute)

- [ ] Step 1: add the example study and the docs job. Run the job's commands locally, CPU-capped,
  and check that the store opens in the viewer.
- [ ] Step 2: `docs/viewer.md` covers what the viewer shows, the URL parameters, the custom
  element, slides (formats and alignment) and browser support.
- [ ] Step 3: run `uvx --from zensical==0.1.3 zensical build --clean --strict` and `bash
  scripts/check.sh` (CPU-capped). Expect both to pass.
- [ ] Step 4: commit `docs: viewer v1`. Push `feat/viewer-v1` and open the PR against
  `feat/browser-multicore` with gh-axi, including screenshots (light and dark, 1280 and 390 px) and
  the test evidence, with no attribution lines. Do not merge.
