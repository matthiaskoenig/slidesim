# Voxel Viewer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A WebGPU viewer of the voxel engine's `result/3` stores that streams the OME-Zarr pyramids brick by brick
into a fixed GPU atlas, so frames and memory do not depend on the voxel count, with slices, volume, time, panels,
tubes, probe and totals (PR 1), then iso-surfaces, pressure lines, flow lines, arrows and cutaway (PR 2).

**Architecture:** A second app of the `viewer/` package in `viewer/voxel/`, importing the grid-independent modules
of `viewer/src/` (device, colormaps, orbit, tubes, LRU, legends, plots). Chunks are read with zarrita (`getChunk`,
which range-reads sharded stores) in a worker pool, decoded to float32 64^3 bricks, uploaded into one r32float 3D
texture atlas with a page table per (store, field, time, level); slice and volume shaders sample the finest
resident brick and fall back to coarser levels; a per-frame scheduler requests the wanted bricks coarsest first,
nearest first, within the budgets.

**Tech Stack:** TypeScript 5.9, Vue 3.5 (custom elements), Vite 8, zarrita 0.7.7 (+ numcodecs zstd), WebGPU (WGSL),
vitest 5, Playwright 1.65 (SwiftShader e2e, real-GPU perf); the voxel engine (Rust) for PR 2's properties.

**Spec:** `docs/superpowers/specs/2026-12-09-voxel-viewer-design.md`

## Global Constraints

- WebGPU only; where it is missing the page says so with today's `WebGPUUnavailableError` text (src/gpu/device.ts).
- Reads `result/3` only (root attributes `slidesim.contract === 'result/3'`); fields `fields/<name>` (t,z,y,x),
  properties `properties/<name>` (z,y,x), OME-Zarr 0.5 multiscales, float32, NaN fill, 64^3 chunks, possibly
  sharded (4 chunks per axis), `bytes` + zstd; all-NaN chunks absent; an image level may be absent at a time.
- Budgets (defaults, settable): GPU atlas 1 GiB (r32float, 64^3 bricks, 1024 slots); host chunk cache 2 GiB.
- Gates (local `perf` project, real GPU): first picture 1 s; frame while turning 16 ms with 4 panels at any store
  size; new time coarse 100 ms, finest held level within 1 s (local); slice move 50 ms coarse, finest within
  500 ms; GPU memory at most the atlas budget plus 128 MiB; host memory at most the cache budget plus 512 MiB;
  iso-surface change 200 ms; flow lines from 256 seeds 200 ms.
- A frame never awaits a fetch or a decode; requests no longer wanted are cancelled.
- Colours map a stated range: default over all output times from the coarsest level written at every time; pin,
  current time, linear or log (log by default when the range spans more than three decades); the legend states
  range and scale; the probe reads the decoded float32 value and states the level drawn.
- Several stores in one viewer, every cache keyed by store, field, level, time; panels of different grids say they
  cannot be synchronized.
- Today's viewer (`viewer/src`, its pages, tests and gates) behaves exactly as before; the voxel app imports its
  modules, never copies them.
- Repo rules: no em dash, no attribution lines, comments and docs in plain English, prettier and eslint clean,
  `vue-tsc` clean, tests registered where the repo requires.

## Review Focus

1. A store whose image is absent at the shown time or level (`voxel.images`): the panel draws the coarser level
   or says the image is not written at that time, never an error or a black panel (Task 4 test
   `an_image_absent_at_a_time_draws_its_coarser_level_or_says_so`).
2. A store with NaN regions (outside the tissue, all-NaN chunks absent): NaN draws as transparent / background,
   absent chunks are requested once only (Task 2 test `an_absent_chunk_is_requested_once`).
3. Atlas full while the view wants more bricks: the scheduler keeps the coarser parents, evicts the least recently
   drawn, and the frame stays within 16 ms (Task 3 test `a_full_atlas_evicts_the_least_recently_drawn`).
4. A store opened from a local folder whose files change or vanish (a run still writing): a failed read marks the
   brick failed with a note, never an unhandled rejection (Task 1 test `a_missing_file_is_a_failed_brick`).
5. Two stores with different grids in two panels: they open, draw, and say they cannot share slices (Task 6 test
   `panels_of_two_grids_are_not_synchronized`).

---

## PR 1: the streaming viewer

### Task 1: Store access: meta, HTTP and local folder, the test fixture

**Files:**
- Create: `viewer/voxel/store/meta.ts`, `viewer/voxel/store/folder-store.ts`, `viewer/voxel/store/open.ts`,
  `viewer/scripts/fixture-voxel.ts`, `viewer/test/voxel-store.test.ts`

**Interfaces:**
- Produces:
  - `interface VoxelGrid { minUm: [number, number, number]; voxelUm: number; dims: [number, number, number] }`
    (dims x, y, z as the root attributes give them).
  - `interface VoxelImage { name: string; kind: 'field' | 'property'; levels: VoxelLevel[]; units?: string }`,
    `interface VoxelLevel { level: number; shape: number[]; chunk: number[]; scaleUm: number;
    ranges: ([number, number] | null)[] }` (one range per time for fields, one for properties).
  - `interface VoxelMeta { href: string; grid: VoxelGrid; times: number[]; fields: VoxelImage[];
    properties: VoxelImage[]; mriLevel: number | null }`.
  - `interface VoxelStore { meta: VoxelMeta; chunk(image: string, level: number, time: number | null,
    coords: [number, number, number], signal?: AbortSignal): Promise<Float32Array | 'absent'>;
    vessels(): Promise<Vessels | undefined>; totals(): Promise<Total[]>; vesselValues(field: string,
    time: number): Promise<Float32Array | undefined> }` (`Vessels`, `Total` from `viewer/src/source/types.ts`).
  - `openVoxelStore(source: string | FileSystemDirectoryHandle, options?: { fetch?: typeof fetch }):
    Promise<VoxelStore>`; refuses anything but `result/3` with a message naming what it found.
  - `class FolderStore` (zarrita `Readable`): `get(key, opts)` and `getRange(key, range, opts)` over a
    `FileSystemDirectoryHandle` (directories per path segment, `File.slice` for ranges).
  - `fixtureVoxel(dir: string, spec: VoxelFixture): Promise<void>` in `scripts/fixture-voxel.ts`: a small
    `result/3` store, Zarr v3, zstd, unsharded 64^3 chunks (zarrita writes them), root attributes as the engine
    writes, fields with `levels` levels, values from `value(level, t, x, y, z)`, chunks skipped where
    `chunk(level, t, cx, cy, cz)` is false (absent), properties, `vessels/` and `totals/` as the engine writes
    them (read `crates/voxel/src/store/` for the exact names).

- [ ] **Step 1: Write the failing tests** in `test/voxel-store.test.ts` (served by `scripts/serve.ts` as the other
  source tests do): `the_meta_of_a_store_reads_its_grid_times_images_and_ranges`;
  `a_chunk_reads_the_values_the_fixture_wrote` (every voxel of one chunk at levels 0 and 1, exact);
  `an_absent_chunk_reads_absent`; `a_store_of_another_contract_is_refused_naming_it` (a `result/2` root);
  `a_missing_file_is_a_failed_brick` (the served file removed after open: `chunk` rejects with an Error naming
  the key, the caller can catch it); `the_real_bile_store_opens` (skipped unless
  `/datam2/workspaces/slidesim-bile-runs/bile-200um/result.zarr` exists: 4 fields, 181 times, levels 0..3,
  one level-1 chunk of `ged` at 600 s reads finite values).
- [ ] **Step 2: Run** `npm test --prefix viewer -- voxel-store`; expect FAIL (modules missing).
- [ ] **Step 3: Implement** meta (from the root `zarr.json` attributes and each image's multiscales), open (zarrita
  `FetchStore` for URLs, `FolderStore` for handles; arrays opened lazily per image and level), chunk (`getChunk`,
  float32, `undefined` -> `'absent'`).
- [ ] **Step 4: Run**; expect PASS. `npm run typecheck --prefix viewer`, `npm run lint --prefix viewer`.
- [ ] **Step 5: Commit** `feat(viewer): read the voxel engine's stores over HTTP and from a local folder`.

### Task 2: Bricks: decoding workers, the request scheduler, the wanted sets

**Files:**
- Create: `viewer/voxel/bricks/key.ts`, `viewer/voxel/bricks/decode.worker.ts`, `viewer/voxel/bricks/pool.ts`,
  `viewer/voxel/bricks/scheduler.ts`, `viewer/voxel/bricks/want.ts`, `viewer/test/voxel-bricks.test.ts`

**Interfaces:**
- Consumes: `VoxelStore`, `VoxelMeta` (Task 1).
- Produces:
  - `interface BrickKey { store: number; image: string; level: number; time: number; x: number; y: number;
    z: number }`, `brickId(k: BrickKey): string`.
  - `class DecodePool { constructor(size: number); load(store: VoxelStore, k: BrickKey, signal: AbortSignal):
    Promise<Float32Array | 'absent'> }` (workers run the store's `chunk`; transfers the buffer; size default
    `min(4, navigator.hardwareConcurrency - 1)`).
  - `levelFor(scaleUmPerPixel: number, meta: VoxelMeta, image: string, time: number): number` (the finest level
    whose voxel is at least one pixel, among the levels held at that time).
  - `wantedForSlice(plane: { axis: 0 | 1 | 2; positionUm: number; viewBoxUm: [number, number, number, number];
    umPerPixel: number }, meta, image, time): BrickKey[]` and `wantedForVolume(view: { eye: Vec3;
    viewProj: Float32Array; heightPx: number }, meta, image, time, maxBricks: number): BrickKey[]`; both return
    the coarsest level's bricks first, then each finer level's, nearest the view centre first, every finer brick
    only where its parent is wanted.
  - `class BrickScheduler { constructor(pool: DecodePool, options: { maxInFlight: number; onBrick: (k, data:
    Float32Array | 'absent') => void; onFailed: (k, error: Error) => void }); want(keys: BrickKey[]): void;
    cancelAll(): void; readonly absent: Set<string> }` (`want` replaces the wanted set: in-flight requests not in
    it are aborted; absent and resident bricks, reported by the caller through `resident(id)`, are not requested).

- [ ] **Step 1: Write the failing tests** (pure logic in Node; the pool with a fake store):
  `the_level_for_a_scale_is_the_finest_at_least_one_pixel` (table: 0.5, 1, 1.9, 2, 8 um/px on a 1 um grid with 4
  levels -> 0, 0, 0, 1, 3); `a_level_absent_at_a_time_is_skipped_for_the_coarser`;
  `the_slice_wants_its_coarsest_bricks_first_then_finer_nearest_first`;
  `a_finer_brick_is_wanted_only_under_a_wanted_parent`; `an_absent_chunk_is_requested_once`;
  `a_brick_no_longer_wanted_is_aborted`; `at_most_max_in_flight_requests_run`.
- [ ] **Step 2: Run** `npm test --prefix viewer -- voxel-bricks`; expect FAIL.
- [ ] **Step 3: Implement**; the worker imports zarrita and the store module (Vite `?worker`), the main thread never
  decodes.
- [ ] **Step 4: Run**; expect PASS; typecheck, lint.
- [ ] **Step 5: Commit** `feat(viewer): bricks of the voxel stores decoded in workers, wanted coarsest first`.

### Task 3: The GPU atlas and page tables

**Files:**
- Create: `viewer/voxel/gpu/atlas.ts`, `viewer/voxel/gpu/shaders/atlas.wgsl` (the sampling functions every pass
  includes), `viewer/e2e/harness/voxel-atlas.html`, `viewer/e2e/harness/voxel-atlas.ts`,
  `viewer/e2e/voxel-atlas.spec.ts`, `viewer/test/voxel-atlas.test.ts`

**Interfaces:**
- Produces:
  - `class Atlas { constructor(device: GPUDevice, budgetBytes: number); readonly slots: number;
    upload(k: BrickKey, data: Float32Array): void; has(id: string): boolean; touch(id: string, frame: number):
    void; table(store: number, image: string, time: number): PageTable; destroy(): void }`: one r32float 3D
    texture of `slotsPerAxis^3` slots of 64^3 (1 GiB -> 1024 slots, 8 x 8 x 16), LRU over slots by last frame
    drawn (`viewer/src/gpu/lru.ts`); a brick evicted clears its page entry.
  - `interface PageTable { buffer: GPUBuffer; levels: { offset: number; dims: [number, number, number] }[] }`:
    per level a dense grid of u32 entries (slot index, `0xFFFFFFFF` not resident, `0xFFFFFFFE` absent).
  - WGSL in `atlas.wgsl`: `fn sampleVoxel(pUm: vec3f) -> vec2f` (value, level drawn; NaN where no level holds
    data; trilinear within a brick by `textureLoad`, nearest at brick borders) walking from the finest wanted
    level to coarser ones through the page table.

- [ ] **Step 1: Write the failing tests:** unit: `slots_of_a_budget` (1 GiB -> 1024, 256 MiB -> 256);
  `a_full_atlas_evicts_the_least_recently_drawn`. e2e (SwiftShader): `an_uploaded_brick_samples_its_values`
  (a compute pass samples every voxel centre of an uploaded brick: equal to the data exactly);
  `a_missing_fine_brick_samples_its_parent_and_states_the_level`; `an_absent_brick_samples_nan`.
- [ ] **Step 2: Run** `npm test --prefix viewer -- voxel-atlas` and `npx playwright test e2e/voxel-atlas.spec.ts`
  (in viewer/); expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run**; expect PASS; typecheck, lint.
- [ ] **Step 5: Commit** `feat(viewer): the voxel bricks in one GPU atlas with page tables per level`.

### Task 4: Slices

**Files:**
- Create: `viewer/voxel/gpu/slice-pass.ts`, `viewer/voxel/gpu/shaders/slice.wgsl`,
  `viewer/e2e/harness/voxel-slice.{html,ts}`, `viewer/e2e/voxel-slice.spec.ts`

**Interfaces:**
- Consumes: `Atlas`, `PageTable`, `sampleVoxel` (Task 3); colormaps (`viewer/src/gpu/colormap.ts`).
- Produces: `class SlicePass { constructor(device, atlas, format); draw(pass: GPURenderPassEncoder, frame:
  SliceFrame): void; readValue(px: [number, number]): Promise<{ value: number; level: number }> }`,
  `interface SliceFrame { table: PageTable; axis: 0 | 1 | 2; positionUm: number; viewProj: Float32Array;
  range: [number, number]; log: boolean; colormap: ColormapName; nanColour: [number, number, number, number] }`;
  draws one plane in 3D (or full screen in the 2D view) by sampling the atlas.

- [ ] **Step 1: Write the failing e2e tests** (SwiftShader, fixture store): `a_level_0_slice_equals_the_stored_values`
  (render into an r32float target in value mode: every pixel centre at a voxel centre equals the stored value
  exactly); `a_coarse_slice_equals_the_stored_coarse_values`; `nan_draws_as_the_background`;
  `an_image_absent_at_a_time_draws_its_coarser_level_or_says_so`; `a_log_range_maps_decades_evenly`.
- [ ] **Step 2: Run**; expect FAIL. **Step 3: Implement.** **Step 4: Run**; expect PASS; typecheck, lint.
- [ ] **Step 5: Commit** `feat(viewer): slices of the voxel stores drawn from the atlas`.

### Task 5: The volume

**Files:**
- Create: `viewer/voxel/gpu/volume-pass.ts`, `viewer/voxel/gpu/shaders/volume.wgsl`,
  `viewer/e2e/harness/voxel-volume.{html,ts}`, `viewer/e2e/voxel-volume.spec.ts`

**Interfaces:**
- Consumes: Task 3; `viewer/src/gpu3d/orbit.ts` (`Orbit`, `viewMatrix`, `projMatrix`, `eye`).
- Produces: `class VolumePass { constructor(device, atlas, format); draw(pass, frame: VolumeFrame): void }`,
  `interface VolumeFrame { table: PageTable; grid: VoxelGrid; orbit: Orbit; aspect: number; range; log;
  colormap; opacity: number; mode: 'composite' | 'mip'; clip?: { min: Vec3; max: Vec3 }; moving: boolean }`;
  ray marching at a step of the sampled level's voxel; empty-space skipping from the bricks' value ranges (a
  brick whose range lies below the transfer function's first non-zero opacity is skipped); `moving` halves the
  sample count.

- [ ] **Step 1: Write the failing e2e tests:** `a_constant_field_composites_to_the_analytic_opacity` (a slab of
  constant value seen face on: alpha `1 - (1 - a)^n` within 1/255); `mip_shows_the_largest_value_on_each_ray`;
  `nan_regions_are_transparent`; `a_clip_box_hides_what_lies_outside`.
- [ ] **Step 2: Run**; expect FAIL. **Step 3: Implement.** **Step 4: Run**; expect PASS; typecheck, lint.
- [ ] **Step 5: Commit** `feat(viewer): the volume of the voxel stores, ray marched through the atlas`.

### Task 6: The app: panels, stores, time, ranges, legend, probe, tubes, totals, URL

**Files:**
- Create: `viewer/voxel/main.ts`, `viewer/voxel/element.ts`, `viewer/voxel/ui/VoxelApp.vue`,
  `viewer/voxel/ui/VoxelPanel.vue`, `viewer/voxel/ui/state.ts` (view state, URL), `viewer/voxel/ui/ranges.ts`,
  `viewer/voxel/render/frame.ts` (one frame of all panels: wants, uploads, draws), `viewer/voxel.html`,
  `viewer/test/voxel-ui.test.ts`, `viewer/e2e/voxel-app.spec.ts`
- Modify: `viewer/vite.config.ts` (second input `slidesim-voxel-viewer: 'voxel/main.ts'`),
  `viewer/tsconfig.json` (include `voxel/**`), `viewer/src/source/zarr.ts:268` (the refusal of `result/3` links to
  the voxel viewer page)

**Interfaces:**
- Consumes: Tasks 1-5; `viewer/src/gpu/device.ts` (`shareDevice`, `releaseDevice`), `viewer/src/gpu3d/tubes.ts`
  (`tubeSet`, `TubePass`, `VesselState`), `viewer/src/ui/ColorLegend.vue` and `viewer/src/ui/TotalsPlot.vue` (if
  their props take plain ranges and totals; else a thin adapter in `voxel/ui/`).
- Produces: `<slidesim-voxel-viewer src="url[,url...]">`; view state `{ stores: string[]; panels: { store:
  number; image: string; view: 'volume' | 'slices' | 'slice2d'; range: RangeChoice; colormap: ColormapName }[];
  time: number; orbit: Orbit; slices: [number, number, number] }` in the URL (`?v=` JSON, compact);
  `defaultRange(meta, image): { range: [number, number]; log: boolean }` per the Global Constraints; a local folder
  opens through a button (`showDirectoryPicker`).

- [ ] **Step 1: Write the failing tests:** unit: `the_default_range_is_over_all_times_from_the_coarsest_full_level`;
  `log_is_the_default_past_three_decades`; `the_url_state_round_trips`. e2e (fixture stores):
  `the_viewer_shows_a_store_in_volume_and_slices`; `four_panels_share_time_camera_and_slices`;
  `panels_of_two_grids_are_not_synchronized`; `the_probe_reads_the_stored_value_and_its_level`;
  `the_tubes_colour_by_the_lumen_concentration`; `the_totals_plot_shows_the_excreted_amount`;
  `playback_advances_the_time_and_prefetches_the_next`; `today_s_viewer_refuses_result_3_with_a_link`.
- [ ] **Step 2: Run**; expect FAIL. **Step 3: Implement.** Light and dark themes as today's viewer
  (`viewer/src/theme.css`). Screenshots at 1280 and 390 px, light and dark, checked by eye.
- [ ] **Step 4: Run** the whole `npm test`, `npm run e2e`, typecheck, lint (in viewer/); expect PASS.
- [ ] **Step 5: Commit** `feat(viewer): the voxel viewer: panels, time, ranges, probe, tubes and totals`.

### Task 7: Timing gates, docs page, CI

**Files:**
- Create: `viewer/e2e/voxel.perf.ts`, `docs/viewer/voxel/index.html`
- Modify: `docs/viewer.md` (the voxel viewer: opening a store from a URL or a folder, the layers, the budgets),
  `scripts/viewer/bundle.sh` (a `voxel` page with a `result/3` store), `.github/workflows/docs.yml` (generate the
  small bile store: set 10 bile study at 1000 um with `slidesim run`, bundle it with the page),
  `viewer/e2e/site.spec.ts` (the voxel page opens), `docs/methods/voxel/store.md` ("Reading the pyramids": the
  viewer exists now)

- [ ] **Step 1: Write** `voxel.perf.ts` (real GPU, skipped without `SLIDESIM_VOXEL_STORE` /
  the bile store): every gate of the Global Constraints on the 200 um bile store, and on the 100 um store when
  `SLIDESIM_VOXEL_STORE_100` points at it (copy `/lustre/biologie/koenigmx/slidesim-t15/runs/bile/10-100um/result.zarr`
  from hu-hpc to `/datam2/workspaces/slidesim-bile-runs/bile-100um/` first, rsync of that directory only).
- [ ] **Step 2: Run** `npm run e2e:perf --prefix viewer -- voxel`; every gate PASS (a miss: fix the owning code,
  else stop and report the numbers).
- [ ] **Step 3: Docs page and CI:** the page, the bundle step, the site test; `scripts/check.sh` (full).
- [ ] **Step 4: Commit** `test(viewer): the voxel viewer's timing gates, its docs page and CI`; PR 1: whole-branch
  review, fix, PR, CI green, merge.

## PR 2: VTK-like layers

### Task 8: The engine writes velocities and the bile pressure

**Files:**
- Modify: `crates/voxel/src/run.rs` (`PROPERTIES` and the property writes near line 526),
  `crates/voxel/src/perfusion/cpu.rs` (`face_fluxes` is the source), `crates/voxel/tests/` (a new
  `properties.rs` or the existing store tests), `docs/methods/voxel/store.md`, `crates/contracts` if the summary
  lists properties

**Interfaces:**
- Produces: properties `velocity_x`, `velocity_y`, `velocity_z` (um/s, the Darcy flux at the voxel centre: the mean
  of the voxel's two faces' fluxes along the axis divided by the face area `h^2`; NaN outside the tissue) and, with
  bile, `pressure_bile`, `velocity_bile_x`, `velocity_bile_y`, `velocity_bile_z`; coarser levels averaged weighted
  by the tissue volume (three scalar properties, not one array with a component axis: the store's property writer
  and pyramid stay unchanged; the spec's `properties/velocity` with axes c,z,y,x is realized this way).

- [ ] **Step 1: Write the failing tests:** `a_uniform_channel_writes_its_analytic_velocity_at_every_level`;
  `the_bile_pressure_property_equals_the_bile_solution`; `a_store_without_bile_has_no_bile_properties`.
- [ ] **Step 2: Run** `env -u CARGO_TARGET_DIR cargo nextest run -p voxel --test <file>`; expect FAIL.
- [ ] **Step 3: Implement.** **Step 4: Run**; expect PASS; `scripts/check.sh --fast`.
- [ ] **Step 5: Commit** `feat(voxel): the stores hold the tissue's velocities and the bile's pressure`.

### Task 9: Pressure lines and iso-surfaces

**Files:**
- Create: `viewer/voxel/gpu/iso-pass.ts`, `viewer/voxel/gpu/shaders/marching-cubes.wgsl`,
  `viewer/e2e/voxel-iso.spec.ts`
- Modify: `viewer/voxel/gpu/shaders/slice.wgsl` (iso-lines of a second image on the slice),
  `viewer/voxel/ui/VoxelPanel.vue` (layer menu)

**Interfaces:**
- Produces: `class IsoPass { constructor(device, atlas, format); build(table, levels: number[], keys:
  BrickKey[]): void; draw(pass, frame) }` (marching cubes per resident brick in a compute shader, triangles in a
  fixed-size buffer per brick, indirect draw); slice frames gain `lines?: { table: PageTable; levels: number[] }`.

- [ ] **Step 1: Write the failing e2e tests:** `the_iso_surface_of_a_linear_field_is_its_plane` (vertices within
  1e-4 of the plane); `pressure_lines_on_a_slice_lie_on_the_level_set`; `an_iso_change_on_resident_bricks_takes_under_200_ms`
  (perf file).
- [ ] **Step 2: Run**; FAIL. **Step 3: Implement.** **Step 4: Run**; PASS.
- [ ] **Step 5: Commit** `feat(viewer): iso-surfaces and pressure lines on the voxel stores`.

### Task 10: Flow lines, arrows, cutaway and the flow toolbar

**Files:**
- Create: `viewer/voxel/gpu/flowlines.ts`, `viewer/voxel/gpu/shaders/flowlines.wgsl`,
  `viewer/voxel/gpu/arrows.ts`, `viewer/e2e/voxel-flow.spec.ts`
- Modify: `viewer/voxel/ui/VoxelPanel.vue` (flow toolbar: lines, arrows, pressure lines, seeds on the slice
  plane or around a picked point), `viewer/voxel/gpu/volume-pass.ts` (cutaway box from the toolbar),
  `docs/viewer.md`

**Interfaces:**
- Consumes: the velocity properties (Task 8) through the atlas as three images.
- Produces: `class FlowLines { trace(seeds: Float32Array, steps: number, stepUm: number): void; draw(pass, frame) }`
  (RK4 in a compute shader, lines drawn as polylines or tubes); arrows on a coarse level of the slice; a store
  without velocities turns the flow layers off with a note.

- [ ] **Step 1: Write the failing tests:** `a_uniform_channel_s_flow_lines_are_straight`;
  `arrows_equal_the_analytic_velocity`; `a_store_without_velocities_turns_flow_off_with_a_note`;
  perf `flow_lines_from_256_seeds_take_under_200_ms`.
- [ ] **Step 2: Run**; FAIL. **Step 3: Implement.** **Step 4: Run**; PASS; full `scripts/check.sh`.
- [ ] **Step 5: Commit** `feat(viewer): flow lines, arrows and cutaway on the voxel stores`; PR 2: review, fix,
  PR, CI green, merge.
