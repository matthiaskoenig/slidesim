# One Viewer for FEM and Voxel Results Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `<slidesim-viewer>` opens result/2 (FEM), result/3 (voxel) and live runs in one shell with the FEM viewer's interface (variables, Lines bar, side panel, probe, pins and courses, slice bar, play bar), lets FEM and voxel stores sit side by side for comparison, and the voxel page, its element and its URL grammar go.

**Architecture:** The shell (`viewer/src/ui/ResultViewer.vue`) talks to a `ResultSource` that is a `MeshSource` (result/2, live) or a `VoxelSource` (result/3), each with capabilities the interface shows or hides by. The mesh specifics (frames, locate, the boundary surface, the slide) move out of the shell into `mesh-shell.ts`; the voxel specifics (one `VoxelEngine` per page, its frame loop and playback plan, the panels' `PanelView`s) into `voxel-shell.ts`. Each panel draws through `MeshView`/`MeshView3d` or a new `VoxelView`; time, camera, slice, probe, pins and ranges are shared shell state in um. The voxel engine's store writer gains an optional per-voxel `tags` image.

**Tech Stack:** TypeScript 5.9, Vue 3.5 (custom elements), Vite 8, zarrita 0.7.7, WebGPU (WGSL), vitest, Playwright 1.65; Rust (contracts, voxel), zarrs, serde/schemars.

**Spec:** `docs/superpowers/specs/2026-12-11-viewer-one-design.md` (approved 2026-12-11). Read it, `docs/viewer.md`, `docs/methods/voxel/store.md`, and the plans `2026-12-09-voxel-viewer.md` and `2026-12-09-voxel-provenance.md` (the engine's gates and the record) before any task.

## PR boundaries

- **PR 1 (Tasks 1-4): one source interface, the shell opens a voxel store.** Sources, the voxel source, voxel panels in the 2D slice and the 3D volume and iso modes, playback, the voxel gates moved onto the shell. Useful alone: `?result=` of a result/3 store opens in the FEM viewer's shell; the voxel page still exists.
- **PR 2 (Tasks 5-8): the side panel and the probe.** Log for both kinds, the colour bars and range modes, the description `i`, the flow legend, totals and About for voxel stores, the probe on slices and in 3D.
- **PR 3 (Tasks 9-10): pins and courses** on voxel stores.
- **PR 4 (Tasks 11-15): the slice bar, the Lines bar, edges and tags.** The cutaway of the voxel grid, flat stores, pressure lines, flow, vessel trees, voxel edges, the Rust tags image and its outlines and filters.
- **PR 5 (Tasks 16-18): comparison.** Several stores, one time, one camera and slice, shared probe and pins, one plot per pin, linked ranges.
- **PR 6 (Tasks 19-20): the voxel page goes, the docs site moves.**
- **PR 7 (Task 21): new reference runs** and the docs' examples on them.

Each PR is green in CI on its own, branches from main after the previous one merges (or stacks on it while in review), and its description carries the perf gates' output on this machine's GPU (`npm run e2e:perf`, the gates named per task) and screenshots looked at. PR 4 also carries `SLIDESIM_REQUIRE_CUDA=1 cargo nextest run -p voxel -p contracts` from one free hu-gpu card.

## The parallel track

The lobule plan (`docs/superpowers/plans/2026-12-10-voxel-lobule.md`) overlaps here; whichever task lands second moves its part, no compatibility path:

- **Lobule Task 11** edits `viewer/voxel/ui/{VoxelApp.vue,VoxelPanel.vue}` and `render/engine.ts` so that a flat (one voxel thick) store opens in the slice view, with a flat fixture in `scripts/fixture-voxel.ts` and `e2e/voxel-slice.spec.ts a_flat_store_opens_in_the_slice_view`. Here Task 11 makes a flat store a 2D source of the shell and Task 19 deletes `VoxelApp`/`VoxelPanel`. Landed first there: Task 11 here moves its behaviour and its e2e assertion into `shell-voxel.spec.ts`. Landed first here: lobule Task 11 drops its `VoxelApp`/`VoxelPanel` edits and keeps the fixture and the harness test.
- **Lobule Task 11** writes `properties/held_tag` with an attribute `tags`. Task 14 here replaces it with the `tags` image (`portal_wall`, `central_wall`, `outer_cut` as bits). Landed first there: Task 14 moves the lobule run onto `Store::write_tags` and removes `properties/held_tag` and its info. Landed first here: lobule Task 11 calls `write_tags` instead (amend its step when it is executed).
- **Lobule Task 15** (`Store::create_in` over any zarrs storage) and Task 14 here both touch `crates/voxel/src/store/mod.rs`: `write_tags` goes through the same storage as every other image.
- **Lobule Task 16** has no viewer overlap.
- **Lobule Task 17 builds on this shell.** Its voxel panel is a `VoxelSource` (Task 1) over its worker store (`StoreLocation` gains a third member, a zarrita `AsyncReadable`, there); its "Both" is two sources in one `ResultViewer` (Task 16: `sources`, the union of times, a panel's time at or before); its live growth is `VoxelSource.written()` and `refresh()` (Task 1). It no longer touches `VoxelPanel.vue`. `EngineTotals.vue` and `SetupDifferences.vue` sit beside the shell's side panel.

## Rulings made for this plan

Each with its cost; the spec's **(call)**s are taken as written.

1. **One view for all panels.** The voxel viewer's per-panel view, axis and cut go: every panel follows the slice bar (axis, position, 2D/3D, mode, clip, side), as FEM panels do. Cost: no orthogonal slices of one image side by side, no volume beside slices; the voxel gates' four-panel scene runs in the 2D view and in the 3D volume mode (four volumes, heavier than today's one volume and three slices).
2. **The voxel modes of the slice bar.** 2D = the slice (`view=2d`); 3D `cutaway` = the faces of the kept box (`keptBox` of the grid's box, the plane, clip and side) coloured by the values, drawn by a new faces pass; `volume` = the ray-marched volume clipped to the kept box; `iso` = the iso-surfaces clipped likewise. Cost: a new pass and shader with its own turning gate.
3. **The FEM picture and camera for voxel slices.** Voxel slices take `Camera` (`src/gpu/view.ts`: centre um, CSS px per um) and `toPicture`/`pictureSign` (on z, y downwards). Cost: voxel z slices flip vertically against today; the voxel harness pixel tests follow.
4. **A voxel store opens as a 3D FEM result does:** the 2D slice at mid z, the first variable. The docs page sets `view=3d&mode=volume`. Cost: the volume-first default of the voxel viewer goes.
5. **Variable keys.** `fields/X` is `field:X`, `fields/cells.X` is `cells:X`, `mri` and `ct` are `imaging:mri`, `imaging:ct` (a new group "Imaging"), the properties `pressure` and `velocity_{x,y,z}` are `flow:*`, the other properties `property:*`. An FEM and a voxel run of one study share keys. Cost: a new `LayerOption.kind`.
6. **Voxel ranges from the metadata.** "Auto, this time" and "Auto, all times" both from `L*`, the finest level written at every written output time at which the image is written (`VoxelLevel.ranges`; a study may write an image at some times only, `voxel.images`, and a time the image is not written at has no range of it) (amended by V-PR1-a); the default mode "Auto, all times"; log by default where the sample says so (voxel), linear (FEM). Cost: values of finer levels written at a few times only clamp at the ends.
7. **Log for FEM too** (`setColormap(name, range, log)` in both mesh renderers, the slice gather and the 3D shaders). Cost: shader changes under the FEM gates, which rerun.
8. **The probe reads bricks on the host.** The value at the finest level written at the shown time, from a host cache of decoded bricks (64 MiB) filled by a decode pool of 2 workers owned by the voxel source; the engine's GPU probe (`VoxelEngine.probe`) goes. Cost: the value can come from a finer level than the colour shown (the readout names the level); two more workers.
9. **The course budget.** `COURSE_READS = 2048` chunk reads per course load: the finest level written at every time whose reads (written times x distinct bricks of the pins at that level, summed over the variables) fit, else the coarsest; the plot names the level. Cost: many pins and variables fall back to a coarser level.
10. **One playback.** The voxel `PlaybackClock` and the engine's playback plan drive the shell's play bar for both kinds; speeds 0.5, 1, 2, 5, 10 output times per second; FEM's defaults (2, loop on), kept in the session, not the URL. Cost: the voxel's loop-off default and `speed` in links go.
11. **Lines for voxels.** `plines=1` draws the iso-lines of the store's `pressure` (12 levels) on slices and cut faces; `arrows`, `aop` the velocity's arrows; `trees`, `vop` (global, FEM's) filter and fade the trees; per panel, in panel order with `;`: `flines` (flow lines, `1` or empty), `vstyle` (`tubes`, `lines`), `vcolour` (`lumen`, `tree`). Cost: iso-lines of images other than the pressure go.
12. **The tags image is a bitmask.** `tags/` multiscale group, bit k is `slidesim.tags[k]`, uint8 up to 8 tags, uint16 up to 16, more refused; coarse levels by OR; `ImageKind::Tags`; the viewer streams it into the atlas as float. Cost: at most 16 tags; outlines thicken at coarse levels.
13. **A flat voxel store is a 2D source** (one voxel along z): points `(x, y)`, read at the layer's middle; no 3D switch.
14. **Comparison limits.** At most 4 stores; store 0's dimension rules, a store of another dimension opens with a note and offers no variables; overlap = boxes intersecting with positive volume (area in 2D); a pin's curves per store solid, dashed, dotted, dash-dot.
15. **Linked ranges** by `link=` (variable names, comma separated), written by the switch in the colour bar.
16. **The engine's test hook** is `window.voxelEngine` (was `window.voxelViewer`), installed by the shell; the gates move the view through the element's attributes.
17. **Open folder opens either kind:** the FEM source reads through any zarrita `Readable` (`FolderStore` too). Cost: `zarr.ts`'s direct fetches go through the store.
18. **The perf gates run with `--workers=1`** (one benchmark at a time) on port 5198; the e2e specs with `--workers=2`.
19. **`VoxelSource.written()`** is every output time where the record of the run has ended (`provenance.run.ended_utc`); while the run goes on, the count of leading output times at which every image the record's study writes there (`voxel.images`) has a written level, and without a record of the study the leading times at which any image has one; `VoxelSource.complete()` is the record's end (a store without the record of its run: every time written), and the shell polls until it (amended by V-PR1-a: a study writes an image at some times only, which ranges alone cannot tell from a store still being written); `refresh()` reads the metadata again and emits `change`. A store being written and lobule Task 17's live runs grow through it.
20. **`viewer/voxel/` keeps the engine** (`render`, `store`, `bricks`, `gpu`, `ui/ranges.ts`, `ui/playback.ts`, `ui/run-record.ts`); its app (`VoxelApp.vue`, `VoxelPanel.vue`, `state.ts`, `element.ts`, `main.ts`, `voxel.html`) goes; `AboutRun.vue` becomes `src/ui/RunRecordDialog.vue`, the dialog `RunAbout.vue` opens for a voxel store's record (amended in Task 6, V6-a: a file of its own, its classes apart from the FEM disclosure's; `RunAbout` props `{ record, kind, title, slide? }`), `ImageInfo.vue` moves to `src/ui/`.

## Global Constraints

- Plain English in docs, comments, commits and PRs; never the em dash character; never any agent attribution (no Co-Authored-By, no "Generated with" lines) anywhere. Conventional commits.
- No backwards compatibility: the voxel page (`voxel.html`), `<slidesim-voxel-viewer>` and its URL grammar (`?store=`, `?v=`) go; every consumer moves (docs site, e2e, perf gates, the reference-run docs' links). No aliases.
- WebGPU for the voxel engine; the mesh renderers as they are (but log, Task 5).
- The e2e suites of both viewers keep passing in substance: every test of `e2e/voxel-app.spec.ts` moves to `e2e/shell-voxel.spec.ts` with the same behaviour asserted (renames listed in Task 19); the FEM specs (`shell`, `shell3d`, `render`, `render3d`, `flow`, `flow2d`, `iso`, `volume`, `vessels`, `vessels-shell`, `slide`, `info`, `info-live`, `live`, `site`) pass unchanged but where a task names the change.
- The FEM viewer loses nothing it has.
- Gates (local `perf` project, this machine's GPU via `e2e/gpu-browser.ts` `launchChromium`), bounds as in `e2e/voxel.perf.ts`: first picture 1000 ms; turning 16 ms a frame with 4 panels (warm-up p90 60 ms); new time coarse 100 ms, finest 1000 ms; slice move coarse 50 ms, finest 500 ms; iso change 200 ms; flow lines from 256 seeds 200 ms; playback at 2/s, 20 steps each within 10 % of its interval; at 10/s late frames over 25 ms at most one a step, none over 50 ms, step frame median 30 ms; a step of 118 000 tubes 80 ms; an idle frame 20 ms; atlas 256 MiB. The FEM gates (`view3d`, `slice`, `vessels`, `arrows`, `contours`, `live-slab`) hold as they are.
- Screenshots on the machine's GPU (`launchChromium`), at 1400 and 900 px wide, light and dark, looked at: aligned panels, no clipped labels, legends readable.
- Range modes `Auto, this time`, `Auto, all times`, `Fixed` (steady: `Auto`, `Fixed`), plus a `log` switch; the probe in um at the finest level available, naming it; courses say `Loading n of m times`.
- URL: `result=<url>,<url>,...`; `vars=S,1:ged` (store index, 0 left out); per-panel parameters in panel order; pins in um, every panel's; `budget` (MiB, default 256).
- e2e: `cd viewer && SLIDESIM_VIEWER_PORT=5198 npx playwright test <spec> --workers=2`; perf: `SLIDESIM_VIEWER_PORT=5198 SLIDESIM_VIEWER_NO_RUNS=1 npx playwright test --project=perf <file> --workers=1`.
- Unit tests `npm test --prefix viewer -- <file>`; `npm run typecheck --prefix viewer`, `npm run lint --prefix viewer` clean.
- Rust: `env -u CARGO_TARGET_DIR cargo nextest run -p voxel -p contracts`; schemas only via `cargo run -p contracts --example write-schemas`; never edit CHANGELOG.md or generated files by hand.
- Per task the focused tests and `scripts/check.sh --fast`; the full `scripts/check.sh` only before a PR.
- Workstation CPU budget: at most 10 CPUs (`taskset -c 0-9 nice -n 10`, cargo `-j 10`); before a heavy run a 1-min load below 16 and 12 GB available; stop dev servers when idle.
- `npm ci` in `viewer/`; never symlink `node_modules`. Temp files via `mktemp -d /datam2/tmp/agent.XXXXXXXX`.

## Review Focus

1. **A voxel store still being written** opened in the shell: only its written times are offered, the time bar grows on refresh, never a panel of a time with no level (Task 1 test `a_store_being_written_offers_only_its_written_times`).
2. **One store of `result=a,b` failing to open**: the other opens, the failed one is named, its variables are dropped with a note (Task 16 test `a_store_that_fails_to_open_leaves_the_others_and_says_which`).
3. **The pointer sweeping a 3D voxel view** over a large store: one pick in flight, the latest pointer position wins, no frame waits for a pick; the turning gate holds with the pointer moving (Task 8 tests `picks_run_one_at_a_time_and_the_last_wins`, perf `turning_with_the_pointer_moving_keeps_16_ms`).
4. **A pin inside one store's box and outside another's** (comparison): it is off in that store only, said in its probe row and course lane, the others read (Task 17 test `a_pin_outside_one_store_s_box_is_off_in_that_store_only`).
5. **Log on a range that starts at or below 0** (an FEM field of 0 at t = 0): the low end is the smallest positive value (voxel: the sample's bulk low), values below clamp to the first colour, never NaN colours (Task 5 test `log_on_a_range_from_0_starts_at_the_smallest_positive_value`).

---

## PR 1: one source interface, the shell opens a voxel store

### Task 1: The source interface and the voxel source

**Files:**
- Create: `viewer/src/source/open.ts`, `viewer/src/source/voxel.ts`, `viewer/test/open-result.test.ts`, `viewer/test/voxel-source.test.ts`
- Modify: `viewer/src/source/types.ts` (the union), `viewer/src/source/zarr.ts` (any `Readable`; the "open it in the voxel viewer" refusal goes), `viewer/src/source/live.ts`, `viewer/src/source/zarr-info.ts` (`totals` over their own time), every importer of `ResultSource` (`rg -l ResultSource viewer/src viewer/e2e viewer/test viewer/bench`), `viewer/src/App.vue` (opens through `openResult`; Open folder), `viewer/src/ui/types.ts` (`LayerOption.kind` gains `imaging`), `viewer/test/voxel-store.test.ts:406`
- Test: the two new files, `viewer/test/zarr-source.test.ts`, `viewer/test/live-source.test.ts`

**Interfaces:**
- Produces (`src/source/types.ts`):
  - `interface SourceCaps { edges: boolean; tags: boolean; flow: boolean; vessels: boolean; slide: boolean; levels: boolean }`
  - `interface SourceBase { readonly href: string; readonly title: string /* fileTitle of the study */; readonly dimension: 2 | 3; readonly box: Box3 /* 2D: z 0..0 */; readonly times: Float64Array; readonly caps: SourceCaps; layers(): LayerOption[]; written(): number; on(event: 'change', fn: () => void): () => void; refresh(): Promise<void>; totals?(signal?: AbortSignal): Promise<Totals>; record(signal?: AbortSignal): Promise<RunRecord | null> }`
  - `interface MeshSource extends SourceBase { readonly kind: 'store' | 'live'; ...today's members }` (today's `ResultSource` renamed, `run()` folded into `record()`).
  - `interface VoxelSource extends SourceBase { readonly kind: 'voxel'; readonly location: StoreLocation; readonly meta: VoxelMeta; readonly store: VoxelStore; imageOf(key: string): string; extent(key: string, t: number | 'all'): [number, number] | undefined; vessels(): Promise<Vessels | undefined> }`
  - `type ResultSource = MeshSource | VoxelSource`; `type StoreLocation = string | FileSystemDirectoryHandle`; `interface Totals { time: Float64Array; series: Total[] }`; `type RunRecord = { kind: 'fem'; info: RunInfo } | { kind: 'voxel'; provenance: Partial<Provenance>; inputUrl(path: string): string | undefined; input(path: string): Promise<Blob> }`.
- Produces: `openResult(location: StoreLocation, options?: { fetch?: typeof fetch }): Promise<ResultSource>` (reads the root `zarr.json` once: `version: 'result/2'` to `openZarrResult`, `slidesim.contract: 'result/3'` to `openVoxelSource`, else refuses naming what it found); `openVoxelSource(location: StoreLocation, options?): Promise<VoxelSource>`; `voxelLayers(meta: VoxelMeta): LayerOption[]` (ruling 5, in image order: fields, cells, imaging, flow, properties).
- Voxel `caps`: `{ edges: true, tags: meta.tags !== undefined, flow: has pressure and the three velocities, vessels: true where `vessels/` exists, slide: false, levels: true }`. `dimension` 2 for a flat store (Task 11 uses it), else 3. `written()` and `refresh()` as ruling 19. `extent(key, t)` from `L*` (ruling 6).

- [ ] **Step 1: Write the failing tests.** `open-result.test.ts` (stores of `scripts/fixture-result.ts` and `scripts/fixture-voxel.ts`, served by `scripts/serve.ts`): `a_result2_store_opens_as_a_mesh_source` (`kind === 'store'`, `dimension === 2`); `a_result3_store_opens_as_a_voxel_source` (`kind === 'voxel'`, `times` `[0, 60, 120]`); `another_version_is_refused_naming_it` (a root with `version: 'result/1'` rejects with `/result\/1/`); `a_result2_folder_opens_as_a_mesh_source` (a `FolderStore` over the fixture's directory, as `voxel-store.test.ts` makes one). `voxel-source.test.ts`: `the_images_of_a_voxel_store_are_grouped_as_the_fem_variables` (fixture images `ged`, `cells.ged`, `mri`, properties `pressure`, `velocity_x`, `velocity_y`, `velocity_z`, `zonation`: keys exactly `['field:ged', 'cells:ged', 'imaging:mri', 'flow:pressure', 'flow:velocity_x', 'flow:velocity_y', 'flow:velocity_z', 'property:zonation']`); `the_extents_come_from_the_finest_level_written_at_every_time` (fixture with level 0 at t 0 only: `extent('field:ged', 1)` equals level 1's recorded range at t 1, `extent(..., 'all')` the union of level 1's); `a_store_being_written_offers_only_its_written_times` (Review Focus 1: fixture with `ged` ranges `null` at t 2: `written() === 2`; the fixture then writes t 2, `refresh()` emits `change` once and `written() === 3`); `a_flat_store_is_two_dimensional` (dims `[16, 16, 1]`: `dimension === 2`).
- [ ] **Step 2: Run** `npm test --prefix viewer -- open-result voxel-source`; Expected: FAIL (modules missing).
- [ ] **Step 3: Implement** the union and move every consumer (no alias of the old name); `zarr.ts` on a `Readable` (`FetchStore` with `indexFetch` for URLs, `FolderStore` for handles); App's form gets an Open folder button (as the voxel page had it); `voxel-store.test.ts:406` asserts the refusal of `openZarrResult` without the voxel page's URL.
- [ ] **Step 4: Run** the new tests, `zarr-source`, `live-source`, `voxel-store`, typecheck, lint, and `e2e/shell.spec.ts`, `e2e/live.spec.ts` (`--workers=2`, port 5198); Expected: PASS.
- [ ] **Step 5: Commit** `refactor(viewer): one source interface for mesh and voxel results`.

### Task 2: Voxel panels in the shell

**Files:**
- Create: `viewer/src/ui/mesh-shell.ts`, `viewer/src/ui/voxel-shell.ts`, `viewer/src/ui/voxel-panel.ts`, `viewer/src/ui/VoxelView.vue`, `viewer/e2e/shell-voxel.spec.ts`
- Modify: `viewer/src/ui/ResultViewer.vue` (the mesh parts out into `mesh-shell.ts`; a panel renders `MeshView`/`MeshView3d` or `VoxelView` by its source's kind), `viewer/src/ui/panel.ts` (`PanelModel`), `viewer/voxel/render/engine.ts` (`PanelView.camera` replaces `zoom`; orientation per `pictureSign`), `viewer/voxel/gpu/plane.ts` (`orthoForCamera`), `viewer/src/App.vue` and `viewer/src/element.ts` (`budget`), `viewer/src/main.ts` (`budget` passed on), `viewer/src/ui/SliceBar.vue` (`modes`), `viewer/e2e/harness/voxel-slice.ts` and `e2e/voxel-slice.spec.ts` (the picture's orientation, ruling 3)
- Test: `viewer/e2e/shell-voxel.spec.ts`, `viewer/test/voxel-ui.test.ts`

**Interfaces:**
- Consumes: Task 1's `VoxelSource`, `voxelLayers`.
- Produces:
  - `interface PanelModel { key: string; store: number; colormap: ColormapName; rangeMode: RangeMode; fixed: [number, number]; log: boolean; range: [number, number]; rangeNote: string; probeValue: number | undefined; probeLevel?: number; courses: Record<string, CoursePoint[]>; courseProgress: [number, number] | undefined; scanning: boolean; drawn: string; drawnRange: string; drawnSlice: string; prefetch(times: number[]): void; stopAhead(): void; dispose(): void }` in `src/ui/types.ts`; today's mesh `Panel` conforms (`log` false until Task 5).
  - `createVoxelPanel(key: string, ctx: VoxelPanelContext): PanelModel` (`voxel-panel.ts`); `VoxelPanelContext { source: VoxelSource; t: Ref<number>; scales: Record<string, Scale>; sample(key: string): ValueSample | undefined }`; range by `resolveRange` over `source.extent`.
  - `useVoxelShell(source: VoxelSource, shared: ShellState): { engine: ShallowRef<VoxelEngine | undefined>; viewOf(p: PanelModel): PanelView; attach(id: number, canvas: HTMLCanvasElement): void; detach(id: number): void }` (`voxel-shell.ts`: one engine per page, created on the first voxel source with `budget` MiB; the frame loop; `onCoarseBrick` samples; installs `window.voxelEngine`); `useMeshShell(source: MeshSource, shared: ShellState)` (`mesh-shell.ts`: loader, locator, cell index, surface, slide, slice slots, flow, as the shell has them today).
  - `interface ShellState { t: Ref<number>; plane: Ref<SlicePlane | undefined>; view: Ref<View>; mode: Ref<Mode3d>; clip: Ref<boolean>; side: Ref<Side>; camera: CameraLink; orbit: OrbitLink | undefined; playing: Ref<boolean> }`.
  - `window.voxelEngine`: `{ ready, stats(), turn(deg), setTime(t), residentImages(), shownAt(t), readyAt(t), playback(), cutOf(i), drawnLog(i), isoShown(i), isoVertices(i), rangeOf(i), screenOf(i, p), clipOf(i) }` (today's hook less `state`, `setPanel`, `setSlice`, `probeAt`: the shell's attributes move those).
  - `PanelView.view`: `'slice' | 'volume' | 'iso'` from the shell (`view === '2d'` slice; 3D by `mode`); `SliceBar` prop `modes: readonly Mode3d[]` (a voxel source `['volume', 'iso']` until Task 11 adds `cutaway`; `mode=cutaway` on it falls back to the volume with `parseMode`'s note); `PanelView.axis` and `slicePos` from `plane`; `PanelView.camera?: Camera`; Fit view: `camera.fit()` in 2D, `orbit.reset()` in 3D, for voxel panels as for mesh ones.

- [ ] **Step 1: Write the failing tests** in `shell-voxel.spec.ts` (fixture of `voxel-app.spec.ts`, value `1 + level*1000 + t*100 + x + 3y + 7z`, grid 10 um; page `index.html?result=<url>`): `a_voxel_store_opens_on_its_slice_at_mid_height` (`data-drawn-slice` `z:40` for dims `[128, 64, 8]`; one canvas; the chip `ged` selected); `the_variables_of_a_voxel_store_are_chips_grouped_as_for_fem` (Add lists the groups Fields, Cell values, Imaging, Flow, Properties with the fixture's images); `the_viewer_shows_a_store_in_a_volume_panel` (`view=3d&mode=volume`: the canvas has non-background pixels, `voxelEngine.stats().resident > 0`); `panels_share_the_time` (`vars=ged,cells.ged`, the time bar to 60 s: both `data-drawn` end `@1`); `a_z_slice_is_drawn_as_the_fem_picture_with_y_down` (slice `z:45` at t 0, fitted, Fixed `[0, 1000]`: the pixel 2 px inside the picture's top-left corner has the colour of 29 (voxel (0, 0, 4)), that inside its bottom-left corner the colour of 218 (voxel (0, 63, 4)), each within one colormap step); `fit_view_fits_the_grid` (after a pan, Fit view: `data-cam` as at opening); `the_view_restores_from_the_url_alone` (`vars=ged,cells.ged&view=3d&mode=iso&cam=...&time=60`: reload shows the same `data-cam`, `data-drawn`). `voxel-ui.test.ts`: `a_voxel_panel_s_default_range_is_all_times_of_the_finest_level_written_everywhere`.
- [ ] **Step 2: Run** `cd viewer && SLIDESIM_VIEWER_PORT=5198 npx playwright test e2e/shell-voxel.spec.ts --workers=2`; Expected: FAIL.
- [ ] **Step 3: Implement.** The split leaves `ResultViewer.vue` the shared state and layout; `VoxelView.vue` emits `drawn` once `engine.ready` for its view at `t`, as `MeshView` reports `drawn`. The voxel slice harness asserts the new orientation (same values, rows flipped on z).
- [ ] **Step 4: Run** the spec, `voxel-slice.spec.ts`, `voxel-volume.spec.ts`, `shell.spec.ts`, `shell3d.spec.ts`, `render3d.spec.ts`, `vessels-shell.spec.ts`, `live.spec.ts`, unit tests; screenshots of the voxel fixture in 2D and 3D volume (`launchChromium`), looked at; Expected: PASS.
- [ ] **Step 5: Commit** `feat(viewer): the shell draws voxel stores through the voxel engine`.

### Task 3: One playback for both kinds

**Files:**
- Modify: `viewer/src/ui/ResultViewer.vue` (the step loop on `PlaybackClock`), `viewer/src/ui/voxel-shell.ts` (`engine.playback` plan: coarser levels, times ahead, the slowing note), `viewer/src/ui/TimeBar.vue` (`SPEEDS` 0.5, 1, 2, 5, 10; the note), `viewer/src/ui/session.ts` (`speed: number`, default 2), `viewer/voxel/ui/playback.ts` (stays; imported by the shell)
- Test: `viewer/e2e/shell-voxel.spec.ts`, `viewer/test/playback.test.ts`, `viewer/e2e/shell.spec.ts` (FEM playback)

**Interfaces:**
- Consumes: Task 2's `ShellState.playing`, `PanelModel.drawn`.
- Produces: `PanelModel.ready(t: number): boolean` (mesh: its frame of `t` drawn; voxel: `engine.ready` at the playing level); `TimeBar` prop `note: string` (the voxel plan's slowing note, else empty).

- [ ] **Step 1: Write the failing tests** (moved from `voxel-app.spec.ts`, same names and assertions on the shell): `playback_advances_the_time`, `playback_loops_to_the_first_time` (loop on), `playback_at_a_speed_steps_at_its_interval` (speed 5: steps 200 ms apart within 20 %), `a_store_too_slow_for_the_speed_slows_playback_and_says_so`, `playback_after_a_hidden_page_says_nothing_of_the_store`, `playback_holds_while_the_time_is_dragged`, `the_playback_note_moves_nothing`, `playback_never_stalls_where_flow_and_lines_fill_a_small_atlas` (with `plines=1&arrows=1` once Task 12 lands; until then on the volume), `play_keeps_the_picture_until_the_first_step`, `a_panel_added_while_playing_is_waited_for`, `the_time_bar_reads_as_it_shows`, `stepping_through_many_times_keeps_the_tables_bounded`, `a_fresh_view_opens_where_its_first_image_shows_the_most`, `a_store_opened_later_opens_where_its_image_shows_the_most`; `playback.test.ts`: `the_speeds_are_half_to_ten_times_a_second`. FEM: `shell.spec.ts` playback tests unchanged.
- [ ] **Step 2: Run** the spec; Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `shell-voxel.spec.ts`, `shell.spec.ts`, `shell3d.spec.ts`, `live.spec.ts`; Expected: PASS.
- [ ] **Step 5: Commit** `feat(viewer): one play bar for mesh and voxel panels`.

### Task 4: The voxel gates in the shell

**Files:**
- Modify: `viewer/e2e/voxel.perf.ts` (pages `index.html?result=<url>&budget=256&vars=ged,cells.ged,ged_bile,mri&...`; `window.voxelEngine`), `viewer/voxel/render/engine.ts` (where four volumes miss the turning bound: measured, then fixed in the engine), `docs/viewer.md` ("The reference runs": the gates' scenes)
- Test: `viewer/e2e/voxel.perf.ts`

**Interfaces:**
- Consumes: Tasks 2-3.
- Produces: the gates' scenes: **2D** `view=2d&slice=z:<mid>` (slice move, new time, playback 2/s and 10/s) and **3D** `view=3d&mode=volume` (first picture, turning, new time, playback 2/s); iso: `view=3d&mode=iso&vars=ged,cells.ged`.

- [ ] **Step 1: Write the failing gates** (same names, same bounds, the shell's pages): `the voxel viewer's gates on the bile run at 200 um` and `... at 100 um` (now in two scenes, each bound per scene); `playback_of_the_reference_runs_shows_every_time at <name>` (both scenes at 2/s, the 2D scene at 10/s); `playback_of_118_000_tubes_steps_within_a_frame` (`vars=ged&view=3d&mode=volume`, set 10 000: step 80 ms); `an_idle_iso_panel_on_its_default_values_keeps_the_frame` (20 ms); `flow_lines_from_256_seeds_take_under_200_ms` (harness, unchanged).
- [ ] **Step 2: Run** `cd viewer && SLIDESIM_VIEWER_PORT=5198 SLIDESIM_VIEWER_NO_RUNS=1 npx playwright test --project=perf e2e/voxel.perf.ts --workers=1`; Expected: FAIL (the page and the hook are new), then numbers.
- [ ] **Step 3: Implement** the page change; a missed bound is a regression of the shell or of four volumes: profile (`chrome-devtools-axi` performance trace) and fix it in the engine or the shell; never relax a bound.
- [ ] **Step 4: Run** `voxel.perf.ts` and the FEM gates `view3d.perf.ts`, `slice.perf.ts`, `vessels.perf.ts`, `arrows.perf.ts`, `contours.perf.ts`, `live-slab.perf.ts`; Expected: PASS on the GPU; then the full `scripts/check.sh`.
- [ ] **Step 5: Commit** `test(viewer): the voxel gates in the one shell`; PR 1: review, fix, PR with the gates' numbers and screenshots, CI green, merge.

## PR 2: the side panel and the probe

### Task 5: Log colours for both kinds

**Files:**
- Modify: `viewer/src/ui/ColorLegend.vue` (a `log` switch beside the range modes; log ticks), `viewer/src/ui/session.ts` (`Scale.log?: boolean`: undefined, the source's default), `viewer/src/ui/panel.ts` and `voxel-panel.ts` (`log`, `logLow`), `viewer/src/ui/range.ts` (`logRange`), `viewer/src/gpu/renderer.ts` (`normalise` in log), `viewer/src/gpu3d/renderer3d.ts`, `viewer/src/slice/gpu-slice.ts` and `slice.wgsl`, `viewer/src/gpu3d/shaders/{surface,volume,iso-draw}.wgsl`, `viewer/src/ui/ticks.ts`, `docs/viewer.md` ("What it shows": the range)
- Test: `viewer/test/range.test.ts`, `viewer/test/ticks.test.ts`, `viewer/e2e/shell.spec.ts`, `viewer/e2e/shell3d.spec.ts`, `viewer/e2e/shell-voxel.spec.ts`

**Interfaces:**
- Produces: `setColormap(name: ColormapName, range: readonly [number, number], log: boolean): void` on `Renderer` and `Renderer3d` (every caller moves); `logRange(range: [number, number], smallestPositive: number | undefined): [number, number]` (low = `max(range[0], smallestPositive)`, for a voxel `logLow(range, sample)`); normalised `t = ln(v / lo) / ln(hi / lo)`, clamped to [0, 1], `v <= lo` to 0.

- [ ] **Step 1: Write the failing tests:** `range.test.ts`: `log_on_a_range_from_0_starts_at_the_smallest_positive_value` (Review Focus 5: values `[0, 1e-3, 1, 10]`, range `[0, 10]`: `logRange` `[1e-3, 10]`; `normalise(0)` 0, `normalise(1)` 0.75 within 1e-12); `ticks.test.ts`: `log_ticks_are_the_decades_in_the_range` (`[1e-3, 10]`: `1e-3, 1e-2, 1e-1, 1, 10`). e2e FEM 2D and 3D: `the_log_switch_colours_decades_evenly` (the fixture field over `[1, 1000]`: the pixel at value 31.6 is the colormap's middle within 2/255 per channel; `data-drawn-range` unchanged, the legend says `log`); voxel: `a_range_that_turns_log_with_its_sample_is_log_from_the_first_picture`, `log_ticked_on_a_range_from_0_starts_at_the_bulk_s_low`, `a_field_whose_least_voxel_is_far_below_its_bulk_opens_on_a_linear_range` (moved from `voxel-app.spec.ts`).
- [ ] **Step 2: Run** the unit tests and the three specs; Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** them, `render.spec.ts`, `render3d.spec.ts`, `iso.spec.ts`, `volume.spec.ts`, and the FEM gates `view3d.perf.ts`, `slice.perf.ts`; Expected: PASS.
- [ ] **Step 5: Commit** `feat(viewer): a log colour scale for mesh and voxel panels`.

### Task 6: The side panel of a voxel store

**Files:**
- Create: `viewer/src/ui/ImageInfo.vue` (moved from `viewer/voxel/ui/ImageInfo.vue`)
- Modify: `viewer/src/ui/ResultViewer.vue` (the legends, totals and About for every source), `viewer/src/ui/ColorLegend.vue` (`info?: ImageInfo` opens `ImageInfo` from its `i`; else `hint` as today), `viewer/src/ui/RunAbout.vue` (takes `RunRecord`; the voxel part from `viewer/voxel/ui/AboutRun.vue`), `viewer/src/ui/TotalsPlot.vue` (`Totals` over its own time), `viewer/src/ui/FlowLegend.vue` (the voxel arrows' scale and the flow lines' speed range), `viewer/src/source/zarr-info.ts`, `docs/viewer.md`
- Delete: `viewer/voxel/ui/AboutRun.vue`, `viewer/voxel/ui/ImageInfo.vue` (`VoxelApp.vue` imports them from `src/ui` until Task 19)
- Test: `viewer/e2e/shell-voxel.spec.ts`, `viewer/e2e/info.spec.ts`, `viewer/test/totals.test.ts`, `viewer/test/run-info.test.ts`

**Interfaces:**
- Consumes: Task 1's `RunRecord`, `Totals`; Task 5's legend.
- Produces: `RunAbout` props `{ record: RunRecord | null; title: string; written: number; complete: boolean; slide?: ... }`; `TotalsPlot` props `{ totals: Totals | undefined; unit: TimeUnit; time: number }`.

- [ ] **Step 1: Write the failing tests** (moved, same assertions on the shell): `the_about_panel_shows_the_run_s_record`, `the_mri_info_names_its_inputs_and_r1_with_sources`, `an_old_store_says_not_recorded`, `a_damaged_section_of_the_record_says_not_recorded_and_the_others_show`, `the_info_opens_and_closes_from_the_keyboard`, `the_totals_plot_shows_a_time_course`; new: `each_voxel_variable_has_a_colour_bar_with_the_fem_range_modes` (two panels: two bars; the modes `Auto, this time`, `Auto, all times`, `Fixed`; Fixed `[0, 500]` gives `data-drawn-range` `0,500`); `a_steady_voxel_property_offers_auto_and_fixed`. FEM: `info.spec.ts` unchanged; `totals.test.ts` `fem_totals_run_over_the_output_times`.
- [ ] **Step 2: Run** them; Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** them, `info-live.spec.ts`, `shell.spec.ts`, the gates `voxel.perf.ts` (first picture, new time) and `view3d.perf.ts` (`turning the seven lobules < 16 ms per frame`); screenshots of the side panel for a voxel and an FEM store, light and dark, 1400 and 900 px; Expected: PASS.
- [ ] **Step 5: Commit** `feat(viewer): the side panel of the FEM viewer for voxel stores`.

### Task 7: The probe on voxel slices

**Files:**
- Create: `viewer/voxel/bricks/host-cache.ts`, `viewer/test/voxel-probe.test.ts`
- Modify: `viewer/src/source/voxel.ts` (`valueAt`), `viewer/src/ui/voxel-panel.ts` (`probeValue`, `probeLevel`), `viewer/src/ui/ProbeReadout.vue` (a row's level: `level 1`), `viewer/src/ui/types.ts` (`ProbeRow.level?: number`), `viewer/voxel/render/engine.ts` (`probe` removed), `viewer/src/ui/VoxelView.vue` (pointer to um through `fromPicture` and the camera), `viewer/src/ui/ResultViewer.vue` (the probe readout offered for a voxel store: PR 1 leaves it out, `v-if="!voxelSource"`, as the canvas followed no pointer), `viewer/src/ui/ProbeReadout.vue` ("Point at the grid", "Off the grid" of a voxel store)
- Test: `viewer/test/voxel-probe.test.ts`, `viewer/e2e/shell-voxel.spec.ts`

**Interfaces:**
- Produces: `class BrickCache { constructor(store: VoxelStore, bytes?: number /* 64 MiB */, workers?: number /* 2 */); get(image: string, level: number, t: number | null, brick: [number, number, number], signal?: AbortSignal): Promise<Float32Array | 'absent'>; destroy(): void }` (`src/gpu/lru.ts`, a `DecodePool` of its own); `VoxelSource.valueAt(key: string, t: number, um: Vec3, signal?: AbortSignal): Promise<{ value: number; level: number } | undefined>` (undefined off the grid; the finest level written at `t`, ruling 8; a flat store reads `um[2]` as the layer's middle).

- [ ] **Step 1: Write the failing tests:** `voxel-probe.test.ts`: `the_probe_reads_the_finest_level_written_at_the_time` (um `[125, 35, 45]` at t 1: `{ value: 150, level: 0 }`; with level 0 written at t 0 only, at t 1: `{ value: 1 + 1000 + 100 + 6 + 3 + 14, level: 1 }` = 1124 for level-1 voxel (6, 1, 2)); `a_point_off_the_grid_reads_nothing`; `the_cache_reads_a_brick_once` (two probes in one brick: one `chunk` call); `a_superseded_read_is_aborted`. e2e (moved): `the_probe_reads_the_stored_value_and_its_level` (the pointer over voxel (12, 3) of slice `z:45`: the readout shows `150` and `level 0`, the point `125, 35, 45 um`).
- [ ] **Step 2: Run** them; Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** them and `voxel.perf.ts` (the slice gates with the pointer still); Expected: PASS.
- [ ] **Step 5: Commit** `feat(viewer): the probe reads a voxel store's bricks at the finest level`.

### Task 8: The 3D pick of the voxel engine

**Files:**
- Create: `viewer/voxel/gpu/pick-pass.ts`, `viewer/voxel/gpu/shaders/pick.wgsl`
- Modify: `viewer/voxel/render/engine.ts` (`pick`), `viewer/voxel/gpu/{iso-pass,vessel-pass,volume-pass}.ts` (a pick variant writing depth and identity), `viewer/src/ui/VoxelView.vue` (pointer moves coalesced), `viewer/src/ui/ResultViewer.vue` (the voxel `Picked` into the probe and the vessel row), `viewer/e2e/harness/voxel-volume.ts`, `docs/viewer.md` ("The 3D view": the probe on voxels)
- Test: `viewer/e2e/voxel-volume.spec.ts`, `viewer/e2e/shell-voxel.spec.ts`, `viewer/e2e/voxel.perf.ts`

**Interfaces:**
- Produces: `interface VoxelPick extends Picked { surface: 'face' | 'iso' | 'tube' | 'entry' }`; `VoxelEngine.pick(id: number, view: PanelView, x: number, y: number): Promise<VoxelPick | undefined>` (CSS px of the canvas; one 1x1 depth and identity pass outside the frame; `entry`: where the ray enters the kept box in a volume view, the readout says `where the ray enters the grid`).

- [ ] **Step 1: Write the failing tests:** `voxel-volume.spec.ts`: `a_pick_on_an_iso_surface_lies_on_it` (a sphere field: the picked um at distance r from the centre within one voxel); `a_pick_on_a_tube_names_its_tree_and_radius`; `a_pick_in_a_volume_without_a_surface_is_where_the_ray_enters_the_box` (the point on the box's face within 0.5 voxel); `picks_run_one_at_a_time_and_the_last_wins` (Review Focus 3: 20 pointer moves in one frame: at most 1 pick in flight, the readout at the last position). `shell-voxel.spec.ts`: `the_probe_in_3d_reads_the_surface_under_the_pointer` (`mode=iso`: readout value within the iso level's 1 % and `level`). `voxel.perf.ts`: `turning_with_the_pointer_moving_keeps_16_ms` (the 3D scene of Task 4 with a pointer move every frame).
- [ ] **Step 2: Run** them; Expected: FAIL.
- **The frame budget it shares (V-PR1-c, the PR 1 broad review's Minor 9):** PR 1's turning gate (`voxel.perf.ts`, "turning, 4 panels": four volumes cut at mid-height) measured 13.3-13.5 ms medians on a quiet machine (single runs to 15.8 ms; the clip off 12.5-13.0 ms) against its bound of 16 ms (V4-a): some 2.5 ms of headroom, which the pick pass and the pointer gate draw on first, and the faces pass of Task 11 after them. Measure the turning gate before and after the pick, at load below 16, median of 3. R14 holds: the bound and the four-volume scene stay; where the gate misses on a quiet machine, stop and ask the user to rule on a quality trade of the moving volume (fewer samples, a coarser level while turning) rather than relax the bound or thin the scene.
- [ ] **Step 3: Implement** (picks on pointer move only, never per frame).
- [ ] **Step 4: Run** them, the voxel gates; Expected: PASS; full `scripts/check.sh`.
- [ ] **Step 5: Commit** `feat(viewer): the probe in the 3D view of voxel stores`; PR 2: review, fix, PR, CI green, merge.

## PR 3: pins and courses

### Task 9: Pins on voxel stores

**Files:**
- Modify: `viewer/src/ui/pins.ts` (`pointOnSource`; `OFF_MESH` says the grid of a voxel store), `viewer/src/ui/ResultViewer.vue` (pins of a voxel source; the time course offered for it, which PR 1 leaves out, "Click the grid to pin points"), `viewer/src/ui/VoxelView.vue` (markers by `engine.screenOf`, off-plane and behind as `Marker` says), `viewer/src/ui/ViewMarkers.vue`
- Test: `viewer/test/pins.test.ts`, `viewer/e2e/shell-voxel.spec.ts`

**Interfaces:**
- Produces: `pointOnSource(source: ResultSource, um: readonly number[]): boolean` (mesh: `locate`; voxel: inside the grid's box and not `absent` at level `L*`); the message `OFF_GRID = 'The pinned point is off the grid.'` beside `OFF_MESH`.

- [ ] **Step 1: Write the failing tests:** `pins.test.ts`: `a_point_inside_the_grid_is_on_a_voxel_source`, `a_point_past_the_grid_is_off_it`. e2e: `a_click_pins_a_point_in_um` (click over voxel (12, 3) on `z:45`: `pins` event `125,35,45`); `pins_from_the_url_show_their_markers_on_the_slice`; `a_pin_off_the_slice_is_drawn_hollow` (`Marker.off`); `a_pin_off_the_grid_is_refused_with_a_note` (`OFF_GRID`).
- [ ] **Step 2: Run** them; Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** them and `shell.spec.ts`, `shell3d.spec.ts` (pins), the gate `turning_with_the_pointer_moving_keeps_16_ms` with three pins; Expected: PASS.
- [ ] **Step 5: Commit** `feat(viewer): pinned points on voxel stores`.

### Task 10: Time courses of pinned points

**Files:**
- Modify: `viewer/src/source/voxel.ts` (`course`, `courseLevel`, `COURSE_READS`), `viewer/src/ui/voxel-panel.ts` (`courses`, `courseProgress`), `viewer/src/ui/TimeCourse.vue` (`Loading n of m times`, the level `from level 1`), `docs/viewer.md` (the course budget, ruling 9)
- Test: `viewer/test/voxel-source.test.ts`, `viewer/e2e/shell-voxel.spec.ts`

**Interfaces:**
- Consumes: Task 7's `BrickCache`, Task 9's pins.
- Produces: `COURSE_READS = 2048`; `courseLevel(meta: VoxelMeta, images: string[], points: Vec3[], written: number, reads?: number): number`; `VoxelSource.course(key: string, points: Vec3[], onTime: (t: number, values: Float64Array /* per point, NaN off */) => void, signal?: AbortSignal): Promise<{ level: number }>` (times nearest the shown one first, one brick per time and distinct brick).

- [ ] **Step 1: Write the failing tests:** `courseLevel`: `a_course_takes_the_finest_level_written_at_every_time` (all levels at every time, 3 times, 1 pin: 0); `a_course_over_its_budget_takes_a_coarser_level` (`reads` 4, 3 times, 2 pins in different level-0 bricks and one level-1 brick: 1); `a_course_never_takes_a_level_missing_at_a_time` (level 0 at t 0 only: 1). `course`: `the_course_of_a_pin_reads_every_time` (um `[125, 35, 45]`: `[50, 150, 250]`, level 0). e2e: `a_pin_s_course_loads_progressively_and_names_its_level` (`Loading 1 of 3 times` seen, then the lane with 3 points `50, 150, 250` in the plot's `data-values`, the note `from level 0`).
- [ ] **Step 2: Run** them; Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** them, `course.test.ts`, `shell.spec.ts` courses, the gate `playback_of_the_reference_runs_shows_every_time at 200 um` with two pins loading their courses; full `scripts/check.sh`; Expected: PASS.
- [ ] **Step 5: Commit** `feat(viewer): time courses of pinned points on voxel stores`; PR 3: review, fix, PR, CI green, merge.

## PR 4: the slice bar, the Lines bar, edges and tags

### Task 11: The cutaway of the voxel grid, and flat stores

**Files:**
- Create: `viewer/voxel/gpu/faces-pass.ts`, `viewer/voxel/gpu/shaders/faces.wgsl` (the kept box's faces sampling the atlas as `slice.wgsl` does, depth-tested with the tubes)
- Modify: `viewer/voxel/render/engine.ts` (`PanelView.view` gains `'faces'`; `clip` from `keptBox`), `viewer/src/ui/voxel-shell.ts` (`cutaway` to `faces`, `volume`, `iso`; the clip and side for all three), `viewer/src/ui/SliceBar.vue` (a voxel source offers all three modes), `viewer/src/ui/ResultViewer.vue` (a flat source: no 3D switch, as a 2D result), `viewer/e2e/harness/voxel-volume.ts`, `docs/viewer.md`
- Test: `viewer/e2e/voxel-volume.spec.ts`, `viewer/e2e/shell-voxel.spec.ts`, `viewer/e2e/voxel.perf.ts`

**Interfaces:**
- Consumes: `keptBox(box, plane, clip, side)` (`src/ui/view3d.ts`), `gridBox(meta)`.
- Produces: `class FacesPass { constructor(device: GPUDevice, atlas: Atlas, format: GPUTextureFormat); draw(pass: GPURenderPassEncoder, frame: FacesFrame): void; destroy(): void }`, `FacesFrame { table: PageTable; box: Box3; viewProj: Float32Array; finest: number; range: [number, number]; log: boolean; colormap: ColormapName }`.

- [ ] **Step 1: Write the failing tests:** `voxel-volume.spec.ts`: `the_cut_face_shows_the_plane_s_values` (cutaway at `z:45`, camera from above: a pixel on the cut face reads the slice's colour of its voxel within 2/255); `the_kept_side_follows_side` (`side=above`: the faces of `z >= 45` only). `shell-voxel.spec.ts` (moved and renamed): `the_cutaway_cuts_the_volume_before_the_slice_plane`, `the_slice_bar_moves_the_cut_of_a_volume` (was `a_volume_panel_moves_its_cut_plane_along_its_axis`), `the_cutaway_cuts_the_tubes`, `an_iso_view_left_frees_its_buffers`, `an_iso_view_of_a_time_not_written_shows_no_old_surfaces`, `an_iso_panel_builds_its_surfaces_at_the_finest_whole_level`; new `a_flat_store_opens_as_a_2d_result` (dims `[16, 16, 1]`: no 3D switch in the slice bar, the slice drawn, pins `x,y`). `voxel.perf.ts`: `turning_the_cutaway_of_four_panels_keeps_16_ms`.
- [ ] **Step 2: Run** them; Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** them, the voxel gates; screenshots of the cutaway; Expected: PASS.
- [ ] **Step 5: Commit** `feat(viewer): the cutaway of the voxel grid and flat stores in the slice bar`.

### Task 12: The Lines bar for voxel stores

**Files:**
- Modify: `viewer/src/ui/ToolBar.vue` (the voxel lines: pressure lines, flow arrows and their opacity, flow lines per panel, the vessel trees, their opacity, style and colour), `viewer/src/ui/flow-view.ts` (`flines`), `viewer/src/ui/vessels.ts` (`vstyle`, `vcolour` per panel), `viewer/src/ui/voxel-shell.ts` (`PanelView.lines`, `flow`, `vessels`), `viewer/voxel/render/engine.ts` and `viewer/voxel/gpu/{vessel-pass,vessel-tubes}.ts` (trees shown, opacity), `viewer/src/App.vue`, `viewer/src/element.ts`, `viewer/src/main.ts` (`flines`, `vstyle`, `vcolour`), `docs/viewer.md` ("URL parameters"); the voxel panel's note (V-PR1-b): `voxel-shell.ts` `panelSentences` and `ResultViewer.vue` `voxelNotices` gain "drawn from level N" (`VoxelEngine.levelOf`) and "not written at this time" (no level of the image at the time shown, `docs/methods/voxel/store.md` "voxel.images"), beside the atlas's "held in part" and the engine's `notesOf` that PR 1 says, so that the moved tests which assert on the old page's `.panel-note` (`voxel-app.spec.ts` the flow and lines held in part, the level drawn) have the shell's element to assert on; the voxel flow's legend (V6-a, built in Task 6: `FlowLegend.vue`'s `voxel` prop and `flow-arrows.ts` `voxelFlowLegend`): `ResultViewer.vue` passes `:voxel="{ range, lines, arrows, spacing }"` from the flow it gives the engine (`spacing` the arrows' at the view's zoom), with an e2e assertion on the region `Legend of the flow speed` in `flow_lines_and_arrows_are_drawn_from_the_store_s_velocity`; the lumen values of the tubes decode in the workers (`VoxelEngine.#lumenOf` reads them through zarrita on the main thread: 180-230 ms tasks under load at set 10 000; the PR 1 broad review's Minor 6, V-PR1-c), with the idle callback of the tubes' colours ahead (`#colourAhead`, which can land in a 10/s step frame: Minor 5c) looked at with it
- Test: `viewer/test/vessels-view.test.ts`, `viewer/test/flow-view.test.ts`, `viewer/test/voxel-ui.test.ts` (`panelSentences`), `viewer/e2e/shell-voxel.spec.ts` (new `a_panel_says_the_level_it_is_drawn_from_and_a_time_its_image_is_not_written_at`: `deep.zarr` held in part names its level; `voxel-app.spec.ts`'s `flow.zarr` at t 1 says of `early` "not written at this time"), `viewer/e2e/voxel.perf.ts` (the tubes' step: no long task of the lumen decode on the main thread)

**Interfaces:**
- Produces: `PanelView.vessels?: { style: 'tubes' | 'lines'; colour: 'lumen' | 'tree'; trees: number /* bitmask of the store's trees shown */; opacity: number }`; `parsePerPanel(text: string | undefined, n: number, values: readonly string[]): (string | undefined)[]` (`src/ui/view-param.ts`; `tubes;;lines` for three panels).

- [ ] **Step 1: Write the failing tests** (moved, on the shell's controls): `pressure_lines_are_drawn_on_a_slice` (`plines=1`), `flow_lines_and_arrows_are_drawn_from_the_store_s_velocity` (`arrows=1&flines=1`), `pressure_lines_and_flow_on_one_slice_draw_both`, `a_store_without_velocities_turns_flow_off_with_a_note` (the controls hidden by `caps.flow`), `one_panel_s_flow_leaves_another_panel_s_image_its_bricks`, `the_flow_and_the_lines_keep_their_bricks_when_the_panels_fill_the_budget`, `the_lines_of_a_panel_s_own_image_are_not_said_to_be_held_in_part`, `the_vessels_are_drawn_coloured_by_the_lumen_concentration`, `the_vessels_are_tubes_of_their_radius in the <view> view`, `the_tubes_are_coloured_by_tree_or_drawn_as_lines_or_not_at_all` (`vcolour=tree`, `vstyle=lines`, `trees=none`), `the_tubes_are_drawn_where_the_time_shown_has_no_brick`, `the_tube_and_volume_pipelines_compile_ahead_and_only_those_drawn`, `a_volume_view_without_tubes_keeps_no_multisampled_targets`; new `the_trees_filter_and_fade_the_voxel_tubes` (`trees=A&vop=0.5`: only tree A's pixels, blended at 0.5 within 2/255). `vessels-view.test.ts`: `vstyle_and_vcolour_are_per_panel_in_panel_order`.
- [ ] **Step 2: Run** them; Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** them, `vessels-shell.spec.ts`, `flow.spec.ts`, `arrows.spec.ts`, the voxel gates (`flow_lines_from_256_seeds_take_under_200_ms`, the tubes' step); Expected: PASS.
- [ ] **Step 5: Commit** `feat(viewer): the Lines bar for voxel stores`.

### Task 13: Voxel edges

**Files:**
- Modify: `viewer/voxel/gpu/shaders/{slice,faces}.wgsl`, `viewer/voxel/gpu/{slice-pass,faces-pass}.ts` (`edges`), `viewer/voxel/render/engine.ts` (`PanelView.edges`), `viewer/src/ui/voxel-shell.ts` (the toolbar's `edges`), `viewer/e2e/harness/voxel-slice.ts`, `docs/viewer.md`
- Test: `viewer/e2e/voxel-slice.spec.ts`, `viewer/e2e/shell-voxel.spec.ts`

**Interfaces:**
- Produces: `PanelView.edges?: boolean`; `EDGE_MIN_PX = 4` (a voxel of the drawn level narrower than 4 device px: no lines, the stage note `voxel edges hidden: voxels under 4 px at level n`); the edge colour of `src/gpu/style.ts`, 1 device px.

- [ ] **Step 1: Write the failing tests:** `voxel-slice.spec.ts`: `voxel_edges_are_drawn_at_the_level_drawn` (1 um grid at 8 px a voxel: a pixel on a voxel boundary has the edge colour, the voxel centre its value's colour); `voxel_edges_are_hidden_below_4_px` (2 px a voxel: no edge-coloured pixel). `shell-voxel.spec.ts`: `the_edges_switch_draws_the_grid_on_slices_and_cut_faces`.
- [ ] **Step 2: Run** them; Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** them and the slice gates; screenshots; Expected: PASS.
- [ ] **Step 5: Commit** `feat(viewer): voxel edges at the level drawn`.

### Task 14: The tags image of a voxel store

**Files:**
- Modify: `crates/contracts/src/result3.rs` (`Result3Meta.tags`, `ImageKind::Tags`, the checks), `crates/voxel/src/store/mod.rs` (`write_tags`; the module doc), `crates/voxel/src/store/multiscale.rs` (`or_levels`), `crates/voxel/src/provenance/images.rs` (the tags' `ImageInfo`), `docs/methods/voxel/store.md` (a section "Tags"), `docs/contracts.md` (result/3), schemas via `cargo run -p contracts --example write-schemas`; where `crates/voxel/src/lobule.rs` is on main: `crates/voxel/src/run.rs` (the lobule run writes `portal_wall`, `central_wall`, `outer_cut`; `properties/held_tag` removed with its info)
- Test: `crates/contracts/tests/contracts.rs`, `crates/voxel/tests/store.rs`, `crates/voxel/tests/lobule.rs` (where it exists)

**Interfaces:**
- Produces: `Result3Meta.tags: Vec<String>` (`#[serde(default, skip_serializing_if = "Vec::is_empty")]`; names unique, non-empty, no `/`, at most 16); `pub const MAX_TAGS: usize = 16`; `Store::write_tags(&mut self, info: &ImageInfo, bits: &[u16]) -> Result<(), VoxelError>` (one value per voxel in `Grid::index` order, bit k is `meta.tags[k]`; uint8 for at most 8 tags, else uint16; the group `tags/` with the levels of the properties, fill 0, coarse levels by OR, each level's `range` attribute `[0, OR of all]`); `multiscale::or_levels(dims: [usize; 3], bits: &[u16]) -> Vec<Vec<u16>>`.
- Lobule (where it exists): `outer_cut` = a free tissue voxel with a face neighbour outside the grid, or of tissue 0 and not held.

- [ ] **Step 1: Write the failing tests:** contracts: `a_result3_meta_with_tags_round_trips` (`tags` absent when empty); `a_tag_name_with_a_slash_is_refused`; `seventeen_tags_are_refused`. store.rs: `the_tags_image_is_written_with_its_names_and_or_coarsened` (grid 128 x 64 x 8, `tags = ["portal_wall", "central_wall"]`, voxel (3, 4, 5) = 1, (100, 10, 2) = 3, (101, 10, 2) = 2: dtype `uint8`; level 1 voxel (1, 2, 2) = 1, (50, 5, 1) = 3; level 0 range `[0, 3]`); `nine_tags_take_uint16`; `a_store_without_tags_has_no_tags_group_and_no_tags_key`; `the_store_does_not_depend_on_the_writer_threads` passes with a tags image. lobule.rs (where it exists): `a_lobule_store_has_its_walls_and_outer_cut_as_tags` (2D lobule at 10 um: the voxels of held tag 1 carry bit 0, held 2 bit 1; every voxel of bit 2 has tissue > 0; no `properties/held_tag`).
- [ ] **Step 2: Run** `env -u CARGO_TARGET_DIR cargo nextest run -p contracts tags -p voxel --test store`; Expected: FAIL.
- [ ] **Step 3: Implement**; schemas by the generator.
- [ ] **Step 4: Run** `-p voxel -p contracts`, `scripts/check.sh --fast`; hu-gpu `SLIDESIM_REQUIRE_CUDA=1 cargo nextest run -p voxel -p contracts` on one free card; Expected: PASS.
- [ ] **Step 5: Commit** `feat(voxel): a per-voxel tags image in result/3`.

### Task 15: Tag outlines and filters for voxel stores

**Files:**
- Modify: `viewer/voxel/store/meta.ts` (`VoxelMeta.tags`), `viewer/voxel/store/open.ts` (`chunk` of `tags/` decodes uint8 and uint16 to float32), `viewer/voxel/bricks/decoder.ts`, `viewer/voxel/gpu/shaders/{slice,faces}.wgsl` and passes (outlines), `viewer/voxel/render/engine.ts` (`PanelView.tags`), `viewer/src/ui/voxel-shell.ts`, `viewer/src/ui/ResultViewer.vue` (tag filters and the tag legend from a voxel source: tags, else the vessel trees), `viewer/scripts/fixture-voxel.ts` (a tags image), `docs/viewer.md`
- Test: `viewer/test/voxel-store.test.ts`, `viewer/e2e/voxel-slice.spec.ts`, `viewer/e2e/shell-voxel.spec.ts`

**Interfaces:**
- Consumes: Task 14's store layout.
- Produces: `VoxelMeta.tags?: { names: string[]; image: VoxelImage }`; `PanelView.tags?: { shown: number /* bitmask */; colours: [number, number, number][] }` (outline 1.5 device px where `(tag(v) & bit) != (tag(n) & bit)` between a voxel and a neighbour on the plane, colour `tagColour(name, names)`).

- [ ] **Step 1: Write the failing tests:** `voxel-store.test.ts`: `the_tags_of_a_store_are_read_with_their_names` (fixture: `names` `['portal_wall', 'central_wall']`; a level-0 brick decodes `1` at (3, 4, 5) and `3` at (100, 10, 2)). `voxel-slice.spec.ts`: `a_tag_is_outlined_where_its_bit_changes` (a block of bit 0: a pixel on its border has the tag's colour, its inside the value's). `shell-voxel.spec.ts`: `the_tag_filters_list_the_store_s_tags` (chips `portal wall`, `central wall`; unticking one removes its outline pixels); `a_store_without_tags_filters_by_the_vessel_trees`.
- [ ] **Step 2: Run** them; Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** them, the slice gates; screenshots; full `scripts/check.sh`; Expected: PASS.
- [ ] **Step 5: Commit** `feat(viewer): the store's tags outlined and filtered like the mesh's`; PR 4: review, fix, PR with the hu-gpu output, CI green, merge.

## PR 5: comparison

### Task 16: Several stores, one time

**Files:**
- Modify: `viewer/src/App.vue` (`result` a list; one `openResult` each, in parallel), `viewer/src/ui/ResultViewer.vue` (`sources: ResultSource[]`; panels by `store`), `viewer/src/ui/LiveViewer.vue` (`[run.source]`), `viewer/src/ui/vars.ts` (`1:ged`), `viewer/src/ui/ToolBar.vue` (Add grouped by store, store 0 first, each store titled), `viewer/src/ui/playback.ts` (`unionTimes`, `timeAtOrBefore`), `viewer/src/main.ts`, `viewer/src/element.ts`, `docs/viewer.md` ("URL parameters", "Comparison")
- Test: `viewer/test/vars.test.ts`, `viewer/test/playback.test.ts`, `viewer/e2e/shell-compare.spec.ts` (new)

**Interfaces:**
- Produces: `parseVars(text, layers: readonly (readonly LayerOption[])[]): PanelKey[]`, `formatVars(keys: readonly PanelKey[], layers): string`, `interface PanelKey { store: number; key: string }`; `unionTimes(sources: readonly ResultSource[]): Float64Array` (sorted, duplicates within 1e-9 s merged); `timeAtOrBefore(times: Float64Array, written: number, seconds: number): { t: number; differs: boolean; before: boolean }` (`before`: the shown time precedes the store's first, which it shows, saying `starts at <time>`); `MAX_STORES = 4`; every voxel source joins the page's one engine (`VoxelEngine.addStore(location)`, its index the `PanelView.store`), its bricks in the one atlas.

- [ ] **Step 1: Write the failing tests:** `vars.test.ts`: `a_variable_names_its_store_by_index` (`S,1:ged` with two layer lists: `[{store: 0, key: 'field:S'}, {store: 1, key: 'field:ged'}]`, formatted back to `S,1:ged`); `playback.test.ts`: `the_union_of_the_stores_times` (`[0, 60, 120]` and `[0, 30, 60, 90]`: `[0, 30, 60, 90, 120]`); `a_store_shows_its_time_at_or_before` (times `[0, 60, 120]` at 90 s: `{t: 1, differs: true}`). `shell-compare.spec.ts` (an FEM fixture and a voxel fixture): `an_fem_and_a_voxel_store_open_side_by_side` (`result=a,b&vars=S,1:ged`: two canvases, labels name their stores); `a_panel_says_when_its_time_differs` (at 30 s the FEM panel at 0 s, its label `at 0 s: no output at 30 s`); `a_store_that_fails_to_open_leaves_the_others_and_says_which` (Review Focus 2: `result=a,missing`: one panel, the alert names `missing`); `a_fifth_store_is_refused_with_a_note`; `a_store_of_another_dimension_offers_no_variables` (2D FEM and a 3D voxel store: the note names store 1).
- [ ] **Step 2: Run** them; Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** them, `shell.spec.ts`, `shell3d.spec.ts`, `live.spec.ts`, `shell-voxel.spec.ts`, and all of `voxel.perf.ts` and `view3d.perf.ts` (one store each: the shell's list of sources costs nothing); Expected: PASS.
- [ ] **Step 5: Commit** `feat(viewer): several stores in one viewer on one time`.

### Task 17: One camera, slice, probe and pins across stores

**Files:**
- Modify: `viewer/src/ui/ResultViewer.vue` (the slice bar's box the union of linked boxes; linked panels share `CameraLink` and `OrbitLink`, others their own), `viewer/src/slice/plane.ts` (`overlaps`), `viewer/src/ui/TimeCourse.vue` and `CoursePlot.vue` (one lane per variable name, a curve per pin and store, dashes per store), `viewer/src/ui/ProbeReadout.vue` (rows per panel and store), `viewer/src/ui/types.ts` (`CourseLine.store`)
- Test: `viewer/test/slice.test.ts`, `viewer/e2e/shell-compare.spec.ts`

**Interfaces:**
- Produces: `overlaps(a: Box3, b: Box3, dimension: 2 | 3): boolean` (positive volume, area in 2D); `CourseLine { n: number; store: number; points: CoursePoint[] }`; `STORE_DASHES = ['', '6 3', '2 3', '6 3 2 3']`.

- [ ] **Step 1: Write the failing tests:** `slice.test.ts`: `boxes_touching_at_a_face_do_not_overlap`, `boxes_sharing_a_corner_cube_overlap`. e2e: `panels_of_overlapping_stores_share_camera_and_slice` (a pan in panel 0 moves panel 1's `data-cam`; the slice bar moves both `data-drawn-slice`); `panels_whose_boxes_do_not_overlap_keep_their_own_camera_and_say_so` (was `panels_of_two_grids_are_not_synchronized`); `the_probe_reads_every_panel_at_one_point` (one readout row per panel, the same um); `a_pin_s_course_has_a_curve_per_store_in_one_plot` (lane `ged`, two paths, the second `stroke-dasharray` `6 3`); `a_pin_outside_one_store_s_box_is_off_in_that_store_only` (Review Focus 4: the voxel row says off the grid, the FEM row reads).
- [ ] **Step 2: Run** them; Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** them, `shell.spec.ts`, `shell3d.spec.ts`, the gates `the voxel viewer's gates on the bile run at 200 um` (turning) and `turning the seven lobules < 16 ms per frame`; Expected: PASS.
- [ ] **Step 5: Commit** `feat(viewer): one camera, slice, probe and pins across stores`.

### Task 18: Linked ranges

**Files:**
- Modify: `viewer/src/ui/ColorLegend.vue` (a `link` switch shown where another panel has the same variable), `viewer/src/ui/range.ts` (`linkedRange`), `viewer/src/ui/ResultViewer.vue`, `viewer/src/App.vue`, `viewer/src/element.ts`, `viewer/src/main.ts` (`link`), `docs/viewer.md`
- Test: `viewer/test/range.test.ts`, `viewer/e2e/shell-compare.spec.ts`

**Interfaces:**
- Produces: `linkedRange(panels: readonly PanelModel[]): [number, number]` (Auto: the union of their ranges; Fixed in one: that range for all; log where any is log); URL `link=S,ged` (variable names).

- [ ] **Step 1: Write the failing tests:** `range.test.ts`: `linked_auto_ranges_are_their_union` (`[0, 5]`, `[1, 8]`: `[0, 8]`); `a_fixed_range_in_one_linked_panel_fixes_all`. e2e: `the_link_switch_shares_one_range_across_stores` (`vars=ged,1:ged`, the switch on: both `data-drawn-range` equal, the URL `link=ged`; off: each its own).
- [ ] **Step 2: Run** them; Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** them; screenshots of FEM and voxel side by side, linked, in 2D and 3D; full `scripts/check.sh`; Expected: PASS.
- [ ] **Step 5: Commit** `feat(viewer): panels of one variable can share their range`; PR 5: review, fix, PR, CI green, merge.

## PR 6: the voxel page goes, the docs site moves

### Task 19: Remove the voxel page

**Files:**
- Delete: `viewer/voxel.html`, `viewer/voxel/main.ts`, `viewer/voxel/element.ts`, `viewer/voxel/ui/VoxelApp.vue`, `viewer/voxel/ui/VoxelPanel.vue`, `viewer/voxel/ui/state.ts`, `viewer/e2e/voxel-app.spec.ts`
- Modify: `viewer/vite.config.ts` (one input, `slidesim-viewer`), `viewer/test/voxel-ui.test.ts` (the `state` block goes), `viewer/voxel/store/open.ts` and `viewer/test/voxel-store.test.ts:226` (`inputUrlOf` with an `index.html` page), `viewer/package.json` (`description`: result/2 and result/3), `viewer/src/element.ts` doc comment (every attribute, `budget`, `flines`, `vstyle`, `vcolour`, `link`)
- Test: `viewer/e2e/shell-voxel.spec.ts`

- [ ] **Step 1: Write the check:** every test name of `voxel-app.spec.ts` at the base of PR 1 exists in `shell-voxel.spec.ts`, but the renames (`panels_of_two_grids_are_not_synchronized` to `panels_whose_boxes_do_not_overlap_keep_their_own_camera_and_say_so` in `shell-compare.spec.ts`, `a_volume_panel_moves_its_cut_plane_along_its_axis` to `the_slice_bar_moves_the_cut_of_a_volume`) and one removal (`a_panel_s_header_wraps_by_its_groups_of_controls`: no panel header; the toolbar's wrapping is `shell.spec.ts`'s): `git show <base>:viewer/e2e/voxel-app.spec.ts | rg -o "^test\('([a-z_0-9]+)" -r '$1'` against `rg -o` of the new specs; Expected before: the files differ only by those three.
- [ ] **Step 2: Delete** the files; `rg -l "voxel\.html|slidesim-voxel-viewer|VoxelApp|voxelViewer|\?store=" viewer` returns nothing.
- [ ] **Step 3: Run** `npm test --prefix viewer`, typecheck, lint, `npm run build --prefix viewer` (one bundle `dist/slidesim-viewer.js`), all e2e specs (`--workers=2`); Expected: PASS.
- [ ] **Step 4: Commit** `refactor(viewer)!: the voxel page and its element go, the one viewer opens voxel stores`.

### Task 20: The docs site and its links

**Files:**
- Modify: `docs/viewer/voxel/index.html` (`<slidesim-viewer result="example/result.zarr" budget="128" view="3d" mode="volume" vars="ged">`, `viewer/slidesim-viewer.js`, title `Voxel example - Viewer - slidesim`, the link `../#voxel-results`), `scripts/viewer/bundle.sh` (comments; the page check stays: `voxel` takes result/3), `.github/workflows/docs.yml` (comments naming the voxel viewer's example), `viewer/e2e/site.spec.ts`, `docs/viewer.md` (the section "The voxel viewer" becomes "Voxel results" in the one viewer: what each control does on a voxel store; "URL parameters" with `result` lists, `vars=1:ged`, `budget`, `flines`, `vstyle`, `vcolour`, `link`; "The reference runs": `index.html?result=http://127.0.0.1:8010/bile-200um/result.zarr&view=3d&mode=volume`; "Comparison"; the button `Open the voxel example`), `docs/methods/voxel/store.md` (links `../../viewer.md#voxel-results`)
- Test: `viewer/e2e/site.spec.ts`

- [ ] **Step 1: Write the failing tests:** `the voxel example opens in the one viewer` (was `the voxel viewer opens its example`: `slidesim-viewer` on the page, `data-drawn` `field:ged@0` once drawn, `voxelEngine.stats().resident > 0`, the link `../#voxel-results`); `the voxel page opens a store of another origin` (`?result=<url>`).
- [ ] **Step 2: Run** `cd viewer && SLIDESIM_VIEWER_PORT=5198 npx playwright test e2e/site.spec.ts --workers=2`; Expected: FAIL.
- [ ] **Step 3: Implement**; `rg -n "voxel viewer|voxel\.html|\?store=|#the-voxel-viewer" docs scripts .github` returns only historical specs and plans under `docs/superpowers/`.
- [ ] **Step 4: Run** the spec, `mkdocs build --strict` as `scripts/check.sh` runs it (anchors), full `scripts/check.sh`; screenshots of the four site pages; Expected: PASS.
- [ ] **Step 5: Commit** `docs(viewer): one viewer for FEM and voxel results on the site`; PR 6: review, fix, PR, CI green, merge.

## PR 7: new reference runs

### Task 21: The reference runs again

**Files:**
- Modify: `docs/viewer.md` ("The reference runs": the tables' dates, commits, wall times, sizes, the links in the one viewer), `viewer/e2e/voxel.perf.ts` (the stores' defaults if a name changes)
- Test: `viewer/e2e/voxel.perf.ts` on the new runs

- [ ] **Step 1: Run** from main after PR 6 the seven runs as the table names them: `bile-200um`, `trees-200um`, `docs-1000um` on hu-gpu (`--device cuda --threads 32`, one free card, `nice -n 10 taskset -c 0-31`), the four 100 um and set 10 000 runs on hu-hpc (`scripts/slurm/submit.sh run`, 16 CPUs, work in `/lustre/biologie/<user>`); where lobule PR 3 has merged, an eighth: the 3D slab `lobules3d/slab_h75` on voxels at its default edge, its store with `tags`. Each store copied to `/datam2/workspaces/slidesim-reference/<name>/` with `summary.json` and `run.log`, the old ones replaced.
- [ ] **Step 2: Open** each in the one viewer (`node scripts/serve.ts /datam2/workspaces/slidesim-reference 8010` and `npx vite --port 5198`), screenshots on the GPU in 2D and 3D, looked at; the slab with its tag outlines.
- [ ] **Step 3: Run** the gates `voxel.perf.ts` on them (`--workers=1`); Expected: PASS, numbers in the PR.
- [ ] **Step 4: Update** `docs/viewer.md`'s tables and links; `scripts/check.sh --fast`.
- [ ] **Step 5: Commit** `docs(viewer): the reference runs of the one viewer`; PR 7: review, PR with the gates' numbers and screenshots, CI green, merge.
