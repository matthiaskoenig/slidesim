# A 3D view in the viewer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A 3D view of a 3D result in every panel of the viewer (orbit camera; cutaway, iso-surfaces
and volume modes), beside the unchanged 2D slice.

**Architecture:** A second renderer, `Renderer3d` in `viewer/src/gpu3d/`, on the same WebGPU device,
colormaps and shared `GpuSlicer` as the 2D renderer, so the 2D path does not change at all. The
boundary surface is found once per mesh on the CPU in a worker; the clip is a fragment discard
plus the slicer's cut drawn in 3D; iso-surfaces are marching tetrahedra in a compute pass; the
volume is resampled into a 3D texture by a compute pass and ray marched. A `MeshView3d.vue` canvas
replaces `MeshView.vue` in a panel when the view is 3D; an `OrbitLink` is the shared camera.

**Tech Stack:** TypeScript, Vue 3, WebGPU/WGSL, Vitest, Playwright (SwiftShader), Zensical docs.

**Spec:** `docs/superpowers/specs/2026-12-02-slidesim-viewer-3d-design.md`

Three PRs, each from this branch's state at its end: PR 1 = Tasks 1-5 (switch, orbit camera,
cutaway, pins, walls, edges, URL, docs 3D example and live demo), PR 2 = Tasks 6-7 (iso), PR 3 =
Tasks 8-9 (volume). PR 1 is opened, reviewed and merged before Task 6 starts; Tasks 6-9 continue on
a new branch from main.

## Global Constraints

- The viewer's own WebGPU renderer, WGSL shaders, no new rendering library; any new npm
  dependency pinned exactly and at least two weeks old.
- `result/2` unchanged: `mesh/vertices`, `mesh/cells` (tetrahedra), `mesh/facets/<name>`, nodal or
  cell values per time, `extents` per time.
- Units um, s, mM; the camera works in um of the scene. z is up; the turntable yaws about z.
- The 2D view and the 2D slice do not change: `e2e/render.spec.ts`, `e2e/shell.spec.ts`,
  `e2e/shell3d.spec.ts`, `e2e/gpu-slice.spec.ts` pass unchanged, no 2D pixel moves.
- No work that scales with the tetrahedra blocks the main thread in one piece: GPU, worker or steps.
- Lighting (Lambert headlight plus ambient) on the boundary surface and iso-surfaces only, never on
  the cut face; iso-surface colours are their levels in the panel's colormap.
- The cut face equals the 2D slice (P1 interpolated, cell values flat per tetrahedron).
- Cell values are averaged to the vertices, weighted by the volume of the tetrahedra around each
  vertex, for iso and volume only; the legend then says "averaged to the vertices".
- Walls come from `mesh/facets/<name>`; tinted in their legend colour blended over the field, and
  outlined on the cut face.
- The clip plane is the slice bar's state (axis, position); the 3D view adds flip and clip on/off.
- One shared camera for all panels; mode, clip and iso levels are per view; iso levels per variable.
- No WebGPU fallback.
- Opacity slider: surface opacity in cutaway and iso, the scale of the cloud in volume.
- URL: `view=3d`, `mode=cutaway|iso|volume`, the camera, the clip side and on/off, the iso levels;
  the slice keeps its `slice=` parameter.
- Timing gates in the local `perf` project only: turning < 16 ms per frame on the seven lobules
  (451,779 tetrahedra); clip 100 ms, iso 200 ms, volume time step 500 ms on a generated box of 10^6
  tetrahedra; 2e6 measured and reported only. Volume GPU memory at most 256 MiB.
- Playwright one worker; SwiftShader needs all five flags (`playwright.config.ts` has them).
- Screenshots at 1280 and 390 px, light and dark, of each mode on the viewer example and the live
  slab, looked at before each PR.
- Repo rules: conventional commits, no em dash, no agent attribution, no backwards compatibility,
  `gh-axi` not `gh`, lint and flakes fixed at the root.

## Review Focus

1. A thin slab (75 um high, 1000 um wide): default view and fit use the real aspect, the slab fills
   the panel, the clip slider still reaches every z. Test in Task 4 (`thin slab fills the panel`).
2. Clip plane at the box's edge (position = min or max): the cut face is empty or the whole face,
   no z-fighting with the boundary face lying in the same plane. Test in Task 2 (`clip at the box
   face draws the face once`).
3. A growing live run: times arrive while the 3D view is open; the picture follows without
   resetting the camera. Test in Task 5 (live e2e `3D follows a growing run`).
4. Values with NaN (missing) on some vertices: the boundary and cut face draw them in the missing
   colour as the slice does, picking still works. Test in Task 2 (`missing values on the surface`).
5. Switching view 2D <-> 3D repeatedly and changing variables: no GPU buffer leak (the slicer stays
   shared, `liveSlicers()` count stable), pins kept. Test in Task 4 (`switching views keeps pins
   and releases buffers`).

---

## PR 1: switch, orbit camera, cutaway

### Task 1: Orbit camera and boundary surface (CPU)

**Files:**
- Create: `viewer/src/gpu3d/orbit.ts`, `viewer/src/gpu3d/boundary.ts`, `viewer/src/gpu3d/boundary.worker.ts`
- Test: `viewer/test/orbit.test.ts`, `viewer/test/boundary.test.ts`

**Interfaces:**
- Produces:
  - `interface Orbit { target: [number, number, number]; yaw: number; pitch: number; distance: number }` (um, radians)
  - `const FOV_Y = Math.PI / 6`, `const PITCH_LIMIT = Math.PI / 2 - 0.01`
  - `defaultOrbit(box: Box3, aspect: number): Orbit` (from above and the side: yaw -pi/4, pitch pi/6, distance fitting the box's bounding sphere projected with the real aspect)
  - `orbitBy(o: Orbit, dxPx: number, dyPx: number): Orbit` (pitch clamped to +-PITCH_LIMIT), `zoomBy(o: Orbit, factor: number): Orbit`, `panBy(o: Orbit, dxPx: number, dyPx: number, heightPx: number): Orbit`
  - `viewMatrix(o: Orbit): Float32Array` and `projMatrix(o: Orbit, aspect: number, box: Box3): Float32Array` (column-major 4x4, WebGPU depth 0..1, near/far from the box), `eye(o: Orbit): [number, number, number]`
  - `unproject(o: Orbit, aspect: number, box: Box3, ndc: [number, number, number]): [number, number, number]`
  - `formatOrbit(o: Orbit): string` / `parseOrbit(text: string | null | undefined): Orbit | undefined` (URL: `cam=tx,ty,tz,yaw_deg,pitch_deg,distance`, one decimal for um and degrees)
  - `interface Boundary { triangles: Uint32Array; cell: Uint32Array }` (outward-wound faces with exactly one owning tetrahedron; `cell[k]` the owner of triangle k)
  - `boundaryFaces(mesh: Pick<Mesh, 'vertices' | 'cells'>): Boundary` (pure; sort of packed sorted-vertex keys, not a JS Map)
  - `facetTriangles(mesh: Mesh, name: string): Uint32Array` (the faces of `mesh/facets/<name>`)
  - `boundaryInWorker(mesh: Mesh): Promise<Boundary>` (posts transferable copies to `boundary.worker.ts`)

- [ ] **Step 1: Failing tests.** `orbit.test.ts`: `default view sees the whole box` (all 8 corners of a 1000x1000x75 box project inside NDC [-1,1] with the larger extent using >= 80 % of its axis); `pitch is limited` (orbitBy with dy = 1e6 px gives pitch = PITCH_LIMIT); `unproject inverts the projection` (corner -> NDC -> unproject within 1e-6 um relative); `orbit round-trips the URL` (`parseOrbit(formatOrbit(o))` equal to 0.1). `boundary.test.ts`: `a box is its 6 faces` (the generated box mesh of `e2e` harness size 3x3x3 cubes in 6 tets each: summed triangle area = 2(ab+bc+ca) to 1e-9, every normal points away from the box centre); `an inner face is not boundary`; `facet triangles are the tag's faces`.
- [ ] **Step 2: Run** `cd viewer && npx vitest run test/orbit.test.ts test/boundary.test.ts`; expect FAIL (modules missing).
- [ ] **Step 3: Implement** the two modules and the worker (module worker via `new Worker(new URL('./boundary.worker.ts', import.meta.url), { type: 'module' })`).
- [ ] **Step 4: Run** the tests, `npm run typecheck`, `npm run lint`; expect PASS. Time `boundaryFaces` on the seven-lobule mesh (451,779 tets) in a vitest bench or script and record it in the report.
- [ ] **Step 5: Commit** `feat(viewer): orbit camera and boundary surface of a tetrahedral mesh`.

### Task 2: `Renderer3d`: surface, clip and cut face

**Files:**
- Create: `viewer/src/gpu3d/renderer3d.ts`, `viewer/src/gpu3d/surface-pass.ts`, `viewer/src/gpu3d/shaders/surface.wgsl`, `viewer/src/gpu3d/shaders/cut.wgsl`
- Modify: `viewer/src/gpu/device.ts` (export what the 3D renderer needs to share the device; no behaviour change)
- Create: `viewer/e2e/harness/render3d.html`, `viewer/e2e/harness/render3d.ts`, `viewer/e2e/render3d.spec.ts`

**Interfaces:**
- Consumes: Task 1 (`Orbit`, matrices, `boundaryInWorker`), `shareSlicer`/`releaseSlicer`, `GpuSlicer`, `GpuSliceColours`, `colormaps`, `normalise`, `INVALID`.
- Produces:
  - `type Mode3d = 'cutaway' | 'iso' | 'volume'`
  - `interface Clip { on: boolean; flip: boolean }` (flip false removes the side above the position along the axis)
  - `interface Renderer3d { setMesh(mesh: Mesh): Promise<void>; setOrbit(o: Orbit): void; orbit(): Orbit; setSlice(plane: SlicePlane): void; setClip(clip: Clip): void; setValues(kind: ValueKind, values: Float64Array): void; setColormap(name: ColormapName, range: readonly [number, number]): void; setOpacity(opacity: number): void; setEdges(on: boolean): void; setTags(names: readonly string[]): void; pick(px: [number, number]): Promise<[number, number, number] | undefined>; draw(): Promise<void>; on(event: 'lost' | 'restored' | 'resize' | 'sliced', fn: () => void): () => void; destroy(): void }`
  - `createRenderer3d(canvas: HTMLCanvasElement): Promise<Renderer3d>`

Design calls fixed here: depth32float plus 4x MSAA as the 2D renderer; the boundary triangles carry
their owner tet for cell values; the cut face reuses the slicer's slots, its points lifted to 3D
by putting the plane position on the axis in `cut.wgsl`; the boundary face lying exactly in the
clip plane is discarded by the clip (`>=` on the removed side) so only the cut face draws there.

- [ ] **Step 1: Failing e2e** in `render3d.spec.ts` (harness renders a generated box mesh with a linear field `f = x`, `viridis`, range [0, 1000], camera looking straight down the clip axis):
  `boundary colours match the colormap under the headlight` (a face facing the camera: pixel = colormap(f) times (ambient + diffuse with cos 1) within 2/255);
  `cut face equals the slice` (clip z at 500 looking down -z: every sampled pixel of the cut equals the 2D renderer's slice pixel at the same um, within 1/255; nodal and cell-valued fields);
  `clip at the box face draws the face once` (clip at z = max: no pixels differ between two draws, no z-fighting, picture equals the unclipped top face colour);
  `flip shows the other side`; `clip off shows the whole surface`;
  `missing values on the surface` (NaN at some vertices draws the slice's missing colour).
- [ ] **Step 2: Run** `npx playwright test --project=e2e e2e/render3d.spec.ts`; expect FAIL.
- [ ] **Step 3: Implement** the renderer, the surface pass (positions relative to the box centre in f32; uniforms view-proj, eye, clip plane, colormap range, opacity) and the cut pass.
- [ ] **Step 4: Run** the spec plus `e2e/render.spec.ts` and `e2e/gpu-slice.spec.ts` unchanged; expect PASS.
- [ ] **Step 5: Commit** `feat(viewer): a 3D renderer, the boundary surface cut by an axis-aligned clip plane`.

### Task 3: Edges, walls and picking in 3D

**Files:**
- Modify: `viewer/src/gpu3d/renderer3d.ts`, `viewer/src/gpu3d/surface-pass.ts`, shaders
- Create: `viewer/src/gpu3d/lines3d.ts`, `viewer/src/gpu3d/shaders/line3d.wgsl`
- Test: `viewer/e2e/render3d.spec.ts`

**Interfaces:**
- Consumes: Task 2 renderer; `uniqueEdges`, `facetTriangles`, the slicer's `GpuEdges` and `outline(name)`, `pickColours` of the legend (the 2D tag colours in `gpu/style.ts`).
- Produces: `setEdges`, `setTags`, `pick` behaving as below.

Edges: the boundary triangles' unique edges and the cut's edges, faded by the same size rule as the
slice (`line.wgsl`), depth-tested with a small bias so they sit on the surface. Walls: the tag's
triangles tinted in the tag colour at alpha 0.5 over the field (surface fragment knows its tag
bits), the tag's cut outline drawn on the cut face. Pick: render the frame's depth, read one
texel at the pointer (copy to a 1x1 buffer), unproject; undefined for background.

- [ ] **Step 1: Failing e2e:** `edges fade with size` (zoomed out the edge pixels' alpha < zoomed in); `a wall tints its faces and outlines the cut` (portal_wall on the lobule fixture: tinted pixels on its faces, outline pixels on the cut); `a pin lands on the surface` (pick the centre pixel of a face looking straight at it: returned point within one pixel's um of the face point, and on the cut face equals the plane position on the axis to 1e-3 um).
- [ ] **Step 2: Run** the spec; expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the spec and the 2D specs; expect PASS.
- [ ] **Step 5: Commit** `feat(viewer): edges, walls and picking in the 3D view`.

### Task 4: The 3D view in the viewer shell

**Files:**
- Create: `viewer/src/ui/MeshView3d.vue`, `viewer/src/ui/orbit-link.ts`
- Modify: `viewer/src/ui/SliceBar.vue` (the 2D slice / 3D switch, flip, clip on/off, mode menu), `viewer/src/ui/ResultViewer.vue` (view state, URL), `viewer/src/ui/panel.ts` if the pin path needs it, `viewer/src/element.ts` if it maps URL parameters
- Test: `viewer/e2e/shell3d.spec.ts` (new tests appended; existing ones unchanged), `viewer/test/orbit.test.ts`

**Interfaces:**
- Consumes: Tasks 1-3.
- Produces: `class OrbitLink { get current(): Orbit | undefined; set(o: Orbit, from?: object): void; reset(): void; on(fn: (o: Orbit, from: object | undefined) => void): () => void }`; URL parameters `view=3d`, `mode=cutaway` (only value accepted until PR 2/3; others fall back to cutaway with the warning line the viewer uses for bad parameters), `cam=` (Task 1 format), `clip=on|off`, `side=below|above` (the kept side; `below` the default).

Pointer: left drag orbits (`orbitBy`), wheel and pinch zoom (`zoomBy`, factor 1.1 per wheel notch as the 2D view), right drag or two-finger drag pans, double click or double tap resets to `defaultOrbit`, a click without moving pins via `pick` (the existing `addPin` path and 3D point location for the time course). Pins drawn as the existing numbered markers placed at the projection of their 3D point, hidden when behind the surface (depth test via `pick` result distance). The switch only shows for a 3D result. Keyboard: the existing pan/zoom keys move the orbit (arrows orbit, +/- zoom).

- [ ] **Step 1: Failing e2e** in `shell3d.spec.ts`: `the switch shows for 3D only`; `3D view opens from the URL with camera and clip`; `turning one panel turns all`; `double click resets the view`; `a click pins a 3D point and its time course appears`; `thin slab fills the panel` (75 um slab: the drawn pixels span >= 80 % of the panel width at the default view); `switching views keeps pins and releases buffers` (10 switches 2D<->3D: pins unchanged, `liveSlicers().length` unchanged); `the slice controls move the clip` (slider change moves the cut face, URL `slice=` updates); screenshots at 1280 and 390 px light and dark saved under `test-results` for review.
- [ ] **Step 2: Run** `npx playwright test --project=e2e e2e/shell3d.spec.ts`; expect the new tests FAIL, old PASS.
- [ ] **Step 3: Implement.** Layout of the new controls in the slice bar at 1280 and 390 px is the implementer's, matching the existing bar's style (`controls.css`).
- [ ] **Step 4: Run** the full viewer e2e project and `npm test`, lint, typecheck; expect PASS. Look at the screenshots; fix anything off.
- [ ] **Step 5: Commit** `feat(viewer): a 3D view beside the 2D slice, orbit camera shared by the panels`.

### Task 5: Perf gates, docs 3D example, live demo, PR 1

**Files:**
- Create: `viewer/e2e/view3d.perf.ts`
- Modify: `viewer/e2e/live.spec.ts` (append), `viewer/e2e/site.spec.ts` (append), the docs 3D example page (`docs/examples/` page added by #22 that embeds the 3D result) and its link to open `view=3d`, the live demo's 3D slab start view, `docs/` viewer usage text, `viewer/README` or docs page listing URL parameters

**Interfaces:**
- Consumes: Tasks 1-4.

- [ ] **Step 1: Failing tests:** perf `turning the seven lobules < 16 ms per frame` (median of 60 frames orbiting, timestamp queries or `draw()` resolution times); `clip move at 10^6 tets < 100 ms` (generated box mesh as `slice.perf.ts` does); `2e6 reported` (logs, no gate). Live e2e `3D follows a growing run` (live slab in 3D: new times update the picture, camera unchanged). Site e2e `the 3D example opens in the 3D view`.
- [ ] **Step 2: Run** them; expect FAIL.
- [ ] **Step 3: Implement** the docs and live demo wiring (3D view the default for 3D results on the docs example and the live slab; the 2D slice one click away); write the URL parameters into the viewer docs.
- [ ] **Step 4: Run** the perf project locally (machine check first, heavy wrapper), the full e2e project, `scripts/check.sh --fast`, the strict docs build; screenshots 1280/390 light/dark of the example and the live slab looked at. Fix anything off.
- [ ] **Step 4b: The tree volume.** Open the result/2 store of the vessels GED run (553,482 tets,
  100 x 100 x 20 mm block, coordinates up to 1e5 um; path from the controller) in the 3D view
  locally: cutaway through the block, the terminal walls tinted, a pin's time course; turning
  timed (report it beside the 16 ms gate). Screenshots looked at; nothing of it committed.
- [ ] **Step 5: Commit** `feat(docs): the 3D example and the live slabs open in the 3D view`; then the controller opens PR 1.

### Task 5b: The vessel tree example on the site

Added 2026-12-02 by the user's request: the docs site shows the vessel-tree simulation (the
gadoxetate study of #23, `testdata/studies/vessels/vessels_10_ged.study.json`, 553,482 tetrahedra)
interactively in the 3D view, beside the 3D lobule example.

**Files:**
- Create: `scripts/examples/vessels_ged.sh` (reproduces the store on a large machine: build, run, pack, sha256)
- Modify: `.github/workflows/docs.yml` (fetch the store, verify its sha256, bundle it as its own page), `scripts/viewer/bundle.sh` if it needs a page name or example option, `docs/examples.md` and `docs/viewer.md` (the page, a link opening `view=3d` on `SI` at 300 s with the clip through the terminal beads), `viewer/e2e/site.spec.ts` (append)

The store is too long to run on every docs deploy (about 1 h on a CI runner), so it is computed once
on a large machine and published as an asset of a GitHub release of slidesim named
`example-vessels-ged-<short sha>` (a prerelease holding only data; its notes name the study, the
commit, the command and the sha256). The docs workflow downloads that asset, checks the sha256 pinned
in the workflow, and fails on a mismatch. A new store means a new release and a new pin.

- [ ] **Step 1: Failing test:** site e2e `the vessel example opens in the 3D view` (the page loads the store, the 3D view draws, the time bar has 7 times, the walls A_terminal, P_terminal, V_terminal and block are listed, console clean).
- [ ] **Step 2: Run** it against a local bundle of the store; expect FAIL.
- [ ] **Step 3: Implement** the script, the workflow steps and the docs.
- [ ] **Step 4: Run** the site e2e against a local bundle (the store from /home/mkoenig/results/slidesim/vessels-ged-*), the strict docs build; screenshots 1280/390 light/dark looked at.
- [ ] **Step 5: Commit** `feat(docs): the vessel tree example in the 3D view`; the controller creates the release with the asset before PR 1 opens.

## PR 2: iso-surfaces

### Task 6: Vertex averaging and marching tetrahedra

**Files:**
- Create: `viewer/src/gpu3d/average.ts`, `viewer/src/gpu3d/iso.ts` (CPU reference), `viewer/src/gpu3d/iso-pass.ts`, `viewer/src/gpu3d/shaders/iso.wgsl`
- Test: `viewer/test/average.test.ts`, `viewer/test/iso.test.ts`, `viewer/e2e/iso.spec.ts` (+ harness page if needed)

**Interfaces:**
- Produces: `vertexAverage(mesh: Mesh, cells: Float64Array): Float64Array` (volume-weighted, NaN cells skipped, a vertex with only NaN cells NaN); `isoTriangles(mesh: Mesh, nodal: Float64Array, level: number): Float32Array` (CPU, xyz per vertex); `class IsoPass { constructor(device: GPUDevice, slicer-shaped mesh buffers); extract(nodal: GPUBuffer, levels: readonly number[]): void; draw(pass: GPURenderPassEncoder): void; readTriangles(level: number): Promise<Float32Array> }`.
- [ ] **Steps:** tests `average of a constant is the constant`, `average weights by volume`; `iso of a linear field is the exact plane` (box, f = x + 2y + 3z, level 1000: every vertex satisfies f within 1e-9 relative, total area equals the analytic polygon area to 1e-9); e2e `GPU iso equals the CPU reference` (same triangle set, area to 1e-5 relative). Fail, implement (per-tet case table, compacted output as the slicer does), pass, commit `feat(viewer): iso-surfaces by marching tetrahedra on the GPU`.

### Task 7: Iso mode in the viewer

**Files:** `viewer/src/gpu3d/renderer3d.ts`, `viewer/src/ui/MeshView3d.vue`, `viewer/src/ui/SliceBar.vue` or `ToolBar.vue`, `viewer/src/ui/ColorLegend.vue`, `viewer/e2e/shell3d.spec.ts`, `viewer/e2e/view3d.perf.ts`, docs.

**Interfaces:** `Renderer3d.setMode(mode: Mode3d): void`, `Renderer3d.setIso(levels: readonly number[]): void`; URL `mode=iso`, `iso=<v1>,<v2>,<v3>` per panel in panel order separated by `;`.

- [ ] **Steps:** e2e `iso levels default to 25/50/75 % of the range`; `an edited level stays in units when the range changes`; `the boundary is see-through by the opacity slider`; `iso colours are their levels` (pixel of a flat-lit iso face equals colormap(level) times the light term within 2/255); `the legend says averaged to the vertices for cell values`; `a level outside the field draws nothing`; perf `iso level change at 10^6 tets < 200 ms`. Blending: boundary drawn last, depth-tested, without depth write, over opaque iso-surfaces. Fail, implement, pass, screenshots, docs, commit `feat(viewer): the iso-surface mode`; the controller opens PR 2.

## PR 3: volume

### Task 8: Resampling into a 3D texture

**Files:** `viewer/src/gpu3d/resample.ts` (CPU reference), `viewer/src/gpu3d/volume-pass.ts`, `viewer/src/gpu3d/shaders/resample.wgsl`, tests `viewer/test/resample.test.ts`, `viewer/e2e/volume.spec.ts`.

**Interfaces:** `gridFor(box: Box3, maxBytes: number): [number, number, number]` (voxel counts following the box aspect, r16float, total <= 256 MiB including the ray-march targets); `resample(mesh: Mesh, nodal: Float64Array, grid: [number, number, number]): Float32Array` (CPU; NaN outside the mesh); `class VolumePass { resample(nodal: GPUBuffer): void; texture: GPUTexture }` (one thread per tetrahedron writes the voxels inside its box by barycentric interpolation).

- [ ] **Steps:** tests `grid follows the aspect` (1000x1000x75 box: z count about 0.075 of x); `memory stays under 256 MiB` for the 2e6 example box; e2e `the texture of a linear field matches the field at its samples` (within f16 precision); fail, implement, pass, commit `feat(viewer): the field resampled into a 3D texture on the GPU`.

### Task 9: Volume mode in the viewer, PR 3

**Files:** `viewer/src/gpu3d/shaders/volume.wgsl`, `renderer3d.ts`, `MeshView3d.vue`, `shell3d.spec.ts`, `view3d.perf.ts`, docs.

**Interfaces:** `setMode('volume')`; URL `mode=volume`.

Ray march front to back from the box entry to exit (or the clip plane), step half a voxel's
smallest edge; sample alpha = opacity slider times t^2 (t the position in the colour range,
clamped 0..1) per unit step length normalised to the voxel size; early exit at alpha 0.99.

- [ ] **Steps:** e2e `a uniform low field is transparent`; `the clip plane cuts the cloud`; `the opacity slider scales the cloud`; perf `volume time step at 10^6 tets < 500 ms`, 2e6 reported; screenshots; docs; commit `feat(viewer): the volume mode`; the controller opens PR 3.
