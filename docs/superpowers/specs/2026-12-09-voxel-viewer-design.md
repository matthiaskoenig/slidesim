# A viewer for the voxel engine: streamed pyramids, VTK-like layers on top

Status: for the user's review, 2026-12-09 (builder check done; calls marked under "Settled by the designer").

## Intent

The voxel engine writes `result/3` stores (docs/methods/voxel/store.md): OME-Zarr multiscale pyramids of every
field per output time, the properties (pressure, tissue and lumen fractions), the vessel pieces with their lumen
concentrations, and the totals. A hepatobiliary run at 200 um is 8.4 GB (25 million voxels, 181 output times);
at 100 um 20 GB (200 million voxels); the goal grids reach about 1.6e9 voxels at 50 um. Today's viewer reads
`result/2` (tetrahedral meshes) and refuses `result/3`.

The user wants a separate viewer built for voxel speed: lightning fast on extremely large numbers of voxels,
streaming the pyramids the way a slide viewer streams tiles, with a lot of VTK-like elements on top of or
integrated with the voxel view: pressure lines, flows, vessel tubes, iso-surfaces, cut planes, arrows, legends and
time courses, reusing the earlier 3D components as alternative views where they fit. It must be general: any
voxel study, not only the bile runs (user, 2026-12-09).

## Goals

1. Open any `result/3` store, local or remote, and show a first picture within the budgets below whatever the
   store's size: the cost of a frame and the memory held depend on the screen and the budget, never on the voxel
   count.
2. A volume view (ray marching) and three orthogonal slices of any field or property at any output time, each
   region drawn from the level whose voxel projects to about one screen pixel, finer bricks loaded as the user zooms
   in, coarser ones drawn until they arrive; a frame never waits for data.
3. Time: a slider, playback, and prefetch of the next times at the levels on screen.
4. Several fields side by side (for example `ged`, `cells.ged`, `ged_bile`, `mri`) as synchronized panels sharing
   camera, slices, time and probe.
5. VTK-like layers, each switchable per panel:
   - vessel trees as tubes from `vessels/`, coloured by the lumen concentration of the shown field per piece, the
     tree (A, P, V, B) or the flow; the biliary tree in its own style;
   - pressure lines: iso-lines of `pressure` on the slice planes, and pressure iso-surfaces in 3D;
   - iso-surfaces of any field (levels per panel);
   - flow: Darcy flow lines (streamlines) and arrows in the tissue, from a stored velocity field (below);
   - cut planes / cutaway of the volume;
   - colour legends, a probe readout (value of every panel's field at the pointed voxel), and the time courses of
     `totals/` (amounts, excreted amount, region curves, MRI signal) beside the view.
6. Images (`mri`, `ct`) as fields like any other.

## Non-goals

- Editing studies or running simulations from the viewer (the live wasm mode stays in today's viewer).
- Tetrahedral `result/2` stores: today's viewer keeps them.
- A WebGL fallback (the user chose WebGPU for speed, 2026-12-09).
- Server-side rendering.

## Anti-goals

- A frame or the UI waiting on a download or a decode.
- GPU or host memory growing with the store: every cache has a fixed budget.
- Copies of the same component in two viewers: shared code lives once.
- A pretty picture that misstates the data: every colour maps to a stated value range; a region drawn from a coarse
  level says so (the level shows in the probe readout).

## Constraints

- WebGPU (Chrome, Edge, recent Safari); the page says so where it is missing, as today's viewer does.
- The store's layout is the contract: 64^3 chunks at one time each, shards of up to 4 chunks per axis with a
  crc32c index, `bytes` + zstd level 3, float32 with NaN fill, all-NaN chunks absent, per-level value ranges in
  the attributes; an image may be absent at a time or level (`voxel.images`).
- Stores are read over HTTP range requests (any static server, GitHub Pages for small examples, a lab server or
  cloud bucket with CORS) and from a local folder (File System Access API) without a server.
- The existing viewer's tooling: Vite, Vue 3, TypeScript, zarrita, vitest, Playwright (SwiftShader for correctness
  in CI, real GPU for the timing gates).

## Approaches

1. **A separate voxel app with a shared core package (chosen by the user).** A new app beside `viewer/`; the pieces
   that do not depend on the mesh (WebGPU device sharing, colormaps, orbit camera, vessel tubes, legends, time
   courses, probe readout, frame loop) move into a shared package both apps import. The voxel renderer is written
   for bricks of a regular grid. Speed is not traded against the tet viewer's needs.
2. **Extend today's viewer.** One app and one deploy, but its 3D passes assume tetrahedra (resampling tets to a
   texture, marching tetrahedra, tet cut planes, per-cell arrows); the voxel path would carry those seams. Rejected
   by the user in favour of 1.
3. **vtk.js.** Mature widgets, but WebGL, a scene graph built for meshes that fit in memory, and no streamed
   multiscale volume; it is the comparison in `viewer/bench`, not the base.

## How it is built (decided)

**Layout.** The voxel viewer is a second app of the `viewer/` package: its code in `viewer/voxel/`, its own entry
(`voxel/main.ts`), custom element (`<slidesim-voxel-viewer>`), build output (`dist/slidesim-voxel-viewer.js`) and
pages, sharing the package's tooling (Vite, vitest, Playwright, lint, CI job). It imports the grid-independent
modules of `viewer/src/` (WebGPU device sharing, colormaps, orbit camera, vessel tubes, LRU, frame loop, legends,
plots) directly, so nothing is copied and today's viewer is untouched. (Designer's call at planning, replacing the
separate `viewer-core/` package and root npm workspace first drafted: the same sharing with no move of today's
code, no change to CI's install, and one test setup.)

**Store access.** One zarrita store interface with two backends: HTTP with range requests (shard index first, then
the chunk's byte range) and a local folder (File System Access API, Chrome and Edge). Shard indexes are cached per
shard; chunks are fetched by range, never whole shards.

**Bricks and the cache (virtual texturing).** A brick is one 64^3 chunk at one level and time. Decoding (zstd, the
float32 bytes) runs in a pool of workers (wasm zstd). Decoded bricks go into a GPU atlas: one 3D texture of fixed
size (r16float for fields with a per-store scale, or r32float when the range needs it; a budget setting, default
1 GiB of GPU memory) holding bricks with a one-voxel apron for filtering, plus a page table per level and time
(a small 3D texture or storage buffer mapping a brick's coordinates to its atlas slot, or to "absent, use the
parent"). An LRU evicts bricks not drawn recently. A host cache of compressed chunks (budget, default 2 GiB) keeps
recently fetched data for time scrubbing.

**Requests.** Each frame computes, per panel, the bricks it wants: the level whose voxel is about one screen pixel
(a slice plane's footprint, or the ray marcher's footprint at the brick's distance), coarsest first, then nearest
the view centre first; requests above the budget are dropped; in-flight requests for bricks no longer wanted are
cancelled. Absent chunks (all NaN) are recorded so they are not requested again.

**Volume.** A ray marcher in a fragment or compute shader steps through the page table, sampling each brick at the
finest resident level for its footprint (falling back to the parent when a brick is missing), with transfer
functions per panel (colormap, opacity ramp) and empty-space skipping from the per-brick value range. A low-
resolution pass draws while the view moves; a refining pass completes when it rests.

**Slices.** Three orthogonal planes sample the same atlas at the level matching the zoom; a slice view in 2D shows
one plane full screen as a slide viewer would.

**Overlays and alternative views.**
- Tubes: today's tube renderer on `vessels/` (start, end, radius, tree, flow), coloured per piece from
  `vessels/<field>` at the current time.
- Pressure lines on slices: drawn in the slice shader from the `pressure` property (iso-lines at chosen levels).
- Iso-surfaces: marching cubes per resident brick in a compute shader at the brick's level, re-run when the time,
  level or iso value changes; triangles kept per brick in a fixed-size buffer.
- Flow: the engine writes a velocity property (below); flow lines are traced on the GPU (RK4 through the atlas)
  from seeds on a plane or around a picked point, drawn as lines or tubes; arrows glyph the velocity on a coarse
  level of the slice.
- Cutaway: a clip box or plane applied in the ray marcher and the iso-surfaces.

**Engine change for flows.** The store gains `properties/velocity` (axes c,z,y,x, three components, um/s): the
Darcy velocity at each voxel centre from the tissue's face fluxes of the blood problem, averaged to coarser levels
weighted by the tissue volume. With bile it also gains `properties/pressure_bile` and `properties/velocity_bile`
from the bile problem's solution (the engine solves it; today's store keeps only the blood's pressure). All are
written once per run (the perfusion is steady). `result/3` gains these properties in place (no released reader
depends on its property list; the project breaks contracts without compatibility paths); a store without them
opens with the flow and bile-pressure layers switched off and a note saying why. This is a voxel engine task with
its own tests (a uniform flow channel gives the analytic velocity at every level). The test stores are rerun after
it lands.

**UI.** Panels in a grid that adapts to the number of selected fields (as today's viewer does for variables),
one time bar, a layer menu per panel, legends, the probe readout, the totals plot. Light and dark themes as today.

## Budgets and gates

Measured on this workstation's GPU in the local `perf` project, as today's viewer does; correctness in CI on
SwiftShader with small generated stores.

| Gate | Budget |
|---|---|
| First picture of a store (coarsest levels, local folder) | 1 s |
| Frame while turning, any store size, 4 panels | 16 ms |
| New time, coarse picture | 100 ms; full detail on screen within 1 s (local) |
| Slice move | 50 ms coarse; full detail within 500 ms |
| GPU memory held | at most the atlas budget plus 128 MiB |
| Host memory held | at most the chunk cache budget plus 512 MiB |
| Iso-surface level or time change (resident bricks) | 200 ms |
| Flow lines from a seed plane (256 seeds) | 200 ms |

Test stores: the bile run at 200 um (8.4 GB, local), a 100 um bile run (20 GB, local copy) as the stress case, and
small generated stores in CI (an analytic field across several levels, absent chunks, absent image levels).

Correctness: a slice at level 0 equals the stored chunk values exactly; a coarse level's sample equals the stored
coarse value; the probe reads the stored value and states the level; tubes match `vessels/`; a uniform channel's
flow lines are straight and its arrows equal the analytic velocity.

## Settled by the designer (open to correction)

- **The atlas is r32float.** Concentrations span many orders of magnitude (`ged` from 5e-27 to 0.5 mM in the bile
  run), so a half-float atlas with one scale per field would lose the low end that a log colour scale shows. The
  default 1 GiB holds 268 million voxels, about 1000 bricks of 64^3. The probe reads the decoded brick's float32
  value.
- **Colour ranges.** A field's default range is over all output times, from the per-level ranges of the coarsest
  level written at every time (level-0 ranges exist only at the times that level is written); the user can pin a
  range, switch it to the current time, and choose a linear or a log scale (log by default for concentrations
  whose range spans more than three decades). The legend states the range and the scale.
- **"Full detail"** in the gates means the finest level the store holds at that time and place
  (`voxel.images` may write level 0 at a few times only, as the 200 um bile run does); the probe and a corner note
  state the level drawn.
- **Several stores at once.** Panels may show fields of different stores (for example a bile run beside the run
  without bile); every cache, page table and request is keyed by store, field, level and time. Stores shown
  together must share the grid, or the panels say they cannot be synchronized.
- **Alternative views.** The view modes of today's 3D viewer are offered on voxels: volume, iso-surfaces,
  cutaway, slices with contour lines, arrows, tubes, and the flow toolbar (flow lines, arrows, pressure lines),
  plus a 2D slice view. Grid-independent code is shared; the mesh-based passes get voxel counterparts.
- **Shared code is imported, not moved** (see Layout): nothing exists twice, and `viewer/`'s gates stay unchanged.
- **Deployment as today's viewer.** The voxel viewer builds as a custom element and a standalone page, keeps its
  view state in the URL, gets a docs example page with a small store generated in CI (set 10 bile at 1000 um, a few
  MB), and runs in the existing docs and ci workflows. Large stores open from a local folder or a URL. Today's
  viewer's refusal of a `result/3` store links to the voxel viewer.
- **Test stores.** The 200 um bile run (local, 8.4 GB) and one 100 um bile store copied from hu-hpc
  (`/lustre/biologie/koenigmx/slidesim-t15/runs/bile/10-100um/result.zarr`, 19.7 GB) to /datam2 for the local
  timing gates; small generated stores in CI. A 50 um store is not a gate of this design: the budgets do not depend
  on the voxel count, and the 100 um store exercises the streaming at 200 million voxels.
- **Velocity as a stored property** rather than derived in the browser from the pressure: the face conductances
  are not stored, so the pressure gradient alone gives the wrong flux.
- **Phasing.** PR 1: the store backends, bricks and the atlas,
  volume, slices, time, panels (several stores), tubes, legends, probe, totals, the docs example page. PR 2: the
  engine's velocity and bile pressure properties, iso-surfaces, pressure lines, flow lines, arrows, cutaway, the
  flow toolbar.

## Left to the builder

The atlas's exact format and brick apron handling; the page-table encoding; the worker count; the transfer function
editor's form; the seeding UI of flow lines; the layout of the panels on small screens; the request scheduler's
details within the budgets.
