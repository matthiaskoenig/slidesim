# One viewer for FEM and voxel results: design

Date: 2026-12-11. The user asked (2026-12-10/11) for the voxel viewer to have "basically the same
frontend" as the FEM viewer: the same layout of the interface, probes, the colour map's range, the
edges and the filters; and then decided: "Single viewer interface with option for FEM or Voxel based
simulations. This allows also the comparison." Items marked **(call)** are Claude's calls, open to
correction.

## Intent

Today there are two viewers. The FEM viewer (`viewer/index.html`, `<slidesim-viewer>`, the shell in
`viewer/src/ui/ResultViewer.vue`) has the interface people know: variable chips with Add, a Lines
bar (edges, tag filters, pressure lines, flow arrows, opacities, Fit view), a side panel with a
colour bar and range per variable, the flow legend, the probe and a time course of pinned points,
the run's description, and a play bar. The voxel viewer (`viewer/voxel.html`,
`<slidesim-voxel-viewer>`, `viewer/voxel/ui/VoxelApp.vue`) has a fast WebGPU engine for very large
voxel stores but only a row of selects over each picture, a range in small print and a totals plot.
The two drifted apart because they are two apps. One viewer, with the FEM viewer's interface and
either engine behind each panel, ends the drift and lets an FEM run and a voxel run sit side by side
for comparison (the lobule track's FEM/Voxel comparison builds on it).

## Goals

1. **One shell, one element.** `<slidesim-viewer>` and its page open a result/2 store (FEM), a
   result/3 store (voxel) or a live run, telling them apart by the store's version. The voxel page
   and `<slidesim-voxel-viewer>` go (no compatibility path); the docs site's voxel page becomes the
   one viewer opened on the voxel example.
2. **The FEM viewer's interface for voxel results**, every part of it:
   - Variables: chips with Add and remove, grouped as for FEM (fields, cell values, properties; for
     voxel stores the images: fields, `cells.*`, `mri`, `ct`, velocities, pressures).
   - Lines: edges, tag filters, pressure lines, flow arrows, vessel trees, opacities, Fit view. For a
     voxel store, **edges** are the voxel grid's lines at the level drawn (on slices, and the cut
     faces in 3D), and the **tag filters** are the store's tags: the vessel trees (A, P, V, B) and,
     where the scene has them (the voxelized lobule's portal wall, central wall, outer cut), tag
     outlines from a per-voxel tag image the engine writes (goal 6).
   - The side panel: per variable the colour map and its colour bar with the range modes of the FEM
     viewer (Auto this time, Auto all times, Fixed) plus log, for both kinds of store; the flow
     legend; the tag legend; the probe; the time course of pinned points; the totals; "About this
     run" (one component for both record kinds); the per-variable description (`i`).
   - The slice bar (axis, position, 2D/3D, cutaway/iso/volume, clip, side) and the play bar (play,
     loop, speed, time) as for 3D FEM results, driving the voxel engine's slice, volume and iso
     views, cut, and playback speeds.
3. **Probe and time course on voxel stores.** The probe reads the value of each shown variable at
   the point under the pointer, in um, at the finest level available (and names the level), in every
   view: slices, the cut faces and iso-surfaces in 3D (by the view's pick). Pinned points give a
   time course read from the store across all times (progressively, as the FEM viewer loads frames,
   "Loading n of m times"), at the finest level whose reads stay within a stated budget.
4. **Comparison.** Panels may come from different stores, FEM and voxel alike, in one view:
   - one time (the union of the stores' output times; a panel shows its store's time at or before
     the shown time, and says so when it differs);
   - one camera and slice in um across panels whose geometry overlaps;
   - the probe and the pins at one point in um for every panel; a pin's time course plots one curve
     per store in one plot;
   - linked ranges: panels of the same variable can share one range (a switch in the colour bar).
   Opening: `?result=<url>,<url>` (several stores), each variable chip choosing its store.
5. **Speed stays.** The voxel engine's gates (first picture, turning, new time, slice move, iso,
   playback at 2/s and 10/s, flow, the 118 000 tubes) and the FEM viewer's gates hold in the one
   shell, measured as today.
6. **The store's tags.** The voxel engine writes a per-voxel tag image (`tags`, uint8 or uint16,
   at the levels' alignment) where the scene has tags, with the tag names in the store's metadata,
   so the shell can outline and filter them like the FEM mesh's facet tags.

## Settled after the builder check

- **The tags image is in scope, written by the Rust engine** (`crates/voxel`'s store writer, the
  result/3 contract and its schema via the generator, docs/methods/voxel/store.md). It is optional
  in a store: written where the scene has tags (the voxelized lobule's walls and outer cut), absent
  for vessel-set runs, whose filters are the vessel trees (from `vessels()`, as today). A store
  without the image opens with no tag outlines; that is a property of the run, not a compatibility
  path. The reference runs are made again at the end of this work, so the docs' examples show the
  one viewer at its best.
- **Ranges need no scan.** Every level of a voxel image records its minimum and maximum per output
  time (`VoxelLevel.ranges` in `viewer/voxel/store/meta.ts`); "Auto, this time" takes the shown
  time's, "Auto, all times" the union over times, from the store's metadata alone. The voxel
  viewer's sample of the coarsest bricks (the default linear or log choice and iso levels) stays.
- **The 3D pick (call).** As the FEM viewer's 3D view, the probe takes the first surface under the
  pointer: a cut face, an iso-surface or a vessel tube, by one depth and identity read-back pass run
  on pointer move only (never per frame, so the turning gates do not pay for it). In a volume view
  with no surface under the pointer, the point is where the ray enters the grid's box, and the probe
  says so. On a slice, the point on the plane, as the engine's probe does today.
- **One frame in um, no registration (call).** FEM meshes and voxel grids built from the same scene
  share its frame in um: the lobule scenes and the vessel sets give both engines the same
  coordinates (`grid.min_um` and `voxel_um` for voxels; the mesh's vertex coordinates in um for
  FEM). The shell links camera, slice, probe and pins in that frame. Panels whose boxes do not
  overlap keep their own camera and say so; no registration mechanism.
- **Separate canvases (call).** Every panel has its own canvas, as today; the camera, slice and time
  are shared state, not one composed scene.
- **The URL for several stores (call).** `result=<url>,<url>,...`; a variable names its store by
  index, `vars=S,1:ged` (index 0 is the default and is left out); per-panel parameters follow the
  panels' order, as they do today; pins are points in um and belong to every panel.

## Non-goals

- A difference map between an FEM and a voxel run (resampling one onto the other): later, once the
  side-by-side comparison is in use.
- The slide overlay on voxel results.
- Live voxel runs in the browser: that is the lobule track (its app builds on this shell).

## Anti-goals

- Two shells, or a voxel "mode" that hides half the interface.
- The voxel viewer getting slower: the first picture, turning and playback gates are binding.
- The FEM viewer losing anything it has.

## Approaches

1. **One shell, panels backed by either engine (chosen by the user).** The FEM viewer's shell
   becomes source-neutral: a panel asks its source for variables, times, ranges, a probe at a point
   and a course at a point, and draws through the mesh renderers or the voxel engine.
2. Copy the FEM viewer's components into the voxel app. Quicker first, but two apps again. Dropped.

## How (the parts decided)

- **(call) A source interface both kinds implement.** The shell talks to a `ResultSource` that is
  either a mesh source (result/2, live) or a voxel source (result/3), with capabilities (edges,
  tags, flow, vessels, slide, levels) the interface shows or hides by. The mesh-specific parts
  (locate on triangles and tetrahedra, frames per vertex) stay inside the mesh source and its views;
  the voxel engine and its bricks stay inside the voxel source and its view.
- **(call) One URL grammar**, the FEM viewer's parameters (`result`, `vars`, `pins`, `slice`,
  `time`, `view`, `mode`, `cam`, `clip`, `side`, `iso`, `plines`, `arrows`, ...), extended for the
  voxel engine's extras (`budget`, the per-panel flow lines and vessel style); the voxel page's
  `?store=` and `?v=` go.
- **(call) The voxel engine stays one engine per page**, holding every voxel store's bricks in one
  atlas and drawing each voxel panel's canvas, as today.
- **(call) Probe values come from the bricks.** A probe or pin at a point reads the voxel's value
  from the decoded brick at the finest resident level, fetching it if absent; a course reads one
  brick per time at a level chosen so that the course's reads stay within a budget (stated in the
  docs), and names the level.

## Constraints

- Plain English in docs, comments, commits and PRs; never the em dash; never any agent
  attribution. No backwards compatibility: the voxel page, its element and its URL grammar go, every
  consumer moves (docs site, e2e, perf gates, the reference-run docs' links).
- WebGPU for the voxel engine; the mesh renderers as they are.
- The e2e suites of both viewers keep passing in substance: the voxel page's tests move to the one
  shell, with the same behaviours asserted.
- Screenshots on the machine's GPU, looked at; pixel care.

## Left to the builder

- The order of the work and the PR boundaries (a sensible order: the source interface and the voxel
  source with the shell opening a voxel store; the side panel and probe; pins and courses; the slice
  bar, edges and tags; comparison; the old page removed and the docs site moved).
- How the voxel engine's per-panel options map onto the shell's controls in detail.
- The course budget and the level choice for courses.
