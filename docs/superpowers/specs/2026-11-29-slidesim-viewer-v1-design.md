# slidesim: viewer v1

Status: written while the user was away (2026-11-29). It follows the master design
(`2026-11-24-slidesim-design.md`, sections Viewer and milestones 4-5) and the M4 design (result/1,
mesh-native plus optional raster). Every decision those documents do not already make is marked
as a ruling, with what it costs if wrong.

## Intent

Results of slidesim are explored in a web viewer. It shows the simulated fields and cell values on
the mesh over time, and lays them over the slide they came from. One viewer serves both sources the
user asked for: precalculated runs (a `result.zarr` written by `slidesim run`) and live simulations
running in the browser (the wasm build, now on all cores). Today the only view is the lobule demo,
a Canvas2D page that draws the latest frame of a live run without a time axis, zoom or slide.

## Decided by the master design (not reopened)

- Own WebGPU viewer in TypeScript, with a Vue 3 shell and Vite: the stack of sbmlsim-web.
  ParaView/VTK stays the offline route for publication renders.
- Two sources behind one interface:
  - **remote:** Zarr v3 chunks of result/1 and of the slide pyramid (OME-Zarr from slideviz);
  - **live:** the wasm fields in memory, under the same result/1 names.
- Fetch only the chunks the view needs, at the level of detail of the view.
- 2D: pyramid navigation, slide channel layers, mesh and fields with opacity and colormaps, time
  scrubbing and playback. 3D comes later (milestone 7).
- Prior art: Neuroglancer.

## Goals

1. `viewer/` opens a result/1 store by URL and shows any field or cell value on the mesh at any
   written output time. It has:
   - pan and zoom from the whole scene down to single fine triangles;
   - a time slider and playback;
   - a colormap, range (auto per time, auto over all written times, or fixed) and opacity;
   - mesh edges and tag outlines (portal and central veins) as toggles;
   - a probe: hover shows the value under the cursor, and a click pins a point whose time course
     is plotted.
2. The same viewer runs a live simulation: the lobule parameters and the study of today's demo,
   on the kernel pool. Frames appear as they are computed, and the time slider covers the times
   computed so far.
3. With a slide pyramid (OME-Zarr), the slide is drawn under the mesh of a remote result of a slide
   scene, aligned in micrometres. Brightness, contrast and opacity can be adjusted, and only the
   visible tiles of the needed level load. Live results (generated lobules) have no slide.
4. A store that is still being written (`written < times.length`) opens. Its time slider ends at
   the last written time, and it can be refreshed.
5. The published docs site has the viewer with an example result (generated in CI) and live mode,
   and the lobule demo page becomes this viewer. That follows the user's rule of no parallel old
   paths.

## Non-goals

- 3D, slice planes, volume rendering (milestone 7).
- The optional result/1 raster pyramid. The viewer draws the mesh at every zoom. Ruling: the raster
  stays for other consumers; the mesh is exact and small enough for v1 scenes (rings 2 has about
  10^5 fine triangles). Cost if wrong: very large slide-field meshes need the raster at low zoom,
  added later behind the same source interface.
- Editing scenes or studies beyond the live lobule parameters. Comparing two runs side by side.

## Anti-goals

- A viewer whose look differs between light and dark mode or between the live and remote sources.
- Downloading whole stores: one output time of one field is one chunk, and only that loads.
- Visual defects: seams between pyramid tiles, colour banding, blurry text, or layout jumps while
  a run streams in.

## Rulings on what the master design leaves open

| Question | Ruling | Cost if wrong |
|---|---|---|
| Where it lives | `viewer/` in the slidesim repository: a Vite app plus a library entry (`@slidesim/viewer`, the `<slidesim-viewer>` custom element, the way sbmlsim-web ships `*.ce.vue`). Not published to npm in v1. | A move later if other projects embed it. |
| Zarr reader | `zarrita` (Zarr v3, zstd through its codec registry), pinned. No own reader. | A swap behind the source interface. |
| Graphics fallback | WebGPU only. A browser without it gets a clear message naming the supported browsers. Ruling: WebGL2 would double the renderer for a shrinking set of browsers. | Users on browsers without WebGPU (for example Firefox on Linux, if it still lacks it) lose the live demo that runs today in Canvas2D. |
| GPU precision | Vertices are uploaded relative to the scene's centre in f32, and the view transform carries the offset. That avoids seams at slide-frame magnitudes (about 3e4 um). | None. |
| WebGPU in CI | Playwright Chromium with WebGPU on SwiftShader. If that does not run on the GitHub runner, the WebGPU end-to-end tests run in `scripts/check.sh` only and CI runs the unit tests, following the fast-CI policy. | Less CI coverage of the renderer. |
| Rendering | Fields: one draw of the fine mesh, per-vertex value buffer, colormap as a 1D texture in the fragment shader (linear interpolation within triangles, exact P1). Cell values: flat per fine triangle through `mesh/element`. Slide: textured tile quads per pyramid level. Edges and tags: line passes. | Little. |
| Colormaps | viridis (default), cividis, magma, a diverging map (for changes), and grey. 256-entry tables as data, the same ones the demo uses today. | Little. |
| Time course of a pinned point | Read from the per-time chunks the viewer already loads; for the remote source, the missing times load on demand at a bounded concurrency. Drawn as a small SVG plot in the shell, styled with the sbmlsim-web theme tokens (copied, not a dependency). | A dependency on sbmlsim-web later, if its plot becomes a package. |
| Slide alignment | The micrometre frame of slide scenes is the H&E level-0 frame by construction (the slideviz polygons: um = level-0 pixel index × pixel size). The pixel convention is checked against the polygons README and written down; result/1 rasters use pixel centres at (c + 0.5) h. A new optional `scene/1` field `slide: { name, um_per_px }` (contract change at the root: contracts, schemas, `slidesim run` carries it into the result/1 attrs) says that a scene lives in a slide's frame and gives its level-0 pixel size. Slides are private data, so their location is never in the contract: the user opens one with `?slide=<url>`, and the viewer checks its level-0 pixel size against `slide.um_per_px` and refuses a mismatch with a clear message. Results without `slide` show no slide layer. | One contract field more. |
| Slide format | Both OME-Zarr 0.4 on Zarr v2 (bioformats2raw layout: the `bioformats2raw.layout` root, series 0 is the image, other series such as label images are ignored) and OME-Zarr 0.5 on Zarr v3. Axes of size 1 (t, z) are dropped. Codecs: blosc, zstd and the v2 compressors through zarrita's codec registry (numcodecs). Scale-only transforms are the common case, and a translation is applied when present. | Exotic layouts are refused with a message. |
| Slide display | RGB brightfield (H&E, uint8, interleaved or channel axis) with brightness, contrast and opacity. Single-channel images in grey with a window. Per-channel colour composites (fluorescence) are left to a later version. | A user with fluorescence slides waits. |
| Slide test data | Synthetic pyramids generated by a script in `viewer/scripts/`, in both formats (0.4 v2 bioformats2raw layout with blosc, and 0.5 v3 with zstd), RGB, 3 levels, 1024 px. There is no real slide on the site, because the slides are private. A local real-slide check is documented and run by hand (`?slide=` against a local static server with CORS). | The tests do not cover all of a real slide's metadata quirks. |
| Example result on the site | The docs workflow gets a job that builds the native slidesim against the native deps cache of `ci.yml` (same key; built on a cold cache) and runs `testdata/studies/lobules/spt_1h.study.json` on the default lobule scene with outputs every minute for 30 min (a viewer study file added next to it). The store is published next to the viewer. Nothing is committed. | CI time on a cold cache. |
| Test fixtures | A small synthetic result/1 store is written at test time by a script with zarrita, following `docs/contracts.md`, for the fast tests in CI. The test against a store from `slidesim run` runs where the native binary exists (`scripts/check.sh`). | None. |
| Live mode | It reuses `docs/demo/lobule/worker.mjs` and the kernel pool (browser multi-core plan). The live source is fed by the worker's frames, and the pool and isolation rules of that plan apply. | None beyond that plan. |
| Tooling | The sbmlsim-web versions: Vue 3.5, Vite 8, TypeScript 5.9, vue-tsc, vitest, Playwright, eslint with typescript-eslint and eslint-plugin-vue, prettier. `wasm/js` moves to the same TypeScript. | Little. |

## Design

- **Source interface** (`viewer/src/source/`): `ResultSource` with `meta` (result/1 attrs), `mesh`
  (vertices, triangles, element, tags), `times` and `written`. It also has `field(id, t)` and
  `cells(name, t)`, which return `Float64Array` promises, and a change event.
  - `ZarrSource(url)` reads a result/1 store.
  - `LiveSource(worker)` collects the worker's frames.
  - `SlideSource(url)` reads an OME-Zarr pyramid, with `tile(level, row, col, signal?)`, which
    returns the tile's pixels as RGBA (RGB as they are, grey in its window). Per-channel
    composites (fluorescence) come later, with a per-channel tile then.
- **Renderer** (`viewer/src/gpu/`): a WebGPU device and context per canvas.
  - The layer passes are drawn in order: slide, mesh values, edges, tags, probe marker.
  - A view transform takes micrometres to clip space.
  - Level of detail for the slide is the pyramid level whose pixel size is closest to, and not
    coarser than, the screen pixel size.
  - Resizes and device-pixel ratio are handled exactly (no blur), and a lost device is recreated.
- **Shell** (`viewer/src/ui/`, Vue 3): the toolbar (source, layer, colormap, range, opacity,
  toggles), the time bar (slider, play/pause, speed, current time with units), the legend, the
  probe readout, the time-course plot, and the live panel (lobule parameters, start/stop, mode
  and cores). Light and dark themes come from tokens. The layout holds from 390 px wide up.
- **Pages:** `docs/viewer/` (remote, with `?result=` and `?slide=` URL parameters, defaulting to the
  example) and `docs/demo/lobule/` (live). Both are the same app with a different initial source.

## Tests

- Unit (vitest):
  - colormap tables and range modes;
  - level-of-detail selection;
  - view transforms;
  - `ZarrSource` against a store written by `slidesim run` in the test setup (the default lobule,
    a few output times): its arrays are bitwise equal to the store's `zarr` contents read
    independently, and a partially written store gives `written`;
  - `SlideSource` against the synthetic pyramid.
- End to end (Playwright, Chromium with WebGPU enabled through SwiftShader):
  - The remote page opens the example, draws a non-uniform field, scrubs to another time and
    changes the pixels. The probe value under a known vertex equals that vertex's value in the
    store to 1e-6 relative (colour readback is not the check: the probe reads the data).
  - The live page runs 5 min of the lobule and fills the time bar.
  - The slide page draws the synthetic pyramid tiles without seams (pixel checks along tile
    borders).
  - The page works at 390 px wide without horizontal scroll, and without console errors.
- Pixel review by eye at 1280 and 390 px, light and dark, recorded in the report.

## Left to the builder

The component structure, the shader code, the GPU buffer layouts, the state management (plain Vue
reactivity is enough), the wording and the exact layout within the stated controls.
