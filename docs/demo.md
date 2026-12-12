# Lobule demo

[Open the lobule demo](demo/lobule/index.html){ .md-button .md-button--primary }

The demo runs voxstrata in the browser: the browser build of voxstrata (`voxstrata.wasm`, PETSc,
libCEED and Mmg in WebAssembly) meshes a parametric liver lobule in 2D, or a slab of one in 3D,
solves the perfusion and steps the SPT study on it, the transport of the substrate S and the product
P with the SPT cell model in every element. Nothing is sent to a server: the page compiles the cell
model from its SBML with sbmlsim-core's compiler, and the mesh, the flow, the fields and the cells
are computed on your computer, in a worker beside the page. The page is voxstrata's
[viewer](viewer.md) in live mode: every output time appears as it is computed, and the time bar
reaches all of them.

## What it shows

- **Scene**, the control beside the Lobule heading: **2D**, the lobule of the parameters below in
  the plane, or a slab of one lobule in tetrahedra, which the viewer shows in its 3D view, cut by
  the plane of its slice, the 2D slice one click away ([The 3D view](viewer.md#the-3d-view)), and
  whose parameters are fixed (radius 300 um, veins of 30 and 25 um,
  `jitter` 0.1, walls of 20 um and an interior of 50 um): **3D 75 µm**, 75 um high
  (`testdata/studies/lobules3d/slab_h75.scene.json`, 32,035 tetrahedra), whose run takes about
  1.8 GiB of memory, or **3D 150 µm**, the slab of part A of the 3D examples
  ([Example studies](examples.md); `slab.scene.json`, 63,974 tetrahedra), whose run takes about
  3.6 GiB. The browser build may use the whole 4 GiB of a wasm32 memory; a browser which refuses
  to grow it that far (some phones and tablets) ends the run with an out-of-memory error, so the
  75 um slab, which fits in 2 GiB, is the default of 3D. The page's URL keeps the scene:
  `?scene=slab3d` (75 um) or `?scene=slab3d150`.
- **Lobule**: the radius of the hexagonal lobule, the rings of neighbouring lobules (0 to 4: 1,
  7, 19, 37 or 61 lobules), the displacement of the veins (`jitter`, a fraction of the radius,
  with its `seed`) and the radii of the central vein and of the portal veins at the corners
  ([Meshing](methods/meshing.md#ideal-lobules), the `lobules` source of
  [scene/1](contracts.md#mesh-sources)). The page names the tags itself: the area `tissue`, the
  walls `central_wall` and `portal_wall`, the outer boundary `field_cut` and the zonation map
  `zonation`.
- **Mesh**: the element size at the vein walls and in the interior. The default (8 and 30 µm,
  about 3500 triangles) keeps a run light; the examples use 5 and 20 µm.
- **Simulation**: the simulated time. The study is that of
  `testdata/studies/lobules/spt_batched.study.json` ([Example studies](examples.md)): S enters
  at 5 mM through the portal veins, the flow carries it to the central vein, the cells take it up
  and give P back; the cell model runs on the batched kernel with a split step of 30 s, the linear
  solves to `1e-6`, an output every minute. **Cores**: the cores of the run (see
  [On all cores](#on-all-cores)).

**Run** meshes and runs; **Stop** ends the run at once and keeps the output times computed so far.
The panel shows the progress, the mode (the cores of the run, see [On all cores](#on-all-cores)),
the wall time of the run in the cells, in the transport and in all, and where the run is. Its
**Totals** are those of the run's `summary.json` ([Running a study](usage.md#summaryjson)) at the
newest output time: the amount of each field in the lobule and what it received from the cells since
the start (negative: taken up), the number of cells and the inflow through the portal veins (a dash
until the first output time, so that the panel keeps its size while a run starts). The amounts are
in mol with an SI prefix, from amol up (`summary.json` has them in mM·µm³ in 3D, and 1 mM·µm³
is 1 amol: −160 pmol taken up from S in 30 minutes on the 150 um slab), in 2D per µm of the
lobule's thickness (fmol/µm; 1 mM·µm² is 1 amol/µm); the inflow is in µm²/s in 2D and µm³/s
in 3D. Beside it the viewer shows the run as the viewer shows a stored result ([Viewer](viewer.md)):
**Variables** selects one or more fields (P1 values at the vertices, interpolated) or values of the
cells (one per element: the states of the model, its parameters such as `position` from the
zonation, and `protein`), each in a synchronized panel with its own colormap and range (by default
over all times computed), with the lines of the veins and the mesh (on at first), the pressure
lines and the flow arrows of the run's perfusion (on at first, [Pressure lines and flow
arrows](viewer.md#pressure-lines-and-flow-arrows)), the probe under the cursor and the time course
of a pinned point. While the run goes on, the time bar ends at the
newest output time and follows it, until you move the slider back; playback loops over the times
computed so far (the loop toggle beside Play stops it at the last instead). All output times
stay in the page's memory, at most 1 GB of them: a run which would keep more (many rings and a long
duration) is refused once its mesh is made.

On a laptop the default lobule simulates 30 minutes in under ten seconds; each ring of neighbours
multiplies the mesh about seven times, and the time with it. The slab takes about 20 s to mesh
and set up before its first frame, and about a minute for 30 minutes on a desktop's Chromium.
Errors of voxstrata (veins which would
touch, a mesh the mesher cannot make) appear in the panel with voxstrata's message. The viewer
needs WebGPU: a recent Chrome, Edge or Safari (version 26 or later), or Firefox on Windows or
macOS.

## On all cores

The cell models of a split step are independent of each other, so the worker shares them with
kernel workers, by default one core each: "4 cores" is the simulation's worker and 3 kernel
workers. The results are bitwise those of one thread. The transport stays on one thread, so a run
gains less than its cells do: [the browser on all cores](results/2026-11-browser-multicore.md)
has the measurements. The panel shows the mode and the wall time of the run in the cells, in the
transport and in total.

The kernel workers need `SharedArrayBuffer`, which a browser gives only to a cross-origin isolated
page, and GitHub Pages cannot send the headers which isolate it. The demo's own service worker
(`coi.js`, scoped to the demo's folder) adds them: on the first visit the page registers it and
reloads once. Where that does not work (a browser without service workers, some private windows,
`file://`), the page runs on one core and says so: "1 core: page not cross-origin isolated". It
never reloads a second time. Isolation has a rule of its own: every resource of the demo is
same-origin, since `Cross-Origin-Embedder-Policy: require-corp` blocks a font or a script of
another origin which does not opt in.

Three URL parameters of its own: `?workers=N` runs on N kernel workers (N + 1 cores), `?coi=0`
skips the service worker, so the page is not isolated, and `?scene=slab3d` or `?scene=slab3d150`
chooses a 3D slab; those of the [viewer](viewer.md#url-parameters) (`?vars=`, `?pins=`,
`?slice=`, and for a slab `?view=` and those of the 3D view, `?cam=`, `?clip=` and `?side=`)
apply to every run. A turn of the 3D view stays while the frames come in and for the next run of
the same scene; another scene opens in its default view.

## The API under it

The page uses the live API of the browser build (`wasm/js/voxstrata.mjs`, declared in
`wasm/js/voxstrata.d.ts`, see [Contracts](contracts.md#live-api) and [Running a
study](usage.md#in-the-browser)): `lobuleScene` builds the 2D scene of the parameters (the slabs'
scenes are those of `slab_h75.scene.json` and `slab.scene.json`), `createSimulation` creates the
simulation, and each
`step()` advances to the next output time, whose `field(id)` and `cellValues(name)` the worker
(`worker.mjs`) posts to the page, where the viewer keeps them as the output times of a `result/4`
store ([Development](development.md#live-mode)). On an isolated page the worker creates a
`createKernelPool` with `kernel-worker.mjs`, keeps it across runs and hands it to
`createSimulation`. It makes the pool anew when Cores changes or after an error. A pool which does
not start, or cannot take the simulation (then the run is created again without it), leaves the run
on one core with the reason in the mode, and that number of workers is not tried again until the
page is reloaded.

## Building it locally

The site's build in CI puts the browser build and the viewer's build beside the page. Locally:

```bash
scripts/wasm/build.sh --browser              # voxstrata.wasm and sbmlsim-core's modules
npm ci --prefix viewer
scripts/wasm/bundle.sh target/wasm/site      # builds the viewer too
python3 -m http.server --directory target/wasm/site 8000
# open http://localhost:8000/demo/lobule/
```

`bundle.sh` writes the page as the site has it: in `demo/lobule/` of the folder, with the colour
scheme and styles it shares with the viewer's pages in `viewer/`.

A copy of the site built without the bundle (`zensical serve`) has the page but neither the
viewer nor the modules: it says so.
