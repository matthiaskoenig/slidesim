# The 3D renderer benchmark

Status: 2026-12-01, slidesim branch `feat/lobule-3d-c` (part C of the 3D lobules, task 4 of
`docs/superpowers/plans/2026-12-01-slidesim-lobule-3d-c.md`). The viewer shows a 3D result as a
2D picture of an axis-aligned slice. This benchmark decides who computes and draws that slice: the
viewer's own WebGPU passes, with the slice computed on the CPU or on the GPU, or vtk.js, on the
Kuhn box of 2,058,000 tetrahedra and of 998,250.

Verdict:

- **B, the slice in a WebGPU compute shader drawn by the viewer's own passes, wins.** A slider move
  on 2.06 x 10^6 tetrahedra is drawn in **4.9 ms** on the machine's GPU, against 18.3 ms for A (the
  CPU slicer in a worker) and 31.8 ms for vtk.js (C); on 10^6 tetrahedra in **4.6 ms**, against
  11.3 ms and 23.4 ms. Every candidate meets the spec's 100 ms per slice at 10^6 tetrahedra, on the
  GPU and on SwiftShader.
- **The rule:** the shortest slider move among the candidates which keep every 2D feature and meet
  100 ms at 10^6 tetrahedra is B's; vtk.js is 6.5 times slower than B at 2 x 10^6 (5.1 times at
  10^6), so it is far from being faster by more than 1.5 times, and it lacks 2D features (below).
  The own renderer stays the one renderer stack, with the GPU slicer.
- **On SwiftShader (CI, no GPU) the order turns:** B is the slowest, 140.8 ms at 2 x 10^6 and
  65.6 ms at 10^6 (still under 100 ms), A the fastest with 48.3 ms and 27.6 ms. SwiftShader runs
  the compute shader's 2 x 10^6 invocations on the CPU. This only costs test time: the timing
  assertions run locally, never in CI.
- **vtk.js cannot slice tetrahedra.** It has no unstructured grid (its data sets are image data and
  poly data), `vtkCutter` cuts poly data into lines, and `vtkCutterMapper` draws the contour of
  surfaces. Its best route, measured here, is the CPU slice of A handed to it as `vtkPolyData`:
  its draw then adds 10 to 15 ms to A's slice on the GPU.

## Setup

- **Machine:** Intel Alder Lake-S, 20 CPUs, 62 GB, Ubuntu (Linux 7.0); the runs confined to the
  idle CPUs (`taskset`, listed per table) at the 1-minute load given per row, `nice 10`, in a
  scope of `MemoryMax=24G`.
- **Hardware WebGPU:** Chromium of Playwright 1.65.0, headless, `--enable-unsafe-webgpu`
  `--enable-features=Vulkan` `--use-angle=vulkan` `--ignore-gpu-blocklist`; adapter
  `{vendor: intel, architecture: gen-12lp, fallback: false}`, WebGL renderer "ANGLE (Intel,
  Vulkan 1.4.318 (Intel(R) UHD Graphics 770 (ADL-S GT1)), Intel open-source Mesa driver)": the
  integrated GPU, the weakest a viewer is likely to meet.
- **SwiftShader:** the flags of `viewer/playwright.config.ts` (as CI); adapter
  `{vendor: google, architecture: swiftshader, fallback: true}`.
- **Data:** `fixtureBox3d` (`viewer/scripts/fixture-result.ts`), the cube [0, 600]^3 um, `6 n^3`
  Kuhn tetrahedra, at `n = 70` (2,058,000 tetrahedra, 357,911 vertices) and `n = 55` (998,250,
  175,616); S and P linear, one cell value per tetrahedron, 4 output times, the facet tags
  `portal_wall` (x = 0) and `central_wall` (x = 600 um); served over HTTP as result/2 stores.
- **Candidates**, all on an 800 x 600 CSS px canvas at device-pixel ratio 1:
  - **A**: `viewer/src/slice/slice.ts` `sliceTets` in a Web Worker holding a copy of the
    tetrahedra and facets; the slice's points, triangles and the cut of the facets uploaded into
    buffers which only grow, drawn by the viewer's mesh pass (4x multisampled, exact P1 colours)
    and line pass (the outlines with their halos), the counts as indirect arguments; a time step
    interpolates the new field at the slice's points (`sliceValues`) without slicing again.
  - **B**: `viewer/src/slice/slice.wgsl` and `gpu-slice.ts`: the tetrahedra on the GPU (f32,
    relative to the mesh's centre), one invocation per tetrahedron appends a slot of 4 points,
    their edges and weights (an atomic add to the vertex count of the indirect draw), a gather
    pass normalises the field (or the cell value per triangle) at the points, one invocation per
    facet cuts the tags into segments; the same mesh and line passes draw these buffers with
    indirect draws, nothing read back. A time step uploads the field (V f32) and gathers again.
  - **C**: vtk.js 38.0.12 (`@kitware/vtk.js`, the latest release two weeks old), A's slice as a
    `vtkPolyData` (triangles, the field per point or the cell value per triangle, the cut of the
    tags as lines), a `vtkColorTransferFunction` of the viewer's viridis table, the scalars
    interpolated before the mapping (exact P1), a parallel camera, its WebGL2 view; **C-webgpu**
    the same in its WebGPU view.
- **Measured** (`viewer/bench/slice.ts`), from the call to the frame done on the GPU
  (`onSubmittedWorkDone`; for WebGL a read of one pixel), in ms, the median of the samples:
  **load**: the store opened (mesh, cells, tags, the first field) and the candidate set up, 20
  times; **first slice**: the slice at mid-height drawn after each load, 20 times; **slider
  move**: the slider dragged from 1 % to 99 % of the height in 50 positions, each sliced,
  coloured and drawn; **slice alone**: the slice in the worker (A, C); **time step**: a new
  field on the same plane drawn, 20 times; **cell step**: the same with the cell values; **pan**:
  a pan of 7 px drawn, 20 times; the **JS heap** of the page after a collection (the worker's copy
  of the mesh apart); the **GPU** bytes of the buffers alive. A check of the slice at mid-height
  for each candidate: the area of its triangles against 600^2 um^2, and the largest error of its
  normalised colour values against the linear field.

## Results

The machine's GPU (1-minute load 8.5 to 5.8; CPUs 0-7,11,13-19):

| tetrahedra | candidate | load | first slice | **slider move** | move p90 | slice alone | time step | cell step | pan | JS heap MB | worker MB | GPU MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2.06e6 | A | 254 | 35.9 | **18.3** | 20.7 | 14.0 | 4.75 | 5.05 | 4.65 | 222 | 40 | 0.8 |
| 2.06e6 | B | 272 | 22.2 | **4.9** | 6.6 | - | 5.85 | 13.3 | 3.60 | 184 | 0 | 61 |
| 2.06e6 | C | 271 | 58.8 | **31.8** | 36.6 | 14.7 | 15.7 | 19.0 | 2.85 | 200 | 40 | 0.6 |
| 2.06e6 | C-webgpu | 275 | 70.0 | **33.6** | 37.3 | 14.5 | 14.0 | 14.3 | 4.00 | 177 | 40 | 56 |
| 1.00e6 | A | 132 | 25.8 | **11.3** | 14.1 | 7.80 | 3.40 | 3.80 | 3.50 | 104 | 19 | 0.5 |
| 1.00e6 | B | 142 | 11.5 | **4.6** | 5.2 | - | 4.30 | 6.20 | 3.60 | 118 | 0 | 32 |
| 1.00e6 | C | 154 | 53.9 | **23.4** | 26.8 | 7.90 | 13.9 | 16.1 | 3.00 | 128 | 19 | 0.4 |
| 1.00e6 | C-webgpu | 156 | 65.6 | **25.8** | 28.4 | 8.10 | 13.7 | 14.0 | 3.90 | 118 | 19 | 43 |

SwiftShader (1-minute load 9.3 to 12.5; CPUs 0,3,5,6,8,10,15-19):

| tetrahedra | candidate | load | first slice | **slider move** | move p90 | slice alone | time step | cell step | pan | JS heap MB | worker MB | GPU MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2.06e6 | A | 331 | 102 | **48.3** | 59.0 | 19.4 | 28.6 | 28.9 | 30.8 | 227 | 40 | 0.8 |
| 2.06e6 | B | 494 | 176 | **140.8** | 204 | - | 36.7 | 42.8 | 31.6 | 223 | 0 | 61 |
| 2.06e6 | C | 307 | 103 | **47.5** | 55.3 | 17.2 | 26.2 | 31.1 | 13.6 | 203 | 40 | 0.6 |
| 2.06e6 | C-webgpu | 269 | 162 | **49.5** | 60.8 | 15.3 | 28.3 | 28.9 | 16.7 | 199 | 40 | 84 |
| 1.00e6 | A | 137 | 61.7 | **27.6** | 32.1 | 10.0 | 18.1 | 18.9 | 17.9 | 129 | 19 | 0.5 |
| 1.00e6 | B | 234 | 86.7 | **65.6** | 68.9 | - | 24.3 | 27.0 | 22.7 | 111 | 0 | 32 |
| 1.00e6 | C | 158 | 92.8 | **34.5** | 41.2 | 10.3 | 22.3 | 25.4 | 9.60 | 142 | 19 | 0.4 |
| 1.00e6 | C-webgpu | 153 | 168 | **39.5** | 48.7 | 8.50 | 26.0 | 27.9 | 15.3 | 106 | 19 | 64 |

The slice at mid-height checked after each run: the area of its triangles is 600^2 um^2 to 1e-6
relative, and its colour values agree with the linear field to 3e-8 (A: f64 interpolation, f32
upload) and 1e-7 (B: f32 on the GPU); C draws A's slice, and its check reads that one. B's slots
fitted on the slices whose fit was read back, the first at mid-height and the last of each run (no
growth needed); the slider's positions in between were not read back.

Reading the numbers:

- **A slider move = the worker's slice + the transfer + the upload and draw.** At 2 x 10^6 the
  slice is 14 ms (about 10 ms of it the pass over every tetrahedron, the rest the 40,000-odd cut
  ones); B does that pass on the GPU in about 1 ms, so its slider move is little more than a
  frame.
- **A frame of the own passes costs 3.5 to 5 ms on this GPU** (pan, time step), vtk.js's WebGL2
  frame 2.9 ms: the own passes draw 4x multisampled and the outlines as antialiased quads with
  halos, vtk.js its lines in one pixel. vtk.js's time step (14 to 16 ms) rebuilds its colour
  buffers on the CPU for each new array of scalars.
- **B's cell step (13.3 ms) uploads the 2 x 10^6 cell values** (8 MB as f32) for each step; the
  field (S, P) is per vertex (1.4 MB). Only what is sliced would need uploading (Task 5 can
  gather on the CPU for the cut tetrahedra), not needed for the decision.
- **Load** is the store read (about 250 ms for 2 x 10^6 tetrahedra over local HTTP) for all; the
  set-up adds the copy to the worker (A, C) or the upload to the GPU (B), a few ms either.
- **GPU memory:** B keeps the mesh on the GPU, 61 MB at 2 x 10^6 tetrahedra (cells 33 MB, the
  coordinates 4 MB, the inputs 8 MB, the slots of 130,000 cut tetrahedra 18 MB), A and C keep it
  in the worker (40 MB of JS memory) and only the slice on the GPU. C-webgpu's 56 MB are vtk.js's
  own allocations for the slice.
- A first run of SwiftShader was discarded: other jobs raised the load from 7 to 41 during it
  (A at 10^6 then 90.8 ms); the rerun waited for a load below 10. The hardware run, repeated,
  agreed within 15 % (first run: B 5.9 and 4.8 ms, A 21.0 and 12.0, C 32.9 and 26.6).

## What each candidate can do

The 2D features of the viewer, on the slice:

| feature | A (CPU worker) | B (GPU compute) | C (vtk.js) |
|---|---|---|---|
| field colours, exact P1 | yes (mesh pass) | yes (mesh pass) | yes (scalars interpolated before mapping); the WebGPU view ignored the mapper's scalar range (it mapped the slice's own range), so a fixed or "all times" range is wrong there |
| cell colours, flat per tetrahedron | yes | yes (gather of the tetrahedron per slot) | yes (cell data) |
| tag outlines with halos | yes (line pass) | yes (cut of the facets on the GPU, line pass, indirect) | lines of one pixel without halos (WebGL2 has no wide lines); the halo style would need its own geometry |
| probe and pins (3D points) | yes: `locateTet` on the 3D mesh, f64 on the CPU, independent of the slicer | yes, the same | the same with our own `locateTet` and the camera's transform; vtk.js's pickers do not know the tetrahedra |
| synchronized panels | yes: the panels share the device, one worker slices for all | yes: the panels share the device and one slicer of the mesh on it (the mesh, the slots of the cut, its edges and the cut of the walls once), each panel its own values, range and gather (as the viewer builds it) | each panel its own render window and WebGL context (browsers cap them at 16), cameras linked by hand |
| the slide under the mesh, the tiled pyramid with its cache | yes (the renderer's slide pass) | yes | no: would be re-implemented as textured actors |
| mesh edges of the slice | yes (`uniqueEdges` of the slice) | not in the benchmark (the viewer draws them: each edge of the cut once, by a hash of its points' keys on the GPU) | yes (edge visibility) |
| one renderer stack with 2D, lost-device recovery | yes | yes | no: a second stack beside the 2D renderer |
| the slice on the CPU (exact, for tests and probes) | yes | read back on demand (`GpuSlicer.read`), f32 | via A |

A and B keep every feature; B's mesh edges are a small addition. C lacks the outlines as drawn,
the slide and the panels as they are, and on WebGPU the colour range.

## The decision

By the rule of the plan (Task 4 Step 3): the candidates which keep every 2D feature and meet
100 ms at 10^6 tetrahedra are A and B (C does not keep every feature; it meets 100 ms). Among
them the shortest slider move, on the machine's GPU, is B's: 4.9 ms at 2 x 10^6 tetrahedra and
4.6 ms at 10^6. vtk.js is not faster than the own renderer at all (6.5 and 5.1 times slower than B,
1.7 and 2.1 times slower than A), so the own renderer is taken: **B, the GPU slicer, drawn by the
viewer's own passes.** Task 5 builds on `gpu-slice.ts`; vtk.js stays a devDependency of the
benchmark.

`sliceTets` (A) stays the exact reference of the slicing rule: the tests of Task 5 (a plane
through vertices, edges and faces) check it, and the GPU slice against it through
`GpuSlicer.read`.

## Rerun

Local only (`viewer/bench/README.md`), confined as the runs of this page were: once the machine
has room (a 1-minute load below 16 and 12 GB free; the runs above waited for a load below 10), on
the idle CPUs (`IDLE`, a `taskset` list such as `0-7,11,13-19`), in a scope whose memory is capped,
one browser at a time:

```bash
cd viewer
systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 -- \
    taskset -c "$IDLE" nice -n 10 node bench/run.ts    # hardware and SwiftShader, n = 70 and 55
systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 -- \
    taskset -c "$IDLE" nice -n 10 node bench/run.ts --backends hardware --n 70 --candidates A,B \
    --shots /tmp/shots
```

The stores are written once into `$TMPDIR/slidesim-bench-box3d`; each candidate runs in a fresh
headless Chromium; the table is printed and every sample written to `bench-results.json`.
