# slidesim: lobules in 3D, part C (results, viewer and examples) - Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A 3D run writes `result/2` (fields over the tetrahedra, cell values, the tagged vessel
faces, the range of every value per output time); the viewer opens it on an axis-aligned slice
with every 2D feature, rendered by whichever of the own WebGPU renderer and vtk.js wins a
benchmark on 2 x 10^6 tetrahedra; `render_vtu.py` slices 3D VTU; native 3D examples, a 3D
example on the docs site and a 3D slab in the live demo.

**Architecture:**
- **One result contract for both dimensions.** `result/2` replaces `result/1` everywhere (no
  reader of result/1 stays): `mesh/vertices` `[V, dim]`, `mesh/cells` `[N, dim + 1]`,
  `mesh/element`, cell tags in `mesh/tags/<name>` (cell indices), facet tags in
  `mesh/facets/<name>` (`[k, dim]` vertex indices: pairs in 2D, triples in 3D), and
  `extents/fields/<id>`, `extents/cells/<value>` (`[T, 2]`, the smallest and largest finite
  value of that output time over all processes, written with the time's chunks before `written`
  is raised). The viewer's "Auto, all times" range reads the extents instead of loading every
  frame.
- **The viewer keeps one shell.** A 3D result is shown as a 2D picture of a slice: the slice is
  computed from the tetrahedra (each cut tetrahedron gives a triangle or a quad of two triangles,
  P1 values interpolated exactly on the plane, cell values flat per tetrahedron), the vessel
  walls are the cut of the tagged facets (segments), and the existing passes, probe, pins, time
  courses and synchronized panels work on it. Pins live in 3D (`[x, y, z]` um). Where the slice
  is computed (CPU worker, WebGPU compute) or whether vtk.js renders it is decided by Task 4's
  benchmark; Task 5 is written for the own renderer and is re-briefed by the controller if vtk.js
  wins.
- **Examples** are studies in `testdata/studies/lobules3d/` on part A's measured scenes; the docs
  CI runs `viewer_example` (3D) beside the 2D one; the live demo gains a 3D slab meshed in the
  browser.

**Tech Stack:** Rust 1.100.0 (zarrs, PETSc 3.26.1, Mmg 5.8.0), TypeScript 5.9.3, Vue 3.5.45,
WebGPU (`@webgpu/types` 0.1.74), zarrita 0.7.7, Vite 8.3.8, vitest 5.1.0, Playwright 1.65.0
(Chromium), vtk.js (`@kitware/vtk.js`, latest release at least two weeks old, benchmark only
unless it wins), Python 3 uv scripts (numpy, matplotlib), wasm32-wasip1 (wasi-sdk), zensical.

**Spec:** `docs/superpowers/specs/2026-11-29-slidesim-lobule-3d-design.md` (binding, with its
"Amended during part A" section; this plan is its part C, "Base and order"). The user's later
decision (2026-11-30): the 3D viewer must be the most performant rendering of very large
meshes, "go with vtk.js if this is the correct solution", decided by a benchmark on the
2 x 10^6-tetrahedron example.

## Base

- Execution runs on `feat/lobule-3d-c` (worktree `/home/mkoenig/git/slidesim-3d-c`), branched from
  `main` at dae216c (parts A and B merged). `BASE` = dae216c, recorded in the ledger.
- File references are to that code; line numbers are approximate.

## Global Constraints

- **CPUs and memory.** Before every heavy run (a build, a test run, `check.sh`, a 3D run, a
  benchmark) wait for room, then run confined and capped, on every idle CPU:
  ```bash
  S=/tmp/claude-1000/-home-mkoenig-git-slidesim/8ca16552-6c9a-461e-9959-b624a418d444/scratchpad
  heavy() { $S/machine-ok.sh >/dev/null && CPUS=$($S/idle-cpus.sh 0 19) && \
      systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 \
      taskset -c "${CPUS:-0-9}" nice -n 10 "$@"; }
  heavy env PROC_CPUS=$CPUS scripts/check.sh
  ```
  `machine-ok.sh` waits for a load below 16 and 12 GB free; never bypass it. Timings record the
  CPUs and the load beside each number. Playwright runs 1 worker. No process outlives its
  launcher (`scripts/lib/proc.sh`); `pgrep -fa 'slidesim|mpiexec|chrome'` shows none of the
  task's own after a run. Never freeze the machine.
- **Commits.** Conventional commits (types as in the history). Never the em dash. No agent
  attribution anywhere (no `Co-Authored-By`, no "Generated with", in commits, PRs, docs or code).
  Never hand-edit CHANGELOG or generated files: `cargo run -p contracts --example write-schemas`
  regenerates `schemas/`.
- **Dependencies.** Our own libraries at their latest release. A new npm dependency is pinned to
  an exact version at least two weeks old.
- **No backwards compatibility.** `result/1`, `mesh/triangles`, the edge form of `mesh/tags`,
  `RESULT_VERSION = "result/1"`, `schemas/result-1.schema.json` go; every consumer moves (Rust,
  wasm host and JS, viewer, scripts, CI, docs, contract fixtures).
- **2D stays.** No numeric code changes in this plan. Task 1 shows the 2D numbers unchanged
  against `BASE` (Task 1 Step 5); from Task 2 on, `RTOL=1e-12 scripts/bench/bitwise_vs.sh
  <Task 1 head>` stays within RTOL at the end of every task that changes non-test Rust code.
  The 2D viewer pixels stay: the existing render and shell e2e specs pass unchanged except
  where a task names the change.
- **`scripts/check.sh` green at the end of every task.** Never `#[ignore]`, `test.skip` or a
  loosened bound to get there.
- **Units** um, s, mM; volumes um^3 in 3D. Viewer coordinates in um of the scene.

## Review Focus

1. **A growing 3D run opened in the viewer** (extents of unwritten times are NaN): the range
   ignores NaN, the picture updates as times arrive. Task 2 `extents_of_a_growing_run`.
2. **A slice plane through a vertex, an edge or a whole face of the tetrahedra** (the default
   mid-height plane of a Kuhn box hits faces exactly): no zero-area or duplicate triangle, no
   NaN, values exact. Task 5 `slice_through_vertices_edges_faces`.
3. **A slice position outside the mesh** (slider end, `?slice=z:-5`): clamped to the bounds, a
   plane that cuts nothing shows an empty picture with a note, never an error. Task 5
   `slice_position_is_clamped`.
4. **2D pins on a 3D result and 3D pins on a 2D result** (`?pins=` from another result): pins of
   the wrong dimension are dropped with a note naming them. Task 5 `pins_of_the_other_dimension`.
5. **A 2D result in the 3D-capable viewer**: no slice controls, the same pixels as before. Task 5
   `two_d_result_has_no_slice_controls` and the unchanged render spec.

---

### Task 1: result/2 written by 2D and 3D runs, read by every consumer

**Files:**
- Modify: `crates/contracts/src/result.rs` (`RESULT_VERSION = "result/2"`, `ResultMeta::dimension:
  u32`, `ResultTag { name, dim }` with `dim` in `{dimension - 1, dimension}`, the checks),
  `crates/contracts/examples/write-schemas.rs` (file `result-2.schema.json`), `schemas/`
  (regenerated; `result-1.schema.json` deleted by the generator change),
  `testdata/contracts/result-meta-*.json` (version and `dimension`),
  `crates/simulation/src/result.rs` (layout, writer, `read_result`, the 3D refusal goes; the
  extents), `crates/simulation/src/lib.rs` (the 3D note goes), `crates/simulation/src/compare.rs`,
  `crates/slidesim/src/{run.rs,main.rs}`, `crates/slidesim-wasm/src/lib.rs`, `wasm/host/src/lib.rs`,
  `wasm/host/src/bin/dump.rs`, `wasm/js/slidesim.d.ts`, `wasm/js/slidesim.mjs`,
  `viewer/src/source/{types.ts,zarr.ts,live.ts}`, every viewer file reading `mesh.triangles` or
  tag `dim` 1, `viewer/scripts/fixture-result.ts`, `scripts/viewer/bundle.sh`,
  `docs/{contracts.md,usage.md,viewer.md,index.md,development.md}`, `README.md`,
  `docs/viewer/app/index.html`
- Test: `crates/contracts/tests/contracts.rs`, `crates/simulation/tests/result.rs`,
  `crates/slidesim/tests/{cli.rs,mesh3d.rs}`, `wasm/host/tests/*`, `wasm/js/test/node.test.mjs`,
  `viewer/test/zarr-source.test.ts`, the viewer e2e specs

**Interfaces:**
- Produces (Rust): `ResultMeta { dimension: u32, .. }`; arrays `mesh/vertices` f64 `[V, dim]`,
  `mesh/cells` u32 `[N, dim + 1]`, `mesh/element` u64 `[N]`, `mesh/tags/<name>` u32 `[k]` (tags of
  `dim == dimension`), `mesh/facets/<name>` u32 `[k, dim]` (tags of `dim == dimension - 1`,
  vertex indices of each tagged facet), `extents/fields/<id>` and `extents/cells/<value>` f64
  `[T, 2]` chunks `[1, 2]`, NaN fill. `ResultData` (the reader) mirrors them: `dimension`,
  `vertices: Vec<f64>`, `cells: Vec<u32>`, `tags`, `facets`, `extents`.
- Produces (TS, `viewer/src/source/types.ts`): `Mesh { dimension: 2 | 3; vertices: Float64Array
  /* V*dim */; cells: Uint32Array /* N*(dim+1) */; element: BigUint64Array; tags: CellTag[];
  facets: FacetTag[] }`, `CellTag { name: string; cells: Uint32Array }`, `FacetTag { name:
  string; vertices: Uint32Array /* k*dim */ }`, and on the source `extent(layer: LayerId, time:
  number): Promise<[number, number] | undefined>` (undefined while NaN).

- [ ] **Step 1: Write the failing tests.**
  - `contracts`: `result_meta_round_trips_dimension_3`; `tag_dim_out_of_range_is_error` (dim 1 in
    a 3D result: "tag 'x': dim must be 2 or 3 in a 3D result, got 1"); the fixtures read as
    result/2; `result/1` is refused ("result/1 is no longer read: rerun with this slidesim").
  - `simulation/tests/result.rs`: `two_d_store_has_cells_and_facets` (shapes `[V,2]`, `[N,3]`,
    each facet tag `[k,2]`); `extents_match_the_values` (for every field and time, the extent
    equals the min and max of `fields/<id>[t]`, on 1 and 2 processes);
    `three_d_run_writes_result_2` (the tiny 3D scene: `[V,3]`, `[N,4]`, `mesh/facets/portal_wall`
    and `central_wall` `[k,3]`, every facet's three vertices on that wall's surface within its
    tolerance).
  - `slidesim/tests/mesh3d.rs`: the 3D runs exit 0 and write `result.zarr` (the 3D note and its
    exit 1 go).
  - `viewer/test/zarr-source.test.ts`: the fixture store read as result/2 in 2D and 3D (a
    `fixtureBox3d` of Task 4's shape at `n = 2`: 48 tetrahedra), extents equal the frame
    min/max.
  - Wasm host and Node tests: the served arrays are the result/2 names.
- [ ] **Step 2: Run them:** fail on the missing arrays and the version.
- [ ] **Step 3: Implement.** The writer computes each extent from the values it gathers on
  process 0 (finite values only; a time with none gives `[NaN, NaN]`). The viewer reader maps
  result/2 to `Mesh`; a 3D mesh opens with the note "3D results are shown from Task 5 on" until
  Task 5 replaces it (the only intermediate state allowed). `compare.rs` compares the new arrays
  (mesh exactly, extents like values).
- [ ] **Step 4: Run the tests and `check.sh`:** green.
- [ ] **Step 5: 2D gate against `BASE`.** `bitwise_vs.sh` cannot read BASE's result/1 any more,
  so: run the default lobule and ring1 studies at `BASE` and at the head (`bitwise_vs.sh`'s
  build and run steps), compare the `summary.json` files with `compare_runs` (`RTOL=1e-12`), and
  compare `time`, every `fields/*` and `cells/*` array and the mesh (BASE `mesh/triangles`
  against head `mesh/cells`, BASE edge tags against head `mesh/facets`) with a one-off uv
  script in the scratchpad (not committed): expected bitwise. Record the numbers in the report.
- [ ] **Step 6: Commit** `feat(contracts)!: result/2 for 2D and 3D, with the range of every
  value per output time` (schemas regenerated in the same commit).

### Task 2: the viewer's range of all times from the stored extents

**Files:**
- Modify: `viewer/src/ui/{panel.ts,range.ts,frames.ts}`, `viewer/src/source/{zarr.ts,live.ts}`
- Test: `viewer/test/range.test.ts` (or the existing range tests), `viewer/e2e/shell.spec.ts`

**Interfaces:**
- Consumes: `extent(layer, time)` (Task 1).
- Produces: `rangeOfAllTimes(source, layer, written: number): Promise<[number, number] |
  undefined>` in `range.ts`: the union of the stored extents of the written times.

- [ ] **Step 1: Tests.** `range_of_all_times_reads_extents_only` (a source whose frame loader
  throws: the range comes from the extents, no frame is loaded); `extents_of_a_growing_run`
  (Review Focus 1: NaN extents of unwritten times ignored; the range widens when a time is
  written); shell e2e: "Auto, all times" on the lobule run shows the range at once (the note
  "loading i of n" goes).
- [ ] **Step 2: Run:** fail. **Step 3: Implement** (`panel.ts` drops the frame scan for the
  range; the live source computes extents as frames arrive). **Step 4:** tests and `check.sh`
  green.
- [ ] **Step 5: Commit** `feat(viewer): the range of all times from the stored extents`.

### Task 3: render_vtu.py slices 3D VTU

**Files:**
- Modify: `scripts/render_vtu.py`
- Create: `scripts/tests/test_render_vtu.py` (run by `check.sh` with the other script checks;
  add the line to `check.sh` if none runs Python tests yet)

**Interfaces:**
- Produces: CLI `uv run scripts/render_vtu.py OUT_DIR PNG_DIR [--field F] [--reference REF]
  [--slice AXIS=POS]`, `AXIS` in `x|y|z`, `POS` in um; for tetrahedra (VTK type 10) the default
  is `z` at mid-height of the mesh bounds; `--slice` on triangles is refused ("--slice needs a
  3D mesh"). Functions `read_vtu(path) -> (points (n,3), cells (m,k), types, point_data,
  cell_data)` and `slice_tets(points, tets, axis, pos) -> (xy (p,2), triangles (q,3),
  weights)` where each output point is `(a, b, t)` on edge `a-b`.

- [ ] **Step 1: Tests** (pytest via `uv run --with pytest`): `slice_of_one_tetrahedron` in every
  case (no cut, one vertex on the plane, an edge on the plane, a face on the plane, a triangle
  cut, a quad cut): areas and the interpolation of a linear field exact to 1e-12;
  `slice_of_a_kuhn_cube_at_mid_height` (area 1, a linear field exact); `slice_on_triangles_is_refused`.
- [ ] **Step 2: Run:** fail. **Step 3: Implement** (numpy, vectorised over tetrahedra; the
  rendering of the slice reuses the 2D path). **Step 4:** tests green; render the tiny 3D run
  of Task 1 to PNG and look at it (wall outlines where the vessels are).
- [ ] **Step 5: Commit** `feat(scripts): render_vtu.py slices tetrahedral VTU`.

### Task 4: the 3D renderer benchmark (own WebGPU against vtk.js)

**Files:**
- Modify: `viewer/scripts/fixture-result.ts` (`fixtureBox3d`)
- Create: `viewer/bench/slice.html`, `viewer/bench/slice.ts`, `viewer/bench/README.md`,
  `viewer/src/slice/slice.ts` (the CPU slicer, kept for Task 5 if it wins),
  `viewer/src/slice/slice.wgsl` and `viewer/src/slice/gpu-slice.ts` (the compute slicer),
  `docs/results/2026-12-viewer-3d-benchmark.md`
- Modify: `viewer/package.json` (vtk.js as a devDependency for the benchmark only),
  `viewer/vite.config.ts` (the bench page out of the shipped build)

**Interfaces:**
- Produces: `fixtureBox3d(dir, { n, times, written })`: the unit cube scaled to `[0, L]^3`
  (`L = 600` um) as `6 n^3` Kuhn tetrahedra, fields S and P linear in x, y, z plus a time term,
  one cell value per tetrahedron, facet tags `portal_wall` (x = 0) and `central_wall` (x = L).
  `n = 70` gives 2,058,000 tetrahedra.
- Produces: `sliceTets(vertices: Float64Array, cells: Uint32Array, axis: 0 | 1 | 2, position:
  number): Slice`, `Slice { points: Float64Array /* p*2, in-plane um */; triangles: Uint32Array;
  edge: Uint32Array /* p*2: the edge a-b of each point */; t: Float64Array /* p */; tet:
  Uint32Array /* per triangle */ }`, `sliceValues(slice, nodal: Float64Array): Float64Array`.

- [ ] **Step 1: The fixture and the three candidates** on one bench page, each fed the same
  `n = 70` store:
  - A: `sliceTets` on the CPU in a Web Worker, the result drawn by the existing mesh, line and
    outline passes;
  - B: the slice computed in a WebGPU compute shader (one invocation per tetrahedron, an atomic
    append of triangles and their interpolation weights), drawn by the same passes from the
    storage buffers without a read-back;
  - C: vtk.js: the tetrahedra as `vtkUnstructuredGrid` (or what vtk.js can cut), its cutter with
    a `vtkPlane`, a colour map of the field, rendered by its WebGPU or WebGL2 view. If vtk.js
    cannot cut an unstructured grid, measure its best route (for example our slice handed to a
    `vtkPolyData`) and state it.
- [ ] **Step 2: Measure** in Chromium on the machine's GPU (hardware WebGPU; record the adapter)
  and on SwiftShader (as in CI), each number the median of 20: load and upload; the first slice;
  a slider move (50 positions); a time step (new values, same plane); a frame drawn (pan);
  JS heap and GPU buffer bytes; and the same at `n = 55` (about 10^6 tetrahedra) against the
  spec's 100 ms per slice.
- [ ] **Step 3: Write the results page** (the table, the setup, the rerun command) and the
  decision by this rule: the candidate with the shortest slider move among those that keep
  every 2D feature (field and cell colours, outlines, probe, pins, synchronized panels) and meet
  100 ms at 10^6 tetrahedra; the own renderer (A or B) is taken when within 1.5 times of vtk.js
  (one renderer stack, the features exist), vtk.js only when faster by more than that.
- [ ] **Step 4: Commit** `bench(viewer): slicing and drawing 2 x 10^6 tetrahedra, own WebGPU
  against vtk.js`. Report the decision to the controller before anything else; the controller
  tells the user and re-briefs Task 5 if vtk.js wins (then vtk.js moves to `dependencies`).

### Task 5: the viewer shows a 3D result on a slice

**Files:**
- Create: `viewer/src/slice/facets.ts` (the cut of the facet tags), `viewer/src/slice/locate3d.ts`
  (the tetrahedron at a 3D point), `viewer/src/ui/SliceBar.vue`
- Modify: `viewer/src/slice/slice.ts` or `gpu-slice.ts` (whichever Task 4 chose),
  `viewer/src/ui/{ResultViewer.vue,ToolBar.vue,MeshView.vue,panel.ts,pins.ts,locate.ts,
  session.ts,camera.ts}`, `viewer/src/gpu/{renderer.ts,geometry.ts}`, `viewer/src/main.ts`,
  `viewer/src/element.ts` (attribute `slice`), `docs/viewer.md`
- Test: `viewer/test/{slice.test.ts,facets.test.ts,locate3d.test.ts,pins.test.ts}`,
  `viewer/e2e/shell3d.spec.ts`, `viewer/e2e/render.spec.ts` (a 3D case)

**Interfaces:**
- Consumes: `Mesh` (Task 1), `sliceTets`/`sliceValues` or the GPU slicer (Task 4),
  `fixtureBox3d` (Task 4).
- Produces: URL and attribute `slice=AXIS:POS` (`?slice=z:150`, um, rounded to 0.1 um); default
  `z` at mid-height; pins `[x, y, z]` um in 3D (`?pins=x,y,z;...`), `[x, y]` in 2D;
  `cutFacets(mesh, slice) -> Float64Array /* segments, in-plane */`;
  `locateTet(mesh, point: [number, number, number]) -> { tet: number; weights: [number,
  number, number, number] } | undefined`.

- [ ] **Step 1: Tests.**
  - `slice.test.ts`: every case of one tetrahedron (as Task 3); `slice_through_vertices_edges_faces`
    (Review Focus 2: the Kuhn box `n = 4` at z = 0.5 L, exactly on faces: total area `L^2`, no
    zero-area or duplicate triangle, a linear field exact to 1e-12 relative);
    `slice_position_is_clamped` (Review Focus 3); 10^6 tetrahedra sliced under 100 ms (in the
    browser, in `shell3d.spec.ts`, since Node timings differ).
  - `facets.test.ts`: the cut of `portal_wall` of the box at z = 0.5 L is the segment x = 0.
  - `locate3d.test.ts`: points inside, on faces, outside.
  - `pins.test.ts`: `pins_of_the_other_dimension` (Review Focus 4).
  - `shell3d.spec.ts` on `fixtureBox3d` (`n = 8`) and on Task 1's tiny 3D run: opens on z at
    mid-height; axis x, y, z and the slider change the picture; scrubbing and looping; the probe
    value equals the store value interpolated at the probe point to 1e-6 relative; a pin's time
    course equals the interpolated store values; two synchronized panels; cell values flat per
    tetrahedron; `two_d_result_has_no_slice_controls` (Review Focus 5).
  - `render.spec.ts`: a 3D slice rendered to pixels (the reference image committed, as the 2D
    cases).
- [ ] **Step 2: Run:** fail. **Step 3: Implement.** The slice is recomputed on an axis or
  position change (not on a time step: the time step reuses `edge`/`t` to interpolate the new
  frame), off the main thread or on the GPU as Task 4 chose; pins and the probe use
  `locateTet` in 3D; the 2D path is untouched.
- [ ] **Step 4:** tests and `check.sh` green; open the tiny 3D run and the `n = 70` fixture in
  Chromium and look at them (pixel-picky: outlines, legend, slice bar layout at phone width).
- [ ] **Step 5: Commit** `feat(viewer): 3D results on an axis-aligned slice`.

### Task 6: the native 3D examples

**Files:**
- Create: `testdata/studies/lobules3d/{lobule.scene.json,lobules7.scene.json,viewer.scene.json,
  slab.scene.json}` (part A's measured scenes: `lobule_radius_um` 300, `centre.radius_um` 30,
  `corner.radius_um` 25, `jitter` 0.1, `seed` 0, `axial.spacing_um` 300, `wall_um` 20,
  `interior_um` 50, `refinements` 0; `rings` 0 at H 600, `rings` 1 at H 600, `rings` 0 at H 300,
  `rings` 0 at H 150), `perfusion.study.json` (seven lobules: Darcy and a tracer),
  `spt_capacity.study.json` and `spt_flow.study.json` (one lobule at H 600: the two regimes of
  the driven coupling, the parameters of `lobules/spt_capacity` and `lobules/spt_flow`),
  `viewer_example.study.json` (one lobule at H 300: S and P as `lobules/viewer_example`),
  `docs/results/2026-12-lobule-3d-examples.md`
- Modify: `docs/examples.md` (a 3D section), `docs/results/index.md`

- [ ] **Step 1: Write the studies** with end times and outputs chosen so that each meets its cap
  (spec "Size of the examples"): within 1 h on 10 CPUs for the native examples, `viewer_example`
  within 20 min on 4 CPUs (the docs runner) with its store at most 200 MB. Start from the 2D end
  times; where a run would exceed its time, shorten the end time (state it), not the mesh.
- [ ] **Step 2: Run each** natively (`heavy`, `--pass-counters`): tetrahedra (must equal part A's
  counts: 251,069; 1,810,594; 130,505), wall time per phase, steps, Newton and Krylov iterations
  per Newton step, the store size, minima (no negative value), balances. A growth of Krylov
  iterations per Newton step above 2 times from one lobule to seven is a finding, stated.
- [ ] **Step 3: Look at each result** in the viewer (Task 5) and render each with `render_vtu.py
  --slice` (Task 3); the pictures are physically sensible (inflow at the portal tracts, outflow
  at the central veins, zonation).
- [ ] **Step 4: Write the results page and the examples section** (the rerun commands; the
  seven-lobule store is not published, its size stated). `check.sh` green.
- [ ] **Step 5: Commit** `feat(examples): native 3D perfusion and SPT examples`.

### Task 7: the 3D example on the docs site

**Files:**
- Modify: `.github/workflows/docs.yml` (job `example`: also run
  `lobules3d/viewer_example.study.json` with a 20 min step timeout, fail if the store exceeds 200
  MB, bundle it as `site/viewer/app3d`), `scripts/viewer/bundle.sh` (if it needs a target name),
  `docs/viewer.md` (the 3D example, embedded and linked), `zensical.toml` (nav if needed)
- Test: `viewer/e2e/site.spec.ts` (the 3D page opens on its slice)

- [ ] **Step 1: Test** `site_3d_example_opens` on the locally bundled site. **Step 2:** fail.
  **Step 3: Implement.** **Step 4:** `check.sh` green and the zensical strict build; the PR's CI
  shows the docs job green with the step times and the store size.
- [ ] **Step 5: Commit** `ci(docs): the 3D example result on the docs site`.

### Task 8: the 3D slab in the live demo

**Files:**
- Modify: `crates/simulation/src/inputs.rs` (the browser's 3D refusal goes),
  `crates/slidesim-wasm/src/lib.rs` (3D through `ResultLayout`), `viewer/src/live/study.ts`
  (the slab study: `slab.scene.json` of Task 6 with the demo's fields; chosen by `?scene=slab3d`
  and a control on the live page), `viewer/src/source/live.ts`, `docs/demo.md`,
  `docs/demo/lobule/index.html` (if the control lives there)
- Test: `wasm/host/tests/lobule3d.rs` (from refusal to a run of the tiny 3D study that agrees
  with the native run, as `agreement.rs`), `wasm/js/test/node.test.mjs` (the slab meshed in
  Node: at most 10^5 tetrahedra), `viewer/e2e/live.spec.ts` (the slab's first frame)

- [ ] **Step 1: Tests:** `lobule_3d_runs_in_the_browser_build` (fields within the agreement
  tolerance of `agreement.rs` against native); the slab's tetrahedra (63,974 as part A, at most
  10^5) and its peak wasm memory below the 2 GiB cap; `live_slab_first_frame` (the first frame
  drawn; its time recorded; within 60 s on this machine's Chromium with hardware WebGPU, the
  SwiftShader time in CI recorded, not gated).
- [ ] **Step 2: Run:** fail on the refusal. **Step 3: Implement** (if mmg3d or the level-set
  path is not linked in wasm, link it: `scripts/deps/build-wasi.sh` already builds `libmmg.a`).
- [ ] **Step 4:** tests and `check.sh` green; open the live page, run the slab, look at it.
- [ ] **Step 5: Commit** `feat(browser): the 3D slab in the live demo`.

### Task 9: the master design, the results and the docs

**Files:**
- Modify: `docs/superpowers/specs/2026-11-24-slidesim-design.md` (the octree/p4est route
  replaced by the tetrahedral route of the 3D design: lines ~16, 82, 103, 130-146, 158, 203,
  233-235, 269, 280-282), `docs/results/2026-12-lobule-3d-solvers.md` (the "result/2 is part C"
  line), `docs/index.md`, `README.md`, `docs/usage.md` (3D runs write result.zarr)
- Create: `docs/results/2026-12-lobule-3d-viewer.md` if Tasks 4-8 measured more than their pages
  hold (else none)

- [ ] **Step 1: Write** the updates (every octree statement replaced or removed; the GPL
  `octree` build and p4est go from the licence text).
- [ ] **Step 2:** zensical strict build and `check.sh` green.
- [ ] **Step 3: Commit** `docs: the tetrahedral route in the master design, part C in the docs`.
