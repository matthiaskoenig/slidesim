# slidesim: lobules in 3D, part B (the solvers in 3D) - Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Darcy perfusion, the transport of every field (algebraic flux correction, BDF2 with its
fallback) and the driven coupling of the cells run on P1 tetrahedra on 1 to n processes, with the
guarantees of 2D (no negative value, balances that close), verified by manufactured solutions
and the prism check; a 3D run writes `summary.json` and VTU for ParaView. The shortest path:
a first 3D run (Darcy and a tracer on the small straight lobule) at the end of Task 2.

**Architecture:**
- **One code path, the dimension a parameter.** Points and velocities are `[f64; 3]` (z = 0 in
  2D), symmetric tensors `[f64; 6]` (`[D00, D01, D02, D11, D12, D22]`); Rust loops run over
  `0..dim`. Per-dimension code only in the libCEED qfunctions (`SetupGeometry3D`,
  `QuadraturePoints3D`, `Transport3D`, `Velocity3D` beside the 2D ones) and in the table
  `qf::kernels(dim)` which picks them and their data sizes. Allowed besides: refusals (the
  dimension gate, rasters on tetrahedra, no result store in 3D) and unit strings.
- **Geometry from the vertices** by `Simplex` (`crates/pde/src/simplex.rs`, Gauss-Jordan of the
  `dim x dim` Jacobian, generic): the P1 gradients, the measure, and the outward normal of the
  facet opposite vertex `i`, `N_i = -dim |K| grad phi_i`. Facets (height 1: edges in 2D,
  triangles in 3D) replace edges wherever the boundary or the interface of two cells is meant;
  mesh edges (depth 1) stay the stencil of the AFC graph, which is right in both dimensions.
- **Flux equilibration on the patch graph.** Per vertex `z`, the moments through the facets at
  `z` closest to the targets subject to the residual equations of the cells around `z`: a
  least-squares problem on the graph of the cells (facets as arcs), solved by a dense Cholesky
  in the order of the global cell numbers. In 2D it is the solution of today's sweep (equal up
  to rounding). `Flow` exports the flux out of each cell through each facet and the outward flux
  of each boundary facet; the normal component of RT0 is constant on a facet, so the backflow
  term and the advective boundary flux of the balance need no facet quadrature (`EDGE_GAUSS`
  goes).
- **Outputs of a 3D run:** VTU of the fields, the flow and the cells, and `summary.json` with its
  keys (amounts in mM*um^3, flows in um^3/s). No `result.zarr` (result/1 holds triangles;
  result/2 is part C) and no raster output.

**Tech Stack:** Rust 1.100.0, PETSc 3.26.1 (DMPlex, PCMG, PCGAMG), libCEED CPU backends (C
qfunctions built by `crates/pde/build.rs`), Mmg 5.8.0 through part A's mesher, cargo-nextest,
Open MPI.

**Spec:** `docs/superpowers/specs/2026-11-29-slidesim-lobule-3d-design.md` (binding, with its
"Amended during part A" section; this plan is its part B, "Base and order").

## Base

- Execution starts from `feat/lobule-3d-b`, branched from `main` at ca1c8de, which has part A
  (#13), the final Mmg pass (#16) and the parallel plan (#17). `BASE` = ca1c8de, recorded in the
  ledger. Every 2D comparison and the whole-branch review run against `BASE`.
- The file references below are to that code; line numbers are approximate.

## Global Constraints

- **CPUs and memory.** Base CPUs 6-9; CPUs 14-15 added when idle. Before every heavy run (a
  build, a test run, `check.sh`, `bitwise_vs.sh`, any 3D run) wait for room, and run it confined
  and capped:
  ```bash
  S=/tmp/claude-1000/-home-mkoenig-git-slidesim/8ca16552-6c9a-461e-9959-b624a418d444/scratchpad
  X=$($S/idle-cpus.sh 14 15); CPUS=6-9${X:+,$X}; JOBS=$((4 + $(echo "$X" | tr ',' '\n' | grep -c .)))
  heavy() { $S/machine-ok.sh >/dev/null && systemd-run --user --scope -q -p MemoryMax=8G \
      -p MemorySwapMax=0 taskset -c "$CPUS" nice -n 10 env CARGO_BUILD_JOBS=$JOBS "$@"; }
  heavy env PROC_CPUS=$CPUS TEST_THREADS=2 scripts/check.sh
  ```
  (`idle-cpus.sh FIRST LAST` prints the CPUs idle at least 80 % over 2 s; `machine-ok.sh` waits
  until the load is below 16 and 12 GB are free. If the scratchpad is gone, recreate them from
  these two lines.) Timings only on the base CPUs 6-9. New tests use `mpiexec -n` at most 2;
  the existing 3-process parity tests stay, and new 3D tests join their lists. Small, short
  runs; never freeze the machine. No process outlives its launcher (`scripts/lib/proc.sh`);
  `pgrep -fa 'slidesim|mpiexec'` is empty after each run.
- **Start and order.** Execution starts from `feat/lobule-3d-b` on `main` ca1c8de; `BASE` for
  2D comparisons is ca1c8de. The tasks run in the order 1 to 7 as numbered (3D SPT and driven runs
  come before the transport verification twins).
- **Commits.** Conventional commits (types as in the history; a new script gets its own `bench`
  or `build` commit). Never the em dash. No agent attribution anywhere (no `Co-Authored-By`, no
  "Generated with", in commits, PRs, docs or code). Never hand-edit CHANGELOG or generated files:
  `cargo run -p contracts --example write-schemas` regenerates `schemas/`.
- **Dependencies.** Our own libraries at their latest release; no new dependency to build.
- **No backwards compatibility.** `Flow::edge_fluxes`, `Flow::edge_velocity`,
  `Discretization::boundary_edges`, `EDGE_GAUSS`, `GEOMETRY_2D_SIZE` and `TRANSPORT_DATA_SIZE`
  go, the `[f64; 2]` points and the `[D00, D01, D11]` tensors of the public API go; every
  consumer moves (pde, cells, simulation, slidesim, slidesim-wasm, the tests, the examples).
- **Contract changes at the root:** `crates/contracts` (doc comments), the regenerated
  `schemas/`, `docs/contracts.md`, every consumer.
- **One code path** (spec anti-goal): no `if dim == 3` in numerics, no copied operator; see
  Architecture for what may depend on the dimension.
- **2D stays.** 2D results within relative 1e-12 of `BASE` on fields and summaries, measured by
  the yardstick of Task 1 (`RTOL=1e-12 scripts/bench/bitwise_vs.sh $BASE`) at the end of every
  task which changes non-test code (Tasks 1, 2, 4 and 7, after both the first and the third
  commit of Task 2, and Tasks 3, 5 and 6 when a fix lands). The yardstick itself (Task 1 Step 1)
  is off the 3D path and can be written by a parallel subagent. The generic geometry and equilibration move 2D values by rounding (allowed). A
  changed count (steps, passes, retakes, builds) or a deviation above 1e-12 is reported to the
  controller with the numbers, not hidden and not regenerated away.
- **`scripts/check.sh` green at the end of every task** (the command above). Never mark an
  assertion `#[ignore]` or loosen a 2D bound to get there.
- **Units** um, s, mM; in 3D the measure of the mesh is a volume (um^3).

## Shared with feat/parallel

Part B edits these files, which `feat/parallel` also changed (merged before part B starts, so
these are notes for the reviewer, not conflicts): `.config/nextest.toml`,
`crates/pde/src/{lib.rs,operators.rs,problem.rs,balance.rs}`,
`crates/pde/tests/{common/mod.rs,advection.rs,coupling_terms.rs,exchange.rs,multigrid.rs,positivity.rs,verification.rs}`,
`crates/petsc/src/dm.rs`, `crates/mesh/src/lib.rs`, `crates/cells/src/{lib.rs,batched.rs}`,
`crates/pde/tests/high_peclet.rs`, `crates/cells/tests/batched.rs`,
`crates/simulation/src/{lib.rs,result.rs,coupled.rs,coupled/driven.rs}`,
`crates/contracts/src/summary.rs`, `schemas/summary.schema.json`, `crates/slidesim/src/run.rs`,
`crates/slidesim/tests/{common/mod.rs,driven.rs}`, `crates/slidesim-wasm/src/lib.rs`,
`scripts/bench/bitwise_vs.sh`, `docs/{contracts.md,development.md,usage.md}`,
`docs/methods/{cells.md,index.md,transport.md}`, `docs/results/index.md`. Untouched by part B:
`afc.rs` (graph of mesh edges, dimension-free), `vecops.rs`, `multigrid.rs`, the threads, the
COO shim.

## Review Focus

1. **A 3D vertex where the boundary touches itself** (the cells around it are not connected
   through their faces; `Mesh::load` splits such vertices in 2D only): a named error on every
   process, never a wrong flux or a panic. Task 2 `pinched_vertex_3d_is_error`.
2. **A raster map on tetrahedra** through the pde API (the scene contract refuses rasters in 3D,
   the library must too): `PdeError::Map` naming the map, on every process. Task 1
   `raster_map_on_tetrahedra_is_error`.
3. **Two pressure tags meeting along an edge in 3D**: the flows of both tags close, and each
   tag's facet fluxes add up to its flow. Task 2 `adjacent_pressure_tags_3d`.
4. **Slivers** (Mmg leaves dihedral angles down to 0.21 degrees on the seven lobules): the
   equilibration stays finite and the transport non-negative with a closing balance. Task 5
   `sliver_keeps_non_negative_3d`.
5. **A 3D study asking for raster output** (`result.raster`): refused before anything is
   written. Task 2 `raster_output_of_a_3d_run_is_refused`.

---

### Task 1: Diffusion on tetrahedra, and the 2D yardstick

**Files:**
- Create: `crates/simulation/src/compare.rs`, `crates/slidesim/examples/compare_runs.rs`,
  `crates/pde/src/simplex.rs`
- Modify: `scripts/bench/bitwise_vs.sh`, `docs/development.md` (its paragraph, about line 308);
  `crates/pde/qfunctions/{geometry.h,transport.h,velocity.h,qfunctions.c}`;
  `crates/pde/src/lib.rs` (the `qfunctions` module, `measure_unit`, the crate docs);
  `crates/pde/src/discretization.rs` (the gate at about line 249, `dim`, points and nodes,
  `boundary_facets`, `boundary_load`, `p1_values`, `p1_gradients`, `check_orientation`);
  `crates/pde/src/{operators.rs,coefficients.rs,components.rs,flow.rs,fluxes.rs,balance.rs,problem.rs,exchange.rs}`;
  `crates/mesher/src/tetra.rs` (`kuhn_box`) and `crates/mesher/src/volume.rs` (the one shared Kuhn function), with the test helper `kuhn_cubes` of `crates/mesher/src/mmg.rs` gone; `crates/mesh/src/lib.rs` (`dimension`); the
  consumers of the changed types (`crates/cells/src/parameters.rs`, `crates/simulation`,
  `crates/slidesim-wasm`, the examples)
- Test: `crates/simulation/src/compare.rs` (unit tests), `crates/mesher/tests/volume.rs`,
  `crates/pde/tests/{common/mod.rs,operators.rs,coefficients.rs,verification.rs,multigrid.rs,coupling_terms.rs}`,
  `crates/slidesim/tests/mesh3d.rs` (the gate assertion at about line 242)

**Interfaces:**
- Produces:
  - `simulation::compare::{compare_results(a: &ResultData, b: &ResultData) -> Vec<Deviation>,
    compare_summaries(a: &serde_json::Value, b: &serde_json::Value) -> Vec<Deviation>}` and
    `pub enum Deviation { Relative { path: String, value: f64 }, Mismatch { path: String,
    what: String } }` (`#[doc(hidden)]`); the example `compare_runs <run_a> <run_b> [--rtol R]`.
  - `mesher::TetMesh::kuhn_box(lo: [f64; 3], hi: [f64; 3], cells: [u32; 3], volume_tag: &str,
    face_tags: [&str; 6]) -> TetMesh`: each grid cell in six tetrahedra around its main
    diagonal by the one Kuhn function of the mesher (`volume.rs` `background`, `kuhn_box` and
    the Mmg tests all call it; `kuhn_cubes` goes), the faces in the order x = lo, x = hi, y = lo, y = hi, z = lo, z = hi; tag values
    1 (volume) and 11..=16 (faces).
  - `mesh::Mesh::dimension(&self) -> usize`.
  - `pde::Discretization::dimension(&self) -> usize`; `quadrature_points(&self) -> &[[f64; 3]]`;
    `node_coordinates(&self) -> &[[f64; 3]]`; `interpolate(&self, f: impl Fn([f64; 3]) -> f64,
    u: &mut Vector)`; `p1_values(&self, nodal: &[f64]) -> Vec<f64>`; `p1_gradients(&self, nodal:
    &[f64]) -> Vec<[f64; 3]>` (z = 0 in 2D, everywhere).
  - `pub(crate) struct BoundaryFacet { point: Point, cell: usize, vertices: [usize; 3], count:
    usize, normal: [f64; 3] }` with `fn vertices(&self) -> &[usize]` (the first `count` = dim
    entries of local vectors, in closure order) and `normal` outward, of the facet's measure;
    `Discretization::boundary_facets(&self) -> Result<Vec<BoundaryFacet>>` replaces
    `boundary_edges`.
  - `pde::PointData::new(mass: Vec<f64>, reaction: Vec<f64>, diffusion: Vec<[f64; 6]>)`,
    `diffusion(&self) -> &[[f64; 6]]`, `with_velocity(self, Vec<[f64; 3]>)`, `velocity(&self) ->
    &[[f64; 3]]`; `isotropic` sets `[d, 0, 0, d, 0, d]`. Packed for libCEED by the dimension of
    the discretization: 2D `[m, D00, D01, D11, u0, u1]` (6), 3D `[m, D00, D01, D02, D11, D12,
    D22, u0, u1, u2]` (10); the z entries are not read in 2D.
  - `pde::measure_unit(dim: usize) -> &'static str`: `"um^2"` or `"um^3"`.
  - `pub(crate) struct Simplex` (`simplex.rs`): `fn new(vertices: &[[f64; 3]]) -> Simplex`
    (dim = `vertices.len() - 1`), `fn gradient(&self, i: usize) -> [f64; 3]`, `fn measure(&self)
    -> f64`, `fn facet_normal(&self, i: usize) -> [f64; 3]` (`-dim * measure * gradient(i)`).
  - `pub(crate) struct Kernels { geometry, points, transport, velocity: (QFunctionUser, &'static
    str), geometry_size: usize, data_size: usize }` and `pub(crate) fn kernels(dim: usize) ->
    &'static Kernels` in `qfunctions`: 2D sizes 5 and 6, 3D sizes 10 and 10.
  - In the pde tests' `common`: `pub const CUBE_SIDES: [&str; 6] = ["left", "right", "bottom",
    "top", "front", "back"]` (x = 0, x = 1, y = 0, y = 1, z = 0, z = 1) and `pub fn unit_cube(p:
    &Petsc, cells: u32, refinements: u32) -> Mesh` (`Mesh::from_generated` of
    `kuhn_box([0.0; 3], [1.0; 3], [cells; 3], "domain", CUBE_SIDES)` on process 0).

- [ ] **Step 1: The yardstick (its own `bench` commit).** Write the unit tests of
  `simulation::compare` first:
  - `summary_numbers_are_relative_to_their_group`: `{"a": [1.0, 1e-20], "b": {"x": 2.0}}`
    against `{"a": [1.0, 2e-20], "b": {"x": 2.0}}` gives one `Relative { path: "a[1]", value:
    1e-20 }` (the scale is the largest magnitude of the innermost array or object holding the
    number, here 1.0) and nothing for `b`.
  - `summary_integers_and_structure_must_match`: `{"n": 3}` against `{"n": 4}` gives a
    `Mismatch` at `n`; a key present on one side only gives a `Mismatch` naming it.
  - `skipped_keys_are_ignored`: differences under `phases`, `threads`, `partition` and
    `cells.seconds` give nothing (the `jq del` of `bitwise_vs.sh`).
  - `result_arrays_are_relative_to_their_largest_value`: two `ResultData` whose field `u` at
    time 1 differs by 1e-13 at one vertex with the largest `|u|` 2.0 give `Relative { value:
    5e-14 }`; a different mesh or time count is a `Mismatch`.

  Then the example `compare_runs` (prints each deviation above 0 and the largest; exits 1 above
  `--rtol`, default 0, or on any mismatch) and `RTOL` in `bitwise_vs.sh`: empty (default) keeps
  byte for byte; set, a part which differs is compared by `compare_runs --rtol $RTOL` and prints
  `within RTOL (largest <x>)` or fails. Document `RTOL` in `docs/development.md`. Verify:
  `heavy env RTOL=1e-12 scripts/bench/bitwise_vs.sh $BASE` on the unchanged tree prints
  `identical` for every part. Commit `bench(compare): runs compared within a relative tolerance`.

- [ ] **Step 2: Write the failing tests.**
  - `crates/mesher/tests/volume.rs` `kuhn_box_is_valid_and_tagged`: `kuhn_box([0.0; 3], [1.0,
    2.0, 3.0], [1, 2, 3], "domain", sides)` passes `validate()`, has 36 tetrahedra, 24 vertices,
    tetrahedra volumes summing to 6.0 within 1e-12, and 44 faces: 12 per x side, 6 per y side, 4
    per z side, each with all vertices on its plane.
  - `operators.rs` (3D twins, `unit_cube(&p, 2, r)`):
    `mass_integrates_volume_3d` (r 1: `1^T M 1 = 1` within 1e-12, every weight > 0),
    `diffusion_kills_constants_3d` (the twin's bound), `assembled_matches_shell_3d` (the twin's
    bound), `cells_have_their_area_tag_3d` (r 1, levels 0 and 1, `"domain"`),
    `anisotropic_tensor_integrates_exactly_3d` (r 1, `D = [2, 1, 0.5, 3, 0.25, 4]`: `a(x, x) =
    2`, `a(x, y) = 1`, `a(x, z) = 0.5`, `a(y, y) = 3`, `a(y, z) = 0.25`, `a(z, z) = 4`, each
    within 1e-12), `quadrature_points_cover_every_cell_3d` (r 0: the total number of points a
    multiple of 48 and at least 4 * 48, every point strictly inside the cube, `int x y = 0.25`
    within 1e-14), `interpolation_takes_the_values_at_the_nodes_3d` (r 1, `f = 1 + 2x + 3y + 4z`,
    essential `left`: NaN at x = 0, else within 1e-14),
    `boundary_load_integrates_the_fluxes_3d` (r 0: `1 . load(left 2, top 0.5) = 2.5` within
    1e-13; `x . load(left 1) = 0` and `y . load(top 1, bottom 1) = 1` within 1e-14; `domain`
    refused with `Unsupported` naming it; with `left` essential, `1 . load(top 1) = 0.75` within
    1e-14: the top face is 2 x 2 squares of two triangles, and each of the two squares at x = 0
    loses 1/8).
  - `crates/slidesim/tests/mesh3d.rs` `run_of_a_3d_lobule_stops_at_the_solver`: its assertion
    (stderr contains "meshes of dimension 3 (only dimension 2 is supported)") moves to the refusal
    of this task: exit 1 and stderr contains "the conservative flux on tetrahedra". Task 2 replaces
    the test by the run itself, so the task ends green.
  - `operators.rs`: `unit_tetrahedron_discretizes` replaces `three_dimensions_are_unsupported`:
    `unit_tetrahedron.msh`, `dimension() == 3`, weights summing to 1/6 within 1e-15, the four
    corners as nodes, and for the nodal values of `1 + 2x + 3y + 4z`: `p1_values` equal to it at
    every point and `p1_gradients` equal to `[2, 3, 4]` within 1e-14.
  - `coefficients.rs`: `raster_map_on_tetrahedra_is_error` (a table over the raster map `m` of
    the test Zarr arrays on `unit_cube(&p, 2, 0)`: `PdeError::Map` whose message contains `m`,
    `raster` and `3D`, on every process); `vertex_map_on_tetrahedra_is_its_p1_field` (the
    `VertexMap` `0.5x - 0.25y + 2z` on `unit_cube(&p, 2, 1)`: the coefficient values of the
    identity table `[[-10, -10], [10, 10]]` equal the map at every point within 1e-13, the map
    gradients `[0.5, -0.25, 2]` within 1e-13).
  - `verification.rs`: `spatial_order_p1_3d`: the problem of `spatial_errors` on
    `unit_cube(&p, 4, r)` for r in [0, 1, 2] with `phi3 = sin(pi x) sin(pi y) sin(pi z)`,
    `LAMBDA3 = 3 pi^2 D + K`, zero Dirichlet values on `CUBE_SIDES`, to t = 200: orders in
    `1.85..=2.15` (2D's `1.9..=2.1` holds on finer meshes than a 3D test can afford);
    `mass_conserved_with_zero_flux_3d` (the twin on `unit_cube(&p, 2, 1)`, its bound).
  - `multigrid.rs`: `iterations_bounded_3d`: the `Steady` problem (given a mesh instead of
    refinements) on `unit_cube(&p, 2, r)` for r in [1, 2, 3]: `assert_bounded` (at most 20 on
    the finest, at most 1.5 times the coarsest; the 2D test's bound on the unit cube, which the
    spec's "not a gate" for growth on the examples does not touch). If it fails, report the counts
    to the controller, who decides; do not loosen the bound; it does not count as a red task.
  - `coupling_terms.rs`: `stiff_sink_stays_non_negative_3d` (the twin on `unit_cube(&p, 2, 1)`).
  - The parity lists (`parallel_on_2_processes`, `parallel_on_3_processes`) of these binaries
    take `mass_integrates_volume_3d`, `assembled_matches_shell_3d`,
    `boundary_load_integrates_the_fluxes_3d`, `raster_map_on_tetrahedra_is_error`,
    `mass_conserved_with_zero_flux_3d`, `stiff_sink_stays_non_negative_3d`.

- [ ] **Step 3: Run them to see them fail.** `heavy cargo nextest run -p pde -E
  'test(/_3d$/) | test(=unit_tetrahedron_discretizes) | test(/tetrahedra/)'` and `-p mesher -E
  'test(=kuhn_box_is_valid_and_tagged)'`: FAIL (`kuhn_box` undefined, then `meshes of dimension
  3`, and the gate assertion of `mesh3d.rs`).

- [ ] **Step 4: Implement.**
  - The qfunctions: `SetupGeometry3D` (`q_data` of 10: `w det J`, then `J^-1` row by row, as the
    2D one stores `[b00, b01, b10, b11]`), `QuadraturePoints3D`, `Transport3D` and `Velocity3D`
    (the 2D formulas with the third component, the point data in the 3D layout above); the 2D
    functions stay as they are (their bits do not move); `EXPORT` the new ones.
  - The gate: dimensions 2 and 3; others `Unsupported("meshes of dimension {dim} (dimensions 2
    and 3 are supported)")`; the cell check names "cells other than simplices (triangles or
    tetrahedra)".
  - Every user of the kernels and sizes (`discretization.rs`, `operators.rs` `Transport` and
    `SourceField`, `flow.rs` `point_velocity`, `PointData::pack`) takes them from
    `kernels(dim)`.
  - `Simplex` by Gauss-Jordan with partial pivoting of `J = [x_1 - x_0, ..., x_dim - x_0]`;
    `p1_gradients` (any number of nodes per cell, `dim + 1`) and `boundary_facets` (facets of
    `boundary_faces()`, the normal the `facet_normal` of the cell's `Simplex` for the vertex not
    on the facet) use it; `boundary_load` gives `q |F| / dim` to each vertex of a facet `F`
    (`|F|` the length of that normal) and tests membership against `height_stratum(1)`.
  - `components.rs`: cells joined through facets (`height_stratum(1)`, the same points as
    `depth_stratum(1)` in 2D).
  - Rasters on tetrahedra: `map_values` refuses a raster on a discretization of dimension 3
    (`PdeError::Map`, "the raster map 'm' is 2D, the mesh is 3D", agreed on every process); a
    raster in 2D is sampled at `[x[0], x[1]]`.
  - `flow.rs` `tensors` builds the 3D tensor of the formula at `flow.rs:54` with `[f64; 3]`
    gradients (generic loops; Task 2 tests it). Until Task 2, `Fluxes::equilibrate` refuses
    dimension 3 (`Unsupported("the conservative flux on tetrahedra")`); `balance.rs`,
    `coefficients.rs` (`with_backflow`) and `fluxes.rs` (`edge_velocity`) read the two vertices
    of a 2D `BoundaryFacet` and place the `EDGE_GAUSS` points themselves (Task 2's first commit replaces them).
  - `Floating::area` and the docs of exchange volumes name the measure (um^2 in 2D, um^3 in 3D).
  - `Mesh::dimension`, `TetMesh::kuhn_box`, `unit_cube`; every consumer of the changed types
    compiles (`|[x, y, _]|` in the 2D tests; `cells::parameters` sums three coordinates).

- [ ] **Step 5: Run the tests, the suite and the yardstick.** The focused run of Step 3: PASS.
  `heavy env PROC_CPUS=$CPUS TEST_THREADS=2 scripts/check.sh`: green. `heavy env RTOL=1e-12
  scripts/bench/bitwise_vs.sh $BASE`: every part identical or within RTOL; log the largest
  deviation in the ledger.

- [ ] **Step 6: Commit** (two commits): `feat(mesher): TetMesh::kuhn_box, a box of Kuhn
  tetrahedra with tagged faces`; `feat(pde)!: P1 on tetrahedra, one code path for both
  dimensions, diffusion in 3D`.

### Task 2: Darcy on tetrahedra, and the first 3D run

**Files:**
- Modify: `crates/pde/src/fluxes.rs` (the patch solve rewritten, its module docs), `flow.rs`,
  `coefficients.rs` (`with_backflow`), `balance.rs` (`EdgeFlux` becomes `FacetFlux`),
  `problem.rs` (`Advection` carries the boundary fluxes), `discretization.rs` (`EDGE_GAUSS`
  goes); `crates/petsc/src/dm.rs` (`star`); `crates/simulation/src/{inputs.rs,lib.rs,result.rs}`,
  `crates/slidesim/src/run.rs`, `crates/contracts/src/summary.rs` (doc comments: units per
  dimension), `schemas/` (regenerated), `docs/contracts.md` (Units), `docs/usage.md` (what a 3D
  run writes)
- Test: `crates/petsc/tests/dm.rs`, `crates/pde/tests/{flow.rs,advection.rs}` (the users of the
  edge API), `crates/pde/tests/common/mod.rs` (`kuhn_cubes_tagged`),
  `crates/slidesim/tests/mesh3d.rs`, `crates/slidesim/tests/common/mod.rs` (the summary helpers
  of `cli.rs` and `driven.rs` it needs move here, with `residual`, `minima` and `variant`, which
  Task 4's generalised `non_negative` needs)

**Interfaces:**
- Consumes: `Simplex`, `BoundaryFacet`, `Discretization::boundary_facets`, `unit_cube`,
  `CUBE_SIDES`, `Mesh::dimension`, `measure_unit` (Task 1).
- Produces:
  - `Flow::cell_fluxes(&self, level: usize) -> &[[f64; 4]]`: per local cell, the flux out of it
    through each facet of its cone, in cone order (the fourth entry 0 in 2D).
  - `Flow::boundary_fluxes(&self, level: usize) -> &[(Point, f64)]`: the outward flux through
    each boundary facet on this process, sorted by facet point; exactly 0.0 on a wall without
    pressure condition.
  - `Flow::velocity(&self, level) -> &[[f64; 3]]`, `Flow::primal_velocity(&self, level) ->
    &[[f64; 3]]`, `Flow::solve_manufactured(.., exact: &dyn Fn([f64; 3]) -> f64, source: &dyn
    Fn([f64; 3]) -> f64)`, `Flow::pressure_l2_error(&self, exact: impl Fn([f64; 3]) -> f64)`,
    `Flow::nodal_velocity` with `dim` components per field.
  - `PointData::with_backflow(self, disc: &Discretization, boundary_fluxes: &[(Point, f64)],
    dirichlet: &[&str]) -> Result<PointData>`: for a facet of flux `F` which no Dirichlet tag
    marks, `max(0, -F) / dim` on the diagonal of each of its vertices.
  - `petsc::Dm::star(&self, point: Point) -> Result<Vec<Point>>`
    (`DMPlexGetTransitiveClosure` with `useCone = PETSC_FALSE`).
  - In the pde tests' `common`: `pub fn kuhn_cubes_tagged(p: &Petsc, cubes: &[[u32; 3]],
    tag_of_face: impl Fn([f64; 3], [f64; 3]) -> &'static str) -> Mesh`: the Kuhn tetrahedra of the
    listed unit cubes (the shared Kuhn function of Task 1), the boundary faces tagged by the
    closure of the face's centre and outward normal, `Mesh::from_generated` on process 0.
  - `ResultWriter::create` on a 3D mesh makes no store and `ResultWriter::write` then writes
    nothing; `Simulation::notes()` holds, for a 3D mesh, exactly `result: no result.zarr for a 3D
    mesh (result/1 holds triangles); the VTU files and summary.json are written`; the island
    note's unit from `measure_unit`; `check_inputs` refuses `result.raster` with a 3D scene
    (`OnEveryProcess`, "result.raster: raster output is 2D only, the scene is 3D").
  - Gone: `Flow::edge_fluxes`, `Flow::edge_velocity`, `EDGE_GAUSS`.

This task has three green commits: the 2D-only facet API (Steps 1-2), the simulation side of a 3D
run (Steps 3-4), the patch solve and the first 3D run (Steps 5-8). The yardstick runs after the
first and after the third, so the two 2D deviations are attributed separately.

- [ ] **Step 1: The facet API in 2D, tests first** (`crates/pde/tests/flow.rs` unless named).
  - `crates/petsc/tests/dm.rs` `star_is_the_points_around`: on two triangles sharing an edge,
    the star of a shared vertex holds the vertex, its three edges and both cells; of the shared
    edge, the edge and both cells.
  - The 2D tests move to the new API with their bounds unchanged (the `Edges` helper becomes
    `Facets`, built on `cell_fluxes` and `boundary_fluxes`; `advection.rs` likewise). Today's
    sweep already has `cells: Vec<[f64; 3]>`, so `cell_fluxes` and `boundary_fluxes` are its
    outputs, and the backflow and the balance read `boundary_fluxes`.

- [ ] **Step 2: Implement it in 2D** (no 3D yet): `cell_fluxes`, `boundary_fluxes`, the per-facet
  backflow (the normal component of RT0 is constant on a facet, so `max(0, -F) / dim` per vertex and
  `F * mean(c)` in the balance need no facet quadrature), `FacetFlux`;
  `EDGE_GAUSS` and the interim code of Task 1 (consumers placing Gauss points on a 2D
  `BoundaryFacet`) go; `Dm::star`. The solve itself is today's sweep. `heavy cargo nextest run -p
  pde -p petsc`: PASS; `check.sh` green; `RTOL=1e-12 bitwise_vs.sh $BASE`: within RTOL, log the
  largest deviation. Commits `feat(petsc): Dm::star` and `refactor(pde)!: fluxes per facet,
  boundary fluxes and backflow without facet quadrature`.

- [ ] **Step 3: The simulation side, tests first** (`crates/slidesim/tests/mesh3d.rs`).
  `run_of_a_3d_lobule_stops_at_the_solver` (updated in Task 1 to the refusal "the conservative flux
  on tetrahedra") stays until Step 6. New:
  - `raster_output_of_a_3d_run_is_refused` (Review Focus 5): `small.study.json` with `"result":
    {"raster": {"um_per_px": 2.0, "levels": 1}}` (`levels` is required, so the study parses and
    reaches the refusal): exit 1, stderr contains `result.raster` and `3D`, no `panicked`, `out`
    not created.
  - The note and the missing store are asserted by the run test of Step 6 (the run cannot get
    that far before the solve).
  FAIL: the run stops at the flux refusal, stderr lacks `result.raster`.

- [ ] **Step 4: Implement** the refusal, the note and the store skip (above); `run.rs` writes VTU
  and `summary.json` in 3D as in 2D; `docs/contracts.md` and the summary docs state the units per
  dimension: in a 3D scene amounts mM*um^3, flows um^3/s, rates mM*um^3/s, and
  `pressure_islands.area_um2` holds the volume in um^3 (the keys stay, the spec's ruling);
  `docs/usage.md` says what a 3D run writes; regenerate `schemas/`. The summary helpers move to
  `tests/common/mod.rs`. `raster_output_of_a_3d_run_is_refused`: PASS; `check.sh` green;
  `RTOL=1e-12 bitwise_vs.sh $BASE` within RTOL. Commit `feat(simulation): the units of a 3D run,
  no result.zarr and no raster output for a 3D mesh`.

- [ ] **Step 5: The patch solve, tests first** (`crates/pde/tests/flow.rs` unless named; maps of
  3D tests are `VertexMap`s inserted with `Maps::insert_vertices`).
  - `pressure_order_3d`: `p = sin(pi x) sin(pi y) sin(pi z) + x + 0.5 y`, the direction map `x +
    0.5 y + 0.25 z`, `k_along` 3, `k_across` 1, `g0` 0.1, viscosity 2 (so `K = I + 2 g g^T /
    (|g|^2 + 0.01)`, `g = (1, 0.5, 0.25)`, all six entries nonzero), the source `-(K : hess p) /
    mu`, Dirichlet values from `p` on `CUBE_SIDES`, on `unit_cube(&p, 2, r)` for r in [1, 2, 3]:
    `assert_orders` (pressure at least 1.85, the bound of `spatial_order_p1_3d` on the same
    h; primal velocity at least 0.9), `assert_conservative_orders` (at least 0.9), and
    `assert_conserved` (the inflow balances the source within 1e-8 of the scale). `assert_orders`
    takes the pressure bound as an argument (1.9 in 2D, 1.85 in 3D); if 1.85 misses, report to the
    controller, no loosening. Its results join `parity` with the 2D bound.
  - `uniform_flow_3d`: pressure 1 on `left`, 0 on `right`, `k_along = k_across = 2`, viscosity
    0.5, on `unit_cube(&p, 2, 1)`: the conservative and the primal velocity are `(4, 0, 0)` at
    every quadrature point of every level within 1e-10; the tag flows `left` 4 and `right` -4
    within 1e-10 relative; every boundary flux of a facet of `bottom`, `top`, `front`, `back` is
    0.0 exactly.
  - `cell_fluxes_sum_to_zero_3d`: the permeability of `pressure_order_3d`, pressure 1 on `left`,
    0 on `right`, no source, `unit_cube(&p, 2, 1)`: on every level every cell's fluxes add up to
    at most 1e-12 times the largest cell flux of the level, and the two cells of each interior
    facet have opposite fluxes through it within the same bound.
  - `tag_flows_equal_facet_flux_sums_3d`: the flow of `cell_fluxes_sum_to_zero_3d`: for `left`
    and `right`, minus the sum of the boundary fluxes of the tag's facets over all processes
    equals the tag flow within 1e-10 of the largest tag flow.
  - `adjacent_pressure_tags_3d` (Review Focus 3): pressure 1 on `left` and 0 on `bottom` (they
    meet along an edge), the permeability of `pressure_order_3d`: `|Q_left + Q_bottom| <= 1e-10
    |Q_left|`, each tag's facet fluxes add up to its flow within 1e-10 of `|Q_left|`, cell sums
    as in `cell_fluxes_sum_to_zero_3d`.
  - `pinched_vertex_3d_is_error` (Review Focus 1): the mesh is `kuhn_cubes_tagged(&p, &[[0, 0,
    0], [0, 0, 1], [0, 1, 1], [1, 1, 1], [1, 1, 0]], tag)` (one piece; the first and the last
    touch only along the edge x = y = 1, 0 <= z <= 1; only (1, 1, 0) is pinched, and the cells
    around it are those two, not joined through a face; (1, 1, 1) is face-connected), `tag`
    giving `left` to the faces at x = 0 of the first cube, `right` to the faces at x = 2 of the
    last, `wall` to the rest; pressure 1 on `left`, 0 on `right`: `Flow::solve` fails on every
    process with `PdeError::Unsupported` whose message contains "not connected through their
    faces" (or, if `Mesh::from_generated` refuses the mesh, a `MeshError` naming it); no panic.
  - `flow_on_the_small_lobule_3d`: `Mesh::load` of `testdata/studies/lobules3d/small.scene.json`
    with the perfusion of `small.study.json` and the zonation `VertexMap` of
    `mesher::Lobules3d::position`: `portal_wall` flow > 0, `central_wall` < 0, their sum within
    1e-8 of the portal flow; every boundary flux of a `field_cut` facet 0.0; every velocity
    finite; cell sums as above. Print the tetrahedra and the flows.
  - Parity lists of `flow.rs`: `uniform_flow_3d`, `cell_fluxes_sum_to_zero_3d`,
    `tag_flows_equal_facet_flux_sums_3d`, `pinched_vertex_3d_is_error`.

  Run: `heavy cargo nextest run -p pde --test flow -E 'test(/_3d$/)'`: FAIL ("the conservative
  flux on tetrahedra").

- [ ] **Step 6: Implement the patch solve** (`fluxes.rs`). The record of a local cell
  (broadcast through `Overlap` as now): its global number, the residual `r_K(z)` of each of its
  `dim + 1` vertices (closure order) and the target of each of its `dim + 1` facets (cone
  order), `(u_K . N_F) / dim` with `u_K` the cell mean of the primal velocity and `N_F` the
  outward normal of the facet's measure. Residuals as now, `phi_i(x) = 1 + grad phi_i . (x -
  x_i)` from `Simplex`. For each vertex `z` of a local cell, once, on the overlap DM:
  ```text
  cells K_1..K_n   the cells of star(z), sorted by global number
  facets at z      per cell the dim facets of its cone containing z
  unknowns mu      one per interior facet at z, oriented from its cell of the smaller global
                   number to the other; one per boundary facet at z whose last listed pressure
                   tag is tag(z) (the last listed pressure tag on the star of z, as now, so a
                   facet also marked by a later tag is not free): "free"; every other boundary
                   facet at z carries 0
  errors           tag(z) set and no free facet: Some(tag) (today's "marks a point inside");
                   the cells not one component through their facets at z: Unsupported("a vertex
                   whose cells are not connected through their faces at it (where the boundary
                   touches itself), for the conservative flux")
  B (n x m)        +1 where mu leaves the cell, -1 where it enters (a free facet: +1, its cell)
  t                interior facet: the mean of the targets of its two cells, in its orientation;
                   free facet: its cell's target
  solve            L = B B^T, lambda = L^-1 (r - B t) by Cholesky; without a free facet L is
                   singular (constants): lambda of K_1 is 0, its row and column dropped, K_1 takes
                   the residual of the vertex (rounding after the refined solve)
                   mu = t + B^T lambda
  ```
  `B t` and `L` are summed in a fixed order (per cell in cone order, the unknowns ordered by the
  global numbers of their cells, never by local point numbers), so the processes agree bit for
  bit. The flux out of a cell through a facet is the sum of its moments over the facet's
  vertices. The RT0 velocity `u(x) = sum_F F_F (x - x_F) / (dim |K|)`; the velocities from
  `cell_fluxes`. In 2D this is the projection of the targets onto the same affine set as today's
  sweep, so the moments equal today's up to rounding, with one exception: where no facet is free
  (inner vertices, wall-only boundary vertices) the residual `sum_K r_K(z)` (about 1e-16 of the
  node flows after the refined solve) moves from today's last-walked cell to `K_1`, the smallest
  global number. State this in the module docs of `fluxes.rs` and `flow.rs` (which describe the
  patch graph in both dimensions, facets, `um^dim/s`) and in the commit. The yardstick decides:
  expected within 1e-12, not bitwise; a changed count (a limiter, Newton or fallback flip by
  rounding) goes to the controller.

- [ ] **Step 7: The first 3D run** (`mesh3d.rs`).
  `run_of_a_3d_lobule_writes_vtu_and_summary` replaces `run_of_a_3d_lobule_stops_at_the_solver`:
  `slidesim run lobules3d/small.study.json`: exit 0; stdout has the mesher steps, the
  tetrahedra quality line and the note above; `out` holds `pressure.vtu`, `velocity.vtu`,
  `tracer_0.vtu` to `tracer_2.vtu` and `summary.json`, and no `result.zarr`; `NumberOfCells` of
  `tracer_2.vtu` is the tetrahedra of the quality line; the `velocity` array of
  `velocity.vtu` has `NumberOfComponents="3"`; the tracer's minimum at every output is at least
  0.0; every interval balance of `tracer` after the first closes to 1e-10 of its largest term;
  `perfusion.tag_flows`: `portal_wall` > 0, `central_wall` < 0, their sum within 1e-8 of the
  portal flow; `total_mass` increases. (This run exercises AFC and BDF2 in 3D.)

- [ ] **Step 8: Run the tests, the suite and the yardstick.** Step 5's run and
  `heavy cargo nextest run -p pde -p petsc -p slidesim --test mesh3d`: PASS. `check.sh` green.
  `RTOL=1e-12 bitwise_vs.sh $BASE`: within RTOL; log the largest deviation. Open `tracer_2.vtu`
  and `velocity.vtu` of the run with `scripts/render_vtu.py` (or ParaView) and look at them: the
  tracer enters at the portal tracts, the velocity runs from the portal tracts to the central
  vein; note what looks off in the ledger and fix it in this task.

- [ ] **Step 9: Commit** `feat(pde)!: Darcy on tetrahedra, fluxes equilibrated on the graph of a
  vertex patch, per facet` (the residual placement stated in its body), then `test(slidesim): the
  first 3D run, Darcy and a tracer on the small lobule`.

### Task 3: The first 3D run on two processes

**Files:**
- Modify: `.config/nextest.toml`
- Test: `crates/slidesim/tests/mesh3d.rs`

**Interfaces:**
- Consumes: the 3D run of Task 2.
- Produces: nothing new.

- [ ] **Step 1: Write the test** (`mesh3d.rs`). `two_ranks_match_one_3d`: `small.study.json`
  shortened to `time.end` 5 s, outputs [0, 2.5, 5], on 1 and on 2 processes: `l2_norm`,
  `total_mass`, the tag flows and the balances within 1e-10 relative (the bounds of
  `two_ranks_match_one_with_perfusion`). `.config/nextest.toml`: it runs alone (the filter of the
  tests which start `mpiexec`).

- [ ] **Step 2: Run it.** `heavy cargo nextest run -p slidesim --test mesh3d`: PASS at once is
  allowed (it verifies Task 2 on two processes). A failure is a parallel assumption left in the
  3D path: find it with superpowers:systematic-debugging and fix it in the shared code path; run
  the 2D twin too, and `RTOL=1e-12 bitwise_vs.sh $BASE` when non-test code changed.

- [ ] **Step 3: Run the suite.** `check.sh` green.

- [ ] **Step 4: Commit** `test(slidesim): a 3D run on two processes matches one` (and any
  `fix(...)` before it).

### Task 4: Cells and the driven coupling on tetrahedra

**Files:**
- Modify: `crates/cells/src/{lib.rs,parameters.rs,kernel.rs,batched.rs,engine.rs}` (the
  centroid of a cell has `dim` coordinates), `crates/simulation/src/coupled.rs`,
  `crates/simulation/src/coupled/driven.rs` (messages: the coordinates and `mM*um^dim` by the
  dimension), `docs/methods/cells.md` (volumes per dimension), `crates/cells/Cargo.toml` (`mesher` as a dev-dependency, for `kuhn_box` in the cells tests),
  `.config/nextest.toml`
- Create: `testdata/studies/lobules3d/linear.study.json` (the linear model of
  `cells_toy/cells.study.json` on `small.scene.json`, `solver` `batched`, `refinements` 0),
  `testdata/studies/lobules3d/spt.study.json` (`cells_toy/spt.study.json` on `small.scene.json`,
  `solver` `batched`, `refinements` 0)
- Test: `crates/cells/src/lib.rs` (unit), `crates/cells/tests/batched.rs`,
  `crates/slidesim/tests/driven.rs`

**Interfaces:**
- Consumes: `Discretization::dimension`, `measure_unit` (Task 1).
- Produces: `CellsError::Element { element: u64, centroid: [f64; 3], dim: usize, message: String }`
  displayed `element {element} at ({c0}, {c1}[, {c2}]) um: {message}` with the first `dim`
  coordinates (2D text unchanged), encoded with its `dim`; `CellSetup::centroids: Vec<[f64; 3]>`
  and `CellSetup::dim` (z = 0 in 2D, as everywhere in the Architecture).

- [ ] **Step 1: Write the failing tests.**
  - `cells` unit: `element_error_names_its_3d_centroid`: `Element { element: 7, centroid:
    [1.5, -2.25, 3.0], dim: 3, message: "m" }` displays `element 7 at (1.5, -2.25, 3) um: m`, and
    the encode and decode round trip keeps the three coordinates; with `[1.5, -2.25, 0.0]` and
    `dim: 2` it displays `element 7 at (1.5, -2.25) um: m`.
  - `crates/cells/tests/batched.rs` `setup_on_tetrahedra`: `CellSetup::new` on the mesh of
    `kuhn_box([0.0; 3], [1.0; 3], [2; 3], "domain", sides)` refined once (`Mesh::from_generated`,
    as `unit_cube` of the pde tests) with one area `domain`: 384 cells over all processes (48
    tetrahedra refined once), every centroid of `dim` 3 inside the cube, their mean (0.5, 0.5, 0.5) within 1e-12.
  - `driven.rs`: `driven_conservation_3d` (`lobules3d/linear.study.json`: `assert_conserved`);
    `driven_non_negative_3d` (`lobules3d/spt.study.json` through `non_negative`, generalized to
    take the study, with `f_metabolism` 1 and 100: every bound of `driven_non_negative`, 15 split
    steps); `driven_non_negative_3d_on_2_processes` (`f_metabolism` 100, 2 processes; runs
    alone in `.config/nextest.toml`).

- [ ] **Step 2: Run them to see them fail.** `heavy cargo nextest run -p cells -p slidesim -E
  'test(/3d/) | test(=setup_on_tetrahedra)'`: FAIL for the unit test and `setup_on_tetrahedra` (the centroid type); the 3D driven runs may
  already pass after Task 1 (`cells::parameters` sums three coordinates), which is allowed: they
  verify.

- [ ] **Step 3: Implement** the centroids and the messages. Anything else a 3D run of the cells
  shows (a 2D assumption in the exchange or the drive) is fixed in the shared code path.

- [ ] **Step 4: Run the tests, the suite and the yardstick.** Step 2's run: PASS (log the
  minima, passes, fallbacks and wall time of the 3D runs); `check.sh` green; `RTOL=1e-12
  bitwise_vs.sh $BASE` within RTOL (the centroids and messages are non-test code).

- [ ] **Step 5: Commit** `feat(cells): the driven coupling on tetrahedra` (studies and tests
  included).

### Task 5: Transport with algebraic flux correction on tetrahedra

**Files:**
- Test: `crates/pde/tests/{advection.rs,positivity.rs,high_peclet.rs}`
- Modify, only where a test shows an assumption of 2D: `crates/pde/src/{problem.rs,balance.rs}`
  (a fix gets its own `fix(pde)` commit)

**Interfaces:**
- Consumes: `unit_cube`, `CUBE_SIDES`, the 3D `Flow` (`boundary_fluxes`), `Problem` (Tasks 1-2; the 3D run of Task 2 already exercises AFC and BDF2).
- Produces: nothing new; the 3D guarantees of transport, tested.

- [ ] **Step 1: Write the tests** (direction maps as `VertexMap`s; flows by `Flow::solve` with
  pressures on `left` and `right`; 3D twins keep the 2D bounds unless stated).
  - `orders_low_peclet_3d`: the problem of `advection_errors` on `unit_cube(&p, 2, r)` for r in
    [1, 2, 3], the nominal size `0.5 / 2^r`, the cell Peclet number 0.5, the uniform flow along
    x: orders at least 1.8 (the 3D meshes are coarser than the 2D ones of the 1.9).
  - `mass_balance_closes_3d`: the twin of `mass_balance_closes` on `unit_cube(&p, 2, 1)`, flux
    0.1 on `top`, source 0.3.
  - `no_advection_defect_with_conservative_velocity_3d`: the twin.
  - `steep_front_stays_non_negative_3d`: the twin of `steep_front_stays_non_negative` on the
    small 3D lobule with its flow (Peclet 100 at the largest speed, Courant 0.5): the minimum of
    every step at least 0.0.
  - `discrete_maximum_principle_3d`: the twin on `unit_cube(&p, 2, 2)`: maximum below 1.0, minimum
    at least 0.0.
  - `interval_balance_closes_with_the_limiter_3d`: the twin (residual at most 1e-9 of the scale,
    minimum at least 0, outflow > 0).
  - `sliver_keeps_non_negative_3d` (Review Focus 4): `kuhn_box([0.0; 3], [1.0; 3], [2; 3],
    "domain", CUBE_SIDES)` with its centre vertex (0.5, 0.5, 0.5) moved to (0.5, 0.5, 0.97) (the
    tetrahedra between it and the face z = 1 nearly flat), through `Mesh::from_generated`
    refined once; pressure 1 on `left`, 0 on `right`; a tracer with
    Dirichlet 1 on `left` at the cell Peclet number 100: every equilibrated velocity finite,
    the minimum of every step at least 0.0, the maximum at every step at most 1.0 plus the 2D twin's
    tolerance (the nodes on `left` hold 1.0 exactly), the interval balance closes to 1e-10 of its
    largest term.
  - `high_peclet.rs`: `failed_steps_are_taken_again_3d` (the twin on `unit_cube(&p, 2, 1)`: the
    fallback path of BDF2 in 3D).
  - Parity lists: `mass_balance_closes_3d`, `discrete_maximum_principle_3d`,
    `failed_steps_are_taken_again_3d`.

- [ ] **Step 2: Run them.** `heavy cargo nextest run -p pde -E 'test(/_3d$/)'`. A failure is a
  2D assumption left: find it with superpowers:systematic-debugging, fix it in the code path
  both dimensions share, and run the 2D twin too.

- [ ] **Step 3: Run the suite and the yardstick.** `check.sh` green; when a `fix(pde)` landed,
  `RTOL=1e-12 bitwise_vs.sh $BASE` within RTOL too.

- [ ] **Step 4: Commit** `test(pde): transport with algebraic flux correction on tetrahedra`
  (and any `fix(pde): ...` before it).

### Task 6: The prism check

**Files:**
- Create: `testdata/studies/lobules3d/prism.scene.json` (3D: `lobule_radius_um` 100, `rings` 0,
  `zonation` `{"map": "zonation"}` (the field is required), `jitter` 0, `seed` 0, centre 15 um `central_wall`, corner 12 um `portal_wall`, `outer_tag`
  `field_cut`, `area_tag` `tissue`, `size` `wall_um` 6, `interior_um` 16, `axial` `height_um`
  20, `spacing_um` 300), `testdata/studies/lobules3d/prism2d.scene.json` (the same with
  `dimension` 2 and no `axial`, `zonation` included: the 2D floor `min(6, 2 pi 12 / 12) = 6` does not bind, so the
  sizes match), `testdata/studies/lobules3d/prism_tracer.study.json` (the tracer and perfusion
  of `small.study.json`, `time` end 60, dt 0.5, outputs [0, 15, 30, 45, 60]),
  `testdata/studies/lobules3d/prism_spt.study.json` (fields, cells and perfusion of
  `lobules/spt_quick.study.json`, `time` end 300, dt 10, outputs [0, 150, 300], `split_step` 60),
  both on `prism.scene.json`; `crates/pde/tests/prism.rs`, `crates/slidesim/tests/prism.rs`
- Modify: `.config/nextest.toml` (the two CLI tests local only, beside their 2D peers)

**Interfaces:**
- Consumes: everything above. `H = 20` um; a 3D amount or flow over `H` is compared with the 2D
  one; the bound of each quantity is 1 % of the largest magnitude of the 2D run's values of it.

- [ ] **Step 1: Write the tests.**
  - `crates/pde/tests/prism.rs` `prism_flow_matches_2d` (1 process): the meshes of both scenes by
    `Mesh::load`, `Flow::solve` with the perfusion of `prism_tracer.study.json` and the zonation
    `VertexMap` of `Lobules::position` and `Lobules3d::position`:
    - pressure: at every node of the 3D finest level, `|p3(x, y, z) - p2(x, y)| <= 0.01 max p2`
      (3.9 Pa), `p2` the P1 interpolant of the 2D pressure (the triangle containing `(x, y)`; a
      node outside every triangle, on a wall chord of the other mesh, takes the nearest
      triangle's value with clamped barycentric coordinates);
    - flows: for `portal_wall` and `central_wall`, `|Q3 / H - Q2| <= 0.01 max |Q2|`;
    - velocity: the L2 norms of the conservative velocity, `| ||u3|| / sqrt(H) - ||u2|| | <= 0.01
      ||u2||`, and the z component `||u3_z|| <= 0.01 ||u3||`; print the largest pointwise
      difference of the velocity at the 3D quadrature points against the 2D velocity at `(x, y)`
      (reported, not gated: the velocity is piecewise linear on two different meshes, so a pointwise
      difference measures O(h), not the prism). This reads the spec's goal 3 ("velocity ... within
      1 % of the 2D run's largest value") as the norm comparison above; name that reading on the
      results page and tell the controller it differs from the spec's literal wording.
  - `crates/slidesim/tests/prism.rs` (each run on 1 process, the 2D study by `variant` with the
    scene `prism2d.scene.json`):
    - `prism_tracer_outlet_matches_2d`: at every output interval `k`, the outlet `out = -
      mass_balance[k].boundary.central_wall.advective` and `total_mass[k]`, each `|x3 / H - x2|
      <= 0.01 max_k |x2|`.
    - `prism_spt_uptake_matches_2d`: at every output, `cells.exchanged.S` the same way.
  - Print every deviation as a fraction of its bound.

- [ ] **Step 2: Run them.** `heavy cargo nextest run -p pde --test prism` and `-p slidesim --test
  prism`. A miss is a finding: report the deviations and the mesh counts to the controller with
  a measured cause (finer `wall_um` on both sides shows whether it is discretization); never
  widen the 1 % bound.

- [ ] **Step 3: Run the suite.** `check.sh` green (the yardstick when a fix landed).

- [ ] **Step 4: Commit** `test(slidesim): the prism check, a straight 3D lobule against the 2D
  lobule`.

### Task 7: 2D against BASE, the methods and the results

**Files:**
- Modify: `docs/methods/perfusion.md` (the equilibration on the graph of a vertex patch, facets
  and RT0 in both dimensions), `docs/methods/transport.md` (the backflow and the boundary terms
  per facet; 3D), `docs/methods/index.md` (dimensions), `crates/pde/src/lib.rs` (crate docs:
  "Supported: triangles in 2D and tetrahedra in 3D, degree 1"), `docs/results/index.md`
- Create: `docs/results/2026-12-lobule-3d-solvers.md` (`2026-11-` if measured in November)

**Interfaces:**
- Consumes: the whole branch.

- [ ] **Step 1: The 2D gate.** `heavy env RTOL=1e-12 scripts/bench/bitwise_vs.sh $BASE` with the
  default studies, then with `LOBULE=testdata/studies/cells_toy/spt.study.json
  RING1=testdata/studies/channel/study.json`: every part identical or within RTOL. Record the
  largest deviation per study. Any count that differs or a deviation above 1e-12 goes to the
  controller with its numbers before anything else in this task.

- [ ] **Step 2: Measure the 3D runs** (1 process on CPUs 6-9, `--pass-counters`, and
  `-perfusion_ksp_converged_reason` for the pressure solves): `lobules3d/small.study.json`,
  `prism_tracer`, `prism_spt`, and a slab variant of `small.scene.json` (`lobule_radius_um` 300,
  `centre` 30, `corner` 24, `wall_um` 20, `interior_um` 50, `height_um` 150; part A's slab, about
  6.2 x 10^4 tetrahedra) with the tracer study to 60 s: tetrahedra, wall time per phase, steps,
  Newton and Krylov iterations per Newton step, pressure iterations; the slab on 2 processes
  too. The growth of Krylov iterations per Newton step from the small lobule to the slab above 2
  times is a finding (spec ruling), stated, not a gate.

- [ ] **Step 3: Write the results page**: the meshes and runs of Step 2 (a table), the prism
  deviations of Task 6 as fractions of their bounds, the 2D deviations of Step 1, the reading of the velocity comparison (norms, since a
  pointwise comparison measures O(h)), the placement of the vertex residual in the equilibration
  (it moves from today's last-walked cell to the cell of the smallest global number), and what is
  left for part C (result/2, the slicer, the examples). The exact commands to rerun every
  number. Add it to `docs/results/index.md`.

- [ ] **Step 4: The methods docs** (above), with the formulas of the patch problem and of RT0
  in `dim` dimensions, and the statement that the vertex residual of a vertex without a free
  facet sits in the cell of the smallest global number (2D: it moved there from the last-walked
  cell of today's sweep, by rounding). `zensical` strict build passes (part of `check.sh`).

- [ ] **Step 5: Run the suite.** `check.sh` green.

- [ ] **Step 6: Commit** `docs: the solvers in 3D, the patch equilibration, the first 3D runs`.
