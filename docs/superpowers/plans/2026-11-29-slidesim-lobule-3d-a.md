# slidesim: lobules in 3D, part A (generator and mesher) - Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a `scene/1` with `dimension: 3` and the `lobules` source meshes into tetrahedra (vessels
cut out by Mmg's level-set mode, tagged walls) through `slidesim mesh` and the run path, is
inspectable as VTU, and the generated zonation becomes a P1 field on each mesh level (2D and 3D).

**Architecture:**
- `crates/mmg-sys`: bindgen on the installed `libmmg3d.h`, no own link line (natively
  `libpetsc.so` exports Mmg's symbols, in wasm32 PETSc's static link line has `libmmg`); a C
  shim for Mmg's variadic `Init_mesh` / `Free_all`.
- `crates/mesher`: a safe `Mmg3d` wrapper; `Curve` (centripetal Catmull-Rom with Newton nearest
  points); `Lobules3d` (the geometry: axes, signed distances, clearance, level set, size,
  zonation, surfaces); `generate_volume` (Kuhn box, `mmg3d`, `mmg3dls`, the tagged `TetMesh` and
  its `TetQuality`); `GeneratedMesh` / `MeshQuality` (triangles or tetrahedra) with the DMPlex
  conversion.
- `crates/mesh` loads either dimension through `Mesh::from_generated`; the solver's
  `dim != 2` gate stays (part B), so a 3D run stops with a clear error after the mesh is made.
- The zonation: `maps::VertexMap` (an exact function of the position) which the consumers
  evaluate at the vertices of the level they sample on and interpolate linearly
  (`Discretization::p1_values`, `p1_gradients`); rasters are untouched.

**Tech Stack:** Rust 1.100.0, PETSc v3.26.1 with Mmg 5.8.0 (`mmg3d`, `MMG3D_mmg3dls`), bindgen
0.73, cc, spade 2.15.1, rstar 0.14, wasi-sdk 34.0 (`wasm32-wasip1`), cargo-nextest, MPI.

**Spec:** `docs/superpowers/specs/2026-11-29-slidesim-lobule-3d-design.md` (binding; this plan
is its part A, "Base and order").

## Global Constraints

- **CPUs.** At most 10 CPUs in total. The 3D track runs on CPUs 5-9: `taskset -c 5-9 nice -n 10`,
  `CARGO_BUILD_JOBS=5`, nextest `--test-threads 2`, MPI `-n` at most 2 in new tests, and
  `PROC_CPUS=5-9 TEST_THREADS=2 CARGO_BUILD_JOBS=5 scripts/check.sh` (its existing 3-process
  tests stay confined to 5-9). The track pauses when the controller says the parallel plan
  measures scaling. Small, short runs.
- **Processes.** No process outlives its launcher (`scripts/lib/proc.sh`); check
  `pgrep -fa 'slidesim|mpiexec|wasmtime|node'` after each run.
- **Commits.** Conventional commits (types as in the history; `bench`/`build` for scripts). A new
  script gets its own `bench` or `build` commit. Never the em dash. No agent attribution
  anywhere: no `Co-Authored-By`, no "Generated with", in commits, PRs, docs or code. Never
  hand-edit CHANGELOG or generated files: `cargo run -p contracts --example write-schemas`
  regenerates `schemas/`.
- **Dependencies.** Our own libraries at their latest release. Mmg's licence (LGPL) as already
  accepted (`docs/licenses.md`); no GPL dependency; no new library to build.
- **No backwards compatibility.** Contracts break at the root and every consumer moves:
  `zonation.um_per_px` and `Mesh::from_tagged` go, no aliases.
- **Contract changes at the root:** `crates/contracts`, the schemas, `docs/contracts.md`, every
  consumer (Rust, `wasm/js`, the viewer, testdata, the docs).
- **Base.** The worktree's local `main` is stale (dab348f). Every bitwise comparison and the
  whole-branch review diff run against 44bb5b5 (`origin/main`), never local `main`.
- **2D results** stay within relative 1e-12 of 44bb5b5 except the named zonation change (Task 2,
  regenerated in its second commit).
- **`scripts/check.sh` passes at the end of every task.** Task 2 has two commits (the code, then
  the regeneration of the values it changes); the check is green after the second. Never mark
  an assertion `#[ignore]` to get there.
- **Units** um, s; lengths of the generator in um.

## Review Focus

1. **Specs at the edge of the contract** (jitter 0.25 with the largest radii the 2D check
   allows): the generator either meshes or refuses with `VesselsTooClose`, never an Mmg failure,
   a panic or a hang. Task 5 test `edge_specs_mesh_or_refuse`.
2. **Mmg failing** (a real failure, provoked through Mmg's memory cap `memory_mb`, as the wasm
   memory cap would): a named error with the step (`adapt` or `level set`) and Mmg's code, on
   every process of a run, no process waiting. Task 1 tests `mmg_failure_is_an_error` (the real
   failure) and `wrong_sizes_length_is_invalid_mesh`, Task 7 test
   `failure_of_a_3d_lobule_on_process_0_stops_all` (the broadcast).
3. **The P1 zonation on refined levels**: vertices of a refined level lie inside the hole circles
   (chord midpoints) where the distance clamps; the values stay in [0, 1], finite, and the
   gradient finite on every level. Task 2 test `zonation_is_bounded_on_every_level`.
4. **Where three surfaces meet** (a portal tract crossing the lateral border and a plane): every
   boundary face gets a tag, the faces at a crease go to the nearer surface only within the band
   `h_w` of the crease, and the tissue is one connected piece (no sliver cut off between a tube
   and the bisector). Task 5 tests `ring_1_faces_are_tagged_and_connected` and
   `faces_at_a_crease_go_to_the_nearer_surface`.
5. **A 3D `mesh.json` given back** (the inputs' mesh of the browser build, `Inputs.mesh`): it
   parses as tetrahedra, and a 2D mesh with a 3D scene (or the reverse) is a named error. Task 6
   test `generated_mesh_round_trips_through_json`, `input_mesh_dimension_must_match_the_scene`.

## Shared files with feat/parallel

Part A merges before or after `feat/parallel` (plan
`docs/superpowers/plans/2026-11-29-slidesim-parallel.md` there); whichever is second rebases.
Shared, and how part A keeps its side small:

| File | Parallel | Part A, kept small by |
| --- | --- | --- |
| `crates/simulation/src/lib.rs` | T1, T3 (summary, `one_thread`) | only `read_maps`/`zonation_map` (bottom of the file) and the quality log line |
| `crates/simulation/src/inputs.rs` | - (doc only) | the type of `mesh` |
| `crates/mesh/src/lib.rs` | T8 (partition weights in `from_dm`, `select_partitioner`) | `from_dm` untouched; changes in `generate`, `from_generated`, `mesh_serial`, docs |
| `crates/pde/src/coefficients.rs` | T5 (`PointData` to `Arc`) | only `map_values_at` and its two callers; `PointData` untouched |
| `crates/pde/src/discretization.rs` | T5 (`Shared` to `Arc`) | two new methods appended at the end of `impl Discretization` |
| `crates/pde/Cargo.toml` | T5 (dependencies) | one line: `mesher` as a dev-dependency (Task 2) |
| `crates/slidesim/src/main.rs` | T3 (`--threads`) | only the help text of `mesh` |
| `crates/slidesim-wasm/src/lib.rs` | T11 | the type of the inputs' mesh and of the quality (two lines) |
| `crates/slidesim-wasm/Cargo.lock` | lock | gains `mmg-sys` under `mesher` in Task 1 (`scripts/wasm/build.sh:140` builds `--locked`, so the browser step of Task 1's check needs it) |
| `crates/cells/tests/engine.rs` | T13 | one `Maps::get` call site |
| `crates/slidesim/tests/{cli,driven,coupled}.rs` | T1-T8 tests | new CLI tests go into a new file `tests/mesh3d.rs`; the regenerated values (Task 2's second commit) touch these, and Task 7 moves the helpers `slidesim`, `slidesim_parallel`, `mesh_args` out of `cli.rs` into `tests/common/mod.rs` (moved, not copied) |
| `docs/contracts.md`, `docs/usage.md`, `docs/development.md` | T1, T3, T9, T11 | edits in the scene/1 and `slidesim mesh` sections, one crate row |
| `docs/results/2026-11-driven-coupling.md`, `docs/results/index.md`, `zensical.toml` | T1, T9 | numbers lines only (Task 2's second commit); one nav line each (Task 7) |
| `Cargo.lock` | rayon | `mmg-sys` |

If `feat/parallel` merged first, Task 2's regeneration commit goes on top of it, and its ledger
(`docs/results/2026-11-parallel.md`, measured on the raster zonation) gets a one-line note, not
new numbers. If part A merged first, the parallel rebase reruns its `bitwise_vs.sh` against the
new parent.

## Where the spec leaves a choice, this plan decides

- `tol` of the surfaces that are no tubes (step 5's `wall_um^2 / (4 r)` is 0 for `r` infinite):
  the planes 1e-6 um (exact faces of the box), the lateral bisector `interior_um^2 / R` (its P1
  cut at the interior size).
- The size field keeps 2D's small-vessel cap: `h_w = min(wall_um, 2 pi r / 12)` (Task 4).
- Seeding per height: `k = 0` is the 2D draw, so the plane `z = 0` is the 2D lobule (Task 4).
- The tissue is the positive side of the level set, Mmg's `MG_PLUS` (checked in Task 1).
- `Inputs.mesh` (the browser build's mesh of the inputs) takes a 3D `mesh.json` too (Task 6).
- The fixtures of the zonation change are regenerated in Task 2's second commit (fixtures and
  `docs/results` numbers together); the first commit's body names the value assertions that the
  code changes (Global Constraints).
- `p1_gradients` returns `[f64; 2]` (2D), as the existing `quadrature_points` and
  `map_gradients_at` are 2D; part B generalises them together (Task 2).
- The 2D displaced lattice, Delaunay and corners per height are one function that `Lobules` and
  `Lobules3d` both call, not a copy (Task 4).
- The faces at a crease (where a tube meets the lateral bisector, chamfered by Mmg by O(h)) go to
  the nearer surface within `h_w` of the crease; a face claimed by no surface outside that band
  stays an error (Task 5).

---

### Task 1: `crates/mmg-sys` and the safe `Mmg3d` wrapper

**Files:**
- Create: `crates/mmg-sys/{Cargo.toml,build.rs,wrapper.h,shim.c,src/lib.rs,tests/link.rs}`,
  `crates/mesher/src/mmg.rs`.
- Modify: `crates/mesher/{Cargo.toml,src/lib.rs}` (`mod mmg`, `MesherError::Mmg`), `Cargo.toml`
  (workspace dependency `mmg-sys = { path = "crates/mmg-sys" }`), `Cargo.lock`,
  `crates/slidesim-wasm/Cargo.lock` (gains `mmg-sys` under `mesher`; the browser build of
  check.sh is `--locked`), `docs/development.md` (crate row), `docs/licenses.md` (one line:
  mmg-sys binds the same Mmg).

**Interfaces:**
- Produces (`mmg-sys`): the raw bindings of `mmg/mmg3d/libmmg3d.h` (allowlist `MMG3D_.*`,
  `MMG5_.*`, the constants `MMG5_.*` and `MG_.*`), and
  `mmg_sys_init(mesh: *mut MMG5_pMesh, met: *mut MMG5_pSol, ls: *mut MMG5_pSol) -> c_int`,
  `mmg_sys_free(...)` (same arguments) from `shim.c`, which calls the variadic
  `MMG3D_Init_mesh` / `MMG3D_Free_all` with `MMG5_ARG_ppMesh, MMG5_ARG_ppMet, MMG5_ARG_ppLs`.
- Produces (`mesher`, `pub(crate)`):
  - `struct Mmg3d` (owns mesh, metric and level set; `Drop` frees);
  - `Mmg3d::new(vertices: &[[f64; 3]], tetrahedra: &[[u32; 4]]) -> Result<Mmg3d, MesherError>`;
  - `set_sizes(&mut self, sizes: &[f64]) -> Result<(), MesherError>` (isotropic metric: Mmg's
    scalar metric is the size h itself, one per vertex);
  - `adapt(&mut self, options: &Mmg3dOptions) -> Result<(), MesherError>` (`MMG3D_mmg3dlib`);
  - `cut(&mut self, level_set: &[f64], options: &Mmg3dOptions) -> Result<(), MesherError>`
    (`MMG3D_mmg3dls` with the metric of `set_sizes`, `MMG3D_IPARAM_iso` 1, `MMG3D_DPARAM_ls` 0);
  - `vertices(&self) -> Vec<[f64; 3]>`;
  - `tetrahedra(&self) -> Vec<([u32; 4], i32)>` (0-based, with Mmg's reference);
  - `struct Mmg3dOptions { gradation: f64, hausdorff: f64, verbosity: i32, memory_mb:
    Option<i32> }`: `hausdorff` (um) has no unit-free default, so there is no `Default`;
    `Mmg3dOptions::new(hausdorff: f64)` sets gradation 1.3, verbosity -1, `memory_mb` `None`
    (`Some(m)` sets `MMG3D_IPARAM_mem`); angle detection on.
  - `MesherError::Mmg { step: &'static str, code: i32 }`: "Mmg failed in {step} (code {code})";
    `MMG5_LOWFAILURE` is an error too.
  - The sign convention: after `cut`, the tetrahedra where the level set is positive carry
    `MG_PLUS` (2), the negative ones `MG_MINUS` (3); the tissue is the positive side.

- [ ] **Step 1: Write the failing tests**

`crates/mmg-sys/tests/link.rs`:

```rust
#[test]
fn init_check_and_free_a_tetrahedron() {
    // mmg_sys_init, MMG3D_Set_meshSize(4 vertices, 1 tetrahedron), the unit tetrahedron,
    // MMG3D_Chk_meshData == 1, mmg_sys_free == 1.
}
```

`crates/mesher/src/mmg.rs` (unit tests, a Kuhn cube of side 1000 um: 6 tetrahedra per cube):

```rust
#[test]
fn adapt_refines_a_cube_to_the_size() {
    // hausdorff 1.0 (the flat cube is insensitive to it); one cube, sizes 250: more than 6 tetrahedra, every one of positive volume,
    // |sum of volumes - 1e9| <= 1e-9 * 1e9, mean edge length within [0.7, 1.4] * 250.
}
#[test]
fn cut_keeps_the_sign_of_the_level_set() {
    // hausdorff 1.0 (= h^2 / (8 r) = 50^2 / (8 * 300)); 10^3 cubes of side 100, sizes 50, phi = |x - (500,500,500)| - 300:
    // volume of the MG_PLUS tetrahedra = 1e9 - 4/3 pi 300^3 within 1 %,
    // of the MG_MINUS ones = 4/3 pi 300^3 within 1 %.
}
#[test]
fn wrong_sizes_length_is_invalid_mesh() {
    // Mmg3d::new(&[], &[]) is Err(InvalidMesh); set_sizes with a length other than the vertex
    // count is Err(InvalidMesh) whose message names both counts; never a panic.
}
#[test]
fn mmg_failure_is_an_error() {
    // a real failure: the 10^3 cube of cut_keeps..., sizes 5 (fine), options with
    // memory_mb Some(1): adapt is Err(MesherError::Mmg { step: "adapt", code }) with code != 0
    // and the message "Mmg failed in adapt (code {code})"; never a panic.
}
```

- [ ] **Step 2: Run them to verify they fail**

Run: `taskset -c 5-9 nice -n 10 cargo nextest run -p mmg-sys -p mesher --test-threads 2 -E 'test(init_check) | test(/adapt_refines|cut_keeps|mmg_failure|wrong_sizes/)'`
Expected: FAIL (crate and module missing).

- [ ] **Step 3: Implement `mmg-sys`**

`build.rs` as `crates/petsc-sys/build.rs` does bindgen (reuse `#[path = "../petsc-sys/wasi_sdk.rs"]`
for libclang, the resource dir and the wasm flags with `-fvisibility=default`), headers from
`$PETSC_DIR/include` (`mmg/mmg3d/libmmg3d.h`), `shim.c` compiled with `cc` (wasi-sdk's clang for
wasm32-wasip1, the C flags `-ffp-contract=off -fno-fast-math`). No `cargo:rustc-link-lib`: depend
on `petsc-sys`, which links `libpetsc.so` natively (it exports the 774 `MMG*` symbols; check with
`nm -D --defined-only $PETSC_DIR/lib/libpetsc.so | grep MMG3D_mmg3dls`) and PETSc's static line
in wasm32 (check that `pkg-config --static --libs PETSc` of `deps/install/wasi` lists `-lmmg`).
The crate docs say so.

- [ ] **Step 4: Implement `Mmg3d` in `crates/mesher/src/mmg.rs`**

- [ ] **Step 5: Run the tests to verify they pass**

Same command. Expected: PASS. Then `PROC_CPUS=5-9 TEST_THREADS=2 CARGO_BUILD_JOBS=5 scripts/check.sh`
(includes the browser build: mmg-sys must compile for wasm32-wasip1, with the updated
`crates/slidesim-wasm/Cargo.lock` under `--locked`).

- [ ] **Step 6: Commit**

`feat(mmg-sys): bindings of Mmg's 3D library, linked through PETSc's libmmg, and a safe wrapper in the mesher`

---

### Task 2: The generated zonation as a P1 field on each mesh level

**Files:**
- Modify: `crates/contracts/src/scene.rs` (`ZonationSpec { map }` only: `um_per_px`, its default
  and its check go), `schemas/scene-1.schema.json` (regenerated), `crates/contracts/tests/contracts.rs`,
  `testdata/contracts/scene-lobules*.json`, `testdata/studies/lobules/{scene,ring1.scene}.json`;
  `crates/maps/src/lib.rs`; `crates/pde/src/{discretization,coefficients,flow}.rs`;
  `crates/cells/src/parameters.rs`; `crates/pde/Cargo.toml` (`mesher` a dev-dependency, for the
  test `zonation_is_bounded_on_every_level`); `crates/simulation/src/{lib,inputs}.rs`;
  `crates/mesher/src/lobules.rs` (`Lobules::bounds` goes if nothing else uses it), its tests;
  `crates/cells/tests/engine.rs`, `crates/pde/tests/coefficients.rs` (call sites of `Maps::get`);
  `docs/contracts.md` (the `zonation` row, the paragraph after the table, the JSON example),
  `docs/methods/meshing.md` (section Zonation), `docs/methods/perfusion.md` (the gradient of the
  generated zonation is elementwise).
- Modify in the second commit (values only): the tests that the first commit leaves red
  (`crates/slidesim/tests/{cli,driven,coupled}.rs`, `crates/simulation/tests/simulation.rs`,
  `wasm/js/test/node.test.mjs`, as the check shows), `docs/results/*.md` and `docs/examples.md`
  where a number comes from a generated-lobule run and depends on the zonation (flows, uptakes,
  outlets, balances, counts of steps and iterations; not the meshes of
  `2026-11-m4-meshing.md`, which do not depend on it).
- Test: `crates/maps/tests/maps.rs`, `crates/pde/tests/coefficients.rs`, new
  `crates/cells/tests/vertex_maps.rs`, the unit tests of `crates/simulation/src/lib.rs`.

**Interfaces:**
- Produces (`maps`):
  - `pub struct VertexMap` (`Clone`, `Debug` of the id): `VertexMap::new(id: &str, f: impl
    Fn(&[f64]) -> f64 + Send + Sync + 'static) -> VertexMap`, `id(&self) -> &str`,
    `value(&self, x: &[f64]) -> f64` (x of the mesh's dimension).
  - `pub enum MapRef<'a> { Raster(&'a Map), Vertices(&'a VertexMap) }`;
    `Maps::get(&self, id) -> Result<MapRef<'_>, MapError>`, `Maps::insert(Map)`,
    `Maps::insert_vertices(VertexMap)`. `Map` (the raster) is unchanged.
- Produces (`pde::Discretization`, P1 only):
  - `pub fn p1_values(&self, nodal: &[f64]) -> Vec<f64>`: the P1 field of the values `nodal`
    (one per local node, order of `node_coordinates`) at the quadrature points, in the layout of
    `quadrature_points` (`basis_values` and `cell_dofs`);
  - `pub fn p1_gradients(&self, nodal: &[f64]) -> Vec<[f64; 2]>`: its elementwise gradient at
    each quadrature point (constant per cell, from the cell's vertex coordinates). The `[f64; 2]`
    is 2D, as `quadrature_points` and `map_gradients_at` are; part B generalises them together.
- `coefficient_values(disc, c, maps)` keeps its signature; `coefficient_values_at` and
  `map_gradients_at` lose `points` and `cell` (both callers pass the quadrature points with
  `i / q`). For a `VertexMap`: nodal values `map.value(x)` at `disc.node_coordinates()`, then
  `p1_values` (a table: `c.eval` of them) or `p1_gradients`; a raster as today, bit for bit.
- `cells` `Means::mean(what, f: impl Fn(usize) -> Result<f64, MapError>)`, `f` of the quadrature
  point index: a raster samples `points[k]` (errors as today), a vertex map reads `p1_values`.
- `simulation::zonation_map(spec: &LobuleSpec) -> Result<VertexMap>`: `Lobules::position` of
  the first two coordinates, the lobules built once (`Arc`).

- [ ] **Step 1: Write the failing tests**

```rust
// crates/maps/tests/maps.rs
#[test]
fn vertex_map_is_its_function() {
    // VertexMap::new("z", |x| x[0] + 2.0 * x[1]): value(&[1.0, 2.0]) == 5.0; id() == "z";
    // Maps::get("z") is MapRef::Vertices, Maps::get of a raster is MapRef::Raster,
    // Maps::get("none") is Err(MapError::..) naming "none" as today.
}

// crates/pde/tests/coefficients.rs, on unit_square.msh refined once, P1
#[test]
fn p1_of_an_affine_function_is_exact() {
    // f = 0.25 + 0.5 x - 0.75 y: |p1_values[k] - f(x_k)| <= 1e-12 at every quadrature point,
    // p1_gradients[k] == [0.5, -0.75] within 1e-12.
}
#[test]
fn p1_values_are_the_linear_interpolant() {
    // f = x y: p1_values[k] == sum_b lambda_b(x_k) f(v_b), lambda the barycentric coordinates
    // of x_k in its cell computed in the test, within 1e-12; p1_gradients[k] the gradient of
    // that linear function within 1e-12.
}
#[test]
fn table_of_a_vertex_map_reads_the_p1_field() {
    // Maps with VertexMap "xy" (f = x y), Coefficient::Table {map "xy", points [[0,0],[1,1]]}:
    // coefficient_values == p1_values of the nodal f, bitwise.
}
#[test]
fn zonation_is_bounded_on_every_level() {
    // the lobule scene (testdata/studies/lobules/scene.json) with refinements 2; on every
    // level, nodal values Lobules::position at node_coordinates (mesher a dev-dependency of
    // pde): p1_values in [0, 1] and finite, p1_gradients finite, at every quadrature point.
}
```

`crates/cells/tests/vertex_maps.rs`, `cell_parameter_of_a_vertex_map_is_its_p1_mean`: a
`CellSetup` as `crates/cells/tests/driven.rs` builds one, a parameter `{"map": "lin",
"points": [[0, 0], [1000, 1000]]}` of `VertexMap` `lin = 2 + x`: each cell's value equals
`2 + x_c` (x_c the x of its tissue centroid, the weighted quadrature mean) within 1e-12 relative.

`crates/simulation/src/lib.rs` unit test `zonation_map_is_the_exact_position` (Task 7 moves it to
the signature with the dimension): at 5 points of the lobule scene, `zonation_map(spec)?.value(&x) == Lobules::new(spec)?.position(x)` bitwise.

`crates/contracts/tests/contracts.rs`: `scene-lobules.json` without `um_per_px` loads; a scene
with `"zonation": {"map": "z", "um_per_px": 2}` is a parse error naming `um_per_px`
(`deny_unknown_fields`).

- [ ] **Step 2: Run them to verify they fail**

Run: `taskset -c 5-9 nice -n 10 cargo nextest run -p maps -p pde -p cells -p simulation -p contracts --test-threads 2 -E 'test(/vertex_map|p1_|zonation_|um_per_px/)'`
Expected: FAIL (types and methods missing).

- [ ] **Step 3: Implement the contract change, then `maps`, `pde`, `cells`, `simulation`**

`cargo run -p contracts --example write-schemas`, then grep the repo for `um_per_px` within
`zonation` (testdata, `wasm/js`, viewer, docs) and move every one.

- [ ] **Step 4: Run the new tests to verify they pass**

Same command. Expected: PASS.

- [ ] **Step 5: Run the whole check**

Run: `PROC_CPUS=5-9 TEST_THREADS=2 CARGO_BUILD_JOBS=5 scripts/check.sh`
Expected: every failure is an assertion on a value of a generated-lobule run (candidates:
`crates/slidesim/tests/{cli,driven,coupled}.rs`, `crates/simulation/tests/simulation.rs`,
`wasm/js/test/node.test.mjs`). A failure on a raster map, a gmsh or polygons scene, or a crash is
a bug of this task: fix it here. Keep the list for the regeneration.

- [ ] **Step 6: Commit 1 (the code)**

`feat(maps): the generated zonation a P1 field on each mesh level, its gradient elementwise; zonation.um_per_px removed`
(the body names the red value assertions and that the next commit regenerates them).

- [ ] **Step 7: Inventory the regeneration**

For each failing assertion of Step 5 and each docs number: the test or script that makes it
(`scripts/bench/{coupled,split_step,transport}.sh`, the CLI runs the page quotes), its CPU time
estimate on 5 CPUs. Runs above 30 minutes: ask the controller to schedule them (the track
pauses while the parallel plan measures scaling).

- [ ] **Step 8: Rerun and update**

Each value from its rerun on `taskset -c 5-9` under `scripts/lib/proc.sh`; record old, new and the
relative change. Timing columns keep their numbers with a note that they were measured on the
raster zonation, unless the page's subject is timing and it was rerun anyway. A dated page gets
a line under its title: "Regenerated 2026-11-.. for the P1 zonation (Task 2 of the 3D part A)".

- [ ] **Step 9: Verify**

Run: `PROC_CPUS=5-9 TEST_THREADS=2 CARGO_BUILD_JOBS=5 scripts/check.sh`
Expected: all checks passed. The task ends green.

- [ ] **Step 10: Commit 2 (the regeneration, fixtures and docs numbers together)**

`test: the 2D lobule fixtures and docs/results numbers regenerated for the P1 zonation`; the body
states the largest relative deviation of a fixture and the headline numbers old -> new (the
tag flows of `perfusion`, the S uptake of `spt_capacity` and `spt_flow`, the outlet of the
tracer).

---

### Task 3: The scene contract of 3D lobules

**Files:**
- Modify: `crates/contracts/src/scene.rs`, `schemas/scene-1.schema.json` (regenerated),
  `crates/contracts/tests/contracts.rs`, `docs/contracts.md` (the `dimension` row, the lobules
  table, "Both generated sources are 2D"), every `LobuleSpec { .. }` literal (tests of mesher,
  mesh, simulation: `axial: None`).
- Create: `testdata/contracts/scene-lobules-3d.json` (no `axial`),
  `scene-lobules-3d-axial.json` (`{"height_um": 150, "spacing_um": 75}`),
  `scene-bad-axial-2d.json`, `scene-bad-axial-height.json` (`height_um` 0),
  `scene-bad-polygons-3d.json`, `scene-bad-maps-3d.json`.

**Interfaces:**
- Produces: `pub struct AxialSpec { pub height_um: f64, pub spacing_um: f64 }` (serde defaults
  600 and 300, `deny_unknown_fields`, schema `exclusiveMinimum` 0 on both);
  `LobuleSpec.axial: Option<AxialSpec>` (`skip_serializing_if = "Option::is_none"`);
  `LobuleSpec::axial(&self) -> AxialSpec` (the given one or the defaults).
- Rules in `Scene::from_value` (exact messages, `ContractError::Invalid`):
  - `axial` with dimension 2: `"mesh.axial is for scenes of dimension 3, this scene has dimension 2"`;
  - `polygons` with dimension 3: `"mesh.format polygons is 2D: a scene of dimension 3 takes a gmsh or a lobules mesh"`;
  - `maps` non-empty with dimension 3: `"maps are 2D rasters: a scene of dimension 3 takes none (the zonation of a lobules mesh is generated)"`;
  - `axial.height_um` / `axial.spacing_um` not finite and > 0: `"mesh.axial.height_um must be > 0, got {v}"` (same for spacing);
  - `gmsh` with dimension 3 stays accepted.

- [ ] **Step 1: Write the failing tests** (`crates/contracts/tests/contracts.rs`)

```rust
#[test]
fn lobules_3d_default_axial() {
    // scene-lobules-3d.json: dimension 3, spec.axial == None,
    // spec.axial() == AxialSpec { height_um: 600.0, spacing_um: 300.0 };
    // scene-lobules-3d-axial.json: spec.axial() == { 150.0, 75.0 }; the schema accepts both.
}
#[test]
fn dimension_rules_of_the_sources() {
    // each bad fixture: Scene::load is Err(Invalid(m)) with m the exact message above;
    // scene-minimal.json changed to dimension 3 (gmsh) loads.
}
```

- [ ] **Step 2: Run them to verify they fail**

Run: `taskset -c 5-9 nice -n 10 cargo nextest run -p contracts --test-threads 2 -E 'test(/lobules_3d_default_axial|dimension_rules/)'`
Expected: FAIL.

- [ ] **Step 3: Implement, regenerate the schemas, move the literals and docs**

- [ ] **Step 4: Run the tests and the check**

Same command, then `scripts/check.sh` as in the constraints. Expected: PASS.

- [ ] **Step 5: Commit**

`feat(contracts): 3D lobule scenes, axial with its defaults, polygons and maps refused in 3D`

---

### Task 4: The 3D lobule geometry

**Files:**
- Create: `crates/mesher/src/curve.rs`, `crates/mesher/src/lobules3d.rs`,
  `crates/mesher/src/random.rs` (SplitMix64 moved out of `lobules.rs`, 2D draws unchanged),
  `crates/mesher/tests/lobules3d.rs`, `crates/mesher/tests/common/mod.rs` (`spec3`, shared by the
  test binaries `lobules3d` and `volume`; Task 5 adds `prism_mesh`).
- Modify: `crates/mesher/src/{lib.rs,lobules.rs}` (the displaced lattice, the Delaunay and the
  corners per height factored out of `Lobules::new` into one function that `Lobules` and
  `Lobules3d` both call).

**Interfaces:**
- Consumes: `LobuleSpec::axial()` (Task 3).
- Produces:
  - `pub struct Curve`: `Curve::new(points: Vec<[f64; 3]>) -> Result<Curve, MesherError>` (at
    least 2 points, consecutive points distinct; centripetal Catmull-Rom, alpha 0.5, the end
    points reflected: `P_-1 = 2 P_0 - P_1`, `P_(m+1) = 2 P_m - P_(m-1)`);
    `segments(&self) -> usize`; `at(&self, segment: usize, t: f64) -> [f64; 3]` (`t` in [0, 1]);
    `nearest(&self, x: [f64; 3]) -> Nearest { point: [f64; 3], distance: f64, segment: usize,
    t: f64 }` (Newton on each candidate segment, clamped to its ends; no sampling).
  - `pub enum Vessel { Central(usize), Portal(usize) }`.
  - `pub struct Lobules3d`: `Lobules3d::new(spec: &LobuleSpec) -> Result<Lobules3d,
    MesherError>` (the checks of `Lobules::new`, then the curves and the clearance);
    `heights(&self) -> &[f64]`; `centrals(&self) -> &[Curve]` (veins within `rings`);
    `portals(&self) -> &[Curve]`; `vessel_distance(&self, x: [f64; 3]) -> (f64, Vessel)`
    (smallest `|x - c(z*)| - r`); `border_distance(&self, x) -> f64` (`(d_g - d_t) / 2`, `d_t`
    and `d_g` the distances to the nearest central axis within `rings` and of the ghost ring:
    zero on the 3D bisector, positive in the tissue); `level_set(&self, x) -> f64` (the smaller
    of the two); `size(&self, x) -> f64`; `position(&self, x) -> f64` (zonation, 3D distances to
    the walls, clamped at 0); `bounds(&self) -> [[f64; 3]; 2]` (z exactly `[0, H]`).
  - `MesherError::VesselsTooClose { a: String, a_at: [f64; 3], b: String, b_at: [f64; 3],
    clearance_um: f64, required_um: f64 }`: "the walls of {a:?} at (x, y, z) um and {b:?} at
    (x, y, z) um are {clearance_um:.2} um apart, less than 2 wall_um = {required_um:.2} um" (the
    points are the nearest points of the two axes, so their z is the height).
- Decisions the implementer cannot make alone:
  - Control heights `z_k = k H / m`, `m = max(1, round(H / s))`.
  - Seeding: height `k = 0` draws from `Random(seed)` through the function shared with the 2D
    generator (two draws per vein in lattice order), so the plane `z = 0` is the 2D lobule of the
    same spec; height
    `k >= 1` from `Random(s_k)`, `s_k` the first output of SplitMix64 seeded with
    `seed ^ (k as u64).wrapping_mul(0xd1b5_4a32_d192_ed03)`, same draw order.
  - Portal tracts: per height the Delaunay triangulation of the displaced points (as 2D), a
    corner per triangle around a vein within `rings` (the circumcentre), matched across heights
    by its sorted vein triple; a triple set which differs between heights is
    `InvalidLobules("the cells change their neighbours between heights")`.
  - Size: as 2D's `wall_field` per kind of wall, in 3D distances: `h_w = min(wall_um, 2 pi r /
    12)` up to `2 h_w`, linear to `interior_um` at `10 interior_um`; the smaller of the two kinds.
  - Clearance: between every two axes (central-portal, portal-portal, central-central),
    smallest distance minus both radii at least `2 wall_um`, checked on the curves (a candidate
    pair by bounding boxes, minimized by Newton from the closest control points).

- [ ] **Step 1: Write the failing tests** (`crates/mesher/tests/lobules3d.rs`; `spec3(R, rings,
  jitter, seed, H, s)` lives in `tests/common/mod.rs`, with centre 0.1 R, corner 0.08 R, wall 5,
  interior 20 unless named)

```rust
#[test] fn control_heights() {
    // (H, s) = (600, 300) -> [0, 300, 600]; (100, 300) -> [0, 100]; (650, 300) -> [0, 325, 650].
}
#[test] fn plane_z0_is_the_2d_lobule() {
    // rings 1, jitter 0.2, seed 7: the k = 0 control points (x, y) of the centrals equal
    // Lobules::new(spec).veins() bitwise; those of the portals equal corners() bitwise.
}
#[test] fn straight_without_jitter() {
    // jitter 0: every curve sampled at 50 heights has its (x, y) within 1e-9 um of its k = 0 point.
}
#[test] fn jitter_is_seeded_per_height() {
    // same spec twice: control points bitwise equal; seed 1 vs 2 differ; k = 1 differs from k = 0;
    // every displacement from the lattice point <= jitter R + 1e-12.
}
#[test] fn nearest_point_beats_dense_sampling() {
    // R 300; a wandering curve (rings 0, jitter 0.25, seed 3) and the tilted line through
    // (0,0,0), (100,0,300), (200,0,600); 200 seeded points of the box: d_newton <= d_sampled + 1e-9
    // and d_sampled - d_newton <= 1e-3 (10^4 samples per segment).
}
#[test] fn tube_distances_are_analytic() {
    // jitter 0: vessel_distance == hypot(x - cx, y - cy) - r within 1e-9 (nearest vessel);
    // the tilted 2-point curve: Curve::nearest == the point-line distance within 1e-9 where the
    // foot lies inside the segment.
}
#[test] fn tissue_sign() {
    // level_set > 0 midway between the central vein and a portal tract, < 0 on a central axis,
    // < 0 at a ghost vein's axis (outside the tissue).
}
#[test] fn position_on_walls_and_between() {
    // jitter 0.2: position 0 on portal walls, 1 on central walls (points at radius r from the
    // axis' nearest point), monotone along the segment between the two axes at fixed z.
}
#[test] fn size_field_values() {
    // rings 0, jitter 0, R 300, interior_um 10 (centre 30, corner 24, wall 5): on the radial line
    // from the central axis: h_w at the wall, h_w at 2 h_w, interior_um 10 at radius 130 (10
    // interior_um from the wall; every portal wall is at least 146 um away there, so the interior
    // size holds in every direction), linear between.
}
#[test] fn clearance_violation_is_an_error() {
    // R 100, centre 20, corner 20, jitter 0, wall 35, interior 40 (passes the 2D check, gap 60):
    // Err(VesselsTooClose { clearance_um, required_um, a_at, b_at, .. }) with
    // |clearance_um - 60.0| <= 1e-9, required_um == 70.0, a_at[2] and b_at[2] in [0, H].
}
```

- [ ] **Step 2: Run them to verify they fail**

Run: `taskset -c 5-9 nice -n 10 cargo nextest run -p mesher --test lobules3d --test-threads 2`
Expected: FAIL (module missing).

- [ ] **Step 3: Implement `random.rs`, `curve.rs`, `lobules3d.rs`**

The 2D tests (`crates/mesher/tests/lobules.rs`) must stay bitwise: `Random` moves, its draws do
not change, and `Lobules::new` calls the shared lattice function (no copy of its lines 186-240).

- [ ] **Step 4: Run them to verify they pass, then the check**

Same command; then `scripts/check.sh` as in the constraints. Expected: PASS.

- [ ] **Step 5: Commit**

`feat(mesher): the 3D lobule geometry, vessel axes as centripetal Catmull-Rom curves with Newton nearest points and their clearance`

---

### Task 5: The volume mesher: Kuhn box, mmg3d, mmg3dls, tagging and quality

**Files:**
- Create: `crates/mesher/src/volume.rs`, `crates/mesher/src/tetra.rs` (`TetMesh`, `validate`,
  `TetQuality`), `crates/mesher/tests/volume.rs`.
- Modify: `crates/mesher/src/{lib.rs,lobules3d.rs}` (`Lobules3d::domain`),
  `crates/mesher/tests/common/mod.rs` (`prism_mesh()`: the mesh of `straight_lobule_is_a_prism`),
  `scripts/check.sh` (a release step for `lobule_3d_quality_heavy`, beside the 2D heavy sweep).

**Interfaces:**
- Consumes: `Mmg3d` (Task 1), `Lobules3d` (Task 4).
- Produces:
  - `pub struct TetMesh { pub tags: Vec<MeshTag>, pub vertices: Vec<[f64; 3]>, pub tetrahedra:
    Vec<[u32; 4]>, pub tetrahedron_tags: Vec<u16>, pub faces: Vec<[u32; 3]>, pub face_tags:
    Vec<u16> }` (`Serialize`, `Deserialize`, `deny_unknown_fields`): tetrahedra positively
    oriented (`(v1 - v0) . ((v2 - v0) x (v3 - v0)) > 0`), faces ascending vertices, one entry per
    face and tag, sorted by tag then vertices; tags `dim` 3 (volume) or 2 (face).
    `TetMesh::validate(&self) -> Result<(), MesherError>` (as `TaggedMesh::validate`, for 3D).
  - `pub struct TetQuality { pub tetrahedra: usize, pub vertices: usize, pub min_dihedral_deg:
    f64, pub max_dihedral_deg: f64, pub dihedral_15_share: f64, pub components: usize,
    pub wall_deviation: Option<f64>, pub edge_ratio: Option<[f64; 2]> }` (`Serialize`):
    `dihedral_15_share` the fraction of dihedral angles of at least 15 degrees, `components` the
    tetrahedra connected through faces, `wall_deviation` the largest `|d_s(v)| / tol_s` over the
    vertices of the tagged faces (at most 1), `edge_ratio` against the size field.
    `TetMesh::quality(&self, domain: Option<&VolumeDomain>) -> Result<TetQuality, MesherError>`
    takes the size and the surfaces from the domain; with `None` (a mesh read from a file, gmsh)
    both options are `None`.
  - `pub struct Surface<'a> { pub tag: u16, pub distance: Box<dyn Fn([f64; 3]) -> f64 + 'a>,
    pub tol: f64 }`; `pub struct VolumeDomain<'a> { pub tags: Vec<MeshTag>, pub volume_tag: u16,
    pub bounds: [[f64; 3]; 2], pub level_set: Box<dyn Fn([f64; 3]) -> f64 + 'a>, pub size:
    Box<dyn Fn([f64; 3]) -> f64 + 'a>, pub surfaces: Vec<Surface<'a>>, pub crease_band: f64 }`
    (`crease_band` in um: for the lobules the smallest tube `h_w`).
  - `pub fn generate_volume(domain: &VolumeDomain) -> Result<(TetMesh, TetQuality),
    MesherError>`; `Lobules3d::domain(&self, spec: &LobuleSpec) -> VolumeDomain<'_>`.
  - `MesherError::UntaggedFace { at: [f64; 3] }`: "a boundary face at (x, y, z) um lies on no
    surface within its tolerance" (`at` its centroid).
- Decisions:
  1. Background: Kuhn grid (each cube into 6 tetrahedra around its main diagonal, the same split
     in every cube) of spacing `interior_um` in x and y, extended by one cell beyond `bounds`;
     in z `nz = max(1, ceil(H / interior_um))` layers of `H / nz`, so `z = 0` and `z = H` are
     exact faces.
  2. `adapt` to `sizes = size(v)` at the box vertices (gradation 1.3, hausdorff
     `tol_tube / 2 = min h_w^2 / (8 r)` over the tubes, which is `h_w` at the walls; the planes,
     the sides and the bisector do not count). `Mmg3dOptions::new(hausdorff)` with the same value
     goes to `adapt` and to `cut`.
  3. `level_set(v)` and `size(v)` again at the adapted vertices; one `cut`.
  4. Keep the `MG_PLUS` tetrahedra, drop the unused vertices (order kept), rotate each
     tetrahedron to a positive orientation; an inverted one (volume <= 0) is
     `InvalidMesh("tetrahedron {i} at (x, y, z) um is inverted")`.
  5. Tag the boundary faces (one tetrahedron): for every surface `e_s = max over the three
     vertices of |d_s(v)| / tol_s`; the face takes the surface of smallest `e_s` (ties: smaller
     `|d_s(centroid)| / tol_s`, then the order of `surfaces`). If `e_s > 1` for all, the face may
     lie at a crease, where a tube meets the lateral bisector and Mmg chamfers the P1 cut by
     O(h): when at least two surfaces have `|d_s(centroid)| <= crease_band`, the face is claimed
     by the nearer of them (smallest `|d_s(centroid)|`); a face claimed by no surface outside
     that band is `UntaggedFace`.
  6. Lobules' surfaces, in this order: the planes `z = 0`, `z = H` (`outer_tag`, `tol` 1e-6 um,
     exact box faces); every tube (its tag, `|x - c(z*)| - r` of that vessel, `tol = h_w^2 /
     (4 r)`); the lateral border (`outer_tag`, `border_distance`, `tol = interior_um^2 / R`).
  7. No hash-map iteration anywhere: the same spec gives the same mesh bitwise on one target.

- [ ] **Step 1: Write the failing tests** (`crates/mesher/tests/volume.rs`)

```rust
#[test] fn straight_tube_walls_are_the_cylinder() {
    // no crease in this domain: box [0,200]^2 x [0,100], tube axis x = y = 100, r 30, outer
    // boundary the coaxial cylinder r 90; level_set = min(hypot - 30, 90 - hypot); size wall 5
    // to 10, linear to 20 at 200; surfaces: planes z = 0 and z = 100 (exact box faces, tol 1e-6),
    // tube (tol 25 / 120), outer cylinder (tol 20^2 / 360); crease_band 5.
    // Every vertex of a tube face: |hypot - 30| <= 25.0 / 120.0; for 360 x 21 points of the
    // cylinder the nearest tube-face vertex is within 5.0; volume = pi (90^2 - 30^2) 100
    // within 0.5 %; every tag has faces; components == 1; min_dihedral_deg > 0.
}
#[test] fn untagged_face_is_an_error() {
    // the same domain without the tube surface: Err(UntaggedFace { at }) with the centroid near
    // the tube, |hypot(at - axis) - 30| <= 1.0 (no other surface within crease_band of it).
}
#[test] fn faces_at_a_crease_go_to_the_nearer_surface() {
    // spec3(R 100, rings 0, jitter 0, H 60, s 30), centre 15, corner 12, wall 4, interior 12:
    // the portal tracts lie on the lateral border (their axes on the bisector corners), so each
    // meets the bisector in a crease. generate_volume is Ok: every boundary face (one
    // tetrahedron) has a tag, i.e. faces.len() == the boundary faces counted from the
    // tetrahedra. Let band = the faces of outer_tag whose centroid is within h_w of a portal
    // surface and strictly between the planes (0 < z < H); their total area < 2 * h_w * L, with
    // L the total length of the creases (the curves where a portal tube meets the bisector,
    // from the straight geometry: 2 H per portal tube on the border). And the tube-only
    // removal of untagged_face_is_an_error still fails: outside the band a face stays an error.
}
#[test] fn straight_lobule_is_a_prism() {
    // prism_mesh() = spec3(R 100, rings 0, jitter 0, H 60, s 30), centre 15, corner 12, wall 4,
    // interior 12: volume = 60 * (3 sqrt(3)/2 * 100^2 - pi 15^2 - 2 pi 12^2) within 1 %; tags
    // [area 3, centre 2, corner 2, outer 2] all with entities; components == 1;
    // every central-wall vertex within tol of its straight axis.
}
#[test] fn mesh_is_deterministic() {
    // spec3(100, rings 0, jitter 0.25, seed 1, H 60, s 30) twice: TetMesh equal, vertices
    // compared by to_bits; and on the native target (`#[cfg(not(target_arch = "wasm32"))]`)
    // the hash of prism_mesh() (vertices by to_bits, tetrahedra, tags, faces, hashed as
    // FIXTURE_HASH of crates/mesher/tests/mesher.rs does) == FIXTURE_HASH_3D, a pinned constant.
}
#[test] fn ring_1_faces_are_tagged_and_connected() {
    // spec3(100, rings 1, jitter 0.25, seed 2, H 40, s 20), wall 4, interior 12: Ok; components
    // == 1; wall_deviation <= 1; faces of outer_tag on the planes and on the border both exist.
}
#[test] fn edge_specs_mesh_or_refuse() {
    // R 100, jitter 0.25, centre 0.13 R, corner 0.11 R (the 2D check passes), H 40, seeds 0..4:
    // each Ok with components == 1, or Err(VesselsTooClose); never another error, no panic.
}
#[test] fn quality_counts_fit_the_mesh() {
    // tetrahedra == mesh.tetrahedra.len(), vertices == mesh.vertices.len(), 0 < min <= max < 180,
    // 0 <= dihedral_15_share <= 1, edge_ratio Some.
}
#[test] #[ignore] fn lobule_3d_quality_heavy() {
    // release: the default spec (R 300, centre 30, corner 25, wall 5, interior 20), rings 0,
    // jitter 0.1, H 150, s 75: Ok, components 1, min_dihedral_deg > 0; prints the TetQuality,
    // the time and whether the goal (min 5 deg, share 0.999 at 15 deg) holds: a miss is
    // reported, not an assertion.
}
```

- [ ] **Step 2: Run them to verify they fail**

Run: `taskset -c 5-9 nice -n 10 cargo nextest run -p mesher --test volume --test-threads 2`
Expected: FAIL.

- [ ] **Step 3: Implement `tetra.rs`, `volume.rs`, `Lobules3d::domain`, the check.sh step**

- [ ] **Step 4: Run them to verify they pass**

Same command, and `taskset -c 5-9 nice -n 10 cargo test --release -p mesher --test volume -- --ignored --exact lobule_3d_quality_heavy --nocapture`.
Expected: PASS; keep the printed quality for Task 7's results page (`FIXTURE_HASH_3D` is
taken from the first green native run and then pinned). Then `scripts/check.sh`.

- [ ] **Step 5: Commit**

`feat(mesher): 3D lobules meshed by Mmg's level-set mode on an adapted Kuhn box, the walls tagged within tol`

---

### Task 6: The 3D mesh into a DMPlex and through `crates/mesh`

**Files:**
- Create: `crates/mesher/src/generated.rs`, `crates/mesh/tests/volume.rs`,
  `testdata/studies/lobules3d/small.scene.json` (R 100, rings 0, jitter 0, centre 15, corner
  12, wall 4, interior 12, `axial` 60 / 30; the tags of `testdata/studies/lobules`).
- Modify: `crates/mesher/src/{tetra.rs,lib.rs}`, `crates/petsc/src/dm.rs` (`check_geometry`),
  `crates/mesh/src/lib.rs`, `crates/mesh/tests/mesh.rs` (`from_tagged` call sites),
  `crates/simulation/src/{lib.rs,inputs.rs}`, `crates/simulation/tests/simulation.rs`,
  `crates/slidesim/src/mesh_command.rs`, `crates/slidesim-wasm/src/lib.rs`,
  `crates/mesher/tests/mesher.rs`, `crates/mesher/tests/volume.rs` (the two tests below; Task 5
  creates the file).

**Interfaces:**
- Consumes: `TetMesh`, `TetQuality`, `generate_volume`, `Lobules3d` (Tasks 4, 5).
- Produces:
  - `TetMesh::to_dm(&self, comm: &Comm) -> petsc::Result<Dm>` (process 0 holds it, labels as
    `TaggedMesh::to_dm`: volume tags on the cells, face tags on the height-1 points; PETSc's
    vertex order of a tetrahedron, whichever `Dm::check_geometry` accepts);
    `TetMesh::from_dm(dm: &Dm) -> Result<TetMesh, MesherError>` (a serial 3D DMPlex of
    tetrahedra; `MesherError::VolumeTags { tetrahedron, count }` unless one volume tag each).
  - `Dm::check_geometry(&self) -> Result<()>` (`DMPlexCheckGeometry`: errors on a cell of
    non-positive Jacobian determinant).
  - `#[serde(untagged)] pub enum GeneratedMesh { Triangles(TaggedMesh), Tetrahedra(TetMesh) }`
    (`dimension(&self) -> usize`); `#[serde(untagged)] pub enum MeshQuality { Triangles(Quality),
    Tetrahedra(TetQuality) }` (2D JSON unchanged).
  - `pub fn generated_to_dm(mesh: Option<&GeneratedMesh>, comm: &Comm) -> petsc::Result<Dm>`:
    process 0 broadcasts the dimension, the others build an empty mesh of it.
  - `Mesh::from_generated(petsc, mesh: Option<&GeneratedMesh>, refinements) -> Result<Mesh,
    MeshError>` replaces `Mesh::from_tagged`; `Mesh::generated(&self) -> Option<&(GeneratedMesh,
    MeshQuality)>`; `mesh_serial(petsc, scene) -> Result<(GeneratedMesh, MeshQuality),
    MeshError>`: 3D lobules through `Lobules3d` and `generate_volume` (errors prefixed
    `cannot mesh the lobules: ` as in 2D), 3D gmsh through `TetMesh::from_dm` and `quality(None)`; `two_dimensional` goes.
  - `Tag.dim`: 2 areas and 1 edges in 2D, 3 volumes and 2 faces in 3D (doc). The pinched-vertex
    split stays 2D: its doc says a 3D mesh is used as it is (the clearance keeps the mesher's
    tubes apart).
  - `Inputs.mesh: Option<GeneratedMesh>`; `Simulation::new` checks `mesh.dimension() ==
    scene.dimension`: `"the mesh of the inputs is {m}D, the scene {s}D"` (`OnEveryProcess`).
  - `simulation::quality_line(q: &MeshQuality) -> String`; 3D: `mesh: {n} tetrahedra, {v}
    vertices, dihedral angles {min:.2} to {max:.2} deg, {share:.1} % at least 15 deg` with
    `share = 100 * dihedral_15_share` (the field is a fraction) then, if
    present, `, wall deviation / tol {wd:.2}, edge length / size {lo:.2} to {hi:.2}`; 2D text
    unchanged.
  - `mesh_command`: `mesh.json` the `GeneratedMesh`, `quality.json` the `MeshQuality`,
    `mesh.vtu` one cell array per tag of the mesh's dimension (3D cells through the same
    `CellWriter`).

- [ ] **Step 1: Write the failing tests**

```rust
// crates/mesher/tests/volume.rs
#[test] fn tet_mesh_round_trips_through_dmplex() {
    // prism_mesh() (tests/common): to_dm on PETSC_COMM_SELF passes check_geometry;
    // TetMesh::from_dm(&dm) == the mesh up to the canonical order (compare sorted tetrahedra
    // as vertex sets with their tags, faces with their tags, vertices bitwise).
}
#[test] fn generated_mesh_round_trips_through_json() {
    // GeneratedMesh::Tetrahedra(m) to JSON and back is Tetrahedra(m); a 2D mesh.json of
    // `slidesim mesh` parses as Triangles; MeshQuality::Triangles serializes as Quality does.
}

// crates/mesh/tests/volume.rs (PARALLEL_TESTS and parallel_on_2_processes as mesh.rs has them)
#[test] fn lobule_3d_scene_loads() {
    // small.scene.json, refinements 1: tags [central_wall 2, field_cut 2, portal_wall 2,
    // tissue 3]; finest dimension 3; global cells of the finest == 8 * coarse; the volume of
    // the finest (sum of cell_volume over owned cells) within 1 % of
    // 60 * (3 sqrt(3)/2 * 100^2 - pi 15^2 - 2 pi 12^2); generated() on process 0 only, its
    // TetQuality.tetrahedra == coarse cells.
}
#[test] fn gmsh_3d_is_kept() {
    // unit_tetrahedron.msh, scene dimension 3: Mesh::load has tags [domain 3]; mesh_serial gives
    // Tetrahedra with 1 tetrahedron, faces [], quality.wall_deviation == None.
}
#[test] fn parallel_on_2_processes() { /* lobule_3d_scene_loads on 2 processes */ }

// crates/simulation/tests/simulation.rs
#[test] fn input_mesh_dimension_must_match_the_scene() {
    // Inputs with the TetMesh of small.scene.json and a 2D scene: the error contains
    // "the mesh of the inputs is 3D, the scene 2D"; and a TaggedMesh with the 3D scene:
    // "is 2D, the scene 3D".
}
```

- [ ] **Step 2: Run them to verify they fail**

Run: `taskset -c 5-9 nice -n 10 cargo nextest run -p mesher -p mesh -p simulation --test-threads 2 -E 'test(/round_trips|lobule_3d_scene_loads|gmsh_3d_is_kept|input_mesh_dimension/) | (binary(volume) & test(parallel_on_2))'`
Expected: FAIL.

- [ ] **Step 3: Implement, move every consumer** (`rg -n 'from_tagged|mesh_serial|generated\(\)|TaggedMesh'`)

- [ ] **Step 4: Run them to verify they pass, then the check**

Same command; `scripts/check.sh` as in the constraints (2D outputs of `slidesim mesh` and of runs
bitwise unchanged). Expected: PASS.

- [ ] **Step 5: Commit**

`feat(mesh): 3D meshes of the mesher into DMPlex with their face and volume labels, loaded for runs on 1 to n processes`

---

### Task 7: The deliverable: `slidesim mesh` and runs of 3D lobules, VTU, docs

**Files:**
- Create: `crates/slidesim/tests/mesh3d.rs`, `testdata/studies/lobules3d/small.study.json` (a
  tracer study on `small.scene.json` with perfusion, direction the zonation),
  `wasm/host/tests/lobule3d.rs`, `docs/results/2026-11-lobule-3d-meshing.md`.
- Modify: `crates/slidesim/src/{mesh_command.rs,main.rs}` (help text: the files per
  dimension, `faces.vtu`), `crates/slidesim/tests/common/mod.rs` and `crates/slidesim/tests/cli.rs`
  (the helpers `slidesim`, `slidesim_parallel`, `mesh_args`, which only `cli.rs` has, move to
  `common/mod.rs`; moved, not copied, `cli.rs` imports them), `crates/simulation/src/lib.rs`
  (`zonation_map` of a 3D lobule source: `Lobules3d::position`; its unit test moves to the new
  signature), `docs/usage.md` (`slidesim mesh`
  section and table), `docs/contracts.md`, `docs/methods/meshing.md` (new section "Lobules in
  3D": geometry, the six steps, tags and `tol`, quality, determinism; the zonation in 3D),
  `docs/results/index.md`, `zensical.toml` (nav).

**Interfaces:**
- Consumes: everything above.
- Produces: `faces.vtu` from `slidesim mesh`: the tagged boundary entities (VTK_LINE 3 in 2D,
  VTK_TRIANGLE 5 in 3D) on the mesh's points, one Float64 cell array per face or edge tag named
  after it (its value, NaN elsewhere), ASCII, written by a small writer in `mesh_command.rs`.
  `zonation_map(spec: &LobuleSpec, dimension: u8) -> Result<VertexMap>` (Task 2's unit test
  `zonation_map_is_the_exact_position` moves to it with `dimension` 2).

- [ ] **Step 1: Write the failing tests**

```rust
// crates/slidesim/tests/mesh3d.rs
#[test] fn mesh_writes_a_3d_lobule() {
    // `slidesim mesh small.scene.json --out d`: exit 0; stdout one line starting "mesh: " with
    // "tetrahedra"; d/mesh.json parses as TetMesh with the 4 tags of lobule_3d_scene_loads;
    // quality.json has tetrahedra == mesh.tetrahedra.len() and min_dihedral_deg > 0;
    // mesh.vtu has NumberOfCells == tetrahedra and cell types 10 only; faces.vtu has
    // NumberOfCells == mesh.faces.len(), types 5 only, arrays central_wall, portal_wall,
    // field_cut (vtu_names of tests/common).
}
#[test] fn mesh_writes_faces_in_2d() {
    // testdata/studies/lobules/scene.json: faces.vtu with types 3 only, NumberOfCells ==
    // mesh.edges.len(), arrays central_wall, portal_wall, field_cut.
}
#[test] fn run_of_a_3d_lobule_stops_at_the_solver() {
    // `slidesim run small.study.json --out d`: exit code 1; stdout has the 3D quality line;
    // stderr contains "meshes of dimension 3 (only dimension 2 is supported)" and no "panicked".
}
#[test] fn failure_of_a_3d_lobule_on_process_0_stops_all() {
    // 2 processes, small.scene.json with wall_um 35 and interior 40 and radii 20 (clearance
    // error): exit 1 on both, stderr of each contains the VesselsTooClose message with "are 60.00 um apart",
    // within 120 s (the real Mmg failure is covered in Task 1; this covers the broadcast).
}

// crates/simulation/src/lib.rs, unit test
#[test] fn zonation_map_3d_is_the_exact_position() {
    // small.scene.json with dimension 3: zonation_map(spec, 3)?.value(&x) ==
    // Lobules3d::new(spec)?.position([x0, x1, x2]) bitwise at 5 points.
}

// wasm/host/tests/lobule3d.rs (as agreement.rs drives the browser build)
#[test] fn lobule_3d_meshes_in_wasm_then_stops_at_the_solver() {
    // create() with small.study.json and its scene: the error contains
    // "meshes of dimension 3 (only dimension 2 is supported)" (Mmg ran in wasm32).
}
```

- [ ] **Step 2: Run them to verify they fail**

Run: `taskset -c 5-9 nice -n 10 cargo nextest run -p slidesim -p simulation --test-threads 2 -E 'binary(mesh3d) | test(zonation_map)'`
Expected: only `mesh_writes_a_3d_lobule`, `mesh_writes_faces_in_2d` and
`zonation_map_3d_is_the_exact_position` FAIL (`faces.vtu` missing, the 3D zonation not wired).
`run_of_a_3d_lobule_stops_at_the_solver` and `failure_of_a_3d_lobule_on_process_0_stops_all`
already pass (the gate exists, the zonation map of Task 2 works on a 3D spec, `VesselsTooClose`
comes from Task 4): they stay as regression tests.

- [ ] **Step 3: Implement `faces.vtu`, the 3D zonation, the help text**

- [ ] **Step 4: Run them to verify they pass**

Same command (all pass), and `cargo test --manifest-path wasm/host/Cargo.toml --test lobule3d` after
`scripts/wasm/build.sh` (both under `taskset -c 5-9 nice -n 10`). Expected: PASS. Open
`mesh.vtu` and `faces.vtu` of `small.scene.json` in ParaView (or `pvpython`, if installed) and
look: walls round, no stray faces on the box sides, the tags on the right surfaces; fix what
looks off.

- [ ] **Step 5: The results page**

`docs/results/2026-11-lobule-3d-meshing.md`: `slidesim mesh` (release, `taskset -c 5-9`) of one
lobule (`rings` 0, jitter 0.1) at the default sizes for `H` 150, 300 and 600, and of seven
lobules (`rings` 1) at `H` 150: tetrahedra, vertices, the `TetQuality`, wall time and peak memory
(`/usr/bin/time -v`), the commands; and the size the spec's caps imply for part C (which `wall_um`
and `interior_um` meet 1.5 x 10^5, 5 x 10^5 and 2 x 10^6 tetrahedra). The goal of the dihedral
angles is reported as met or missed per mesh.

- [ ] **Step 6: Docs and the whole check**

Docs as in Files; `PROC_CPUS=5-9 TEST_THREADS=2 CARGO_BUILD_JOBS=5 scripts/check.sh`. Expected:
all checks passed. `pgrep -fa 'slidesim|mpiexec|wasmtime|node'` empty.

- [ ] **Step 7: Commits**

`feat(slidesim): slidesim mesh of 3D lobules with faces.vtu, the 3D zonation, runs stopping at the 2D-only solvers`,
then `docs(results): the meshes of 3D lobules, their sizes, quality and time`.

---

## Handoff

Execution is subagent-driven (chosen): one fresh implementer per task, a reviewer per task, a
whole-branch review at the end, then the pull request of part A.
