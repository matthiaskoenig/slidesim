# Vessel trees as 3D geometry Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the four liver vascular trees of `slidesim-vessels` into a tagged 3D tetrahedral mesh of the tissue block with the vessel lumina removed and the terminal discs of `A`, `P` and `V` as separate boundary patches, viewable in ParaView.

**Architecture:** A new native-only crate `vessels` reads the Arrow files, derives a radius per segment from `r = sqrt(V / (pi L))`, and builds a `mesher::VolumeDomain` whose vessel level set is the signed distance to a union of capsules found through an `rstar` R-tree, exactly as `lobules3d.rs` does for its tubes. `mesher::generate_volume` then meshes it unchanged. The solver is untouched: it is 2D only and that is part B.

**Tech Stack:** Rust, `arrow` (IPC reader), `rstar` 0.14, Mmg through `mmg-sys`, PETSc, `cargo nextest`, ParaView for viewing.

**Spec:** `docs/superpowers/specs/2026-11-30-slidesim-vessels-design.md`

## Global Constraints

- Lengths in `VolumeDomain` and everywhere below `vessels` are **um**. The Arrow data is in **mm**. The reader scales by 1000 once.
- `volumes` is in **litres**: `VOLUME_UNIT_MM3 = 1e6`, defined once in `crates/vessels/src/lib.rs` and used in exactly one expression. The design doc records this as an assumption with a factor-of-1000 risk.
- The block is `[-5, 110] x [-5, 110] x [0, 25]` mm, given as explicit `bounds_um` in the scene. `rectangle.ply` is never read.
- Determinism: the mesher must give the same mesh for the same input on every run and every process. Nothing may iterate a `HashMap` or `HashSet`. Follow `crates/mesher/src/lib.rs:13`.
- `cargo nextest` is the test runner. Native deps must be built first: `. deps/install/native-check/env.sh`.
- `arrow` must not reach the wasm build. `crates/slidesim-wasm` depends on `mesh` and `mesher`; the vessels path is behind a default cargo feature on `mesh` which wasm turns off.
- No em dashes anywhere in code, comments, docs or commit messages. Use `-`.
- No agent attribution in commit messages.
- `schemas/*.schema.json` is generated: after any contract change run `cargo run -p contracts --example write-schemas`, or `crates/contracts/tests/contracts.rs:239` fails.

## Review Focus

Five input classes the spec implies that no task's happy path exercises. Each has its test added to the task that owns the code.

1. **A segment whose radius exceeds its length.** `L` has a floor of exactly 0.1 mm in the data while volumes keep growing, so `r > L` happens and the capsule degenerates to a ball. A naive `t = dot(x-a, b-a) / |b-a|^2` is fine, but a zero-length segment divides by zero. Test in Task 2.
2. **`T.arrow` has a different schema from `A.arrow`.** A reader that assumes one schema for all five files panics on an unwrap. It must error naming the file and the missing column. Test in Task 1.
3. **A terminal inside another tree's lumen.** 11 of 52 at set 10. The disc must still reach the boundary, which is the whole point of the absolute-priority carve. Test in Task 3.
4. **`r*` above every radius**, so no wall survives and the level set has only discs and stubs. Must either mesh as one piece or error clearly, never produce a silently empty vessel set. Test in Task 4.
5. **`bounds_um` that exclude a terminal with `clip` unset.** Must refuse, naming the count, rather than drop a boundary condition silently. Test in Task 4.

---

### Task 1: Read the vessel Arrow files

**Files:**
- Create: `crates/vessels/Cargo.toml`, `crates/vessels/src/lib.rs`, `crates/vessels/src/read.rs`
- Create: `crates/vessels/src/fixture.rs` (behind `#[cfg(any(test, feature = "fixture"))]`)
- Test: `crates/vessels/tests/read.rs`

**Interfaces:**
- Consumes: nothing.
- Produces:
  ```rust
  pub const VOLUME_UNIT_MM3: f64 = 1e6;
  #[derive(Clone, Copy, PartialEq, Eq, Debug)] pub enum TreeId { A, P, V, B }
  pub struct RawSegment { pub a: [f64; 3], pub b: [f64; 3], pub volume_l: f64,
                         pub radius_mm: Option<f64> }   // mm, litres
  pub struct RawTerminal { pub tree: TreeId, pub at: [f64; 3] }                 // mm
  pub struct VesselTrees { pub trees: Vec<(TreeId, bool, Vec<RawSegment>)>, pub terminals: Vec<RawTerminal> }
  impl VesselTrees { pub fn load(dir: &Path) -> Result<VesselTrees, VesselError>; }
  pub enum VesselError { Io { path: PathBuf, source: std::io::Error }, Arrow { path: PathBuf, message: String }, Column { path: PathBuf, column: String }, Empty { path: PathBuf } }
  // fixture.rs, for tests of this crate and of `mesh`:
  pub fn write_fixture(dir: &Path, segments_per_tree: usize) -> Result<(), VesselError>;
  ```
  `load` reads `<dir>/graphs/{A,P,V,B}.arrow` and `<dir>/graphs/T.arrow`.

**Notes for the implementer**

Every column of `A.arrow` to `B.arrow` carries its own valid length and is padded with nulls, so read each column by dropping nulls, never by rows. Valid lengths at set 10 are: `nodes_ids` and `nodes_coordinates` 26, `all_edges` 39, `terminal_edges` and `preterminal_edges` 13, `start_edge` 1, and `flows`, `volumes`, `species_ids`, `ODE_groups`, `predecessors`, `successors` 39 each. `vascular_tree_id` and `is_inflow` have exactly one valid entry.

`all_edges` holds, besides the real segments, one self-loop `[n, n]` per terminal and one inlet edge whose outer node is not in `nodes_ids`. Skip both: that leaves 25 real segments at set 10. `volumes[i]` belongs to `all_edges[i]`.

`T.arrow` is genuinely row-wise and has a different schema: `coordinates_1` to `coordinates_4` with `affiliation_1` to `affiliation_4` equal to `A`, `P`, `V`, `B` in that order in every row. Terminal positions come from there, verified exact against the tree nodes. Do not derive them from `preterminal_edges`, whose terminal end differs between the inflow and outflow trees.

**Two column shapes (Ruling 1).** The data regenerated on 2026-11-30 names its units:

| regenerated (sets 10, 100, 1000) | original (set 10000) |
|---|---|
| `radius_mm` | absent |
| `volumes_L` | `volumes` |
| `flows_L_per_min` | `flows` |
| `conductances_L_per_mmHg_min` | absent |

and the regenerated `T.arrow` has dropped `synch_idx_1..4`. The reader accepts both: it takes
`radius_mm` when present and otherwise leaves `radius_mm: None` for Task 2 to derive. Neither shape
is an error. A file with neither `volumes_L` nor `volumes` is `VesselError::Column`.

**Snapping (Ruling 2).** The regenerated files write `-1.49e-07` for a z meant to be exactly 0.
`load` snaps any coordinate within `1e-6` mm of 0 onto 0, so a terminal is never clipped over a
rounding error. The snap is on the value, not on a box, because the reader does not know the box.

- [ ] **Step 1: Create the crate and pin `arrow`**

```bash
cargo new --lib crates/vessels
cargo add -p vessels arrow --no-default-features --features ipc
cargo add -p vessels --path crates/contracts
cargo add -p vessels rstar@0.14.0 thiserror@2
cargo add -p vessels --dev test-support --path crates/test-support
```

Record the pinned `arrow` version in `crates/vessels/Cargo.toml` with a comment saying the IPC reader is the only feature used. Give the package `publish = false` and the workspace `edition` and `license`, as the other crates do. Add a `fixture` feature, empty by default.

- [ ] **Step 2: Write the failing tests**

In `crates/vessels/tests/read.rs`:

```rust
#[test] fn reads_a_four_tree_set() { /* write_fixture(dir, 3); load(dir);
    assert 4 trees, A and P is_inflow true, V and B false,
    3 segments per tree, 4 terminals per unit, coordinates in mm */ }
#[test] fn reads_the_regenerated_column_names() { /* fixture with radius_mm/volumes_L:
    radius_mm is Some and equals what was written */ }
#[test] fn reads_the_original_column_names() { /* fixture with volumes/flows and no radius_mm:
    radius_mm is None, volume_l is what was written */ }
#[test] fn a_negative_zero_coordinate_is_snapped() { /* z = -1.49e-07 in, 0.0 out */ }
#[test] fn skips_self_loops_and_the_inlet_edge() { /* fixture with a [n,n] self-loop and an
    edge whose outer node is absent: both absent from RawSegment list */ }
#[test] fn reports_a_missing_column_by_name() { /* write a one-column arrow file as A.arrow;
    expect VesselError::Column naming the file and "nodes_coordinates" */ }
#[test] fn reports_the_t_schema_separately() { /* put an A-shaped table at T.arrow;
    expect VesselError::Column naming T.arrow and "coordinates_1", not a panic */ }
```

- [ ] **Step 3: Run the tests to verify they fail**

Run: `. deps/install/native-check/env.sh && cargo nextest run -p vessels`
Expected: FAIL, `write_fixture` and `VesselTrees::load` not found.

- [ ] **Step 4: Implement `fixture::write_fixture` and `VesselTrees::load`**

`write_fixture` builds the five tables in memory with `arrow`'s IPC writer: a star tree of `segments_per_tree` segments per letter, a self-loop per terminal, one inlet edge, and a `T` table whose four coordinate columns are the four trees' terminal nodes. Pad every column to the longest with nulls, so the fixture has the same packed shape as the real files. It takes a `Schema` argument so a test can write either column shape, and it gives the four trees distinct, non-coincident terminals, which the regenerated real data does not. This keeps the tests self-contained with no binary fixture committed and no dependency on `/home/mkoenig/git/slidesim-vessels`.

- [ ] **Step 5: Run the tests to verify they pass**

Run: `. deps/install/native-check/env.sh && cargo nextest run -p vessels`
Expected: PASS

- [ ] **Step 6: Check against the real data**

Run `cargo run -p vessels --example dump -- /home/mkoenig/git/slidesim-vessels/Rectangle_quad_10` (a small example you add) and confirm: 4 trees, 25 segments each, 52 terminals, bounding box `x[-5,110] y[-5,110] z[0.071,10]`. These are measured facts from the spec; a mismatch is a reader bug.

- [ ] **Step 7: Commit**

```bash
git add crates/vessels Cargo.toml Cargo.lock
git commit -m "feat(vessels): read the vessel tree Arrow files"
```

---

### Task 2: Radius and the capsule union

**Files:**
- Create: `crates/vessels/src/geometry.rs`
- Modify: `crates/vessels/src/lib.rs`
- Test: `crates/vessels/tests/geometry.rs`

**Interfaces:**
- Consumes: `VesselTrees`, `RawSegment`, `TreeId`, `VOLUME_UNIT_MM3` from Task 1.
- Produces:
  ```rust
  pub struct Capsule { pub a: [f64; 3], pub b: [f64; 3], pub r: f64 }          // um
  pub fn radius_um(volume_l: f64, length_mm: f64) -> f64;
  pub struct Vessels { /* capsules, their TreeId, the R-tree, the kept/dropped counts */ }
  impl Vessels {
      pub fn new(raw: &VesselTrees, cutoff_um: f64) -> Result<Vessels, VesselError>;
      pub fn distance(&self, x: [f64; 3]) -> f64;      // signed, positive outside every capsule
      pub fn nearest_radius(&self, x: [f64; 3]) -> f64;
      pub fn capsules(&self) -> &[Capsule];
      pub fn tree_of(&self, i: usize) -> TreeId;
      pub fn union_volume_um3(&self) -> f64;           // Monte Carlo, fixed seed
      pub fn dropped_below_cutoff(&self) -> usize;
  }
  ```

**Notes for the implementer**

`radius_um(v, l) = 1000 * sqrt(VOLUME_UNIT_MM3 * v / (PI * l))`: the inner `sqrt` is in mm, the factor 1000 converts to um. This is the only place the unit scale appears.

Mirror `crates/mesher/src/lobules3d.rs:71` for the index type and `:151` for the search:

```rust
type Boxes = RTree<GeomWithData<Rectangle<[f64; 3]>, usize>>;
```

bulk-loaded from each capsule's axis box widened by `r`, and `distance` walking `nearest_neighbor_iter_with_distance_2` with the same early break and the same tie-break on the smaller index, so the result is deterministic.

`distance` is `min over capsules of (point-to-segment distance - r)`. A segment of zero length after the mm-to-um scaling degenerates: clamp `|b - a|^2` away from zero as `lobules3d` does, and treat such a capsule as a ball at `a`.

- [ ] **Step 1: Write the failing tests**

In `crates/vessels/tests/geometry.rs`:

```rust
#[test] fn radius_matches_the_spec_values() {
    // A root of set 10: volume 1.30424e-4 L over its own length -> 1686 um +/- 1 um.
    // B thinnest of set 10000: 0.028 mm = 28 um +/- 0.5 um.
}
#[test] fn distance_is_negative_inside_and_positive_outside() { /* one capsule, three probes */ }
#[test] fn two_overlapping_capsules_are_one_solid() {
    // a point in the overlap has exactly one negative distance from the union
}
#[test] fn a_radius_above_the_length_is_a_ball() {
    // r = 10 * L: the union contains a + r*u for every unit u, and distance is finite everywhere
}
#[test] fn a_zero_length_segment_does_not_divide_by_zero() { /* a == b: distance finite, no NaN */ }
#[test] fn the_cutoff_drops_only_thin_capsules() {
    // cutoff above every radius leaves none, below every radius leaves all, and the count matches
}
#[test] fn union_volume_is_below_the_naive_sum() {
    // two capsules crossing: union_volume_um3() < sum of pi r^2 L, and within 2 % of a
    // dense-grid reference computed in the test
}
```

- [ ] **Step 2: Run to verify they fail**

Run: `. deps/install/native-check/env.sh && cargo nextest run -p vessels geometry`
Expected: FAIL, `Vessels` not found.

- [ ] **Step 3: Implement `geometry.rs`**

`union_volume_um3` uses a fixed-seed sampler (`crates/mesher/src/random.rs` has the project's generator) with a sample count chosen so the standard error is below 1 % of the result, and documents the count. It reports the union, not a sum over segments: the spec records that a naive sum over-reports by 4 to 13 per cent.

- [ ] **Step 4: Run to verify they pass**

Run: `. deps/install/native-check/env.sh && cargo nextest run -p vessels geometry`
Expected: PASS

- [ ] **Step 5: Check the union volume against the spec**

Extend the `dump` example to print `union_volume_um3` for a directory. On `Rectangle_quad_10` expect 7083 mm^3 within 1 %, on `Rectangle_quad_10000` 13138 mm^3 within 1 %. Both are measured numbers in the spec.

- [ ] **Step 6: Commit**

```bash
git add crates/vessels
git commit -m "feat(vessels): radii from the segment volumes and the capsule union"
```

---

### Task 3: Terminal discs

**Files:**
- Modify: `crates/vessels/src/geometry.rs`
- Test: `crates/vessels/tests/terminals.rs`

**Interfaces:**
- Consumes: `Vessels`, `Capsule` from Task 2.
- Produces:
  ```rust
  pub struct Disc { pub at: [f64; 3], pub normal: [f64; 3], pub r: f64, pub tree: TreeId }  // um
  impl Vessels {
      pub fn discs(&self) -> &[Disc];
      pub fn swallowed(&self) -> usize;   // discs that needed the carve
  }
  ```
  `Vessels::distance` changes meaning: the lumen is truncated flat at each disc and every disc plus a stub of its own vessel is subtracted from every other lumen.

**Notes for the implementer**

A capsule ends in a ball, so a flat terminal face does not exist in the plain union and has to be made. For a terminal at `p` with outward unit axis `u` from its preterminal segment and that segment's radius `r`:

- Truncate: that segment's contribution becomes `max(capsule_sdf(x), dot(x - p, u))`, so the lumen stops flat at `p` instead of bulging past it.
- Carve: the disc and a stub of its own vessel, the cylinder of radius `r` from `p` back along `-u` by `2 r`, are subtracted from every other capsule's contribution. This is what makes a terminal inside another tree's lumen still reach the boundary. 11 of 52 discs at set 10 need it.
- `B` has no discs. Its tree is closed, so its capsules keep their ball ends untruncated.
- `normal` is `u`. `r` is the preterminal segment's radius, which is also what sets the disc's mesh size later.

A terminal whose preterminal segment is below the cutoff keeps that one segment as a stub anyway, so a disc is never a free-floating patch.

- [ ] **Step 1: Write the failing tests**

In `crates/vessels/tests/terminals.rs`:

```rust
#[test] fn the_lumen_stops_flat_at_the_disc() {
    // just past p along u is outside (distance > 0); just before is inside
}
#[test] fn a_disc_inside_another_lumen_still_reaches_the_boundary() {
    // a thin A capsule ending inside a fat V capsule: the point p is outside the union,
    // and swallowed() == 1
}
#[test] fn b_has_no_discs() { /* discs() holds no TreeId::B */ }
#[test] fn a_sub_cutoff_terminal_keeps_its_stub() {
    // cutoff above the terminal segment's radius: the disc exists and the stub is in the union,
    // so the disc touches a wall
}
#[test] fn the_disc_normal_points_out_of_the_tree() {
    // dot(normal, p - parent_node) > 0 for every disc
}
```

- [ ] **Step 2: Run to verify they fail**

Run: `. deps/install/native-check/env.sh && cargo nextest run -p vessels terminals`
Expected: FAIL

- [ ] **Step 3: Implement the truncation and the carve in `geometry.rs`**

The carve has to be cheap: a capsule's contribution is only affected by discs whose stub box overlaps its own box, so index the stubs in a second R-tree and visit only the overlapping ones. At set 10000 there are 42628 stubs, so a per-capsule scan over all of them is not acceptable.

- [ ] **Step 4: Run to verify they pass**

Run: `. deps/install/native-check/env.sh && cargo nextest run -p vessels terminals`
Expected: PASS

- [ ] **Step 5: Check the swallowed count against the spec**

`dump` on `Rectangle_quad_10` must report `swallowed() == 11` of 52 discs, per tree A 4, P 3, V 1, B 3. B's three are counted but get no disc.

- [ ] **Step 6: Commit**

```bash
git add crates/vessels
git commit -m "feat(vessels): terminal discs truncate the lumen and outrank it"
```

---

### Task 4: The volume domain, and per-level-set Hausdorff

**Files:**
- Create: `crates/vessels/src/domain.rs`
- Modify: `crates/contracts/src/scene.rs` (add `VesselSpec`, no variant yet)
- Modify: `crates/mesher/src/volume.rs` (move `hausdorff_um` onto `LevelSet`), `crates/mesher/src/lobules3d.rs:545-551`
- Modify: `crates/mesher/tests/volume.rs`, `crates/mesher/tests/lobules3d.rs` (field moves)
- Test: `crates/vessels/tests/domain.rs`

**Interfaces:**
- Consumes: `Vessels`, `Disc` from Tasks 2 and 3.
- Produces, in `contracts` so that Task 5 can put it in a scene without `contracts` depending on
  `vessels`:
  ```rust
  pub struct VesselSpec { pub path: PathBuf, pub bounds_um: [[f64; 3]; 2],
                          pub radius_cutoff_um: f64, pub size: VesselSize, pub clip: bool }
  pub struct VesselSize { pub wall_um: f64, pub interior_um: f64 }
  ```
  and in `vessels`:
  ```rust
  impl Vessels { pub fn domain<'a>(&'a self, spec: &'a contracts::VesselSpec)
      -> Result<VolumeDomain<'a>, VesselError>; }
  ```
  And in `mesher`: `hausdorff_um` is removed from `VolumeDomain` and added to `LevelSet`.

**Notes for the implementer**

Tags, in this order of tagging precedence, mirroring `lobules3d.rs:462`:

| precedence | tag | dim | what |
|---|---|---|---|
| 0 | `block` | 2 | the six box faces |
| 1 | `A_terminal`, `P_terminal`, `V_terminal` | 2 | the terminal discs |
| 2 | `vessel_wall` | 2 | meshed walls of A, P, V |
| 2 | `bile_wall` | 2 | meshed walls of B |
| 3 | `block` | 2 | the lateral level set |
| - | `tissue` | 3 | the tetrahedra |

A disc meets its own wall at a crease and must win there, because the boundary condition lives on the disc.

Two level sets, cut in this order, as `lobules3d.rs:546` cuts the border before the vessels:

1. the lateral block, `min(x - lo_x, hi_x - x, y - lo_y, hi_y - y)`, positive inside;
2. the vessel union, `Vessels::distance`, positive outside every lumen.

`z` is cut by the mesher's own bottom and top planes, as for the lobules.

Wall tolerance is the lobule rule with each capsule's own radius, `tol = h^2 / (4 r)` with `h = wall_um`, and `near` is the axis box widened by `r + 2 tol`.

Hausdorff: `VolumeDomain.hausdorff_um` is one scalar, which over a 115000 um block with radii spanning 28 to 2883 um gives about 1.7 um and makes Mmg very slow for nothing. Move the field onto `LevelSet`. The vessel level set gets `k^2 r / 8` from the thinnest **kept** capsule with its own `h = k r`; the lateral block gets `interior_um^2 / (4 * span)`. `Lobules3d::domain` passes its current `h * h / (8.0 * rc.max(rk))` on both of its level sets, so no lobule mesh changes. Confirm that by running the lobule tests.

`background_um` is `interior_um`. `r*` is refused when `k * r*` is above `interior_um / 64`, with the bound in the message: the adaptation has to be able to reach the wall size.

`clip` false, the default, refuses `bounds_um` that leave any disc outside, naming the count. With the spec's block no disc is outside at any set, so this should never fire on the real data.

- [ ] **Step 1: Write the failing tests**

In `crates/vessels/tests/domain.rs`:

```rust
#[test] fn the_domain_passes_the_mesher_checks() { /* domain().check() via generate_volume on a
    two-segment fixture: one piece, no untagged face */ }
#[test] fn every_tag_is_present_and_its_dimension_is_right() { /* tissue dim 3, the rest dim 2 */ }
#[test] fn a_cutoff_above_every_radius_leaves_discs_and_stubs() {
    // Review Focus 4: meshes as one piece, or a clear error; never an empty vessel set
}
#[test] fn bounds_that_exclude_a_terminal_are_refused() {
    // Review Focus 5: clip false -> VesselError naming the count; clip true -> meshes
}
#[test] fn the_cutoff_is_the_identity_below_the_smallest_radius() {
    // cutoff 0 and cutoff just below r_min give the same mesh, vertex for vertex
}
#[test] fn the_mesh_is_deterministic() { /* two runs, identical vertices and tetrahedra */ }
```

In `crates/mesher/tests/lobules3d.rs`, assert the lobule meshes are unchanged after the field move: the existing quality assertions must pass untouched.

- [ ] **Step 2: Run to verify they fail**

Run: `. deps/install/native-check/env.sh && cargo nextest run -p vessels domain`
Expected: FAIL

- [ ] **Step 3: Move `hausdorff_um` from `VolumeDomain` to `LevelSet` in `crates/mesher/src/volume.rs`**

Update `VolumeDomain::check` to validate it per level set, and `generate_volume` to use each level set's value for its own `mmg3dls` cut and the thinnest for the `mmg3d` adaptation. Update `lobules3d.rs` and the two mesher test files for the moved field.

- [ ] **Step 4: Run the mesher tests to verify nothing changed**

Run: `. deps/install/native-check/env.sh && cargo nextest run -p mesher`
Expected: PASS, with the lobule quality numbers as before.

- [ ] **Step 5: Implement `domain.rs`**

- [ ] **Step 6: Run to verify the domain tests pass**

Run: `. deps/install/native-check/env.sh && cargo nextest run -p vessels`
Expected: PASS

- [ ] **Step 7: Commit**

```bash
git add crates/vessels crates/mesher
git commit -m "feat(vessels): the volume domain, with the Hausdorff distance per level set"
```

---

### Task 5: The `vessels` mesh source in scene/1

**Files:**
- Modify: `crates/contracts/src/scene.rs:100-120` (`MeshSource` variant only; `VesselSpec` landed in Task 4), and its `path` accessor at `:124`
- Modify: `schemas/scene-1.schema.json` (generated)
- Test: `crates/contracts/tests/contracts.rs`

**Interfaces:**
- Consumes: `contracts::VesselSpec` and `contracts::VesselSize`, added in Task 4.
- Produces:
  ```rust
  MeshSource::Vessels(VesselSpec)   // serde rename "vessels"
  ```

**Notes for the implementer**

The JSON shape, with `path` resolved against the scene's directory as `Polygons` and `Gmsh` do, and stored absolute by `Scene::load`:

```json
{
  "format": "vessels",
  "path": "Rectangle_quad_10",
  "bounds_um": [[-15000, -15000, -15000], [120000, 120000, 25000]],
  "radius_cutoff_um": 0,
  "size": { "wall_um": 200.0, "interior_um": 5000.0 }
}
```

`clip` defaults to false and is skipped when false, as `no_value` is on `MapSpec`. `MeshSource::path` returns the directory. The scene's `dimension` must be 3.

- [ ] **Step 1: Write the failing tests**

In `crates/contracts/tests/contracts.rs`, beside the existing `MeshSource` tests:

```rust
#[test] fn a_vessels_scene_round_trips() { /* parse the JSON above, match MeshSource::Vessels,
    check bounds_um, radius_cutoff_um, size, clip == false */ }
#[test] fn a_vessels_path_resolves_against_the_scene() { /* Scene::load stores it absolute */ }
#[test] fn a_vessels_scene_of_dimension_2_is_refused() { /* message names the dimension */ }
#[test] fn bounds_um_must_be_a_box() { /* lo >= hi on any axis is refused, naming the axis */ }
```

- [ ] **Step 2: Run to verify they fail**

Run: `cargo nextest run -p contracts`
Expected: FAIL

- [ ] **Step 3: Add the `Vessels` variant to `MeshSource` and extend `MeshSource::path`**

- [ ] **Step 4: Regenerate the schema**

Run: `cargo run -p contracts --example write-schemas`

- [ ] **Step 5: Run to verify they pass, including the staleness check**

Run: `cargo nextest run -p contracts`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add crates/contracts schemas
git commit -m "feat(scene): the vessels mesh source"
```

---

### Task 6: Wire it into `slidesim mesh`, and the example scene and study

**Files:**
- Modify: `crates/mesh/src/lib.rs:186` and `:515-605` (`mesh_serial`), `crates/mesh/Cargo.toml` (feature `vessels`, default on; and `vessels` with `features = ["fixture"]` as a dev-dependency, so the tests can build a set without the real data)
- Modify: `crates/slidesim-wasm/Cargo.toml` (`mesh` with `default-features = false`)
- Modify: `crates/mesher/src/tetra.rs:38` (`TetQuality`)
- Create: `testdata/scenes/vessels_10.scene.json`, `testdata/studies/vessels/vessels_10.study.json`, `testdata/maps/uniform.*` (the constant direction map)
- Test: `crates/mesh/tests/vessels.rs`, and the study case in `crates/contracts/tests/contracts.rs`

**Interfaces:**
- Consumes: `VesselTrees::load`, `Vessels::new`, `Vessels::domain` from Tasks 1 to 4; `MeshSource::Vessels` from Task 5.
- Produces: `TetQuality` gains
  ```rust
  pub vessel_union_mm3: Option<f64>,
  pub vessel_unmeshed_mm3: Option<f64>,
  pub vessels_below_cutoff: Option<usize>,
  pub terminals_swallowed: Option<usize>,
  pub terminals_clipped: Option<usize>,
  ```
  `vessel_unmeshed_mm3` is the union volume of the capsules dropped below the cutoff, which the
  spec requires to be reported rather than compensated: at `r*` = 0.4 mm it is about 5.1 mL, 1.5 %
  of the block. The mesher logs it as a fraction of the block too.
  `None` for a mesh with no vessels, so the lobule and gmsh paths keep their current JSON shape.

**Notes for the implementer**

The `mesh_serial` arm follows the `Lobules` arm: refuse dimension 2, load, build, call `mesher::generate_volume`, map `VesselError` into `MeshError::Mesher` with the directory in the message. Behind `#[cfg(feature = "vessels")]`; without the feature the arm returns a `MeshError::Mesher` saying the build has no vessel support, so the wasm build still compiles and fails honestly.

The study is written but cannot run: the solver is 2D only. Its value is that the schema validates it, so the pressure boundary conditions are pinned now rather than invented later. Per the spec:

| tag | pressure |
|---|---|
| `A_terminal` | 780 Pa |
| `P_terminal` | 390 Pa |
| `V_terminal` | 0 Pa |

`perfusion.direction` names `uniform`, a constant map, whose zero gradient makes `w = 0` and collapses `K` to `k_across * I`, exactly isotropic with no contract change. Put that reason in a comment field in the study, not only in the design doc. The field conditions are `dirichlet` on `A_terminal` and `P_terminal`; `V_terminal`, `vessel_wall`, `bile_wall` and `block` are left out, which already means zero flux and free outflow.

- [ ] **Step 1: Write the failing tests**

In `crates/mesh/tests/vessels.rs`:

```rust
#[test] fn mesh_serial_meshes_a_vessels_scene() {
    // write_fixture into a temp dir, a scene pointing at it, mesh_serial -> GeneratedMesh::Tetrahedra
    // with components == 1, every face tag present, and the four new quality fields Some
}
#[test] fn a_vessels_scene_of_dimension_2_is_refused_by_mesh_serial() { /* message names the dimension */ }
```

In `crates/contracts/tests/contracts.rs`:

```rust
#[test] fn the_vessels_study_validates() {
    // testdata/studies/vessels/vessels_10.study.json loads, has the three pressures above,
    // and its two dirichlet field boundaries
}
```

- [ ] **Step 2: Run to verify they fail**

Run: `. deps/install/native-check/env.sh && cargo nextest run -p mesh -p contracts`
Expected: FAIL

- [ ] **Step 3: Add the feature, the `mesh_serial` arm, the `TetQuality` fields, the scene, the map and the study**

- [ ] **Step 4: Run to verify they pass**

Run: `. deps/install/native-check/env.sh && cargo nextest run -p mesh -p contracts`
Expected: PASS

- [ ] **Step 5: Check the wasm build still compiles without the feature**

Run: `cargo check -p mesh --no-default-features`
Expected: success. Then the wasm build as `docs/development.md` describes it.

- [ ] **Step 6: Commit**

```bash
git add crates/mesh crates/mesher crates/slidesim-wasm testdata
git commit -m "feat(mesh): mesh a vessels scene, and the example scene and study"
```

---

### Task 7: Mesh set 10 for real, and record it

**Files:**
- Create: `scripts/e2e/vessels.sh`, `docs/results/2026-11-vessels-meshing.md`, `docs/results/2026-11-vessels-meshing/` (figures)
- Modify: `docs/results/index.md`, `docs/methods/meshing.md`, `mkdocs`/`zensical` nav if the new page needs it

**Interfaces:**
- Consumes: the `slidesim mesh` path from Task 6.

**Notes for the implementer**

This is the deliverable the user asked for: mesh set 10 and look at it. Run

```bash
. deps/install/native-opt/env.sh && cargo build --release -p slidesim
target/release/slidesim mesh testdata/studies/vessels/vessels_10.scene.json --out mesh
```

at the scene's own sizes. Task 6 settled them at `wall_um` 200 and `interior_um` 5000 with `radius_cutoff_um` 0: 300 is refused, because the thinnest segment of set 10 has a radius of 264 um and `wall_um` is capped at 0.8 of it. The spec's estimate is 3.4e5 tetrahedra against a cap of 1e6 and a budget of 3 min serial; record what it actually costs and replace the spec's estimate with the measurement. Report tetrahedra, vertices, dihedral angle range, components, wall deviation, the union volume against the spec's 6357 mm^3, and the terminal counts per tree.

Then open `mesh/mesh.vtu` and `mesh/faces.vtu` in ParaView and make the figures: the tagged boundary with `A_terminal`, `P_terminal`, `V_terminal`, `vessel_wall` and `bile_wall` in distinct colours, and a clipped view showing the lumina removed. The spec's visualization decision is ParaView until the browser 3D view lands at milestone 7; `scripts/render_vtu.py` reads triangles only and is of no use.

Write the page the way the lobule-3d results page is written, with a Reproduce section naming the exact commands, and say plainly what the geometry is not: the trees interpenetrate, 11 of 52 discs needed the carve at set 10, and real vessels do not pass through each other.

- [ ] **Step 1: Mesh set 10 and record the numbers**

Run the commands above. Expected: it completes within the budget and `quality.json` has `components: 1`.

- [ ] **Step 2: Sweep the larger sets and record what fits**

Mesh sets 100, 1000 and 10000 at the spec's suggested cutoffs (0, 0, 0.2 mm, 0.4 mm) and record tetrahedra and time against the caps of 4e6, 1.2e7 and 1.2e7. The spec says these are starting points to confirm by measurement. Where a set misses its cap, report the cutoff that would fit rather than silently raising the cap.

- [ ] **Step 3: Make the ParaView figures**

- [ ] **Step 4: Write `docs/results/2026-11-vessels-meshing.md` and link it from `docs/results/index.md`**

- [ ] **Step 5: Update the spec's estimate tables with the measurements**

Edit `docs/superpowers/specs/2026-11-30-slidesim-vessels-design.md` so its cost table and its suggested cutoffs are the measured numbers, and mark the superseded estimates as such.

- [ ] **Step 6: Build the docs to check the page renders**

Run: `uvx --from zensical==0.1.3 zensical build --clean --strict`
Expected: success, no warnings about the new page.

- [ ] **Step 7: Commit**

```bash
git add docs scripts
git commit -m "docs(results): the meshes of the vessel trees"
```
