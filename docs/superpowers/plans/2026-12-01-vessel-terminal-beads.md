# Terminal Beads and Porosity Field Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every terminal of every tree reaches the mesh as a tagged surface at any radius cutoff, and the lumina the cutoff leaves unmeshed are carried as a per-element volume fraction.

**Architecture:** A terminal stops being a flat disc sized by its vessel and becomes a sphere (a bead) of radius `max(bead_um, r_preterminal)` centred on the terminal node, unioned into the lumen level set whether or not its branch survives the cutoff. Because `bead_um` is a scene parameter, the element-size floor becomes a parameter instead of the thinnest vessel in the file. The capsules the cutoff drops are sampled per tetrahedron into a `porosity` cell field so the mass balance is right where the geometry is not.

**Tech Stack:** Rust, `rstar` R-tree, Mmg via `mmg-sys`, PETSc, `serde`/`schemars` for the scene contract.

**Spec:** `docs/superpowers/specs/2026-12-01-vessel-terminal-beads-design.md`

## Global Constraints

- Branch `feat/vessels` in the worktree `/home/mkoenig/git/slidesim-vesselmesh`. Native env: `. deps/install/native-check/env.sh`.
- Tests run under `cargo nextest run`, never `cargo test` (several tests call `Petsc::init`, which is a process-global singleton; `docs/development.md:54`).
- `MAX_WALL_OVER_RADIUS = 0.8`; `wall_um` may not exceed it times the thinnest meshed radius.
- `MAX_GRADING = 64.0`; `interior_um` may not exceed it times the smallest wall size.
- `CREASE_OVER_SIZE = 1.5`; `LONGEST_EDGE = 2.0`; `WALL_OVER_RADIUS = 0.5`; `GRADING = 0.3`.
- No em dash anywhere. No agent attribution in commits, code, comments or docs.
- Lengths and the scene are in um; reported volumes are in mm^3 or litres as the surrounding code already does.
- `cargo clippy --workspace --all-targets` must be clean at every commit.

## Review Focus

- `bead_um` below the preterminal radius: the bead must be the vessel's own radius, not shrink the lumen. Test in Task 2.
- A bead reaching outside the block with `clip` false: must be refused, by the sphere's own extent `|c_k - bound_k| < R`, not the old disc ellipse. Test in Task 3.
- Two terminals of different trees at one point with equal bead radii: one sphere, one surface, an arbitrary tag. Must be counted as `coincident`, never silently resolved. Test in Task 2.
- A bead that covers a whole pruned branch: that branch's volume must not be counted both as carved lumen and as porosity. Test in Task 4.
- A tetrahedron entirely inside an unmeshed lumen: `porosity` must be clamped into `[0, 1]` and the count reported, not left negative or above one. Test in Task 4.

---

### Task 1: `bead_um` in the scene contract

**Files:**
- Modify: `crates/contracts/src/scene.rs:205-212` (`VesselSize`)
- Modify: `docs/contracts.md` (the `size` rows of the vessels mesh source)
- Test: `crates/contracts/tests/scene.rs`

**Interfaces:**
- Produces: `VesselSize { wall_um: f64, interior_um: f64, bead_um: Option<f64> }`, `bead_um` with `#[serde(default, skip_serializing_if = "Option::is_none")]` and `#[schemars(extend("exclusiveMinimum" = 0))]`.

- [ ] **Step 1: Write the failing test** `a_vessel_size_round_trips_its_bead` (the default and the refusal of a non-positive value belong to `vessels::bead_radius` in Task 2, not here) in `crates/contracts/tests/scene.rs`: a scene whose `mesh.size` is `{"wall_um": 30, "interior_um": 200, "bead_um": 50}` loads with `size.bead_um == Some(50.0)`, and one without the key loads with `size.bead_um == None` and serializes back without it.
- [ ] **Step 2: Run it** `cargo nextest run -p contracts -E 'test(bead)'`. Expected: FAIL, no field `bead_um`.
- [ ] **Step 3: Add the field** to `VesselSize` with the doc comment "The radius in um of the sphere each terminal is meshed as, at least the terminal's own vessel radius. Absent: `wall_um / 0.8`, the thinnest vessel the given wall size can mesh."
- [ ] **Step 4: Run it** Expected: PASS.
- [ ] **Step 5: Update `docs/contracts.md`** with a `bead_um` row stating the default and that it sets the element-size floor.
- [ ] **Step 6: Commit** `feat(contracts): the bead radius of a vessel terminal`.

---

### Task 2: Terminals become beads in the geometry

**Files:**
- Modify: `crates/vessels/src/geometry.rs` (`Disc` -> `Terminal`, `Vessels::new`, `distance`, `nearest`, `contains`, `contribution`, the union volume, `clipped`)
- Modify: `crates/vessels/src/lib.rs:18` (the re-export)
- Modify: `crates/vessels/src/domain.rs`, `crates/mesh/src/lib.rs` (call sites)
- Test: `crates/vessels/tests/geometry.rs`, `crates/vessels/tests/terminals.rs`

**Interfaces:**
- Consumes: `VesselSize::bead_um` from Task 1.
- Produces:
  - `pub struct Terminal { pub at: P3, pub normal: P3, pub r: f64, pub bead_r: f64, pub tree: TreeId }`, where `r` is the true preterminal radius, `bead_r` the meshed sphere radius and `normal` the true outward direction, kept for the report and unused by the geometry.
  - `vessels::bead_radius(size: &VesselSize) -> Result<f64, VesselError>`, the resolved bead
    radius: `size.bead_um` when it is finite and positive, `size.wall_um / MAX_WALL_OVER_RADIUS`
    when it is absent, and `VesselError::Geometry` naming the value otherwise. The one place the
    default lives.
  - `Vessels::new(set: &VesselTrees, radius_cutoff_um: f64, bead_um: f64) -> Result<Vessels, VesselError>`,
    taking the already resolved radius; its caller in `crates/mesh/src/lib.rs` calls
    `bead_radius` first.
  - `Vessels::terminals(&self) -> &[Terminal]`, replacing `discs()`.
  - `Vessels::unmeshed(&self) -> &[Capsule]`, the capsules the cutoff dropped, for Task 4.

- [ ] **Step 1: Write the failing tests** in `crates/vessels/tests/terminals.rs`:
  - `every_listed_terminal_gets_a_bead_whatever_the_cutoff`: with a cutoff above every preterminal radius of the fixture, `vessels.terminals().len()` equals the number of listed terminals of `A`, `P` and `V`, and each `Terminal::at` equals its listed position.
  - `a_bead_is_never_thinner_than_its_own_vessel`: with `bead_um` of 1.0 um, every `bead_r` equals its `r`.
  - `a_bead_swallows_the_lumen_it_sits_on`: a point one bead radius beyond a terminal along its normal is inside the union (`contains` is true), and one just past that is outside.
  - `two_trees_ending_at_one_point_are_both_coincident`: two terminals of different trees at one node both report `coincident`.
  - `the_bead_radius_defaults_to_the_wall_size_floor`: `bead_radius` of a `VesselSize` without `bead_um` is `wall_um / 0.8`, with it is that value, and a zero or negative one is refused with a message naming it.
- [ ] **Step 2: Run them** `cargo nextest run -p vessels -E 'test(bead) + test(terminal)'`. Expected: FAIL to compile, no `bead_um` parameter.
- [ ] **Step 3: Rename `Disc` to `Terminal`** with the new `bead_r` field, and drop the truncation: `contribution` no longer raises a capsule by the half-space behind a terminal, because a bead of radius at least `r` already covers everything the truncation removed.
- [ ] **Step 4: Build the beads in `Vessels::new`** from the validated terminal table, before the cutoff prunes: a terminal is kept whatever the cutoff does to its branch, `bead_r = bead_um.max(r_preterminal)`, and the beads join `boxes` so that `distance`, `nearest`, `contains` and the Monte Carlo union volume all see them.
- [ ] **Step 5: Run the vessels suite** `cargo nextest run -p vessels`. Expected: PASS.
- [ ] **Step 6: Commit** `feat(vessels): a terminal is a bead which survives the cutoff`.

---

### Task 3: The domain meshes the beads

**Files:**
- Modify: `crates/vessels/src/domain.rs:200-247` (the disc surfaces become bead surfaces), `:109-132` (the thinnest radius), `:134-144` (the clip check)
- Test: `crates/vessels/tests/domain.rs`

**Interfaces:**
- Consumes: `Terminal`, `Vessels::terminals()` from Task 2.
- Produces: a `VolumeDomain` whose terminal surfaces are spheres: `distance(x) = |x - at| - bead_r`, `tol = (LONGEST_EDGE * wall_size(bead_r))^2 / (8 bead_r)`, `crease_tol = tol.max(CREASE_OVER_SIZE * wall_size(bead_r))`, `precedence: 2`, `near` the cube of half-width `bead_r + 2 crease_tol`.

- [ ] **Step 1: Write the failing tests** in `crates/vessels/tests/domain.rs`:
  - `a_bead_is_a_sphere_with_a_chord_tolerance`: for the fixture at `bead_um` 60 um, the surfaces tagged `A_terminal`, `P_terminal` and `V_terminal` each have `tol` equal to `(2 * wall_size(60))^2 / (8 * 60)` and `crease_tol` equal to `1.5 * wall_size(60)`.
  - `a_bead_reaching_outside_the_block_is_refused`: bounds whose upper `x` cuts a bead's sphere but not its centre are refused with `clip` false, and accepted with `clip` true.
  - `the_element_floor_is_the_bead_and_not_the_thinnest_vessel`: at a cutoff of 0 and `bead_um` 60, `wall_um` 48 is accepted although the thinnest vessel of the fixture has radius 50 um, and the refusal message names the bead when `wall_um` is 100.
  - `every_tag_is_present_and_its_dimension_is_right` keeps passing with the beads as the terminal surfaces.
- [ ] **Step 2: Run them** `cargo nextest run -p vessels --test domain`. Expected: FAIL.
- [ ] **Step 3: Replace the disc surfaces with bead surfaces** and fold every `bead_r` into the thinnest-radius check and into the size field. `domain` reads the radii from `self.terminals()`; it does not resolve `bead_um` again, because `Vessels::new` already took the resolved value from `bead_radius`.
- [ ] **Step 4: Run the vessels suite** `cargo nextest run -p vessels`. Expected: PASS.
- [ ] **Step 5: Mesh the example scene** `./target/release/slidesim mesh testdata/studies/vessels/vessels_10.scene.json --out <scratch>`. Expected: one piece, every terminal tag carries faces, `wall deviation / tol` at most 1.
- [ ] **Step 6: Commit** `feat(vessels): the domain meshes a terminal as a sphere`.

---

### Task 4: The porosity field

**Files:**
- Modify: `crates/mesher/src/tetra.rs:19-26` (`TetMesh`), the VTU writer in `crates/slidesim/src/mesh_command.rs:59-62`
- Create: `crates/vessels/src/porosity.rs`
- Modify: `crates/vessels/src/lib.rs`, `crates/mesh/src/lib.rs`
- Test: `crates/vessels/tests/porosity.rs`

**Interfaces:**
- Consumes: `Vessels::unmeshed()` from Task 2.
- Produces:
  - `TetMesh { ..., pub cell_fields: Vec<(String, Vec<f64>)> }`, each vector one value per tetrahedron, written to `mesh.vtu` as a cell array of its name and to `mesh.json` as it stands.
  - `Vessels::porosity(&self, vertices: &[[f64; 3]], tetrahedra: &[[u32; 4]]) -> Vec<f64>`, in `porosity.rs`: for each tetrahedron the fraction of its volume **outside** the unmeshed capsules, clamped into `[0, 1]`, exactly 1 for a tetrahedron no unmeshed bounding box meets, and otherwise the share of 64 stratified samples outside them.

- [ ] **Step 1: Write the failing tests** in `crates/vessels/tests/porosity.rs`:
  - `a_tetrahedron_far_from_every_unmeshed_vessel_is_solid`: porosity exactly 1.0.
  - `a_tetrahedron_inside_an_unmeshed_vessel_is_empty`: a tetrahedron well inside a dropped capsule gets 0.0.
  - `the_porosity_accounts_for_the_unmeshed_volume`: over a box meshed into tetrahedra, `sum((1 - porosity) * volume)` agrees with the unmeshed union volume to within 5 %.
  - `a_capsule_a_bead_covers_is_not_counted_twice`: a dropped capsule entirely inside a bead contributes nothing, because its points are not in the tissue mesh at all.
- [ ] **Step 2: Run them** `cargo nextest run -p vessels --test porosity`. Expected: FAIL, no `porosity`.
- [ ] **Step 3: Implement `porosity`** in `crates/vessels/src/porosity.rs`, using the existing `dropped_boxes` R-tree to find the tetrahedra any unmeshed capsule can reach and a fixed 64-point stratified sample inside each of those, by barycentric coordinates from a deterministic low-discrepancy sequence so the result does not change between runs.
- [ ] **Step 4: Add `cell_fields` to `TetMesh`** and write each one as a VTU cell array; attach `("porosity", ...)` in `crates/mesh/src/lib.rs` after `generate_volume`.
- [ ] **Step 5: Run the suites** `cargo nextest run -p vessels -p mesher -p mesh`. Expected: PASS.
- [ ] **Step 6: Commit** `feat(vessels): the unmeshed lumina become a porosity field`.

---

### Task 5: The terminal table and the reports

**Files:**
- Modify: `crates/mesher/src/tetra.rs:58-93` (`VesselReport`, `TerminalReport`)
- Modify: `crates/mesh/src/lib.rs` (the report and its log lines)
- Modify: `crates/slidesim/src/mesh_command.rs` (write `terminals.json`)
- Test: `crates/mesh/tests/vessels.rs`

**Interfaces:**
- Consumes: `Vessels::terminals()` from Task 2, the tagged faces of the mesh from Task 3.
- Produces:
  - `pub struct TerminalRow { pub tree: String, pub at_um: [f64; 3], pub radius_um: f64, pub disc_area_mm2: f64, pub bead_radius_um: f64, pub bead_area_mm2: f64 }`, serialized as a JSON array to `terminals.json`.
  - `TerminalReport` keeps `tree`, `listed`, `swallowed`, `clipped`, `coincident`, drops `total` (every listed terminal is meshed now) and gains `unmeshed_branch: usize`, the terminals whose preterminal capsule the cutoff dropped.

- [ ] **Step 1: Write the failing tests** in `crates/mesh/tests/vessels.rs`: at a cutoff above every preterminal radius, each tree's `TerminalReport::listed` equals its table's count, `unmeshed_branch` equals `listed`, and `terminals.json` holds one row per terminal with `disc_area_mm2` equal to `pi r^2 / 1e6` and `bead_area_mm2` strictly positive for every terminal that is not `swallowed`.
- [ ] **Step 2: Run them** `cargo nextest run -p mesh --test vessels`. Expected: FAIL.
- [ ] **Step 3: Change the report structs and build the rows**, taking `bead_area_mm2` from the mesh's tagged faces, each face assigned to the bead whose surface it lies nearest to relative to that bead's tolerance.
- [ ] **Step 4: Update the `vessels:` log lines** to state the terminals as "N terminals, M of them on a branch the cutoff dropped" instead of "N terminals of the M its table lists".
- [ ] **Step 5: Run the suites** `cargo nextest run -p mesh -p vessels`. Expected: PASS.
- [ ] **Step 6: Commit** `feat(mesh): the terminal table of a vessel mesh`.

---

### Task 6: The example scene, the docs and the measurement

**Files:**
- Modify: `testdata/studies/vessels/vessels_10.scene.json`
- Modify: `docs/methods/meshing.md`, `docs/usage.md`, `docs/contracts.md`
- Modify: `docs/superpowers/specs/2026-11-30-slidesim-vessels-design.md` (the terminal discs section now describes beads)

- [ ] **Step 1: Set the example scene** to `"radius_cutoff_um": 1600, "size": {"wall_um": 1313.0, "interior_um": 25000.0, "bead_um": 1641.0}`.
- [ ] **Step 2: Mesh it and record** the tetrahedron count, the elapsed time and the per-tree terminal counts.
- [ ] **Step 3: Check the claim of the spec**: all 39 terminals present, under 1.2 M tetrahedra, under 200 s. If any fails, record the real number and say so in the docs rather than tuning the scene until it passes.
- [ ] **Step 4: Sweep `bead_um`** over 1641, 2500 and 4000 um at a fixed cutoff of 1600 um and record the element counts, to show the floor follows the parameter.
- [ ] **Step 5: Update the docs** with the bead geometry, the porosity field, the `terminals.json` output and the measured table.
- [ ] **Step 6: Commit** `docs(vessels): terminal beads, the porosity field and what they measure`.
