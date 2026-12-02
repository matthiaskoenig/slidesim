# Point terminals and the tissue mesh - implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A tissue mesh whose element count no longer depends on the number of vessel terminals,
with every terminal kept as a point carrying its pressure and its flow, and the vessel trees
written as their own files for visualization.

**Architecture:** `mesh.terminals` picks whether a terminal is carved geometry (`"beads"`, today's
behaviour) or a point (`"points"`). In points mode no bead surface joins the level set, so with
`wall_um` equal to `interior_um` and a cutoff above the thickest vessel the mesh is the plain
block. The terminal's pressure and flow are read from the Arrow graphs and travel in the terminal
table. `slidesim mesh` gains two files that hold the anatomy the mesh no longer does.

**Tech Stack:** Rust (edition 2024), Arrow (`arrow` crate), PETSc, mmg3d, serde, schemars, ASCII
VTK XML (VTU and VTP).

**Spec:** `docs/superpowers/specs/2026-12-01-vessel-point-terminals-design.md`

## Global Constraints

- Units are those of `docs/contracts.md`: length um, pressure Pa, concentration mM, time s.
- 1 mmHg = 133.322387415 Pa. 1 L/min = 1.0e15 / 60 um^3/s.
- Tests run under `cargo nextest run`, never `cargo test` (several tests call `Petsc::init`, a
  process-global singleton; `docs/development.md:54`).
- The native environment is `. deps/install/native-check/env.sh`.
- Never use the em dash character; use a plain dash.
- No attribution lines of any kind in commit messages, code, comments or documentation.
- `CHANGELOG.md` and other generated files are never edited by hand.
- Existing scenes keep working: `mesh.terminals` defaults to `"beads"`.

## Review Focus

- A tree with no pressure column (`V.arrow` has none): its terminals must still be listed, with
  the pressure absent rather than zero. Pinned in Task 1.
- `mesh.size.bead_um` given together with `"terminals": "points"`: refused with a message naming
  both, not silently ignored. Pinned in Task 2.
- A terminal outside `bounds_um` in points mode: `clip` meant "cut the bead away", but a point
  outside the block has no cell to live in at all, so it must be refused or dropped explicitly and
  counted. Pinned in Task 2.
- A `radius_cutoff_um` low enough that walls are carved while terminals are points: the mixed case
  must still mesh, with wall tags but no terminal tags. Pinned in Task 2.
- A `T.arrow` terminal whose position matches no node of its tree's graph: the pressure lookup
  must leave the pressure absent rather than attach a neighbouring node's. Pinned in Task 1.

---

### Task 1: The graph carries each terminal's pressure and flow

**Files:**
- Modify: `crates/vessels/src/read.rs`
- Test: `crates/vessels/tests/read.rs`

**Interfaces:**
- Produces: `RawTerminal` with two new fields, read by Task 2:

```rust
/// The pressure in Pa of the terminal's node, where its tree's graph states one. `V` carries no
/// pressure column, so a venous terminal has none.
pub pressure_pa: Option<f64>,
/// The flow in um^3/s through the terminal, from `T.arrow`. The biliary terminal has none.
pub flow_um3_per_s: Option<f64>,
```

- [ ] **Step 1: Write the failing tests** in `crates/vessels/tests/read.rs`, against the set at
      `testdata/studies/vessels/Rectangle_quad_10`:

```rust
#[test]
fn an_inflow_terminal_carries_the_pressure_of_its_node() {
    // The A terminal at [20.0, 10.0, 10.0] mm sits on the node whose pressure is 79.8148 mmHg.
    let p = terminal_at(TreeId::A, [20.0, 10.0, 10.0]).pressure_pa.unwrap();
    assert!((p - 79.8148 * 133.322_387_415).abs() < 1.0, "got {p} Pa");
}

#[test]
fn a_venous_terminal_has_no_pressure() {
    // V.arrow carries no nodes_pressures_mmHg column at all.
    assert!(terminals(TreeId::V).all(|t| t.pressure_pa.is_none()));
}

#[test]
fn the_terminal_flows_sum_to_the_flow_of_the_tree() {
    // 0.096 L/min arterial, 0.384 portal, 0.4848 venous, over every terminal of the set.
    for (tree, l_per_min) in [(TreeId::A, 0.096), (TreeId::P, 0.384), (TreeId::V, 0.4848)] {
        let total: f64 = terminals(tree).map(|t| t.flow_um3_per_s.unwrap()).sum();
        assert!((total - l_per_min * 1.0e15 / 60.0).abs() < 1.0e6, "{tree:?}: {total}");
    }
}

#[test]
fn a_biliary_terminal_has_no_flow() {
    assert!(terminals(TreeId::B).all(|t| t.flow_um3_per_s.is_none()));
}

#[test]
fn a_terminal_away_from_every_node_has_no_pressure() {
    // A T.arrow position that matches no node of the tree leaves the pressure absent rather than
    // taking a neighbour's: build a VesselTrees whose A terminal is moved by 1 mm and read it.
    assert!(moved_terminal(TreeId::A, [1.0, 0.0, 0.0]).pressure_pa.is_none());
}
```

- [ ] **Step 2: Run them to watch them fail**

Run: `. deps/install/native-check/env.sh && cargo nextest run -p vessels read`
Expected: FAIL, `no field pressure_pa on RawTerminal`.

- [ ] **Step 3: Read the two new columns in `crates/vessels/src/read.rs`**

Per tree, the optional column `nodes_pressures_mmHg`: node-indexed and padded with nulls to the
row count, aligned with `nodes_coordinates`, so a position in mm maps to a pressure. Match a
terminal to a node by exact position (the two tables hold the same f64), and leave the pressure
absent when no node has that position.

From `T.arrow`, `flow_value_L_per_min_1` to `_3` with `species_id_1` to `_3` and `flow_id_1` to
`_3`: the arterial flow is the one whose `species_id` starts with `A_`, the portal one the one
starting with `P_`, and the venous one the one whose `flow_id` is `Outflow`. Read it from the row
rather than from the column number. Convert with the constants of the Global Constraints, declared
as named constants in this file.

- [ ] **Step 4: Run the tests to watch them pass**

Run: `. deps/install/native-check/env.sh && cargo nextest run -p vessels`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/vessels/src/read.rs crates/vessels/tests/read.rs
git commit -m "feat(vessels): a terminal carries the pressure and the flow its graph states"
```

---

### Task 2: A terminal can be a point instead of a bead

**Files:**
- Modify: `crates/contracts/src/scene.rs` (`VesselSpec`, `VesselSpec::validate`)
- Modify: `crates/vessels/src/geometry.rs` (`Vessels::new`, `Terminal`)
- Modify: `crates/vessels/src/domain.rs` (the bead surfaces)
- Modify: `crates/mesher/src/tetra.rs` (`TerminalRow`)
- Modify: `crates/mesh/src/lib.rs` (threading the mode through, the report)
- Test: `crates/contracts/tests/contracts.rs`, `crates/mesh/tests/vessels.rs`

**Interfaces:**
- Consumes: `RawTerminal::pressure_pa`, `RawTerminal::flow_um3_per_s` from Task 1.
- Produces, in `crates/contracts/src/scene.rs`:

```rust
/// Whether a terminal is carved into the mesh as a bead, or is only a point a study puts a
/// condition on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum TerminalKind {
    /// A sphere carved out of the tissue, its surface tagged `A_terminal`, `P_terminal` or
    /// `V_terminal`. The default, so that a scene written before this field keeps its meaning.
    #[default]
    Beads,
    /// No geometry at all: the terminal is a point in the terminal table, and the mesh carries no
    /// face of it.
    Points,
}
```

  on `VesselSpec` as `#[serde(default)] pub terminals: TerminalKind`, and in
  `crates/mesher/src/tetra.rs` `TerminalRow` with `bead_radius_um: Option<f64>`,
  `bead_area_mm2: Option<f64>`, `pressure_pa: Option<f64>`, `flow_um3_per_s: Option<f64>`.
- `Vessels::new(raw: &VesselTrees, cutoff_um: f64, bead_um: Option<f64>)`: `None` is points mode.

- [ ] **Step 1: Write the failing tests**

In `crates/contracts/tests/contracts.rs`:

```rust
#[test]
fn points_refuse_a_bead_size() {
    // A bead size means nothing when no bead is carved, so it is an error, not a silent ignore.
    let err = spec_with(TerminalKind::Points, Some(1633.5)).validate().unwrap_err();
    assert!(err.to_string().contains("mesh.size.bead_um"), "{err}");
    assert!(err.to_string().contains("points"), "{err}");
}
```

In `crates/mesh/tests/vessels.rs`:

```rust
#[test]
fn a_points_scene_tags_no_terminal_face() {
    // With terminals as points nothing of them is carved, so none of the three terminal tags
    // appears among the face tags of the mesh.
    let mesh = mesh_fixture(TerminalKind::Points, /* cutoff_um */ 0.0);
    for tag in ["A_terminal", "P_terminal", "V_terminal"] {
        assert_eq!(faces_tagged(&mesh, tag), 0, "{tag}");
    }
}

#[test]
fn a_points_scene_still_carves_the_walls_above_the_cutoff() {
    // Points change the terminals, not the vessels: the lateral walls are tagged as before.
    let mesh = mesh_fixture(TerminalKind::Points, /* cutoff_um */ 0.0);
    assert!(faces_tagged(&mesh, "vessel_wall") > 0);
}

#[test]
fn the_terminal_table_of_a_points_scene_carries_pressure_and_no_bead() {
    let report = report_fixture(TerminalKind::Points);
    assert!(report.rows.iter().all(|r| r.bead_radius_um.is_none()));
    assert!(report.rows.iter().all(|r| r.bead_area_mm2.is_none()));
    assert!(report.rows.iter().any(|r| r.pressure_pa.is_some()));
}

#[test]
fn a_point_terminal_outside_the_block_is_refused_without_clip() {
    // A point outside the block has no cell to live in, so bounds that lose one are refused in
    // points mode exactly as they are in beads mode.
    let err = mesh_outside(TerminalKind::Points, /* clip */ false).unwrap_err();
    assert!(err.to_string().contains("reach outside the bounds"), "{err}");
}
```

- [ ] **Step 2: Run them to watch them fail**

Run: `. deps/install/native-check/env.sh && cargo nextest run -p contracts -p mesh`
Expected: FAIL, `no variant TerminalKind`.

- [ ] **Step 3: Add the field and the mode**

`VesselSpec::validate` refuses `size.bead_um` with `TerminalKind::Points`, naming both in the
message. `Vessels::new` takes `Option<f64>`; with `None`, `Terminal::bead_r` is the terminal's own
radius and nothing is carved for it. `crates/vessels/src/domain.rs` chains the bead surfaces only
in beads mode, so the vessel level set holds the walls alone. `crates/mesh/src/lib.rs` skips
`bead_areas` in points mode, fills `pressure_pa` and `flow_um3_per_s` from the terminals, and
leaves the two bead fields `None`.

The clipping check stays as it is: a terminal whose point lies outside `bounds_um` is refused
unless `clip` is set, since in points mode the bead radius is zero and the check reduces to the
point itself.

- [ ] **Step 4: Report the mode in the log line**

The vessel summary of `crates/mesh/src/lib.rs` says how terminals are treated, so a run states
which mode produced it. In points mode the bead volume is zero and the "tissue the terminal beads
take" clause is left out rather than printed as 0.

- [ ] **Step 5: Run the tests to watch them pass**

Run: `. deps/install/native-check/env.sh && cargo nextest run`
Expected: PASS, with the whole suite green.

- [ ] **Step 6: Commit**

```bash
git add crates/contracts crates/vessels crates/mesher crates/mesh
git commit -m "feat(vessels): a terminal can be a point rather than a carved bead"
```

---

### Task 3: The trees and the terminals as their own files

**Files:**
- Modify: `crates/mesher/src/tetra.rs` (`VesselReport`, new `SegmentRow`)
- Modify: `crates/mesh/src/lib.rs` (filling the segments)
- Modify: `crates/slidesim/src/mesh_command.rs` (the two writers)
- Test: `crates/slidesim/tests/mesh3d.rs`

**Interfaces:**
- Consumes: `TerminalRow` of Task 2.
- Produces, in `crates/mesher/src/tetra.rs`:

```rust
/// One segment of one tree, for the vessel file a mesh writes beside itself. Not part of the
/// serialized quality, which would otherwise carry 120,012 rows for a set of 10000.
#[derive(Clone, Debug, PartialEq)]
pub struct SegmentRow {
    /// The letter of the tree, `B` among them.
    pub tree: String,
    /// The two ends of the segment, in um.
    pub a_um: [f64; 3],
    pub b_um: [f64; 3],
    /// The segment's radius in um.
    pub radius_um: f64,
    /// Whether the mesh carved this segment out, or the cutoff left it in place.
    pub meshed: bool,
}
```

  on `VesselReport` as `#[serde(skip)] pub segments: Vec<SegmentRow>`.

- [ ] **Step 1: Write the failing test** in `crates/slidesim/tests/mesh3d.rs`:

```rust
#[test]
fn mesh_writes_the_trees_and_the_terminals_of_a_vessels_scene() {
    let out = mesh_points_scene();
    let vtp = std::fs::read_to_string(out.join("vessels.vtp")).unwrap();
    let vtu = std::fs::read_to_string(out.join("terminals.vtu")).unwrap();
    let rows: Vec<serde_json::Value> =
        serde_json::from_str(&std::fs::read_to_string(out.join("terminals.json")).unwrap())
            .unwrap();
    // One line per segment of all four trees, one vertex cell per terminal of the table.
    assert!(vtp.contains("NumberOfLines=\"84\""), "{}", &vtp[..200]);
    assert!(vtu.contains(&format!("NumberOfCells=\"{}\"", rows.len())));
    // The arrays a viewer needs.
    for name in ["radius_um", "tree"] {
        assert!(vtp.contains(&format!("Name=\"{name}\"")), "{name} missing from vessels.vtp");
    }
    for name in ["tree", "radius_um", "pressure_Pa", "flow_um3_per_s"] {
        assert!(vtu.contains(&format!("Name=\"{name}\"")), "{name} missing from terminals.vtu");
    }
}
```

- [ ] **Step 2: Run it to watch it fail**

Run: `. deps/install/native-check/env.sh && cargo nextest run -p slidesim mesh_writes_the_trees`
Expected: FAIL, no such file `vessels.vtp`.

- [ ] **Step 3: Fill `VesselReport::segments` in `crates/mesh/src/lib.rs`**

One row per capsule of every tree, `meshed` true for the walls the mesh carved and false for the
ones the cutoff left in place, using the geometry's existing accessors for the capsules and their
tree.

- [ ] **Step 4: Write the two files in `crates/slidesim/src/mesh_command.rs`**

`terminals_vtu(rows: &[TerminalRow]) -> String` reuses `unstructured_grid` with one vertex cell
(VTK type 1) per row, no tags, and the cell arrays `tree` (0 for `A`, 1 for `P`, 2 for `V`),
`radius_um`, `pressure_Pa`, `flow_um3_per_s` and `unmeshed_branch`; an absent value is NaN, which
is what the tag arrays of that writer already use for "not this one".

`vessels_vtp(segments: &[SegmentRow]) -> String` writes a `PolyData` root with two points per
segment and one two-point line each in `<Lines>`, and the cell arrays `tree`, `radius_um` and
`meshed`. Two points per segment rather than a shared point set, because the trees are read as
segments and ParaView's `Tube` filter does not care.

Both are written unconditionally for a vessels mesh, beside `terminals.json`.

- [ ] **Step 5: Run the test to watch it pass**

Run: `. deps/install/native-check/env.sh && cargo nextest run -p slidesim`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add crates/mesher crates/mesh crates/slidesim
git commit -m "feat(mesh): the vessel trees and the terminals as files of their own"
```

---

### Task 4: A uniform scene for every tree set

**Files:**
- Modify: `testdata/studies/vessels/vessels_10.scene.json`
- Modify: `docs/contracts.md`, `docs/usage.md`, `docs/methods/meshing.md`
- Test: `crates/slidesim/tests/mesh3d.rs` (the existing vessels scene test)

**Interfaces:**
- Consumes: everything above.

- [ ] **Step 1: Point the scene at the uniform block**

`testdata/studies/vessels/vessels_10.scene.json` takes `"terminals": "points"`, the exact
`rectangle.ply` bounds `[[0, 0, 0], [100000, 100000, 20000]]`, a `radius_cutoff_um` above the
thickest vessel of the set (2883.4 um), and `wall_um` equal to `interior_um`, so the mesh is the
plain block. Drop `bead_um` and `clip`, which points mode has no use for.

- [ ] **Step 2: Run the existing CLI test to watch it still pass**

Run: `. deps/install/native-check/env.sh && cargo nextest run -p slidesim mesh3d`
Expected: PASS.

- [ ] **Step 3: Measure every set**

Mesh `Rectangle_quad_{10,100,1000,10000}` from `/home/mkoenig/git/slidesim-vessels` at
`wall_um` = `interior_um` of 3000, 2000, 1500 and 1500 um, and record for each the tetrahedron
count, the wall-clock time, the peak memory and the lumen volume the porosity field carries.
Expected: the counts depend on the element size alone, so the sets of 1000 and 10000 come out at
the same size as each other.

- [ ] **Step 4: Write the measurements and the mode into the documentation**

`docs/contracts.md` gains `mesh.terminals` beside `mesh.size`, and says that `bead_um` is refused
with `"points"`. `docs/usage.md` gains `vessels.vtp` and `terminals.vtu` in its output table, and
the new `terminals.json` fields. `docs/methods/meshing.md` gains the measured table of Step 3, the
reason points exist (the `49 N / f` law and the set-1000 percolation failure, both from the spec),
and the ParaView recipe: `Tube` on `vessels.vtp` by `radius_um`, `Glyph` on `terminals.vtu` by
`tree`, `Threshold` on `mesh.vtu` by `porosity` for the cut-out view.

- [ ] **Step 5: Run the whole suite and the linters**

Run: `. deps/install/native-check/env.sh && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo nextest run`
Expected: clean, all tests passing.

- [ ] **Step 6: Commit**

```bash
git add testdata docs
git commit -m "docs: the uniform tissue mesh and the files that carry the trees"
```
