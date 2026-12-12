//! Tests of the `vessels` mesh source through `mesh_serial`: the synthetic set of
//! `vessels::fixture` written to a temporary directory, meshed through a scene exactly as
//! `voxstrata mesh` would. The geometry itself is tested in `vessels`; what these tests prove is
//! the wiring, the tags the study refers to, and the vessel numbers in the quality report.
#![cfg(feature = "vessels")]

use std::f64::consts::PI;
use std::path::{Path, PathBuf};

use contracts::{
    LengthUnit, MeshSource, SCENE_VERSION, Scene, TerminalKind, Units, VesselSize, VesselSpec,
};
use mesh::mesh_serial;
use mesher::{GeneratedMesh, MeshQuality};
use petsc::Petsc;
use vessels::fixture::{FixtureSchema, write_fixture};

/// A temporary directory of its own, holding the `graphs/` of a one-segment-per-tree fixture.
struct Set(PathBuf);

impl Set {
    fn new(name: &str) -> Set {
        let dir =
            std::env::temp_dir().join(format!("voxstrata-vessels-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        write_fixture(&dir, 1, FixtureSchema::Regenerated).unwrap();
        Set(dir)
    }
}

impl Drop for Set {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A scene of `dimension` over the block the fixture trees fit in. The four hubs are 100 mm
/// apart on x and the terminals reach to (310, 20, 3) mm, so the block is long and flat.
fn scene(path: &Path, dimension: u8) -> Scene {
    Scene {
        version: SCENE_VERSION.to_string(),
        dimension,
        units: Units {
            length: LengthUnit::Um,
        },
        mesh: MeshSource::Vessels(VesselSpec {
            path: path.to_path_buf(),
            bounds_um: [[-5000.0, -5000.0, -5000.0], [315000.0, 25000.0, 8000.0]],
            radius_cutoff_um: 0.0,
            terminals: TerminalKind::Beads,
            size: VesselSize {
                wall_um: 400.0,
                interior_um: 5000.0,
                bead_um: Some(500.0),
            },
            clip: false,
        }),
        maps: Vec::new(),
        slide: None,
    }
}

#[test]
fn mesh_serial_meshes_a_vessels_scene() {
    let p = Petsc::init(&[]).unwrap();
    let set = Set::new("mesh");
    let (generated, quality) = mesh_serial(&p, &scene(&set.0, 3), &mut |_| {}).unwrap();

    let (GeneratedMesh::Tetrahedra(mesh), MeshQuality::Tetrahedra(quality)) = (generated, quality)
    else {
        panic!("a vessels scene is a tetrahedral mesh");
    };
    assert_eq!(quality.components, 1);
    assert!(!mesh.tetrahedra.is_empty());

    // Every tag of the domain carries faces: the study refers to all of them by name.
    let used: Vec<&str> = (mesh.tags.iter().enumerate())
        .filter(|(i, _)| mesh.face_tags.contains(&(*i as u16)))
        .map(|(_, tag)| tag.name.as_str())
        .collect();
    for name in [
        "A_terminal",
        "P_terminal",
        "V_terminal",
        "vessel_wall",
        "bile_wall",
        "block",
    ] {
        assert!(used.contains(&name), "{name} carries no face, of {used:?}");
    }

    // The vessel numbers of the report. One segment per tree, none below a cutoff of 0, and the
    // four terminals of the fixture are far enough apart that none is swallowed by its vessel.
    let report = quality.vessels.expect("the vessel report");
    assert_eq!(report.below_cutoff, 0);
    assert_eq!(report.unreachable, 0);
    assert_eq!(report.unmeshed_mm3, 0.0);
    // One terminal per tree, none on a dropped branch at a cutoff of 0, none swallowed, none
    // reaching outside the block and none sharing a point with another tree's. The biliary tree
    // is closed and has no line of its own.
    let terminals: Vec<(&str, usize, usize, usize, usize, usize)> = report
        .terminals
        .iter()
        .map(|t| {
            (
                t.tree.as_str(),
                t.listed,
                t.unmeshed_branch,
                t.swallowed,
                t.clipped,
                t.coincident,
            )
        })
        .collect();
    assert_eq!(
        terminals,
        [
            ("A", 1, 0, 0, 0, 0),
            ("P", 1, 0, 0, 0, 0),
            ("V", 1, 0, 0, 0, 0)
        ]
    );
    assert!(
        report.union_mm3 > 0.0 && report.union_mm3.is_finite(),
        "{}",
        report.union_mm3
    );
}

/// A radius cutoff above every vessel of the fixture: no wall is meshed, and every terminal the
/// table lists still has its bead. The report counts each of them on a branch the cutoff
/// dropped, and the terminal table holds a row per terminal whose disc area is that of the
/// vessel it ends and whose bead carries faces of its own.
#[test]
fn a_cutoff_above_every_vessel_keeps_the_terminal_table() {
    let p = Petsc::init(&[]).unwrap();
    let set = Set::new("table");
    let mut scene = scene(&set.0, 3);
    let MeshSource::Vessels(spec) = &mut scene.mesh else {
        panic!("a vessels scene");
    };
    spec.radius_cutoff_um = 1e6;
    let (_, quality) = mesh_serial(&p, &scene, &mut |_| {}).unwrap();
    let MeshQuality::Tetrahedra(quality) = quality else {
        panic!("a vessels scene is a tetrahedral mesh");
    };
    let report = quality.vessels.expect("the vessel report");
    // Each tree lists one terminal, each on a branch the cutoff dropped, none swallowed, and
    // each carrying a face of its own: three boundary conditions the run has.
    let counted: Vec<(&str, usize, usize, usize, usize)> = (report.terminals.iter())
        .map(|t| {
            (
                t.tree.as_str(),
                t.listed,
                t.unmeshed_branch,
                t.swallowed,
                t.with_face,
            )
        })
        .collect();
    assert_eq!(
        counted,
        [("A", 1, 1, 0, 1), ("P", 1, 1, 0, 1), ("V", 1, 1, 0, 1)]
    );

    let trees: Vec<&str> = report.rows.iter().map(|r| r.tree.as_str()).collect();
    assert_eq!(trees, ["A", "P", "V"]);
    for row in &report.rows {
        assert!(row.unmeshed_branch, "{row:?}");
        let disc = PI * row.radius_um * row.radius_um / 1e6;
        assert!((row.disc_area_mm2 - disc).abs() < 1e-12 * disc, "{row:?}");
        let bead_radius_um = row.bead_radius_um.expect("a carved bead");
        let bead_area_mm2 = row.bead_area_mm2.expect("the area of a carved bead");
        assert_eq!(bead_radius_um, 500.0, "{row:?}");
        // No other lumen is left to swallow the bead, so the faces of the whole sphere are
        // there; a mesh of flat faces inscribed in it falls a little short of its area.
        let sphere = 4.0 * PI * bead_radius_um * bead_radius_um / 1e6;
        assert!(
            bead_area_mm2 > 0.5 * sphere && bead_area_mm2 < 1.01 * sphere,
            "{row:?} against a sphere of {sphere} mm^2"
        );
    }
}

#[test]
fn a_vessels_scene_of_dimension_2_is_refused_by_mesh_serial() {
    let p = Petsc::init(&[]).unwrap();
    let set = Set::new("dim2");
    let Err(e) = mesh_serial(&p, &scene(&set.0, 2), &mut |_| {}) else {
        panic!("a 2D vessels scene is refused");
    };
    let text = e.to_string();
    assert!(
        text.contains("vessel") && text.contains("3D") && text.contains("dimension 2"),
        "{text}"
    );
}

/// A terminal on a meshed branch carries the faces of its own sphere and no more. The fixture
/// gives every bead the radius of its vessel, so the bead is that vessel's end cap and the
/// surface it exposes to the tissue is a hemisphere: a bead that also took the ring of wall
/// behind it would report half as much area again, and the terminal pressure of the study would
/// land on the vessel wall, which the design forbids.
#[test]
fn a_bead_on_a_meshed_branch_takes_no_sleeve_of_its_wall() {
    let p = Petsc::init(&[]).unwrap();
    let set = Set::new("sleeve");
    let (_, quality) = mesh_serial(&p, &scene(&set.0, 3), &mut |_| {}).unwrap();
    let MeshQuality::Tetrahedra(quality) = quality else {
        panic!("a vessels scene is a tetrahedral mesh");
    };
    let report = quality.vessels.expect("the vessel report");
    assert_eq!(report.rows.len(), 3);
    for row in &report.rows {
        let bead_radius_um = row.bead_radius_um.expect("a carved bead");
        assert_eq!(bead_radius_um, row.radius_um, "{row:?}");
        let hemisphere = 2.0 * PI * bead_radius_um * bead_radius_um / 1e6;
        let ratio = row.bead_area_mm2.expect("the area of a carved bead") / hemisphere;
        // The band of faces across the circle where the sphere leaves its vessel is a whole
        // element wide, and the fixture's elements are half the bead's radius, so the split of
        // that band moves the area by a tenth either way: measured at 1.11 here. What the bound
        // catches is the sleeve, which took a whole element of wall and measured 1.56.
        assert!(
            (0.8..1.2).contains(&ratio),
            "{row:?} is {ratio:.3} of the hemisphere {hemisphere:.4} mm^2 it should carry"
        );
    }
}

/// The same scene with its terminals as points: nothing of them is carved, so the mesh carries no
/// terminal face and the table holds no bead.
fn points_scene(path: &Path) -> Scene {
    let mut scene = scene(path, 3);
    let MeshSource::Vessels(spec) = &mut scene.mesh else {
        panic!("a vessels scene");
    };
    spec.terminals = TerminalKind::Points;
    spec.size.bead_um = None;
    scene
}

/// The names of the tags that carry at least one face of `mesh`.
fn tags_with_faces(mesh: &mesher::TetMesh) -> Vec<&str> {
    (mesh.tags.iter().enumerate())
        .filter(|(i, _)| mesh.face_tags.contains(&(*i as u16)))
        .map(|(_, tag)| tag.name.as_str())
        .collect()
}

#[test]
fn a_points_scene_tags_no_terminal_face_and_still_carves_its_walls() {
    let p = Petsc::init(&[]).unwrap();
    let set = Set::new("points");
    let mut lines: Vec<String> = Vec::new();
    let (generated, quality) = mesh_serial(&p, &points_scene(&set.0), &mut |line| {
        lines.push(line.to_string())
    })
    .unwrap();
    // A point terminal carries no face by design, so the run must not report it as a tree whose
    // boundary condition is missing.
    let terminals: Vec<&String> = (lines.iter())
        .filter(|line| line.starts_with("vessels: tree "))
        .collect();
    assert!(
        !terminals.iter().any(|line| line.contains("no boundary")),
        "{terminals:?}"
    );
    assert!(
        terminals.iter().any(|line| line.contains("a point")),
        "{terminals:?}"
    );
    let (GeneratedMesh::Tetrahedra(mesh), MeshQuality::Tetrahedra(quality)) = (generated, quality)
    else {
        panic!("a vessels scene is a tetrahedral mesh");
    };
    let used = tags_with_faces(&mesh);
    for name in ["A_terminal", "P_terminal", "V_terminal"] {
        assert!(
            !used.contains(&name),
            "{name} carries a face of a points mesh"
        );
    }
    for name in ["vessel_wall", "bile_wall", "block"] {
        assert!(used.contains(&name), "{name} carries no face, of {used:?}");
    }
    let report = quality.vessels.expect("the vessel report");
    assert_eq!(report.beads_mm3, 0.0);
    assert!(report.rows.iter().all(|r| r.bead_radius_um.is_none()));
    assert!(report.rows.iter().all(|r| r.bead_area_mm2.is_none()));
    // The fixture states a pressure for its inflow trees and a flow for every terminal.
    assert!(report.rows.iter().any(|r| r.pressure_pa.is_some()));
    assert!(report.rows.iter().all(|r| r.flow_um3_per_s.is_some()));
}

#[test]
fn a_points_scene_above_every_cutoff_is_the_plain_block() {
    // Nothing is carved at all, so there is no vessel level set to cut with and the mesh is the
    // block: only its own six sides carry faces, and the terminal table is still there.
    let p = Petsc::init(&[]).unwrap();
    let set = Set::new("points-block");
    let mut scene = points_scene(&set.0);
    let MeshSource::Vessels(spec) = &mut scene.mesh else {
        panic!("a vessels scene");
    };
    spec.radius_cutoff_um = 1e6;
    spec.size.wall_um = 5000.0;
    spec.size.interior_um = 5000.0;
    let (generated, quality) = mesh_serial(&p, &scene, &mut |_| {}).unwrap();
    let (GeneratedMesh::Tetrahedra(mesh), MeshQuality::Tetrahedra(quality)) = (generated, quality)
    else {
        panic!("a vessels scene is a tetrahedral mesh");
    };
    assert_eq!(tags_with_faces(&mesh), ["block"]);
    assert_eq!(quality.components, 1);
    let report = quality.vessels.expect("the vessel report");
    assert_eq!(report.union_mm3, 0.0);
    assert_eq!(report.rows.len(), 3);
    assert!(report.unmeshed_mm3 > 0.0);
}

#[test]
fn a_point_terminal_outside_the_block_is_refused_without_clip() {
    // A point outside the block has no cell to live in, so bounds that lose one are refused in
    // points mode exactly as they are in beads mode.
    let p = Petsc::init(&[]).unwrap();
    let set = Set::new("points-outside");
    let mut scene = points_scene(&set.0);
    let MeshSource::Vessels(spec) = &mut scene.mesh else {
        panic!("a vessels scene");
    };
    // The fixture puts the terminals of A, P and V at x = 10, 110 and 210 mm (the fourth, at
    // 310 mm, is the biliary tree's and is no terminal of the tissue): a block short of 210 mm
    // loses one.
    spec.bounds_um = [[-5000.0, -5000.0, -5000.0], [205000.0, 25000.0, 8000.0]];
    let error = mesh_serial(&p, &scene, &mut |_| {})
        .unwrap_err()
        .to_string();
    assert!(error.contains("reach outside the bounds"), "{error}");
}

#[test]
fn a_points_scene_says_which_terminals_sit_in_a_carved_lumen() {
    // The probe that asks whether a bead is swallowed asks something else of a point: the point
    // is an end of the vessel it terminates, so a terminal whose branch the mesh carved sits in
    // the void and has no tissue cell to be a source in. That is worth reporting, but not as a
    // bead swallowed by another lumen: with points it would read as a fault on every terminal.
    let p = Petsc::init(&[]).unwrap();
    let set = Set::new("points-in-lumen");
    let mut lines: Vec<String> = Vec::new();
    let (_, quality) = mesh_serial(&p, &points_scene(&set.0), &mut |line| {
        lines.push(line.to_string())
    })
    .unwrap();
    let MeshQuality::Tetrahedra(quality) = quality else {
        panic!("a vessels scene is a tetrahedral mesh");
    };
    let report = quality.vessels.expect("the vessel report");
    // The scene carves the walls, so every terminal of the fixture is in one.
    assert!(
        report.terminals.iter().all(|tree| tree.swallowed > 0),
        "{:?}",
        report.terminals
    );
    // The line before the mesher, which counts what each tree's terminals are up against. The
    // line after it says what the mesh holds and is checked elsewhere.
    let listed: Vec<&String> = (lines.iter())
        .filter(|line| line.contains("of them on a branch the cutoff dropped"))
        .collect();
    assert_eq!(listed.len(), 3, "{lines:?}");
    assert!(
        !listed.iter().any(|line| line.contains("swallowed")),
        "{listed:?}"
    );
    assert!(
        listed
            .iter()
            .all(|line| line.contains("inside a carved lumen")),
        "{listed:?}"
    );
}

#[test]
fn a_terminal_the_block_cuts_away_is_marked_in_the_table() {
    // With `clip` the mesh is made all the same, and a terminal outside the block is then a row
    // of the table like any other. A study placing a source at every row would put one outside
    // the domain, so the row must say which side of the block it is on.
    let p = Petsc::init(&[]).unwrap();
    let set = Set::new("points-clipped");
    let mut scene = points_scene(&set.0);
    let MeshSource::Vessels(spec) = &mut scene.mesh else {
        panic!("a vessels scene");
    };
    // The terminals of A, P and V sit at x = 10, 110 and 210 mm; this block loses the last.
    spec.bounds_um = [[-5000.0, -5000.0, -5000.0], [205000.0, 25000.0, 8000.0]];
    spec.clip = true;
    let (_, quality) = mesh_serial(&p, &scene, &mut |_| {}).unwrap();
    let MeshQuality::Tetrahedra(quality) = quality else {
        panic!("a vessels scene is a tetrahedral mesh");
    };
    let report = quality.vessels.expect("the vessel report");
    let outside: Vec<&mesher::TerminalRow> =
        report.rows.iter().filter(|row| !row.inside_block).collect();
    assert_eq!(outside.len(), 1, "{:?}", report.rows);
    assert_eq!(outside[0].tree, "V");
    let clipped: usize = report.terminals.iter().map(|tree| tree.clipped).sum();
    assert_eq!(clipped, outside.len());
}

#[test]
fn a_carved_wall_carries_the_pressure_of_the_nodes_it_runs_between() {
    // The mesh no longer holds the trees, so the file beside it is where the pressure gradient
    // down a tree can be seen at all. The fixture states a pressure for its inflow trees only.
    let p = Petsc::init(&[]).unwrap();
    let set = Set::new("points-segments");
    let (_, quality) = mesh_serial(&p, &points_scene(&set.0), &mut |_| {}).unwrap();
    let MeshQuality::Tetrahedra(quality) = quality else {
        panic!("a vessels scene is a tetrahedral mesh");
    };
    let report = quality.vessels.expect("the vessel report");
    assert!(
        report.segments.iter().any(|segment| segment.meshed),
        "no segment of a scene that carves its walls is reported as meshed"
    );
    for tree in ["A", "P"] {
        let of_tree: Vec<&mesher::SegmentRow> = (report.segments.iter())
            .filter(|segment| segment.tree == tree)
            .collect();
        assert!(!of_tree.is_empty(), "no segment of tree {tree}");
        assert!(
            (of_tree.iter()).all(|segment| segment
                .pressure_pa
                .iter()
                .all(|p| p.is_some_and(f64::is_finite))),
            "tree {tree}: {of_tree:?}"
        );
    }
    let venous: Vec<&mesher::SegmentRow> = (report.segments.iter())
        .filter(|segment| segment.tree == "V")
        .collect();
    assert!(!venous.is_empty());
    assert!(
        (venous.iter()).all(|segment| segment.pressure_pa.iter().all(Option::is_none)),
        "{venous:?}"
    );
}

/// The closest beads of two trees of the fixture, and the gap between their surfaces in um.
fn closest_gap(dir: &Path, bead_um: f64) -> f64 {
    let set = vessels::VesselTrees::load(dir).unwrap();
    let trees = vessels::Vessels::new(&set, PRUNE_ALL_UM, Some(bead_um)).unwrap();
    let terminals = trees.terminals();
    let mut gap = f64::INFINITY;
    for (i, a) in terminals.iter().enumerate() {
        for b in &terminals[i + 1..] {
            if a.tree != b.tree {
                let distance = (0..3)
                    .map(|k| (a.at[k] - b.at[k]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                gap = gap.min(distance - a.bead_r - b.bead_r);
            }
        }
    }
    gap
}

/// A radius cutoff above every radius of the fixture, which leaves the beads as the only walls
/// of the mesh and so frees `wall_um` from the thinnest vessel.
const PRUNE_ALL_UM: f64 = 1000.0;

/// A beads scene over a block wide enough for a bead of 40 mm, with every vessel pruned.
fn bead_scene(path: &Path, bead_um: f64, wall_um: f64) -> Scene {
    let mut scene = scene(path, 3);
    let MeshSource::Vessels(spec) = &mut scene.mesh else {
        panic!("a vessels scene");
    };
    spec.bounds_um = [[-50000.0, -50000.0, -50000.0], [365000.0, 75000.0, 55000.0]];
    spec.radius_cutoff_um = PRUNE_ALL_UM;
    spec.size = VesselSize {
        wall_um,
        interior_um: 30000.0,
        bead_um: Some(bead_um),
    };
    scene
}

#[test]
fn a_beads_scene_names_the_closest_beads_of_two_trees() {
    // `bead_um` decides how close two trees come to each other. Beads which nearly touch carry
    // the whole pressure difference of their trees over a fraction of the wall size: the mesh
    // fills the gap with elements far below the size field, and the flow takes that path around
    // the tissue instead of through it. The mesher names the pair, and where the gap is under
    // the wall size it names the `bead_um` which would open it.
    let p = Petsc::init(&[]).unwrap();
    let set = Set::new("closest-beads");
    let line_of = |scene: &Scene| -> String {
        let mut lines: Vec<String> = Vec::new();
        mesh_serial(&p, scene, &mut |line| lines.push(line.to_string())).unwrap();
        let named: Vec<&String> = (lines.iter())
            .filter(|line| line.contains("the closest beads of two trees"))
            .collect();
        assert_eq!(named.len(), 1, "{lines:?}");
        named[0].clone()
    };

    // The hubs of the fixture stand 100 mm apart: beads of 5 mm leave far more than the wall
    // size between the trees, and the line says where they are without an aside about `bead_um`.
    assert!(
        closest_gap(&set.0, 5000.0) > 4000.0,
        "the fixture is not wide"
    );
    let line = line_of(&bead_scene(&set.0, 5000.0, 4000.0));
    assert!(line.contains("their surfaces"), "{line}");
    assert!(!line.contains("under the wall size"), "{line}");

    // Beads of 40 mm leave 20 mm between two trees, under the 30 mm the size field asks for
    // there: the line names the gap as the short cut it is, with the bead which would open it.
    let (bead, wall) = (40000.0, 30000.0);
    let gap = closest_gap(&set.0, bead);
    assert!(gap > 0.0 && gap < wall, "the tight scene leaves {gap} um");
    let line = line_of(&bead_scene(&set.0, bead, wall));
    assert!(line.contains("under the wall size"), "{line}");
    assert!(line.contains("a bead_um of at most"), "{line}");

    // Beads of 51 mm at hubs 100 mm apart overlap: there is no gap to measure, and the line
    // says so rather than reporting a negative one.
    let bead = 51000.0;
    assert!(closest_gap(&set.0, bead) < 0.0, "the beads do not overlap");
    let line = line_of(&bead_scene(&set.0, bead, wall));
    assert!(line.contains("their surfaces overlapping by"), "{line}");
    assert!(line.contains("a bead_um of at most"), "{line}");
}
