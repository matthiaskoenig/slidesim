//! Tests of the `vessels` mesh source through `mesh_serial`: the synthetic set of
//! `vessels::fixture` written to a temporary directory, meshed through a scene exactly as
//! `slidesim mesh` would. The geometry itself is tested in `vessels`; what these tests prove is
//! the wiring, the tags the study refers to, and the vessel numbers in the quality report.
#![cfg(feature = "vessels")]

use std::f64::consts::PI;
use std::path::{Path, PathBuf};

use contracts::{LengthUnit, MeshSource, SCENE_VERSION, Scene, Units, VesselSize, VesselSpec};
use mesh::mesh_serial;
use mesher::{GeneratedMesh, MeshQuality};
use petsc::Petsc;
use vessels::fixture::{FixtureSchema, write_fixture};

/// A temporary directory of its own, holding the `graphs/` of a one-segment-per-tree fixture.
struct Set(PathBuf);

impl Set {
    fn new(name: &str) -> Set {
        let dir =
            std::env::temp_dir().join(format!("slidesim-vessels-{name}-{}", std::process::id()));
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
        assert_eq!(row.bead_radius_um, 500.0, "{row:?}");
        // No other lumen is left to swallow the bead, so the faces of the whole sphere are
        // there; a mesh of flat faces inscribed in it falls a little short of its area.
        let sphere = 4.0 * PI * row.bead_radius_um * row.bead_radius_um / 1e6;
        assert!(
            row.bead_area_mm2 > 0.5 * sphere && row.bead_area_mm2 < 1.01 * sphere,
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
        assert_eq!(row.bead_radius_um, row.radius_um, "{row:?}");
        let hemisphere = 2.0 * PI * row.bead_radius_um * row.bead_radius_um / 1e6;
        let ratio = row.bead_area_mm2 / hemisphere;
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
