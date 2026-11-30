//! The volume domain: the block with the vessel lumina removed, meshed by the mesher.

use std::path::PathBuf;

use contracts::{VesselSize, VesselSpec};
use mesher::generate_volume;
use vessels::{RawSegment, RawTerminal, TreeId, VesselTrees, Vessels};

/// Micrometres per millimetre. The files are in mm, the geometry is in um.
const MM: f64 = 1000.0;

/// A segment given in um, as the files would give it in mm.
fn segment(a: [f64; 3], b: [f64; 3], radius_um: f64) -> RawSegment {
    RawSegment {
        a: a.map(|x| x / MM),
        b: b.map(|x| x / MM),
        volume_l: 0.0,
        radius_mm: Some(radius_um / MM),
    }
}

/// A terminal given in um.
fn terminal(tree: TreeId, at: [f64; 3]) -> RawTerminal {
    RawTerminal {
        tree,
        at: at.map(|x| x / MM),
    }
}

/// Four trees of two segments each in a small block, the preterminal one the thinner: `A` and `P`
/// reaching in, `V` reaching out, `B` closed and with no terminal.
fn four_trees() -> VesselTrees {
    let tree =
        |a: [f64; 3], b: [f64; 3], c: [f64; 3]| vec![segment(a, b, 80.0), segment(b, c, 50.0)];
    VesselTrees {
        trees: vec![
            (
                TreeId::A,
                true,
                tree(
                    [100.0, 600.0, 150.0],
                    [300.0, 600.0, 150.0],
                    [500.0, 600.0, 150.0],
                ),
            ),
            (
                TreeId::P,
                true,
                tree(
                    [600.0, 100.0, 150.0],
                    [600.0, 300.0, 150.0],
                    [600.0, 450.0, 150.0],
                ),
            ),
            (
                TreeId::V,
                false,
                tree(
                    [1100.0, 600.0, 150.0],
                    [900.0, 600.0, 150.0],
                    [700.0, 600.0, 150.0],
                ),
            ),
            (
                TreeId::B,
                false,
                tree(
                    [600.0, 1100.0, 150.0],
                    [600.0, 900.0, 150.0],
                    [600.0, 780.0, 150.0],
                ),
            ),
        ],
        terminals: vec![
            terminal(TreeId::A, [500.0, 600.0, 150.0]),
            terminal(TreeId::P, [600.0, 450.0, 150.0]),
            terminal(TreeId::V, [700.0, 600.0, 150.0]),
            terminal(TreeId::B, [600.0, 780.0, 150.0]),
        ],
    }
}

/// The block the trees sit in, with the cutoff and the clip flag the test wants.
fn spec(upper_x: f64, radius_cutoff_um: f64, clip: bool) -> VesselSpec {
    VesselSpec {
        path: PathBuf::from("unused in these tests"),
        bounds_um: [[0.0, 0.0, 0.0], [upper_x, 1200.0, 300.0]],
        radius_cutoff_um,
        size: VesselSize {
            wall_um: 30.0,
            interior_um: 200.0,
        },
        clip,
    }
}

#[test]
fn the_domain_passes_the_mesher_checks() {
    let vessels = Vessels::new(&four_trees(), 0.0).unwrap();
    let spec = spec(1200.0, 0.0, false);
    let domain = vessels.domain(&spec).unwrap();

    // generate_volume itself refuses an untagged boundary face and a mesh of more than one piece.
    let (mesh, quality) = generate_volume(&domain, &mut |_| {}).unwrap();
    assert_eq!(quality.components, 1);
    assert!(!mesh.tetrahedra.is_empty());
    assert!(quality.min_dihedral_deg > 0.0);
}

#[test]
fn every_tag_is_present_and_its_dimension_is_right() {
    let vessels = Vessels::new(&four_trees(), 0.0).unwrap();
    let spec = spec(1200.0, 0.0, false);
    let domain = vessels.domain(&spec).unwrap();
    let (mesh, _) = generate_volume(&domain, &mut |_| {}).unwrap();

    let dim = |name: &str| mesh.tags.iter().find(|t| t.name == name).map(|t| t.dim);
    assert_eq!(dim("tissue"), Some(3));
    for name in [
        "A_terminal",
        "P_terminal",
        "V_terminal",
        "vessel_wall",
        "bile_wall",
        "block",
    ] {
        assert_eq!(dim(name), Some(2), "{name}");
    }

    // Every one of them carries faces: the three discs, both kinds of wall and the block.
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
        assert!(used.contains(&name), "{name} has no face, only {used:?}");
    }
    assert!(
        mesh.tetrahedron_tags
            .iter()
            .all(|&t| { mesh.tags[usize::from(t)].name == "tissue" })
    );
}

#[test]
fn a_cutoff_above_every_radius_leaves_discs_and_stubs() {
    let raw = four_trees();
    let vessels = Vessels::new(&raw, 1000.0).unwrap();

    // The three preterminal segments survive whatever the cutoff says; the rest go.
    assert_eq!(vessels.capsules().len(), 3);
    assert_eq!(vessels.dropped_below_cutoff(), 5);
    assert_eq!(vessels.discs().len(), 3);

    let spec = spec(1200.0, 1000.0, false);
    let (_, quality) = generate_volume(&vessels.domain(&spec).unwrap(), &mut |_| {}).unwrap();
    assert_eq!(quality.components, 1);
}

#[test]
fn bounds_that_exclude_a_terminal_are_refused() {
    let vessels = Vessels::new(&four_trees(), 0.0).unwrap();

    // The hepatic terminal sits at x = 700 um, outside a block that stops at 650.
    let error = (vessels.domain(&spec(650.0, 0.0, false)).err())
        .expect("bounds that leave a terminal outside should be refused");
    let message = format!("{error}");
    assert!(message.contains('1'), "{message}");
    assert!(message.contains("clip"), "{message}");

    let clipped = spec(650.0, 0.0, true);
    let (_, quality) = generate_volume(&vessels.domain(&clipped).unwrap(), &mut |_| {}).unwrap();
    assert_eq!(quality.components, 1);
}

#[test]
fn the_cutoff_is_the_identity_below_the_smallest_radius() {
    let raw = four_trees();
    let none = Vessels::new(&raw, 0.0).unwrap();
    let below = Vessels::new(&raw, 49.0).unwrap();
    assert_eq!(below.dropped_below_cutoff(), 0);

    let (a, _) = generate_volume(
        &none.domain(&spec(1200.0, 0.0, false)).unwrap(),
        &mut |_| {},
    )
    .unwrap();
    let (b, _) = generate_volume(
        &below.domain(&spec(1200.0, 49.0, false)).unwrap(),
        &mut |_| {},
    )
    .unwrap();
    assert_eq!(a.vertices, b.vertices);
    assert_eq!(a.tetrahedra, b.tetrahedra);
}

#[test]
fn the_mesh_is_deterministic() {
    let raw = four_trees();
    let spec = spec(1200.0, 0.0, false);
    let once = Vessels::new(&raw, 0.0).unwrap();
    let (a, _) = generate_volume(&once.domain(&spec).unwrap(), &mut |_| {}).unwrap();
    let twice = Vessels::new(&raw, 0.0).unwrap();
    let (b, _) = generate_volume(&twice.domain(&spec).unwrap(), &mut |_| {}).unwrap();

    assert_eq!(a.vertices, b.vertices);
    assert_eq!(a.tetrahedra, b.tetrahedra);
    assert_eq!(a.faces, b.faces);
    assert_eq!(a.face_tags, b.face_tags);
}

#[test]
fn a_wall_size_above_the_thinnest_vessel_is_refused() {
    let vessels = Vessels::new(&four_trees(), 0.0).unwrap();
    let mut spec = spec(1200.0, 0.0, false);
    // The thinnest vessel has a radius of 50 um, so a wall size of 45 um is above 0.8 r.
    spec.size.wall_um = 45.0;

    let error = (vessels.domain(&spec).err()).expect("too coarse a wall size should be refused");
    let message = format!("{error}");
    assert!(message.contains("thinnest"), "{message}");
}

#[test]
fn a_size_field_the_background_cannot_reach_is_refused() {
    let vessels = Vessels::new(&four_trees(), 0.0).unwrap();
    let mut spec = spec(1200.0, 0.0, false);
    spec.size.wall_um = 1.0;
    spec.size.interior_um = 2000.0;

    let error = (vessels.domain(&spec).err()).expect("too steep a grading should be refused");
    let message = format!("{error}");
    assert!(message.contains("64"), "{message}");
}

#[test]
fn a_cutoff_that_keeps_no_vessel_is_refused() {
    // Review Focus 4: a cutoff above every radius leaves nothing to cut the block with. The
    // domain must say so rather than hand the mesher an empty vessel set.
    let raw = VesselTrees {
        trees: vec![(
            TreeId::A,
            true,
            vec![segment([100.0, 100.0, 100.0], [500.0, 100.0, 100.0], 80.0)],
        )],
        terminals: Vec::new(),
    };
    let vessels = Vessels::new(&raw, 1000.0).unwrap();
    assert_eq!(vessels.capsules().len(), 0);

    let spec = spec(1200.0, 1000.0, false);
    let error = vessels
        .domain(&spec)
        .err()
        .expect("a vessel set with no capsule is refused");
    let text = format!("{error}");
    assert!(text.contains("cutoff") && text.contains("1000"), "{text}");
}
