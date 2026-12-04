//! The volume domain: the block with the vessel lumina removed, meshed by the mesher.

use std::collections::HashMap;
use std::path::PathBuf;

use contracts::{TerminalKind, VesselSize, VesselSpec};
use mesher::generate_volume;
use vessels::{CREASE_OVER_SIZE, RawSegment, RawTerminal, RawTree, TreeId, VesselTrees, Vessels};

/// Micrometres per millimetre. The files are in mm, the geometry is in um.
const MM: f64 = 1000.0;

/// The bead radius of these fixtures in um, above the 50 um of their preterminal segments, so
/// that every terminal is meshed at this radius whatever the cutoff does to its branch.
const BEAD: f64 = 60.0;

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
        row: 0,
        at: at.map(|x| x / MM),
        pressure_pa: None,
        flow_um3_per_s: None,
        pressure_flow_um3_per_s: None,
    }
}

/// Four trees of two segments each in a small block, the preterminal one the thinner: `A` and `P`
/// reaching in, `V` reaching out, `B` closed and with no terminal.
fn four_trees() -> VesselTrees {
    let tree =
        |a: [f64; 3], b: [f64; 3], c: [f64; 3]| vec![segment(a, b, 80.0), segment(b, c, 50.0)];
    VesselTrees {
        trees: vec![
            RawTree {
                id: TreeId::A,
                is_inflow: true,
                root: None,
                segments: tree(
                    [100.0, 600.0, 150.0],
                    [300.0, 600.0, 150.0],
                    [500.0, 600.0, 150.0],
                ),
            },
            RawTree {
                id: TreeId::P,
                is_inflow: true,
                root: None,
                segments: tree(
                    [600.0, 100.0, 150.0],
                    [600.0, 300.0, 150.0],
                    [600.0, 450.0, 150.0],
                ),
            },
            RawTree {
                id: TreeId::V,
                is_inflow: false,
                root: None,
                segments: tree(
                    [1100.0, 600.0, 150.0],
                    [900.0, 600.0, 150.0],
                    [700.0, 600.0, 150.0],
                ),
            },
            RawTree {
                id: TreeId::B,
                is_inflow: false,
                root: None,
                segments: tree(
                    [600.0, 1100.0, 150.0],
                    [600.0, 900.0, 150.0],
                    [600.0, 780.0, 150.0],
                ),
            },
        ],
        terminals: vec![
            terminal(TreeId::A, [500.0, 600.0, 150.0]),
            terminal(TreeId::P, [600.0, 450.0, 150.0]),
            terminal(TreeId::V, [700.0, 600.0, 150.0]),
            terminal(TreeId::B, [600.0, 780.0, 150.0]),
        ],
        node_pressures_pa: HashMap::new(),
    }
}

/// The block the trees sit in, with the cutoff and the clip flag the test wants.
fn spec(upper_x: f64, radius_cutoff_um: f64, clip: bool) -> VesselSpec {
    VesselSpec {
        path: PathBuf::from("unused in these tests"),
        bounds_um: [[0.0, 0.0, 0.0], [upper_x, 1200.0, 300.0]],
        radius_cutoff_um,
        terminals: TerminalKind::Beads,
        size: VesselSize {
            wall_um: 30.0,
            interior_um: 200.0,
            bead_um: Some(BEAD),
        },
        clip,
    }
}

#[test]
fn the_domain_passes_the_mesher_checks() {
    let vessels = Vessels::new(&four_trees(), 0.0, Some(BEAD)).unwrap();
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
    let vessels = Vessels::new(&four_trees(), 0.0, Some(BEAD)).unwrap();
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
fn a_wall_takes_a_crease_allowance_of_more_than_one_element() {
    // A crease displaces Mmg's cut by more than one element: measured at 1.04, 1.08 and 1.15 of
    // the element size on set 10 against an allowance of exactly one, each of them a boundary
    // face the tagging then had to refuse. The allowance is CREASE_OVER_SIZE elements.
    let vessels = Vessels::new(&four_trees(), 0.0, Some(BEAD)).unwrap();
    let spec = spec(1200.0, 0.0, false);
    let domain = vessels.domain(&spec).unwrap();

    // The walls of the fixture, of radius 80 and 50 um: wall sizes 40 and 30 um at wall_um 30,
    // so crease allowances of 60 and 45 um, both above their chord tolerances of 10 and 9.
    let wall_tags = [4u16, 5];
    let mut creases: Vec<f64> = (domain.level_sets[1].surfaces.iter())
        .filter(|s| wall_tags.contains(&s.tag))
        .map(|s| s.crease_tol)
        .collect();
    creases.sort_by(f64::total_cmp);
    creases.dedup();
    assert_eq!(creases, [45.0, 60.0]);
    assert_eq!(CREASE_OVER_SIZE, 1.5);
}

#[test]
fn a_cutoff_above_the_preterminal_segments_keeps_the_terminals() {
    let raw = four_trees();
    let vessels = Vessels::new(&raw, 60.0, Some(BEAD)).unwrap();

    // Each tree is two segments, the preterminal one 50 um and the one behind it 80. The cutoff
    // prunes the thin end of all four, and every terminal stays where the table puts it.
    assert_eq!(vessels.walls().len(), 4);
    assert_eq!(vessels.dropped_below_cutoff(), 4);
    assert_eq!(vessels.unreachable(), 0);
    assert_eq!(vessels.terminals().len(), 3);
    for terminal in vessels.terminals() {
        assert!((terminal.r - 50.0).abs() < 1e-9, "{terminal:?}");
        assert!((terminal.bead_r - BEAD).abs() < 1e-9, "{terminal:?}");
        assert!(terminal.unmeshed_branch, "{terminal:?}");
    }
    assert_eq!(vessels.terminals()[0].at, [500.0, 600.0, 150.0]);

    let spec = spec(1200.0, 1000.0, false);
    let (_, quality) = generate_volume(&vessels.domain(&spec).unwrap(), &mut |_| {}).unwrap();
    assert_eq!(quality.components, 1);
}

#[test]
fn a_cutoff_above_every_radius_keeps_the_terminal_beads() {
    // The cutoff takes every wall of every tree, and the trees still exchange: their terminals
    // are beads of their own, which is what makes the element budget independent of them.
    let vessels = Vessels::new(&four_trees(), 1000.0, Some(BEAD)).unwrap();
    assert_eq!(vessels.walls().len(), 0);
    assert_eq!(vessels.terminals().len(), 3);

    let spec = spec(1200.0, 1000.0, false);
    let (mesh, quality) = generate_volume(&vessels.domain(&spec).unwrap(), &mut |_| {}).unwrap();
    assert_eq!(quality.components, 1);
    for tag in ["A_terminal", "P_terminal", "V_terminal"] {
        let index = (mesh.tags.iter().position(|t| t.name == tag)).expect(tag) as u16;
        assert!(mesh.face_tags.contains(&index), "{tag} carries no face");
    }
}

#[test]
fn the_element_floor_is_the_bead_and_not_the_thinnest_vessel() {
    // At a cutoff of 60 um the 50 um preterminal segments are gone, so the thinnest surface left
    // is the 60 um bead and a wall size of 48 um, which is 0.8 of it, is allowed. The same wall
    // size at a cutoff of 0 is refused by the 50 um vessels which are still meshed.
    let raw = four_trees();
    let mut coarse = spec(1200.0, 60.0, false);
    coarse.size.wall_um = 48.0;
    let pruned = Vessels::new(&raw, 60.0, Some(BEAD)).unwrap();
    let (_, quality) = generate_volume(&pruned.domain(&coarse).unwrap(), &mut |_| {}).unwrap();
    assert_eq!(quality.components, 1);

    let whole = Vessels::new(&raw, 0.0, Some(BEAD)).unwrap();
    let mut fine = spec(1200.0, 0.0, false);
    fine.size.wall_um = 48.0;
    let error = (whole.domain(&fine).err()).expect("48 um is above 0.8 of the 50 um vessels");
    assert!(format!("{error}").contains("thinnest"), "{error}");
}

#[test]
fn a_bead_is_a_sphere_with_a_chord_tolerance() {
    let vessels = Vessels::new(&four_trees(), 0.0, Some(BEAD)).unwrap();
    let spec = spec(1200.0, 0.0, false);
    let domain = vessels.domain(&spec).unwrap();

    // The beads are 60 um at a wall size of 30, so a chord tolerance of (2 * 30)^2 / (8 * 60)
    // and a crease allowance of 1.5 elements, which is what a wall of that size takes too.
    let terminal_tags = [1u16, 2, 3];
    let beads: Vec<(f64, f64)> = (domain.level_sets[1].surfaces.iter())
        .filter(|s| terminal_tags.contains(&s.tag))
        .map(|s| (s.tol, s.crease_tol))
        .collect();
    assert_eq!(beads.len(), 3);
    for (tol, crease_tol) in beads {
        assert!((tol - 60.0 * 60.0 / 480.0).abs() < 1e-12, "{tol}");
        assert!((crease_tol - 45.0).abs() < 1e-12, "{crease_tol}");
    }
}

#[test]
fn a_bead_no_wider_than_its_vessel_still_carries_its_faces() {
    // The degenerate case: a bead radius at the preterminal radius makes the bead exactly that
    // vessel's own end cap, so the two surfaces coincide. The bead is tagged before the walls
    // for this reason; tagged after, the wall would take every face of the cap and the terminal
    // would lose its boundary condition without a word.
    let vessels = Vessels::new(&four_trees(), 0.0, Some(50.0)).unwrap();
    let spec = spec(1200.0, 0.0, false);
    let (mesh, quality) = generate_volume(&vessels.domain(&spec).unwrap(), &mut |_| {}).unwrap();

    assert_eq!(quality.components, 1);
    for terminal in vessels.terminals() {
        assert!((terminal.bead_r - 50.0).abs() < 1e-9, "{terminal:?}");
    }
    for tag in ["A_terminal", "P_terminal", "V_terminal", "vessel_wall"] {
        let index = (mesh.tags.iter().position(|t| t.name == tag)).expect(tag) as u16;
        assert!(mesh.face_tags.contains(&index), "{tag} carries no face");
    }
}

#[test]
fn bounds_that_exclude_a_terminal_are_refused() {
    let vessels = Vessels::new(&four_trees(), 0.0, Some(BEAD)).unwrap();

    // The hepatic terminal sits at x = 700 um, so its 60 um bead reaches to 760, outside a
    // block that stops at 670; the portal bead reaches to 660 and stays inside.
    let error = (vessels.domain(&spec(670.0, 0.0, false)).err())
        .expect("bounds that leave a terminal outside should be refused");
    let message = format!("{error}");
    assert!(message.contains('1'), "{message}");
    assert!(message.contains("clip"), "{message}");

    let clipped = spec(670.0, 0.0, true);
    let (_, quality) = generate_volume(&vessels.domain(&clipped).unwrap(), &mut |_| {}).unwrap();
    assert_eq!(quality.components, 1);
}

#[test]
fn the_cutoff_is_the_identity_below_the_smallest_radius() {
    let raw = four_trees();
    let none = Vessels::new(&raw, 0.0, Some(BEAD)).unwrap();
    let below = Vessels::new(&raw, 49.0, Some(BEAD)).unwrap();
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
    let once = Vessels::new(&raw, 0.0, Some(BEAD)).unwrap();
    let (a, _) = generate_volume(&once.domain(&spec).unwrap(), &mut |_| {}).unwrap();
    let twice = Vessels::new(&raw, 0.0, Some(BEAD)).unwrap();
    let (b, _) = generate_volume(&twice.domain(&spec).unwrap(), &mut |_| {}).unwrap();

    assert_eq!(a.vertices, b.vertices);
    assert_eq!(a.tetrahedra, b.tetrahedra);
    assert_eq!(a.faces, b.faces);
    assert_eq!(a.face_tags, b.face_tags);
}

#[test]
fn a_wall_size_above_the_thinnest_vessel_is_refused() {
    let vessels = Vessels::new(&four_trees(), 0.0, Some(BEAD)).unwrap();
    let mut spec = spec(1200.0, 0.0, false);
    // The thinnest vessel has a radius of 50 um, so a wall size of 45 um is above 0.8 r.
    spec.size.wall_um = 45.0;

    let error = (vessels.domain(&spec).err()).expect("too coarse a wall size should be refused");
    let message = format!("{error}");
    assert!(message.contains("thinnest"), "{message}");
}

#[test]
fn a_size_field_the_background_cannot_reach_is_refused() {
    let vessels = Vessels::new(&four_trees(), 0.0, Some(BEAD)).unwrap();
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
        trees: vec![RawTree {
            id: TreeId::A,
            is_inflow: true,
            root: None,
            segments: Vec::new(),
        }],
        terminals: Vec::new(),
        node_pressures_pa: HashMap::new(),
    };
    let vessels = Vessels::new(&raw, 1000.0, Some(BEAD)).unwrap();
    assert_eq!(vessels.walls().len(), 0);
    assert_eq!(vessels.terminals().len(), 0);

    let spec = spec(1200.0, 1000.0, false);
    let error = vessels
        .domain(&spec)
        .err()
        .expect("a vessel set with no capsule is refused");
    let text = format!("{error}");
    assert!(text.contains("cutoff") && text.contains("1000"), "{text}");
}

#[test]
fn a_wall_size_refused_with_points_does_not_advise_a_bead_size() {
    // `size.bead_um` is refused outright with point terminals, so advice to raise it would send
    // the reader into a second refusal. The cutoff is what moves the bound there.
    let vessels = Vessels::new(&four_trees(), 0.0, None).unwrap();
    let mut spec = spec(1200.0, 0.0, false);
    spec.terminals = TerminalKind::Points;
    spec.size.bead_um = None;
    spec.size.wall_um = 45.0;

    let error = (vessels.domain(&spec).err()).expect("too coarse a wall size should be refused");
    let message = format!("{error}");
    assert!(message.contains("thinnest"), "{message}");
    assert!(!message.contains("bead"), "{message}");
    assert!(message.contains("radius_cutoff_um"), "{message}");
}
