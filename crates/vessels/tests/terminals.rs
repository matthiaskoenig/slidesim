//! The terminal beads: the spheres where a tree exchanges with the tissue.

use contracts::VesselSize;
use std::collections::HashMap;
use vessels::{RawSegment, RawTerminal, RawTree, TreeId, VesselTrees, Vessels, bead_radius};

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
        row: 0,
        at: at.map(|x| x / MM),
        pressure_pa: None,
        flow_um3_per_s: None,
        pressure_flow_um3_per_s: None,
    }
}

/// One tree, with no root of its own: the cutoff then prunes it by radius alone.
fn tree(id: TreeId, is_inflow: bool, segments: Vec<RawSegment>) -> RawTree {
    RawTree {
        id,
        is_inflow,
        root: None,
        segments,
    }
}

/// A vessel set from one list of segments per tree, and the terminals.
fn set(trees: [Vec<RawSegment>; 4], terminals: Vec<RawTerminal>) -> VesselTrees {
    let [a, p, v, b] = trees;
    VesselTrees {
        trees: vec![
            tree(TreeId::A, true, a),
            tree(TreeId::P, true, p),
            tree(TreeId::V, false, v),
            tree(TreeId::B, false, b),
        ],
        terminals,
        node_pressures_pa: HashMap::new(),
    }
}

/// One arterial segment along +x ending at a terminal, and nothing else.
fn one_terminal_tree() -> VesselTrees {
    set(
        [
            vec![segment([0.0, 0.0, 0.0], [100.0, 0.0, 0.0], 10.0)],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ],
        vec![terminal(TreeId::A, [100.0, 0.0, 0.0])],
    )
}

#[test]
fn the_lumen_ends_in_the_bead() {
    // A bead of 25 um on a vessel of 10: the lumen is a sphere around the terminal node, so it
    // reaches a bead radius past the node in every direction and stops there.
    let vessels = Vessels::new(&one_terminal_tree(), 0.0, Some(25.0)).unwrap();

    assert!(vessels.distance([120.0, 0.0, 0.0]) < 0.0);
    assert!(vessels.distance([130.0, 0.0, 0.0]) > 0.0);
    // Spherical, not flat: the distance across the bead is the distance to its own sphere.
    let across = vessels.distance([100.0, 0.0, 30.0]);
    assert!((across - 5.0).abs() < 1e-9, "{across}");
}

#[test]
fn a_bead_is_never_thinner_than_its_own_vessel() {
    let vessels = Vessels::new(&one_terminal_tree(), 0.0, Some(1.0)).unwrap();

    assert_eq!(vessels.terminals().len(), 1);
    let terminal = vessels.terminals()[0];
    assert_eq!(terminal.tree, TreeId::A);
    assert_eq!(terminal.at, [100.0, 0.0, 0.0]);
    assert!((terminal.r - 10.0).abs() < 1e-9, "{terminal:?}");
    assert!((terminal.bead_r - 10.0).abs() < 1e-9, "{terminal:?}");
}

#[test]
fn the_bead_radius_defaults_to_the_wall_size_floor() {
    let size = |bead_um| VesselSize {
        wall_um: 40.0,
        interior_um: 200.0,
        bead_um,
    };
    assert_eq!(bead_radius(&size(None)).unwrap(), 50.0);
    assert_eq!(bead_radius(&size(Some(123.0))).unwrap(), 123.0);
    let error = bead_radius(&size(Some(-1.0))).unwrap_err().to_string();
    assert!(error.contains("bead_um") && error.contains("-1"), "{error}");
}

#[test]
fn every_listed_terminal_gets_a_bead_whatever_the_cutoff() {
    let raw = set(
        [
            vec![
                segment([0.0, 0.0, 0.0], [100.0, 0.0, 0.0], 200.0),
                segment([100.0, 0.0, 0.0], [160.0, 0.0, 0.0], 10.0),
            ],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ],
        vec![terminal(TreeId::A, [160.0, 0.0, 0.0])],
    );
    let vessels = Vessels::new(&raw, 50.0, Some(25.0)).unwrap();

    // The thin vessel is gone from the walls, but its terminal stays where the file put it.
    assert_eq!(vessels.walls().len(), 1);
    assert_eq!(vessels.dropped_below_cutoff(), 1);
    assert_eq!(vessels.terminals().len(), 1);
    let terminal = vessels.terminals()[0];
    assert_eq!(terminal.at, [160.0, 0.0, 0.0]);
    assert!((terminal.r - 10.0).abs() < 1e-9, "{terminal:?}");
    assert!((terminal.bead_r - 25.0).abs() < 1e-9, "{terminal:?}");
    assert!(terminal.unmeshed_branch, "{terminal:?}");
    // And the bead is lumen: the terminal carries a boundary the mesh can tag.
    assert!(vessels.distance([160.0, 0.0, 20.0]) < 0.0);
}

#[test]
fn the_terminal_normal_points_out_of_the_tree() {
    let raw = set(
        [
            vec![
                segment([0.0, 0.0, 0.0], [100.0, 0.0, 0.0], 10.0),
                segment([0.0, 0.0, 0.0], [0.0, -70.0, 0.0], 10.0),
                segment([0.0, 0.0, 0.0], [0.0, 0.0, 40.0], 10.0),
            ],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ],
        vec![
            terminal(TreeId::A, [100.0, 0.0, 0.0]),
            terminal(TreeId::A, [0.0, -70.0, 0.0]),
            terminal(TreeId::A, [0.0, 0.0, 40.0]),
        ],
    );
    let vessels = Vessels::new(&raw, 0.0, Some(5.0)).unwrap();

    assert_eq!(vessels.terminals().len(), 3);
    for terminal in vessels.terminals() {
        // Every segment starts at the origin, so the outward direction is the position itself.
        let outward: f64 = (0..3).map(|k| terminal.normal[k] * terminal.at[k]).sum();
        assert!(outward > 0.0, "{terminal:?}");
        let length: f64 = (0..3)
            .map(|k| terminal.normal[k] * terminal.normal[k])
            .sum();
        assert!((length - 1.0).abs() < 1e-12, "{terminal:?}");
    }
}

#[test]
fn b_has_no_terminals() {
    let raw = set(
        [
            vec![segment([0.0, 0.0, 0.0], [100.0, 0.0, 0.0], 10.0)],
            Vec::new(),
            Vec::new(),
            vec![segment([0.0, 50.0, 0.0], [100.0, 50.0, 0.0], 10.0)],
        ],
        vec![
            terminal(TreeId::A, [100.0, 0.0, 0.0]),
            terminal(TreeId::B, [100.0, 50.0, 0.0]),
        ],
    );
    let vessels = Vessels::new(&raw, 0.0, Some(25.0)).unwrap();

    assert_eq!(vessels.terminals().len(), 1);
    assert!(
        (vessels.terminals().iter()).all(|terminal| terminal.tree != TreeId::B),
        "the biliary tree is closed and exchanges nowhere"
    );
    // So the biliary lumen keeps its own ball end and gains no bead: 120 um is past both.
    assert!(vessels.distance([120.0, 50.0, 0.0]) > 0.0);
    assert!(vessels.distance([120.0, 0.0, 0.0]) < 0.0);
}

#[test]
fn a_segment_the_root_cannot_reach_through_kept_vessels_is_dropped() {
    let mut raw = set(
        [
            vec![
                segment([0.0, 0.0, 0.0], [100.0, 0.0, 0.0], 200.0),
                segment([100.0, 0.0, 0.0], [160.0, 0.0, 0.0], 10.0),
                segment([160.0, 0.0, 0.0], [260.0, 0.0, 0.0], 300.0),
            ],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ],
        vec![terminal(TreeId::A, [260.0, 0.0, 0.0])],
    );
    raw.trees[0].root = Some([0.0, 0.0, 0.0]);
    let vessels = Vessels::new(&raw, 50.0, Some(25.0)).unwrap();

    // The last segment is well above the cutoff, but the only way to it is the thin one the
    // cutoff dropped. No flow could reach it, so it is not lumen either. Its terminal stays.
    assert_eq!(vessels.walls().len(), 1);
    assert_eq!(vessels.dropped_below_cutoff(), 2);
    assert_eq!(vessels.terminals().len(), 1);
    assert_eq!(vessels.terminals()[0].at, [260.0, 0.0, 0.0]);
}

#[test]
fn a_cutoff_that_leaves_a_tree_without_a_vessel_keeps_its_terminals() {
    // The cutoff takes every wall of the tree, and the tree still exchanges: its terminals are
    // beads of their own, which is the whole point of giving them a radius of their own.
    let vessels = Vessels::new(&one_terminal_tree(), 50.0, Some(25.0)).unwrap();

    assert_eq!(vessels.walls().len(), 0);
    assert_eq!(vessels.dropped_below_cutoff(), 1);
    assert_eq!(vessels.terminals().len(), 1);
    assert!(vessels.distance([100.0, 0.0, 20.0]) < 0.0);
    assert!(vessels.distance([100.0, 0.0, 30.0]) > 0.0);
}

#[test]
fn a_root_which_is_not_a_node_of_its_tree_is_refused() {
    let mut raw = set(
        [
            vec![segment([0.0, 0.0, 0.0], [100.0, 0.0, 0.0], 200.0)],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ],
        vec![terminal(TreeId::A, [100.0, 0.0, 0.0])],
    );
    raw.trees[0].root = Some([9.0, 9.0, 9.0]);

    let Err(error) = Vessels::new(&raw, 0.0, Some(25.0)) else {
        panic!("a root which is no node of the tree should be refused");
    };
    let text = error.to_string();
    assert!(text.contains("tree A") && text.contains("root"), "{text}");
}

#[test]
fn a_bead_inside_another_lumen_is_reported_as_swallowed() {
    let raw = set(
        [
            vec![segment([0.0, 0.0, 0.0], [100.0, 0.0, 0.0], 10.0)],
            Vec::new(),
            // A fat hepatic vein through the arterial terminal, with its own terminal far away.
            vec![segment([100.0, -500.0, 0.0], [100.0, 500.0, 0.0], 100.0)],
            Vec::new(),
        ],
        vec![
            terminal(TreeId::A, [100.0, 0.0, 0.0]),
            terminal(TreeId::V, [100.0, 500.0, 0.0]),
        ],
    );
    let vessels = Vessels::new(&raw, 0.0, Some(20.0)).unwrap();

    let swallowed: Vec<TreeId> = (vessels.terminals().iter().enumerate())
        .filter(|(i, _)| vessels.is_swallowed(*i))
        .map(|(_, terminal)| terminal.tree)
        .collect();
    assert_eq!(swallowed, vec![TreeId::A]);
    assert_eq!(vessels.swallowed(), 1);
    // The arterial bead of 20 um is wholly inside a vein of 100, so it is not on the boundary.
    assert!(vessels.distance([130.0, 0.0, 0.0]) < 0.0);
}

#[test]
fn two_trees_ending_at_one_point_are_both_coincident() {
    // What the regenerated sets do: an arterial and a venous terminal at the same place. With
    // one bead radius for every tree the two beads are the same sphere, so a face on it is
    // within tolerance of both and which tree's pressure it carries is arbitrary. The geometry
    // is accepted as what the data is, and the count says so.
    let raw = set(
        [
            vec![segment([0.0, 0.0, 0.0], [100.0, 0.0, 0.0], 10.0)],
            Vec::new(),
            vec![segment([100.0, -100.0, 0.0], [100.0, 0.0, 0.0], 30.0)],
            Vec::new(),
        ],
        vec![
            terminal(TreeId::A, [100.0, 0.0, 0.0]),
            terminal(TreeId::V, [100.0, 0.0, 0.0]),
        ],
    );
    let vessels = Vessels::new(&raw, 0.0, Some(50.0)).unwrap();

    assert_eq!(vessels.terminals().len(), 2);
    assert_eq!(vessels.coincident(), 2);
    assert!(vessels.is_coincident(0) && vessels.is_coincident(1));
    // Equal spheres swallow neither: both reach the boundary of the tissue.
    assert_eq!(vessels.swallowed(), 0);

    // A set whose terminals are apart has none.
    let apart = Vessels::new(&one_terminal_tree(), 0.0, Some(50.0)).unwrap();
    assert_eq!(apart.coincident(), 0);
    assert!(!apart.is_coincident(0));
}

#[test]
fn a_bead_reaching_past_the_bounds_is_clipped() {
    // The bead of `one_terminal_tree` at a radius of 25 um is the sphere of that radius around
    // (100, 0, 0) um, so it spans 75 to 125 along x and -25 to 25 along y and z.
    let vessels = Vessels::new(&one_terminal_tree(), 0.0, Some(25.0)).unwrap();
    let bounds = |lo: [f64; 3], hi: [f64; 3]| [lo, hi];

    // Wholly inside.
    assert_eq!(vessels.clipped(bounds([-50.0; 3], [150.0; 3])), 0);

    // The centre is inside, but the box cuts the sphere in half along y. A centre test would
    // miss this, and half the terminal's exchange area would go missing without a word.
    assert_eq!(vessels.clipped(bounds([-50.0, 0.0, -50.0], [150.0; 3])), 1);

    // Tangent is not clipped: the sphere reaches the face and stops.
    assert_eq!(
        vessels.clipped(bounds([-50.0, -25.0, -50.0], [150.0; 3])),
        0
    );

    // A sphere has the same extent along every axis, so a face at the terminal's own x cuts it.
    assert_eq!(
        vessels.clipped(bounds([-50.0; 3], [100.0, 150.0, 150.0])),
        1
    );
}

#[test]
fn a_terminal_that_is_not_a_node_of_its_tree_is_an_error() {
    let raw = set(
        [
            vec![segment([0.0, 0.0, 0.0], [100.0, 0.0, 0.0], 10.0)],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ],
        vec![terminal(TreeId::A, [42.0, 0.0, 0.0])],
    );

    let error = Vessels::new(&raw, 0.0, Some(25.0)).unwrap_err();
    assert!(
        format!("{error}").contains("0.042"),
        "the error should name the terminal: {error}"
    );
}

#[test]
fn two_terminals_of_one_tree_at_one_node_are_an_error() {
    let raw = set(
        [
            vec![segment([0.0, 0.0, 0.0], [100.0, 0.0, 0.0], 10.0)],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ],
        vec![
            terminal(TreeId::A, [100.0, 0.0, 0.0]),
            terminal(TreeId::A, [100.0, 0.0, 0.0]),
        ],
    );

    let error = Vessels::new(&raw, 0.0, Some(25.0)).unwrap_err();
    let text = format!("{error}");
    assert!(text.contains("0.1") && text.contains("twice"), "{text}");
}

#[test]
fn a_terminal_at_a_node_of_several_segments_is_an_error() {
    // The node at 100 um is where two arterial segments meet, so it is not a leaf and the bead
    // would take the normal and the radius of whichever segment happened to be read first.
    let raw = set(
        [
            vec![
                segment([0.0, 0.0, 0.0], [100.0, 0.0, 0.0], 10.0),
                segment([100.0, 0.0, 0.0], [200.0, 0.0, 0.0], 8.0),
            ],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ],
        vec![terminal(TreeId::A, [100.0, 0.0, 0.0])],
    );

    let error = Vessels::new(&raw, 0.0, Some(25.0)).unwrap_err();
    let text = format!("{error}");
    assert!(
        text.contains("0.1") && text.contains("2 segments"),
        "{text}"
    );
}

/// An arterial tree with two terminals: a wide one at the origin on a 500 um vessel, and a
/// narrow one 400 um away on a 10 um vessel, so that the narrow bead's centre sits inside the
/// wide bead. `bead_um` of 50 leaves the two beads 500 um and 50 um across.
fn two_beads_of_different_size() -> VesselTrees {
    set(
        [
            vec![
                segment([-200.0, 0.0, 0.0], [-100.0, 0.0, 0.0], 500.0),
                segment([-100.0, 0.0, 0.0], [0.0, 0.0, 0.0], 500.0),
                segment([-100.0, 0.0, 0.0], [0.0, 400.0, 0.0], 10.0),
            ],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ],
        vec![
            terminal(TreeId::A, [0.0, 0.0, 0.0]),
            terminal(TreeId::A, [0.0, 400.0, 0.0]),
        ],
    )
}

/// The index of the face tag of an arterial terminal.
fn a_terminal() -> u16 {
    (vessels::TAGS.iter())
        .position(|(name, _)| *name == "A_terminal")
        .expect("the arterial terminal tag") as u16
}

/// A small triangle around `at`, as the mesh would cut one.
fn patch(at: [f64; 3]) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    (
        vec![
            at,
            [at[0] + 10.0, at[1], at[2]],
            [at[0], at[1], at[2] + 10.0],
        ],
        vec![[0, 1, 2]],
    )
}

/// A face goes to the bead whose own surface it lies on, not to the nearest bead centre. The
/// narrow bead's centre is 100 um from this face and the wide bead's is 500, so the nearest
/// centre is the wrong answer; the face is on the wide bead's sphere and belongs to it.
#[test]
fn a_face_goes_to_the_bead_whose_surface_it_lies_on() {
    let vessels = Vessels::new(&two_beads_of_different_size(), 0.0, Some(50.0)).unwrap();
    let radii: Vec<f64> = vessels.terminals().iter().map(|t| t.bead_r).collect();
    assert_eq!(radii, [500.0, 50.0]);

    let (vertices, faces) = patch([0.0, 500.0, 0.0]);
    let whole = [[-1e4; 3], [1e4; 3]];
    let areas = vessels.bead_areas(whole, &vertices, &faces, &[a_terminal()]);
    assert!(areas[0] > 0.0 && areas[1] == 0.0, "{areas:?}");
}

/// A bead whose centre is outside the block has no surface in the mesh, so it is credited with
/// nothing: the faces near it belong to the beads the mesh does carve.
#[test]
fn a_bead_outside_the_block_is_credited_with_no_face() {
    let vessels = Vessels::new(&two_beads_of_different_size(), 0.0, Some(50.0)).unwrap();
    let (vertices, faces) = patch([0.0, 450.0, 0.0]);

    let whole = [[-1e4; 3], [1e4; 3]];
    let areas = vessels.bead_areas(whole, &vertices, &faces, &[a_terminal()]);
    assert!(
        areas[1] > 0.0 && areas[0] == 0.0,
        "inside the block: {areas:?}"
    );

    let short = [[-1e4; 3], [1e4, 300.0, 1e4]];
    let areas = vessels.bead_areas(short, &vertices, &faces, &[a_terminal()]);
    assert_eq!(areas[1], 0.0, "{areas:?}");
}
