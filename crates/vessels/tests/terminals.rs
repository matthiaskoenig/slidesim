//! The terminal discs: the flat faces where a tree exchanges with the tissue.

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

/// A vessel set from one list of segments per tree, and the terminals.
fn set(trees: [Vec<RawSegment>; 4], terminals: Vec<RawTerminal>) -> VesselTrees {
    let [a, p, v, b] = trees;
    VesselTrees {
        trees: vec![
            (TreeId::A, true, a),
            (TreeId::P, true, p),
            (TreeId::V, false, v),
            (TreeId::B, false, b),
        ],
        terminals,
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
fn the_lumen_stops_flat_at_the_disc() {
    let vessels = Vessels::new(&one_terminal_tree(), 0.0).unwrap();

    // Behind the disc the lumen is there, past it the ball cap is gone.
    assert!(vessels.distance([99.0, 0.0, 0.0]) < 0.0);
    assert!(vessels.distance([101.0, 0.0, 0.0]) > 0.0);
    assert!(vessels.distance([105.0, 0.0, 0.0]) > 0.0);
    // The cap is cut flat, not rounded: the distance past the disc is the distance to the plane.
    let past = vessels.distance([103.0, 2.0, 0.0]);
    assert!((past - 3.0).abs() < 1e-9, "{past}");
}

#[test]
fn the_disc_carries_its_segment_radius_and_tree() {
    let vessels = Vessels::new(&one_terminal_tree(), 0.0).unwrap();

    assert_eq!(vessels.discs().len(), 1);
    let disc = vessels.discs()[0];
    assert_eq!(disc.tree, TreeId::A);
    assert_eq!(disc.at, [100.0, 0.0, 0.0]);
    assert!((disc.r - 10.0).abs() < 1e-9);
}

#[test]
fn the_disc_normal_points_out_of_the_tree() {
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
    let vessels = Vessels::new(&raw, 0.0).unwrap();

    assert_eq!(vessels.discs().len(), 3);
    for disc in vessels.discs() {
        // Every segment starts at the origin, so the outward direction is the position itself.
        let outward: f64 = (0..3).map(|k| disc.normal[k] * disc.at[k]).sum();
        assert!(outward > 0.0, "{disc:?}");
        let length: f64 = (0..3).map(|k| disc.normal[k] * disc.normal[k]).sum::<f64>();
        assert!((length - 1.0).abs() < 1e-12, "{disc:?}");
    }
}

#[test]
fn b_has_no_discs() {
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
    let vessels = Vessels::new(&raw, 0.0).unwrap();

    assert_eq!(vessels.discs().len(), 1);
    assert!(vessels.discs().iter().all(|disc| disc.tree != TreeId::B));
    // The biliary tree keeps its ball ends: the lumen bulges past the terminal node.
    assert!(vessels.distance([105.0, 50.0, 0.0]) < 0.0);
}

#[test]
fn a_sub_cutoff_terminal_keeps_its_stub() {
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
    let vessels = Vessels::new(&raw, 50.0).unwrap();

    // The terminal segment is below the cutoff but is kept, so the disc sits on a wall.
    assert_eq!(vessels.capsules().len(), 2);
    assert_eq!(vessels.dropped_below_cutoff(), 0);
    assert_eq!(vessels.discs().len(), 1);
    assert!((vessels.discs()[0].r - 10.0).abs() < 1e-9);
    assert!(vessels.distance([155.0, 0.0, 0.0]) < 0.0);
}

#[test]
fn a_disc_inside_another_lumen_is_reported_as_swallowed() {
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
    let vessels = Vessels::new(&raw, 0.0).unwrap();

    let swallowed: Vec<TreeId> = vessels
        .discs()
        .iter()
        .enumerate()
        .filter(|(i, _)| vessels.is_swallowed(*i))
        .map(|(_, disc)| disc.tree)
        .collect();
    assert_eq!(swallowed, vec![TreeId::A]);
    assert_eq!(vessels.swallowed(), 1);
    // Just past the arterial disc is still lumen, so that disc is not on the boundary.
    assert!(vessels.distance([100.1, 0.0, 0.0]) < 0.0);
}

#[test]
fn two_trees_ending_at_one_point_both_reach_the_boundary() {
    // What the regenerated sets do: an arterial and a venous terminal at the same place, their
    // vessels arriving from different directions. Truncating both leaves tissue between them.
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
    let vessels = Vessels::new(&raw, 0.0).unwrap();

    assert_eq!(vessels.discs().len(), 2);
    assert_eq!(vessels.swallowed(), 0);
    // Past both planes, in the quadrant neither vessel reaches, is tissue.
    assert!(vessels.distance([105.0, 5.0, 0.0]) > 0.0);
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

    let error = Vessels::new(&raw, 0.0).unwrap_err();
    assert!(
        format!("{error}").contains("0.042"),
        "the error should name the terminal: {error}"
    );
}
