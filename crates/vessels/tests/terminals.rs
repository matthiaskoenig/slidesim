//! The terminal discs: the flat faces where a tree exchanges with the tissue.

use vessels::{RawSegment, RawTerminal, RawTree, TreeId, VesselTrees, Vessels};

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

/// One tree, with no root of its own: `Vessels::new` then takes the leaf which no terminal
/// claims, which is what the sets without a usable `start_edge` need.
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
fn a_cutoff_above_a_preterminal_segment_moves_its_terminal_up() {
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

    // The thin end is gone, and the terminal moved to the new end of the tree: the disc sits on
    // the segment which survived, with its radius, and the lumen stops there.
    assert_eq!(vessels.capsules().len(), 1);
    assert_eq!(vessels.dropped_below_cutoff(), 1);
    assert_eq!(vessels.discs().len(), 1);
    assert_eq!(vessels.discs()[0].at, [100.0, 0.0, 0.0]);
    assert!((vessels.discs()[0].r - 200.0).abs() < 1e-9);
    assert!(vessels.distance([95.0, 0.0, 0.0]) < 0.0);
    assert!(vessels.distance([105.0, 0.0, 0.0]) > 0.0);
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
    let vessels = Vessels::new(&raw, 50.0).unwrap();

    // The last segment is well above the cutoff, but the only way to it is the thin one the
    // cutoff dropped. No flow could reach it, so it is not lumen either.
    assert_eq!(vessels.capsules().len(), 1);
    assert_eq!(vessels.dropped_below_cutoff(), 2);
    assert_eq!(vessels.discs().len(), 1);
    assert_eq!(vessels.discs()[0].at, [100.0, 0.0, 0.0]);
}

#[test]
fn a_cutoff_that_leaves_a_tree_without_a_vessel_is_refused() {
    let raw = set(
        [
            vec![segment([0.0, 0.0, 0.0], [100.0, 0.0, 0.0], 10.0)],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ],
        vec![terminal(TreeId::A, [100.0, 0.0, 0.0])],
    );
    let Err(error) = Vessels::new(&raw, 50.0) else {
        panic!("a cutoff above every segment of a tree should be refused");
    };
    let text = error.to_string();
    assert!(text.contains("tree A"), "{text}");
    assert!(text.contains("50"), "{text}");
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

    let Err(error) = Vessels::new(&raw, 0.0) else {
        panic!("a root which is no node of the tree should be refused");
    };
    let text = error.to_string();
    assert!(text.contains("tree A") && text.contains("root"), "{text}");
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

#[test]
fn a_disc_reaching_past_the_bounds_is_clipped() {
    // The disc of `one_terminal_tree` is at (100, 0, 0) um with radius 10 and its normal along
    // +x, so it spans y and z from -10 to 10 and nothing at all along x.
    let vessels = Vessels::new(&one_terminal_tree(), 0.0).unwrap();
    let bounds = |lo: [f64; 3], hi: [f64; 3]| [lo, hi];

    // Wholly inside.
    assert_eq!(vessels.clipped(bounds([-50.0; 3], [150.0; 3])), 0);

    // The centre is inside, but the box cuts the disc in half along y. A centre test would miss
    // this, and half the terminal's exchange area would go missing without a word.
    assert_eq!(vessels.clipped(bounds([-50.0, 0.0, -50.0], [150.0; 3])), 1);

    // Tangent is not clipped: the disc reaches the face and stops.
    assert_eq!(
        vessels.clipped(bounds([-50.0, -10.0, -50.0], [150.0; 3])),
        0
    );

    // The disc has no extent along its own normal, so a face at its own x does not cut it.
    assert_eq!(
        vessels.clipped(bounds([-50.0; 3], [100.0, 150.0, 150.0])),
        0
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

    let error = Vessels::new(&raw, 0.0).unwrap_err();
    let text = format!("{error}");
    assert!(text.contains("0.1") && text.contains("twice"), "{text}");
}

#[test]
fn a_terminal_at_a_node_of_several_segments_is_an_error() {
    // The node at 100 um is where two arterial segments meet, so it is not a leaf and the disc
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

    let error = Vessels::new(&raw, 0.0).unwrap_err();
    let text = format!("{error}");
    assert!(
        text.contains("0.1") && text.contains("2 segments"),
        "{text}"
    );
}

#[test]
fn discs_of_two_trees_at_one_point_are_reported_as_coincident() {
    // Two planes through one point: the faces of the tissue between them are within tolerance of
    // both discs, so which tag a face takes is arbitrary and the pressure on it may be the other
    // tree's. The geometry is accepted as what the data is, and the count says so.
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

    assert_eq!(vessels.coincident(), 2);
    assert!(vessels.is_coincident(0) && vessels.is_coincident(1));

    // A set whose terminals are apart has none.
    let apart = Vessels::new(&one_terminal_tree(), 0.0).unwrap();
    assert_eq!(apart.coincident(), 0);
    assert!(!apart.is_coincident(0));
}
