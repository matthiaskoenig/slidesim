//! The capsule union of the vessel trees: radii, signed distance, the cutoff and the volume.

use std::collections::HashMap;
use std::f64::consts::PI;

use vessels::{RawSegment, RawTree, TreeId, VOLUME_UNIT_MM3, VesselTrees, Vessels, radius_um};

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

/// A vessel set whose arterial tree holds `segments` and whose other three are empty.
fn arterial(segments: Vec<RawSegment>) -> VesselTrees {
    VesselTrees {
        trees: vec![
            RawTree {
                id: TreeId::A,
                is_inflow: true,
                root: None,
                segments,
            },
            RawTree {
                id: TreeId::P,
                is_inflow: true,
                root: None,
                segments: Vec::new(),
            },
            RawTree {
                id: TreeId::V,
                is_inflow: false,
                root: None,
                segments: Vec::new(),
            },
            RawTree {
                id: TreeId::B,
                is_inflow: false,
                root: None,
                segments: Vec::new(),
            },
        ],
        terminals: Vec::new(),
        node_pressures_pa: HashMap::new(),
    }
}

/// The volume of one capsule: the cylinder and its two hemispherical caps.
fn capsule_volume(length_um: f64, radius_um: f64) -> f64 {
    PI * radius_um * radius_um * length_um + 4.0 / 3.0 * PI * radius_um.powi(3)
}

#[test]
fn radius_matches_the_volume_and_the_length() {
    // A cylinder of 1 mm radius over 10 mm holds pi * 10 mm^3, which is pi * 10e-6 litres.
    let r = radius_um(PI * 10.0 / VOLUME_UNIT_MM3, 10.0);
    assert!((r - 1000.0).abs() < 1e-9, "{r}");

    // The 28 um radius of the thinnest biliary segment of set 10000, over half a millimetre.
    let r = radius_um(PI * 0.028 * 0.028 * 0.5 / VOLUME_UNIT_MM3, 0.5);
    assert!((r - 28.0).abs() < 1e-9, "{r}");
}

#[test]
fn distance_is_negative_inside_and_positive_outside() {
    let raw = arterial(vec![segment([0.0, 0.0, 0.0], [100.0, 0.0, 0.0], 10.0)]);
    let vessels = Vessels::new(&raw, 0.0, Some(0.0)).unwrap();

    for (probe, want) in [
        ([50.0, 0.0, 0.0], -10.0),
        ([50.0, 10.0, 0.0], 0.0),
        ([50.0, 30.0, 0.0], 20.0),
        // Beyond the end: the ball cap, not the flat face of a cylinder.
        ([-20.0, 0.0, 0.0], 10.0),
    ] {
        let got = vessels.distance(probe);
        assert!((got - want).abs() < 1e-9, "at {probe:?}: {got} not {want}");
    }
}

#[test]
fn two_overlapping_capsules_are_one_solid() {
    let raw = arterial(vec![
        segment([0.0, 0.0, 0.0], [100.0, 0.0, 0.0], 20.0),
        segment([80.0, 0.0, 0.0], [180.0, 0.0, 0.0], 20.0),
    ]);
    let vessels = Vessels::new(&raw, 0.0, Some(0.0)).unwrap();

    // In the overlap the union is solid, and its distance is the nearer of the two surfaces.
    let probe = [90.0, 0.0, 0.0];
    assert!(vessels.distance(probe) < 0.0);
    assert!((vessels.distance(probe) - -20.0).abs() < 1e-9);
    // The joint is filled: a point between the two axes is inside, not in a gap.
    assert!(vessels.distance([90.0, 19.0, 0.0]) < 0.0);
    assert!(vessels.distance([90.0, 21.0, 0.0]) > 0.0);
}

#[test]
fn a_radius_above_the_length_is_a_ball() {
    let raw = arterial(vec![segment([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 10.0)]);
    let vessels = Vessels::new(&raw, 0.0, Some(0.0)).unwrap();

    // Ten radii around the start, in every direction: inside at 9.5, outside at 10.5.
    for u in [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ] {
        let inside = vessels.distance(u.map(|x| x * 9.0));
        let outside = vessels.distance(u.map(|x| x * 12.0));
        assert!(inside < 0.0, "at {u:?}: {inside}");
        assert!(outside > 0.0, "at {u:?}: {outside}");
        assert!(inside.is_finite() && outside.is_finite());
    }
}

#[test]
fn a_zero_length_segment_does_not_divide_by_zero() {
    let raw = arterial(vec![segment([7.0, 7.0, 7.0], [7.0, 7.0, 7.0], 5.0)]);
    let vessels = Vessels::new(&raw, 0.0, Some(0.0)).unwrap();

    let inside = vessels.distance([7.0, 7.0, 7.0]);
    let outside = vessels.distance([17.0, 7.0, 7.0]);
    assert!((inside - -5.0).abs() < 1e-9, "{inside}");
    assert!((outside - 5.0).abs() < 1e-9, "{outside}");
}

#[test]
fn a_segment_without_a_radius_uses_its_volume() {
    // A cylinder of 50 um radius over 1000 um, with no radius column: pi * 50^2 * 1000 um^3.
    let volume_mm3 = PI * 0.05 * 0.05 * 1.0;
    let raw = arterial(vec![RawSegment {
        a: [0.0, 0.0, 0.0],
        b: [1.0, 0.0, 0.0],
        volume_l: volume_mm3 / VOLUME_UNIT_MM3,
        radius_mm: None,
    }]);
    let vessels = Vessels::new(&raw, 0.0, Some(0.0)).unwrap();

    let r = vessels.walls()[0].r;
    assert!((r - 50.0).abs() < 1e-9, "{r}");
}

#[test]
fn the_cutoff_drops_only_thin_capsules() {
    let raw = arterial(vec![
        segment([0.0, 0.0, 0.0], [100.0, 0.0, 0.0], 10.0),
        segment([0.0, 50.0, 0.0], [100.0, 50.0, 0.0], 100.0),
        segment([0.0, 400.0, 0.0], [100.0, 400.0, 0.0], 1000.0),
    ]);

    let all = Vessels::new(&raw, 0.0, Some(0.0)).unwrap();
    assert_eq!(all.walls().len(), 3);
    assert_eq!(all.dropped_below_cutoff(), 0);

    let some = Vessels::new(&raw, 50.0, Some(0.0)).unwrap();
    assert_eq!(some.walls().len(), 2);
    assert_eq!(some.dropped_below_cutoff(), 1);
    assert!(some.walls().iter().all(|c| c.r >= 50.0));

    // These segments are a bare set with no terminal and so no root, which the cutoff prunes by
    // radius alone: above every radius it leaves nothing, and that is not an error here because
    // nothing in this set exchanges with the tissue.
    let none = Vessels::new(&raw, 2000.0, Some(0.0)).unwrap();
    assert_eq!(none.walls().len(), 0);
    assert_eq!(none.dropped_below_cutoff(), 3);
    assert_eq!(none.unreachable(), 0);
}

#[test]
fn every_capsule_keeps_its_tree() {
    let raw = VesselTrees {
        trees: vec![
            RawTree {
                id: TreeId::A,
                is_inflow: true,
                root: None,
                segments: vec![segment([0.0; 3], [100.0, 0.0, 0.0], 10.0)],
            },
            RawTree {
                id: TreeId::P,
                is_inflow: true,
                root: None,
                segments: vec![segment([0.0; 3], [0.0, 100.0, 0.0], 10.0)],
            },
            RawTree {
                id: TreeId::V,
                is_inflow: false,
                root: None,
                segments: vec![segment([0.0; 3], [0.0, 0.0, 100.0], 10.0)],
            },
            RawTree {
                id: TreeId::B,
                is_inflow: false,
                root: None,
                segments: vec![segment([0.0; 3], [-100.0, 0.0, 0.0], 10.0)],
            },
        ],
        terminals: Vec::new(),
        node_pressures_pa: HashMap::new(),
    };
    let vessels = Vessels::new(&raw, 0.0, Some(0.0)).unwrap();

    let trees: Vec<TreeId> = (0..vessels.walls().len())
        .map(|i| vessels.tree_of(i))
        .collect();
    assert_eq!(trees, TreeId::ALL.to_vec());
}

#[test]
fn union_volume_is_below_the_naive_sum() {
    // Two capsules crossing at right angles through one another's middle.
    let raw = arterial(vec![
        segment([0.0, 0.0, 0.0], [1000.0, 0.0, 0.0], 100.0),
        segment([500.0, -500.0, 0.0], [500.0, 500.0, 0.0], 100.0),
    ]);
    let vessels = Vessels::new(&raw, 0.0, Some(0.0)).unwrap();

    let naive = 2.0 * capsule_volume(1000.0, 100.0);
    let union = vessels.union_volume_um3();
    assert!(
        union < naive,
        "union {union} is not below the naive sum {naive}"
    );

    // A dense regular grid over the same box, as an independent reference.
    let (lo, hi) = ([-100.0, -600.0, -100.0], [1100.0, 600.0, 100.0]);
    let cells = 120;
    let step = [
        (hi[0] - lo[0]) / cells as f64,
        (hi[1] - lo[1]) / cells as f64,
        (hi[2] - lo[2]) / cells as f64,
    ];
    let mut inside = 0u64;
    for i in 0..cells {
        for j in 0..cells {
            for k in 0..cells {
                let probe = [
                    lo[0] + (i as f64 + 0.5) * step[0],
                    lo[1] + (j as f64 + 0.5) * step[1],
                    lo[2] + (k as f64 + 0.5) * step[2],
                ];
                if vessels.walls().iter().any(|c| c.distance(probe) <= 0.0) {
                    inside += 1;
                }
            }
        }
    }
    let reference = inside as f64 * step[0] * step[1] * step[2];
    let error = (union - reference).abs() / reference;
    assert!(
        error < 0.02,
        "union {union} against the grid {reference}: {error}"
    );
}

#[test]
fn the_unmeshed_volume_is_the_union_of_the_dropped_capsules() {
    // One thin capsule and one thick one, far enough apart not to meet.
    let raw = arterial(vec![
        segment([0.0, 0.0, 0.0], [1000.0, 0.0, 0.0], 50.0),
        segment([0.0, 5000.0, 0.0], [1000.0, 5000.0, 0.0], 500.0),
    ]);

    // Nothing dropped, nothing unmeshed.
    let all = Vessels::new(&raw, 0.0, Some(0.0)).unwrap();
    assert_eq!(all.unmeshed_volume_um3(), 0.0);

    // The thin one dropped: its own volume, to the accuracy of the sampling.
    let some = Vessels::new(&raw, 100.0, Some(0.0)).unwrap();
    assert_eq!(some.dropped_below_cutoff(), 1);
    let exact = capsule_volume(1000.0, 50.0);
    let estimate = some.unmeshed_volume_um3();
    assert!(
        (estimate - exact).abs() < 0.02 * exact,
        "{estimate} is not within 2 % of {exact}"
    );

    // Both dropped: both volumes, and the kept union is then empty.
    let none = Vessels::new(&raw, 2000.0, Some(0.0)).unwrap();
    assert_eq!(none.union_volume_um3(), 0.0);
    let exact = exact + capsule_volume(1000.0, 500.0);
    let estimate = none.unmeshed_volume_um3();
    assert!(
        (estimate - exact).abs() < 0.02 * exact,
        "{estimate} is not within 2 % of {exact}"
    );
}

#[test]
fn the_unmeshed_volume_leaves_out_what_the_kept_vessels_already_cover() {
    // A thin twig along the axis of its thick parent: dropping it costs the mesh nothing,
    // because every point of it is inside a capsule the mesh keeps.
    let raw = arterial(vec![
        segment([0.0, 0.0, 0.0], [1000.0, 0.0, 0.0], 500.0),
        segment([100.0, 0.0, 0.0], [900.0, 0.0, 0.0], 50.0),
    ]);

    let some = Vessels::new(&raw, 100.0, Some(0.0)).unwrap();
    assert_eq!(some.dropped_below_cutoff(), 1);
    let estimate = some.unmeshed_volume_um3();
    assert!(
        estimate < 0.001 * capsule_volume(800.0, 50.0),
        "the twig is inside its parent, so nothing is lost: {estimate}"
    );
}
