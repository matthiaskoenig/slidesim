//! Tests of the 3D lobule geometry: the control heights, the seeded jitter per height, the vessel
//! axes as curves and their nearest points, the signed distances, the size field, the zonation
//! and the clearance of the vessels.

mod common;

use common::{dist3, points_in, spec3};
use lobules::{Curve, LobuleError, Lobules, Lobules3d, MAX_WALL_OVER_RADIUS, Vessel};

type P3 = [f64; 3];

fn lobules3d(radius: f64, rings: u32, jitter: f64, seed: u64) -> Lobules3d {
    Lobules3d::new(&spec3(radius, rings, jitter, seed, 600.0, 300.0)).unwrap()
}

/// The point of `curve` at the curve parameter `u` in `[0, segments]`.
fn at(curve: &Curve, u: f64) -> P3 {
    let segment = (u.floor() as usize).min(curve.segments() - 1);
    curve.at(segment, u - segment as f64)
}

fn curves(l: &Lobules3d) -> impl Iterator<Item = &Curve> {
    l.centrals().iter().chain(l.portals())
}

fn all_points(l: &Lobules3d) -> Vec<u64> {
    curves(l)
        .flat_map(|c| c.points().iter().flatten().map(|v| v.to_bits()))
        .collect()
}

#[test]
fn control_heights() {
    for ((height, spacing), expected) in [
        ((600.0, 300.0), vec![0.0, 300.0, 600.0]),
        ((100.0, 300.0), vec![0.0, 100.0]),
        ((650.0, 300.0), vec![0.0, 325.0, 650.0]),
    ] {
        let l = Lobules3d::new(&spec3(300.0, 1, 0.1, 5, height, spacing)).unwrap();
        assert_eq!(l.heights(), expected.as_slice());
        for c in curves(&l) {
            assert_eq!(c.segments(), expected.len() - 1);
            let z: Vec<f64> = c.points().iter().map(|p| p[2]).collect();
            assert_eq!(z, expected);
        }
        let [lo, hi] = l.bounds();
        assert_eq!((lo[2], hi[2]), (0.0, height));
    }
}

#[test]
fn plane_z0_is_the_2d_lobule() {
    let spec = spec3(300.0, 1, 0.2, 7, 600.0, 300.0);
    let flat = Lobules::new(&spec).unwrap();
    let l = Lobules3d::new(&spec).unwrap();
    let start = |c: &[Curve]| -> Vec<[u64; 3]> {
        c.iter().map(|c| c.points()[0].map(f64::to_bits)).collect()
    };
    let of_2d = |p: &[[f64; 2]]| -> Vec<[u64; 3]> {
        p.iter()
            .map(|p| [p[0].to_bits(), p[1].to_bits(), 0f64.to_bits()])
            .collect()
    };
    assert_eq!(start(l.centrals()), of_2d(flat.veins()));
    assert_eq!(start(l.portals()), of_2d(flat.corners()));
}

#[test]
fn straight_without_jitter() {
    let l = lobules3d(300.0, 1, 0.0, 4);
    assert_eq!(l.centrals().len(), 7);
    assert_eq!(l.portals().len(), 24);
    for c in curves(&l) {
        let p0 = c.points()[0];
        for k in 0..50 {
            let p = at(c, c.segments() as f64 * k as f64 / 49.0);
            let off = (p[0] - p0[0]).hypot(p[1] - p0[1]);
            assert!(
                off <= 1e-9,
                "{off} um off the vertical through {p0:?} at {p:?}"
            );
        }
    }
}

#[test]
fn jitter_is_seeded_per_height() {
    let spec = spec3(300.0, 1, 0.25, 1, 600.0, 300.0);
    let a = Lobules3d::new(&spec).unwrap();
    let b = Lobules3d::new(&spec).unwrap();
    assert_eq!(all_points(&a), all_points(&b));
    assert_ne!(all_points(&a), all_points(&lobules3d(300.0, 1, 0.25, 2)));
    let lattice = lobules3d(300.0, 1, 0.0, 1);
    for (c, l) in a.centrals().iter().zip(lattice.centrals()) {
        let p = c.points();
        assert!(p[1][0] != p[0][0] && p[1][1] != p[0][1], "{p:?}");
        for (p, q) in p.iter().zip(l.points()) {
            let d = (p[0] - q[0]).hypot(p[1] - q[1]);
            assert!(d <= 0.25 * 300.0 + 1e-12, "displaced {d} um");
        }
    }
}

/// The smallest distance from `x` to 10^4 + 1 points of each segment of `curve`.
fn sampled_distance(curve: &Curve, x: P3) -> f64 {
    let n = 10_000;
    (0..curve.segments())
        .flat_map(|s| (0..=n).map(move |k| curve.at(s, k as f64 / n as f64)))
        .map(|p| dist3(p, x))
        .fold(f64::INFINITY, f64::min)
}

#[test]
fn nearest_point_beats_dense_sampling() {
    let l = lobules3d(300.0, 0, 0.25, 3);
    let tilted = Curve::new(vec![[0.0; 3], [100.0, 0.0, 300.0], [200.0, 0.0, 600.0]]).unwrap();
    for curve in [&l.centrals()[0], &tilted] {
        for x in points_in(l.bounds(), 200, 11) {
            let n = curve.nearest(x);
            assert!(n.segment < curve.segments() && (0.0..=1.0).contains(&n.t));
            assert_eq!(n.point, curve.at(n.segment, n.t));
            assert!((n.distance - dist3(n.point, x)).abs() <= 1e-12);
            let sampled = sampled_distance(curve, x);
            assert!(
                n.distance <= sampled + 1e-9 && sampled - n.distance <= 1e-3,
                "{x:?}: Newton {} sampled {sampled}",
                n.distance
            );
        }
    }
}

#[test]
fn tube_distances_are_analytic() {
    let l = lobules3d(300.0, 1, 0.0, 0);
    let (rc, rk) = (30.0, 24.0);
    for x in points_in(l.bounds(), 300, 5) {
        let radial =
            |c: &Curve, r: f64| (x[0] - c.points()[0][0]).hypot(x[1] - c.points()[0][1]) - r;
        let mut expected = (f64::INFINITY, Vessel::Central(0));
        for (i, c) in l.centrals().iter().enumerate() {
            expected = expected.min_by(radial(c, rc), Vessel::Central(i));
        }
        for (i, c) in l.portals().iter().enumerate() {
            expected = expected.min_by(radial(c, rk), Vessel::Portal(i));
        }
        let (d, vessel) = l.vessel_distance(x);
        assert!(
            (d - expected.0).abs() <= 1e-9,
            "{x:?}: {d} vs {}",
            expected.0
        );
        assert_eq!(vessel, expected.1, "{x:?}");
    }
    let (a, b) = ([10.0, -20.0, 0.0], [110.0, 40.0, 300.0]);
    let line = Curve::new(vec![a, b]).unwrap();
    let ab: P3 = std::array::from_fn(|i| b[i] - a[i]);
    let ab2: f64 = ab.iter().map(|v| v * v).sum();
    let mut inside = 0;
    for x in points_in([[-200.0, -200.0, -100.0], [300.0, 300.0, 400.0]], 300, 9) {
        let s = (0..3).map(|i| (x[i] - a[i]) * ab[i]).sum::<f64>() / ab2;
        if !(0.0..=1.0).contains(&s) {
            continue;
        }
        inside += 1;
        let foot: P3 = std::array::from_fn(|i| a[i] + s * ab[i]);
        let n = line.nearest(x);
        assert!((n.distance - dist3(foot, x)).abs() <= 1e-9, "{x:?}");
    }
    assert!(inside > 100, "{inside}");
}

trait MinBy {
    fn min_by(self, d: f64, v: Vessel) -> Self;
}

impl MinBy for (f64, Vessel) {
    fn min_by(self, d: f64, v: Vessel) -> Self {
        if d < self.0 { (d, v) } else { self }
    }
}

#[test]
fn tissue_sign() {
    let l = lobules3d(300.0, 1, 0.2, 7);
    let (c, p) = (&l.centrals()[0], &l.portals()[0]);
    let (cp, pp) = (c.points()[1], p.points()[1]);
    let mid: P3 = std::array::from_fn(|i| 0.5 * (cp[i] + pp[i]));
    assert!(l.level_set(mid) > 0.0, "{}", l.level_set(mid));
    for u in [0.0, 0.3, 1.0, 1.7, 2.0] {
        let x = at(c, u);
        assert!((l.level_set(x) + 30.0).abs() <= 1e-9, "{}", l.level_set(x));
    }
    // A ghost of ring 2 (the lattice point (q, r) = (2, 0)) without jitter: outside the tissue.
    let straight = lobules3d(300.0, 1, 0.0, 7);
    let ghost = [2.0 * 3f64.sqrt() * 300.0, 0.0, 150.0];
    assert!(
        straight.level_set(ghost) < 0.0,
        "{}",
        straight.level_set(ghost)
    );
    assert!(straight.border_distance(ghost) < 0.0);
    // The bisector between the vein (sqrt(3) R, 0) of ring 1 and its ghost neighbour (2, 0).
    let half = [3f64.sqrt() * 300.0 * 1.5, 0.0, 450.0];
    assert!(straight.border_distance(half).abs() <= 1e-9);
}

/// The point on the wall of `curve` (radius `r`) at the nearest point to `towards`.
fn on_wall(curve: &Curve, r: f64, towards: P3) -> P3 {
    let n = curve.nearest(towards);
    std::array::from_fn(|i| n.point[i] + r * (towards[i] - n.point[i]) / n.distance)
}

#[test]
fn position_on_walls_and_between() {
    let l = lobules3d(300.0, 1, 0.2, 7);
    let (rc, rk) = (30.0, 24.0);
    for (curves, r, expected) in [(l.portals(), rk, 0.0), (l.centrals(), rc, 1.0)] {
        for c in curves {
            for k in 0..=8 {
                let p = at(c, c.segments() as f64 * k as f64 / 8.0);
                let angle = k as f64;
                let towards = [
                    p[0] + 2.0 * r * angle.cos(),
                    p[1] + 2.0 * r * angle.sin(),
                    p[2],
                ];
                let x = on_wall(c, r, towards);
                let position = l.position(x);
                assert!((position - expected).abs() <= 1e-9, "{position} at {x:?}");
            }
        }
    }
    // From the wall of the central vein to the one of its nearest portal tract at z = 300.
    let c = l.centrals()[0].points()[1];
    let p = l
        .portals()
        .iter()
        .map(|p| p.points()[1])
        .min_by(|a, b| dist3(*a, c).total_cmp(&dist3(*b, c)))
        .unwrap();
    let length = dist3(p, c);
    let positions: Vec<f64> = (1..=100)
        .map(|k| {
            let s = rc + (length - rc - rk) * k as f64 / 101.0;
            l.position(std::array::from_fn(|i| c[i] + s * (p[i] - c[i]) / length))
        })
        .collect();
    assert!(positions[0] < 1.0 && positions[99] > 0.0, "{positions:?}");
    for w in positions.windows(2) {
        assert!(w[0] > w[1], "not decreasing: {} then {}", w[0], w[1]);
    }
    assert_eq!(l.position(c), 1.0);
    assert_eq!(l.position(p), 0.0);
}

#[test]
fn size_field_values() {
    let mut spec = spec3(300.0, 0, 0.0, 0, 600.0, 300.0);
    spec.size.interior_um = 10.0;
    let l = Lobules3d::new(&spec).unwrap();
    // d from the centre wall: 5 up to 10, linear to 10 at 100.
    for (radius, expected) in [
        (30.0, 5.0),
        (35.0, 5.0),
        (40.0, 5.0),
        (50.0, 5.0 + 5.0 * 10.0 / 90.0),
        (85.0, 5.0 + 5.0 * 45.0 / 90.0),
        (120.0, 5.0 + 5.0 * 80.0 / 90.0),
        (130.0, 10.0),
    ] {
        for z in [0.0, 200.0, 600.0] {
            let size = l.size([radius, 0.0, z]);
            assert!(
                (size - expected).abs() <= 1e-9,
                "r {radius} z {z}: {size} vs {expected}"
            );
        }
    }
}

#[test]
fn size_field_is_wall_um_at_small_vessels() {
    // A corner of 7 um: no floor of 12 segments in 3D (2D's would give min(5, 2 pi 7 / 12) =
    // 3.67 um), so the size is wall_um 5 up to 10 um from the wall, linear to interior_um 20 at
    // 200 um; the centre wall (30 um) is 263 um away along the line from the corner axis to the
    // central one.
    let mut spec = spec3(300.0, 0, 0.0, 0, 600.0, 300.0);
    spec.corner.radius_um = 7.0;
    let l = Lobules3d::new(&spec).unwrap();
    let ramp = |d: f64| {
        let (from, to) = (10.0, 200.0);
        if d <= from {
            5.0
        } else if d >= to {
            20.0
        } else {
            5.0 + 15.0 * (d - from) / (to - from)
        }
    };
    let corner = l.portals()[0].points()[0];
    let length = corner[0].hypot(corner[1]);
    for d in [0.0, 1.0, 5.0, 10.0, 100.0, 250.0] {
        let s = 7.0 + d;
        let expected = ramp(d).min(ramp(length - 30.0 - s));
        for z in [0.0, 200.0, 600.0] {
            let x = [
                corner[0] * (1.0 - s / length),
                corner[1] * (1.0 - s / length),
                z,
            ];
            let size = l.size(x);
            assert!(
                (size - expected).abs() <= 1e-9,
                "d {d} z {z}: {size} vs {expected}"
            );
        }
    }
    assert_eq!(l.size([corner[0], corner[1], 300.0]), spec.size.wall_um);
}

#[test]
fn wall_size_above_its_bound_is_an_error() {
    // The examples' vessels (centre 30 um, corner 25 um) at R 300: wall_um 20 (0.8 of the
    // corner's radius) is accepted, 20.5 refused, naming the portal tracts.
    let mut spec = spec3(300.0, 0, 0.1, 0, 150.0, 300.0);
    spec.centre.radius_um = 30.0;
    spec.corner.radius_um = 25.0;
    spec.size = contracts::LobuleSize {
        wall_um: 20.0,
        interior_um: 50.0,
    };
    Lobules3d::new(&spec).unwrap();
    spec.size.wall_um = 20.5;
    let e = Lobules3d::new(&spec).unwrap_err();
    assert!(matches!(e, LobuleError::InvalidLobules(_)), "{e:?}");
    assert_eq!(
        e.to_string(),
        "lobules: size.wall_um 20.5 is more than 0.8 times the radius of the portal tracts \
         (corner), 25 um: in 3D a wall size above that lets the tolerance of a tube take faces of \
         the lateral border at its creases; use a wall_um of at most 20 um or larger vessels"
    );
    // With the central veins the smaller, they are named.
    spec.centre.radius_um = 24.0;
    spec.size.wall_um = 19.5;
    let e = Lobules3d::new(&spec).unwrap_err();
    assert!(
        e.to_string()
            .contains("radius of the central veins (centre), 24 um"),
        "{e}"
    );
    assert_eq!(MAX_WALL_OVER_RADIUS, 0.8);
}

#[test]
fn clearance_violation_is_an_error() {
    let mut spec = spec3(100.0, 0, 0.0, 0, 600.0, 300.0);
    spec.centre.radius_um = 20.0;
    spec.corner.radius_um = 20.0;
    spec.size.wall_um = 35.0;
    spec.size.interior_um = 40.0;
    Lobules::new(&spec).unwrap();
    let e = Lobules3d::new(&spec).unwrap_err();
    let message = e.to_string();
    let LobuleError::VesselsTooClose {
        clearance_um,
        required_um,
        a_at,
        b_at,
        ..
    } = e
    else {
        panic!("{e:?}")
    };
    assert!((clearance_um - 60.0).abs() <= 1e-9, "{clearance_um}");
    assert_eq!(required_um, 70.0);
    for z in [a_at[2], b_at[2]] {
        assert!((0.0..=600.0).contains(&z), "{z}");
    }
    assert!(
        message.contains("um are 60.00 um apart, less than 2 wall_um = 70.00 um"),
        "{message}"
    );
    // A clearance of 60 um is enough for walls of 29 um: the clearance passes, and the last
    // check, of wall_um against the radius (0.8 x 20 um), refuses them.
    spec.size.wall_um = 29.0;
    let e = Lobules3d::new(&spec).unwrap_err();
    assert!(
        e.to_string().contains("is more than 0.8 times the radius"),
        "{e}"
    );
}

#[test]
fn vessel_reaching_the_border_is_an_error() {
    // One lobule without jitter: the bisector with the ghost ring is sqrt(3) R / 2 = 259.81 um
    // from the central axis. A centre of 255 um passes the 2D check (it stays inside the cell)
    // but its wall is 4.81 um from the border, less than 2 wall_um = 10 um.
    let mut spec = spec3(300.0, 0, 0.0, 0, 600.0, 300.0);
    spec.centre.radius_um = 255.0;
    spec.corner.radius_um = 30.0;
    Lobules::new(&spec).unwrap();
    let e = Lobules3d::new(&spec).unwrap_err();
    let message = e.to_string();
    let LobuleError::VesselReachesBorder {
        vessel,
        at,
        border,
        clearance_um,
        required_um,
    } = e
    else {
        panic!("{e:?}")
    };
    assert_eq!((vessel.as_str(), border.as_str()), ("centre", "outer"));
    let expected = 3f64.sqrt() * 300.0 / 2.0 - 255.0;
    assert!((clearance_um - expected).abs() <= 1e-3, "{clearance_um}");
    assert_eq!(required_um, 10.0);
    assert!(
        at[0].hypot(at[1]) <= 1e-9 && (0.0..=600.0).contains(&at[2]),
        "{at:?}"
    );
    assert!(
        message.contains(
            "um is 4.81 um from the lateral border \"outer\", less than 2 wall_um = 10.00 um"
        ),
        "{message}"
    );
    // 10.8 um is enough; the portal tracts on the border are cut open by it, not refused.
    spec.centre.radius_um = 249.0;
    Lobules3d::new(&spec).unwrap();
}

#[test]
fn interior_portal_tract_reaching_the_border_is_an_error() {
    // Seven lobules without jitter, R 100: an interior corner is R from its central axis and 2 R
    // from the nearest ghost axis, so its border distance (d_g - d_t) / 2 is R / 2 and the wall
    // of the corner (8 um) is 42 um from the border, less than 2 wall_um = 50 um; the central
    // veins of ring 1 (10 um) keep sqrt(3) R / 2 - 10 = 76.6 um, and the portal tracts on the
    // border are cut open by it, not checked. So the refusal is of a corner.
    let mut spec = spec3(100.0, 1, 0.0, 0, 60.0, 30.0);
    spec.size.wall_um = 25.0;
    spec.size.interior_um = 25.0;
    Lobules::new(&spec).unwrap();
    let e = Lobules3d::new(&spec).unwrap_err();
    let LobuleError::VesselReachesBorder {
        vessel,
        at,
        clearance_um,
        required_um,
        ..
    } = e
    else {
        panic!("{e:?}")
    };
    assert_eq!(vessel, "corner");
    assert!((clearance_um - 42.0).abs() <= 1e-3, "{clearance_um}");
    assert_eq!(required_um, 50.0);
    assert!((at[0].hypot(at[1]) - 100.0).abs() <= 1e-9, "{at:?}");
    // 40 um walls pass the corners (42 >= 40); the central veins would need 76.6 >= 2 wall_um.
    // The border passes, and the last check, of wall_um against the radius (0.8 x 8 um),
    // refuses them.
    spec.size.wall_um = 20.0;
    let e = Lobules3d::new(&spec).unwrap_err();
    assert!(
        e.to_string().contains("is more than 0.8 times the radius"),
        "{e}"
    );
}

#[test]
fn clearance_refusals_say_whether_they_are_proven() {
    // A search which stops at its limit of splits refuses with a clearance it found, which may be
    // above the required one: the message says that it was not proven.
    let border = |clearance_um| LobuleError::VesselReachesBorder {
        vessel: "centre".into(),
        at: [0.0, 0.0, 10.0],
        border: "outer".into(),
        clearance_um,
        required_um: 10.0,
    };
    let close = border(4.0);
    assert_eq!(
        close.to_string(),
        "the wall of \"centre\" at (0, 0, 10) um is 4.00 um from the lateral border \"outer\", \
         less than 2 wall_um = 10.00 um"
    );
    let unproven = border(10.5);
    assert_eq!(
        unproven.to_string(),
        "the wall of \"centre\" at (0, 0, 10) um is 10.50 um from the lateral border \"outer\" \
         at the closest points found, but the search stopped at its limit of 2^20 splits before \
         it proved the clearance of 2 wall_um = 10.00 um"
    );
    let unproven = LobuleError::VesselBendsTooTightly {
        vessel: "corner".into(),
        at: [0.0; 3],
        radius_um: 20.5,
        required_um: 20.0,
    };
    assert_eq!(
        unproven.to_string(),
        "the axis of \"corner\" at (0, 0, 0) um bends with a radius of curvature of 20.50 um at \
         the tightest point found, but the search stopped at its limit of 2^20 splits before it \
         proved a radius of at least its radius plus 2 wall_um = 20.00 um"
    );
    let unproven = LobuleError::VesselsTooClose {
        a: "centre".into(),
        a_at: [0.0; 3],
        b: "corner".into(),
        b_at: [1.0, 2.0, 3.0],
        clearance_um: 10.0,
        required_um: 10.0,
    };
    assert_eq!(
        unproven.to_string(),
        "the walls of \"centre\" at (0, 0, 0) um and \"corner\" at (1, 2, 3) um are 10.00 um \
         apart at the closest points found, but the search stopped at its limit of 2^20 splits \
         before it proved the clearance of 2 wall_um = 10.00 um"
    );
}

#[test]
fn folding_axes_are_refused() {
    // Control heights closer than the jitter: the axes wander by up to 25 um every 20 or 30 um
    // of height and bend more tightly than their tubes (8 and 10 um) allow.
    for (rings, seed, height, spacing, wall) in [(0, 1, 60.0, 30.0, 5.0), (1, 2, 40.0, 20.0, 4.0)] {
        let mut spec = spec3(100.0, rings, 0.25, seed, height, spacing);
        spec.size.wall_um = wall;
        spec.size.interior_um = 12.0;
        let e = Lobules3d::new(&spec).unwrap_err();
        let message = e.to_string();
        let LobuleError::VesselBendsTooTightly {
            vessel,
            at,
            radius_um,
            required_um,
        } = e
        else {
            panic!("{e:?}")
        };
        let r = if vessel == "centre" { 10.0 } else { 8.0 };
        assert_eq!(required_um, r + 2.0 * wall);
        assert!(radius_um < required_um, "{radius_um}");
        assert!((0.0..=height).contains(&at[2]), "{at:?}");
        assert!(
            message.contains(&format!(
                "um bends with a radius of curvature of {radius_um:.2} um, less than its radius \
                 plus 2 wall_um = {required_um:.2} um"
            )),
            "{message}"
        );
    }
    // The same jitter over control heights 300 um apart bends gently.
    Lobules3d::new(&spec3(100.0, 0, 0.25, 1, 600.0, 300.0)).unwrap();
}

#[test]
fn invalid_input_is_an_error() {
    let spec = spec3(300.0, 0, 0.0, 0, 600.0, 0.5);
    assert_eq!(
        Lobules3d::new(&spec).unwrap_err().to_string(),
        "lobules: axial.height_um 600 over axial.spacing_um 0.5 gives 1200 intervals of the \
         control heights, more than 1000"
    );
    for (height, spacing) in [
        (f64::NAN, 300.0),
        (600.0, 0.0),
        (-1.0, 300.0),
        (600.0, 1e-300),
    ] {
        let spec = spec3(300.0, 0, 0.0, 0, height, spacing);
        assert!(
            matches!(Lobules3d::new(&spec), Err(LobuleError::InvalidLobules(_))),
            "{height} {spacing}"
        );
    }
    let mut spec = spec3(300.0, 0, 0.0, 0, 600.0, 300.0);
    spec.jitter = 0.3;
    assert!(matches!(
        Lobules3d::new(&spec),
        Err(LobuleError::InvalidLobules(_))
    ));
    for points in [
        vec![[1.0; 3]],
        vec![[0.0; 3], [0.0; 3]],
        vec![[0.0; 3], [f64::NAN; 3]],
    ] {
        assert!(matches!(
            Curve::new(points),
            Err(LobuleError::InvalidCurve(_))
        ));
    }
}
