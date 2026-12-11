//! Tests of the 2D lobules' signed distances: the level set on the walls and the border, the
//! nearest vein of the wall distance, and the bounds of the tissue.

use contracts::{LobuleSpec, MeshSource, Scene};
use lobules::{Lobules, Vessel};

type P = [f64; 2];

/// The lobule demo's scene (`testdata/studies/lobules/scene.json`) with `rings` and `jitter`.
fn demo(rings: u32, jitter: f64) -> LobuleSpec {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/studies/lobules/scene.json"
    );
    let MeshSource::Lobules(spec) = Scene::load(path).unwrap().mesh else {
        panic!("the demo scene is a lobules scene");
    };
    LobuleSpec {
        rings,
        jitter,
        ..spec
    }
}

#[test]
fn the_2d_level_set_is_zero_on_the_walls_and_the_border() {
    let spec = demo(1, 0.1);
    let lobules = Lobules::new(&spec).unwrap();
    let rc = spec.centre.radius_um;
    let mut points: Vec<P> = Vec::new();
    // Points on each vein circle, every 10 degrees.
    for v in lobules.veins() {
        for k in 0..36 {
            let a = std::f64::consts::TAU * f64::from(k) / 36.0;
            points.push([v[0] + rc * a.cos(), v[1] + rc * a.sin()]);
        }
    }
    // The midpoints of the border's Voronoi edges between the corner holes, and every vertex of
    // the walls: the trimmed ends of the border edges, the arcs of the corners on the border and
    // the circles of the corners inside.
    let mut border = 0;
    for chain in &lobules.polygons().edges {
        if chain.tag == spec.outer_tag {
            let [a, b] = [chain.points[0], chain.points[1]];
            points.push([0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])]);
            border += 1;
        }
        points.extend(&chain.points);
    }
    assert_eq!(border, 18, "a ring of 7 lobules has 18 border edges");
    for x in points {
        let value = lobules.level_set(x);
        assert!(value.abs() <= 1e-9, "level set {value} at {x:?}");
    }
}

#[test]
fn the_2d_vessel_distance_names_the_nearest_vein() {
    let spec = demo(1, 0.1);
    let lobules = Lobules::new(&spec).unwrap();
    let v = lobules.veins()[0];
    let x = [v[0] + spec.centre.radius_um + 10.0, v[1]];
    let (distance, vessel) = lobules.vessel_distance(x);
    assert!((distance - 10.0).abs() <= 1e-12, "{distance}");
    assert_eq!(vessel, Vessel::Central(0));
    // Inside a vein the distance is negative.
    let (inside, vessel) = lobules.vessel_distance(v);
    assert_eq!(inside, -spec.centre.radius_um);
    assert_eq!(vessel, Vessel::Central(0));
    // At a corner, its portal tract.
    let c = lobules.corners()[3];
    let (inside, vessel) = lobules.vessel_distance(c);
    assert_eq!(inside, -spec.corner.radius_um);
    assert_eq!(vessel, Vessel::Portal(3));
}

#[test]
fn the_2d_bounds_hold_every_tissue_point() {
    let spec = demo(1, 0.1);
    let lobules = Lobules::new(&spec).unwrap();
    let [lo, hi] = lobules.bounds();
    let centre = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])];
    let half = [hi[0] - lo[0], hi[1] - lo[1]];
    let step = 2.0;
    let n = [0, 1].map(|d| (2.0 * half[d] / step).ceil() as i64);
    let mut tissue = 0usize;
    for i in 0..=n[0] {
        for j in 0..=n[1] {
            let x = [
                centre[0] - half[0] + step * i as f64,
                centre[1] - half[1] + step * j as f64,
            ];
            if lobules.level_set(x) > 0.0 {
                tissue += 1;
                let inside = (0..2).all(|d| lo[d] <= x[d] && x[d] <= hi[d]);
                assert!(
                    inside,
                    "a tissue point {x:?} outside the bounds {lo:?} {hi:?}"
                );
            }
        }
    }
    assert!(tissue > 100_000, "{tissue} tissue points on the grid");
}
