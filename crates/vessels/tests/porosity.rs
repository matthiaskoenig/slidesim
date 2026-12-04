//! The porosity field: the share of each tetrahedron that the lumina the mesh does not carve
//! take up, so that a solver has the right tissue volume where the geometry is not.

use std::collections::HashMap;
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

/// One arterial tree of a thick segment and a thin one behind it, with a terminal at the far end
/// of the thin one. A cutoff of 1000 um keeps the thick segment and drops the thin one, which is
/// then the only lumen the porosity has to account for.
fn thick_then_thin() -> VesselTrees {
    VesselTrees {
        trees: vec![RawTree {
            id: TreeId::A,
            is_inflow: true,
            root: Some([0.0, 0.0, 0.0]),
            segments: vec![
                segment([0.0, 0.0, 0.0], [10000.0, 0.0, 0.0], 2000.0),
                segment([10000.0, 0.0, 0.0], [20000.0, 0.0, 0.0], 200.0),
            ],
        }],
        terminals: vec![RawTerminal {
            tree: TreeId::A,
            row: 0,
            at: [20.0, 0.0, 0.0],
            pressure_pa: None,
            flow_um3_per_s: None,
            pressure_flow_um3_per_s: None,
        }],
        node_pressures_pa: HashMap::new(),
    }
}

/// A small regular tetrahedron of edge `h` um around `at`, as four vertices and one cell.
fn one_tetrahedron(at: [f64; 3], h: f64) -> (Vec<[f64; 3]>, Vec<[u32; 4]>) {
    let p = |d: [f64; 3]| [at[0] + d[0] * h, at[1] + d[1] * h, at[2] + d[2] * h];
    (
        vec![
            p([0.0, 0.0, 0.0]),
            p([1.0, 0.0, 0.0]),
            p([0.0, 1.0, 0.0]),
            p([0.0, 0.0, 1.0]),
        ],
        vec![[0, 1, 2, 3]],
    )
}

/// The box `[lo, hi]` as a grid of `n` cells per axis, each cube split into the six tetrahedra of
/// the Kuhn triangulation, which fills it exactly.
fn kuhn_grid(lo: [f64; 3], hi: [f64; 3], n: [usize; 3]) -> (Vec<[f64; 3]>, Vec<[u32; 4]>) {
    let step = [0, 1, 2].map(|k| (hi[k] - lo[k]) / n[k] as f64);
    let at = |i: usize, j: usize, k: usize| {
        [
            lo[0] + i as f64 * step[0],
            lo[1] + j as f64 * step[1],
            lo[2] + k as f64 * step[2],
        ]
    };
    let index = |i: usize, j: usize, k: usize| ((i * (n[1] + 1) + j) * (n[2] + 1) + k) as u32;
    let mut vertices = Vec::new();
    for i in 0..=n[0] {
        for j in 0..=n[1] {
            for k in 0..=n[2] {
                vertices.push(at(i, j, k));
            }
        }
    }
    // The six paths from (0,0,0) to (1,1,1) along the cube's edges, one tetrahedron each.
    const PATHS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut tetrahedra = Vec::new();
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                for path in PATHS {
                    let mut c = [0usize; 3];
                    let mut cell = [index(i, j, k); 4];
                    for (step, &axis) in path.iter().enumerate() {
                        c[axis] = 1;
                        cell[step + 1] = index(i + c[0], j + c[1], k + c[2]);
                    }
                    tetrahedra.push(cell);
                }
            }
        }
    }
    (vertices, tetrahedra)
}

/// Six times the volume of the tetrahedron `p`, which the Kuhn cells give positively oriented or
/// not; only the magnitude counts here.
fn volume6(p: [[f64; 3]; 4]) -> f64 {
    let d = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let (u, v, w) = (d(p[1], p[0]), d(p[2], p[0]), d(p[3], p[0]));
    (u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
        + u[2] * (v[0] * w[1] - v[1] * w[0]))
        .abs()
}

#[test]
fn a_tetrahedron_far_from_every_unmeshed_vessel_is_solid() {
    let vessels = Vessels::new(&thick_then_thin(), 1000.0, Some(200.0)).unwrap();
    let (vertices, tetrahedra) = one_tetrahedron([50000.0, 50000.0, 50000.0], 100.0);

    assert_eq!(vessels.porosity(&vertices, &tetrahedra), vec![1.0]);
}

#[test]
fn a_tetrahedron_inside_an_unmeshed_vessel_is_empty() {
    let vessels = Vessels::new(&thick_then_thin(), 1000.0, Some(200.0)).unwrap();
    // Well inside the thin segment, which runs from x = 10000 to 20000 um at a radius of 200.
    let (vertices, tetrahedra) = one_tetrahedron([15000.0, 0.0, 0.0], 50.0);

    assert_eq!(vessels.porosity(&vertices, &tetrahedra), vec![0.0]);
}

#[test]
fn a_capsule_a_bead_covers_is_not_counted_twice() {
    // A bead of 3000 um around the terminal at x = 20000 covers the thin segment from 17000 on,
    // and the mesh carves that: the porosity there is 1, because nothing is lost.
    let vessels = Vessels::new(&thick_then_thin(), 1000.0, Some(3000.0)).unwrap();
    let (vertices, tetrahedra) = one_tetrahedron([19000.0, 0.0, 0.0], 50.0);

    assert_eq!(vessels.porosity(&vertices, &tetrahedra), vec![1.0]);
    // Outside the bead the same segment is still lost.
    let (vertices, tetrahedra) = one_tetrahedron([15000.0, 0.0, 0.0], 50.0);
    assert_eq!(vessels.porosity(&vertices, &tetrahedra), vec![0.0]);
}

#[test]
fn the_porosity_accounts_for_the_unmeshed_volume() {
    let vessels = Vessels::new(&thick_then_thin(), 1000.0, Some(200.0)).unwrap();
    // A box around the thin segment, fine enough that its 200 um radius is resolved.
    let (vertices, tetrahedra) = kuhn_grid(
        [9000.0, -600.0, -600.0],
        [21000.0, 600.0, 600.0],
        [120, 12, 12],
    );

    let porosity = vessels.porosity(&vertices, &tetrahedra);
    assert_eq!(porosity.len(), tetrahedra.len());
    assert!(porosity.iter().all(|&p| (0.0..=1.0).contains(&p)));
    let lost: f64 = (tetrahedra.iter().zip(&porosity))
        .map(|(t, p)| (1.0 - p) * volume6(t.map(|v| vertices[v as usize])) / 6.0)
        .sum();

    // Against the Monte Carlo estimate of the same volume, which has an error of its own.
    let expected = vessels.unmeshed_volume_um3();
    assert!(expected > 0.0, "{expected}");
    assert!(
        (lost - expected).abs() <= 0.05 * expected,
        "the porosity accounts for {lost} um^3 of the {expected} um^3 the cutoff dropped"
    );
}
