//! The prism check of the flow (goal 3 of the 3D lobules): a 3D lobule with straight vessels (no
//! jitter, `testdata/studies/lobules3d/prism.scene.json`, `H` = 20 um high) is a prism of the 2D
//! lobule of the same plan and mesh sizes (`prism2d.scene.json`), so its z-independent Darcy
//! flow agrees with the 2D flow: the pressure at every node, the flows through the walls over
//! `H`, and the L2 norm of the conservative velocity over `sqrt(H)`, each within 1 % of the
//! largest magnitude of the 2D values of it, and the z component of the velocity within 1 % of
//! its norm. The largest pointwise difference of the velocity is printed, not gated: the
//! velocity is piecewise linear on two different meshes, so it measures their sizes, not the
//! prism.
//!
//! Each deviation is printed as a fraction of its bound. One process.

mod common;

use std::path::{Path, PathBuf};

use common::ceed;
use contracts::{LobuleSpec, MeshSource, Scene, Study};
use maps::{Maps, VertexMap};
use mesh::Mesh;
use mesher::{Lobules, Lobules3d};
use pde::Flow;
use petsc::Petsc;

/// The height of the prism, in um.
const H: f64 = 20.0;

/// The bound of each comparison, relative to the largest magnitude of the 2D values.
const BOUND: f64 = 0.01;

/// The file `file` of `testdata/studies/lobules3d`.
fn lobules3d(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/studies/lobules3d")
        .join(file)
}

/// The mesh of the scene `scene` (of `testdata/studies/lobules3d`), refined as
/// `prism_tracer.study.json` says, and the flow of the perfusion of that study on it, with the
/// zonation at the vertices as `slidesim run` computes it ([`Lobules::position`] in 2D,
/// [`Lobules3d::position`] in 3D).
fn flow(p: &Petsc, scene: &str) -> (Mesh, Flow) {
    let study = Study::load(lobules3d("prism_tracer.study.json")).unwrap();
    let scene = Scene::load(lobules3d(scene)).unwrap();
    let MeshSource::Lobules(spec) = &scene.mesh else {
        panic!("not a lobule scene: {scene:?}");
    };
    let mut maps = Maps::default();
    maps.insert_vertices(zonation(spec, scene.dimension));
    let mesh = Mesh::load(p, &scene, study.mesh.refinements, &mut |_| {}).unwrap();
    let flow = Flow::solve(&mesh, study.perfusion.as_ref().unwrap(), &maps, &ceed(), "").unwrap();
    (mesh, flow)
}

/// The zonation of the lobules `spec` at the vertices, in a scene of dimension `dimension`.
fn zonation(spec: &LobuleSpec, dimension: u8) -> VertexMap {
    let id = &spec.zonation.map;
    if dimension == 3 {
        let lobules = Lobules3d::new(spec).unwrap();
        VertexMap::new(id, move |x| lobules.position([x[0], x[1], x[2]]))
    } else {
        let lobules = Lobules::new(spec).unwrap();
        VertexMap::new(id, move |x| lobules.position([x[0], x[1]]))
    }
}

/// A triangle of the 2D flow: its vertices, the pressure at them, and the fluxes out through
/// its edges, `fluxes[i]` through the edge opposite vertex `i`.
struct Triangle {
    vertices: [[f64; 2]; 3],
    pressure: [f64; 3],
    fluxes: [f64; 3],
    area: f64,
}

impl Triangle {
    /// The barycentric coordinates of `x`.
    fn barycentric(&self, x: [f64; 2]) -> [f64; 3] {
        let [a, b, c] = self.vertices;
        let det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
        let l1 = ((x[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (x[1] - a[1])) / det;
        let l2 = ((b[0] - a[0]) * (x[1] - a[1]) - (x[0] - a[0]) * (b[1] - a[1])) / det;
        [1.0 - l1 - l2, l1, l2]
    }

    /// The P1 pressure at the barycentric coordinates `l`.
    fn pressure(&self, l: [f64; 3]) -> f64 {
        (0..3).map(|i| l[i] * self.pressure[i]).sum()
    }

    /// The point of the barycentric coordinates `l`.
    fn point(&self, l: [f64; 3]) -> [f64; 2] {
        let v = &self.vertices;
        [0, 1].map(|k| (0..3).map(|i| l[i] * v[i][k]).sum())
    }

    /// The lowest-order Raviart-Thomas field of the fluxes at `x`:
    /// `sum_i F_i (x - v_i) / (2 |T|)`, whose flux out through the edge opposite `v_i` is `F_i`.
    fn velocity(&self, x: [f64; 2]) -> [f64; 2] {
        [0, 1].map(|k| {
            (0..3)
                .map(|i| self.fluxes[i] * (x[k] - self.vertices[i][k]))
                .sum::<f64>()
                / (2.0 * self.area)
        })
    }
}

/// The barycentric coordinates `l` clamped to the triangle: negative ones to 0, the others
/// scaled to a sum of 1.
fn clamped(l: [f64; 3]) -> [f64; 3] {
    let l = l.map(|x| x.max(0.0));
    let sum: f64 = l.iter().sum();
    l.map(|x| x / sum)
}

/// The 2D flow as triangles, with a grid of buckets of their bounding boxes to find the
/// triangle of a point.
struct Plane {
    triangles: Vec<Triangle>,
    origin: [f64; 2],
    cell: f64,
    columns: usize,
    rows: usize,
    buckets: Vec<Vec<usize>>,
}

impl Plane {
    /// The triangles of the finest level of the 2D flow `flow`, with the pressure at their
    /// vertices and their facet fluxes (checked against [`Flow::velocity`] at the quadrature
    /// points).
    fn new(flow: &Flow) -> Plane {
        let disc = flow.discretization();
        let dm = disc.dm();
        let finest = flow.levels() - 1;
        let nodes = disc.node_coordinates();
        let pressure = flow
            .local_pressure()
            .unwrap()
            .with_array(<[f64]>::to_vec)
            .unwrap();
        let vertices = dm.depth_stratum(0).unwrap();
        let cells = dm.height_stratum(0).unwrap();
        let node_of = |point| dm.local_dofs(point).unwrap().start;
        let mut triangles = Vec::with_capacity(cells.len());
        for (cell, fluxes) in cells.clone().zip(flow.cell_fluxes(finest)) {
            let corners: Vec<_> = dm
                .closure(cell)
                .unwrap()
                .into_iter()
                .filter(|p| vertices.contains(p))
                .collect();
            assert_eq!(corners.len(), 3);
            // The vertex opposite each edge of the cone, in the order of the cone.
            let opposite: Vec<_> = dm
                .cone(cell)
                .unwrap()
                .into_iter()
                .map(|edge| {
                    let ends = dm.closure(edge).unwrap();
                    *corners.iter().find(|v| !ends.contains(v)).unwrap()
                })
                .collect();
            let x = |v| {
                let n = nodes[node_of(v)];
                [n[0], n[1]]
            };
            let v: [[f64; 2]; 3] = [0, 1, 2].map(|i| x(opposite[i]));
            let area = 0.5
                * ((v[1][0] - v[0][0]) * (v[2][1] - v[0][1])
                    - (v[2][0] - v[0][0]) * (v[1][1] - v[0][1]))
                    .abs();
            triangles.push(Triangle {
                vertices: v,
                pressure: [0, 1, 2].map(|i| pressure[node_of(opposite[i])]),
                fluxes: [fluxes[0], fluxes[1], fluxes[2]],
                area,
            });
        }

        // The Raviart-Thomas field of the fluxes is the conservative velocity of the flow.
        let points = disc.quadrature_points();
        let velocity = flow.velocity(finest);
        let per_cell = points.len() / triangles.len();
        let scale = velocity.iter().fold(0.0_f64, |m, u| m.max(norm(*u)));
        for (q, (x, u)) in points.iter().zip(velocity).enumerate() {
            let rt = triangles[q / per_cell].velocity([x[0], x[1]]);
            let difference = norm([rt[0] - u[0], rt[1] - u[1], u[2]]);
            assert!(
                difference <= 1e-9 * scale,
                "the fluxes give {rt:?} at {x:?}, the flow {u:?}"
            );
        }

        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for t in &triangles {
            for v in t.vertices {
                for k in 0..2 {
                    lo[k] = lo[k].min(v[k]);
                    hi[k] = hi[k].max(v[k]);
                }
            }
        }
        let cell = 8.0;
        let [columns, rows] = [0, 1].map(|k| ((hi[k] - lo[k]) / cell).floor() as usize + 1);
        let mut buckets = vec![Vec::new(); columns * rows];
        let index = |x: f64, k: usize, n: usize| (((x - lo[k]) / cell).floor() as usize).min(n - 1);
        for (i, t) in triangles.iter().enumerate() {
            let min = [0, 1].map(|k| t.vertices.iter().fold(f64::INFINITY, |m, v| m.min(v[k])));
            let max = [0, 1].map(|k| {
                t.vertices
                    .iter()
                    .fold(f64::NEG_INFINITY, |m, v| m.max(v[k]))
            });
            for r in index(min[1], 1, rows)..=index(max[1], 1, rows) {
                for c in index(min[0], 0, columns)..=index(max[0], 0, columns) {
                    buckets[r * columns + c].push(i);
                }
            }
        }
        Plane {
            triangles,
            origin: lo,
            cell,
            columns,
            rows,
            buckets,
        }
    }

    /// The triangle of `x` and the barycentric coordinates of `x` in it: the triangle which
    /// contains `x` (to rounding), else the nearest one, with the coordinates clamped to it
    /// (a point outside every triangle, on a wall chord of the other mesh).
    fn locate(&self, x: [f64; 2]) -> (&Triangle, [f64; 3]) {
        let [c, r] = [0, 1].map(|k| (x[k] - self.origin[k]) / self.cell);
        if c >= 0.0 && r >= 0.0 {
            let [c, r] = [c as usize, r as usize];
            if c < self.columns && r < self.rows {
                for &i in &self.buckets[r * self.columns + c] {
                    let t = &self.triangles[i];
                    let l = t.barycentric(x);
                    if l.iter().all(|&l| l >= -1e-12) {
                        return (t, l);
                    }
                }
            }
        }
        let distance = |t: &Triangle| {
            let p = t.point(clamped(t.barycentric(x)));
            (p[0] - x[0]).hypot(p[1] - x[1])
        };
        let t = self
            .triangles
            .iter()
            .min_by(|a, b| distance(a).total_cmp(&distance(b)))
            .unwrap();
        (t, clamped(t.barycentric(x)))
    }

    /// The P1 pressure at `x`.
    fn pressure(&self, x: [f64; 2]) -> f64 {
        let (t, l) = self.locate(x);
        t.pressure(l)
    }

    /// The conservative velocity at `x` (of its triangle, or at the clamped point of the
    /// nearest one).
    fn velocity(&self, x: [f64; 2]) -> [f64; 2] {
        let (t, l) = self.locate(x);
        t.velocity(t.point(l))
    }
}

fn norm(u: [f64; 3]) -> f64 {
    (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt()
}

/// The L2 norm of the components `components` of the conservative velocity of the finest level
/// of `flow`.
fn l2_norm(flow: &Flow, components: &[usize]) -> f64 {
    let weights = flow.discretization().quadrature_weights();
    let velocity = flow.velocity(flow.levels() - 1);
    weights
        .iter()
        .zip(velocity)
        .map(|(w, u)| w * components.iter().map(|&k| u[k] * u[k]).sum::<f64>())
        .sum::<f64>()
        .sqrt()
}

/// The deviation `deviation` against the bound `bound`: printed, and its fraction of the bound.
fn fraction(name: &str, deviation: f64, bound: f64) -> f64 {
    let fraction = deviation / bound;
    println!("{name}: deviation {deviation:.4e}, bound {bound:.4e}, fraction {fraction:.4}");
    fraction
}

#[test]
fn prism_flow_matches_2d() {
    let p = Petsc::init(&[]).unwrap();
    let (_mesh2, flow2) = flow(&p, "prism2d.scene.json");
    let (mesh3, flow3) = flow(&p, "prism.scene.json");
    assert_eq!(mesh3.dimension(), 3);
    let plane = Plane::new(&flow2);
    let disc3 = flow3.discretization();
    println!(
        "meshes: {} triangles, {} tetrahedra",
        plane.triangles.len(),
        disc3.dm().height_stratum(0).unwrap().len()
    );
    let mut fractions = Vec::new();

    // The pressure at every node of the 3D finest level against the P1 interpolant of the 2D
    // pressure at (x, y).
    let p2 = flow2
        .local_pressure()
        .unwrap()
        .with_array(<[f64]>::to_vec)
        .unwrap();
    let p2_max = p2.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let p3 = flow3
        .local_pressure()
        .unwrap()
        .with_array(<[f64]>::to_vec)
        .unwrap();
    let nodes3 = disc3.node_coordinates();
    assert_eq!(nodes3.len(), p3.len());
    let (pressure, at, values) = nodes3
        .iter()
        .zip(&p3)
        .map(|(x, &p)| {
            let q = plane.pressure([x[0], x[1]]);
            ((p - q).abs(), *x, [q, p])
        })
        .fold(
            (0.0, [0.0; 3], [0.0; 2]),
            |m, d| if d.0 > m.0 { d } else { m },
        );
    println!("pressure: largest deviation at {at:?} um, (2D, 3D) {values:?} Pa");
    let name = "pressure (Pa)".to_string();
    fractions.push((name.clone(), fraction(&name, pressure, BOUND * p2_max)));

    // The flows through the walls, over H.
    let (q2, q3) = (flow2.tag_flows(), flow3.tag_flows());
    let q2_max = q2.iter().fold(0.0_f64, |m, (_, q)| m.max(q.abs()));
    for tag in ["portal_wall", "central_wall"] {
        let of = |q: &[(String, f64)]| q.iter().find(|(t, _)| t == tag).unwrap().1;
        let (a, b) = (of(q2), of(q3));
        println!("flow {tag}: 2D {a:.6e} um^2/s, 3D / H {:.6e} um^2/s", b / H);
        let name = format!("flow {tag} (um^2/s)");
        fractions.push((
            name.clone(),
            fraction(&name, (b / H - a).abs(), BOUND * q2_max),
        ));
    }

    // The L2 norms of the conservative velocity, and its z component.
    let u2 = l2_norm(&flow2, &[0, 1]);
    let u3 = l2_norm(&flow3, &[0, 1, 2]);
    let u3_z = l2_norm(&flow3, &[2]);
    println!(
        "velocity L2 norms: 2D {u2:.6e}, 3D / sqrt(H) {:.6e}",
        u3 / H.sqrt()
    );
    let deviation = (u3 / H.sqrt() - u2).abs();
    for (name, deviation, bound) in [
        ("velocity L2 norm", deviation, BOUND * u2),
        ("velocity z L2 norm", u3_z, BOUND * u3),
    ] {
        fractions.push((name.to_string(), fraction(name, deviation, bound)));
    }

    // Reported, not gated: the largest pointwise difference at the 3D quadrature points.
    let velocity3 = flow3.velocity(flow3.levels() - 1);
    let u2_max = flow2
        .velocity(flow2.levels() - 1)
        .iter()
        .fold(0.0_f64, |m, u| m.max(norm(*u)));
    let pointwise = disc3
        .quadrature_points()
        .iter()
        .zip(velocity3)
        .map(|(x, u)| {
            let v = plane.velocity([x[0], x[1]]);
            norm([u[0] - v[0], u[1] - v[1], u[2]])
        })
        .fold(0.0, f64::max);
    println!(
        "velocity pointwise (not gated): largest difference {pointwise:.4e} um/s, {:.4} of the \
         largest 2D speed {u2_max:.4e} um/s",
        pointwise / u2_max
    );

    for (name, fraction) in fractions {
        assert!(
            fraction <= 1.0,
            "{name}: {fraction:.4} of the bound (see the output)"
        );
    }
}
