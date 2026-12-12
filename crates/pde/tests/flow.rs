//! Tests of the steady Darcy perfusion [`Flow`] on the unit square and the unit cube: a uniform
//! flow, which P1 and the lowest-order Raviart-Thomas field represent exactly; convergence orders
//! of pressure and velocity (primal and conservative) against manufactured solutions, with
//! isotropic and anisotropic permeability, on tetrahedra, and on the tagged mesh with holes
//! `lobule_toy.msh` with a permeability which varies over the mesh; the conservation of the facet
//! fluxes, on triangles and on tetrahedra (pressure tags which meet, the small 3D lobule); the
//! permeability where the direction map has no gradient; and errors (a vertex where the boundary
//! touches itself in 3D, a terminal conductance, which a mesh has no terminals for). nextest runs
//! each test in its own process, so every test initializes PETSc once. `parallel_on_2_processes`
//! and `parallel_on_3_processes` run some of them again under `mpiexec`, and compare the results
//! with those of one process.
//!
//! The direction maps are test Zarr arrays over `unit_square.msh` (see `common`), and over
//! `lobule_toy.msh` for its test; on tetrahedra maps at the vertices.

mod common;

use std::collections::HashMap;
use std::f64::consts::PI;

use common::{CUBE_SIDES, PIXELS, Scratch, ceed, read_maps, unit_cube, unit_square};
use contracts::{Coefficient, Direction, Perfusion, PressureBoundary, TerminalTree};
use maps::{Maps, VertexMap};
use mesh::{Mesh, MeshError};
use pde::{Discretization, Flow, PdeError};
use petsc::{Petsc, Point};

/// The four sides of `unit_square.msh`.
const SIDES: [&str; 4] = ["left", "right", "top", "bottom"];

/// The refinements of the convergence tests: 4 levels, h from 1/8 to 1/64 (the mesh of
/// `unit_square.msh` has size 0.25).
const REFINEMENTS: [u32; 4] = [1, 2, 3, 4];

/// Set in the runs of `parallel_on_*_processes` under `mpiexec`: the results on one process.
const REFERENCE: &str = "VOXSTRATA_TEST_FLOW_REFERENCE";

/// The perfusion with viscosity `viscosity` (Pa*s), constant permeabilities `k_along` and
/// `k_across` (um^2) along the gradient of the map `direction` with `g0` (1/um), and the
/// pressures (Pa) of `boundaries`.
fn perfusion(
    viscosity: f64,
    [k_along, k_across]: [f64; 2],
    g0: f64,
    boundaries: &[(&str, f64)],
) -> Perfusion {
    Perfusion {
        viscosity,
        k_along: Some(Coefficient::Constant(k_along)),
        k_across: Coefficient::Constant(k_across),
        direction: Some(Direction {
            map: "direction".to_string(),
            g0,
        }),
        terminal_conductance_total_um3_per_s_pa: Default::default(),
        boundaries: boundaries
            .iter()
            .map(|&(tag, pressure)| PressureBoundary {
                tag: tag.to_string(),
                pressure,
            })
            .collect(),
    }
}

/// The flow of `perfusion` on `mesh` with the direction map `direction`, solved with the
/// default options.
fn solve(
    test: &str,
    mesh: &Mesh,
    perfusion: &Perfusion,
    direction: impl Fn([f64; 2]) -> f64,
) -> Result<Flow, PdeError> {
    let scratch = Scratch::new(test);
    let maps = read_maps(&[scratch.map("direction", PIXELS, direction)], mesh);
    Flow::solve(mesh, perfusion, &maps, &ceed(), "")
}

/// The point `x` of the plane.
fn xy([x, y, _]: [f64; 3]) -> [f64; 2] {
    [x, y]
}

/// The maps of a flow on `mesh` with the direction map `direction`: on a 2D mesh a test raster
/// over the unit square in `scratch` (of `[x, y, 0]`), on a 3D mesh a map at the vertices.
fn direction_maps(scratch: &Scratch, mesh: &Mesh, direction: fn([f64; 3]) -> f64) -> Maps {
    if mesh.dimension() == 3 {
        let mut maps = Maps::default();
        maps.insert_vertices(VertexMap::new("direction", move |x| {
            direction([x[0], x[1], x[2]])
        }));
        return maps;
    }
    let raster = scratch.map("direction", PIXELS, |[x, y]| direction([x, y, 0.0]));
    read_maps(&[raster], mesh)
}

/// The vector `[x, y]` of the plane in space, z = 0.
fn lift([x, y]: [f64; 2]) -> [f64; 3] {
    [x, y, 0.0]
}

/// The L2 norm of `velocity - exact` at the quadrature points of level `level` of `mesh`, by
/// the quadrature of a discretization of the level. Collective.
fn velocity_l2_error(
    mesh: &Mesh,
    level: usize,
    velocity: &[[f64; 3]],
    exact: impl Fn([f64; 3]) -> [f64; 3],
) -> f64 {
    let disc = Discretization::new(mesh, level, &ceed(), 1).unwrap();
    assert_eq!(velocity.len(), disc.num_quadrature_points());
    let local: f64 = velocity
        .iter()
        .zip(disc.quadrature_points())
        .zip(disc.quadrature_weights())
        .map(|((u, &x), w)| {
            let e = exact(x);
            w * ((u[0] - e[0]).powi(2) + (u[1] - e[1]).powi(2) + (u[2] - e[2]).powi(2))
        })
        .sum();
    disc.dm().comm().sum_real(local).unwrap().sqrt()
}

/// Asserts that the velocity of `flow`, conservative and primal, is `expected` at every
/// quadrature point of every level of `mesh`, within `1e-10`.
fn assert_uniform_velocity(mesh: &Mesh, flow: &Flow, expected: [f64; 3]) {
    for level in 0..mesh.levels().len() {
        let disc = Discretization::new(mesh, level, &ceed(), 1).unwrap();
        for velocity in [flow.velocity(level), flow.primal_velocity(level)] {
            assert_eq!(
                velocity.len(),
                disc.num_quadrature_points(),
                "level {level}"
            );
            for (u, x) in velocity.iter().zip(disc.quadrature_points()) {
                for c in 0..3 {
                    assert!(
                        (u[c] - expected[c]).abs() < 1e-10,
                        "level {level} at {x:?}: {u:?}, expected {expected:?}"
                    );
                }
            }
        }
    }
}

/// Asserts what the store of a run takes of the uniform flow `flow` on `mesh`: the pressure at
/// each local vertex of the finest level ([`Flow::vertex_pressure`]), gathered in the order of the
/// canonical mesh, is `1 - x` there, and the mean of the conservative velocity over each local
/// cell of the finest level ([`Flow::cell_velocity`]) is `expected`, within `1e-10`. Collective.
fn assert_uniform_store_view(mesh: &Mesh, flow: &Flow, expected: [f64; 3]) {
    let canonical = mesh.canonical().unwrap();
    let pressure = mesh
        .gather_vertex_values(&flow.vertex_pressure().unwrap())
        .unwrap();
    if let (Some(canonical), Some(pressure)) = (canonical, pressure) {
        assert_eq!(pressure.len(), canonical.vertex_count());
        for (v, p) in pressure.iter().enumerate() {
            let x = canonical.vertex(v)[0];
            assert!((p - (1.0 - x)).abs() < 1e-10, "at {x}: {p}");
        }
    }
    let cells = mesh.finest().height_stratum(0).unwrap().len();
    let velocity = flow.cell_velocity();
    assert_eq!(velocity.len(), cells);
    for u in velocity {
        for c in 0..3 {
            assert!(
                (u[c] - expected[c]).abs() < 1e-10,
                "{u:?}, expected {expected:?}"
            );
        }
    }
}

/// The facets of one level of a mesh (edges in 2D, triangles in 3D), to read the fluxes of a
/// flow: out of each local cell through the facets of its cone ([`Flow::cell_fluxes`]) and out of
/// the domain through each facet of the boundary ([`Flow::boundary_fluxes`]).
struct Facets {
    disc: Discretization,
    level: usize,
}

impl Facets {
    fn new(mesh: &Mesh, level: usize) -> Facets {
        Facets {
            disc: Discretization::new(mesh, level, &ceed(), 1).unwrap(),
            level,
        }
    }

    /// The fluxes of `flow` out of each local cell through the facets of its cone, checked to be
    /// one per local cell, with a fourth entry of 0 in 2D.
    fn cell_fluxes<'a>(&self, flow: &'a Flow) -> &'a [[f64; 4]] {
        let fluxes = flow.cell_fluxes(self.level);
        let cells = self.disc.dm().height_stratum(0).unwrap();
        assert_eq!(fluxes.len(), cells.len(), "level {}", self.level);
        if self.disc.dimension() == 2 {
            assert!(fluxes.iter().all(|f| f[3] == 0.0), "level {}", self.level);
        }
        fluxes
    }

    /// The fluxes of `flow` out of the domain through the facets of the boundary on this
    /// process, checked to be sorted by facet, each of one cell.
    fn boundary<'a>(&self, flow: &'a Flow) -> &'a [(Point, f64)] {
        let fluxes = flow.boundary_fluxes(self.level);
        assert!(fluxes.is_sorted_by_key(|(point, _)| *point));
        let dm = self.disc.dm();
        for (facet, _) in fluxes {
            assert_eq!(dm.support(*facet).unwrap().len(), 1, "facet {facet}");
        }
        fluxes
    }

    /// The mean of the conservative velocity of `flow` over each local cell from its fluxes alone,
    /// by the identity of the lowest-order Raviart-Thomas field (its normal component constant on
    /// each facet, its divergence constant in the cell): `|K| mean(u) = sum_f F_f (x_f - x_K)`,
    /// `F_f` the flux out through the facet `f` of the cone, `x_f` its centroid, `x_K` the
    /// centroid of the cell, `|K|` its measure (the sum of its quadrature weights).
    fn rt0_means(&self, flow: &Flow) -> Vec<[f64; 3]> {
        let dm = self.disc.dm();
        let dim = self.disc.dimension();
        let vertices = dm.depth_stratum(0).unwrap();
        let coordinate_dm = dm.coordinate_dm().unwrap();
        let coordinates = dm.local_coordinates().unwrap();
        let centroid = |point: Point| -> [f64; 3] {
            let corners: Vec<Point> = (dm.closure(point).unwrap().into_iter())
                .filter(|p| vertices.contains(p))
                .collect();
            let mut x = [0.0; 3];
            for &v in &corners {
                let i = coordinate_dm.local_dofs(v).unwrap().start;
                for c in 0..dim {
                    x[c] += coordinates[i + c] / corners.len() as f64;
                }
            }
            x
        };
        let q = self.disc.points_per_cell();
        let measures: Vec<f64> = (self.disc.quadrature_weights().chunks_exact(q))
            .map(|w| w.iter().sum())
            .collect();
        (dm.height_stratum(0).unwrap())
            .zip(self.cell_fluxes(flow))
            .zip(measures)
            .map(|((cell, fluxes), measure)| {
                let x_k = centroid(cell);
                let mut u = [0.0; 3];
                for (facet, flux) in dm.cone(cell).unwrap().into_iter().zip(fluxes) {
                    let x_f = centroid(facet);
                    for c in 0..3 {
                        u[c] += flux * (x_f[c] - x_k[c]) / measure;
                    }
                }
                u
            })
            .collect()
    }

    /// The largest absolute sum of the fluxes out of a local cell, and the largest absolute cell
    /// flux, of `flow`.
    fn cell_sums(&self, flow: &Flow) -> (f64, f64) {
        let cells = self.cell_fluxes(flow);
        let scale = cells.iter().flatten().fold(0.0_f64, |m, f| m.max(f.abs()));
        let worst = cells
            .iter()
            .map(|f| (f[0] + f[1] + f[2] + f[3]).abs())
            .fold(0.0, f64::max);
        (worst, scale)
    }

    /// The largest absolute sum of the fluxes of `flow` out of the two cells of an inner facet
    /// through it, over the inner facets of two local cells.
    fn worst_opposite(&self, flow: &Flow) -> f64 {
        let dm = self.disc.dm();
        let mut by_facet: HashMap<Point, Vec<f64>> = HashMap::new();
        for (cell, fluxes) in dm.height_stratum(0).unwrap().zip(self.cell_fluxes(flow)) {
            for (facet, flux) in dm.cone(cell).unwrap().into_iter().zip(fluxes) {
                by_facet.entry(facet).or_default().push(*flux);
            }
        }
        by_facet
            .values()
            .filter(|f| f.len() == 2)
            .map(|f| (f[0] + f[1]).abs())
            .fold(0.0, f64::max)
    }

    /// The facets of the boundary on this process the tag `tag` marks, with the flux of `flow`
    /// out of the domain through each; some on some process.
    fn tagged(&self, flow: &Flow, tag: &str) -> Vec<(Point, f64)> {
        let dm = self.disc.dm();
        let mut points = std::collections::BTreeSet::new();
        for value in dm.label_values(tag).unwrap() {
            points.extend(dm.stratum_points(tag, value).unwrap());
        }
        let tagged: Vec<(Point, f64)> = self
            .boundary(flow)
            .iter()
            .filter(|(facet, _)| points.contains(facet))
            .copied()
            .collect();
        assert!(
            dm.comm()
                .sum_int(tagged.len() as petsc::sys::PetscInt)
                .unwrap()
                > 0,
            "{tag}"
        );
        tagged
    }

    /// The flow of `flow` into the domain through the facets of the tag `tag`. Collective.
    fn inflow(&self, flow: &Flow, tag: &str) -> f64 {
        let local: f64 = self.tagged(flow, tag).iter().map(|(_, f)| -f).sum();
        self.disc.dm().comm().sum_real(local).unwrap()
    }

    /// The sum of the absolute fluxes of `flow` through the facets, each counted once: half the
    /// sum over the cells and the boundary. Collective.
    fn total(&self, flow: &Flow) -> f64 {
        let cells: f64 = self
            .cell_fluxes(flow)
            .iter()
            .flatten()
            .map(|f| f.abs())
            .sum();
        let boundary: f64 = self.boundary(flow).iter().map(|(_, f)| f.abs()).sum();
        let local = 0.5 * (cells + boundary);
        self.disc.dm().comm().sum_real(local).unwrap()
    }

    /// The coordinates of the vertices of the closure of `point`, in its order.
    fn corners(&self, point: Point) -> Vec<[f64; 3]> {
        let dm = self.disc.dm();
        let vertices = dm.depth_stratum(0).unwrap();
        let nodes = self.disc.node_coordinates();
        dm.closure(point)
            .unwrap()
            .into_iter()
            .filter(|p| vertices.contains(p))
            .map(|v| nodes[dm.local_dofs(v).unwrap().start])
            .collect()
    }

    /// For each local cell and each facet of its cone: the facet, its middle (the mean of its
    /// vertices) and the flux of `flow` through it in the direction of its reference normal,
    /// the normal whose first nonzero coordinate is positive (the same from both cells of the
    /// facet, and for the same facet of two meshes).
    fn by_facet(&self, flow: &Flow) -> Vec<(Point, [f64; 3], f64)> {
        let dm = self.disc.dm();
        let fluxes = self.cell_fluxes(flow);
        let mean = |x: &[[f64; 3]]| {
            [0, 1, 2].map(|c| x.iter().map(|p| p[c]).sum::<f64>() / x.len() as f64)
        };
        let mut facets = Vec::new();
        for (cell, flux) in dm.height_stratum(0).unwrap().zip(fluxes) {
            let centroid = mean(&self.corners(cell));
            for (i, facet) in dm.cone(cell).unwrap().into_iter().enumerate() {
                let x = self.corners(facet);
                let d = |k: usize| [0, 1, 2].map(|c| x[k][c] - x[0][c]);
                let normal = if x.len() == 2 {
                    let e = d(1);
                    [e[1], -e[0], 0.0]
                } else {
                    let (u, v) = (d(1), d(2));
                    [
                        u[1] * v[2] - u[2] * v[1],
                        u[2] * v[0] - u[0] * v[2],
                        u[0] * v[1] - u[1] * v[0],
                    ]
                };
                let scale = normal.iter().fold(0.0_f64, |m, n| m.max(n.abs()));
                let first = normal.iter().find(|n| n.abs() > 1e-9 * scale).unwrap();
                let reference = normal.map(|n| n * first.signum());
                let middle = mean(&x);
                let out: f64 = (0..3)
                    .map(|c| reference[c] * (middle[c] - centroid[c]))
                    .sum();
                facets.push((facet, middle, out.signum() * flux[i]));
            }
        }
        facets
    }
}

/// The flow from `left` (pressure 1 Pa) to `right` (0) with isotropic `k = 2` um^2 and
/// `mu = 1` Pa*s on the unit square at 2 refinements: `p = 1 - x`, `u = (2, 0)` um/s.
fn uniform(p: &Petsc) -> (Mesh, Flow) {
    let mesh = unit_square(p, 2);
    let perfusion = perfusion(1.0, [2.0, 2.0], 1e-6, &[("left", 1.0), ("right", 0.0)]);
    let flow = solve("uniform_flow", &mesh, &perfusion, |[x, y]| x + 0.5 * y).unwrap();
    (mesh, flow)
}

#[test]
fn uniform_flow() {
    let p = Petsc::init(&[]).unwrap();
    let (mesh, flow) = uniform(&p);
    assert_uniform_velocity(&mesh, &flow, [2.0, 0.0, 0.0]);
    assert_uniform_store_view(&mesh, &flow, [2.0, 0.0, 0.0]);

    // Through the left side 2 um^2/s flow in, through the right side out.
    let flows = flow.tag_flows();
    let tags: Vec<&str> = flows.iter().map(|(tag, _)| tag.as_str()).collect();
    assert_eq!(tags, ["left", "right"]);
    for ((tag, q), expected) in flows.iter().zip([2.0, -2.0]) {
        assert!((q - expected).abs() < 1e-10, "{tag}: {q}");
    }

    // The pressure at the nodes, the Dirichlet values included.
    let disc = flow.discretization();
    let nodes = disc.node_coordinates();
    let pressure = flow.local_pressure().unwrap();
    pressure
        .with_array(|values| {
            assert_eq!(values.len(), nodes.len());
            for (v, x) in values.iter().zip(nodes) {
                assert!((v - (1.0 - x[0])).abs() < 1e-10, "at {x:?}: {v}");
            }
        })
        .unwrap();
    assert!(flow.pressure_l2_error(|[x, _, _]| 1.0 - x).unwrap() < 1e-10);

    // The velocities projected to the nodes: 2 components of each of the conservative and the
    // primal velocity per node.
    let velocity = flow.nodal_velocity().unwrap();
    velocity
        .with_array(|values| {
            assert_eq!(values.len(), 4 * nodes.len());
            for u in values.as_chunks::<2>().0 {
                assert!((u[0] - 2.0).abs() < 1e-10 && u[1].abs() < 1e-10, "{u:?}");
            }
        })
        .unwrap();
}

/// Without a direction there is no map to orient the permeability along, and `K` is isotropic
/// `k_across * I`: the same uniform flow as `uniform_flow`, with a `k_along` that would give a
/// very different one if it were used, and solved with no maps at all.
#[test]
fn flow_without_a_direction_is_isotropic() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, 2);
    let mut perfusion = perfusion(1.0, [50.0, 2.0], 1e-6, &[("left", 1.0), ("right", 0.0)]);
    perfusion.direction = None;
    let maps = read_maps(&[], &mesh);
    let flow = Flow::solve(&mesh, &perfusion, &maps, &ceed(), "").unwrap();
    assert_uniform_velocity(&mesh, &flow, [2.0, 0.0, 0.0]);
}

/// A manufactured pressure on the unit square or the unit cube, Dirichlet values on all sides.
struct Manufactured {
    viscosity: f64,
    /// `k_along`, `k_across`.
    k: [f64; 2],
    /// `g0` of the direction.
    g0: f64,
    /// The direction map: a raster map on the unit square, a vertex map on the unit cube.
    direction: fn([f64; 3]) -> f64,
    /// The constant permeability tensor of `k` and `direction`, `[K00, K01, K02, K11, K12,
    /// K22]`.
    tensor: [f64; 6],
    pressure: fn([f64; 3]) -> f64,
    gradient: fn([f64; 3]) -> [f64; 3],
    /// The second derivatives `[p_xx, p_xy, p_xz, p_yy, p_yz, p_zz]`.
    hessian: fn([f64; 3]) -> [f64; 6],
    /// The mesh at each refinement of `refinements`, with the sides `sides`.
    mesh: fn(&Petsc, u32) -> Mesh,
    sides: &'static [&'static str],
    refinements: &'static [u32],
}

/// `g0` of the manufactured solutions on the unit square: far below the gradient of their
/// direction maps.
const G0: f64 = 1e-6;

/// `g0` (1/um) of the flows on the unit cube.
const G0_3D: f64 = 0.1;

/// The direction map of the flows on the unit cube, `x + 0.5 y + 0.25 z`.
fn direction_3d([x, y, z]: [f64; 3]) -> f64 {
    x + 0.5 * y + 0.25 * z
}

/// The permeability `K = k_across I + (k_along - k_across) g g^T / (|g|^2 + g0^2)` of the constant
/// gradient `g` of a direction map, `[K00, K01, K02, K11, K12, K22]`.
fn tensor([k_along, k_across]: [f64; 2], g0: f64, g: [f64; 3]) -> [f64; 6] {
    let s = (k_along - k_across) / (g[0] * g[0] + g[1] * g[1] + g[2] * g[2] + g0 * g0);
    let along = |i: usize, j: usize| s * g[i] * g[j];
    [
        k_across + along(0, 0),
        along(0, 1),
        along(0, 2),
        k_across + along(1, 1),
        along(1, 2),
        k_across + along(2, 2),
    ]
}

impl Manufactured {
    /// The harmonic `p = sin(pi x / 2) cosh(pi y / 2)` with isotropic `k = 2`, `mu = 1`.
    fn isotropic() -> Manufactured {
        Manufactured {
            viscosity: 1.0,
            k: [2.0, 2.0],
            g0: G0,
            direction: |[x, y, _]| x + 0.5 * y,
            tensor: [2.0, 0.0, 0.0, 2.0, 0.0, 2.0],
            pressure: |[x, y, _]| (PI * x / 2.0).sin() * (PI * y / 2.0).cosh(),
            gradient: |[x, y, _]| {
                let (a, b) = (PI * x / 2.0, PI * y / 2.0);
                [
                    PI / 2.0 * a.cos() * b.cosh(),
                    PI / 2.0 * a.sin() * b.sinh(),
                    0.0,
                ]
            },
            hessian: |[x, y, _]| {
                let (a, b) = (PI * x / 2.0, PI * y / 2.0);
                let c = PI * PI / 4.0;
                [
                    -c * a.sin() * b.cosh(),
                    c * a.cos() * b.sinh(),
                    0.0,
                    c * a.sin() * b.cosh(),
                    0.0,
                    0.0,
                ]
            },
            mesh: unit_square,
            sides: &SIDES,
            refinements: &REFINEMENTS,
        }
    }

    /// `p = sin(pi x) sin(pi y) + x` with `k_along = 3`, `k_across = 1` along the gradient
    /// `g = (1, 0.5)` of the map `x + 0.5 y`, `mu = 0.5`:
    /// `K = I + 2 g g^T / (|g|^2 + g0^2)`.
    fn anisotropic() -> Manufactured {
        Manufactured {
            viscosity: 0.5,
            k: [3.0, 1.0],
            g0: G0,
            direction: |[x, y, _]| x + 0.5 * y,
            tensor: tensor([3.0, 1.0], G0, [1.0, 0.5, 0.0]),
            pressure: |[x, y, _]| (PI * x).sin() * (PI * y).sin() + x,
            gradient: |[x, y, _]| {
                let (a, b) = (PI * x, PI * y);
                [PI * a.cos() * b.sin() + 1.0, PI * a.sin() * b.cos(), 0.0]
            },
            hessian: |[x, y, _]| {
                let (a, b) = (PI * x, PI * y);
                let c = PI * PI;
                [
                    -c * a.sin() * b.sin(),
                    c * a.cos() * b.cos(),
                    0.0,
                    -c * a.sin() * b.sin(),
                    0.0,
                    0.0,
                ]
            },
            mesh: unit_square,
            sides: &SIDES,
            refinements: &REFINEMENTS,
        }
    }

    /// On the unit cube of 2^3 cubes at 2 and 3 refinements (h 1/8 and 1/16, the meshes of
    /// `spatial_order_p1_3d` of `verification.rs`; from 1 refinement, h 1/4, the pressure is not
    /// yet at its order, 1.847 from 1 to 2): `p = sin(pi x) sin(pi y)
    /// sin(pi z) + x + 0.5 y` with `k_along = 3`, `k_across = 1` along the gradient
    /// `g = (1, 0.5, 0.25)` of the vertex map `x + 0.5 y + 0.25 z`, `g0 = 0.1`, `mu = 2`:
    /// `K = I + 2 g g^T / (|g|^2 + 0.01)`, all six entries nonzero.
    fn anisotropic_3d() -> Manufactured {
        Manufactured {
            viscosity: 2.0,
            k: [3.0, 1.0],
            g0: G0_3D,
            direction: direction_3d,
            tensor: tensor([3.0, 1.0], G0_3D, [1.0, 0.5, 0.25]),
            pressure: |[x, y, z]| (PI * x).sin() * (PI * y).sin() * (PI * z).sin() + x + 0.5 * y,
            gradient: |[x, y, z]| {
                let (s, c) = (
                    [x, y, z].map(|t| (PI * t).sin()),
                    [x, y, z].map(|t| (PI * t).cos()),
                );
                [
                    PI * c[0] * s[1] * s[2] + 1.0,
                    PI * s[0] * c[1] * s[2] + 0.5,
                    PI * s[0] * s[1] * c[2],
                ]
            },
            hessian: |[x, y, z]| {
                let (s, c) = (
                    [x, y, z].map(|t| (PI * t).sin()),
                    [x, y, z].map(|t| (PI * t).cos()),
                );
                let q = PI * PI;
                [
                    -q * s[0] * s[1] * s[2],
                    q * c[0] * c[1] * s[2],
                    q * c[0] * s[1] * c[2],
                    -q * s[0] * s[1] * s[2],
                    q * s[0] * c[1] * c[2],
                    -q * s[0] * s[1] * s[2],
                ]
            },
            mesh: |p, refinements| unit_cube(p, 2, refinements),
            sides: &CUBE_SIDES,
            refinements: &[2, 3],
        }
    }

    /// The velocity `-K grad p / mu`.
    fn velocity(&self, x: [f64; 3]) -> [f64; 3] {
        let [k00, k01, k02, k11, k12, k22] = self.tensor;
        let [px, py, pz] = (self.gradient)(x);
        [
            -(k00 * px + k01 * py + k02 * pz) / self.viscosity,
            -(k01 * px + k11 * py + k12 * pz) / self.viscosity,
            -(k02 * px + k12 * py + k22 * pz) / self.viscosity,
        ]
    }

    /// The source `-div(K grad p) / mu` (K constant).
    fn source(&self, x: [f64; 3]) -> f64 {
        let [k00, k01, k02, k11, k12, k22] = self.tensor;
        let [pxx, pxy, pxz, pyy, pyz, pzz] = (self.hessian)(x);
        -(k00 * pxx + 2.0 * k01 * pxy + k11 * pyy + 2.0 * (k02 * pxz + k12 * pyz) + k22 * pzz)
            / self.viscosity
    }

    /// The flow on `mesh`, with Dirichlet values from the pressure on all sides.
    fn solve(&self, test: &str, mesh: &Mesh) -> Flow {
        let boundaries: Vec<(&str, f64)> = self.sides.iter().map(|&side| (side, 0.0)).collect();
        let perfusion = perfusion(self.viscosity, self.k, self.g0, &boundaries);
        let scratch = Scratch::new(test);
        let maps = direction_maps(&scratch, mesh, self.direction);
        Flow::solve_manufactured(mesh, &perfusion, &maps, &ceed(), "", &self.pressure, &|x| {
            self.source(x)
        })
        .unwrap()
    }

    /// The L2 errors of the pressure, the primal velocity and the conservative velocity on the
    /// finest level at each of the refinements, and the results which `parallel_on_*_processes`
    /// compares between process counts: the L2 norms of pressure and velocities, the flows
    /// through the sides, and the sums of the facet fluxes (through each side, and of their
    /// absolute values).
    fn errors(&self, p: &Petsc, test: &str) -> (Vec<[f64; 3]>, Vec<f64>) {
        let mut errors = Vec::new();
        let mut results = Vec::new();
        for &refinements in self.refinements {
            let mesh = (self.mesh)(p, refinements);
            let flow = self.solve(test, &mesh);
            let finest = mesh.levels().len() - 1;
            let (primal, velocity) = (flow.primal_velocity(finest), flow.velocity(finest));
            errors.push([
                flow.pressure_l2_error(self.pressure).unwrap(),
                velocity_l2_error(&mesh, finest, primal, |x| self.velocity(x)),
                velocity_l2_error(&mesh, finest, velocity, |x| self.velocity(x)),
            ]);
            results.push(flow.pressure_l2_error(|_| 0.0).unwrap());
            results.push(velocity_l2_error(&mesh, finest, primal, |_| [0.0; 3]));
            results.push(velocity_l2_error(&mesh, finest, velocity, |_| [0.0; 3]));
            let flows: Vec<f64> = flow.tag_flows().iter().map(|&(_, q)| q).collect();
            self.assert_conserved(&flow, &flows);
            results.extend(flows);
            let facets = Facets::new(&mesh, finest);
            results.extend(self.sides.iter().map(|side| facets.inflow(&flow, side)));
            results.push(facets.total(&flow));
        }
        (errors, results)
    }

    /// Asserts that the flows `flows` through the sides balance the source: the inflow through
    /// the whole boundary is `-int f`, by the quadrature of the load, up to the residual of the
    /// solve.
    fn assert_conserved(&self, flow: &Flow, flows: &[f64]) {
        let disc = flow.discretization();
        let local: f64 = disc
            .quadrature_points()
            .iter()
            .zip(disc.quadrature_weights())
            .map(|(&x, w)| w * self.source(x))
            .sum();
        let source = disc.dm().comm().sum_real(local).unwrap();
        let inflow: f64 = flows.iter().sum();
        let scale = flows.iter().fold(source.abs(), |m, q| m.max(q.abs()));
        assert!(
            (inflow + source).abs() <= 1e-8 * scale,
            "inflow {inflow}, source {source}"
        );
    }
}

/// The orders of the errors `errors` (of the pressure, the primal velocity and the conservative
/// velocity, see [`Manufactured::errors`]) between successive refinements.
fn orders(errors: &[[f64; 3]]) -> Vec<[f64; 3]> {
    errors
        .windows(2)
        .map(|pair| {
            let order = [0, 1, 2].map(|i| (pair[0][i] / pair[1][i]).log2());
            println!(
                "errors {:?} -> {:?}: orders {:.3} (pressure), {:.3} (primal velocity), {:.3} \
                 (conservative velocity)",
                pair[0], pair[1], order[0], order[1], order[2]
            );
            order
        })
        .collect()
}

/// Asserts the orders of the pressure errors and the primal velocity errors between successive
/// refinements are at least `pressure_bound` (1.9 in 2D, 1.85 in 3D, where the meshes are
/// coarser) and `1 - 0.1`.
fn assert_orders(errors: &[[f64; 3]], pressure_bound: f64) {
    for [pressure, primal, _] in orders(errors) {
        assert!(pressure >= pressure_bound, "pressure order {pressure}");
        assert!(primal >= 0.9, "primal velocity order {primal}");
    }
}

/// Asserts the orders of the conservative velocity errors between successive refinements are at
/// least `1 - 0.1`.
fn assert_conservative_orders(errors: &[[f64; 3]]) {
    for [_, _, conservative] in orders(errors) {
        assert!(
            conservative >= 0.9,
            "conservative velocity order {conservative}"
        );
    }
}

#[test]
fn pressure_order_isotropic() {
    let p = Petsc::init(&[]).unwrap();
    let (errors, _) = Manufactured::isotropic().errors(&p, "pressure_order_isotropic");
    assert_orders(&errors, 1.9);
}

#[test]
fn pressure_order_anisotropic() {
    let p = Petsc::init(&[]).unwrap();
    let (errors, _) = Manufactured::anisotropic().errors(&p, "pressure_order_anisotropic");
    assert_orders(&errors, 1.9);
}

/// The edge of the square of `lobule_toy.msh` ([0, `LOBULE`] x [0, `LOBULE`] um, holes of radius
/// 20 um at (90, 90) and (310, 310) tagged `portal_wall` and `central_wall`, the outer boundary
/// `section_edge`).
const LOBULE: f64 = 400.0;

/// The tags of the boundary of `lobule_toy.msh`.
const LOBULE_TAGS: [&str; 3] = ["portal_wall", "central_wall", "section_edge"];

/// `k_along`, `k_across` (um^2) of the manufactured flow on `lobule_toy.msh`, with `mu = 1`.
const LOBULE_K: [f64; 2] = [3.0, 1.0];

/// `g0` (1/um) of the manufactured flow on `lobule_toy.msh`: as large as the gradient of its
/// direction map, so that the blend `w = |g|^2 / (|g|^2 + g0^2)` varies over the mesh (from
/// 1/2 at x = 0 to 5/6 at x = `LOBULE`).
const LOBULE_G0: f64 = 1.0 / LOBULE;

/// A manufactured flow on a tagged mesh with holes, `lobule_toy.msh`, with a permeability which
/// varies in direction and in strength: the direction map `m = (x/L)^2 + y/L` (L = `LOBULE`)
/// has the gradient `g = (2x/L^2, 1/L)`, which turns with x, and
/// `K = k_across I + w (k_along - k_across) t t^T = k_across I + b g g^T` with
/// `b = (k_along - k_across) / (|g|^2 + g0^2)`. The map's central differences on the raster
/// are exact for a quadratic, and their bilinear interpolation is exact for the linear `g`, so
/// voxstrata's `K` is this one at every point.
mod lobule {
    use std::f64::consts::PI;

    use super::{LOBULE as L, LOBULE_G0 as G0, LOBULE_K};

    pub fn map([x, y]: [f64; 2]) -> f64 {
        (x / L).powi(2) + y / L
    }

    fn map_gradient([x, _]: [f64; 2]) -> [f64; 2] {
        [2.0 * x / (L * L), 1.0 / L]
    }

    /// The Jacobian of `map_gradient`, `[[g0_x, g0_y], [g1_x, g1_y]]`.
    const MAP_HESSIAN: [[f64; 2]; 2] = [[2.0 / (L * L), 0.0], [0.0, 0.0]];

    /// `p = 100 (sin(pi x/L) sin(pi y/L) + x/L)` (Pa).
    pub fn pressure([x, y]: [f64; 2]) -> f64 {
        let (s, t) = (x / L, y / L);
        100.0 * ((PI * s).sin() * (PI * t).sin() + s)
    }

    fn pressure_gradient([x, y]: [f64; 2]) -> [f64; 2] {
        let (a, b) = (PI * x / L, PI * y / L);
        let c = 100.0 * PI / L;
        [c * a.cos() * b.sin() + 100.0 / L, c * a.sin() * b.cos()]
    }

    fn pressure_hessian([x, y]: [f64; 2]) -> [[f64; 2]; 2] {
        let (a, b) = (PI * x / L, PI * y / L);
        let c = 100.0 * (PI / L).powi(2);
        [
            [-c * a.sin() * b.sin(), c * a.cos() * b.cos()],
            [c * a.cos() * b.cos(), -c * a.sin() * b.sin()],
        ]
    }

    fn dot(a: [f64; 2], b: [f64; 2]) -> f64 {
        a[0] * b[0] + a[1] * b[1]
    }

    fn times(m: [[f64; 2]; 2], v: [f64; 2]) -> [f64; 2] {
        [dot(m[0], v), dot(m[1], v)]
    }

    /// `b` of `K = k_across I + b g g^T` and the gradient `g`.
    fn blend(x: [f64; 2]) -> (f64, [f64; 2]) {
        let g = map_gradient(x);
        let [k_along, k_across] = LOBULE_K;
        ((k_along - k_across) / (dot(g, g) + G0 * G0), g)
    }

    /// The velocity `-K grad p` (`mu = 1`).
    pub fn velocity(x: [f64; 2]) -> [f64; 2] {
        let (b, g) = blend(x);
        let gp = pressure_gradient(x);
        let k_across = LOBULE_K[1];
        let along = b * dot(g, gp);
        [
            -(k_across * gp[0] + along * g[0]),
            -(k_across * gp[1] + along * g[1]),
        ]
    }

    /// The source `-div(K grad p)` (`mu = 1`): with `F = k_across grad p + b (g . grad p) g`,
    /// `div F = k_across lap p + (grad b . g)(g . grad p)
    ///   + b (g . H g + g . J grad p + (g . grad p) tr J)`, `H` the Hessian of `p`, `J` that of
    /// the map, and `grad b = -2 (k_along - k_across) J g / (|g|^2 + g0^2)^2`.
    pub fn source(x: [f64; 2]) -> f64 {
        let (b, g) = blend(x);
        let [k_along, k_across] = LOBULE_K;
        let gp = pressure_gradient(x);
        let h = pressure_hessian(x);
        let j = MAP_HESSIAN;
        let denominator = dot(g, g) + G0 * G0;
        let grad_b = times(j, g).map(|v| -2.0 * (k_along - k_across) * v / denominator.powi(2));
        let div = k_across * (h[0][0] + h[1][1])
            + dot(grad_b, g) * dot(g, gp)
            + b * (dot(g, times(h, g)) + dot(g, times(j, gp)) + dot(g, gp) * (j[0][0] + j[1][1]));
        -div
    }
}

/// The errors of the manufactured flow of [`lobule`] on `lobule_toy.msh` at 0 to 3 refinements
/// (as [`Manufactured::errors`]), with the pressure fixed on both holes and the outer boundary;
/// asserts that the flows through the tags balance the source.
fn tagged_mesh_errors(p: &Petsc, test: &str) -> Vec<[f64; 3]> {
    let boundaries: Vec<(&str, f64)> = LOBULE_TAGS.iter().map(|&tag| (tag, 0.0)).collect();
    let perfusion = perfusion(1.0, LOBULE_K, LOBULE_G0, &boundaries);
    let mut errors = Vec::new();
    for refinements in 0..4 {
        let mesh = common::fixture_mesh(p, "lobule_toy.msh", refinements);
        let scratch = Scratch::new(test);
        // 2 um pixels over [-6, 410] um.
        let direction =
            scratch.map_on_grid("direction", [209, 209], 2.0, [-6.0, -6.0], lobule::map);
        let maps = read_maps(&[direction], &mesh);
        let flow = Flow::solve_manufactured(
            &mesh,
            &perfusion,
            &maps,
            &ceed(),
            "",
            &|x| lobule::pressure(xy(x)),
            &|x| lobule::source(xy(x)),
        )
        .unwrap();
        let finest = mesh.levels().len() - 1;
        errors.push([
            flow.pressure_l2_error(|x| lobule::pressure(xy(x))).unwrap(),
            velocity_l2_error(&mesh, finest, flow.primal_velocity(finest), |x| {
                lift(lobule::velocity(xy(x)))
            }),
            velocity_l2_error(&mesh, finest, flow.velocity(finest), |x| {
                lift(lobule::velocity(xy(x)))
            }),
        ]);
        // The flows through the three tags balance the source, `-int f`.
        let flows = flow.tag_flows();
        let tags: Vec<&str> = flows.iter().map(|(tag, _)| tag.as_str()).collect();
        assert_eq!(tags, LOBULE_TAGS);
        let disc = flow.discretization();
        let local: f64 = disc
            .quadrature_points()
            .iter()
            .zip(disc.quadrature_weights())
            .map(|(&x, w)| w * lobule::source(xy(x)))
            .sum();
        let source = disc.dm().comm().sum_real(local).unwrap();
        let inflow: f64 = flows.iter().map(|&(_, q)| q).sum();
        let scale = flows.iter().fold(source.abs(), |m, (_, q)| m.max(q.abs()));
        assert!(
            (inflow + source).abs() <= 1e-8 * scale,
            "inflow {inflow}, source {source}"
        );
    }
    errors
}

/// Darcy on a slideviz-like tagged mesh with holes (spec, verification item 2): pressure
/// Dirichlet values on both holes and the outer boundary, a permeability which turns and changes
/// its anisotropy over the mesh (see [`lobule`]): pressure O(h^2) and primal velocity O(h) on 4
/// levels (h about 20, 10, 5, 2.5 um), and the flows through the tags balance the source.
#[test]
fn pressure_order_on_tagged_mesh() {
    let p = Petsc::init(&[]).unwrap();
    assert_orders(
        &tagged_mesh_errors(&p, "pressure_order_on_tagged_mesh"),
        1.9,
    );
}

/// The conservative velocity converges at order 1 as the primal one, on the manufactured flows
/// of the `pressure_order_*` tests.
#[test]
fn conservative_velocity_order() {
    let p = Petsc::init(&[]).unwrap();
    let test = "conservative_velocity_order";
    for manufactured in [Manufactured::isotropic(), Manufactured::anisotropic()] {
        assert_conservative_orders(&manufactured.errors(&p, test).0);
    }
    assert_conservative_orders(&tagged_mesh_errors(&p, test));
}

/// The pressures of the perfusion through `lobule_toy.msh` (Pa): from the portal wall to the
/// central wall, no flow through the section edge.
const LOBULE_PRESSURES: [(&str, f64); 2] = [("portal_wall", 390.0), ("central_wall", 0.0)];

/// The flow through `lobule_toy.msh` refined `refinements` times, from the portal wall to the
/// central wall ([`LOBULE_PRESSURES`]), with the permeability of [`lobule`] (`mu = 1`): no
/// flow through the section edge.
fn lobule_flow(p: &Petsc, test: &str, refinements: u32) -> (Mesh, Flow) {
    let mesh = common::fixture_mesh(p, "lobule_toy.msh", refinements);
    let scratch = Scratch::new(test);
    let direction = scratch.map_on_grid("direction", [209, 209], 2.0, [-6.0, -6.0], lobule::map);
    let maps = read_maps(&[direction], &mesh);
    let perfusion = perfusion(1.0, LOBULE_K, LOBULE_G0, &LOBULE_PRESSURES);
    let flow = Flow::solve(&mesh, &perfusion, &maps, &ceed(), "").unwrap();
    (mesh, flow)
}

/// The anisotropic flow from `left` to `right` on the unit square refined twice, whose axes are
/// oblique to the sides: not uniform, no flow through `top` and `bottom`.
fn oblique_flow(p: &Petsc, test: &str) -> (Mesh, Flow) {
    let mesh = unit_square(p, 2);
    let perfusion = perfusion(1.0, [3.0, 1.0], G0, &[("left", 1.0), ("right", 0.0)]);
    let flow = solve(test, &mesh, &perfusion, |[x, y]| x + 0.5 * y).unwrap();
    (mesh, flow)
}

/// The flows of the tests of the edge fluxes, with the tags without pressure condition (walls).
fn conservation_cases(p: &Petsc, test: &str) -> Vec<(Mesh, Flow, Vec<&'static str>)> {
    let (mesh, flow) = lobule_flow(p, test, 1);
    let (square, oblique) = oblique_flow(p, test);
    vec![
        (mesh, flow, vec!["section_edge"]),
        (square, oblique, vec!["top", "bottom"]),
    ]
}

/// On every level, the fluxes through the three edges of each cell add up to zero (no sources
/// in the Darcy problem), to rounding.
#[test]
fn element_fluxes_sum_to_zero() {
    let p = Petsc::init(&[]).unwrap();
    for (mesh, flow, _) in conservation_cases(&p, "element_fluxes_sum_to_zero") {
        for level in 0..mesh.levels().len() {
            let (worst, scale) = Facets::new(&mesh, level).cell_sums(&flow);
            assert!(scale > 0.0);
            println!("level {level}: largest flux {scale:e}, largest cell sum {worst:e}");
            assert!(
                worst <= 1e-12 * scale,
                "level {level}: {worst:e} of {scale:e}"
            );
        }
    }
}

/// On every level, the flux through each edge of a tag without pressure condition is zero.
#[test]
fn no_flux_through_walls_without_pressure() {
    let p = Petsc::init(&[]).unwrap();
    for (mesh, flow, walls) in conservation_cases(&p, "no_flux_through_walls_without_pressure") {
        for level in 0..mesh.levels().len() {
            let facets = Facets::new(&mesh, level);
            for wall in &walls {
                for (edge, flux) in facets.tagged(&flow, wall) {
                    assert_eq!(flux, 0.0, "level {level}, {wall}, edge {edge}");
                }
            }
        }
    }
}

/// The edge fluxes through each pressure tag add up to its flow from the residual
/// ([`Flow::tag_flows`]): on the flows of [`conservation_cases`], and on the manufactured flow
/// with a source, whose four sides meet at corners (a corner counts for the side listed last).
#[test]
fn tag_flows_equal_edge_flux_sums() {
    let p = Petsc::init(&[]).unwrap();
    let test = "tag_flows_equal_edge_flux_sums";
    let mut cases: Vec<(Mesh, Flow)> = conservation_cases(&p, test)
        .into_iter()
        .map(|(mesh, flow, _)| (mesh, flow))
        .collect();
    let square = unit_square(&p, 2);
    let manufactured = Manufactured::anisotropic().solve(test, &square);
    cases.push((square, manufactured));
    for (mesh, flow) in &cases {
        let facets = Facets::new(mesh, mesh.levels().len() - 1);
        for (tag, q) in flow.tag_flows() {
            let sum = facets.inflow(flow, tag);
            println!("{tag}: tag flow {q:e}, edge flux sum {sum:e}");
            assert!(
                (sum - q).abs() <= 1e-10 * q.abs(),
                "{tag}: {sum} against {q}"
            );
        }
    }
}

/// `pinched.msh` refined once: the rectangle [0, 4] x [0, 2] um with two triangular holes
/// (`hole_wall`) which touch at (2, 1), where the boundary touches itself (two vertices there
/// after `Mesh::load`, one per fan of cells). The anisotropic permeability of the oblique flow
/// (map `x + 0.5 y`), with the pressures `pressures`.
fn pinched_flow(
    p: &Petsc,
    test: &str,
    pressures: &[(&str, f64)],
) -> Result<(Mesh, Flow), PdeError> {
    let mesh = common::fixture_mesh(p, "pinched.msh", 1);
    let scratch = Scratch::new(test);
    let direction = scratch.map_on_grid("direction", [45, 85], 0.05, [-0.1, -0.1], |[x, y]| {
        x + 0.5 * y
    });
    let maps = read_maps(&[direction], &mesh);
    let perfusion = perfusion(1.0, [3.0, 1.0], G0, pressures);
    let flow = Flow::solve(&mesh, &perfusion, &maps, &ceed(), "")?;
    Ok((mesh, flow))
}

/// The pressures of the flows of `pinched_boundary`: through the holes, and past them.
const PINCHED_PRESSURES: [&[(&str, f64)]; 2] = [
    &[("hole_wall", 1.0), ("left", 0.0), ("right", 0.0)],
    &[("left", 1.0), ("right", 0.0)],
];

/// A vertex where the boundary touches itself (two holes touching): with a pressure condition
/// on the holes, and with the holes as walls, on every level every cell conserves mass, the
/// walls have no flux, and the edge fluxes of each pressure tag add up to its flow.
#[test]
fn pinched_boundary() {
    let p = Petsc::init(&[]).unwrap();
    for (pressures, walls) in PINCHED_PRESSURES
        .iter()
        .zip([&["rim"][..], &["rim", "hole_wall"]])
    {
        let (mesh, flow) = pinched_flow(&p, "pinched_boundary", pressures).unwrap();
        for level in 0..mesh.levels().len() {
            let facets = Facets::new(&mesh, level);
            for wall in walls {
                for (_, flux) in facets.tagged(&flow, wall) {
                    assert_eq!(flux, 0.0, "level {level}, {wall}");
                }
            }
            let (worst, scale) = facets.cell_sums(&flow);
            println!("{pressures:?}, level {level}: largest flux {scale:e}, cell sum {worst:e}");
            assert!(
                worst <= 1e-12 * scale,
                "level {level}: {worst:e} of {scale:e}"
            );
        }
        let facets = Facets::new(&mesh, mesh.levels().len() - 1);
        for (tag, q) in flow.tag_flows() {
            let sum = facets.inflow(&flow, tag);
            assert!(
                (sum - q).abs() <= 1e-10 * q.abs(),
                "{tag}: {sum} against {q}"
            );
        }
    }
}

/// A pressure tag inside the domain (here on edges embedded in the mesh) is an error, naming the
/// tag: the equilibrated fluxes of the conservative velocity need the pressure tags on edges of
/// the boundary.
#[test]
fn pressure_tag_inside_the_domain_is_error() {
    let p = Petsc::init(&[]).unwrap();
    let pressures = [("left", 1.0), ("right", 0.0), ("inner_line", 0.5)];
    let e = pinched_flow(&p, "pressure_tag_inside_the_domain_is_error", &pressures).unwrap_err();
    let message = e.to_string();
    assert!(matches!(e, PdeError::Unsupported(_)), "{message}");
    assert!(message.contains("'inner_line'"), "{message}");
    assert!(message.contains("edges of the boundary"), "{message}");
}

#[test]
fn a_terminal_conductance_is_refused_on_a_mesh() {
    // A mesh has no vessel terminals: the conductance in series with their wells, which the
    // voxel engine's trees mode reads, is refused before anything is solved.
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, 0);
    let mut perfusion = perfusion(1.0, [2.0, 2.0], 1e-6, &[("left", 1.0), ("right", 0.0)]);
    (perfusion.terminal_conductance_total_um3_per_s_pa).insert(TerminalTree::A, 5.45e7);
    let test = "a_terminal_conductance_is_refused_on_a_mesh";
    let e = solve(test, &mesh, &perfusion, |[x, y]| x + 0.5 * y).unwrap_err();
    let message = e.to_string();
    assert!(matches!(e, PdeError::Unsupported(_)), "{message}");
    assert!(
        message.contains("perfusion.terminal_conductance_total_um3_per_s_pa"),
        "{message}"
    );
    assert!(message.contains("no vessel terminals"), "{message}");
}

/// The island of `island.msh`, um: the square [2.5, 3.5] x [1.5, 2.5], alone in a hole of the
/// rest of the mesh ([2, 4] x [1, 3]), so every point of the mesh in it is of the island.
const ISLAND: [[f64; 2]; 2] = [[2.5, 1.5], [3.5, 2.5]];

fn on_island([x, y]: [f64; 2]) -> bool {
    (ISLAND[0][0]..=ISLAND[1][0]).contains(&x) && (ISLAND[0][1]..=ISLAND[1][1]).contains(&y)
}

/// The anisotropic oblique flow (map `x + 0.5 y`) from `portal_wall` (1 Pa) to `central_wall`
/// (0 Pa) through the mesh `file` (`island.msh` or `island_removed.msh`) refined once.
fn island_flow(p: &Petsc, test: &str, file: &str) -> (Mesh, Flow) {
    let mesh = common::fixture_mesh(p, file, 1);
    let scratch = Scratch::new(test);
    let direction = scratch.map_on_grid("direction", [45, 65], 0.1, [-0.2, -0.2], |[x, y]| {
        x + 0.5 * y
    });
    let maps = read_maps(&[direction], &mesh);
    let pressures = [("portal_wall", 1.0), ("central_wall", 0.0)];
    let perfusion = perfusion(1.0, [3.0, 1.0], G0, &pressures);
    let flow = Flow::solve(&mesh, &perfusion, &maps, &ceed(), "").unwrap();
    (mesh, flow)
}

/// The values of `values` at the points `points`, by the bits of the coordinates of the point.
fn by_point<T: Copy, const N: usize>(points: &[[f64; N]], values: &[T]) -> HashMap<[u64; N], T> {
    assert_eq!(points.len(), values.len());
    points
        .iter()
        .zip(values)
        .map(|(x, &v)| (x.map(f64::to_bits), v))
        .collect()
}

/// The flux through each facet of the local cells of a level ([`Facets::by_facet`]), by the
/// middle of the facet in the plane, in the direction of its reference normal.
fn fluxes_by_middle(facets: &Facets, flow: &Flow) -> Vec<([f64; 2], f64)> {
    facets
        .by_facet(flow)
        .into_iter()
        .map(|(_, middle, flux)| (xy(middle), flux))
        .collect()
}

/// A floating island, a connected component of the mesh which no pressure tag reaches (its
/// boundary a wall without pressure), has pressure 0, and no flow: its velocities (conservative
/// and primal) and edge fluxes are 0, on every level. The rest of the mesh has the flow of the
/// mesh without the island, within 1e-12 (on one process: on several, the two meshes are
/// partitioned differently). The flow reports the island: one, of 1 um^2.
#[test]
fn island_has_zero_flow() {
    let p = Petsc::init(&[]).unwrap();
    let test = "island_has_zero_flow";
    let (mesh, flow) = island_flow(&p, test, "island.msh");
    let islands = flow.islands();
    assert_eq!(islands.count, 1, "{islands:?}");
    assert!((islands.area - 1.0).abs() < 1e-12, "{islands:?}");
    let disc = flow.discretization();
    let nodes = disc.node_coordinates();
    let pressure = flow.local_pressure().unwrap();
    let pressure = pressure.with_array(<[f64]>::to_vec).unwrap();
    let island_nodes = nodes.iter().filter(|&&x| on_island(xy(x))).count();
    let island_nodes = disc
        .dm()
        .comm()
        .sum_int(island_nodes as petsc::sys::PetscInt)
        .unwrap();
    assert!(island_nodes > 0);
    for (x, p) in nodes.iter().zip(&pressure) {
        if on_island(xy(*x)) {
            assert_eq!(*p, 0.0, "{x:?}");
        }
    }
    for level in 0..mesh.levels().len() {
        let points = Discretization::new(&mesh, level, &ceed(), 1).unwrap();
        let points = points.quadrature_points();
        for velocity in [flow.velocity(level), flow.primal_velocity(level)] {
            for (x, u) in points.iter().zip(velocity) {
                if on_island(xy(*x)) {
                    assert_eq!(*u, [0.0; 3], "level {level}, {x:?}");
                }
            }
        }
        for (middle, flux) in fluxes_by_middle(&Facets::new(&mesh, level), &flow) {
            if on_island(middle) {
                assert_eq!(flux, 0.0, "level {level}, {middle:?}");
            }
        }
    }
    let flows = flow.tag_flows();
    assert!(flows[0].1 > 0.0, "{flows:?}");

    let (removed_mesh, removed) = island_flow(&p, test, "island_removed.msh");
    assert_eq!(removed.islands().count, 0);
    assert_eq!(removed.islands().area, 0.0);
    if test_support::ranks() > 1 {
        return;
    }
    let close = |a: f64, b: f64, scale: f64| (a - b).abs() <= 1e-12 * scale;
    for ((tag, q), (other, q_removed)) in flows.iter().zip(removed.tag_flows()) {
        assert_eq!(tag, other);
        assert!(
            close(*q, *q_removed, flows[0].1),
            "{tag}: {q} against {q_removed}"
        );
    }
    let rest = removed.discretization();
    let rest_pressure = removed.local_pressure().unwrap();
    let rest_pressure = by_point(
        rest.node_coordinates(),
        &rest_pressure.with_array(<[f64]>::to_vec).unwrap(),
    );
    for (x, p) in nodes.iter().zip(&pressure) {
        if !on_island(xy(*x)) {
            let other = rest_pressure[&x.map(f64::to_bits)];
            assert!(close(*p, other, 1.0), "{x:?}: {p} against {other}");
        }
    }
    for level in 0..mesh.levels().len() {
        let points = Discretization::new(&mesh, level, &ceed(), 1).unwrap();
        let rest_points = Discretization::new(&removed_mesh, level, &ceed(), 1).unwrap();
        let rest_velocity = by_point(rest_points.quadrature_points(), removed.velocity(level));
        let scale = rest_velocity
            .values()
            .fold(0.0_f64, |m, u| m.max(u[0].abs()).max(u[1].abs()));
        for (x, u) in points.quadrature_points().iter().zip(flow.velocity(level)) {
            if !on_island(xy(*x)) {
                let other = rest_velocity[&x.map(f64::to_bits)];
                for c in 0..2 {
                    assert!(
                        close(u[c], other[c], scale),
                        "level {level}, {x:?}: {u:?}, {other:?}"
                    );
                }
            }
        }
        let rest_facets = Facets::new(&removed_mesh, level);
        let (points, fluxes): (Vec<_>, Vec<_>) =
            fluxes_by_middle(&rest_facets, &removed).into_iter().unzip();
        let rest_fluxes = by_point(&points, &fluxes);
        let scale = fluxes.iter().fold(0.0_f64, |m, f| m.max(f.abs()));
        for (middle, flux) in fluxes_by_middle(&Facets::new(&mesh, level), &flow) {
            if !on_island(middle) {
                let other = rest_fluxes[&middle.map(f64::to_bits)];
                assert!(
                    close(flux, other, scale),
                    "level {level}, {middle:?}: {flux}, {other}"
                );
            }
        }
    }
}

/// A pinned hierarchy ([`Discretization::pinned_hierarchy`]) of a mesh where no component has an
/// essential dof (here no essential tag at all) is an error on every process: nothing would be
/// left to solve for.
#[test]
fn nothing_but_floating_components_is_error() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = common::fixture_mesh(&p, "island.msh", 0);
    let e = Discretization::pinned_hierarchy(&mesh, &ceed(), 1, &[]).unwrap_err();
    let message = e.to_string();
    assert!(matches!(e, PdeError::Unsupported(_)), "{message}");
    assert!(message.contains("no connected component"), "{message}");
}

/// The velocity of every level is at the quadrature points of that level, in the layout of any
/// discretization of it (here one with the essential tags of a species): against the exact
/// velocity of the anisotropic manufactured flow there, the error falls with the mesh size
/// level by level, and is small, which a velocity of other points would not be.
#[test]
fn velocity_of_every_level_at_its_points() {
    let p = Petsc::init(&[]).unwrap();
    let manufactured = Manufactured::anisotropic();
    let mesh = unit_square(&p, 3);
    let flow = manufactured.solve("velocity_of_every_level_at_its_points", &mesh);
    let ceed = ceed();
    let mut errors = Vec::new();
    for level in 0..mesh.levels().len() {
        let species = Discretization::with_essential(&mesh, level, &ceed, 1, &["left"]).unwrap();
        let velocity = flow.velocity(level);
        assert_eq!(velocity.len(), species.num_quadrature_points());
        let local: f64 = velocity
            .iter()
            .zip(species.quadrature_points())
            .zip(species.quadrature_weights())
            .map(|((u, &x), w)| {
                let e = manufactured.velocity(x);
                w * ((u[0] - e[0]).powi(2) + (u[1] - e[1]).powi(2))
            })
            .sum();
        let error = species.dm().comm().sum_real(local).unwrap().sqrt();
        let norm = velocity_l2_error(&mesh, level, velocity, |_| [0.0; 3]);
        errors.push(error / norm);
    }
    println!("relative velocity errors by level: {errors:?}");
    for pair in errors.windows(2) {
        let order = (pair[0] / pair[1]).log2();
        assert!(order >= 0.9, "{errors:?}");
    }
    assert!(errors[1] < 0.15, "{errors:?}");
}

#[test]
fn isotropic_where_gradient_vanishes() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, 1);
    let test = "isotropic_where_gradient_vanishes";
    let (k_along, k_across) = (3.0, 1.0);
    let k = [k_along, k_across];
    let along_x = perfusion(1.0, k, G0, &[("left", 1.0), ("right", 0.0)]);
    let along_y = perfusion(1.0, k, G0, &[("bottom", 1.0), ("top", 0.0)]);
    // A constant map: K = k_across I, whichever way the pressure falls.
    let flow = solve(test, &mesh, &along_x, |_| 0.5).unwrap();
    assert_uniform_velocity(&mesh, &flow, [k_across, 0.0, 0.0]);
    let flow = solve(test, &mesh, &along_y, |_| 0.5).unwrap();
    assert_uniform_velocity(&mesh, &flow, [0.0, k_across, 0.0]);
    // A map of x: k_along along x (w = 1 / (1 + g0^2)), k_across along y.
    let w = 1.0 / (1.0 + G0 * G0);
    let flow = solve(test, &mesh, &along_x, |[x, _]| x).unwrap();
    assert_uniform_velocity(
        &mesh,
        &flow,
        [k_across + w * (k_along - k_across), 0.0, 0.0],
    );
    let flow = solve(test, &mesh, &along_y, |[x, _]| x).unwrap();
    assert_uniform_velocity(&mesh, &flow, [0.0, k_across, 0.0]);
}

#[test]
fn divergence_is_error() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, 2);
    let perfusion = perfusion(1.0, [3.0, 1.0], G0, &[("left", 1.0), ("right", 0.0)]);
    let scratch = Scratch::new("divergence_is_error");
    let maps = read_maps(
        &[scratch.map("direction", PIXELS, |[x, y]| x + 0.5 * y)],
        &mesh,
    );
    // One iteration does not reach the tolerance: the options are read under the prefix.
    let e = Flow::solve(&mesh, &perfusion, &maps, &ceed(), "-ksp_max_it 1").unwrap_err();
    let PdeError::SolveFailed { solve, reason } = &e else {
        panic!("expected a failed solve, got {e}");
    };
    assert_eq!(solve, "perfusion");
    assert!(reason.contains("DIVERGED_ITS"), "{e}");
    let message = e.to_string();
    assert!(
        message.starts_with("perfusion solve failed: KSP DIVERGED_ITS"),
        "{message}"
    );
    assert!(!message.contains("time integration"), "{message}");
    // The options lived as long as the solve.
    Flow::solve(&mesh, &perfusion, &maps, &ceed(), "").unwrap();
}

/// The options which make the coarse solver of the multigrid preconditioner diverge on its first
/// application, in the middle of a V-cycle: Richardson without a preconditioner, scaled so that
/// its residual grows, stopped when it has grown tenfold (`DIVERGED_DTOL`), with finite values.
const DIVERGING_COARSE_SOLVER: &str = "-mg_coarse_ksp_type richardson \
     -mg_coarse_ksp_richardson_scale 1000 -mg_coarse_ksp_divtol 10 -mg_coarse_ksp_max_it 5 \
     -mg_coarse_pc_type none";

/// A solver inside the multigrid preconditioner which fails in the middle of a V-cycle (here the
/// coarse solver) makes the pressure solve fail: an error naming the inner solve, and the flow
/// can be solved again. PETSc returns the error without restoring the state of the
/// preconditioner, so the solver must not be destroyed: this ended in a segmentation fault when
/// it was (`KSPDestroy`, `PCReset_MG`, `VecDestroy`).
#[test]
fn inner_solve_failure_is_error() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, 1);
    let perfusion = perfusion(1.0, [3.0, 1.0], G0, &[("left", 1.0), ("right", 0.0)]);
    let scratch = Scratch::new("inner_solve_failure_is_error");
    let maps = read_maps(
        &[scratch.map("direction", PIXELS, |[x, y]| x + 0.5 * y)],
        &mesh,
    );
    let e = Flow::solve(&mesh, &perfusion, &maps, &ceed(), DIVERGING_COARSE_SOLVER).unwrap_err();
    let PdeError::SolveFailed { solve, reason } = &e else {
        panic!("expected a failed solve, got {e}");
    };
    assert_eq!(solve, "perfusion");
    assert!(reason.contains("inner solve"), "{e}");
    assert!(reason.contains("DIVERGED_DTOL"), "{e}");
    Flow::solve(&mesh, &perfusion, &maps, &ceed(), "").unwrap();
}

#[test]
fn unknown_pressure_tag_lists_tags() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, 0);
    let perfusion = perfusion(1.0, [1.0, 1.0], G0, &[("left", 1.0), ("nowhere", 0.0)]);
    let e = solve(
        "unknown_pressure_tag_lists_tags",
        &mesh,
        &perfusion,
        |[x, _]| x,
    )
    .unwrap_err();
    assert!(
        matches!(&e, PdeError::Mesh(MeshError::UnknownTag { name, .. }) if name == "nowhere"),
        "{e}"
    );
    let message = e.to_string();
    for tag in ["nowhere", "left", "right", "top", "bottom", "domain"] {
        assert!(message.contains(tag), "{tag}: {message}");
    }
}

/// The flow of `perfusion` on the 3D mesh `mesh` with the direction map `direction` at the
/// vertices, solved with the default options.
fn solve_3d(mesh: &Mesh, perfusion: &Perfusion) -> Result<Flow, PdeError> {
    let mut maps = Maps::default();
    maps.insert_vertices(VertexMap::new("direction", |x| {
        direction_3d([x[0], x[1], x[2]])
    }));
    Flow::solve(mesh, perfusion, &maps, &ceed(), "")
}

/// Asserts that on every level of `mesh` the fluxes of `flow` out of each cell add up to at most
/// `1e-12` of the largest cell flux of the level, and that the two cells of each inner facet on
/// this process have opposite fluxes through it within the same bound.
fn assert_cells_conserve(mesh: &Mesh, flow: &Flow) {
    for level in 0..mesh.levels().len() {
        let facets = Facets::new(mesh, level);
        let (worst, scale) = facets.cell_sums(flow);
        let opposite = facets.worst_opposite(flow);
        println!(
            "level {level}: largest flux {scale:e}, cell sum {worst:e}, inner facet {opposite:e}"
        );
        assert!(scale > 0.0, "level {level}");
        assert!(
            worst <= 1e-12 * scale,
            "level {level}: {worst:e} of {scale:e}"
        );
        assert!(
            opposite <= 1e-12 * scale,
            "level {level}: {opposite:e} of {scale:e}"
        );
    }
}

/// The flow from `left` (pressure 1 Pa) to `right` (0) with isotropic `k = 2` um^2 and
/// `mu = 0.5` Pa*s on the unit cube of 2^3 cubes refined once: `p = 1 - x`, `u = (4, 0, 0)` um/s.
fn uniform_3d(p: &Petsc) -> (Mesh, Flow) {
    let mesh = unit_cube(p, 2, 1);
    let perfusion = perfusion(0.5, [2.0, 2.0], G0_3D, &[("left", 1.0), ("right", 0.0)]);
    let flow = solve_3d(&mesh, &perfusion).unwrap();
    (mesh, flow)
}

/// A uniform flow on tetrahedra, which P1 and the lowest-order Raviart-Thomas field represent
/// exactly: the conservative and the primal velocity are `(4, 0, 0)` on every level, 4 um^3/s
/// flow in through `left` and out through `right`, and no flux crosses a facet of the other
/// sides.
#[test]
fn uniform_flow_3d() {
    let p = Petsc::init(&[]).unwrap();
    let (mesh, flow) = uniform_3d(&p);
    assert_uniform_velocity(&mesh, &flow, [4.0, 0.0, 0.0]);
    assert_uniform_store_view(&mesh, &flow, [4.0, 0.0, 0.0]);
    for ((tag, q), expected) in flow.tag_flows().iter().zip([4.0, -4.0]) {
        assert!((q - expected).abs() <= 1e-10 * 4.0, "{tag}: {q}");
    }
    for level in 0..mesh.levels().len() {
        let facets = Facets::new(&mesh, level);
        for side in ["bottom", "top", "front", "back"] {
            for (facet, flux) in facets.tagged(&flow, side) {
                assert_eq!(flux, 0.0, "level {level}, {side}, facet {facet}");
            }
        }
    }
}

/// The anisotropic flow on the unit cube of 2^3 cubes refined once, with the permeability of
/// [`Manufactured::anisotropic_3d`] and the pressures `pressures`, without a source.
fn anisotropic_flow_3d(p: &Petsc, pressures: &[(&str, f64)]) -> (Mesh, Flow) {
    let mesh = unit_cube(p, 2, 1);
    let perfusion = perfusion(2.0, [3.0, 1.0], G0_3D, pressures);
    let flow = solve_3d(&mesh, &perfusion).unwrap();
    (mesh, flow)
}

/// The pressures of the anisotropic flow of the 3D tests from `left` to `right`.
const LEFT_TO_RIGHT: [(&str, f64); 2] = [("left", 1.0), ("right", 0.0)];

/// On every level of the anisotropic flow on tetrahedra, the fluxes out of each cell add up to
/// zero and the two cells of a facet have opposite fluxes through it, to rounding.
#[test]
fn cell_fluxes_sum_to_zero_3d() {
    let p = Petsc::init(&[]).unwrap();
    let (mesh, flow) = anisotropic_flow_3d(&p, &LEFT_TO_RIGHT);
    assert_cells_conserve(&mesh, &flow);
}

/// The principal permeabilities of the anisotropic flow on tetrahedra in every cell
/// ([`Flow::cell_permeability`]): along the constant gradient `g = (1, 0.5, 0.25)` of its direction
/// map `k_across + (k_along - k_across) |g|^2 / (|g|^2 + g0^2)`, across it `k_across`; those of
/// the isotropic uniform flow both `k`.
#[test]
fn principal_permeabilities_per_cell() {
    let p = Petsc::init(&[]).unwrap();
    let (mesh, flow) = anisotropic_flow_3d(&p, &LEFT_TO_RIGHT);
    let g2: f64 = 1.0 + 0.25 + 0.0625;
    let along = 1.0 + 2.0 * g2 / (g2 + G0_3D * G0_3D);
    let cells = mesh.finest().height_stratum(0).unwrap().len();
    assert_eq!(flow.cell_permeability().len(), cells);
    for k in flow.cell_permeability() {
        assert!(
            (k[0] - along).abs() < 1e-12 && (k[1] - 1.0).abs() < 1e-12,
            "{k:?}"
        );
    }
    let (_, flow) = uniform(&p);
    for k in flow.cell_permeability() {
        assert!(
            (k[0] - 2.0).abs() < 1e-12 && (k[1] - 2.0).abs() < 1e-12,
            "{k:?}"
        );
    }
}

/// The mean of the conservative velocity over each cell ([`Flow::cell_velocity`], what the store
/// of a run holds) is that of the Raviart-Thomas identity from the cell's fluxes
/// ([`Facets::rt0_means`]), in flows which vary from cell to cell: on the tagged mesh with holes
/// (2D) and the anisotropic flow between two adjacent sides of the unit cube (3D); within 1e-10 of
/// the largest velocity. Also on 2 processes (`parallel_on_2_processes`).
#[test]
fn cell_velocity_is_the_rt0_cell_mean() {
    let p = Petsc::init(&[]).unwrap();
    for (mesh, flow) in [
        lobule_flow(&p, "cell_velocity_is_the_rt0_cell_mean", 1),
        anisotropic_flow_3d(&p, &[("left", 1.0), ("bottom", 0.0)]),
    ] {
        let finest = mesh.levels().len() - 1;
        let expected = Facets::new(&mesh, finest).rt0_means(&flow);
        let means = flow.cell_velocity();
        assert_eq!(means.len(), expected.len());
        let scale = expected
            .iter()
            .flatten()
            .fold(0.0_f64, |m, u| m.max(u.abs()));
        let spread = expected.iter().map(|u| u[0]).fold(f64::NAN, f64::max)
            - expected.iter().map(|u| u[0]).fold(f64::NAN, f64::min);
        assert!(
            spread > 0.1 * scale,
            "a flow which varies: {spread} of {scale}"
        );
        for (cell, (u, e)) in means.iter().zip(&expected).enumerate() {
            for c in 0..3 {
                assert!(
                    (u[c] - e[c]).abs() <= 1e-10 * scale,
                    "cell {cell}: {u:?} against {e:?}"
                );
            }
        }
    }
}

/// The facet fluxes through each pressure tag of the anisotropic flow on tetrahedra add up to its
/// flow from the residual ([`Flow::tag_flows`]).
#[test]
fn tag_flows_equal_facet_flux_sums_3d() {
    let p = Petsc::init(&[]).unwrap();
    let (mesh, flow) = anisotropic_flow_3d(&p, &LEFT_TO_RIGHT);
    let facets = Facets::new(&mesh, mesh.levels().len() - 1);
    let flows = flow.tag_flows();
    let scale = flows.iter().fold(0.0_f64, |m, (_, q)| m.max(q.abs()));
    for (tag, q) in flows {
        let sum = facets.inflow(&flow, tag);
        println!("{tag}: tag flow {q:e}, facet flux sum {sum:e}");
        assert!((sum - q).abs() <= 1e-10 * scale, "{tag}: {sum} against {q}");
    }
}

/// Two pressure tags which meet along an edge, `left` (1 Pa) and `bottom` (0 Pa), the vertices
/// of the edge of the tag listed last: the flows balance, the facet fluxes of each tag add up to
/// its flow, and every cell conserves mass.
#[test]
fn adjacent_pressure_tags_3d() {
    let p = Petsc::init(&[]).unwrap();
    let (mesh, flow) = anisotropic_flow_3d(&p, &[("left", 1.0), ("bottom", 0.0)]);
    let flows = flow.tag_flows();
    let (q_left, q_bottom) = (flows[0].1, flows[1].1);
    println!("left {q_left:e}, bottom {q_bottom:e}");
    assert!(q_left > 0.0);
    assert!((q_left + q_bottom).abs() <= 1e-10 * q_left.abs());
    let facets = Facets::new(&mesh, mesh.levels().len() - 1);
    for (tag, q) in flows {
        let sum = facets.inflow(&flow, tag);
        assert!(
            (sum - q).abs() <= 1e-10 * q_left.abs(),
            "{tag}: {sum} against {q}"
        );
    }
    assert_cells_conserve(&mesh, &flow);
}

/// Five unit cubes of which the first, `[0, 1]^3`, and the last, `[1, 2] x [1, 2] x [0, 1]`,
/// touch only along the edge x = y = 1, 0 <= z <= 1, and are joined through the three others
/// around (1, 1, 1): at (1, 1, 0) the boundary touches itself, the cells around it are those of
/// the two cubes, not joined through a face. Pressure 1 Pa on the faces at x = 0 of the first,
/// 0 Pa on the faces at x = 2 of the last.
fn pinched_mesh_3d(p: &Petsc) -> Mesh {
    let cubes = [[0, 0, 0], [0, 0, 1], [0, 1, 1], [1, 1, 1], [1, 1, 0]];
    common::kuhn_cubes_tagged(p, &cubes, |[x, y, z], _| {
        if x == 0.0 && y < 1.0 && z < 1.0 {
            "left"
        } else if x == 2.0 && z < 1.0 {
            "right"
        } else {
            "wall"
        }
    })
}

/// A vertex where the boundary of a 3D mesh touches itself (its cells not connected through
/// their faces at it, which `Mesh::load` does not split in 3D): an error on every process, no
/// panic.
#[test]
fn pinched_vertex_3d_is_error() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = pinched_mesh_3d(&p);
    let e = solve_3d(&mesh, &perfusion(1.0, [1.0, 1.0], G0_3D, &LEFT_TO_RIGHT)).unwrap_err();
    let message = e.to_string();
    assert!(matches!(e, PdeError::Unsupported(_)), "{message}");
    assert!(
        message.contains("not connected through their faces"),
        "{message}"
    );
}

/// Cells which touch the rest of a 3D mesh only at a vertex (two unit cubes touching at
/// (1, 1, 1)) are of its connected component: a pressure tag on one cube leaves no island.
#[test]
fn cells_touching_at_a_vertex_are_one_component_3d() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = common::kuhn_cubes_tagged(&p, &[[0, 0, 0], [1, 1, 1]], |[x, _, _], _| {
        if x == 0.0 { "left" } else { "wall" }
    });
    let levels = Discretization::pinned_hierarchy(&mesh, &ceed(), 1, &["left"]).unwrap();
    let islands = levels.last().unwrap().floating();
    assert_eq!(islands.count, 0, "{islands:?}");
}

/// The Darcy flow through the small 3D lobule (`testdata/studies/lobules3d`): the scene meshed,
/// the perfusion of its study with the zonation of the 3D lobules as the direction: inflow
/// through `portal_wall`, outflow through `central_wall`, balanced; no flux through the facets
/// of `field_cut`; finite velocities; every cell conserves mass.
#[test]
fn flow_on_the_small_lobule_3d() {
    let p = Petsc::init(&[]).unwrap();
    let dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/lobules3d");
    let scene = contracts::Scene::load(dir.join("small.scene.json")).unwrap();
    let study = contracts::Study::load(dir.join("small.study.json")).unwrap();
    let contracts::MeshSource::Lobules(spec) = &scene.mesh else {
        panic!("not lobules: {:?}", scene.mesh);
    };
    let lobules = lobules::Lobules3d::new(spec).unwrap();
    let mut maps = Maps::default();
    maps.insert_vertices(VertexMap::new(&spec.zonation.map, move |x| {
        lobules.position([x[0], x[1], x[2]])
    }));
    let mesh = Mesh::load(&p, &scene, 0, &mut |_| {}).unwrap();
    let perfusion = study.perfusion.unwrap();
    let flow = Flow::solve(&mesh, &perfusion, &maps, &ceed(), "").unwrap();
    let cells = p
        .comm()
        .sum_int(mesh.finest().height_stratum(0).unwrap().len() as petsc::sys::PetscInt)
        .unwrap();
    let flows = flow.tag_flows();
    println!("{cells} tetrahedra, flows {flows:?}");
    let q = |tag: &str| flows.iter().find(|(t, _)| t == tag).unwrap().1;
    let (portal, central) = (q("portal_wall"), q("central_wall"));
    assert!(portal > 0.0 && central < 0.0, "{flows:?}");
    assert!((portal + central).abs() <= 1e-8 * portal, "{flows:?}");
    for level in 0..mesh.levels().len() {
        for (facet, flux) in Facets::new(&mesh, level).tagged(&flow, "field_cut") {
            assert_eq!(flux, 0.0, "level {level}, facet {facet}");
        }
        for velocity in [flow.velocity(level), flow.primal_velocity(level)] {
            assert!(velocity.iter().flatten().all(|u| u.is_finite()));
        }
    }
    assert_cells_conserve(&mesh, &flow);
}

/// The pressure converges at order 2 and the velocities (primal and conservative) at order 1 on
/// tetrahedra, against the anisotropic manufactured solution of
/// [`Manufactured::anisotropic_3d`] with all six entries of `K` nonzero, and the flows through
/// the sides balance the source.
#[test]
fn pressure_order_3d() {
    let p = Petsc::init(&[]).unwrap();
    let (errors, _) = Manufactured::anisotropic_3d().errors(&p, "pressure_order_3d");
    assert_orders(&errors, 1.85);
    assert_conservative_orders(&errors);
}

/// The results `parallel_on_*_processes` compares between process counts: of [`uniform`], of
/// the flow through `lobule_toy.msh` ([`lobule_flow`]), of the flows of `pinched_boundary`
/// ([`pinched_flow`]) and of the flow through `island.msh` ([`island_flow`]), the islands (their
/// number and area, each plus 1 for a relative comparison), the L2 norm of the pressure, the
/// L2 norms of the velocity (conservative and primal) and the sum of the absolute edge fluxes
/// on every level, the flows through the tags, and the sums of the edge fluxes through them on
/// the finest level; and those of the anisotropic manufactured solutions on the unit square and
/// on the unit cube (see [`Manufactured::errors`]).
fn parity_results(p: &Petsc) -> Vec<f64> {
    let mut results = Vec::new();
    let pinched =
        PINCHED_PRESSURES.map(|pressures| pinched_flow(p, "parity_pinched", pressures).unwrap());
    let island = island_flow(p, "parity_island", "island.msh");
    for (mesh, flow) in [uniform(p), lobule_flow(p, "parity_lobule", 1)]
        .into_iter()
        .chain(pinched)
        .chain([island])
    {
        let islands = flow.islands();
        results.push(islands.count as f64 + 1.0);
        results.push(islands.area + 1.0);
        results.push(flow.pressure_l2_error(|_| 0.0).unwrap());
        for level in 0..mesh.levels().len() {
            for velocity in [flow.velocity(level), flow.primal_velocity(level)] {
                results.push(velocity_l2_error(&mesh, level, velocity, |_| [0.0; 3]));
            }
            results.push(Facets::new(&mesh, level).total(&flow));
        }
        let facets = Facets::new(&mesh, mesh.levels().len() - 1);
        for (tag, q) in flow.tag_flows() {
            results.push(*q);
            results.push(facets.inflow(&flow, tag));
        }
    }
    let (_, anisotropic) = Manufactured::anisotropic().errors(p, "parity_anisotropic");
    results.extend(anisotropic);
    let (_, anisotropic_3d) = Manufactured::anisotropic_3d().errors(p, "parity_anisotropic_3d");
    results.extend(anisotropic_3d);
    results
}

/// Runs [`parity_results`] on one process, then the test `test` itself on `ranks` processes
/// with them in [`REFERENCE`], where it compares its results with them: within `1e-10`
/// relative. Then the other tests of the flow on `ranks` processes.
fn parity(ranks: usize, test: &str) {
    let p = Petsc::init(&[]).unwrap();
    let results = parity_results(&p);
    match std::env::var(REFERENCE) {
        Err(_) => {
            assert_eq!(test_support::ranks(), 1);
            // MPI is finalized before mpiexec starts.
            drop(p);
            let reference: Vec<String> = results.iter().map(|r| format!("{r:e}")).collect();
            let reference = reference.join(" ");
            println!("on one process: {reference}");
            test_support::parallel_with_env(ranks, &[test], &[(REFERENCE, &reference)]);
            test_support::parallel(
                ranks,
                &[
                    "uniform_flow",
                    "element_fluxes_sum_to_zero",
                    "no_flux_through_walls_without_pressure",
                    "tag_flows_equal_edge_flux_sums",
                    "pinched_boundary",
                    "pressure_tag_inside_the_domain_is_error",
                    "island_has_zero_flow",
                    "nothing_but_floating_components_is_error",
                    "velocity_of_every_level_at_its_points",
                    "isotropic_where_gradient_vanishes",
                    "divergence_is_error",
                    "unknown_pressure_tag_lists_tags",
                    "uniform_flow_3d",
                    "cell_velocity_is_the_rt0_cell_mean",
                    "cell_fluxes_sum_to_zero_3d",
                    "tag_flows_equal_facet_flux_sums_3d",
                    "pinched_vertex_3d_is_error",
                ],
            );
        }
        Ok(reference) => {
            let reference: Vec<f64> = reference.split(' ').map(|v| v.parse().unwrap()).collect();
            assert_eq!(results.len(), reference.len());
            for (i, (r, one)) in results.iter().zip(&reference).enumerate() {
                let difference = ((r - one) / one).abs();
                println!(
                    "result {i} on {} processes: {r:e}, on one: {one:e}, relative difference \
                     {difference:e}",
                    test_support::ranks()
                );
                assert!(difference <= 1e-10, "result {i}: {r} against {one}");
            }
        }
    }
}

#[test]
fn parallel_on_2_processes() {
    parity(2, "parallel_on_2_processes");
}

#[test]
fn parallel_on_3_processes() {
    parity(3, "parallel_on_3_processes");
}
