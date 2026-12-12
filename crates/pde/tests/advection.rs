//! Tests of advection by algebraic flux correction in [`Problem`], carried by the Darcy velocity
//! of a [`Flow`] on the unit square (and, in the tests `*_3d`, on the tetrahedra of the unit cube
//! and of the small 3D lobule): convergence orders against a manufactured solution from a cell
//! Peclet number below 1 to an advection-dominated one, a front without oscillations, the
//! inflow rule, the mass balance, and the agreement of results on several processes. nextest
//! runs each test in its own process, so every test initializes PETSc once.
//! `parallel_on_2_processes` and `parallel_on_3_processes` run some of them again under
//! `mpiexec`, and compare the results of the front with those of one process.
//!
//! The flows are uniform, which P1 pressures represent exactly (as `uniform_flow` of the tests
//! of the flow), scaled to the cell Peclet number wanted: `Pe = |u| h / (2 d)` for the
//! diffusion coefficient `d` and the nominal mesh size `h = 0.25 / 2^r` of `unit_square.msh`
//! refined `r` times (`0.5 / 2^r` of the unit cube of 2 cubes per side). The direction maps are
//! test Zarr arrays over the unit square, and maps at the vertices in 3D (see `common`).

mod common;

use std::f64::consts::PI;
use std::rc::Rc;

use common::{
    CUBE_SIDES, Scratch, ceed, map_of, read_maps, unit_cube, unit_cube_size, unit_square,
};
use contracts::{
    BoundarySpec, Coefficient, Condition, Direction, FieldSpec, Perfusion, Phase, PressureBoundary,
    SolverOptions, TimeSpec,
};
use maps::Maps;
use mesh::Mesh;
use pde::{
    BoundaryInflow, Discretization, Flow, Inputs, PdeError, PointData, Problem, Terms, Transport,
    UNTAGGED,
};
use petsc::Petsc;

/// The four sides of `unit_square.msh`, each of length 1.
const SIDES: [&str; 4] = ["left", "right", "top", "bottom"];

/// The diffusion coefficient of the convergence tests (um^2/s).
const D: f64 = 0.01;
/// The decay rate of the convergence tests (1/s).
const K: f64 = 0.5;
/// The porosity of the convergence tests.
const POROSITY: f64 = 0.5;

/// Options of the convergence tests: solver errors far below the discretization errors.
const ACCURATE: &str = "-ksp_rtol 1e-8 -ksp_atol 1e-12";
/// Options of the tests of the mass balance: it closes up to the residuals of the solves.
const CONSERVATIVE: &str = "-ksp_rtol 1e-12";

/// Set in the runs of `parallel_on_*_processes` under `mpiexec`: the results on one process.
const REFERENCE: &str = "VOXSTRATA_TEST_ADVECTION_REFERENCE";

/// The nominal mesh size of `unit_square.msh` refined `refinements` times.
fn mesh_size(refinements: u32) -> f64 {
    0.25 / f64::from(1 << refinements)
}

/// The speed for the cell Peclet number `peclet` with the diffusion coefficient `d` on the mesh
/// refined `refinements` times.
fn speed(peclet: f64, d: f64, refinements: u32) -> f64 {
    2.0 * d * peclet / mesh_size(refinements)
}

/// The perfusion of viscosity 1 Pa*s, permeabilities `k_along`, `k_across` (um^2) along the
/// gradient of the map `direction`, and the pressures (Pa) of `boundaries`.
fn perfusion([k_along, k_across]: [f64; 2], boundaries: &[(&str, f64)]) -> Perfusion {
    Perfusion {
        viscosity: 1.0,
        k_along: Some(Coefficient::Constant(k_along)),
        k_across: Coefficient::Constant(k_across),
        direction: Some(Direction {
            map: "direction".to_string(),
            g0: 1e-6,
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

/// The direction map of the flows, `x + 0.5 y + 0.25 z` (in 2D `x + 0.5 y`), for the cells of
/// this process.
fn direction_maps(scratch: &Scratch, mesh: &Mesh) -> Maps {
    map_of(scratch, mesh, "direction", |[x, y, z]| {
        x + 0.5 * y + 0.25 * z
    })
}

/// The uniform flow `a (1, 0.5)` (um/s): isotropic `k = a`, the pressure `-(x + 0.5 y)` fixed
/// on all four sides.
fn diagonal_flow(mesh: &Mesh, maps: &Maps, a: f64) -> Flow {
    let boundaries: Vec<(&str, f64)> = SIDES.iter().map(|&side| (side, 0.0)).collect();
    let pressure = |[x, y, _]: [f64; 3]| -(x + 0.5 * y);
    Flow::solve_manufactured(
        mesh,
        &perfusion([a, a], &boundaries),
        maps,
        &ceed(),
        "",
        &pressure,
        &|_| 0.0,
    )
    .unwrap()
}

/// The uniform flow `(a, 0)` (um/s), in 3D `(a, 0, 0)`, from `left` (pressure `a`) to `right`
/// (0), isotropic `k = 1`: no flow through the other sides.
fn flow_along_x(mesh: &Mesh, maps: &Maps, a: f64) -> Flow {
    let perfusion = perfusion([1.0, 1.0], &[("left", a), ("right", 0.0)]);
    Flow::solve(mesh, &perfusion, maps, &ceed(), "").unwrap()
}

fn dirichlet(tag: &str, value: f64) -> BoundarySpec {
    BoundarySpec {
        tag: tag.to_string(),
        condition: Condition::Dirichlet { value },
    }
}

/// A field `c` with advection, diffusion `d`, decay `k`, porosity `phi`, no source and initial
/// value 0, and the conditions `boundaries`.
fn field(d: f64, k: f64, phi: f64, boundaries: Vec<BoundarySpec>) -> FieldSpec {
    FieldSpec {
        id: "c".to_string(),
        diffusion: Coefficient::Constant(d),
        decay: Coefficient::Constant(k),
        source: Coefficient::Constant(0.0),
        porosity: Coefficient::Constant(phi),
        phase: Phase::Blood,
        advection: true,
        initial: 0.0,
        boundaries,
    }
}

fn fixed(end: f64, dt: f64) -> TimeSpec {
    TimeSpec {
        end,
        dt,
        adaptive: false,
        outputs: Vec::new(),
    }
}

fn phi([x, y, _]: [f64; 3]) -> f64 {
    (PI * x).sin() * (PI * y).sin()
}

/// The source `f` of `phi c_t + u . grad c - div(phi d grad c) + phi k c = phi f` for
/// `c = sin(pi x) sin(pi y) e^-t` with the velocity `u`, the porosity [`POROSITY`], `d = D` and
/// `k = K`, at `x` and `t = 0`: it scales with `e^-t`.
fn manufactured_source(u: [f64; 2], x: [f64; 3]) -> f64 {
    let [px, py] = [PI * x[0], PI * x[1]];
    let grad = [PI * px.cos() * py.sin(), PI * px.sin() * py.cos()];
    let advection = u[0] * grad[0] + u[1] * grad[1];
    (K - 1.0 + 2.0 * PI * PI * D) * phi(x) + advection / POROSITY
}

/// `sin(pi x) sin(pi y) sin(pi z)`, zero on the six sides of the unit cube.
fn phi_3d([x, y, z]: [f64; 3]) -> f64 {
    phi([x, y, z]) * (PI * z).sin()
}

/// The source of [`manufactured_source`] for `c = phi_3d(x) e^-t` and the velocity `u`.
fn manufactured_source_3d(u: [f64; 3], x: [f64; 3]) -> f64 {
    let [s, c] = [x.map(|x| (PI * x).sin()), x.map(|x| (PI * x).cos())];
    let grad = [
        PI * c[0] * s[1] * s[2],
        PI * s[0] * c[1] * s[2],
        PI * s[0] * s[1] * c[2],
    ];
    let advection: f64 = (0..3).map(|i| u[i] * grad[i]).sum();
    (K - 1.0 + 3.0 * PI * PI * D) * phi_3d(x) + advection / POROSITY
}

/// The time step of the convergence tests: a power of 2, so that the times `n DT` are exact.
const DT: f64 = 1.0 / 64.0;

/// The refinements of the convergence tests.
const REFINEMENTS: [u32; 3] = [1, 2, 3];

/// The L2 errors at t = 1 of `c = sin(pi x) sin(pi y) e^-t` (zero on the four sides) on each of
/// [`REFINEMENTS`], carried by the uniform flow `a (1, 0.5)` with `a` for the cell Peclet
/// number `peclet` on the mesh refined `at` times (the speed is the same on every mesh, so the
/// Peclet number halves with each refinement).
fn advection_errors(p: &Petsc, test: &str, peclet: f64, at: u32) -> Vec<f64> {
    let a = speed(peclet, D, at) / 1.25_f64.sqrt();
    let u = [a, 0.5 * a];
    let scratch = Scratch::new(test);
    let boundaries = SIDES.iter().map(|side| dirichlet(side, 0.0)).collect();
    let field = field(D, K, POROSITY, boundaries);
    REFINEMENTS
        .iter()
        .map(|&refinements| {
            let mesh = unit_square(p, refinements);
            let maps = direction_maps(&scratch, &mesh);
            let flow = diagonal_flow(&mesh, &maps, a);
            manufactured_error(&mesh, &maps, &flow, &field, phi, |x| {
                manufactured_source(u, x)
            })
        })
        .collect()
}

/// The L2 errors at t = 1 of `c = sin(pi x) sin(pi y) sin(pi z) e^-t` (zero on the six sides)
/// on `unit_cube(p, 2, r)` for each `r` of `refinements`, carried by the uniform flow
/// `(a, 0, 0)` from `left` to `right` with `a` for the cell Peclet number `peclet` on the mesh
/// refined `at` times.
fn advection_errors_3d(
    p: &Petsc,
    test: &str,
    peclet: f64,
    at: u32,
    refinements: &[u32],
) -> Vec<f64> {
    let a = 2.0 * D * peclet / unit_cube_size(2, at);
    let u = [a, 0.0, 0.0];
    let scratch = Scratch::new(test);
    let boundaries = CUBE_SIDES.iter().map(|side| dirichlet(side, 0.0)).collect();
    let field = field(D, K, POROSITY, boundaries);
    refinements
        .iter()
        .map(|&refinements| {
            let mesh = unit_cube(p, 2, refinements);
            let maps = direction_maps(&scratch, &mesh);
            let flow = flow_along_x(&mesh, &maps, a);
            manufactured_error(&mesh, &maps, &flow, &field, phi_3d, |x| {
                manufactured_source_3d(u, x)
            })
        })
        .collect()
}

/// The L2 error at t = 1 of `c = exact(x) e^-t` on `mesh`, `field` carried by `flow`, with the
/// source `source(x) e^-t` set before each step of [`DT`] to its value at the end of the step,
/// where the BDF2 residual takes it.
fn manufactured_error(
    mesh: &Mesh,
    maps: &Maps,
    flow: &Flow,
    field: &FieldSpec,
    exact: fn([f64; 3]) -> f64,
    source: impl Fn([f64; 3]) -> f64,
) -> f64 {
    let inputs = Inputs {
        maps,
        flow: Some(flow),
    };
    let mut problem = Problem::new(
        mesh,
        field,
        &fixed(1.0, DT),
        &ceed(),
        &common::parallel(),
        &SolverOptions::with_petsc_options(ACCURATE),
        &inputs,
    )
    .unwrap();
    problem.set_initial_condition(exact).unwrap();
    let points = problem.discretization().quadrature_points().to_vec();
    let source: Vec<f64> = points.iter().map(|&x| source(x)).collect();
    let steps = (1.0 / DT) as u32;
    for n in 1..=steps {
        let t = f64::from(n) * DT;
        for (f, g) in problem.source_mut().iter_mut().zip(&source) {
            *f = g * (-t).exp();
        }
        problem.step_to(t).unwrap();
    }
    assert_eq!(problem.time(), 1.0);
    problem.l2_error(|x, t| exact(x) * (-t).exp()).unwrap()
}

/// Asserts the orders of `errors` between successive refinements are at least `min`.
fn assert_orders(errors: &[f64], min: f64) {
    let orders: Vec<f64> = errors.windows(2).map(|w| (w[0] / w[1]).log2()).collect();
    println!("errors {errors:?}, orders {orders:?}");
    for order in &orders {
        assert!(
            *order >= min,
            "order {order} below {min}: errors {errors:?}"
        );
    }
}

/// Cell Peclet numbers 0.5, 0.25, 0.125: below 1 on every mesh, where the rate is that of the
/// Galerkin method, 2: algebraic flux correction lets the fluxes through where the solution is
/// smooth (orders 1.98 and 1.96; SUPG had 1.98 and 2.00).
#[test]
fn orders_low_peclet() {
    let p = Petsc::init(&[]).unwrap();
    assert_orders(&advection_errors(&p, "orders_low_peclet", 0.5, 1), 1.9);
}

/// The speed of the cell Peclet number 0.5 on the unit cube of 2 cubes per side refined once,
/// carried along `x`, on that cube refined 2 and 3 times (the nominal mesh sizes 1/8 and 1/16,
/// the cell Peclet numbers 0.25 and 0.125): the rate of the Galerkin method, 2, on tetrahedra too
/// (order 1.92; the meshes are coarser than those of [`orders_low_peclet`]). The mesh refined
/// once, 4 cubes per side, is before the asymptotic range (order 1.60 from it to the next), as in
/// the order of diffusion on tetrahedra.
#[test]
fn orders_low_peclet_3d() {
    let p = Petsc::init(&[]).unwrap();
    let errors = advection_errors_3d(&p, "orders_low_peclet_3d", 0.5, 1, &[2, 3]);
    assert_orders(&errors, 1.8);
}

/// Cell Peclet numbers 400, 200, 100. For this smooth solution the orders are 2.33 and 2.57
/// under algebraic flux correction (SUPG had 2.19 and 2.11): the limiter leaves the fluxes where
/// the solution is smooth, the low-order operator of order 1 only near the extrema. The bound 1.4
/// catches a scheme which falls back to the low-order operator (order 1).
#[test]
fn orders_high_peclet() {
    let p = Petsc::init(&[]).unwrap();
    assert_orders(&advection_errors(&p, "orders_high_peclet", 100.0, 3), 1.4);
}

/// The refinements of the front.
const FRONT_REFINEMENTS: u32 = 3;

/// The time step of the front: the Courant number `|u| dt / h` is 0.25.
const FRONT_DT: f64 = 1.0 / 128.0;

/// The front of [`front_without_oscillations`] at t = 0.5: a concentration of 1 entering
/// through `left` into a concentration of 0, carried by the flow `(1, 0)` with the cell Peclet
/// number 100, porosity 1, no decay; returns the problem and its mesh.
fn front(p: &Petsc, test: &str) -> (Problem, Mesh) {
    let mesh = unit_square(p, FRONT_REFINEMENTS);
    let scratch = Scratch::new(test);
    let maps = direction_maps(&scratch, &mesh);
    let a = 1.0;
    let flow = flow_along_x(&mesh, &maps, a);
    let d = a * mesh_size(FRONT_REFINEMENTS) / (2.0 * 100.0);
    let field = field(d, 0.0, 1.0, vec![dirichlet("left", 1.0)]);
    let inputs = Inputs {
        maps: &maps,
        flow: Some(&flow),
    };
    let mut problem = Problem::new(
        &mesh,
        &field,
        &fixed(0.5, FRONT_DT),
        &ceed(),
        &common::parallel(),
        &SolverOptions::default(),
        &inputs,
    )
    .unwrap();
    problem.step_to(0.5).unwrap();
    (problem, mesh)
}

/// The front at the cell Peclet number 100, where the physical width of the front is below the mesh
/// size: algebraic flux correction keeps it without oscillations (at t = 0.5 min 0, values within
/// the tolerance of the solves below it set to zero, max 1.0015, the extrapolation of BDF2 at the
/// top of the rising front). SUPG, linear, reduced the oscillations of the Galerkin method (18 % at
/// the Courant number 0.5) but did not remove them: min -0.033 and max 1.066 at this Courant
/// number, 0.25.
#[test]
fn front_without_oscillations() {
    let p = Petsc::init(&[]).unwrap();
    let (problem, _mesh) = front(&p, "front_without_oscillations");
    let values = problem
        .local_solution()
        .unwrap()
        .with_array(<[f64]>::to_vec)
        .unwrap();
    let min = values.iter().copied().fold(f64::INFINITY, f64::min);
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    println!("front at t = 0.5: min {min}, max {max}");
    assert!(min >= 0.0, "undershoot {min}");
    assert!(max <= 1.01, "overshoot {max}");
    // The front is at x = 0.5: half of the unit square is filled.
    let mass = problem.total_mass().unwrap();
    assert!((mass - 0.5).abs() < 0.02, "{mass}");
}

/// The interval of the Chebyshev smoother of the finest level of a [`Problem`], `[min, max]`,
/// at every linear solve of a run with `-ksp_view ascii:<view>`, and whether it was estimated.
/// The view of `PCMG` gives each smoother after `Down solver (pre-smoother) on level <l>`.
fn finest_smoother_intervals(view: &std::path::Path, finest: usize) -> Vec<([f64; 2], bool)> {
    let text = std::fs::read_to_string(view).unwrap();
    let header = format!("Down solver (pre-smoother) on level {finest} ");
    text.split(&header)
        .skip(1)
        .map(|section| {
            let section = section.split("Up solver").next().unwrap();
            let targets = section
                .lines()
                .find_map(|line| line.trim().strip_prefix("eigenvalue targets used: min "))
                .unwrap();
            let (min, max) = targets.split_once(", max ").unwrap();
            let interval = [min.parse().unwrap(), max.parse().unwrap()];
            (interval, section.contains("eigenvalues estimated via"))
        })
        .collect()
}

/// A [`Problem`] bounds the interval of the smoother of its finest level at every Newton
/// iteration ([`pde::Multigrid::bound_finest_smoother`]): none of its linear solves estimates
/// it, and the interval has the factors of the estimate, `[0.5 g, 1.2 g]` with advection and
/// `[0.1 g, 1.1 g]` without.
#[test]
fn problem_bounds_the_finest_smoother() {
    let p = Petsc::init(&[]).unwrap();
    let refinements = 2;
    let mesh = unit_square(&p, refinements);
    let scratch = Scratch::new("problem_bounds_the_finest_smoother");
    let maps = direction_maps(&scratch, &mesh);
    let flow = flow_along_x(&mesh, &maps, 1.0);
    for (advection, [low, high]) in [(true, [0.5, 1.2]), (false, [0.1, 1.1])] {
        let view = scratch.path(&format!("ksp_view_{advection}.txt"));
        let field = FieldSpec {
            advection,
            ..field(D, K, POROSITY, vec![dirichlet("left", 1.0)])
        };
        let inputs = Inputs {
            maps: &maps,
            flow: advection.then_some(&flow),
        };
        let options = format!("-ksp_view ascii:{}", view.display());
        let mut problem = Problem::new(
            &mesh,
            &field,
            &fixed(0.1, DT),
            &ceed(),
            &common::parallel(),
            &SolverOptions::with_petsc_options(options),
            &inputs,
        )
        .unwrap();
        problem.step_to(0.1).unwrap();
        drop(problem);
        let intervals = finest_smoother_intervals(&view, refinements as usize);
        assert!(!intervals.is_empty(), "advection {advection}");
        for ([min, max], estimated) in intervals {
            assert!(!estimated, "advection {advection}");
            assert!(min > 0.0, "advection {advection}: {min}");
            // The view prints 6 digits.
            let ratio = min / max;
            assert!(
                (ratio - low / high).abs() < 1e-5,
                "advection {advection}: {ratio}"
            );
        }
    }
}

#[test]
fn inflow_without_dirichlet_is_error() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, 1);
    let scratch = Scratch::new("inflow_without_dirichlet_is_error");
    let maps = direction_maps(&scratch, &mesh);
    let flow = flow_along_x(&mesh, &maps, 1.0);
    let inputs = Inputs {
        maps: &maps,
        flow: Some(&flow),
    };
    // A condition at the outflow does not count.
    let field = field(D, 0.0, 1.0, vec![dirichlet("right", 0.0)]);
    let e = Problem::new(
        &mesh,
        &field,
        &fixed(1.0, 0.1),
        &ceed(),
        &common::parallel(),
        &SolverOptions::default(),
        &inputs,
    )
    .unwrap_err();
    let PdeError::Inflow { tag, field: id } = &e else {
        panic!("expected an inflow error, got {e}");
    };
    assert_eq!((tag.as_str(), id.as_str()), ("left", "c"));
    assert_eq!(
        e.to_string(),
        "tag 'left' has inflow; field 'c' with advection needs a dirichlet condition there"
    );
    // A flux is not a dirichlet condition.
    let flux = BoundarySpec {
        tag: "left".to_string(),
        condition: Condition::Flux { value: 1.0 },
    };
    let field = FieldSpec {
        boundaries: vec![flux],
        ..field
    };
    let e = Problem::new(
        &mesh,
        &field,
        &fixed(1.0, 0.1),
        &ceed(),
        &common::parallel(),
        &SolverOptions::default(),
        &inputs,
    )
    .unwrap_err();
    assert!(matches!(e, PdeError::Inflow { .. }), "{e}");
    // Without advection the flow does not matter.
    let field = FieldSpec {
        advection: false,
        ..field
    };
    Problem::new(
        &mesh,
        &field,
        &fixed(1.0, 0.1),
        &ceed(),
        &common::parallel(),
        &SolverOptions::default(),
        &inputs,
    )
    .unwrap();
}

/// A tag whose net flow is rounding (here `top` and `bottom` of the flow along x, with the
/// pressure fixed on all four sides) has no inflow, whatever the sign of its rounding: only
/// `left` needs the dirichlet condition. (The sign of the rounding depends on the build and the
/// solver; the unit test of `Problem`'s inflow check covers a positive residue for certain.)
#[test]
fn rounding_flow_is_not_inflow() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, 1);
    let scratch = Scratch::new("rounding_flow_is_not_inflow");
    let maps = direction_maps(&scratch, &mesh);
    let boundaries: Vec<(&str, f64)> = SIDES.iter().map(|&side| (side, 0.0)).collect();
    let pressure = |[x, _, _]: [f64; 3]| 1.0 - x;
    let flow = Flow::solve_manufactured(
        &mesh,
        &perfusion([1.0, 1.0], &boundaries),
        &maps,
        &ceed(),
        "",
        &pressure,
        &|_| 0.0,
    )
    .unwrap();
    let flows = flow.tag_flows();
    println!("{flows:?}");
    let rounding = flows
        .iter()
        .filter(|(tag, _)| tag == "top" || tag == "bottom")
        .map(|&(_, q)| q);
    assert!(rounding.clone().all(|q| q.abs() < 1e-10), "{flows:?}");
    let inputs = Inputs {
        maps: &maps,
        flow: Some(&flow),
    };
    let field = field(D, 0.0, 1.0, vec![dirichlet("left", 1.0)]);
    Problem::new(
        &mesh,
        &field,
        &fixed(1.0, 0.1),
        &ceed(),
        &common::parallel(),
        &SolverOptions::default(),
        &inputs,
    )
    .unwrap();
}

#[test]
fn advection_without_flow_is_unsupported() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, 0);
    let maps = Maps::default();
    let inputs = Inputs {
        maps: &maps,
        flow: None,
    };
    let field = field(D, 0.0, 1.0, vec![dirichlet("left", 1.0)]);
    let e = Problem::new(
        &mesh,
        &field,
        &fixed(1.0, 0.1),
        &ceed(),
        &common::parallel(),
        &SolverOptions::default(),
        &inputs,
    )
    .unwrap_err();
    assert!(matches!(e, PdeError::Unsupported(_)), "{e}");
    for word in ["advection", "'c'", "flow"] {
        assert!(e.to_string().contains(word), "{word}: {e}");
    }
}

/// `storage_rate - source - sum(boundary) - positivity + advection_defect`, relative to the
/// largest of the terms.
fn imbalance(balance: &pde::MassBalance) -> f64 {
    let boundary: f64 = balance.boundary.iter().map(BoundaryInflow::total).sum();
    let residual = balance.storage_rate - balance.source - boundary - balance.positivity
        + balance.advection_defect;
    let scale = balance
        .boundary
        .iter()
        .flat_map(|b| [b.advective.abs(), b.diffusive.abs()])
        .chain([
            balance.storage_rate.abs(),
            balance.source.abs(),
            balance.advection_defect.abs(),
        ])
        .fold(0.0, f64::max);
    residual.abs() / scale
}

#[test]
fn mass_balance_closes() {
    let p = Petsc::init(&[]).unwrap();
    assert_mass_balance_closes(&unit_square(&p, 2), "mass_balance_closes", &SIDES);
}

/// [`mass_balance_closes`] on the unit cube of 2 cubes per side refined once.
#[test]
fn mass_balance_closes_3d() {
    let p = Petsc::init(&[]).unwrap();
    assert_mass_balance_closes(&unit_cube(&p, 2, 1), "mass_balance_closes_3d", &CUBE_SIDES);
}

/// The balance of a tracer entering through `left` of `mesh` (whose sides are `sides`, each of
/// measure 1), carried by an anisotropic flow from `left` to `right`, with the flux 0.1 through
/// `top` and the source 0.3: it closes, and books the inflows by tag, without advection defect.
fn assert_mass_balance_closes(mesh: &Mesh, test: &str, sides: &[&str]) {
    let scratch = Scratch::new(test);
    let maps = direction_maps(&scratch, mesh);
    // Anisotropic permeability, no flow through the other sides: a flow which is not uniform,
    // whose primal velocity has a normal component jumping between the cells.
    let perfusion = perfusion([3.0, 1.0], &[("left", 1.0), ("right", 0.0)]);
    let flow = Flow::solve(mesh, &perfusion, &maps, &ceed(), "").unwrap();
    let walls: Vec<&str> = sides
        .iter()
        .copied()
        .filter(|&side| side != "left" && side != "right")
        .collect();
    let inputs = Inputs {
        maps: &maps,
        flow: Some(&flow),
    };
    let flux = BoundarySpec {
        tag: "top".to_string(),
        condition: Condition::Flux { value: 0.1 },
    };
    let field = FieldSpec {
        source: Coefficient::Constant(0.3),
        ..field(D, 0.2, POROSITY, vec![dirichlet("left", 1.0), flux])
    };
    let mut problem = Problem::new(
        mesh,
        &field,
        &fixed(0.5, 1.0 / 32.0),
        &ceed(),
        &common::parallel(),
        &SolverOptions::with_petsc_options(CONSERVATIVE),
        &inputs,
    )
    .unwrap();
    // Before the first step there is no rate of change.
    let e = problem.mass_balance().unwrap_err();
    assert!(matches!(e, PdeError::NotStepped { .. }), "{e}");
    for t in [1.0 / 32.0, 0.25, 0.5] {
        problem.step_to(t).unwrap();
        let balance = problem.mass_balance().unwrap();
        let imbalance = imbalance(&balance);
        println!(
            "t = {t}: {balance:?}, advection_defect {:e}, imbalance {imbalance:e}",
            balance.advection_defect
        );
        assert!(imbalance < 1e-8, "t = {t}: imbalance {imbalance:e}");
        // The tags: those of the conditions first, then the other facets of the boundary.
        let mut tags: Vec<&str> = balance.boundary.iter().map(|b| b.tag.as_str()).collect();
        assert_eq!(tags[..2], ["left", "top"]);
        tags.sort_unstable();
        let mut all = sides.to_vec();
        all.sort_unstable();
        assert_eq!(tags, all);
        let inflow = |tag: &str| balance.boundary.iter().find(|b| b.tag == tag).unwrap();
        assert!(inflow("left").total() > 0.0, "{balance:?}");
        assert!(inflow("left").advective > 0.0, "{balance:?}");
        assert!(inflow("right").total() < 0.0, "{balance:?}");
        // The diffusive parts: the consistent flux at the Dirichlet tag, the flux of the
        // condition, none at the free outflow; the advective part of a flux tag is outflow
        // only.
        assert_eq!(inflow("right").diffusive, 0.0, "{balance:?}");
        for &tag in walls.iter().filter(|&&tag| tag != "top") {
            assert_eq!(inflow(tag).diffusive, 0.0, "{tag}: {balance:?}");
        }
        assert!((inflow("top").diffusive - 0.1).abs() < 1e-12, "{balance:?}");
        for &tag in walls.iter().chain(&["right"]) {
            assert!(inflow(tag).advective <= 0.0, "{tag}: {balance:?}");
        }
        // The conservative velocity has no normal component on the sides without flow, and its
        // normal component does not jump between the cells: no advection defect (the primal
        // velocity of milestone 2 had one above 1e-3).
        let scale = inflow("left").total();
        assert!(
            balance.advection_defect.abs() < 1e-10 * scale,
            "{balance:?}"
        );
        for &tag in &walls {
            assert_eq!(inflow(tag).advective, 0.0, "{tag}: {balance:?}");
        }
    }
    // A new initial condition: no rate of change until the next step.
    problem.set_initial_condition(|_| 0.0).unwrap();
    assert!(matches!(
        problem.mass_balance().unwrap_err(),
        PdeError::NotStepped { .. }
    ));
}

/// The mass balance of a uniform flow, which P1 represents exactly: no advection defect, no
/// flow through `top` and `bottom` (whose terms are the flux of the condition, and zero).
#[test]
fn mass_balance_of_a_uniform_flow() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, 2);
    let scratch = Scratch::new("mass_balance_of_a_uniform_flow");
    let maps = direction_maps(&scratch, &mesh);
    let flow = flow_along_x(&mesh, &maps, 1.0);
    let inputs = Inputs {
        maps: &maps,
        flow: Some(&flow),
    };
    let flux = BoundarySpec {
        tag: "top".to_string(),
        condition: Condition::Flux { value: 0.1 },
    };
    let field = field(D, 0.2, POROSITY, vec![flux, dirichlet("left", 1.0)]);
    let mut problem = Problem::new(
        &mesh,
        &field,
        &fixed(0.25, 1.0 / 32.0),
        &ceed(),
        &common::parallel(),
        &SolverOptions::with_petsc_options(CONSERVATIVE),
        &inputs,
    )
    .unwrap();
    problem.step_to(0.25).unwrap();
    let balance = problem.mass_balance().unwrap();
    println!("{balance:?}");
    assert!(imbalance(&balance) < 1e-8, "{balance:?}");
    let scale = balance.storage_rate.abs();
    assert!(
        balance.advection_defect.abs() < 1e-10 * scale,
        "{balance:?}"
    );
    let tags: Vec<&str> = balance.boundary.iter().map(|b| b.tag.as_str()).collect();
    assert_eq!(tags[..2], ["top", "left"]);
    let small = |x: f64| x.abs() < 1e-10 * scale;
    for b in &balance.boundary {
        let q = b.total();
        match b.tag.as_str() {
            "top" => assert!(small(q - 0.1) && small(b.advective), "{balance:?}"),
            "bottom" => assert!(small(q), "{balance:?}"),
            "left" => assert!(q > 0.0 && b.advective > 0.0, "{balance:?}"),
            "right" => assert!(q < 0.0 && b.diffusive == 0.0, "{balance:?}"),
            tag => panic!("tag {tag}: {balance:?}"),
        }
    }
}

/// The tracer of the study `testdata/studies/lobule_toy` (as `voxstrata run` runs it): carried by
/// the flow from the portal wall to the central wall of `lobule_toy.msh`, with the permeability
/// along the zonation map. With the conservative velocity the advection defect of the balance
/// at every output time is zero (to the residuals of the solves; it was 11 to 20 % of the
/// inflow with the primal velocity of milestone 2), and no substance leaves through the section
/// edge, a wall without flow.
#[test]
fn no_advection_defect_with_conservative_velocity() {
    let p = Petsc::init(&[]).unwrap();
    assert_no_advection_defect(&p, "lobule_toy/study.json", "section_edge");
}

/// [`no_advection_defect_with_conservative_velocity`] for the tracer of the small 3D lobule
/// (`testdata/studies/lobules3d/small.study.json`), whose walls without flow are the facets of
/// `field_cut`: the lateral border and the planes `z = 0` and `z = H`.
#[test]
fn no_advection_defect_with_conservative_velocity_3d() {
    let p = Petsc::init(&[]).unwrap();
    assert_no_advection_defect(&p, "lobules3d/small.study.json", "field_cut");
}

/// The tracer of the study `study` (of `testdata/studies`) carried by its flow from
/// `portal_wall`: no advection defect at its output times, nothing through the facets of the tag
/// `no_flow` and the untagged facets of the boundary.
fn assert_no_advection_defect(p: &Petsc, study: &str, no_flow: &str) {
    let (study, mesh, maps) = common::study(p, study);
    let options = &study.solver.petsc_options;
    let perfusion = study.perfusion.as_ref().unwrap();
    let flow = Flow::solve(&mesh, perfusion, &maps, &ceed(), options).unwrap();
    let portal = flow
        .tag_flows()
        .iter()
        .find(|(tag, _)| tag == "portal_wall")
        .unwrap()
        .1;
    assert!(portal > 0.0, "{:?}", flow.tag_flows());
    let inputs = Inputs {
        maps: &maps,
        flow: Some(&flow),
    };
    let field = &study.fields[0];
    let mut problem = Problem::new(
        &mesh,
        field,
        &study.time,
        &ceed(),
        &common::parallel(),
        &SolverOptions::with_petsc_options(options),
        &inputs,
    )
    .unwrap();
    for &t in &study.time.outputs[1..] {
        problem.step_to(t).unwrap();
        let balance = problem.mass_balance().unwrap();
        println!("t = {t}: {balance:?}");
        assert!(imbalance(&balance) < 1e-8, "t = {t}: {balance:?}");
        // At 1 mM on the portal wall, the substance flows in at about the portal flow.
        assert!(
            balance.advection_defect.abs() <= 1e-10 * portal,
            "t = {t}: advection defect {:e} against the portal flow {portal}",
            balance.advection_defect
        );
        let walls: Vec<&BoundaryInflow> = balance
            .boundary
            .iter()
            .filter(|b| b.tag == no_flow || b.tag == UNTAGGED)
            .collect();
        assert!(!walls.is_empty(), "{balance:?}");
        for wall in walls {
            assert!(
                wall.advective.abs() <= 1e-12 * portal,
                "t = {t}: {wall:?} against the portal flow {portal}"
            );
        }
    }
}

/// A tracer carried past two holes which touch at a point (`pinched.msh` refined once: the
/// rectangle [0, 4] x [0, 2] um, the holes walls, the flow from `left` to `right`), where the
/// boundary touches itself: no advection defect at every step, and nothing leaves through the
/// walls (to rounding) (`Mesh::load` splits the vertex of the point contact, so no flow passes
/// there).
#[test]
fn no_advection_defect_at_a_point_contact() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = common::fixture_mesh(&p, "pinched.msh", 1);
    let scratch = Scratch::new("no_advection_defect_at_a_point_contact");
    let direction = scratch.map_on_grid("direction", [45, 85], 0.05, [-0.1, -0.1], |[x, y]| {
        x + 0.5 * y
    });
    let maps = read_maps(&[direction], &mesh);
    let perfusion = perfusion([3.0, 1.0], &[("left", 1.0), ("right", 0.0)]);
    let flow = Flow::solve(&mesh, &perfusion, &maps, &ceed(), "").unwrap();
    let inflow = flow.tag_flows()[0].1;
    assert!(inflow > 0.0, "{:?}", flow.tag_flows());
    let inputs = Inputs {
        maps: &maps,
        flow: Some(&flow),
    };
    let field = field(D, 0.0, POROSITY, vec![dirichlet("left", 1.0)]);
    let dt = 1.0 / 8.0;
    let mut problem = Problem::new(
        &mesh,
        &field,
        &fixed(1.0, dt),
        &ceed(),
        &common::parallel(),
        &SolverOptions::with_petsc_options(CONSERVATIVE),
        &inputs,
    )
    .unwrap();
    for n in 1..=8 {
        problem.step_to(f64::from(n) * dt).unwrap();
        let balance = problem.mass_balance().unwrap();
        assert!(imbalance(&balance) < 1e-8, "step {n}: {balance:?}");
        assert!(
            balance.advection_defect.abs() <= 1e-10 * inflow,
            "step {n}: advection defect {:e} against the inflow {inflow}",
            balance.advection_defect
        );
        for wall in balance
            .boundary
            .iter()
            .filter(|b| ["rim", "hole_wall"].contains(&b.tag.as_str()))
        {
            // The flux through its edges is zero (the backflow and the balance read the flux).
            assert!(
                wall.advective.abs() <= 1e-12 * inflow,
                "step {n}: {balance:?}"
            );
        }
    }
}

/// `beta` of [`backflow_flow`].
const BETA: f64 = 2.0;

/// The divergence free flow of the harmonic pressure
/// `p = -x - beta sinh(pi x) cos(pi y) / (pi cosh pi)` with `k = mu = 1`:
/// `u = (1 + beta cosh(pi x) cos(pi y) / cosh pi, beta sinh(pi x) sin(pi y) / cosh pi)`, the
/// pressure fixed on `left` and `right` (no flow through `top` and `bottom`, as `u_y` is zero
/// there). It enters through `left`, and leaves through `right` (net flow 1) except where
/// `cos(pi y) < -1 / beta` (`y > 2/3`), where it comes back in.
fn backflow_flow(mesh: &Mesh, maps: &Maps) -> Flow {
    let pressure =
        |[x, y, _]: [f64; 3]| -x - BETA * (PI * x).sinh() * (PI * y).cos() / (PI * PI.cosh());
    Flow::solve_manufactured(
        mesh,
        &perfusion([1.0, 1.0], &[("left", 0.0), ("right", 0.0)]),
        maps,
        &ceed(),
        "",
        &pressure,
        &|_| 0.0,
    )
    .unwrap()
}

/// Backflow through a side without condition: on the edges of `right` with `u . n < 0` (a negative
/// outward flux) the boundary term lets no advective flux in, so the fluid which comes back in
/// carries no substance. With the concentration 1 at the start and at the inflow, only the backflow
/// changes it: the discrete energy `int c^2` falls step by step (by the flux of the backflow,
/// `int (u . n)^- c^2`; without the term it would not fall), the concentration stays bounded, and
/// the mass balance closes.
#[test]
fn backflow_without_condition() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, 2);
    let scratch = Scratch::new("backflow_without_condition");
    let maps = direction_maps(&scratch, &mesh);
    let flow = backflow_flow(&mesh, &maps);
    let finest = mesh.levels().len() - 1;
    // The flow comes back in through part of the boundary (`right`): facets of negative
    // outward flux.
    let back = flow
        .boundary_fluxes(finest)
        .iter()
        .filter(|(_, flux)| *flux < 0.0)
        .count();
    let back = p.comm().sum_int(back as petsc::sys::PetscInt).unwrap();
    assert!(back > 0, "no backflow");
    let flows = flow.tag_flows();
    assert!(flows[0].1 > 0.0 && flows[1].1 < 0.0, "{flows:?}");
    let inputs = Inputs {
        maps: &maps,
        flow: Some(&flow),
    };
    let field = FieldSpec {
        initial: 1.0,
        ..field(D, 0.0, 1.0, vec![dirichlet("left", 1.0)])
    };
    let dt = 1.0 / 32.0;
    let mut problem = Problem::new(
        &mesh,
        &field,
        &fixed(1.0, dt),
        &ceed(),
        &common::parallel(),
        &SolverOptions::with_petsc_options(CONSERVATIVE),
        &inputs,
    )
    .unwrap();
    let initial = problem.l2_norm().unwrap();
    let mut energy = initial;
    let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
    for n in 1..=32 {
        problem.step_to(f64::from(n) * dt).unwrap();
        let next = problem.l2_norm().unwrap();
        assert!(next <= energy, "step {n}: energy {next} after {energy}");
        energy = next;
        let balance = problem.mass_balance().unwrap();
        let imbalance = imbalance(&balance);
        assert!(imbalance < 1e-8, "step {n}: {imbalance:e}: {balance:?}");
        let values = problem
            .local_solution()
            .unwrap()
            .with_array(<[f64]>::to_vec)
            .unwrap();
        for v in values {
            min = min.min(v);
            max = max.max(v);
        }
    }
    println!("L2 norm at t = 1: {energy}, at t = 0: {initial}; min {min}, max {max}");
    assert!(energy < 0.99 * initial, "{energy}");
    // Bounded: the backflow makes a layer at `right` (the substance-free fluid coming in), where
    // the values fall: BDF2 undershoots there (min -0.019 before the positivity fallback), and the
    // steps which would go below zero are taken again with backward Euler, which stays within
    // [0, 1]; SUPG oscillated (min -0.104, max 1.043).
    assert!(min >= 0.0 && max <= 1.0 + 1e-9, "min {min}, max {max}");
    assert!(problem.fallbacks() > 0);
}

/// The backflow term is in the operator as PETSc sees it: its products, its diagonal and its
/// assembled matrix (the coarse level of the multigrid) agree.
#[test]
fn backflow_term_in_mult_diagonal_and_assembly() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, 1);
    let scratch = Scratch::new("backflow_term_in_mult_diagonal_and_assembly");
    let maps = direction_maps(&scratch, &mesh);
    let flow = backflow_flow(&mesh, &maps);
    let level = mesh.levels().len() - 1;
    let disc = Discretization::with_essential(&mesh, level, &ceed(), 1, &["left"]).unwrap();
    let n = disc.num_quadrature_points();
    let data = PointData::isotropic(&disc, &vec![1.0; n], &vec![0.1; n], &vec![D; n])
        .with_velocity(flow.velocity(level).to_vec())
        .with_backflow(&disc, flow.boundary_fluxes(level), &["left"])
        .unwrap();
    let entries = p
        .comm()
        .sum_int(data.backflow().len() as petsc::sys::PetscInt)
        .unwrap();
    assert!(entries > 0);
    let mut op = Transport::new(&disc, Rc::new(data), Terms::Jacobian).unwrap();
    op.shift = 3.0;
    let assembled = op.assemble().unwrap();
    let shell = disc.shell_matrix(op).unwrap();
    let mut x = disc.global_vector().unwrap();
    let rank = p.comm().rank();
    x.with_array_mut(|a| {
        for (i, v) in a.iter_mut().enumerate() {
            *v = (i as f64 + 1000.0 * rank as f64).sin();
        }
    })
    .unwrap();
    let mut expected = disc.global_vector().unwrap();
    assembled.mult(&x, &mut expected).unwrap();
    let mut y = disc.global_vector().unwrap();
    shell.mult(&x, &mut y).unwrap();
    y.axpy(-1.0, &expected).unwrap();
    let error = y.norm2().unwrap() / expected.norm2().unwrap();
    assert!(error < 1e-13, "relative |A x - A_coo x| = {error}");
    let mut diagonal = disc.global_vector().unwrap();
    shell.diagonal(&mut diagonal).unwrap();
    let mut expected = disc.global_vector().unwrap();
    assembled.diagonal(&mut expected).unwrap();
    diagonal.axpy(-1.0, &expected).unwrap();
    let error = diagonal.norm2().unwrap() / expected.norm2().unwrap();
    assert!(error < 1e-13, "relative |diag - diag(A)| = {error}");
}

/// The total mass is the amount of substance, `int phi c`: the porosity weighs it.
#[test]
fn total_mass_weighs_the_porosity() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, 1);
    let field = FieldSpec {
        initial: 2.0,
        advection: false,
        ..field(D, 0.0, 0.25, Vec::new())
    };
    let maps = Maps::default();
    let inputs = Inputs {
        maps: &maps,
        flow: None,
    };
    let problem = Problem::new(
        &mesh,
        &field,
        &fixed(1.0, 0.1),
        &ceed(),
        &common::parallel(),
        &SolverOptions::default(),
        &inputs,
    )
    .unwrap();
    assert!((problem.total_mass().unwrap() - 0.5).abs() < 1e-12);
}

/// The results `parallel_on_*_processes` compares between process counts: the L2 norm and the
/// total mass of the front.
fn parity_results(p: &Petsc) -> Vec<f64> {
    let (problem, _mesh) = front(p, "parity");
    vec![problem.l2_norm().unwrap(), problem.total_mass().unwrap()]
}

/// Runs [`parity_results`] on one process, then the test `test` itself on `ranks` processes
/// with them in [`REFERENCE`], where it compares its results with them: within `1e-10`
/// relative. Then other tests of advection on `ranks` processes.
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
                    "front_without_oscillations",
                    "inflow_without_dirichlet_is_error",
                    "mass_balance_closes",
                    "mass_balance_closes_3d",
                    "mass_balance_of_a_uniform_flow",
                    "no_advection_defect_with_conservative_velocity",
                    "no_advection_defect_at_a_point_contact",
                    "backflow_without_condition",
                    "backflow_term_in_mult_diagonal_and_assembly",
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
