//! Tests of the positivity of the transport of [`Problem`] (algebraic flux correction, see
//! `docs/methods/transport.md`): a steep front stays non-negative where the cell Peclet number is
//! 100, no new extrema arise without sources (the discrete maximum principle), the manufactured
//! solutions converge with the mesh, and the two limiters compared on them. The tests `*_3d` are
//! the twins on tetrahedra (the unit cube, the small 3D lobule), and a front through slivers.
//! nextest runs each test in its own process, so every test initializes PETSc once.

mod common;

use std::f64::consts::PI;

use common::{CUBE_SIDES, Scratch, ceed, map_of, unit_cube, unit_cube_size, unit_square};
use contracts::{
    BoundarySpec, Coefficient, Condition, Direction, FieldSpec, Perfusion, Phase, PressureBoundary,
    SolverOptions, TimeSpec,
};
use maps::Maps;
use mesh::Mesh;
use pde::{Discretization, Flow, Inputs, Limiter, Problem};
use petsc::Petsc;

/// The four sides of `unit_square.msh`, each of length 1.
const SIDES: [&str; 4] = ["left", "right", "top", "bottom"];

/// The diffusion coefficient of the manufactured solutions (um^2/s).
const D: f64 = 0.01;
/// The decay rate of the manufactured solutions (1/s).
const K: f64 = 0.5;
/// The porosity of the manufactured solutions with advection.
const POROSITY: f64 = 0.5;

/// Options of the convergence tests: solver errors far below the discretization errors.
const ACCURATE: &str = "-ksp_rtol 1e-8 -ksp_atol 1e-12";

/// The refinements of the convergence tests.
const REFINEMENTS: [u32; 3] = [1, 2, 3];

/// The time step of the manufactured solutions with advection: a power of 2, so that the times
/// `n DT` are exact.
const DT: f64 = 1.0 / 64.0;

/// The nominal mesh size of `unit_square.msh` refined `refinements` times.
fn mesh_size(refinements: u32) -> f64 {
    0.25 / f64::from(1 << refinements)
}

/// The speed for the cell Peclet number `peclet` with the diffusion coefficient `d` on the mesh
/// refined `refinements` times: `Pe = |u| h / (2 d)`.
fn speed(peclet: f64, d: f64, refinements: u32) -> f64 {
    2.0 * d * peclet / mesh_size(refinements)
}

/// The perfusion of viscosity 1 Pa*s, isotropic permeability `k` (um^2) and the pressures (Pa)
/// of `boundaries`.
fn perfusion(k: f64, boundaries: &[(&str, f64)]) -> Perfusion {
    Perfusion {
        viscosity: 1.0,
        k_along: Some(Coefficient::Constant(k)),
        k_across: Coefficient::Constant(k),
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

/// The uniform flow `a (1, 0.5)` (um/s), the pressure `-(x + 0.5 y)` fixed on all four sides.
fn diagonal_flow(mesh: &Mesh, maps: &Maps, a: f64) -> Flow {
    let boundaries: Vec<(&str, f64)> = SIDES.iter().map(|&side| (side, 0.0)).collect();
    let pressure = |[x, y, _]: [f64; 3]| -(x + 0.5 * y);
    Flow::solve_manufactured(
        mesh,
        &perfusion(a, &boundaries),
        maps,
        &ceed(),
        "",
        &pressure,
        &|_| 0.0,
    )
    .unwrap()
}

/// The uniform flow `(a, 0)` (um/s), in 3D `(a, 0, 0)`, from `left` to `right`: no flow through
/// the other sides.
fn flow_along_x(mesh: &Mesh, maps: &Maps, a: f64) -> Flow {
    let perfusion = perfusion(1.0, &[("left", a), ("right", 0.0)]);
    Flow::solve(mesh, &perfusion, maps, &ceed(), "").unwrap()
}

fn dirichlet(tag: &str, value: f64) -> BoundarySpec {
    BoundarySpec {
        tag: tag.to_string(),
        condition: Condition::Dirichlet { value },
    }
}

/// A field `c` with diffusion `d`, decay `k`, porosity `phi`, advection if `advection`, no
/// source, initial value 0, and the conditions `boundaries`.
fn field(d: f64, k: f64, phi: f64, advection: bool, boundaries: Vec<BoundarySpec>) -> FieldSpec {
    FieldSpec {
        id: "c".to_string(),
        diffusion: Coefficient::Constant(d),
        decay: Coefficient::Constant(k),
        source: Coefficient::Constant(0.0),
        porosity: Coefficient::Constant(phi),
        phase: Phase::Blood,
        advection,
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

/// The smallest and the largest value of the solution of `problem` on every process, Dirichlet
/// values included.
fn extrema(p: &Petsc, problem: &Problem) -> (f64, f64) {
    let values = problem
        .local_solution()
        .unwrap()
        .with_array(<[f64]>::to_vec)
        .unwrap();
    let min = values.iter().copied().fold(f64::INFINITY, f64::min);
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let comm = p.comm();
    (-comm.max_real(-min).unwrap(), comm.max_real(max).unwrap())
}

/// The cell Peclet number of [`steep_front_stays_non_negative`].
const FRONT_PECLET: f64 = 100.0;

/// The Courant number of [`steep_front_stays_non_negative`] at the largest speed.
const FRONT_COURANT: f64 = 0.5;

/// A step profile on the tagged mesh of the toy lobule (`lobule_toy.msh` with the flow of the study
/// `testdata/studies/lobule_toy`, from the portal wall to the central wall around the holes): the
/// concentration 1 on the portal wall entering a concentration of 0, with the diffusion of the cell
/// Peclet number 100 at the largest speed (`Pe = |w| h / (2 phi d)`, `h` the longest edge of the
/// finest cells) and the step of the Courant number 0.5 there (`|w| dt / (phi h)`). The minimum of
/// every step is non-negative: the solves leave values below zero within their tolerance (down to
/// -1.1e-10 measured), which the steps set to zero (see `Problem::step_to`), and the amount this
/// adds is within the tolerance of the solves of the amount in the domain. SUPG, linear, undershot
/// below the front by 12 % of the jump (measured minimum -0.118 at the first step, before algebraic
/// flux correction replaced it). (The maximum exceeds 1 by up to 2 %: BDF2 extrapolates the rising
/// values at the top of the front, see [`discrete_maximum_principle`].)
#[test]
fn steep_front_stays_non_negative() {
    let p = Petsc::init(&[]).unwrap();
    assert_steep_front_non_negative(&p, "lobule_toy/study.json");
}

/// [`steep_front_stays_non_negative`] on the tetrahedra of the small 3D lobule
/// (`testdata/studies/lobules3d/small.study.json`) with its flow, from the six portal tracts to
/// the central vein: the lowest minimum 1.7e-12. (The maximum exceeds 1 by up to 9.6 %, 2.3 % in
/// 2D: the extrapolation of BDF2 at the top of the rising front; with backward Euler it is 1 up to
/// 4e-10.)
#[test]
fn steep_front_stays_non_negative_3d() {
    let p = Petsc::init(&[]).unwrap();
    assert_steep_front_non_negative(&p, "lobules3d/small.study.json");
}

/// The step profile of [`steep_front_stays_non_negative`] on the mesh of the study `study` (of
/// `testdata/studies`) with its flow, for 40 steps: the minimum of every step at least 0.
fn assert_steep_front_non_negative(p: &Petsc, study: &str) {
    let (study, mesh, maps) = common::study(p, study);
    let options = &study.solver.petsc_options;
    let perfusion = study.perfusion.as_ref().unwrap();
    let flow = Flow::solve(&mesh, perfusion, &maps, &ceed(), options).unwrap();
    let finest = mesh.levels().len() - 1;
    let comm = p.comm();
    let speed = flow
        .velocity(finest)
        .iter()
        .fold(0.0_f64, |m, w| m.max(norm(*w)));
    let speed = comm.max_real(speed).unwrap();
    // The longest edge of a finest cell: the mesh size.
    let h = comm.max_real(longest_edge(&mesh, finest)).unwrap();
    let phi = 0.15;
    let d = speed * h / (2.0 * phi * FRONT_PECLET);
    let dt = FRONT_COURANT * phi * h / speed;
    println!("speed {speed} um/s, h {h} um: d {d} um^2/s, dt {dt} s");
    let field = field(d, 0.0, phi, true, vec![dirichlet("portal_wall", 1.0)]);
    let inputs = Inputs {
        maps: &maps,
        flow: Some(&flow),
    };
    let steps = 40;
    let mut problem = Problem::new(
        &mesh,
        &field,
        &fixed(f64::from(steps) * dt, dt),
        &ceed(),
        &common::parallel(),
        &SolverOptions::default(),
        &inputs,
    )
    .unwrap();
    let (mut lowest, mut highest) = (f64::INFINITY, f64::NEG_INFINITY);
    for n in 1..=steps {
        problem.step_to(f64::from(n) * dt).unwrap();
        let (min, max) = extrema(p, &problem);
        lowest = lowest.min(min);
        highest = highest.max(max);
        assert!(min >= 0.0, "step {n}: minimum {min:e} (maximum {max})");
    }
    println!(
        "lowest minimum {lowest:e}, highest maximum {highest}; {} Newton iterations, {} linear \
         iterations in {steps} steps, {} fallbacks",
        problem.nonlinear_iterations().unwrap(),
        problem.linear_iterations().unwrap(),
        problem.fallbacks()
    );
    // The front moved in: substance entered.
    let mass = problem.total_mass().unwrap();
    assert!(mass > 0.0);
    // The minimum above is that of the steps, which take a step below the tolerance of the
    // solves again with backward Euler and set the values below zero within it to zero: no step
    // was taken again, and the amount the zeros added is within that tolerance of the amount in
    // the domain, so no step undershot (an undershoot of the scheme is a fraction of the jump,
    // see above). Measured: 4e-13 of it in 2D, none in 3D.
    let clamped = problem.clamped_amount();
    let rtol = problem.linear_rtol().unwrap();
    println!("set to zero {clamped:e} of the amount {mass:e} (rtol {rtol:e})");
    assert_eq!(problem.fallbacks(), 0);
    assert!(clamped <= rtol * mass, "{clamped:e} of {mass:e}");
}

/// Compare every local value through two limiter changes, including Dirichlet and halo values.
#[test]
fn convex_ceed_matches_native() {
    let p = Petsc::init(&[]).unwrap();
    let (study, mesh, maps) = common::study(&p, "lobule_toy/study.json");
    let backend = ceed();
    let flow = Flow::solve(
        &mesh,
        study.perfusion.as_ref().unwrap(),
        &maps,
        &backend,
        "",
    )
    .unwrap();
    let inputs = Inputs {
        maps: &maps,
        flow: Some(&flow),
    };
    let field = field(0.01, 0.0, 0.15, true, vec![dirichlet("portal_wall", 1.0)]);
    let time = fixed(0.4, 0.1);
    let build = |id: &str, options| {
        let mut field = field.clone();
        field.id = id.into();
        Problem::new(
            &mesh,
            &field,
            &time,
            &backend,
            &common::parallel(),
            &options,
            &inputs,
        )
        .unwrap()
    };
    let mut native = build("native", SolverOptions::default());
    let mut reference = build(
        "reference",
        SolverOptions::with_petsc_options("-afc_ceed /cpu/self/ref/serial"),
    );
    for (i, limiter) in [
        Limiter::Convex,
        Limiter::Fct,
        Limiter::Convex,
        Limiter::Convex,
    ]
    .into_iter()
    .enumerate()
    {
        let t = (i + 1) as f64 * 0.1;
        for problem in [&mut native, &mut reference] {
            problem.set_limiter(limiter);
            problem.step_to(t).unwrap();
        }
        let values = |problem: &Problem| {
            problem
                .local_solution()
                .unwrap()
                .with_array(<[f64]>::to_vec)
                .unwrap()
        };
        let difference = values(&native)
            .into_iter()
            .zip(values(&reference))
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max);
        assert!(
            p.comm().max_real(difference).unwrap() < 1e-10,
            "step {i}, largest local difference {difference:e}"
        );
    }
}

/// The length of `v`: `hypot` of its components, which in 2D (`v[2]` zero) is that of the plane.
fn norm(v: [f64; 3]) -> f64 {
    v[0].hypot(v[1]).hypot(v[2])
}

/// The longest edge of the cells of level `level` of `mesh` on this process (um).
fn longest_edge(mesh: &Mesh, level: usize) -> f64 {
    let disc = Discretization::new(mesh, level, &ceed(), 1).unwrap();
    let dm = disc.dm();
    let nodes = disc.node_coordinates();
    let mut longest = 0.0_f64;
    for edge in dm.depth_stratum(1).unwrap() {
        let ends: Vec<[f64; 3]> = dm
            .cone(edge)
            .unwrap()
            .iter()
            .map(|&v| nodes[dm.local_dofs(v).unwrap().start])
            .collect();
        longest = longest.max(norm([0, 1, 2].map(|c| ends[0][c] - ends[1][c])));
    }
    longest
}

/// A square pulse of 1 in a concentration of 0, carried by the uniform flow along `x` with the cell
/// Peclet number 100 (refinement 3), into the inflow of 0 through `left`, and spread by diffusion:
/// without sources no value leaves the bounds of the initial values, `[0, 1]`, at any step (the
/// largest up to the tolerance of the solves). With backward Euler (`-ts_bdf_order 1`), for which
/// the scheme keeps the bounds whatever the step: BDF2, of the second order, cannot (Bolley and
/// Crouzeix 1978), and at the trailing edge of the pulse, where the values fall, it undershoots
/// with any spatial scheme (with algebraic flux correction by 0.0071 at the third step, see
/// `docs/methods/transport.md`). SUPG left the bounds at the first step (measured min -0.065, max
/// 1.061).
#[test]
fn discrete_maximum_principle() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, 3);
    assert_maximum_principle(&p, &mesh, mesh_size(3), "discrete_maximum_principle");
}

/// [`discrete_maximum_principle`] on the unit cube of 2 cubes per side refined twice, the pulse a
/// box (`0.3 <= z <= 0.7` too): after its 8 steps min 0, max 0.49.
#[test]
fn discrete_maximum_principle_3d() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_cube(&p, 2, 2);
    assert_maximum_principle(
        &p,
        &mesh,
        unit_cube_size(2, 2),
        "discrete_maximum_principle_3d",
    );
}

/// The square pulse of [`discrete_maximum_principle`] from `0.15 <= x <= 0.4` on `mesh` of the
/// nominal size `h`, at the Courant number 0.5 until t = 0.5: every step within `[0, 1]`, and the
/// maximum below 1 at the end.
fn assert_maximum_principle(p: &Petsc, mesh: &Mesh, h: f64, test: &str) {
    let scratch = Scratch::new(test);
    let maps = direction_maps(&scratch, mesh);
    let a = 1.0;
    let flow = flow_along_x(mesh, &maps, a);
    let d = a * h / (2.0 * 100.0);
    let field = field(d, 0.0, 1.0, true, vec![dirichlet("left", 0.0)]);
    let inputs = Inputs {
        maps: &maps,
        flow: Some(&flow),
    };
    // The Courant number 0.5.
    let dt = 0.5 * h / a;
    let steps = (0.5 / dt).round() as u32;
    let mut problem = Problem::new(
        mesh,
        &field,
        &fixed(f64::from(steps) * dt, dt),
        &ceed(),
        &common::parallel(),
        &SolverOptions::with_petsc_options("-ts_bdf_order 1 -ksp_rtol 1e-12"),
        &inputs,
    )
    .unwrap();
    problem
        .set_initial_condition(pulse(mesh, 0.15..=0.4))
        .unwrap();
    for n in 1..=steps {
        problem.step_to(f64::from(n) * dt).unwrap();
        let (min, max) = extrema(p, &problem);
        assert!(
            min >= 0.0 && max <= 1.0 + BOUND_TOLERANCE,
            "step {n}: min {min:e}, max {max}"
        );
    }
    let (min, max) = extrema(p, &problem);
    println!("after {steps} steps: min {min:e}, max {max}");
    // Diffusion and the low-order part flattened the pulse, which kept its mass.
    assert!(max < 1.0, "{max}");
}

/// How far the values of the tests of the bounds may exceed 1: the tolerance of the solves.
const BOUND_TOLERANCE: f64 = 1e-10;

/// The square pulse of 1 over `x` in `along` and `0.3 <= y <= 0.7` (and `0.3 <= z <= 0.7` on a 3D
/// `mesh`) in a concentration of 0.
fn pulse(mesh: &Mesh, along: std::ops::RangeInclusive<f64>) -> impl Fn([f64; 3]) -> f64 {
    let across = 1..mesh.dimension();
    move |x| {
        let inside = along.contains(&x[0]) && across.clone().all(|c| (0.3..=0.7).contains(&x[c]));
        if inside { 1.0 } else { 0.0 }
    }
}

/// The square pulse of [`discrete_maximum_principle`] with BDF2: the limiter is active (more
/// Newton iterations than stages), BDF2 undershoots at the trailing edge, where the steps fall
/// back to backward Euler, and the balance over each interval closes all the same, with the
/// limited fluxes as computed at the stages and the positivity booked.
#[test]
fn interval_balance_closes_with_the_limiter() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, 3);
    let test = "interval_balance_closes_with_the_limiter";
    assert_interval_balance_closes(&p, &mesh, mesh_size(3), test);
}

/// [`interval_balance_closes_with_the_limiter`] on the unit cube of 2 cubes per side refined
/// twice, the pulse a box: 4 intervals of one step, the largest residual 4.9e-12 of the scale, 36
/// Newton iterations in 5 stages.
#[test]
fn interval_balance_closes_with_the_limiter_3d() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_cube(&p, 2, 2);
    let test = "interval_balance_closes_with_the_limiter_3d";
    assert_interval_balance_closes(&p, &mesh, unit_cube_size(2, 2), test);
}

/// The pulse of [`assert_maximum_principle`] from `0.6 <= x <= 0.85`, near the outflow `right`,
/// on `mesh` of the nominal size `h` with BDF2 at the Courant number 0.5 until t = 0.25 in 4
/// intervals: the balance of each closes to `1e-9` of its largest term, no value below zero, the
/// limiter active, and the pulse reaches the outflow.
fn assert_interval_balance_closes(p: &Petsc, mesh: &Mesh, h: f64, test: &str) {
    let scratch = Scratch::new(test);
    let maps = direction_maps(&scratch, mesh);
    let a = 1.0;
    let flow = flow_along_x(mesh, &maps, a);
    let d = a * h / (2.0 * 100.0);
    let field = field(d, 0.0, 1.0, true, vec![dirichlet("left", 0.0)]);
    let inputs = Inputs {
        maps: &maps,
        flow: Some(&flow),
    };
    let dt = 0.5 * h / a;
    let steps = (0.25 / dt).round() as u32;
    let mut problem = Problem::new(
        mesh,
        &field,
        &fixed(f64::from(steps) * dt, dt),
        &ceed(),
        &common::parallel(),
        &SolverOptions::with_petsc_options("-ksp_rtol 1e-12"),
        &inputs,
    )
    .unwrap();
    // Near the outflow `right`, which it reaches in the steps.
    problem
        .set_initial_condition(pulse(mesh, 0.6..=0.85))
        .unwrap();
    let mut outflow = 0.0;
    for interval in 0..4 {
        problem.start_interval().unwrap();
        problem
            .step_to(f64::from(steps / 4 * (interval + 1)) * dt)
            .unwrap();
        let b = problem.interval_balance().unwrap();
        let (residual, scale) = interval_residual(&b);
        println!("interval {interval}: residual {residual:e} of {scale:e}: {b:?}");
        let right = b.boundary.iter().find(|i| i.tag == "right").unwrap();
        outflow -= right.advective;
        assert!(residual.abs() <= 1e-9 * scale, "{residual:e} of {scale:e}");
        let (min, _) = extrema(p, &problem);
        assert!(min >= 0.0, "{min:e}");
    }
    let stages = problem.jacobian_shifts().len();
    let newton = problem.nonlinear_iterations().unwrap();
    println!(
        "{newton} Newton iterations in {stages} stages, {} fallbacks",
        problem.fallbacks()
    );
    assert!(
        newton > stages,
        "{newton} Newton iterations in {stages} stages"
    );
    assert!(outflow > 0.0, "the pulse did not reach the outflow");
}

/// The residual of the balance `b` over an interval, `storage - (source + inflows + exchange +
/// positivity - advection defect)`, and its largest term.
fn interval_residual(b: &pde::MassBalance) -> (f64, f64) {
    let inflows: f64 = b.boundary.iter().map(|i| i.total()).sum();
    let residual =
        b.storage_rate - (b.source + inflows + b.exchange + b.positivity - b.advection_defect);
    let scale = b
        .boundary
        .iter()
        .flat_map(|i| [i.advective.abs(), i.diffusive.abs()])
        .chain([b.storage_rate.abs(), b.positivity.abs()])
        .fold(0.0, f64::max);
    (residual, scale)
}

/// The unit cube of 2 Kuhn cubes per side with its centre vertex moved from `(0.5, 0.5, 0.5)` to
/// `(0.5, 0.5, 0.97)`: the tetrahedra between it and the face `z = 1` are nearly flat (their
/// height 0.03 against edges of 0.5). Made on process 0, refined once (the slivers split into
/// slivers).
fn sliver_cube(p: &Petsc) -> Mesh {
    let generated = (p.comm().rank() == 0).then(|| {
        let mut cube = mesher::TetMesh::kuhn_box([0.0; 3], [1.0; 3], [2; 3], "domain", CUBE_SIDES);
        let centre = cube
            .vertices
            .iter()
            .position(|&v| v == [0.5; 3])
            .expect("the centre vertex");
        cube.vertices[centre] = [0.5, 0.5, 0.97];
        mesher::GeneratedMesh::Tetrahedra(cube)
    });
    Mesh::from_generated(p, generated.as_ref(), 1).unwrap()
}

/// A tracer entering through `left` at the cell Peclet number 100 (nominal mesh size 0.25 of the
/// refined cube) through the slivers of [`sliver_cube`], carried by the flow from `left`
/// (pressure 1) to `right` (0), at the Courant number 0.5 for 16 steps (the front crosses the
/// cube by step 8): the equilibrated velocities finite on every level; with backward Euler (as
/// [`discrete_maximum_principle`]) the minimum of every step at least 0 and its maximum at most 1
/// plus the tolerance of the solves (the nodes on `left` hold 1 exactly); with BDF2, in 4
/// intervals, the minimum of every step at least 0 and the balance of every interval closed to
/// `1e-10` of its largest term (measured 1.5e-14). (There is no interval balance of backward
/// Euler, and BDF2 exceeds 1 at the top of the rising front, by up to 0.017: its extrapolation,
/// as in 2D, see [`steep_front_stays_non_negative`].)
#[test]
fn sliver_keeps_non_negative_3d() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = sliver_cube(&p);
    let scratch = Scratch::new("sliver_keeps_non_negative_3d");
    let maps = direction_maps(&scratch, &mesh);
    let flow = flow_along_x(&mesh, &maps, 1.0);
    for level in 0..mesh.levels().len() {
        let velocity = flow.velocity(level);
        assert!(
            velocity.iter().flatten().all(|u| u.is_finite()),
            "level {level}: a velocity not finite"
        );
    }
    let h = 0.25;
    let d = h / (2.0 * 100.0);
    let field = field(d, 0.0, 1.0, true, vec![dirichlet("left", 1.0)]);
    let inputs = Inputs {
        maps: &maps,
        flow: Some(&flow),
    };
    let dt = 0.5 * h;
    let steps = 16;
    let front = |options: &str| {
        Problem::new(
            &mesh,
            &field,
            &fixed(f64::from(steps) * dt, dt),
            &ceed(),
            &common::parallel(),
            &SolverOptions::with_petsc_options(options),
            &inputs,
        )
        .unwrap()
    };
    let mut euler = front("-ts_bdf_order 1 -ksp_rtol 1e-12");
    let (mut lowest, mut highest) = (f64::INFINITY, f64::NEG_INFINITY);
    for n in 1..=steps {
        euler.step_to(f64::from(n) * dt).unwrap();
        let (min, max) = extrema(&p, &euler);
        lowest = lowest.min(min);
        highest = highest.max(max);
        assert!(
            min >= 0.0 && max <= 1.0 + BOUND_TOLERANCE,
            "backward Euler, step {n}: min {min:e}, max {max}"
        );
    }
    println!("backward Euler: lowest minimum {lowest:e}, highest maximum {highest}");
    // One problem of the field at a time (the PETSc options of its prefix).
    drop(euler);
    let mut bdf2 = front("-ksp_rtol 1e-12");
    let (mut lowest, mut highest, mut worst) = (f64::INFINITY, f64::NEG_INFINITY, 0.0_f64);
    for interval in 0..4 {
        bdf2.start_interval().unwrap();
        for n in 4 * interval + 1..=4 * (interval + 1) {
            bdf2.step_to(f64::from(n) * dt).unwrap();
            let (min, max) = extrema(&p, &bdf2);
            lowest = lowest.min(min);
            highest = highest.max(max);
            assert!(min >= 0.0, "BDF2, step {n}: min {min:e}, max {max}");
        }
        let b = bdf2.interval_balance().unwrap();
        let (residual, scale) = interval_residual(&b);
        worst = worst.max(residual.abs() / scale);
        assert!(
            residual.abs() <= 1e-10 * scale,
            "interval {interval}: {residual:e} of {scale:e}: {b:?}"
        );
    }
    println!(
        "BDF2: lowest minimum {lowest:e}, highest maximum {highest}, largest residual {worst:e} \
         of the scale; {} Newton iterations, {} fallbacks",
        bdf2.nonlinear_iterations().unwrap(),
        bdf2.fallbacks()
    );
    // The front crossed the cube: substance entered.
    assert!(bdf2.total_mass().unwrap() > 0.0);
}

/// `sin(pi x) sin(pi y)`, zero on the four sides of the unit square.
fn sines([x, y, _]: [f64; 3]) -> f64 {
    (PI * x).sin() * (PI * y).sin()
}

/// A manufactured solution of the transport, on the unit square with zero Dirichlet values on
/// its four sides.
#[derive(Clone, Copy, Debug)]
enum Manufactured {
    /// The steady `sin(pi x) sin(pi y)` of diffusion and decay (source
    /// `(2 pi^2 d + k) sin(pi x) sin(pi y)`), at t = 200 from 0 (steps of 1 s).
    Steady,
    /// `sin(pi x) sin(pi y) e^-t` carried by the uniform flow `a (1, 0.5)` with the cell Peclet
    /// number `peclet` on refinement 1 (halving with each refinement), at t = 1 (steps of
    /// [`DT`]).
    Advected { peclet: f64 },
}

impl Manufactured {
    fn name(self) -> String {
        match self {
            Manufactured::Steady => "diffusion and decay, steady".to_string(),
            Manufactured::Advected { peclet } => {
                format!("advection, Peclet {peclet} on refinement 1")
            }
        }
    }

    /// The L2 error at the end of the solution on refinement `refinements`, and the smallest
    /// value of the solution there, with the limiter `limiter`.
    fn error(self, p: &Petsc, scratch: &Scratch, refinements: u32, limiter: Limiter) -> [f64; 2] {
        let mesh = unit_square(p, refinements);
        let boundaries = SIDES.iter().map(|side| dirichlet(side, 0.0)).collect();
        // Zalesak's limiter has no derivative the Jacobian takes (the sums over the edges of a
        // node scale its fluxes): its iterations are a defect correction with the low-order
        // Jacobian, without line search (its steps need not decrease the norm of the residual),
        // and slower.
        let options = match limiter {
            Limiter::Convex => SolverOptions::with_petsc_options(ACCURATE),
            Limiter::Fct => SolverOptions::with_petsc_options(format!(
                "{ACCURATE} -snes_max_it 1000 -snes_linesearch_type basic"
            )),
        };
        match self {
            Manufactured::Steady => {
                let field = field(D, K, 1.0, false, boundaries);
                let maps = Maps::default();
                let inputs = Inputs {
                    maps: &maps,
                    flow: None,
                };
                let mut problem = Problem::new(
                    &mesh,
                    &field,
                    &fixed(200.0, 1.0),
                    &ceed(),
                    &common::parallel(),
                    &options,
                    &inputs,
                )
                .unwrap();
                problem.set_limiter(limiter);
                let points = problem.discretization().quadrature_points().to_vec();
                let lambda = 2.0 * PI * PI * D + K;
                for (f, &x) in problem.source_mut().iter_mut().zip(&points) {
                    *f = lambda * sines(x);
                }
                problem.step_to(200.0).unwrap();
                [
                    problem.l2_error(|x, _| sines(x)).unwrap(),
                    extrema(p, &problem).0,
                ]
            }
            Manufactured::Advected { peclet } => {
                let a = speed(peclet, D, 1) / 1.25_f64.sqrt();
                let u = [a, 0.5 * a];
                let maps = direction_maps(scratch, &mesh);
                let flow = diagonal_flow(&mesh, &maps, a);
                let inputs = Inputs {
                    maps: &maps,
                    flow: Some(&flow),
                };
                let field = field(D, K, POROSITY, true, boundaries);
                let mut problem = Problem::new(
                    &mesh,
                    &field,
                    &fixed(1.0, DT),
                    &ceed(),
                    &common::parallel(),
                    &options,
                    &inputs,
                )
                .unwrap();
                problem.set_limiter(limiter);
                problem.set_initial_condition(sines).unwrap();
                // The source of `phi c_t + u . grad c - div(phi d grad c) + phi k c = phi f`.
                let points = problem.discretization().quadrature_points().to_vec();
                let source: Vec<f64> = points
                    .iter()
                    .map(|&[x, y, _]| {
                        let [px, py] = [PI * x, PI * y];
                        let grad = [PI * px.cos() * py.sin(), PI * px.sin() * py.cos()];
                        let advection = u[0] * grad[0] + u[1] * grad[1];
                        (K - 1.0 + 2.0 * PI * PI * D) * sines([x, y, 0.0]) + advection / POROSITY
                    })
                    .collect();
                let steps = (1.0 / DT) as u32;
                let mut lowest = f64::INFINITY;
                for n in 1..=steps {
                    let t = f64::from(n) * DT;
                    for (f, g) in problem.source_mut().iter_mut().zip(&source) {
                        *f = g * (-t).exp();
                    }
                    problem.step_to(t).unwrap();
                    lowest = lowest.min(extrema(p, &problem).0);
                }
                [
                    problem.l2_error(|x, t| sines(x) * (-t).exp()).unwrap(),
                    lowest,
                ]
            }
        }
    }
}

/// The manufactured solutions of the convergence tests.
const CASES: [Manufactured; 3] = [
    Manufactured::Steady,
    Manufactured::Advected { peclet: 0.5 },
    Manufactured::Advected { peclet: 100.0 },
];

/// The observed orders of the errors `e`, refined by halving: `log2(e_l / e_(l+1))`.
fn orders(e: &[f64]) -> Vec<f64> {
    e.windows(2).map(|w| (w[0] / w[1]).log2()).collect()
}

/// The manufactured solutions of the transport converge with the mesh under algebraic flux
/// correction: the L2 errors on refinements 1, 2 and 3 of the unit square and their observed
/// orders, in a table of the test output, at least 1 for these smooth solutions.
#[test]
fn afc_converges() {
    let p = Petsc::init(&[]).unwrap();
    let scratch = Scratch::new("afc_converges");
    let mut table = vec![
        "| case | error r1 | error r2 | error r3 | order 1-2 | order 2-3 |".to_string(),
        "|---|---|---|---|---|---|".to_string(),
    ];
    let mut failures = Vec::new();
    for case in CASES {
        let errors: Vec<f64> = REFINEMENTS
            .iter()
            .map(|&r| case.error(&p, &scratch, r, Limiter::Convex)[0])
            .collect();
        let observed = orders(&errors);
        table.push(format!(
            "| {} | {:.3e} | {:.3e} | {:.3e} | {:.2} | {:.2} |",
            case.name(),
            errors[0],
            errors[1],
            errors[2],
            observed[0],
            observed[1]
        ));
        if observed.iter().any(|&o| o < 1.0) {
            failures.push(case.name());
        }
    }
    println!("{}", table.join("\n"));
    assert!(failures.is_empty(), "orders below 1: {failures:?}");
}

/// Monolithic convex limiting, the scheme of [`Problem`], against Zalesak's flux-corrected
/// transport with the same bounds, on the manufactured solutions (refinement 2): both keep the
/// solution non-negative, and convex limiting stays the choice unless the error of FCT is
/// smaller by more than 20 % (the plan's rule; the numbers are printed and in
/// `docs/methods/transport.md`).
#[test]
fn fct_against_convex_limiting() {
    let p = Petsc::init(&[]).unwrap();
    let scratch = Scratch::new("fct_against_convex_limiting");
    let refinements = 2;
    for case in CASES {
        let [convex, convex_min] = case.error(&p, &scratch, refinements, Limiter::Convex);
        let [fct, fct_min] = case.error(&p, &scratch, refinements, Limiter::Fct);
        println!(
            "{}: convex limiting error {convex:.4e} (min {convex_min:e}), FCT error {fct:.4e} \
             (min {fct_min:e}), FCT / convex {:.3}",
            case.name(),
            fct / convex
        );
        assert!(convex_min >= 0.0 && fct_min >= 0.0, "{}", case.name());
        assert!(
            fct >= 0.8 * convex,
            "{}: FCT better by more than 20 %: {fct} against {convex}",
            case.name()
        );
    }
}

#[test]
fn mpi_world_has_the_expected_size() {
    let p = Petsc::init(&[]).unwrap();
    assert_eq!(p.comm().size(), test_support::ranks());
}

#[test]
fn parallel_on_2_processes() {
    test_support::parallel(
        2,
        &[
            "mpi_world_has_the_expected_size",
            "discrete_maximum_principle",
            "discrete_maximum_principle_3d",
            "interval_balance_closes_with_the_limiter",
            "convex_ceed_matches_native",
        ],
    );
}

#[test]
fn parallel_on_3_processes() {
    test_support::parallel(
        3,
        &[
            "mpi_world_has_the_expected_size",
            "discrete_maximum_principle",
            "discrete_maximum_principle_3d",
        ],
    );
}
