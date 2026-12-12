//! Tests of the transport of [`Problem`] where advection dominates (algebraic flux correction,
//! see `docs/methods/transport.md`): a front entering a field of zero at the cell Peclet numbers
//! 1e4 and 1e5 and the Courant numbers 5 and 20 on refinements 0 to 2 of the unit square, steps
//! whose nonlinear solve does not converge taken again (on the unit square and on the tetrahedra
//! of the unit cube; and a checkpoint after them exact), the same results on 1, 2 and 3
//! processes, and the error of a solve which fails naming its field, time and cause. nextest runs
//! each test in its own process, so every test initializes PETSc once.

mod common;

use common::{Scratch, ceed, map_of, unit_cube, unit_cube_size, unit_square};
use contracts::{
    BoundarySpec, Coefficient, Condition, Direction, FieldSpec, Perfusion, Phase, PressureBoundary,
    SolverOptions, TimeSpec,
};
use maps::Maps;
use mesh::Mesh;
use pde::{Flow, Inputs, PdeError, Problem};
use petsc::Petsc;

/// The environment variable with the results of one process for the runs on several.
const REFERENCE: &str = "VOXSTRATA_HIGH_PECLET_REFERENCE";

/// The option which decides the length of the steps from the Courant number of their upwinding
/// (see `Problem::step_to`).
const COURANT_LIMIT: &str = "-afc_courant_limit 2";

/// The speed of the flow along `x` (um/s).
const SPEED: f64 = 1.0;

/// The nominal mesh size of `unit_square.msh` refined `refinements` times.
fn mesh_size(refinements: u32) -> f64 {
    0.25 / f64::from(1 << refinements)
}

/// The direction map of the flow, `x + 0.5 y + 0.25 z` (in 2D `x + 0.5 y`), for the cells of
/// this process.
fn direction_maps(scratch: &Scratch, mesh: &Mesh) -> Maps {
    map_of(scratch, mesh, "direction", |[x, y, z]| {
        x + 0.5 * y + 0.25 * z
    })
}

/// The uniform flow `(SPEED, 0)` (um/s), in 3D `(SPEED, 0, 0)`, from `left` to `right`: no flow
/// through the other sides.
fn flow_along_x(mesh: &Mesh, maps: &Maps) -> Flow {
    let perfusion = Perfusion {
        viscosity: 1.0,
        k_along: Some(Coefficient::Constant(1.0)),
        k_across: Coefficient::Constant(1.0),
        direction: Some(Direction {
            map: "direction".to_string(),
            g0: 1e-6,
        }),
        terminal_conductance_total_um3_per_s_pa: Default::default(),
        boundaries: [("left", SPEED), ("right", 0.0)]
            .iter()
            .map(|&(tag, pressure)| PressureBoundary {
                tag: tag.to_string(),
                pressure,
            })
            .collect(),
    };
    Flow::solve(mesh, &perfusion, maps, &ceed(), "").unwrap()
}

/// The front of the tests: a field `c` of zero (porosity 1, no decay, no source) which the
/// concentration 1 on `left` enters, carried by the uniform flow along `x` with the cell Peclet
/// number `peclet` (`|w| h / (2 d)`) and the Courant number `courant` (`|w| dt / h`) on a mesh of
/// the nominal size `h`, for `steps` steps.
struct Front {
    mesh: Mesh,
    maps: Maps,
    flow: Flow,
    field: FieldSpec,
    time: TimeSpec,
    _scratch: Scratch,
}

impl Front {
    /// The front on `unit_square.msh` refined `refinements` times.
    fn new(p: &Petsc, refinements: u32, peclet: f64, courant: f64, steps: u32) -> Front {
        let mesh = unit_square(p, refinements);
        Front::on(mesh, mesh_size(refinements), peclet, courant, steps)
    }

    /// The front on the unit cube of 2 cubes per side refined `refinements` times.
    fn cube(p: &Petsc, refinements: u32, peclet: f64, courant: f64, steps: u32) -> Front {
        let mesh = unit_cube(p, 2, refinements);
        Front::on(mesh, unit_cube_size(2, refinements), peclet, courant, steps)
    }

    /// The front on `mesh` of the nominal size `h`.
    fn on(mesh: Mesh, h: f64, peclet: f64, courant: f64, steps: u32) -> Front {
        let scratch = Scratch::new("high_peclet");
        let maps = direction_maps(&scratch, &mesh);
        let flow = flow_along_x(&mesh, &maps);
        let dt = courant * h / SPEED;
        let field = FieldSpec {
            id: "c".to_string(),
            diffusion: Coefficient::Constant(SPEED * h / (2.0 * peclet)),
            decay: Coefficient::Constant(0.0),
            source: Coefficient::Constant(0.0),
            porosity: Coefficient::Constant(1.0),
            phase: Phase::Blood,
            advection: true,
            initial: 0.0,
            boundaries: vec![BoundarySpec {
                tag: "left".to_string(),
                condition: Condition::Dirichlet { value: 1.0 },
            }],
        };
        let time = TimeSpec {
            end: f64::from(steps) * dt,
            dt,
            adaptive: false,
            outputs: Vec::new(),
        };
        Front {
            mesh,
            maps,
            flow,
            field,
            time,
            _scratch: scratch,
        }
    }

    fn problem(&self, options: &str) -> Problem {
        let inputs = Inputs {
            maps: &self.maps,
            flow: Some(&self.flow),
        };
        Problem::new(
            &self.mesh,
            &self.field,
            &self.time,
            &ceed(),
            &common::parallel(),
            &SolverOptions::with_petsc_options(options),
            &inputs,
        )
        .unwrap()
    }
}

/// The smallest value of the solution of `problem` on every process, Dirichlet values included.
fn minimum(p: &Petsc, problem: &Problem) -> f64 {
    let values = problem
        .local_solution()
        .unwrap()
        .with_array(<[f64]>::to_vec)
        .unwrap();
    let min = values.iter().copied().fold(f64::INFINITY, f64::min);
    -p.comm().max_real(-min).unwrap()
}

/// Steps `problem` to the end of `time`, the balance over each step on its own: every step
/// non-negative, the balance of every step closed to `1e-9` of its largest term. Returns the
/// advective outflow through `right` in all.
fn run(p: &Petsc, problem: &mut Problem, time: &TimeSpec, label: &str) -> f64 {
    let steps = (time.end / time.dt).round() as u32;
    let mut outflow = 0.0;
    for n in 1..=steps {
        problem.start_interval().unwrap();
        let t = f64::from(n) * time.dt;
        if let Err(e) = problem.step_to(t) {
            panic!("{label}: step {n} failed: {e}");
        }
        let min = minimum(p, problem);
        assert!(min >= 0.0, "{label}: step {n}: minimum {min:e}");
        let b = problem.interval_balance().unwrap();
        let inflows: f64 = b.boundary.iter().map(|i| i.total()).sum();
        let residual =
            b.storage_rate - (b.source + inflows + b.exchange + b.positivity - b.advection_defect);
        let scale = b
            .boundary
            .iter()
            .flat_map(|i| [i.advective.abs(), i.diffusive.abs()])
            .chain([b.storage_rate.abs(), b.positivity.abs()])
            .fold(0.0, f64::max);
        assert!(
            residual.abs() <= 1e-9 * scale,
            "{label}: step {n}: balance residual {residual:e} of {scale:e}"
        );
        let right = b.boundary.iter().find(|i| i.tag == "right").unwrap();
        outflow -= right.advective * time.dt;
    }
    outflow
}

/// A front entering a field of zero at the cell Peclet numbers 1e4 and 1e5 and the Courant
/// numbers 5 and 20, on refinements 0, 1 and 2 of the unit square, in 16 steps (it leaves
/// through `right`), with `-afc_courant_limit 2`: every step of `dt` is taken in as many steps of
/// BDF2 as bring the Courant number of their upwinding to 2 or below, none is taken again, no
/// value is below zero, and the balance of every step closes. Before, with steps of `dt`, the
/// Newton iterations stalled (`SNES DIVERGED_MAX_IT`, `DIVERGED_LINE_SEARCH`) or the Krylov
/// solves stagnated (`KSP DIVERGED_ITS`) from the Courant number 5 on (see
/// `docs/methods/transport.md`).
#[test]
fn front_at_high_peclet_converges() {
    let p = Petsc::init(&[]).unwrap();
    for refinements in 0..=2 {
        for peclet in [1e4, 1e5] {
            for courant in [5.0, 20.0] {
                let label =
                    format!("refinement {refinements}, Peclet {peclet:e}, Courant {courant}");
                let front = Front::new(&p, refinements, peclet, courant, 16);
                let mut problem = front.problem(COURANT_LIMIT);
                let outflow = run(&p, &mut problem, &front.time, &label);
                println!(
                    "{label}: upwinding Courant {:.2}, {} steps a step; {} Newton iterations, {} \
                     linear iterations, {} fallbacks; outflow {outflow:e}",
                    front.time.dt * problem.upwind_rate(),
                    problem.steps_per_step(),
                    problem.nonlinear_iterations().unwrap(),
                    problem.linear_iterations().unwrap(),
                    problem.fallbacks()
                );
                assert!(problem.steps_per_step() > 1, "{label}");
                assert_eq!(problem.recovered_steps(), 0, "{label}");
                assert!(outflow > 0.0, "{label}: the front did not leave");
                assert!(problem.total_mass().unwrap() > 0.5, "{label}");
            }
        }
    }
}

/// The front of refinement 3 at the Courant number 20 with steps of `dt` of BDF2 (the default,
/// without `-afc_courant_limit`): 6 of its 8 steps do not converge and are taken again, 5 with
/// backward Euler at the full step and 1 also in 2 steps of it (after the full step failed),
/// each non-negative with its balance closed.
#[test]
fn failed_steps_are_taken_again() {
    let p = Petsc::init(&[]).unwrap();
    let front = Front::new(&p, 3, 1e4, 20.0, 8);
    let mut problem = front.problem("");
    assert_eq!(problem.steps_per_step(), 1);
    run(&p, &mut problem, &front.time, "steps of dt");
    println!(
        "{} steps taken again, {} attempts in shorter steps; {} Newton iterations",
        problem.recovered_steps(),
        problem.shortened_attempts(),
        problem.nonlinear_iterations().unwrap()
    );
    assert_eq!(problem.recovered_steps(), 6);
    assert_eq!(problem.shortened_attempts(), 1);
    assert!((problem.time() - front.time.end).abs() < 1e-12);
}

/// [`failed_steps_are_taken_again`] on the unit cube of 2 cubes per side refined once: the
/// fallback of BDF2 on tetrahedra. 2 of the 8 steps do not converge and are taken again with
/// backward Euler at the full step, each non-negative with its balance closed.
#[test]
fn failed_steps_are_taken_again_3d() {
    let p = Petsc::init(&[]).unwrap();
    let front = Front::cube(&p, 1, 1e4, 20.0, 8);
    let mut problem = front.problem("");
    assert_eq!(problem.steps_per_step(), 1);
    run(&p, &mut problem, &front.time, "steps of dt");
    println!(
        "{} steps taken again, {} attempts in shorter steps; {} Newton iterations",
        problem.recovered_steps(),
        problem.shortened_attempts(),
        problem.nonlinear_iterations().unwrap()
    );
    assert_eq!(problem.recovered_steps(), 2);
    assert_eq!(problem.shortened_attempts(), 0);
    assert!((problem.time() - front.time.end).abs() < 1e-12);
}

/// Adaptive steps keep the Courant number of their upwinding at the limit of
/// `-afc_courant_limit 2` or below: the field of the front of refinement 1 at the Courant number
/// 20, at its inflow value everywhere (a steady state, in which the adaptor takes the whole step
/// of `dt` at once), with adaptive steps takes at least as many steps over `dt` as that limit
/// allows, every step non-negative and its balance closed.
#[test]
fn adaptive_steps_keep_the_courant_limit() {
    let p = Petsc::init(&[]).unwrap();
    let mut front = Front::new(&p, 1, 1e4, 20.0, 1);
    front.field.initial = 1.0;
    front.time.adaptive = true;
    let mut problem = front.problem(COURANT_LIMIT);
    let rate = problem.upwind_rate();
    let courant = front.time.dt * rate;
    assert!(courant > 20.0, "upwinding Courant {courant}");
    run(&p, &mut problem, &front.time, "adaptive steps");
    let steps = problem.steps().unwrap();
    let least = (courant / 2.0).ceil() as usize;
    println!("upwinding Courant {courant:.2} of dt: {steps} adaptive steps (at least {least})");
    assert!(steps >= least, "{steps} steps, at least {least}");
    assert_eq!(problem.recovered_steps(), 0);
}

/// A checkpoint right after a step taken again in shorter steps is exact: the steps after a
/// restore to it are those after it, bit for bit (the bounds of the limiter after the shorter
/// steps are those of a restart).
#[test]
fn checkpoint_after_shorter_steps_is_exact() {
    let p = Petsc::init(&[]).unwrap();
    let front = Front::new(&p, 3, 1e4, 20.0, 8);
    let dt = front.time.dt;
    let mut problem = front.problem("");
    let mut n = 0;
    while problem.shortened_attempts() == 0 {
        n += 1;
        assert!(n <= 8, "no step in shorter steps within 8 steps of dt");
        problem.step_to(f64::from(n) * dt).unwrap();
    }
    let checkpoint = problem.checkpoint().unwrap();
    assert!(checkpoint.exact());
    let after = |problem: &mut Problem| {
        problem.step_to(f64::from(n + 2) * dt).unwrap();
        problem
            .local_solution()
            .unwrap()
            .with_array(<[f64]>::to_vec)
            .unwrap()
    };
    let first = after(&mut problem);
    problem.restore(&checkpoint).unwrap();
    let again = after(&mut problem);
    println!("checkpoint after step {n}; 2 steps after it repeated");
    assert!(
        first
            .iter()
            .zip(&again)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

/// A step whose solve fails also when taken again ends the run with an error which names the
/// field, the time of the last step which succeeded and the converged reason of the solver: here
/// a source which is not a number from `t = 2 dt` on (`SNES DIVERGED_FUNCTION_NANORINF`). Also with
/// the options which make a solver which does not converge an error inside PETSc, where the time
/// integration cannot go on: the error of PETSc, not the state of the solver which failed.
#[test]
fn failed_solve_names_field_time_and_reason() {
    let p = Petsc::init(&[]).unwrap();
    let front = Front::new(&p, 1, 1e4, 1.0, 4);
    let dt = front.time.dt;
    // The converged reason, or where the SNES raises the error before it sets its reason, the
    // message of the error.
    let reason = "SNES DIVERGED_FUNCTION_NANORINF";
    for (options, cause) in [
        ("", reason),
        (
            "-snes_error_if_not_converged",
            "SNESSolve has not converged due to infinity or NaN norm",
        ),
        ("-ts_error_if_step_fails", reason),
    ] {
        let mut problem = front.problem(options);
        problem.step_to(2.0 * dt).unwrap();
        problem.source_mut().fill(f64::NAN);
        let e = problem.step_to(4.0 * dt).unwrap_err();
        let message = e.to_string();
        println!("{options:?}: {message}");
        let PdeError::Diverged { field, reason, t } = &e else {
            panic!("{options:?}: expected Diverged, got {e}");
        };
        assert_eq!(field, "c");
        assert_eq!(*t, 2.0 * dt);
        assert!(reason.starts_with(cause), "{options:?}: {reason}");
        let time = format!("t = {} s", 2.0 * dt);
        for part in ["field 'c'", time.as_str(), cause] {
            assert!(
                message.contains(part),
                "{options:?}: {part} not in {message}"
            );
        }
        // What it reached stays readable; the problem does not step again.
        assert_eq!(problem.time(), 2.0 * dt);
        assert!(minimum(&p, &problem) >= 0.0);
        assert!(matches!(
            problem.step_to(4.0 * dt).unwrap_err(),
            PdeError::Poisoned { .. }
        ));
    }
}

#[test]
fn mpi_world_has_the_expected_size() {
    let p = Petsc::init(&[]).unwrap();
    assert_eq!(p.comm().size(), test_support::ranks());
}

/// The results `parallel_on_*_processes` compares between process counts: the L2 norm and the
/// total mass of the front of refinement 2 at the cell Peclet number 1e4 and the Courant numbers
/// 5 and 20 (the setting of the channel of the driven coupling), after 2 steps and 1 step
/// (the front inside the square, and passing `right`), with `-afc_courant_limit 2`: the Courant
/// number of the upwinding decides how long the steps are, the same on every process count, and
/// none is taken again.
fn parity_results(p: &Petsc) -> Vec<f64> {
    let mut results = Vec::new();
    for (courant, steps) in [(5.0, 2), (20.0, 1)] {
        let front = Front::new(p, 2, 1e4, courant, steps);
        let mut problem = front.problem(COURANT_LIMIT);
        run(p, &mut problem, &front.time, "parity");
        assert_eq!(problem.recovered_steps(), 0);
        results.extend([problem.l2_norm().unwrap(), problem.total_mass().unwrap()]);
    }
    results
}

/// Runs [`parity_results`] on one process, then the test `test` itself on `ranks` processes
/// with them in [`REFERENCE`], where it compares its results with them: within `1e-10`
/// relative. Then the error of a failed solve on `ranks` processes.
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
                    "mpi_world_has_the_expected_size",
                    "failed_solve_names_field_time_and_reason",
                    "failed_steps_are_taken_again_3d",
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
