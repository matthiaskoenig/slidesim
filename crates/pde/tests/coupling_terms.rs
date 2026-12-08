//! Tests of the element terms of [`Problem`] (a sink and a source per coarse element, which the
//! driven coupling of the cells sets), of its checkpoints, and of the positivity fallback of its
//! steps, on the unit square refined twice, its coarse triangles the elements of the cells: the
//! sink against its closed form, a stiff sink without negative values, the amount of a release,
//! the balance of the terms over an interval, the share of the Dirichlet nodes, and a repeated
//! step after a restore. nextest runs each test in its own process, so every test initializes
//! PETSc once; `parallel_on_2_processes` and `parallel_on_3_processes` run them again under
//! `mpiexec`.

mod common;

use common::{ceed, unit_cube, unit_square};
use contracts::{BoundarySpec, Coefficient, Condition, FieldSpec, Phase, SolverOptions, TimeSpec};
use maps::Maps;
use mesh::Mesh;
use pde::{Exchange, Inputs, MassBalance, Problem};
use petsc::Petsc;

/// The refinements of the unit square.
const REFINEMENTS: u32 = 2;

/// The porosity of the field.
const POROSITY: f64 = 0.5;

/// The diffusion coefficient of the field (um^2/s).
const D: f64 = 0.01;

/// The solves of the tests: to 1e-12, as the parallel runs compare at (see the global
/// constraints of the plan).
fn solver() -> SolverOptions {
    SolverOptions {
        linear_rtol: 1e-12,
        ..SolverOptions::default()
    }
}

fn no_maps() -> &'static Maps {
    static NONE: std::sync::LazyLock<Maps> = std::sync::LazyLock::new(Maps::default);
    &NONE
}

/// A field `c` with diffusion [`D`], porosity [`POROSITY`], no decay, source or advection, the
/// initial value `initial` and the Dirichlet value `left` on the side `left`, if any.
fn field(initial: f64, left: Option<f64>) -> FieldSpec {
    FieldSpec {
        id: "c".to_string(),
        diffusion: Coefficient::Constant(D),
        decay: Coefficient::Constant(0.0),
        source: Coefficient::Constant(0.0),
        porosity: Coefficient::Constant(POROSITY),
        phase: Phase::Blood,
        advection: false,
        initial,
        boundaries: left
            .map(|value| BoundarySpec {
                tag: "left".to_string(),
                condition: Condition::Dirichlet { value },
            })
            .into_iter()
            .collect(),
    }
}

fn time(dt: f64, adaptive: bool) -> TimeSpec {
    TimeSpec {
        end: 100.0,
        dt,
        adaptive,
        outputs: Vec::new(),
    }
}

/// The problem of `field` on `mesh`, with steps of `dt` (adaptive if `adaptive`).
fn problem(mesh: &Mesh, field: &FieldSpec, dt: f64, adaptive: bool) -> Problem {
    let inputs = Inputs {
        maps: no_maps(),
        flow: None,
    };
    Problem::new(
        mesh,
        field,
        &time(dt, adaptive),
        &ceed(),
        &common::parallel(),
        &solver(),
        &inputs,
    )
    .unwrap()
}

/// The exchange of every local coarse element of `mesh` with the field of `problem`.
fn exchange(mesh: &Mesh, problem: &Problem) -> Exchange {
    let cells: Vec<usize> = (0..mesh.levels()[0].height_stratum(0).unwrap().len()).collect();
    Exchange::new(
        problem.discretization(),
        mesh,
        &cells,
        &Coefficient::Constant(POROSITY),
        no_maps(),
    )
    .unwrap()
}

/// The sum of `values` over every process.
fn total(mesh: &Mesh, values: &[f64]) -> f64 {
    mesh.finest().comm().sum_real(values.iter().sum()).unwrap()
}

/// The carried amounts of `exchange`'s cells.
fn carried(problem: &Problem, exchange: &Exchange) -> Vec<f64> {
    let mut out = vec![0.0; exchange.len()];
    problem.carried(exchange, &mut out).unwrap();
    out
}

/// The smallest and the largest value of the solution of `problem` on every process, Dirichlet
/// values included.
fn extrema(mesh: &Mesh, problem: &Problem) -> (f64, f64) {
    let values = problem
        .local_solution()
        .unwrap()
        .with_array(<[f64]>::to_vec)
        .unwrap();
    let min = values.iter().copied().fold(f64::INFINITY, f64::min);
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let comm = mesh.finest().comm();
    (-comm.max_real(-min).unwrap(), comm.max_real(max).unwrap())
}

/// The residual of the balance `b`, `storage_rate - (source + inflows + exchange + positivity -
/// advection_defect)`, and its largest term.
fn closure(b: &MassBalance) -> (f64, f64) {
    let inflows: f64 = b.boundary.iter().map(|i| i.total()).sum();
    let residual =
        b.storage_rate - (b.source + inflows + b.exchange + b.positivity - b.advection_defect);
    let mut scale = [b.storage_rate, b.source, b.exchange, b.advection_defect]
        .iter()
        .fold(0.0_f64, |m, x| m.max(x.abs()));
    for i in &b.boundary {
        scale = scale.max(
            i.advective
                .abs()
                .max(i.diffusive.abs())
                .max(i.resupply.abs()),
        );
    }
    (residual, scale)
}

/// SplitMix64: uniform numbers in `[0, 1)`.
struct Random(u64);

impl Random {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A uniform field without Dirichlet values under the sink `kappa = 2` on every element stays
/// uniform and decays as `u0 exp(-2 t)`, with the error of BDF2 (of order 2 in the step); the
/// amounts carried add up to the loss of the field.
#[test]
fn sink_matches_closed_form() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, REFINEMENTS);
    let (u0, kappa, end) = (1.5, 2.0, 1.0);
    let mut errors = Vec::new();
    for dt in [0.02, 0.01] {
        let mut problem = problem(&mesh, &field(u0, None), dt, false);
        let exchange = exchange(&mesh, &problem);
        problem
            .set_element_terms(
                &vec![kappa; exchange.len()],
                &vec![0.0; exchange.len()],
                &exchange,
            )
            .unwrap();
        let start = problem.total_mass().unwrap();
        problem.step_to(end).unwrap();
        let (min, max) = extrema(&mesh, &problem);
        let exact = u0 * (-kappa * end).exp();
        // Uniform: the sink is lumped, the diffusion of a uniform field zero.
        assert!(max - min <= 1e-12 * exact, "min {min}, max {max}");
        errors.push((max - exact).abs());
        let carried = total(&mesh, &carried(&problem, &exchange));
        let loss = problem.total_mass().unwrap() - start;
        assert!(
            (carried - loss).abs() <= 1e-12 * loss.abs(),
            "carried {carried}, change {loss}"
        );
        assert_eq!(problem.fallbacks(), 0);
    }
    let order = (errors[0] / errors[1]).log2();
    println!("errors {errors:?}, order {order}");
    assert!(errors[1] < 1e-4 * u0, "{errors:?}");
    assert!((1.8..=2.2).contains(&order), "{errors:?}: order {order}");
}

/// A sink with `kappa dt = 1500` on every element next to the Dirichlet value 1 on `left`: BDF2
/// alone turns values negative (`u_(n+1) = (4 u_n - u_(n-1)) / (3 + 2 kappa dt)`); the steps
/// which would fall back to backward Euler, and no value is below zero.
#[test]
fn stiff_sink_stays_non_negative() {
    let p = Petsc::init(&[]).unwrap();
    stiff_sink(&unit_square(&p, REFINEMENTS));
}

/// [`stiff_sink_stays_non_negative`] on tetrahedra.
#[test]
fn stiff_sink_stays_non_negative_3d() {
    let p = Petsc::init(&[]).unwrap();
    stiff_sink(&unit_cube(&p, 2, 1));
}

/// The stiff sink next to the Dirichlet value 1 on `left` of `mesh` (see
/// [`stiff_sink_stays_non_negative`]).
fn stiff_sink(mesh: &Mesh) {
    let (kappa, dt) = (1500.0, 1.0);
    let mut problem = problem(mesh, &field(1.0, Some(1.0)), dt, false);
    let exchange = exchange(mesh, &problem);
    problem
        .set_element_terms(
            &vec![kappa; exchange.len()],
            &vec![0.0; exchange.len()],
            &exchange,
        )
        .unwrap();
    problem.start_interval().unwrap();
    for n in 1..=8 {
        problem.step_to(f64::from(n) * dt).unwrap();
        let (min, max) = extrema(mesh, &problem);
        assert!(min >= 0.0, "step {n}: minimum {min:e} (maximum {max})");
    }
    println!(
        "{} fallbacks, clamped {:e}",
        problem.fallbacks(),
        problem.clamped_amount()
    );
    assert!(problem.fallbacks() > 0);
    let balance = problem.interval_balance().unwrap();
    let (residual, scale) = closure(&balance);
    assert!(residual.abs() <= 1e-10 * scale, "{residual:e} of {scale:e}");
}

/// A release on each element (random amount rates) adds its amount: over 10 s, `10 release_i`
/// per element, exactly, and the field gains their sum.
#[test]
fn release_adds_its_amount() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, REFINEMENTS);
    let mut problem = problem(&mesh, &field(0.2, None), 0.5, false);
    let exchange = exchange(&mesh, &problem);
    let rank = mesh.finest().comm().rank() as u64;
    let mut random = Random(11 + rank);
    let release: Vec<f64> = (0..exchange.len()).map(|_| random.uniform()).collect();
    problem
        .set_element_terms(&vec![0.0; exchange.len()], &release, &exchange)
        .unwrap();
    let start = problem.total_mass().unwrap();
    problem.step_to(10.0).unwrap();
    for (c, r) in carried(&problem, &exchange).iter().zip(&release) {
        assert!(
            (c - 10.0 * r).abs() <= 1e-12 * 10.0 * r,
            "{c} against {}",
            10.0 * r
        );
    }
    let added = 10.0 * total(&mesh, &release);
    let gained = problem.total_mass().unwrap() - start;
    assert!(
        (gained - added).abs() <= 1e-10 * added,
        "gained {gained}, added {added}"
    );
}

/// A release of 1e8 times the one after it, the time integration started afresh between them:
/// the amounts carried after `start_carried` keep their digits (within 1e-12 of `h release_i`,
/// where the difference of the integrals since t = 0 lost about 1e-8 of them), and the balance
/// of the interval which spans both still closes.
#[test]
fn carried_amounts_keep_their_digits() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, REFINEMENTS);
    let mut problem = problem(&mesh, &field(0.2, None), 0.5, false);
    let exchange = exchange(&mesh, &problem);
    let rank = mesh.finest().comm().rank() as u64;
    let mut random = Random(17 + rank);
    let release: Vec<f64> = (0..exchange.len()).map(|_| random.uniform()).collect();
    let zero = vec![0.0; exchange.len()];
    problem.start_interval().unwrap();
    let start = problem.total_mass().unwrap();
    let large: Vec<f64> = release.iter().map(|r| 1e8 * r).collect();
    problem.set_element_terms(&zero, &large, &exchange).unwrap();
    problem.step_to(10.0).unwrap();
    // Nothing given back, but the time integration starts afresh (as in a driven split step).
    exchange.give_back(&mut problem, &zero).unwrap();
    problem.start_carried().unwrap();
    problem
        .set_element_terms(&zero, &release, &exchange)
        .unwrap();
    problem.step_to(12.0).unwrap();
    for (c, r) in carried(&problem, &exchange).iter().zip(&release) {
        assert!(
            (c - 2.0 * r).abs() <= 1e-12 * 2.0 * r,
            "{c} against {}",
            2.0 * r
        );
    }
    let balance = problem.interval_balance().unwrap();
    let (residual, scale) = closure(&balance);
    assert!(residual.abs() <= 1e-12 * scale, "{residual:e} of {scale:e}");
    let added = total(&mesh, &large) * 10.0 + total(&mesh, &release) * 2.0;
    let gained = problem.total_mass().unwrap() - start;
    assert!(
        (gained - added).abs() <= 1e-10 * added,
        "gained {gained}, added {added}"
    );
    assert!(
        (balance.exchange * 12.0 - added).abs() <= 1e-12 * added,
        "exchange {} against {added}",
        balance.exchange * 12.0
    );
}

/// The time means of the field over the cells ([`Problem::time_means`]) are those the amounts
/// carried by a sink imply, `-carried_i / (kappa_i V_i h)`, within 1e-12 (the same weights of
/// the BDF steps), next to a Dirichlet wall too, over two split steps with a restart between them
/// and a start of the means at each; a field held at its value has that value as its time mean.
#[test]
fn time_means_are_those_of_the_carried_amounts() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, REFINEMENTS);
    let mut problem = problem(&mesh, &field(0.5, Some(1.0)), 0.25, false);
    let exchange = exchange(&mesh, &problem);
    let rank = mesh.finest().comm().rank() as u64;
    let mut random = Random(19 + rank);
    let n = exchange.len();
    let mut t = 0.0;
    for _ in 0..2 {
        problem.start_carried().unwrap();
        let kappa: Vec<f64> = (0..n).map(|_| 0.1 + 2.0 * random.uniform()).collect();
        problem
            .set_element_terms(&kappa, &vec![0.0; n], &exchange)
            .unwrap();
        let h = 1.5;
        t += h;
        problem.step_to(t).unwrap();
        let carried = carried(&problem, &exchange);
        let mut means = vec![0.0; n];
        problem.time_means(&exchange, &mut means).unwrap();
        for i in 0..n {
            let implied = -carried[i] / (kappa[i] * exchange.volumes()[i] * h);
            assert!(
                (means[i] - implied).abs() <= 1e-12 * implied.abs(),
                "cell {i}: {} against {implied}",
                means[i]
            );
        }
        exchange.give_back(&mut problem, &vec![0.0; n]).unwrap();
    }
    // Without terms, a uniform field at the Dirichlet value stays there.
    drop(problem);
    let mut held = problem_at(&mesh, 1.0);
    let exchange = self::exchange(&mesh, &held);
    held.start_carried().unwrap();
    held.step_to(1.0).unwrap();
    let mut means = vec![0.0; exchange.len()];
    held.time_means(&exchange, &mut means).unwrap();
    for m in &means {
        assert!((m - 1.0).abs() <= 1e-12, "{m}");
    }
}

/// A problem of [`field`] with the initial value and the Dirichlet value `value`.
fn problem_at(mesh: &Mesh, value: f64) -> Problem {
    problem(mesh, &field(value, Some(value)), 0.25, false)
}

/// Sinks and releases which change between the intervals, next to a Dirichlet wall, with
/// changes by the cells among them: the balance of each interval closes, its exchange is what
/// the terms carried and the cells gave, and the amounts carried restart with
/// `start_carried`.
#[test]
fn balance_books_terms_as_exchange() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, REFINEMENTS);
    let mut problem = problem(&mesh, &field(0.5, Some(1.0)), 0.25, false);
    let exchange = exchange(&mesh, &problem);
    let rank = mesh.finest().comm().rank() as u64;
    let mut random = Random(3 + rank);
    let mut t = 0.0;
    for interval in 0..3 {
        problem.start_interval().unwrap();
        problem.start_carried().unwrap();
        let start = problem.total_mass().unwrap();
        let kappa: Vec<f64> = (0..exchange.len())
            .map(|_| 3.0 * random.uniform())
            .collect();
        let release: Vec<f64> = (0..exchange.len())
            .map(|i| {
                if i % 3 == interval {
                    random.uniform()
                } else {
                    0.0
                }
            })
            .collect();
        problem
            .set_element_terms(&kappa, &release, &exchange)
            .unwrap();
        problem.step_to(t + 0.6).unwrap();
        // The cells give some back between the steps.
        let delta: Vec<f64> = (0..exchange.len())
            .map(|_| 0.01 * random.uniform())
            .collect();
        let given = exchange.give_back(&mut problem, &delta).unwrap().exchange;
        t += 1.3;
        problem.step_to(t).unwrap();
        let balance = problem.interval_balance().unwrap();
        let (residual, scale) = closure(&balance);
        eprintln!("interval {interval}: {balance:?}\nresidual {residual:e} of {scale:e}");
        assert!(residual.abs() <= 1e-12 * scale, "{residual:e} of {scale:e}");
        let duration = 1.3;
        let carried = total(&mesh, &carried(&problem, &exchange));
        assert!(
            (balance.exchange * duration - (carried + given)).abs() <= 1e-12 * scale * duration,
            "exchange {} against carried {carried} and given {given}",
            balance.exchange * duration
        );
        let storage = (problem.total_mass().unwrap() - start) / duration;
        assert!((balance.storage_rate - storage).abs() <= 1e-12 * scale);
    }
}

/// A sink next to a Dirichlet wall: the share of the Dirichlet nodes, `kappa u_D D'` per unit of
/// time with `D'` the volume of the wall's nodes in the elements (what a uniform release given
/// back sends through the wall), is carried and booked as resupply through the wall.
#[test]
fn dirichlet_share_is_resupply() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, REFINEMENTS);
    let (kappa, wall) = (0.5, 2.0);
    let mut problem = problem(&mesh, &field(1.0, Some(wall)), 0.25, false);
    let exchange = exchange(&mesh, &problem);
    problem
        .set_element_terms(
            &vec![kappa; exchange.len()],
            &vec![0.0; exchange.len()],
            &exchange,
        )
        .unwrap();
    let end = 2.0;
    problem.step_to(end).unwrap();
    let balance = problem.interval_balance().unwrap();
    let (residual, scale) = closure(&balance);
    assert!(residual.abs() <= 1e-12 * scale, "{residual:e} of {scale:e}");
    let carried = total(&mesh, &carried(&problem, &exchange));
    assert!((balance.exchange * end - carried).abs() <= 1e-12 * carried.abs());
    let left = balance.boundary.iter().find(|b| b.tag == "left").unwrap();
    // A uniform increase of 1 mM sends the share of the wall's nodes out through it.
    let ones = vec![1.0; exchange.len()];
    let resupply = exchange.give_back(&mut problem, &ones).unwrap().resupply;
    assert_eq!(resupply[0].0, "left");
    let wall_volume = -resupply[0].1;
    let expected = kappa * wall * wall_volume;
    println!("resupply {} against {expected}", left.resupply);
    assert!(expected > 0.0);
    assert!(
        (left.resupply - expected).abs() <= 1e-12 * expected,
        "resupply {} against {expected}",
        left.resupply
    );
}

/// The state after `steps` passes of `problem` from its checkpoint `checkpoint`: each pass
/// restores, sets the terms and steps to `end`. Returns the solution, the balance and the
/// carried amounts of the last pass.
fn pass(
    problem: &mut Problem,
    exchange: &Exchange,
    checkpoint: &pde::Checkpoint,
    kappa: &[f64],
    end: f64,
) -> (Vec<f64>, MassBalance, Vec<f64>) {
    problem.restore(checkpoint).unwrap();
    problem
        .set_element_terms(kappa, &vec![0.0; kappa.len()], exchange)
        .unwrap();
    problem.step_to(end).unwrap();
    let solution = problem.solution().with_array(<[f64]>::to_vec).unwrap();
    (
        solution,
        problem.interval_balance().unwrap(),
        carried(problem, exchange),
    )
}

/// Steps, a restore, and the same steps again: the fields, the balances and the amounts carried
/// are equal bit for bit, also after a pass with other terms in between (whose sink rebuilt the
/// multigrid), from a checkpoint at the start and after a change by the cells.
fn restore_repeats_bitwise(adaptive: bool) {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, REFINEMENTS);
    let mut problem = problem(&mesh, &field(0.5, Some(1.0)), 0.1, adaptive);
    let exchange = exchange(&mesh, &problem);
    let n = exchange.len();
    let mild: Vec<f64> = (0..n).map(|i| 0.5 + 0.1 * (i % 4) as f64).collect();
    let stiff = vec![400.0; n];
    let mut end = 0.0;
    for round in 0..2 {
        let checkpoint = problem.checkpoint().unwrap();
        assert!(checkpoint.exact());
        end += 0.75;
        problem.start_carried().unwrap();
        let first = pass(&mut problem, &exchange, &checkpoint, &mild, end);
        let builds = problem.preconditioner_builds();
        pass(&mut problem, &exchange, &checkpoint, &stiff, end);
        assert!(
            problem.preconditioner_builds() > builds,
            "round {round}: the stiff sink rebuilt no preconditioner"
        );
        let again = pass(&mut problem, &exchange, &checkpoint, &mild, end);
        assert!(first.0 == again.0, "round {round}: the solutions differ");
        assert_eq!(first.1, again.1, "round {round}");
        assert!(
            first.2 == again.2,
            "round {round}: the carried amounts differ"
        );
        // On to the next round from a change by the cells (a restart).
        let delta = vec![0.01; n];
        exchange.give_back(&mut problem, &delta).unwrap();
    }
}

#[test]
fn restore_repeats_bitwise_with_fixed_steps() {
    restore_repeats_bitwise(false);
}

#[test]
fn restore_repeats_bitwise_with_adaptive_steps() {
    restore_repeats_bitwise(true);
}

#[test]
fn mpi_world_has_the_expected_size() {
    let p = Petsc::init(&[]).unwrap();
    assert_eq!(p.comm().size(), test_support::ranks());
}

/// The tests of the terms on 2 processes (the restores repeat bit for bit on one process only:
/// the coarse solver of the multigrid, algebraic multigrid in parallel, is set up again).
#[test]
fn parallel_on_2_processes() {
    test_support::parallel(
        2,
        &[
            "mpi_world_has_the_expected_size",
            "sink_matches_closed_form",
            "stiff_sink_stays_non_negative",
            "stiff_sink_stays_non_negative_3d",
            "release_adds_its_amount",
            "balance_books_terms_as_exchange",
            "dirichlet_share_is_resupply",
            "clamped_amounts_are_booked",
            "builds_by_reason_sum_to_builds",
        ],
    );
}

#[test]
fn parallel_on_3_processes() {
    test_support::parallel(
        3,
        &[
            "mpi_world_has_the_expected_size",
            "stiff_sink_stays_non_negative",
            "stiff_sink_stays_non_negative_3d",
            "balance_books_terms_as_exchange",
        ],
    );
}

/// The linear iterations of the steps of `problem` from `start` to `end` with the sink `kappa`
/// on every element, and whether the multigrid was rebuilt for them.
fn sink_steps(problem: &mut Problem, exchange: &Exchange, kappa: f64, end: f64) -> (usize, bool) {
    let (iterations, builds) = (
        problem.linear_iterations().unwrap(),
        problem.preconditioner_builds(),
    );
    let n = exchange.len();
    problem
        .set_element_terms(&vec![kappa; n], &vec![0.0; n], exchange)
        .unwrap();
    problem.step_to(end).unwrap();
    (
        problem.linear_iterations().unwrap() - iterations,
        problem.preconditioner_builds() > builds,
    )
}

/// A sink which changes by 10 % between split steps keeps the multigrid (the diagonal of the
/// Jacobian moves by less than `SINK_RANGE`); a sink twice as large gets its own. Measured with
/// the multigrid rebuilt for every change of the sink instead (`SINK_RANGE` 1): 134 Krylov
/// iterations for the split step of the changed sink against 133 kept (60 in the split step
/// before, where the sink did not change: the change, not the preconditioner, costs them).
#[test]
fn small_sink_changes_keep_the_multigrid() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, REFINEMENTS);
    let dt = 0.1;
    let mut problem = problem(&mesh, &field(1.0, Some(1.0)), dt, false);
    let exchange = exchange(&mesh, &problem);
    let kappa = 50.0;
    // Settle the shift, then a split step of its own sink: its own preconditioner.
    sink_steps(&mut problem, &exchange, kappa, 1.0);
    let (same, _) = sink_steps(&mut problem, &exchange, kappa, 2.0);
    let (changed, rebuilt) = sink_steps(&mut problem, &exchange, 1.1 * kappa, 3.0);
    println!("Krylov iterations: unchanged sink {same}, sink 10 % larger {changed}");
    assert!(!rebuilt, "a sink 10 % apart rebuilt the multigrid");
    let (_, rebuilt) = sink_steps(&mut problem, &exchange, 2.2 * kappa, 4.0);
    assert!(rebuilt, "a sink twice as large kept the multigrid");
}

/// The builds of the multigrid by their reason add up to the builds, which are counted on their
/// own: the first build (`initial`), the shift of BDF2 which two stages in a row have
/// (`repeated_shift`), a sink 2.2 times as large (`sink`) and one 10 times as large, which moves
/// the diagonal of the Jacobian beyond the range of the shifts (`out_of_range`), each once.
#[test]
fn builds_by_reason_sum_to_builds() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, REFINEMENTS);
    let mut problem = problem(&mesh, &field(1.0, Some(1.0)), 0.1, false);
    let exchange = exchange(&mesh, &problem);
    let kappa = 5.0;
    sink_steps(&mut problem, &exchange, kappa, 1.0);
    sink_steps(&mut problem, &exchange, 2.2 * kappa, 2.0);
    sink_steps(&mut problem, &exchange, 22.0 * kappa, 3.0);
    let reasons = problem.preconditioner_builds_by_reason();
    assert_eq!(
        reasons.total(),
        problem.preconditioner_builds() as u64,
        "{reasons:?}"
    );
    assert_eq!(
        reasons,
        pde::BuildReasons {
            initial: 1,
            out_of_range: 1,
            repeated_shift: 1,
            sink: 1
        }
    );
}

/// The scenario of [`small_sink_changes_keep_the_multigrid`]: the split step of a sink twice as
/// large adds one build for the sink, and none for another reason.
#[test]
fn sink_change_beyond_range_counts_as_sink() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, REFINEMENTS);
    let mut problem = problem(&mesh, &field(1.0, Some(1.0)), 0.1, false);
    let exchange = exchange(&mesh, &problem);
    let kappa = 50.0;
    sink_steps(&mut problem, &exchange, kappa, 1.0);
    sink_steps(&mut problem, &exchange, kappa, 2.0);
    sink_steps(&mut problem, &exchange, 1.1 * kappa, 3.0);
    let before = problem.preconditioner_builds_by_reason();
    sink_steps(&mut problem, &exchange, 2.2 * kappa, 4.0);
    let after = problem.preconditioner_builds_by_reason();
    assert_eq!(
        after,
        pde::BuildReasons {
            sink: before.sink + 1,
            ..before
        }
    );
}

/// Values set to zero by a large margin: under `-snes_rtol 1e-3` the tolerance of the positivity
/// is 1e-3 of the Dirichlet value 1, and the undershoots of BDF2 under the stiff sink, of order
/// 1e-4, are clamped instead of taken again. The steps are solved all the same: 6 Newton
/// iterations each, whatever the residual (the limiter makes the equations piecewise linear,
/// and Newton's method lands on their solution), with linear solves to 1e-12. The balance over
/// the interval closes to 1e-12 with a positivity far above that, positive (substance added),
/// and not the amount clamped: the steps of BDF2 after a change carry it on (see `Integral`).
#[test]
fn clamped_amounts_are_booked() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, REFINEMENTS);
    let solver = SolverOptions {
        linear_rtol: 1e-12,
        petsc_options: "-snes_rtol 1e-3 -snes_ksp_ew 0 -snes_convergence_test skip \
                        -snes_max_it 6"
            .to_string(),
    };
    let inputs = Inputs {
        maps: no_maps(),
        flow: None,
    };
    let field = field(1.0, Some(1.0));
    let mut problem = Problem::new(
        &mesh,
        &field,
        &time(1.0, false),
        &ceed(),
        &common::parallel(),
        &solver,
        &inputs,
    )
    .unwrap();
    assert_eq!(problem.linear_rtol().unwrap(), 1e-3);
    let exchange = exchange(&mesh, &problem);
    let n = exchange.len();
    problem
        .set_element_terms(&vec![1500.0; n], &vec![0.0; n], &exchange)
        .unwrap();
    let end = 6.0;
    problem.step_to(end).unwrap();
    let (min, _) = extrema(&mesh, &problem);
    assert!(min >= 0.0, "{min:e}");
    let balance = problem.interval_balance().unwrap();
    let (residual, scale) = closure(&balance);
    let clamped = problem.clamped_amount();
    println!(
        "positivity {:e} (clamped {clamped:e}, {} fallbacks), residual {residual:e} of {scale:e}",
        balance.positivity * end,
        problem.fallbacks()
    );
    assert!(residual.abs() <= 1e-12 * scale, "{residual:e} of {scale:e}");
    assert!(
        balance.positivity > 1e6 * residual.abs().max(1e-12 * scale),
        "{balance:?}"
    );
    // Not the amount clamped: booking it would leave a residual far above the tolerance.
    let difference = (balance.positivity * end - clamped).abs();
    assert!(
        difference > 1e3 * residual.abs().max(1e-12 * scale) * end,
        "{difference:e}"
    );
}
