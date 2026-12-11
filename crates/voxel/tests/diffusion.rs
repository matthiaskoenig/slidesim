//! The implicit diffusion of the transport on the CPU: one backward Euler step of the diffusion
//! after each sweep, solved by the conjugate gradient, preconditioned by the tissue multigrid
//! where the step couples the cells and by Jacobi where it hardly does.

use contracts::{Coefficient, Precision, VoxelOptions};
use voxel::transport::{
    BoundaryTotals, DIFFUSION_MAX_ITERATIONS, DIFFUSION_RESIDUAL_FLOOR, DIFFUSION_RTOL_DOUBLE,
    Diffusion, KAPPA_VCYCLE, Preconditioner, Transport, TransportPlan,
};
use voxel::{PerfusionProblem, VoxelError};

mod common;

use common::box_with_bead_faces;
use common::reference::{Case, DEFAULT_DT};
use common::sweep::{channel_field, random_state, source_channel};
use common::transport::{
    D_SPT, balance, block, no_flow, on_one_thread, plan_at, set_10_flow, still_field,
};

/// The plan of the block of [`block`] of 32^3 voxels of 5 um for the SPT diffusion at the step
/// `dt`, and the state of a pulse of 1 mM in its middle voxel.
fn pulse(dt: f64) -> (PerfusionProblem, TransportPlan, Vec<f64>) {
    let problem = block(32, 5.0);
    let field = still_field(D_SPT, 0.0, &[], 0.0);
    let plan = plan_at(
        &problem,
        &no_flow(&problem),
        &field,
        &VoxelOptions::default(),
        dt,
    );
    let mut u = vec![0.0; plan.cells()];
    let middle = problem.grid.index([16; 3]);
    u[plan.cell_of_voxel(middle).unwrap()] = 1.0;
    (problem, plan, u)
}

/// No boundary's totals: a block without beads or roots.
fn no_totals() -> BoundaryTotals {
    BoundaryTotals {
        inflow: Vec::new(),
        outflow: Vec::new(),
        continuity: 0.0,
    }
}

#[test]
fn a_pure_diffusion_step_solves_backward_euler_to_its_tolerance() {
    // The pulse at 5 um, 700 um^2/s and 10 s: `d dt / h^2 = 280` per face, kappa 1680, the
    // V-cycle. The solve's true residual is within its tolerance of the right-hand side `S u' /
    // dt`, 1e-12 raised to the floor `8 eps (1 + 2 kappa)` (6e-12 at kappa 1680); the
    // values applied in flux form, `u' - dt / S sum D (x_c - x_nb)` of the solution `x`, differ
    // from it by `dt r / S`, so their own residual is within the operator's norm, `1 + 2 kappa`,
    // times that; the amount stays to rounding.
    let dt = 10.0;
    let (problem, plan, u) = pulse(dt);
    let mut diffusion = on_one_thread(|| Diffusion::new(&plan, dt, Precision::Double))
        .unwrap()
        .expect("the field diffuses");
    let kappa = diffusion.kappa();
    assert!((kappa / 1680.0 - 1.0).abs() < 1e-12, "kappa {kappa}");
    assert_eq!(diffusion.preconditioner(), Preconditioner::VCycle);
    let mut next = u.clone();
    let stats = on_one_thread(|| diffusion.step(&mut next, &[], &mut no_totals())).unwrap();
    eprintln!("the pulse at kappa {kappa}: {stats:?}");
    assert_eq!(stats.preconditioner, Preconditioner::VCycle);
    let tolerance =
        DIFFUSION_RTOL_DOUBLE.max(DIFFUSION_RESIDUAL_FLOOR * f64::EPSILON * (1.0 + 2.0 * kappa));
    assert!(stats.residual <= tolerance, "{stats:?}");
    assert!(stats.iterations >= 1, "{stats:?}");

    // The residual of the system at the values, from the grid alone: every voxel a cell of
    // storage `phi h^3`, every face of conductance `d phi h`.
    let grid = problem.grid;
    let (h, phi) = (5.0, 0.15);
    let (s, g) = (phi * h * h * h, D_SPT * phi * h);
    let [nx, ny, nz] = grid.dims;
    let stride = [1, nx, nx * ny];
    let (mut r2, mut b2) = (0.0, 0.0);
    for v in 0..grid.len() {
        let c = plan.cell_of_voxel(v).unwrap();
        let ijk = grid.ijk(v);
        let mut r = s / dt * (next[c] - u[c]);
        for d in 0..3 {
            for (inside, w) in [
                (ijk[d] > 0, v.wrapping_sub(stride[d])),
                (ijk[d] + 1 < [nx, ny, nz][d], v + stride[d]),
            ] {
                if inside {
                    r += g * (next[c] - next[plan.cell_of_voxel(w).unwrap()]);
                }
            }
        }
        r2 += r * r;
        b2 += (s / dt * u[c]).powi(2);
    }
    let relative = (r2 / b2).sqrt();
    eprintln!("the values' residual {relative:e} of the right-hand side");
    assert!(relative <= tolerance * (1.0 + 2.0 * kappa), "{relative:e}");
    let amount: f64 = next.iter().map(|x| s * x).sum();
    assert!((amount / s - 1.0).abs() <= 1e-13, "the amount {amount}");
}

#[test]
fn implicit_diffusion_keeps_a_constant_field_constant() {
    // A box between an arterial bead face (held at 5 mM, its links diffusing) and a venous one
    // (no term), no flow, every value 5 mM, 5 um and the SPT diffusion: 10 steps of 10 s keep
    // every value within 1e-14 of 5.
    let problem = box_with_bead_faces([12, 9, 7], 5.0, 0.0, 0.0);
    let field = still_field(D_SPT, 5.0, &["A_terminal"], 5.0);
    let plan = plan_at(
        &problem,
        &no_flow(&problem),
        &field,
        &VoxelOptions::default(),
        10.0,
    );
    let mut transport = Transport::new(plan, 1).unwrap();
    transport.advance(100.0).unwrap();
    let diffusion = transport.diffusion().unwrap().expect("the field diffuses");
    assert_eq!(diffusion.preconditioner, Preconditioner::VCycle);
    let deviation = (transport.state().unwrap().iter())
        .map(|u| (u - 5.0).abs())
        .fold(0.0, f64::max);
    eprintln!("a constant field after 10 steps ({diffusion:?}): deviation {deviation:e}");
    assert!(deviation <= 1e-14, "{deviation:e}");
}

#[test]
fn implicit_diffusion_stays_positive_and_within_the_range_at_any_step() {
    // The pulse at `d dt / h^2 = 280` and at a tenth and a hundredth of it: after each of 10
    // steps every value at least 0 and at most the pulse's, the amount kept; the floor at 0
    // (the solve's tolerance alone takes a value below it) adds at most 1e-12 of the amount.
    for dt in [10.0, 1.0, 0.1] {
        let (_, plan, u) = pulse(dt);
        let s = plan.storage()[0];
        let mut transport = Transport::new(plan, 1).unwrap();
        transport.set_state(&u).unwrap();
        for n in 1..=10 {
            transport.advance(f64::from(n) * dt).unwrap();
            let state = transport.state().unwrap();
            let (least, most) = (state.iter())
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, m), &x| {
                    (l.min(x), m.max(x))
                });
            assert!(
                least >= 0.0 && most <= 1.0,
                "{dt} s, step {n}: [{least:e}, {most}]"
            );
            let amount = transport.amounts().unwrap().tissue;
            assert!(
                (amount / s - 1.0).abs() <= 1e-12,
                "{dt} s, step {n}: {amount}"
            );
        }
        let tally = transport.diffusion().unwrap().unwrap();
        eprintln!("{dt} s: {tally:?}");
        assert!(tally.floored_amount <= 1e-12 * s, "{dt} s: {tally:?}");
    }
}

#[test]
fn the_floors_amount_keeps_its_bits_on_any_number_of_threads() {
    // The pulse at kappa 1.18 (the V-cycle), 10 steps on 1, 3 and 8 threads: far from the pulse
    // the exact values lie below the solve's tolerance, which takes thousands of cells below 0
    // that the floor sets to 0, and the amount it added is summed in a fixed order (per block of
    // the cells, then the blocks in their order), so its bits do not move with the threads, nor do
    // the values', the iterations' or the cells floored.
    let dt = 0.007;
    let run = |threads| {
        let (_, plan, u) = pulse(dt);
        let mut transport = Transport::new(plan, threads).unwrap();
        transport.set_state(&u).unwrap();
        transport.advance(10.0 * dt).unwrap();
        let state: Vec<u64> = (transport.state().unwrap().iter())
            .map(|x| x.to_bits())
            .collect();
        (state, transport.diffusion().unwrap().unwrap())
    };
    let (state, tally) = run(1);
    eprintln!("1 thread: {tally:?}");
    assert!(tally.floored > 1000, "{tally:?}");
    for threads in [3, 8] {
        let (other_state, other) = run(threads);
        assert!(other_state == state, "{threads} threads: the values");
        assert_eq!(other.floored, tally.floored, "{threads} threads");
        assert_eq!(
            other.max_iterations, tally.max_iterations,
            "{threads} threads"
        );
        assert_eq!(
            other.floored_amount.to_bits(),
            tally.floored_amount.to_bits(),
            "{threads} threads: {} against {}",
            other.floored_amount,
            tally.floored_amount
        );
    }
}

#[test]
fn a_restarted_solve_meets_its_tolerance_again() {
    // The pulse at kappa 0.042 (Jacobi) and at 16.8 (the V-cycle), 6 steps in double with the
    // conjugate gradient restarted from its true residual once a step, at its first convergence
    // (`restart_the_diffusion_once_a_step`, as where the recurrence's residual drifted): a restart
    // a step, at least one iteration more each, the values within 1e-12 of the pulse of the solve
    // without restarts and the amount kept.
    for dt in [2.5e-4, 0.1] {
        let run = |restart: bool| {
            let (_, plan, u) = pulse(dt);
            let mut transport = Transport::new(plan, 1).unwrap();
            if restart {
                voxel::testing::restart_the_diffusion_once_a_step(&mut transport);
            }
            transport.set_state(&u).unwrap();
            transport.advance(6.0 * dt).unwrap();
            let amount = transport.amounts().unwrap().tissue;
            let tally = transport.diffusion().unwrap().unwrap();
            (transport.state().unwrap(), amount, tally)
        };
        let (plain, amount, plain_tally) = run(false);
        let (restarted, restarted_amount, tally) = run(true);
        eprintln!("{dt} s: {plain_tally:?} against {tally:?}");
        assert_eq!(plain_tally.restarts, 0, "{dt} s: {plain_tally:?}");
        assert_eq!(tally.restarts, 6, "{dt} s: {tally:?}");
        assert!(
            tally.mean_iterations >= plain_tally.mean_iterations + 1.0,
            "{dt} s: {tally:?}"
        );
        let deviation = (plain.iter().zip(&restarted))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(deviation <= 1e-12, "{dt} s: {deviation:e}");
        assert!(
            (restarted_amount / amount - 1.0).abs() <= 1e-13,
            "{dt} s: {restarted_amount} against {amount}"
        );
    }
}

#[test]
fn a_diffusion_that_does_not_converge_names_its_step_and_the_remedy() {
    // The pulse at kappa 1680 under Jacobi (`diffusion_with`), which does not converge within
    // `DIFFUSION_MAX_ITERATIONS`: the error names the field, the diffusion number, the iterations
    // and the residual, and a shorter `time.dt` as the remedy; stepped on its own, outside a
    // transport, it knows no time of the step.
    let (_, plan, u) = pulse(10.0);
    let mut diffusion =
        voxel::testing::diffusion_with(&plan, 10.0, Precision::Double, Preconditioner::Jacobi)
            .unwrap()
            .unwrap();
    let mut next = u.clone();
    let error = on_one_thread(|| diffusion.step(&mut next, &[], &mut no_totals())).unwrap_err();
    let VoxelError::Diffusion {
        ref field,
        time,
        kappa,
        iterations,
        residual,
    } = error
    else {
        panic!("{error:?}");
    };
    assert_eq!(field, "ged");
    assert!(time.is_nan(), "{error}");
    assert_eq!(kappa, 1680.0);
    assert_eq!(iterations, DIFFUSION_MAX_ITERATIONS);
    assert!(residual > DIFFUSION_RTOL_DOUBLE, "{error}");
    let message = error.to_string();
    assert!(
        message.contains("diffusion number 1.680e3")
            && message.contains("200 iterations")
            && message.contains("a shorter `time.dt`"),
        "{message}"
    );
}

#[test]
fn a_field_without_diffusion_skips_the_solve() {
    // Diffusion 0: no solve, the sweep's values are the step's; a field that is not advected
    // either keeps every value's bits.
    let (problem, flow, mut field) = set_10_flow("trees");
    field.diffusion = Coefficient::Constant(0.0);
    let options = VoxelOptions::default();
    let plan = plan_at(&problem, &flow, &field, &options, DEFAULT_DT);
    for precision in [Precision::Double, Precision::Single] {
        let diffusion = on_one_thread(|| Diffusion::new(&plan, DEFAULT_DT, precision)).unwrap();
        assert!(diffusion.is_none(), "{precision:?}");
    }
    field.advection = false;
    let plan = plan_at(&problem, &flow, &field, &options, DEFAULT_DT);
    let u = random_state(plan.cells(), 5);
    let mut transport = Transport::new(plan, 1).unwrap();
    assert_eq!(transport.diffusion().unwrap(), None);
    transport.set_state(&u).unwrap();
    transport.advance(10.0 * DEFAULT_DT).unwrap();
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert!(bits(&transport.state().unwrap()) == bits(&u));
}

#[test]
fn a_tiny_kappa_converges_by_jacobi_in_3_iterations() {
    // Set 10 beads at 1000 um, the shipped step, the bolus for 60 s: kappa 4.5e-4, Jacobi, at
    // most 3 iterations a step, the balance closed.
    let case = *(Case::ALL.iter())
        .find(|c| c.mode == "beads" && c.voxel_um == 1000.0 && c.bolus)
        .unwrap();
    let (problem, flow, field) = set_10_flow("beads");
    let plan = plan_at(&problem, &flow, &field, &case.options(), DEFAULT_DT);
    let mut transport = Transport::new(plan, 1).unwrap();
    let start = transport.amounts().unwrap();
    transport.advance(60.0).unwrap();
    let tally = transport.diffusion().unwrap().expect("the field diffuses");
    eprintln!("set 10 beads at 1000 um, {DEFAULT_DT} s: {tally:?}");
    assert!(tally.kappa < KAPPA_VCYCLE, "{tally:?}");
    assert_eq!(tally.preconditioner, Preconditioner::Jacobi);
    assert_eq!(tally.steps, 240);
    assert!(tally.max_iterations <= 3, "{tally:?}");
    let residual = balance(&transport, start.tissue + start.lumen);
    assert!(residual.abs() <= 1e-13, "{residual:e}");
}

#[test]
fn the_single_diffusion_runs_in_float_near_the_double() {
    // The pulse at kappa 1680 and at 1.68, one step in each precision: the single path's values
    // are floats, at least 0, within 1e-5 of the pulse of the double's at 1.68 and 1e-4 at 1680,
    // where float values hold the solution only to about `eps_f kappa` (measured 6.4e-5); its
    // solve stops on the recurrence's residual at 1e-6.
    for (dt, within) in [(10.0, 1e-4), (0.01, 1e-5)] {
        let (_, plan, u) = pulse(dt);
        let run = |precision| {
            let mut diffusion = on_one_thread(|| Diffusion::new(&plan, dt, precision))
                .unwrap()
                .unwrap();
            let mut next = u.clone();
            let stats = on_one_thread(|| diffusion.step(&mut next, &[], &mut no_totals())).unwrap();
            (next, stats)
        };
        let (double, _) = run(Precision::Double);
        let (single, stats) = run(Precision::Single);
        eprintln!("the pulse at {dt} s in single: {stats:?}");
        assert!(
            stats.residual <= voxel::transport::DIFFUSION_RTOL_SINGLE,
            "{stats:?}"
        );
        assert!(single.iter().all(|&x| x >= 0.0 && x == x as f32 as f64));
        let worst = (single.iter().zip(&double))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        eprintln!("the pulse at {dt} s: single within {worst:e} of double");
        assert!(worst <= within, "{dt} s: {worst:e}");
    }
}

/// The values of the channel of [`source_channel`] (40 voxels of 100 um, an in-flow of 1e4
/// um^3/s, no source) with a field of 300 um^2/s entering at 1 mM from the arterial bead, after
/// 300 s in steps of `dt` s.
fn channel_after(dt: f64) -> Vec<f64> {
    let (problem, flow) = source_channel(40, 1e4, 0.0);
    let field = channel_field(300.0);
    let plan = plan_at(&problem, &flow, &field, &VoxelOptions::default(), dt);
    let mut transport = Transport::new(plan, 1).unwrap();
    transport.advance(300.0).unwrap();
    transport.state().unwrap()
}

#[test]
fn the_time_error_of_the_split_step_falls_at_first_order() {
    // The front of the channel against a run at a 64th of the step, from steps of 10 s (two
    // thirds of a voxel's transit, and kappa 0.6): the error of the split steps (the sweep, then
    // the diffusion) falls at first order, by at least 2^0.9 per halving.
    let dt = 10.0;
    let reference = channel_after(dt / 64.0);
    let errors: Vec<f64> = [dt, dt / 2.0, dt / 4.0]
        .iter()
        .map(|&step| {
            let values = channel_after(step);
            (values.iter().zip(&reference))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max)
        })
        .collect();
    eprintln!("the largest error at {dt} s, its half and its quarter: {errors:?}");
    for pair in errors.windows(2) {
        assert!(
            pair[0] / pair[1] >= 2f64.powf(0.9),
            "{errors:?}: a halving took the error by {}",
            pair[0] / pair[1]
        );
    }
    assert!(
        errors[0] > 1e-3,
        "the front moved too little to measure: {errors:?}"
    );
}

/// The bits of the state, the amounts and the boundary's totals of `transport`.
fn results(transport: &Transport) -> Vec<u64> {
    let amounts = transport.amounts().unwrap();
    let totals = transport.boundary().unwrap();
    (transport.state().unwrap().into_iter())
        .chain([amounts.tissue, amounts.lumen, totals.continuity])
        .chain(totals.inflow)
        .chain(totals.outflow)
        .map(f64::to_bits)
        .collect()
}

#[test]
fn the_diffusion_is_bitwise_alike_on_one_and_four_threads() {
    // The pulse at kappa 1680 (the V-cycle) and set 10 beads at 1000 um with its bolus (Jacobi,
    // its arterial and portal bead links diffusing), 10 steps each: the same bits on one thread
    // and on four.
    let (_, pulse_plan, u) = pulse(10.0);
    let case = *(Case::ALL.iter())
        .find(|c| c.mode == "beads" && c.voxel_um == 1000.0 && c.bolus)
        .unwrap();
    let (problem, flow, field) = set_10_flow("beads");
    let beads = plan_at(&problem, &flow, &field, &case.options(), 10.0 * DEFAULT_DT);
    for (what, plan, start) in [
        ("the pulse", pulse_plan, Some(u)),
        ("set 10 beads", beads, None),
    ] {
        let run = |threads: usize| {
            let mut transport = Transport::new(plan.clone(), threads).unwrap();
            if let Some(u) = &start {
                transport.set_state(u).unwrap();
            }
            transport.advance(10.0 * plan.dt()).unwrap();
            (results(&transport), transport.diffusion().unwrap().unwrap())
        };
        let (one, tally) = run(1);
        let (four, _) = run(4);
        eprintln!("{what}: {tally:?}");
        assert!(
            one == four,
            "{what}: the bits differ on one and four threads"
        );
    }
}

/// The milliseconds and iterations of one step of `diffusion` from the values `u`, the least of
/// five runs, or what kept it from converging.
fn timed(diffusion: &mut Diffusion, u: &[f64], end: &[f64]) -> String {
    let mut best = f64::INFINITY;
    let mut iterations = 0;
    for _ in 0..5 {
        let mut next = u.to_vec();
        let mut totals = BoundaryTotals {
            inflow: vec![0.0; end.len()],
            outflow: vec![0.0; end.len()],
            continuity: 0.0,
        };
        let start = std::time::Instant::now();
        match diffusion.step(&mut next, end, &mut totals) {
            Ok(stats) => iterations = stats.iterations,
            Err(e) => return format!("{e}"),
        }
        best = best.min(start.elapsed().as_secs_f64() * 1e3);
    }
    format!("{best:.2} ({iterations})")
}

/// A case of the measures: its name, its plan, its values after the sweep, its boundaries'
/// inflow at the step's end and its step.
type Measured = (String, TransportPlan, Vec<f64>, Vec<f64>, f64);

#[test]
#[ignore = "a measurement: run with --run-ignored only, alone, on a release build"]
fn measure_the_preconditioners_cost_by_kappa() {
    // One diffusion step's cost with Jacobi and with the V-cycle, by the diffusion number: set 10
    // trees at 400 um after 20 s of the bolus (the front entering the tissue) at steps that give
    // the kappas of the vessel sets (set 1000 at 100 um 0.045 and set 10 at 200 um 0.011 at the
    // shipped step, kappa scaling with dt / h^2), and the SPT pulse of 32^3 voxels of 5 um (the
    // lobule's kappa 1680 at 10 s); in double and in single, on 4 threads.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let case = *(Case::ALL.iter())
        .find(|c| c.mode == "trees" && c.voxel_um == 400.0 && c.bolus)
        .unwrap();
    let (problem, flow, field) = common::transport::set_10_flow_at("trees", 400.0);
    let options = case.options();
    let plan = pool.install(|| plan_at(&problem, &flow, &field, &options, DEFAULT_DT));
    let mut transport = Transport::new(plan.clone(), 4).unwrap();
    transport.advance(20.0).unwrap();
    let u = transport.state().unwrap();
    let end: Vec<f64> = plan
        .boundaries()
        .iter()
        .map(|b| b.inflow.at(20.0))
        .collect();
    let (_, pulse_plan, pulse_u) = pulse(10.0);
    let mut cases: Vec<Measured> = Vec::new();
    for dt in [0.25, 1.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0] {
        cases.push((
            format!("set 10 at 400 um, {dt} s"),
            plan.clone(),
            u.clone(),
            end.clone(),
            dt,
        ));
    }
    for dt in [0.01, 0.1, 1.0, 10.0] {
        let name = format!("pulse at 5 um, {dt} s");
        cases.push((name, pulse_plan.clone(), pulse_u.clone(), Vec::new(), dt));
    }
    eprintln!("| case | precision | kappa | Jacobi ms (its.) | V-cycle ms (its.) |");
    for (name, plan, u, end, dt) in &cases {
        for precision in [Precision::Double, Precision::Single] {
            let build = |p| {
                pool.install(|| voxel::testing::diffusion_with(plan, *dt, precision, p))
                    .unwrap()
                    .unwrap()
            };
            let (mut jacobi, mut vcycle) =
                (build(Preconditioner::Jacobi), build(Preconditioner::VCycle));
            let kappa = jacobi.kappa();
            let j = pool.install(|| timed(&mut jacobi, u, end));
            let v = pool.install(|| timed(&mut vcycle, u, end));
            eprintln!("| {name} | {precision:?} | {kappa:.3e} | {j} | {v} |");
        }
    }
}

/// The process's resident and peak resident memory in bytes (`VmRSS`, `VmHWM`).
fn resident() -> (u64, u64) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let field = |name: &str| -> u64 {
        let line = status.lines().find(|l| l.starts_with(name)).unwrap();
        line.split_whitespace()
            .nth(1)
            .unwrap()
            .parse::<u64>()
            .unwrap()
            * 1024
    };
    (field("VmRSS:"), field("VmHWM:"))
}

/// What a field's diffusion with `preconditioner` holds and peaks at in bytes per voxel of the
/// grid, on set 10 trees at 400 um: the growth of the resident memory from before its build to
/// after its first step (every vector written, the step's values among them), and of the peak
/// from a reset just before the build; in double. Alone in its process, which a test run gives.
fn bytes_of_a_diffusion(preconditioner: Preconditioner) {
    let case = *(Case::ALL.iter())
        .find(|c| c.mode == "trees" && c.voxel_um == 400.0 && c.bolus)
        .unwrap();
    let (problem, flow, field) = common::transport::set_10_flow_at("trees", 400.0);
    let plan = plan_at(&problem, &flow, &field, &case.options(), DEFAULT_DT);
    let voxels = problem.grid.len() as f64;
    let u = vec![0.5; plan.cells()];
    let end: Vec<f64> = plan.boundaries().iter().map(|b| b.inflow.at(1.0)).collect();
    std::fs::write("/proc/self/clear_refs", "5").unwrap();
    let (rss, _) = resident();
    let mut diffusion = on_one_thread(|| {
        voxel::testing::diffusion_with(&plan, DEFAULT_DT, Precision::Double, preconditioner)
    })
    .unwrap()
    .unwrap();
    let mut next = u.clone();
    let mut totals = BoundaryTotals {
        inflow: vec![0.0; end.len()],
        outflow: vec![0.0; end.len()],
        continuity: 0.0,
    };
    on_one_thread(|| diffusion.step(&mut next, &end, &mut totals)).unwrap();
    let (after, peak) = resident();
    eprintln!(
        "{preconditioner:?}: {:.1} bytes per voxel held, {:.1} at the peak ({voxels:e} voxels)",
        (after as f64 - rss as f64) / voxels,
        (peak as f64 - rss as f64) / voxels
    );
}

#[test]
#[ignore = "a measurement: run with --run-ignored only, alone"]
fn measure_the_bytes_of_a_diffusion_by_jacobi_per_voxel() {
    bytes_of_a_diffusion(Preconditioner::Jacobi);
}

#[test]
#[ignore = "a measurement: run with --run-ignored only, alone"]
fn measure_the_bytes_of_a_diffusion_by_the_vcycle_per_voxel() {
    bytes_of_a_diffusion(Preconditioner::VCycle);
}

#[test]
#[ignore = "a measurement: run with --run-ignored only, alone, on a release build"]
fn measure_the_step_with_and_without_the_diffusion() {
    // The wall time of a transport's step on 8 CPU threads, set 10 at 400 um in both modes over
    // 10 s of the bolus at the shipped step: the field of 300 um^2/s against the same field
    // without diffusion, the sweep's alone.
    for mode in ["beads", "trees"] {
        let case = *(Case::ALL.iter())
            .find(|c| c.mode == mode && c.voxel_um == 400.0 && c.bolus)
            .unwrap();
        let (problem, flow, field) = common::transport::set_10_flow_at(mode, 400.0);
        for d in [300.0, 0.0] {
            let mut field = field.clone();
            field.diffusion = Coefficient::Constant(d);
            let plan = plan_at(&problem, &flow, &field, &case.options(), DEFAULT_DT);
            let mut transport = Transport::new(plan, 8).unwrap();
            let start = std::time::Instant::now();
            transport.advance(10.0).unwrap();
            let ms = start.elapsed().as_secs_f64() * 1e3 / transport.steps() as f64;
            eprintln!("set 10 {mode} at 400 um, diffusion {d}: {ms:.1} ms per step");
        }
    }
}

#[test]
fn the_single_diffusion_is_bitwise_alike_on_one_and_four_threads() {
    // The single path, in float as a device runs it, on the pulse at kappa 1680 (the V-cycle) and
    // at kappa 0.0168 (Jacobi): the values, the iterations and the residual the same bits on one
    // thread and on four.
    for dt in [10.0, 1e-4] {
        let (_, plan, u) = pulse(dt);
        let run = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let mut diffusion = Diffusion::new(&plan, dt, Precision::Single)
                    .unwrap()
                    .unwrap();
                let mut next = u.clone();
                let stats = diffusion.step(&mut next, &[], &mut no_totals()).unwrap();
                let bits: Vec<u64> = next.iter().map(|x| x.to_bits()).collect();
                (
                    bits,
                    stats.iterations,
                    stats.residual.to_bits(),
                    stats.preconditioner,
                )
            })
        };
        let (one, four) = (run(1), run(4));
        eprintln!("{dt} s: {:?}, {} iterations", one.3, one.1);
        assert!(
            one == four,
            "{dt} s: the single path's bits differ on one and four threads"
        );
    }
}

#[test]
fn a_pulse_at_a_kappa_of_ten_thousand_converges() {
    // The pulse at 60 s, kappa 10080: double's true residual cannot fall far below `eps (1 + 2
    // kappa)` of the right-hand side, so the tolerance rises to that floor; the solve converges
    // within it and keeps the amount.
    let dt = 60.0;
    let (_, plan, u) = pulse(dt);
    let mut diffusion = on_one_thread(|| Diffusion::new(&plan, dt, Precision::Double))
        .unwrap()
        .unwrap();
    let kappa = diffusion.kappa();
    let mut next = u.clone();
    let stats = on_one_thread(|| diffusion.step(&mut next, &[], &mut no_totals())).unwrap();
    eprintln!("the pulse at kappa {kappa}: {stats:?}");
    assert!(kappa > 1e4, "{kappa}");
    let floor = DIFFUSION_RESIDUAL_FLOOR * f64::EPSILON * (1.0 + 2.0 * kappa);
    assert!(
        stats.residual <= DIFFUSION_RTOL_DOUBLE.max(floor),
        "{stats:?}"
    );
    let s = plan.storage()[0];
    let amount: f64 = next.iter().map(|x| s * x).sum();
    assert!((amount / s - 1.0).abs() <= 1e-12, "the amount {amount}");
}

#[test]
fn a_rest_step_diffuses_as_a_diffusion_built_at_its_step() {
    // The pulse (a field that is not advected: the sweep keeps every value) at a step of 10 s
    // advanced to 25 s: a whole step of 10 s and the rest of 15 s in two halves of 7.5 s, the
    // transport's one diffusion taken to 7.5 s and back. Its values are the bits of diffusions
    // built at 10 s and at 7.5 s, and a whole step after the rest those of 10 s again.
    let (_, plan, u) = pulse(10.0);
    let mut transport = Transport::new(plan.clone(), 1).unwrap();
    transport.set_state(&u).unwrap();
    transport.advance(25.0).unwrap();
    transport.advance(35.0).unwrap();
    let mut by_hand = u.clone();
    for dt in [10.0, 7.5, 7.5, 10.0] {
        let mut diffusion = on_one_thread(|| Diffusion::new(&plan, dt, Precision::Double))
            .unwrap()
            .unwrap();
        on_one_thread(|| diffusion.step(&mut by_hand, &[], &mut no_totals())).unwrap();
    }
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(transport.steps(), 4);
    assert!(
        bits(&transport.state().unwrap()) == bits(&by_hand),
        "not the bits of the diffusions built at each step"
    );
}
