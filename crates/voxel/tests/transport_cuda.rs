//! The multirate transport on a CUDA device against the CPU reference, on set 10 in its trees and
//! its beads mode: the same concentrations in double precision (the CPU's bits with beads, 3e-13
//! with trees) and in single precision to 1e-5, the balance of a single precision run closed to
//! 1e-6 by its double sums, a constant field kept, the same bits on every run, the refusal of more
//! levels than the device takes, and the device memory within its estimate.
//!
//! Each test needs a CUDA device: without one it prints `SKIP: no CUDA device` and passes, and
//! fails where `SLIDESIM_REQUIRE_CUDA=1` ([`voxel::testing::cuda_or_skip`]).

use std::time::Instant;

use contracts::{Condition, FieldSpec, Inflow, Precision, VoxelOptions};
use voxel::cuda::memory::{
    GRANULE, TransportCounts, graph_bytes, transport_buffers, transport_bytes_of,
};
use voxel::perfusion::{self, PerfusionSolution};
use voxel::testing::cuda_or_skip;
use voxel::transport::{CUDA_LEVELS_LIMIT, Transport, TransportPlan};
use voxel::{CudaDevice, Device, PerfusionProblem, VoxelError};

mod common;

use common::balls::overlapping_wells;
use common::entries::{three_entries, three_entries_inflow, three_entries_problem};
use common::transport::{ONE, balance, field, plan_at_base_step, set_10, set_10_flow};

/// The times in s the runs are compared at: the bolus rising, at its end, washing out, and the
/// end of the minute.
const TIMES: [f64; 4] = [5.0, 20.0, 30.0, 60.0];

/// The bound of the continuity amount of a single precision run against the CPU's, relative to
/// the amount. The device's continuity residual is that of the flows rounded to float, each by up
/// to 2^-24 (6e-8) of itself, and a cell's residual moves by the rounding of each of its faces'
/// flows, not of their small sum: the compensation `sum h d u` over every cell and step of the
/// minute differs from the CPU's by the flows' rounding times the amount they carry through the
/// cells, a quantity of the scheme rather than of the device's arithmetic. Measured 8.8e-6 of the
/// amount on set 10 trees at 60 s (5.6e-8 on the beads, without the fast nodes); 2e-5 leaves a
/// factor 2, where the concentrations, amounts and boundaries keep 1e-5.
const SINGLE_CONTINUITY: f64 = 2e-5;

/// The threads of the CPU reference.
const THREADS: usize = 8;

/// The arterial and the portal inflow boundaries of set 10 in `mode`: the roots of the trees, the
/// terminals of the beads.
fn inflow_tags(mode: &str) -> [&'static str; 2] {
    match mode {
        "trees" => ["A_root", "P_root"],
        "beads" => ["A_terminal", "P_terminal"],
        _ => panic!("no mode {mode}"),
    }
}

/// The options with a bolus of 1 mM for 20 s at the arterial and portal inflow of set 10 in
/// `mode`, falling to 0 over the next second.
fn bolus(mode: &str) -> VoxelOptions {
    VoxelOptions {
        inflow: (inflow_tags(mode).iter())
            .map(|tag| Inflow {
                tag: (*tag).into(),
                field: "ged".into(),
                points: vec![[0.0, 1.0], [20.0, 1.0], [21.0, 0.0]],
            })
            .collect(),
        ..VoxelOptions::default()
    }
}

/// The plan of set 10 in `mode` at 1000 um with the bolus, at its base step, the field at 0 at
/// time 0.
fn set_10_bolus(mode: &str) -> TransportPlan {
    let (problem, flow, mut field) = set_10_flow(mode);
    field.initial = 0.0;
    let plan = plan_at_base_step(&problem, &flow, &field, &bolus(mode));
    assert!(plan.levels().max >= 2, "set 10 {mode} spans several levels");
    plan
}

/// The largest difference between `actual` and `expected` relative to the largest magnitude of
/// `expected`.
fn max_relative_difference(actual: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let scale = expected.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let worst = (actual.iter().zip(expected))
        .map(|(a, e)| (a - e).abs())
        .fold(0.0f64, f64::max);
    worst / scale
}

/// What a run gives at a time: the concentrations, the amounts in the blood and the lumen, the
/// inflow and outflow per boundary and the continuity amount.
struct Snapshot {
    /// The concentration of each cell.
    state: Vec<f64>,
    /// The blood's and the lumen's amounts, the inflows, the outflows, then the continuity.
    sums: Vec<f64>,
}

/// The snapshot of `transport` now.
fn snapshot(transport: &Transport) -> Snapshot {
    let amounts = transport.amounts().unwrap();
    let totals = transport.boundary().unwrap();
    let mut sums = vec![amounts.blood, amounts.lumen];
    sums.extend(totals.inflow.iter().chain(&totals.outflow));
    sums.push(totals.continuity);
    Snapshot {
        state: transport.state().unwrap(),
        sums,
    }
}

/// The snapshots of a run of `plan` on `device` in `precision` at each of `times`, and the run.
fn run(
    plan: &TransportPlan,
    device: &Device,
    precision: Precision,
    times: &[f64],
) -> (Vec<Snapshot>, Transport) {
    let mut transport = Transport::new(plan.clone(), device, precision).unwrap();
    let start = Instant::now();
    let mut snapshots = Vec::new();
    for &t in times {
        transport.advance(t).unwrap();
        snapshots.push(snapshot(&transport));
    }
    eprintln!(
        "{device:?} in {precision:?}: {} base steps of {:.4e} s over the levels {:?} to {} s in \
         {:.2} s",
        transport.steps(),
        plan.dt(),
        plan.levels().histogram(),
        times[times.len() - 1],
        start.elapsed().as_secs_f64()
    );
    (snapshots, transport)
}

/// How far a GPU transport may be from the CPU's: its concentrations relative to the highest, its
/// amounts and boundaries' inflows and outflows each relative to itself, and its continuity
/// amount relative to the amounts.
struct Bounds {
    /// The concentrations' bound.
    state: f64,
    /// The amounts' and the boundaries' bound.
    sums: f64,
    /// The continuity amount's bound.
    continuity: f64,
}

/// Set 10 in `mode` with the bolus on `device` in `precision` against the CPU at each of
/// [`TIMES`]: asserts the concentrations, the amounts and the boundaries' inflows and outflows
/// and the continuity amount within `bounds` of the CPU's.
fn transport_matches_the_cpu(dev: CudaDevice, mode: &str, precision: Precision, bounds: Bounds) {
    let plan = set_10_bolus(mode);
    if mode == "trees" {
        // A link one level above its node's (to a voxel of the node's level plus one) is summed
        // in the events of that level into its row's second value, which the node's register
        // gathers: the case occurs here (4 of the 33 wells), the other wells leave that value 0.
        let above = &plan.levels().well_above;
        let count = above.iter().filter(|&&a| a).count();
        eprintln!(
            "{mode}: {count} of {} wells link above their node's level",
            above.len()
        );
        assert!(count > 0, "no well links above its node's level");
    }
    let cpu = Device::Cpu { threads: THREADS };
    let (expected, _) = run(&plan, &cpu, Precision::Double, &TIMES);
    let (actual, _) = run(&plan, &Device::Cuda(dev), precision, &TIMES);
    for ((t, a), e) in TIMES.iter().zip(&actual).zip(&expected) {
        let state = max_relative_difference(&a.state, &e.state);
        // The amounts and the boundaries' inflows and outflows each relative to itself (at least
        // 1e-12 of the amount); the continuity amount, a sum of terms of both signs 1e-9 of the
        // amounts or less, relative to the amounts.
        let scale = e.sums[0] + e.sums[1];
        let last = e.sums.len() - 1;
        let sums = (a.sums[..last].iter().zip(&e.sums[..last]))
            .map(|(x, y)| (x - y).abs() / y.abs().max(1e-12 * scale))
            .fold(0.0f64, f64::max);
        let continuity = (a.sums[last] - e.sums[last]).abs() / scale;
        let highest = e.state.iter().copied().fold(0.0, f64::max);
        eprintln!(
            "{mode}, {precision:?} at {t} s: highest {highest:.4} mM, concentrations within \
             {state:.3e}, amounts and boundaries within {sums:.3e}, continuity within \
             {continuity:.3e} of the CPU's"
        );
        assert!(
            state <= bounds.state,
            "{precision:?} at {t} s: concentrations {state:e}"
        );
        assert!(sums <= bounds.sums, "{precision:?} at {t} s: sums {sums:e}");
        assert!(
            continuity <= bounds.continuity,
            "{precision:?} at {t} s: continuity {continuity:e} of the amount"
        );
    }
}

/// The bounds of a single precision transport: 1e-5, the continuity [`SINGLE_CONTINUITY`].
const SINGLE: Bounds = Bounds {
    state: 1e-5,
    sums: 1e-5,
    continuity: SINGLE_CONTINUITY,
};

#[test]
fn gpu_double_transport_matches_the_cpu() {
    // The concentrations agree to 2.0e-13 of the highest, the amounts to 2.2e-16 of themselves,
    // the continuity amount to 2.6e-21 of the amounts.
    let Some(dev) = cuda_or_skip() else { return };
    let bounds = Bounds {
        state: 3e-13,
        sums: 1e-15,
        continuity: 1e-20,
    };
    transport_matches_the_cpu(dev, "trees", Precision::Double, bounds);
}

#[test]
fn gpu_double_transport_of_the_beads_matches_the_cpu() {
    // The bead links as boundary faces, with their diffusive term, and no trees: the
    // concentrations, the amounts and the boundaries are the CPU's bits, the continuity amount
    // within 4.8e-26 of the amounts.
    let Some(dev) = cuda_or_skip() else { return };
    let bounds = Bounds {
        state: 0.0,
        sums: 0.0,
        continuity: 1e-24,
    };
    transport_matches_the_cpu(dev, "beads", Precision::Double, bounds);
}

#[test]
fn gpu_single_transport_within_1e_5() {
    let Some(dev) = cuda_or_skip() else { return };
    transport_matches_the_cpu(dev, "trees", Precision::Single, SINGLE);
}

#[test]
fn gpu_single_transport_of_the_beads_within_1e_5() {
    let Some(dev) = cuda_or_skip() else { return };
    transport_matches_the_cpu(dev, "beads", Precision::Single, SINGLE);
}

#[test]
fn gpu_constant_field_stays_constant_in_both_precisions() {
    // A cell's fluxes, its register and its compensation cancel for a constant field: set 10 in
    // both modes at 1 mM, the inflow at 1 mM, over the minute, to a few units of the last place
    // of the precision (2^-52 and 2^-23 relative). In single precision the compensation is that
    // of the flows rounded to float (the continuity residual of the flows the device holds); a
    // cell's update rounds toward zero, its remainder in its register, so a cell may sit a unit
    // below its value and its neighbours see the difference.
    let Some(dev) = cuda_or_skip() else { return };
    for mode in ["trees", "beads"] {
        let (problem, flow, mut field) = set_10_flow(mode);
        field.initial = 1.0;
        for b in &mut field.boundaries {
            b.condition = Condition::Dirichlet { value: 1.0 };
        }
        let plan = plan_at_base_step(&problem, &flow, &field, &VoxelOptions::default());
        let bounds = [
            (Precision::Double, 16.0 * f64::EPSILON),
            (Precision::Single, 4.0 * f64::from(f32::EPSILON)),
        ];
        for (precision, bound) in bounds {
            let (_, transport) = run(&plan, &Device::Cuda(dev.clone()), precision, &[60.0]);
            let deviation = (transport.state().unwrap().iter())
                .map(|u| (u - 1.0).abs())
                .fold(0.0, f64::max);
            eprintln!("set 10 {mode}, {precision:?}: largest deviation {deviation:.3e} mM");
            assert!(
                deviation <= bound,
                "{mode}, {precision:?}: deviation {deviation:e}"
            );
        }
    }
}

#[test]
fn more_levels_than_a_cuda_device_takes_are_refused_with_a_step_that_fits() {
    // Set 10 trees at 512 times its base step: 17 levels above level 0, one more than the
    // device's graph of a base step takes. A run never builds such a plan (it shortens its base
    // step); a caller of the transport is refused, told the longest base step within the 16,
    // and that step runs.
    let Some(dev) = cuda_or_skip() else { return };
    let (problem, flow, field) = set_10_flow("trees");
    let plan = TransportPlan::new(&problem, &flow, &field, &bolus("trees")).unwrap();
    let dt = 512.0 * plan.base_dt();
    let longest = plan.longest_dt(u32::from(CUDA_LEVELS_LIMIT));
    let fits = plan.clone().with_dt(longest).unwrap();
    let plan = plan.with_dt(dt).unwrap();
    assert!(
        plan.levels().max > CUDA_LEVELS_LIMIT,
        "{} levels",
        plan.levels().max
    );
    let gpu = Device::Cuda(dev);
    let error = Transport::new(plan, &gpu, Precision::Single).unwrap_err();
    let message = error.to_string();
    eprintln!("{message}");
    assert!(message.contains("a base step of at most"), "{message}");
    assert!(!message.contains("levels_max"), "{message}");
    let VoxelError::Levels {
        cap, limit, dt_max, ..
    } = error
    else {
        panic!("{error:?}");
    };
    assert_eq!(cap, 16);
    assert!(limit.contains("CUDA device"), "{limit}");
    assert_eq!(dt_max, longest);
    // At the step it names, the plan has the 16 levels and runs.
    assert_eq!(fits.levels().max, CUDA_LEVELS_LIMIT);
    let mut transport = Transport::new(fits, &gpu, Precision::Single).unwrap();
    transport.advance(longest).unwrap();
    assert_eq!(transport.steps(), 1);
}

#[test]
fn gpu_single_balance_residual_below_1e_6() {
    // The concentrations in float, the amounts, the inflow and outflow and the continuity
    // amount summed in double: the balance of the minute closes to the floats' rounding.
    let Some(dev) = cuda_or_skip() else { return };
    let plan = set_10_bolus("trees");
    let (_, transport) = run(&plan, &Device::Cuda(dev), Precision::Single, &TIMES);
    let balance = balance(&transport, 0.0);
    let lowest = transport.state().unwrap().into_iter().fold(0.0, f64::min);
    eprintln!("single precision over 60 s: balance {balance:.3e}, lowest {lowest:e} mM");
    assert!(balance.abs() <= 1e-6, "balance {balance:e}");
    assert!(lowest >= 0.0, "a negative concentration {lowest:e}");
}

#[test]
fn gpu_transport_of_a_tree_entering_the_box_three_times_matches_the_cpu_and_balances() {
    // The vessels outside the box, nodes without a voxel, are cells of the trees on the device as
    // on the CPU: double precision within 1e-12 of the CPU, the balance of either precision
    // closed (1e-12 in double, 1e-6 in single by its double sums).
    let Some(dev) = cuda_or_skip() else { return };
    let problem = three_entries_problem();
    let cpu = ONE;
    let flow = perfusion::solve(&problem, &cpu, Precision::Double, 1e-12).unwrap();
    let (_, _, mut field, _) = three_entries();
    field.initial = 0.0;
    let plan = plan_at_base_step(&problem, &flow, &field, &three_entries_inflow(&field.id));
    let times = [0.5, 1.0, 2.0];
    let (expected, _) = run(&plan, &cpu, Precision::Double, &times);
    let gpu = Device::Cuda(dev);
    let (actual, transport) = run(&plan, &gpu, Precision::Double, &times);
    for ((t, a), e) in times.iter().zip(&actual).zip(&expected) {
        let state = max_relative_difference(&a.state, &e.state);
        assert!(state <= 1e-12, "double at {t} s: concentrations {state:e}");
    }
    let double = balance(&transport, 0.0);
    let (_, transport) = run(&plan, &gpu, Precision::Single, &times);
    let single = balance(&transport, 0.0);
    eprintln!("three entries over 2 s: balance {double:.3e} in double, {single:.3e} in single");
    assert!(double.abs() <= 1e-12, "double balance {double:e}");
    assert!(single.abs() <= 1e-6, "single balance {single:e}");
}

#[test]
fn gpu_transport_of_overlapping_balls_cut_by_the_box_and_the_lumen_matches_the_cpu_and_balances() {
    // The implicit well links on the device: two arterial balls sharing most of their voxels
    // (a shared voxel gathers both links, each node its ball's), cut by the lumen, a venous ball
    // cut by the box. Double precision within 3e-13 of the CPU, single within 1e-5; the balance
    // of either closed (1e-12 in double, 1e-6 in single by its double sums).
    let Some(dev) = cuda_or_skip() else { return };
    let problem = overlapping_wells();
    let flow = perfusion::solve(&problem, &ONE, Precision::Double, 1e-12).unwrap();
    let field = field(0.0, true, &["A_root"], 1.0);
    let plan = plan_at_base_step(&problem, &flow, &field, &VoxelOptions::default());
    assert!(plan.levels().max >= 2, "{} levels", plan.levels().max);
    let times = [20.0, 60.0];
    let (expected, _) = run(&plan, &ONE, Precision::Double, &times);
    let gpu = Device::Cuda(dev);
    for (precision, bound, closed) in [
        (Precision::Double, 3e-13, 1e-12),
        (Precision::Single, 1e-5, 1e-6),
    ] {
        let (actual, transport) = run(&plan, &gpu, precision, &times);
        for ((t, a), e) in times.iter().zip(&actual).zip(&expected) {
            let state = max_relative_difference(&a.state, &e.state);
            eprintln!(
                "overlapping balls, {precision:?} at {t} s: concentrations within {state:.3e}"
            );
            assert!(
                state <= bound,
                "{precision:?} at {t} s: concentrations {state:e}"
            );
        }
        let balance = balance(&transport, 0.0);
        eprintln!("overlapping balls, {precision:?}: balance {balance:.3e}");
        assert!(
            balance.abs() <= closed,
            "{precision:?}: balance {balance:e}"
        );
    }
}

#[test]
fn a_gpu_transport_releases_its_plans_faces_and_that_plan_builds_no_other_transport() {
    // The device holds the faces once they are copied: the host keeps the cells, the levels and
    // the boundaries the outputs read, and a plan without its faces builds no transport.
    let Some(dev) = cuda_or_skip() else { return };
    let plan = set_10_bolus("trees");
    let cpu = Transport::new(plan.clone(), &ONE, Precision::Double).unwrap();
    assert!(!cpu.plan().faces_released());
    let mut gpu = Transport::new(plan.clone(), &Device::Cuda(dev), Precision::Single).unwrap();
    let held = gpu.plan();
    assert!(held.faces_released());
    assert!(held.continuity().is_empty());
    assert_eq!(held.cells(), plan.cells());
    assert_eq!(held.levels().histogram(), plan.levels().histogram());
    assert_eq!(held.boundaries().len(), plan.boundaries().len());
    for error in [
        Transport::new(held.clone(), &ONE, Precision::Double).map(|_| ()),
        held.clone().with_dt(plan.dt()).map(|_| ()),
        TransportCounts::of(held).map(|_| ()),
    ] {
        match error {
            Err(VoxelError::Contract(e)) => {
                assert!(e.to_string().contains("released its faces"), "{e}")
            }
            other => panic!("{other:?}"),
        }
    }
    // The run goes on without them: its steps, state and totals.
    gpu.advance(1.0).unwrap();
    assert_eq!(gpu.state().unwrap().len(), plan.cells());
    assert!(balance(&gpu, 0.0).abs() <= 1e-6);
}

#[test]
fn gpu_transport_is_bitwise_reproducible() {
    let Some(dev) = cuda_or_skip() else { return };
    let plan = set_10_bolus("trees");
    let device = Device::Cuda(dev);
    for precision in [Precision::Single, Precision::Double] {
        let bits = || {
            let (snapshots, _) = run(&plan, &device, precision, &TIMES);
            (snapshots.iter())
                .flat_map(|s| s.state.iter().chain(&s.sums).map(|x| x.to_bits()))
                .collect::<Vec<u64>>()
        };
        assert!(
            bits() == bits(),
            "two runs in {precision:?} differ in their bits"
        );
    }
}

/// Set 10 trees at `voxel_um`: the problem, its perfusion on the GPU in double (the CPU's at
/// 1000 um) and the study's field at 0.
fn set_10_on(dev: &CudaDevice, voxel_um: f64) -> (PerfusionProblem, PerfusionSolution, FieldSpec) {
    let (spec, perfusion, mut field, raw) = set_10("trees", voxel_um);
    field.initial = 0.0;
    let problem = PerfusionProblem::assemble(&spec, &perfusion, &raw).unwrap();
    let device = Device::Cuda(dev.clone());
    let flow = perfusion::solve(&problem, &device, Precision::Double, 1e-10).unwrap();
    (problem, flow, field)
}

/// The transport of `plan` on `dev` in `precision`, with the bytes the driver took from the free
/// memory for it and those the engine's buffers hold: asserts the buffers hold exactly the
/// estimate's buffers, each of which the estimate rounds up by less than a granule, the graph of a
/// base step took from the free memory no more than its share of the estimate
/// ([`graph_bytes`]), measured around its capture alone, and the driver took no more than the
/// estimate in all. The free memory is the device's: the tests that call it run alone
/// (.config/nextest.toml) and need a GPU no other process allocates on meanwhile, an idle one
/// (`CUDA_VISIBLE_DEVICES`).
fn transport_within_its_estimate(dev: &CudaDevice, plan: &TransportPlan, precision: Precision) {
    let counts = TransportCounts::of(plan).unwrap();
    let buffers = transport_buffers(&counts, precision);
    let exact: u64 = buffers.iter().sum();
    let estimate = transport_bytes_of(plan, precision).unwrap();
    let graphs = graph_bytes(&counts);
    let (before, free) = (dev.live_bytes(), dev.free_memory().unwrap());
    let transport = Transport::new(plan.clone(), &Device::Cuda(dev.clone()), precision).unwrap();
    let held = dev.live_bytes() - before;
    let taken = free.saturating_sub(dev.free_memory().unwrap());
    let graph = transport.graph_memory().unwrap();
    eprintln!(
        "{precision:?}, {} levels: {} cells, {held} bytes held in {} buffers, {} graph nodes \
         took {graph} bytes ({:.0} per node, estimate {graphs} bytes), the driver took {taken} \
         bytes, estimate {estimate} bytes",
        counts.levels,
        plan.cells(),
        buffers.len(),
        counts.graph_nodes,
        graph as f64 / counts.graph_nodes as f64,
    );
    assert!(
        0 < graph && graph <= graphs,
        "the graph of {} kernels took {graph} bytes, its estimate {graphs}",
        counts.graph_nodes
    );
    assert_eq!(
        held, exact,
        "the bytes held and those of the buffers counted"
    );
    let granules = buffers.len() as u64 * GRANULE;
    assert!(
        held + graphs <= estimate && estimate <= held + graphs + granules,
        "estimate {estimate}"
    );
    assert!(taken <= estimate, "the driver took {taken} bytes");
    drop(transport);
    assert_eq!(dev.live_bytes(), before);
}

#[test]
fn the_device_memory_of_a_single_transport_stays_within_its_estimate() {
    // Each buffer counted at its size, and what the driver takes from the free memory, the graph
    // of the base step and the module included: the first transport of the process, as the
    // driver keeps the memory of a graph freed for the next (a second would take nothing).
    let Some(dev) = cuda_or_skip() else { return };
    transport_within_its_estimate(&dev, &set_10_bolus("trees"), Precision::Single);
}

#[test]
fn the_device_memory_of_a_double_transport_stays_within_its_estimate() {
    // As in single precision, in a process of its own.
    let Some(dev) = cuda_or_skip() else { return };
    transport_within_its_estimate(&dev, &set_10_bolus("trees"), Precision::Double);
}

#[test]
fn the_graphs_of_a_base_step_of_16_levels_stay_within_the_estimate() {
    // Set 10 trees at the longest base step of the device's 16 levels: 2^17 - 2 events of a base
    // step, which a single graph would take some 4.5 GB of device memory for; the graphs of at
    // most GRAPH_LEVELS levels keep it within the estimate.
    let Some(dev) = cuda_or_skip() else { return };
    let (problem, flow, field) = set_10_flow("trees");
    let plan = TransportPlan::new(&problem, &flow, &field, &bolus("trees")).unwrap();
    let longest = plan.longest_dt(u32::from(CUDA_LEVELS_LIMIT));
    let plan = plan.with_dt(longest).unwrap();
    assert_eq!(plan.levels().max, CUDA_LEVELS_LIMIT);
    transport_within_its_estimate(&dev, &plan, Precision::Single);
}

#[test]
#[ignore = "a benchmark of minutes, for the report"]
fn gpu_transport_timings_on_set_10() {
    // Set 10 trees at 1000, 500 and 200 um with the bolus: a few base steps on the CPU (32
    // threads) and on the GPU in both precisions, each after one step that compiles and warms.
    // `SLIDESIM_TIMINGS_UM` (say `1000,200`) keeps some grids, `SLIDESIM_TIMINGS_GPU_ONLY=1`
    // leaves out the CPU (for a profile).
    let Some(dev) = cuda_or_skip() else { return };
    let grids: Option<Vec<f64>> = std::env::var("SLIDESIM_TIMINGS_UM")
        .ok()
        .map(|g| g.split(',').map(|um| um.trim().parse().unwrap()).collect());
    let gpu_only = std::env::var("SLIDESIM_TIMINGS_GPU_ONLY").is_ok_and(|v| v == "1");
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(32)
        .build()
        .unwrap();
    for (voxel_um, steps) in [(1000.0, 20u32), (500.0, 10), (200.0, 4)] {
        if grids.as_ref().is_some_and(|g| !g.contains(&voxel_um)) {
            continue;
        }
        let (problem, flow, field) = pool.install(|| set_10_on(&dev, voxel_um));
        let plan = pool.install(|| {
            let plan = TransportPlan::new(&problem, &flow, &field, &bolus("trees")).unwrap();
            let dt = plan.base_dt();
            plan.with_dt(dt).unwrap()
        });
        let (cells, dt) = (plan.cells(), plan.dt());
        let histogram = plan.levels().histogram();
        eprintln!(
            "set 10 trees at {voxel_um} um: {cells} cells, base step {dt:.4e} s, levels \
             {histogram:?}"
        );
        drop(problem);
        drop(flow);
        let devices = [
            (Device::Cpu { threads: 32 }, Precision::Double),
            (Device::Cuda(dev.clone()), Precision::Double),
            (Device::Cuda(dev.clone()), Precision::Single),
        ];
        for (device, precision) in devices {
            if gpu_only && matches!(device, Device::Cpu { .. }) {
                continue;
            }
            let copy = plan.clone();
            let built = Instant::now();
            let mut transport = Transport::new(copy, &device, precision).unwrap();
            transport.advance(dt).unwrap();
            let _ = transport.amounts().unwrap();
            let warm = built.elapsed().as_secs_f64();
            let start = Instant::now();
            transport.advance(f64::from(steps + 1) * dt).unwrap();
            let _ = transport.amounts().unwrap();
            let each = start.elapsed().as_secs_f64() / f64::from(steps);
            let bytes = match &device {
                Device::Cuda(_) => transport_bytes_of(&plan, precision).unwrap(),
                Device::Cpu { .. } => 0,
            };
            eprintln!(
                "  {}: built and first step {warm:.3} s, {each:.4} s per base step over {steps}, \
                 {bytes} device bytes ({:.1} per cell)",
                match &device {
                    Device::Cpu { threads } => format!("CPU {threads} threads"),
                    Device::Cuda(_) => format!("GPU {precision:?}"),
                },
                bytes as f64 / cells as f64
            );
        }
    }
}
