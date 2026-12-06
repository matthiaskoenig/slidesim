//! The implicit sweep on a CUDA device against the CPU's, on set 10 in its trees and its beads
//! mode at 1000 and 400 um with the bolus, 60 s at the default step: the CPU's bits in double, a
//! single precision run within 1e-5 of the double one and its balance closed to 1e-6, the same
//! bits on every run, the device memory within 100 bytes per voxel and its estimate, and all of
//! it given back when the transport is dropped.
//!
//! Each test needs a CUDA device: without one it prints `SKIP: no CUDA device` and passes, and
//! fails where `SLIDESIM_REQUIRE_CUDA=1` ([`voxel::testing::cuda_or_skip`]).

use std::time::Instant;

use contracts::{FieldSpec, Precision, VoxelOptions};
use voxel::cuda::memory::{
    SWEEP_BYTES_PER_VOXEL_MAX, sweep_buffers, sweep_bytes, well_link_buffers,
};
use voxel::perfusion::{self, PerfusionSolution};
use voxel::testing::cuda_or_skip;
use voxel::transport::{PlanSizes, Transport, TransportPlan};
use voxel::{CudaDevice, Device, PerfusionProblem};

mod common;

use common::reference::{
    CURVE_DT_S, Case, DEFAULT_DT, END_S, Extract, Regions, compare, outputs_to, region_amounts,
};
use common::sweep::{on_cuda, random_state};
use common::transport::{balance, set_10};

/// The times in s the runs are compared at: the bolus rising, at its end, washing out, and the
/// end of the minute.
const TIMES: [f64; 4] = [5.0, 20.0, 30.0, 60.0];

/// The threads of the host's work: the problems, the plans and the CPU's sweep.
const THREADS: usize = 8;

/// The bolus cases of set 10 at 1000 and 400 um.
fn cases() -> impl Iterator<Item = Case> {
    Case::ALL.into_iter().filter(|c| c.bolus)
}

/// `f` on a pool of `threads` threads.
fn on_threads<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(f)
}

/// Set 10 of a case with its perfusion: the problem, its flow, the study's field and the case's
/// options.
struct Perfused {
    /// The problem.
    problem: PerfusionProblem,
    /// Its perfusion, in double.
    flow: PerfusionSolution,
    /// The study's field, at 0 at time 0.
    field: FieldSpec,
    /// The case's options (its bolus).
    options: VoxelOptions,
}

impl Perfused {
    /// Set 10 of `case` with its perfusion on `device` in double to 1e-10, on the host's
    /// [`THREADS`] threads.
    fn new(case: &Case, device: &Device) -> Perfused {
        on_threads(THREADS, || {
            let (spec, perfusion_spec, field, raw) = set_10(case.mode, case.voxel_um);
            assert_eq!(
                field.initial,
                0.0,
                "{}: the field at 0 at time 0",
                case.name()
            );
            let problem = PerfusionProblem::assemble(&spec, &perfusion_spec, &raw).unwrap();
            let flow = perfusion::solve(&problem, device, Precision::Double, 1e-10).unwrap();
            Perfused {
                problem,
                flow,
                field,
                options: case.options(),
            }
        })
    }

    /// The case's set 10 perfused on `dev`, the transports' perfusion in these tests: the CPU's
    /// and the device's sweeps run on the same flows.
    fn on(dev: &CudaDevice, case: &Case) -> Perfused {
        Perfused::new(case, &Device::Cuda(dev.clone()))
    }

    /// The sweep at the step `dt` s on `dev` in `precision`.
    fn gpu(&self, dev: &CudaDevice, precision: Precision, dt: f64) -> Transport {
        on_threads(THREADS, || {
            let p = self;
            on_cuda(
                &p.problem, &p.flow, &p.field, &p.options, dt, dev, precision,
            )
        })
    }

    /// The sweep at the default step on the CPU's [`THREADS`] threads.
    fn cpu(&self) -> Transport {
        let plan = on_threads(THREADS, || {
            TransportPlan::new(&self.problem, &self.flow, &self.field, &self.options)
                .unwrap()
                .with_step(DEFAULT_DT)
                .unwrap()
        });
        let device = Device::Cpu { threads: THREADS };
        Transport::new(plan, &device, Precision::Double).unwrap()
    }
}

/// What a run gives at a time: the concentrations, the amounts in the blood and the lumen, the
/// inflow and outflow per boundary and the continuity amount.
#[derive(Debug, Clone, PartialEq)]
struct Snapshot {
    /// The concentration of each cell.
    state: Vec<f64>,
    /// The blood's and the lumen's amounts, the inflows, the outflows, then the continuity.
    sums: Vec<f64>,
    /// The balance since time 0 ([`balance`]).
    balance: f64,
}

/// The snapshots of `transport` at each of [`TIMES`].
fn run(mut transport: Transport) -> Vec<Snapshot> {
    let start = Instant::now();
    let snapshots = TIMES
        .iter()
        .map(|&t| {
            transport.advance(t).unwrap();
            let amounts = transport.amounts().unwrap();
            let totals = transport.boundary().unwrap();
            let mut sums = vec![amounts.blood, amounts.lumen];
            sums.extend(totals.inflow.iter().chain(&totals.outflow));
            sums.push(totals.continuity);
            Snapshot {
                state: transport.state().unwrap(),
                sums,
                balance: balance(&transport, 0.0),
            }
        })
        .collect();
    eprintln!(
        "  {} steps of {} s to {} s in {:.2} s",
        transport.steps(),
        transport.plan().dt(),
        TIMES[TIMES.len() - 1],
        start.elapsed().as_secs_f64()
    );
    snapshots
}

/// The largest difference of `actual` from `expected` over the largest magnitude of `expected`.
fn max_relative_difference(actual: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let scale = expected.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let worst = (actual.iter().zip(expected))
        .map(|(a, e)| (a - e).abs())
        .fold(0.0f64, f64::max);
    worst / scale
}

/// The bits of `values`.
fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn gpu_double_sweep_equals_the_cpu_bit_for_bit() {
    let Some(dev) = cuda_or_skip() else { return };
    for case in cases() {
        let name = case.name();
        eprintln!("{name}:");
        let perfused = Perfused::on(&dev, &case);
        let cpu = run(perfused.cpu());
        let gpu = run(perfused.gpu(&dev, Precision::Double, DEFAULT_DT));
        for (k, (g, c)) in gpu.iter().zip(&cpu).enumerate() {
            let t = TIMES[k];
            let differing = (g.state.iter().zip(&c.state))
                .filter(|(g, c)| g.to_bits() != c.to_bits())
                .count();
            assert_eq!(
                differing,
                0,
                "{name} at {t} s: {differing} of {} concentrations differ, by up to {:e} of the \
                 highest",
                c.state.len(),
                max_relative_difference(&g.state, &c.state)
            );
            assert_eq!(
                bits(&g.sums),
                bits(&c.sums),
                "{name} at {t} s: the amounts, boundaries and continuity {:?} against {:?}",
                g.sums,
                c.sums
            );
        }
    }
}

#[test]
fn gpu_single_sweep_within_1e_5_of_double() {
    let Some(dev) = cuda_or_skip() else { return };
    for case in cases() {
        let name = case.name();
        eprintln!("{name}:");
        let perfused = Perfused::on(&dev, &case);
        let double = run(perfused.gpu(&dev, Precision::Double, DEFAULT_DT));
        let single = run(perfused.gpu(&dev, Precision::Single, DEFAULT_DT));
        for (k, (s, d)) in single.iter().zip(&double).enumerate() {
            let difference = max_relative_difference(&s.state, &d.state);
            eprintln!("  at {} s: {difference:.2e} of the highest", TIMES[k]);
            assert!(
                difference <= 1e-5,
                "{name} at {} s: single within {difference:e} of double",
                TIMES[k]
            );
        }
    }
}

#[test]
fn gpu_single_balance_closes_to_1e_6() {
    let Some(dev) = cuda_or_skip() else { return };
    for case in cases() {
        let name = case.name();
        eprintln!("{name}:");
        let perfused = Perfused::on(&dev, &case);
        for (k, s) in run(perfused.gpu(&dev, Precision::Single, DEFAULT_DT))
            .iter()
            .enumerate()
        {
            eprintln!("  at {} s: balance {:.2e}", TIMES[k], s.balance);
            assert!(
                s.balance.abs() <= 1e-6,
                "{name} at {} s: the balance {:e}",
                TIMES[k],
                s.balance
            );
        }
    }
}

#[test]
fn two_gpu_runs_give_the_same_bits() {
    let Some(dev) = cuda_or_skip() else { return };
    for case in cases() {
        let name = case.name();
        eprintln!("{name}:");
        let perfused = Perfused::on(&dev, &case);
        for precision in [Precision::Single, Precision::Double] {
            let first = run(perfused.gpu(&dev, precision, DEFAULT_DT));
            let second = run(perfused.gpu(&dev, precision, DEFAULT_DT));
            for (k, (a, b)) in first.iter().zip(&second).enumerate() {
                assert!(
                    bits(&a.state) == bits(&b.state) && bits(&a.sums) == bits(&b.sums),
                    "{name} in {precision:?} at {} s: two runs differ",
                    TIMES[k]
                );
            }
        }
    }
}

#[test]
fn the_sweep_reads_back_the_state_in_voxel_order() {
    // The device holds the cells in the order of the wavefronts: set 10 trees at 1000 um in
    // double precision, a random state written and read back is the same bits, cell for cell,
    // and so are its tissue cells per voxel (NaN where a voxel is no cell) and its nodes in f32.
    let Some(dev) = cuda_or_skip() else { return };
    let perfused = Perfused::on(&dev, &Case::named("set10_trees_1000um_bolus"));
    let mut transport = perfused.gpu(&dev, Precision::Double, DEFAULT_DT);
    let plan = transport.plan().clone();
    assert!(plan.cells() > plan.tissue_cells(), "the case has nodes");
    let values = random_state(plan.cells(), 13);
    transport.set_state(&values).unwrap();
    assert_eq!(bits(&transport.state().unwrap()), bits(&values));
    let tissue = transport.tissue().unwrap();
    for (v, &t) in tissue.iter().enumerate() {
        match plan.cell_of_voxel(v) {
            Some(c) => assert_eq!(t.to_bits(), (values[c] as f32).to_bits(), "voxel {v}"),
            None => assert!(t.is_nan(), "voxel {v} is no cell"),
        }
    }
    let nodes: Vec<f32> = (values[plan.tissue_cells()..].iter())
        .map(|&u| u as f32)
        .collect();
    assert_eq!(transport.nodes().unwrap(), nodes);
}

/// The free memory of `dev` now.
fn free_now(dev: &CudaDevice) -> u64 {
    dev.free_memory().unwrap()
}

/// The free memory of `dev` after its memory pool gave back what it held (as a transport's
/// construction does before it allocates): the reading before a transport.
fn free_trimmed(dev: &CudaDevice) -> u64 {
    dev.ensure_fits("a test's first reading of the free memory", 0)
        .unwrap();
    free_now(dev)
}

#[test]
fn the_gpu_sweep_takes_at_most_100_bytes_per_voxel_in_single() {
    // Set 10 trees at 200 um: the bytes the buffers hold are those counted, and the device memory
    // the transport takes from the driver (its buffers, its module and its graph, the driver's
    // rounding included) over its first steps, its peak, is at most SWEEP_BYTES_PER_VOXEL_MAX
    // per voxel, and the estimate at or above it within 2 %. The free memory is the device's: the
    // test runs alone (.config/nextest.toml) on a GPU no other process allocates on meanwhile.
    let Some(dev) = cuda_or_skip() else { return };
    let (spec, perfusion_spec, field, raw) = set_10("trees", 200.0);
    let (problem, flow, plan) = on_threads(THREADS, || {
        let problem = PerfusionProblem::assemble(&spec, &perfusion_spec, &raw).unwrap();
        let device = Device::Cuda(dev.clone());
        let flow = perfusion::solve(&problem, &device, Precision::Single, 1e-10).unwrap();
        let options = Case::named("set10_trees_400um_bolus").options();
        let plan = TransportPlan::new(&problem, &flow, &field, &options)
            .unwrap()
            .with_step(DEFAULT_DT)
            .unwrap();
        (problem, flow, plan)
    });
    let sizes = PlanSizes::of(&problem);
    assert_eq!(plan.sizes(), sizes, "the plan's sizes are the problem's");
    drop(flow);
    let depth = plan.order().depth() as u64;
    let exact: u64 = sweep_buffers(&sizes, Precision::Single).iter().sum();
    let estimate = sweep_bytes(&sizes, depth, Precision::Single);
    let (before, free) = (dev.live_bytes(), free_trimmed(&dev));
    let mut transport =
        Transport::new(plan, &Device::Cuda(dev.clone()), Precision::Single).unwrap();
    let held = dev.live_bytes() - before;
    let mut lowest = free_now(&dev);
    for k in 1..=2 {
        transport.advance(k as f64 * DEFAULT_DT).unwrap();
        lowest = lowest.min(free_now(&dev));
    }
    let peak = free - lowest;
    let per_voxel = peak as f64 / sizes.voxels as f64;
    eprintln!(
        "set 10 trees at 200 um: {} voxels, {} cells, {} well links, D {depth}: {held} bytes held \
         ({:.1} per voxel), the driver took {peak} ({per_voxel:.1} per voxel, the graph {}), \
         estimate {estimate} ({:.2} % above)",
        sizes.voxels,
        sizes.cells,
        sizes.well_links,
        held as f64 / sizes.voxels as f64,
        transport.graph_memory().unwrap(),
        100.0 * (estimate as f64 / peak as f64 - 1.0)
    );
    assert_eq!(
        held, exact,
        "the bytes held and those of the buffers counted"
    );
    assert!(
        per_voxel <= SWEEP_BYTES_PER_VOXEL_MAX as f64,
        "{per_voxel} bytes per voxel"
    );
    assert!(
        peak <= estimate && estimate as f64 <= 1.02 * peak as f64,
        "the peak {peak}, the estimate {estimate}"
    );
    drop(transport);
    assert_eq!(dev.live_bytes(), before);
}

/// The free memory of `dev` before a transport of `plan` in single precision, after it was built
/// and after it was dropped.
fn free_around(dev: &CudaDevice, plan: TransportPlan) -> [u64; 3] {
    let before = free_trimmed(dev);
    let mut transport =
        Transport::new(plan, &Device::Cuda(dev.clone()), Precision::Single).unwrap();
    transport.advance(DEFAULT_DT).unwrap();
    let held = free_now(dev);
    drop(transport);
    [before, held, free_now(dev)]
}

#[test]
fn a_dropped_gpu_sweep_gives_back_its_device_memory() {
    // Two transports of set 10 beads at 200 um built and dropped one after the other: the free
    // memory after the second is within 1 % of the free memory before the first (the module,
    // compiled once per process, stays). The test runs alone (.config/nextest.toml).
    let Some(dev) = cuda_or_skip() else { return };
    let (spec, perfusion_spec, field, raw) = set_10("beads", 200.0);
    let plan = on_threads(THREADS, || {
        let problem = PerfusionProblem::assemble(&spec, &perfusion_spec, &raw).unwrap();
        let device = Device::Cuda(dev.clone());
        let flow = perfusion::solve(&problem, &device, Precision::Single, 1e-10).unwrap();
        let options = Case::named("set10_beads_400um_bolus").options();
        TransportPlan::new(&problem, &flow, &field, &options)
            .unwrap()
            .with_step(DEFAULT_DT)
            .unwrap()
    });
    let first = free_around(&dev, plan.clone());
    let second = free_around(&dev, plan);
    let gb = |b: u64| b as f64 / 1e9;
    eprintln!(
        "free GB: before {:.3}, built {:.3}, dropped {:.3}; again {:.3}, {:.3}, {:.3}",
        gb(first[0]),
        gb(first[1]),
        gb(first[2]),
        gb(second[0]),
        gb(second[1]),
        gb(second[2])
    );
    assert!(first[1] < first[0], "the transport took device memory");
    let given_back = second[2] as f64 / first[0] as f64;
    assert!(
        (given_back - 1.0).abs() <= 0.01,
        "free after the second drop {:.3} GB, before the first {:.3} GB",
        gb(second[2]),
        gb(first[0])
    );
}

/// The cases of [`gpu_sweep_timings_on_set_10`] as `mode:um` (set 10 in its mode `trees` or
/// `beads`) or `study:um` (a study's path, its first field and its voxel options), comma
/// separated, from `SLIDESIM_TIMINGS_CASES`, set 10 trees at 200 um by default.
fn timing_cases() -> Vec<(String, f64)> {
    let cases = std::env::var("SLIDESIM_TIMINGS_CASES").unwrap_or_else(|_| "trees:200".into());
    (cases.split(','))
        .map(|c| {
            let (mode, um) = c.trim().rsplit_once(':').expect("mode:um or study:um");
            (mode.to_string(), um.parse().expect("a voxel size"))
        })
        .collect()
}

/// The voxels, perfusion, field, trees and options of the timing case `case` at `voxel_um`
/// ([`timing_cases`]).
fn timing_case(
    case: &str,
    voxel_um: f64,
) -> (
    contracts::VoxelSpec,
    contracts::Perfusion,
    FieldSpec,
    vessels::VesselTrees,
    VoxelOptions,
) {
    if !case.ends_with(".json") {
        let (spec, perfusion_spec, field, raw) = set_10(case, voxel_um);
        let options = Case::named(&format!("set10_{case}_400um_bolus")).options();
        return (spec, perfusion_spec, field, raw, options);
    }
    let study = contracts::Study::load(case).unwrap();
    let scene = contracts::Scene::load(&study.scene).unwrap();
    let contracts::MeshSource::Voxels(mut spec) = scene.mesh else {
        panic!("not a voxels scene");
    };
    spec.voxel_um = voxel_um;
    let raw = vessels::VesselTrees::load(&spec.path).unwrap();
    let options = study.voxel.clone().unwrap_or_default();
    (
        spec,
        study.perfusion.unwrap(),
        study.fields[0].clone(),
        raw,
        options,
    )
}

#[test]
#[ignore = "a benchmark of minutes, for the report"]
fn gpu_sweep_timings_on_set_10() {
    // Set 10 trees at 200 um with the bolus in single precision on CUDA: the time of a step (a
    // launch of the graph, waited for) and the host time of the launch alone, over
    // SLIDESIM_TIMINGS_STEPS steps (20) after one that warms. SLIDESIM_TIMINGS_CASES (`beads:100`
    // or a study's `path.study.json:100`, say) runs other cases (the perfusion on the CPU's 32
    // threads below 200 um, on CUDA from 200 um).
    let Some(dev) = cuda_or_skip() else { return };
    let steps: u32 = std::env::var("SLIDESIM_TIMINGS_STEPS").map_or(20, |s| s.parse().unwrap());
    for (mode, voxel_um) in timing_cases() {
        let start = Instant::now();
        let (spec, perfusion_spec, field, raw, options) = timing_case(&mode, voxel_um);
        let plan = on_threads(32, || {
            let problem = PerfusionProblem::assemble(&spec, &perfusion_spec, &raw).unwrap();
            let device = if voxel_um < 200.0 {
                Device::Cpu { threads: 32 }
            } else {
                Device::Cuda(dev.clone())
            };
            let flow = perfusion::solve(&problem, &device, Precision::Single, 1e-10).unwrap();
            TransportPlan::new(&problem, &flow, &field, &options)
                .unwrap()
                .with_step(DEFAULT_DT)
                .unwrap()
        });
        let (cells, depth) = (plan.cells(), plan.order().depth());
        let setup = start.elapsed().as_secs_f64();
        let built = Instant::now();
        let mut transport =
            Transport::new(plan, &Device::Cuda(dev.clone()), Precision::Single).unwrap();
        let build = built.elapsed().as_secs_f64();
        transport.advance(DEFAULT_DT).unwrap();
        let (mut launches, mut total) = (0.0, 0.0);
        for k in 0..steps {
            let t = f64::from(k + 2) * DEFAULT_DT;
            let begun = Instant::now();
            let mut launched = 0.0;
            transport
                .advance_with(t, |_, _, wait| {
                    launched = begun.elapsed().as_secs_f64();
                    wait()
                })
                .unwrap();
            launches += launched;
            total += begun.elapsed().as_secs_f64();
        }
        let n = f64::from(steps);
        eprintln!(
            "{mode} at {voxel_um} um: {cells} cells, D {depth}, setup {setup:.1} s, \
             transport built in {build:.2} s, graph {:.1} MB; a step {:.2} ms ({:.3} us per \
             wavefront), its launch {:.3} ms; 1200 steps {:.1} s",
            transport.graph_memory().unwrap() as f64 / 1e6,
            1e3 * total / n,
            1e6 * total / n / depth as f64,
            1e3 * launches / n,
            1200.0 * total / n
        );
    }
}

/// The amounts per region of `transport` of `case` at each second to `end` s, as an extract.
fn region_curve(mut transport: Transport, case: &Case, regions: &Regions, end: f64) -> Extract {
    let seconds = (end / CURVE_DT_S).round() as u32;
    let mut amounts = vec![Vec::new(); regions.names.len()];
    let mut times = Vec::new();
    for k in 0..=seconds {
        let t = f64::from(k) * CURVE_DT_S;
        transport.advance(t).unwrap();
        let state = transport.state().unwrap();
        for (r, a) in amounts
            .iter_mut()
            .zip(region_amounts(regions, transport.plan(), &state))
        {
            r.push(a);
        }
        times.push(t);
    }
    let balance = balance(&transport, 0.0);
    eprintln!(
        "  {}: {} steps of {} s to {end} s, balance {balance:.2e}",
        case.name(),
        transport.steps(),
        transport.plan().dt()
    );
    Extract {
        scheme: "implicit upwind sweep, backward Euler".into(),
        commit: String::new(),
        case: case.name(),
        device: "CUDA".into(),
        precision: "single".into(),
        base_dt_s: transport.plan().dt(),
        levels: 0,
        times,
        regions: regions.names.clone(),
        amounts,
    }
}

#[test]
#[ignore = "heavy: hu-gpu CUDA"]
fn the_default_step_at_100_um() {
    // Set 10 beads at 100 um with the bolus in single precision on CUDA, its perfusion on the
    // CPU's 32 threads (as the frozen extract's): the time error at the default step against the
    // sweep at a 16th of it to 60 s, and the agreement with the frozen explicit extract (300 s),
    // printed for the record (spec Amendment 2: measured, not gated). On hu-gpu:
    //
    //   CUDA_VISIBLE_DEVICES=<free> nice -n 10 taskset -c 0-31 cargo test -p voxel --release \
    //     --test sweep_cuda -- --ignored --exact the_default_step_at_100_um --nocapture
    let Some(dev) = cuda_or_skip() else { return };
    let case = Case::PRODUCTION[0];
    assert!(case.bolus);
    let start = Instant::now();
    let (spec, perfusion_spec, field, raw) = set_10(case.mode, case.voxel_um);
    let (problem, flow) = on_threads(32, || {
        let problem = PerfusionProblem::assemble(&spec, &perfusion_spec, &raw).unwrap();
        let device = Device::Cpu { threads: 32 };
        let flow = perfusion::solve(&problem, &device, Precision::Double, 1e-10).unwrap();
        (problem, flow)
    });
    let regions = Regions::columns(&problem.grid, case.lumen());
    let options = case.options();
    eprintln!("setup {:.1} s", start.elapsed().as_secs_f64());
    let sweep = |dt: f64, end: f64| {
        let begun = Instant::now();
        let transport = on_threads(32, || {
            on_cuda(
                &problem,
                &flow,
                &field,
                &options,
                dt,
                &dev,
                Precision::Single,
            )
        });
        let built = begun.elapsed().as_secs_f64();
        let curve = region_curve(transport, &case, &regions, end);
        eprintln!(
            "  at {dt} s to {end} s: plan and transport {built:.1} s, run {:.1} s",
            begun.elapsed().as_secs_f64() - built
        );
        curve
    };
    let run = sweep(DEFAULT_DT, END_S);
    let fine = sweep(DEFAULT_DT / 16.0, 60.0);
    let time = compare(&run.until(60.0), &fine, &outputs_to(60.0));
    let frozen = Extract::load(Extract::path(&case));
    let outputs: Vec<f64> = common::reference::OUTPUTS.to_vec();
    let agreement = compare(&run, &frozen, &outputs);
    eprintln!(
        "{} at {DEFAULT_DT} s: time error {:.3} % (against {} s to 60 s); against the frozen \
         explicit extract: amounts {:.3} %, peak {:.3} % ({:.0} s in all)",
        case.name(),
        100.0 * time.amounts,
        DEFAULT_DT / 16.0,
        100.0 * agreement.amounts,
        100.0 * agreement.peak,
        start.elapsed().as_secs_f64()
    );
}

#[test]
#[ignore = "heavy: a study named by SLIDESIM_SWEEP_STUDY"]
fn the_sweep_of_a_study_fits_its_estimate() {
    // The estimate of the sweep of the study SLIDESIM_SWEEP_STUDY (its scene's voxels at
    // SLIDESIM_SWEEP_UM um where given) in single precision with the well links' compressed rows,
    // from its problem's sizes alone (no perfusion, no order: the graph at the depth
    // SLIDESIM_SWEEP_DEPTH, 0 by default): the bytes per voxel and what is left of 24 GB (the
    // design: at most 100 bytes per voxel and 10 % of the card free for set 1000 trees at 100 um).
    let Ok(path) = std::env::var("SLIDESIM_SWEEP_STUDY") else {
        eprintln!("SKIP: SLIDESIM_SWEEP_STUDY is not set");
        return;
    };
    let study = contracts::Study::load(&path).unwrap();
    let scene = contracts::Scene::load(&study.scene).unwrap();
    let contracts::MeshSource::Voxels(mut spec) = scene.mesh else {
        panic!("not a voxels scene");
    };
    if let Ok(um) = std::env::var("SLIDESIM_SWEEP_UM") {
        spec.voxel_um = um.parse().unwrap();
    }
    let depth: u64 = std::env::var("SLIDESIM_SWEEP_DEPTH").map_or(0, |d| d.parse().unwrap());
    let raw = vessels::VesselTrees::load(&spec.path).unwrap();
    let sizes = on_threads(32, || {
        let problem = PerfusionProblem::assemble(&spec, &study.perfusion.unwrap(), &raw).unwrap();
        PlanSizes::of(&problem)
    });
    // An RTX 4090's memory, 24564 MiB.
    let card = 24564u64 << 20;
    let bytes = sweep_bytes(&sizes, depth, Precision::Single);
    // The links' rows: the starts of the voxels' and of the boxes' rows, the indices, the flows.
    let links: u64 = if sizes.wells.wells > 0 {
        well_link_buffers(&sizes, 4).iter().sum()
    } else {
        0
    };
    let per_voxel = bytes as f64 / sizes.voxels as f64;
    let free = 1.0 - bytes as f64 / card as f64;
    eprintln!(
        "{path} at {} um: {} voxels, {} cells, {} wells, {} well links ({:.2} per voxel): the \
         sweep {bytes} bytes ({per_voxel:.1} per voxel, the links' rows {links} bytes), {:.1} % \
         of 24564 MiB free",
        spec.voxel_um,
        sizes.voxels,
        sizes.cells,
        sizes.wells.wells,
        sizes.well_links,
        sizes.well_links as f64 / sizes.voxels as f64,
        100.0 * free
    );
    assert!(
        per_voxel <= SWEEP_BYTES_PER_VOXEL_MAX as f64 && free >= 0.1,
        "{per_voxel} bytes per voxel, {:.1} % free",
        100.0 * free
    );
}
