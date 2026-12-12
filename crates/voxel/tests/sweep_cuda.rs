//! The implicit sweep on a CUDA device against the CPU's, on set 10 in its trees and its beads
//! mode at 1000 and 400 um with the bolus, 60 s at the default step, each on flows built on the
//! device ([`DeviceFlows`]): the CPU's bits in double, a single precision run within 1e-5 of the
//! double one, its fixed-point balance 0 after every step and its wavefront kernel without a
//! double, the same bits on every run (and with every freed buffer poisoned), and all of the
//! device memory given back when the transport and its flows are dropped.
//!
//! Each test needs a CUDA device: without one it prints `SKIP: no CUDA device` and passes, and
//! fails where `VOXSTRATA_REQUIRE_CUDA=1` ([`voxel::testing::cuda_or_skip`]).

use std::sync::Arc;
use std::time::Instant;

use contracts::{
    FieldSpec, Inflow, PERFUSION_RTOL, Precision, VoxelOptions, VoxelWellLinks, voxel_field,
};
use voxel::cuda::memory::{
    BYTES_PER_VOXEL_MAX, Diffusing, FieldNeed, FlowCounts, GRANULE, PhaseNeed,
    can_table_well_links, early_depth, early_need, ensure_run_fits, flows_bytes, output_buffers,
    output_bytes, plan_build_bytes, solve_bytes, sweep_bytes, sweep_graph_bytes, transport_buffers,
    transport_bytes,
};
use voxel::partition::Partition;
use voxel::partition::emulate::PartedSweep;
use voxel::perfusion::{self, DevicePerfusion, PerfusionSolution, VolumeSource};
use voxel::reduce::{Neumaier, brick_count, brick_sum, chunk_sum, chunks};
use voxel::testing::{self, cuda_or_skip, sweep_parts};
use voxel::transport::{
    DeviceFlows, DiffusionTally, PlanSizes, Preconditioner, Transport, TransportPlan, diffusing_of,
};
use voxel::{CudaDevice, Device, PerfusionProblem, VoxelError};

mod common;

use common::balls::{
    CROWDED_TERMINALS, CROWDED_VOXEL_UM, crowded_wells, overlapping_wells,
    venous_ball_feeding_tissue,
};
use common::box_with_bead_faces;
use common::fnv1a;
use common::reference::{
    CURVE_DT_S, Case, Cells, DEFAULT_DT, END_S, Extract, Regions, compare, outputs_to,
    region_amounts,
};
use common::sweep::{channel_field, on_cuda, perfused_on_device, random_state, source_channel};
use common::transport::{D_SPT, ONE, balance, block_of, field, no_flow, set_10, still_field, tube};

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
            let flow =
                perfusion::solve(&problem, device, Precision::Double, PERFUSION_RTOL).unwrap();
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

    /// The sweep at the step `dt` s on `dev` in `precision`, the well links read from their
    /// compact table.
    fn gpu(&self, dev: &CudaDevice, precision: Precision, dt: f64) -> Transport {
        on_threads(THREADS, || {
            let p = self;
            on_cuda(
                &p.problem, &p.flow, &p.field, &p.options, dt, dev, precision,
            )
        })
    }

    /// [`Perfused::gpu`] with the well links found the way `links` says.
    fn gpu_with(
        &self,
        dev: &CudaDevice,
        precision: Precision,
        dt: f64,
        links: VoxelWellLinks,
    ) -> Transport {
        on_threads(THREADS, || {
            let p = self;
            let perfusion = DevicePerfusion::upload(&p.problem, &p.flow, dev)
                .unwrap()
                .with_precision(precision);
            let flows = DeviceFlows::build(&p.problem, perfusion, dev, links).unwrap();
            let wells = !p.problem.wells.is_empty();
            assert_eq!(flows.well_links(), wells.then_some(links), "{precision:?}");
            Transport::on_device(&flows, &p.problem, &p.field, &p.options, dt, precision).unwrap()
        })
    }

    /// The ways to the well links a device's sweep of the case takes: from their compact table
    /// and walking the bins of the balls, the one way of no links without wells.
    fn ways(&self) -> &'static [VoxelWellLinks] {
        match self.problem.wells.is_empty() {
            true => &[VoxelWellLinks::Table],
            false => &[VoxelWellLinks::Table, VoxelWellLinks::Bins],
        }
    }

    /// The sweep at the default step on the CPU's [`THREADS`] threads.
    fn cpu(&self) -> Transport {
        let plan = on_threads(THREADS, || {
            TransportPlan::new(&self.problem, &self.flow, &self.field, &self.options)
                .unwrap()
                .with_step(DEFAULT_DT)
                .unwrap()
        });
        Transport::new(plan, THREADS).unwrap()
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

/// What `transport` gives now ([`Snapshot`]).
fn snapshot(transport: &Transport) -> Snapshot {
    let amounts = transport.amounts().unwrap();
    let totals = transport.boundary().unwrap();
    let mut sums = vec![amounts.tissue, amounts.lumen];
    sums.extend(totals.inflow.iter().chain(&totals.outflow));
    sums.push(totals.continuity);
    Snapshot {
        state: transport.state().unwrap(),
        sums,
        balance: balance(transport, 0.0),
    }
}

/// The snapshots of `transport` at each of [`TIMES`].
fn run(mut transport: Transport) -> Vec<Snapshot> {
    let start = Instant::now();
    let snapshots = TIMES
        .iter()
        .map(|&t| {
            transport.advance(t).unwrap();
            snapshot(&transport)
        })
        .collect();
    eprintln!(
        "  {} steps of {} s to {} s in {:.2} s",
        transport.steps(),
        transport.dt(),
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
    let _shared = voxel::testing::device_shared();
    for case in cases() {
        let name = case.name();
        eprintln!("{name}:");
        let perfused = Perfused::on(&dev, &case);
        let cpu = run(perfused.cpu());
        for links in [VoxelWellLinks::Table, VoxelWellLinks::Bins] {
            let name = format!("{name}, {links:?}");
            let gpu = run(perfused.gpu_with(&dev, Precision::Double, DEFAULT_DT, links));
            for (k, (g, c)) in gpu.iter().zip(&cpu).enumerate() {
                let t = TIMES[k];
                let differing = (g.state.iter().zip(&c.state))
                    .filter(|(g, c)| g.to_bits() != c.to_bits())
                    .count();
                assert_eq!(
                    differing,
                    0,
                    "{name} at {t} s: {differing} of {} concentrations differ, by up to {:e} of \
                     the highest",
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
}

/// A problem without flow whose field diffuses at the step [`DIFFUSED_DT`] by the V-cycle: its
/// name, the problem, its perfusion, the field and the state at time 0.
struct Diffused {
    /// The name of the case.
    name: &'static str,
    /// The problem.
    problem: PerfusionProblem,
    /// Its perfusion: no flow.
    flow: PerfusionSolution,
    /// The field, not advected.
    field: FieldSpec,
    /// The concentration of each cell at time 0 where it is not the field's initial one.
    start: Option<Vec<f64>>,
    /// The case's concentration in mM: the pulse's, or the inflow's at the bead face.
    concentration: f64,
    /// The step in s: [`DIFFUSED_DT`] (the V-cycle) or [`JACOBI_DT`] (Jacobi).
    dt: f64,
}

/// The step of the [`Diffused`] cases in s: at 5 um and the SPT's 700 um^2/s, `d dt / h^2 = 280`
/// per face.
const DIFFUSED_DT: f64 = 10.0;

/// The step of the [`Diffused`] cases under Jacobi in s: a diffusion number of about 0.04 (the
/// pulse's 1680 at [`DIFFUSED_DT`]), below [`voxel::transport::KAPPA_VCYCLE`], with a few
/// iterations a step.
const JACOBI_DT: f64 = 2.5e-4;

impl Diffused {
    /// A pulse of 1 mM in the middle voxel of a block of 32^3 voxels of 5 um of tissue alone
    /// (kappa 1680), the same on a flat block of 32 x 32 x 1 voxels (one voxel thick, as the 2D
    /// lobule: kappa 1120, the launch shapes, sums and coarse levels of one layer), and a box of
    /// 12 x 9 x 7 voxels of 5 um between an arterial bead face whose links hold 5 mM and a venous
    /// one, at 0 at time 0 (the held links' diffusion booked at its boundary).
    fn cases() -> [Diffused; 3] {
        Diffused::at(DIFFUSED_DT)
    }

    /// The cases of [`Diffused::cases`] at [`JACOBI_DT`], their diffusion by Jacobi.
    fn jacobi_cases() -> [Diffused; 3] {
        Diffused::at(JACOBI_DT)
    }

    /// The cases of [`Diffused::cases`] at the step `dt` s.
    fn at(dt: f64) -> [Diffused; 3] {
        let pulse = |dims: [usize; 3], name| {
            let problem = block_of(dims, 5.0);
            let mut start = vec![0.0; problem.grid.len()];
            start[problem.grid.index(dims.map(|n| n / 2))] = 1.0;
            Diffused {
                name,
                flow: no_flow(&problem),
                problem,
                field: still_field(D_SPT, 0.0, &[], 0.0),
                start: Some(start),
                concentration: 1.0,
                dt,
            }
        };
        let bead_box = box_with_bead_faces([12, 9, 7], 5.0, 0.0, 0.0);
        [
            pulse([32; 3], "the pulse"),
            pulse([32, 32, 1], "the pulse one voxel thick"),
            Diffused {
                name: "the box between bead faces",
                flow: no_flow(&bead_box),
                problem: bead_box,
                field: still_field(D_SPT, 0.0, &["A_terminal"], 5.0),
                start: None,
                concentration: 5.0,
                dt,
            },
        ]
    }

    /// The transport on the CPU's [`THREADS`] threads at the case's step, at the start.
    fn cpu(&self) -> Transport {
        let plan = on_threads(THREADS, || {
            TransportPlan::new(
                &self.problem,
                &self.flow,
                &self.field,
                &VoxelOptions::default(),
            )
            .unwrap()
            .with_step(self.dt)
            .unwrap()
        });
        let mut transport = Transport::new(plan, THREADS).unwrap();
        if let Some(start) = &self.start {
            transport.set_state(start).unwrap();
        }
        transport
    }

    /// The transport on `dev` in `precision` at the case's step, at the start.
    fn gpu(&self, dev: &CudaDevice, precision: Precision) -> Transport {
        let options = VoxelOptions::default();
        let mut transport = on_threads(THREADS, || {
            on_cuda(
                &self.problem,
                &self.flow,
                &self.field,
                &options,
                self.dt,
                dev,
                precision,
            )
        });
        if let Some(start) = &self.start {
            transport.set_state(start).unwrap();
        }
        transport
    }
}

/// The snapshots of `transport` at each of [`TIMES`] with its diffusion's tally.
fn diffused(transport: Transport) -> Vec<(Snapshot, DiffusionTally)> {
    diffused_at(transport, &TIMES)
}

/// The snapshots of `transport` at each of `times` with its diffusion's tally.
fn diffused_at(mut transport: Transport, times: &[f64]) -> Vec<(Snapshot, DiffusionTally)> {
    (times.iter())
        .map(|&t| {
            transport.advance(t).unwrap();
            let tally = transport.diffusion().unwrap().expect("the field diffuses");
            (snapshot(&transport), tally)
        })
        .collect()
}

/// Asserts that the device's snapshots and tallies `gpu` of the case `name` at [`TIMES`] are the
/// CPU's `cpu` bit for bit, the floor's amount within 1e-12 of it (a sum of the same terms in
/// another order).
fn assert_diffused_alike(
    name: &str,
    gpu: &[(Snapshot, DiffusionTally)],
    cpu: &[(Snapshot, DiffusionTally)],
) {
    assert_diffused_alike_at(name, &TIMES, gpu, cpu);
}

/// [`assert_diffused_alike`] of the snapshots at `times`.
fn assert_diffused_alike_at(
    name: &str,
    times: &[f64],
    gpu: &[(Snapshot, DiffusionTally)],
    cpu: &[(Snapshot, DiffusionTally)],
) {
    assert_eq!(gpu.len(), times.len(), "{name}: the device's snapshots");
    assert_eq!(cpu.len(), times.len(), "{name}: the CPU's snapshots");
    for (k, ((g, gt), (c, ct))) in gpu.iter().zip(cpu).enumerate() {
        let t = times[k];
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
        let tally = |x: &DiffusionTally| {
            let p = format!("{:?}", x.preconditioner);
            let bits = [x.kappa.to_bits(), x.mean_iterations.to_bits()];
            (p, bits, x.steps, x.max_iterations, x.restarts, x.floored)
        };
        assert_eq!(
            tally(gt),
            tally(ct),
            "{name} at {t} s: {gt:?} against {ct:?}"
        );
        let floor = (gt.floored_amount - ct.floored_amount).abs();
        assert!(
            floor <= 1e-12 * ct.floored_amount.abs(),
            "{name} at {t} s: the floor's amount {gt:?} against {ct:?}"
        );
    }
}

#[test]
fn gpu_double_diffusion_equals_the_cpu_bit_for_bit() {
    // The implicit diffusion in double on the device is the CPU's operation for operation: the
    // bolus of set 10 in both modes at 1000 and 400 um at the default step (Jacobi), the pulse
    // of 1 mM in a 32^3 block of 5 um and in a flat one of 32 x 32 x 1, and the box between bead
    // faces at the SPT's 700 um^2/s and 10 s (280 per face, the V-cycle; the first output a rest
    // of 5 s, a step whose coefficients are built anew), over a minute. At each time the values,
    // the amounts, the boundaries' totals and the continuity, and the diffusion's diffusion
    // number, preconditioner, steps, iterations and cells floored are equal, bit for bit.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    for case in cases() {
        let name = case.name();
        let perfused = Perfused::on(&dev, &case);
        let cpu = diffused(perfused.cpu());
        let gpu = diffused(perfused.gpu(&dev, Precision::Double, DEFAULT_DT));
        eprintln!("{name}: {:?}", gpu[gpu.len() - 1].1);
        assert_diffused_alike(&name, &gpu, &cpu);
    }
    for case in Diffused::cases() {
        let cpu = diffused(case.cpu());
        let gpu = diffused(case.gpu(&dev, Precision::Double));
        eprintln!("{}: {:?}", case.name, gpu[gpu.len() - 1].1);
        assert_eq!(
            gpu[0].1.preconditioner,
            Preconditioner::VCycle,
            "{}",
            case.name
        );
        assert_diffused_alike(case.name, &gpu, &cpu);
    }
}

#[test]
fn gpu_jacobi_diffusion_fused_and_iterated_equals_the_cpu_bit_for_bit() {
    // Under Jacobi the device's first pass of a step fuses the true residual, the search direction
    // and the first iteration's four sums (each neighbour's direction recomputed from its own row),
    // and an iteration that does not converge runs the direction's and `p . A p`'s passes after
    // it. The diffused cases at a diffusion number of about 0.04, a few iterations a step (in
    // double with restarts from the true residual), the box's held links in every pass: in double
    // the device's values, amounts, totals and tallies are the CPU's bit for bit after each of six
    // steps and of a rest of half a step (a step whose coefficients are built anew), each step
    // taking two iterations or more; in single its values and fixed-point amounts are its
    // emulation's after each of six steps. The restart from the true residual, which no case here
    // needs (its recurrence's residual does not drift so far), made to run once a step on both
    // (`restart_the_diffusion_once_a_step`, the direction seeded in the true residual's pass and
    // `p . A p` taken from it): the same bits again, a restart a step.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    for case in Diffused::jacobi_cases() {
        let times: Vec<f64> = (1..=6)
            .map(|k| f64::from(k) * case.dt)
            .chain([6.5 * case.dt])
            .collect();
        let cpu = diffused_at(case.cpu(), &times);
        let gpu = diffused_at(case.gpu(&dev, Precision::Double), &times);
        let tally = &gpu[gpu.len() - 1].1;
        eprintln!("{}: {tally:?}", case.name);
        assert_eq!(
            tally.preconditioner,
            Preconditioner::Jacobi,
            "{}",
            case.name
        );
        assert!(
            tally.max_iterations >= 2 && tally.mean_iterations >= 2.0,
            "{}: {tally:?}",
            case.name
        );
        assert_diffused_alike_at(case.name, &times, &gpu, &cpu);
        assert_eq!(tally.restarts, 0, "{}: {tally:?}", case.name);
        let restarting = |mut transport: Transport| {
            testing::restart_the_diffusion_once_a_step(&mut transport);
            diffused_at(transport, &times)
        };
        let cpu = restarting(case.cpu());
        let gpu = restarting(case.gpu(&dev, Precision::Double));
        let tally = &gpu[gpu.len() - 1].1;
        eprintln!("{}, a restart a step: {tally:?}", case.name);
        assert_eq!(tally.restarts, tally.steps, "{}: {tally:?}", case.name);
        let name = format!("{}, a restart a step", case.name);
        assert_diffused_alike_at(&name, &times, &gpu, &cpu);
        assert_diffused_as_emulated(&dev, &case);
        let single = case.gpu(&dev, Precision::Single);
        let tally = diffused_at(single, &times[..6]).pop().unwrap().1;
        eprintln!("{} in single: {tally:?}", case.name);
        assert!(
            tally.max_iterations >= 2,
            "{} in single: {tally:?}",
            case.name
        );
    }
}

#[test]
fn a_device_diffusion_that_does_not_converge_names_the_time_of_its_step() {
    // The pulse in a 32^3 block at kappa 1680 in double with Jacobi forced on the device, which
    // does not reach double's tolerance within DIFFUSION_MAX_ITERATIONS (single's 1e-6 of the
    // recurrence's residual it reaches): the transport's step to 10 s fails naming the field, the
    // time of the step's end, the diffusion number and a shorter `time.dt` as the remedy.
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let _forced = testing::force_device_preconditioner(Preconditioner::Jacobi);
    let case = &Diffused::cases()[0];
    let mut transport = case.gpu(&dev, Precision::Double);
    let error = transport.advance(case.dt).unwrap_err();
    let VoxelError::Diffusion { time, kappa, .. } = error else {
        panic!("{error:?}");
    };
    assert_eq!((time, kappa), (case.dt, 1680.0), "{error}");
    let message = error.to_string();
    assert!(
        message.contains("field 'ged'")
            && message.contains("in the step to 10 s")
            && message.contains("a shorter `time.dt`"),
        "{message}"
    );
}

#[test]
fn gpu_single_balance_closes_exactly_with_implicit_diffusion() {
    // Single precision rounds each face's diffusive flux once to the fixed point, which both of its
    // cells give and take, and books a held link's in the same units: the balance residual in units
    // is 0 after every step of the pulse in a 32^3 block of 5 um and in a flat one of 32 x 32 x 1,
    // and of the box between bead faces, at the SPT's 700 um^2/s and 10 s (the V-cycle in float),
    // over a minute; the balance in mM um^3 closes to the rounding of the amounts' conversion to
    // double, and the values stay within 1e-3 of the case's concentration (the pulse's 1 mM, the
    // bead face's 5) of double's, as the CPU's float path, whose bits they are
    // (`gpu_single_sweep_equals_its_emulation_bit_for_bit`): its solve stops on the recurrence's
    // residual at 1e-6 of the right-hand side, which bounds the error by the operator's condition,
    // about `1 + 2 kappa` (3.4e-3 at kappa 1680); measured 1.6e-8 for the pulse, 3.4e-7 for the
    // flat one and 3.2e-4 for the box.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    for case in Diffused::cases() {
        let name = case.name;
        let mut transport = case.gpu(&dev, Precision::Single);
        let mut double = case.gpu(&dev, Precision::Double);
        assert_eq!(transport.fixed_balance().unwrap(), Some(0), "{name} at 0 s");
        let amounts = transport.amounts().unwrap();
        let start = amounts.tissue + amounts.lumen;
        let steps = (60.0 / DIFFUSED_DT).round() as u32;
        for k in 1..=steps {
            let t = f64::from(k) * DIFFUSED_DT;
            transport.advance(t).unwrap();
            double.advance(t).unwrap();
            let fixed = transport.fixed_balance().unwrap();
            assert_eq!(fixed, Some(0), "{name} after step {k}");
        }
        let tally = transport.diffusion().unwrap().expect("the field diffuses");
        assert_eq!(tally.preconditioner, Preconditioner::VCycle, "{name}");
        let residual = balance(&transport, start);
        let (single, double) = (transport.state().unwrap(), double.state().unwrap());
        let worst = (single.iter().zip(&double))
            .map(|(s, d)| (s - d).abs())
            .fold(0.0, f64::max);
        let difference = worst / case.concentration;
        let totals = transport.boundary().unwrap();
        eprintln!(
            "{name}: {} steps in single ({tally:?}), the fixed-point balance 0 after each; \
             inflow {:.6e} mM um^3, balance {residual:.2e}, within {difference:.2e} of double's",
            transport.steps(),
            totals.inflow.iter().sum::<f64>(),
        );
        assert!(residual.abs() <= 1e-12, "{name}: the balance {residual:e}");
        assert!(difference <= 1e-3, "{name}: {difference:e} of double's");
    }
}

/// The bits of each part's running sum and compensation.
fn part_bits(parts: &[Neumaier]) -> Vec<(u64, u64)> {
    (parts.iter())
        .map(|p| {
            let (sum, compensation) = p.parts();
            (sum.to_bits(), compensation.to_bits())
        })
        .collect()
}

#[test]
fn gpu_double_sweep_parts_are_the_cpus_bricks_and_chunks_bit_for_bit() {
    // The sums of the device's sweep in double before they are combined: per fixed brick of the
    // grid and per chunk of 4096 nodes, the amounts at the state and the compensation's amounts
    // over the steps, each part's running sum and compensation the bits of the CPU's (its
    // `brick_sum` and `chunk_sum` of the device's own state for the amounts), so that a device
    // summing a part in another order, or the parts in another place, fails here even where the
    // combined values agree.
    const END: f64 = 5.0;
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    for case in cases() {
        let name = case.name();
        let perfused = Perfused::on(&dev, &case);
        let p = &perfused;
        let plan = on_threads(THREADS, || {
            TransportPlan::new(&p.problem, &p.flow, &p.field, &p.options)
                .unwrap()
                .with_step(DEFAULT_DT)
                .unwrap()
        });
        let mut cpu = Transport::new(plan.clone(), THREADS).unwrap();
        let mut gpu = perfused.gpu(&dev, Precision::Double, DEFAULT_DT);
        cpu.advance(END).unwrap();
        gpu.advance(END).unwrap();
        let (c, g) = (sweep_parts(&cpu).unwrap(), sweep_parts(&gpu).unwrap());
        let u = gpu.state().unwrap();
        let (dims, storage, tissue) = (plan.sizes().dims, plan.storage(), plan.tissue_cells());
        let nodes = plan.cells() - tissue;
        let amount = |c: usize| storage[c] * u[c];
        let mut want: Vec<Neumaier> = (0..brick_count(dims) as u64)
            .map(|b| brick_sum(dims, b, |v| plan.cell_of_voxel(v as usize).map(amount)))
            .collect();
        want.extend(
            (0..chunks(nodes)).map(|k| chunk_sum::<Neumaier>(nodes, k, |n| amount(tissue + n))),
        );
        assert_eq!(g.amounts.len(), want.len(), "{name}: the parts");
        assert_eq!(
            part_bits(&g.amounts),
            part_bits(&want),
            "{name}: the amounts' parts"
        );
        assert_eq!(
            part_bits(&g.amounts),
            part_bits(&c.amounts),
            "{name}: the CPU's amounts"
        );
        assert_eq!(
            part_bits(&g.continuity),
            part_bits(&c.continuity),
            "{name}: the compensation"
        );
        let booked = (g.continuity.iter())
            .filter(|p| p.parts() != (0.0, 0.0))
            .count();
        eprintln!(
            "{name}: {} parts, {booked} with a compensation booked",
            want.len()
        );
        assert!(booked > 0, "{name}: the compensation books parts");
    }
}

#[test]
fn gpu_single_sweep_within_1e_5_of_double() {
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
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
fn gpu_single_sweep_equals_its_emulation_bit_for_bit() {
    // The device's sweep in single precision against its emulation on the CPU ([`PartedSweep`]
    // of one part), the implicit diffusion with each: the same scale of the fixed point, and the
    // same float bits and fixed-point amounts in every cell after each of the first steps of the
    // bolus, set 10 in both modes at 400 um (Jacobi), the trees' well links read from their
    // compact table and found walking the bins, and of the diffused cases at 10 s (the V-cycle):
    // the pulse, the pulse one voxel thick and the box between bead faces.
    const STEPS: usize = 12;
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    for case in cases().filter(|c| c.voxel_um == 400.0) {
        let perfused = Perfused::on(&dev, &case);
        let p = &perfused;
        let plan = on_threads(THREADS, || {
            TransportPlan::new(&p.problem, &p.flow, &p.field, &p.options)
                .unwrap()
                .with_step(DEFAULT_DT)
                .unwrap()
        });
        let whole = Partition::whole(p.problem.grid.dims);
        let emulation = PartedSweep::new(&plan, &whole, Precision::Single).unwrap();
        for &links in perfused.ways() {
            let name = format!("{}, {links:?}", case.name());
            let mut state = emulation.initial();
            let mut transport = perfused.gpu_with(&dev, Precision::Single, DEFAULT_DT, links);
            let (scale, amounts) = testing::fixed_amounts(&transport).unwrap().unwrap();
            assert_eq!(
                Some(scale),
                emulation.scale(),
                "{name}: the scale of the fixed point"
            );
            assert!(amounts == state.amount, "{name}: the amounts at 0 s");
            for k in 0..STEPS {
                let t = k as f64 * DEFAULT_DT;
                state = on_threads(THREADS, || emulation.step(&state, t, DEFAULT_DT))
                    .unwrap()
                    .0;
                transport.advance(t + DEFAULT_DT).unwrap();
                let device = transport.state().unwrap();
                let differing = (device.iter().zip(&state.u))
                    .filter(|(d, e)| d.to_bits() != e.to_bits())
                    .count();
                assert_eq!(
                    differing,
                    0,
                    "{name}, step {k}: {differing} of {} values differ",
                    state.u.len()
                );
                let (_, amounts) = testing::fixed_amounts(&transport).unwrap().unwrap();
                let differing = (amounts.iter().zip(&state.amount))
                    .filter(|(d, e)| d != e)
                    .count();
                assert_eq!(differing, 0, "{name}, step {k}: {differing} amounts differ");
            }
            eprintln!("{name}: {STEPS} steps the same bits, values and amounts, at 2^-{scale}");
        }
    }
    // The diffused cases at 10 s, their diffusion by the V-cycle in float (on a grid one voxel
    // thick too) and the box's held links into the bead face's boundary: the same bits too.
    for case in Diffused::cases() {
        assert_diffused_as_emulated(&dev, &case);
    }
}

/// Asserts that six steps of the [`Diffused`] `case` on `dev` in single precision give its
/// emulation's float bits and fixed-point amounts after each.
fn assert_diffused_as_emulated(dev: &CudaDevice, case: &Diffused) {
    let name = case.name;
    let plan = on_threads(THREADS, || {
        let options = VoxelOptions::default();
        TransportPlan::new(&case.problem, &case.flow, &case.field, &options)
            .unwrap()
            .with_step(case.dt)
            .unwrap()
    });
    let whole = Partition::whole(case.problem.grid.dims);
    let emulation = PartedSweep::new(&plan, &whole, Precision::Single).unwrap();
    let mut state = match &case.start {
        Some(start) => emulation.with_values(start.clone()),
        None => emulation.initial(),
    };
    let mut transport = case.gpu(dev, Precision::Single);
    let (_, amounts) = testing::fixed_amounts(&transport).unwrap().unwrap();
    assert!(amounts == state.amount, "{name}: the amounts at 0 s");
    for k in 0..6 {
        let t = k as f64 * case.dt;
        state = on_threads(THREADS, || emulation.step(&state, t, case.dt))
            .unwrap()
            .0;
        transport.advance(t + case.dt).unwrap();
        let device = transport.state().unwrap();
        let differing = (device.iter().zip(&state.u))
            .filter(|(d, e)| d.to_bits() != e.to_bits())
            .count();
        assert_eq!(differing, 0, "{name}, step {k}: {differing} values differ");
        let (_, amounts) = testing::fixed_amounts(&transport).unwrap().unwrap();
        assert!(amounts == state.amount, "{name}, step {k}: the amounts");
    }
}

/// The steps of a minute at the default step, the run of the balance's test.
fn steps_of_a_minute() -> u32 {
    (60.0 / DEFAULT_DT).round() as u32
}

#[test]
fn gpu_single_balance_closes_exactly() {
    // Single precision keeps each cell's amount in i64 fixed point and books every amount a step
    // moves in the same units: the balance residual is 0 after every step of the bolus over the
    // minute, set 10 in both modes at 1000 and 400 um; in double there is none. The balance of
    // the amounts in mM um^3 closes to the rounding of their conversion to double.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    for case in cases() {
        let name = case.name();
        let perfused = Perfused::on(&dev, &case);
        let double = perfused.gpu(&dev, Precision::Double, DEFAULT_DT);
        assert_eq!(double.fixed_balance().unwrap(), None, "{name} in double");
        let mut transport = perfused.gpu(&dev, Precision::Single, DEFAULT_DT);
        assert_eq!(transport.fixed_balance().unwrap(), Some(0), "{name} at 0 s");
        for k in 1..=steps_of_a_minute() {
            transport.advance(f64::from(k) * DEFAULT_DT).unwrap();
            let fixed = transport.fixed_balance().unwrap();
            assert_eq!(fixed, Some(0), "{name} after step {k}");
        }
        let residual = balance(&transport, 0.0);
        let totals = transport.boundary().unwrap();
        eprintln!(
            "{name}: {} steps in single, the fixed-point balance 0 after each; inflow {:.6e}, \
             outflow {:.6e}, continuity {:.3e} mM um^3, balance {residual:.2e}",
            transport.steps(),
            totals.inflow.iter().sum::<f64>(),
            totals.outflow.iter().sum::<f64>(),
            totals.continuity
        );
        assert!(residual.abs() <= 1e-12, "{name}: the balance {residual:e}");
    }
}

/// The options holding the concentration `c` mM at the inflow tags of set 10 in `mode` for
/// `field`.
fn constant_inflow(mode: &str, field: &FieldSpec, c: f64) -> VoxelOptions {
    let tags = match mode {
        "trees" => ["A_root", "P_root"],
        _ => ["A_terminal", "P_terminal"],
    };
    VoxelOptions {
        inflow: (tags.iter())
            .map(|tag| contracts::Inflow {
                tag: (*tag).into(),
                field: field.id.clone(),
                points: vec![[0.0, c]],
            })
            .collect(),
        ..VoxelOptions::default()
    }
}

#[test]
fn gpu_single_keeps_a_constant_field_and_the_range() {
    // Set 10 in both modes at 1000 um in single precision, 20 steps: every cell and the inflow
    // at 0.5 mM keep every bit of 0.5 (a halving is exact, so the increment is 0 and the amount's
    // fixed-point remainder far below a float's rounding); from a random state in [0, 1] with
    // the inflow at 0.3 mM every value stays in [0, 1] after each step.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    for mode in ["trees", "beads"] {
        let case = Case::named(&format!("set10_{mode}_1000um_bolus"));
        let mut perfused = Perfused::on(&dev, &case);
        perfused.field.initial = 0.5;
        perfused.options = constant_inflow(mode, &perfused.field, 0.5);
        let mut transport = perfused.gpu(&dev, Precision::Single, DEFAULT_DT);
        transport.advance(20.0 * DEFAULT_DT).unwrap();
        let state = transport.state().unwrap();
        let moved = state
            .iter()
            .filter(|u| u.to_bits() != 0.5f64.to_bits())
            .count();
        eprintln!(
            "set 10 {mode} at 0.5 mM: {moved} of {} values moved",
            state.len()
        );
        assert_eq!(moved, 0, "{mode}: the constant field");
        perfused.field.initial = 0.0;
        perfused.options = constant_inflow(mode, &perfused.field, 0.3);
        let mut transport = perfused.gpu(&dev, Precision::Single, DEFAULT_DT);
        transport.set_state(&random_state(state.len(), 11)).unwrap();
        for k in 1..=20 {
            transport.advance(f64::from(k) * DEFAULT_DT).unwrap();
            let state = transport.state().unwrap();
            let (least, greatest) = (state.iter())
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &u| {
                    (l.min(u), h.max(u))
                });
            assert!(
                least >= 0.0 && greatest <= 1.0,
                "{mode}, step {k}: values in [{least:e}, {greatest}]"
            );
        }
    }
}

#[test]
fn the_range_checks_fail_exactly_past_the_fixed_points_range() {
    // The single sweep's checks of the fixed point's range on the device, on their own
    // (`sweep.cu`'s `bound`, `check_range` and `range_failed`): a float product `v k` fails from
    // 2^62 in magnitude on (2^62 itself and the infinities among them) and where it is NaN, the
    // largest float below 2^62 passes; an amount fails outside [-2^62, 2^62), its edges exact.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let r = 2f32.powi(62);
    let below = f32::from_bits(r.to_bits() - 1);
    let n = 1i64 << 62;
    let cases: [((f32, f32, i64), bool); 20] = [
        ((0.0, 1.0, 0), false),
        ((below, 1.0, 0), false),
        ((-below, 1.0, 0), false),
        ((r, 1.0, 0), true),
        ((-r, 1.0, 0), true),
        ((2f32.powi(61), 2.0, 0), true),
        ((below, 2.0, 0), true),
        ((f32::INFINITY, 1.0, 0), true),
        ((f32::NEG_INFINITY, 1.0, 0), true),
        ((f32::NAN, 1.0, 0), true),
        ((1.0, f32::NAN, 0), true),
        ((0.0, f32::INFINITY, 0), true),
        ((0.0, 1.0, n - 1), false),
        ((0.0, 1.0, -n), false),
        ((0.0, 1.0, n), true),
        ((0.0, 1.0, -n - 1), true),
        ((0.0, 1.0, i64::MAX), true),
        ((0.0, 1.0, i64::MIN), true),
        ((0.0, 1.0, 1 << 61), false),
        ((0.0, 1.0, -(1 << 61)), false),
    ];
    let inputs: Vec<(f32, f32, i64)> = cases.iter().map(|c| c.0).collect();
    let failed = testing::fixed_range_checks(&dev, &inputs).unwrap();
    for ((input, expected), failed) in cases.iter().zip(&failed) {
        assert_eq!(failed, expected, "{input:?}");
    }
}

/// Set 10 trees at 1000 um with the bolus held at 0.5 mM at its inflow, in single precision on
/// `dev`, from 0 everywhere.
fn single_inflow(dev: &CudaDevice) -> Transport {
    let case = Case::named("set10_trees_1000um_bolus");
    let mut perfused = Perfused::on(dev, &case);
    perfused.field.initial = 0.0;
    perfused.options = constant_inflow("trees", &perfused.field, 0.5);
    perfused.gpu(dev, Precision::Single, DEFAULT_DT)
}

#[test]
fn a_single_sweep_past_its_fixed_point_fails_its_check() {
    // Set 10 trees at 1000 um, one field without cells, its inflow at 0.5 mM, in single: with
    // its fixed point's scale set for 1e-9 mM before the first step (`bound_concentrations`),
    // the inflow's amounts in the wavefronts pass 2^62 at once, and the transport's check fails
    // with `VoxelError::FixedPoint` naming the field and the bound; at its own scale it passes
    // the same steps.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let mut transport = single_inflow(&dev);
    transport.advance(4.0 * DEFAULT_DT).unwrap();
    transport.check_fixed_point().unwrap();
    let mut transport = single_inflow(&dev);
    testing::bound_concentrations(&mut transport, 1e-9).unwrap();
    transport.advance(4.0 * DEFAULT_DT).unwrap();
    let error = transport.check_fixed_point().unwrap_err();
    eprintln!("{error}");
    let VoxelError::FixedPoint {
        field, to, c_max, ..
    } = error
    else {
        panic!("another error: {error}");
    };
    assert_eq!(field, "ged");
    assert_eq!(to, 4.0 * DEFAULT_DT);
    assert_eq!(c_max, 1e-9);
}

#[test]
fn a_single_sweep_with_a_value_gone_nan_fails_its_check() {
    // Set 10 trees at 1000 um in single, its inflow at 0.5 mM: a tissue cell's value set to NaN
    // on the device between two steps (`poison_a_value`, past `set_state`'s checks, as a value
    // gone wrong in a step would be) fails the next step with `VoxelError::FixedPoint`, its
    // diffusion's solve broken by the NaN naming the range it left and the step's times; the
    // steps before it passed. The transport's check then fails alike.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let mut transport = single_inflow(&dev);
    transport.advance(2.0 * DEFAULT_DT).unwrap();
    transport.check_fixed_point().unwrap();
    testing::poison_a_value(&mut transport).unwrap();
    let advanced = transport.advance(3.0 * DEFAULT_DT);
    let Err(VoxelError::FixedPoint { from, to, .. }) = advanced else {
        panic!("the NaN went unnoticed by the step: {advanced:?}");
    };
    assert_eq!((from, to), (2.0 * DEFAULT_DT, 3.0 * DEFAULT_DT));
    match transport.check_fixed_point() {
        Err(VoxelError::FixedPoint { field, .. }) => assert_eq!(field, "ged"),
        other => panic!("the NaN went unnoticed by the check: {other:?}"),
    }
}

/// The time the value of the cell `outlet` of `transport` first reaches 0.5 in steps of `dt`
/// s, interpolated linearly between the steps around it, within 40 steps.
fn arrival(mut transport: Transport, outlet: usize, dt: f64) -> f64 {
    let mut curve = vec![(0.0, 0.0)];
    for n in 1..=40 {
        transport.advance(f64::from(n) * dt).unwrap();
        curve.push((transport.time(), transport.state().unwrap()[outlet]));
    }
    let n = (curve.iter().position(|&(_, c)| c >= 0.5)).expect("the outlet reaches 0.5");
    let ((t0, c0), (t1, c1)) = (curve[n - 1], curve[n]);
    t0 + (0.5 - c0) / (c1 - c0) * (t1 - t0)
}

#[test]
fn the_front_through_a_tube_arrives_on_the_gpu_in_single_as_in_double() {
    // A tube of 40 pieces in steps of its volume over its flow over 20: the outlet's crossing of
    // 0.5 in single within a step of double's.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let problem = tube(30.0, 1000.0);
    let flow = perfusion::solve(&problem, &ONE, Precision::Double, 1e-12).unwrap();
    let volume: f64 = problem.graph.nodes.iter().map(|n| n.volume_um3).sum();
    let dt = volume / flow.root_flow[0] / 20.0;
    let field = field(0.0, true, &["A_root"], 1.0);
    let outlet = problem.graph.terminals[0].node as usize;
    let [double, single] = [Precision::Double, Precision::Single].map(|precision| {
        let options = VoxelOptions::default();
        let transport = on_cuda(&problem, &flow, &field, &options, dt, &dev, precision);
        arrival(transport, outlet, dt)
    });
    eprintln!("the tube's outlet at 0.5: double {double:.6e} s, single {single:.6e} s");
    assert!(
        (single - double).abs() <= dt,
        "single {single} s against double {double} s, the step {dt} s"
    );
}

/// The PTX functions of `ptx`, the kernels (`.entry`) and the device functions (`.func`) with a
/// body, by their names: each its lines from its header to its closing brace, comments left out.
fn ptx_functions(ptx: &str) -> std::collections::HashMap<String, Vec<String>> {
    let mut functions = std::collections::HashMap::new();
    let lines: Vec<&str> = ptx
        .lines()
        .map(|l| l.split("//").next().unwrap().trim())
        .collect();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        let header = [".entry ", ".func "]
            .iter()
            .find_map(|kind| line.find(kind).map(|at| &line[at + kind.len()..]));
        let Some(mut rest) = header.map(str::trim_start) else {
            i += 1;
            continue;
        };
        // A device function's return parameters come before its name.
        if rest.starts_with('(') {
            rest = rest[rest.find(')').unwrap() + 1..].trim_start();
        }
        let name: String = (rest.chars())
            .take_while(|c| c.is_alphanumeric() || *c == '_' || *c == '$')
            .collect();
        // A declaration ends at its `;` before any body.
        let mut j = i;
        while j < lines.len() && lines[j] != "{" && !lines[j].ends_with(';') {
            j += 1;
        }
        if j == lines.len() || lines[j] != "{" {
            i = j + 1;
            continue;
        }
        let mut depth = 0;
        let mut body = Vec::new();
        for line in &lines[i..] {
            depth += line.matches('{').count() as i32;
            depth -= line.matches('}').count() as i32;
            body.push(line.to_string());
            if depth == 0 && line.contains('}') {
                break;
            }
        }
        // The next function's header follows the body's last line.
        i += body.len();
        functions.insert(name, body);
    }
    functions
}

/// The lines of the kernel `entry` of `ptx` with an operand of type `.f64`, its own and those of
/// every device function it calls, directly or not, each with its function's name.
fn double_lines(ptx: &str, entry: &str) -> Vec<String> {
    let functions = ptx_functions(ptx);
    assert!(
        functions.contains_key(entry),
        "the kernel {entry} in the PTX"
    );
    let (mut reached, mut todo) = (vec![entry.to_string()], vec![entry.to_string()]);
    while let Some(name) = todo.pop() {
        for line in &functions[&name] {
            if !line.starts_with("call") {
                continue;
            }
            for callee in functions.keys() {
                if line.contains(callee.as_str()) && !reached.contains(callee) {
                    reached.push(callee.clone());
                    todo.push(callee.clone());
                }
            }
        }
    }
    (reached.iter())
        .flat_map(|name| {
            (functions[name].iter())
                .filter(|line| line.contains(".f64"))
                .map(move |line| format!("{name}: {line}"))
        })
        .collect()
}

#[test]
fn the_single_step_kernels_have_no_double_instruction() {
    // The PTX of sweep.cu with REAL float: the kernels of every step, the wavefronts' (with the
    // trees apart, and in the one chain walking the bins and reading the compact table of the
    // well links), the passes before and after the tissue's wavefronts, the booking of the
    // boundary faces' and that of a field not advected (`still`), and the device functions they
    // call have no operand of type .f64. In double they have (but the kernels of single alone,
    // which double does not launch), which shows the search finds their bodies.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let single = testing::sweep_ptx(&dev, Precision::Single).unwrap();
    let double = testing::sweep_ptx(&dev, Precision::Double).unwrap();
    // The implicit diffusion's kernels of a step but its dot products' (whose products of two
    // floats are exact in double, as the CPU's) and the V-cycle's levels' build (summed in
    // double, as the CPU's), which run where the step changes.
    let diffusion = [
        "dif_samples",
        "dif_gather",
        "dif_fluxes",
        "dif_direction",
        "dif_apply",
        "dif_book",
        "dif_floored",
        "dif_half_sweep",
        "dif_residual_restrict",
        "dif_prolong",
        "dif_coarsest",
        "half_sweep",
        "residual_restrict",
        "prolong",
        "coarsest",
    ];
    // Kernels that compute in no double in either precision: the walked and the table's
    // wavefronts and the single precision passes after the tissue, which double does not launch,
    // and the voxels' samples, read from their words' floats.
    let in_float = [
        "wavefront_walked",
        "wavefront_table",
        "links_after_table",
        "links_after_bins",
        "dif_samples",
    ];
    let sweep = [
        "wavefront",
        "wavefront_walked",
        "wavefront_table",
        "links_before_table",
        "links_before_bins",
        "links_after_table",
        "links_after_bins",
        "book_faces",
        "still",
    ];
    for kernel in sweep.into_iter().chain(diffusion) {
        let (single, double) = (double_lines(&single, kernel), double_lines(&double, kernel));
        eprintln!(
            "the kernel {kernel}'s lines with .f64: {} in single, {} in double",
            single.len(),
            double.len()
        );
        assert!(
            !double.is_empty() || in_float.contains(&kernel),
            "double's {kernel} computes in double"
        );
        assert!(
            single.is_empty(),
            "{kernel}: {} lines in single, the first {:?}",
            single.len(),
            &single[..single.len().min(8)]
        );
    }
}

#[test]
fn the_continuity_of_a_long_run_does_not_wrap() {
    // The channel whose source on its even voxels the flows do not carry books it as continuity,
    // a long run's worth of it first in every slot's total of the continuity (near the largest and
    // the least i64 each, 2^73 in all): 40 steps on, the fixed-point balance is 0 after every
    // step, and the continuity less what was put in first is the run's from nothing, to the
    // rounding of its conversion. (With i64 slots that held the whole run, the first step
    // wrapped: the balance 2^64.)
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let case = (Sourced::cases(&dev).into_iter())
        .find(|c| c.name.contains("even voxels"))
        .unwrap();
    let continuity = |preload: Option<i64>| {
        let mut transport = case.gpu(&dev, Precision::Single);
        let (e, _) = testing::fixed_amounts(&transport).unwrap().unwrap();
        if let Some(units) = preload {
            testing::preload_continuity(&mut transport, units).unwrap();
        }
        assert_eq!(
            transport.fixed_balance().unwrap(),
            Some(0),
            "{preload:?} at 0 s"
        );
        for k in 1..=40 {
            transport.advance(f64::from(k) * transport.dt()).unwrap();
            let fixed = transport.fixed_balance().unwrap();
            assert_eq!(fixed, Some(0), "{preload:?} after step {k}");
        }
        let put = preload.map_or(0.0, |u| 1024.0 * u as f64 * 2f64.powi(-e));
        transport.boundary().unwrap().continuity - put
    };
    let plain = continuity(None);
    for units in [i64::MAX - (1 << 20), i64::MIN + (1 << 20)] {
        let long = continuity(Some(units));
        eprintln!("the continuity from {units:#x} in every slot: {long:.6e} against {plain:.6e}");
        assert!(
            (long - plain).abs() <= 1e-6 * plain.abs(),
            "{units:#x}: {long:e} against {plain:e}"
        );
    }
}

#[test]
fn the_device_refuses_a_step_exactly_where_the_sweeps_denominator_is_not_above_0() {
    // The channel of 5 voxels with a sink on its voxels 2 and 4 that its flows of 1e4 um^3/s do
    // not carry: near the longest step its cells take, `S / -(q_in + Q)` of voxel 2, a device in
    // single precision accepts a step exactly where every tissue cell's denominator `S + h q_out`
    // in float, as its sweep computes it (the emulation's), is above 0, and a step it accepts
    // gives finite values.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let (problem, mut flow) = source_channel(5, 1e4, 0.0);
    flow.volume_source = Some(VolumeSource {
        rate_per_s: -0.2,
        voxels: Some(Arc::new([0b1_0100])),
    });
    let field = channel_field(300.0);
    let options = VoxelOptions::default();
    let plan = TransportPlan::new(&problem, &flow, &field, &options)
        .unwrap()
        .with_step(0.5)
        .unwrap();
    let whole = Partition::whole(problem.grid.dims);
    let emulation = PartedSweep::new(&plan, &whole, Precision::Single).unwrap();
    let perfusion = DevicePerfusion::upload(&problem, &flow, &dev)
        .unwrap()
        .with_precision(Precision::Single);
    let flows = DeviceFlows::build(&problem, perfusion, &dev, VoxelWellLinks::Table).unwrap();
    let edge = 1.5e5 / 1.9e5;
    let (mut accepted, mut refused) = (0, 0);
    for k in -64..=64 {
        let dt = edge * (1.0 + f64::from(k) * 2f64.powi(-26));
        let carried = emulation.least_denominator(dt).unwrap() > 0.0;
        let on = Transport::on_device(&flows, &problem, &field, &options, dt, Precision::Single);
        assert_eq!(on.is_ok(), carried, "the step {dt:e} s ({k})");
        if let Ok(mut transport) = on {
            transport.advance(dt).unwrap();
            let state = transport.state().unwrap();
            assert!(state.iter().all(|u| u.is_finite()), "{dt:e} s: {state:?}");
            accepted += 1;
        } else {
            refused += 1;
        }
    }
    eprintln!("near the longest step {edge:.9e} s: {accepted} steps taken, {refused} refused");
    assert!(accepted > 0 && refused > 0);
}

#[test]
fn a_cell_that_walks_its_balls_again_books_as_the_table() {
    // Set 10 trees at 400 um in single, the well links read from their compact table (which keeps
    // no link out of a tissue cell, but reads them again once the cell's value is known), and
    // found walking the balls' bins with no link out kept (every cell with one walks its bins
    // again once its value is known, the branch of a cell with more than the kept): the same
    // values and fixed-point amounts bit for bit after each of 20 steps, and the balance 0.
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let perfused = Perfused::on(&dev, &Case::named("set10_trees_400um_bolus"));
    let p = &perfused;
    let run = |links: VoxelWellLinks| {
        let perfusion = DevicePerfusion::upload(&p.problem, &p.flow, &dev)
            .unwrap()
            .with_precision(Precision::Single);
        let flows = on_threads(THREADS, || {
            DeviceFlows::build(&p.problem, perfusion, &dev, links)
        })
        .unwrap();
        assert_eq!(flows.well_links(), Some(links));
        let mut transport = Transport::on_device(
            &flows,
            &p.problem,
            &p.field,
            &p.options,
            DEFAULT_DT,
            Precision::Single,
        )
        .unwrap();
        let mut steps = Vec::new();
        for k in 1..=20 {
            transport.advance(f64::from(k) * DEFAULT_DT).unwrap();
            assert_eq!(
                transport.fixed_balance().unwrap(),
                Some(0),
                "{links:?}, step {k}"
            );
            let amounts = testing::fixed_amounts(&transport).unwrap().unwrap().1;
            steps.push((bits(&transport.state().unwrap()), amounts));
        }
        steps
    };
    let table = run(VoxelWellLinks::Table);
    let bins = {
        let _rewalk = testing::rewalk_every_out_link();
        run(VoxelWellLinks::Bins)
    };
    for (k, (t, b)) in table.iter().zip(&bins).enumerate() {
        assert!(t.0 == b.0, "step {}: the values", k + 1);
        assert!(t.1 == b.1, "step {}: the amounts", k + 1);
    }
}

#[test]
fn a_voxel_under_many_balls_walks_as_the_cpu_bit_for_bit() {
    // A voxel inside the balls of `CROWDED_TERMINALS` terminals (`crowded_wells`), all its links in
    // its bin: more than the single precision walk of the bins and the compact table take at a
    // time (`WALK_BATCH`, `TABLE_BATCH`) and more links out of the cell than the walk keeps
    // (`WALKED_OUT`; the table keeps none), so the cell takes its links in several rounds and
    // finds them again once its value is known. With the bolus, 20 steps, the links read from
    // their compact table and walked from the bins: in double the device gives the CPU's
    // concentrations, amounts and boundary totals bit for bit either way; in single the two ways
    // the same values and fixed-point amounts bit for bit, and the balance 0 after every step.
    const STEPS: u32 = 20;
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let problem = crowded_wells();
    let flow = on_threads(THREADS, || {
        perfusion::solve(
            &problem,
            &Device::Cuda(dev.clone()),
            Precision::Double,
            PERFUSION_RTOL,
        )
    })
    .unwrap();
    // The crowded voxel's links: one into it or out of it from each terminal's ball.
    let grid = &problem.grid;
    let at = CROWDED_VOXEL_UM.map(|x| (x / grid.voxel_um) as usize);
    let crowded = (at[0] + grid.dims[0] * (at[1] + grid.dims[1] * at[2])) as u64;
    let nodes: Vec<u32> = (common::wells_of(&problem).into_iter())
        .filter(|w| w.voxels.contains(&crowded))
        .map(|w| w.node)
        .collect();
    let p_voxel = flow.tissue_pa[crowded as usize];
    let out = (nodes.iter())
        .filter(|&&n| flow.node_pa[n as usize] < p_voxel)
        .count();
    eprintln!(
        "the crowded voxel: {} links, {out} of them out of it",
        nodes.len()
    );
    assert_eq!(nodes.len(), CROWDED_TERMINALS, "a link from every ball");
    // More links than the walk and the table take at a time, more out of the cell than the walk
    // keeps.
    let (batch, table, kept) = (
        testing::WALK_BATCH as usize,
        testing::TABLE_BATCH as usize,
        testing::WALKED_OUT as usize,
    );
    assert!(
        nodes.len() > batch && nodes.len() > table,
        "{} links of the voxel",
        nodes.len()
    );
    assert!(out > kept, "{out} links out of the voxel");
    let field = field(0.0, true, &["A_root"], 0.5);
    let options = VoxelOptions {
        inflow: vec![Inflow {
            tag: "A_root".into(),
            field: "ged".into(),
            points: vec![[0.0, 0.5], [2.0, 0.5], [2.5, 0.0]],
        }],
        ..VoxelOptions::default()
    };
    let device = |links: VoxelWellLinks, precision: Precision| {
        let perfusion = DevicePerfusion::upload(&problem, &flow, &dev)
            .unwrap()
            .with_precision(precision);
        let flows = on_threads(THREADS, || {
            DeviceFlows::build(&problem, perfusion, &dev, links)
        })
        .unwrap();
        assert_eq!(flows.well_links(), Some(links), "{precision:?}");
        Transport::on_device(&flows, &problem, &field, &options, DEFAULT_DT, precision).unwrap()
    };
    // In double: the device walking the balls and the CPU.
    let plan = on_threads(THREADS, || {
        TransportPlan::new(&problem, &flow, &field, &options)
            .unwrap()
            .with_step(DEFAULT_DT)
            .unwrap()
    });
    let sums = |transport: &Transport| {
        let amounts = transport.amounts().unwrap();
        let totals = transport.boundary().unwrap();
        let mut sums = vec![amounts.tissue, amounts.lumen];
        sums.extend(totals.inflow.iter().chain(&totals.outflow));
        sums.push(totals.continuity);
        bits(&sums)
    };
    for way in [VoxelWellLinks::Table, VoxelWellLinks::Bins] {
        let mut cpu = Transport::new(plan.clone(), THREADS).unwrap();
        let mut gpu = device(way, Precision::Double);
        for k in 1..=STEPS {
            let t = f64::from(k) * DEFAULT_DT;
            cpu.advance(t).unwrap();
            gpu.advance(t).unwrap();
            let (c, g) = (cpu.state().unwrap(), gpu.state().unwrap());
            assert!(
                bits(&g) == bits(&c),
                "double, {way:?}, step {k}: the concentrations"
            );
            assert_eq!(
                sums(&gpu),
                sums(&cpu),
                "double, {way:?}, step {k}: the amounts and totals"
            );
        }
        assert!(
            cpu.state().unwrap()[plan.cell_of_voxel(crowded as usize).unwrap()] > 0.0,
            "the bolus reaches the crowded voxel"
        );
    }
    // In single: the table and the bins.
    let run = |links: VoxelWellLinks| {
        let mut transport = device(links, Precision::Single);
        let mut steps = Vec::new();
        for k in 1..=STEPS {
            transport.advance(f64::from(k) * DEFAULT_DT).unwrap();
            assert_eq!(
                transport.fixed_balance().unwrap(),
                Some(0),
                "{links:?}, step {k}"
            );
            let amounts = testing::fixed_amounts(&transport).unwrap().unwrap().1;
            steps.push((bits(&transport.state().unwrap()), amounts));
        }
        steps
    };
    let table = run(VoxelWellLinks::Table);
    let bins = run(VoxelWellLinks::Bins);
    for (k, (t, b)) in table.iter().zip(&bins).enumerate() {
        assert!(t.0 == b.0, "single, step {}: the values", k + 1);
        assert!(t.1 == b.1, "single, step {}: the amounts", k + 1);
    }
}

#[test]
fn the_kernels_of_the_found_links_keep_their_registers_without_spilling() {
    // The single precision kernels that find the well links from the balls, as a sweep compiles
    // them: in the one chain reading the compact table (`wavefront_table`) the thread keeps no
    // link out and takes no local memory; walking the bins (`wavefront_walked`) only its lists of
    // the links out it keeps (four values of 4 bytes each per one of `WALKED_OUT`, indexed at run
    // time: 256 bytes), no spill; with the trees apart the tissue's wavefronts (`wavefront`, no
    // link) and the passes before and after them none; all within the 255 registers a thread may
    // hold.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let lists = 4 * 4 * testing::WALKED_OUT;
    for (name, most) in [
        ("wavefront_table", 0),
        ("wavefront_walked", lists),
        ("wavefront", 0),
        ("links_before_table", 0),
        ("links_before_bins", 0),
        ("links_after_table", 0),
        ("links_after_bins", 0),
    ] {
        let (regs, local) = testing::sweep_kernel_resources(&dev, Precision::Single, name).unwrap();
        eprintln!("{name}: {regs} registers, {local} bytes of local memory");
        assert!(regs <= 255, "{name}: {regs} registers");
        assert!(
            local <= most,
            "{name}: {local} bytes of local memory, at most {most}"
        );
    }
}

#[test]
fn walked_nodes_take_their_amounts_from_the_cells() {
    // Set 10 trees at 400 um, the well links read from their compact table and walked from the
    // bins, in single and in double. In single no node walks its balls: each tissue cell books
    // its links into their nodes and each node finishes alone, so the flows have no ball tasks,
    // either way. In double a task per 32 rows of each ball's box sums its links, either way.
    // Each way the same values (in single and the same fixed-point amounts) bit for bit after
    // each of 20 steps, and in single the balance 0 after each.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let perfused = Perfused::on(&dev, &Case::named("set10_trees_400um_bolus"));
    let p = &perfused;
    for precision in [Precision::Single, Precision::Double] {
        let single = precision == Precision::Single;
        let run = |links: VoxelWellLinks| {
            let perfusion = DevicePerfusion::upload(&p.problem, &p.flow, &dev)
                .unwrap()
                .with_precision(precision);
            let flows = on_threads(THREADS, || {
                DeviceFlows::build(&p.problem, perfusion, &dev, links)
            })
            .unwrap();
            assert_eq!(flows.well_links(), Some(links));
            let tasks = flows.counts().tasks;
            assert_eq!(
                tasks > 0,
                !single,
                "{precision:?}, {links:?}: {tasks} ball tasks"
            );
            let mut transport = Transport::on_device(
                &flows, &p.problem, &p.field, &p.options, DEFAULT_DT, precision,
            )
            .unwrap();
            assert_eq!(
                transport.well_links(),
                Some(links),
                "{precision:?}, {links:?}"
            );
            let mut steps = Vec::new();
            for k in 1..=20 {
                transport.advance(f64::from(k) * DEFAULT_DT).unwrap();
                let balance = transport.fixed_balance().unwrap();
                assert_eq!(
                    balance,
                    single.then_some(0),
                    "{precision:?}, {links:?}, step {k}"
                );
                let amounts = testing::fixed_amounts(&transport).unwrap().map(|(_, a)| a);
                steps.push((bits(&transport.state().unwrap()), amounts));
            }
            steps
        };
        let table = run(VoxelWellLinks::Table);
        let bins = run(VoxelWellLinks::Bins);
        for (k, (t, b)) in table.iter().zip(&bins).enumerate() {
            assert!(t.0 == b.0, "{precision:?}, step {}: the values", k + 1);
            assert!(t.1 == b.1, "{precision:?}, step {}: the amounts", k + 1);
        }
    }
}

/// The names of the kernels of a CUDA source, each `extern "C" __global__ void` with or without
/// its `__launch_bounds__`.
fn kernel_names(source: &str) -> Vec<String> {
    const GLOBAL: &str = "__global__ void";
    let mut names = Vec::new();
    for (i, _) in source.match_indices(GLOBAL) {
        let mut rest = source[i + GLOBAL.len()..].trim_start();
        if let Some(bounded) = rest.strip_prefix("__launch_bounds__(") {
            rest = bounded[bounded.find(')').unwrap() + 1..].trim_start();
        }
        let end = rest.find('(').unwrap();
        names.push(rest[..end].trim().to_string());
    }
    names
}

#[test]
fn the_diffusions_kernels_take_no_local_memory() {
    // Every kernel of the implicit diffusion, of `diffusion.cu` and the multigrid's coarse levels
    // (`multigrid.cu`), as a sweep compiles them, in either precision, takes no local memory: the
    // driver reserves it for every thread the device holds at once, outside the device pool the
    // early check counts to the byte, so a run on a nearly full card would pass the check and fail
    // at its first diffusion. `dif_apply` holds a batch of `APPLY_SLOTS` slots' words and sums per
    // thread in registers, which a larger batch would spill.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let mut names = kernel_names(include_str!("../kernels/diffusion.cu"));
    names.extend(kernel_names(include_str!("../kernels/multigrid.cu")));
    assert_eq!(names.len(), 24, "{names:?}");
    for precision in [Precision::Single, Precision::Double] {
        for name in &names {
            let (regs, local) = testing::sweep_kernel_resources(&dev, precision, name).unwrap();
            eprintln!("{name} in {precision:?}: {regs} registers, {local} bytes of local memory");
            assert_eq!(local, 0, "{name} in {precision:?}: {regs} registers");
        }
    }
}

#[test]
fn two_gpu_runs_give_the_same_bits() {
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    for case in cases() {
        let name = case.name();
        eprintln!("{name}:");
        let perfused = Perfused::on(&dev, &case);
        for precision in [Precision::Single, Precision::Double] {
            for &links in perfused.ways() {
                let gpu = || run(perfused.gpu_with(&dev, precision, DEFAULT_DT, links));
                let (first, second) = (gpu(), gpu());
                for (k, (a, b)) in first.iter().zip(&second).enumerate() {
                    assert!(
                        bits(&a.state) == bits(&b.state) && bits(&a.sums) == bits(&b.sums),
                        "{name} in {precision:?}, {links:?}, at {} s: two runs differ",
                        TIMES[k]
                    );
                }
            }
        }
    }
}

/// The sums of `transport` now: the blood's and the lumen's amounts, the inflows, the outflows,
/// then the continuity.
fn sums_now(transport: &Transport) -> Vec<f64> {
    let amounts = transport.amounts().unwrap();
    let totals = transport.boundary().unwrap();
    let mut sums = vec![amounts.tissue, amounts.lumen];
    sums.extend(totals.inflow.iter().chain(&totals.outflow));
    sums.push(totals.continuity);
    sums
}

/// The sweep of `problem` with its perfusion `flow` on `dev` in `precision`, the well links found
/// the way `links` says, against the CPU's on the same flows, `steps` steps at [`DEFAULT_DT`]: the
/// device sweeps the trees apart exactly where the CPU's plan does (else the one chain), each
/// named alike, of the same depth; in double after every step the CPU's bits in every value and
/// sum, in single its emulation's ([`PartedSweep`] of one part) in every value and amount, the
/// fixed-point balance 0. `threads` threads for the host's work.
#[allow(clippy::too_many_arguments)]
fn the_device_steps_as_the_cpu(
    name: &str,
    dev: &CudaDevice,
    (problem, flow, field, options): (
        &PerfusionProblem,
        &PerfusionSolution,
        &FieldSpec,
        &VoxelOptions,
    ),
    precision: Precision,
    links: VoxelWellLinks,
    steps: usize,
    threads: usize,
) -> contracts::VoxelSweepOrder {
    let name = format!("{name} in {precision:?}, {links:?}");
    let plan = on_threads(threads, || {
        TransportPlan::new(problem, flow, field, options)
            .unwrap()
            .with_step(DEFAULT_DT)
            .unwrap()
    });
    let mut gpu = on_threads(threads, || {
        let perfusion = DevicePerfusion::upload(problem, flow, dev)
            .unwrap()
            .with_precision(precision);
        let flows = DeviceFlows::build(problem, perfusion, dev, links).unwrap();
        let apart = plan.trees_apart();
        assert_eq!(
            flows.apart(),
            apart.map(|a| [a.tissue_fronts().start, a.draining_fronts().start]),
            "{name}: the trees apart on the device where on the CPU, their phases' wavefronts"
        );
        Transport::on_device(&flows, problem, field, options, DEFAULT_DT, precision).unwrap()
    });
    let order = gpu.sweep_order();
    let expected = match plan.trees_apart() {
        Some(_) => contracts::VoxelSweepOrder::TreesApart,
        None => contracts::VoxelSweepOrder::Chain,
    };
    assert_eq!(order, expected, "{name}: the order named");
    match precision {
        Precision::Double => {
            let mut cpu = Transport::new(plan, threads).unwrap();
            assert_eq!(cpu.sweep_order(), order, "{name}: the CPU's order named");
            assert_eq!(gpu.depth(), cpu.depth(), "{name}: the depth");
            for k in 1..=steps {
                let t = k as f64 * DEFAULT_DT;
                cpu.advance(t).unwrap();
                gpu.advance(t).unwrap();
                let (g, c) = (gpu.state().unwrap(), cpu.state().unwrap());
                let differing = (g.iter().zip(&c))
                    .filter(|(g, c)| g.to_bits() != c.to_bits())
                    .count();
                assert_eq!(
                    differing,
                    0,
                    "{name}, step {k}: {differing} of {} values differ, by up to {:e} of the \
                     highest",
                    c.len(),
                    max_relative_difference(&g, &c)
                );
                assert_eq!(
                    bits(&sums_now(&gpu)),
                    bits(&sums_now(&cpu)),
                    "{name}, step {k}: the amounts, boundaries and continuity"
                );
            }
        }
        Precision::Single => {
            let whole = Partition::whole(problem.grid.dims);
            let emulation = PartedSweep::new(&plan, &whole, Precision::Single).unwrap();
            let mut state = emulation.initial();
            let (scale, amounts) = testing::fixed_amounts(&gpu).unwrap().unwrap();
            assert_eq!(
                Some(scale),
                emulation.scale(),
                "{name}: the fixed point's scale"
            );
            assert!(amounts == state.amount, "{name}: the amounts at 0 s");
            for k in 0..steps {
                let t = k as f64 * DEFAULT_DT;
                state = on_threads(threads, || emulation.step(&state, t, DEFAULT_DT))
                    .unwrap()
                    .0;
                gpu.advance(t + DEFAULT_DT).unwrap();
                let device = gpu.state().unwrap();
                let differing = (device.iter().zip(&state.u))
                    .filter(|(d, e)| d.to_bits() != e.to_bits())
                    .count();
                assert_eq!(
                    differing,
                    0,
                    "{name}, step {k}: {differing} of {} values differ",
                    state.u.len()
                );
                let (_, amounts) = testing::fixed_amounts(&gpu).unwrap().unwrap();
                let differing = (amounts.iter().zip(&state.amount))
                    .filter(|(d, e)| d != e)
                    .count();
                assert_eq!(differing, 0, "{name}, step {k}: {differing} amounts differ");
                assert_eq!(gpu.fixed_balance().unwrap(), Some(0), "{name}, step {k}");
            }
        }
    }
    eprintln!(
        "{name}: {steps} steps the same bits, {order:?}, {} wavefronts",
        gpu.depth()
    );
    order
}

/// [`the_device_steps_as_the_cpu`] of set 10 in the mode `mode` at `voxel_um` with the bolus,
/// each way to the well links of the trees.
fn set_10_steps_as_the_cpu(dev: &CudaDevice, mode: &str, voxel_um: f64, precision: Precision) {
    const STEPS: usize = 40;
    const HOST_THREADS: usize = 32;
    let case = cases()
        .find(|c| c.mode == mode)
        .map(|c| Case { voxel_um, ..c })
        .unwrap();
    let perfused = on_threads(HOST_THREADS, || Perfused::on(dev, &case));
    let p = &perfused;
    for &links in perfused.ways() {
        let order = the_device_steps_as_the_cpu(
            &case.name(),
            dev,
            (&p.problem, &p.flow, &p.field, &p.options),
            precision,
            links,
            STEPS,
            HOST_THREADS,
        );
        assert_eq!(
            order,
            contracts::VoxelSweepOrder::TreesApart,
            "set 10 {mode} apart"
        );
    }
}

#[test]
fn the_device_links_off_the_chain_equal_the_cpu_bit_for_bit() {
    // Set 10 trees with the bolus, 40 steps, the well links read from their compact table and
    // walked from the bins: with the trees apart (the inflow trees, the pass before the tissue,
    // the tissue without its links, the pass after it, the draining trees) the CPU's bits in
    // double at 400 um, the emulation's in single at 200 um; set 10 with beads, whose order is
    // the tissue's alone, likewise.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    for mode in ["trees", "beads"] {
        set_10_steps_as_the_cpu(&dev, mode, 400.0, Precision::Double);
        set_10_steps_as_the_cpu(&dev, mode, 200.0, Precision::Single);
    }
}

#[test]
fn the_device_depths_apart_equal_the_cpu_orders() {
    // The device's order with the trees apart, set 10 in both modes at 400 um and the wells of
    // no portal tree, in both precisions: every cell's wavefront and every wavefront's cells
    // those of the CPU's order with the trees apart (the inflow trees' nodes, the tissue, the
    // draining trees' nodes, each phase's depths its own).
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let mut studies: Vec<(String, PerfusionProblem, PerfusionSolution, FieldSpec)> = Vec::new();
    for mode in ["trees", "beads"] {
        let case = cases()
            .find(|c| c.mode == mode && c.voxel_um == 400.0)
            .unwrap();
        let p = Perfused::on(&dev, &case);
        studies.push((case.name(), p.problem, p.flow, p.field));
    }
    let problem = overlapping_wells();
    let flow = perfusion::solve(
        &problem,
        &Device::Cpu { threads: 1 },
        Precision::Double,
        PERFUSION_RTOL,
    )
    .unwrap();
    studies.push((
        "no portal tree".into(),
        problem,
        flow,
        common::transport::field(0.0, true, &["A_root"], 1.0),
    ));
    for (name, problem, flow, field) in &studies {
        let options = VoxelOptions::default();
        let plan = on_threads(THREADS, || {
            TransportPlan::new(problem, flow, field, &options)
        })
        .unwrap();
        let apart = plan.trees_apart().expect("the trees apart");
        let order = apart.order();
        for precision in [Precision::Double, Precision::Single] {
            let name = format!("{name} in {precision:?}");
            let flows = on_threads(THREADS, || {
                let perfusion = DevicePerfusion::upload(problem, flow, &dev)
                    .unwrap()
                    .with_precision(precision);
                DeviceFlows::build(problem, perfusion, &dev, VoxelWellLinks::Table).unwrap()
            });
            assert_eq!(
                flows.apart(),
                Some([apart.tissue_fronts().start, apart.draining_fronts().start]),
                "{name}: the phases' wavefronts"
            );
            assert_eq!(flows.depth(), order.depth(), "{name}: the depth");
            let view = flows.view().unwrap();
            assert_eq!(
                view.offsets.len(),
                order.depth() + 1,
                "{name}: the wavefronts"
            );
            for d in 0..order.depth() {
                let list = &view.cells[view.offsets[d]..view.offsets[d + 1]];
                assert_eq!(list, order.wavefront(d), "{name}: wavefront {d}");
            }
            eprintln!(
                "{name}: the inflow trees' {:?}, the tissue's {:?}, the draining trees' {:?} \
                 wavefronts, the CPU's",
                apart.inflow_fronts(),
                apart.tissue_fronts(),
                apart.draining_fronts()
            );
        }
    }
}

#[test]
fn an_empty_tree_part_takes_one_pass_on_the_card() {
    // Phases without cells on the device: the beads (no node, no well: the tissue alone, no pass
    // before or after it) and the wells of no portal tree (the arterial nodes the inflow trees'
    // phase alone), each the CPU's bits in double and the emulation's in single, the trees apart.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let case = cases()
        .find(|c| c.mode == "beads" && c.voxel_um == 400.0)
        .unwrap();
    let beads = Perfused::on(&dev, &case);
    let problem = overlapping_wells();
    let flow = perfusion::solve(
        &problem,
        &Device::Cpu { threads: 1 },
        Precision::Double,
        PERFUSION_RTOL,
    )
    .unwrap();
    let field = common::transport::field(0.0, true, &["A_root"], 1.0);
    let options = VoxelOptions::default();
    for precision in [Precision::Double, Precision::Single] {
        let b = &beads;
        let order = the_device_steps_as_the_cpu(
            &case.name(),
            &dev,
            (&b.problem, &b.flow, &b.field, &b.options),
            precision,
            VoxelWellLinks::Table,
            12,
            THREADS,
        );
        assert_eq!(order, contracts::VoxelSweepOrder::TreesApart, "the beads");
        for links in [VoxelWellLinks::Table, VoxelWellLinks::Bins] {
            let order = the_device_steps_as_the_cpu(
                "no portal tree",
                &dev,
                (&problem, &flow, &field, &options),
                precision,
                links,
                12,
                THREADS,
            );
            assert_eq!(
                order,
                contracts::VoxelSweepOrder::TreesApart,
                "no portal tree"
            );
        }
    }
}

#[test]
fn a_venous_ball_feeding_tissue_on_the_card() {
    // The fallback on the device: a venous node feeding the tissue, and a ball draining into an
    // inflow tree's node (the perfusion of the frozen references), keep the trees in the one
    // chain with the links on it, as the CPU's plan does: its bits in double, the emulation's in
    // single, both ways to the well links.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let problem = venous_ball_feeding_tissue();
    let flow = perfusion::solve(
        &problem,
        &Device::Cpu { threads: 1 },
        Precision::Double,
        PERFUSION_RTOL,
    )
    .unwrap();
    let field = common::transport::field(0.0, true, &["A_root"], 1.0);
    let (recorded, recorded_flow, recorded_field) =
        common::transport::set_10_recorded_flow_at("trees", 1000.0);
    let options = VoxelOptions::default();
    for precision in [Precision::Double, Precision::Single] {
        for links in [VoxelWellLinks::Table, VoxelWellLinks::Bins] {
            for (name, problem, flow, field) in [
                ("a venous ball feeding tissue", &problem, &flow, &field),
                (
                    "a ball draining into an inflow node",
                    &recorded,
                    &recorded_flow,
                    &recorded_field,
                ),
            ] {
                let order = the_device_steps_as_the_cpu(
                    name,
                    &dev,
                    (problem, flow, field, &options),
                    precision,
                    links,
                    12,
                    THREADS,
                );
                assert_eq!(
                    order,
                    contracts::VoxelSweepOrder::Chain,
                    "{name}: the fallback"
                );
            }
        }
    }
}

/// The hash of the state ([`fnv1a`]) of set 10 trees at 400 um after 40 steps of the bolus at
/// [`DEFAULT_DT`] on the GPU in single precision, its perfusion solved on the GPU in double
/// (`without_sources_the_float_sweep_keeps_its_bits`): recorded on an RTX 4090 with the NVRTC of
/// CUDA 12, every kernel compiled with `--fmad=false`, before the sweep took volume sources,
/// which a perfusion without them must not change by a bit. Another device or NVRTC may round
/// the perfusion's V-cycle otherwise (as for `perfusion_cuda.rs`'s `TREES_400_PRESSURES`):
/// re-pin it there from the hash the test prints, on a commit whose sweep is known good, and
/// after a change that is meant to change the bits. The hash runs through the perfusion's solve
/// too: a change of the perfusion moves it as well. Re-pinned on main with #58
/// (`0x8276_d3e6_1065_c73b` before), whose partition-independent sums moved the pressures
/// (`TREES_400_PRESSURES`): main without the sources gives the same hash. Re-pinned on the
/// calibrated perfusion of #57 (`0xfbaf_8798_fa32_4dbf` before): the sweep without the sources,
/// on #58 and that perfusion, gives the same hash. Re-pinned when the biliary tree's lumen was
/// carved from the tissue (`0x83e8_6c6c_7d86_6ccd` before, `0x5c83_e8bd_461a_6b16` after), and
/// with the fixed-point amounts of single precision, whose sweep computes in float alone and
/// equals its emulation on the CPU bit for bit (`gpu_single_sweep_equals_its_emulation_bit_for_
/// bit`). Re-pinned with the nodes' new values in integers of single precision
/// (`0x8b9b_e191_4bed_5957` before), whose links' amounts the cells or the tasks book and whose
/// in-flows' sum the build holds, the emulation alike. Re-pinned on the rebase onto the bile
/// phase (#65, `0x6a43_1cec_4b87_cbb8` before): this sweep on the tissue fractions with the
/// biliary tree's lumen carved. Re-pinned with the trees apart and the well links off the chain
/// on the card (`0x8fc1_1214_f76d_a1cc` before): a tissue cell sums its links' in-flows before its
/// faces, as the CPU and its emulation do since the trees went apart, which moved 1 633 643 of the
/// 2 971 674 values after the 40 steps by at most 2.7e-7 mM (of the field's 0.5 mM). Re-pinned
/// with the implicit diffusion after the sweep (`0x7b66_89a7_d33f_42ca` before; with the implicit
/// diffusion before the links went first `0x4d64_ec8c_828c_3eea`), in place of the explicit one
/// in it.
const SWEEP_TREES_400_FLOAT_BITS: u64 = 0xa99f_5a54_bbd5_ffb9;

#[test]
fn without_sources_the_float_sweep_keeps_its_bits() {
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let perfused = Perfused::on(&dev, &Case::named("set10_trees_400um_bolus"));
    assert_eq!(
        perfused.flow.volume_source, None,
        "a perfusion without sources"
    );
    // The well links read from their compact table and walked from the bins: the pin's bits.
    for links in [VoxelWellLinks::Table, VoxelWellLinks::Bins] {
        let mut transport = perfused.gpu_with(&dev, Precision::Single, DEFAULT_DT, links);
        transport.advance(40.0 * DEFAULT_DT).unwrap();
        assert_eq!(transport.steps(), 40);
        let hash = fnv1a(0xcbf2_9ce4_8422_2325, &transport.state().unwrap());
        eprintln!(
            "set 10 trees at 400 um, 40 steps of the bolus in single, {links:?}: state hash \
             {hash:#018x}"
        );
        assert_eq!(
            hash,
            SWEEP_TREES_400_FLOAT_BITS,
            "{links:?}: state hash {hash:#018x}; the pin is the device's and NVRTC's ({}): on \
             another, or after a change meant to change the bits, re-pin \
             SWEEP_TREES_400_FLOAT_BITS",
            dev.name()
        );
    }
}

#[test]
fn the_float_sweep_keeps_its_bits_with_its_freed_buffers_poisoned() {
    // The sweep of `without_sources_the_float_sweep_keeps_its_bits` with every buffer of the
    // engine set to all ones when it is dropped (`poison_freed_buffers`), the perfusion's and the
    // build's included: the pin's bits, so no kernel of them reads a buffer after its free.
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let _poisoned = voxel::testing::poison_freed_buffers();
    let perfused = Perfused::on(&dev, &Case::named("set10_trees_400um_bolus"));
    let mut transport = perfused.gpu(&dev, Precision::Single, DEFAULT_DT);
    transport.advance(40.0 * DEFAULT_DT).unwrap();
    let hash = fnv1a(0xcbf2_9ce4_8422_2325, &transport.state().unwrap());
    assert_eq!(
        hash, SWEEP_TREES_400_FLOAT_BITS,
        "state hash {hash:#018x} with the freed buffers poisoned"
    );
}

#[test]
fn every_sweep_keeps_its_bits_with_its_freed_buffers_poisoned() {
    // Each bolus case of set 10, its perfusion solved, and its sweep in single and in double
    // built and stepped 40 times, with every buffer of the engine set to all ones when it is
    // dropped (`poison_freed_buffers`) and without: the same bits, so no kernel of the perfusion,
    // the build of the flows or the sweep reads a buffer after its free, in the trees mode or the
    // beads mode. The test takes the device alone, so that no other test's poison reaches its
    // plain runs (with VOXSTRATA_POISON_FREED=1 both are poisoned: the pins check those).
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let hashes = |case: &Case| {
        let perfused = Perfused::on(&dev, case);
        [Precision::Single, Precision::Double].map(|precision| {
            let mut transport = perfused.gpu(&dev, precision, DEFAULT_DT);
            transport.advance(40.0 * DEFAULT_DT).unwrap();
            fnv1a(0xcbf2_9ce4_8422_2325, &transport.state().unwrap())
        })
    };
    for case in cases() {
        let plain = hashes(&case);
        let poisoned = {
            let _poisoned = voxel::testing::poison_freed_buffers();
            hashes(&case)
        };
        eprintln!(
            "{}: state hashes {plain:#018x?} in single and double",
            case.name()
        );
        assert_eq!(
            poisoned,
            plain,
            "{}: the state hashes with the freed buffers poisoned",
            case.name()
        );
    }
}

/// A transport with volume sources: its problem, its perfusion with the source, its field and
/// options, its step and its state at time 0 (the field's initial value where `None`).
struct Sourced {
    /// The case.
    name: String,
    /// The problem.
    problem: PerfusionProblem,
    /// Its perfusion, in double, with its volume source.
    flow: PerfusionSolution,
    /// The field.
    field: FieldSpec,
    /// The options.
    options: VoxelOptions,
    /// The step in s.
    dt: f64,
    /// The state at time 0, or `None` for the field's initial value.
    initial: Option<Vec<f64>>,
    /// Whether the flows carry the source, so that the continuity amount is rounding.
    carried: bool,
}

impl Sourced {
    /// The cases of the sources: a diffusing channel of 20 voxels ([`source_channel`]) whose
    /// flows carry a secretion or a sink of 2 % of a voxel's volume per s, from a random state at
    /// a step of 1 s, and the secretion's channel with the source on its even voxels alone (the
    /// voxels' bits, which the flows do not follow); and set 10 trees at 1000 um with the bolus,
    /// perfused on `dev`, with a uniform sink of 1e-9 of the tissue's volume per s on its
    /// unchanged flows (so its continuity residual carries the sink), at the default step.
    fn cases(dev: &CudaDevice) -> Vec<Sourced> {
        let even: Arc<[u64]> = Arc::new([0x5555_5555_5555_5555]);
        let channels = [(0.02, None), (-0.02, None), (0.02, Some(even))];
        let mut cases: Vec<Sourced> = (channels.into_iter())
            .map(|(rate, voxels)| {
                let (problem, mut flow) = source_channel(20, 1e6, rate);
                let cells = problem.grid.len() - 2;
                let carried = voxels.is_none();
                let name = if carried {
                    format!("a channel with the source {rate} per s")
                } else {
                    format!("a channel with the source {rate} per s on its even voxels")
                };
                flow.volume_source = Some(VolumeSource {
                    rate_per_s: rate,
                    voxels,
                });
                Sourced {
                    name,
                    problem,
                    flow,
                    field: channel_field(300.0),
                    options: VoxelOptions::default(),
                    dt: 1.0,
                    initial: Some(random_state(cells, 13)),
                    carried,
                }
            })
            .collect();
        let case = Case::named("set10_trees_1000um_bolus");
        let perfused = Perfused::on(dev, &case);
        cases.push(Sourced {
            name: format!("{} with the sink -1e-9 per s", case.name()),
            problem: perfused.problem,
            flow: PerfusionSolution {
                volume_source: Some(VolumeSource {
                    rate_per_s: -1e-9,
                    voxels: None,
                }),
                ..perfused.flow
            },
            field: perfused.field,
            options: perfused.options,
            dt: DEFAULT_DT,
            initial: None,
            carried: false,
        });
        cases
    }

    /// The case's sweep on the CPU's [`THREADS`] threads, at its state at time 0.
    fn cpu(&self) -> Transport {
        let plan = on_threads(THREADS, || {
            TransportPlan::new(&self.problem, &self.flow, &self.field, &self.options)
                .unwrap()
                .with_step(self.dt)
                .unwrap()
        });
        self.started(Transport::new(plan, THREADS).unwrap())
    }

    /// The case's sweep on `dev` in `precision`, at its state at time 0.
    fn gpu(&self, dev: &CudaDevice, precision: Precision) -> Transport {
        let transport = on_threads(THREADS, || {
            on_cuda(
                &self.problem,
                &self.flow,
                &self.field,
                &self.options,
                self.dt,
                dev,
                precision,
            )
        });
        self.started(transport)
    }

    /// `transport` at the case's state at time 0.
    fn started(&self, mut transport: Transport) -> Transport {
        if let Some(initial) = &self.initial {
            transport.set_state(initial).unwrap();
        }
        transport
    }
}

/// What `transport` gives after 40 steps from its state at time 0 ([`Snapshot`]), its balance
/// since then.
fn forty_steps(mut transport: Transport) -> Snapshot {
    let start = transport.amounts().unwrap();
    let start = start.tissue + start.lumen;
    transport.advance(40.0 * transport.dt()).unwrap();
    assert_eq!(transport.steps(), 40);
    let amounts = transport.amounts().unwrap();
    let totals = transport.boundary().unwrap();
    let mut sums = vec![amounts.tissue, amounts.lumen];
    sums.extend(totals.inflow.iter().chain(&totals.outflow));
    sums.push(totals.continuity);
    Snapshot {
        state: transport.state().unwrap(),
        sums,
        balance: balance(&transport, start),
    }
}

#[test]
fn gpu_double_sweep_with_sources_equals_the_cpu_bit_for_bit() {
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    for case in Sourced::cases(&dev) {
        let name = &case.name;
        let cpu = forty_steps(case.cpu());
        let gpu = forty_steps(case.gpu(&dev, Precision::Double));
        let differing = (gpu.state.iter().zip(&cpu.state))
            .filter(|(g, c)| g.to_bits() != c.to_bits())
            .count();
        eprintln!(
            "{name}: {differing} of {} concentrations differ, the continuity {:e} against {:e}",
            cpu.state.len(),
            gpu.sums[gpu.sums.len() - 1],
            cpu.sums[cpu.sums.len() - 1]
        );
        assert_eq!(
            differing,
            0,
            "{name}: {differing} of {} concentrations differ, by up to {:e} of the highest",
            cpu.state.len(),
            max_relative_difference(&gpu.state, &cpu.state)
        );
        assert_eq!(
            bits(&gpu.sums),
            bits(&cpu.sums),
            "{name}: the amounts, boundaries and continuity {:?} against {:?}",
            gpu.sums,
            cpu.sums
        );
    }
}

#[test]
fn gpu_single_sweep_with_sources_balances_exactly() {
    // The fixed-point balance is 0 after every step from the state at time 0 with the sources:
    // a source carries no agent, and the continuity amount books what the flows do not carry.
    // In mM um^3 the balance closes to the rounding of the conversion; where the flows carry the
    // source (the channels with it on every voxel) the continuity amount is the rounding of the
    // flows to `float`, where they do not (on the even voxels, set 10) it books the source.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    for case in Sourced::cases(&dev) {
        let name = &case.name;
        let mut transport = case.gpu(&dev, Precision::Single);
        let start = transport.amounts().unwrap();
        let start = start.tissue + start.lumen;
        assert_eq!(transport.fixed_balance().unwrap(), Some(0), "{name} at 0 s");
        for k in 1..=40 {
            transport.advance(f64::from(k) * transport.dt()).unwrap();
            let fixed = transport.fixed_balance().unwrap();
            assert_eq!(fixed, Some(0), "{name} after step {k}");
        }
        let residual = balance(&transport, start);
        let totals = transport.boundary().unwrap();
        let inflow: f64 = totals.inflow.iter().sum();
        let continuity = totals.continuity / (start + inflow);
        eprintln!(
            "{name}, 40 steps in single: fixed-point balance 0, balance {residual:.2e}, \
             continuity {continuity:.2e}"
        );
        assert!(residual.abs() <= 1e-12, "{name}: the balance {residual:e}");
        if case.carried {
            assert!(
                continuity.abs() <= 1e-6,
                "{name}: the flows carry the source, the continuity {continuity:e}"
            );
        }
    }
}

#[test]
fn a_sink_its_in_flow_cannot_carry_is_refused_on_the_device_as_on_the_cpu() {
    // A channel of 5 voxels whose flows of 1e4 um^3/s carry no source, with a sink of 0.2 of a
    // voxel's volume per s (2e5 um^3/s) on its voxels 2 and 4: at 1 s their `S + dt q_out` is
    // 1.5e5 + 1e4 - 2e5 um^3, below 0, and the voxel 2 is the first; at 0.5 s it is 5.5e4.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let (problem, mut flow) = source_channel(5, 1e4, 0.0);
    flow.volume_source = Some(VolumeSource {
        rate_per_s: -0.2,
        voxels: Some(Arc::new([0b1_0100])),
    });
    let field = channel_field(300.0);
    let options = VoxelOptions::default();
    let plan = TransportPlan::new(&problem, &flow, &field, &options).unwrap();
    let cpu = plan.clone().with_step(1.0).unwrap_err().to_string();
    eprintln!("the CPU: {cpu}");
    assert!(
        cpu.contains(
            "the cell of voxel [2, 0, 0]: its in-flow 10000 um^3/s cannot carry its sink -200000 \
             um^3/s at the step 1 s"
        ),
        "{cpu}"
    );
    assert!(plan.with_step(0.5).is_ok());
    for precision in [Precision::Double, Precision::Single] {
        let perfusion = DevicePerfusion::upload(&problem, &flow, &dev)
            .unwrap()
            .with_precision(precision);
        let flows = DeviceFlows::build(&problem, perfusion, &dev, VoxelWellLinks::Table).unwrap();
        let on = |dt: f64| Transport::on_device(&flows, &problem, &field, &options, dt, precision);
        // The step of 0.5 s is taken; a longer one on the same flows is checked again.
        let mut transport = on(0.5).unwrap();
        transport.advance(2.0).unwrap();
        let state = transport.state().unwrap();
        assert!(
            state.iter().all(|u| u.is_finite()),
            "{precision:?}: {state:?}"
        );
        let gpu = on(1.0).unwrap_err().to_string();
        eprintln!("the device in {precision:?}: {gpu}");
        assert_eq!(gpu, cpu, "{precision:?}");
    }
}

#[test]
fn a_grid_of_more_than_2_to_the_21_voxels_along_an_axis_is_refused() {
    // A channel of 2^21 + 2 voxels along x: an index along x past 21 bits, which the Morton key
    // ordering each wavefront does not hold. The CPU's plan and the build of the flows on the
    // device refuse it naming the voxels along the axis and the limit, where a key masked to 21
    // bits would give two voxels one key.
    let (problem, flow) = source_channel(1 << 21, 1e4, 0.0);
    assert_eq!(problem.grid.dims, [(1 << 21) + 2, 1, 1]);
    let field = channel_field(300.0);
    let refused = |error: VoxelError| {
        let message = error.to_string();
        assert!(
            message.contains("2097154 voxels along an axis, more than the 2097152")
                && message.contains("Morton key"),
            "{message}"
        );
    };
    match TransportPlan::new(&problem, &flow, &field, &VoxelOptions::default()) {
        Ok(_) => panic!("the CPU's plan took the channel"),
        Err(error) => refused(error),
    }
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let perfusion = DevicePerfusion::upload(&problem, &flow, &dev).unwrap();
    match DeviceFlows::build(&problem, perfusion, &dev, VoxelWellLinks::Table) {
        Ok(_) => panic!("the flows on the device took the channel"),
        Err(error) => refused(error),
    }
}

#[test]
fn the_flows_hold_the_cpu_source_by_its_bits() {
    // A channel of 100 voxels (two words of bits) whose flows carry a secretion of 2 % of a
    // voxel's volume per s, the source on its even voxels: the flows on the device find the CPU
    // plan's source and hold its continuity (to the bit in double, as rounded to `float` in
    // single), and they hold the source's bits more than without a source, 16 bytes.
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let (problem, mut flow) = source_channel(100, 1e6, 0.02);
    flow.volume_source = Some(VolumeSource {
        rate_per_s: 0.02,
        voxels: Some(Arc::new([0x5555_5555_5555_5555; 2])),
    });
    let none = PerfusionSolution {
        volume_source: None,
        ..flow.clone()
    };
    let field = channel_field(300.0);
    let plan = TransportPlan::new(&problem, &flow, &field, &VoxelOptions::default()).unwrap();
    let built = |flow: &PerfusionSolution, precision: Precision| {
        let before = dev.live_bytes();
        let perfusion = DevicePerfusion::upload(&problem, flow, &dev)
            .unwrap()
            .with_precision(precision);
        let flows = DeviceFlows::build(&problem, perfusion, &dev, VoxelWellLinks::Table).unwrap();
        (dev.live_bytes() - before, flows)
    };
    for precision in [Precision::Double, Precision::Single] {
        let (without, flows) = built(&none, precision);
        assert!(flows.view().unwrap().source.is_empty());
        drop(flows);
        let (with, flows) = built(&flow, precision);
        eprintln!("{precision:?}: the flows hold {without} bytes without a source, {with} with it");
        assert_eq!(with - without, 16, "{precision:?}: the source's bytes");
        let view = flows.view().unwrap();
        let held = |values: &[f64]| -> Vec<u64> {
            (values.iter())
                .map(|&x| match precision {
                    Precision::Double => x.to_bits(),
                    Precision::Single => f64::from(x as f32).to_bits(),
                })
                .collect()
        };
        assert_eq!(
            bits(&view.source),
            held(plan.source()),
            "{precision:?}: the source"
        );
        if precision == Precision::Double {
            assert_eq!(
                bits(&view.continuity),
                bits(plan.continuity()),
                "the continuity"
            );
        }
    }
}

#[test]
fn a_device_volume_source_whose_bits_do_not_cover_the_voxels_is_refused() {
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    // 70 voxels need two words of bits.
    let (problem, mut flow) = source_channel(68, 1e4, 4.8e-6);
    flow.volume_source = Some(VolumeSource {
        rate_per_s: 4.8e-6,
        voxels: Some(Arc::new([u64::MAX])),
    });
    let perfusion = DevicePerfusion::upload(&problem, &flow, &dev).unwrap();
    let error = DeviceFlows::build(&problem, perfusion, &dev, VoxelWellLinks::Table).unwrap_err();
    assert!(
        error.to_string().contains(
            "has bits for 64 voxels in its words of 64, the problem's 70 voxels need 2 words"
        ),
        "{error}"
    );
}

#[test]
fn the_counted_sweep_bytes_include_the_source() {
    // A plan of 2^24 voxels and cells, whose source's bits (a word per 64 voxels, 2 MiB) fill a
    // whole granule of the pool: with a source the flows and the sweep count its bits, in either
    // precision.
    let (problem, _) = source_channel(3, 1e4, 0.0);
    let without = PlanSizes {
        voxels: 1 << 24,
        cells: 1 << 24,
        ..PlanSizes::of(&problem)
    };
    assert!(!without.source, "a problem without a source of its own");
    let with = PlanSizes {
        source: true,
        ..without
    };
    for precision in [Precision::Single, Precision::Double] {
        let room = FlowCounts::room(&without);
        let flows = flows_bytes(&with, &room, precision) - flows_bytes(&without, &room, precision);
        let sweep = |sizes: &PlanSizes| sweep_bytes(sizes, 100, Diffusing::Jacobi, precision);
        let sweep = sweep(&with) - sweep(&without);
        eprintln!(
            "{precision:?}: the source adds {flows} bytes to the flows, {sweep} to the sweep"
        );
        assert_eq!(flows, 8 << 18, "{precision:?}: the flows");
        assert_eq!(sweep, 8 << 18, "{precision:?}: the sweep");
    }
}

#[test]
fn the_output_holds_no_level_0_of_the_grid() {
    // The output's images on the device of a plan of set 1000 trees at 100 um (1000 x 1000 x 200
    // voxels) and of one ten times as large: two chunks of 256 blocks of 16^3 voxels of level 0
    // and their records, 9.6 MB whatever the grid, no `float` per voxel of an image's level 0
    // (800 MB at 100 um).
    let (problem, _) = source_channel(3, 1e4, 0.0);
    for dims in [[1000, 1000, 200], [2000, 2000, 500]] {
        let sizes = PlanSizes {
            voxels: dims.iter().product::<usize>() as u64,
            dims,
            ..PlanSizes::of(&problem)
        };
        let bytes: u64 = output_buffers(&sizes).iter().sum();
        assert_eq!(bytes, 2 * 256 * (4096 + 590) * 4, "{dims:?}");
        assert!(
            output_bytes(&sizes) <= 32 << 20,
            "{dims:?}: one step of the pool"
        );
    }
}

#[test]
fn the_table_is_read_where_it_fits_with_a_tenth_free_and_the_bins_walked_where_not() {
    // A plan of 2^24 voxels, every one a cell, with four well links per voxel, in single
    // precision: walking the bins takes fewer bytes than the compact table. A run's early check
    // counts both and chooses: on a card of 24 GiB it reads the table where its free memory holds
    // the table's need and a tenth of the card, and one byte less it walks the bins, down to the
    // bins' need, one byte below which it refuses the run, naming the bins' need. Where the table
    // takes less than the bins, it reads the table wherever the table fits, a tenth free or not.
    // With 2^24 wells, which no table holds, it walks the bins whatever the free memory.
    let (problem, _) = source_channel(3, 1e4, 0.0);
    let voxels = 1u64 << 24;
    let many = PlanSizes {
        voxels,
        dims: [256, 256, 256],
        cells: voxels,
        boundary_faces: voxels,
        well_links: 4 * voxels,
        wells: voxel::wells::WellSizes {
            wells: 1,
            rows: 1,
            segments: 1,
            samples: 1,
            bins: 1,
            binned: 1,
            links: 4 * voxels,
        },
        source: false,
        ..PlanSizes::of(&problem)
    };
    let single = Precision::Single;
    let card = 24u64 << 30;
    let headroom = card / 10;
    let fit = |sizes: &PlanSizes, free: u64| {
        let blood = PhaseNeed {
            sizes: *sizes,
            solve: 0,
            fields: &[FieldNeed {
                id: "ged",
                diffusing: Diffusing::Jacobi,
            }],
        };
        ensure_run_fits(&blood, None, None, None, single, free, card)
    };
    let need = |sizes: &PlanSizes, table: bool| {
        early_need(sizes, &[Diffusing::Jacobi], None, None, single, table)
    };
    let (table, bins) = (need(&many, true), need(&many, false));
    let per_voxel = |bytes: u64| bytes as f64 / voxels as f64;
    eprintln!(
        "four links per voxel: the table {:.2}, the bins {:.2} bytes per voxel",
        per_voxel(table),
        per_voxel(bins)
    );
    assert!(bins < table && table + headroom > bins + 1);
    assert_eq!(
        fit(&many, table + headroom).unwrap(),
        VoxelWellLinks::Table,
        "the table with a tenth free"
    );
    assert_eq!(
        fit(&many, table + headroom - 1).unwrap(),
        VoxelWellLinks::Bins,
        "the bins a byte short of it"
    );
    assert_eq!(
        fit(&many, bins).unwrap(),
        VoxelWellLinks::Bins,
        "the bins in their need"
    );
    let refused = fit(&many, bins - 1);
    let Err(VoxelError::Memory { needed, .. }) = refused else {
        panic!("{refused:?}");
    };
    assert_eq!(needed, bins, "the bins' need refused");

    // Few links and bins listing many balls: the table takes less than the bins, and a card
    // that holds the table but not a tenth beside it reads the table, not refused for the bins.
    let few = PlanSizes {
        well_links: voxels / 16,
        wells: voxel::wells::WellSizes {
            binned: 4 * voxels,
            links: voxels / 16,
            ..many.wells
        },
        ..many
    };
    let (table, bins) = (need(&few, true), need(&few, false));
    assert!(table < bins, "the table {table} against the bins {bins}");
    assert_eq!(
        fit(&few, table).unwrap(),
        VoxelWellLinks::Table,
        "the table in its need, the bins past it"
    );

    let past = PlanSizes {
        wells: voxel::wells::WellSizes {
            wells: 1 << 24,
            ..many.wells
        },
        ..many
    };
    assert_eq!(need(&past, true), need(&past, false), "no table counted");
    assert_eq!(
        fit(&past, card).unwrap(),
        VoxelWellLinks::Bins,
        "2^24 wells on a free card"
    );
}

#[test]
fn the_sweep_reads_back_the_state_in_voxel_order() {
    // The device holds the cells in the order of the wavefronts: set 10 trees at 1000 um in
    // double precision, a random state written and read back is the same bits, cell for cell,
    // and so are its tissue cells per voxel (NaN where a voxel is no cell) and its nodes in f32.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let perfused = Perfused::on(&dev, &Case::named("set10_trees_1000um_bolus"));
    let mut transport = perfused.gpu(&dev, Precision::Double, DEFAULT_DT);
    let p = &perfused;
    let plan = TransportPlan::new(&p.problem, &p.flow, &p.field, &p.options).unwrap();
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

#[test]
fn the_staged_neighbours_stay_within_their_scratch_on_a_small_plan() {
    // A channel of 20 voxels between two beads has far fewer cells than STAGE_CELLS, and its
    // every wavefront but the first is staged, with its held links: the kernels write and read
    // the staged neighbours within the scratch the host allocates for its cells, a guard past it
    // untouched, in both precisions.
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let _guard = testing::guard_the_stage();
    let (problem, flow) = source_channel(20, 1e6, 0.0);
    for precision in [Precision::Double, Precision::Single] {
        let options = VoxelOptions::default();
        let field = channel_field(300.0);
        let mut transport = on_cuda(&problem, &flow, &field, &options, 1.0, &dev, precision);
        transport.advance(10.0).unwrap();
        assert_eq!(transport.steps(), 10);
        if let Err(e) = transport.state() {
            panic!("{precision:?}: {e}");
        }
    }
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

/// The free memory of `dev` before the flows and a transport of `perfused` in single precision
/// are built, after they were built and stepped once and after they were dropped.
fn free_around(dev: &CudaDevice, perfused: &Perfused) -> [u64; 3] {
    let before = free_trimmed(dev);
    let mut transport = perfused.gpu(dev, Precision::Single, DEFAULT_DT);
    transport.advance(DEFAULT_DT).unwrap();
    let held = free_now(dev);
    drop(transport);
    [before, held, free_now(dev)]
}

#[test]
fn a_dropped_gpu_sweep_gives_back_its_device_memory() {
    // Two flows and transports of set 10 beads at 200 um built and dropped one after the other:
    // the free memory after the second is within 1 % of the free memory before the first (the
    // modules, compiled once per process, stay). The test runs alone (.config/nextest.toml, and
    // `device_alone` among the tests of a process).
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let (spec, perfusion_spec, field, raw) = set_10("beads", 200.0);
    let perfused = on_threads(THREADS, || {
        let problem = PerfusionProblem::assemble(&spec, &perfusion_spec, &raw).unwrap();
        let device = Device::Cuda(dev.clone());
        let flow = perfusion::solve(&problem, &device, Precision::Single, PERFUSION_RTOL).unwrap();
        let options = Case::named("set10_beads_400um_bolus").options();
        Perfused {
            problem,
            flow,
            field,
            options,
        }
    });
    let first = free_around(&dev, &perfused);
    let second = free_around(&dev, &perfused);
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
/// separated, from `VOXSTRATA_TIMINGS_CASES`, set 10 trees at 200 um by default.
fn timing_cases() -> Vec<(String, f64)> {
    let cases = std::env::var("VOXSTRATA_TIMINGS_CASES").unwrap_or_else(|_| "trees:200".into());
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
    // VOXSTRATA_TIMINGS_STEPS steps (20) after one that warms, their mean and median.
    // VOXSTRATA_TIMINGS_CASES (`beads:100` or a study's `path.study.json:100`, say) runs other
    // cases (set 10's perfusion on the CPU's 32 threads below 200 um, on CUDA from 200 um; a
    // study's on CUDA). VOXSTRATA_TIMINGS_LINKS `bins` walks the balls' bins for the well links,
    // else they are read from their compact table.
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let steps: u32 = std::env::var("VOXSTRATA_TIMINGS_STEPS").map_or(20, |s| s.parse().unwrap());
    let links = match std::env::var("VOXSTRATA_TIMINGS_LINKS").as_deref() {
        Ok("bins") => VoxelWellLinks::Bins,
        _ => VoxelWellLinks::Table,
    };
    for (mode, voxel_um) in timing_cases() {
        let start = Instant::now();
        let (spec, perfusion_spec, field, raw, options) = timing_case(&mode, voxel_um);
        let (problem, perfusion) = on_threads(32, || {
            let problem = PerfusionProblem::assemble(&spec, &perfusion_spec, &raw).unwrap();
            let perfusion = if voxel_um < 200.0 && !mode.ends_with(".json") {
                let device = Device::Cpu { threads: 32 };
                let flow =
                    perfusion::solve(&problem, &device, Precision::Single, PERFUSION_RTOL).unwrap();
                DevicePerfusion::upload(&problem, &flow, &dev)
                    .unwrap()
                    .with_precision(Precision::Single)
            } else {
                perfusion::solve_on_device(&problem, &dev, Precision::Single, PERFUSION_RTOL)
                    .unwrap()
                    .1
            };
            (problem, perfusion)
        });
        let setup = start.elapsed().as_secs_f64();
        let built = Instant::now();
        let flows =
            on_threads(32, || DeviceFlows::build(&problem, perfusion, &dev, links)).unwrap();
        let plan = built.elapsed().as_secs_f64();
        let (cells, depth, way) = (flows.cells(), flows.depth(), flows.well_links());
        // With the trees apart the cells whose sums the passes before the tissue's parts hold at
        // once (a 16th of the tissue's cells reading the table, a 256th walking the bins, or its
        // largest front: `SUMMED_PARTS`).
        let (summed, flows_apart) = (flows.counts().summed, flows.apart());
        let mut transport = Transport::on_device(
            &flows,
            &problem,
            &field,
            &options,
            DEFAULT_DT,
            Precision::Single,
        )
        .unwrap();
        drop(flows);
        let build = built.elapsed().as_secs_f64();
        transport.advance(DEFAULT_DT).unwrap();
        let (mut launches, mut total, mut times) = (0.0, 0.0, Vec::new());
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
            times.push(begun.elapsed().as_secs_f64());
            total += times[times.len() - 1];
        }
        times.sort_by(f64::total_cmp);
        let median = (times[(times.len() - 1) / 2] + times[times.len() / 2]) / 2.0;
        let n = f64::from(steps);
        // The grid's span, the voxels along x, y and z together, against which the early check
        // bounds the depth (`EARLY_DEPTH_PER_SPAN`).
        let span: usize = problem.grid.dims.iter().sum();
        eprintln!(
            "{mode} at {voxel_um} um: {cells} cells, D {depth} ({:.2} spans of {span} voxels), \
             links {way:?}, apart {:?}, summed {summed}, setup {setup:.1} s, \
             the build of the flows {plan:.2} s, the plan phase with the transport {build:.2} s, \
             graph {:.1} MB; a step {:.2} ms ({:.3} us per wavefront; the median {:.2} ms), its \
             launch {:.3} ms; 1200 steps {:.1} s",
            depth as f64 / span as f64,
            flows_apart,
            transport.graph_memory().unwrap() as f64 / 1e6,
            1e3 * total / n,
            1e6 * total / n / depth as f64,
            1e3 * median,
            1e3 * launches / n,
            1200.0 * total / n
        );
    }
}

#[test]
#[ignore = "a benchmark of minutes, for the report"]
fn gpu_output_timings_on_set_10() {
    // The output phase of the cases of `gpu_sweep_timings_on_set_10` (set 10 trees at 200 um by
    // default) in single precision on CUDA: VOXSTRATA_TIMINGS_STEPS rounds (20) after a step that
    // warms, each a step alone and a step after an output's levels from level 0, both waited
    // for, then the levels read on 8 threads. The medians of the step alone, of the step after
    // the output (the levels made on the engine's stream before it), of their difference per
    // round (what the output costs the steps) and of the read (from the call making the levels
    // to the levels on the host). Set 10's perfusion on the CPU's 32 threads below 200 um, on
    // CUDA from 200 um, a study's on CUDA, as `gpu_sweep_timings_on_set_10`.
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let rounds: u32 = std::env::var("VOXSTRATA_TIMINGS_STEPS").map_or(20, |s| s.parse().unwrap());
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        1e3 * v[v.len() / 2]
    };
    for (mode, voxel_um) in timing_cases() {
        let (spec, perfusion_spec, field, raw, options) = timing_case(&mode, voxel_um);
        let (problem, perfusion) = on_threads(32, || {
            let problem = PerfusionProblem::assemble(&spec, &perfusion_spec, &raw).unwrap();
            let perfusion = if voxel_um < 200.0 && !mode.ends_with(".json") {
                let device = Device::Cpu { threads: 32 };
                let flow =
                    perfusion::solve(&problem, &device, Precision::Single, PERFUSION_RTOL).unwrap();
                DevicePerfusion::upload(&problem, &flow, &dev)
                    .unwrap()
                    .with_precision(Precision::Single)
            } else {
                perfusion::solve_on_device(&problem, &dev, Precision::Single, PERFUSION_RTOL)
                    .unwrap()
                    .1
            };
            (problem, perfusion)
        });
        let flows = on_threads(32, || {
            DeviceFlows::build(&problem, perfusion, &dev, VoxelWellLinks::Table)
        })
        .unwrap();
        let mut transport = Transport::on_device(
            &flows,
            &problem,
            &field,
            &options,
            DEFAULT_DT,
            Precision::Single,
        )
        .unwrap();
        // A step to `t`, waited for.
        let step = |transport: &mut Transport, t: f64| {
            transport.advance_with(t, |_, _, wait| wait()).unwrap();
        };
        let mut t = DEFAULT_DT;
        step(&mut transport, t);
        let (mut alone, mut after, mut cost, mut read) = (vec![], vec![], vec![], vec![]);
        for _ in 0..rounds {
            t += DEFAULT_DT;
            let begun = Instant::now();
            step(&mut transport, t);
            let alone_s = begun.elapsed().as_secs_f64();
            t += DEFAULT_DT;
            let begun = Instant::now();
            let pending = transport.field_levels(0).unwrap();
            step(&mut transport, t);
            let with = begun.elapsed().as_secs_f64();
            let levels = on_threads(8, || pending.wait()).unwrap();
            read.push(begun.elapsed().as_secs_f64());
            assert!(!levels.is_empty());
            alone.push(alone_s);
            after.push(with);
            cost.push(with - alone_s);
        }
        eprintln!(
            "{mode} at {voxel_um} um, {} voxels: a step {:.2} ms, a step after an output {:.2} \
             ms, the output's cost to the steps {:.2} ms, its levels read {:.2} ms after the call",
            problem.grid.len(),
            median(alone),
            median(after),
            median(cost),
            median(read)
        );
    }
}

/// The amounts per region of `transport` of `case` at each second to `end` s, as an extract.
fn region_curve(
    mut transport: Transport,
    case: &Case,
    regions: &Regions,
    cells: &Cells,
    end: f64,
) -> Extract {
    let seconds = (end / CURVE_DT_S).round() as u32;
    let mut amounts = vec![Vec::new(); regions.names.len()];
    let mut times = Vec::new();
    for k in 0..=seconds {
        let t = f64::from(k) * CURVE_DT_S;
        transport.advance(t).unwrap();
        let state = transport.state().unwrap();
        for (r, a) in amounts
            .iter_mut()
            .zip(region_amounts(regions, cells, &state))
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
        transport.dt()
    );
    Extract {
        scheme: "implicit upwind sweep, backward Euler".into(),
        commit: String::new(),
        case: case.name(),
        device: "CUDA".into(),
        precision: "single".into(),
        dt_s: transport.dt(),
        levels: None,
        times,
        regions: regions.names.clone(),
        amounts,
    }
}

#[test]
#[ignore = "heavy: hu-gpu CUDA, a release build"]
fn the_default_step_at_100_um() {
    // Set 10 beads at 100 um with the bolus in single precision on CUDA, its perfusion on the
    // CPU's 32 threads (as the frozen extract's): the time error at the default step against the
    // sweep at a 16th of it to 60 s, and the agreement with the frozen explicit extract (300 s),
    // printed for the record (spec Amendment 2: measured, not gated). On hu-gpu:
    //
    //   CUDA_VISIBLE_DEVICES=<free> nice -n 10 taskset -c 0-31 cargo test -p voxel --release \
    //     --test sweep_cuda -- --ignored --exact the_default_step_at_100_um --nocapture
    //
    // A debug build skips it: some 16 minutes in release, it passes the slow timeout many times
    // in debug (`--run-ignored all` of the suite).
    if cfg!(debug_assertions) {
        eprintln!("SKIP: the default step at 100 um measures a release build");
        return;
    }
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let case = Case::PRODUCTION[0];
    assert!(case.bolus);
    let start = Instant::now();
    let (spec, perfusion_spec, field, raw) = set_10(case.mode, case.voxel_um);
    let (problem, flow) = on_threads(32, || {
        let problem = PerfusionProblem::assemble(&spec, &perfusion_spec, &raw).unwrap();
        let device = Device::Cpu { threads: 32 };
        let flow = perfusion::solve(&problem, &device, Precision::Double, PERFUSION_RTOL).unwrap();
        (problem, flow)
    });
    let regions = Regions::columns(&problem.grid, case.lumen());
    let cells = Cells::of_problem(&problem, voxel_field(&field, None).unwrap().porosity);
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
        let curve = region_curve(transport, &case, &regions, &cells, end);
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
fn the_sweep_takes_at_most_64_bytes_per_voxel_in_single() {
    // Set 10 trees at 200 um in single precision (2.5e7 voxels, 33 wells, 8.2e5 links), the
    // perfusion solved on the device, without and with a volume source (a secretion on every
    // other voxel, a `REAL` per cell), the well links found walking the bins, the way the limit
    // bounds: from the flows built through ten steps of a transport, the flows and the transport
    // (its buffers and its graph) take at most BYTES_PER_VOXEL_MAX bytes per voxel at their peak,
    // beside the run's output (its images, which the flows hold). Their estimate (`flows_bytes`
    // and `transport_bytes` at the step's launches) counts their buffers at
    // most 2 % above, and its graph's (`sweep_graph_bytes`, with its spare for another driver)
    // the graph's; the transport holds the bytes of its buffers counted.
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    // in a process of its own, this one's other tests off the device meanwhile: a graph captured
    // before in a process hides the memory of the next
    if !voxel::testing::own_process("the_sweep_takes_at_most_64_bytes_per_voxel_in_single") {
        return;
    }
    let (spec, perfusion_spec, field, raw) = set_10("trees", 200.0);
    let options = Case::named("set10_trees_400um_bolus").options();
    let problem = on_threads(THREADS, || {
        PerfusionProblem::assemble(&spec, &perfusion_spec, &raw).unwrap()
    });
    let diffusing = diffusing_of(&field, spec.voxel_um, problem.grid.dims, DEFAULT_DT);
    // A second capture in the process takes the driver's memory the first graph gave back,
    // which the free memory does not show: the graphs are of the same launches, and the first's
    // memory counts for both.
    let mut first_graph = 0;
    for sourced in [false, true] {
        let perfusion = on_threads(THREADS, || perfused_on_device(&problem, &dev, sourced));
        let sizes = PlanSizes {
            source: sourced,
            ..PlanSizes::of(&problem)
        };
        let voxels = sizes.voxels as f64;
        let before = dev.live_bytes() - 32 * sizes.voxels;
        let flows = on_threads(THREADS, || {
            DeviceFlows::build(&problem, perfusion, &dev, VoxelWellLinks::Bins)
        })
        .unwrap();
        assert_eq!(flows.well_links(), Some(VoxelWellLinks::Bins));
        let counts = flows.counts();
        let output: u64 = output_buffers(&sizes).iter().sum();
        dev.reset_peak_bytes();
        let held = dev.live_bytes();
        let mut transport = Transport::on_device(
            &flows,
            &problem,
            &field,
            &options,
            DEFAULT_DT,
            Precision::Single,
        )
        .unwrap();
        let buffers: u64 = transport_buffers(&sizes, &counts, diffusing, Precision::Single)
            .iter()
            .sum();
        assert_eq!(
            dev.live_bytes() - held,
            buffers,
            "the bytes the transport holds and those of its buffers counted"
        );
        for k in 1..=10 {
            transport.advance(k as f64 * DEFAULT_DT).unwrap();
        }
        let graph = transport.graph_memory().unwrap().max(first_graph);
        assert!(graph > 0, "the graph's memory measured");
        first_graph = graph;
        let buffers = dev.peak_bytes() - before - output;
        let peak = buffers + graph;
        let (depth, launches) = (flows.depth() as u64, flows.launches());
        let estimate = flows_bytes(&sizes, &counts, Precision::Single)
            + transport_bytes(&sizes, &counts, launches, diffusing, Precision::Single);
        let graph_estimate = sweep_graph_bytes(launches);
        let buffers_estimate = estimate - graph_estimate;
        eprintln!(
            "set 10 trees at 200 um, source {sourced}: {} voxels, {} cells, {} well links \
             ({:?}), D {depth} in {launches} launches, {} cells summed at once: the flows and \
             the transport {peak} bytes at the peak with the graph's {graph} ({:.2} per voxel), \
             the output's {output} beside; the estimate \
             {estimate} ({:.2} per voxel), of the buffers {buffers_estimate} ({:.4} of theirs, \
             {buffers}), of the graph {graph_estimate}",
            sizes.voxels,
            sizes.cells,
            sizes.well_links,
            flows.well_links(),
            counts.summed,
            peak as f64 / voxels,
            estimate as f64 / voxels,
            buffers_estimate as f64 / buffers as f64,
        );
        // Three steps of the free memory below the limit (a GRANULE each, 0.084 bytes per voxel
        // here): a driver's page more, or a few more nodes of the graph, fails no run.
        assert!(
            peak + 3 * GRANULE <= BYTES_PER_VOXEL_MAX * sizes.voxels,
            "{:.2} bytes per voxel at the peak, less than three steps of the free memory below \
             the limit",
            peak as f64 / voxels
        );
        // The estimate at the step's launches, what the transport checks, is not held to the
        // limit: walking the bins, the voxels' pressures as pairs of floats (8 bytes per voxel) in
        // place of the stored links' starts (4 per slot) put it at 64.26 bytes per voxel on set 10
        // trees at 200 um (the buffers' 1.3 % above theirs, the graph's 52.4 MB for 5950 launches
        // against 41.9 measured), against the 63.04 measured, at eaac8e73.
        assert!(
            buffers_estimate >= buffers && buffers_estimate as f64 <= 1.02 * buffers as f64,
            "the buffers' estimate {buffers_estimate} against their peak {buffers}"
        );
        assert!(
            graph_estimate >= graph,
            "the graph's estimate {graph_estimate} below its {graph}"
        );
        // The run's early check of the bins' way, before the depth is known, holds what the
        // transport's own check asks with the build's counts and depth.
        assert!(
            depth <= early_depth(&sizes) && launches <= early_depth(&sizes),
            "the depth {depth} or the launches {launches} above the early depth"
        );
        let bins = FlowCounts::room_with(&sizes, false);
        assert!(!bins.table_links);
        let early = flows_bytes(&sizes, &bins, Precision::Single)
            + transport_bytes(
                &sizes,
                &bins,
                early_depth(&sizes),
                diffusing,
                Precision::Single,
            );
        assert!(
            early >= estimate,
            "the early check's {early} below the transport's {estimate}"
        );
        drop((transport, flows));
        assert_eq!(
            dev.live_bytes(),
            before,
            "the flows and the transport freed all"
        );
    }
}

#[test]
#[ignore = "heavy: a study named by VOXSTRATA_SWEEP_STUDY"]
fn the_sweep_of_a_study_fits_its_estimate() {
    // The estimate of the sweep of the study VOXSTRATA_SWEEP_STUDY (its scene's voxels at
    // VOXSTRATA_SWEEP_UM um where given) in single precision, from its problem's sizes alone (no
    // perfusion, no order: the graph at VOXSTRATA_SWEEP_DEPTH launches, 0 by default), with the
    // well links read from their compact table and found walking the bins (the run's choice on
    // the card, `ensure_run_fits`, and the leaner, which BYTES_PER_VOXEL_MAX bounds), and of the
    // build of its flows on the device at its peak: the bytes per voxel and what is left of 24 GB
    // with the output (the design: at most BYTES_PER_VOXEL_MAX per voxel for the leaner sweep with
    // the output's images and for its build, and 10 % of the card free for set 1000 trees at 100
    // um).
    let Ok(path) = std::env::var("VOXSTRATA_SWEEP_STUDY") else {
        eprintln!("SKIP: VOXSTRATA_SWEEP_STUDY is not set");
        return;
    };
    let study = contracts::Study::load(&path).unwrap();
    let scene = contracts::Scene::load(&study.scene).unwrap();
    let contracts::MeshSource::Voxels(mut spec) = scene.mesh else {
        panic!("not a voxels scene");
    };
    if let Ok(um) = std::env::var("VOXSTRATA_SWEEP_UM") {
        spec.voxel_um = um.parse().unwrap();
    }
    let depth: u64 = std::env::var("VOXSTRATA_SWEEP_DEPTH").map_or(0, |d| d.parse().unwrap());
    let raw = vessels::VesselTrees::load(&spec.path).unwrap();
    let single = Precision::Single;
    let (sizes, solve) = on_threads(32, || {
        let problem = PerfusionProblem::assemble(&spec, &study.perfusion.unwrap(), &raw).unwrap();
        (
            PlanSizes::of(&problem),
            solve_bytes(&problem, false, single).unwrap(),
        )
    });
    let diffusing = diffusing_of(&study.fields[0], spec.voxel_um, sizes.dims, study.time.dt);
    // An RTX 4090's memory, 24564 MiB.
    let card = 24564u64 << 20;
    let need = |table: bool| {
        let room = FlowCounts::room_with(&sizes, table);
        let sweep = flows_bytes(&sizes, &room, single)
            + transport_bytes(&sizes, &room, depth, diffusing, single);
        (sweep, plan_build_bytes(&sizes, &room, single))
    };
    let per_voxel = |bytes: u64| bytes as f64 / sizes.voxels as f64;
    let ((with, build_with), (without, build_without)) = (need(true), need(false));
    let tabled = can_table_well_links(&sizes);
    assert_eq!(
        sweep_bytes(&sizes, depth, diffusing, single),
        if tabled { with } else { without }
    );
    let output = output_bytes(&sizes);
    // The run's choice on the whole card free (`ensure_run_fits`, a field's transport after the
    // solve), and the leaner way, which the limit bounds.
    let blood = PhaseNeed {
        sizes,
        solve,
        fields: &[FieldNeed {
            id: "field",
            diffusing,
        }],
    };
    let choice = ensure_run_fits(&blood, None, None, None, single, card, card);
    let table = choice
        .as_ref()
        .is_ok_and(|&way| way == VoxelWellLinks::Table);
    let (bytes, build) = if tabled && with <= without {
        (with, build_with)
    } else {
        (without, build_without)
    };
    let free = 1.0 - (bytes + output) as f64 / card as f64;
    let build_free = 1.0 - build as f64 / card as f64;
    eprintln!(
        "{path} at {} um: {} voxels, {} cells, {} wells, {} well links ({:.2} per voxel), the \
         graph at {depth} launches: the sweep with the table {with} bytes ({:.2} per voxel, the \
         build {:.2}), with the bins {without} ({:.2} per voxel, the build {:.2}): {} on the \
         card; the leaner sweep {bytes} with its output {output} ({:.2} per voxel), {:.1} % of \
         24564 MiB free; its build {build} at its peak, {:.1} % free",
        spec.voxel_um,
        sizes.voxels,
        sizes.cells,
        sizes.wells.wells,
        sizes.well_links,
        per_voxel(sizes.well_links),
        per_voxel(with),
        per_voxel(build_with),
        per_voxel(without),
        per_voxel(build_without),
        match (sizes.wells.wells, &choice) {
            (0, _) => "no links".to_string(),
            (_, Ok(_)) if table => "the table".to_string(),
            (_, Ok(_)) => "the bins".to_string(),
            (_, Err(e)) => format!("no way ({e})"),
        },
        per_voxel(output),
        100.0 * free,
        100.0 * build_free
    );
    assert!(
        per_voxel(bytes + output) <= BYTES_PER_VOXEL_MAX as f64
            && per_voxel(build) <= BYTES_PER_VOXEL_MAX as f64
            && free >= 0.1
            && build_free >= 0.1,
        "{:.2} bytes per voxel with the output, the build {:.2}, {:.1} % free, {:.1} % free at \
         the build's peak",
        per_voxel(bytes + output),
        per_voxel(build),
        100.0 * free,
        100.0 * build_free
    );
}

/// The time of a step of `transport` in ms, the mean of `steps` steps of its step after one that
/// warms, each waited for, and its diffusion's tally; `None` where a step's diffusion does not
/// converge (Jacobi far above its crossover).
fn timed_steps(transport: &mut Transport, steps: u32) -> Option<(f64, DiffusionTally)> {
    let dt = transport.dt();
    let converged = |result: Result<(), VoxelError>| match result {
        Err(VoxelError::Diffusion { .. }) => None,
        Err(other) => panic!("{other}"),
        Ok(()) => Some(()),
    };
    converged(transport.advance(dt))?;
    let begun = Instant::now();
    for k in 0..steps {
        let t = f64::from(k + 2) * dt;
        converged(transport.advance_with(t, |_, _, wait| wait()))?;
    }
    let ms = 1e3 * begun.elapsed().as_secs_f64() / f64::from(steps);
    let tally = transport.diffusion().unwrap().expect("the field diffuses");
    Some((ms, tally))
}

/// A row of the table of `measure_the_device_preconditioners_cost_by_kappa`: the case, the
/// precision, the diffusion number, and the time of a step and the mean iterations with Jacobi
/// and with the V-cycle (`-` where it does not converge), `make` building the transport at its
/// start. Asserts that the V-cycle converges, and Jacobi where the diffusion number takes it
/// ([`voxel::transport::KAPPA_VCYCLE`]).
fn preconditioners_row(name: &str, precision: Precision, make: impl Fn() -> Transport) {
    let steps: u32 = std::env::var("VOXSTRATA_TIMINGS_STEPS").map_or(10, |s| s.parse().unwrap());
    let timed = |preconditioner| {
        let _forced = testing::force_device_preconditioner(preconditioner);
        let mut transport = make();
        let kappa = transport
            .diffusion()
            .unwrap()
            .expect("the field diffuses")
            .kappa;
        (kappa, timed_steps(&mut transport, steps))
    };
    let (kappa, jacobi) = timed(Preconditioner::Jacobi);
    let (_, vcycle) = timed(Preconditioner::VCycle);
    let cell = |timed: &Option<(f64, DiffusionTally)>| match timed {
        Some((ms, tally)) => format!("{ms:.2} ({:.1})", tally.mean_iterations),
        None => "-".into(),
    };
    let ratio = match (&jacobi, &vcycle) {
        (Some((j, _)), Some((v, _))) => format!("{:.2}", v / j),
        _ => "-".into(),
    };
    eprintln!(
        "| {name} | {precision:?} | {kappa:.3e} | {} | {} | {ratio} |",
        cell(&jacobi),
        cell(&vcycle)
    );
    assert!(vcycle.is_some(), "{name} in {precision:?}: the V-cycle");
    assert!(
        jacobi.is_some() || kappa > voxel::transport::KAPPA_VCYCLE,
        "{name} in {precision:?}: Jacobi at kappa {kappa:e}"
    );
}

#[test]
#[ignore = "a measure of minutes on a card, for KAPPA_VCYCLE"]
fn measure_the_device_preconditioners_cost_by_kappa() {
    // The time of a step on the device with the diffusion's conjugate gradient preconditioned by
    // Jacobi and by the V-cycle, by the diffusion number, the measure behind KAPPA_VCYCLE on the
    // card that runs the heavy cases (rulings L4-a and L6-c): the cases of
    // `gpu_sweep_timings_on_set_10` (VOXSTRATA_TIMINGS_CASES, set 10 trees at 200 um by default)
    // in single precision from the bolus at 20 s, at steps that give the vessel sets' diffusion
    // numbers and above (kappa scaling with the step); and a pulse of 1 mM in a block of 64^3
    // voxels of 5 um and in a flat one of 512 x 512 x 1 at the SPT's 700 um^2/s (the lobule's
    // grids), in both precisions. Each step waited for, the mean of VOXSTRATA_TIMINGS_STEPS (10)
    // after one that warms; the sweep's part of a step is the same under either.
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    eprintln!("| case | precision | kappa | Jacobi ms (its.) | V-cycle ms (its.) | ratio |");
    eprintln!("| --- | --- | --- | --- | --- | --- |");
    for (mode, voxel_um) in timing_cases() {
        let (spec, perfusion_spec, field, raw, options) = timing_case(&mode, voxel_um);
        let (problem, perfusion) = on_threads(32, || {
            let problem = PerfusionProblem::assemble(&spec, &perfusion_spec, &raw).unwrap();
            let perfusion =
                perfusion::solve_on_device(&problem, &dev, Precision::Single, PERFUSION_RTOL)
                    .unwrap()
                    .1;
            (problem, perfusion)
        });
        let flows = on_threads(32, || {
            DeviceFlows::build(&problem, perfusion, &dev, VoxelWellLinks::Table).unwrap()
        });
        let on = |dt| {
            on_threads(32, || {
                Transport::on_device(&flows, &problem, &field, &options, dt, Precision::Single)
                    .unwrap()
            })
        };
        let mut bolus = on(DEFAULT_DT);
        bolus.advance(20.0).unwrap();
        let u = bolus.state().unwrap();
        drop(bolus);
        let short = mode.rsplit('/').next().unwrap_or(&mode);
        for dt in [0.25, 1.0, 4.0, 16.0, 64.0, 256.0] {
            let name = format!("{short} at {voxel_um} um, {dt} s");
            preconditioners_row(&name, Precision::Single, || {
                let mut transport = on(dt);
                transport.set_state(&u).unwrap();
                transport
            });
        }
    }
    for dims in [[64, 64, 64], [512, 512, 1]] {
        let problem = block_of(dims, 5.0);
        let flow = no_flow(&problem);
        let field = still_field(D_SPT, 0.0, &[], 0.0);
        let mut start = vec![0.0; problem.grid.len()];
        start[problem.grid.index(dims.map(|n| n / 2))] = 1.0;
        let options = VoxelOptions::default();
        for precision in [Precision::Single, Precision::Double] {
            for dt in [0.0005, 0.002, 0.005, 0.01, 0.05, 0.5, 10.0] {
                let name = format!("pulse {dims:?} at 5 um, {dt} s");
                preconditioners_row(&name, precision, || {
                    let mut transport = on_threads(THREADS, || {
                        on_cuda(&problem, &flow, &field, &options, dt, &dev, precision)
                    });
                    transport.set_state(&start).unwrap();
                    transport
                });
            }
        }
    }
}
