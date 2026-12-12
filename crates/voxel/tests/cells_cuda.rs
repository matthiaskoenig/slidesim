//! The cells on a CUDA device ([`voxel::cells::Cells::Cuda`]): the gadoxetate cell model in every
//! tissue voxel of set 10 with the bolus, coupled to the blood of a transport on the device. In
//! double the blood, the cells' states and their amounts follow the CPU's within 1e-10 after
//! every split step (the states as written, `float`s, are the CPU's or the next `float`); two
//! runs give the same bits in either precision; in single no concentration goes below 0; a closed
//! voxel follows sbmlsim-core's engine and keeps its conserved pool over an hour in single; a
//! failing cell model names its voxel; and the program of a model is compiled once per device.
//! So do the models of several links: the gadoxetate variant linked to the blood and the bile,
//! the SPT model linked to two fields of the blood in one law (its product taking the fixed-point
//! scale of the law's inflow in single), and a species in no law, what the cells gave its field
//! booked per fixed brick as on the CPU. On the 2D lobule the cell parameters of tables over the
//! zonation take the CPU's values per voxel, and the cells follow the CPU's in double.
//!
//! Each test needs a CUDA device: without one it prints `SKIP: no CUDA device` and passes, and
//! fails where `VOXSTRATA_REQUIRE_CUDA=1` ([`voxel::testing::cuda_or_skip`]).

mod common;

use std::sync::Arc;

use common::bile::{BILE_RTOL, bile_field, set_10_bile, set_10_phases};
use common::cells::{
    BILE, CUBIC_FAILING, POROSITY, bile_cells, bile_of, cubic_model, decaying_model,
    doubling_model, engine_states, fields, gadoxetate, independent_laws_model, inner, size,
    spt_model_with, still_bile, still_field, tissue_box, tissue_box_at, tissue_fractions,
    two_bile_fields, two_biles_model, two_links,
};
use common::reference::{Case, DEFAULT_DT};
use common::sweep::{fields_on_cuda, on_cuda};
use common::transport::{plan_at, set_10};
use contracts::{FieldSpec, PERFUSION_RTOL, Precision, VoxelOptions};
use voxel::cells::{CELL_MAX_STEPS, CellModel, Cells};
use voxel::cuda::memory::{
    CELLS_BYTES_PER_VOXEL_MAX, cells_buffers, cells_bytes, cells_bytes_per_voxel_max,
};
use voxel::perfusion::{self, PerfusionSolution};
use voxel::testing::cuda_or_skip;
use voxel::transport::{PlanSizes, Transport, TransportPlan};
use voxel::{CudaDevice, Device, PerfusionProblem, VoxelError};

/// The threads of the host's work: the problems, the plans and the CPU's sweep and cells.
const THREADS: usize = 8;

/// The split step in s of the runs of set 10.
const SPLIT: f64 = 1.0;

/// The end of the runs of set 10 in s: the bolus in and washing out.
const END_S: f64 = 60.0;

/// The split step in s of the closed box, the shipped studies'.
const BOX_SPLIT: f64 = 5.0;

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

/// Set 10 of a case with its perfusion on the device in double: the problem, its flow, the
/// study's field and the case's options; the CPU's and the device's transports run on the same
/// flows.
struct Perfused {
    /// The problem.
    problem: PerfusionProblem,
    /// Its perfusion, in double.
    flow: PerfusionSolution,
    /// The study's field.
    field: FieldSpec,
    /// The case's options (its bolus).
    options: VoxelOptions,
}

impl Perfused {
    /// Set 10 of `case` perfused on `dev`, on the host's [`THREADS`] threads.
    fn on(dev: &CudaDevice, case: &Case) -> Perfused {
        on_threads(THREADS, || {
            let (spec, perfusion_spec, field, raw) = set_10(case.mode, case.voxel_um);
            let problem = PerfusionProblem::assemble(&spec, &perfusion_spec, &raw).unwrap();
            let device = Device::Cuda(dev.clone());
            let flow =
                perfusion::solve(&problem, &device, Precision::Double, PERFUSION_RTOL).unwrap();
            Perfused {
                problem,
                flow,
                field,
                options: case.options(),
            }
        })
    }

    /// The transport at the default step on `dev` in `precision`.
    fn gpu(&self, dev: &CudaDevice, precision: Precision) -> Transport {
        on_threads(THREADS, || {
            let p = self;
            on_cuda(
                &p.problem, &p.flow, &p.field, &p.options, DEFAULT_DT, dev, precision,
            )
        })
    }

    /// The transports of `fields` at the default step on the same flows on `dev` in
    /// `precision`, as a run of several fields builds them.
    fn gpus_of(
        &self,
        fields: &[FieldSpec],
        dev: &CudaDevice,
        precision: Precision,
    ) -> Vec<Transport> {
        on_threads(THREADS, || {
            let p = self;
            fields_on_cuda(
                &p.problem, &p.flow, fields, &p.options, DEFAULT_DT, dev, precision,
            )
        })
    }

    /// The transport at the default step on the CPU's [`THREADS`] threads.
    fn cpu(&self) -> Transport {
        self.cpu_of(&self.field)
    }

    /// The transport of `field` at the default step on the CPU's [`THREADS`] threads.
    fn cpu_of(&self, field: &FieldSpec) -> Transport {
        let plan = on_threads(THREADS, || {
            TransportPlan::new(&self.problem, &self.flow, field, &self.options)
                .unwrap()
                .with_step(DEFAULT_DT)
                .unwrap()
        });
        Transport::new(plan, THREADS).unwrap()
    }
}

/// One split step of `tau` s from `t` s: the transport to the half, the cells over the whole
/// step, the transport to its end.
fn split_step(
    transport: &mut Transport,
    cells: &mut Cells,
    t: f64,
    tau: f64,
) -> Result<(), VoxelError> {
    split_step_of(&mut [transport], cells, t, tau)
}

/// One split step of `tau` s from `t` s of the cells linked to the fields of `transports`: each
/// transport to the half, the cells over the whole step, each transport to its end.
fn split_step_of(
    transports: &mut [&mut Transport],
    cells: &mut Cells,
    t: f64,
    tau: f64,
) -> Result<(), VoxelError> {
    for transport in transports.iter_mut() {
        transport.advance(t + tau / 2.0)?;
    }
    cells.step(transports, t, t + tau)?;
    for transport in transports.iter_mut() {
        transport.advance(t + tau)?;
    }
    Ok(())
}

/// A mutable reference to each of `transports`, in their order.
fn each(transports: &mut [Transport]) -> Vec<&mut Transport> {
    transports.iter_mut().collect()
}

/// The largest difference of `actual` from `expected` over the largest magnitude of `expected`,
/// both NaN at the same places (a voxel without a cell), which count for nothing; 0 where both
/// are all 0.
fn max_relative_difference(actual: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let (mut worst, mut scale) = (0.0f64, 0.0f64);
    for (&a, &e) in actual.iter().zip(expected) {
        assert_eq!(a.is_nan(), e.is_nan(), "a cell on one device only");
        if !e.is_nan() {
            worst = worst.max((a - e).abs());
            scale = scale.max(e.abs());
        }
    }
    match (worst, scale) {
        (0.0, _) => 0.0,
        (_, 0.0) => f64::INFINITY,
        _ => worst / scale,
    }
}

/// The values of `actual` other than `expected`, and the largest difference among them in units
/// of the spacing of `float`s at the expected value: the states as written, rounded to `float`
/// from doubles which differ by the rounding of double (a value near the midpoint of two
/// `float`s may round to either).
fn float_differences(actual: &[f32], expected: &[f32]) -> (usize, f64) {
    assert_eq!(actual.len(), expected.len());
    let mut count = 0;
    let mut spacings = 0.0f64;
    for (&a, &e) in actual.iter().zip(expected) {
        assert_eq!(a.is_nan(), e.is_nan(), "a cell on one device only");
        if !e.is_nan() && a != e {
            count += 1;
            let spacing = f64::from(e.abs().next_up() - e.abs());
            spacings = spacings.max(f64::from(a - e).abs() / spacing);
        }
    }
    (count, spacings)
}

/// The worst relative differences of the device's run from the CPU's: the blood, the stored
/// states in double, the amounts; and the states as written.
#[derive(Debug, Default)]
struct Worst {
    /// The blood and the lumen of every field ([`Transport::state`]), each over its own largest
    /// value.
    blood: f64,
    /// The stored states in double ([`Cells::stored`]), each over its own largest value.
    stored: f64,
    /// The amounts ([`Cells::amounts`]: the species', the closing fields' and what the cells gave
    /// each field in no law), each over its own magnitude.
    amounts: f64,
    /// The values of the states as written ([`Cells::states`]) other than the CPU's.
    states_differing: usize,
    /// The largest difference among them in spacings of `float`s.
    states_spacings: f64,
}

impl Worst {
    /// The worst of these and the differences of `gpu` from `cpu` now: the transports of the
    /// fields of each in the same order, and the cells.
    fn update(&mut self, gpu: (&[Transport], &Cells), cpu: (&[Transport], &Cells)) {
        assert_eq!(gpu.0.len(), cpu.0.len());
        for (a, e) in gpu.0.iter().zip(cpu.0) {
            let blood = max_relative_difference(&a.state().unwrap(), &e.state().unwrap());
            self.blood = self.blood.max(blood);
        }
        for (a, e) in gpu.1.stored().unwrap().iter().zip(&cpu.1.stored().unwrap()) {
            self.stored = self.stored.max(max_relative_difference(a, e));
        }
        for (a, e) in gpu.1.states().unwrap().iter().zip(&cpu.1.states().unwrap()) {
            let (count, spacings) = float_differences(a, e);
            self.states_differing += count;
            self.states_spacings = self.states_spacings.max(spacings);
        }
        let (a, e) = (gpu.1.amounts().unwrap(), cpu.1.amounts().unwrap());
        assert_eq!(
            (a.states.len(), a.coupled.len(), a.exchanged.len()),
            (e.states.len(), e.coupled.len(), e.exchanged.len())
        );
        let pairs = (a.states.iter().zip(&e.states))
            .chain(a.coupled.iter().zip(&e.coupled))
            .chain(a.exchanged.iter().zip(&e.exchanged));
        for (&a, &e) in pairs {
            self.amounts = self.amounts.max(max_relative_difference(&[a], &[e]));
        }
    }
}

#[test]
fn gpu_double_cells_equal_the_cpu_to_1e_10() {
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let (model, _) = gadoxetate();
    let model = Arc::new(model);
    let mut worst_of_all = 0.0f64;
    for case in cases() {
        let worst = double_against_the_cpu(&dev, &model, 0.0, &case);
        worst_of_all = worst_of_all.max(worst);
    }
    eprintln!("worst of all cases: {worst_of_all:.3e}");
}

#[test]
fn gpu_double_bile_cells_equal_the_cpu_to_1e_10() {
    // The variant of the bile phase, its bile `Vbi` the voxel's share `beta t`: the kernel's
    // third phase and its point without a fixed compartment, on the trees of 1000 um.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let (spec, dir) = bile_cells();
    let model = Arc::new(CellModel::load(&spec, &common::cells::fields(), &dir).unwrap());
    assert!(model.bile && model.fixed.is_empty());
    let case = cases().next().unwrap();
    double_against_the_cpu(&dev, &model, BILE, &case);
}

/// The cells of `model` with the bile's share `bile` on the device in double against the CPU
/// over the run of `case` ([`END_S`]): the same split steps and step attempts, the blood, the
/// stored states and the amounts within 1e-10 of the CPU's after every split step, the states
/// as written the CPU's `float`s or the next; the worst relative difference.
fn double_against_the_cpu(dev: &CudaDevice, model: &Arc<CellModel>, bile: f64, case: &Case) -> f64 {
    let name = case.name();
    let perfused = Perfused::on(dev, case);
    let (mut cpu, mut gpu) = (perfused.cpu(), perfused.gpu(dev, Precision::Double));
    let double = Precision::Double;
    let mut cpu_cells = Cells::new(
        Arc::clone(model),
        &mut [&mut cpu],
        bile,
        THREADS,
        double,
        None,
    )
    .unwrap();
    let mut gpu_cells = Cells::new(
        Arc::clone(model),
        &mut [&mut gpu],
        bile,
        THREADS,
        double,
        None,
    )
    .unwrap();
    assert!(matches!(gpu_cells, Cells::Cuda(_)));
    let mut worst = Worst::default();
    for s in 0..(END_S / SPLIT) as usize {
        let t = SPLIT * s as f64;
        split_step(&mut cpu, &mut cpu_cells, t, SPLIT).unwrap();
        split_step(&mut gpu, &mut gpu_cells, t, SPLIT).unwrap();
        worst.update(
            (std::slice::from_ref(&gpu), &gpu_cells),
            (std::slice::from_ref(&cpu), &cpu_cells),
        );
    }
    let (c, g) = (cpu_cells.stats(), gpu_cells.stats());
    let amounts = gpu_cells.amounts().unwrap();
    eprintln!(
        "{name}: worst relative differences: blood {:.3e}, stored {:.3e}, amounts {:.3e}; \
         the states as written: {} values a float from the CPU's over the split steps; step \
         attempts accepted {} / {}, rejected {} / {} (GPU / CPU), projection \
         {:.3e} / {:.3e}; the cells' coupled amount {:.6e}",
        worst.blood,
        worst.stored,
        worst.amounts,
        worst.states_differing,
        g.accepted,
        c.accepted,
        g.rejected,
        c.rejected,
        g.projection,
        c.projection,
        amounts.coupled[0]
    );
    assert!(
        amounts.coupled[0] > 0.0,
        "{name}: the cells took up nothing"
    );
    // The same split steps and step attempts: the device integrates each cell as the CPU
    // does. The largest projection is a pool's move at the rounding of double (about 1e-15), a
    // difference of the last bits of the states, which the device's `pow` of the step control
    // sets apart from the host's (the states differ by about 4e-15; the projections by up to
    // 0.2 % of themselves): on both it is at the rounding, far below the values' 1e-10.
    assert_eq!(
        (g.split_steps, g.accepted, g.rejected),
        (c.split_steps, c.accepted, c.rejected),
        "{name}: the GPU's counts and the CPU's"
    );
    assert!(
        g.projection <= 1e-13 && c.projection <= 1e-13,
        "{name}: the GPU's projection {:e} and the CPU's {:e}",
        g.projection,
        c.projection
    );
    let all = [worst.blood, worst.stored, worst.amounts];
    assert!(all.iter().all(|&w| w <= 1e-10), "{name}: {worst:?}");
    // The states as written are the CPU's `float`s, or where the two doubles straddle the
    // midpoint of two `float`s the next one.
    assert!(worst.states_spacings <= 1.0, "{name}: {worst:?}");
    all.into_iter().fold(0.0, f64::max)
}

/// The bits of a run of the cells on `dev` in `precision` of `perfused` over [`END_S`]: the
/// blood, the stored states, the amounts and the counts every ten split steps.
fn bits_of_a_run(
    dev: &CudaDevice,
    perfused: &Perfused,
    model: &Arc<CellModel>,
    precision: Precision,
) -> Vec<u64> {
    let mut transport = perfused.gpu(dev, precision);
    let mut cells = Cells::new(
        Arc::clone(model),
        &mut [&mut transport],
        0.0,
        THREADS,
        precision,
        None,
    )
    .unwrap();
    let mut bits = Vec::new();
    for s in 0..(END_S / SPLIT) as usize {
        split_step(&mut transport, &mut cells, SPLIT * s as f64, SPLIT).unwrap();
        if (s + 1) % 10 == 0 {
            bits.extend(transport.state().unwrap().iter().map(|u| u.to_bits()));
            for values in cells.stored().unwrap() {
                bits.extend(values.iter().map(|y| y.to_bits()));
            }
            let amounts = cells.amounts().unwrap();
            bits.extend(amounts.states.iter().map(|x| x.to_bits()));
            bits.extend(amounts.coupled.iter().map(|x| x.to_bits()));
            let stats = cells.stats();
            bits.extend([stats.split_steps, stats.accepted, stats.rejected]);
            bits.push(stats.projection.to_bits());
        }
    }
    bits
}

#[test]
fn two_gpu_runs_of_the_cells_give_the_same_bits() {
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let (model, _) = gadoxetate();
    let model = Arc::new(model);
    for case in cases() {
        let name = case.name();
        let perfused = Perfused::on(&dev, &case);
        for precision in [Precision::Single, Precision::Double] {
            let first = bits_of_a_run(&dev, &perfused, &model, precision);
            let second = bits_of_a_run(&dev, &perfused, &model, precision);
            eprintln!("{name} in {precision:?}: {} values compared", first.len());
            assert!(first == second, "{name} in {precision:?}: two runs differ");
        }
    }
}

#[test]
fn a_single_precision_run_with_cells_balances_exactly() {
    // Set 10 in both modes at 1000 and 400 um with the bolus and the gadoxetate cells in single
    // precision, split steps of 1 s over the minute: the cells write each voxel's blood back
    // into its fixed-point amount and book what they took in the same units, so the transport's
    // fixed-point balance is 0 after every split step, and the cells took up agent.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let (model, _) = gadoxetate();
    let model = Arc::new(model);
    for case in cases() {
        let name = case.name();
        let perfused = Perfused::on(&dev, &case);
        let mut transport = perfused.gpu(&dev, Precision::Single);
        let mut cells = Cells::new(
            Arc::clone(&model),
            &mut [&mut transport],
            0.0,
            THREADS,
            Precision::Single,
            None,
        )
        .unwrap();
        for s in 0..(END_S / SPLIT) as usize {
            split_step(&mut transport, &mut cells, SPLIT * s as f64, SPLIT).unwrap();
            let fixed = transport.fixed_balance().unwrap();
            assert_eq!(fixed, Some(0), "{name} after split step {s}");
        }
        let coupled = cells.amounts().unwrap().coupled[0];
        eprintln!(
            "{name}: {} split steps in single, the fixed-point balance 0 after each; the cells \
             hold {coupled:.6e} mM um^3",
            END_S / SPLIT
        );
        assert!(coupled > 0.0, "{name}: the cells take up agent");
    }
}

/// The tissue box ([`tissue_box`]) closed: a field which neither flows nor diffuses at `initial`
/// mM on `dev` in `precision`, in steps of [`BOX_SPLIT`] s, the box's tissue fractions changed by
/// `change` after its perfusion.
fn closed_box_on(
    dev: &CudaDevice,
    precision: Precision,
    tissue: impl Fn(usize) -> f64,
    change: impl FnOnce(&mut PerfusionProblem),
) -> (Transport, PerfusionProblem) {
    let (mut problem, flow) = tissue_box(tissue);
    change(&mut problem);
    let options = VoxelOptions::default();
    let transport = on_cuda(
        &problem,
        &flow,
        &still_field(0.5),
        &options,
        BOX_SPLIT,
        dev,
        precision,
    );
    (transport, problem)
}

#[test]
fn gpu_cells_follow_the_engine() {
    // Task 4's points on the device: the 64 voxels of the closed box at tissue fractions 0.05 to
    // 1, each a closed voxel of 0.5 mM of ged in its blood, 30 min in split steps of 5 s against
    // sbmlsim-core's engine at rtol 1e-10: per state, the largest difference over the voxels
    // relative to the largest value there.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let fractions = tissue_fractions();
    let (gadoxetate, sbml) = gadoxetate();
    let (_, ends) = engine_states(&gadoxetate, &sbml, &fractions, 0.5, 1800.0);
    for (precision, rtol, gate) in [
        (Precision::Double, 1e-6, 1e-5),
        (Precision::Single, 1e-4, 1e-3),
    ] {
        let (mut transport, problem) = closed_box_on(&dev, precision, |i| fractions[i], |_| {});
        let model = Arc::new(CellModel {
            rtol,
            ..gadoxetate.clone()
        });
        let mut cells = Cells::new(
            Arc::clone(&model),
            &mut [&mut transport],
            0.0,
            1,
            precision,
            None,
        )
        .unwrap();
        for s in 0..360 {
            let t = BOX_SPLIT * s as f64;
            split_step(&mut transport, &mut cells, t, BOX_SPLIT).unwrap();
        }
        let blood = transport.tissue().unwrap();
        let states = cells.states().unwrap();
        let voxels = inner(&problem);
        let quantities = std::iter::once((model.links[0].state, &blood))
            .chain(model.stored.iter().copied().zip(states.iter()));
        let mut worst = (0.0f64, String::new());
        for (k, ours) in quantities {
            let (mut difference, mut scale) = (0.0f64, 0.0f64);
            for (i, &v) in voxels.iter().enumerate() {
                let engine = ends[i][k] / size(&model, k, fractions[i]);
                difference = difference.max((f64::from(ours[v]) - engine).abs());
                scale = scale.max(engine.abs());
            }
            let relative = match (difference, scale) {
                (0.0, _) => 0.0,
                (_, 0.0) => f64::INFINITY,
                _ => difference / scale,
            };
            let id = &model.source.state_ids[k];
            eprintln!(
                "{precision:?} at rtol {rtol:e}: {id}: largest {scale:.6e}, worst relative \
                 difference {relative:.3e}"
            );
            if relative >= worst.0 {
                worst = (relative, id.clone());
            }
        }
        eprintln!("{precision:?}: worst {:.3e} ({})", worst.0, worst.1);
        assert!(worst.0 <= gate, "{precision:?}: {worst:?} above {gate:e}");
    }
}

#[test]
fn no_concentration_goes_negative_on_the_gpu() {
    // The bolus cases in single precision over 60 s: after every split step the blood and the
    // lumen ([`Transport::state`]) and every stored state of the cells ([`Cells::stored`]) are
    // at or above 0.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let (model, _) = gadoxetate();
    let model = Arc::new(model);
    let single = Precision::Single;
    for case in cases() {
        let name = case.name();
        let perfused = Perfused::on(&dev, &case);
        let mut transport = perfused.gpu(&dev, single);
        let mut cells = Cells::new(
            Arc::clone(&model),
            &mut [&mut transport],
            0.0,
            THREADS,
            single,
            None,
        )
        .unwrap();
        let (mut blood_low, mut states_low) = (f64::INFINITY, f64::INFINITY);
        for s in 0..(END_S / SPLIT) as usize {
            let t = SPLIT * s as f64;
            split_step(&mut transport, &mut cells, t, SPLIT).unwrap();
            let at = t + SPLIT;
            let blood = transport.state().unwrap();
            assert!(
                blood.iter().all(|u| u.is_finite()),
                "{name} at {at} s: a value of the blood or the lumen not finite"
            );
            let blood = blood.iter().fold(f64::INFINITY, |m, &u| m.min(u));
            // A tissue voxel off the beads has a cell, its states finite; the others NaN.
            let problem = &perfused.problem;
            let cell = |v: usize| problem.fractions.tissue(v) > 0.0 && problem.held_at(v) == 0;
            let mut states = f64::INFINITY;
            for values in cells.stored().unwrap() {
                for (v, &y) in values.iter().enumerate() {
                    assert_eq!(
                        y.is_finite(),
                        cell(v),
                        "{name} at {at} s: voxel {v}'s stored state {y}"
                    );
                    if cell(v) {
                        states = states.min(y);
                    }
                }
            }
            assert!(
                blood >= 0.0 && states >= 0.0,
                "{name} at {at} s: the blood's least {blood:e}, the states' {states:e}"
            );
            (blood_low, states_low) = (blood_low.min(blood), states_low.min(states));
        }
        assert!(
            cells.amounts().unwrap().coupled[0] > 0.0,
            "{name}: no uptake"
        );
        eprintln!(
            "{name}: the least blood {blood_low:e} mM, the least stored state {states_low:e}"
        );
    }
}

/// The edge of a voxel of the closed box of the drift in um.
const DRIFT_UM: f64 = 400.0;

/// The conserved pool of the coupled law of each inner voxel of `problem` in mM um^3: its blood
/// `S u + R` (the storage `S = porosity t volume`, the concentration `u`, the remainder `R` of its
/// fixed-point amount in single precision) and the law's states but the linked ones in the units
/// of the blood, `volume / w_link sum_{k in law, k not linked} w_k y_k` (with a bile link the
/// bile's part apart).
fn pools(
    problem: &PerfusionProblem,
    model: &CellModel,
    transport: &Transport,
    cells: &Cells,
) -> Vec<f64> {
    let volume = problem.grid.voxel_um.powi(3);
    let (u, remainders) = (transport.state().unwrap(), transport.remainders().unwrap());
    let stored = cells.stored().unwrap();
    let w_link = (model.laws[model.links[0].law.unwrap()].states.iter())
        .find(|&&(k, _)| k == model.links[0].state)
        .map(|&(_, w)| w)
        .unwrap();
    // The tissue cells in the order of their voxels: every inner voxel of the box.
    (inner(problem).into_iter().enumerate())
        .map(|(c, v)| {
            let t = f64::from(problem.fractions.tissue(v));
            let storage = POROSITY * t * volume;
            let rest: f64 = (model.laws[model.links[0].law.unwrap()].states.iter())
                .filter(|&&(k, _)| !model.is_linked(k))
                .map(|&(k, w)| {
                    let j = model.stored.iter().position(|&s| s == k).unwrap();
                    w * stored[j][v]
                })
                .sum();
            storage * u[c] + remainders[c] + volume / w_link * rest
        })
        .collect()
}

#[test]
fn conserved_pools_drift_less_than_1e_6_per_hour_in_single() {
    // The closed box at 400 um (no advection, no diffusion: each voxel's blood exchanges with its
    // cell alone) at tissue fractions 0.05 to 1, 0.5 mM of ged in the blood, in single precision
    // at rtol 1e-4, in split steps of 5 s over an hour: the conserved pool of the coupled law of
    // each voxel ([`pools`]) ends within 1e-6 of its start, relative to it, the design's gate;
    // and within 1e-12, the rounding of double: the blood's share is the rest of the pool and
    // the fixed-point amount keeps what the rounding of the blood to `float` leaves out, so one
    // lost (1.4e-7 measured) or the blood taken from the integrator's own coupled species
    // (1.5e-6) shows above it.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let fractions = tissue_fractions();
    let single = Precision::Single;
    let model = Arc::new(CellModel {
        rtol: 1e-4,
        ..gadoxetate().0
    });
    let (problem, flow) = tissue_box_at(DRIFT_UM, |i| fractions[i]);
    let options = VoxelOptions::default();
    let mut transport = on_cuda(
        &problem,
        &flow,
        &still_field(0.5),
        &options,
        BOX_SPLIT,
        &dev,
        single,
    );
    let mut cells = Cells::new(
        Arc::clone(&model),
        &mut [&mut transport],
        0.0,
        1,
        single,
        None,
    )
    .unwrap();
    let start = pools(&problem, &model, &transport, &cells);
    for s in 0..(3600.0 / BOX_SPLIT) as usize {
        split_step(&mut transport, &mut cells, BOX_SPLIT * s as f64, BOX_SPLIT).unwrap();
    }
    let end = pools(&problem, &model, &transport, &cells);
    let drift = (start.iter().zip(&end))
        .map(|(&a, &b)| (b - a).abs() / a)
        .fold(0.0f64, f64::max);
    let link = &model.source.state_ids[model.links[0].state];
    eprintln!(
        "the largest drift of a voxel's pool over an hour in single: {drift:.3e}; the cells' \
         {link} at the end {:.6e} mM um^3",
        cells.amounts().unwrap().coupled[0]
    );
    assert!(cells.amounts().unwrap().coupled[0] > 0.0, "no uptake");
    assert!(drift <= 1e-6, "{drift:e} per hour, above the design's gate");
    assert!(
        drift <= 1e-12,
        "{drift:e} per hour, above the rounding of double"
    );
}

/// `model` with an integrator which reports a failing point with the status `status` instead of
/// its own, on the device and on the host alike: its per-point entry and its host loop wrapped.
fn failing_with(model: CellModel, status: i32) -> CellModel {
    let mut source = model.source;
    let (point, host) = (&source.point_function, &source.host_function);
    let wrapped = format!(
        r#"
SBMLSIM_CUDA_ENTRY void {point}_status(long long i, long long n, REAL t0, REAL t1, REAL *y,
    const REAL *p, REAL *h, int *status, int *steps, REAL rtol, REAL atol, int max_steps) {{
    {point}(i, n, t0, t1, y, p, h, status, steps, rtol, atol, max_steps);
    if (status[i] != 0) status[i] = {status};
}}
#if !defined(__CUDACC__) && !defined(__CUDACC_RTC__)
extern "C" void {host}_status(long long n, REAL t0, REAL t1, REAL *y, const REAL *p, REAL *h,
    int *status, int *steps, REAL rtol, REAL atol, int max_steps) {{
    for (long long i = 0; i < n; i++)
        {point}_status(i, n, t0, t1, y, p, h, status, steps, rtol, atol, max_steps);
}}
#endif
"#
    );
    source.code.push_str(&wrapped);
    source.point_function = format!("{point}_status");
    source.host_function = format!("{host}_status");
    CellModel { source, ..model }
}

#[test]
fn a_failing_cell_model_on_the_gpu_names_its_voxel_and_status_as_the_cpu() {
    // The CPU's case (`tests/cells.rs`): one inner voxel of much blood in the closed box of
    // tissue alone fails with the cubic model, the others step on. With the budget of step
    // attempts its step falls below 1e-10 of the interval (status 1), with 100 attempts it runs
    // out of them first (status 2); an integrator which reports another status, which it does
    // not define (any 32 bits, a negative one too), is named with that status. The device and
    // the CPU report the same error. One failing voxel: where several fail the device names the
    // voxel of the lowest slot, the CPU the lowest voxel.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let thin = [3, 2, 2];
    let budget = |max_steps| CellModel {
        max_steps,
        ..cubic_model("cells_cuda")
    };
    let step = |reason: &str| {
        format!("the cell model of voxel {thin:?} failed between 0 s and 5 s: {reason}")
    };
    let undefined = |status: i32| {
        format!(
            "solver: the integrator of the cell model of voxel {thin:?} ended between 0 s and 5 s \
             with the status {status}, which it does not define"
        )
    };
    let cases = [
        (
            budget(CELL_MAX_STEPS),
            step("its step fell below 1e-10 of the interval"),
        ),
        (budget(100), step("it made 100 step attempts")),
        (failing_with(budget(CELL_MAX_STEPS), 7), undefined(7)),
        (failing_with(budget(CELL_MAX_STEPS), -7), undefined(-7)),
        (
            failing_with(budget(CELL_MAX_STEPS), i32::MIN),
            undefined(i32::MIN),
        ),
    ];
    // The blood of the box at 0.5 mM, that of the voxel `thin` at CUBIC_FAILING mM: the tissue
    // cells are the inner voxels in their order, the box has no nodes.
    let failing = |transport: &mut Transport, problem: &PerfusionProblem| {
        let at = problem.grid.index(thin);
        let mut blood = transport.state().unwrap();
        blood[inner(problem).iter().position(|&v| v == at).unwrap()] = CUBIC_FAILING;
        transport.set_state(&blood).unwrap();
    };
    for (model, expected) in cases {
        let model = Arc::new(model);
        let (mut transport, problem) = closed_box_on(&dev, Precision::Double, |_| 1.0, |_| {});
        failing(&mut transport, &problem);
        let mut cells = Cells::new(
            Arc::clone(&model),
            &mut [&mut transport],
            0.0,
            1,
            Precision::Double,
            None,
        )
        .unwrap();
        let error = split_step(&mut transport, &mut cells, 0.0, BOX_SPLIT).unwrap_err();
        eprintln!("{error}");
        assert_eq!(error.to_string(), expected);
        match &error {
            VoxelError::CellStep { voxel, t0, t1, .. } => {
                assert_eq!((*voxel, *t0, *t1), (thin, 0.0, BOX_SPLIT), "{error:?}")
            }
            VoxelError::Solver(_) => {}
            _ => panic!("{error:?}"),
        }
        let (problem, flow) = tissue_box(|_| 1.0);
        let plan = plan_at(
            &problem,
            &flow,
            &still_field(0.5),
            &VoxelOptions::default(),
            BOX_SPLIT,
        );
        let mut transport = Transport::new(plan, 1).unwrap();
        failing(&mut transport, &problem);
        let mut cells = Cells::new(
            model,
            &mut [&mut transport],
            0.0,
            1,
            Precision::Double,
            None,
        )
        .unwrap();
        let cpu = split_step(&mut transport, &mut cells, 0.0, BOX_SPLIT).unwrap_err();
        assert_eq!(error.to_string(), cpu.to_string(), "the CPU's error");
    }
}

/// The module of the kernels of `cells` on a CUDA device.
fn module_of(cells: &Cells) -> Arc<voxel::cuda::Module> {
    match cells {
        Cells::Cuda(cells) => Arc::clone(cells.module()),
        Cells::Cpu(_) => panic!("the cells are on the CPU"),
    }
}

#[test]
fn the_cells_program_is_cached_per_model() {
    // The gadoxetate model twice (loaded twice: the same program and defines), the cubic model
    // and the gadoxetate model with another budget of step attempts (another define) on the same
    // device: the first two share their module, every other is a module of its own.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let (mut transport, _) = closed_box_on(&dev, Precision::Double, |_| 1.0, |_| {});
    let mut cells_of = |model: CellModel| {
        Cells::new(
            Arc::new(model),
            &mut [&mut transport],
            0.0,
            1,
            Precision::Double,
            None,
        )
        .unwrap()
    };
    let first = module_of(&cells_of(gadoxetate().0));
    let again = module_of(&cells_of(gadoxetate().0));
    let cubic = module_of(&cells_of(cubic_model("cells_cuda")));
    let budget = module_of(&cells_of(CellModel {
        max_steps: 100,
        ..gadoxetate().0
    }));
    assert!(Arc::ptr_eq(&first, &again), "the same model compiled twice");
    assert!(!Arc::ptr_eq(&first, &cubic), "two models share a module");
    assert!(
        !Arc::ptr_eq(&first, &budget) && !Arc::ptr_eq(&cubic, &budget),
        "two budgets of step attempts share a module"
    );
}

#[test]
fn the_cells_on_the_gpu_take_the_blood_of_their_transport_in_its_precision() {
    // Cells in another precision than the transport's are refused; cells step with the blood of
    // the transport they were made for alone: not another transport's on other flows, nor one on
    // the CPU. The transport refused stays as it was, so its own cells then step on it.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let (model, _) = gadoxetate();
    let model = Arc::new(model);
    let (mut transport, _) = closed_box_on(&dev, Precision::Double, |_| 1.0, |_| {});
    let error = Cells::new(
        Arc::clone(&model),
        &mut [&mut transport],
        0.0,
        1,
        Precision::Single,
        None,
    )
    .unwrap_err();
    assert_eq!(
        error.to_string(),
        "the cells on a CUDA device run in the precision of the transport, \
         Double, got Single"
    );
    let mut cells = Cells::new(
        Arc::clone(&model),
        &mut [&mut transport],
        0.0,
        1,
        Precision::Double,
        None,
    )
    .unwrap();
    let (mut other, _) = closed_box_on(&dev, Precision::Double, |_| 1.0, |_| {});
    let (problem, flow) = tissue_box(|_| 1.0);
    let plan = TransportPlan::new(&problem, &flow, &still_field(0.5), &VoxelOptions::default())
        .unwrap()
        .with_step(BOX_SPLIT)
        .unwrap();
    let mut on_the_cpu = Transport::new(plan, 1).unwrap();
    for transport in [&mut other, &mut on_the_cpu] {
        let error = cells.step(&mut [transport], 0.0, BOX_SPLIT).unwrap_err();
        assert_eq!(
            error.to_string(),
            "the cells step with the fields of the transports they were made for"
        );
    }
    cells.step(&mut [&mut transport], 0.0, BOX_SPLIT).unwrap();
    // A transport refused stays as it was: its own cells step with its blood.
    let mut theirs = Cells::new(
        Arc::clone(&model),
        &mut [&mut other],
        0.0,
        1,
        Precision::Double,
        None,
    )
    .unwrap();
    theirs.step(&mut [&mut other], 0.0, BOX_SPLIT).unwrap();
}

#[test]
fn the_cells_launch_once_per_step_of_their_transport() {
    // The gadoxetate model on the closed box in single precision: the transport folds what the
    // cells exchange into its totals at each step, its slots holding one launch's, so a second
    // split step of the cells before a step of the transport is refused, and after a step the
    // cells step again; the fixed-point balance stays 0 throughout.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let (gadoxetate, _) = gadoxetate();
    let model = Arc::new(CellModel {
        rtol: 1e-4,
        ..gadoxetate
    });
    let precision = Precision::Single;
    let (mut transport, _) = closed_box_on(&dev, precision, |_| 1.0, |_| {});
    let mut cells = Cells::new(
        Arc::clone(&model),
        &mut [&mut transport],
        0.0,
        1,
        precision,
        None,
    )
    .unwrap();
    transport.advance(BOX_SPLIT / 2.0).unwrap();
    cells.step(&mut [&mut transport], 0.0, BOX_SPLIT).unwrap();
    let error = cells
        .step(&mut [&mut transport], 0.0, BOX_SPLIT)
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "the cells launch once per step of their transport at most: a second launch before the \
         transport's next step is refused"
    );
    assert_eq!(transport.fixed_balance().unwrap(), Some(0));
    transport.advance(BOX_SPLIT).unwrap();
    cells
        .step(&mut [&mut transport], BOX_SPLIT, 2.0 * BOX_SPLIT)
        .unwrap();
    transport.advance(2.0 * BOX_SPLIT).unwrap();
    assert_eq!(transport.fixed_balance().unwrap(), Some(0));
}

#[test]
fn a_step_without_a_graph_still_closes_the_cells_exchange() {
    // The gadoxetate model on the closed box in single precision, its transport's graph of a step
    // dropped (`drop_step_graph`), as the sweep of flows without cells has none: a step that
    // launches nothing still ends the cells' launch of the split step before it, so the next
    // split step steps.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let (gadoxetate, _) = gadoxetate();
    let model = Arc::new(CellModel {
        rtol: 1e-4,
        ..gadoxetate
    });
    let precision = Precision::Single;
    let (mut transport, _) = closed_box_on(&dev, precision, |_| 1.0, |_| {});
    let mut cells = Cells::new(
        Arc::clone(&model),
        &mut [&mut transport],
        0.0,
        1,
        precision,
        None,
    )
    .unwrap();
    voxel::testing::drop_step_graph(&mut transport);
    split_step(&mut transport, &mut cells, 0.0, BOX_SPLIT).unwrap();
    split_step(&mut transport, &mut cells, BOX_SPLIT, BOX_SPLIT).unwrap();
}

#[test]
fn the_cells_hold_the_bytes_of_their_buffers_and_give_them_back() {
    // The cells of the gadoxetate model on the closed box: the bytes their buffers hold are those
    // counted ([`cells_buffers`]), all given back when they are dropped, so with the SPT model's
    // two links and a link in no law; in single precision their need per cell (four stored states
    // and the step, 20 bytes) is within the budget of the cells per voxel.
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let (model, _) = gadoxetate();
    let model = Arc::new(model);
    assert_eq!(
        model.stored.len(),
        4,
        "the gadoxetate model's stored states"
    );
    for precision in [Precision::Single, Precision::Double] {
        let (mut transport, problem) = closed_box_on(&dev, precision, |_| 1.0, |_| {});
        let sizes = PlanSizes::of(&problem);
        let before = dev.live_bytes();
        let cells = Cells::new(
            Arc::clone(&model),
            &mut [&mut transport],
            0.0,
            1,
            precision,
            None,
        )
        .unwrap();
        let counted: u64 = cells_buffers(&sizes, &model, precision).iter().sum();
        assert_eq!(dev.live_bytes() - before, counted, "{precision:?}");
        drop(cells);
        assert_eq!(
            dev.live_bytes(),
            before,
            "{precision:?}: the cells freed all"
        );
    }
    // With several links (the SPT model's two of the blood, the table of the links) and a link
    // in no law (what the cells gave its field per slot and its sums per brick) alike.
    let fractions = tissue_fractions();
    let (problem, flow) = tissue_box(|i| fractions[i]);
    let sizes = PlanSizes::of(&problem);
    let still = |id: &str| FieldSpec {
        id: id.into(),
        ..still_field(0.5)
    };
    let options = VoxelOptions::default();
    for (model, ids) in [
        (spt_model(), vec!["S", "P"]),
        (decaying_model("cells_cuda"), vec!["ged"]),
    ] {
        let model = Arc::new(model);
        for precision in [Precision::Single, Precision::Double] {
            let fields: Vec<FieldSpec> = ids.iter().map(|id| still(id)).collect();
            let mut transports = fields_on_cuda(
                &problem, &flow, &fields, &options, BOX_SPLIT, &dev, precision,
            );
            let before = dev.live_bytes();
            let cells = Cells::new(
                Arc::clone(&model),
                &mut each(&mut transports),
                0.0,
                1,
                precision,
                None,
            )
            .unwrap();
            let counted: u64 = cells_buffers(&sizes, &model, precision).iter().sum();
            assert_eq!(
                dev.live_bytes() - before,
                counted,
                "{ids:?} in {precision:?}"
            );
            drop(cells);
            assert_eq!(
                dev.live_bytes(),
                before,
                "{ids:?} in {precision:?}: freed all"
            );
        }
    }
    // Per cell of a grid of 2e8 voxels, all cells, the pool's granules and partial sums included.
    let sizes = PlanSizes {
        voxels: 200_000_000,
        dims: [1000, 1000, 200],
        cells: 200_000_000,
        ..PlanSizes::of(&tissue_box(|_| 1.0).0)
    };
    let per_cell = cells_bytes(&sizes, &model, Precision::Single) as f64 / sizes.cells as f64;
    eprintln!("the cells of four stored states in single: {per_cell:.3} bytes per cell");
    assert_eq!(model.mapped_count(), 0);
    assert_eq!(cells_bytes_per_voxel_max(&model), CELLS_BYTES_PER_VOXEL_MAX);
    assert!(per_cell <= CELLS_BYTES_PER_VOXEL_MAX as f64, "{per_cell}");
    assert!((per_cell - 20.0).abs() < 0.1, "{per_cell}");
}

/// Set 10 trees at 1000 um with the bile phase perfused on `dev` in double: the blood's and the
/// bile's problems with their flows, and the transports of the blood's field `ged` (0.5 mM at
/// A's and P's roots) and the bile's field `ged_bile` at the default step, on the CPU's
/// [`THREADS`] threads and on `dev` in `precision` on the same flows: `[cpu, gpu]` of the blood
/// and of the bile.
fn bile_transports(dev: &CudaDevice, precision: Precision) -> ([Transport; 2], [Transport; 2]) {
    on_threads(THREADS, || {
        let (_, _, bile, _) = set_10_bile(1000.0);
        let phases = set_10_phases(1000.0, bile.secretion_per_s);
        let device = Device::Cuda(dev.clone());
        let solve =
            |problem| perfusion::solve(problem, &device, Precision::Double, BILE_RTOL).unwrap();
        let (blood_flow, bile_flow) = (solve(&phases.blood), solve(&phases.bile));
        let options = VoxelOptions::default();
        let blood = common::transport::field(0.0, true, &["A_root", "P_root"], 0.5);
        let bile = bile_field(0.0);
        let both = |problem: &PerfusionProblem, flow: &PerfusionSolution, field: &FieldSpec| {
            let plan = TransportPlan::new(problem, flow, field, &options)
                .unwrap()
                .with_step(DEFAULT_DT)
                .unwrap();
            let gpu = on_cuda(problem, flow, field, &options, DEFAULT_DT, dev, precision);
            [Transport::new(plan, THREADS).unwrap(), gpu]
        };
        (
            both(&phases.blood, &blood_flow, &blood),
            both(&phases.bile, &bile_flow, &bile),
        )
    })
}

#[test]
fn gpu_double_two_links_equal_the_cpu_to_1e_10() {
    // The variant of the bile phase linked to the blood and the bile of set 10 trees at 1000 um,
    // the cells on the device in double against the CPU over 60 split steps of 1 s: the same
    // split steps and step attempts, the blood, the bile, the stored states and the amounts
    // within 1e-10 of the CPU's after every split step (the cell model's `exp` and `pow` on the
    // device differ from the host's in the last bits, as with one link), the states as written
    // the CPU's `float`s or the next.
    let Some(dev) = cuda_or_skip() else { return };
    let (spec, dir) = two_links();
    let model = Arc::new(CellModel::load(&spec, &fields(), &dir).unwrap());
    let double = Precision::Double;
    let ([mut cpu, mut gpu], [mut cpu_bile, mut gpu_bile]) = bile_transports(&dev, double);
    let new = |blood: &mut Transport, bile: &mut Transport| {
        Cells::new(
            Arc::clone(&model),
            &mut [blood, bile],
            BILE,
            THREADS,
            double,
            None,
        )
        .unwrap()
    };
    let mut cpu_cells = new(&mut cpu, &mut cpu_bile);
    let mut gpu_cells = new(&mut gpu, &mut gpu_bile);
    assert!(matches!(gpu_cells, Cells::Cuda(_)));
    let mut worst = Worst::default();
    let mut bile_worst = 0.0f64;
    for s in 0..(END_S / SPLIT) as usize {
        let t = SPLIT * s as f64;
        split_step_of(&mut [&mut cpu, &mut cpu_bile], &mut cpu_cells, t, SPLIT).unwrap();
        split_step_of(&mut [&mut gpu, &mut gpu_bile], &mut gpu_cells, t, SPLIT).unwrap();
        worst.update(
            (std::slice::from_ref(&gpu), &gpu_cells),
            (std::slice::from_ref(&cpu), &cpu_cells),
        );
        let bile = max_relative_difference(&gpu_bile.state().unwrap(), &cpu_bile.state().unwrap());
        bile_worst = bile_worst.max(bile);
    }
    let (c, g) = (cpu_cells.stats(), gpu_cells.stats());
    let in_bile = cpu_bile.amounts().unwrap().tissue;
    eprintln!(
        "worst relative differences: blood {:.3e}, bile {bile_worst:.3e}, stored {:.3e}, \
         amounts {:.3e}; the states as written: {} values a float from the CPU's; step \
         attempts accepted {} / {}, rejected {} / {} (GPU / CPU), projection {:.3e} / {:.3e}; \
         the bile's amount {in_bile:.6e}",
        worst.blood,
        worst.stored,
        worst.amounts,
        worst.states_differing,
        g.accepted,
        c.accepted,
        g.rejected,
        c.rejected,
        g.projection,
        c.projection,
    );
    assert!(in_bile > 0.0, "the cells excreted nothing");
    assert_eq!(
        (g.split_steps, g.accepted, g.rejected),
        (c.split_steps, c.accepted, c.rejected),
        "the GPU's counts and the CPU's"
    );
    assert!(
        g.projection <= 1e-13 && c.projection <= 1e-13,
        "the GPU's projection {:e} and the CPU's {:e}",
        g.projection,
        c.projection
    );
    let all = [worst.blood, bile_worst, worst.stored, worst.amounts];
    assert!(
        all.iter().all(|&w| w <= 1e-10),
        "{worst:?}, bile {bile_worst:e}"
    );
    assert!(worst.states_spacings <= 1.0, "{worst:?}");
}

#[test]
fn two_links_in_float_drift_less_than_1e_6_per_hour() {
    // The closed box at 400 um (no flow, no diffusion: each voxel's blood and bile exchange with
    // its cell alone) at tissue fractions 0.05 to 1, 0.5 mM of ged in the blood and 0.1 mM in
    // the bile, the variant of the bile phase linked to both, in single precision at rtol 1e-4,
    // in split steps of 5 s over an hour: the conserved pool of the law of the links of each
    // voxel, its blood and its bile with the remainders of their fixed-point amounts and the
    // law's other states, ends within 1e-6 of its start, the design's gate, and within 1e-12, the
    // rounding of double. The cells write each field's amount back into its own transport's fixed
    // point and book what they took there, so both transports' fixed-point balances are 0 after
    // every split step.
    let Some(dev) = cuda_or_skip() else { return };
    let fractions = tissue_fractions();
    let single = Precision::Single;
    let (spec, dir) = two_links();
    let model = Arc::new(CellModel {
        rtol: 1e-4,
        ..CellModel::load(&spec, &fields(), &dir).unwrap()
    });
    let (problem, flow) = tissue_box_at(DRIFT_UM, |i| fractions[i]);
    let bile_problem = bile_of(&problem);
    let options = VoxelOptions::default();
    let on = |problem: &PerfusionProblem, field: &FieldSpec| {
        on_cuda(problem, &flow, field, &options, BOX_SPLIT, &dev, single)
    };
    let mut blood = on(&problem, &still_field(0.5));
    let mut bile = on(&bile_problem, &still_bile(0.1));
    let mut cells = Cells::new(
        Arc::clone(&model),
        &mut [&mut blood, &mut bile],
        BILE,
        1,
        single,
        None,
    )
    .unwrap();
    let pools = |blood: &Transport, bile: &Transport, cells: &Cells| -> Vec<f64> {
        let in_blood = pools(&problem, &model, blood, cells);
        let volume = problem.grid.voxel_um.powi(3);
        let (u, remainders) = (bile.state().unwrap(), bile.remainders().unwrap());
        (inner(&problem).into_iter().enumerate())
            .map(|(c, v)| {
                let t = f64::from(problem.fractions.tissue(v));
                let storage = BILE * t * volume;
                in_blood[c] + model.link_weight(1) * (storage * u[c] + remainders[c])
            })
            .collect()
    };
    let start = pools(&blood, &bile, &cells);
    let bile_start = bile.amounts().unwrap().tissue;
    for s in 0..(3600.0 / BOX_SPLIT) as usize {
        let t = BOX_SPLIT * s as f64;
        split_step_of(&mut [&mut blood, &mut bile], &mut cells, t, BOX_SPLIT).unwrap();
        assert_eq!(
            blood.fixed_balance().unwrap(),
            Some(0),
            "the blood after {s}"
        );
        assert_eq!(bile.fixed_balance().unwrap(), Some(0), "the bile after {s}");
    }
    let end = pools(&blood, &bile, &cells);
    let drift = (start.iter().zip(&end))
        .map(|(&a, &b)| (b - a).abs() / a)
        .fold(0.0f64, f64::max);
    let bile_end = bile.amounts().unwrap().tissue;
    eprintln!(
        "the largest drift of a voxel's pool over an hour in single: {drift:.3e}; the bile's \
         amount {bile_start:.6e} -> {bile_end:.6e} mM um^3"
    );
    assert!(bile_end > bile_start, "the cells excreted nothing");
    assert!(drift <= 1e-6, "{drift:e} per hour, above the design's gate");
    assert!(
        drift <= 1e-12,
        "{drift:e} per hour, above the rounding of double"
    );
}

#[test]
fn the_cells_refuse_a_bile_on_another_card() {
    // The blood's transport on the first card and the bile's on a second: the cells' kernel
    // would read the bile's buffers in the blood's context, so the cells are refused. Needs two
    // cards (`CUDA_VISIBLE_DEVICES` showing two); with one it says so and passes.
    let Some(dev) = cuda_or_skip() else { return };
    let other = match CudaDevice::open(1) {
        Ok(other) => other,
        Err(e) => {
            eprintln!("SKIP: no second CUDA device ({e})");
            return;
        }
    };
    let (spec, dir) = two_links();
    let model = Arc::new(CellModel::load(&spec, &fields(), &dir).unwrap());
    let fractions = tissue_fractions();
    let (problem, flow) = tissue_box(|i| fractions[i]);
    let options = VoxelOptions::default();
    let single = Precision::Single;
    let mut blood = on_cuda(
        &problem,
        &flow,
        &still_field(0.5),
        &options,
        BOX_SPLIT,
        &dev,
        single,
    );
    let mut bile = on_cuda(
        &bile_of(&problem),
        &flow,
        &still_bile(0.1),
        &options,
        BOX_SPLIT,
        &other,
        single,
    );
    let error = Cells::new(model, &mut [&mut blood, &mut bile], BILE, 1, single, None).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("the cells link the fields of transports on one device"),
        "{error}"
    );
}

/// The case of the SPT runs: set 10 beads at 1000 um with the study's infusion, the setup of the
/// SPT run of cells_run.rs.
fn spt_case() -> Case {
    Case::named("set10_beads_1000um_infusion")
}

/// The fields `S` and `P` of the SPT model (`common::cells::spt_fields`) as the SPT run of
/// cells_run.rs holds them: 0 at the start, `S` at 5 mM and `P` at 0 at the inflow tags of `case`.
fn spt_inflow(case: &Case) -> [FieldSpec; 2] {
    let held = |id: &str, inflow: f64| FieldSpec {
        id: id.into(),
        ..common::transport::field(0.0, true, &case.inflow_tags(), inflow)
    };
    [held("S", 5.0), held("P", 0.0)]
}

/// The SPT model of the lobule studies ([`spt_model_with`]): `S_ext` linked to the field `S`,
/// `P_ext` to `P`, both of the blood and in one law, which `S_ext` closes.
fn spt_model() -> CellModel {
    spt_model_with(&[])
}

#[test]
fn gpu_double_spt_cells_equal_the_cpu_to_1e_10() {
    // Set 10 beads at 1000 um with the SPT model (S_ext linked to the field S, held at 5 mM at
    // the terminals, P_ext to P: two links of the blood in one law, closed by S_ext), the cells
    // on the device in double against the CPU over 60 split steps of 1 s: the same split steps
    // and step attempts; both fields, the stored states and the amounts within 1e-10 of the
    // CPU's after every split step (the cell model's libm on the device differs from the host's
    // in the last bits); the states as written the CPU's `float`s or the next; the cells made P.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let model = Arc::new(spt_model());
    let case = spt_case();
    let perfused = Perfused::on(&dev, &case);
    let fields = spt_inflow(&case);
    let double = Precision::Double;
    let mut cpu: Vec<Transport> = fields.iter().map(|f| perfused.cpu_of(f)).collect();
    let mut gpu = perfused.gpus_of(&fields, &dev, double);
    let new = |transports: &mut [Transport]| {
        let mut linked = each(transports);
        Cells::new(Arc::clone(&model), &mut linked, 0.0, THREADS, double, None).unwrap()
    };
    let mut cpu_cells = new(&mut cpu);
    let mut gpu_cells = new(&mut gpu);
    assert!(matches!(gpu_cells, Cells::Cuda(_)));
    let mut worst = Worst::default();
    for s in 0..(END_S / SPLIT) as usize {
        let t = SPLIT * s as f64;
        split_step_of(&mut each(&mut cpu), &mut cpu_cells, t, SPLIT).unwrap();
        split_step_of(&mut each(&mut gpu), &mut gpu_cells, t, SPLIT).unwrap();
        worst.update((&gpu, &gpu_cells), (&cpu, &cpu_cells));
    }
    let (c, g) = (cpu_cells.stats(), gpu_cells.stats());
    let made = gpu[1].amounts().unwrap().tissue;
    eprintln!(
        "worst relative differences: the fields {:.3e}, stored {:.3e}, amounts {:.3e}; the \
         states as written: {} values a float from the CPU's; step attempts accepted {} / {}, \
         rejected {} / {} (GPU / CPU), projection {:.3e} / {:.3e}; P in the blood {made:.6e} \
         mM um^3",
        worst.blood,
        worst.stored,
        worst.amounts,
        worst.states_differing,
        g.accepted,
        c.accepted,
        g.rejected,
        c.rejected,
        g.projection,
        c.projection,
    );
    assert!(made > 0.0, "the cells made no P");
    assert_eq!(
        (g.split_steps, g.accepted, g.rejected),
        (c.split_steps, c.accepted, c.rejected),
        "the GPU's counts and the CPU's"
    );
    assert!(
        g.projection <= 1e-13 && c.projection <= 1e-13,
        "the GPU's projection {:e} and the CPU's {:e}",
        g.projection,
        c.projection
    );
    let all = [worst.blood, worst.stored, worst.amounts];
    assert!(all.iter().all(|&w| w <= 1e-10), "{worst:?}");
    assert!(worst.states_spacings <= 1.0, "{worst:?}");
}

#[test]
fn a_single_precision_spt_run_balances_exactly() {
    // The SPT model in single precision at rtol 1e-4, split steps of 5 s. P, whose own initial
    // and inflow concentrations are 0 (the scale of its fixed point for 1 mM), takes the scale of
    // S's, the largest inflow or initial concentration of its law, when the cells are made; each
    // field's fixed-point balance is 0 after every split step (the cells write each field back
    // into its own fixed point and book what they took there). First set 10 beads at 1000 um with
    // S held at 5 mM at the terminals over 600 s, where P stays below 0.3 mM; then the closed box
    // (no flow, no diffusion) over an hour, whose cells turn each voxel's S into P, which passes
    // 1 mM without leaving its fixed point's range. The box starts at S 10 mM: from 5 mM, P levels
    // off at 0.75 mM, its equilibrium with S in the model (measured over 3 h).
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let model = Arc::new(CellModel {
        rtol: 1e-4,
        ..spt_model()
    });
    let single = Precision::Single;
    let exponent = |t: &Transport| voxel::testing::fixed_amounts(t).unwrap().unwrap().0;
    let run = |mut transports: Vec<Transport>, what: &str, end: f64| -> f64 {
        let (s_own, p_own) = (exponent(&transports[0]), exponent(&transports[1]));
        let mut cells = Cells::new(
            Arc::clone(&model),
            &mut each(&mut transports),
            0.0,
            THREADS,
            single,
            None,
        )
        .unwrap();
        let (s_fed, p_fed) = (exponent(&transports[0]), exponent(&transports[1]));
        eprintln!(
            "{what}: the exponents of the fixed point S {s_own} -> {s_fed}, P {p_own} -> {p_fed} \
             (units of 2^-e mM um^3)"
        );
        assert!(
            p_own > s_own,
            "{what}: P's own scale is for 1 mM, S's for more"
        );
        assert_eq!((s_fed, p_fed), (s_own, s_own), "{what}: P takes S's scale");
        let mut p_max = 0.0f64;
        for s in 0..(end / BOX_SPLIT) as usize {
            let t = BOX_SPLIT * s as f64;
            split_step_of(&mut each(&mut transports), &mut cells, t, BOX_SPLIT).unwrap();
            for (field, transport) in ["S", "P"].iter().zip(transports.iter_mut()) {
                let fixed = transport.fixed_balance().unwrap();
                assert_eq!(fixed, Some(0), "{what}: {field} after split step {s}");
                transport.check_fixed_point().unwrap();
            }
            p_max = (transports[1].state().unwrap().into_iter()).fold(p_max, f64::max);
        }
        eprintln!(
            "{what}: {} split steps, both fixed-point balances 0 after each; P at most \
             {p_max:.4} mM",
            end / BOX_SPLIT
        );
        p_max
    };
    let case = spt_case();
    let perfused = Perfused::on(&dev, &case);
    let flowing = run(
        perfused.gpus_of(&spt_inflow(&case), &dev, single),
        "set 10",
        600.0,
    );
    assert!(flowing > 0.0, "the cells made no P");
    let fractions = tissue_fractions();
    let (problem, flow) = tissue_box(|i| fractions[i]);
    let still = |id: &str, initial: f64| FieldSpec {
        id: id.into(),
        ..still_field(initial)
    };
    let fields = [still("S", 10.0), still("P", 0.0)];
    let options = VoxelOptions::default();
    let boxed = fields_on_cuda(&problem, &flow, &fields, &options, BOX_SPLIT, &dev, single);
    let closed = run(boxed, "the closed box", 3600.0);
    assert!(closed > 1.0, "P stayed below 1 mM: {closed}");
}

#[test]
fn gpu_double_cells_with_a_link_in_no_law_equal_the_cpu_to_1e_10() {
    // The bolus of set 10 trees at 1000 um into ged, linked to a species S which decays in the
    // blood and is in no conservation law: ged takes what the model leaves in S, and the cells
    // book per fixed brick what they gave it each split step. On the device in double against
    // the CPU over 60 split steps of 1 s: the same step attempts; the blood and what the cells
    // gave ged within 1e-10 of the CPU's after every split step; the cells took agent.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let model = Arc::new(decaying_model("cells_cuda"));
    let case = cases().next().unwrap();
    let perfused = Perfused::on(&dev, &case);
    let double = Precision::Double;
    let mut cpu = [perfused.cpu()];
    let mut gpu = [perfused.gpu(&dev, double)];
    let mut cpu_cells = Cells::new(
        Arc::clone(&model),
        &mut each(&mut cpu),
        0.0,
        1,
        double,
        None,
    )
    .unwrap();
    let mut gpu_cells = Cells::new(
        Arc::clone(&model),
        &mut each(&mut gpu),
        0.0,
        1,
        double,
        None,
    )
    .unwrap();
    let mut worst = Worst::default();
    for s in 0..(END_S / SPLIT) as usize {
        let t = SPLIT * s as f64;
        split_step_of(&mut each(&mut cpu), &mut cpu_cells, t, SPLIT).unwrap();
        split_step_of(&mut each(&mut gpu), &mut gpu_cells, t, SPLIT).unwrap();
        worst.update((&gpu, &gpu_cells), (&cpu, &cpu_cells));
    }
    let (c, g) = (cpu_cells.stats(), gpu_cells.stats());
    let (on_cpu, on_gpu) = (cpu_cells.amounts().unwrap(), gpu_cells.amounts().unwrap());
    eprintln!(
        "worst relative differences: blood {:.3e}, amounts {:.3e}; step attempts accepted {} / \
         {} (GPU / CPU); the cells gave ged {:.6e} / {:.6e} mM um^3",
        worst.blood,
        worst.amounts,
        g.accepted,
        c.accepted,
        on_gpu.exchanged[0],
        on_cpu.exchanged[0]
    );
    assert!(on_cpu.coupled.is_empty() && on_cpu.exchanged.len() == 1);
    assert!(on_gpu.exchanged[0] < 0.0, "the cells took nothing");
    assert_eq!(
        (g.split_steps, g.accepted, g.rejected),
        (c.split_steps, c.accepted, c.rejected),
        "the GPU's counts and the CPU's"
    );
    assert!(worst.blood <= 1e-10 && worst.amounts <= 1e-10, "{worst:?}");
}

#[test]
fn a_single_precision_run_with_a_link_in_no_law_balances_with_what_the_cells_gave() {
    // The decaying S of the test above linked to ged in single precision at rtol 1e-4, the bolus
    // of set 10 trees at 1000 um over 60 split steps of 1 s: the transport's fixed-point balance
    // is 0 after every split step, and its balance in mM um^3 with what the cells gave it,
    // `amount - amount(0) - inflow + outflow - continuity - exchanged`, within 1e-12 of
    // `amount(0) + inflow`, the rounding of double sums: what the cells gave is the units they
    // wrote back less those they read, the transport's own.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let model = Arc::new(CellModel {
        rtol: 1e-4,
        ..decaying_model("cells_cuda")
    });
    let case = cases().next().unwrap();
    let perfused = Perfused::on(&dev, &case);
    let single = Precision::Single;
    let mut transport = perfused.gpu(&dev, single);
    let mut cells = Cells::new(model, &mut [&mut transport], 0.0, 1, single, None).unwrap();
    let held = |transport: &Transport| {
        let amounts = transport.amounts().unwrap();
        amounts.tissue + amounts.lumen
    };
    let start = held(&transport);
    let mut worst = 0.0f64;
    for s in 0..(END_S / SPLIT) as usize {
        split_step(&mut transport, &mut cells, SPLIT * s as f64, SPLIT).unwrap();
        assert_eq!(transport.fixed_balance().unwrap(), Some(0), "after {s}");
        let boundary = transport.boundary().unwrap();
        let (entered, left): (f64, f64) =
            (boundary.inflow.iter().sum(), boundary.outflow.iter().sum());
        let gave = cells.amounts().unwrap().exchanged[0];
        let balance = held(&transport) - start - entered + left - boundary.continuity - gave;
        worst = worst.max(balance.abs() / (start + entered));
    }
    let gave = cells.amounts().unwrap().exchanged[0];
    eprintln!("the worst balance with what the cells gave {worst:.3e}; they gave {gave:.6e}");
    assert!(gave < 0.0, "the cells took nothing");
    assert!(worst <= 1e-12, "{worst:e}");
}

/// The fixed-point exponent of each of `transports` (single precision).
fn exponents(transports: &[&mut Transport]) -> Vec<i32> {
    (transports.iter())
        .map(|t| voxel::testing::fixed_amounts(t).unwrap().unwrap().0)
        .collect()
}

#[test]
fn the_cells_refuse_fields_of_the_blood_on_two_flows_and_change_nothing() {
    // The SPT model's S and P on the closed box in single precision, each transport on flows of
    // its own (two builds, where a run builds one per phase): the kernel reads the fields of the
    // blood at the cells' own slots, so the cells are refused naming P, before anything is
    // allocated and before P's fixed point takes the scale of S's 5 mM.
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let model = Arc::new(spt_model());
    let fractions = tissue_fractions();
    let (problem, flow) = tissue_box(|i| fractions[i]);
    let options = VoxelOptions::default();
    let single = Precision::Single;
    let still = |id: &str, initial: f64| FieldSpec {
        id: id.into(),
        ..still_field(initial)
    };
    let on = |field: &FieldSpec| on_cuda(&problem, &flow, field, &options, BOX_SPLIT, &dev, single);
    let (mut s, mut p) = (on(&still("S", 5.0)), on(&still("P", 0.0)));
    let mut transports = [&mut s, &mut p];
    let (before, bytes) = (exponents(&transports), dev.live_bytes());
    let error = Cells::new(model, &mut transports, 0.0, 1, single, None).unwrap_err();
    assert_eq!(
        error.to_string(),
        "the cells link the fields of the blood on one flows, got the field 'P' on other flows"
    );
    assert_eq!(dev.live_bytes(), bytes, "the cells allocated");
    assert_eq!(exponents(&transports), before, "a transport changed");
}

#[test]
fn the_cells_refuse_fields_of_the_bile_on_two_flows_and_change_nothing() {
    // A model of two links of the bile (B1, fed by the blood's S, and B2, which decays) on the
    // closed box in single precision, the two fields of the bile each on bile flows of their own:
    // the cells read the bile through one map of slots, so they are refused naming B2, before
    // anything is allocated and before the fed fields' fixed points take their scale.
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let model = Arc::new(two_biles_model("cells_cuda"));
    let fractions = tissue_fractions();
    let (problem, flow) = tissue_box(|i| fractions[i]);
    let bile_problem = bile_of(&problem);
    let options = VoxelOptions::default();
    let single = Precision::Single;
    let mut blood = on_cuda(
        &problem,
        &flow,
        &still_field(0.5),
        &options,
        BOX_SPLIT,
        &dev,
        single,
    );
    let [b1, b2] = two_bile_fields(0.0);
    let on_bile = |field: &FieldSpec| {
        on_cuda(
            &bile_problem,
            &flow,
            field,
            &options,
            BOX_SPLIT,
            &dev,
            single,
        )
    };
    let (mut b1, mut b2) = (on_bile(&b1), on_bile(&b2));
    let mut transports = [&mut blood, &mut b1, &mut b2];
    let (before, bytes) = (exponents(&transports), dev.live_bytes());
    let error = Cells::new(model, &mut transports, BILE, 1, single, None).unwrap_err();
    assert_eq!(
        error.to_string(),
        "the cells link the fields of the bile on one flows, got the field 'B2' on other flows"
    );
    assert_eq!(dev.live_bytes(), bytes, "the cells allocated");
    assert_eq!(exponents(&transports), before, "a transport changed");
}

#[test]
fn the_cells_refuse_a_field_on_other_flows_than_its_own() {
    // The SPT model's S of one transport taken on the flows of P's transport (each built on its
    // own flows), which `Cells::new` never does but the device's cells check: the field's arrays
    // are not those of the flows' slots, so the cells are refused naming S, before anything is
    // allocated.
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let model = Arc::new(spt_model());
    let fractions = tissue_fractions();
    let (problem, flow) = tissue_box(|i| fractions[i]);
    let options = VoxelOptions::default();
    let still = |id: &str, initial: f64| FieldSpec {
        id: id.into(),
        ..still_field(initial)
    };
    let double = Precision::Double;
    let on = |field: &FieldSpec| on_cuda(&problem, &flow, field, &options, BOX_SPLIT, &dev, double);
    let (s, p) = (on(&still("S", 5.0)), on(&still("P", 0.0)));
    let bytes = dev.live_bytes();
    let error =
        voxel::testing::device_cells_of(model, &[(&s, &p), (&p, &p)], 0.0, None).unwrap_err();
    assert_eq!(
        error.to_string(),
        "the cells link the field of a transport on its own flows, got the field 'S' of other flows"
    );
    assert_eq!(dev.live_bytes(), bytes, "the cells allocated");
}

/// The bits of a run of the cells of the two independent laws ([`independent_laws_model`]) on
/// `dev` in single precision over [`END_S`] in split steps of [`SPLIT`] s, the fields `S` and `Q`
/// held at 0.5 and 1 mM at the inflow tags of set 10 beads at 1000 um: both fields, the stored
/// states, the amounts and the counts after every ten split steps. Asserts each field's
/// fixed-point balance 0 after every split step.
fn two_laws_bits(dev: &CudaDevice, perfused: &Perfused, case: &Case) -> Vec<u64> {
    let model = Arc::new(CellModel {
        rtol: 1e-4,
        ..independent_laws_model("cells_cuda", &["S", "Q"])
    });
    let held = |id: &str, inflow: f64| FieldSpec {
        id: id.into(),
        ..common::transport::field(0.0, true, &case.inflow_tags(), inflow)
    };
    let fields = [held("S", 0.5), held("Q", 1.0)];
    let single = Precision::Single;
    let mut transports = perfused.gpus_of(&fields, dev, single);
    let mut cells = Cells::new(
        model,
        &mut each(&mut transports),
        0.0,
        THREADS,
        single,
        None,
    )
    .unwrap();
    let mut bits = Vec::new();
    for s in 0..(END_S / SPLIT) as usize {
        split_step_of(
            &mut each(&mut transports),
            &mut cells,
            SPLIT * s as f64,
            SPLIT,
        )
        .unwrap();
        for (id, transport) in ["S", "Q"].iter().zip(&transports) {
            assert_eq!(
                transport.fixed_balance().unwrap(),
                Some(0),
                "{id} after {s}"
            );
        }
        if (s + 1) % 10 == 0 {
            for transport in &transports {
                bits.extend(transport.state().unwrap().iter().map(|u| u.to_bits()));
            }
            for values in cells.stored().unwrap() {
                bits.extend(values.iter().map(|y| y.to_bits()));
            }
            let amounts = cells.amounts().unwrap();
            assert_eq!(amounts.coupled.len(), 2, "two closing links");
            bits.extend(amounts.states.iter().map(|x| x.to_bits()));
            bits.extend(amounts.coupled.iter().map(|x| x.to_bits()));
            let stats = cells.stats();
            bits.extend([stats.split_steps, stats.accepted, stats.rejected]);
            bits.push(stats.projection.to_bits());
        }
    }
    let coupled = cells.amounts().unwrap().coupled;
    eprintln!(
        "the cells hold {:.6e} of S and {:.6e} of Q",
        coupled[0], coupled[1]
    );
    assert!(coupled.iter().all(|&c| c > 0.0), "{coupled:?}");
    bits
}

#[test]
fn a_single_precision_run_of_two_closing_laws_balances_exactly_and_repeats_its_bits() {
    // Two independent laws, S + Sc and Q + Qc, each closed by its own field of the blood, on set
    // 10 beads at 1000 um in single precision: each closing field's fixed-point balance is 0
    // after every split step, and two runs give the same bits (the fields, the states, the
    // amounts and the counts).
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let case = spt_case();
    let perfused = Perfused::on(&dev, &case);
    let first = two_laws_bits(&dev, &perfused, &case);
    let second = two_laws_bits(&dev, &perfused, &case);
    eprintln!("{} values compared", first.len());
    assert!(first == second, "two runs differ");
}

#[test]
fn the_cells_kernels_take_no_local_memory_whatever_their_links() {
    // The kernels of the cells with 1, 2 and 3 links (the gadoxetate model, the SPT model, three
    // independent laws) in either precision take no local memory, which the driver would reserve
    // for every thread the device holds at once and which slows the split step: the coupling
    // indexes what it keeps per state and per link at compile-time indices alone (`cell_for`).
    // An index known only at run time put 56 bytes per thread of the gadoxetate model's in single
    // into local memory, and its split steps of set 10 at 100 um took 14 % longer.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let models = [
        ("gadoxetate, 1 link", gadoxetate().0),
        ("SPT, 2 links", spt_model()),
        (
            "three laws, 3 links",
            independent_laws_model("cells_cuda", &["S", "Q", "R"]),
        ),
    ];
    for (name, model) in &models {
        for precision in [Precision::Single, Precision::Double] {
            let local = voxel::cells::kernels_local_bytes(model, &dev, precision).unwrap();
            eprintln!("{name} in {precision:?}: local bytes per thread {local:?}");
            for (kernel, bytes) in &local {
                assert_eq!(*bytes, 0, "{name} in {precision:?}: {kernel}");
            }
        }
    }
}

/// The closed box (no flow, no diffusion) of the SPT model with the conversion S2PT at 100
/// mmol/min/l, S at `s` mM and P at 5 mM, on the CPU (`dev` `None`) or on `dev` in `precision`:
/// the transports of S and P, the box's tissue fractions [`tissue_fractions`].
fn drained_box(dev: Option<&CudaDevice>, s: f64, precision: Precision) -> Vec<Transport> {
    let fractions = tissue_fractions();
    let (problem, flow) = tissue_box(|i| fractions[i]);
    let still = |id: &str, initial: f64| FieldSpec {
        id: id.into(),
        ..still_field(initial)
    };
    let fields = [still("S", s), still("P", 5.0)];
    let options = VoxelOptions::default();
    match dev {
        Some(dev) => fields_on_cuda(
            &problem, &flow, &fields, &options, BOX_SPLIT, dev, precision,
        ),
        None => (fields.iter())
            .map(|f| Transport::new(plan_at(&problem, &flow, f, &options, BOX_SPLIT), THREADS))
            .collect::<Result<_, _>>()
            .unwrap(),
    }
}

#[test]
fn a_drained_closing_link_keeps_the_law_on_the_gpu() {
    // Important 1 of PR 1's review on the device: S used up in the blood (1e-5 mM, the usual
    // regime of the lobule) and P at 5 mM, the conversion S2PT fast enough (100 mmol/min/l) that
    // Rodas3 undershoots a species of the law below 0 (cells.rs measures it per voxel). Each law
    // state but the closing link scaled by T / s leaves S_ext's remainder T S_ext / s >= 0; were
    // P_ext left out of the projection, its share of the clamp's excess would make the remainder
    // negative, read as 0, and the law grow. In double the law of the box, S + P + the cells'
    // amount of it, holds to 1e-15 of itself over six split steps on the CPU and on the device;
    // in single each field's fixed-point balance is 0 after every split step.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let model = Arc::new(spt_model_with(&[("S2PT_Vmax", 1e2)]));
    let law = |transports: &[Transport], cells: &Cells| {
        transports[0].amounts().unwrap().tissue
            + model.link_weight(1) * transports[1].amounts().unwrap().tissue
            + cells.amounts().unwrap().coupled[0]
    };
    let double = Precision::Double;
    for (what, on) in [("the device", Some(&dev)), ("the CPU", None)] {
        let mut transports = drained_box(on, 1e-5, double);
        let mut cells = Cells::new(
            Arc::clone(&model),
            &mut each(&mut transports),
            0.0,
            THREADS,
            double,
            None,
        )
        .unwrap();
        let before = law(&transports, &cells);
        for s in 0..6 {
            let t = BOX_SPLIT * s as f64;
            split_step_of(&mut each(&mut transports), &mut cells, t, BOX_SPLIT).unwrap();
        }
        let after = law(&transports, &cells);
        let relative = ((after - before) / before).abs();
        let least = (transports[0].state().unwrap().into_iter()).fold(f64::INFINITY, f64::min);
        eprintln!(
            "{what}: the law {before:.12e} -> {after:.12e} mM um^3 ({relative:.3e}); S at least \
             {least:e} mM"
        );
        assert!(least >= 0.0, "{what}: S {least:e}");
        assert!(relative <= 1e-15, "{what}: {relative:e}");
    }
    let single = Precision::Single;
    let mut transports = drained_box(Some(&dev), 1e-5, single);
    let mut cells = Cells::new(
        Arc::clone(&model),
        &mut each(&mut transports),
        0.0,
        THREADS,
        single,
        None,
    )
    .unwrap();
    for s in 0..6 {
        let t = BOX_SPLIT * s as f64;
        split_step_of(&mut each(&mut transports), &mut cells, t, BOX_SPLIT).unwrap();
        for (field, transport) in ["S", "P"].iter().zip(transports.iter_mut()) {
            assert_eq!(
                transport.fixed_balance().unwrap(),
                Some(0),
                "{field} after split step {s}"
            );
            transport.check_fixed_point().unwrap();
        }
    }
}

#[test]
fn a_field_twice_its_closing_fields_pool_takes_a_scale_for_it_and_balances_exactly() {
    // Minor 2 of PR 1's review: the law `2 S + 2 Sc + P` (`doubling_model`), S at 5 mM and P at 0
    // in the closed box in single precision. P, which does not close the law, can reach twice S's
    // concentration in S's units: its fixed point takes the scale of 10 mM, one exponent below
    // S's for 5 mM (same storage and flows), when the cells are made. Over an hour the cells turn
    // S into P, which passes S's 5 mM without leaving its fixed point's range; each field's
    // fixed-point balance is 0 after every split step.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let model = Arc::new(CellModel {
        rtol: 1e-4,
        ..doubling_model("cells_cuda")
    });
    let law = model.links[0].law.unwrap();
    let weight = |k: usize| {
        (model.laws[law].states.iter())
            .find(|&&(s, _)| s == k)
            .unwrap()
            .1
    };
    let ratio = weight(model.links[0].state) / weight(model.links[1].state);
    assert_eq!(ratio, 2.0, "the law {:?}", model.laws[law].states);
    let fractions = tissue_fractions();
    let (problem, flow) = tissue_box(|i| fractions[i]);
    let still = |id: &str, initial: f64| FieldSpec {
        id: id.into(),
        ..still_field(initial)
    };
    let fields = [still("S", 5.0), still("P", 0.0)];
    let options = VoxelOptions::default();
    let single = Precision::Single;
    let mut transports =
        fields_on_cuda(&problem, &flow, &fields, &options, BOX_SPLIT, &dev, single);
    let exponent = |t: &Transport| voxel::testing::fixed_amounts(t).unwrap().unwrap().0;
    let s_own = exponent(&transports[0]);
    let mut cells = Cells::new(
        Arc::clone(&model),
        &mut each(&mut transports),
        0.0,
        THREADS,
        single,
        None,
    )
    .unwrap();
    let (s_fed, p_fed) = (exponent(&transports[0]), exponent(&transports[1]));
    eprintln!("the exponents of the fixed point: S {s_own} -> {s_fed}, P -> {p_fed}");
    assert_eq!(
        (s_fed, p_fed),
        (s_own, s_own - 1),
        "P takes the scale of 10 mM"
    );
    let mut p_max = 0.0f64;
    for s in 0..(3600.0 / BOX_SPLIT) as usize {
        let t = BOX_SPLIT * s as f64;
        split_step_of(&mut each(&mut transports), &mut cells, t, BOX_SPLIT).unwrap();
        for (field, transport) in ["S", "P"].iter().zip(transports.iter_mut()) {
            let fixed = transport.fixed_balance().unwrap();
            assert_eq!(fixed, Some(0), "{field} after split step {s}");
            transport.check_fixed_point().unwrap();
        }
        p_max = (transports[1].state().unwrap().into_iter()).fold(p_max, f64::max);
    }
    eprintln!("P at most {p_max:.4} mM");
    assert!(p_max > 5.0, "P stayed below S's 5 mM: {p_max}");
}

#[test]
fn gpu_double_zonated_cells_equal_the_cpu_to_1e_10() {
    // The SPT study mapped to the 2D lobule at 10 um: `position` and `protein_ext` tables over
    // the zonation, a value per voxel, which the device keeps per slot. The cells on the device in
    // double against the CPU over ten split steps of the study's 120 s at its step of 10 s: each
    // cell's mapped values the CPU's bits, the same split steps and step attempts, the fields,
    // the stored states and the amounts within 1e-10 of the CPU's after every split step.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let (_, voxels, problem, study) = on_threads(THREADS, || common::lobule::spt_lobule(10.0));
    let cells = study.cells.as_ref().unwrap();
    let model = CellModel::load(cells, &study.fields, &common::lobule::lobules_dir()).unwrap();
    let model = Arc::new(model);
    let options = VoxelOptions::default();
    let (dt, split) = (study.time.dt, cells.split_step);
    let double = Precision::Double;
    let flow = on_threads(THREADS, || {
        let cpu = Device::Cpu { threads: THREADS };
        perfusion::solve(&problem, &cpu, double, PERFUSION_RTOL).unwrap()
    });
    let mut cpu: Vec<Transport> = (study.fields.iter())
        .map(|f| Transport::new(plan_at(&problem, &flow, f, &options, dt), THREADS).unwrap())
        .collect();
    let mut gpu = on_threads(THREADS, || {
        fields_on_cuda(&problem, &flow, &study.fields, &options, dt, &dev, double)
    });
    let map = Some(voxels.zonation.as_slice());
    let new = |transports: &mut [Transport]| {
        let mut linked = each(transports);
        Cells::new(Arc::clone(&model), &mut linked, 0.0, THREADS, double, map).unwrap()
    };
    let mut cpu_cells = new(&mut cpu);
    let mut gpu_cells = new(&mut gpu);
    assert!(matches!(gpu_cells, Cells::Cuda(_)));
    let (g, c) = (
        gpu_cells.mapped_values().unwrap(),
        cpu_cells.mapped_values().unwrap(),
    );
    assert_eq!(g.len(), 2, "position and protein_ext");
    for (a, e) in g.iter().zip(&c) {
        let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<u64>>();
        assert_eq!(bits(a), bits(e), "the mapped values per voxel");
    }
    let mut worst = Worst::default();
    for s in 0..10 {
        let t = split * s as f64;
        split_step_of(&mut each(&mut cpu), &mut cpu_cells, t, split).unwrap();
        split_step_of(&mut each(&mut gpu), &mut gpu_cells, t, split).unwrap();
        worst.update((&gpu, &gpu_cells), (&cpu, &cpu_cells));
    }
    let (c, g) = (cpu_cells.stats(), gpu_cells.stats());
    let made = gpu[1].amounts().unwrap().tissue;
    eprintln!(
        "worst relative differences: the fields {:.3e}, stored {:.3e}, amounts {:.3e}; step \
         attempts accepted {} / {}, rejected {} / {} (GPU / CPU); P in the blood {made:.6e} \
         mM um^3",
        worst.blood, worst.stored, worst.amounts, g.accepted, c.accepted, g.rejected, c.rejected,
    );
    assert!(made > 0.0, "the cells made no P");
    assert_eq!(
        (g.split_steps, g.accepted, g.rejected),
        (c.split_steps, c.accepted, c.rejected),
        "the GPU's counts and the CPU's"
    );
    let all = [worst.blood, worst.stored, worst.amounts];
    assert!(all.iter().all(|&w| w <= 1e-10), "{worst:?}");
}

/// The SPT study mapped to the 2D lobule at 10 um, perfused in double on the CPU: its voxels,
/// its cell model at `rtol`, its fields S and P on `dev` in `precision` at the study's step, and
/// the study's split step.
fn zonated_lobule_on(
    dev: &CudaDevice,
    precision: Precision,
    rtol: f64,
) -> (
    voxel::lobule::LobuleVoxels,
    Arc<CellModel>,
    Vec<Transport>,
    PlanSizes,
    f64,
) {
    let (_, voxels, problem, study) = on_threads(THREADS, || common::lobule::spt_lobule(10.0));
    let cells = study.cells.as_ref().unwrap();
    let model = CellModel::load(cells, &study.fields, &common::lobule::lobules_dir()).unwrap();
    let model = Arc::new(CellModel { rtol, ..model });
    let flow = on_threads(THREADS, || {
        let cpu = Device::Cpu { threads: THREADS };
        perfusion::solve(&problem, &cpu, Precision::Double, PERFUSION_RTOL).unwrap()
    });
    let options = VoxelOptions::default();
    let transports = on_threads(THREADS, || {
        fields_on_cuda(
            &problem,
            &flow,
            &study.fields,
            &options,
            study.time.dt,
            dev,
            precision,
        )
    });
    (
        voxels,
        model,
        transports,
        PlanSizes::of(&problem),
        cells.split_step,
    )
}

#[test]
fn the_device_cells_refuse_a_mapped_model_without_a_map() {
    // The device's cells themselves, with no check of Cells::new before theirs: the SPT model's
    // tables over the zonation without a map are refused naming the parameters, before anything
    // reads a buffer the device does not have; the device then still makes the cells with the
    // map.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let (voxels, model, mut transports, _, _) = zonated_lobule_on(&dev, Precision::Double, 1e-6);
    let (s, p) = (&transports[0], &transports[1]);
    let error = voxel::testing::device_cells_of(Arc::clone(&model), &[(s, s), (p, s)], 0.0, None)
        .unwrap_err();
    assert!(matches!(error, VoxelError::Contract(_)), "{error}");
    assert!(
        error
            .to_string()
            .contains("'position', 'protein_ext' are tables over a map"),
        "{error}"
    );
    let map = Some(voxels.zonation.as_slice());
    let cells = Cells::new(
        model,
        &mut each(&mut transports),
        0.0,
        1,
        Precision::Double,
        map,
    );
    assert!(matches!(cells, Ok(Cells::Cuda(_))));
}

#[test]
fn the_zonated_cells_hold_the_bytes_of_their_buffers_and_give_them_back() {
    // The SPT model's cells on the 2D lobule at 10 um with their two tables over the zonation, a
    // value of each per slot in REAL: the bytes their buffers hold, the mapped values' among
    // them, are those counted ([`cells_buffers`]) in both precisions, all given back when they
    // are dropped.
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    for precision in [Precision::Single, Precision::Double] {
        let (voxels, model, mut transports, sizes, _) = zonated_lobule_on(&dev, precision, 1e-4);
        assert_eq!(model.mapped_count(), 2, "position and protein_ext");
        let before = dev.live_bytes();
        let map = Some(voxels.zonation.as_slice());
        let cells = Cells::new(
            Arc::clone(&model),
            &mut each(&mut transports),
            0.0,
            1,
            precision,
            map,
        )
        .unwrap();
        let buffers = cells_buffers(&sizes, &model, precision);
        let counted: u64 = buffers.iter().sum();
        let mapped = (if precision == Precision::Single { 4 } else { 8 }) * 2 * sizes.cells;
        eprintln!(
            "{precision:?}: {} cells, the buffers {counted} bytes, the mapped values {mapped}",
            sizes.cells
        );
        assert!(buffers.contains(&mapped), "{buffers:?}");
        assert_eq!(dev.live_bytes() - before, counted, "{precision:?}");
        if precision == Precision::Single {
            // Per cell of a grid of 2e8 voxels, all cells: above the budget of a model without
            // mapped parameters, within this model's, which adds the two values per cell.
            let large = PlanSizes {
                voxels: 200_000_000,
                dims: [1000, 1000, 200],
                cells: 200_000_000,
                ..sizes
            };
            let per_cell = cells_bytes(&large, &model, precision) as f64 / large.cells as f64;
            let budget = cells_bytes_per_voxel_max(&model);
            eprintln!("the zonated SPT cells: {per_cell:.3} bytes per cell, budget {budget}");
            assert_eq!(budget, CELLS_BYTES_PER_VOXEL_MAX + 2 * 4);
            assert!(per_cell > CELLS_BYTES_PER_VOXEL_MAX as f64, "{per_cell}");
            assert!(per_cell <= budget as f64, "{per_cell}");
        }
        drop(cells);
        assert_eq!(
            dev.live_bytes(),
            before,
            "{precision:?}: the cells freed all"
        );
    }
}

#[test]
fn a_single_precision_zonated_run_balances_exactly() {
    // The SPT study on the 2D lobule at 10 um in single precision at rtol 1e-4, its cells taking
    // `position` and `protein_ext` at their voxel's zonation, S held at 5 mM at the portal walls:
    // over ten split steps of the study's 120 s, each field's fixed-point balance is 0 after every
    // split step and its values stay within their fixed point's range; the cells make P.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let single = Precision::Single;
    let (voxels, model, mut transports, _, split) = zonated_lobule_on(&dev, single, 1e-4);
    let map = Some(voxels.zonation.as_slice());
    let mut cells =
        Cells::new(model, &mut each(&mut transports), 0.0, THREADS, single, map).unwrap();
    for s in 0..10 {
        let t = split * s as f64;
        split_step_of(&mut each(&mut transports), &mut cells, t, split).unwrap();
        for (field, transport) in ["S", "P"].iter().zip(transports.iter_mut()) {
            assert_eq!(
                transport.fixed_balance().unwrap(),
                Some(0),
                "{field} after split step {s}"
            );
            transport.check_fixed_point().unwrap();
        }
    }
    let made = transports[1].amounts().unwrap().tissue;
    eprintln!("ten split steps, both fixed-point balances 0 after each; P {made:.6e} mM um^3");
    assert!(made > 0.0, "the cells made no P");
}
