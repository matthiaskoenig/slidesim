//! The observation on a CUDA device ([`voxel::observe`]): set 10 in the trees and the beads mode
//! at 1000 and 400 um, its transport on the device and on the CPU at the same state. In double the
//! region amounts and the CT are the CPU's bits and the MRI within 1e-13 of the CPU's (its `exp`);
//! the images made on the device from a level 0 written there are the host's levels of that level
//! 0; with two and three fields the region sums are the CPU's bits too; two observations give the
//! same bits; a CUDA run with the cells observes the regions, the MRI and the CT within 1e-10 of
//! the CPU's run; at 400 and at 100 um the observation takes of the driver no more than it counts.
//!
//! Each test needs a CUDA device: without one it prints `SKIP: no CUDA device` and passes, and
//! fails where `VOXSTRATA_REQUIRE_CUDA=1` ([`voxel::testing::cuda_or_skip`]).

mod common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use common::bile::{BILE_RTOL, bile_field, set_10_bile, set_10_phases};
use common::cells::{BILE, fields as link_fields, gadoxetate, two_laws_model, two_links};
use common::observe::{four_regions, observed_study, options};
use common::reference::{Case, DEFAULT_DT};
use common::studies::scratch;
use common::sweep::{fields_on_cuda, on_cuda, random_state};
use common::transport::set_10;
use contracts::{
    FieldSpec, MriAgent, MriProtocol, PERFUSION_RTOL, Precision, Shares, VoxelOptions, VoxelRegion,
    VoxelSummary,
};
use serde_json::{Value, json};
use voxel::cells::{CellModel, Cells, PhaseShares};
use voxel::cuda::memory::{observe_buffers, observe_bytes};
use voxel::observe::{ImageWeight, Observation, RegionSums};
use voxel::perfusion::{self, PerfusionSolution};
use voxel::reduce::{Accumulator, Neumaier};
use voxel::run::{DeviceChoice, RunOptions, SUMMARY_FILE, run, run_with};
use voxel::store::{OutputPlan, RESULT_STORE};
use voxel::testing::cuda_or_skip;
use voxel::transport::{Transport, TransportPlan};
use voxel::{CudaDevice, Device, PerfusionProblem, VoxelError};
use zarrs::array::Array;
use zarrs::filesystem::FilesystemStore;

/// The threads of the host's work: the problems, the plans, the CPU's sweep and cells, the runs.
const THREADS: usize = 8;

/// The split step of the cells in s.
const SPLIT: f64 = 1.0;

/// `f` on a pool of `threads` threads.
fn on_threads<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(f)
}

/// The bolus cases of set 10: the trees and the beads at 1000 and 400 um.
fn cases() -> impl Iterator<Item = Case> {
    Case::ALL.into_iter().filter(|c| c.bolus)
}

/// The bolus case of set 10 trees at 400 um.
fn trees_400() -> Case {
    Case::named("set10_trees_400um_bolus")
}

/// Set 10 of a case perfused on the device in double, with the case's bolus and the four
/// regions, MRI at level 1 and CT (the agent's cell species `ged` where with the cells).
struct Perfused {
    /// The problem.
    problem: PerfusionProblem,
    /// Its perfusion, in double.
    flow: PerfusionSolution,
    /// The study's field.
    field: FieldSpec,
    /// The case's options with the observation's.
    options: VoxelOptions,
}

impl Perfused {
    /// The plan of `voxel.images` `images` for one output time, 0, over the images of
    /// `observation` on the problem's grid.
    fn plan(&self, images: Value, observation: &Observation) -> OutputPlan {
        let options: VoxelOptions = serde_json::from_value(json!({ "images": images })).unwrap();
        let levels = contracts::level_dims(self.problem.grid.dims).len();
        let (names, mri_level) = (observation.images(), observation.mri_level());
        OutputPlan::new(&options, &[0.0], &names, levels, mri_level).unwrap()
    }

    /// The plan of every image of `observation` from level 0 at one output time, 0.
    fn every_image(&self, observation: &Observation) -> OutputPlan {
        self.plan(json!([]), observation)
    }

    /// Set 10 of `case` perfused on `dev`, the observation's agent with the cell species `ged`
    /// where `cells`, on the host's [`THREADS`] threads.
    fn on(dev: &CudaDevice, case: &Case, cells: bool) -> Perfused {
        on_threads(THREADS, || {
            let (spec, perfusion_spec, field, raw) = set_10(case.mode, case.voxel_um);
            let problem = PerfusionProblem::assemble(&spec, &perfusion_spec, &raw).unwrap();
            let device = Device::Cuda(dev.clone());
            let flow =
                perfusion::solve(&problem, &device, Precision::Double, PERFUSION_RTOL).unwrap();
            let observed = options(1, cells, four_regions());
            let options = VoxelOptions {
                regions: observed.regions,
                mri: observed.mri,
                ct: observed.ct,
                ..case.options()
            };
            Perfused {
                problem,
                flow,
                field,
                options,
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
    /// `precision`.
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

    /// The observation of the options with the cell model `model`, its arrays on `dev` in
    /// `precision`.
    fn observation(
        &self,
        dev: &CudaDevice,
        model: Option<&CellModel>,
        precision: Precision,
    ) -> Observation {
        let observation = self.host_observation(model);
        observation.on_device(dev, precision).unwrap();
        observation
    }

    /// The observation of the options with the cell model `model`, on the host alone.
    fn host_observation(&self, model: Option<&CellModel>) -> Observation {
        on_threads(THREADS, || {
            let fields = std::slice::from_ref(&self.field);
            Observation::new(&self.problem, None, &self.options, fields, model).unwrap()
        })
    }
}

/// The same random state of the seed `seed` on each of `transports`: the blood and the lumen.
fn randomize(transports: &mut [&mut Transport], seed: u64) {
    let n = transports[0].cells();
    let state = random_state(n, seed);
    for transport in transports {
        transport.set_state(&state).unwrap();
    }
}

/// The curves, the MRI and the CT per voxel and the images of the snapshot of `observation` of
/// `transport` and `cells` now, on the host's [`THREADS`] threads.
struct Taken {
    /// The curves by their names.
    curves: Vec<(String, f64)>,
    /// The MRI signal per voxel.
    mri: Vec<f64>,
    /// The CT attenuation per voxel.
    ct: Vec<f64>,
    /// The images at an output time of every level: the name, the weight and the levels.
    images: Vec<(String, ImageWeight, Vec<Vec<f32>>)>,
    /// The sums the curves are made of, with their compensations.
    sums: RegionSums,
}

/// [`Taken`] of `observation` over `transport` and `cells`, the images `plan` writes at its
/// output time 0.
fn take(
    observation: &Observation,
    transport: &Transport,
    cells: Option<&Cells>,
    plan: &OutputPlan,
) -> Taken {
    take_all(observation, &[transport], cells, plan)
}

/// [`Taken`] of `observation` over the transports `transports` (one per field) and `cells`, the
/// images `plan` writes at its output time 0.
fn take_all(
    observation: &Observation,
    transports: &[&Transport],
    cells: Option<&Cells>,
    plan: &OutputPlan,
) -> Taken {
    on_threads(THREADS, || {
        let now = observation.at(transports, cells).unwrap();
        let curves = observation.names().into_iter();
        let curves = curves.zip(now.curves().unwrap()).collect();
        let sums = now.sums().unwrap();
        let signals = now.signals().unwrap();
        let mut images = Vec::new();
        now.images(plan, 0, &mut |image| {
            images.push((image.name, image.weight, image.levels.wait()?));
            Ok(())
        })
        .unwrap();
        Taken {
            curves,
            mri: signals.mri.unwrap(),
            ct: signals.ct.unwrap(),
            images,
            sums,
        }
    })
}

/// The bits of `values`.
fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|x| x.to_bits()).collect()
}

/// The bits of the running sum and the compensation of `sum`.
fn parts_bits(sum: Neumaier) -> (u64, u64) {
    let (s, c) = sum.parts();
    (s.to_bits(), c.to_bits())
}

#[test]
fn gpu_region_amounts_equal_the_cpu_bit_for_bit_in_double() {
    // The same random blood and lumen on the CPU and the device in double: every sum of a
    // region's quantity but the MRI signal's (no libm in them), its running sum and its
    // compensation each, and the sums of the pieces outside the box are the CPU's bits, so the
    // bricks are combined in the CPU's order; every region's amounts and means and the CT's
    // means are the CPU's bits, the MRI's means within 1e-13 of the CPU's.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    for case in cases() {
        let name = case.name();
        let perfused = Perfused::on(&dev, &case, false);
        let (mut cpu, mut gpu) = (perfused.cpu(), perfused.gpu(&dev, Precision::Double));
        randomize(&mut [&mut cpu, &mut gpu], 11);
        let observation = perfused.observation(&dev, None, Precision::Double);
        let (on_cpu, on_gpu) = (
            take(
                &observation,
                &cpu,
                None,
                &perfused.every_image(&observation),
            ),
            take(
                &observation,
                &gpu,
                None,
                &perfused.every_image(&observation),
            ),
        );
        let (sums_cpu, sums_gpu) = (&on_cpu.sums, &on_gpu.sums);
        assert_eq!(sums_cpu.regions.len(), sums_gpu.regions.len());
        // Per region the field's four quantities, then the MRI's sum and count and the CT's.
        let q = sums_cpu.regions.len() / 5;
        assert_eq!(q, 4 + 2 + 2, "{name}");
        for (i, (c, g)) in sums_cpu.regions.iter().zip(&sums_gpu.regions).enumerate() {
            let (r, k) = (i / q, i % q);
            if k == q - 4 {
                let (c, g) = (c.value(), g.value());
                assert!(
                    (g - c).abs() <= 1e-13 * c.abs(),
                    "{name}: region {r}, the MRI's sum"
                );
            } else {
                assert_eq!(
                    parts_bits(*g),
                    parts_bits(*c),
                    "{name}: region {r}, quantity {k}"
                );
            }
        }
        assert_eq!(sums_cpu.outside.len(), 1);
        for (c, g) in sums_cpu.outside[0].iter().zip(&sums_gpu.outside[0]) {
            assert_eq!(
                parts_bits(*g),
                parts_bits(*c),
                "{name}: the pieces outside the box"
            );
        }
        let (on_cpu, on_gpu) = (on_cpu.curves, on_gpu.curves);
        assert_eq!(on_cpu.len(), on_gpu.len());
        assert!(on_cpu.len() > 5 * 4, "{name}: {} curves", on_cpu.len());
        let mut worst_mri = 0.0f64;
        for ((curve, c), (_, g)) in on_cpu.iter().zip(&on_gpu) {
            if curve.ends_with(".mri") {
                worst_mri = worst_mri.max((g - c).abs() / c.abs());
                assert!((g - c).abs() <= 1e-13 * c.abs(), "{name}: {curve} {g} {c}");
            } else {
                assert_eq!(g.to_bits(), c.to_bits(), "{name}: {curve} {g} {c}");
            }
        }
        let amount = curve_of(&on_cpu, "region.core.ged.amount.lumen");
        assert_eq!(
            amount > 0.0,
            case.mode == "trees",
            "{name}: the core's lumen {amount}"
        );
        eprintln!(
            "{name}: {} curves, the amounts and the CT the CPU's bits, the MRI within {worst_mri:.3e}",
            on_cpu.len()
        );
    }
}

/// `field` and two more of its boundaries, `second` of porosity 0.5 and `third` of porosity 0.3.
fn three_fields(field: &FieldSpec) -> [FieldSpec; 3] {
    let other = |id: &str, porosity: f64| -> FieldSpec {
        let mut spec = serde_json::to_value(field).unwrap();
        spec["id"] = json!(id);
        spec["porosity"] = json!(porosity);
        serde_json::from_value(spec).unwrap()
    };
    [field.clone(), other("second", 0.5), other("third", 0.3)]
}

/// `options` with an agent of the MRI and of the CT for each of `fields` after the first, as the
/// first field's agent but of no cell species.
fn with_agents(options: &VoxelOptions, fields: &[FieldSpec]) -> VoxelOptions {
    let mut options = options.clone();
    let (mri, ct) = (options.mri.as_mut().unwrap(), options.ct.as_mut().unwrap());
    for other in &fields[1..] {
        let mut agent = mri.agents[0].clone();
        (agent.field, agent.cell_species) = (other.id.clone(), None);
        mri.agents.push(agent);
        let mut agent = ct.agents[0].clone();
        (agent.field, agent.cell_species) = (other.id.clone(), None);
        ct.agents.push(agent);
    }
    options
}

#[test]
fn gpu_region_sums_of_two_and_three_fields_equal_the_cpu_bit_for_bit_in_double() {
    // Set 10 in both modes at 1000 and 400 um with two and three fields, each an agent of the MRI
    // and of the CT, the same random blood and lumen per field on the CPU and the device in
    // double: every region's sum of every quantity, its running sum and its compensation each,
    // is the CPU's bits (the MRI's sum within 1e-13, its `exp`), and so are each field's sums of
    // the pieces outside the box and every curve but the MRI's: the parts of the quantities
    // (`observe.cu`'s `OBS_PARTS`, a field's each) and their bricks are combined in the CPU's
    // order whatever the fields.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    for case in cases() {
        let name = case.name();
        let perfused = Perfused::on(&dev, &case, false);
        let fields = three_fields(&perfused.field);
        let mut cpu: Vec<Transport> = fields.iter().map(|f| perfused.cpu_of(f)).collect();
        let mut gpu = perfused.gpus_of(&fields, &dev, Precision::Double);
        for (i, (c, g)) in cpu.iter_mut().zip(gpu.iter_mut()).enumerate() {
            randomize(&mut [c, g], 21 + i as u64);
        }
        for n in [2, 3] {
            let fields = &fields[..n];
            let options = with_agents(&perfused.options, fields);
            let observation = on_threads(THREADS, || {
                Observation::new(&perfused.problem, None, &options, fields, None).unwrap()
            });
            observation.on_device(&dev, Precision::Double).unwrap();
            let sums = |transports: &[Transport]| {
                on_threads(THREADS, || {
                    let transports: Vec<&Transport> = transports[..n].iter().collect();
                    let now = observation.at(&transports, None).unwrap();
                    let curves = observation.names().into_iter();
                    let curves: Vec<(String, f64)> = curves.zip(now.curves().unwrap()).collect();
                    (now.sums().unwrap(), curves)
                })
            };
            let ((sums_cpu, curves_cpu), (sums_gpu, curves_gpu)) = (sums(&cpu), sums(&gpu));
            // Per region each field's four quantities, then the MRI's sum and count and the CT's.
            let q = 4 * n + 2 + 2;
            assert_eq!(sums_cpu.regions.len(), 5 * q, "{name}, {n} fields");
            assert_eq!(sums_gpu.regions.len(), 5 * q, "{name}, {n} fields");
            for (i, (c, g)) in sums_cpu.regions.iter().zip(&sums_gpu.regions).enumerate() {
                let (r, k) = (i / q, i % q);
                if k == 4 * n {
                    let (c, g) = (c.value(), g.value());
                    assert!(
                        (g - c).abs() <= 1e-13 * c.abs(),
                        "{name}, {n} fields: region {r}, the MRI's sum {g} {c}"
                    );
                } else {
                    assert_eq!(
                        parts_bits(*g),
                        parts_bits(*c),
                        "{name}, {n} fields: region {r}, quantity {k}"
                    );
                }
            }
            assert_eq!(sums_cpu.outside.len(), n, "{name}, {n} fields");
            assert_eq!(sums_gpu.outside.len(), n, "{name}, {n} fields");
            for (f, (c, g)) in sums_cpu.outside.iter().zip(&sums_gpu.outside).enumerate() {
                for (c, g) in c.iter().zip(g) {
                    assert_eq!(
                        parts_bits(*g),
                        parts_bits(*c),
                        "{name}, {n} fields: field {f}'s pieces outside the box"
                    );
                }
            }
            assert_eq!(curves_cpu.len(), curves_gpu.len());
            for ((curve, c), (_, g)) in curves_cpu.iter().zip(&curves_gpu) {
                if curve.ends_with(".mri") {
                    assert!((g - c).abs() <= 1e-13 * c.abs(), "{name}: {curve} {g} {c}");
                } else {
                    assert_eq!(g.to_bits(), c.to_bits(), "{name}: {curve} {g} {c}");
                }
            }
            // The fields differ, so a sum taken of the wrong field's states would differ too.
            let amount =
                |field: &str| curve_of(&curves_cpu, &format!("region.core.{field}.amount.blood"));
            assert_ne!(amount("ged"), amount("second"), "{name}");
            eprintln!(
                "{name}, {n} fields: {} sums and {} curves the CPU's bits but the MRI's",
                sums_cpu.regions.len(),
                curves_cpu.len()
            );
        }
    }
}

/// The value of the curve `name` of `curves`.
fn curve_of(curves: &[(String, f64)], name: &str) -> f64 {
    (curves.iter())
        .find(|(n, _)| n == name)
        .unwrap_or_else(|| panic!("no curve {name}"))
        .1
}

/// The largest difference of `actual` from `expected` relative to each expected value, and the
/// voxels compared: both NaN at the same voxels (the beads'), which count for nothing.
fn worst_relative(actual: &[f64], expected: &[f64]) -> (f64, usize) {
    assert_eq!(actual.len(), expected.len());
    let mut worst = 0.0f64;
    let mut compared = 0;
    for (v, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.is_nan(), e.is_nan(), "voxel {v}: {a} {e}");
        if !e.is_nan() {
            compared += 1;
            worst = worst.max((a - e).abs() / e.abs());
        }
    }
    (worst, compared)
}

#[test]
fn gpu_mri_within_1e_13_of_the_cpu_in_double() {
    // The same random blood and lumen on the CPU and the device in double: each voxel's MRI
    // signal within 1e-13 of the CPU's (the device's `exp` is not the host's), NaN at the same
    // voxels.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    for case in cases() {
        let name = case.name();
        let perfused = Perfused::on(&dev, &case, false);
        let (mut cpu, mut gpu) = (perfused.cpu(), perfused.gpu(&dev, Precision::Double));
        randomize(&mut [&mut cpu, &mut gpu], 12);
        let observation = perfused.observation(&dev, None, Precision::Double);
        let on_cpu = take(
            &observation,
            &cpu,
            None,
            &perfused.every_image(&observation),
        );
        let on_gpu = take(
            &observation,
            &gpu,
            None,
            &perfused.every_image(&observation),
        );
        let (worst, compared) = worst_relative(&on_gpu.mri, &on_cpu.mri);
        let differing = (on_gpu.mri.iter().zip(&on_cpu.mri))
            .filter(|(g, c)| g.to_bits() != c.to_bits() && !c.is_nan())
            .count();
        eprintln!(
            "{name}: {compared} voxels with a signal, {differing} not the CPU's bits, the worst \
             {worst:.3e}"
        );
        assert!(compared > 0, "{name}");
        assert!(worst <= 1e-13, "{name}: {worst}");
    }
}

#[test]
fn gpu_ct_equals_the_cpu_bit_for_bit_in_double() {
    // The same random blood and lumen on the CPU and the device in double: each voxel's CT
    // attenuation is the CPU's bits, NaN at the same voxels.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    for case in cases() {
        let name = case.name();
        let perfused = Perfused::on(&dev, &case, false);
        let (mut cpu, mut gpu) = (perfused.cpu(), perfused.gpu(&dev, Precision::Double));
        randomize(&mut [&mut cpu, &mut gpu], 13);
        let observation = perfused.observation(&dev, None, Precision::Double);
        let on_cpu = take(
            &observation,
            &cpu,
            None,
            &perfused.every_image(&observation),
        );
        let on_gpu = take(
            &observation,
            &gpu,
            None,
            &perfused.every_image(&observation),
        );
        let beads = on_cpu.ct.iter().filter(|x| x.is_nan()).count();
        eprintln!(
            "{name}: {} voxels, {beads} of them beads' (NaN)",
            on_cpu.ct.len()
        );
        assert_eq!(beads > 0, case.mode == "beads", "{name}");
        assert!(
            bits(&on_gpu.ct) == bits(&on_cpu.ct),
            "{name}: the CT differs"
        );
    }
}

/// The transport of `perfused` on `dev` in `precision` with the cells of `model`, after `end` s
/// of the bolus in split steps of [`SPLIT`] s.
fn with_cells(
    dev: &CudaDevice,
    perfused: &Perfused,
    model: &Arc<CellModel>,
    precision: Precision,
    end: f64,
) -> (Transport, Cells) {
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
    let mut t = 0.0;
    while t < end {
        transport.advance(t + SPLIT / 2.0).unwrap();
        cells.step(&mut [&mut transport], t, t + SPLIT).unwrap();
        transport.advance(t + SPLIT).unwrap();
        t += SPLIT;
    }
    (transport, cells)
}

#[test]
fn gpu_region_curves_of_every_closing_field_follow_the_cpu() {
    // Set 10 trees at 400 um with a cell model of two independent laws (S + Sc and Q + Qc, each
    // closed by its blood's link; the fields S and Q held at 0.5 and 1 mM at A's and P's roots),
    // 10 split steps of 1 s in double on the CPU and on the device: every region curve on the
    // device within 1e-10 of the CPU's (the cells' states differ by the device's libm in their
    // last bits), each field's amount in the cells among them, and in `all` that amount the
    // cells' own of the field.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let case = trees_400();
    let perfused = Perfused::on(&dev, &case, false);
    let options = VoxelOptions {
        regions: perfused.options.regions.clone(),
        ..VoxelOptions::default()
    };
    let held = |id: &str, inflow: f64| FieldSpec {
        id: id.into(),
        ..common::transport::field(0.0, true, &case.inflow_tags(), inflow)
    };
    let fields = [held("S", 0.5), held("Q", 1.0)];
    let model = Arc::new(two_laws_model("observe_cuda"));
    let double = Precision::Double;
    let (problem, flow) = (&perfused.problem, &perfused.flow);
    let cpu: Vec<Transport> = on_threads(THREADS, || {
        (fields.iter())
            .map(|f| {
                let plan = (TransportPlan::new(problem, flow, f, &options).unwrap())
                    .with_step(DEFAULT_DT)
                    .unwrap();
                Transport::new(plan, THREADS).unwrap()
            })
            .collect()
    });
    let gpu = on_threads(THREADS, || {
        fields_on_cuda(problem, flow, &fields, &options, DEFAULT_DT, &dev, double)
    });
    let stepped = |mut transports: Vec<Transport>| -> (Vec<Transport>, Cells) {
        let mut linked: Vec<&mut Transport> = transports.iter_mut().collect();
        let mut cells =
            Cells::new(Arc::clone(&model), &mut linked, 0.0, THREADS, double, None).unwrap();
        for s in 0..10 {
            let t = SPLIT * s as f64;
            for transport in linked.iter_mut() {
                transport.advance(t + SPLIT / 2.0).unwrap();
            }
            cells.step(&mut linked, t, t + SPLIT).unwrap();
            for transport in linked.iter_mut() {
                transport.advance(t + SPLIT).unwrap();
            }
        }
        drop(linked);
        (transports, cells)
    };
    let ((cpu, cpu_cells), (gpu, gpu_cells)) = (stepped(cpu), stepped(gpu));
    let observation = on_threads(THREADS, || {
        Observation::new(problem, None, &options, &fields, Some(&model)).unwrap()
    });
    observation.on_device(&dev, double).unwrap();
    let curves = |transports: &[Transport], cells: &Cells| -> Vec<(String, f64)> {
        on_threads(THREADS, || {
            let now = (observation.at(&[&transports[0], &transports[1]], Some(cells))).unwrap();
            (observation.names().into_iter())
                .zip(now.curves().unwrap())
                .collect()
        })
    };
    let (on_cpu, on_gpu) = (curves(&cpu, &cpu_cells), curves(&gpu, &gpu_cells));
    assert_eq!(on_cpu.len(), on_gpu.len());
    let mut worst = 0.0f64;
    for ((name, c), (other, g)) in on_cpu.iter().zip(&on_gpu) {
        assert_eq!(name, other);
        let difference = (g - c).abs();
        if difference > 0.0 {
            worst = worst.max(difference / c.abs());
        }
        assert!(difference <= 1e-10 * c.abs(), "{name}: {g} {c}");
    }
    let amounts = gpu_cells.amounts().unwrap();
    for (i, id) in ["S", "Q"].iter().enumerate() {
        let all = curve_of(&on_gpu, &format!("region.all.{id}.amount.cells"));
        let core = curve_of(&on_gpu, &format!("region.core.{id}.amount.cells"));
        eprintln!(
            "{id}: in the cells {all:.6e} mM um^3 (the cells' {:.6e}), in the core's {core:.6e}",
            amounts.coupled[i]
        );
        assert!(core > 0.0 && core < all, "{id}");
        assert!(
            (all - amounts.coupled[i]).abs() <= 1e-12 * all,
            "{id}: {all} {}",
            amounts.coupled[i]
        );
    }
    eprintln!(
        "{} curves, the worst relative difference {worst:.3e}",
        on_cpu.len()
    );
}

#[test]
fn the_device_images_equal_the_host_images_bit_for_bit() {
    // Set 10 trees at 400 um with the cells after 10 s of the bolus, in double: every image made
    // on the device (the cells' states, the MRI and the CT), with every level and from its first
    // at a coarse output time, is the host's levels of the device's level 0
    // (`Observation::image_levels`, weighted as the image is); level 0 of a cell state is the
    // host's state as written (`Cells::states`), and the MRI's and the CT's the signals per
    // voxel as `float`.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let model = Arc::new(gadoxetate().0);
    let perfused = Perfused::on(&dev, &trees_400(), true);
    let (transport, cells) = with_cells(&dev, &perfused, &model, Precision::Double, 10.0);
    let observation = perfused.observation(&dev, Some(&model), Precision::Double);
    let all = take(
        &observation,
        &transport,
        Some(&cells),
        &perfused.every_image(&observation),
    );
    // From level 2 at a coarse output time: the MRI's and the CT's from at most the MRI's level.
    let coarse_plan = perfused.plan(json!([{"level": 2}]), &observation);
    let coarse = take(&observation, &transport, Some(&cells), &coarse_plan);
    let names: Vec<&str> = all.images.iter().map(|(n, _, _)| n.as_str()).collect();
    assert_eq!(names, observation.images());
    let states = cells.states().unwrap();
    let as_float = |values: &[f64]| -> Vec<u32> {
        (values.iter())
            .map(|&x| {
                let f = x as f32;
                if f.is_nan() { f32::NAN } else { f }.to_bits()
            })
            .collect()
    };
    let float_bits = |values: &[f32]| values.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let (mut weights, mut valued) = (Vec::new(), 0);
    for ((name, weight, levels), (_, _, from_first)) in all.images.iter().zip(&coarse.images) {
        weights.push(*weight);
        let level0 = &levels[0];
        let host = observation.image_levels(level0.clone(), *weight, 0);
        assert_eq!(levels.len(), host.len(), "{name}");
        for (k, (device, host)) in levels.iter().zip(&host).enumerate() {
            assert!(float_bits(device) == float_bits(host), "{name}: level {k}");
        }
        let first = coarse_plan.first(name, 0).unwrap();
        let host = observation.image_levels(level0.clone(), *weight, first);
        assert_eq!(from_first.len(), host.len(), "{name} from {first}");
        for (k, (device, host)) in from_first.iter().zip(&host).enumerate() {
            assert!(
                float_bits(device) == float_bits(host),
                "{name}: level {} from {first}",
                first + k
            );
        }
        let expected = match name.as_str() {
            "mri" => as_float(&all.mri),
            "ct" => as_float(&all.ct),
            state => {
                let id = state.strip_prefix("cells.").unwrap();
                let j = (model.stored.iter())
                    .position(|&k| model.source.state_ids[k] == id)
                    .unwrap();
                float_bits(&states[j])
            }
        };
        assert!(float_bits(level0) == expected, "{name}: level 0");
        assert!(level0.iter().any(|x| x.is_finite()), "{name}: no value");
        valued += usize::from(level0.iter().any(|x| x.is_finite() && *x != 0.0));
        eprintln!(
            "{name} ({weight:?}): {} levels the host's bits, from level {first} at a coarse \
             output time too",
            levels.len()
        );
    }
    // Values other than 0 in the cells' images (the bile's may still be 0), the MRI and the CT.
    assert!(valued >= 3, "{valued} images with values other than 0");
    // A weighted image of the cells and the plain ones.
    assert!(weights.contains(&ImageWeight::Cells) && weights.contains(&ImageWeight::Plain));
}

#[test]
fn a_blood_image_on_the_device_averages_a_block_by_the_porosity_times_the_tissue_fraction() {
    // A grid of 66 x 1 x 1 voxels, two levels (the second of 33, each the block of two): the
    // blocks of voxels 0 and 1 (tissue 1 and 0.5), 2 and 3 (a NaN value beside tissue 0.25), 4
    // and 5 (no tissue) and the rest (tissue 1, values 0). The run's pyramid (`Pyramid::image`)
    // weights the blood by `porosity * t`: at porosity 0.5 block 0's mean is
    // (0.5 * 1 + 0.25 * 4) / 0.75 = 2 where the plain mean is 2.5, block 1 the one value, block 2
    // NaN without blood where the plain mean is 3.5; at porosity 1 the cells have no volume and
    // their image is NaN in every coarse voxel. From level 0 and from level 1 alike.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let levels = [[66, 1, 1], [33, 1, 1]];
    let mut tissue = vec![1.0f32; 66];
    tissue[1] = 0.5;
    tissue[3] = 0.25;
    (tissue[4], tissue[5]) = (0.0, 0.0);
    let mut values = vec![0.0f32; 66];
    values[..6].copy_from_slice(&[1.0, 4.0, f32::NAN, 3.0, 3.0, 4.0]);
    let image = |weight: ImageWeight, blood: f64, bile: f64, first: usize| {
        let shares = PhaseShares { blood, bile };
        voxel::testing::device_image(&dev, &levels, &values, &tissue, weight, shares, first)
            .unwrap()
    };
    let float_bits = |values: &[f32]| values.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let blood = image(ImageWeight::Blood, 0.5, 0.0, 0);
    assert_eq!(blood.len(), 2);
    assert_eq!(float_bits(&blood[0]), float_bits(&values));
    assert_eq!(blood[1][..2], [2.0, 3.0]);
    assert!(blood[1][2].is_nan(), "{:?}", &blood[1][..3]);
    assert!(blood[1][3..].iter().all(|&x| x == 0.0));
    let coarse = image(ImageWeight::Blood, 0.5, 0.0, 1);
    assert_eq!(coarse.len(), 1);
    assert_eq!(float_bits(&coarse[0]), float_bits(&blood[1]));
    let plain = image(ImageWeight::Plain, 0.5, 0.0, 1);
    assert_eq!(plain[0][..3], [2.5, 3.0, 3.5]);
    let all_blood = image(ImageWeight::Blood, 1.0, 0.0, 1);
    assert_eq!(float_bits(&all_blood[0]), float_bits(&blood[1]));
    let no_cells = image(ImageWeight::Cells, 1.0, 0.0, 1);
    assert!(no_cells[0].iter().all(|x| x.is_nan()));
    // The bile's weights `beta t` at 0.5 are the blood's: the same means; the hepatocytes'
    // share `1 - phi - beta` is then 0, and at the bile's 0.25 a quarter: the blood's means.
    let bile = image(ImageWeight::Bile, 0.5, 0.5, 1);
    assert_eq!(float_bits(&bile[0]), float_bits(&blood[1]));
    let no_cells = image(ImageWeight::Cells, 0.5, 0.5, 1);
    assert!(no_cells[0].iter().all(|x| x.is_nan()));
    let cells = image(ImageWeight::Cells, 0.5, 0.25, 1);
    assert_eq!(float_bits(&cells[0]), float_bits(&blood[1]));
}

/// The bits of a [`Taken`]: the curves, the signals and the images.
fn taken_bits(taken: &Taken) -> Vec<u64> {
    let mut all: Vec<u64> = taken.curves.iter().map(|(_, x)| x.to_bits()).collect();
    all.extend(bits(&taken.mri));
    all.extend(bits(&taken.ct));
    for (_, _, levels) in &taken.images {
        all.extend(levels.iter().flatten().map(|x| u64::from(x.to_bits())));
    }
    all
}

#[test]
fn two_gpu_observations_give_the_same_bits() {
    // Set 10 trees and beads at 400 um with the cells after 10 s of the bolus in single
    // precision: two observations of the same states, and two snapshots of one, give the same
    // bits in every curve, signal and image.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let model = Arc::new(gadoxetate().0);
    for case in cases().filter(|c| c.voxel_um == 400.0) {
        let name = case.name();
        let perfused = Perfused::on(&dev, &case, true);
        let (transport, cells) = with_cells(&dev, &perfused, &model, Precision::Single, 10.0);
        let first = perfused.observation(&dev, Some(&model), Precision::Single);
        let second = perfused.observation(&dev, Some(&model), Precision::Single);
        let a = taken_bits(&take(
            &first,
            &transport,
            Some(&cells),
            &perfused.every_image(&first),
        ));
        let b = taken_bits(&take(
            &second,
            &transport,
            Some(&cells),
            &perfused.every_image(&second),
        ));
        let c = taken_bits(&take(
            &first,
            &transport,
            Some(&cells),
            &perfused.every_image(&first),
        ));
        eprintln!("{name}: {} values compared", a.len());
        assert!(a == b, "{name}: two observations differ");
        assert!(a == c, "{name}: two snapshots differ");
    }
}

/// The totals of the store in `out` by their names.
fn totals(out: &Path) -> BTreeMap<String, Vec<f64>> {
    let store = out.join(RESULT_STORE);
    let storage = Arc::new(FilesystemStore::new(&store).unwrap());
    (std::fs::read_dir(store.join("totals")).unwrap())
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.is_dir())
        .map(|path| {
            let name = path.file_name().unwrap().to_str().unwrap().to_string();
            let array = Array::open(storage.clone(), &format!("/totals/{name}")).unwrap();
            let values: Vec<f64> = array.retrieve_array_subset(&array.subset_all()).unwrap();
            (name, values)
        })
        .collect()
}

/// Every level of the image `name` at every output time of the store in `out`.
fn image(out: &Path, name: &str) -> Vec<Vec<f32>> {
    let storage = Arc::new(FilesystemStore::new(out.join(RESULT_STORE)).unwrap());
    let fields = out.join(RESULT_STORE).join("fields").join(name);
    let levels = (std::fs::read_dir(&fields).unwrap())
        .filter(|e| e.as_ref().unwrap().path().is_dir())
        .count();
    (0..levels)
        .map(|k| {
            let array = Array::open(storage.clone(), &format!("/fields/{name}/{k}")).unwrap();
            array.retrieve_array_subset(&array.subset_all()).unwrap()
        })
        .collect()
}

/// The runs of `study` on the device and on the CPU into `dir`: their summaries and outputs.
fn both_runs(dir: &Path, study: &Path) -> [(VoxelSummary, PathBuf); 2] {
    [("cuda", DeviceChoice::Cuda), ("cpu", DeviceChoice::Cpu)].map(|(name, device)| {
        let out = dir.join(name);
        (
            run(study, &out, &RunOptions::new(device, Some(THREADS))).unwrap(),
            out,
        )
    })
}

/// Every region curve of the run in `gpu` against the CPU's in `cpu` relative to the largest
/// magnitude of the CPU's time course: the worst and its curve.
fn worst_region_curve(gpu: &Path, cpu: &Path) -> (f64, String) {
    let (on_gpu, on_cpu) = (totals(gpu), totals(cpu));
    assert_eq!(
        on_gpu.keys().collect::<Vec<_>>(),
        on_cpu.keys().collect::<Vec<_>>()
    );
    let mut worst = (0.0f64, String::new());
    let mut count = 0;
    for (name, expected) in on_cpu.iter().filter(|(n, _)| n.starts_with("region.")) {
        count += 1;
        let actual = &on_gpu[name];
        assert_eq!(actual.len(), expected.len(), "{name}");
        for (a, e) in actual.iter().zip(expected) {
            assert_eq!(a.is_nan(), e.is_nan(), "{name}: {a} {e}");
        }
        let difference = (actual.iter().zip(expected))
            .filter(|(_, e)| !e.is_nan())
            .map(|(a, e)| (a - e).abs())
            .fold(0.0f64, f64::max);
        let scale = (expected.iter())
            .filter(|e| !e.is_nan())
            .fold(0.0f64, |m, e| m.max(e.abs()));
        let relative = match (difference, scale) {
            (0.0, _) => 0.0,
            (_, 0.0) => f64::INFINITY,
            _ => difference / scale,
        };
        if relative >= worst.0 {
            worst = (relative, name.clone());
        }
    }
    assert!(count > 0, "no region curves");
    worst
}

/// The largest difference of the image `name` of the run in `gpu` from the CPU's in `cpu` over
/// every level and output time, relative to the largest magnitude of the CPU's, both NaN at the
/// same voxels.
fn worst_image(gpu: &Path, cpu: &Path, name: &str) -> f64 {
    let (on_gpu, on_cpu) = (image(gpu, name), image(cpu, name));
    assert_eq!(on_gpu.len(), on_cpu.len(), "{name}");
    let mut worst = 0.0f64;
    for (g, c) in on_gpu.iter().zip(&on_cpu) {
        let (g, c): (Vec<f64>, Vec<f64>) = (
            g.iter().map(|&x| f64::from(x)).collect(),
            c.iter().map(|&x| f64::from(x)).collect(),
        );
        let scale = (c.iter())
            .filter(|x| !x.is_nan())
            .fold(0.0f64, |m, x| m.max(x.abs()));
        for (a, e) in g.iter().zip(&c) {
            assert_eq!(a.is_nan(), e.is_nan(), "{name}");
            if !e.is_nan() {
                worst = worst.max((a - e).abs() / scale);
            }
        }
    }
    worst
}

#[test]
fn observation_with_cells_follows_the_cpu_to_1e_10() {
    // Set 10 trees at 400 um with the cells, the bolus, four regions, MRI at level 1 and CT over
    // 60 s in double, on the device and on the CPU: every region curve within 1e-10 of the
    // CPU's, relative to the largest magnitude of its time course (each run solves its own
    // perfusion to 1e-10); the images `mri`, `ct` and the cells' within a `float`'s rounding.
    let Some(_dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let dir = scratch("observe_cuda", "follows");
    let regions = serde_json::to_value(four_regions()).unwrap();
    let study = observed_study(&dir, "trees", regions, 1);
    set_study(&study, 400.0, 60.0, &[0.0, 20.0, 60.0]);
    let [(gpu, gpu_out), (cpu, cpu_out)] = both_runs(&dir, &study);
    let (worst, name) = worst_region_curve(&gpu_out, &cpu_out);
    eprintln!("the worst region curve {name}: {worst:.3e}");
    assert!(worst <= 1e-10, "{name}: {worst}");
    for image in ["mri", "ct", "cells.ged"] {
        let worst = worst_image(&gpu_out, &cpu_out, image);
        eprintln!("{image}: worst {worst:.3e} of its largest value");
        assert!(worst <= 1e-6, "{image}: {worst}");
    }
    for (device, summary) in [("cuda", &gpu), ("cpu", &cpu)] {
        let timings = &summary.observation.as_ref().unwrap().timings;
        let stops = totals(if device == "cuda" { &gpu_out } else { &cpu_out })["time"].len();
        eprintln!(
            "{device}: the observation's curves {:.3} s over {stops} stops ({:.1} ms each), its \
             images {:.3} s over 3 output times ({:.1} ms each); the run's phase {:.3} s",
            timings.curves,
            1e3 * timings.curves / stops as f64,
            timings.volumes,
            1e3 * timings.volumes / 3.0,
            summary.phases.observation
        );
    }
}

/// Sets the study at `study` to `voxel_um`, its end to `end` s and its outputs to `outputs`, its
/// scene beside it.
fn set_study(study: &Path, voxel_um: f64, end: f64, outputs: &[f64]) {
    let read = |path: &Path| -> Value {
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    };
    let mut doc = read(study);
    doc["time"]["end"] = Value::from(end);
    doc["time"]["outputs"] = json!(outputs);
    std::fs::write(study, doc.to_string()).unwrap();
    let scene_path = study.parent().unwrap().join(doc["scene"].as_str().unwrap());
    let mut scene = read(&scene_path);
    scene["mesh"]["voxel_um"] = Value::from(voxel_um);
    std::fs::write(&scene_path, scene.to_string()).unwrap();
}

#[test]
fn a_cuda_run_observes_the_regions_the_mri_and_the_ct() {
    // Set 10 beads at 1000 um with the cells, the bolus, a region, MRI at level 1 and CT over 20
    // s in double: the CUDA run observes (it was refused while the observation ran on the CPU
    // alone): the store has the cells', the MRI's and the CT's images at every output time, the
    // region curves within 1e-10 of the CPU's run, and the summary the observation.
    let Some(_dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let dir = scratch("observe_cuda", "run");
    let regions = json!([{"id": "left", "min_um": [0, 0, 0], "max_um": [50000, 100000, 20000]}]);
    let study = observed_study(&dir, "beads", regions, 1);
    let [(gpu, gpu_out), (_, cpu_out)] = both_runs(&dir, &study);
    for name in ["cells.ged", "mri", "ct"] {
        let levels = image(&gpu_out, name);
        assert!(
            levels[1].iter().any(|v| v.is_finite()),
            "{name}: no value at level 1"
        );
    }
    let mri = &totals(&gpu_out)["region.left.mri"];
    assert!(
        mri.iter().all(|s| s.is_finite()) && mri[4] > mri[0],
        "{mri:?}"
    );
    let (worst, name) = worst_region_curve(&gpu_out, &cpu_out);
    eprintln!("the worst region curve {name}: {worst:.3e}");
    assert!(worst <= 1e-10, "{name}: {worst}");
    let observation = gpu.observation.as_ref().expect("an observation");
    assert_eq!(observation.regions, ["all", "left"]);
    assert_eq!(observation.mri_level, Some(1));
    assert!(gpu.phases.observation > 0.0);
}

/// `count` regions of set 10's box: slabs along x, each a sixtieth of the box wider than the last.
fn slabs(count: usize) -> Vec<VoxelRegion> {
    (0..count)
        .map(|i| VoxelRegion {
            id: format!("slab{i}"),
            min_um: [1000.0 * i as f64, 0.0, 0.0],
            max_um: [
                1000.0 * (i + 1) as f64 + 600.0 * i as f64,
                100_000.0,
                20_000.0,
            ],
        })
        .collect()
}

#[test]
fn the_observation_kernels_take_no_local_memory() {
    // Set 10 trees at 1000 um with the cells, MRI and CT, with 1, 4, 40 and the most regions
    // besides `all` (`contracts::REGIONS_LIMIT`, the same box under each id), and with 1, 2 and
    // 3 fields, each an agent of the MRI and of the CT, in either precision: no kernel of the
    // observation takes local memory, which the driver would reserve for every thread the
    // device holds at once, so the observation takes of the device what `observe_bytes` counts
    // whatever its regions and its fields; its program compiles with the most regions.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let model = gadoxetate().0;
    let perfused = Perfused::on(&dev, &Case::named("set10_trees_1000um_bolus"), true);
    let most = (0..contracts::REGIONS_LIMIT)
        .map(|i| VoxelRegion {
            id: format!("r{i}"),
            ..slabs(1).remove(0)
        })
        .collect();
    let fields = three_fields(&perfused.field);
    for (count, regions) in [
        (1, slabs(1)),
        (4, slabs(4)),
        (40, slabs(40)),
        (contracts::REGIONS_LIMIT, most),
    ] {
        for n in [1, 2, 3] {
            if n > 1 && count != 4 {
                continue;
            }
            let fields = &fields[..n];
            let options = VoxelOptions {
                regions: regions.clone(),
                ..with_agents(&perfused.options, fields)
            };
            let observation = on_threads(THREADS, || {
                Observation::new(&perfused.problem, None, &options, fields, Some(&model)).unwrap()
            });
            for precision in [Precision::Double, Precision::Single] {
                let local = observation.kernels_local_bytes(&dev, precision).unwrap();
                eprintln!(
                    "{count} regions, {n} fields, {precision:?}: local bytes per thread {local:?}"
                );
                for (kernel, bytes) in &local {
                    assert_eq!(
                        *bytes, 0,
                        "{count} regions, {n} fields, {precision:?}: {kernel}"
                    );
                }
            }
        }
    }
}

#[test]
fn the_observation_kernels_of_both_phases_take_no_local_memory() {
    // Set 10 trees at 1000 um with the bile phase and the cells of the variant linked to `ged`
    // and `ged_bile`: two and three fields of the blood and the bile's, each an agent of the MRI
    // (the bile's in its bile and B's lumen) and the blood's of the CT, with 4 and 40 regions
    // besides `all`, in either precision: no kernel of the observation takes local memory, so
    // the code of both phases keeps the registers of the blood's alone.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let (_, _, bile, _) = set_10_bile(1000.0);
    let phases = on_threads(THREADS, || set_10_phases(1000.0, bile.secretion_per_s));
    let (spec, dir) = two_links();
    let model = CellModel::load(&spec, &link_fields(), &dir).unwrap();
    let blood = three_fields(&common::transport::field(
        0.0,
        true,
        &["A_root", "P_root"],
        0.5,
    ));
    let observed = VoxelOptions {
        precision: Precision::Double,
        mri: Some(common::observe::mri(1, Some("ged"))),
        ct: Some(common::observe::ct(Some("ged"))),
        ..VoxelOptions::default()
    };
    for n in [2, 3] {
        let mut fields = blood[..n].to_vec();
        fields.push(bile_field(0.0));
        for count in [4, 40] {
            let mut options = VoxelOptions {
                regions: slabs(count),
                ..with_agents(&observed, &blood[..n])
            };
            let bile_agent = bile_mri(None).agents.pop().unwrap();
            options.mri.as_mut().unwrap().agents.push(bile_agent);
            let observation = on_threads(THREADS, || {
                let (blood, bile) = (&phases.blood, &phases.bile);
                Observation::new(blood, Some(bile), &options, &fields, Some(&model)).unwrap()
            });
            for precision in [Precision::Double, Precision::Single] {
                let local = observation.kernels_local_bytes(&dev, precision).unwrap();
                eprintln!(
                    "{count} regions, {n} fields of the blood and the bile's, {precision:?}: \
                     local bytes per thread {local:?}"
                );
                for (kernel, bytes) in &local {
                    assert_eq!(
                        *bytes, 0,
                        "{count} regions, {n} fields, {precision:?}: {kernel}"
                    );
                }
            }
        }
    }
}

#[test]
fn the_observation_takes_of_the_driver_what_it_counts() {
    // Set 10 trees at 400 um, four regions, MRI and CT, in double. This process's memory on the
    // device (`process_memory`, which other processes on the GPU do not move) grows by no more
    // than `observe_bytes` when the observation makes its arrays (as a run does, before the
    // perfusion, the pool trimmed), and by nothing when a snapshot then takes the curves and the
    // images (no local memory, no buffer): every cost the observation causes the driver is
    // counted.
    let Some(dev) = cuda_or_skip() else { return };
    // No other test of the process allocates meanwhile.
    let _alone = voxel::testing::device_alone();
    if !voxel::testing::process_memory_or_skip(&dev) {
        return;
    }
    let own = || voxel::testing::process_memory(&dev).unwrap();
    let perfused = Perfused::on(&dev, &trees_400(), false);
    let observation = perfused.host_observation(None);
    let sizes = observation.device_sizes();
    let (counted, buffers) = (observe_bytes(&sizes), observe_buffers(&sizes));
    voxel::testing::trim_pool(&dev).unwrap();
    let before = own();
    observation.on_device(&dev, Precision::Double).unwrap();
    let made = own().saturating_sub(before);
    let mut gpu = perfused.gpu(&dev, Precision::Double);
    randomize(&mut [&mut gpu], 14);
    voxel::testing::trim_pool(&dev).unwrap();
    let before = own();
    let plan = perfused.every_image(&observation);
    on_threads(THREADS, || {
        let now = observation.at(&[&gpu], None).unwrap();
        assert!(!now.curves().unwrap().is_empty());
        now.images(&plan, 0, &mut |image| {
            image.levels.wait()?;
            Ok(())
        })
        .unwrap();
    });
    let snapshot = own().saturating_sub(before);
    eprintln!(
        "the observation's buffers {} bytes ({buffers:?}), counted {counted}; this process's \
         memory on the device grew by {made} as it made them, by {snapshot} at its first snapshot",
        buffers.iter().sum::<u64>()
    );
    assert!(made <= counted, "made {made}, counted {counted}");
    assert_eq!(
        snapshot, 0,
        "the first snapshot took {snapshot} bytes of the driver"
    );
}

#[test]
fn at_100_um_the_observation_takes_of_the_driver_no_more_than_it_counts() {
    // Set 10 in both modes at 100 um (2e8 voxels), the shipped cell studies' two regions, MRI
    // at level 2 and CT, with the gadoxetate model's cells, in single precision as they run:
    // the buffers exceed the pool's first step (`POOL_CHUNK`), which bounds the test at 400 um,
    // and the device's free memory falls by no more than `observe_bytes` when the observation
    // loads its program and makes its arrays, as a run does before the perfusion, the pool
    // trimmed (the pool grows in steps of 32 MiB, and the program takes a granule of its own).
    // With trees the fall equals the count (130 MiB) and with beads it is one granule below:
    // the driver takes whole granules and steps, so the count has no margin and needs none. The
    // memory is this process's on the device (`process_memory`, the driver's account per
    // process), which another process on the same GPU does not move; the test runs alone in its
    // process (.config/nextest.toml), which no other test allocates in meanwhile.
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    if !voxel::testing::process_memory_or_skip(&dev) {
        return;
    }
    let own = || voxel::testing::process_memory(&dev).unwrap();
    let model = gadoxetate().0;
    let shipped = |mode: &str| -> Vec<VoxelRegion> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
            "../../testdata/studies/voxels/vessels_10_ged_{mode}_cells.study.json"
        ));
        let study: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        serde_json::from_value(study["voxel"]["regions"].clone()).unwrap()
    };
    for mode in ["trees", "beads"] {
        let (problem, field) = on_threads(THREADS, || {
            let (spec, perfusion_spec, field, raw) = set_10(mode, 100.0);
            let problem = PerfusionProblem::assemble(&spec, &perfusion_spec, &raw).unwrap();
            (problem, field)
        });
        let options = VoxelOptions {
            precision: Precision::Single,
            ..options(2, true, shipped(mode))
        };
        let observation = on_threads(THREADS, || {
            let fields = std::slice::from_ref(&field);
            Observation::new(&problem, None, &options, fields, Some(&model)).unwrap()
        });
        drop(problem);
        let sizes = observation.device_sizes();
        let (counted, buffers) = (observe_bytes(&sizes), observe_buffers(&sizes));
        let held: u64 = buffers.iter().sum();
        voxel::testing::trim_pool(&dev).unwrap();
        let before = own();
        // The program first, so the print tells its load from the arrays.
        observation
            .kernels_local_bytes(&dev, Precision::Single)
            .unwrap();
        voxel::testing::trim_pool(&dev).unwrap();
        let loaded = own().saturating_sub(before);
        observation.on_device(&dev, Precision::Single).unwrap();
        let made = own().saturating_sub(before);
        eprintln!(
            "set 10 {mode} at 100 um: the observation's buffers {held} bytes ({buffers:?}), \
             counted {counted}; this process's memory on the device grew by {made} as it made \
             them, {loaded} of it at the program's load"
        );
        assert!(
            held > voxel::cuda::memory::POOL_CHUNK,
            "{mode}: {held} bytes, within the pool's first step"
        );
        assert!(made <= counted, "{mode}: made {made}, counted {counted}");
        drop(observation);
        voxel::testing::trim_pool(&dev).unwrap();
    }
}

#[test]
fn a_mix_of_states_on_the_cpu_and_on_the_device_is_refused() {
    // Set 10 trees at 1000 um with the cells in double: a transport on the device with cells on
    // the CPU, and a transport on the CPU with cells on the device, are refused; all on the
    // device are observed.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let model = Arc::new(gadoxetate().0);
    let perfused = Perfused::on(&dev, &Case::named("set10_trees_1000um_bolus"), true);
    let (mut cpu, mut gpu) = (perfused.cpu(), perfused.gpu(&dev, Precision::Double));
    let on_cpu = Cells::new(
        Arc::clone(&model),
        &mut [&mut cpu],
        0.0,
        THREADS,
        Precision::Double,
        None,
    )
    .unwrap();
    let on_gpu = Cells::new(
        Arc::clone(&model),
        &mut [&mut gpu],
        0.0,
        THREADS,
        Precision::Double,
        None,
    )
    .unwrap();
    let observation = perfused.observation(&dev, Some(&model), Precision::Double);
    for (transport, cells) in [(&gpu, &on_cpu), (&cpu, &on_gpu)] {
        let Err(e) = observation.at(&[transport], Some(cells)) else {
            panic!("a mix of the CPU and the device observed");
        };
        assert!(
            matches!(&e, VoxelError::Contract(_))
                && e.to_string()
                    .contains("all on the CPU or all on a CUDA device"),
            "{e}"
        );
    }
    assert!(observation.at(&[&gpu], Some(&on_gpu)).is_ok());
}

#[test]
fn a_second_live_snapshot_on_the_device_is_refused() {
    // Set 10 trees at 1000 um in double: while a snapshot on the device lives, a second is
    // refused; once it is dropped, the next is taken.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let perfused = Perfused::on(&dev, &Case::named("set10_trees_1000um_bolus"), false);
    let gpu = perfused.gpu(&dev, Precision::Double);
    let observation = perfused.observation(&dev, None, Precision::Double);
    let first = observation.at(&[&gpu], None).unwrap();
    let Err(e) = observation.at(&[&gpu], None) else {
        panic!("a second snapshot while the first lives");
    };
    assert!(
        matches!(&e, VoxelError::Contract(_)) && e.to_string().contains("one snapshot at a time"),
        "{e}"
    );
    drop(first);
    let again = observation.at(&[&gpu], None).unwrap();
    assert!(!again.curves().unwrap().is_empty());
}

#[test]
fn a_failed_observation_on_the_device_leaves_no_store() {
    // Set 10 beads at 1000 um with the cells, a region, MRI and CT on the device, its snapshots
    // made to fail (`voxel::testing::fail_device_snapshots`): the run fails at its first stop,
    // after it has created its store, with the snapshot's error, and leaves neither the store
    // nor a summary behind. The guard dropped, the same run observes and writes both.
    let Some(_dev) = cuda_or_skip() else { return };
    let dir = scratch("observe_cuda", "failed");
    let regions = json!([{"id": "left", "min_um": [0, 0, 0], "max_um": [50000, 100000, 20000]}]);
    let study = observed_study(&dir, "beads", regions, 1);
    let failing = voxel::testing::fail_device_snapshots();
    let out = dir.join("out");
    let created = AtomicBool::new(false);
    let error = run_with(
        &study,
        &out,
        &RunOptions::new(DeviceChoice::Cuda, Some(THREADS)),
        |store| {
            created.store(store.is_dir(), Ordering::Relaxed);
        },
    )
    .unwrap_err();
    drop(failing);
    let _shared = voxel::testing::device_shared();
    eprintln!("{error}");
    assert!(
        matches!(&error, VoxelError::Cuda(m) if m.contains("as the tests asked")),
        "{error:?}"
    );
    assert!(created.load(Ordering::Relaxed), "no store");
    assert!(
        !out.join(RESULT_STORE).exists(),
        "the failed run left its store"
    );
    assert!(
        !out.join(SUMMARY_FILE).exists(),
        "the failed run left a summary"
    );
    run(
        &study,
        &out,
        &RunOptions::new(DeviceChoice::Cuda, Some(THREADS)),
    )
    .unwrap();
    assert!(out.join(RESULT_STORE).is_dir() && out.join(SUMMARY_FILE).is_file());
}

/// The MRI protocol at [`common::observe::FIELD_T`] and level 1 with the agents of the blood's
/// field `ged` (its cell species `cell_species`, the r2* of [`common::observe::R2S`]) and of the
/// bile's field `ged_bile` (r1 in the bile 5.5 and in B's lumen the default, r2* 7 and 9).
fn bile_mri(cell_species: Option<&str>) -> MriProtocol {
    let mut protocol = common::observe::mri(1, cell_species);
    protocol.agents.push(MriAgent {
        field: "ged_bile".into(),
        cell_species: None,
        r1: Shares {
            bile: Some(5.5),
            ..Shares::default()
        },
        r2s: Shares {
            bile: Some(7.0),
            lumen: Some(9.0),
            ..Shares::default()
        },
    });
    protocol
}

/// The blood's and the bile's fields of set 10 trees at 1000 um with the bile phase, perfused on
/// `dev` in double, on the CPU's [`THREADS`] threads and on `dev` in double on the flows of their
/// phase, from the same random state of each: `[cpu, gpu]` of the blood (`ged`, 0.5 mM at A's
/// and P's roots) and of the bile (`ged_bile`), the problems and the fields.
struct BileTransports {
    blood: [Transport; 2],
    bile: [Transport; 2],
    phases: voxel::bile::Phases,
    fields: [FieldSpec; 2],
}

impl BileTransports {
    fn on(dev: &CudaDevice) -> BileTransports {
        on_threads(THREADS, || {
            let (_, _, bile, _) = set_10_bile(1000.0);
            let phases = set_10_phases(1000.0, bile.secretion_per_s);
            let device = Device::Cuda(dev.clone());
            let double = Precision::Double;
            let solve = |problem| perfusion::solve(problem, &device, double, BILE_RTOL).unwrap();
            let (blood_flow, bile_flow) = (solve(&phases.blood), solve(&phases.bile));
            let options = VoxelOptions::default();
            let fields = [
                common::transport::field(0.0, true, &["A_root", "P_root"], 0.5),
                bile_field(0.0),
            ];
            let both = |problem: &PerfusionProblem, flow: &PerfusionSolution, field: &FieldSpec| {
                let plan = TransportPlan::new(problem, flow, field, &options)
                    .unwrap()
                    .with_step(DEFAULT_DT)
                    .unwrap();
                let gpu = on_cuda(problem, flow, field, &options, DEFAULT_DT, dev, double);
                [Transport::new(plan, THREADS).unwrap(), gpu]
            };
            let mut blood = both(&phases.blood, &blood_flow, &fields[0]);
            let mut bile = both(&phases.bile, &bile_flow, &fields[1]);
            let [cpu, gpu] = &mut blood;
            randomize(&mut [cpu, gpu], 41);
            let [cpu, gpu] = &mut bile;
            randomize(&mut [cpu, gpu], 43);
            BileTransports {
                blood,
                bile,
                phases,
                fields,
            }
        })
    }

    /// The observation of `options` with the cell model `model`, its arrays on `dev` in double.
    fn observation(
        &self,
        dev: &CudaDevice,
        options: &VoxelOptions,
        model: Option<&CellModel>,
    ) -> Observation {
        let observation = on_threads(THREADS, || {
            let (blood, bile) = (&self.phases.blood, &self.phases.bile);
            Observation::new(blood, Some(bile), options, &self.fields, model).unwrap()
        });
        observation.on_device(dev, Precision::Double).unwrap();
        observation
    }

    /// The transports on the CPU (0) or on the device (1).
    fn of(&self, on: usize) -> [&Transport; 2] {
        [&self.blood[on], &self.bile[on]]
    }
}

/// The worst relative difference of the curves `gpu` from `cpu` (each by its name, NaN at the
/// same curves), over those not 0 on the CPU.
fn worst_curve(gpu: &[(String, f64)], cpu: &[(String, f64)]) -> (f64, String) {
    let mut worst = (0.0f64, String::new());
    for ((name, g), (cpu_name, c)) in gpu.iter().zip(cpu) {
        assert_eq!(name, cpu_name);
        assert_eq!(g.is_nan(), c.is_nan(), "{name}: {g} {c}");
        if c.is_finite() && *c != 0.0 {
            let d = (g - c).abs() / c.abs();
            if d > worst.0 {
                worst = (d, name.clone());
            }
        }
    }
    worst
}

#[test]
fn gpu_mri_with_bile_matches_the_cpu_to_1e_10() {
    // Set 10 trees at 1000 um with the bile phase in double: the blood's and the bile's fields
    // at the same random states on the CPU and on the device, each on the flows of its phase,
    // the MRI of both agents (the bile's in its bile and in B's lumen, of the bile's lumen map),
    // the CT of the blood's and four regions. Without cells the region sums and the CT are the
    // CPU's bits, the MRI within 1e-13 (the device's `exp`); with the cells of the variant linked
    // to the blood and the bile after 3 split steps (their states within 1e-10 of the CPU's, the
    // model's `exp` and `pow`) the MRI, the CT and the curves within 1e-10; its kernels take no
    // local memory. The agent in the bile changes the MRI.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let mut both = BileTransports::on(&dev);
    let ct = |cells: Option<&str>| common::observe::ct(cells);
    let observed = |cells: Option<&str>| VoxelOptions {
        precision: Precision::Double,
        regions: four_regions(),
        mri: Some(bile_mri(cells)),
        ct: Some(ct(cells)),
        ..VoxelOptions::default()
    };
    let plan = |observation: &Observation| {
        let options: VoxelOptions = serde_json::from_value(json!({ "images": [] })).unwrap();
        let levels = contracts::level_dims(both.phases.blood.grid.dims).len();
        let (names, mri_level) = (observation.images(), observation.mri_level());
        OutputPlan::new(&options, &[0.0], &names, levels, mri_level).unwrap()
    };

    let observation = both.observation(&dev, &observed(None), None);
    let plain = plan(&observation);
    let on_cpu = take_all(&observation, &both.of(0), None, &plain);
    let on_gpu = take_all(&observation, &both.of(1), None, &plain);
    let names: Vec<&str> = on_cpu.curves.iter().map(|(n, _)| n.as_str()).collect();
    assert!(
        names.contains(&"region.core.ged_bile.amount.bile"),
        "{names:?}"
    );
    assert!(
        names.contains(&"region.all.ged_bile.mean.lumen"),
        "{names:?}"
    );
    // Per region the blood's four quantities and the bile's, then the MRI's sum and count and
    // the CT's: each the CPU's bits but the MRI's sum (the device's `exp`).
    let (sums_cpu, sums_gpu) = (&on_cpu.sums, &on_gpu.sums);
    let q = 4 + 4 + 2 + 2;
    assert_eq!(sums_cpu.regions.len(), 5 * q);
    for (i, (c, g)) in sums_cpu.regions.iter().zip(&sums_gpu.regions).enumerate() {
        let (r, k) = (i / q, i % q);
        if k == 8 {
            let (c, g) = (c.value(), g.value());
            assert!(
                (g - c).abs() <= 1e-13 * c.abs(),
                "region {r}: the MRI's sum"
            );
        } else {
            assert_eq!(parts_bits(*g), parts_bits(*c), "region {r}, quantity {k}");
        }
    }
    assert_eq!(sums_cpu.outside.len(), 2);
    for (c, g) in sums_cpu
        .outside
        .iter()
        .flatten()
        .zip(sums_gpu.outside.iter().flatten())
    {
        assert_eq!(parts_bits(*g), parts_bits(*c), "the pieces outside the box");
    }
    for ((curve, c), (_, g)) in on_cpu.curves.iter().zip(&on_gpu.curves) {
        if curve.ends_with(".mri") {
            assert!((g - c).abs() <= 1e-13 * c.abs(), "{curve} {g} {c}");
        } else {
            assert_eq!(g.to_bits(), c.to_bits(), "{curve} {g} {c}");
        }
    }
    let lumen = curve_of(&on_cpu.curves, "region.all.ged_bile.amount.lumen");
    assert!(lumen > 0.0, "B's lumen {lumen}");
    assert_eq!(bits(&on_gpu.ct), bits(&on_cpu.ct));
    let (worst, compared) = worst_relative(&on_gpu.mri, &on_cpu.mri);
    eprintln!("without cells: {compared} voxels, the MRI's worst {worst:.3e}");
    assert!(compared > 0 && worst <= 1e-13, "{worst}");
    // The agent in the bile changes the signal: without its agent the MRI is another.
    let mut blood_alone = observed(None);
    blood_alone.mri.as_mut().unwrap().agents.pop();
    let without = both.observation(&dev, &blood_alone, None);
    let alone = take_all(&without, &both.of(1), None, &plan(&without));
    let changed = (alone.mri.iter().zip(&on_gpu.mri))
        .filter(|(a, b)| a.is_finite() && a != b)
        .count();
    assert!(changed > 1000, "{changed}");

    let (spec, dir) = two_links();
    let model = Arc::new(CellModel::load(&spec, &link_fields(), &dir).unwrap());
    let mut cells = [0, 1].map(|on| {
        let (blood, bile) = (&mut both.blood[on], &mut both.bile[on]);
        let model = Arc::clone(&model);
        on_threads(THREADS, || {
            Cells::new(
                model,
                &mut [blood, bile],
                BILE,
                THREADS,
                Precision::Double,
                None,
            )
            .unwrap()
        })
    });
    for on in 0..2 {
        let (blood, bile, cells) = (&mut both.blood[on], &mut both.bile[on], &mut cells[on]);
        on_threads(THREADS, || {
            for s in 0..3 {
                let t = SPLIT * f64::from(s);
                blood.advance(t + SPLIT / 2.0).unwrap();
                bile.advance(t + SPLIT / 2.0).unwrap();
                cells.step(&mut [blood, bile], t, t + SPLIT).unwrap();
                blood.advance(t + SPLIT).unwrap();
                bile.advance(t + SPLIT).unwrap();
            }
        });
    }
    let observation = both.observation(&dev, &observed(Some("ged")), Some(&model));
    // The kernels of the fields of both phases take no local memory either.
    for precision in [Precision::Double, Precision::Single] {
        let local = observation.kernels_local_bytes(&dev, precision).unwrap();
        assert!(
            local.iter().all(|(_, b)| *b == 0),
            "{precision:?}: {local:?}"
        );
    }
    let every = plan(&observation);
    let on_cpu = take_all(&observation, &both.of(0), Some(&cells[0]), &every);
    let on_gpu = take_all(&observation, &both.of(1), Some(&cells[1]), &every);
    let (mri, compared) = worst_relative(&on_gpu.mri, &on_cpu.mri);
    let (ct, _) = worst_relative(&on_gpu.ct, &on_cpu.ct);
    let (curves, name) = worst_curve(&on_gpu.curves, &on_cpu.curves);
    eprintln!(
        "with cells: {compared} voxels, the MRI's worst {mri:.3e}, the CT's {ct:.3e}, the \
         curves' {curves:.3e} ({name})"
    );
    assert!(compared > 0, "no voxel with a signal");
    assert!(mri <= 1e-10 && ct <= 1e-10, "MRI {mri:e}, CT {ct:e}");
    assert!(curves <= 1e-10, "{name}: {curves:e}");
    let images = |taken: &Taken| -> Vec<(String, ImageWeight)> {
        (taken.images.iter())
            .map(|(name, weight, _)| (name.clone(), *weight))
            .collect()
    };
    assert_eq!(images(&on_gpu), images(&on_cpu));
}
