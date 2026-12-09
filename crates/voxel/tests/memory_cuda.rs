//! The one-card memory gate: a study's run on one CUDA device in single precision takes at most
//! [`BYTES_PER_VOXEL_MAX`] bytes of the device per voxel in every phase (the perfusion's solve,
//! the build of the transport's plan, the sweep and the output), the step's graph included, and
//! leaves a tenth of the card free, with the well links laid out as on a card without room to
//! spare for the stored links: walked from the balls, unless storing them takes no more
//! (`voxel::cuda::memory::stores_well_links`), the layout the limit bounds.
//!
//! The test is heavy (set 1000 trees at 100 um takes some 13 GB of a card) and runs on hu-gpu,
//! on the study named by `SLIDESIM_STUDY`, ignored but for `--run-ignored`; without a CUDA device
//! it prints `SKIP: no CUDA device` and passes, and fails where `SLIDESIM_REQUIRE_CUDA=1`
//! ([`voxel::testing::cuda_or_skip`]).

use std::time::Instant;

use contracts::{FieldSpec, MeshSource, Precision, Scene, Study, VoxelOptions, VoxelWellLinks};
use vessels::VesselTrees;
use voxel::cuda::memory::{
    BYTES_PER_VOXEL_MAX, can_store_well_links, early_need, stores_well_links,
};
use voxel::perfusion;
use voxel::testing::cuda_or_skip;
use voxel::transport::{DeviceFlows, PlanSizes, Transport};
use voxel::{CudaDevice, PerfusionProblem, VoxelError};

/// The steps of the sweep's phase.
const STEPS: u32 = 20;

/// The perfusion's relative tolerance, the run's.
const PERFUSION_RTOL: f64 = 1e-10;

/// The most host threads of the assembly and the build.
const THREADS: usize = 32;

/// What a phase took of the device.
struct Phase {
    /// Its name.
    name: &'static str,
    /// The most bytes the engine's buffers held at once ([`CudaDevice::peak_bytes`]).
    peak: u64,
    /// The bytes the driver gave up for the step's graph, held from the build of the transport
    /// on ([`Transport::graph_memory`]).
    graph: u64,
    /// The least free memory of the device during the phase or at its end.
    lowest_free: u64,
    /// Its wall time in s.
    seconds: f64,
}

impl Phase {
    /// The phase `name` of `run` on `device`, its peak and least free memory from its start, the
    /// graph of `graph` bytes held from it on.
    fn measure<T>(
        device: &CudaDevice,
        name: &'static str,
        graph: impl FnOnce(&T) -> u64,
        run: impl FnOnce() -> Result<T, VoxelError>,
    ) -> Result<(T, Phase), VoxelError> {
        device.reset_peak_bytes();
        let started = Instant::now();
        let value = run()?;
        let seconds = started.elapsed().as_secs_f64();
        let free = device.free_memory()?;
        let lowest_free = device.lowest_free_memory().map_or(free, |l| l.min(free));
        let phase = Phase {
            name,
            peak: device.peak_bytes(),
            graph: graph(&value),
            lowest_free,
            seconds,
        };
        Ok((value, phase))
    }

    /// The device bytes of the phase: the engine's at their peak and the graph's.
    fn bytes(&self) -> u64 {
        self.peak + self.graph
    }
}

/// The study of a gate: its problem, first field, options and step, assembled on `pool`.
struct Case {
    /// The study's path, its voxel size and its voxels.
    name: String,
    /// The perfusion's problem.
    problem: PerfusionProblem,
    /// The study's first field.
    field: FieldSpec,
    /// The study's voxel options.
    options: VoxelOptions,
    /// The study's step in s.
    dt: f64,
    /// The host threads of the assembly and the build.
    pool: rayon::ThreadPool,
}

impl Case {
    /// The study of `SLIDESIM_STUDY` (its scene's voxels at `SLIDESIM_STUDY_UM` um where given),
    /// or `None` after printing `SKIP` where the variable is not set.
    fn from_env() -> Option<Case> {
        let Ok(path) = std::env::var("SLIDESIM_STUDY") else {
            eprintln!("SKIP: SLIDESIM_STUDY is not set");
            return None;
        };
        let study = Study::load(&path).unwrap();
        let scene = Scene::load(&study.scene).unwrap();
        let MeshSource::Voxels(mut spec) = scene.mesh else {
            panic!("{path}: not a voxels scene");
        };
        if let Ok(um) = std::env::var("SLIDESIM_STUDY_UM") {
            spec.voxel_um = um.parse().expect("SLIDESIM_STUDY_UM: a voxel size in um");
        }
        let raw = VesselTrees::load(&spec.path).unwrap();
        let threads = (std::thread::available_parallelism()).map_or(1, |n| n.get().min(THREADS));
        let pool = (rayon::ThreadPoolBuilder::new().num_threads(threads))
            .build()
            .unwrap();
        let perfusion = study.perfusion.unwrap();
        let problem = pool.install(|| PerfusionProblem::assemble(&spec, &perfusion, &raw).unwrap());
        Some(Case {
            name: format!(
                "{path} at {} um, {} voxels",
                spec.voxel_um,
                problem.grid.len()
            ),
            problem,
            field: study.fields[0].clone(),
            options: study.voxel.unwrap_or_default(),
            dt: study.time.dt,
            pool,
        })
    }

    /// The phases of a run of the case on `device` in single precision with the well links
    /// `links`: the perfusion solved on the device, the build of the transport's plan (its flows
    /// and the transport, the flows dropped after, as the run does), [`STEPS`] steps and the
    /// output of one time (the totals, the field's levels from level 0 read, the lumen). The
    /// step's graph takes at least `first_graph` bytes, the graph of an earlier run of the
    /// process.
    fn phases(
        &self,
        device: &CudaDevice,
        links: VoxelWellLinks,
        first_graph: u64,
    ) -> Result<Vec<Phase>, VoxelError> {
        let (problem, pool, single) = (&self.problem, &self.pool, Precision::Single);
        let ((_, perfusion), solve) = Phase::measure(
            device,
            "perfusion",
            |_| 0,
            || pool.install(|| perfusion::solve_on_device(problem, device, single, PERFUSION_RTOL)),
        )?;
        let (mut transport, build) = Phase::measure(
            device,
            "plan build",
            |t: &Transport| t.graph_memory().unwrap().max(first_graph),
            || {
                let flows =
                    pool.install(|| DeviceFlows::build(problem, perfusion, device, links))?;
                assert_eq!(
                    flows.stores_well_links(),
                    links == VoxelWellLinks::Stored,
                    "the flows' well links as asked"
                );
                let (field, options) = (&self.field, &self.options);
                Transport::on_device(&flows, problem, field, options, self.dt, single)
            },
        )?;
        let graph = build.graph;
        let ((), sweep) = Phase::measure(
            device,
            "sweep",
            |_| graph,
            || {
                for k in 1..STEPS {
                    transport.advance(f64::from(k) * self.dt)?;
                }
                // The last step waited for, so the phase ends with the steps run.
                transport.advance_with(f64::from(STEPS) * self.dt, |_, _, wait| wait())
            },
        )?;
        let ((), output) = Phase::measure(
            device,
            "output",
            |_| graph,
            || {
                transport.amounts()?;
                transport.boundary()?;
                let levels = pool.install(|| transport.field_levels(0)?.wait())?;
                assert!(!levels.is_empty(), "the field's levels read");
                transport.nodes()?;
                Ok(())
            },
        )?;
        Ok(vec![solve, build, sweep, output])
    }

    /// Prints `phases` with the well links `links` on a card of `total` bytes as the rows of a
    /// Markdown table.
    fn print(&self, links: &str, phases: &[Phase], total: u64) {
        let voxels = self.problem.grid.len() as f64;
        for phase in phases {
            eprintln!(
                "| {} | {links} | {} | {:.2} | {:.2} | {:.2} | {:.1} % | {:.2} s |",
                self.name,
                phase.name,
                phase.peak as f64 / voxels,
                phase.graph as f64 / voxels,
                phase.bytes() as f64 / voxels,
                100.0 * phase.lowest_free as f64 / total as f64,
                phase.seconds,
            );
        }
    }
}

#[test]
#[ignore = "heavy: hu-gpu, SLIDESIM_STUDY"]
fn the_device_memory_of_each_phase_stays_within_64_bytes_per_voxel() {
    // The study SLIDESIM_STUDY (its voxels at SLIDESIM_STUDY_UM um where given) in single
    // precision on one card with the well links as a run lays them out on a card without room to
    // spare for the stored links, the layout BYTES_PER_VOXEL_MAX bounds (walked, unless storing
    // them takes no more: `stores_well_links` at no free memory): in each phase (the perfusion,
    // the build of the plan, a sweep of 20 steps, the output of one time) the engine's buffers at
    // their peak with the step's graph take at most BYTES_PER_VOXEL_MAX bytes per voxel, and the
    // card keeps a tenth of its memory free. Then, for the report alone, the same phases with the
    // other layout where the plan has well links (stored, a run's choice where they fit the card
    // with a tenth of it free, which the limit does not bound; or walked, which no run takes where
    // storing them takes no more).
    let Some(device) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let Some(case) = Case::from_env() else { return };
    let voxels = case.problem.grid.len() as u64;
    let total = device.total_memory();
    let before = device.live_bytes();
    let sizes = PlanSizes::of(&case.problem);
    let need = |stored| early_need(&sizes, 1, None, None, Precision::Single, stored);
    let (bounded, other) = match stores_well_links(&sizes, need(true), need(false), 0, total) {
        true => (VoxelWellLinks::Stored, VoxelWellLinks::Walked),
        false => (VoxelWellLinks::Walked, VoxelWellLinks::Stored),
    };
    eprintln!(
        "| case | links | phase | engine B/voxel | graph B/voxel | B/voxel | least free | time |"
    );
    eprintln!("| --- | --- | --- | --- | --- | --- | --- | --- |");
    let gated = case.phases(&device, bounded, 0).unwrap();
    case.print(&format!("{bounded:?}, gated"), &gated, total);
    assert_eq!(device.live_bytes(), before, "the run freed all");
    if sizes.wells.wells > 0 && (other == VoxelWellLinks::Walked || can_store_well_links(&sizes)) {
        // A second capture in the process takes the driver's memory the first graph gave back,
        // which the free memory does not show: the graphs are of the same launches, and the
        // first's memory counts for both.
        match case.phases(&device, other, gated[1].graph) {
            Ok(phases) => case.print(&format!("{other:?}"), &phases, total),
            Err(e) => eprintln!("| {} | {other:?} | does not fit: {e} |", case.name),
        }
    }
    for phase in &gated {
        let per_voxel = |bytes: u64| bytes as f64 / voxels as f64;
        assert!(
            phase.bytes() <= BYTES_PER_VOXEL_MAX * voxels,
            "{}, {bounded:?}, {}: {:.2} bytes per voxel (the engine's {:.2}, the graph's {:.2}), \
             above {BYTES_PER_VOXEL_MAX}",
            case.name,
            phase.name,
            per_voxel(phase.bytes()),
            per_voxel(phase.peak),
            per_voxel(phase.graph),
        );
        assert!(
            phase.lowest_free >= total / 10,
            "{}, {bounded:?}, {}: {} bytes free at the least, below a tenth of the card's {total}",
            case.name,
            phase.name,
            phase.lowest_free
        );
    }
}
