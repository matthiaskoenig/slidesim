//! A voxel study end to end ([`run`]): the steady perfusion, the transport of the fields, the
//! store `result/5` and the summary `voxel-summary/2`, without PETSc.

pub mod output;
mod steps;
mod transport;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use contracts::{
    BileTerminalFlow, CellSolverKind, ContractError, FieldRuntime, GridMeta, ImageInfo, LobuleSpec,
    MeshOptions, MeshSource, PERFUSION_RTOL, Phase, Provenance, RESULT_VOXEL_CONTRACT, RunRecord,
    RuntimesRecord, Scene, SolverOptions, Study, TagFlow, TerminalFlow, ThreadsSource,
    ThreadsSummary, VOXEL_SUMMARY_VERSION, VoxelBileSummary, VoxelDevice, VoxelFluidBalance,
    VoxelMappingSummary, VoxelObservationSummary, VoxelObservationTimings, VoxelPerfusionSummary,
    VoxelPhases, VoxelResultMeta, VoxelSpec, VoxelSummary, VoxelTerminals, VoxelWellLinks,
    check_cells_precision, check_observation_grid, check_voxels, lobule_voxel_study,
};
use rayon::ThreadPoolBuilder;
use rayon::prelude::*;
use vessels::{TreeId, VesselTrees};

use self::output::{OutputJob, Writer};
use self::steps::{CellRun, FieldRun, Steps, VesselRows, linked_fields, steps};
use self::transport::{check_steps, ensure_fields_fit, plan_field, stops};
use crate::bile::Secreting;
use crate::cells::{CellModel, Cells};
use crate::host::HostRun;
use crate::lobule::{LobuleVoxels, lobule_grid};
use crate::observe::{self, Observation};
use crate::perfusion::{self, PerfusionSolution};
use crate::problem::terminal_tree;
use crate::provenance::{self, images};
use crate::store::{OutputPlan, RESULT_STORE, Store, Total};
use crate::transport::{DeviceFlows, Transport};
use crate::{CudaDevice, Device, Grid, PerfusionProblem, VesselGraph, VoxelError, host};

pub use contracts::DeviceChoice;

/// The environment variable of the number of threads, below `--threads` and above the default.
pub const THREADS_ENV: &str = "VOXSTRATA_THREADS";

/// The name of the summary in the output directory.
pub const SUMMARY_FILE: &str = "summary.json";

/// The properties of every run's store, in their order; then [`HELD_TAG`] with beads and for a
/// lobule, [`ZONATION`] for a lobule, the tissue's Darcy velocities ([`VELOCITIES`]) and, with
/// the bile phase, [`BILE_PROPERTIES`].
const PROPERTIES: [&str; 3] = ["pressure", "lumen_fraction", "tissue_fraction"];

/// The property of the held boundary each voxel lies in: 0 none, `k` the `k`-th of the group's
/// attribute `tags` (the beads' or the lobule's walls' tags, [`crate::PerfusionProblem::held`]).
pub const HELD_TAG: &str = "held_tag";

/// The property of a lobule's zonation at each voxel ([`LobuleVoxels::zonation`]).
pub const ZONATION: &str = "zonation";

/// The properties of the tissue's Darcy velocity along x, y and z, um/s
/// ([`perfusion::velocity`]).
const VELOCITIES: [&str; 3] = ["velocity_x", "velocity_y", "velocity_z"];

/// The properties of a run with the bile phase: the bile's pressure and its Darcy velocities.
const BILE_PROPERTIES: [&str; 4] = [
    "pressure_bile",
    "velocity_bile_x",
    "velocity_bile_y",
    "velocity_bile_z",
];

/// Runs the voxel study of the file `study_path` and writes `<out>/result.zarr` (`result/5`) and
/// `<out>/summary.json` (`voxel-summary/2`, also returned), `out` created if missing and the
/// store and the summary of an earlier run there removed once the study, its scene and the
/// vessel set or the lobule are read and checked (a run that fails before leaves them in place;
/// one that fails after removes what it wrote of its own store).
///
/// The run takes the study and its scene first, before it opens a device, so their errors are
/// the run's whatever device `options` ask for: a scene of `format: "voxels"`, or of `format:
/// "lobules"` with a study that gives `voxel.voxel_um` or of the finite elements mapped by
/// [`lobule_voxel_study`] at [`RunOptions::voxel_um`], the study checked against its scene by
/// [`check_voxels`] (and a lobule's observation against its grid, [`check_observation_grid`]);
/// with them the cell model of the study's `cells` ([`CellModel::load`]), built for the device
/// once it is known (on the CPU on the host, [`CellModel::host_library`]; on a CUDA device by
/// NVRTC); then the vessel set, or the lobule voxelized ([`LobuleVoxels`]), its veins held at
/// their walls and its zonation the map of the cells' parameters over it ([`Cells::new`]). It
/// assembles the perfusion problem and solves it on the
/// device of `options` ([`DeviceChoice::Cuda`] CUDA device 0, [`DeviceChoice::Auto`] that device
/// where it opens and else the CPU, with a line on stderr saying why) with their threads as host
/// threads (else [`THREADS_ENV`], else the CPUs the process may use), in the study's
/// `voxel.precision` on CUDA and in double on the CPU. With the bile phase (`bile`) it assembles
/// the bile's problem beside the blood's, both with the secretion ([`crate::bile::beside`]), and
/// solves it after the blood's, on a CUDA device once the blood's transport flows are built there
/// (their build frees the blood's solve's arrays), the bile's flows built from it. Then it builds
/// the transport of every field of the study on the problem and the flows of its phase ([`Phase`]),
/// on the same device and in the same precision, and with cells the cells of every tissue voxel of
/// their field on that device and in that precision ([`Cells::new`]), and steps them together from
/// time 0 to `time.end`: the implicit sweep and the implicit diffusion in steps of `time.dt` (each
/// field checked against the transport once the problem is assembled, before the perfusion is
/// solved), stopping at every output and curve time, the step before a stop shortened to it; with
/// cells Strang splitting, in split steps at the multiples of `cells.split_step` from time 0, a
/// stop ending the last before it (an output time inside a split step ends it; the curve step is a
/// whole multiple of the split step, so curve times end none early), each half a split step of the
/// cells' field, the cells over the whole split step and the other half; every other field advances
/// from stop to stop, as without cells. It writes the store:
///
/// - the properties `pressure` (the tissue's, Pa, NaN in a voxel without one), `lumen_fraction`
///   and `tissue_fraction` (each voxel's share, 1), with beads and for a lobule `held_tag` (the
///   held voxels' tag, 0 none and k the k-th of the group's attribute `tags`: a bead's
///   `A_terminal`, `P_terminal`, `V_terminal`, a lobule's `portal_wall`, `central_wall`), for a
///   lobule `zonation` (0 on the portal walls to 1 at the central vein, NaN in a voxel without
///   a cell: no tissue, or held by a vein), every coarse level the plain mean;
/// - each field's concentration in its phase at the output times (mM, NaN in a voxel outside it:
///   one held by a bead or a vein, or without tissue), every coarse level the mean weighted by
///   the phase's volume, `porosity * tissue_fraction` (a field of the bile phase's porosity the
///   bile's fraction);
/// - with cells, the images `cells.<state>` of each species state the cells store at the output
///   times (its concentration in its compartment, NaN in a voxel without a cell, every coarse
///   level weighted by its compartment's volume, plain for one of a fixed size), and with
///   `voxel.mri` and `voxel.ct` the images `mri` and `ct` of the MRI signal and the CT
///   attenuation ([`Observation`]), every coarse level the plain mean, so that level
///   `voxel.mri.level` is the MRI volume, written wherever `mri` is;
/// - each image at the output times and from the levels `voxel.images` chooses
///   ([`OutputPlan`]), by default every image at every output time from level 0;
/// - the vessel pieces of the trees with the flow into each from the side of its tree's root (in
///   um^3/s, negative where the fluid flows towards the root, as in the venous and the biliary
///   tree) and each field's concentration in their lumen at every output time: the blood's pieces
///   and then, with the bile phase, B's, a field's concentration NaN in the trees of the other
///   phase; for a lobule, which has no trees, none; with beads, which do not simulate the trees,
///   the pieces of the same graph with the flow and the concentrations NaN, rasterized as the store
///   is written, and none where the trees do not rasterize as that graph (a line on stderr says
///   why; the beads need only the terminals);
/// - the totals at every output time and every curve time (`voxel.curve_dt` from 0, and
///   `time.end`), merged in one ascending time course: per field the amounts in its phase (the
///   blood or the bile) and in the lumen, the amounts that entered and left through each tag of its
///   phase (of the blood the tags of the terminal mode, the beads of a tag or the roots of a tree,
///   0 for a tree that does not enter the box, or a lobule's walls; of the bile `B_root`, whose
///   outflow is the excreted amount), the amount the compensation of the flows' continuity residual
///   added, and the balance residual `amount - amount(0) - inflow + outflow - continuity` relative
///   to `amount(0) + inflow`, the amount being that in the phase, the lumen and the cells; with
///   cells, after their field's, the field's amount in the cells and the amount of each species
///   state the cells store; and with `voxel.regions`, `voxel.mri` or `voxel.ct` the curves of the
///   regions ([`Observation::names`]);
/// - the run's record ([`crate::provenance`]) in the root attributes, its fixed parts as the
///   store is created and its runtimes and end as the run finishes ([`Store::finish_with`]), and
///   the input files under `inputs/` ([`provenance::run_inputs`]), the command line of `options`
///   without its directories ([`provenance::command_line`]).
///
/// Every step but the summary's file runs on a rayon pool of the run's threads, but the store's
/// writing: from the properties on it runs on a thread of its own, its chunks compressed on a
/// pool of as many threads on a CUDA device and a quarter of them on the CPU, while the run goes
/// on ([`output::Writer`]), and on a CUDA device the levels of each output time are made on the
/// device and copied from it while the transport steps on ([`Transport::field_levels`]). The
/// store (but its record's `run`, `runtimes` and `infrastructure`) and the numbers of the summary
/// (but its timings) are the same on any number of threads, and on a CUDA device the same on
/// every run of the same build.
///
/// The observation (the regions' curves, the MRI and the CT, the cells' images) of the fields of
/// both phases runs where the transport does: on a CUDA device its sums and images are made there
/// ([`Observation::at`]).
///
/// Errors: [`VoxelError::Cuda`] for [`DeviceChoice::Cuda`] where no CUDA device opens;
/// [`VoxelError::Contract`] for a number of threads of 0 or a [`THREADS_ENV`] that is no number,
/// for a study or scene that cannot be read or is not a voxel study, and once the device is
/// known for a `cells.rtol` the precision used on it cannot hold
/// ([`check_cells_precision`]);
/// [`VoxelError::Cells`] for a cell model the voxel engine refuses, before the device
/// ([`VoxelError::Contract`] for an agent's `cell_species` that is no species state of the model
/// in its cells, [`observe::check_cell_species`], and for an image of `voxel.images` that is no
/// state the cells store, [`OutputPlan::new`], as early), and for its host build which
/// fails on the CPU, before the vessel set is read ([`VoxelError::Cuda`] for its build by NVRTC
/// which fails on a CUDA device, as early);
/// [`VoxelError::HostMemory`] for a grid the host has too little memory for
/// ([`host::ensure_host_fits`]), before the vessel set is read;
/// [`VoxelError::Contract`] for a field the voxel transport does not take, once the problem is
/// assembled and before the perfusion is solved;
/// [`VoxelError::Diffusion`] where a field's implicit diffusion does not converge in a step;
/// [`VoxelError::Memory`] on a CUDA device for a transport, with cells the transports and the
/// cells, with regions, MRI or CT the observation, its free memory cannot hold, from their arrays
/// ([`crate::cuda::memory::ensure_run_fits`]) once the problem is assembled and before the
/// perfusion is solved, else from each one's whole need before it allocates;
/// [`VoxelError::CellStep`] where the cell model of a voxel fails in a split step, naming the
/// voxel, the split step and the reason; [`VoxelError::FixedPoint`] on a CUDA device in single
/// precision where a field's amounts left the range of their fixed point, at the first stop after
/// (an output time, a curve time or the end), naming the field and the times between which it
/// happened; and every error of [`PerfusionProblem::assemble`],
/// [`crate::bile::beside`], [`perfusion::solve`], [`Cells`],
/// [`crate::transport::TransportPlan::new`], [`crate::transport::TransportPlan::with_step`],
/// [`crate::transport::Transport`], [`Store`] and its writer ([`output::Writer`]).
pub fn run(
    study_path: &Path,
    out: &Path,
    options: &RunOptions,
) -> Result<VoxelSummary, VoxelError> {
    run_with(study_path, out, options, |_| {})
}

/// How a voxel run runs, and how it was started.
#[derive(Debug, Clone)]
pub struct RunOptions {
    /// The device asked for.
    pub device: DeviceChoice,
    /// The host threads asked for: `None` for [`THREADS_ENV`], else the CPUs the process may use.
    pub threads: Option<usize>,
    /// The voxel edge in um a lobule study of the finite elements is mapped to the voxel engine
    /// at before it runs ([`lobule_voxel_study`]): the run is the mapped study's, its record
    /// holds the study's file as given and the mapped study as the resolved one. `None` runs the
    /// study as it is.
    pub voxel_um: Option<f64>,
    /// The command line that started the run, the program first, for the run's record
    /// ([`crate::provenance::command_line`] cuts its directories); empty for a run started by
    /// other code than a command.
    pub command: Vec<String>,
    /// Called with the mapping of a run with [`RunOptions::voxel_um`] once the study is mapped,
    /// before anything is voxelized or solved: the command line's hook to print the differences
    /// before the run. The summary keeps them ([`VoxelSummary::mapping`]).
    pub on_mapping: Option<fn(&VoxelMappingSummary)>,
}

impl RunOptions {
    /// A run on `device` with `threads` host threads, started by other code than a command.
    pub fn new(device: DeviceChoice, threads: Option<usize>) -> RunOptions {
        RunOptions {
            device,
            threads,
            voxel_um: None,
            command: Vec::new(),
            on_mapping: None,
        }
    }
}

/// [`run`], calling `on_store` with the path of the store on the run's thread once the store is
/// created and before its writer starts: the tests' hook to fail the writing of a run at a
/// point of their choosing.
#[doc(hidden)]
pub fn run_with(
    study_path: &Path,
    out: &Path,
    options: &RunOptions,
    on_store: impl FnOnce(&Path) + Send,
) -> Result<VoxelSummary, VoxelError> {
    run_solving_to(study_path, out, options, PERFUSION_RTOL, on_store, &|_| {})
}

/// [`run`] with the perfusion solved to the relative tolerance `perfusion_rtol` (its residual
/// and its flows' imbalance) instead of the run's 1e-10: the tests' hook to compare two runs
/// whose own perfusions agree far below what they compare (a CUDA run against a CPU run, each
/// solving its own perfusion).
///
/// Errors: those of [`run`], and [`VoxelError::Contract`] for a tolerance that is not finite
/// and positive.
#[doc(hidden)]
pub fn run_with_perfusion_rtol(
    study_path: &Path,
    out: &Path,
    options: &RunOptions,
    perfusion_rtol: f64,
) -> Result<VoxelSummary, VoxelError> {
    run_solving_to(study_path, out, options, perfusion_rtol, |_| {}, &|_| {})
}

/// [`run_with_perfusion_rtol`], calling `on_flows` with the phase as each build of a phase's
/// transport flows on a CUDA device starts, within the time the run counts for the build: the
/// tests' hook to lengthen a build and see where its time lands in the summary.
///
/// Errors: those of [`run_with_perfusion_rtol`].
#[doc(hidden)]
pub fn run_with_flows_hook(
    study_path: &Path,
    out: &Path,
    options: &RunOptions,
    perfusion_rtol: f64,
    on_flows: &(dyn Fn(Phase) + Sync),
) -> Result<VoxelSummary, VoxelError> {
    run_solving_to(study_path, out, options, perfusion_rtol, |_| {}, on_flows)
}

/// [`run_with`] with the perfusion solved to `perfusion_rtol`, calling `on_flows` as each build
/// of a phase's device flows starts ([`run_with_flows_hook`]).
fn run_solving_to(
    study_path: &Path,
    out: &Path,
    options: &RunOptions,
    perfusion_rtol: f64,
    on_store: impl FnOnce(&Path) + Send,
    on_flows: &(dyn Fn(Phase) + Sync),
) -> Result<VoxelSummary, VoxelError> {
    let started = Instant::now();
    let started_utc = provenance::now_utc();
    log::info!("voxel run: setup");
    let device = options.device;
    let threads = run_threads(options.threads)?;
    let command = provenance::command_line(&options.command);
    // The study first: its own error comes before any of the device.
    // Their bytes kept for the run's record, which digests the bytes the run loaded, as it does
    // the cell model's ([`CellModel::sbml`]).
    let (study, study_bytes) = Study::read(study_path)?;
    // The keys the study's file gives, which tell its values from its contract's defaults in the
    // images' descriptions.
    let study_keys = images::StudyKeys::of(&study_bytes);
    let (scene, scene_bytes) = Scene::read(&study.scene)?;
    // A lobule study of the finite elements mapped to the voxel engine at the edge asked for:
    // the run is the mapped study's, its input files the study's as given; its differences told
    // (`RunOptions::on_mapping`) and kept in the summary.
    let (study, mapping) = match options.voxel_um {
        Some(voxel_um) => {
            let mapped = lobule_voxel_study(&study, &scene, voxel_um)?;
            let mapping = VoxelMappingSummary {
                voxel_um,
                differences: mapped.differences,
            };
            if let Some(on_mapping) = options.on_mapping {
                on_mapping(&mapping);
            }
            (mapped.study, Some(mapping))
        }
        None => (study, None),
    };
    check_voxels(&study, &scene)?;
    let Some(perfusion) = &study.perfusion else {
        unreachable!("check_voxels refuses a study without perfusion");
    };
    let options = study.voxel.clone().unwrap_or_default();
    let geometry = match &scene.mesh {
        MeshSource::Voxels(spec) => RunScene::Vessels(spec),
        MeshSource::Lobules(spec) => {
            let voxel_um = (options.voxel_um).expect("check_voxels requires voxel.voxel_um");
            let grid = lobule_grid(spec, scene.dimension, voxel_um)?;
            // The observation's boxes against the grid the lobules make, which check_voxels
            // cannot know.
            check_observation_grid(&options, grid.min_um, grid.voxel_um, grid.dims)?;
            RunScene::Lobules {
                spec,
                dimension: scene.dimension,
                grid,
            }
        }
        _ => unreachable!("check_voxels refuses a scene of another format"),
    };
    let dims = geometry.dims()?;
    let precision = options.precision;
    let not_run = parts_not_run(&study);
    if !not_run.is_empty() {
        eprintln!(
            "voxstrata: the voxel engine does not run the study's {}",
            not_run.join(", ")
        );
    }
    // The cell model is the study's: its code generated now, so a model the voxel engine refuses
    // stops the run before the device.
    let generating = Instant::now();
    let study_dir = study_path.parent().unwrap_or(Path::new(""));
    let cell_model = match &study.cells {
        Some(spec) => Some(Arc::new(CellModel::load(spec, &study.fields, study_dir)?)),
        None => None,
    };
    if let Some(model) = &cell_model {
        observe::check_cell_species(&options, model)?;
    }
    // The images of the store, the study's fields and the observation's, and the output times
    // and levels each is written at: an image the run does not make (a state the cells do not
    // store) stops the run before the device.
    let images: Vec<String> = (study.fields.iter().map(|f| f.id.clone()))
        .chain(observe::image_names(&options, cell_model.as_deref()))
        .collect();
    let plan = OutputPlan::new(
        &options,
        &study.time.outputs,
        &images,
        contracts::level_dims(dims).len(),
        options.mri.as_ref().map(|m| m.level),
    )?;
    let mut generated = generating.elapsed().as_secs_f64();
    let on = match device {
        DeviceChoice::Cuda => Device::Cuda(CudaDevice::open(0)?),
        // Auto falls back to the CPU only where no CUDA device opens, saying why; an error of
        // the solve on a device that opened is the run's.
        DeviceChoice::Auto => match CudaDevice::open(0) {
            Ok(gpu) => Device::Cuda(gpu),
            Err(e) => {
                eprintln!("voxstrata: the voxel run is on the CPU, no CUDA device opens: {e}");
                Device::Cpu {
                    threads: threads.count,
                }
            }
        },
        DeviceChoice::Cpu => Device::Cpu {
            threads: threads.count,
        },
    };
    let used = match on {
        Device::Cpu { .. } => VoxelDevice::Cpu,
        Device::Cuda(_) => VoxelDevice::Cuda,
    };
    // The cells' tolerance against the precision they run in, which the device decides: on the
    // CPU double, whatever the study asks.
    check_cells_precision(&study, on.precision_used(precision))?;
    if let Some(model) = &cell_model {
        // The build of the cell model for the device now, before the vessel set is read and
        // anything is solved: a compiler which fails (C++ on the CPU, NVRTC on a CUDA device)
        // stops the run at once. The cells' own build after the plans finds it.
        let building = Instant::now();
        crate::cells::build(model, &on, on.precision_used(precision))?;
        generated += building.elapsed().as_secs_f64();
    }
    // The host memory the run takes at least, before it reads or allocates anything large.
    let voxels = dims.iter().map(|&n| n as u64).product();
    let voxel_um = geometry.voxel_um();
    // The fields whose diffusion may take the V-cycle, counted as a device counts them.
    let vcycle = (study.fields.iter())
        .filter(|field| {
            let diffusing = crate::transport::diffusing_of(field, voxel_um, dims, study.time.dt);
            diffusing == crate::cuda::memory::Diffusing::VCycle
        })
        .count();
    let host_run = HostRun {
        voxels,
        fields: study.fields.len(),
        cells: cell_model.as_ref().map(|model| model.stored.len()),
        observation: cell_model.is_some() || observe::observes(&options),
        bile: study.bile.is_some(),
        vcycle,
        zonation: matches!(geometry, RunScene::Lobules { .. }),
    };
    host::ensure_host_fits(&host_run, &on, host::available_host_memory())?;
    let pool = (ThreadPoolBuilder::new().num_threads(threads.count).build())
        .map_err(|e| VoxelError::Solver(format!("a pool of {} threads: {e}", threads.count)))?;
    // The vessel set of a voxels scene, or the lobules of a lobules scene on their grid: a vein
    // no voxel of the grid holds is refused here, before the outputs of an earlier run go.
    let mut raw = None;
    let mut lobule = None;
    match &geometry {
        RunScene::Vessels(spec) => raw = Some(VesselTrees::load(&spec.path)?),
        RunScene::Lobules {
            spec, dimension, ..
        } => {
            let voxels = pool.install(|| LobuleVoxels::new(spec, *dimension, voxel_um))?;
            lobule = Some(voxels);
        }
    }
    // The input files of the run's record and its store, read once the vessel set is.
    let model_bytes = cell_model.as_ref().map(|model| model.sbml.as_bytes());
    let vessel_set = match &geometry {
        RunScene::Vessels(spec) => Some(spec.path.as_path()),
        RunScene::Lobules { .. } => None,
    };
    let inputs = provenance::run_inputs(
        study_path,
        &study,
        &study_bytes,
        &scene_bytes,
        model_bytes,
        vessel_set,
    )?;
    drop((study_bytes, scene_bytes));
    prepare_out(out)?;
    let ran = pool.install(|| {
        // A lobule's zonation, the one part of its voxels the run reads after the assembly (the
        // store's property, the cells' map); the rest dropped with them.
        let mut zonation: Option<Vec<f32>> = None;
        let problem = match (&geometry, lobule.take()) {
            (RunScene::Vessels(spec), _) => {
                let trees = raw.as_ref().expect("the trees are read");
                PerfusionProblem::assemble(spec, perfusion, trees)?
            }
            (RunScene::Lobules { spec, .. }, Some(voxels)) => {
                let problem = PerfusionProblem::assemble_lobule(&voxels, spec, perfusion)?;
                zonation = Some(voxels.zonation);
                problem
            }
            (RunScene::Lobules { .. }, None) => unreachable!("the lobules are voxelized"),
        };
        // In a study with the bile phase the bile's problem beside the blood's, both with the
        // secretion: the bile's source, the blood's sink.
        let (mut problem, bile) = match (&study.bile, &geometry) {
            (Some(bile), RunScene::Vessels(spec)) => {
                let trees = raw.as_ref().expect("the trees are read");
                let phases = crate::bile::beside(spec, bile, trees, problem)?;
                (phases.blood, Some((phases.bile, phases.secreting)))
            }
            (Some(_), RunScene::Lobules { .. }) => {
                unreachable!("check_voxels refuses the bile of a lobules scene")
            }
            (None, _) => (problem, None),
        };
        let (mut bile_problem, secreting) = bile.unzip();
        // Every field on the problem of its phase at the step: a field the transport does not
        // take is refused now, before the solves and the first field's steps.
        check_steps(
            &problem,
            bile_problem.as_ref(),
            &study.fields,
            study.time.dt,
        )?;
        let grid = problem.grid;
        let terminals = geometry.terminals();
        let beads = terminals == Some(VoxelTerminals::Beads);
        // The tags of the blood's held voxels, of its totals and its store's `held_tag`: the
        // beads' or the lobule's walls; the trees' roots are their own.
        let held_tags: Vec<String> = problem.held.iter().map(|h| h.tag.clone()).collect();
        // The observation of the regions, the MRI and the CT, and the images of the cells, of the
        // fields of both phases, from the blood's problem's grid and tissue and each phase's
        // vessel pieces.
        let observing = Instant::now();
        let observation = if cell_model.is_some() || observe::observes(&options) {
            log::info!("voxel run: observation: setup");
            let model = cell_model.as_deref();
            let bile = bile_problem.as_ref();
            Some(Observation::new(
                &problem,
                bile,
                &options,
                &study.fields,
                model,
            )?)
        } else {
            None
        };
        let observation_setup = observing.elapsed().as_secs_f64();
        // The way the flows on a CUDA device come by the well links, as the early check chooses.
        let mut links = VoxelWellLinks::Bins;
        if let Device::Cuda(gpu) = &on {
            // The solves, the transports' arrays, the cells' and the observation's on the device,
            // each phase's from its problem's cells and faces and the observation's from its
            // lumen maps, before the perfusion is solved: a grid whose solves, transports, cells
            // and observation cannot fit is refused now, not after the blood's solve, the bile's
            // or the properties. What the device's memory pool keeps of the buffers freed before,
            // the process's other code's included, counts as free, as it does for each part's own
            // check (`CudaDevice::ensure_fits`).
            gpu.release_memory()?;
            let (free, total) = (gpu.free_memory()?, gpu.total_memory());
            let cells = cell_model.as_deref();
            let observe = (observation.as_ref())
                .filter(|o| o.takes_curves())
                .map(Observation::device_sizes);
            let bile = bile_problem.as_ref();
            links = ensure_fields_fit(
                &problem,
                bile,
                &study.fields,
                cells,
                observe,
                (precision, study.time.dt),
                [free, total],
            )?;
            // The observation's program built and its arrays made on the device now, before the
            // perfusion: a compiler which fails or arrays which do not fit stop the run before
            // the solve.
            if let Some(observation) = observation.as_ref().filter(|o| o.takes_curves()) {
                observation.on_device(gpu, precision)?;
            }
        }
        // The cell model's code generated and built in the setup is the cells' phase, the
        // observation's setup its own.
        let setup = started.elapsed().as_secs_f64() - generated - observation_setup;

        log::info!("voxel run: perfusion");
        let solving = Instant::now();
        // On a CUDA device the pressures and the conductances stay there after the solve for the
        // transport's flows, which are built there.
        let (solution, on_device) = match &on {
            Device::Cuda(gpu) => {
                let (solution, on_device) =
                    perfusion::solve_on_device(&problem, gpu, precision, perfusion_rtol)?;
                (solution, Some(on_device))
            }
            Device::Cpu { .. } => (
                perfusion::solve(&problem, &on, precision, perfusion_rtol)?,
                None,
            ),
        };
        let solve = solving.elapsed().as_secs_f64();
        // The tissue's velocities from the solve's faces, the store's properties (12 bytes per
        // voxel until the writer takes them); then the conductances are the solve's alone.
        let velocities = perfusion::velocities(&problem, &solution.tissue_pa);
        problem.face_g = Default::default();
        let of_phase = |phase: Phase| study.fields.iter().any(|f| f.phase == phase);
        // On a CUDA device the blood's transport flows are built there once from its solve,
        // shared by every field of the blood phase; their build frees the solve's arrays, so
        // before the bile's solve. Its wall time is the plan's of the phase's first field.
        let (mut blood_build, mut bile_build) = (0.0, 0.0);
        // The most bytes the run's buffers held on the device at once, for its record: the
        // device's peak read before each of its restarts (the builds of the flows, the steps)
        // and after the steps.
        let mut device_peak = 0;
        let blood_flows = match (&on, on_device) {
            (Device::Cuda(gpu), Some(perfusion)) if of_phase(Phase::Blood) => {
                device_peak = gpu.peak_bytes();
                let building = Instant::now();
                on_flows(Phase::Blood);
                let built = device_flows(&problem, perfusion, gpu, Phase::Blood, links)?;
                blood_build = building.elapsed().as_secs_f64();
                Some(built)
            }
            _ => None,
        };
        // The bile's solve after the blood's, and on a CUDA device the bile's flows from it.
        let mut bile_solve = 0.0;
        let mut bile_flows = None;
        let mut bile_velocities = None;
        let bile_solution = match &mut bile_problem {
            Some(bile) => {
                log::info!("voxel run: bile");
                let solving = Instant::now();
                let (solved, on_device) = match &on {
                    Device::Cuda(gpu) => {
                        let (solved, on_device) =
                            perfusion::solve_on_device(bile, gpu, precision, perfusion_rtol)?;
                        (solved, Some(on_device))
                    }
                    Device::Cpu { .. } => (
                        perfusion::solve(bile, &on, precision, perfusion_rtol)?,
                        None,
                    ),
                };
                bile_solve = solving.elapsed().as_secs_f64();
                bile_velocities = Some(perfusion::velocities(bile, &solved.tissue_pa));
                bile.face_g = Default::default();
                let dry = secreting.as_ref().map_or(0.0, |s| s.dry_tissue_um3);
                log::info!(
                    "voxel run: the bile's solve in {bile_solve:.3} s: {} iterations, residual \
                     {:e}, imbalance {:e}; {dry:e} um^3 of tissue without secretion",
                    solved.iterations,
                    solved.residual,
                    solved.imbalance,
                );
                if let (Device::Cuda(gpu), Some(on_device)) = (&on, on_device)
                    && of_phase(Phase::Bile)
                {
                    device_peak = device_peak.max(gpu.peak_bytes());
                    let building = Instant::now();
                    on_flows(Phase::Bile);
                    bile_flows = Some(device_flows(bile, on_device, gpu, Phase::Bile, links)?);
                    bile_build = building.elapsed().as_secs_f64();
                }
                Some(solved)
            }
            None => None,
        };

        log::info!("voxel run: properties");
        let writing = Instant::now();
        let bile_properties = match &bile_solution {
            Some(_) => &BILE_PROPERTIES[..],
            None => &[],
        };
        let held_property = (!held_tags.is_empty()).then_some(HELD_TAG);
        let zonation_property = zonation.as_ref().map(|_| ZONATION);
        let properties: Vec<String> = (PROPERTIES.iter())
            .chain(&held_property)
            .chain(&zonation_property)
            .chain(&VELOCITIES)
            .chain(bile_properties)
            .map(|p| p.to_string())
            .collect();
        // The run's record: its fixed parts now, its runtimes and its end as it finishes.
        let devices: Vec<&CudaDevice> = match &on {
            Device::Cuda(gpu) => vec![gpu],
            Device::Cpu { .. } => Vec::new(),
        };
        let blood_porosity = match study.fields.iter().find(|f| f.phase == Phase::Blood) {
            Some(field) => contracts::voxel_field(field, study.bile.as_ref())?.porosity,
            None => 0.0,
        };
        let record = Provenance {
            simulation: inputs.simulation.clone(),
            engine: provenance::engine_record(),
            voxels: provenance::voxels(&grid),
            composition: provenance::composition(
                &problem,
                bile_problem.as_ref(),
                secreting.as_ref(),
                blood_porosity,
            ),
            settings: inputs.settings.clone(),
            run: RunRecord {
                started_utc,
                ended_utc: None,
                command,
                threads: threads.count,
                ranks: 1,
                device_requested: device,
                device_used: used,
                precision_requested: precision,
                precision_used: on.precision_used(precision),
            },
            runtimes: None,
            infrastructure: provenance::infrastructure(&devices),
        };
        let meta = VoxelResultMeta {
            contract: RESULT_VOXEL_CONTRACT.to_string(),
            grid: GridMeta {
                min_um: grid.min_um,
                voxel_um: grid.voxel_um,
                dims: grid.dims,
            },
            times: study.time.outputs.clone(),
            fields: images,
            properties,
            mri_level: options.mri.as_ref().map(|m| m.level),
            provenance: Some(record),
        };
        // The store is written on threads of its own from here, while the run goes on: the
        // properties wait in the host's memory to be written while the plans are built.
        let queue = output::QUEUED_BYTES_PER_VOXEL.saturating_mul(voxels);
        let files: Vec<(&str, &[u8])> = (inputs.files.iter())
            .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
            .collect();
        let context = images::RunContext {
            study: &study,
            geometry: match terminals {
                Some(VoxelTerminals::Trees) => images::Geometry::Trees,
                Some(VoxelTerminals::Beads) => images::Geometry::Beads,
                None => images::Geometry::Lobules,
            },
            keys: &study_keys,
            blood_trees: images::trees(&problem),
            bile_trees: bile_problem.as_ref().map_or(Vec::new(), images::trees),
            perfusion_rtol,
            blood_roots: (problem.graph.roots.iter().zip(&problem.root_pa))
                .map(|(root, &pressure_pa)| {
                    let tag = format!("{}_root", root.tree.letter());
                    let given = perfusion.boundaries.iter().any(|b| b.tag == tag);
                    let source = if given {
                        images::the_study()
                    } else {
                        let set = inputs.simulation.vessels.as_ref();
                        images::vessel_set_root(
                            &set.expect("a run of a voxels scene records its vessel set")
                                .name,
                        )
                    };
                    images::RootPressure {
                        tag,
                        pressure_pa,
                        source,
                    }
                })
                .collect(),
        };
        let described = descriptions(&context, cell_model.as_deref(), observation.as_ref());
        let store = Store::create(out, &grid, &meta, &files, &described)?;
        on_store(&out.join(RESULT_STORE));
        let writer = Writer::new(store, writer_threads(&on, threads.count), queue)?;
        // Each property with its description, made from the perfusion and the bile it is solved
        // with.
        let info = |name: &str| images::property_info(name, &context);
        let property = |name: &str, values: Vec<f32>| {
            writer.submit(OutputJob::Property {
                name: name.into(),
                info: info(name)?,
                values,
                weight: None,
                tags: None,
            })
        };
        // A velocity's coarse levels are its means weighted by the tissue's volume: the tissue
        // fractions made once (4 bytes per voxel), shared by the velocities' jobs until the last
        // is written.
        let tissue = problem.fractions.tissue_shared();
        let velocity = |name: &str, values: Vec<f32>| {
            writer.submit(OutputJob::Property {
                name: name.into(),
                info: info(name)?,
                values,
                weight: Some(Arc::clone(&tissue)),
                tags: None,
            })
        };
        // The velocities first: made with the solves, they are held anyway, and written first
        // they and their weight are freed before the properties made here wait in the queue
        // beside them, and before the plans.
        for (name, values) in VELOCITIES.iter().zip(velocities) {
            velocity(name, values)?;
        }
        if let Some(velocities) = bile_velocities {
            for (name, values) in BILE_PROPERTIES[1..].iter().zip(velocities) {
                velocity(name, values)?;
            }
        }
        drop(tissue);
        property(
            "pressure",
            solution.tissue_pa.iter().map(|&p| p as f32).collect(),
        )?;
        property("lumen_fraction", problem.fractions.lumen_values())?;
        property("tissue_fraction", problem.fractions.tissue_values())?;
        if !held_tags.is_empty() {
            writer.submit(OutputJob::Property {
                name: HELD_TAG.into(),
                info: info(HELD_TAG)?,
                values: problem.held_tag.iter().map(|&t| f32::from(t)).collect(),
                weight: None,
                tags: Some(held_tags.clone()),
            })?;
        }
        if let Some(zonation) = &zonation {
            // The zonation where the voxel holds a cell (tissue and no vein), as the cells read
            // it; NaN elsewhere.
            let cells = (zonation.par_iter().enumerate())
                .map(|(v, &z)| {
                    if problem.fractions.tissue(v) > 0.0 && problem.held_tag[v] == 0 {
                        z
                    } else {
                        f32::NAN
                    }
                })
                .collect();
            property(ZONATION, cells)?;
        }
        if let Some(solved) = &bile_solution {
            property(
                BILE_PROPERTIES[0],
                solved.tissue_pa.iter().map(|&p| p as f32).collect(),
            )?;
        }
        let vessels = |graph: VesselGraph, flows: Vec<f64>| {
            writer.submit(OutputJob::Vessels { graph, flows })
        };
        let mut vessel_rows = None;
        if let Some(trees) = raw.as_ref().filter(|_| beads) {
            // The pieces of the trees, which the beads do not simulate, for a viewer's tubes:
            // where the trees are no graph the run can rasterize, the store has none, and the
            // run goes on (the beads need only the terminals).
            match VesselGraph::rasterize(trees, &grid, perfusion.viscosity, Phase::Blood) {
                Ok(graph) => {
                    let flows = vec![f64::NAN; graph.nodes.len()];
                    vessels(graph, flows)?;
                }
                Err(e) => log::warn!(
                    "the store has no vessels for a viewer's tubes: the trees do not rasterize \
                     as a graph: {e}"
                ),
            }
        } else if raw.is_some() {
            // The blood's pieces and then, with the bile phase, B's, each with its phase's
            // flows.
            let mut flows = node_flows(&problem.graph, &solution);
            let graph = match (&bile_problem, &bile_solution) {
                (Some(bile), Some(solved)) => {
                    flows.extend(node_flows(&bile.graph, solved));
                    problem.graph.joined(&bile.graph)
                }
                _ => problem.graph.clone(),
            };
            vessel_rows = Some(VesselRows {
                blood: problem.graph.nodes.len(),
                bile: bile_problem.as_ref().map_or(0, |b| b.graph.nodes.len()),
            });
            vessels(graph, flows)?;
        }
        drop(raw.take());
        let mut output = writing.elapsed().as_secs_f64();
        let bile_phase = match (&bile_problem, &bile_solution, &secreting) {
            (Some(problem), Some(solution), Some(secreting)) => Some(BilePhase {
                problem,
                solution,
                secreting,
            }),
            _ => None,
        };
        let perfusion_summary =
            perfusion_summary(terminals, &problem, &solution, bile_phase.as_ref());

        let stops = stops(&study.time.outputs, study.time.end, study.curve_dt());
        // The tags of the blood's totals: the terminal mode's of a voxels scene, a lobule's walls.
        let blood_tags: Vec<String> = match terminals {
            Some(terminals) => terminals.tags().map(String::from).into(),
            None => held_tags.clone(),
        };
        let mut totals = vec![Total {
            name: "time".into(),
            units: "s".into(),
            description: "the times of the time courses: the output and the curve times".into(),
            values: stops.iter().map(|s| s.t).collect(),
        }];
        // Each phase's problem and its solution on the CPU, its flows on a CUDA device, until the
        // last plan of a field of the phase: the transports run without them, the host memory
        // of their steps the transports' alone. Every field's transport is built before any
        // steps, and they step together.
        let last_of = |phase: Phase| study.fields.iter().rposition(|f| f.phase == phase);
        let on_cpu = matches!(on, Device::Cpu { .. });
        let mut blood = PhaseFlows {
            problem: Some(problem),
            solution: on_cpu.then_some(solution),
            flows: blood_flows,
            build: blood_build,
            last: last_of(Phase::Blood),
        };
        let mut bile = PhaseFlows {
            problem: bile_problem,
            solution: bile_solution.filter(|_| on_cpu),
            flows: bile_flows,
            build: bile_build,
            last: last_of(Phase::Bile),
        };
        for phase in [&mut blood, &mut bile] {
            if phase.last.is_none() {
                phase.drop_all();
            }
        }
        if let Device::Cuda(gpu) = &on {
            // The steps' peak from here: the flows, every field's transport, the cells and what
            // the steps allocate.
            device_peak = device_peak.max(gpu.peak_bytes());
            gpu.reset_peak_bytes();
        }
        let mut fields = Vec::with_capacity(study.fields.len());
        for (i, field) in study.fields.iter().enumerate() {
            log::info!("voxel run: transport of {}: plan", field.id);
            let planning = Instant::now();
            let phase = match field.phase {
                Phase::Blood => &mut blood,
                Phase::Bile => &mut bile,
            };
            let last = phase.last == Some(i);
            // The build of the phase's flows on a CUDA device counts in its first field's plan.
            let built = std::mem::take(&mut phase.build);
            let assembled = phase
                .problem
                .as_ref()
                .expect("held to its phase's last field");
            let transport = match &on {
                Device::Cpu { threads } => {
                    let flow = phase.solution.as_ref().expect("held on the CPU");
                    let plan = plan_field(assembled, flow, field, &options, study.time.dt)?;
                    if last {
                        phase.drop_all();
                    }
                    Transport::new(plan, *threads)?
                }
                Device::Cuda(_) => {
                    let on_flows = phase.flows.as_ref().expect("built for a phase with fields");
                    let (dt, options) = (study.time.dt, &options);
                    let transport =
                        Transport::on_device(on_flows, assembled, field, options, dt, precision)?;
                    if last {
                        phase.drop_all();
                    }
                    transport
                }
            };
            fields.push(FieldRun {
                spec: field,
                transport,
                plan: built + planning.elapsed().as_secs_f64(),
            });
        }

        // The cells of the linked fields' tissue voxels, their model built on the host.
        let cells = match (&cell_model, &study.cells) {
            (Some(model), Some(spec)) => {
                let linked: Vec<&str> = model.links.iter().map(|l| l.field.as_str()).collect();
                log::info!("voxel run: cells of {}: setup", linked.join(", "));
                let building = Instant::now();
                let places: Vec<usize> = (linked.iter())
                    .map(|&id| {
                        (study.fields.iter())
                            .position(|f| f.id == id)
                            .expect("check_voxels refuses cells of a field the study does not have")
                    })
                    .collect();
                let mut transports: Vec<&mut Transport> = (linked_fields(&mut fields, &places)
                    .into_iter())
                .map(|f| &mut f.transport)
                .collect();
                let cells = Cells::new(
                    Arc::clone(model),
                    &mut transports,
                    study.bile.as_ref().map_or(0.0, |b| b.fraction),
                    threads.count,
                    on.precision_used(precision),
                    zonation.as_deref(),
                )?;
                let setup = generated + building.elapsed().as_secs_f64();
                Some(CellRun::new(
                    cells,
                    Arc::clone(model),
                    spec.clone(),
                    places,
                    setup,
                ))
            }
            _ => None,
        };

        let run = Steps {
            plan: &plan,
            end: study.time.end,
            stops: &stops,
            blood_tags: &blood_tags,
            vessels: vessel_rows,
            observation: observation.as_ref(),
        };
        let stepped = steps(&run, fields, cells, &writer)?;
        if let Device::Cuda(gpu) = &on {
            let peak = gpu.peak_bytes();
            device_peak = device_peak.max(peak);
            log::info!(
                "voxel run: the steps' peak on the device: {peak} bytes held, {:.1} per voxel \
                 (the flows, the fields' transports and outputs, the cells)",
                peak as f64 / voxels as f64
            );
        }
        output += stepped.output_time;
        totals.extend(stepped.totals);

        log::info!("voxel run: totals");
        let writing = Instant::now();
        let (mut store, waited) = writer.finish()?;
        log::info!("voxel run: the run waited {waited:.3} s for the store's writer");
        store.write_totals(&totals)?;
        let phases = |output: f64| VoxelPhases {
            setup,
            perfusion: solve,
            bile: bile_solve,
            transport: stepped.transport_time,
            cells: stepped.cells_time,
            observation: observation_setup + stepped.curves_time + stepped.volumes_time,
            output,
            total: started.elapsed().as_secs_f64(),
        };
        // The record's runtimes as the store finishes; the summary's output and total also hold
        // the last write of the record.
        let finishing = phases(output + writing.elapsed().as_secs_f64());
        store.finish_with(runtimes(&finishing, &stepped.transport, &on, device_peak))?;
        output += writing.elapsed().as_secs_f64();
        let phases = phases(output);

        let summary = VoxelSummary {
            version: VOXEL_SUMMARY_VERSION.to_string(),
            device: contracts::DeviceSummary {
                requested: device,
                used,
                precision: on.precision_used(precision),
            },
            threads,
            grid: meta.grid,
            perfusion: perfusion_summary,
            transport: stepped.transport,
            cells: stepped.cells,
            observation: (observation.as_ref())
                .filter(|_| observe::observes(&options))
                .map(|observation| VoxelObservationSummary {
                    regions: observation.regions().ids().to_vec(),
                    mri_level: observation.mri_level(),
                    lumen: observation.lumen_counts(),
                    timings: VoxelObservationTimings {
                        curves: stepped.curves_time,
                        volumes: stepped.volumes_time,
                    },
                }),
            phases,
            mapping: mapping.clone(),
        };
        let path = out.join(SUMMARY_FILE);
        let text = serde_json::to_string_pretty(&summary).expect("a summary is JSON") + "\n";
        std::fs::write(&path, text)
            .map_err(|e| VoxelError::Store(format!("cannot write {}: {e}", path.display())))?;
        Ok(summary)
    });
    if ran.is_err() {
        // A run that fails leaves no partial store behind (the properties of a perfusion whose
        // transport failed, say): the store and the summary are a finished run's alone. The
        // run's own error is the one returned; a removal that fails says so on stderr, so that
        // what it left behind is explained.
        if let Err(e) = prepare_out(out) {
            eprintln!("voxstrata: the failed voxel run's outputs remain: {e}");
        }
    }
    ran
}

/// The runtimes of a run's record: the wall times of its phases `phases` and of each field's
/// transport `transport` (its plan, its steps and its output), the host's peak memory so far, and
/// on a CUDA device (`on`) the most bytes its buffers held there at once, `device_peak`.
fn runtimes(
    phases: &VoxelPhases,
    transport: &[contracts::VoxelTransportSummary],
    on: &Device,
    device_peak: u64,
) -> RuntimesRecord {
    let phases = serde_json::to_value(phases).expect("the phases are JSON");
    RuntimesRecord {
        phases: serde_json::from_value(phases).expect("the phases are numbers by name"),
        fields: (transport.iter())
            .map(|t| FieldRuntime {
                field: t.field.clone(),
                plan_s: t.timings.plan,
                steps_s: t.timings.steps,
                output_s: t.timings.output,
            })
            .collect(),
        host_peak_bytes: provenance::host_peak_bytes(),
        device_peak_bytes: match on {
            Device::Cuda(_) => vec![device_peak],
            Device::Cpu { .. } => Vec::new(),
        },
    }
}

/// The geometry a run voxelizes: the grid and the vessel set of a voxels scene, or the lobules of
/// a lobules scene on the grid [`lobule_grid`] makes of them.
enum RunScene<'a> {
    /// A voxels scene.
    Vessels(&'a VoxelSpec),
    /// A lobules scene of the dimension `dimension` (2 or 3) on `grid`.
    Lobules {
        /// The lobules.
        spec: &'a LobuleSpec,
        /// The scene's dimension.
        dimension: u8,
        /// Their grid at the study's `voxel.voxel_um`.
        grid: Grid,
    },
}

impl RunScene<'_> {
    /// The voxels along x, y and z.
    ///
    /// Errors: [`VoxelError::Contract`] for a voxels scene's grid that has none
    /// ([`VoxelSpec::dims`]).
    fn dims(&self) -> Result<[usize; 3], VoxelError> {
        match self {
            RunScene::Vessels(spec) => Ok(spec.dims()?),
            RunScene::Lobules { grid, .. } => Ok(grid.dims),
        }
    }

    /// The voxel edge in um.
    fn voxel_um(&self) -> f64 {
        match self {
            RunScene::Vessels(spec) => spec.voxel_um,
            RunScene::Lobules { grid, .. } => grid.voxel_um,
        }
    }

    /// How the terminals of a voxels scene meet the tissue; `None` for lobules.
    fn terminals(&self) -> Option<VoxelTerminals> {
        match self {
            RunScene::Vessels(spec) => Some(spec.terminals),
            RunScene::Lobules { .. } => None,
        }
    }
}

/// The steady flows of a phase as the plans of its fields take them, each held until the plan
/// of the phase's last field ([`PhaseFlows::drop_all`]).
struct PhaseFlows {
    /// The phase's problem, which every plan takes.
    problem: Option<PerfusionProblem>,
    /// Its solution, which the plans on the CPU take.
    solution: Option<PerfusionSolution>,
    /// Its flows built on a CUDA device, which every transport there shares.
    flows: Option<DeviceFlows>,
    /// The wall time in s of the build of `flows`, which the plan of the phase's first field
    /// counts (and so the phase `transport`, as where each plan builds its own order on the
    /// CPU); 0 once counted, without flows and on the CPU.
    build: f64,
    /// The last field of the phase, by its place among the study's fields; `None` where the
    /// phase has none.
    last: Option<usize>,
}

impl PhaseFlows {
    /// Drops the problem, the solution and the flows: the phase's last field is planned.
    fn drop_all(&mut self) {
        (self.problem, self.solution, self.flows) = (None, None, None);
    }
}

/// The bile phase of a run as its summary takes it: the bile's problem, its solve and the voxels
/// that secrete.
struct BilePhase<'a> {
    /// The bile's problem.
    problem: &'a PerfusionProblem,
    /// Its solution.
    solution: &'a PerfusionSolution,
    /// The voxels that secrete.
    secreting: &'a Secreting,
}

/// The flows of the transport of `phase` on the CUDA device `gpu` ([`DeviceFlows::build`])
/// from the solve `perfusion` of `problem`, the phase's, there, whose arrays the build frees, the
/// well links found the way `links` says (the run's early check's choice,
/// [`crate::cuda::memory::ensure_run_fits`]: their compact table where it holds the plan's
/// wells, else the bins walked); logs the
/// build's time and its peak on the device, from the solve's arrays it starts with: what it held
/// at once and what the driver gave up.
///
/// Errors: those of [`DeviceFlows::build`] and of the device's memory queries.
fn device_flows(
    problem: &PerfusionProblem,
    perfusion: perfusion::DevicePerfusion,
    gpu: &CudaDevice,
    phase: Phase,
    links: VoxelWellLinks,
) -> Result<DeviceFlows, VoxelError> {
    let free = gpu.free_memory()? + perfusion.bytes();
    gpu.reset_peak_bytes();
    let built = DeviceFlows::build(problem, perfusion, gpu, links)?;
    let given = free.saturating_sub(gpu.lowest_free_memory().unwrap_or(free));
    let per_voxel = |b: u64| b as f64 / problem.grid.len() as f64;
    let peak = gpu.peak_bytes();
    log::info!(
        "voxel run: the {}'s transport flows on the device in {:.3} s, {} wavefronts; the build's \
         peak {peak} bytes held, {:.1} per voxel, {:.1} per voxel taken from the device",
        phase.name(),
        built.build_time(),
        built.depth(),
        per_voxel(peak),
        per_voxel(given)
    );
    Ok(built)
}

/// The threads of the store's writer of a run of `threads` threads on `on`: as many on a CUDA
/// device, whose steps leave the host's CPUs idle, and a quarter of them (at least one) on the
/// CPU, whose steps take them all. Set 10 with beads at 200 um on 8 CPU threads, 120 steps and
/// seven output times, took 126.3 s with a writer of 8 threads (100.4 s of steps, 0.8 s waiting
/// for the output), 125.8 s with 4, 124.3 s with 2 (98.0 s, 1.3 s) and 125.4 s with 1 (98.2 s,
/// 2.2 s).
fn writer_threads(on: &Device, threads: usize) -> usize {
    match on {
        Device::Cpu { .. } => (threads / 4).max(1),
        Device::Cuda(_) => threads,
    }
}

/// The parts of `study` the voxel engine does not run, as the study names them:
/// `cells.solver` where it is `engine` and `cells.outputs` where it is not empty (the engine
/// integrates the cells by Rodas3 and writes their totals and the images of their species
/// states; the model's other outputs do not come), `result.raster`,
/// `time.adaptive` where it is true (the step is `time.dt`), and the finite elements' `solver`
/// and `mesh` options where the study sets them. The run prints them in one line on stderr.
pub fn parts_not_run(study: &Study) -> Vec<String> {
    let mut parts = Vec::new();
    if let Some(cells) = &study.cells {
        // The voxel engine integrates the cells by Rodas3 and writes their totals and the images
        // of their species states, not the model's outputs.
        if cells.solver == CellSolverKind::Engine {
            parts.push("cells.solver".into());
        }
        if !cells.outputs.is_empty() {
            parts.push("cells.outputs".into());
        }
    }
    if (study.result.as_ref()).is_some_and(|r| r.raster.is_some()) {
        parts.push("result.raster".into());
    }
    if study.time.adaptive {
        parts.push("time.adaptive".into());
    }
    if study.solver != SolverOptions::default() {
        parts.push("solver".into());
    }
    if study.mesh != MeshOptions::default() {
        parts.push("mesh.refinements".into());
    }
    parts
}

/// The threads of the run: `cli` (`--threads`), else [`THREADS_ENV`], else the CPUs the process
/// may use (its affinity mask and its cgroup's CPU quota, `std::thread::available_parallelism`).
fn run_threads(cli: Option<usize>) -> Result<ThreadsSummary, VoxelError> {
    let invalid = |message: String| VoxelError::Contract(ContractError::Invalid(message));
    let (count, source) = match cli {
        Some(count) => (count, ThreadsSource::Cli),
        None => match std::env::var(THREADS_ENV) {
            Ok(text) => {
                let count = text.trim().parse::<usize>().map_err(|_| {
                    invalid(format!(
                        "{THREADS_ENV}={text:?} is not a number of threads (an integer, at least \
                         1)"
                    ))
                })?;
                (count, ThreadsSource::Env)
            }
            Err(std::env::VarError::NotPresent) => {
                let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
                (cpus, ThreadsSource::Default)
            }
            Err(std::env::VarError::NotUnicode(text)) => {
                return Err(invalid(format!(
                    "{THREADS_ENV}={text:?} is not a number of threads"
                )));
            }
        },
    };
    if count == 0 {
        return Err(invalid(format!(
            "a run needs at least 1 thread, got 0 ({})",
            match source {
                ThreadsSource::Cli => "--threads",
                ThreadsSource::Env => THREADS_ENV,
                ThreadsSource::Default => "the CPUs of the process",
            }
        )));
    }
    Ok(ThreadsSummary { count, source })
}

/// The flow into each node of `graph` from the side of its tree's root: along the edge from its
/// parent, or from its root's point; NaN for a node of neither.
fn node_flows(graph: &VesselGraph, solution: &PerfusionSolution) -> Vec<f64> {
    let mut flows = vec![f64::NAN; graph.nodes.len()];
    for (edge, &q) in graph.edges.iter().zip(&solution.edge_flow) {
        flows[edge.b as usize] = q;
    }
    for (root, &q) in graph.roots.iter().zip(&solution.root_flow) {
        flows[root.node as usize] = q;
    }
    flows
}

/// The description of each image of the store of the run `run` besides the properties, by its
/// name: each field of its study ([`images::field_info`]), each species state the cells of
/// `model` store ([`images::cell_state_info`]), and the MRI and the CT of `observation` where it
/// has them, from its agents as it resolved them.
fn descriptions(
    run: &images::RunContext,
    model: Option<&CellModel>,
    observation: Option<&Observation>,
) -> BTreeMap<String, ImageInfo> {
    let study = run.study;
    let fields = (study.fields.iter()).map(|f| (f.id.clone(), images::field_info(f, run)));
    let cells = match (model, &study.cells, observation) {
        (Some(model), Some(spec), Some(observation)) => (observation.images().into_iter())
            .filter_map(|name| {
                let state = name.strip_prefix("cells.")?;
                let info = images::cell_state_info(&model.info, state, spec, run.keys);
                Some((name.clone(), info))
            })
            .collect(),
        _ => Vec::new(),
    };
    let signals = (observation.into_iter()).flat_map(|o| {
        let mri = o.mri_info(run.keys).map(|info| ("mri".to_string(), info));
        let ct = o.ct_info().map(|info| ("ct".to_string(), info));
        mri.into_iter().chain(ct)
    });
    fields.chain(cells).chain(signals).collect()
}

/// The tag of the root of `tree` in the trees mode, where a graph has roots: `A_root`, `P_root`,
/// `V_root` and the biliary tree's `B_root`.
fn tree_tag(tree: TreeId) -> &'static str {
    match tree {
        TreeId::A => "A_root",
        TreeId::P => "P_root",
        TreeId::V => "V_root",
        TreeId::B => "B_root",
    }
}

/// The perfusion of the summary: the terminals of a voxels scene (`terminals`, `None` for a
/// lobule), the roots and their flows (trees), the held voxels of each tag and theirs (the beads
/// or a lobule's walls), the terminals' flows, and the solve; with the bile phase `bile`, B's
/// root after the blood's, the bile's solve ([`bile_summary`]) and the fluid balance
/// ([`fluid_balance`]).
fn perfusion_summary(
    terminals: Option<VoxelTerminals>,
    problem: &PerfusionProblem,
    solution: &PerfusionSolution,
    bile: Option<&BilePhase<'_>>,
) -> VoxelPerfusionSummary {
    let mut roots = root_flows(problem, solution);
    if let Some(bile) = bile {
        roots.extend(root_flows(bile.problem, bile.solution));
    }
    let held = (solution.held_flow.iter().zip(&problem.held))
        .map(|(&flow_um3_per_s, held)| TagFlow {
            tag: held.tag.clone(),
            pressure_pa: held.pressure_pa,
            flow_um3_per_s,
        })
        .collect();
    let of_bile = bile.map(bile_summary);
    let fluid = (bile.zip(of_bile.as_ref()))
        .map(|(bile, summary)| fluid_balance(problem, solution, bile, summary));
    VoxelPerfusionSummary {
        terminals,
        nodes: problem.graph.nodes.len(),
        roots,
        held,
        terminal_flows: (problem.graph.terminals.iter())
            .zip(&solution.terminal_flow)
            .map(|(terminal, &flow_um3_per_s)| TerminalFlow {
                tree: terminal_tree(terminal.tree)
                    .expect("the blood's graph has no terminals of the biliary tree"),
                row: terminal.row as u64,
                at_um: terminal.at_um,
                flow_um3_per_s,
            })
            .collect(),
        iterations: solution.iterations,
        well_links: solution.well_links,
        residual: solution.residual,
        imbalance: solution.imbalance,
        imbalance_tolerance: solution.imbalance_tolerance,
        bile: of_bile,
        fluid,
    }
}

/// Each root of `problem`'s graph with its tag, its pressure and its flow in `solution`.
fn root_flows(problem: &PerfusionProblem, solution: &PerfusionSolution) -> Vec<TagFlow> {
    (problem.graph.roots.iter())
        .zip(&problem.root_pa)
        .zip(&solution.root_flow)
        .map(|((root, &pressure_pa), &flow_um3_per_s)| TagFlow {
            tag: tree_tag(root.tree).to_string(),
            pressure_pa,
            flow_um3_per_s,
        })
        .collect()
}

/// The flow in um^3/s into the domain at the roots of `problem`'s tree `tree` in `solution`.
fn tree_flow(problem: &PerfusionProblem, solution: &PerfusionSolution, tree: TreeId) -> f64 {
    (problem.graph.roots.iter().zip(&solution.root_flow))
        .filter(|(root, _)| root.tree == tree)
        .map(|(_, &q)| q)
        .sum()
}

/// The bile's solve of the summary: its solver's numbers, the secretion
/// ([`PerfusionProblem::volume_source_total`]), the tissue that does not secrete, the highest
/// bile pressure of a tissue voxel and B's terminals' flows.
fn bile_summary(bile: &BilePhase<'_>) -> VoxelBileSummary {
    let (problem, solution) = (bile.problem, bile.solution);
    let highest_pressure_pa = (solution.tissue_pa.iter())
        .filter(|p| !p.is_nan())
        .fold(f64::NEG_INFINITY, |m, &p| m.max(p));
    VoxelBileSummary {
        iterations: solution.iterations,
        well_links: solution.well_links,
        residual: solution.residual,
        imbalance: solution.imbalance,
        imbalance_tolerance: solution.imbalance_tolerance,
        secretion_um3_per_s: problem.volume_source_total(),
        dry_tissue_um3: bile.secreting.dry_tissue_um3,
        highest_pressure_pa,
        terminal_flows: (problem.graph.terminals.iter())
            .zip(&solution.terminal_flow)
            .map(|(terminal, &flow_um3_per_s)| BileTerminalFlow {
                row: terminal.row as u64,
                at_um: terminal.at_um,
                flow_um3_per_s,
            })
            .collect(),
    }
}

/// The fluid balance of the summary, `A + P = V + B`, of the blood's `problem` solved to
/// `solution` and the bile's `bile` with its summary `of_bile`: the root flows, the secretion,
/// `(A + P - V - B) / (A + P)` and its bound, the sum of the two solves' imbalance tolerances
/// relative to `A + P`: the blood's, relative to its inflow, and the bile's, relative to the
/// secretion, its inflow, times `secretion / (A + P)`.
fn fluid_balance(
    problem: &PerfusionProblem,
    solution: &PerfusionSolution,
    bile: &BilePhase<'_>,
    of_bile: &VoxelBileSummary,
) -> VoxelFluidBalance {
    let inflow = tree_flow(problem, solution, TreeId::A) + tree_flow(problem, solution, TreeId::P);
    let venous = -tree_flow(problem, solution, TreeId::V);
    let biliary = -tree_flow(bile.problem, bile.solution, TreeId::B);
    VoxelFluidBalance {
        inflow_um3_per_s: inflow,
        venous_um3_per_s: venous,
        biliary_um3_per_s: biliary,
        secretion_um3_per_s: of_bile.secretion_um3_per_s,
        residual: (inflow - venous - biliary) / inflow,
        tolerance: solution.imbalance_tolerance
            + bile.solution.imbalance_tolerance * of_bile.secretion_um3_per_s / inflow,
    }
}

/// Makes the output directory `out` if missing and removes the outputs of an earlier run in it,
/// the store and the summary, so a run that fails leaves none of them behind.
fn prepare_out(out: &Path) -> Result<(), VoxelError> {
    let failed = |what: &str, path: &Path, e: std::io::Error| {
        VoxelError::Store(format!("cannot {what} {}: {e}", path.display()))
    };
    std::fs::create_dir_all(out).map_err(|e| failed("create", out, e))?;
    let store = out.join(RESULT_STORE);
    if store.is_dir() {
        std::fs::remove_dir_all(&store).map_err(|e| failed("remove the earlier", &store, e))?;
    } else if store.exists() {
        std::fs::remove_file(&store).map_err(|e| failed("remove the earlier", &store, e))?;
    }
    let summary = out.join(SUMMARY_FILE);
    if summary.exists() {
        std::fs::remove_file(&summary).map_err(|e| failed("remove the earlier", &summary, e))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use contracts::Study;

    use contracts::VoxelTerminals;
    use vessels::TreeId;

    use super::{parts_not_run, tree_tag};

    /// The trees study of set 10, as loaded.
    fn study() -> Study {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/voxels");
        Study::load(dir.join("vessels_10_ged_trees.study.json")).unwrap()
    }

    #[test]
    fn each_tree_root_has_its_tag_the_biliary_tree_b_root() {
        let blood = [TreeId::A, TreeId::P, TreeId::V].map(tree_tag);
        assert_eq!(blood, VoxelTerminals::Trees.tags());
        assert_eq!(tree_tag(TreeId::B), "B_root");
    }

    #[test]
    fn the_parts_not_run_are_those_the_study_names() {
        let mut study = study();
        // The fields, the time and every voxel option are run.
        assert!(parts_not_run(&study).is_empty());
        study.mesh.refinements = 1;
        study.solver.linear_rtol = 1e-8;
        assert_eq!(parts_not_run(&study), ["solver", "mesh.refinements"]);
        study.time.adaptive = true;
        assert_eq!(
            parts_not_run(&study),
            ["time.adaptive", "solver", "mesh.refinements"]
        );
    }

    #[test]
    fn the_cells_of_the_voxel_engine_are_run_by_rodas3_writing_the_states() {
        let mut study = study();
        let cells = serde_json::json!({
            "model": "cell.xml", "solver": "engine", "time_unit_s": 60.0,
            "species": [{"species": "S", "field": "S"}],
            "volumes": {"blood": "Vb", "cells": "Vc"},
            "parameters": [], "split_step": 0.5, "outputs": ["SI"]
        });
        study.cells = Some(serde_json::from_value(cells).unwrap());
        assert_eq!(parts_not_run(&study), ["cells.solver", "cells.outputs"]);
        let cells = study.cells.as_mut().unwrap();
        cells.solver = contracts::CellSolverKind::Batched;
        cells.outputs.clear();
        assert!(parts_not_run(&study).is_empty());
    }
}
