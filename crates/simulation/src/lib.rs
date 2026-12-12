//! A `study/1` as a simulation in memory ([`Simulation`]): the fields, the Darcy flow and the
//! cells of a study, stepped from one output time to the next, with the values of each output
//! time (the fields at the vertices, the values of the cells, the summary) for the caller to
//! write or show. `voxstrata run` is a loop over [`Simulation::next_output`] which writes the
//! VTU files and `summary.json`.
//!
//! [`Simulation::new`] checks that the maps the study names are in the scene and the `cells`
//! section against the study and the scene, translates the cell model to C, compiles it and
//! checks it against the study (before anything is solved), makes the mesh (distributed over the
//! processes, refined `mesh.refinements` times; tagged polygons and lobules meshed by process 0
//! first, the quality of such a mesh reported in one line to the caller's log, or the mesh of the
//! inputs),
//! reads the maps over the cells of each process (the zonation map of lobules computed there,
//! `zonation_map`), solves the Darcy [`Flow`] if the study has a `perfusion` section, and
//! builds one [`Problem`] per field and, with `cells`, the cells and their exchange with the
//! fields (`Coupled`).
//!
//! [`Simulation::next_output`] steps the fields to each output time of `time.outputs` in turn (the
//! last is `time.end`, as `study/1` requires): each field alone, or with `cells` all fields and the
//! cells together by the driven coupling (`Coupled`). At each output time it records the values of
//! the summary ([`contracts::Summary`], `summary.json`). The caller reads or writes the state of
//! each output time before the next call: [`Simulation::field_values`],
//! [`Simulation::cell_values`], [`Simulation::write_vtu`]. [`Simulation::write_vtu`] writes every
//! field as `<out>/<field id>_<index>.vtu`, `<index>` the position of the time in `time.outputs`:
//! point data `<field id>.mM` on the finest mesh level, Dirichlet values included, one file of the
//! pieces of every process; with `cells`, the cells as `<out>/cells_<index>.vtu`: cell data of the
//! coarse elements, one array per value named after it (NaN in elements without a cell): every
//! state of the model (a species of a concentration as its concentration, in the model's units),
//! the outputs of `cells.outputs` (targets of assignment rules) and the parameters of the element
//! (`cells.parameters` and the two volumes). [`Simulation::write_flow`] writes the flow as
//! `<out>/pressure.vtu` (point data `pressure.Pa`) and `<out>/velocity.vtu` (the point vectors
//! `velocity`, the conservative velocity the fields are carried by, and `primal_velocity`, `-K grad
//! p / mu`, um/s).
//!
//! [`ResultWriter`] writes the state of each output time into the store `result/4`,
//! `<out>/result.zarr`, for viewers, of a 2D or a 3D mesh: the canonical finest mesh, the fields
//! at its vertices and the cell values per element, with the range of each per output time (see
//! its module); [`read_result`] reads such a store. Neither is
//! built for WASI (Zarr's filesystem store needs positioned file I/O): the browser build serves
//! the arrays from memory, from a [`ResultLayout`] and the values of each output time.
//!
//! The library prints nothing: what it reports goes to the log the caller gives
//! [`Simulation::new`] (`voxstrata run` prints it, the browser build keeps it as its array `log`),
//! and the notes of a run are the caller's to show ([`Simulation::notes`]).
//!
//! With the feature `native` (the default) the cell model is the SBML of the study, compiled to
//! native code at the start ([`Inputs::model_sbml`]); without it (the browser build) the batched
//! kernel of the model which the host compiled and links (`Inputs::kernel`, `cells::KernelCells`).
//!
//! Every process calls the functions marked collective, in the same order. An error which every
//! process meets at the same point carries the context [`OnEveryProcess`]; after any other
//! error of a collective function, the other processes may wait for the failing one forever.

#[doc(hidden)]
pub mod compare;
mod coupled;
mod inputs;
mod phases;
pub mod properties;
pub mod raster;
mod result;
mod solver_counts;
mod summary;
mod threads;
pub mod totals;
pub mod vtu;

use std::fmt;
use std::path::Path;
use std::time::{Instant, SystemTime};

use anyhow::{Context, Result, bail, ensure};
use ceed::Ceed;
use cells::CellModel;
use contracts::{
    BuildInfo, CellsSummary, FieldSummary, IslandsSummary, LobuleSpec, MeshSource,
    PerfusionSummary, RunInfo, Scene, Slide, SolverSummary, Study, Summary, utc_text,
    without_directories,
};
use lobules::{Lobules, Lobules3d};
use maps::{Maps, VertexMap};
use mesh::Mesh;
use mesher::MeshQuality;
use parallel::Parallel;
use pde::{Flow, PdeError, Problem};
use petsc::{Comm, Petsc};

use crate::coupled::Coupled;
#[doc(hidden)]
pub use crate::coupled::{Limits as DrivenLimits, set_limits as set_driven_limits};
pub use crate::inputs::Inputs;
use crate::phases::Phases;
pub use crate::properties::{Location, Property};
#[cfg(not(target_os = "wasi"))]
pub use crate::result::{Extents, RESULT_STORE, ResultData, ResultWriter, read_result};
pub use crate::result::{FlowData, ResultLayout, VesselData, extent};
#[doc(hidden)]
pub use crate::solver_counts::{PassCount, PassCounters, SolverCounts};
pub use crate::threads::{THREADS_ENV, Threads};
pub use crate::totals::{Total, TotalsLayout};

/// The wall time of process 0 in each phase so far (s), for the summary.
fn phase_seconds(phases: &Phases<'_>) -> std::collections::BTreeMap<String, f64> {
    phases
        .seconds()
        .iter()
        .map(|(phase, seconds)| ((*phase).to_string(), *seconds))
        .collect()
}

/// The context of an error which every process meets at the same point of a simulation, with
/// the same message: a collective error, after which no process waits for another (`voxstrata
/// run` ends each process alone, without `MPI_Abort`).
#[derive(Debug)]
pub struct OnEveryProcess(pub &'static str);

impl fmt::Display for OnEveryProcess {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

/// The error and its causes, `error: cause: cause`, without a cause whose text the ones before
/// already show (errors which print their source in their own message): how `voxstrata run` and
/// the browser build report an error.
pub fn causes(e: &anyhow::Error) -> String {
    let mut text = String::new();
    for cause in e.chain() {
        let cause = cause.to_string();
        if text.contains(&cause) {
            continue;
        }
        if !text.is_empty() {
            text.push_str(": ");
        }
        text.push_str(&cause);
    }
    text
}

/// The options no field read, from the options each field did not read (in its own order): an
/// option of `solver.petsc_options` reaches the study where any one of its fields reads it, and
/// the solvers of one field need not read what another's do. Keeps the order of the first field.
fn dead_options(unused: Vec<Vec<String>>) -> Vec<String> {
    let mut fields = unused.into_iter();
    let first = fields.next().unwrap_or_default();
    fields.fold(first, |dead, unused| {
        dead.into_iter().filter(|o| unused.contains(o)).collect()
    })
}

/// The error `e` of a step of the field `field` ([`Problem::step_to`]): as it is where it names
/// the field (a failed time integration, a negative value, a problem which failed earlier with
/// such an error), else with the field as its context.
pub(crate) fn step_error(e: PdeError, field: &str) -> anyhow::Error {
    let named = match &e {
        PdeError::Diverged { .. } | PdeError::Negative { .. } | PdeError::NegativeData { .. } => {
            true
        }
        PdeError::Poisoned { failure, .. } => failure.contains(&format!("field '{field}'")),
        _ => false,
    };
    if named {
        anyhow::Error::new(e)
    } else {
        anyhow::Error::new(e).context(format!("field '{field}'"))
    }
}

/// The quality of a mesh in one line: of triangles the counts, the smallest angle and the SICN;
/// of tetrahedra the counts, the range of the dihedral angles and the share of them of at least
/// 15 degrees, and the wall deviation (against the tolerance) if measured; then the range of the
/// edge lengths against the size field, if measured.
pub fn quality_line(q: &MeshQuality) -> String {
    let (mut line, edge_ratio) = match q {
        MeshQuality::Triangles(q) => (
            format!(
                "mesh: {} triangles, {} vertices, min angle {:.2} deg, SICN min {:.3} mean {:.3}",
                q.triangles, q.vertices, q.min_angle_deg, q.min_sicn, q.mean_sicn
            ),
            q.edge_ratio,
        ),
        MeshQuality::Tetrahedra(q) => {
            let mut line = format!(
                "mesh: {} tetrahedra, {} vertices, dihedral angles {:.2} to {:.2} deg, {:.1} % at \
                 least 15 deg",
                q.tetrahedra,
                q.vertices,
                q.min_dihedral_deg,
                q.max_dihedral_deg,
                100.0 * q.dihedral_15_share
            );
            if let Some(wd) = q.wall_deviation {
                line.push_str(&format!(", wall deviation / tol {wd:.2}"));
            }
            (line, q.edge_ratio)
        }
    };
    if let Some([lo, hi]) = edge_ratio {
        line.push_str(&format!(", edge length / size {lo:.2} to {hi:.2}"));
    }
    line
}

/// `x` rounded to `digits` significant digits, for a log line (all digits before the point).
fn significant(x: f64, digits: i32) -> String {
    let magnitude = if x == 0.0 || !x.is_finite() {
        0
    } else {
        x.abs().log10().floor() as i32
    };
    let decimals = usize::try_from(digits - 1 - magnitude).unwrap_or(0);
    format!("{x:.decimals$}")
}

/// A study on the processes of a [`Petsc`]: its fields, flow and cells, stepped from output time
/// to output time (see the crate documentation).
///
/// After [`Simulation::new`] the fields and the cells are at the start, t = 0, and no output
/// time is reached. Each [`Simulation::next_output`] steps to the next output time and returns
/// its index; the first returns `Some(0)` without a step if the first output time is 0 (the
/// initial state, as `voxstrata run` writes output 0). The live API of the browser build and
/// `result/4` (simulation at output index 0 when it is created, each step to the next index) is
/// a `Simulation::new` followed by one `next_output`.
pub struct Simulation<'p> {
    // Declared in the order of their drop: the cells and the problems before what they were
    // made of.
    coupled: Option<Coupled>,
    problems: Vec<Problem>,
    flow: Option<Flow>,
    /// The fixed properties of the result on this process, before the gather.
    properties: Vec<properties::LocalProperty>,
    /// The names of the totals ([`totals::TotalsLayout`]).
    totals_layout: totals::TotalsLayout,
    mesh: Mesh,
    _model: Option<CellModel>,
    study: Study,
    /// The scene of the study.
    scene: Scene,
    /// The options PETSc was initialized with (the command line after `--` of `voxstrata run`).
    petsc_options: Vec<String>,
    /// When the run started (the `started` of [`Simulation::new`]), on the clock of the system.
    started_at: SystemTime,
    comm: Comm<'p>,
    threads: Threads,
    phases: Phases<'p>,
    summary: Summary,
    /// The index in `time.outputs` of the next output time.
    next: usize,
    /// The index of the output time reached last, while it is the current state.
    current: Option<usize>,
    /// Whether [`Simulation::next_output`] returned `None`: the summary of the whole run is
    /// complete.
    finished: bool,
    /// Whether the options of `solver.petsc_options` have been checked to have reached a solver,
    /// which the first advance does (see [`Simulation::check_options`]).
    options_checked: bool,
}

impl<'p> Simulation<'p> {
    /// The simulation of `inputs` on the processes of `petsc` with the threads `threads` (of
    /// [`Threads::from_options`], on this thread), for a process started at `started` (the start
    /// of the phase `setup` of the summary): every check, the setup and the flow (see the crate
    /// documentation). Gives `log` the progress lines of the mesher while it generates a mesh of
    /// 3D lobules (one per step, see [`mesh::mesh_serial`]) and the quality of a mesh it
    /// generates in one line ([`quality_line`]), on process 0, as soon as it is made. Collective.
    ///
    /// Errors: those of [`Inputs::load`]'s checks; in the browser build a 3D scene, a mesh of the
    /// inputs of another dimension than the scene, a study without fields, or with `cells` and no
    /// cell model in the inputs (these with [`OnEveryProcess`]); the cell model (one which does not
    /// compile or does not fit the study), the mesh (with the context [`OnEveryProcess`] if every
    /// process has the error, see [`mesh::MeshError::is_collective`]), the maps (with
    /// [`OnEveryProcess`]), the flow, the problems and the cells.
    pub fn new(
        petsc: &'p Petsc,
        inputs: Inputs,
        threads: Threads,
        started: Instant,
        log: &mut dyn FnMut(&str),
    ) -> Result<Simulation<'p>> {
        inputs::check_inputs(&inputs)?;
        let comm = petsc.comm();
        let model = cell_model(&comm, &inputs)?;
        let Inputs {
            study, scene, mesh, ..
        } = inputs;
        // The dimension of a mesh of the inputs matches the scene's (checked above).
        let mesh = match &mesh {
            Some(generated) => Mesh::from_generated(petsc, Some(generated), study.mesh.refinements),
            None => Mesh::load(petsc, &scene, study.mesh.refinements, &mut *log),
        }
        .map_err(|e| {
            let everywhere = e.is_collective();
            let e = anyhow::Error::new(e);
            if everywhere {
                e.context(OnEveryProcess("cannot load the mesh"))
            } else {
                e.context("cannot load the mesh")
            }
        })?;
        if let Some((_, quality)) = mesh.generated() {
            log(&quality_line(quality));
        }
        let resource = petsc.option("-ceed")?;
        let ceed = Ceed::new(resource.as_deref().unwrap_or(ceed::DEFAULT_RESOURCE))
            .context("cannot initialize libCEED")?;
        let mut phases = Phases::new(comm, started);
        let started_at = SystemTime::now()
            .checked_sub(started.elapsed())
            .unwrap_or(SystemTime::UNIX_EPOCH);
        let maps = read_maps(&comm, &study, &scene, &mesh)?;
        phases.end("setup")?;
        let flow = study
            .perfusion
            .as_ref()
            .map(|perfusion| {
                Flow::solve(&mesh, perfusion, &maps, &ceed, &study.solver.petsc_options)
                    .context("perfusion")
            })
            .transpose()?;
        phases.end("pressure")?;
        let problem_inputs = pde::Inputs {
            maps: &maps,
            flow: flow.as_ref(),
        };
        let problems = study
            .fields
            .iter()
            .map(|field| {
                Problem::new(
                    &mesh,
                    field,
                    &study.time,
                    &ceed,
                    &threads.parallel,
                    &study.solver,
                    &problem_inputs,
                )
                .with_context(|| format!("field '{}'", field.id))
            })
            .collect::<Result<Vec<_>>>()?;
        let coupled = match (&study.cells, &model) {
            (Some(spec), Some(model)) => {
                let cells_ceed = match petsc.option("-cells_ceed")? {
                    Some(resource) => {
                        Ceed::new(&resource).context("cannot initialize libCEED for the cells")?
                    }
                    None => ceed.clone(),
                };
                Some(Coupled::new(
                    &study,
                    spec,
                    model,
                    &mesh,
                    &maps,
                    &problems,
                    &cells_ceed,
                    &threads.parallel,
                )?)
            }
            _ => None,
        };
        let properties = gather_errors(
            &comm,
            lobule_zonation(&scene, &maps).and_then(|zonation| {
                properties::local_properties(
                    &study,
                    &scene,
                    &mesh,
                    &maps,
                    zonation.as_ref(),
                    &problems,
                    flow.as_ref(),
                )
            }),
            "cannot evaluate the properties of the result",
        )?;
        let totals_layout = totals::TotalsLayout {
            fields: (study.fields.iter().zip(&problems))
                .map(|(field, problem)| Ok((field.id.clone(), problem.balance_tags()?)))
                .collect::<Result<_>>()?,
            linked: coupled.as_ref().map_or_else(Vec::new, |c| {
                (c.linked_fields().into_iter())
                    .map(|f| study.fields[f].id.clone())
                    .collect()
            }),
            species: coupled.as_ref().map_or_else(Vec::new, Coupled::amount_ids),
        };
        phases.end("setup")?;
        // The loosest tolerance of the fields: PETSc options may set one per field.
        let mut linear_rtol = 0.0_f64;
        for problem in &problems {
            linear_rtol = linear_rtol.max(problem.linear_rtol()?);
        }
        let partition = mesh.partition().context("the partition of the mesh")?;
        let summary = Summary {
            fields: study
                .fields
                .iter()
                .map(|field| (field.id.clone(), FieldSummary::default()))
                .collect(),
            solver: SolverSummary { linear_rtol },
            threads: summary::threads(&threads),
            partition: summary::partition(&partition),
            perfusion: flow.as_ref().map(|flow| PerfusionSummary {
                tag_flows: flow.tag_flows().iter().cloned().collect(),
                pressure_islands: IslandsSummary {
                    count: flow.islands().count,
                    area_um2: flow.islands().area,
                },
            }),
            cells: coupled.as_ref().map(|coupled| CellsSummary {
                count: coupled.count(),
                ..CellsSummary::default()
            }),
            phases: phase_seconds(&phases),
        };
        Ok(Simulation {
            coupled,
            problems,
            flow,
            properties,
            totals_layout,
            mesh,
            _model: model,
            study,
            scene,
            petsc_options: petsc.options(),
            started_at,
            comm,
            threads,
            phases,
            summary,
            next: 0,
            current: None,
            finished: false,
            options_checked: false,
        })
    }

    /// Steps to the next output time and records its values in the summary: `Some(index)`, its
    /// index in `time.outputs` (from 0). The first call is at `times[0]`: it steps only when
    /// `times[0]` is later than the start (when `times[0]` is 0 it is the initial state, without a
    /// step). After the last output time, which is `time.end`, records the statistics
    /// of the cells and the phases of the whole run and returns `None` without a step: the
    /// fields and the cells stay at the last output time. Later calls return `None` and do
    /// nothing. The time since the end of the last call (or of [`Simulation::new`]) counts as
    /// the phase `output`: the caller's outputs. Collective.
    ///
    /// Errors: those of the steps of the fields and the cells and of the values of the summary;
    /// the simulation is not to be stepped further after one.
    pub fn next_output(&mut self) -> Result<Option<usize>> {
        if self.finished {
            return Ok(None);
        }
        self.current = None;
        self.phases.end("output")?;
        let Some(&t) = self.study.time.outputs.get(self.next) else {
            // `study/1` ends `time.outputs` at `time.end`: the run is there already (up to the
            // rounding of the time of the steps).
            let end = self.study.time.end;
            debug_assert!(
                (self.time() - end).abs() <= 1e-12 * end.abs(),
                "time.outputs ends at time.end: the time is {}, time.end {end}",
                self.time()
            );
            if let (Some(coupled), Some(cells)) = (&self.coupled, &mut self.summary.cells) {
                let stats = coupled.stats(&self.comm)?;
                (cells.steps, cells.rejected, cells.seconds, cells.attempts) =
                    (stats.steps, stats.rejected, stats.seconds, stats.attempts);
                (
                    cells.split_steps,
                    cells.passes,
                    cells.halvings,
                    cells.unconverged,
                    cells.guarded,
                ) = (
                    stats.split_steps,
                    stats.passes,
                    stats.halvings,
                    stats.unconverged,
                    stats.guarded,
                );
                cells.clamped_drives = stats.clamped_drives;
            }
            self.phases.end("output")?;
            self.summary.phases = phase_seconds(&self.phases);
            self.finished = true;
            return Ok(None);
        };
        self.advance(t)?;
        for (field, problem) in self.study.fields.iter().zip(&mut self.problems) {
            let id = &field.id;
            let values = self
                .summary
                .fields
                .get_mut(id)
                .expect("every field has a summary");
            values.times.push(problem.time());
            values.l2_norm.push(problem.l2_norm()?);
            values.total_mass.push(problem.total_mass()?);
            values.fallbacks.push(problem.fallbacks());
            values.recovered_steps.push(problem.recovered_steps());
            values.shortened_attempts.push(problem.shortened_attempts());
            values.preconditioner_builds =
                summary::builds(problem.preconditioner_builds_by_reason());
            let balance = match problem.interval_balance() {
                Ok(balance) => Some(summary::balance(balance)),
                // An interval of no length (the output of time 0).
                Err(PdeError::NotStepped { .. }) => None,
                // Another time integration, as the notes say.
                Err(_) if problem.without_interval_balance().is_some() => None,
                Err(e) => return Err(e).with_context(|| format!("field '{id}'")),
            };
            values.mass_balance.push(balance);
            problem.start_interval()?;
        }
        if let (Some(coupled), Some(cells)) = (&self.coupled, &mut self.summary.cells) {
            for (id, amount) in coupled.amounts(&self.comm)? {
                cells.amounts.entry(id).or_default().push(amount);
            }
            for (field, amount) in coupled.exchanged() {
                let id = self.study.fields[field].id.clone();
                cells.exchanged.entry(id).or_default().push(amount);
            }
        }
        self.summary.phases = phase_seconds(&self.phases);
        let index = self.next;
        self.next += 1;
        self.current = Some(index);
        Ok(Some(index))
    }

    /// Advances the fields to the time `t`: each alone, or with the cells all together.
    /// Collective.
    fn advance(&mut self, t: f64) -> Result<()> {
        let before = self.time();
        match &mut self.coupled {
            Some(coupled) => {
                coupled.advance(&self.study, &mut self.problems, t, &mut self.phases)?;
            }
            None => {
                for (field, problem) in self.study.fields.iter().zip(self.problems.iter_mut()) {
                    problem.step_to(t).map_err(|e| step_error(e, &field.id))?;
                }
                self.phases.end("transport")?;
            }
        }
        // An output at the start time advances nothing, and the options are not all read until
        // the fields have stepped: the levels of a multigrid preconditioner read theirs where it
        // builds them, at the first solve (`PCSetUp_MG`).
        if self.time() > before {
            self.check_options()?;
        }
        Ok(())
    }

    /// Fails, at the first output after the start time where the fields have stepped, naming
    /// the options of `solver.petsc_options` which no solver of any field read. PETSc sets an
    /// option whatever its name says and reports nothing, so a name which already carries a
    /// field's prefix (these options are written without it, since the problem of a field adds
    /// it), a misspelt name, a name of another field and an option of a solver the options did
    /// not build would all be dropped in silence, and the study would be measured without the
    /// setting it asks for.
    ///
    /// The one options string is given to every field, and the solvers of one field need not
    /// read what another's do (the eigenvalue estimator of the smoothers is `cg` without
    /// advection and `gmres` with it), so an option is dead only where no field read it. The
    /// options of the solvers are read in their `SetFromOptions` and, for the ones a
    /// preconditioner builds, where it builds them at the first solve (`PCSetUp_MG`), so this is
    /// after the first advance which stepped and not before. Collective.
    fn check_options(&mut self) -> Result<()> {
        if self.options_checked {
            return Ok(());
        }
        self.options_checked = true;
        let mut unused = Vec::with_capacity(self.problems.len());
        for problem in &self.problems {
            unused.push(problem.unused_options()?);
        }
        let dead = dead_options(unused);
        if dead.is_empty() {
            return Ok(());
        }
        bail!(
            "PETSc options of the study which no solver read: {}. They are set in the options \
             database, so PETSc accepts them in silence and the fields are solved without them. \
             The options of `solver.petsc_options` are written without the prefix of a field, \
             which its problem adds (so `-ts_bdf_order 1`, not `-<field id>_ts_bdf_order 1`); a \
             misspelt name, a name of another prefix, and an option of a solver these options \
             did not build reach nothing either",
            dead.join(" ")
        )
    }

    /// The time the fields reached (s): 0 at the start, an output time after a
    /// [`Simulation::next_output`] which returned its index, still the last output time
    /// (`time.end`) after the one which returned `None`. (A study has a field:
    /// [`Simulation::new`] checks it.)
    pub fn time(&self) -> f64 {
        self.problems[0].time()
    }

    /// The output times of the study, `time.outputs` (s).
    pub fn output_times(&self) -> &[f64] {
        &self.study.time.outputs
    }

    /// The slide whose um frame the scene uses, if it names one.
    pub fn slide(&self) -> Option<&Slide> {
        self.scene.slide.as_ref()
    }

    /// The information of the run so far, of the study file `study` (only its file name is
    /// kept): the attributes of the group `run` of `result/4` ([`RunInfo`]). Its `phases` are
    /// final, and `finished` is set, after [`Simulation::next_output`] returned `None`. Names no
    /// directory of the machine, no user and no host (see [`RunInfo`]). Not collective.
    pub fn run_info(&self, study: &Path) -> RunInfo {
        let utc = |time: SystemTime| {
            utc_text(
                time.duration_since(SystemTime::UNIX_EPOCH)
                    .map_or(0, |d| d.as_secs()),
            )
        };
        RunInfo {
            study_file: study.file_name().map_or_else(
                || study.display().to_string(),
                |n| n.to_string_lossy().into_owned(),
            ),
            study: self.study.without_directories(),
            scene: self.scene.without_directories(),
            voxstrata: BuildInfo {
                version: env!("CARGO_PKG_VERSION").to_string(),
                commit: env!("VOXSTRATA_COMMIT").to_string(),
            },
            sbmlsim_core: env!("SBMLSIM_CORE_VERSION").to_string(),
            petsc_options: self
                .petsc_options
                .iter()
                .map(|o| without_directories(o))
                .collect(),
            solver: self.summary.solver,
            processes: self.comm.size(),
            threads: self.summary.threads,
            partition: self.summary.partition.clone(),
            phases: self.summary.phases.clone(),
            started: utc(self.started_at),
            finished: self.finished.then(|| utc(SystemTime::now())),
        }
    }

    /// The study.
    pub fn study(&self) -> &Study {
        &self.study
    }

    /// The mesh: distributed over the processes, its finest level that of the fields.
    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }

    /// The steady Darcy flow of the study's `perfusion`; `None` without one.
    pub fn flow(&self) -> Option<&Flow> {
        self.flow.as_ref()
    }

    /// The fixed properties on this process ([`properties`]), which [`ResultLayout::new`] gathers.
    pub(crate) fn local_properties(&self) -> &[properties::LocalProperty] {
        &self.properties
    }

    /// The totals of the run so far, one value per output time of the study, NaN for those not
    /// reached ([`totals::totals`] of [`Simulation::summary`]): `totals/<name>` of `result/4`.
    pub fn totals(&self) -> Vec<Total> {
        totals::totals(
            &self.summary,
            &self.totals_layout,
            self.mesh.dimension(),
            self.study.time.outputs.len(),
        )
    }

    /// The ids of the fields, in the order of the study.
    pub fn field_ids(&self) -> Vec<&str> {
        self.study.fields.iter().map(|f| f.id.as_str()).collect()
    }

    /// The field `field` (its index in [`Simulation::field_ids`]) at each local vertex of the
    /// finest level now ([`Problem::vertex_values`]: ghosts and Dirichlet values included), the
    /// input of [`Mesh::gather_vertex_values`]. Collective.
    ///
    /// Panics if there is no field `field`.
    pub fn field_values(&self, field: usize) -> Result<Vec<f64>> {
        Ok(self.problems[field].vertex_values()?)
    }

    /// The names of the values of a cell, in the order of a row of [`Simulation::cell_values`]:
    /// the states of the model (a species of a concentration as its concentration),
    /// `cells.outputs`, then the parameters of the element (`cells.parameters` and the two
    /// volumes). Empty without cells.
    pub fn cell_value_names(&self) -> Vec<String> {
        self.coupled
            .as_ref()
            .map_or_else(Vec::new, |c| c.names().to_vec())
    }

    /// The local cells now, `None` without cells: the element id of each ([`Mesh::element_ids`]),
    /// and its values, one row per cell of one value per name of
    /// [`Simulation::cell_value_names`].
    pub fn cell_values(&self) -> Option<(&[u64], Vec<f64>)> {
        self.coupled.as_ref().map(|c| (c.elements(), c.table()))
    }

    /// The work of the solvers of the fields per pass of the driven coupling so far
    /// ([`PassCounters`]); `None` without cells. For the measurements of the solver
    /// (`scripts/bench/transport.sh`), not a contract. Collective.
    #[doc(hidden)]
    pub fn pass_counters(&self) -> Result<Option<PassCounters>> {
        let Some(coupled) = &self.coupled else {
            return Ok(None);
        };
        let ids = |f: usize| self.study.fields[f].id.clone();
        let total = self
            .problems
            .iter()
            .enumerate()
            .map(|(f, problem)| Ok((ids(f), SolverCounts::of(problem)?)))
            .collect::<Result<_>>()?;
        let (split_steps, per_pass, linked) = coupled.pass_counts();
        let passes = per_pass
            .iter()
            .map(|(count, fields)| PassCount {
                count: *count,
                fields: linked
                    .clone()
                    .zip(fields)
                    .map(|(f, c)| (ids(f), *c))
                    .collect(),
            })
            .collect();
        Ok(Some(PassCounters {
            split_steps,
            total,
            passes,
        }))
    }

    /// The summary: the values of the output times so far and, after the end, the statistics of
    /// the cells and the phases of the whole run; `summary.json` of `voxstrata run`.
    pub fn summary(&self) -> &Summary {
        &self.summary
    }

    /// The thread pool of the run (of the process).
    pub fn parallel(&self) -> &Parallel {
        &self.threads.parallel
    }

    /// Remarks on the run for its log, one line each: the fields without a mass balance over
    /// the output intervals (another time integration than BDF2, chosen by PETSc options) and the
    /// pressure islands of the flow, if any (their measure, um^2 in 2D, um^3 in 3D).
    pub fn notes(&self) -> Vec<String> {
        let mut notes = Vec::new();
        for (field, problem) in self.study.fields.iter().zip(&self.problems) {
            if let Some(why) = problem.without_interval_balance() {
                notes.push(format!(
                    "field '{}': no mass balance over the output intervals (null in \
                     summary.json), it follows the steps of BDF of order 2: {why}",
                    field.id
                ));
            }
        }
        if let Some(flow) = &self.flow {
            let islands = flow.islands();
            if islands.count > 0 {
                let plural = if islands.count == 1 { "" } else { "s" };
                notes.push(format!(
                    "perfusion: {} pressure island{plural} of {} {} in all, which no pressure \
                     boundary reaches: pressure 0 and no flow there",
                    islands.count,
                    significant(islands.area, 4),
                    pde::measure_unit(self.mesh.dimension())
                ));
            }
        }
        notes
    }

    /// Writes the state of the output time `index` into the directory `out` (see the crate
    /// documentation): `<out>/<field id>_<index>.vtu` per field and, with cells,
    /// `<out>/cells_<index>.vtu`. Collective.
    ///
    /// Errors: `index` is not the output time [`Simulation::next_output`] returned last, or a
    /// file cannot be written.
    pub fn write_vtu(&self, out: &Path, index: usize) -> Result<()> {
        ensure!(
            self.current == Some(index),
            "the simulation is not at the output time {index}"
        );
        for (field, problem) in self.study.fields.iter().zip(&self.problems) {
            let path = out.join(format!("{}_{index}.vtu", field.id));
            vtu::write_problem(problem, &path)
                .with_context(|| format!("cannot write {}", path.display()))?;
        }
        if let Some(coupled) = &self.coupled {
            coupled.write(&out.join(format!("cells_{index}.vtu")))?;
        }
        Ok(())
    }

    /// Checks the study's `result.raster`, if any, against the mesh: a raster of more than
    /// [`raster::MAX_PIXELS`] pixels in level 0 is refused (the message names
    /// `result.raster.um_per_px`). Cheap, so a run makes it before it writes anything
    /// ([`ResultWriter::create`] makes it again). Collective; the error is the same on every
    /// process.
    pub fn check_result_options(&self) -> Result<()> {
        let Some(options) = self.study().result.as_ref().and_then(|r| r.raster.as_ref()) else {
            return Ok(());
        };
        let comm = self.mesh().finest().comm();
        let local = self.mesh().local_bounds();
        // The maximum of the negated minima and of the maxima; -inf from a process without cells.
        let reduce = |x: f64| comm.max_real(x);
        let mut bounds = [[0.0; 2]; 2];
        for d in 0..2 {
            let lo = local.map_or(f64::NEG_INFINITY, |b| -b[0][d]);
            let hi = local.map_or(f64::NEG_INFINITY, |b| b[1][d]);
            bounds[0][d] = -reduce(lo)?;
            bounds[1][d] = reduce(hi)?;
        }
        let origin = options.origin_um.unwrap_or(bounds[0]);
        raster::Raster::level0_shape(bounds, options.um_per_px, origin)
            .map(|_| ())
            .map_err(|e| e.context(result::CANNOT_WRITE))
    }

    /// Writes the flow as `<out>/pressure.vtu` and `<out>/velocity.vtu`; nothing without
    /// perfusion. Collective.
    pub fn write_flow(&self, out: &Path) -> Result<()> {
        match &self.flow {
            Some(flow) => vtu::write_flow(flow, out),
            None => Ok(()),
        }
    }
}

/// The cell model of the study of `inputs`, checked against it: its SBML compiled to native code
/// with the linked species driven ([`CellModel::new`]); none without `cells`. Collective.
#[cfg(feature = "native")]
fn cell_model(comm: &Comm, inputs: &Inputs) -> Result<Option<CellModel>> {
    match (&inputs.study.cells, &inputs.model_sbml) {
        (Some(spec), Some(sbml)) => Ok(Some(CellModel::new(comm, spec, sbml).context("cells")?)),
        _ => Ok(None),
    }
}

/// The cell model of the study of `inputs`, checked against it: the batched kernel of the inputs
/// ([`CellModel::from_kernel`]), compiled with the linked species driven; none without `cells`.
#[cfg(not(feature = "native"))]
fn cell_model(_comm: &Comm, inputs: &Inputs) -> Result<Option<CellModel>> {
    match (&inputs.study.cells, &inputs.kernel) {
        (Some(spec), Some(kernel)) => Ok(Some(
            CellModel::from_kernel(spec, kernel.clone()).context("cells")?,
        )),
        _ => Ok(None),
    }
}

/// The maps the study names, read for the cells of this process (nothing for a process without
/// cells). A process which cannot read a map fails every process, with the context
/// [`OnEveryProcess`]. Collective.
fn read_maps(comm: &Comm, study: &Study, scene: &Scene, mesh: &Mesh) -> Result<Maps> {
    let mut ids: Vec<&str> = Vec::new();
    for field in &study.fields {
        for c in [
            &field.diffusion,
            &field.decay,
            &field.source,
            &field.porosity,
        ] {
            ids.extend(c.maps());
        }
    }
    if let Some(p) = &study.perfusion {
        if let Some(k_along) = &p.k_along {
            ids.extend(k_along.maps());
        }
        ids.extend(p.k_across.maps());
        if let Some(direction) = &p.direction {
            ids.push(&direction.map);
        }
    }
    if let Some(cells) = &study.cells {
        for p in &cells.parameters {
            ids.extend(p.value.maps());
            if let Some(r) = &p.replace {
                ids.push(&r.map);
                ids.extend(r.value.maps());
            }
        }
    }
    ids.sort_unstable();
    ids.dedup();
    // The zonation map of a lobule source is computed, not read.
    let zonation = match &scene.mesh {
        MeshSource::Lobules(spec) if ids.contains(&spec.zonation.map.as_str()) => Some(spec),
        _ => None,
    };
    ids.retain(|id| zonation.is_none_or(|spec| *id != spec.zonation.map));
    let read = match mesh.local_bounds() {
        Some(bounds) => Maps::read(&scene.maps, &ids, bounds).map_err(anyhow::Error::from),
        None => Ok(Maps::default()),
    }
    .and_then(|mut maps| {
        if let Some(spec) = zonation {
            maps.insert_vertices(zonation_map(spec, scene.dimension)?);
        }
        Ok(maps)
    });
    // Agreed: an error of one process is an error of every process.
    let failed = comm.max_int(read.is_err().into())?;
    match read {
        Ok(maps) if failed == 0 => Ok(maps),
        Ok(_) => Err(anyhow::anyhow!("another process cannot read a map")
            .context(OnEveryProcess("cannot read the maps"))),
        Err(e) => Err(e.context(OnEveryProcess("cannot read the maps"))),
    }
}

/// The zonation map of a `lobules` scene which `maps` does not hold (the study does not use it),
/// for the properties of the result; `None` for another scene or one whose map `maps` holds.
fn lobule_zonation(scene: &Scene, maps: &Maps) -> Result<Option<VertexMap>> {
    match &scene.mesh {
        MeshSource::Lobules(spec) if maps.get(&spec.zonation.map).is_err() => {
            zonation_map(spec, scene.dimension).map(Some)
        }
        _ => Ok(None),
    }
}

/// `local` on every process: its value, or an error of every process with the context
/// [`OnEveryProcess`] `what` if it failed on any. Collective.
fn gather_errors<T>(comm: &Comm, local: Result<T>, what: &'static str) -> Result<T> {
    let failed = comm.max_int(local.is_err().into())?;
    match local {
        Ok(value) if failed == 0 => Ok(value),
        Ok(_) => Err(anyhow::anyhow!("another process failed").context(OnEveryProcess(what))),
        Err(e) => Err(e.context(OnEveryProcess(what))),
    }
}

/// The zonation map of the lobules of `spec` in a scene of dimension `dimension`, a map at the
/// vertices: the relative position between the walls (0 on the corner walls, 1 on the centre
/// walls) of a point, in 2D of its two coordinates ([`Lobules::position`]), in 3D of its three
/// ([`Lobules3d::position`], the distances to the vessel tubes); exact at the vertices of each mesh
/// level and linear in its elements (the P1 field the consumers take of a [`VertexMap`]).
fn zonation_map(spec: &LobuleSpec, dimension: u8) -> Result<VertexMap> {
    let id = &spec.zonation.map;
    Ok(match dimension {
        3 => {
            let lobules = Lobules3d::new(spec).context("lobules")?;
            VertexMap::new(id, move |x| lobules.position([x[0], x[1], x[2]]))
        }
        _ => {
            let lobules = Lobules::new(spec).context("lobules")?;
            VertexMap::new(id, move |x| lobules.position([x[0], x[1]]))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::{
        OnEveryProcess, causes, dead_options, quality_line, significant, step_error, zonation_map,
    };
    use contracts::{MeshSource, Scene};
    use lobules::{Lobules, Lobules3d};
    use mesher::{MeshQuality, Quality, TetQuality};
    use pde::PdeError;

    /// The zonation map of the lobules is their exact relative position between the walls, at
    /// any point (here 2D).
    #[test]
    fn zonation_map_is_the_exact_position() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/studies/lobules/scene.json");
        let scene = Scene::load(path).unwrap();
        let MeshSource::Lobules(spec) = &scene.mesh else {
            panic!("not lobules: {:?}", scene.mesh)
        };
        let map = zonation_map(spec, 2).unwrap();
        assert_eq!(map.id(), "zonation");
        let lobules = Lobules::new(spec).unwrap();
        for x in [
            [0.0, 0.0],
            [100.0, 50.0],
            [-200.0, 130.0],
            [250.0, -140.0],
            [17.5, -260.25],
        ] {
            assert_eq!(
                map.value(&x).to_bits(),
                lobules.position(x).to_bits(),
                "at {x:?}"
            );
        }
    }

    /// The quality line of tetrahedra in full: with the wall deviation and the edge ratio of a
    /// generated mesh, and without them (a gmsh mesh); the line of triangles likewise.
    #[test]
    fn quality_lines_are_complete() {
        let mut q = TetQuality {
            tetrahedra: 25681,
            vertices: 5432,
            min_dihedral_deg: 16.567,
            max_dihedral_deg: 151.234,
            min_dihedral_at: Some([1.0, 2.0, 3.0]),
            dihedral_15_share: 0.999_91,
            components: 1,
            wall_deviation: Some(0.814),
            edge_ratio: Some([0.456, 1.789]),
            vessels: None,
        };
        assert_eq!(
            quality_line(&MeshQuality::Tetrahedra(q.clone())),
            "mesh: 25681 tetrahedra, 5432 vertices, dihedral angles 16.57 to 151.23 deg, 100.0 % \
             at least 15 deg, wall deviation / tol 0.81, edge length / size 0.46 to 1.79"
        );
        q.wall_deviation = None;
        q.edge_ratio = None;
        q.dihedral_15_share = 0.9874;
        assert_eq!(
            quality_line(&MeshQuality::Tetrahedra(q)),
            "mesh: 25681 tetrahedra, 5432 vertices, dihedral angles 16.57 to 151.23 deg, 98.7 % \
             at least 15 deg"
        );
        let q = Quality {
            triangles: 100,
            vertices: 61,
            min_angle_deg: 28.123,
            min_sicn: 0.6543,
            mean_sicn: 0.9123,
            edge_ratio: Some([0.5, 1.25]),
        };
        assert_eq!(
            quality_line(&MeshQuality::Triangles(q)),
            "mesh: 100 triangles, 61 vertices, min angle 28.12 deg, SICN min 0.654 mean 0.912, \
             edge length / size 0.50 to 1.25"
        );
    }

    /// The zonation map of 3D lobules is their exact relative position between the walls in 3D,
    /// at any point: of the small 3D scene with jitter and one interval of the control heights,
    /// whose vessels tilt (without jitter, the position does not depend on z).
    #[test]
    fn zonation_map_3d_is_the_exact_position() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/studies/lobules3d/small.scene.json");
        let mut scene = Scene::load(path).unwrap();
        assert_eq!(scene.dimension, 3);
        let MeshSource::Lobules(spec) = &mut scene.mesh else {
            panic!("not lobules: {:?}", scene.mesh)
        };
        spec.jitter = 0.1;
        spec.axial.as_mut().unwrap().spacing_um = 20.0;
        let map = zonation_map(spec, 3).unwrap();
        assert_eq!(map.id(), "zonation");
        let lobules = Lobules3d::new(spec).unwrap();
        for x in [
            [0.0, 0.0, 0.0],
            [40.0, 20.0, 5.0],
            [-60.0, 30.0, 10.0],
            [55.0, -45.0, 17.5],
            [-12.25, -70.5, 20.0],
        ] {
            assert_eq!(
                map.value(&x).to_bits(),
                lobules.position(x).to_bits(),
                "at {x:?}"
            );
        }
    }

    #[test]
    fn log_values_have_significant_digits() {
        assert_eq!(significant(1.000_000_000_000_2, 4), "1.000");
        assert_eq!(significant(0.012_345_6, 4), "0.01235");
        assert_eq!(significant(12_345.67, 4), "12346");
        assert_eq!(significant(0.0, 4), "0.000");
    }

    /// The chain of an error in one line, without a cause whose text an earlier one shows.
    #[test]
    fn causes_skip_repeated_text() {
        let e = anyhow::anyhow!("no such file")
            .context("cannot read map.zarr: no such file")
            .context(OnEveryProcess("cannot read the maps"));
        assert_eq!(
            causes(&e),
            "cannot read the maps: cannot read map.zarr: no such file"
        );
    }

    /// A step error names its field once: a problem which failed earlier with an error naming
    /// the field gets no second name, one whose failure does not name it gets the field.
    #[test]
    fn step_errors_name_the_field_once() {
        let diverged = PdeError::Diverged {
            field: "oxygen".into(),
            reason: "KSP DIVERGED_ITS".into(),
            t: 0.0,
        };
        let poisoned = PdeError::Poisoned {
            failure: diverged.to_string(),
            t: 0.0,
        };
        let message = causes(&step_error(poisoned, "oxygen"));
        assert_eq!(message.matches("field 'oxygen'").count(), 1, "{message}");
        let poisoned = PdeError::Poisoned {
            failure: "PETSc error 73".into(),
            t: 0.0,
        };
        let message = causes(&step_error(poisoned, "oxygen"));
        assert!(message.starts_with("field 'oxygen': "), "{message}");
        let message = causes(&step_error(diverged, "oxygen"));
        assert_eq!(message.matches("field 'oxygen'").count(), 1, "{message}");
    }

    /// An option reaches the study where any one field reads it: only the options no field read
    /// are dead. One options string is given to every field, and the solvers of one field need
    /// not read what another's do.
    #[test]
    fn dead_options_are_the_ones_no_field_read() {
        let of = |o: &[&str]| o.iter().map(|o| (*o).to_string()).collect::<Vec<_>>();
        // Read by no field, by the second alone, by the first alone.
        let unused = vec![
            of(&["-dead", "-read_by_the_second"]),
            of(&["-dead", "-read_by_the_first"]),
        ];
        assert_eq!(dead_options(unused), of(&["-dead"]));
        // One field: what it did not read is dead, in its order.
        assert_eq!(dead_options(vec![of(&["-b", "-a"])]), of(&["-b", "-a"]));
        // Every field read everything, and a study with no field at all.
        assert!(dead_options(vec![of(&[]), of(&["-a"])]).is_empty());
        assert!(dead_options(vec![]).is_empty());
    }
}
