//! The cell model of a study: compiled once, loaded by every process, and checked against the
//! spec ([`CellModel`]), the links of its species to the blood, and the outputs of a cell
//! ([`Outputs`]), which every path shares.

#[cfg(feature = "native")]
use std::fs;
#[cfg(feature = "native")]
use std::io::Write as _;
#[cfg(feature = "native")]
use std::path::PathBuf;
use std::sync::Arc;

use contracts::{CellSolverKind, CellsSpec};
#[cfg(feature = "native")]
use petsc::Comm;
use sbmlsim_abi::{EntityKind, ModelDescription};
#[cfg(feature = "native")]
use sbmlsim_c::{CError, CModel, Library, QSource};
#[cfg(feature = "native")]
use sbmlsim_engine::ModelFns;

#[cfg(feature = "native")]
use crate::agree;
#[cfg(not(feature = "native"))]
use crate::kernel::KernelLayout;
use crate::{CellsError, OutputValue, Result};

/// How an output is computed from a cell.
#[derive(Debug, Clone, Copy)]
enum Source {
    /// A state, divided by a volume.
    State(usize, Volume),
    /// A parameter after the assignment rules.
    Parameter(usize),
    /// A driven species: its path at the time of the outputs, as a concentration.
    Drive(Drive, Option<usize>),
}

/// A species exchanged with the blood: its state, and how its value is a concentration.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Link {
    pub(crate) state: usize,
    pub(crate) volume: Volume,
}

/// How the cells exchange the species linked to fields ([`contracts::CellsSpec::species`]) with
/// the blood: the model the cells run, chosen when it is compiled ([`CellModel::new`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Coupling {
    /// The linked species are states of the cells: an advance sets them to their concentrations
    /// in the blood at its start and gives their values at its end
    /// ([`crate::CellSolver::advance`]), the step of the operator splitting.
    Split,
    /// The linked species are driven (sbmlsim-core's driven species): each follows a path the
    /// caller prescribes over an advance, and an accumulator state counts the amount the cell
    /// gave to it ([`crate::CellSolver::advance_driven`]).
    Driven,
}

/// The exchange of the cells with the blood of a [`CellModel`], per [`Coupling`].
#[derive(Debug, Clone)]
pub(crate) enum Exchange {
    /// The links of the linked species, which are states.
    Split(Vec<Link>),
    /// The drives of the linked species.
    Driven(Drives),
}

/// The driven species of a model compiled with the linked species driven: per linked species
/// (in the order of [`contracts::CellsSpec::species`]) its path and accumulator, and the
/// parameter of the reference time of the paths (`driven__t_ref`; none without linked
/// species).
#[derive(Debug, Clone)]
pub(crate) struct Drives {
    pub(crate) species: Vec<Drive>,
    pub(crate) t_ref: Option<usize>,
}

/// A driven species: the parameters of its path (`X__value`, `X__slope`), its accumulator
/// state (`X__exchange`, an amount) and, for a species whose path is an amount
/// (`hasOnlySubstanceUnits`), the parameter of the volume of the blood, by which the
/// concentration of the blood is multiplied.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Drive {
    pub(crate) value: usize,
    pub(crate) slope: usize,
    pub(crate) exchange: usize,
    pub(crate) amount: Option<usize>,
}

impl Drives {
    /// The parameters of the paths of a cell of the parameters `p` over an advance which starts
    /// at the time `m0` of the model, as `(index, value)` into `out` (cleared first): for each
    /// species `path[s] = [value, slope]`, the concentration of the blood at the start (in the
    /// model's units) and its slope per s, and the reference time `m0`. A model whose time unit
    /// is `time_unit_s` s reads a slope per its time unit; a path of an amount is the
    /// concentration times the volume of the blood.
    pub(crate) fn values(
        &self,
        p: &[f64],
        path: &[[f64; 2]],
        m0: f64,
        time_unit_s: f64,
        out: &mut Vec<(usize, f64)>,
    ) {
        out.clear();
        for (drive, &[value, slope]) in self.species.iter().zip(path) {
            let scale = drive.amount.map_or(1.0, |v| p[v]);
            out.push((drive.value, value * scale));
            out.push((drive.slope, slope * time_unit_s * scale));
        }
        out.extend(self.t_ref.map(|t| (t, m0)));
    }

    /// The indices of the parameters of the paths, in the order of [`Drives::values`].
    #[cfg(feature = "native")]
    pub(crate) fn indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.species
            .iter()
            .flat_map(|d| [d.value, d.slope])
            .chain(self.t_ref)
    }

    /// Writes the paths of [`Drives::values`] into the parameters `p` of a cell.
    pub(crate) fn write(
        &self,
        p: &mut [f64],
        path: &[[f64; 2]],
        m0: f64,
        time_unit_s: f64,
        scratch: &mut Vec<(usize, f64)>,
    ) {
        self.values(p, path, m0, time_unit_s, scratch);
        for &(k, v) in scratch.iter() {
            p[k] = v;
        }
    }

    /// Sets the accumulators of the state `y` of a cell to 0, so that after an advance they hold
    /// the amounts exchanged over it.
    pub(crate) fn reset(&self, y: &mut [f64]) {
        for drive in &self.species {
            y[drive.exchange] = 0.0;
        }
    }

    /// The accumulators of the state `y` of a cell into `exchange`, one per species.
    pub(crate) fn read(&self, y: &[f64], exchange: &mut [f64]) {
        for (drive, e) in self.species.iter().zip(exchange) {
            *e = y[drive.exchange];
        }
    }
}

/// The blood of an advance of the cells, per coupling: what goes into the cells and what comes
/// back.
pub(crate) enum Blood<'a> {
    /// The concentrations of the linked species in the blood per cell, replaced by their values
    /// after the advance ([`crate::CellSolver::advance`]).
    Split(&'a mut [f64]),
    /// The paths of the linked species per cell, and the amounts the cells exchanged
    /// ([`crate::CellSolver::advance_driven`]).
    Driven {
        path: &'a [[f64; 2]],
        exchange: &'a mut [f64],
    },
}

impl Blood<'_> {
    /// Checks the coupling of an advance against the exchange `exchange` of the model, before
    /// anything else: an advance of the other coupling is refused without failing the cells
    /// (every process has the same model, so every process refuses it alike).
    pub(crate) fn check_coupling(&self, exchange: &Exchange) -> Result<()> {
        match (self, exchange) {
            (Blood::Split(_), Exchange::Driven(_)) => {
                Err(wrong_coupling(Coupling::Split, Coupling::Driven))
            }
            (Blood::Driven { .. }, Exchange::Split(_)) => {
                Err(wrong_coupling(Coupling::Driven, Coupling::Split))
            }
            _ => Ok(()),
        }
    }

    /// Checks an advance of `n` cells of the exchange `exchange` from `t0` to `t1` (s): the
    /// coupling, the number of values and the time.
    pub(crate) fn check(&self, exchange: &Exchange, n: usize, t0: f64, t1: f64) -> Result<()> {
        match (self, exchange) {
            (Blood::Split(blood), Exchange::Split(links)) => {
                check_advance(n, links.len(), t0, t1, &[("blood values", blood.len())])
            }
            (Blood::Driven { path, exchange }, Exchange::Driven(drives)) => {
                let values = [
                    ("path values", path.len()),
                    ("exchange values", exchange.len()),
                ];
                check_advance(n, drives.species.len(), t0, t1, &values)?;
                check_path(path)
            }
            _ => self.check_coupling(exchange),
        }
    }

    /// The paths of the cell `i` of `nb` species; none for the split coupling.
    pub(crate) fn path(&self, i: usize, nb: usize) -> &[[f64; 2]] {
        match self {
            Blood::Split(_) => &[],
            Blood::Driven { path, .. } => &path[i * nb..(i + 1) * nb],
        }
    }

    /// The state `y` of the cell `i` of the parameters `p` at the start of the advance: the
    /// linked species set to the blood (split), the accumulators to 0 (driven). The paths of the
    /// driven species go into the parameters ([`Drives::write`], [`Drives::values`]).
    pub(crate) fn start(&self, exchange: &Exchange, i: usize, p: &[f64], y: &mut [f64]) {
        match (self, exchange) {
            (Blood::Split(blood), Exchange::Split(links)) => {
                let nb = links.len();
                for (link, c) in links.iter().zip(&blood[i * nb..(i + 1) * nb]) {
                    let volume = link.volume.of(p, y);
                    y[link.state] = c * volume;
                }
            }
            (Blood::Driven { .. }, Exchange::Driven(drives)) => drives.reset(y),
            _ => unreachable!("Blood::check refuses another coupling"),
        }
    }

    /// The results of the cell `i` of the parameters `p` and the state `y` after the advance:
    /// the values of the linked species (split), the accumulators (driven).
    pub(crate) fn finish(&mut self, exchange: &Exchange, i: usize, p: &[f64], y: &[f64]) {
        match (self, exchange) {
            (Blood::Split(blood), Exchange::Split(links)) => {
                let nb = links.len();
                for (link, c) in links.iter().zip(&mut blood[i * nb..(i + 1) * nb]) {
                    *c = y[link.state] / link.volume.of(p, y);
                }
            }
            (Blood::Driven { exchange, .. }, Exchange::Driven(drives)) => {
                let nb = drives.species.len();
                drives.read(y, &mut exchange[i * nb..(i + 1) * nb]);
            }
            _ => unreachable!("Blood::check refuses another coupling"),
        }
    }
}

impl Exchange {
    /// The number of linked species.
    pub(crate) fn len(&self) -> usize {
        match self {
            Exchange::Split(links) => links.len(),
            Exchange::Driven(drives) => drives.species.len(),
        }
    }

    /// The drives, for the driven coupling.
    pub(crate) fn drives(&self) -> Option<&Drives> {
        match self {
            Exchange::Split(_) => None,
            Exchange::Driven(drives) => Some(drives),
        }
    }
}

/// Checks the arguments of an advance of `n` cells of `nb` linked species from `t0` to `t1`
/// (s): `values` of each of `what` per cell and species.
pub(crate) fn check_advance(
    n: usize,
    nb: usize,
    t0: f64,
    t1: f64,
    values: &[(&str, usize)],
) -> Result<()> {
    if let Some((what, len)) = values.iter().find(|(_, len)| *len != n * nb) {
        return Err(CellsError::Invalid(format!(
            "{len} {what} for {n} cells of {nb} species"
        )));
    }
    if !(t0.is_finite() && t1.is_finite() && t0 <= t1) {
        return Err(CellsError::Invalid(format!(
            "an advance of the cells from t = {t0} s to t = {t1} s"
        )));
    }
    Ok(())
}

/// Checks the paths of an advance: finite values.
pub(crate) fn check_path(path: &[[f64; 2]]) -> Result<()> {
    match path.iter().flatten().find(|v| !v.is_finite()) {
        Some(v) => Err(CellsError::Invalid(format!(
            "a path of the blood which is not finite ({v})"
        ))),
        None => Ok(()),
    }
}

/// The error of an advance of the coupling `called` of cells whose model is compiled for
/// `compiled`.
pub(crate) fn wrong_coupling(called: Coupling, compiled: Coupling) -> CellsError {
    let name = |c: Coupling| match c {
        Coupling::Split => "the split coupling (advance)",
        Coupling::Driven => "the driven coupling (advance_driven)",
    };
    CellsError::Invalid(format!(
        "an advance of {} on cells whose model is compiled for {}",
        name(called),
        name(compiled)
    ))
}

/// The volume which divides the value of a species into its concentration.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Volume {
    /// The model stores the concentration.
    None,
    /// The compartment is a parameter of the model.
    Parameter(usize),
    /// The compartment is a state of the model.
    State(usize),
}

impl Volume {
    /// The volume, of the parameters `p` and the state `y`.
    pub(crate) fn of(self, p: &[f64], y: &[f64]) -> f64 {
        match self {
            Volume::None => 1.0,
            Volume::Parameter(i) => p[i],
            Volume::State(i) => y[i],
        }
    }
}

/// A cell model compiled to native code and checked against a [`CellsSpec`]: at the start of a
/// study, before anything is solved. Both paths read the model of sbmlsim-core's C target (the
/// engine path integrates it, the batched path initializes its cells and evaluates their rules
/// with it); for the batched path ([`CellSolverKind::Batched`]) it also holds the QFunction of
/// the model. Without the feature `native`, the batched kernel of the model instead
/// ([`CellModel::from_kernel`]), which the host compiled and links.
///
/// The model is compiled for one [`Coupling`]: with [`Coupling::Driven`] the linked species are
/// driven species of every target (their states replaced by the paths `X__value`, `X__slope`,
/// `driven__t_ref` and the accumulators `X__exchange`), and the cells advance with
/// [`crate::CellSolver::advance_driven`]; with [`Coupling::Split`] they are states, and the cells
/// advance with [`crate::CellSolver::advance`].
pub struct CellModel {
    #[cfg(feature = "native")]
    pub(crate) model: CModel,
    pub(crate) description: Arc<ModelDescription>,
    pub(crate) exchange: Exchange,
    /// For the batched path.
    #[cfg(feature = "native")]
    pub(crate) qfunction: Option<Arc<QModel>>,
    /// The layout of the points of the kernel.
    #[cfg(not(feature = "native"))]
    pub(crate) kernel: KernelLayout,
}

impl std::fmt::Debug for CellModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut debug = f.debug_struct("CellModel");
        debug.field("id", &self.description.id);
        #[cfg(feature = "native")]
        debug.field("batched", &self.qfunction.is_some());
        debug.finish_non_exhaustive()
    }
}

/// Both tolerances of `spec` are positive.
fn check_tolerances(spec: &CellsSpec) -> Result<()> {
    for (what, value) in [("rtol", spec.rtol), ("atol", spec.atol)] {
        if !(value.is_finite() && value > 0.0) {
            return Err(CellsError::Tolerance { what, value });
        }
    }
    Ok(())
}

/// The checks of the model `description` against `spec`, on every path ([`CellModel::new`]):
/// its links (the linked species states of the model in the blood compartment).
fn check(description: &ModelDescription, spec: &CellsSpec) -> Result<Vec<Link>> {
    let links = links(description, spec)?;
    check_rest(description, spec)?;
    Ok(links)
}

/// The checks of [`check`] but the links: the volumes, the parameters and the outputs.
fn check_rest(description: &ModelDescription, spec: &CellsSpec) -> Result<()> {
    check_volumes(description, spec)?;
    check_parameters(description, spec)?;
    check_outputs(description, spec)
}

/// The checks of the model `description`, compiled with the linked species of `spec` driven,
/// against `spec`: its driven species are the linked species, and [`check_rest`]. The
/// compartments of the linked species are those of the model without driven species, which
/// `check` checks (a driven model has no species state left to read them from).
fn check_driven(description: &ModelDescription, spec: &CellsSpec) -> Result<Drives> {
    check_rest(description, spec)?;
    let driven = &description.driven;
    let ids: Vec<&str> = driven.iter().map(|d| d.id.as_str()).collect();
    let linked: Vec<&str> = spec.species.iter().map(|l| l.species.as_str()).collect();
    if ids != linked {
        return Err(CellsError::Model {
            message: format!(
                "the model {} drives the species [{}], not the linked species of \
                 cells.species [{}]",
                description.id,
                ids.join(", "),
                linked.join(", ")
            ),
        });
    }
    let blood = description
        .parameters
        .iter()
        .position(|p| p.id == spec.volumes.blood)
        .expect("check_volumes found the blood compartment among the parameters");
    let species = driven
        .iter()
        .map(|d| Drive {
            value: d.value as usize,
            slope: d.slope as usize,
            exchange: d.exchange as usize,
            amount: d.amount.then_some(blood),
        })
        .collect();
    Ok(Drives {
        species,
        t_ref: description.t_ref.map(|t| t as usize),
    })
}

/// What of the model `description` a stepper of the engine keeps from one advance to the next
/// besides the state, which a restore of the cells cannot take back: events (the values of their
/// triggers, pending executions, the parameters they assigned) or algebraic rules (the memories
/// of the projection on the algebraic equations); none for a model of neither. Discontinuities
/// alone (roots without events) leave nothing: the stepper keeps the state of the events only,
/// one entry per event.
#[cfg(feature = "native")]
pub(crate) fn stateful(description: &ModelDescription) -> Option<&'static str> {
    if !description.events.is_empty() {
        Some("events")
    } else if description.n_algebraic > 0 {
        Some("algebraic rules")
    } else {
        None
    }
}

/// The ids of the species `spec` links, which a model of [`Coupling::Driven`] drives.
#[cfg(feature = "native")]
fn linked_ids(spec: &CellsSpec) -> Vec<String> {
    spec.species.iter().map(|l| l.species.clone()).collect()
}

impl CellModel {
    /// The coupling the model is compiled for.
    pub fn coupling(&self) -> Coupling {
        match self.exchange {
            Exchange::Split(_) => Coupling::Split,
            Exchange::Driven(_) => Coupling::Driven,
        }
    }

    /// The cell model of the batched kernel `kernel` (`kernel.json` of sbmlsim-core, which the
    /// host compiled from the SBML of the study and links), checked as `spec` uses it, as
    /// [`CellModel::new`] checks a model: on [`KernelLayout::model`]. Without the feature
    /// `native`. Its coupling is the kernel's: [`Coupling::Driven`] for a kernel which drives
    /// the linked species, [`Coupling::Split`] for one which drives none. For a driven kernel,
    /// the compartments of the linked species cannot be checked (its description has no state
    /// of them left): the native paths check them on the same study.
    ///
    /// Errors: [`CellsError::EngineNeedsNative`] for the engine path; [`CellsError::Model`] for
    /// a kernel of another contract than `kernel/2`, whose states or parameters are not those
    /// of its model or which drives other species than the linked ones;
    /// [`CellsError::Unsupported`] for a model the kernel does not integrate (events, delays,
    /// algebraic rules), and the errors of the checks of [`CellModel::new`].
    #[cfg(not(feature = "native"))]
    pub fn from_kernel(spec: &CellsSpec, kernel: KernelLayout) -> Result<CellModel> {
        if spec.solver == CellSolverKind::Engine {
            return Err(CellsError::EngineNeedsNative);
        }
        check_tolerances(spec)?;
        kernel.check()?;
        let description = Arc::new(kernel.model.clone());
        let exchange = if description.driven.is_empty() {
            Exchange::Split(check(&description, spec)?)
        } else {
            Exchange::Driven(check_driven(&description, spec)?)
        };
        Ok(CellModel {
            description,
            exchange,
            kernel,
        })
    }

    /// The model `model_sbml` (an SBML document) for the coupling `coupling` (with
    /// [`Coupling::Driven`] the linked species driven, [`sbmlsim_c::generate_with`]),
    /// translated to C and compiled once (`sbmlsim_c`, cached across processes and runs, see
    /// [`sbmlsim_c::Library::build`]: process 0 first, then the others, which load it from the
    /// cache, see `first_on_root`), and checked as `spec` uses it: every linked species is a
    /// species state of the model in the blood compartment (of the model without driven
    /// species), both volumes are settable compartments, every parameter a settable entity,
    /// every output a state or the target of an assignment rule, and both tolerances positive.
    /// For the batched path, also the QFunction of the model, compiled the same way (see
    /// `QModel`). Collective.
    ///
    /// Errors: [`CellsError::Tolerance`], [`CellsError::UnknownId`] (listing what the model
    /// has) and [`CellsError::Invalid`] for the checks; on every process,
    /// [`CellsError::Model`] if the model cannot be translated, compiled or loaded, and
    /// [`CellsError::Unsupported`] for a model the batched path does not integrate (events,
    /// delays, algebraic rules); [`CellsError::Unrestorable`] for the driven coupling on the
    /// engine path of a model with events or algebraic rules (the driven
    /// coupling repeats advances from checkpoints, [`crate::CellSolver::restore`]). With the
    /// feature `native`.
    #[cfg(feature = "native")]
    pub fn new(
        comm: &Comm,
        spec: &CellsSpec,
        model_sbml: &str,
        coupling: Coupling,
    ) -> Result<CellModel> {
        check_tolerances(spec)?;
        let driven = match coupling {
            Coupling::Split => Vec::new(),
            Coupling::Driven => {
                // The links on the model without driven species: the C code only, not compiled.
                let undriven = sbmlsim_c::generate(model_sbml).map_err(|e| CellsError::Model {
                    message: e.to_string(),
                })?;
                check(&undriven.description, spec)?;
                if spec.solver == CellSolverKind::Engine
                    && let Some(feature) = stateful(&undriven.description)
                {
                    return Err(CellsError::Unrestorable {
                        feature: feature.to_string(),
                    });
                }
                linked_ids(spec)
            }
        };
        let (model, description) = first_on_root(comm, || compile(model_sbml, &driven))?;
        let exchange = match coupling {
            Coupling::Split => Exchange::Split(check(&description, spec)?),
            Coupling::Driven => Exchange::Driven(check_driven(&description, spec)?),
        };
        let qfunction = match spec.solver {
            CellSolverKind::Batched => Some(Arc::new(first_on_root(comm, || {
                QModel::new(model_sbml, &driven, &description)
            })?)),
            CellSolverKind::Engine => None,
        };
        Ok(CellModel {
            model,
            description,
            exchange,
            qfunction,
        })
    }
}

/// `build()` on process 0, then on the others: a library which is not in the cache of the
/// compiled models is compiled by process 0 alone, and the others load it from the cache,
/// instead of every process compiling it at once. The error of process 0 on every process (the
/// others do not build then), else the first error of the others. Collective.
#[cfg(feature = "native")]
fn first_on_root<T>(comm: &Comm, build: impl Fn() -> Result<T>) -> Result<T> {
    let first = (comm.rank() == 0).then(&build);
    let local = match agree(comm, first.transpose())? {
        Some(built) => Ok(built),
        None => build(),
    };
    agree(comm, local)
}

/// The QFunction of a model for the batched path ([`sbmlsim_c::generate_qfunction_with`]): the
/// model with the Rosenbrock integrator RODAS4, step attempts per point until it is done or
/// failed, at most a number per application (`RosenbrockContext::attempts`).
#[cfg(feature = "native")]
pub(crate) struct QModel {
    pub(crate) q: QSource,
    /// The library of [`QSource::host_code`], whose [`QSource::host_symbol`] the CPU backends of
    /// libCEED call.
    pub(crate) library: Arc<Library>,
    /// The file of [`QSource::code`], the source libCEED's JIT backends compile, beside the
    /// library in the cache.
    pub(crate) source: PathBuf,
}

#[cfg(feature = "native")]
impl QModel {
    /// The QFunction of `sbml` with the species `driven` driven, whose model of the C target is
    /// the one of `description`.
    ///
    /// Errors: [`CellsError::Unsupported`] for events, delays and algebraic rules, and for what
    /// else the QFunction target refuses; [`CellsError::Model`] if it cannot be generated,
    /// compiled or loaded.
    fn new(sbml: &str, driven: &[String], description: &ModelDescription) -> Result<QModel> {
        let refused = [
            (!description.events.is_empty(), "events"),
            (description.n_delays > 0, "delays"),
            (description.n_algebraic > 0, "algebraic rules"),
        ];
        if let Some((_, feature)) = refused.iter().find(|(has, _)| *has) {
            return Err(CellsError::Unsupported {
                feature: format!("a model with {feature}"),
            });
        }
        let model_error = |e: CError| CellsError::Model {
            message: e.to_string(),
        };
        let q = sbmlsim_c::generate_qfunction_with(sbml, driven).map_err(|e| match e {
            CError::Unsupported { feature } => CellsError::Unsupported { feature },
            e => model_error(e),
        })?;
        let ids = |entities: &[sbmlsim_abi::Entity]| -> Vec<String> {
            entities.iter().map(|e| e.id.clone()).collect()
        };
        if q.state_ids != ids(&description.states)
            || q.parameter_ids != ids(&description.parameters)
        {
            return Err(CellsError::Model {
                message: format!(
                    "the QFunction of the model {} has other states or parameters than its \
                     model of the C target",
                    description.id
                ),
            });
        }
        let library = Library::build(&q.host_code()).map_err(model_error)?;
        let source = library.path().with_extension("qfunction.c");
        write_once(&source, &q.code).map_err(|e| CellsError::Model {
            message: format!("cannot write {}: {e}", source.display()),
        })?;
        Ok(QModel { q, library, source })
    }
}

/// Writes `text` into the file `path` unless it holds it already: into a file of this process
/// beside it, renamed into place, so that another process never reads a part of it.
#[cfg(feature = "native")]
fn write_once(path: &std::path::Path, text: &str) -> std::io::Result<()> {
    if fs::read(path).is_ok_and(|bytes| bytes == text.as_bytes()) {
        return Ok(());
    }
    let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
    let mut file = fs::File::create(&temporary)?;
    file.write_all(text.as_bytes())?;
    drop(file);
    fs::rename(&temporary, path).inspect_err(|_| {
        let _ = fs::remove_file(&temporary);
    })
}

/// The outputs of the cells ([`crate::CellSolver::output_values`]) and how each is computed from
/// the state and the parameters of a cell, the same on both paths.
pub(crate) struct Outputs {
    #[cfg(feature = "native")]
    model: CModel,
    values: Vec<OutputValue>,
    sources: Vec<Source>,
    /// Whether an output is the target of an assignment rule.
    rules: bool,
    /// The number of constants of the model, behind its parameters.
    #[cfg(feature = "native")]
    n_constants: usize,
}

/// The vectors of the model for [`Outputs::push`], kept from one cell to the next (unused
/// without native code).
#[derive(Debug, Default)]
#[cfg_attr(not(feature = "native"), allow(dead_code))]
pub(crate) struct Work {
    y: Vec<f64>,
    p: Vec<f64>,
}

impl Outputs {
    /// The outputs of `spec` with the model `model`.
    pub(crate) fn new(model: &CellModel, spec: &CellsSpec) -> Outputs {
        let (values, sources) = outputs(&model.description, model.exchange.drives(), spec);
        Outputs {
            #[cfg(feature = "native")]
            model: model.model.clone(),
            rules: sources.iter().any(|s| matches!(s, Source::Parameter(_))),
            values,
            sources,
            #[cfg(feature = "native")]
            n_constants: model.description.n_constants as usize,
        }
    }

    /// Whether an output is the target of an assignment rule.
    #[cfg_attr(feature = "native", allow(dead_code))]
    pub(crate) fn has_rules(&self) -> bool {
        self.rules
    }

    /// The values of the outputs.
    pub(crate) fn values(&self) -> &[OutputValue] {
        &self.values
    }

    /// Appends the outputs of a cell of the state `state` and the parameters `parameters` (in
    /// the order of the description, without the constants) at the time `t` of the model to
    /// `out`: a state as it is or as its concentration, the target of an assignment rule
    /// evaluated at the state.
    ///
    /// The rules follow the model contract of sbmlsim-core (`model/2`, see [`sbmlsim_abi`]):
    /// the other functions of a model read the constants (subexpressions of the parameters
    /// alone) from `p` behind the parameters, and `model_assign` computes them there after the
    /// targets of the rules, which is why the engine calls it after every change of the
    /// parameters. So a first call computes the constants of the cell's parameters, and a
    /// second one the targets of the rules with them.
    ///
    /// Without the feature `native` the caller evaluates the rules with the kernel
    /// (`sbmlsim_kernel_assign` of all cells at once, see `KernelCells`), and `parameters` holds
    /// their targets at `t` and the state already.
    pub(crate) fn push(
        &self,
        t: f64,
        state: &[f64],
        parameters: &[f64],
        work: &mut Work,
        out: &mut Vec<f64>,
    ) {
        let p = self.rules(t, state, parameters, work);
        // The rules may write states too; the outputs of the states stay those of the
        // integration.
        for source in &self.sources {
            out.push(match *source {
                Source::State(i, volume) => state[i] / volume.of(p, state),
                Source::Parameter(k) => p[k],
                Source::Drive(drive, t_ref) => {
                    let t0 = t_ref.map_or(0.0, |k| p[k]);
                    let value = p[drive.value] + p[drive.slope] * (t - t0);
                    value / drive.amount.map_or(1.0, |v| p[v])
                }
            });
        }
    }

    /// The parameters of a cell with the targets of the rules evaluated at its state (see
    /// [`Outputs::push`]), in `work`.
    #[cfg(feature = "native")]
    fn rules<'w>(
        &self,
        t: f64,
        state: &[f64],
        parameters: &[f64],
        work: &'w mut Work,
    ) -> &'w [f64] {
        let Work { y, p } = work;
        p.clear();
        p.extend_from_slice(parameters);
        if self.rules {
            p.resize(parameters.len() + self.n_constants, 0.0);
            y.clear();
            y.extend_from_slice(state);
            self.model.begin_parameters(p);
            // The constants of the parameters, then the rules with them.
            self.model.assign(t, y, p);
            y.copy_from_slice(state);
            self.model.assign(t, y, p);
            self.model.end_parameters();
        }
        p
    }

    /// The parameters of a cell as they are: without native code the caller evaluated the rules
    /// with the kernel (see [`Outputs::push`]).
    #[cfg(not(feature = "native"))]
    fn rules<'a>(
        &self,
        _t: f64,
        _state: &[f64],
        parameters: &'a [f64],
        _work: &mut Work,
    ) -> &'a [f64] {
        parameters
    }
}

/// The outputs of the cells (see [`CellSolver::output_values`]) and how each is computed: the
/// states, a species of a concentration stored as its amount divided by its compartment, then
/// the driven species of `drives` (the linked species of the driven coupling, which are no
/// states: the concentration of their path at the time of the outputs, the blood the cells
/// see, in the blood compartment), then the outputs of `spec` which are parameters (targets of
/// assignment rules; the check of the outputs makes sure every output is a state, a driven
/// species or one of these).
fn outputs(
    description: &ModelDescription,
    drives: Option<&Drives>,
    spec: &CellsSpec,
) -> (Vec<OutputValue>, Vec<Source>) {
    let mut values = Vec::new();
    let mut sources = Vec::new();
    for (i, state) in description.states.iter().enumerate() {
        let (compartment, volume) = match &state.kind {
            EntityKind::Species {
                compartment,
                has_only_substance_units: false,
                stores_concentration,
            } => {
                let volume = if *stores_concentration {
                    Some(Volume::None)
                } else if let Some(k) = description
                    .parameters
                    .iter()
                    .position(|p| &p.id == compartment)
                {
                    Some(Volume::Parameter(k))
                } else {
                    description
                        .states
                        .iter()
                        .position(|s| &s.id == compartment)
                        .map(Volume::State)
                };
                match volume {
                    Some(volume) => (Some(compartment.clone()), volume),
                    None => (None, Volume::None),
                }
            }
            _ => (None, Volume::None),
        };
        values.push(OutputValue {
            id: state.id.clone(),
            compartment,
        });
        sources.push(Source::State(i, volume));
    }
    if let Some(drives) = drives {
        for (link, drive) in spec.species.iter().zip(&drives.species) {
            values.push(OutputValue {
                id: link.species.clone(),
                compartment: Some(spec.volumes.blood.clone()),
            });
            sources.push(Source::Drive(*drive, drives.t_ref));
        }
    }
    for id in &spec.outputs {
        if description.states.iter().any(|s| &s.id == id)
            || description.driven.iter().any(|d| &d.id == id)
        {
            continue;
        }
        if let Some(k) = description.parameters.iter().position(|p| &p.id == id) {
            let compartment = match &description.parameters[k].kind {
                EntityKind::Species {
                    compartment,
                    has_only_substance_units: false,
                    ..
                } => Some(compartment.clone()),
                _ => None,
            };
            values.push(OutputValue {
                id: id.clone(),
                compartment,
            });
            sources.push(Source::Parameter(k));
        }
    }
    (values, sources)
}

/// The model of `sbml` with the species `driven` driven, compiled to native code, and its
/// description.
#[cfg(feature = "native")]
fn compile(sbml: &str, driven: &[String]) -> Result<(CModel, Arc<ModelDescription>)> {
    let model_error = |e: sbmlsim_c::CError| CellsError::Model {
        message: e.to_string(),
    };
    let source = sbmlsim_c::generate_with(sbml, driven).map_err(model_error)?;
    let library = Library::build(&source.code).map_err(model_error)?;
    let model = CModel::new(library, &source.description).map_err(model_error)?;
    Ok((model, Arc::new(source.description)))
}

/// The links of the species of `spec` to the states of the model: each a species state in the
/// blood compartment.
fn links(description: &ModelDescription, spec: &CellsSpec) -> Result<Vec<Link>> {
    let blood = &spec.volumes.blood;
    spec.species
        .iter()
        .map(|link| {
            let id = &link.species;
            let found = description
                .states
                .iter()
                .enumerate()
                .find_map(|(i, s)| match &s.kind {
                    EntityKind::Species {
                        compartment,
                        stores_concentration,
                        ..
                    } if &s.id == id => Some((i, compartment, *stores_concentration)),
                    _ => None,
                });
            let Some((state, compartment, stores_concentration)) = found else {
                return Err(unknown(
                    "cells.species",
                    id,
                    "species which is a state",
                    description.states.iter().filter(|s| is_species(&s.kind)),
                ));
            };
            if compartment != blood {
                return Err(CellsError::Invalid(format!(
                    "cells.species '{id}' is in the compartment '{compartment}', not in the \
                     blood compartment '{blood}' (cells.volumes.blood)"
                )));
            }
            let volume = if stores_concentration {
                Volume::None
            } else if let Some(i) = description.parameters.iter().position(|p| &p.id == blood) {
                Volume::Parameter(i)
            } else if let Some(i) = description.states.iter().position(|s| &s.id == blood) {
                Volume::State(i)
            } else {
                return Err(CellsError::Invalid(format!(
                    "the compartment '{blood}' of the species '{id}' is neither a state nor a \
                     parameter of the model"
                )));
            };
            Ok(Link { state, volume })
        })
        .collect()
}

/// Both volumes of `spec` are settable compartments of the model.
fn check_volumes(description: &ModelDescription, spec: &CellsSpec) -> Result<()> {
    let compartment = |e: &&sbmlsim_abi::Entity| e.settable && e.kind == EntityKind::Compartment;
    for (what, id) in [
        ("cells.volumes.blood", &spec.volumes.blood),
        ("cells.volumes.cells", &spec.volumes.cells),
    ] {
        if !description
            .parameters
            .iter()
            .filter(compartment)
            .any(|p| &p.id == id)
        {
            return Err(unknown(
                what,
                id,
                "constant compartment",
                description.parameters.iter().filter(compartment),
            ));
        }
    }
    Ok(())
}

/// Every parameter of `spec` is a settable entity of the model (a parameter, a compartment or
/// a species, whose initial value it sets).
fn check_parameters(description: &ModelDescription, spec: &CellsSpec) -> Result<()> {
    let entities = || {
        description
            .parameters
            .iter()
            .chain(&description.states)
            .filter(|e| e.settable)
    };
    for p in &spec.parameters {
        if !entities().any(|e| e.id == p.id) {
            return Err(unknown(
                "cells.parameters",
                &p.id,
                "settable entity",
                entities(),
            ));
        }
    }
    Ok(())
}

/// Every output of `spec` is a state of the model, a driven species or the target of an
/// assignment rule (a parameter which no change may set).
fn check_outputs(description: &ModelDescription, spec: &CellsSpec) -> Result<()> {
    let outputs = || {
        description
            .states
            .iter()
            .chain(description.parameters.iter().filter(|p| !p.settable))
    };
    for id in &spec.outputs {
        if !outputs().any(|e| &e.id == id) && !description.driven.iter().any(|d| &d.id == id) {
            return Err(unknown(
                "cells.outputs",
                id,
                "state or assignment rule target",
                outputs(),
            ));
        }
    }
    Ok(())
}

fn is_species(kind: &EntityKind) -> bool {
    matches!(kind, EntityKind::Species { .. })
}

/// [`CellsError::UnknownId`] of `id` of `what`, with the ids of `available`.
fn unknown<'a>(
    what: &str,
    id: &str,
    expected: &str,
    available: impl Iterator<Item = &'a sbmlsim_abi::Entity>,
) -> CellsError {
    CellsError::UnknownId {
        what: what.to_string(),
        id: id.to_string(),
        expected: expected.to_string(),
        available: available.map(|e| e.id.clone()).collect(),
    }
}
