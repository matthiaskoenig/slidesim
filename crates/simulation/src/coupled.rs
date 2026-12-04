//! Coupled runs: cell models on the coarse elements of the mesh and the fields of a study
//! ([`Coupled`]), by the driven coupling (`driven`).

mod driven;

#[doc(hidden)]
pub use driven::{Limits, set_limits};

use std::cell::RefCell;
use std::path::Path;

use anyhow::{Context, Result, bail};
use ceed::Ceed;
use cells::{CellModel, CellSetup, CellSolver, Cells};
use contracts::{Attempts, CellsSpec, Passes, Seconds, Study};
use maps::Maps;
use mesh::Mesh;
use parallel::Parallel;
use pde::{Exchange, Problem};
use petsc::Comm;

use crate::OnEveryProcess;
use crate::phases::Phases;
use crate::vtu::CellWriter;

/// The steps of the cells of every process ([`Coupled::stats`]).
pub(crate) struct CellStats {
    pub(crate) steps: u64,
    pub(crate) rejected: u64,
    pub(crate) seconds: Seconds,
    pub(crate) attempts: Attempts,
    /// The split steps of the driven coupling, its passes, the split steps it halved, those it
    /// accepted without the fixed point, the tries which needed passes for a safe remainder and
    /// the drives it clamped at zero, of every process.
    pub(crate) split_steps: u64,
    pub(crate) passes: Passes,
    pub(crate) halvings: u64,
    pub(crate) unconverged: u64,
    pub(crate) guarded: u64,
    pub(crate) clamped_drives: u64,
}

/// The work of the cells of this process: their steps and rejected steps, the time in them (s),
/// and over the advances the largest step attempts of a process in each, summed.
#[derive(Debug, Default)]
struct Work {
    steps: u64,
    rejected: u64,
    seconds: f64,
    attempts_max: u64,
}

impl Work {
    /// Adds the work of one advance of the cells. Collective.
    fn add(&mut self, comm: &Comm, stats: cells::CellStats) -> Result<()> {
        self.steps += stats.steps;
        self.rejected += stats.rejected;
        self.seconds += stats.seconds;
        // Exact as a float: far below 2^53.
        let attempts = (stats.steps + stats.rejected) as f64;
        self.attempts_max += comm.max_real(attempts)? as u64;
        Ok(())
    }
}

/// The context of an error of the cells: every process has it
/// ([`cells::CellSolver::advance_driven`] agrees on the errors of the processes).
const CELLS: OnEveryProcess = OnEveryProcess("cells");

/// The cells of a study coupled to its fields by the driven coupling.
///
/// The time from the current time to the next output time (or the end) is split into `n` equal
/// split steps of at most `cells.split_step`, `[a_k, b_k]`.
///
/// The linked species of the cell model are driven species: the cells read the blood from the
/// fields and keep no copy of it. Each split step is a transport of the linked fields with the
/// exchange of the cells as element terms, the cells driven along the path of the fields over
/// the step, a check of the two amounts against each other and passes until they agree, and the
/// remainder given back to the fields exactly ([`Exchange::give_back`], see `driven`). The fields
/// without cells step over each accepted step.
///
/// With adaptive time steps, each field steps to the end of a split step
/// ([`Problem::step_to`]), whose last step is shortened to end there: its steps never pass the
/// end of a split step, whatever their size.
pub(crate) struct Coupled {
    solver: Cells,
    /// For each linked species (in the order of `cells.species`): the index of its field in the
    /// study and its exchange.
    links: Vec<(usize, Exchange)>,
    split_step: f64,
    /// The time the cells reached (s).
    t: f64,
    driven: driven::Driven,
    work: Work,
    /// For each linked species, the amount the cells gave to its field since t = 0 (mM*um^2;
    /// mM*um^3 in 3D), over every process.
    exchanged: Vec<f64>,
    /// The cells (local coarse cells) and their parameters, for the outputs.
    setup: CellSetup,
    /// Per cell: `V_i / Vb_i`, the blood volume of its element (um^2; um^3 in 3D) over the blood
    /// volume of its model (in the model's units): the factor from amounts of the model to
    /// amounts of the fields.
    scale: Vec<f64>,
    /// Per cell: the volume of the cell compartment of the model.
    cell_volume: Vec<f64>,
    cells_compartment: String,
    names: Vec<String>,
    coarse: petsc::Dm,
    writer: RefCell<Option<CellWriter>>,
    /// The number of cells of every process.
    count: usize,
    /// The communicator of the cells.
    comm: petsc::OwnedComm,
}

impl Coupled {
    /// The cells of `spec`, the `cells` of `study`, with the model `model` (compiled and checked
    /// at the start of the study), on `mesh` with the maps `maps`, coupled to the fields of
    /// `problems` (those of `study.fields`, in order), on the path of `spec` (the batched one
    /// on the backend of `ceed` and the threads `parallel`). Collective.
    ///
    /// Errors: those of [`linked_fields`], [`CellSetup::new`], [`Cells::new`] and
    /// [`Exchange::new`].
    // The inputs of the coupling and where it runs: the libCEED context and the threads.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        study: &Study,
        spec: &CellsSpec,
        model: &CellModel,
        mesh: &Mesh,
        maps: &Maps,
        problems: &[Problem],
        ceed: &Ceed,
        parallel: &Parallel,
    ) -> Result<Coupled> {
        let fields = linked_fields(study, spec)?;
        let first = fields[0];
        let porosity = &study.fields[first].porosity;
        let disc = problems[first].discretization();
        let setup = CellSetup::new(disc, mesh, spec, maps, porosity).context("cells")?;
        let solver = Cells::new(&setup, spec, model, ceed, parallel).context("cells")?;
        let links = fields
            .iter()
            .map(|&f| {
                let exchange = Exchange::new(
                    problems[f].discretization(),
                    mesh,
                    &setup.cells,
                    porosity,
                    maps,
                )
                .with_context(|| {
                    format!(
                        "the exchange of the cells with field '{}'",
                        study.fields[f].id
                    )
                })?;
                Ok((f, exchange))
            })
            .collect::<Result<Vec<_>>>()?;
        let volume = |cell: &[(String, f64)], id: &str| {
            cell.iter()
                .find(|(p, _)| p == id)
                .expect("the setup sets both volumes")
                .1
        };
        let blood_volumes = links[0].1.volumes();
        let scale = setup
            .parameters
            .iter()
            .zip(blood_volumes)
            .map(|(cell, v)| v / volume(cell, &spec.volumes.blood))
            .collect();
        let cell_volume = setup
            .parameters
            .iter()
            .map(|cell| volume(cell, &spec.volumes.cells))
            .collect();
        let names: Vec<String> = solver
            .output_values()
            .iter()
            .map(|v| v.id.clone())
            .chain(parameter_ids(spec))
            .collect();
        let comm = mesh.finest().comm();
        let count =
            usize::try_from(comm.sum_int(petsc::sys::PetscInt::try_from(setup.cells.len())?)?)?;
        let mut driven = driven::Driven::new(solver.n_cells(), spec, study.time.dt);
        // The blood of the cells at the start: the fields.
        let ns = links.len();
        let mut means = vec![0.0; solver.n_cells()];
        for (s, (field, exchange)) in links.iter().enumerate() {
            exchange.means(&problems[*field], &mut means)?;
            for (i, m) in means.iter().enumerate() {
                driven.blood[i * ns + s] = *m;
            }
        }
        Ok(Coupled {
            solver,
            links,
            split_step: spec.split_step,
            t: problems[first].time(),
            driven,
            work: Work::default(),
            exchanged: vec![0.0; spec.species.len()],
            setup,
            scale,
            cell_volume,
            cells_compartment: spec.volumes.cells.clone(),
            names,
            coarse: mesh.levels()[0].clone(),
            writer: RefCell::default(),
            count,
            comm: comm.duplicate()?,
        })
    }

    /// Advances the cells and the fields of `problems` from their current time to `t_end`, by
    /// split steps (see [`Coupled`]), the cells ending at `t_end` too. Collective.
    pub(crate) fn advance(
        &mut self,
        study: &Study,
        problems: &mut [Problem],
        t_end: f64,
        phases: &mut Phases<'_>,
    ) -> Result<()> {
        let t0 = self.t;
        if t_end <= t0 {
            return Ok(());
        }
        // Equal split steps of at most the split step; a split step a rounding of a whole one
        // longer is one.
        let n = ((t_end - t0) / self.split_step * (1.0 - 1e-12))
            .ceil()
            .max(1.0);
        let h = (t_end - t0) / n;
        let n = n as usize;
        let end = |k: usize| {
            if k + 1 == n {
                t_end
            } else {
                t0 + (k + 1) as f64 * h
            }
        };
        for k in 0..n {
            self.driven_split_step(study, problems, end(k), phases)?;
        }
        Ok(())
    }

    /// The number of cells of every process.
    pub(crate) fn count(&self) -> usize {
        self.count
    }

    /// The steps and the rejected steps of the cells of every process, the mean and the
    /// largest time of a process in its cells (s, without the wait for the others), and the
    /// step attempts of a process ([`Attempts`]). Collective.
    pub(crate) fn stats(&self, comm: &Comm) -> Result<CellStats> {
        let sum = |x: u64| -> Result<u64> {
            Ok(u64::try_from(
                comm.sum_int(petsc::sys::PetscInt::try_from(x)?)?,
            )?)
        };
        let work = &self.work;
        let (steps, rejected) = (sum(work.steps)?, sum(work.rejected)?);
        // The same on every process but the clamps.
        let d = &self.driven;
        let (split_steps, passes, halvings, unconverged, guarded, clamped_drives) = (
            d.split_steps,
            d.passes,
            d.halvings,
            d.unconverged,
            d.guarded,
            sum(d.clamped)?,
        );
        Ok(CellStats {
            steps,
            rejected,
            seconds: Seconds {
                mean: comm.sum_real(work.seconds)? / comm.size() as f64,
                max: comm.max_real(work.seconds)?,
            },
            attempts: Attempts {
                mean: (steps + rejected) as f64 / comm.size() as f64,
                max: work.attempts_max as f64,
            },
            split_steps,
            passes,
            halvings,
            unconverged,
            guarded,
            clamped_drives,
        })
    }

    /// The split steps of the driven coupling, its work of the solvers per pass number (see
    /// `Driven::per_pass`) and the indices of the linked fields, in the order of the counts of a
    /// pass.
    pub(crate) fn pass_counts(
        &self,
    ) -> (
        u64,
        &[(u64, Vec<crate::SolverCounts>)],
        impl Iterator<Item = usize> + Clone + '_,
    ) {
        (
            self.driven.split_steps,
            &self.driven.per_pass,
            self.links.iter().map(|(f, _)| *f),
        )
    }

    /// For each linked species, the index of its field and the amount the cells gave to it
    /// since t = 0 (mM*um^2; mM*um^3 in 3D).
    pub(crate) fn exchanged(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        self.links
            .iter()
            .map(|(f, _)| *f)
            .zip(self.exchanged.iter().copied())
    }

    /// The fields linked to the cells, by their index, in the order of [`Coupled::exchanged`].
    pub(crate) fn linked_fields(&self) -> Vec<usize> {
        self.links.iter().map(|(f, _)| *f).collect()
    }

    /// The ids of the species of the cell compartment, in the order of [`Coupled::amounts`].
    pub(crate) fn amount_ids(&self) -> Vec<String> {
        (self.solver.output_values().iter())
            .filter(|v| v.compartment.as_deref() == Some(self.cells_compartment.as_str()))
            .map(|v| v.id.clone())
            .collect()
    }

    /// The amount of every species of the cell compartment in every cell, in the units of the
    /// fields (mM*um^2; mM*um^3 in 3D): its concentration times the cell volume of the model,
    /// times the factor of the cell from the model's volumes to um^2 (um^3 in 3D). Collective.
    pub(crate) fn amounts(&self, comm: &Comm) -> Result<Vec<(String, f64)>> {
        let mut outputs = Vec::new();
        self.solver.outputs(&mut outputs);
        let values = self.solver.output_values();
        let no = values.len();
        let mut amounts: Vec<(String, f64)> = Vec::new();
        for (k, value) in values.iter().enumerate() {
            if value.compartment.as_deref() != Some(self.cells_compartment.as_str()) {
                continue;
            }
            let local: f64 = (0..self.solver.n_cells())
                .map(|i| outputs[i * no + k] * self.cell_volume[i] * self.scale[i])
                .sum();
            amounts.push((value.id.clone(), comm.sum_real(local)?));
        }
        Ok(amounts)
    }

    /// The names of the values of a cell ([`Coupled::table`]): the output values of the model
    /// (its states, a species of a concentration as its concentration, and `cells.outputs`),
    /// then the parameters of the element ([`CellSetup`]: `cells.parameters` and the two
    /// volumes).
    pub(crate) fn names(&self) -> &[String] {
        &self.names
    }

    /// The element ids of the local cells ([`CellSetup::elements`]), in the order of the rows of
    /// [`Coupled::table`].
    pub(crate) fn elements(&self) -> &[u64] {
        &self.setup.elements
    }

    /// The values of the local cells now: one row per cell, one value per name of
    /// [`Coupled::names`]; the linked species are the blood as the fields have it, the mean over
    /// the element after the step accepted last.
    pub(crate) fn table(&self) -> Vec<f64> {
        let mut outputs = Vec::new();
        self.solver.outputs(&mut outputs);
        let no = self.solver.output_values().len();
        let parameters = self.setup.parameters.first().map_or(0, Vec::len);
        let columns = no + parameters;
        // The linked species are the blood as the field has it.
        let values = self.solver.output_values();
        let blood: Vec<(usize, usize)> = self
            .solver
            .species()
            .iter()
            .enumerate()
            .filter_map(|(s, id)| values.iter().position(|v| &v.id == id).map(|k| (s, k)))
            .collect();
        let ns = self.links.len();
        let mut table = Vec::with_capacity(self.solver.n_cells() * columns);
        for (i, cell) in self.setup.parameters.iter().enumerate() {
            let start = table.len();
            table.extend_from_slice(&outputs[i * no..(i + 1) * no]);
            for &(s, k) in &blood {
                table[start + k] = self.driven.blood[i * ns + s];
            }
            table.extend(cell.iter().map(|(_, v)| *v));
        }
        table
    }

    /// Writes the cells as the VTU file `path`: cell data of the coarse elements, one array per
    /// name of [`Coupled::names`], NaN where there is no cell. Collective.
    pub(crate) fn write(&self, path: &Path) -> Result<()> {
        let mut writer = self.writer.borrow_mut();
        let writer = match &mut *writer {
            Some(writer) => writer,
            None => writer.insert(CellWriter::new(&self.coarse, self.names.clone())?),
        };
        writer
            .write(&self.setup.cells, &self.table(), path)
            .with_context(|| format!("cannot write {}", path.display()))
    }
}

/// The fields of `study` linked to the species of `spec`, in the order of the species: checked at
/// the start of a study, before anything is solved.
///
/// Errors: no linked species, a field linked to two species, linked fields of different porosity
/// (the blood volume of a cell is their porosity), and a field named `cells`, whose outputs
/// would be those of the cells.
pub(crate) fn linked_fields(study: &Study, spec: &CellsSpec) -> Result<Vec<usize>> {
    if study.fields.iter().any(|f| f.id == "cells") {
        bail!("a study with cells has no field 'cells': its outputs would be those of the cells");
    }
    let mut fields: Vec<usize> = Vec::new();
    for link in &spec.species {
        let index = study
            .fields
            .iter()
            .position(|f| f.id == link.field)
            .expect("the contracts check the linked fields");
        if fields.contains(&index) {
            bail!(
                "cells.species: the field '{}' is linked to two species of the model",
                link.field
            );
        }
        fields.push(index);
    }
    let Some(&first) = fields.first() else {
        bail!("cells.species: no species of the model is linked to a field");
    };
    let porosity = &study.fields[first].porosity;
    if let Some(&other) = fields
        .iter()
        .find(|&&f| study.fields[f].porosity != *porosity)
    {
        bail!(
            "cells.species: the linked fields '{}' and '{}' have different porosities; the \
             blood volume of the cells is the porosity of the fields they are linked to",
            study.fields[first].id,
            study.fields[other].id
        );
    }
    Ok(fields)
}

/// The ids of the parameters [`CellSetup`] sets per cell, in its order.
fn parameter_ids(spec: &CellsSpec) -> Vec<String> {
    spec.parameters
        .iter()
        .map(|p| p.id.clone())
        .chain([spec.volumes.blood.clone(), spec.volumes.cells.clone()])
        .collect()
}

/// Steps the field `field` of the problem `problem` to `t`, which the step reaches exactly (an
/// adaptive step too: the last step is shortened to end there). Collective.
fn step_to(field: &contracts::FieldSpec, problem: &mut Problem, t: f64) -> Result<()> {
    problem
        .step_to(t)
        .map_err(|e| crate::step_error(e, &field.id))?;
    if problem.time() != t {
        bail!(
            "field '{}' stepped to t = {} s instead of the end of the split step, t = {t} s",
            field.id,
            problem.time()
        );
    }
    Ok(())
}
