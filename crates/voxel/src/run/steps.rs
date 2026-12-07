//! The steps of a run ([`steps`]): every field of the study driven together from stop to stop
//! ([`super::transport::stops`]), the cells coupled to the blood of their field by Strang
//! splitting, the totals taken at every stop and the fields handed to the store's writer at every
//! output time.

use std::sync::Arc;
use std::time::{Duration, Instant};

use contracts::{
    CellsSpec, FieldSpec, VoxelCellsSummary, VoxelCellsTimings, VoxelOptions, VoxelTerminals,
    VoxelTransportSummary, VoxelTransportTimings,
};

use super::output::{OutputJob, Writer};
use super::transport::{
    CellCurves, Curves, PROGRESS_EVERY, Stop, cells_progress, field_totals, progress,
};
use crate::VoxelError;
use crate::cells::{CellModel, Cells};
use crate::store::{FieldLevels, Total};
use crate::transport::Transport;

/// The transport of a field of a run, as [`steps`] takes it.
pub(super) struct FieldRun<'a> {
    /// The field.
    pub(super) spec: &'a FieldSpec,
    /// Its transport, at time 0.
    pub(super) transport: Transport,
    /// The wall time of its plan and its transport's construction in s.
    pub(super) plan: f64,
}

/// A field of a run as [`steps`] advances it.
struct Field<'a> {
    /// The field, its transport and its plan's wall time.
    run: FieldRun<'a>,
    /// The time courses of its totals.
    curves: Curves,
    /// The wall time of its steps and its totals.
    steps: Duration,
    /// The wall time it waited for its output at the output times in s.
    output: f64,
    /// When it last told its progress.
    reported: Instant,
}

impl Field<'_> {
    /// Advances the transport to `t` s ([`Transport::advance_with`]), with a line of its progress
    /// on stderr at most every 30 s ([`PROGRESS_EVERY`]) of a run to `end` s.
    ///
    /// Errors: those of [`Transport::advance_with`].
    fn advance(&mut self, t: f64, end: f64) -> Result<(), VoxelError> {
        let stepping = Instant::now();
        let (id, before, reported) = (&self.run.spec.id, self.steps, &mut self.reported);
        self.run.transport.advance_with(t, |t, steps, wait| {
            if reported.elapsed() >= PROGRESS_EVERY {
                // The device runs a few steps behind its queue: the line counts those it ran.
                wait()?;
                progress(id, t, end, steps, before + stepping.elapsed());
                *reported = Instant::now();
            }
            Ok(())
        })?;
        self.steps += stepping.elapsed();
        Ok(())
    }
}

/// The cells of a run, coupled to the blood of one of its fields.
pub(super) struct CellRun {
    /// The cells.
    cells: Cells,
    /// Their model.
    model: Arc<CellModel>,
    /// The study's `cells` section.
    spec: CellsSpec,
    /// The field they are coupled to, by its place among the study's fields.
    field: usize,
    /// The wall time of their setup in s: the model's code generated and compiled, the cells'
    /// states made.
    setup: f64,
    /// The wall time of their split steps and their totals.
    steps: Duration,
}

impl CellRun {
    /// The cells `cells` of the model `model` of the study's `cells` section `spec`, coupled to
    /// the field at the place `field` among the study's fields, whose setup took `setup` s.
    pub(super) fn new(
        cells: Cells,
        model: Arc<CellModel>,
        spec: CellsSpec,
        field: usize,
        setup: f64,
    ) -> CellRun {
        CellRun {
            cells,
            model,
            spec,
            field,
            setup,
            steps: Duration::ZERO,
        }
    }

    /// The wall time of the cells in s: their setup, their split steps and their totals.
    fn time(&self) -> f64 {
        self.setup + self.steps.as_secs_f64()
    }
}

/// What [`steps`] needs of the run besides its fields and cells.
pub(super) struct Steps<'a> {
    /// The study's `voxel` options.
    pub(super) options: &'a VoxelOptions,
    /// `time.end`.
    pub(super) end: f64,
    /// The times the run stops at ([`super::transport::stops`]).
    pub(super) stops: &'a [Stop],
    /// The terminal mode, whose tags the totals have columns of.
    pub(super) terminals: VoxelTerminals,
    /// Whether the store's vessels are the transport's nodes (trees), whose lumen concentrations
    /// it writes; with beads they stay NaN.
    pub(super) lumen: bool,
}

/// What the steps of a run give: per field its summary, the totals of the fields and the cells,
/// the summary of the cells, and the wall times of their phases.
pub(super) struct Stepped {
    /// The transport of each field, in the order of the study's fields.
    pub(super) transport: Vec<VoxelTransportSummary>,
    /// The totals of every field, in the order of the study's fields, those of the cells after
    /// their field's ([`field_totals`]).
    pub(super) totals: Vec<Total>,
    /// The cells, where the study has them.
    pub(super) cells: Option<VoxelCellsSummary>,
    /// The wall time of the fields' plans, steps and totals in s.
    pub(super) transport_time: f64,
    /// The wall time of the cells in s, their setup, their split steps and their totals; 0
    /// without them.
    pub(super) cells_time: f64,
    /// The wall time the fields waited for their output at the output times in s.
    pub(super) output_time: f64,
}

/// The steps of a run from time 0 to `time.end`: every field of `fields` advanced together from
/// stop to stop of `run` (each stop ends the step before it, [`Transport::advance_with`]). With
/// `cells` the interval to a stop is cut into split steps of `cells.split_step` from its start,
/// the last ending at the stop, however short (an output or a curve time inside a split step
/// ends it there): each split step from `t` to `t + tau` advances every field to `t + tau / 2`,
/// steps the cells from `t` to `t + tau` with the blood of their field ([`Cells::step`]), and
/// advances every field to `t + tau` (Strang splitting); each half of a split step takes whole
/// steps of the transport's step and its rest as [`Transport::advance`] does. At every stop it
/// takes each field's totals, with the amounts of the cells in their field's
/// ([`Curves::take`]); at each output time it submits each field's levels to `writer`
/// ([`Transport::field_levels`], each coarse level weighted by the blood volume of its voxels),
/// every level or without levels 0 and 1 ([`FieldLevels::Coarse`]) at a time
/// `voxel.full_resolution_times` does not list, and in trees mode the lumen concentrations of
/// the vessel pieces, and steps on while the writer writes them, with a line of each field's
/// progress and of the cells' on stderr.
///
/// Errors: those of [`Transport::advance_with`], [`Transport::amounts`],
/// [`Transport::boundary`], [`Transport::field_levels`], [`Transport::nodes`], of the cells
/// ([`Cells::step`], [`Cells::amounts`]: a [`VoxelError::CellStep`] where the cell model of a
/// voxel fails) and of `writer`.
pub(super) fn steps(
    run: &Steps<'_>,
    fields: Vec<FieldRun<'_>>,
    mut cells: Option<CellRun>,
    writer: &Writer,
) -> Result<Stepped, VoxelError> {
    let coupled = cells.as_ref().map(|cells| cells.field);
    let mut fields: Vec<Field<'_>> = (fields.into_iter().enumerate())
        .map(|(i, run_of)| {
            let of_cells = (cells.as_ref())
                .filter(|cells| cells.field == i)
                .map(|cells| CellCurves::new(&cells.model));
            Field {
                run: run_of,
                curves: Curves::new(run.terminals, of_cells),
                steps: Duration::ZERO,
                output: 0.0,
                reported: Instant::now(),
            }
        })
        .collect();
    for field in &fields {
        log::info!("voxel run: transport of {}: steps", field.run.spec.id);
    }
    let full = |t: f64| match &run.options.full_resolution_times {
        Some(times) => times.contains(&t),
        None => true,
    };
    let mut now = 0.0;
    for stop in run.stops {
        match &mut cells {
            None => {
                for field in &mut fields {
                    field.advance(stop.t, run.end)?;
                }
            }
            Some(cells) => {
                // Split steps from the last stop, the last ending at this one; none at a stop at
                // the time already reached (time 0).
                let split = cells.spec.split_step;
                let mut k = 0u64;
                while now + (k as f64) * split < stop.t {
                    let t = now + (k as f64) * split;
                    // A rest within rounding of a split step is one, as the transport's rest is
                    // one step.
                    let last = stop.t - t <= split * (1.0 + 1e-9);
                    let t1 = if last {
                        stop.t
                    } else {
                        now + ((k + 1) as f64) * split
                    };
                    let half = t + 0.5 * (t1 - t);
                    for field in &mut fields {
                        field.advance(half, run.end)?;
                    }
                    let stepping = Instant::now();
                    cells
                        .cells
                        .step(&mut fields[cells.field].run.transport, t, t1)?;
                    cells.steps += stepping.elapsed();
                    for field in &mut fields {
                        field.advance(t1, run.end)?;
                    }
                    if last {
                        break;
                    }
                    k += 1;
                }
            }
        }
        now = stop.t;
        let in_cells = match &mut cells {
            Some(cells) => {
                let taking = Instant::now();
                let amounts = cells.cells.amounts()?;
                cells.steps += taking.elapsed();
                Some(amounts)
            }
            None => None,
        };
        for (i, field) in fields.iter_mut().enumerate() {
            let taking = Instant::now();
            let of_cells = in_cells.as_ref().filter(|_| coupled == Some(i));
            field.curves.take(&field.run.transport, of_cells)?;
            field.steps += taking.elapsed();
        }
        if let Some(i) = stop.output {
            for field in &mut fields {
                let (id, transport) = (&field.run.spec.id, &mut field.run.transport);
                progress(id, stop.t, run.end, transport.steps(), field.steps);
                field.reported = Instant::now();
                let writing = Instant::now();
                let levels = transport.field_levels(if full(stop.t) {
                    FieldLevels::All
                } else {
                    FieldLevels::Coarse
                })?;
                writer.submit(OutputJob::Field {
                    name: id.clone(),
                    time: i,
                    levels,
                })?;
                if run.lumen {
                    writer.submit(OutputJob::Lumen {
                        name: id.clone(),
                        time: i,
                        values: transport.nodes()?,
                    })?;
                }
                field.output += writing.elapsed().as_secs_f64();
            }
            if let Some(cells) = &cells {
                let id = &fields[cells.field].run.spec.id;
                let split_steps = cells.cells.stats().split_steps;
                cells_progress(id, stop.t, run.end, split_steps, cells.steps);
            }
        }
    }

    let mut stepped = Stepped {
        transport: Vec::with_capacity(fields.len()),
        totals: Vec::new(),
        cells: (cells.as_ref()).map(|cells| cells_summary(cells, &fields[cells.field].run)),
        transport_time: 0.0,
        cells_time: cells.as_ref().map_or(0.0, CellRun::time),
        output_time: 0.0,
    };
    for field in fields {
        let transport = &field.run.transport;
        let bound_dt = transport.bound_dt();
        let summary = VoxelTransportSummary {
            field: field.run.spec.id.clone(),
            dt: transport.dt(),
            // Infinite where nothing diffuses, which JSON has no number for.
            bound_dt: bound_dt.is_finite().then_some(bound_dt),
            steps: transport.steps(),
            depth: transport.depth() as u64,
            courant: transport.courant(),
            residual: field.curves.residual(),
            timings: VoxelTransportTimings {
                plan: field.run.plan,
                steps: field.steps.as_secs_f64(),
                output: field.output,
            },
        };
        stepped.transport_time += summary.timings.plan + summary.timings.steps;
        stepped.output_time += summary.timings.output;
        stepped.transport.push(summary);
        let totals = field_totals(&field.run.spec.id, field.curves);
        stepped.totals.extend(totals);
    }
    Ok(stepped)
}

/// The summary of the cells `cells`, coupled to the field of `coupled`.
fn cells_summary(cells: &CellRun, coupled: &FieldRun<'_>) -> VoxelCellsSummary {
    let model = &cells.model;
    let ids = &model.source.state_ids;
    let stats = cells.cells.stats();
    VoxelCellsSummary {
        model: cells.spec.model.display().to_string(),
        field: coupled.spec.id.clone(),
        species: ids[model.link].clone(),
        states: model.stored.iter().map(|&k| ids[k].clone()).collect(),
        law: model.law.iter().map(|&(k, _)| ids[k].clone()).collect(),
        split_step: cells.spec.split_step,
        split_steps: stats.split_steps,
        rtol: model.rtol,
        atol: model.atol,
        steps_accepted: stats.accepted,
        steps_rejected: stats.rejected,
        projection: stats.projection,
        timings: VoxelCellsTimings {
            setup: cells.setup,
            steps: cells.steps.as_secs_f64(),
        },
    }
}
