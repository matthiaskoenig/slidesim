//! The steps of a run ([`steps`]): every field of the study driven together from stop to stop
//! ([`super::transport::stops`]), the cells coupled to their linked fields by Strang splitting,
//! the totals taken at every stop and the fields handed to the store's writer at every output
//! time.

use std::sync::Arc;
use std::time::{Duration, Instant};

use contracts::{
    CellsSpec, FieldSpec, Phase, VoxelCellLink, VoxelCellsSummary, VoxelCellsTimings,
    VoxelDiffusionSummary, VoxelPreconditioner, VoxelTransportSummary, VoxelTransportTimings,
};

use super::output::{OutputJob, Writer};
use super::transport::{
    Balance, CellCurves, Curves, Held, PROGRESS_EVERY, Stop, cells_progress, field_totals,
    phase_tags, progress,
};
use crate::VoxelError;
use crate::cells::{CellModel, Cells};
use crate::observe::Observation;
use crate::store::{OutputPlan, Total};
use crate::transport::{Preconditioner, Transport};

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

    /// Waits until the steps queued have run ([`Transport::synchronize`]), the wait counted in
    /// the field's steps: on a CUDA device before the cells step with its blood, and at a stop
    /// before the cells' totals are read (after the cells' field's last split step, and after
    /// each other field's steps to the stop), so the field's time, the host's wall time of its
    /// steps, holds the device's work they queued (the cells' time is their kernels' alone, from
    /// CUDA events, so a wait inside the cells' step or their totals would count nowhere). The
    /// wait costs about a launch's latency per split step and runs no work twice: the cells'
    /// step reads its counts back right after its kernel, a wait for the stream anyway. Timing
    /// the transport's steps by CUDA events as well would spare it, but would change how every
    /// phase on the device is timed (by the host's wall clock after a wait), which this does not.
    ///
    /// Errors: those of [`Transport::synchronize`].
    fn settle(&mut self) -> Result<(), VoxelError> {
        let waiting = Instant::now();
        self.run.transport.synchronize()?;
        self.steps += waiting.elapsed();
        Ok(())
    }
}

/// The cells of a run, coupled to the fields their model links.
pub(super) struct CellRun {
    /// The cells.
    cells: Cells,
    /// Their model.
    model: Arc<CellModel>,
    /// The study's `cells` section.
    spec: CellsSpec,
    /// The field of each link of the model, by its place among the study's fields, in the order
    /// of the links.
    fields: Vec<usize>,
    /// The wall time of their setup in s: the model's code generated and compiled, the cells'
    /// states made.
    setup: f64,
    /// The wall time of their split steps and their totals on the host.
    steps: Duration,
}

impl CellRun {
    /// The cells `cells` of the model `model` of the study's `cells` section `spec`, coupled to
    /// the fields at the places `fields` among the study's fields, one per link of the model in
    /// their order, whose setup took `setup` s.
    pub(super) fn new(
        cells: Cells,
        model: Arc<CellModel>,
        spec: CellsSpec,
        fields: Vec<usize>,
        setup: f64,
    ) -> CellRun {
        CellRun {
            cells,
            model,
            spec,
            fields,
            setup,
            steps: Duration::ZERO,
        }
    }

    /// The link whose field's totals carry the cells' species and whose progress line tells
    /// theirs: the first link which closes its law, else the first link.
    fn home(&self) -> usize {
        (0..self.model.links.len())
            .find(|&l| self.model.closes(l))
            .unwrap_or(0)
    }

    /// The link of the field at the place `field` among the study's fields, where it is linked.
    fn link_of(&self, field: usize) -> Option<usize> {
        self.fields.iter().position(|&f| f == field)
    }

    /// The closing link of the law of the link `link`, where it is in one.
    fn closing_of(&self, link: usize) -> Option<usize> {
        (self.model.links[link].law).and_then(|j| self.model.laws[j].closing)
    }

    /// The time of their split steps and their totals in s: on a CUDA device the time the
    /// device ran their kernels ([`Cells::device_time`], from CUDA events), on the CPU the wall
    /// time.
    fn steps_time(&self) -> f64 {
        (self.cells.device_time()).unwrap_or(self.steps.as_secs_f64())
    }

    /// The time of the cells in s: their setup and [`CellRun::steps_time`].
    fn time(&self) -> f64 {
        self.setup + self.steps_time()
    }
}

/// What [`steps`] needs of the run besides its fields and cells.
pub(super) struct Steps<'a> {
    /// The images written at each output time and the level each is written from.
    pub(super) plan: &'a OutputPlan,
    /// `time.end`.
    pub(super) end: f64,
    /// The times the run stops at ([`super::transport::stops`]).
    pub(super) stops: &'a [Stop],
    /// The tags the totals of a field of the blood phase have columns of: those of the terminal
    /// mode of a voxels scene, or a lobule's walls ([`phase_tags`]).
    pub(super) blood_tags: &'a [String],
    /// The store's vessel pieces where they are the transports' nodes (trees), whose lumen
    /// concentrations it writes ([`VesselRows`]); `None` with beads, whose vessels stay NaN.
    pub(super) vessels: Option<VesselRows>,
    /// The observation of the fields of both phases: its curves at every stop where it takes
    /// them, its images at every output time.
    pub(super) observation: Option<&'a Observation>,
}

/// The vessel pieces of the store in the trees mode: the blood's graph's nodes and then, with the
/// bile phase, the bile's. A field's lumen concentrations are its own phase's nodes, NaN at the
/// other phase's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct VesselRows {
    /// The nodes of the blood's graph, the first rows.
    pub(super) blood: usize,
    /// The nodes of the bile's graph after them; 0 without the bile phase.
    pub(super) bile: usize,
}

impl VesselRows {
    /// The store's lumen concentrations of a field of `phase` whose nodes hold `nodes`: the rows
    /// of the other phase NaN.
    fn of(self, phase: Phase, nodes: Vec<f32>) -> Vec<f32> {
        let (before, after) = match phase {
            Phase::Blood => (0, self.bile),
            Phase::Bile => (self.blood, 0),
        };
        let mut rows = vec![f32::NAN; before];
        rows.extend(nodes);
        rows.resize(rows.len() + after, f32::NAN);
        rows
    }
}

/// What the steps of a run give: per field its summary, the totals of the fields and the cells,
/// the summary of the cells, and the wall times of their phases.
pub(super) struct Stepped {
    /// The transport of each field, in the order of the study's fields.
    pub(super) transport: Vec<VoxelTransportSummary>,
    /// The totals of every field, in the order of the study's fields, those of the cells after
    /// their field's ([`field_totals`]), then the observation's curves
    /// ([`Observation::totals`]).
    pub(super) totals: Vec<Total>,
    /// The cells, where the study has them.
    pub(super) cells: Option<VoxelCellsSummary>,
    /// The wall time of the fields' plans, steps and totals in s.
    pub(super) transport_time: f64,
    /// The wall time of the cells in s, their setup, their split steps and their totals; 0
    /// without them.
    pub(super) cells_time: f64,
    /// The wall time the fields waited for their output at the output times in s, and the
    /// observation's images.
    pub(super) output_time: f64,
    /// The wall time of the observation's curves in s.
    pub(super) curves_time: f64,
    /// The wall time of the observation's images in s: made, not handed to the writer.
    pub(super) volumes_time: f64,
}

/// The steps of a run from time 0 to `time.end`: every field of `fields` advanced together from
/// stop to stop of `run` (each stop ends the step before it, [`Transport::advance_with`]). With
/// `cells` the interval of their linked fields to a stop is cut into split steps at the multiples
/// of `cells.split_step` from time 0 ([`split_end`]), the stop ending the last however short (an
/// output time inside a split step ends it there; curve times, at multiples of the split step,
/// end none early): each split step from `t` to `t + tau` advances every linked field to `t + tau
/// / 2`, steps the cells from `t` to `t + tau` with them ([`Cells::step`]), and advances them to
/// `t + tau` (Strang splitting), each half in whole steps of the transport's step and its rest as
/// [`Transport::advance`] does; every other field advances from stop to stop, as without cells,
/// so the cells change no other field's numbers. At every stop it takes each field's totals, the
/// linked fields which do not close their law first: each field whose link closes a law counts
/// its amount in the cells and the other linked fields of its law in its balance, at the ratio of
/// their coefficients ([`Curves::take`], [`Balance`], the tags of its phase); it checks each
/// field's fixed point
/// ([`Transport::check_fixed_point`]) and takes the observation's curves where it takes them (of
/// the fields of both phases, [`Observation::at`], [`crate::observe::Snapshot::curves`]);
/// at each output time it submits the observation's images to `writer` one at a time
/// ([`crate::observe::Snapshot::images`]) and each field's levels ([`Transport::field_levels`],
/// each coarse level weighted by the volume of the field's phase in its voxels), each image from
/// the level the run's plan gives and none the plan does not write then ([`OutputPlan::first`]),
/// and in trees mode the lumen concentrations of the vessel pieces ([`VesselRows`]), and steps
/// on while the writer writes them, with a line of each field's
/// progress and of the cells' on stderr. On a CUDA device the linked fields wait for their steps
/// queued before the cells step and after their last split step to a stop, and with cells every
/// other field for its steps to the stop, each wait counted as the field's own, since the
/// cells' time is the device's ([`Cells::device_time`]) and the wait of their totals at the
/// stop counts in no phase; the observation's sums and images are made there, its curves
/// copied from it at every stop.
///
/// Errors: those of [`Transport::advance_with`], [`Transport::amounts`],
/// [`Transport::boundary`], [`Transport::check_fixed_point`] (a [`VoxelError::FixedPoint`] where
/// a field's amounts in single precision left their range), [`Transport::field_levels`],
/// [`Transport::nodes`], of the cells
/// ([`Cells::step`], [`Cells::amounts`]: a [`VoxelError::CellStep`] where the cell model of a
/// voxel fails), of the observation ([`Observation::at`],
/// [`crate::observe::Snapshot::curves`], [`crate::observe::Snapshot::images`]) and of `writer`.
pub(super) fn steps(
    run: &Steps<'_>,
    fields: Vec<FieldRun<'_>>,
    mut cells: Option<CellRun>,
    writer: &Writer,
) -> Result<Stepped, VoxelError> {
    let linked: Vec<usize> = cells.as_ref().map_or(Vec::new(), |c| c.fields.clone());
    let ids: Vec<String> = fields.iter().map(|f| f.spec.id.clone()).collect();
    let mut fields: Vec<Field<'_>> = (fields.into_iter().enumerate())
        .map(|(i, run_of)| {
            let link = cells.as_ref().and_then(|c| c.link_of(i));
            let (of_cells, balance) = match (&cells, link) {
                (Some(c), Some(l)) => {
                    let of_cells = CellCurves::new(&c.model, l, c.home() == l);
                    let balance = match (c.model.closes(l), c.model.links[l].law) {
                        (_, None) => Balance::Own,
                        (true, _) => Balance::Law(
                            (0..c.fields.len())
                                .filter(|&k| k != l && c.closing_of(k) == Some(l))
                                .map(|k| ids[c.fields[k]].clone())
                                .collect(),
                        ),
                        (false, _) => Balance::Linked,
                    };
                    (Some(of_cells), balance)
                }
                _ => (None, Balance::Own),
            };
            Field {
                curves: Curves::new(
                    phase_tags(run.blood_tags, run_of.spec.phase),
                    run_of.spec.phase,
                    of_cells,
                    balance,
                ),
                run: run_of,
                steps: Duration::ZERO,
                output: 0.0,
                reported: Instant::now(),
            }
        })
        .collect();
    for field in &fields {
        log::info!("voxel run: transport of {}: steps", field.run.spec.id);
    }
    let mut now = 0.0;
    let mut curves = Vec::new();
    let (mut curves_time, mut volumes_time, mut images_output) = (0.0, 0.0, 0.0);
    for stop in run.stops {
        if let Some(cells) = &mut cells {
            // The fields of the cells in split steps from the last stop to this one, ending at
            // the multiples of the split step between them; none at a stop at the time already
            // reached (time 0). Each split step: the fields to its half, the cells over the
            // whole of it, the fields to its end.
            let mut of_cells = linked_fields(&mut fields, &cells.fields);
            let mut t = now;
            while t < stop.t {
                let t1 = split_end(t, stop.t, cells.spec.split_step);
                let half = t + 0.5 * (t1 - t);
                for field in of_cells.iter_mut() {
                    field.advance(half, run.end)?;
                }
                for field in of_cells.iter_mut() {
                    field.settle()?;
                }
                let stepping = Instant::now();
                let mut transports: Vec<&mut Transport> =
                    of_cells.iter_mut().map(|f| &mut f.run.transport).collect();
                (cells.cells).step(&mut transports, t, t1)?;
                cells.steps += stepping.elapsed();
                for field in of_cells.iter_mut() {
                    field.advance(t1, run.end)?;
                }
                t = t1;
            }
            // The last half step's work waited for here, so it counts in the fields' time, not
            // in the wait of the cells' totals which follow at the stop (their time is their
            // kernels' alone).
            for field in of_cells.iter_mut() {
                field.settle()?;
            }
        }
        // Every other field (each one without cells) straight to the stop, as without cells:
        // the cells change none of its numbers.
        for (i, field) in fields.iter_mut().enumerate() {
            if !linked.contains(&i) {
                field.advance(stop.t, run.end)?;
                if cells.is_some() {
                    // Its work waited for here, in its own time, not in the wait of the cells'
                    // totals which follow.
                    field.settle()?;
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
        // The linked fields which do not close their law first: the closing field's balance
        // holds what they hold, in its units, per field.
        let mut in_laws: Vec<Option<Held>> = vec![None; fields.len()];
        if let Some(c) = &cells {
            for (l, &i) in c.fields.iter().enumerate() {
                if c.model.closes(l) {
                    continue;
                }
                let field = &mut fields[i];
                let taking = Instant::now();
                let held = field
                    .curves
                    .take(&field.run.transport, in_cells.as_ref(), None)?;
                field.steps += taking.elapsed();
                if let Some(closing) = c.closing_of(l) {
                    let into = &mut in_laws[c.fields[closing]];
                    let weighted = held.times(c.model.link_weight(l));
                    *into = Some(into.unwrap_or_default().plus(weighted));
                }
            }
        }
        for (i, field) in fields.iter_mut().enumerate() {
            let link = cells.as_ref().and_then(|c| c.link_of(i));
            let closes = cells
                .as_ref()
                .zip(link)
                .is_some_and(|(c, l)| c.model.closes(l));
            if link.is_some() && !closes {
                continue;
            }
            let taking = Instant::now();
            let of_cells = in_cells.as_ref().filter(|_| link.is_some());
            let others = closes.then(|| in_laws[i].unwrap_or_default());
            field.curves.take(&field.run.transport, of_cells, others)?;
            field.steps += taking.elapsed();
        }
        // Every field's fixed point within its range up to the stop (its amounts summed for the
        // curves just above among the checks), else the run fails here naming the field: at
        // every stop, the output times and the end among them.
        for field in &mut fields {
            let checking = Instant::now();
            field.run.transport.check_fixed_point()?;
            field.steps += checking.elapsed();
        }
        // The observation's fields are the study's, of both phases.
        let transports: Vec<&Transport> = fields.iter().map(|f| &f.run.transport).collect();
        let of_cells = cells.as_ref().map(|cells| &cells.cells);
        let observing = run
            .observation
            .filter(|o| o.takes_curves() || stop.output.is_some());
        if let Some(observation) = observing {
            // The view of the states once for the curves and the images.
            let taking = Instant::now();
            let now = observation.at(&transports, of_cells)?;
            if observation.takes_curves() {
                curves.push(now.curves()?);
            }
            curves_time += taking.elapsed().as_secs_f64();
            if let Some(i) = stop.output {
                // Each image handed to the writer once made, before the next is made.
                let (making, mut writing) = (Instant::now(), 0.0);
                now.images(run.plan, i, &mut |image| {
                    let submitting = Instant::now();
                    writer.submit(OutputJob::Image {
                        name: image.name,
                        time: i,
                        levels: image.levels,
                    })?;
                    writing += submitting.elapsed().as_secs_f64();
                    Ok(())
                })?;
                volumes_time += making.elapsed().as_secs_f64() - writing;
                images_output += writing;
            }
        }
        drop(transports);
        if let Some(i) = stop.output {
            for field in &mut fields {
                let (id, transport) = (&field.run.spec.id, &mut field.run.transport);
                progress(id, stop.t, run.end, transport.steps(), field.steps);
                field.reported = Instant::now();
                let writing = Instant::now();
                if let Some(first) = run.plan.first(id, i) {
                    writer.submit(OutputJob::Image {
                        name: id.clone(),
                        time: i,
                        levels: transport.field_levels(first)?,
                    })?;
                }
                if let Some(rows) = run.vessels {
                    writer.submit(OutputJob::Lumen {
                        name: id.clone(),
                        time: i,
                        values: rows.of(field.run.spec.phase, transport.nodes()?),
                    })?;
                }
                field.output += writing.elapsed().as_secs_f64();
            }
            if let Some(cells) = &cells {
                let id = &fields[cells.fields[cells.home()]].run.spec.id;
                let split_steps = cells.cells.stats().split_steps;
                let time = Duration::from_secs_f64(cells.steps_time());
                cells_progress(id, stop.t, run.end, split_steps, time);
            }
        }
    }

    let mut stepped = Stepped {
        transport: Vec::with_capacity(fields.len()),
        totals: Vec::new(),
        cells: cells.as_ref().map(cells_summary),
        transport_time: 0.0,
        cells_time: cells.as_ref().map_or(0.0, CellRun::time),
        output_time: images_output,
        curves_time,
        volumes_time,
    };
    // A linked field which does not close its law reports the balance it is part of, its
    // closing field's.
    let shared: Vec<f64> = (0..fields.len())
        .map(|i| {
            let c = cells.as_ref();
            let closing = c.and_then(|c| c.link_of(i).and_then(|l| c.closing_of(l)));
            match (c, closing) {
                (Some(c), Some(closing)) => fields[c.fields[closing]].curves.residual(),
                _ => fields[i].curves.residual(),
            }
        })
        .collect();
    for (i, field) in fields.into_iter().enumerate() {
        let transport = &field.run.transport;
        let residual = shared[i];
        let summary = VoxelTransportSummary {
            field: field.run.spec.id.clone(),
            phase: field.run.spec.phase,
            dt: transport.dt(),
            diffusion: transport.diffusion()?.map(|d| VoxelDiffusionSummary {
                kappa: d.kappa,
                preconditioner: match d.preconditioner {
                    Preconditioner::Jacobi => VoxelPreconditioner::Jacobi,
                    Preconditioner::VCycle => VoxelPreconditioner::VCycle,
                },
                iterations_max: d.max_iterations,
                iterations_mean: d.mean_iterations,
            }),
            steps: transport.steps(),
            depth: transport.depth() as u64,
            well_links: transport.well_links(),
            order: transport.sweep_order(),
            courant: transport.courant(),
            residual,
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
    if let Some(observation) = run.observation {
        stepped.totals.extend(observation.totals(&curves));
    }
    Ok(stepped)
}

/// The items at the places `places` of `items`, each mutably, in the order of `items`: the
/// fields linked to the cells.
///
/// # Panics
///
/// Where a place is not among `items`.
pub(super) fn linked_fields<'a, T>(items: &'a mut [T], places: &[usize]) -> Vec<&'a mut T> {
    assert!(
        places.iter().all(|&p| p < items.len()),
        "places among the items"
    );
    (items.iter_mut().enumerate())
        .filter(|(i, _)| places.contains(i))
        .map(|(_, item)| item)
        .collect()
}

/// The end of the split step of `split` s from `t` s towards the stop at `stop` s (`t <
/// stop`): the next multiple of `split` after `t`, so that the split steps of a run keep to the
/// multiples of the split step from time 0 whatever stops come between; or the stop where it
/// comes first or within `1e-9 split` of it. A `t` within `1e-9 split` below a multiple counts
/// as that multiple. No sliver of a split step is left before a stop or after a multiple.
fn split_end(t: f64, stop: f64, split: f64) -> f64 {
    let next = ((t / split + 1e-9).floor() + 1.0) * split;
    if next >= stop - 1e-9 * split {
        stop
    } else {
        next
    }
}

/// The summary of the cells `cells`.
fn cells_summary(cells: &CellRun) -> VoxelCellsSummary {
    let model = &cells.model;
    let ids = &model.source.state_ids;
    let stats = cells.cells.stats();
    VoxelCellsSummary {
        model: cells.spec.model.display().to_string(),
        links: (model.links.iter().enumerate())
            .map(|(l, link)| VoxelCellLink {
                field: link.field.clone(),
                species: ids[link.state].clone(),
                phase: link.phase,
                closes: model.closes(l),
            })
            .collect(),
        states: model.stored.iter().map(|&k| ids[k].clone()).collect(),
        laws: (model.laws.iter())
            .map(|law| law.states.iter().map(|&(k, _)| ids[k].clone()).collect())
            .collect(),
        split_step: cells.spec.split_step,
        split_steps: stats.split_steps,
        rtol: model.rtol,
        atol: model.atol,
        steps_accepted: stats.accepted,
        steps_rejected: stats.rejected,
        projection: stats.projection,
        timings: VoxelCellsTimings {
            setup: cells.setup,
            steps: cells.steps_time(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::split_end;

    /// The split steps from `from` to `to` of `split`, as [`super::steps`] cuts them.
    fn split_steps(from: f64, to: f64, split: f64) -> Vec<(f64, f64)> {
        let mut steps = Vec::new();
        let mut t = from;
        while t < to {
            let t1 = split_end(t, to, split);
            steps.push((t, t1));
            t = t1;
        }
        steps
    }

    #[test]
    fn split_steps_keep_to_the_multiples_of_the_split_step_and_end_at_the_stops() {
        // Stops at 0.3 and 1.7 inside the first split step of 5 s: three split steps to 5 s,
        // the grid of 5 s kept after them.
        let mut steps = Vec::new();
        for (from, to) in [(0.0, 0.3), (0.3, 1.7), (1.7, 5.0), (5.0, 15.0)] {
            steps.extend(split_steps(from, to, 5.0));
        }
        assert_eq!(
            steps,
            [
                (0.0, 0.3),
                (0.3, 1.7),
                (1.7, 5.0),
                (5.0, 10.0),
                (10.0, 15.0)
            ]
        );
        // After a stop off the grid the next split step ends at the next multiple, not a split
        // step later.
        assert_eq!(
            split_steps(7.0, 20.0, 5.0),
            [(7.0, 10.0), (10.0, 15.0), (15.0, 20.0)]
        );
        // No stop at the time reached: no split step.
        assert!(split_steps(0.0, 0.0, 5.0).is_empty());
        // Within rounding of a multiple, no sliver: a stop just past one ends the split step
        // there, and a time just below one counts as it.
        let tiny = 5.0 * 1e-12;
        assert_eq!(split_steps(0.0, 5.0 + tiny, 5.0), [(0.0, 5.0 + tiny)]);
        assert_eq!(split_steps(5.0 - tiny, 10.0, 5.0), [(5.0 - tiny, 10.0)]);
        // A split step of 0.1, which floats do not hold: 30 split steps to 3 s.
        let tenths = split_steps(0.0, 3.0, 0.1);
        assert_eq!(tenths.len(), 30);
        assert!(tenths.iter().all(|(a, b)| (b - a - 0.1).abs() < 1e-12));
    }
}
