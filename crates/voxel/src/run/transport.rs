//! The transport of a run's fields ([`transport_field`]): the check of their step, the times it
//! stops at, the device memory it needs, and the totals it takes.

use std::time::{Duration, Instant};

use contracts::{
    FieldSpec, Precision, VoxelOptions, VoxelTerminals, VoxelTransportSummary,
    VoxelTransportTimings,
};

use super::output::{OutputJob, Writer};
use crate::cuda::memory::ensure_transport_fits;
use crate::perfusion::PerfusionSolution;
use crate::store::{FieldLevels, Total};
use crate::transport::{PlanSizes, Transport, TransportPlan, check_step};
use crate::{PerfusionProblem, VoxelError};

/// Checks, from the assembled `problem` before its perfusion is solved, that the step `dt` s
/// (the study's `time.dt`) is within the diffusion bound of every field of `fields`
/// ([`check_step`]): a step too long for any field is refused before the first field steps.
///
/// Errors: those of [`check_step`], of the first field refused.
pub(super) fn check_steps(
    problem: &PerfusionProblem,
    fields: &[FieldSpec],
    dt: f64,
) -> Result<(), VoxelError> {
    for field in fields {
        check_step(problem, field, dt)?;
    }
    Ok(())
}

/// Checks, from the assembled `problem` before its perfusion is solved, that the transport of
/// the fields `fields` fits the device's free memory `free` in `precision`
/// ([`ensure_transport_fits`]: the build of its flows and its arrays, the graph of a step at a
/// depth from the grid's span, [`crate::cuda::memory::early_depth`]). Every field's transport
/// has the same cells and faces, and the fields are transported one after the other on the same
/// flows: the first field stands for them all.
///
/// Errors: [`VoxelError::Memory`] naming the transport of the first field where it does not
/// fit.
pub(super) fn ensure_fields_fit(
    problem: &PerfusionProblem,
    fields: &[FieldSpec],
    precision: Precision,
    free: u64,
) -> Result<(), VoxelError> {
    let Some(field) = fields.first() else {
        return Ok(());
    };
    let sizes = PlanSizes::of(problem);
    let beads = !problem.bead_tag.is_empty();
    ensure_transport_fits(&sizes, beads, &field.id, precision, free)
}

/// A time the transport of a run stops at and takes the totals at: an output time, a curve time
/// of the totals, or both.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Stop {
    /// The time in s.
    pub(super) t: f64,
    /// The index of the output time, where it is one.
    pub(super) output: Option<usize>,
}

/// The times a run's transport stops at and takes its totals at, ascending from 0, each once:
/// the output times `outputs` (ascending, the last `end`) and the curve times `k curve_dt` below
/// `end` and `end` itself, merged. A curve time within `1e-9 curve_dt` of an output time is that
/// time, so that rounding does not put a sliver of a step between them.
pub(super) fn stops(outputs: &[f64], end: f64, curve_dt: f64) -> Vec<Stop> {
    let near = 1e-9 * curve_dt;
    let curve = (0u64..)
        .map(|k| k as f64 * curve_dt)
        .take_while(|&t| t < end - near)
        .chain([end]);
    let mut outputs = outputs.iter().copied().enumerate().peekable();
    let mut stops = Vec::new();
    for t in curve {
        while let Some((i, o)) = outputs.next_if(|&(_, o)| o < t - near) {
            stops.push(Stop {
                t: o,
                output: Some(i),
            });
        }
        match outputs.next_if(|&(_, o)| (o - t).abs() <= near) {
            Some((i, o)) => stops.push(Stop {
                t: o,
                output: Some(i),
            }),
            None => stops.push(Stop { t, output: None }),
        }
    }
    stops.extend(outputs.map(|(i, t)| Stop { t, output: Some(i) }));
    stops
}

/// The transport of one field of a run ([`transport_field`]): what it needs from the run.
pub(super) struct Transported<'a> {
    /// The field.
    pub(super) field: &'a FieldSpec,
    /// The study's `voxel` options.
    pub(super) options: &'a VoxelOptions,
    /// `time.end`.
    pub(super) end: f64,
    /// The times the transport stops at ([`stops`]).
    pub(super) stops: &'a [Stop],
    /// The terminal mode, whose tags the totals have columns of.
    pub(super) terminals: VoxelTerminals,
    /// Whether the store's vessels are the transport's nodes (trees), whose lumen
    /// concentrations it writes; with beads they stay NaN.
    pub(super) lumen: bool,
}

/// The plan of the transport of `field` through `problem` with its steady flows `flow`
/// ([`TransportPlan::new`]) and `options`, with the step `dt` s, the study's `time.dt`
/// ([`TransportPlan::with_step`]).
///
/// Errors: those of [`TransportPlan::new`] and [`TransportPlan::with_step`].
pub(super) fn plan_field(
    problem: &PerfusionProblem,
    flow: &PerfusionSolution,
    field: &FieldSpec,
    options: &VoxelOptions,
    dt: f64,
) -> Result<TransportPlan, VoxelError> {
    TransportPlan::new(problem, flow, field, options)?.with_step(dt)
}

/// The least wall time between two lines of a transport's progress between output times.
const PROGRESS_EVERY: Duration = Duration::from_secs(30);

/// A line of the progress of the transport of the field `id` on stderr ([`log::info!`]): the
/// simulated time `t` of `end` s, the steps, the wall time of its steps `elapsed`, and from the
/// rate so far the wall time left.
fn progress(id: &str, t: f64, end: f64, steps: u64, elapsed: Duration) {
    let elapsed = elapsed.as_secs_f64();
    let left = if t > 0.0 {
        format!(", about {} left", wall(elapsed * (end - t).max(0.0) / t))
    } else {
        String::new()
    };
    log::info!(
        "voxel run: transport of {id}: {t:.3} s of {end:.3} s, {steps} steps, {} elapsed{left}",
        wall(elapsed)
    );
}

/// The wall time `seconds` as `1.2 s`, `3 min 4 s` or `5 h 6 min`, rounded to the last digit
/// shown before the unit is chosen (59.96 s is `1 min 0 s`, 3599.6 s `1 h 0 min`).
fn wall(seconds: f64) -> String {
    let tenths = (seconds * 10.0).round() as u64;
    let whole = seconds.round() as u64;
    let minutes = (seconds / 60.0).round() as u64;
    if tenths < 600 {
        format!("{}.{} s", tenths / 10, tenths % 10)
    } else if whole < 3600 {
        format!("{} min {} s", whole / 60, whole % 60)
    } else {
        format!("{} h {} min", minutes / 60, minutes % 60)
    }
}

/// The transport of the field of `run` from time 0 to `time.end` by `transport` (begun at
/// `planning`, its plan's or its flows' build), advanced from stop to stop ([`stops`],
/// [`Transport::advance_with`]: the steps of its step, the last before a stop shortened to it),
/// with a line of its progress on stderr at each output time and between them at most every 30 s
/// ([`PROGRESS_EVERY`]). At each output time it submits the field's levels to `writer`
/// ([`Transport::field_levels`], each coarse level weighted by the blood volume of its voxels),
/// every level or without levels 0 and 1 ([`FieldLevels::Coarse`]) at a time
/// `voxel.full_resolution_times` does not list, and in trees mode the lumen concentrations of the
/// vessel pieces, and steps on while the writer writes them; at every stop it takes its totals
/// ([`field_totals`]). Its output time is the wall time it waited for the levels and the writer.
pub(super) fn transport_field(
    run: &Transported<'_>,
    mut transport: Transport,
    planning: Instant,
    writer: &Writer,
) -> Result<(VoxelTransportSummary, Vec<Total>), VoxelError> {
    let field = run.field;
    let id = &field.id;
    let (dt, bound_dt) = (transport.dt(), transport.bound_dt());
    let (depth, courant) = (transport.depth() as u64, transport.courant());
    let tags: Vec<String> = run.terminals.tags().map(String::from).into();
    let plan_time = planning.elapsed().as_secs_f64();
    log::info!("voxel run: transport of {id}: steps");

    let full = |t: f64| match &run.options.full_resolution_times {
        Some(times) => times.contains(&t),
        None => true,
    };

    let mut curves = Curves::new(&tags);
    let (mut steps_time, mut output_time) = (Duration::ZERO, 0.0);
    let mut reported = Instant::now();
    for stop in run.stops {
        let stepping = Instant::now();
        transport.advance_with(stop.t, |t, steps, wait| {
            if reported.elapsed() >= PROGRESS_EVERY {
                // The device runs a few steps behind its queue: the line counts those it ran.
                wait()?;
                progress(id, t, run.end, steps, steps_time + stepping.elapsed());
                reported = Instant::now();
            }
            Ok(())
        })?;
        curves.take(&transport, &tags)?;
        steps_time += stepping.elapsed();
        if let Some(i) = stop.output {
            progress(id, stop.t, run.end, transport.steps(), steps_time);
            reported = Instant::now();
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
            output_time += writing.elapsed().as_secs_f64();
        }
    }

    let residual = curves.residual.iter().fold(0.0, |m: f64, r| m.max(r.abs()));
    let summary = VoxelTransportSummary {
        field: field.id.clone(),
        dt,
        // Infinite where nothing diffuses, which JSON has no number for.
        bound_dt: bound_dt.is_finite().then_some(bound_dt),
        steps: transport.steps(),
        depth,
        courant,
        residual,
        timings: VoxelTransportTimings {
            plan: plan_time,
            steps: steps_time.as_secs_f64(),
            output: output_time,
        },
    };
    Ok((summary, field_totals(&field.id, &tags, curves)))
}

/// The time courses of a field's totals, a value per curve time ([`field_totals`]).
struct Curves {
    /// The amount in the tissue's blood.
    blood: Vec<f64>,
    /// The amount in the trees' lumen.
    lumen: Vec<f64>,
    /// The amount that entered through each tag since time 0.
    inflow: Vec<Vec<f64>>,
    /// The amount that left through each tag since time 0.
    outflow: Vec<Vec<f64>>,
    /// The amount the compensation of the continuity residual added since time 0.
    continuity: Vec<f64>,
    /// The balance residual.
    residual: Vec<f64>,
    /// The amount at time 0, the first taken.
    start: Option<f64>,
}

impl Curves {
    /// No values yet, of the tags `tags`.
    fn new(tags: &[String]) -> Curves {
        Curves {
            blood: Vec::new(),
            lumen: Vec::new(),
            inflow: vec![Vec::new(); tags.len()],
            outflow: vec![Vec::new(); tags.len()],
            continuity: Vec::new(),
            residual: Vec::new(),
            start: None,
        }
    }

    /// Takes the totals of `transport` now, its boundaries summed per tag of `tags` (the terminal
    /// mode's, [`VoxelTerminals::tags`]) in their order, 0 for a tag without a boundary.
    ///
    /// Errors: those of [`Transport::amounts`] and [`Transport::boundary`].
    fn take(&mut self, transport: &Transport, tags: &[String]) -> Result<(), VoxelError> {
        let amounts = transport.amounts()?;
        let boundary = transport.boundary()?;
        let mut inflow = vec![0.0; tags.len()];
        let mut outflow = vec![0.0; tags.len()];
        for (b, boundary_of) in transport.boundaries().iter().enumerate() {
            let tag = (tags.iter())
                .position(|t| *t == boundary_of.tag)
                .expect("every boundary's tag is one of the mode's");
            inflow[tag] += boundary.inflow[b];
            outflow[tag] += boundary.outflow[b];
        }
        let amount = amounts.blood + amounts.lumen;
        let start = *self.start.get_or_insert(amount);
        let entered: f64 = boundary.inflow.iter().sum();
        let left: f64 = boundary.outflow.iter().sum();
        let balance = amount - start - entered + left - boundary.continuity;
        let scale = start + entered;
        self.residual.push(if scale > 0.0 {
            balance / scale
        } else {
            balance
        });
        self.blood.push(amounts.blood);
        self.lumen.push(amounts.lumen);
        for (tag, (i, o)) in inflow.into_iter().zip(outflow).enumerate() {
            self.inflow[tag].push(i);
            self.outflow[tag].push(o);
        }
        self.continuity.push(boundary.continuity);
        Ok(())
    }
}

/// The totals of the field `id` from its time courses `curves` over the tags `tags`, in this
/// order (amounts in mM um^3, the residual relative):
///
/// - `<id>.amount.blood`, `<id>.amount.lumen`: the amounts in the tissue's blood and in the
///   trees' lumen;
/// - `<id>.inflow.<tag>`, `<id>.outflow.<tag>` for each tag of the terminal mode: the amounts
///   that entered and left through the tag's beads or roots since time 0, 0 throughout for a tag
///   without any (a tree that does not enter the box);
/// - `<id>.continuity`: the amount the compensation of the flows' continuity residual added
///   since time 0 (negative where it removed);
/// - `<id>.residual`: the balance `amount(t) - amount(0) - inflow + outflow - continuity`
///   relative to `amount(0) + inflow` (absolute where that is 0), rounding alone.
fn field_totals(id: &str, tags: &[String], curves: Curves) -> Vec<Total> {
    let total = |name: String, units: &str, description: String, values: Vec<f64>| Total {
        name,
        units: units.into(),
        description,
        values,
    };
    let amount = "mM um^3";
    let mut totals = vec![
        total(
            format!("{id}.amount.blood"),
            amount,
            format!("the amount of {id} in the tissue's blood"),
            curves.blood,
        ),
        total(
            format!("{id}.amount.lumen"),
            amount,
            format!("the amount of {id} in the lumen of the trees"),
            curves.lumen,
        ),
    ];
    for ((tag, inflow), outflow) in tags.iter().zip(curves.inflow).zip(curves.outflow) {
        totals.push(total(
            format!("{id}.inflow.{tag}"),
            amount,
            format!("the amount of {id} that entered through {tag} since time 0"),
            inflow,
        ));
        totals.push(total(
            format!("{id}.outflow.{tag}"),
            amount,
            format!("the amount of {id} that left through {tag} since time 0"),
            outflow,
        ));
    }
    totals.push(total(
        format!("{id}.continuity"),
        amount,
        format!(
            "the amount of {id} the compensation of the flows' continuity residual added since \
             time 0"
        ),
        curves.continuity,
    ));
    totals.push(total(
        format!("{id}.residual"),
        "1",
        format!(
            "the balance of {id}, amount - amount(0) - inflow + outflow - continuity, relative \
             to amount(0) + inflow"
        ),
        curves.residual,
    ));
    totals
}

#[cfg(test)]
mod tests {
    use contracts::{FieldSpec, Precision};

    use super::{Stop, ensure_fields_fit, stops, wall};
    use crate::VoxelError;
    use crate::cuda::memory::{
        FlowCounts, early_depth, flows_bytes, output_bytes, plan_build_bytes, sweep_bytes,
        transport_bytes,
    };
    use crate::transport::PlanSizes;
    use crate::transport::plan::tests::block;

    #[test]
    fn a_transport_beyond_the_free_memory_is_refused_before_the_solve_from_its_arrays() {
        // The build of the problem's flows and the arrays of its transport with its output fit
        // in exactly the larger of their bytes and not in one less, the error naming the first
        // field and the bytes; no field, nothing to fit.
        let (problem, _) = block();
        let field = |id: &str| -> FieldSpec {
            serde_json::from_str(&format!(r#"{{"id": "{id}", "diffusion": 300.0}}"#)).unwrap()
        };
        let fields = [field("ged"), field("other")];
        for precision in [Precision::Single, Precision::Double] {
            let sizes = PlanSizes::of(&problem);
            let depth = early_depth(&sizes);
            let span = sizes.dims.iter().sum::<usize>() as u64;
            assert_eq!(depth, (8 * span).min(sizes.cells));
            // Eight times the span below a wavefront per cell.
            let many = PlanSizes {
                cells: 1 << 20,
                ..sizes
            };
            assert_eq!(early_depth(&many), 8 * span);
            let arrays = sweep_bytes(&sizes, depth, precision) + output_bytes(&sizes);
            // The arrays hold the transport's own check, with its flows' and its pools as the
            // run allocates them, for every order of at most the early depth.
            let room = FlowCounts::room(&sizes);
            for wavefronts in [1, depth / 2, depth] {
                let late = flows_bytes(&sizes, &room, precision)
                    + transport_bytes(&sizes, &room, wavefronts, precision);
                assert!(
                    arrays >= late,
                    "{arrays} < {late} at {wavefronts} wavefronts"
                );
            }
            let bound = plan_build_bytes(&sizes, false, precision).max(arrays);
            assert!(ensure_fields_fit(&problem, &fields, precision, bound).is_ok());
            let refused = ensure_fields_fit(&problem, &fields, precision, bound - 1);
            let Err(VoxelError::Memory { part, needed, free }) = refused else {
                panic!("{refused:?}");
            };
            assert_eq!((needed, free), (bound, bound - 1));
            assert!(part.contains("'ged' (the build of its flows"), "{part}");
            assert!(ensure_fields_fit(&problem, &[], precision, 0).is_ok());
        }
    }

    #[test]
    fn a_wall_time_reads_in_seconds_minutes_or_hours() {
        assert_eq!(wall(0.04), "0.0 s");
        assert_eq!(wall(59.94), "59.9 s");
        assert_eq!(wall(184.4), "3 min 4 s");
        assert_eq!(wall(5.0 * 3600.0 + 6.0 * 60.0 + 29.0), "5 h 6 min");
        // Rounded before the unit is chosen: no "60.0 s", "60 s" or "60 min".
        assert_eq!(wall(59.95), "1 min 0 s");
        assert_eq!(wall(59.96), "1 min 0 s");
        assert_eq!(wall(119.6), "2 min 0 s");
        assert_eq!(wall(3599.6), "1 h 0 min");
        assert_eq!(wall(2.0 * 3600.0 + 59.0 * 60.0 + 45.0), "3 h 0 min");
    }

    #[test]
    fn the_transport_stops_at_the_output_and_the_curve_times() {
        let at = |t: f64, output: Option<usize>| Stop { t, output };
        // An output time off the curve grid is a stop of its own, between two curve times.
        assert_eq!(
            stops(&[0.0, 1.5, 3.0], 3.0, 1.0),
            [
                at(0.0, Some(0)),
                at(1.0, None),
                at(1.5, Some(1)),
                at(2.0, None),
                at(3.0, Some(2)),
            ]
        );
        // A curve time within rounding of an output time is that time; the last curve time is
        // the end, however short its interval; an output time after 0 alone.
        let tenth = 0.1;
        assert_eq!(
            stops(&[0.3, 0.35], 0.35, tenth),
            [
                at(0.0, None),
                at(tenth, None),
                at(2.0 * tenth, None),
                at(0.3, Some(0)),
                at(0.35, Some(1)),
            ]
        );
        // Several output times between two curve times.
        assert_eq!(
            stops(&[0.0, 0.2, 0.4, 2.0], 2.0, 1.0),
            [
                at(0.0, Some(0)),
                at(0.2, Some(1)),
                at(0.4, Some(2)),
                at(1.0, None),
                at(2.0, Some(3)),
            ]
        );
    }
}
