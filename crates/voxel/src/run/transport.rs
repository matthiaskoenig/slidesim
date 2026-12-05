//! The transport of a run's fields ([`transport_field`]): the times it stops at, the device
//! memory it needs, and the totals it takes.

use std::time::Instant;

use contracts::{
    FieldSpec, Precision, VoxelLevel, VoxelOptions, VoxelTerminals, VoxelTransportSummary,
    VoxelTransportTimings, voxel_field,
};
use rayon::prelude::*;

use crate::cuda::memory::ensure_transport_fits;
use crate::perfusion::PerfusionSolution;
use crate::store::{FieldLevels, Store, Total};
use crate::transport::{CUDA_LEVELS_LIMIT, PlanSizes, Transport, TransportPlan};
use crate::{CudaDevice, Device, PerfusionProblem, VoxelError};

/// Checks, from the assembled `problem` before its perfusion is solved, that the transport of
/// the fields `fields` fits the device's free memory ([`ensure_transport_fits`], an upper
/// bound of its need before its levels are known), at most `options.levels_max` levels above
/// level 0 in `precision`. Every field's transport has the same cells and faces, and the fields
/// are transported one after the other: the first field stands for them all.
///
/// Errors: [`VoxelError::Memory`] naming the transport of the first field where it does not
/// fit; [`VoxelError::Cuda`] where the driver cannot tell the free memory.
pub(super) fn ensure_fields_fit(
    problem: &PerfusionProblem,
    fields: &[FieldSpec],
    options: &VoxelOptions,
    precision: Precision,
    device: &CudaDevice,
) -> Result<(), VoxelError> {
    let Some(field) = fields.first() else {
        return Ok(());
    };
    let sizes = PlanSizes::of(problem);
    let free = device.free_memory()?;
    ensure_transport_fits(&sizes, &field.id, options.levels_max, precision, free)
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
    /// The perfusion problem.
    pub(super) problem: &'a PerfusionProblem,
    /// Its steady flows.
    pub(super) flow: &'a PerfusionSolution,
    /// The field.
    pub(super) field: &'a FieldSpec,
    /// The study's `voxel` options.
    pub(super) options: &'a VoxelOptions,
    /// The device.
    pub(super) device: &'a Device,
    /// The precision on a CUDA device.
    pub(super) precision: Precision,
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

/// The transport of the field of `run` from time 0 to `time.end`: its plan
/// ([`TransportPlan::new`]) with the base step at which the median tissue cell is stable
/// ([`TransportPlan::base_dt`]), at most `voxel.curve_dt`, `time.end` and the longest step
/// within the levels the run takes ([`TransportPlan::longest_dt`] of `voxel.levels_max`, and of
/// [`crate::transport::CUDA_LEVELS_LIMIT`] on a CUDA device), and its levels;
/// advanced from stop to stop ([`stops`], [`Transport::advance`]: the base steps of the plan's
/// step, the last before a stop shortened to it). At each output time it writes the field into
/// `store`, weighted by the blood volume `porosity * tissue_fraction`, every level or without
/// levels 0 and 1 ([`FieldLevels::Coarse`]) at a time `voxel.full_resolution_times` does not
/// list, and in trees mode the lumen concentrations of the vessel pieces; at every stop it takes
/// its totals ([`field_totals`]).
pub(super) fn transport_field(
    run: &Transported<'_>,
    store: &mut Store,
) -> Result<(VoxelTransportSummary, Vec<Total>), VoxelError> {
    let field = run.field;
    let planning = Instant::now();
    let plan = TransportPlan::new(run.problem, run.flow, field, run.options)?;
    let stable_dt = plan.stable_dt();
    // The levels the run takes: a base step longer than the longest within them would need
    // more, so the run shortens it rather than refuse (R32).
    let levels_cap = match run.device {
        Device::Cpu { .. } => run.options.levels_max,
        Device::Cuda(_) => run.options.levels_max.min(u32::from(CUDA_LEVELS_LIMIT)),
    };
    let dt =
        (plan.base_dt().min(run.options.curve_dt).min(run.end)).min(plan.longest_dt(levels_cap));
    let plan = plan.with_dt(dt)?;
    let tags: Vec<String> = run.terminals.tags().map(String::from).into();
    let mut transport = Transport::new(plan, run.device, run.precision)?;
    let plan_time = planning.elapsed().as_secs_f64();

    let porosity = voxel_field(field)?.porosity;
    let weight: Vec<f32> = (run.problem.fractions.tissue.par_iter())
        .map(|&t| (porosity * f64::from(t)) as f32)
        .collect();
    let full = |t: f64| match &run.options.full_resolution_times {
        Some(times) => times.contains(&t),
        None => true,
    };

    let mut curves = Curves::new(&tags);
    let (mut steps_time, mut output_time) = (0.0, 0.0);
    for stop in run.stops {
        let stepping = Instant::now();
        transport.advance(stop.t)?;
        curves.take(&transport, &tags)?;
        steps_time += stepping.elapsed().as_secs_f64();
        if let Some(i) = stop.output {
            let writing = Instant::now();
            let values = transport.tissue()?;
            let levels = if full(stop.t) {
                FieldLevels::All
            } else {
                FieldLevels::Coarse
            };
            store.write_field(&field.id, i, &values, Some(&weight), levels)?;
            drop(values);
            if run.lumen {
                store.write_vessel_field(&field.id, i, &transport.nodes()?)?;
            }
            output_time += writing.elapsed().as_secs_f64();
        }
    }

    let base_steps = transport.steps();
    let levels = transport.plan().levels();
    let counts = levels.histogram();
    let mut faces = vec![0u64; counts.len()];
    for &l in &levels.face {
        faces[usize::from(l)] += 1;
    }
    let levels = (counts.iter().zip(&faces).enumerate())
        .map(|(l, (&cells, &faces))| {
            let steps = base_steps.saturating_mul(1u64 << l);
            VoxelLevel {
                level: l as u32,
                cells,
                faces,
                steps,
                face_events: faces.saturating_mul(steps),
            }
        })
        .collect();
    let residual = curves.residual.iter().fold(0.0, |m: f64, r| m.max(r.abs()));
    let summary = VoxelTransportSummary {
        field: field.id.clone(),
        base_dt: dt,
        stable_dt,
        base_steps,
        levels,
        residual,
        timings: VoxelTransportTimings {
            plan: plan_time,
            steps: steps_time,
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
        for (b, boundary_of) in transport.plan().boundaries().iter().enumerate() {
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
    use super::{Stop, stops};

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
