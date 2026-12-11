//! The transport of a run's fields: the check of their step, the times it stops at
//! ([`stops`]), the device memory it needs, its progress, and the totals it takes ([`Curves`],
//! [`field_totals`]); [`super::steps`] drives it.

use std::time::Duration;

use contracts::{FieldSpec, Phase, Precision, VoxelOptions, VoxelTerminals, VoxelWellLinks};

use crate::cells::{CellAmounts, CellModel};
use crate::cuda::memory::{FieldNeed, ObserveSizes, PhaseNeed, ensure_run_fits, solve_bytes};
use crate::perfusion::PerfusionSolution;
use crate::store::Total;
use crate::transport::plan::{check_dt, field_coefficients};
use crate::transport::{PlanSizes, Transport, TransportPlan, check_sizes, diffusing_of};
use crate::{PerfusionProblem, VoxelError};

/// Checks, from the assembled problems before they are solved, the blood's `problem` and with
/// the bile phase the bile's `bile`, that the voxel transport takes every field of `fields`, each
/// on the problem of its phase, at the step `dt` s (the study's `time.dt`): a field the transport
/// does not take, or a step that is not finite and positive, is refused before the first field
/// steps. The implicit diffusion takes any step.
///
/// Errors: [`VoxelError::Contract`] for the first field refused ([`contracts::voxel_field`], a
/// field of another phase than its problem's) and a step that is not finite and positive.
///
/// # Panics
///
/// Where a field of the bile phase comes without `bile` ([`contracts::check_voxels`] refuses
/// it).
pub(super) fn check_steps(
    problem: &PerfusionProblem,
    bile: Option<&PerfusionProblem>,
    fields: &[FieldSpec],
    dt: f64,
) -> Result<(), VoxelError> {
    for field in fields {
        let of_phase = match field.phase {
            Phase::Blood => problem,
            Phase::Bile => {
                bile.expect("check_voxels refuses a field of the bile phase without bile")
            }
        };
        field_coefficients(of_phase, field)?;
        check_dt(&field.id, dt)?;
    }
    Ok(())
}

/// The tags of the boundaries of a field of `phase` in the terminal mode `terminals`, whose totals
/// it takes: the mode's tags for the blood ([`VoxelTerminals::tags`]), B's root `B_root` for the
/// bile.
pub(super) fn phase_tags(terminals: VoxelTerminals, phase: Phase) -> Vec<String> {
    match phase {
        Phase::Blood => terminals.tags().map(String::from).into(),
        Phase::Bile => vec!["B_root".into()],
    }
}

/// Checks, from the assembled problems before they are solved, the blood's `problem` and with
/// the bile phase the bile's `bile`, that the run's parts on the device fit its free memory
/// `free` of the card's `total` in `precision` at the step `dt` s, and returns the way their
/// flows come by the well links, their compact table wherever that leaves a tenth of the card free
/// or takes no more than the bins ([`ensure_run_fits`]), else the bins walked: each phase's
/// perfusion solve ([`solve_bytes`]), the build of its flows and the transports of its fields of
/// `fields`, each with its implicit diffusion ([`diffusing_of`]), the bile's solve and build
/// beside the blood's flows, the cells of the cell
/// model `cells` where the run has them and the observation of the counts `observe` where it takes
/// curves, which the run makes before the perfusion. Every field's transport has the same cells
/// and faces on its phase's flows, and the run holds them all at once with the cells and the
/// observation, from the cells' start to the end of the steps.
///
/// First each phase with fields has its plan's indices checked ([`check_sizes`]), so a plan past
/// them is refused for its indices whatever its memory.
///
/// Errors: [`VoxelError::Capacity`] naming card 0 where a plan's 32-bit index would not hold;
/// [`VoxelError::Memory`] naming the part of the run of the largest need, the cells and the
/// observation, where it does not fit.
pub(super) fn ensure_fields_fit(
    problem: &PerfusionProblem,
    bile: Option<&PerfusionProblem>,
    fields: &[FieldSpec],
    cells: Option<&CellModel>,
    observe: Option<ObserveSizes>,
    (precision, dt): (Precision, f64),
    [free, total]: [u64; 2],
) -> Result<VoxelWellLinks, VoxelError> {
    let grid = &problem.grid;
    let of_phase = |phase: Phase| -> Vec<FieldNeed> {
        (fields.iter().filter(|f| f.phase == phase))
            .map(|f| FieldNeed {
                id: f.id.as_str(),
                diffusing: diffusing_of(f, grid.voxel_um, grid.dims, dt),
            })
            .collect()
    };
    let (blood_fields, bile_fields) = (of_phase(Phase::Blood), of_phase(Phase::Bile));
    let need = |problem: &PerfusionProblem, fields| -> Result<PhaseNeed, VoxelError> {
        Ok(PhaseNeed {
            sizes: PlanSizes::of(problem),
            solve: solve_bytes(problem, false, precision)?,
            fields,
        })
    };
    let blood = need(problem, &blood_fields)?;
    let bile = bile.map(|bile| need(bile, &bile_fields)).transpose()?;
    // The indices of each phase's plan, before its memory and its perfusion.
    for phase in std::iter::once(&blood).chain(&bile) {
        if !phase.fields.is_empty() {
            check_sizes(&phase.sizes)?;
        }
    }
    ensure_run_fits(
        &blood,
        bile.as_ref(),
        cells,
        observe.as_ref(),
        precision,
        free,
        total,
    )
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
pub(super) const PROGRESS_EVERY: Duration = Duration::from_secs(30);

/// A line of the progress of the transport of the field `id` on stderr ([`log::info!`]): the
/// simulated time `t` of `end` s, the steps, the wall time of its steps `elapsed`, and from the
/// rate so far the wall time left.
pub(super) fn progress(id: &str, t: f64, end: f64, steps: u64, elapsed: Duration) {
    let elapsed = elapsed.as_secs_f64();
    log::info!(
        "voxel run: transport of {id}: {t:.3} s of {end:.3} s, {steps} steps, {} elapsed{}",
        wall(elapsed),
        left(t, end, elapsed)
    );
}

/// A line of the progress of the cells coupled to the field `id` on stderr ([`log::info!`]): the
/// simulated time `t` of `end` s, the split steps, the wall time of the split steps `elapsed`,
/// and from the rate so far the wall time left.
pub(super) fn cells_progress(id: &str, t: f64, end: f64, split_steps: u64, elapsed: Duration) {
    let elapsed = elapsed.as_secs_f64();
    log::info!(
        "voxel run: cells of {id}: {t:.3} s of {end:.3} s, {split_steps} split step{}, {} \
         elapsed{}",
        if split_steps == 1 { "" } else { "s" },
        wall(elapsed),
        left(t, end, elapsed)
    );
}

/// `, about <wall time> left` of a part of a run at the simulated time `t` of `end` s after the
/// wall time `elapsed` s, from the rate so far; empty at time 0.
fn left(t: f64, end: f64, elapsed: f64) -> String {
    if t > 0.0 {
        format!(", about {} left", wall(elapsed * (end - t).max(0.0) / t))
    } else {
        String::new()
    }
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

/// The time courses of the amounts in the cells a field's totals hold, a value per curve time:
/// the field's amount in the cells where its link closes a law, what the cells gave the field
/// where its link is in no law, and the amounts of the cells' species where the field's totals
/// carry them.
pub(super) struct CellCurves {
    /// The field's amount in the cells ([`CellAmounts::coupled`]), with its place among them;
    /// `None` for a field whose link closes no law.
    coupled: Option<(usize, Vec<f64>)>,
    /// The amount the cells gave the field since time 0 ([`CellAmounts::exchanged`]), with its
    /// place among them; `None` for a field whose link is in a law.
    exchanged: Option<(usize, Vec<f64>)>,
    /// The ids of the species states the cells store, in the order of their amounts
    /// ([`CellAmounts::states`]); empty where the field's totals do not carry them.
    species: Vec<String>,
    /// The amount of each species state of `species`.
    amounts: Vec<Vec<f64>>,
}

impl CellCurves {
    /// No values yet, of the cells of `model`, of the field of the link `link` (its place among
    /// [`CellModel::links`]): its amount in the cells where the link closes a law, and with
    /// `species` the amounts of the cells' species states.
    pub(super) fn new(model: &CellModel, link: usize, species: bool) -> CellCurves {
        let coupled = model.closes(link).then(|| {
            let place = (0..link).filter(|&l| model.closes(l)).count();
            (place, Vec::new())
        });
        let exchanged = model.links[link].law.is_none().then(|| {
            let place = (model.links[..link].iter())
                .filter(|l| l.law.is_none())
                .count();
            (place, Vec::new())
        });
        let species: Vec<String> = match species {
            true => (model.stored.iter())
                .filter(|&&k| model.species[k])
                .map(|&k| model.source.state_ids[k].clone())
                .collect(),
            false => Vec::new(),
        };
        CellCurves {
            coupled,
            exchanged,
            amounts: vec![Vec::new(); species.len()],
            species,
        }
    }
}

/// Which balance a field's totals close: its own, the law its link closes, or none of its own.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Balance {
    /// The field's own: its amounts and its boundaries, and where its link is in no law of the
    /// cell model what the cells gave it ([`CellCurves`]).
    Own,
    /// The law of the cell model whose link the field's closes, with the other linked fields of
    /// the law by their ids: the field's amounts, the cells' and the other fields' in the units
    /// of this one, all of their boundaries ([`Curves::take`]).
    Law(Vec<String>),
    /// None of its own: the field's link does not close its law, whose closing field's balance
    /// counts it.
    Linked,
}

/// What a field holds at a curve time, as its balance counts it: its amount (in the tissue's
/// share of its phase, the lumen and the cells where its link closes a law) and the amounts that
/// entered and left through its boundaries and that the compensation of the continuity residual
/// added since time 0.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct Held {
    /// The amount.
    pub(super) amount: f64,
    /// The amount that entered since time 0.
    pub(super) entered: f64,
    /// The amount that left since time 0.
    pub(super) left: f64,
    /// The amount the compensation of the continuity residual added since time 0.
    pub(super) continuity: f64,
}

impl Held {
    /// Each amount times `w`: in the units of another field of a conservation law, `w` the
    /// ratio of their coefficients ([`CellModel::link_weight`]).
    pub(super) fn times(self, w: f64) -> Held {
        Held {
            amount: w * self.amount,
            entered: w * self.entered,
            left: w * self.left,
            continuity: w * self.continuity,
        }
    }

    /// Each amount and that of `other` together.
    pub(super) fn plus(self, other: Held) -> Held {
        Held {
            amount: self.amount + other.amount,
            entered: self.entered + other.entered,
            left: self.left + other.left,
            continuity: self.continuity + other.continuity,
        }
    }
}

/// The time courses of a field's totals, a value per curve time ([`field_totals`]), with those of
/// the cells coupled to it.
pub(super) struct Curves {
    /// The phase of the field.
    phase: Phase,
    /// The tags of the field's phase ([`phase_tags`]), each with its columns.
    tags: Vec<String>,
    /// The amount in the tissue's share of the phase, the blood or the bile.
    tissue: Vec<f64>,
    /// The amount in the lumen of the phase's trees.
    lumen: Vec<f64>,
    /// The amount that entered through each tag since time 0.
    inflow: Vec<Vec<f64>>,
    /// The amount that left through each tag since time 0.
    outflow: Vec<Vec<f64>>,
    /// The amount the compensation of the continuity residual added since time 0.
    continuity: Vec<f64>,
    /// The balance the field's totals close.
    balance: Balance,
    /// The balance residual; empty where the field has no balance of its own.
    residual: Vec<f64>,
    /// The amount at time 0, the first taken: in the tissue, the lumen and the cells.
    start: Option<f64>,
    /// The amounts in the cells the field's totals hold, where it is linked.
    cells: Option<CellCurves>,
}

impl Curves {
    /// No values yet, of a field of `phase` in the terminal mode `terminals` ([`phase_tags`]),
    /// with the curves of the cells `cells` where the field is linked, closing `balance`.
    pub(super) fn new(
        terminals: VoxelTerminals,
        phase: Phase,
        cells: Option<CellCurves>,
        balance: Balance,
    ) -> Curves {
        let tags = phase_tags(terminals, phase);
        Curves {
            phase,
            balance,
            tissue: Vec::new(),
            lumen: Vec::new(),
            inflow: vec![Vec::new(); tags.len()],
            outflow: vec![Vec::new(); tags.len()],
            continuity: Vec::new(),
            residual: Vec::new(),
            start: None,
            tags,
            cells,
        }
    }

    /// Takes the totals of `transport` now, its boundaries summed per tag in their order, 0 for a
    /// tag without a boundary, and of the cells, whose amounts are `cells`: the field's amount
    /// is that in the tissue's share of its phase, the lumen and, where its link closes a law,
    /// the cells. With [`Balance::Law`] the residual counts `linked` too, what the other linked
    /// fields of the law hold in the units of this one ([`Held::times`], [`Held::plus`]):
    /// `amount - amount(0) - inflow + outflow - continuity` of the fields and the cells together;
    /// for a field whose link is in no law it counts what the cells gave it,
    /// `amount - amount(0) - inflow + outflow - continuity - exchanged`, relative to `amount(0) +
    /// inflow` and what the cells gave where above 0. Returns what the field holds.
    ///
    /// Errors: those of [`Transport::amounts`] and [`Transport::boundary`].
    ///
    /// # Panics
    ///
    /// Where `cells` is given for curves without cells, or not given for curves with them, and
    /// where `linked` is given for other than [`Balance::Law`], or not given for it.
    pub(super) fn take(
        &mut self,
        transport: &Transport,
        cells: Option<&CellAmounts>,
        linked: Option<Held>,
    ) -> Result<Held, VoxelError> {
        let amounts = transport.amounts()?;
        let boundary = transport.boundary()?;
        let mut inflow = vec![0.0; self.tags.len()];
        let mut outflow = vec![0.0; self.tags.len()];
        for (b, boundary_of) in transport.boundaries().iter().enumerate() {
            let tag = (self.tags.iter())
                .position(|t| *t == boundary_of.tag)
                .expect("every boundary's tag is one of the phase's");
            inflow[tag] += boundary.inflow[b];
            outflow[tag] += boundary.outflow[b];
        }
        let (in_cells, gave) = match (&mut self.cells, cells) {
            (None, None) => (0.0, 0.0),
            (Some(curves), Some(cells)) => {
                if !curves.species.is_empty() {
                    assert_eq!(cells.states.len(), curves.species.len(), "the species");
                    for (values, &amount) in curves.amounts.iter_mut().zip(&cells.states) {
                        values.push(amount);
                    }
                }
                let gave = match &mut curves.exchanged {
                    Some((place, values)) => {
                        values.push(cells.exchanged[*place]);
                        cells.exchanged[*place]
                    }
                    None => 0.0,
                };
                let in_cells = match &mut curves.coupled {
                    Some((place, values)) => {
                        values.push(cells.coupled[*place]);
                        cells.coupled[*place]
                    }
                    None => 0.0,
                };
                (in_cells, gave)
            }
            _ => panic!("the cells' amounts are taken with the curves of their fields alone"),
        };
        let held = Held {
            amount: amounts.tissue + amounts.lumen + in_cells,
            entered: boundary.inflow.iter().sum(),
            left: boundary.outflow.iter().sum(),
            continuity: boundary.continuity,
        };
        let balanced = match (&self.balance, linked) {
            (Balance::Own, None) => Some(held),
            (Balance::Law(_), Some(linked)) => Some(held.plus(linked)),
            (Balance::Linked, None) => None,
            _ => panic!("the linked fields' amounts are taken with their closing field's alone"),
        };
        if let Some(Held {
            amount,
            entered,
            left,
            continuity,
        }) = balanced
        {
            let start = *self.start.get_or_insert(amount);
            let balance = amount - start - entered + left - continuity - gave;
            let scale = start + entered + gave.max(0.0);
            self.residual.push(if scale > 0.0 {
                balance / scale
            } else {
                balance
            });
        }
        self.tissue.push(amounts.tissue);
        self.lumen.push(amounts.lumen);
        for (tag, (i, o)) in inflow.into_iter().zip(outflow).enumerate() {
            self.inflow[tag].push(i);
            self.outflow[tag].push(o);
        }
        self.continuity.push(boundary.continuity);
        Ok(held)
    }

    /// The largest balance residual so far in magnitude, 0 before the first and for a field
    /// without a balance of its own.
    pub(super) fn residual(&self) -> f64 {
        self.residual.iter().fold(0.0, |m: f64, r| m.max(r.abs()))
    }
}

/// The totals of the field `id` from its time courses `curves`, in this order (amounts in mM
/// um^3, the residual relative):
///
/// - `<id>.amount.<phase>`, `<id>.amount.lumen`: the amounts in the tissue's share of the field's
///   phase (`blood` or `bile`) and in the lumen of the phase's trees;
/// - `<id>.inflow.<tag>`, `<id>.outflow.<tag>` for each tag of the field's phase
///   ([`phase_tags`]): the amounts that entered and left through the tag's beads or roots since
///   time 0, 0 throughout for a tag without any (a tree that does not enter the box); a field of
///   the bile phase's `<id>.outflow.B_root` is the excreted amount;
/// - `<id>.continuity`: the amount the compensation of the flows' continuity residual added
///   since time 0 (negative where it removed);
/// - `<id>.residual`: the balance `amount(t) - amount(0) - inflow + outflow - continuity`
///   relative to `amount(0) + inflow` (absolute where that is 0), rounding alone; the amount is
///   that in the tissue's share of the phase and the lumen, for a field whose link closes a law
///   of the cell model also in the cells and of every other linked field of the law
///   ([`Balance::Law`]: their amounts, boundaries and continuity in the units of this one), for
///   a field whose link is in no law less what the cells gave it (`<id>.exchanged.cells`); none
///   for another linked field ([`Balance::Linked`]), whose law the closing field's balance
///   closes;
///
/// and for a field whose link closes a law:
///
/// - `<id>.amount.cells`: the field's amount in the cells ([`CellAmounts::coupled`]);
///
/// and for a field whose link is in no law:
///
/// - `<id>.exchanged.cells`: the amount the cells gave the field since time 0, below 0 where they
///   took ([`CellAmounts::exchanged`]);
///
/// and for the field whose totals carry the cells' species (the field of the first closing link,
/// else of the first link):
///
/// - `cells.<state>.amount` for each species state the cells store, in the order of the model's
///   states: its amount in the cells.
pub(super) fn field_totals(id: &str, curves: Curves) -> Vec<Total> {
    let total = |name: String, units: &str, description: String, values: Vec<f64>| Total {
        name,
        units: units.into(),
        description,
        values,
    };
    let amount = "mM um^3";
    let phase = curves.phase.name();
    let mut totals = vec![
        total(
            format!("{id}.amount.{phase}"),
            amount,
            format!("the amount of {id} in the tissue's {phase}"),
            curves.tissue,
        ),
        total(
            format!("{id}.amount.lumen"),
            amount,
            format!("the amount of {id} in the lumen of the {phase}'s trees"),
            curves.lumen,
        ),
    ];
    for ((tag, inflow), outflow) in curves.tags.iter().zip(curves.inflow).zip(curves.outflow) {
        totals.push(total(
            format!("{id}.inflow.{tag}"),
            amount,
            format!("the amount of {id} that entered through {tag} since time 0"),
            inflow,
        ));
        totals.push(total(
            format!("{id}.outflow.{tag}"),
            amount,
            match tag.as_str() {
                "B_root" => {
                    format!("the amount of {id} excreted: left through B_root since time 0")
                }
                _ => format!("the amount of {id} that left through {tag} since time 0"),
            },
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
    let own = |held: &str| {
        format!(
            "the balance of {id}, amount - amount(0) - inflow + outflow - continuity, relative to \
             amount(0) + inflow; the amount is that in {held}"
        )
    };
    let description = match &curves.balance {
        Balance::Law(others) if others.is_empty() => {
            Some(own(&format!("the {phase}, the lumen and the cells")))
        }
        Balance::Law(others) => Some(format!(
            "the balance of {id} and {}, which the cells link in one conservation law of their \
             model: amount - amount(0) - inflow + outflow - continuity, relative to amount(0) + \
             inflow, the amount that of {id} in the {phase}, the lumen and the cells and that of \
             each other field in its phase and its lumen (counted in units of {id} by the law), \
             the inflow, the outflow and the continuity those of every field",
            others.join(", ")
        )),
        Balance::Own if curves.cells.as_ref().is_some_and(|c| c.exchanged.is_some()) => {
            Some(format!(
                "the balance of {id}, amount - amount(0) - inflow + outflow - continuity - \
                 exchanged, relative to amount(0) + inflow (and the exchanged where above 0); \
                 the amount is that in the {phase} and the lumen, the exchanged what the cells \
                 gave {id} (the cell model's species linked to it is in no conservation law)"
            ))
        }
        Balance::Own => Some(own(&format!("the {phase} and the lumen"))),
        Balance::Linked => None,
    };
    if let Some(description) = description {
        totals.push(total(
            format!("{id}.residual"),
            "1",
            description,
            curves.residual,
        ));
    }
    if let Some(cells) = curves.cells {
        if let Some((_, coupled)) = cells.coupled {
            totals.push(total(
                format!("{id}.amount.cells"),
                amount,
                format!("the amount of {id} in the cells"),
                coupled,
            ));
        }
        if let Some((_, exchanged)) = cells.exchanged {
            totals.push(total(
                format!("{id}.exchanged.cells"),
                amount,
                format!(
                    "the amount the cells gave {id} since time 0, below 0 where they took (the \
                     cell model's species linked to it is in no conservation law)"
                ),
                exchanged,
            ));
        }
        for (state, values) in cells.species.into_iter().zip(cells.amounts) {
            totals.push(total(
                format!("cells.{state}.amount"),
                amount,
                format!("the amount of the cell model's species {state} in the cells"),
                values,
            ));
        }
    }
    totals
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use contracts::{Bile, FieldSpec, MeshSource, Precision, Scene, Study};
    use vessels::VesselTrees;

    use super::{Stop, ensure_fields_fit, stops, wall};
    use crate::VoxelError;
    use crate::bile::Phases;
    use crate::cells::CellModel;
    use crate::cuda::memory::{
        Diffusing, EARLY_DEPTH_PER_SPAN, FieldNeed, FlowCounts, LumenSizes, ObserveSizes, POOL_CHUNK,
        PhaseNeed,
        cells_bytes, early_depth, ensure_run_fits, flows_bytes, observe_bytes, output_bytes,
        plan_build_bytes, solve_bytes, sweep_bytes, transport_bytes,
    };
    use crate::transport::PlanSizes;
    use crate::transport::plan::tests::block;

    #[test]
    fn a_transport_beyond_the_free_memory_is_refused_before_the_solve_from_its_arrays() {
        // The build of the problem's flows and the arrays of the transports of its fields, held
        // at once on the same flows with one output, with cells the cells' arrays and with an
        // observation its arrays, fit in exactly the larger of their bytes and not in one less,
        // the error naming the fields, the cells, the observation and the bytes, the blood's
        // solve taking nothing; without a field the solve alone counts.
        let (problem, _) = block();
        let study = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/studies/vessels/vessels_10_ged.study.json");
        let loaded = contracts::Study::load(&study).unwrap();
        let spec = loaded.cells.as_ref().unwrap();
        let model = CellModel::load(spec, &loaded.fields, study.parent().unwrap()).unwrap();
        let field = |id: &str| -> FieldSpec {
            serde_json::from_str(&format!(r#"{{"id": "{id}", "diffusion": 300.0}}"#)).unwrap()
        };
        // An observation of four regions, MRI and CT with a lumen.
        let observed = ObserveSizes {
            dims: PlanSizes::of(&problem).dims,
            phases: [
                LumenSizes {
                    lumen_voxels: 40,
                    groups: 3,
                    pieces: 12,
                    outside: 5,
                    fields: 1,
                },
                LumenSizes::default(),
            ],
            regions: 5,
            quantities: 8,
            beads: false,
        };
        for precision in [Precision::Single, Precision::Double] {
            let sizes = PlanSizes::of(&problem);
            let depth = early_depth(&sizes);
            let span = sizes.dims.iter().sum::<usize>() as u64;
            assert_eq!(depth, (EARLY_DEPTH_PER_SPAN * span).min(sizes.cells));
            // Nine times the span below a wavefront per cell.
            let many = PlanSizes {
                cells: 1 << 20,
                ..sizes
            };
            assert_eq!(early_depth(&many), EARLY_DEPTH_PER_SPAN * span);
            let room = FlowCounts::room(&sizes);
            let flows = flows_bytes(&sizes, &room, precision);
            let output = output_bytes(&sizes);
            // Each field diffuses, preconditioned by Jacobi at its step.
            let one = sweep_bytes(&sizes, depth, Diffusing::Jacobi, precision);
            for (fields, cells, observe, named) in [
                (
                    vec![field("ged")],
                    None,
                    None,
                    "the transport of field 'ged' (the build of its flows",
                ),
                (
                    vec![field("ged"), field("other")],
                    None,
                    None,
                    "the transport of the fields 'ged', 'other' (the build of their flows",
                ),
                (
                    vec![field("ged")],
                    Some(&model),
                    None,
                    "the transport of field 'ged' and the cells coupled to field 'ged' (the \
                     build of its flows",
                ),
                (
                    vec![field("ged"), field("other")],
                    Some(&model),
                    None,
                    "the transport of the fields 'ged', 'other' and the cells coupled to field \
                     'ged' (the build of their flows",
                ),
                (
                    vec![field("ged")],
                    Some(&model),
                    Some(observed),
                    "the transport of field 'ged' and the cells coupled to field 'ged' and the \
                     observation of the regions, the MRI and the CT (the build of its flows",
                ),
                (
                    vec![field("ged")],
                    None,
                    Some(observed),
                    "the transport of field 'ged' and the observation of the regions, the MRI \
                     and the CT (the build of its flows",
                ),
            ] {
                let n = fields.len() as u64;
                // The flows and the output's images once, each field's own arrays as many times
                // as there are fields, the cells and the observation once.
                let coupled = cells.map_or(0, |model| cells_bytes(&sizes, model, precision))
                    + observe.map_or(0, |o| observe_bytes(&o));
                let arrays = flows + output + n * (one - flows) + coupled;
                // The arrays hold the transports' own checks, with their flows' and their pools
                // as the run allocates them, for every order of at most the early depth.
                for wavefronts in [1, depth / 2, depth] {
                    let late = flows
                        + output
                        + n * transport_bytes(&sizes, &room, wavefronts, JACOBI, precision)
                        + coupled;
                    assert!(
                        arrays >= late,
                        "{arrays} < {late} at {wavefronts} wavefronts"
                    );
                }
                // The build of the flows with the observation's arrays, which the run makes
                // before the perfusion; the cells make theirs after the build.
                let build = plan_build_bytes(&sizes, &room, precision)
                    + observe.map_or(0, |o| observe_bytes(&o));
                // The greater in the pool's steps, as the pool rounds the sum of its buffers.
                let bound = build.max(arrays).next_multiple_of(POOL_CHUNK);
                let ids: Vec<FieldNeed> = (fields.iter())
                    .map(|f| FieldNeed {
                        id: f.id.as_str(),
                        diffusing: JACOBI,
                    })
                    .collect();
                let fit = |cells, observe: Option<ObserveSizes>, free| {
                    ensure_run_fits(
                        &blood(&sizes, &ids),
                        None,
                        cells,
                        observe.as_ref(),
                        precision,
                        free,
                        free,
                    )
                };
                assert!(fit(cells, observe, bound).is_ok());
                let refused = fit(cells, observe, bound - 1);
                let Err(VoxelError::Memory { part, needed, free }) = refused else {
                    panic!("{refused:?}");
                };
                assert_eq!((needed, free), (bound, bound - 1));
                assert!(part.starts_with(named), "{part}");
                if cells.is_some() {
                    // The cells' bytes count: without them the transports fit in one less.
                    assert!(fit(None, observe, bound - 1).is_ok());
                }
                if observe.is_some() {
                    // The observation's bytes count: without it the rest fits in one less.
                    assert!(fit(cells, None, bound - 1).is_ok());
                }
            }
            // No field: the blood's solve alone, beside the observation.
            let solve = PhaseNeed {
                solve: 5 * POOL_CHUNK + 1,
                ..blood(&sizes, &[])
            };
            let fit = |free| ensure_run_fits(&solve, None, None, None, precision, free, free);
            assert!(fit(6 * POOL_CHUNK).is_ok());
            let refused = fit(6 * POOL_CHUNK - 1);
            let Err(VoxelError::Memory { part, needed, .. }) = refused else {
                panic!("{refused:?}");
            };
            assert_eq!(
                (part.as_str(), needed),
                ("the perfusion solve of the blood", 6 * POOL_CHUNK)
            );
        }
    }

    /// The diffusion of the tests' fields, preconditioned by Jacobi at their steps.
    const JACOBI: Diffusing = Diffusing::Jacobi;

    /// The blood's phase of a problem of `sizes` without beads whose solve takes nothing, its
    /// fields `fields`.
    fn blood<'a>(sizes: &PlanSizes, fields: &'a [FieldNeed<'a>]) -> PhaseNeed<'a> {
        PhaseNeed {
            sizes: *sizes,
            solve: 0,
            fields,
        }
    }

    /// The blood's and the bile's problems of the shipped set 10 trees study at 1000 um with the
    /// bile phase of the defaults (its `k` 1e-3 um^2).
    fn set_10_bile() -> Phases {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/voxels");
        let study = Study::load(dir.join("vessels_10_ged_trees.study.json")).unwrap();
        let scene = Scene::load(&study.scene).unwrap();
        let MeshSource::Voxels(mut spec) = scene.mesh else {
            panic!("not a voxels scene");
        };
        spec.voxel_um = 1000.0;
        let raw = VesselTrees::load(&spec.path).unwrap();
        let bile: Bile = serde_json::from_value(serde_json::json!({ "k": 1e-3 })).unwrap();
        crate::bile::assemble(&spec, &study.perfusion.unwrap(), &bile, &raw).unwrap()
    }

    #[test]
    fn a_bile_study_that_cannot_fit_is_refused_before_the_solve() {
        // Set 10 trees at 1000 um with the bile phase, in either precision, with the observation
        // of four regions, MRI and CT or without. The parts of the run on the device, counted
        // from the pieces of the memory: the blood's solve; the build of the blood's flows; the
        // bile's solve beside the blood's flows and their output; the build of the bile's flows
        // beside the blood's; the steps with both phases' flows and outputs and every field's
        // transport on its phase's; each with the observation's arrays, the well links in the
        // layout the run takes. With the blood's field alone the run fits in the bytes of its
        // largest part and is refused one byte below, the error naming that part: the blood's
        // transport at this grid (the solves within 64 bytes per voxel), with the bile phase and
        // without it. A bile's solve larger than every other part is the one named, beside the
        // blood's flows, and the blood's phase alone fits one byte below its need. With the
        // bile's field too the builds and the steps are the largest at this grid: refused one
        // byte below, the error naming the transport of the fields of both phases. On a pool of
        // TEST_THREADS threads (.config/nextest.toml).
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(TEST_THREADS)
            .build()
            .unwrap();
        pool.install(bile_study_refused);
    }

    /// The threads of [`a_bile_study_that_cannot_fit_is_refused_before_the_solve`]'s pool.
    const TEST_THREADS: usize = 2;

    /// The step of [`a_bile_study_that_cannot_fit_is_refused_before_the_solve`] in s, at which
    /// its fields' diffusion at 1000 um takes Jacobi.
    const DT: f64 = 1.0;

    /// The body of [`a_bile_study_that_cannot_fit_is_refused_before_the_solve`], on its pool.
    fn bile_study_refused() {
        let phases = set_10_bile();
        let (blood_problem, bile_problem) = (&phases.blood, &phases.bile);
        let field = |id: &str, phase: &str| -> FieldSpec {
            serde_json::from_value(serde_json::json!({
                "id": id, "phase": phase, "diffusion": 300.0, "advection": true
            }))
            .unwrap()
        };
        let (ged, ged_bile) = (field("ged", "blood"), field("ged_bile", "bile"));
        let (blood, bile) = (PlanSizes::of(blood_problem), PlanSizes::of(bile_problem));
        // Both phases carry the secretion: the blood's sink, the bile's source.
        assert!(blood.source && bile.source);
        let observed = ObserveSizes {
            dims: blood.dims,
            phases: [
                LumenSizes {
                    lumen_voxels: 400,
                    groups: 30,
                    pieces: 120,
                    outside: 5,
                    fields: 1,
                },
                LumenSizes {
                    lumen_voxels: 40,
                    groups: 3,
                    pieces: 12,
                    outside: 1,
                    fields: 1,
                },
            ],
            regions: 5,
            quantities: 8,
            beads: false,
        };
        for precision in [Precision::Single, Precision::Double] {
            // The flows of a phase with its well links read from their compact table where
            // `table` and it holds them, else found walking the bins.
            let room = |sizes: &PlanSizes, table: bool| FlowCounts::room_with(sizes, table);
            let held = |sizes: &PlanSizes, table: bool| {
                flows_bytes(sizes, &room(sizes, table), precision) + output_bytes(sizes)
            };
            let transport = |sizes: &PlanSizes, table: bool| {
                let depth = early_depth(sizes);
                transport_bytes(sizes, &room(sizes, table), depth, JACOBI, precision)
            };
            let build = |sizes: &PlanSizes, table: bool| {
                plan_build_bytes(sizes, &room(sizes, table), precision)
            };
            let (blood_solve, bile_solve) = (
                solve_bytes(blood_problem, false, precision).unwrap(),
                solve_bytes(bile_problem, false, precision).unwrap(),
            );
            for observe in [None, Some(observed)] {
                let o = observe.map_or(0, |o| observe_bytes(&o));
                let pool = |bytes: u64| (bytes + o).next_multiple_of(POOL_CHUNK);
                // The way to the well links the run takes where its free memory is the card's and
                // all of it needed: the bins, the table leaving no tenth of the card free
                // (`ensure_run_fits`).
                let layout = |need: &dyn Fn(bool) -> u64| need(false);
                // The blood's field alone: its flows are held through the bile's solve, the part
                // of the largest need.
                let solves = |table| [blood_solve, held(&blood, table) + bile_solve];
                let steps = |table| held(&blood, table) + transport(&blood, table);
                let transport_need = |table| pool(build(&blood, table).max(steps(table)));
                let need = layout(&|table| {
                    pool(*solves(table).iter().max().unwrap()).max(transport_need(table))
                });
                let table = false;
                // The run names the largest part by its bytes before the pool's steps, the first
                // of equal ones: at this grid the blood's transport, above the bile's solve
                // beside the blood's flows (the synthetic larger solve below names that one).
                let solve = *solves(table).iter().max().unwrap();
                let transport_bytes = build(&blood, table).max(steps(table));
                assert!(
                    solve < transport_bytes,
                    "{precision:?}: the solves' {solve}, the transport's {transport_bytes}"
                );
                assert!(need > pool(blood_solve), "{precision:?}");
                // A bile's solve larger than every other part is the one named, beside the
                // blood's flows.
                let larger = PhaseNeed {
                    sizes: bile,
                    solve: 64 * POOL_CHUNK,
                    fields: &[],
                };
                let blood_need = PhaseNeed {
                    sizes: blood,
                    solve: blood_solve,
                    fields: &[FieldNeed {
                        id: "ged",
                        diffusing: JACOBI,
                    }],
                };
                let refused = ensure_run_fits(
                    &blood_need,
                    Some(&larger),
                    None,
                    observe.as_ref(),
                    precision,
                    0,
                    0,
                );
                let Err(VoxelError::Memory {
                    part,
                    needed: larger_need,
                    ..
                }) = refused
                else {
                    panic!("{precision:?}: {refused:?}");
                };
                let observing = observe.map_or(
                    "",
                    |_| " and the observation of the regions, the MRI and the CT",
                );
                assert_eq!(
                    part,
                    format!(
                        "the perfusion solve of the bile beside the blood's transport \
                         flows{observing}"
                    )
                );
                // Without the bile phase the blood's fits one byte below that solve's need.
                let free = larger_need - 1;
                let blood_alone = ensure_run_fits(
                    &blood_need,
                    None,
                    None,
                    observe.as_ref(),
                    precision,
                    free,
                    0,
                );
                assert!(blood_alone.is_ok(), "{precision:?}: {blood_alone:?}");
                let fields = [ged.clone()];
                let fit = |bile, free| {
                    ensure_fields_fit(
                        blood_problem,
                        bile,
                        &fields,
                        None,
                        observe,
                        (precision, DT),
                        [free, free],
                    )
                };
                assert!(fit(Some(bile_problem), need).is_ok());
                let refused = fit(Some(bile_problem), need - 1);
                let Err(VoxelError::Memory { part, needed, free }) = refused else {
                    panic!("{precision:?}: {refused:?}");
                };
                assert_eq!((needed, free), (need, need - 1));
                let transport_part = format!(
                    "the transport of field 'ged' of the blood{observing} (the build of its flows \
                     and its arrays, before the depth of its sweep is known)"
                );
                assert_eq!(part, transport_part, "{precision:?}");
                // The blood's transport is the largest part without the bile phase too, named
                // without its phase.
                let refused = fit(None, need - 1);
                let Err(VoxelError::Memory { part, needed, .. }) = refused else {
                    panic!("{precision:?}: {refused:?}");
                };
                let alone = transport_part.replace(" of the blood", "");
                assert_eq!((part, needed), (alone, need), "{precision:?}");

                // Both fields: the bile's flows held with the blood's through the steps, built
                // beside them. At 1000 um the builds and the steps are the largest part, named
                // as the transport of both phases' fields.
                let fields = [ged.clone(), ged_bile.clone()];
                let both = |table| {
                    let steps = steps(table) + held(&bile, table) + transport(&bile, table);
                    let beside = held(&blood, table) + build(&bile, table);
                    pool(build(&blood, table).max(beside).max(steps))
                };
                let need = layout(&both);
                let solves = layout(&|table| pool(*solves(table).iter().max().unwrap()));
                assert!(
                    need > solves,
                    "{precision:?}: the transport's {need}, the solves' {solves}"
                );
                let fit = |free| {
                    let bile = Some(bile_problem);
                    ensure_fields_fit(
                        blood_problem,
                        bile,
                        &fields,
                        None,
                        observe,
                        (precision, DT),
                        [free, free],
                    )
                };
                assert!(fit(need).is_ok());
                let refused = fit(need - 1);
                let Err(VoxelError::Memory { part, needed, .. }) = refused else {
                    panic!("{precision:?}: {refused:?}");
                };
                assert_eq!(needed, need, "{part}");
                assert_eq!(
                    part,
                    format!(
                        "the transport of field 'ged' of the blood and field 'ged_bile' of the \
                         bile{observing} (the build of their flows and their arrays, before the \
                         depth of their sweeps is known)"
                    ),
                    "{precision:?}"
                );
            }
        }
    }

    #[test]
    fn the_early_check_counts_the_observation_beside_the_build_of_the_flows() {
        // A grid of 2^24 voxels with few cells and a field that does not diffuse (whose arrays are
        // per cell alone), whose build of the flows (its voxels' order and pressures) outweighs the
        // arrays the run holds after it: the observation, which the run makes before the perfusion
        // and holds through the build, counts with the build, so the transport fits in exactly the
        // build's bytes and the observation's, not in one less; without an observation in the
        // build's alone.
        let (problem, _) = block();
        let sizes = PlanSizes {
            voxels: 1 << 24,
            dims: [256, 256, 256],
            cells: 1 << 16,
            ..PlanSizes::of(&problem)
        };
        let observed = ObserveSizes {
            dims: sizes.dims,
            phases: [
                LumenSizes {
                    lumen_voxels: 1 << 20,
                    groups: 1 << 16,
                    pieces: 1 << 16,
                    outside: 5,
                    fields: 1,
                },
                LumenSizes::default(),
            ],
            regions: 5,
            quantities: 8,
            beads: false,
        };
        for precision in [Precision::Single, Precision::Double] {
            let build = plan_build_bytes(&sizes, &FlowCounts::room(&sizes), precision);
            // At least the pool's step, which the driver takes for the observation at the least.
            let observe = observe_bytes(&observed);
            assert!(observe >= POOL_CHUNK, "{observe}");
            let fit = |observed: Option<&ObserveSizes>, free: u64| {
                ensure_run_fits(
                    &blood(
                        &sizes,
                        &[FieldNeed {
                            id: "ged",
                            diffusing: Diffusing::No,
                        }],
                    ),
                    None,
                    None,
                    observed,
                    precision,
                    free,
                    free,
                )
            };
            // Their sum in the pool's steps.
            let pool = |bytes: u64| bytes.next_multiple_of(POOL_CHUNK);
            for (observed, bound) in [
                (Some(&observed), pool(build + observe)),
                (None, pool(build)),
            ] {
                assert!(fit(observed, bound).is_ok());
                let refused = fit(observed, bound - 1);
                let Err(VoxelError::Memory { needed, free, .. }) = refused else {
                    panic!("{refused:?}");
                };
                assert_eq!((needed, free), (bound, bound - 1));
            }
        }
    }

    #[test]
    fn the_early_check_counts_the_diffusing_fields_values_per_voxel_on_a_sparse_grid() {
        // The sparse grid of the test above (2^24 voxels, 2^16 cells) with three fields (as the
        // SPT model's two and a third) that diffuse by Jacobi: each field's two buffers of values
        // hold a value per voxel rather than per cell, and its diffusion's vectors one per voxel,
        // so the arrays the run holds through the steps, the observation beside them, outweigh
        // the build of the flows, which sets the need where the fields do not diffuse. Each
        // transport's bytes grow by at least the two buffers' values of the voxels without a
        // cell, and the run fits in exactly its need, not in one less.
        let (problem, _) = block();
        let sizes = PlanSizes {
            voxels: 1 << 24,
            dims: [256, 256, 256],
            cells: 1 << 16,
            ..PlanSizes::of(&problem)
        };
        let observed = ObserveSizes {
            dims: sizes.dims,
            phases: [LumenSizes::default(), LumenSizes::default()],
            regions: 1,
            quantities: 2,
            beads: false,
        };
        let room = FlowCounts::room(&sizes);
        for precision in [Precision::Single, Precision::Double] {
            let real = match precision {
                Precision::Single => 4,
                Precision::Double => 8,
            };
            let transport = |diffusing| transport_bytes(&sizes, &room, 1, diffusing, precision);
            let per_voxel = 2 * (sizes.voxels - sizes.cells) * real;
            assert!(
                transport(Diffusing::Jacobi) >= transport(Diffusing::No) + per_voxel,
                "{precision:?}: {} against {}",
                transport(Diffusing::Jacobi),
                transport(Diffusing::No)
            );
            let need = |diffusing| {
                let fields = ["S", "P", "Q"].map(|id| FieldNeed { id, diffusing });
                let fit = |free| {
                    ensure_run_fits(
                        &blood(&sizes, &fields),
                        None,
                        None,
                        Some(&observed),
                        precision,
                        free,
                        free,
                    )
                };
                let Err(VoxelError::Memory { needed, .. }) = fit(0) else {
                    panic!("{precision:?}: {diffusing:?} fits in no memory");
                };
                assert!(fit(needed).is_ok(), "{precision:?}: {diffusing:?}");
                assert!(fit(needed - 1).is_err(), "{precision:?}: {diffusing:?}");
                needed
            };
            let build = plan_build_bytes(&sizes, &room, precision)
                .saturating_add(observe_bytes(&observed))
                .next_multiple_of(POOL_CHUNK);
            assert_eq!(need(Diffusing::No), build, "{precision:?}");
            let diffusing = need(Diffusing::Jacobi);
            let transports = 3 * transport(Diffusing::Jacobi);
            assert!(
                diffusing > build && diffusing >= transports,
                "{precision:?}: {diffusing} against the build's {build} and the transports' \
                 {transports}"
            );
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
