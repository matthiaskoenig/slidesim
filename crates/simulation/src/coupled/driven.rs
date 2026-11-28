//! The driven coupling of the cells to their blood: the linked species of the cell model are
//! driven species (sbmlsim-core), the fields own the blood, and the transport carries what the
//! cells exchange, corrected exactly.
//!
//! Per split step `[t0, t1]` of length `h` (see `docs/methods/cells.md`, "Driven coupling"):
//!
//! 1. the cells and the linked fields are kept ([`CellSolver::checkpoint`],
//!    [`Problem::checkpoint`], taken right after the correction of the step before, where the
//!    time integration of the fields starts afresh, so that a repeat is exact);
//! 2. each linked field steps to `t1` with the exchange of the cells as element terms
//!    ([`Problem::set_element_terms`]): per cell `i` the implicit sink `-kappa_i u` with the
//!    clearance coefficient `kappa_i` (1/s) and the explicit source `f_i` (an amount rate), of
//!    the pass before (of the split step before in the first pass, zero in the first split step);
//! 3. the cells advance driven along a linear path of the blood ([`CellSolver::advance_driven`]).
//!    Where the pass has a sink, the path has the mean of the field over the element and the
//!    step as the transport integrated it, `mbar_i = (f_i h - Etilde_i) / (kappa_i V_i h)`
//!    (`Etilde_i` the amount the transport carried, [`Problem::carried`], which integrates the
//!    element as [`Exchange::means`] averages it), and ends at the mean at `t1`, `m1` (it starts at
//!    `2 mbar_i - m1`; where that is negative, it runs from 0 to `2 mbar_i`): the cells see the
//!    blood the transport had, so that at the fixed point their exchange is what the transport
//!    carried, also for steps long against the time in which the flow refills an element.
//!    Elsewhere (a release, or nothing) the path runs from the mean at `t0` to the mean at `t1`;
//!    a release carries `f_i h` whatever the path. The exchange of the cells `E_i` (model amounts
//!    times `V_i / Vb_i`) gives the coefficients of the next pass ([`coefficients`]): with the
//!    exchange linear in the blood, `E_i = a_i - b_i m` (`b_i` from the secant through two
//!    passes, kept from pass to pass and step to step), the clearance `b_i / (h V_i)` and the
//!    release `a_i / h` together; else (no `b_i` yet, or `a_i < 0`) the chord, `kappa_i = -E_i /
//!    (h V_i cbar_i)` for an uptake (`cbar_i` the mean of the path), `f_i = E_i / h` for a
//!    release;
//! 4. the coefficients are at their fixed point when
//!    `|E_i - P_i| <= ACCEPT_TOL max(|E_i|, G_i) + a_i` for every cell and linked species, `P_i =
//!    (f_i - kappa_i V_i cbar_i) h` the exchange the coefficients of the pass give along its path,
//!    `G_i` the amount the element holds at `t1` and `a_i = atol V_i / Vb_i` what the cells resolve
//!    of an amount (their absolute tolerance). The step is accepted at the fixed point, or after
//!    [`MAX_PASSES`] passes without it, unless giving the remainder back would take more than
//!    the element holds (`Etilde_i - E_i > G_i + a_i`): then the passes go on, up to
//!    [`SAFE_PASSES`], until it would not; if it still would, the safe pass nearest to the fixed
//!    point is repeated (with the coefficients it used, which give it again exactly) and
//!    accepted, and if no pass was safe, the fields and the cells go back to `t0` and the split
//!    step is halved (on every process alike), down to `time.dt`, where such a step is an error
//!    naming the element, the species and the time;
//! 5. the remainder `E_i - Etilde_i` goes into the field at `t1` ([`Exchange::give_back`]): mass
//!    stays exact, and the remainder is the coupling error of the step.
//!
//! The drive is the mean of the field, which the transport keeps non-negative; it and the time
//! mean are clamped at zero as a last guard, counted ([`Driven::clamped`]), which never fires.
//! At an output the cells show the blood as the field has it, the mean over their element after
//! the remainder ([`Driven::blood`]).
//!
//! [`ACCEPT_TOL`], [`MAX_PASSES`] and [`SAFE_PASSES`] are internal constants, not settings of a
//! study; tests and benchmarks set others with [`set_limits`].

use anyhow::{Context, Result, anyhow};
use cells::CellSolver;
use contracts::{CellsSpec, Study};
use pde::{Checkpoint, Exchange, Problem};
use petsc::Comm;
use petsc::sys::PetscInt;

use super::{CELLS, Coupled, Scheme, step_to};
use crate::OnEveryProcess;
use crate::phases::Phases;
use crate::summary::Passes;

/// The relative change of the exchange of a cell between the coefficients of a pass and the
/// ones it finds, relative to the larger of the exchange and the amount the element holds,
/// within which the coefficients are at their fixed point (see the module documentation and
/// `docs/methods/cells.md`).
pub(crate) const ACCEPT_TOL: f64 = 1e-3;

/// The most passes of a split step: one without its fixed point by then is accepted with its
/// remainder.
pub(crate) const MAX_PASSES: usize = 3;

/// The most passes of a split step whose remainder would take more than an element holds after
/// [`MAX_PASSES`] passes: the passes go on (the coefficients towards their
/// fixed point, the remainder down) until it is safe, and the step is halved only after these.
pub(crate) const SAFE_PASSES: usize = 20;

/// Whether each pass advances the cells a second time along the drive raised a little, for the
/// slope of their exchange in the blood (Newton on the coefficients), instead of the secant
/// through two passes ([`coefficients`]).
pub(crate) const NEWTON: bool = false;

/// The rise of the drive of the second advance of [`NEWTON`], relative to the mean of the drive,
/// and its least value (mM).
const RISE: [f64; 2] = [1e-3, 1e-9];

/// The largest remainder an accepted step takes from an element, relative to the amount the
/// element holds at its end: giving back more would take more than the element holds (the
/// positivity safeguard of [`Exchange::give_back`] would bind).
const REMAINDER: f64 = 1.0;

/// The constants of the driven coupling which a test or a benchmark may set instead of
/// [`MAX_PASSES`], [`SAFE_PASSES`] and [`ACCEPT_TOL`] ([`set_limits`]); not settings of a study.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limits {
    pub max_passes: usize,
    pub safe_passes: usize,
    pub accept_tol: f64,
    /// The slope of the exchange of each cell in the blood from a second advance per pass along
    /// the drive raised a little ([`NEWTON`]), instead of the secant through two passes.
    pub newton: bool,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            max_passes: MAX_PASSES,
            safe_passes: SAFE_PASSES,
            accept_tol: ACCEPT_TOL,
            newton: NEWTON,
        }
    }
}

/// The limits set by [`set_limits`], `None` for the constants.
static LIMITS: std::sync::Mutex<Option<Limits>> = std::sync::Mutex::new(None);

/// Sets the constants of the driven coupling of the simulations made from now on in this process
/// (`None`: [`MAX_PASSES`], [`SAFE_PASSES`] and [`ACCEPT_TOL`]): for tests and benchmarks, which
/// set the same on every process. Not a setting of a study.
///
/// Panics for a limit which is not positive.
#[doc(hidden)]
pub fn set_limits(limits: Option<Limits>) {
    if let Some(l) = limits {
        assert!(
            l.max_passes > 0 && l.safe_passes > 0 && l.accept_tol > 0.0,
            "positive limits: {l:?}"
        );
    }
    *LIMITS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = limits;
}

/// The limits of the simulations made now.
fn limits() -> Limits {
    LIMITS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .unwrap_or_default()
}

/// The state of the driven coupling: the coefficients of the next pass, the vectors of a pass
/// and the counts of the passes.
pub(super) struct Driven {
    /// The smallest split step, `time.dt` (s).
    dt: f64,
    max_passes: usize,
    /// At least `max_passes`.
    safe_passes: usize,
    accept_tol: f64,
    newton: bool,
    /// The absolute tolerance of the cells.
    atol: f64,
    /// The linked species of the model, in the order of the links.
    species: Vec<String>,
    /// Per linked species and cell: the clearance coefficients (1/s) and the releases
    /// (mM*um^2/s) of the next pass.
    kappa: Vec<Vec<f64>>,
    release: Vec<Vec<f64>>,
    /// Per linked species and cell: the means of the field at the start and at the end of the
    /// step (mM), and the amount the transport carried (mM*um^2).
    means0: Vec<Vec<f64>>,
    means1: Vec<Vec<f64>>,
    carried: Vec<Vec<f64>>,
    /// Per cell and linked species: the paths of the drive and the exchange of the cells (model
    /// amounts, then amounts of the fields).
    path: Vec<[f64; 2]>,
    exchange: Vec<f64>,
    /// Per cell and linked species, of the pass before: the mean of its drive and the exchange
    /// it found, for the secant of the exchange in the blood ([`coefficients`]).
    history: Vec<Option<[f64; 2]>>,
    /// The passes of the split steps (the same on every process).
    pub(super) passes: Passes,
    /// The halvings of a split step (the same on every process).
    pub(super) halvings: u64,
    /// The steps accepted after the most passes without the fixed point (the same on every
    /// process).
    pub(super) unconverged: u64,
    /// The tries of a step which needed passes beyond the most for a safe remainder
    /// ([`SAFE_PASSES`]; the same on every process).
    pub(super) guarded: u64,
    /// The means and the time means of this process clamped at zero for the drive.
    pub(super) clamped: u64,
    /// Per cell and linked species: how much less the cells take up (or more they give) per
    /// mM more blood, per s (mM*um^2/(mM*s)), from the secant of their exchange over two passes;
    /// 0 where none is known yet. Kept from pass to pass and from step to step
    /// ([`coefficients`]).
    slope: Vec<f64>,
    /// Per cell and linked species: the mean of the field over the element after the step
    /// accepted last (its remainder given back), the blood of the cells at an output (mM).
    pub(super) blood: Vec<f64>,
    /// Per cell and linked species, with [`NEWTON`]: the raised drive and the exchange along
    /// it.
    raised: Vec<[f64; 2]>,
    raised_exchange: Vec<f64>,
}

/// The cell and linked species whose remainder takes the most from its element, against the
/// bound: the ratio, and the values there.
#[derive(Debug, Default, Clone, Copy)]
struct Worst {
    ratio: f64,
    /// The index of the cell, of this process.
    cell: usize,
    species: usize,
    exchanged: f64,
    carried: f64,
    held: f64,
}

/// A safe pass of a try: how far it is from the fixed point (relative to the tolerance, the
/// largest over the cells and species) and the coefficients it used, which repeat it exactly.
struct Best {
    distance: f64,
    kappa: Vec<Vec<f64>>,
    release: Vec<Vec<f64>>,
}

/// How a try of a split step ended.
enum Try {
    Accepted { passes: u64 },
    Rejected { passes: u64, worst: Worst },
}

impl Driven {
    /// The driven coupling of `n` cells of this process with the species of `spec`, whose
    /// smallest split step is `dt` (`time.dt`), with the limits of [`set_limits`].
    pub(super) fn new(n: usize, spec: &CellsSpec, dt: f64) -> Driven {
        let Limits {
            max_passes,
            safe_passes,
            accept_tol,
            newton,
        } = limits();
        let safe_passes = safe_passes.max(max_passes);
        let ns = spec.species.len();
        let per_cell = || vec![vec![0.0; n]; ns];
        Driven {
            dt,
            max_passes,
            safe_passes,
            accept_tol,
            newton,
            atol: spec.atol,
            species: spec.species.iter().map(|l| l.species.clone()).collect(),
            kappa: per_cell(),
            release: per_cell(),
            means0: per_cell(),
            means1: per_cell(),
            carried: per_cell(),
            path: vec![[0.0; 2]; n * ns],
            exchange: vec![0.0; n * ns],
            history: vec![None; n * ns],
            passes: Passes::default(),
            halvings: 0,
            unconverged: 0,
            guarded: 0,
            clamped: 0,
            slope: vec![0.0; n * ns],
            blood: vec![0.0; n * ns],
            raised: vec![[0.0; 2]; n * ns],
            raised_exchange: vec![0.0; n * ns],
        }
    }
}

/// The means of the field of `problem` over the cells of `exchange` into `out`, clamped at zero
/// (the count of the values clamped added to `clamped`). Collective.
fn means(exchange: &Exchange, problem: &Problem, out: &mut [f64], clamped: &mut u64) -> Result<()> {
    exchange.means(problem, out)?;
    for m in out.iter_mut() {
        if *m < 0.0 {
            *m = 0.0;
            *clamped += 1;
        }
    }
    Ok(())
}

/// The error of the restore of the cells of this process, on every process: `local` if no
/// process has an error. Collective.
fn agreed(comm: &Comm, local: cells::Result<()>) -> Result<()> {
    let failed = comm.max_int(local.is_err().into())?;
    match local {
        Err(e) => Err(anyhow::Error::new(e).context(CELLS)),
        Ok(()) if failed > 0 => {
            Err(anyhow!("another process cannot restore its cells").context(CELLS))
        }
        Ok(()) => Ok(()),
    }
}

/// The drive of a cell over a step of length `h` whose blood has the means `m0` at its start and
/// `m1` at its end and, where the pass has the clearance `kappa > 0` (and the release `release`)
/// and the transport carried `carried` of an element of the blood volume `v`, the time mean
/// `(release h - carried) / (kappa h v)`: the linear path `[value, slope]` (see the module
/// documentation), never negative. A time mean below zero beyond the rounding of its terms is
/// set to zero and counted in `clamped` (a guard which never fires: the transport keeps the
/// field non-negative).
fn drive(
    [m0, m1]: [f64; 2],
    h: f64,
    [kappa, release]: [f64; 2],
    carried: f64,
    v: f64,
    clamped: &mut u64,
) -> [f64; 2] {
    if kappa > 0.0 && v > 0.0 {
        let mut mbar = (release * h - carried) / (kappa * h * v);
        if mbar < 0.0 {
            let rounding = 1e-12 * (release * h).abs().max(carried.abs()) / (kappa * h * v);
            if mbar < -rounding {
                *clamped += 1;
            }
            mbar = 0.0;
        }
        let start = 2.0 * mbar - m1;
        if start >= 0.0 {
            [start, (m1 - start) / h]
        } else {
            [0.0, 2.0 * mbar / h]
        }
    } else {
        [m0, (m1 - m0) / h]
    }
}

/// The coefficients `[kappa, release]` of the next pass of a cell whose pass drove it at the mean
/// `mean` of the blood and found the exchange `exchanged` over a step of length `h`, of an
/// element of the blood volume `v`, with `floor` the amount the cells resolve; `before` the mean
/// and the exchange of the pass before in the same step, if any, and `slope` the slope of the
/// exchange in the blood of the cell (per s), kept from pass to pass and step to step.
///
/// The exchange is taken as linear in the blood, `E = a - b m` (`b = slope h`): `b` from `fit`
/// (with [`NEWTON`], the difference quotient of a second advance along the drive raised a little)
/// where it is positive, else from the secant through two passes, where their means differ by more
/// than 1e-3 of them and the secant is positive (the cells take up more, or give less, from more
/// blood), else the `b` known from before. With a `b` and `a = E + b m >= 0`, both terms at once:
/// the clearance `b / (h v)` and the release `a / h`, a relaxation of the blood towards `a / b`
/// with the rate of the cells, which the transport makes implicit (so the release a cell gives with
/// blood present comes back as a smaller net release where the blood rises, instead of overshooting
/// it in elements of a small blood volume). Otherwise one term (the chord): a net uptake as the
/// clearance `-E / (h v m)`, a net release as the release `E / h`, nothing within the floor.
fn coefficients(
    before: Option<[f64; 2]>,
    fit: Option<f64>,
    slope: &mut f64,
    [mean, exchanged]: [f64; 2],
    h: f64,
    v: f64,
    floor: f64,
) -> [f64; 2] {
    if let Some(b) = fit {
        if b > 0.0 && b.is_finite() {
            *slope = b / h;
        }
    } else if let Some([m0, e0]) = before {
        let dm = mean - m0;
        if dm.abs() > 1e-3 * mean.abs().max(m0.abs()) {
            let b = -(exchanged - e0) / dm;
            if b > 0.0 && b.is_finite() {
                *slope = b / h;
            }
        }
    }
    if *slope > 0.0 && v > 0.0 {
        let b = *slope * h;
        let a = exchanged + b * mean;
        if a >= 0.0 {
            return [b / (h * v), a / h];
        }
    }
    if exchanged < -floor && mean > 0.0 && v > 0.0 {
        [-exchanged / (h * v * mean), 0.0]
    } else if exchanged > floor {
        [0.0, exchanged / h]
    } else {
        [0.0, 0.0]
    }
}

/// How far `value` is beyond `bound`, relative to it: at most 1 where `value <= bound` (0 for
/// both 0), infinite for a positive `value` over a zero `bound`.
fn beyond(value: f64, bound: f64) -> f64 {
    if bound > 0.0 {
        value / bound
    } else if value <= bound {
        0.0
    } else {
        f64::INFINITY
    }
}

impl Coupled {
    /// One split step of the driven coupling from where the cells and the fields are to `t1`:
    /// tries of the whole step, halved where the remainder would take too much from an element,
    /// until the cells and the fields reach `t1`. Collective.
    ///
    /// Errors: those of the fields and the cells, and a try of a step of `time.dt` (or shorter)
    /// whose remainder takes too much (the error names the element, the species and the time;
    /// on every process).
    pub(super) fn driven_split_step(
        &mut self,
        study: &Study,
        problems: &mut [Problem],
        t1: f64,
        phases: &mut Phases<'_>,
    ) -> Result<()> {
        let mut t = self.t;
        let mut h = t1 - t;
        let mut spent = 0;
        while t < t1 {
            // The rest of the split step in one if it is (up to rounding) no longer than `h`.
            let end = if t1 - t <= h * (1.0 + 1e-12) {
                t1
            } else {
                t + h
            };
            match self.try_step(study, problems, end, phases)? {
                Try::Accepted { passes } => {
                    spent += passes;
                    for (f, (field, problem)) in study.fields.iter().zip(&mut *problems).enumerate()
                    {
                        if !self.links.iter().any(|(linked, _)| *linked == f) {
                            step_to(field, problem, end)?;
                        }
                    }
                    phases.end("transport")?;
                    t = end;
                }
                Try::Rejected { passes, worst } => {
                    spent += passes;
                    let Scheme::Driven(d) = &mut self.scheme else {
                        unreachable!("a split step of the driven coupling");
                    };
                    let dt = d.dt;
                    if end - t <= dt * (1.0 + 1e-9) {
                        return Err(self.unaccepted(study, t, end, worst));
                    }
                    h = (0.5 * (end - t)).max(dt);
                    d.halvings += 1;
                }
            }
        }
        let Scheme::Driven(d) = &mut self.scheme else {
            unreachable!("a split step of the driven coupling");
        };
        d.passes.total += spent;
        d.passes.max = d.passes.max.max(spent);
        Ok(())
    }

    /// The error of a step from `t0` to `t1` whose remainder takes too much, whose worst cell and
    /// species of this process is `worst`, on every process: the worst of every process.
    /// Collective.
    fn unaccepted(&self, study: &Study, t0: f64, t1: f64, worst: Worst) -> anyhow::Error {
        let agree = || -> Result<anyhow::Error> {
            let comm = self.comm.comm();
            let Scheme::Driven(d) = &self.scheme else {
                unreachable!("a split step of the driven coupling");
            };
            let best = comm.max_real(worst.ratio)?;
            let rank = PetscInt::try_from(comm.rank())?;
            let root = comm.max_int(if worst.ratio == best { rank } else { -1 })?;
            let mine = rank == root;
            // The values of the root, on every process.
            let of_root = |x: f64| comm.max_real(if mine { x } else { f64::NEG_INFINITY });
            let element = self.setup.elements.get(worst.cell).copied().unwrap_or(0);
            // Element ids are far below 2^53: exact as floats.
            let element = of_root(element as f64)? as u64;
            let [x, y] = self
                .setup
                .centroids
                .get(worst.cell)
                .copied()
                .unwrap_or([0.0; 2]);
            let (x, y) = (of_root(x)?, of_root(y)?);
            let species = of_root(worst.species as f64)? as usize;
            let (exchanged, carried, held) = (
                of_root(worst.exchanged)?,
                of_root(worst.carried)?,
                of_root(worst.held)?,
            );
            let field = &study.fields[self.links[species].0].id;
            Ok(anyhow!(
                "element {element} at ({x}, {y}) um, species '{}' (field '{field}'), from t = \
                 {t0} s to t = {t1} s at the smallest split step (time.dt = {} s): the cells \
                 exchanged {exchanged} mM*um^2 and the transport carried {carried} mM*um^2, so \
                 that giving the remainder back would take more than the {held} mM*um^2 the \
                 element holds",
                d.species[species],
                d.dt
            ))
        };
        match agree() {
            Ok(e) => e.context(OnEveryProcess("the driven coupling cannot take a step")),
            Err(e) => e.context("the driven coupling cannot take a step"),
        }
    }

    /// Tries the step of the driven coupling from where the cells and the linked fields are to
    /// `t1`: passes until the coefficients reach their fixed point, at most the most passes; then
    /// the remainder is given back and the cells and the linked fields are at `t1`, unless it
    /// would take too much from an element (then both are back where they were). Collective.
    fn try_step(
        &mut self,
        study: &Study,
        problems: &mut [Problem],
        t1: f64,
        phases: &mut Phases<'_>,
    ) -> Result<Try> {
        let Scheme::Driven(d) = &mut self.scheme else {
            unreachable!("a split step of the driven coupling");
        };
        let comm = self.comm.comm();
        let t0 = self.t;
        let h = t1 - t0;
        let n = self.solver.n_cells();
        let ns = self.links.len();
        agreed(&comm, self.solver.checkpoint())?;
        let mut checkpoints: Vec<Checkpoint> = Vec::with_capacity(ns);
        for (s, (field, exchange)) in self.links.iter().enumerate() {
            let problem = &mut problems[*field];
            problem.start_carried();
            checkpoints.push(problem.checkpoint()?);
            means(exchange, problem, &mut d.means0[s], &mut d.clamped)?;
        }
        d.history.fill(None);
        phases.end("exchange")?;
        let volumes = self.links[0].1.volumes();
        let mut pass = 0;
        // The safe pass nearest to the fixed point so far; `redo` while it is repeated.
        let mut best: Option<Best> = None;
        let mut redo = false;
        let (fixed, safe, worst) = loop {
            pass += 1;
            let used = (!redo).then(|| (d.kappa.clone(), d.release.clone()));
            if pass > 1 {
                for ((field, _), checkpoint) in self.links.iter().zip(&checkpoints) {
                    problems[*field].restore(checkpoint)?;
                }
                agreed(&comm, self.solver.restore())?;
                phases.end("exchange")?;
            }
            for (s, (field, exchange)) in self.links.iter().enumerate() {
                let problem = &mut problems[*field];
                problem.set_element_terms(&d.kappa[s], &d.release[s], exchange)?;
                problem
                    .step_to(t1)
                    .map_err(|e| crate::step_error(e, &study.fields[*field].id))?;
                problem.carried(exchange, &mut d.carried[s])?;
            }
            phases.end("transport")?;
            for (s, (field, exchange)) in self.links.iter().enumerate() {
                means(
                    exchange,
                    &problems[*field],
                    &mut d.means1[s],
                    &mut d.clamped,
                )?;
                for i in 0..n {
                    d.path[i * ns + s] = drive(
                        [d.means0[s][i], d.means1[s][i]],
                        h,
                        [d.kappa[s][i], d.release[s][i]],
                        d.carried[s][i],
                        volumes[i],
                        &mut d.clamped,
                    );
                }
            }
            phases.end("exchange")?;
            if d.newton {
                // The exchange along the drive raised a little, then the cells back to t0.
                for (raised, &[value, slope]) in d.raised.iter_mut().zip(&d.path) {
                    let mean = value + 0.5 * slope * h;
                    *raised = [value + (RISE[0] * mean).max(RISE[1]), slope];
                }
                let stats = self
                    .solver
                    .advance_driven(t0, t1, &d.raised, &mut d.raised_exchange)
                    .context(CELLS)?;
                self.work.add(&comm, stats)?;
                agreed(&comm, self.solver.restore())?;
            }
            let stats = self
                .solver
                .advance_driven(t0, t1, &d.path, &mut d.exchange)
                .context(CELLS)?;
            self.work.add(&comm, stats)?;
            phases.end("cells")?;
            // Per cell and species: the exchange in the units of the fields, its distance from
            // the fixed point, the remainder against its bound, and the coefficients of the next
            // pass.
            let (mut distance, mut worst) = (0.0_f64, Worst::default());
            for s in 0..ns {
                for i in 0..n {
                    let k = i * ns + s;
                    let exchanged = d.exchange[k] * self.scale[i];
                    d.exchange[k] = exchanged;
                    let v = volumes[i];
                    // What the cells resolve of an amount: their absolute tolerance.
                    let floor = d.atol * self.scale[i];
                    let held = d.means1[s][i] * v;
                    let carried = d.carried[s][i];
                    let [value, slope] = d.path[k];
                    let mean = value + 0.5 * slope * h;
                    let (kappa, release) = (d.kappa[s][i], d.release[s][i]);
                    let given = (release - kappa * v * mean) * h;
                    let scale = exchanged.abs().max(held);
                    distance = distance.max(beyond(
                        (exchanged - given).abs(),
                        d.accept_tol * scale + floor,
                    ));
                    let ratio = (carried - exchanged) / (REMAINDER * held + floor);
                    if ratio > worst.ratio {
                        worst = Worst {
                            ratio,
                            cell: i,
                            species: s,
                            exchanged,
                            carried,
                            held,
                        };
                    }
                    // With NEWTON: the slope of the exchange in the blood over the step.
                    let fit = d.newton.then(|| {
                        let rise = d.raised[k][0] - value;
                        -(d.raised_exchange[k] * self.scale[i] - exchanged) / rise
                    });
                    [d.kappa[s][i], d.release[s][i]] = coefficients(
                        d.history[k],
                        fit,
                        &mut d.slope[k],
                        [mean, exchanged],
                        h,
                        v,
                        floor,
                    );
                    d.history[k] = Some([mean, exchanged]);
                }
            }
            // On every process alike.
            let distance = comm.max_real(distance)?;
            let fixed = distance <= 1.0;
            let safe = comm.max_real(worst.ratio)? <= 1.0;
            if redo {
                break (fixed, safe, worst);
            }
            if let Some((kappa, release)) = used
                && safe
                && best.as_ref().is_none_or(|b| distance < b.distance)
            {
                best = Some(Best {
                    distance,
                    kappa,
                    release,
                });
            }
            // After the most passes: accepted with a remainder the element can give, else more
            // passes up to the most for a safe remainder; after those, the safe pass nearest to
            // the fixed point repeated (the last pass need not be safe where the passes do not
            // contract), else the step is halved.
            if fixed || (pass >= d.max_passes && (safe || pass >= d.safe_passes)) {
                if !safe && let Some(b) = best.take() {
                    d.kappa = b.kappa;
                    d.release = b.release;
                    redo = true;
                    continue;
                }
                break (fixed, safe, worst);
            }
        };
        let passes = pass as u64;
        if pass > d.max_passes {
            d.guarded += 1;
        }
        if !safe {
            // Back to t0 for a shorter try.
            for ((field, _), checkpoint) in self.links.iter().zip(&checkpoints) {
                problems[*field].restore(checkpoint)?;
            }
            agreed(&comm, self.solver.restore())?;
            phases.end("exchange")?;
            return Ok(Try::Rejected { passes, worst });
        }
        if !fixed {
            d.unconverged += 1;
        }
        // The remainder into the fields at t1, exactly.
        for (s, (field, exchange)) in self.links.iter().enumerate() {
            let delta: Vec<f64> = (0..n)
                .map(|i| (d.exchange[i * ns + s] - d.carried[s][i]) / volumes[i])
                .collect();
            exchange.give_back(&mut problems[*field], &delta)?;
            let local: f64 = (0..n).map(|i| d.exchange[i * ns + s]).sum();
            self.exchanged[s] += comm.sum_real(local)?;
            // The blood of the cells at t1: the field with the remainder.
            exchange.means(&problems[*field], &mut d.means1[s])?;
            for i in 0..n {
                d.blood[i * ns + s] = d.means1[s][i];
            }
        }
        self.t = t1;
        phases.end("exchange")?;
        Ok(Try::Accepted { passes })
    }
}
