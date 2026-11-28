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
//!    ([`Problem::set_element_terms`]): per cell `i` a net uptake as the implicit sink
//!    `-kappa_i u` with the clearance coefficient `kappa_i` (1/s), a net release as the explicit
//!    source `f_i` (an amount rate), of the pass before (of the split step before in the first
//!    pass, zero in the first split step);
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
//!    times `V_i / Vb_i`) gives the coefficients of the next pass: `kappa_i = -E_i / (h V_i
//!    cbar_i)` for an uptake (`cbar_i` the mean of the path), `f_i = E_i / h` for a release; where
//!    the exchange changed its sign since the pass before, both terms from the secant of the
//!    exchange in the blood through both passes ([`coefficients`]);
//! 4. the coefficients are at their fixed point when
//!    `|E_i - P_i| <= ACCEPT_TOL max(|E_i|, G_i) + a_i` for every cell and linked species, `P_i =
//!    (f_i - kappa_i V_i cbar_i) h` the exchange the coefficients of the pass give along its path,
//!    `G_i` the amount the element holds at `t1` and `a_i = atol V_i / Vb_i` what the cells resolve
//!    of an amount (their absolute tolerance). The step is accepted at the fixed point, or after
//!    [`MAX_PASSES`] passes without it, unless giving the remainder back would take more than
//!    half of what an element holds (`Etilde_i - E_i > G_i / 2 + a_i`): then the passes go on, up
//!    to [`SAFE_PASSES`], until the remainder is safe; if it is not by then, the fields and the
//!    cells go back to `t0` and the split step is halved (on every process alike), down to
//!    `time.dt`, where such a step is an error naming the element, the species and the time;
//! 5. the remainder `E_i - Etilde_i` goes into the field at `t1` ([`Exchange::give_back`]): mass
//!    stays exact, and the remainder is the coupling error of the step.
//!
//! The drive is the mean of the field, which the transport keeps non-negative; it is clamped at
//! zero as a last guard, counted ([`Driven::clamped`]), which never fires.
//!
//! [`ACCEPT_TOL`], [`MAX_PASSES`] and [`SAFE_PASSES`] are internal constants, not settings of a
//! study; tests and benchmarks set others with the environment variables [`ACCEPT_TOL_VARIABLE`],
//! [`MAX_PASSES_VARIABLE`] and [`SAFE_PASSES_VARIABLE`].

use anyhow::{Context, Result, anyhow, bail};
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

/// The most passes of a split step whose remainder would take more than [`REMAINDER`] of what
/// an element holds after [`MAX_PASSES`] passes: the passes go on (the coefficients towards their
/// fixed point, the remainder down) until it is safe, and the step is halved only after these.
pub(crate) const SAFE_PASSES: usize = 20;

/// The largest remainder an accepted step takes from an element, relative to the amount the
/// element holds at its end: the correction stays well within what the element holds, so that
/// the positivity safeguard of [`Exchange::give_back`] does not bind.
const REMAINDER: f64 = 0.5;

/// The environment variable which sets the most passes of a split step instead of
/// [`MAX_PASSES`]: for tests and benchmarks, not a setting of a study.
pub(crate) const MAX_PASSES_VARIABLE: &str = "SLIDESIM_DRIVEN_MAX_PASSES";

/// The environment variable which sets the most passes for a safe remainder instead of
/// [`SAFE_PASSES`]: for tests and benchmarks, not a setting of a study.
pub(crate) const SAFE_PASSES_VARIABLE: &str = "SLIDESIM_DRIVEN_SAFE_PASSES";

/// The environment variable which sets the tolerance of the fixed point instead of
/// [`ACCEPT_TOL`]: for tests and benchmarks, not a setting of a study.
pub(crate) const ACCEPT_TOL_VARIABLE: &str = "SLIDESIM_DRIVEN_ACCEPT_TOL";

/// The state of the driven coupling: the coefficients of the next pass, the vectors of a pass
/// and the counts of the passes.
pub(super) struct Driven {
    /// The smallest split step, `time.dt` (s).
    dt: f64,
    max_passes: usize,
    /// At least `max_passes`.
    safe_passes: usize,
    accept_tol: f64,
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
    /// The means of this process clamped at zero for the drive.
    pub(super) clamped: u64,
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

/// How a try of a split step ended.
enum Try {
    Accepted { passes: u64 },
    Rejected { passes: u64, worst: Worst },
}

/// The value of the environment variable `name` parsed, `default` without it, the same on every
/// process (that of process 0). Collective.
fn overridden<T: std::str::FromStr + Copy>(
    comm: &Comm,
    name: &str,
    default: T,
    valid: impl Fn(T) -> bool,
    to_f64: impl Fn(T) -> f64,
    from_f64: impl Fn(f64) -> T,
) -> Result<T> {
    let value = match std::env::var(name) {
        Ok(text) => match text.parse::<T>() {
            Ok(v) if valid(v) => v,
            _ => bail!("{name} is '{text}', not a valid value"),
        },
        Err(_) => default,
    };
    let root = if comm.rank() == 0 {
        to_f64(value)
    } else {
        f64::NEG_INFINITY
    };
    Ok(from_f64(comm.max_real(root)?))
}

impl Driven {
    /// The driven coupling of `n` cells of this process with the species of `spec`, whose
    /// smallest split step is `dt` (`time.dt`). Collective.
    ///
    /// Errors: a value of [`MAX_PASSES_VARIABLE`] or [`SAFE_PASSES_VARIABLE`] which is no
    /// positive integer, or of [`ACCEPT_TOL_VARIABLE`] which is no positive number.
    pub(super) fn new(comm: &Comm, n: usize, spec: &CellsSpec, dt: f64) -> Result<Driven> {
        let max_passes = overridden(
            comm,
            MAX_PASSES_VARIABLE,
            MAX_PASSES,
            |p| p > 0,
            |p| p as f64,
            |x| x as usize,
        )?;
        let safe_passes = overridden(
            comm,
            SAFE_PASSES_VARIABLE,
            SAFE_PASSES,
            |p| p > 0,
            |p| p as f64,
            |x| x as usize,
        )?
        .max(max_passes);
        let accept_tol = overridden(
            comm,
            ACCEPT_TOL_VARIABLE,
            ACCEPT_TOL,
            |t: f64| t.is_finite() && t > 0.0,
            |t| t,
            |x| x,
        )?;
        let ns = spec.species.len();
        let per_cell = || vec![vec![0.0; n]; ns];
        Ok(Driven {
            dt,
            max_passes,
            safe_passes,
            accept_tol,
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
            clamped: 0,
        })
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
/// documentation), never negative.
fn drive(m0: f64, m1: f64, h: f64, [kappa, release]: [f64; 2], carried: f64, v: f64) -> [f64; 2] {
    if kappa > 0.0 && v > 0.0 {
        let mbar = ((release * h - carried) / (kappa * h * v)).max(0.0);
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
/// and the exchange of the pass before, if any.
///
/// Where the exchange changed its sign since the pass before (a species the cells take up and give
/// back, such as an exported product which the blood pushes back, whose plain coefficients
/// alternate between a release and a clearance from pass to pass), it is taken as linear in the
/// blood, `E = a - b m` (the secant through both passes): where it takes up more from more blood
/// (`b > 0`) and gives without blood (`a >= 0`), both terms at once, the clearance `b / (h v)` and
/// the release `a / h`, so that the transport finds the blood at which the exchange of the cells
/// and its own agree. Otherwise one term: a net uptake as the clearance `-E / (h v m)`, a net
/// release as the release `E / h`, nothing within the floor.
fn coefficients(
    before: Option<[f64; 2]>,
    mean: f64,
    exchanged: f64,
    h: f64,
    v: f64,
    floor: f64,
) -> [f64; 2] {
    if let Some([m0, e0]) = before {
        let dm = mean - m0;
        // Only where the exchange changed its sign: a species taken up and given back.
        if e0 * exchanged < 0.0 && dm.abs() > 1e-9 * mean.abs().max(m0.abs()) && v > 0.0 {
            let b = -(exchanged - e0) / dm;
            let a = exchanged + b * mean;
            if b > 0.0 && a >= 0.0 && b.is_finite() {
                return [b / (h * v), a / h];
            }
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
                 that giving the remainder back would take more than {REMAINDER} of the {held} \
                 mM*um^2 the element holds",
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
        self.solver.checkpoint().context(CELLS)?;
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
        let (fixed, worst) = loop {
            pass += 1;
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
                    .with_context(|| format!("field '{}'", study.fields[*field].id))?;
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
                        d.means0[s][i],
                        d.means1[s][i],
                        h,
                        [d.kappa[s][i], d.release[s][i]],
                        d.carried[s][i],
                        volumes[i],
                    );
                }
            }
            phases.end("exchange")?;
            let stats = self
                .solver
                .advance_driven(t0, t1, &d.path, &mut d.exchange)
                .context(CELLS)?;
            self.work.add(&comm, stats)?;
            phases.end("cells")?;
            // Per cell and species: the exchange in the units of the fields, its distance from
            // the fixed point, the remainder against its bound, and the coefficients of the next
            // pass.
            let (mut fixed, mut worst) = (true, Worst::default());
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
                    fixed &= (exchanged - given).abs() <= d.accept_tol * scale + floor;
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
                    [d.kappa[s][i], d.release[s][i]] =
                        coefficients(d.history[k], mean, exchanged, h, v, floor);
                    d.history[k] = Some([mean, exchanged]);
                }
            }
            // On every process alike.
            let fixed = comm.max_int((!fixed).into())? == 0;
            // After the most passes: accepted with a remainder the element can give, else more
            // passes up to the most for a safe remainder.
            let safe = comm.max_real(worst.ratio)? <= 1.0;
            if fixed || (pass >= d.max_passes && (safe || pass >= d.safe_passes)) {
                break (fixed, worst);
            }
        };
        let passes = pass as u64;
        if comm.max_real(worst.ratio)? > 1.0 {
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
        }
        self.t = t1;
        phases.end("exchange")?;
        Ok(Try::Accepted { passes })
    }
}
