//! The integral over time of the solution of a [`crate::Problem`] by the weights of its BDF
//! steps: [`Integral`], for the mass balance over an interval
//! ([`crate::Problem::interval_balance`]).

use petsc::Vector;

use crate::{PdeError, Result};

/// The shift of a stage which [`Integral`] computes, relative to the shift PETSc's `TSBDF` took,
/// beyond which the integral does not follow the steps (rounding of the times aside).
const SHIFT_MATCH: f64 = 1e-8;

/// The integral over time of the solution `c`, the limited antidiffusive fluxes `g`, the source
/// `f` and the rates of the element terms of a problem, by the weights of its BDF steps, so that
/// the mass balance of the steps adds up exactly; and the amounts the positivity of the solution
/// added between steps.
///
/// A stage of `TSBDF` at time `t_0` solves its equations with the derivative of the polynomial
/// through its solution `c_0` and those of the history points `t_1` (and `t_2`):
/// `c_t = a_0 c_0 + a_1 c_1 + a_2 c_2` (`a_2 = 0` for the first order), the Lagrange weights of the
/// derivative at `t_0`, whose sum is zero. The mass balance holds at the stage for any linear
/// functional `T` of the terms (the storage, the sources, the inflows): `T(c_t) = sum` of the
/// other terms at `c_0`. Hence, with `X` an integral of the terms which satisfies
/// `a_0 (X_0 - X_1) + a_2 (X_2 - X_1) = x_0` at every stage, for `x_0` the terms at the stage,
/// the integral of the storage is exactly the change of the amount, and the integrals of the
/// terms add up as the terms do. `X` is affine in `x`, so this integrates the vectors the terms are
/// linear in: the solution, the fluxes of algebraic flux correction (which depend on the solution
/// nonlinearly, and enter the terms linearly) and the source (in case it changes between steps)
/// at the stages,
/// `X_0 = X_1 + (x_0 - a_2 (X_2 - X_1)) / a_0`, from the integrals at the history points. Of a
/// function linear in time it is its exact integral.
///
/// The history follows `TSBDF` of order 2: a step from `t_s` to `t_0` takes the points `t_s` and
/// the start of the step before; the first step after a restart (the first step, and after every
/// change of the solution, [`Integral::restart`]) solves a half step of the first order from
/// `t_s` first, then the step with the points `t_s` and the half step. A stage which an adaptive
/// step control rejects is followed by a stage of the same step at an earlier time, which
/// replaces it and every stage after it.
///
/// The order of a step is the stepper's and not the history's: under `-ts_bdf_order 1` the
/// history still holds two points while every step takes `a_2 = 0`. A stage therefore takes the
/// weights whose `a_0` is the shift the step reports, of the two history points or of one, and
/// is broken only when neither is the shift: [`Integral::check`] says why. A step which took no
/// Jacobian reports no shift and is left to the history, unchecked.
///
/// The amounts added between steps where values within the tolerance of the solves below zero
/// are set to zero ([`Integral::add_positivity`]) change the solution of a history point after
/// its stage, which the steps after it see; the integral of the positivity adds the amount at the
/// current point and follows the recurrence with no term at the stages, so that it is what the
/// changes add to the amount through the steps.
///
/// The source changes between steps only ([`Integral::source_changes`]). The integral of the
/// source at each point is `b + s f + r g`: `f` the source the steps apply, `b` and `g` vectors
/// fixed at its last change (the integrals at the history points then), `s` and `r` numbers of
/// the point. The recurrence keeps this form, so a stage integrates the source by updating two
/// numbers (a constant source adds `f` times the length of the step, the history aside), and the
/// vectors of the solution of points which are no longer needed are used again: a stage
/// allocates nothing.
#[derive(Debug)]
pub(crate) struct Integral {
    /// The history points of the next step, oldest first: the last is the current time.
    history: Vec<Node>,
    /// The stages of the current step solved so far, in order.
    stages: Vec<Node>,
    /// Whether the current step is the first after a restart.
    restart: bool,
    /// Why the integral does not follow the steps, if it does not.
    broken: Option<String>,
    /// `b` and `g` of the integrals of the source, at the quadrature points.
    base: Vec<f64>,
    rest: Vec<f64>,
    /// The vectors of points no longer needed, for the next stages.
    spare: Vec<Spare>,
}

/// The vectors of a point no longer needed.
#[derive(Debug)]
struct Spare {
    c: Vector,
    g: Vector,
    terms: Vec<f64>,
}

/// The integral at a time.
#[derive(Debug)]
pub(crate) struct Node {
    /// s.
    pub(crate) t: f64,
    /// Of the solution: a global vector (without the essential dofs).
    pub(crate) c: Vector,
    /// Of the limited antidiffusive fluxes: this process's share, the entries of a local vector.
    pub(crate) g: Vector,
    /// Of the source: `s` and `r` of `b + s f + r g` (see [`Integral`]).
    source: [f64; 2],
    /// Of the rates of the element terms: this process's values (see
    /// [`crate::exchange::Cells::rates`]).
    pub(crate) terms: Vec<f64>,
    /// Of the positivity: the same on every process.
    pub(crate) positivity: f64,
}

impl Node {
    /// A copy. Collective.
    fn try_clone(&self) -> Result<Node> {
        Ok(Node {
            t: self.t,
            c: self.c.duplicate()?,
            g: self.g.duplicate()?,
            source: self.source,
            terms: self.terms.clone(),
            positivity: self.positivity,
        })
    }

    fn spare(self) -> Spare {
        Spare {
            c: self.c,
            g: self.g,
            terms: self.terms,
        }
    }
}

impl Integral {
    /// The integral from the time `t`, zero there: `zero` is a global vector of zeros of the
    /// solution, `zero_local` a local vector of zeros and `points` the number of quadrature
    /// points. The first step restarts.
    pub(crate) fn new(t: f64, zero: Vector, zero_local: Vector, points: usize) -> Integral {
        Integral {
            history: vec![Node {
                t,
                c: zero,
                g: zero_local,
                source: [0.0; 2],
                terms: Vec::new(),
                positivity: 0.0,
            }],
            stages: Vec::new(),
            restart: true,
            broken: None,
            base: vec![0.0; points],
            rest: vec![0.0; points],
            spare: Vec::new(),
        }
    }

    /// The integral at the current time: the end of the last step.
    pub(crate) fn current(&self) -> &Node {
        self.history
            .last()
            .expect("the history has the current time")
    }

    /// The integral of the source at the current time, at the quadrature points, for the source
    /// `f` the steps apply.
    pub(crate) fn current_source(&self, f: &[f64]) -> Vec<f64> {
        self.source(self.current(), f)
    }

    fn source(&self, node: &Node, f: &[f64]) -> Vec<f64> {
        let [s, r] = node.source;
        (self.base.iter().zip(f).zip(&self.rest))
            .map(|((b, f), g)| b + s * f + r * g)
            .collect()
    }

    /// The source changes from `f`, the source of the steps so far, between two steps.
    pub(crate) fn source_changes(&mut self, f: &[f64]) {
        // Of the history points, the current one last: `b` and `g` from their integrals.
        let current = self.current_source(f);
        self.rest = match self.history.as_slice() {
            [before, _] => {
                let before = self.source(before, f);
                before.iter().zip(&current).map(|(x, b)| x - b).collect()
            }
            _ => vec![0.0; current.len()],
        };
        self.base = current;
        let n = self.history.len();
        for (k, node) in self.history.iter_mut().enumerate() {
            node.source = [0.0, if k + 1 == n { 0.0 } else { 1.0 }];
        }
        // None between steps; any other would be replaced by the next stage.
        self.recycle_stages(f64::NEG_INFINITY);
    }

    /// The next step starts the time integration afresh, from the current time.
    pub(crate) fn restart(&mut self) {
        let current = self
            .history
            .pop()
            .expect("the history has the current time");
        self.spare.extend(self.history.drain(..).map(Node::spare));
        self.history.push(current);
        self.recycle_stages(f64::NEG_INFINITY);
        self.restart = true;
    }

    /// Drops the stages at `t` and after, keeping their vectors.
    fn recycle_stages(&mut self, t: f64) {
        let keep = self.stages.iter().take_while(|s| s.t < t).count();
        self.spare
            .extend(self.stages.drain(keep..).map(Node::spare));
    }

    /// A copy, between steps (no stages), without the vectors kept for later. Collective.
    pub(crate) fn try_clone(&self) -> Result<Integral> {
        let nodes = |nodes: &[Node]| {
            nodes
                .iter()
                .map(Node::try_clone)
                .collect::<Result<Vec<_>>>()
        };
        Ok(Integral {
            history: nodes(&self.history)?,
            stages: nodes(&self.stages)?,
            restart: self.restart,
            broken: self.broken.clone(),
            base: self.base.clone(),
            rest: self.rest.clone(),
            spare: Vec::new(),
        })
    }

    /// Whether the next step starts the time integration afresh.
    pub(crate) fn restarts(&self) -> bool {
        self.restart
    }

    /// The element terms have `n` rates from now on (none before): the integrals of the points,
    /// zero where they had none (no terms, no rates).
    pub(crate) fn resize_terms(&mut self, n: usize) {
        for node in self.history.iter_mut().chain(&mut self.stages) {
            node.terms.resize(n, 0.0);
        }
    }

    /// Subtracts the integrals of the solution and of the rates of the element terms at the
    /// current time from those of every point (the integral is affine in them, so that its later
    /// values move by the same and every difference stays), and returns what it subtracted: the
    /// integrals stay of the size of what came since, so that a difference of two of them is not
    /// lost in the rounding of what came before. Collective.
    pub(crate) fn rebase(&mut self) -> Result<(Vector, Vec<f64>)> {
        let current = self.current();
        let base = (current.c.duplicate()?, current.terms.clone());
        for node in self.history.iter_mut().chain(&mut self.stages) {
            node.c.axpy(-1.0, &base.0)?;
            for (x, b) in node.terms.iter_mut().zip(&base.1) {
                *x -= b;
            }
        }
        Ok(base)
    }

    /// Adds the amount `amount` (mM*um^2, the same on every process) which the positivity of the
    /// solution added at the current time, between steps.
    pub(crate) fn add_positivity(&mut self, amount: f64) {
        self.history
            .last_mut()
            .expect("the history has the current time")
            .positivity += amount;
    }

    /// An error if the integral does not follow the steps.
    pub(crate) fn check(&self) -> Result<()> {
        match &self.broken {
            None => Ok(()),
            Some(why) => Err(PdeError::Unsupported(format!(
                "the mass balance over an interval does not follow the time steps: {why}"
            ))),
        }
    }

    /// A stage at the time `t` with the solution `y` (the entries of a global vector), the
    /// limited antidiffusive fluxes `fluxes` (this process's share, a local vector) and the rates
    /// of the element terms `terms` (as many as the points have), solved with the shift `shift`
    /// (the weight of its solution in its time derivative), and the source of the steps.
    pub(crate) fn stage(
        &mut self,
        t: f64,
        y: &[f64],
        fluxes: &Vector,
        terms: &[f64],
        shift: f64,
    ) -> Result<()> {
        // A stage at the time of an earlier one, or before: the earlier ones were rejected.
        // The stages are in the order of their times.
        self.recycle_stages(t);
        let spare = self.spare.pop();
        let points = if self.restart {
            match self.stages.as_slice() {
                [] => Some((self.current(), None)),
                [half] => Some((self.current(), Some(half))),
                _ => None,
            }
        } else {
            match self.history.as_slice() {
                [before, current] => Some((current, Some(before))),
                _ => None,
            }
        };
        let Some((p1, p2)) = points else {
            // Not a method of at most two stages per step (another TS type, or options).
            self.broken
                .get_or_insert_with(|| format!("a stage at t = {t} s of an unknown history"));
            return Ok(());
        };
        // The weights of the derivative at the stage. Which set the step took is the order the
        // stepper chose, not the length of the history: BDF of order 1 keeps the same two
        // history points and takes `a_2 = 0`. So the weights are the ones whose `a_0` is the
        // shift the step reports, and `a_2 = 0` turns every recurrence below into its one point
        // form.
        let one = (1.0 / (t - p1.t), 0.0);
        let two = p2.map(|p2| {
            let (t1, t2) = (p1.t, p2.t);
            (
                1.0 / (t - t1) + 1.0 / (t - t2),
                (t - t1) / ((t2 - t) * (t2 - t1)),
            )
        });
        let matches = |a0: f64| (a0 - shift).abs() <= SHIFT_MATCH * shift.abs();
        // A stage whose step took no Jacobian (its Newton iterations converged at the first
        // residual, after a restart) has no shift to go by: the history decides, unchecked.
        let (a0, a2) = match (shift.is_nan(), two) {
            (true, two) => two.unwrap_or(one),
            (false, Some(two)) if matches(two.0) => two,
            (false, _) if matches(one.0) => one,
            (false, two) => two.unwrap_or(one),
        };
        let mismatch = !shift.is_nan() && !matches(a0);
        // X_0 = X_1 + (x_0 - a_2 (X_2 - X_1)) / a_0, with x_0 the solution, the fluxes and the
        // source.
        let Spare {
            mut c,
            mut g,
            terms: mut e,
        } = match spare {
            Some(spare) => spare,
            None => Spare {
                c: p1.c.duplicate()?,
                g: p1.g.duplicate()?,
                terms: Vec::new(),
            },
        };
        let integrate = |x0: &mut Vector, x1: &Vector, x2: Option<&Vector>, y: &[f64]| {
            x0.with_array_mut(|x0| {
                x1.with_array(|x1| match x2 {
                    None => {
                        for ((x0, x1), y) in x0.iter_mut().zip(x1).zip(y) {
                            *x0 = x1 + y / a0;
                        }
                        Ok::<(), petsc::Error>(())
                    }
                    Some(x2) => x2.with_array(|x2| {
                        for (((x0, x1), y), x2) in x0.iter_mut().zip(x1).zip(y).zip(x2) {
                            *x0 = x1 + (y - a2 * (x2 - x1)) / a0;
                        }
                    }),
                })
            })
        };
        integrate(&mut c, &p1.c, p2.map(|p| &p.c), y)???;
        fluxes.with_array(|y| integrate(&mut g, &p1.g, p2.map(|p| &p.g), y))????;
        e.clear();
        match p2 {
            None => e.extend((p1.terms.iter().zip(terms)).map(|(x1, y)| x1 + y / a0)),
            Some(p2) => e.extend(
                (p1.terms.iter().zip(terms).zip(&p2.terms))
                    .map(|((x1, y), x2)| x1 + (y - a2 * (x2 - x1)) / a0),
            ),
        }
        // No term: the amounts were added at the points.
        let positivity = match p2 {
            None => p1.positivity,
            Some(p2) => p1.positivity - a2 * (p2.positivity - p1.positivity) / a0,
        };
        // The source is 1 * f, and 0 * b and g.
        let [s1, r1] = p1.source;
        let source = match p2 {
            None => [s1 + 1.0 / a0, r1],
            Some(p2) => {
                let [s2, r2] = p2.source;
                [s1 + (1.0 - a2 * (s2 - s1)) / a0, r1 - a2 * (r2 - r1) / a0]
            }
        };
        if mismatch {
            self.broken.get_or_insert_with(|| {
                format!(
                    "a stage at t = {t} s with the shift {shift}, where the history points give \
                     {a0}"
                )
            });
        }
        self.stages.push(Node {
            t,
            c,
            g,
            source,
            terms: e,
            positivity,
        });
        Ok(())
    }

    /// The step which ended at the time `t` is accepted: its last stage.
    pub(crate) fn step(&mut self, t: f64) {
        let Some(end) = self.stages.pop() else {
            self.broken
                .get_or_insert_with(|| format!("a step to t = {t} s without a stage"));
            return;
        };
        if end.t != t {
            self.broken.get_or_insert_with(|| {
                format!(
                    "a step to t = {t} s whose last stage was at t = {} s",
                    end.t
                )
            });
        }
        let start = self
            .history
            .pop()
            .expect("the history has the current time");
        self.spare.extend(self.history.drain(..).map(Node::spare));
        self.recycle_stages(f64::NEG_INFINITY);
        self.history.extend([start, end]);
        self.restart = false;
    }
}

#[cfg(test)]
mod tests {
    use petsc::{Petsc, Vector};

    use super::Integral;

    /// Constant steps `dt` from t = 0, as `TSBDF` of order 2 takes them: the first step after
    /// the restart a half step of BDF1 and the step of BDF2 from its two points, then steps of
    /// BDF2. The amount 1 the positivity adds after the first step goes through the recurrence
    /// with no term at the stages: `P_(n+1) = (4 P_n - P_(n-1)) / 3`, so 1, 4/3, 13/9, 40/27,
    /// towards 3/2; a constant rate of the element terms, and the solution, integrate exactly.
    #[test]
    fn positivity_and_terms_follow_the_steps() {
        let p = Petsc::init(&[]).unwrap();
        let zero = || {
            let mut v = Vector::create_seq(&p, 1).unwrap();
            v.set(0.0).unwrap();
            v
        };
        let mut integral = Integral::new(0.0, zero(), zero(), 0);
        integral.resize_terms(1);
        let (dt, y, rate) = (0.25, [2.0], [0.5]);
        let fluxes = zero();
        integral
            .stage(dt / 2.0, &y, &fluxes, &rate, 2.0 / dt)
            .unwrap();
        integral.stage(dt, &y, &fluxes, &rate, 3.0 / dt).unwrap();
        integral.step(dt);
        integral.add_positivity(1.0);
        let mut expected = [0.0, 1.0];
        let mut booked = Vec::new();
        assert_eq!(integral.current().positivity, 1.0);
        for n in 2..=12 {
            let t = f64::from(n) * dt;
            integral.stage(t, &y, &fluxes, &rate, 1.5 / dt).unwrap();
            integral.step(t);
            expected = [expected[1], (4.0 * expected[1] - expected[0]) / 3.0];
            let node = integral.current();
            booked.push(node.positivity);
            assert!(
                (node.positivity - expected[1]).abs() <= 1e-14,
                "step {n}: {} against {}",
                node.positivity,
                expected[1]
            );
            assert!(
                (node.terms[0] - rate[0] * t).abs() <= 1e-14 * t,
                "{:?}",
                node.terms
            );
            let c = node.c.with_array(|c| c[0]).unwrap();
            assert!((c - y[0] * t).abs() <= 1e-13, "{c}");
        }
        for (b, e) in booked.iter().zip([4.0 / 3.0, 13.0 / 9.0, 40.0 / 27.0]) {
            assert!((b - e).abs() <= 1e-14, "{booked:?}");
        }
        assert!((booked[booked.len() - 1] - 1.5).abs() < 1e-5, "{booked:?}");
        integral.check().unwrap();
    }
}
