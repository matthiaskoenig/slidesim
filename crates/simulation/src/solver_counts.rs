//! The work of the solvers of the fields, per pass of the driven coupling ([`PassCounters`]):
//! for the measurements of the solver (`scripts/bench/transport.sh`), not a contract.

use std::collections::BTreeMap;

use anyhow::Result;
use pde::Problem;
use serde::Serialize;

/// The work of the solver of a field, since t = 0 or over some passes: the builds of its
/// multigrid preconditioner by their reason ([`pde::BuildReasons`]), the restores which put the
/// multigrid of their checkpoint back (`pde::Problem::preconditioner_restores`), the restarts of
/// the time integration (`pde::Problem::restarts`), and the steps, Newton and Krylov iterations.
#[doc(hidden)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct SolverCounts {
    pub initial: u64,
    pub out_of_range: u64,
    pub repeated_shift: u64,
    pub sink: u64,
    pub restores: u64,
    pub restarts: u64,
    pub steps: u64,
    pub nonlinear_iterations: u64,
    pub linear_iterations: u64,
}

impl SolverCounts {
    /// The counts of `problem` since t = 0. Collective.
    pub(crate) fn of(problem: &Problem) -> Result<SolverCounts> {
        let builds = problem.preconditioner_builds_by_reason();
        Ok(SolverCounts {
            initial: builds.initial,
            out_of_range: builds.out_of_range,
            repeated_shift: builds.repeated_shift,
            sink: builds.sink,
            restores: problem.preconditioner_restores(),
            restarts: problem.restarts(),
            steps: problem.steps()? as u64,
            nonlinear_iterations: problem.nonlinear_iterations()? as u64,
            linear_iterations: problem.linear_iterations()? as u64,
        })
    }

    /// The counts of `self` past those of `before`, counts of the same problem earlier.
    pub(crate) fn since(&self, before: &SolverCounts) -> SolverCounts {
        SolverCounts {
            initial: self.initial - before.initial,
            out_of_range: self.out_of_range - before.out_of_range,
            repeated_shift: self.repeated_shift - before.repeated_shift,
            sink: self.sink - before.sink,
            restores: self.restores - before.restores,
            restarts: self.restarts - before.restarts,
            steps: self.steps - before.steps,
            nonlinear_iterations: self.nonlinear_iterations - before.nonlinear_iterations,
            linear_iterations: self.linear_iterations - before.linear_iterations,
        }
    }

    /// Adds the counts of `other`.
    pub(crate) fn add(&mut self, other: &SolverCounts) {
        self.initial += other.initial;
        self.out_of_range += other.out_of_range;
        self.repeated_shift += other.repeated_shift;
        self.sink += other.sink;
        self.restores += other.restores;
        self.restarts += other.restarts;
        self.steps += other.steps;
        self.nonlinear_iterations += other.nonlinear_iterations;
        self.linear_iterations += other.linear_iterations;
    }
}

/// The work of the solvers of the fields over a run with the driven coupling
/// ([`crate::Simulation::pass_counters`]), the same on every process: the split steps, the work
/// of each field since t = 0, and per pass number the passes of that number (over the tries of
/// the split steps, the first pass of a try first) with the work of the solver of each linked
/// field in them (from the restore of the fields before the pass to the end of its transport).
/// For the measurements of the solver, not a contract.
#[doc(hidden)]
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize)]
pub struct PassCounters {
    pub split_steps: u64,
    pub total: BTreeMap<String, SolverCounts>,
    pub passes: Vec<PassCount>,
}

/// The passes of one number ([`PassCounters`]).
#[doc(hidden)]
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize)]
pub struct PassCount {
    pub count: u64,
    pub fields: BTreeMap<String, SolverCounts>,
}
