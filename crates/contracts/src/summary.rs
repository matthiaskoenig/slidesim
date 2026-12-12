//! The summary of a simulation ([`Summary`]), `summary.json` of `voxstrata run` and `summary()` of
//! the live API (`schemas/summary.schema.json`):
//!
//! ```text
//! {"fields": {"<field id>": {
//!     "times": [...], "l2_norm": [...], "total_mass": [...], "fallbacks": [...],
//!     "recovered_steps": [...], "shortened_attempts": [...],
//!     "preconditioner_builds": {"initial": <n>, "out_of_range": <n>, "repeated_shift": <n>,
//!                               "sink": <n>},
//!     "mass_balance": [null | {
//!         "storage_rate": ..., "source": ..., "advection_defect": ..., "exchange": ...,
//!         "positivity": ...,
//!         "boundary": {"<tag>": {"advective": ..., "diffusive": ..., "resupply": ...}}}]}},
//!  "solver": {"linear_rtol": ...},
//!  "threads": {"count": <n>, "source": "cli" | "env" | "default"},
//!  "partition": {"partitioner": "<type>",
//!                "imbalance": {"owned_vertices": <ratio> | null, "halo": <ratio> | null}},
//!  "perfusion": {"tag_flows": {"<tag>": <um^2/s>},
//!                "pressure_islands": {"count": <n>, "area_um2": <um^2>}},
//!  "cells": {"count": <n>, "steps": <n>, "rejected": <n>, "seconds": {"mean": ..., "max": ...},
//!            "attempts": {"mean": ..., "max": ...},
//!            "split_steps": <n>, "passes": {"total": <n>, "max": <n>}, "halvings": <n>,
//!            "unconverged": <n>,
//!            "guarded": <n>, "clamped_drives": <n>,
//!            "exchanged": {"<field id>": [...]}, "amounts": {"<species id>": [...]}},
//!  "phases": {"setup": ..., "pressure": ..., "transport": ..., "exchange": ...,
//!             "cells": ..., "output": ...}}
//! ```
//!
//! with, per output time, the time reached (s), the L2 norm of the field (mM*um), its amount of
//! substance in the domain, the integral of the field weighed by the porosity (mM*um^2,
//! `pde::Problem::total_mass`), the steps taken again with backward Euler since t = 0 (`fallbacks`,
//! `pde::Problem::fallbacks`), the steps whose nonlinear solve failed and which were taken again
//! (`recovered_steps`, `pde::Problem::recovered_steps`) and the attempts of those in shorter
//! steps (`shortened_attempts`, `pde::Problem::shortened_attempts`), all since t = 0, the builds
//! of the multigrid preconditioner of the field since t = 0 by their reason
//! (`preconditioner_builds`, [`BuildsSummary`], at the last output time), and its mass balance
//! over the interval since the output time before (since t = 0 for the first), each term its
//! mean rate there (`pde::Problem::interval_balance`, every term in mM*um^2/s; `null` for an
//! interval of no length, as at time 0):
//! `storage_rate = source + sum over the tags of (advective + diffusive + resupply) + exchange
//! + positivity - advection_defect`, the inflow through each tag of the boundary positive into
//! the domain (`pde::BoundaryInflow`), `exchange` what the cells gave to the field,
//! `positivity` what setting the values within the tolerance of the solves below zero to zero
//! added after the steps, and `resupply` what the Dirichlet values of a tag resupplied when the
//! cells changed the field next to them.
//! `storage_rate` is the change of `total_mass` over the interval divided by its length, and
//! the terms add up to it exactly, up to the residuals of the linear solves.
//! `solver` holds the relative tolerance of the linear solves of the transport the run used
//! (`solver.linear_rtol` of the study, unless its PETSc options set `-ksp_rtol`; the loosest
//! of the fields if they set one per field): the residuals of the balances scale with it.
//! `threads` holds the threads of the pool of process 0, its own thread included, and where their
//! number came from ([`ThreadsSource`]); the values of the run do not depend on it.
//! `partition` is how the mesh is split over the processes ([`PartitionSummary`]): the type of
//! PETSc's partitioner which distributed it (`ptscotch` where PETSc has PT-Scotch, else `simple`,
//! unless `-petscpartitioner_type` selects another; on one process the one which would have), and
//! the imbalance over the processes, the most over the fewest, of the vertices of the finest
//! level a process owns (`owned_vertices`, essential ones included, so not quite the rows of a
//! field) and of its halo (`halo`: the vertices it exchanges with the other processes in a
//! scatter of a vector, its ghosts, which it receives, and its owned vertices which other
//! processes have as ghosts, once per such process, which it sends); 1 on one process (no halo),
//! `null` where a process has none and another some. The values of a run depend on the
//! partition, so on the number of processes, never on the threads.
//! `cells` is there for a study with cells: their number, the steps and rejected steps of their
//! integrators summed over the cells and the run, the time of a process in its cells (s, the mean
//! over the processes and the largest; the phase `cells` is the largest and the wait of the others
//! for it), the step attempts (steps and rejected steps) of the cells a process advanced over the
//! run ([`Attempts`]: the mean over the processes, and the sum over the steps of the cells of the
//! largest of a process in each, so that their ratio is the share of the work the processes would
//! wait for, with the work of a cell in proportion to its attempts; with `cells.balance` a process
//! advances cells of others), the split steps of the driven coupling (`split_steps`, of the grid of
//! equal steps to each output, halved ones counted once) and its passes ([`Passes`]), its split
//! steps halved, those accepted without the fixed point of their coefficients, the tries which
//! needed passes beyond the budget for a safe remainder, and the drives it clamped at zero, and per
//! output time the amount each linked field received from the cells since t = 0 (mM*um^2) and the
//! amount of each species of the cell compartment in all cells, in the units of the fields
//! (mM*um^2: its concentration times the cell volume of the model, times the blood volume of the
//! element in um^2 over the blood volume of the model). `perfusion` is there for a study with
//! perfusion: the flow through each pressure tag (`pde::Flow::tag_flows`, positive into the
//! domain), and the pressure islands, the connected components of the mesh which no pressure
//! tag reaches, whose pressure is 0 and which have no flow (`pde::Flow::islands`): their number
//! and area (0 and 0.0 without). `phases` is the wall time of process 0 in each phase of the run
//! (s), the phases separated by barriers: `setup` (from the start of the process: PETSc, the study,
//! the cell model, the mesh, the maps, the problems of the fields and the cells), `pressure` (the
//! flow, zero without perfusion), `transport` (the steps of the fields), `exchange` (the means of
//! the fields over the cells and the changes given back), `cells` (the steps of the cells) and
//! `output` (the values of the summary and what the caller does between the output times, the files
//! of `voxstrata run`); together the time of the run but the writing of `summary.json` itself.
//!
//! Units: as above for a 2D scene, whose measure is an area (um^2). In a 3D scene the measure is
//! a volume (um^3), so amounts are in mM*um^3 (`total_mass`, `cells.exchanged`, `cells.amounts`),
//! flows in um^3/s (`perfusion.tag_flows`), the rates of the mass balances in mM*um^3/s, the L2
//! norms in mM*um^(3/2), and `pressure_islands.area_um2` holds the volume of the islands in um^3
//! (the keys stay).

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// `summary.json` (see the module documentation).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Summary {
    pub fields: BTreeMap<String, FieldSummary>,
    pub solver: SolverSummary,
    pub threads: ThreadsSummary,
    pub partition: PartitionSummary,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub perfusion: Option<PerfusionSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cells: Option<CellsSummary>,
    /// The wall time of process 0 in each phase: s.
    pub phases: BTreeMap<String, f64>,
}

/// The settings of the solvers the run used.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SolverSummary {
    /// The relative tolerance of the linear solves of the transport: `solver.linear_rtol` of the
    /// study, or `-ksp_rtol` of its PETSc options; the loosest of the fields if the options set
    /// one per field.
    pub linear_rtol: f64,
}

/// The threads of the run: those of the pool of process 0, its own thread included.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ThreadsSummary {
    #[schemars(range(min = 1))]
    pub count: usize,
    pub source: ThreadsSource,
}

/// How the mesh is split over the processes (see the module documentation).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PartitionSummary {
    /// The type of PETSc's partitioner, for example `ptscotch` or `simple`.
    pub partitioner: String,
    pub imbalance: ImbalanceSummary,
}

/// The most over the fewest of a process, over the processes: 1 where all have as many, `None`
/// (`null`) where a process has none and another some.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImbalanceSummary {
    /// Of the owned vertices of the finest level (essential ones included).
    #[schemars(range(min = 1.0))]
    pub owned_vertices: Option<f64>,
    /// Of the vertices of the halo of the finest level.
    #[schemars(range(min = 1.0))]
    pub halo: Option<f64>,
}

/// Where the number of threads came from: `voxstrata run --threads` (`cli`), the environment
/// variable `VOXSTRATA_THREADS` (`env`), or the default, the CPUs the process may use (its
/// affinity mask, or the CPU quota of its cgroup where that is lower), shared with the processes
/// of its node whose masks overlap it (`default`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum ThreadsSource {
    Cli,
    Env,
    Default,
}

/// A time over the processes: its mean and its largest value (s).
#[derive(Debug, Default, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Seconds {
    pub mean: f64,
    pub max: f64,
}

/// The step attempts (steps and rejected steps) of the cells a process advanced, over the
/// run: `mean`, their mean over the processes; `max`, the sum over the steps of the cells of the
/// largest of a process in each step. `max / mean >= 1` is the imbalance of the work, step by
/// step.
#[derive(Debug, Default, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Attempts {
    pub mean: f64,
    pub max: f64,
}

/// The passes of the driven coupling over the run: `total`, summed over the split steps, and
/// `max`, the most of one split step (the passes of its halved steps included).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Passes {
    pub total: u64,
    pub max: u64,
}

/// The cells of the study.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CellsSummary {
    /// The number of cells.
    pub count: usize,
    /// The steps of the integrators of the cells and the rejected step attempts, summed.
    pub steps: u64,
    pub rejected: u64,
    /// The time of each process in its cells (without the wait for the others) over the
    /// processes: the mean and the largest; their ratio is the imbalance of the work.
    pub seconds: Seconds,
    /// The step attempts of a process ([`Attempts`]).
    pub attempts: Attempts,
    /// The split steps of the driven coupling: those of the grid of equal steps to each output
    /// (a split step it halved counts once), so that `passes.total / split_steps` is the mean of
    /// the passes per split step.
    pub split_steps: u64,
    /// The passes of the driven coupling ([`Passes`]).
    pub passes: Passes,
    /// The split steps of the driven coupling halved because giving their remainder back would
    /// have taken more than an element holds.
    pub halvings: u64,
    /// The split steps of the driven coupling accepted after the most passes without the fixed
    /// point of their coefficients (with their remainder given back, exactly).
    pub unconverged: u64,
    /// The tries of a split step of the driven coupling which needed passes beyond the budget
    /// for a remainder the elements can give.
    pub guarded: u64,
    /// The means of the fields below zero which the driven coupling clamped at zero for the
    /// drive of the cells (a last guard: the transport keeps the fields non-negative).
    pub clamped_drives: u64,
    /// Per linked field and output time, the amount the cells gave to the field since t = 0:
    /// mM*um^2 (mM*um^3 in 3D).
    pub exchanged: BTreeMap<String, Vec<f64>>,
    /// Per species of the cell compartment and output time, its amount in all cells: mM*um^2
    /// (mM*um^3 in 3D).
    pub amounts: BTreeMap<String, Vec<f64>>,
}

/// The flow of the study.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PerfusionSummary {
    /// The flow through each pressure tag, positive into the domain: um^2/s (um^3/s in 3D).
    pub tag_flows: BTreeMap<String, f64>,
    pub pressure_islands: IslandsSummary,
}

/// The pressure islands of the flow (`pde::Flow::islands`) in `summary.json`: their number and
/// area (um^2; in 3D `area_um2` holds their volume, um^3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IslandsSummary {
    pub count: usize,
    pub area_um2: f64,
}

/// The values of one field at the output times.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FieldSummary {
    /// s.
    pub times: Vec<f64>,
    /// mM*um (mM*um^(3/2) in 3D).
    pub l2_norm: Vec<f64>,
    /// The amount of substance, `int phi c` (porosity `phi`): mM*um^2 (mM*um^3 in 3D).
    pub total_mass: Vec<f64>,
    /// The mass balance over the interval since the output time before, `null` for an interval
    /// of no length.
    pub mass_balance: Vec<Option<BalanceSummary>>,
    /// The steps of the field taken again with backward Euler since t = 0
    /// (`pde::Problem::fallbacks`), the steps of passes of the driven coupling which were not
    /// accepted included.
    pub fallbacks: Vec<u64>,
    /// The steps of the field whose nonlinear solve did not converge, taken again with backward
    /// Euler or in shorter steps, since t = 0 (`pde::Problem::recovered_steps`).
    pub recovered_steps: Vec<u64>,
    /// The attempts of those in shorter steps since t = 0
    /// (`pde::Problem::shortened_attempts`).
    pub shortened_attempts: Vec<u64>,
    /// The builds of the multigrid preconditioner of the field since t = 0, by their reason, at
    /// the last output time.
    pub preconditioner_builds: BuildsSummary,
}

/// The builds of the multigrid preconditioner of a field at a new shift by their reason
/// (`pde::BuildReasons`), at the first Newton iteration of a stage of the time integration. Each
/// build has one reason, the first that applies in this order: `initial`, the first build;
/// `out_of_range`, the diagonal of the Jacobian (the shift times the lumped mass, plus the sink of
/// the cells) left the factor 2 either way around the one the preconditioner was built for;
/// `repeated_shift`, two stages in a row have a shift other than the one it was built at (BDF2
/// after its first step of backward Euler); `sink`, two stages in a row have a sink of the cells
/// other than the one it was built with, which moved the diagonal beyond the factor 1.25. All
/// zero when the PETSc options of the study chose another preconditioner.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BuildsSummary {
    pub initial: u64,
    pub out_of_range: u64,
    pub repeated_shift: u64,
    pub sink: u64,
}

/// The mass balance of a field over an interval (`pde::MassBalance`) in `summary.json`:
/// mM*um^2/s (mM*um^3/s in 3D).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BalanceSummary {
    pub storage_rate: f64,
    pub source: f64,
    pub advection_defect: f64,
    pub exchange: f64,
    pub positivity: f64,
    /// The inflow through each tag of the boundary, positive into the domain.
    pub boundary: BTreeMap<String, InflowSummary>,
}

/// The inflow through a tag of the boundary (`pde::BoundaryInflow`) in `summary.json`:
/// mM*um^2/s (mM*um^3/s in 3D).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InflowSummary {
    pub advective: f64,
    pub diffusive: f64,
    pub resupply: f64,
}

pub fn schema_summary() -> serde_json::Value {
    serde_json::to_value(schemars::schema_for!(Summary)).expect("schema is JSON")
}
