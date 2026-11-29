//! The cells of a model alone, driven along prescribed paths of the blood, with checkpoints and
//! restores in between ([`run`]): what the agreement tests of the browser build compare, the
//! kernel path in `slidesim.wasm` (the feature `cells-probe` of `crates/slidesim-wasm`) against
//! the batched path of the native build (the example `cells_probe` of `crates/slidesim`), without
//! a mesh or a transport. The setup is given (the parameters of every cell), not computed from
//! maps.

use ceed::Ceed;
use contracts::CellsSpec;
use parallel::Parallel;
use petsc::Comm;
use serde::{Deserialize, Serialize};

use crate::{CellModel, CellSetup, CellSolver, Cells, Result};

/// What [`run`] does: the cells of `cells` (the model compiled for it, its linked species
/// driven), one per entry of `parameters` (the changes of the model of each cell, as
/// [`CellSetup::parameters`]), and the steps in their order.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Probe {
    pub cells: CellsSpec,
    pub parameters: Vec<Vec<(String, f64)>>,
    pub steps: Vec<ProbeStep>,
}

/// A step of a [`Probe`].
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ProbeStep {
    /// [`CellSolver::advance_driven`] from `t0` to `t1` (s) along `path` (per cell and linked
    /// species).
    Advance {
        t0: f64,
        t1: f64,
        path: Vec<[f64; 2]>,
    },
    /// [`CellSolver::checkpoint`].
    Checkpoint,
    /// [`CellSolver::restore`].
    Restore,
}

/// The cells after an advance of a [`Probe`]: their states and exchanges, and the steps and
/// rejected steps of the advance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProbeAdvance {
    pub states: Vec<f64>,
    pub exchange: Vec<f64>,
    pub steps: u64,
    pub rejected: u64,
}

/// Runs `probe` with the model `model` (compiled for `probe.cells`) on the path of the spec
/// ([`Cells::new`], on the backend of `ceed` and the threads `parallel`): the cells after each
/// advance. The cells are numbered from 0,
/// their element ids their numbers and their centroids at the origin. Collective.
///
/// Errors: those of [`Cells::new`] and of the steps.
pub fn run(
    comm: &Comm,
    ceed: &Ceed,
    parallel: &Parallel,
    probe: &Probe,
    model: &CellModel,
) -> Result<Vec<ProbeAdvance>> {
    let setup = CellSetup::from_parameters(comm, probe.parameters.clone())?;
    let mut cells = Cells::new(&setup, &probe.cells, model, ceed, parallel)?;
    let mut advances = Vec::new();
    for step in &probe.steps {
        match step {
            ProbeStep::Advance { t0, t1, path } => {
                let mut exchange = vec![0.0; path.len()];
                let stats = cells.advance_driven(*t0, *t1, path, &mut exchange)?;
                advances.push(ProbeAdvance {
                    states: cells.states().to_vec(),
                    exchange,
                    steps: stats.steps,
                    rejected: stats.rejected,
                });
            }
            ProbeStep::Checkpoint => cells.checkpoint()?,
            ProbeStep::Restore => cells.restore()?,
        }
    }
    Ok(advances)
}
