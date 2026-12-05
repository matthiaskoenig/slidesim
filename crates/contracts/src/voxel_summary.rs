//! `voxel-summary/1`: the summary `<out>/summary.json` of a run of the voxel engine.
//!
//! The device the run asked for and the one it ran on, its threads, the voxel grid, the steady
//! perfusion (the flows by the roots, the beads and the terminals, the solver's iterations,
//! residual and imbalance), the transport of each field (its steps, the multirate levels with
//! their cells, faces, steps and face events, its balance and timings) and the wall time of each
//! phase. Units: flows um^3/s, pressures Pa, times s.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{GridMeta, Precision, TerminalTree, ThreadsSummary, VoxelTerminals};

/// The version of the summary, the value of [`VoxelSummary::version`].
pub const VOXEL_SUMMARY_VERSION: &str = "voxel-summary/1";

/// The device a voxel run asks for (`slidesim run --device`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum DeviceChoice {
    /// A CUDA device where one opens, else the CPU. The default.
    #[default]
    Auto,
    /// The CPU reference, in double precision.
    Cpu,
    /// A CUDA device; a run without one is an error.
    Cuda,
}

/// The device a voxel run ran on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum VoxelDevice {
    /// The CPU reference.
    Cpu,
    /// A CUDA device.
    Cuda,
}

/// The summary of a run of the voxel engine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoxelSummary {
    /// The version, exactly `voxel-summary/1`.
    #[schemars(extend("const" = "voxel-summary/1"))]
    pub version: String,
    /// The device asked for and the one used.
    pub device: DeviceSummary,
    /// The threads of the run on the CPU, and where their number came from.
    pub threads: ThreadsSummary,
    /// The voxel grid.
    pub grid: GridMeta,
    /// The steady perfusion.
    pub perfusion: VoxelPerfusionSummary,
    /// The transport of each field, in the order of the study's fields.
    pub transport: Vec<VoxelTransportSummary>,
    /// The wall time of each phase.
    pub phases: VoxelPhases,
}

/// The wall time in s of each phase of a voxel run.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoxelPhases {
    /// The study, the scene, the vessel set and the perfusion problem; the output directory
    /// prepared.
    pub setup: f64,
    /// The steady perfusion solve.
    pub perfusion: f64,
    /// The transport of the fields: their plans, their steps and their totals.
    pub transport: f64,
    /// The store: the properties, the vessels (in the beads mode with the trees' graph), the
    /// fields at the output times (their concentrations read from the device and their levels
    /// written) and the totals.
    pub output: f64,
    /// The whole run, up to the summary.
    pub total: f64,
}

/// The device of a voxel run.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DeviceSummary {
    /// The device asked for, `auto` by default.
    pub requested: DeviceChoice,
    /// The device the run ran on: with `auto`, CUDA where a device opened, else the CPU.
    pub used: VoxelDevice,
    /// The precision of the states on the device used: always `double` on the CPU, the study's
    /// `voxel.precision` on a GPU.
    pub precision: Precision,
}

/// The steady perfusion of a voxel run. Flows in um^3/s, positive into the tissue and the trees
/// from outside the domain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoxelPerfusionSummary {
    /// How the terminals meet the tissue.
    pub terminals: VoxelTerminals,
    /// The vessel pieces of the trees' graph (trees mode); 0 with beads.
    pub nodes: usize,
    /// Each root of the trees (trees mode; none with beads), in the order of the graph: the
    /// tree's root tag, the pressure at the root point and the flow from it into the tree.
    pub roots: Vec<TagFlow>,
    /// The beads of each tag (beads mode; none with trees), `A_terminal`, `P_terminal`,
    /// `V_terminal`: their pressure and the flow out of them into the tissue around (negative
    /// for the draining beads).
    pub beads: Vec<TagFlow>,
    /// Each terminal of the arterial, portal and venous trees and the flow from its vessel into
    /// the tissue (trees mode; empty with beads), in the order of the vessel set's `T.arrow`:
    /// row by row, the trees of a row in the order of its columns.
    pub terminal_flows: Vec<TerminalFlow>,
    /// The conjugate gradient's iterations.
    pub iterations: u32,
    /// The relative residual `|b - A x| / |b|` of the pressure solution.
    pub residual: f64,
    /// `|inflow - outflow| / inflow` over the roots and the beads.
    pub imbalance: f64,
    /// The tolerance the imbalance was held to: `max(rtol, eps * S / inflow)`, `S` the sum over
    /// the unknowns of `|A| |x| + |b|` (the magnitudes the residual is computed from, whose
    /// rounding the imbalance cannot fall below) and `eps` the double precision's machine
    /// epsilon.
    pub imbalance_tolerance: f64,
}

/// A terminal of a tree and the flow through it into the tissue.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TerminalFlow {
    /// The tree: `A`, `P` or `V`.
    pub tree: TerminalTree,
    /// The row of the vessel set's `T.arrow` that lists the terminal, its terminal unit, from
    /// 0: with `tree` it names the terminal.
    pub row: u64,
    /// The terminal point in um, as the vessel set gives it (in mm there).
    pub at_um: [f64; 3],
    /// The flow in um^3/s from the terminal's vessel into the tissue, negative where it drains
    /// the tissue (the venous tree's terminals, a portal terminal below the pressure around it).
    pub flow_um3_per_s: f64,
}

/// The pressure of a tag and the flow through it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TagFlow {
    /// The tag: `A_root`, `P_root`, `V_root` or `A_terminal`, `P_terminal`, `V_terminal`.
    pub tag: String,
    /// The pressure in Pa.
    pub pressure_pa: f64,
    /// The flow in um^3/s, positive into the domain.
    pub flow_um3_per_s: f64,
}

/// The transport of one field of a voxel run: its steps, its multirate levels, its balance and
/// its timings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoxelTransportSummary {
    /// The field, its `id` in the study.
    pub field: String,
    /// The base step in s, the step of level 0: the step at which the median tissue cell is
    /// stable, at most `voxel.curve_dt`, `time.end` and `stable_dt * 2^L` for the levels the run
    /// takes, `L` = `voxel.levels_max` (on a CUDA device at most 16). A base step that ends at
    /// an output or a curve time is shortened to it.
    pub base_dt: f64,
    /// The largest stable step of a single rate transport in s: that of the fastest cell, the
    /// step of the finest level at most.
    pub stable_dt: f64,
    /// The base steps taken from time 0 to `time.end`.
    pub base_steps: u64,
    /// Each level from level 0 up to the highest a cell needs (a cell of level `l` steps with
    /// `base_dt / 2^l`).
    pub levels: Vec<VoxelLevel>,
    /// The largest balance residual over the curve times, in magnitude: `|amount(t) -
    /// amount(0) - inflow + outflow - continuity| / (amount(0) + inflow)`, the totals'
    /// `<field>.residual`.
    pub residual: f64,
    /// The wall time of the transport of the field.
    pub timings: VoxelTransportTimings,
}

/// A time step level of the multirate transport of a field: its cells and faces and the work
/// of the run on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoxelLevel {
    /// The level `l`, from 0: its step is the base step over `2^l`.
    pub level: u32,
    /// The cells of the level: tissue voxels and vessel pieces.
    pub cells: u64,
    /// The faces of the level (each the finer level of its two cells), the boundary faces (bead
    /// links, roots) and the well links among them.
    pub faces: u64,
    /// The steps the level took over the run: `2^l` per base step.
    pub steps: u64,
    /// The face events of the level over the run, its faces times its steps: the fluxes the
    /// transport computed on the level, each a two-stage step of a face.
    pub face_events: u64,
}

/// The wall time in s of the transport of one field.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoxelTransportTimings {
    /// The plan (the finite volumes, the levels) and the transport on its device.
    pub plan: f64,
    /// The steps from time 0 to `time.end`, with the totals at the curve times.
    pub steps: f64,
    /// The field and its lumen concentrations at the output times, read from the device and
    /// written to the store (also counted in the phase `output`).
    pub output: f64,
}

/// The JSON schema of [`VoxelSummary`].
pub fn schema_voxel_summary() -> serde_json::Value {
    serde_json::to_value(schemars::schema_for!(VoxelSummary)).expect("schema is JSON")
}
