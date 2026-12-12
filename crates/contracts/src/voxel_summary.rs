//! `voxel-summary/2`: the summary `<out>/summary.json` of a run of the voxel engine.
//!
//! The device the run asked for and the one it ran on, its threads, the voxel grid, the steady
//! perfusion (the flows by the roots, the beads and the terminals, the solver's iterations,
//! residual and imbalance; with the bile phase the bile's solve and the fluid balance), the
//! transport of each field (its phase, its step, the steps taken, its implicit diffusion, the
//! depth of its sweep, how it holds the well links, its Courant number, its balance and timings),
//! the cells coupled to the fields (the model, its links and laws, its split steps and their
//! integration), the observation (the regions of the curves, the MRI's level, the lumen map) and
//! the wall time of each phase. Units: flows um^3/s, pressures Pa, times s.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    GridMeta, Phase, Precision, SetupDifference, TerminalTree, ThreadsSummary, VoxelTerminals,
};

/// The version of the summary, the value of [`VoxelSummary::version`].
pub const VOXEL_SUMMARY_VERSION: &str = "voxel-summary/2";

/// The device a voxel run asks for (`voxstrata run --device`).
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
    /// The version, exactly `voxel-summary/2`.
    #[schemars(extend("const" = "voxel-summary/2"))]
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
    /// The cells of the study's `cells` section, coupled to the blood of a field; `None` (`null`)
    /// for a study without them.
    pub cells: Option<VoxelCellsSummary>,
    /// The observation of the study's `voxel.regions`, `voxel.mri` and `voxel.ct`; `None`
    /// (`null`) for a study without any of them.
    pub observation: Option<VoxelObservationSummary>,
    /// The time of each phase.
    pub phases: VoxelPhases,
    /// The mapping of a lobule study of the finite elements to the voxel engine the run ran
    /// (`voxstrata run --engine voxel --voxel-um UM`, [`crate::lobule_voxel_study`]): its voxel
    /// edge and every difference in setup from the finite elements' run; `None` (`null`) for a
    /// study run as it is.
    pub mapping: Option<VoxelMappingSummary>,
}

/// The mapping of a lobule study of the finite elements to the voxel engine a run ran
/// ([`VoxelSummary::mapping`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoxelMappingSummary {
    /// The voxel edge in um the study was mapped at.
    pub voxel_um: f64,
    /// Every difference in setup between the finite elements' run of the study and the voxel
    /// engine's, in the order of [`crate::LobuleMapping::differences`].
    pub differences: Vec<SetupDifference>,
}

/// The time in s of each phase of a voxel run: the wall time, but the cells' split steps on a
/// CUDA device ([`VoxelCellsTimings::steps`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoxelPhases {
    /// The study, the scene, the vessel set and the perfusion problem (with the bile phase the
    /// bile's beside it); the output directory prepared.
    pub setup: f64,
    /// The steady perfusion solve of the blood.
    pub perfusion: f64,
    /// The steady solve of the bile's flow; 0 for a study without the bile phase.
    pub bile: f64,
    /// The transport of the fields: their plans, their steps and their totals.
    pub transport: f64,
    /// The cells: their setup ([`VoxelCellsTimings::setup`]) and their split steps
    /// ([`VoxelCellsTimings::steps`]), on a CUDA device the time the device ran their kernels;
    /// 0 for a study without them. There the copies of the cells' counts and amounts between
    /// the host and the device count in no phase.
    pub cells: f64,
    /// The observation: its setup (the regions, the lumen map), its curves at the stops
    /// ([`VoxelObservationTimings::curves`]) and its images at the output times
    /// ([`VoxelObservationTimings::volumes`]); with cells and without regions, MRI or CT their
    /// images alone.
    pub observation: f64,
    /// The wall time the run waited for its store: the properties and the vessels (in the beads
    /// mode with the trees' graph) handed to the store's writer, the fields at the output times
    /// (their levels made and handed to it, the steps going on while it writes them), the wait
    /// for the writer to finish and the totals.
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
    /// How the terminals of a voxels scene's trees meet the tissue; `None` (`null`) for a
    /// lobules scene, whose blood enters and leaves at its veins' walls.
    pub terminals: Option<VoxelTerminals>,
    /// The vessel pieces of the trees' graph (trees mode); 0 with beads and for lobules.
    pub nodes: usize,
    /// Each root of the trees (trees mode; none with beads and for lobules), in the order of the
    /// graph: the tree's root tag, the pressure at the root point and the flow from it into the
    /// tree. With the bile phase the biliary tree's root `B_root` comes last, from the bile's
    /// solve, its flow negative: the bile leaves there.
    pub roots: Vec<TagFlow>,
    /// The voxels held at a tag's pressure, per tag (none with trees): the beads `A_terminal`,
    /// `P_terminal`, `V_terminal`, or a lobule's veins, its portal and its central walls
    /// (`corner.tag`, `centre.tag`); their pressure and the flow out of them into the tissue
    /// around (negative where the blood drains into them).
    pub held: Vec<TagFlow>,
    /// Each terminal of the arterial, portal and venous trees and the flow from its vessel into
    /// the tissue (trees mode; empty with beads and for lobules), in the order of the vessel
    /// set's `T.arrow`: row by row, the trees of a row in the order of its columns.
    pub terminal_flows: Vec<TerminalFlow>,
    /// The conjugate gradient's iterations.
    pub iterations: u32,
    /// How the blood's solve on a CUDA device came by the voxels' well links of the trees mode:
    /// from their compact table where the table holds the wells and the solve with it leaves a
    /// tenth of the card free, else walking the bins of the wells' balls, with the same bits (the
    /// rule of the transport's [`VoxelTransportSummary::well_links`]); `None` (`null`) on the CPU
    /// and without wells (the beads mode).
    pub well_links: Option<VoxelWellLinks>,
    /// The relative residual `|b - A x| / |b|` of the pressure solution.
    pub residual: f64,
    /// `|inflow - outflow| / inflow` over the roots and the held voxels.
    pub imbalance: f64,
    /// The tolerance the imbalance was held to: `max(rtol, eps * S / inflow)`, `S` the sum over
    /// the unknowns of `|A| |x| + |b|` (the magnitudes the residual is computed from, whose
    /// rounding the imbalance cannot fall below) and `eps` the double precision's machine
    /// epsilon.
    pub imbalance_tolerance: f64,
    /// The bile's solve of a study with the bile phase (`bile`); `None` (`null`) without it.
    pub bile: Option<VoxelBileSummary>,
    /// The balance of the fluid of a study with the bile phase, `A + P = V + B`; `None` (`null`)
    /// without it.
    pub fluid: Option<VoxelFluidBalance>,
}

/// The steady flow of the bile: the secretion of the tissue drained through the biliary tree B
/// to its root. The root's pressure and flow are among [`VoxelPerfusionSummary::roots`]
/// (`B_root`). Flows in um^3/s, pressures in Pa.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoxelBileSummary {
    /// The conjugate gradient's iterations.
    pub iterations: u32,
    /// How the bile's solve came by the voxels' well links, as the blood's
    /// ([`VoxelPerfusionSummary::well_links`]).
    pub well_links: Option<VoxelWellLinks>,
    /// The relative residual `|b - A x| / |b|` of the bile's pressure solution.
    pub residual: f64,
    /// `|inflow - outflow| / inflow` over B's root and the secretion.
    pub imbalance: f64,
    /// The tolerance the imbalance was held to, as the blood's
    /// ([`VoxelPerfusionSummary::imbalance_tolerance`]), relative to the secretion.
    pub imbalance_tolerance: f64,
    /// The secretion, the bile's inflow: `bile.secretion_per_s` times the tissue volume of the
    /// voxels that secrete, summed per brick.
    pub secretion_um3_per_s: f64,
    /// The tissue volume in um^3 that secretes nothing: tissue that reaches no ball of a terminal
    /// of B through the bile's open faces, or none of A, P or V through the blood's (cut off by
    /// the lumen or the box). Its bile pressure is NaN, being no unknown of the bile's solve,
    /// except in the voxels of B's balls.
    pub dry_tissue_um3: f64,
    /// The highest bile pressure of a tissue voxel.
    pub highest_pressure_pa: f64,
    /// Each terminal of B and the flow from its vessel into the tissue, negative: B drains the
    /// bile there. In the order of the vessel set's `T.arrow`.
    pub terminal_flows: Vec<BileTerminalFlow>,
}

/// A terminal of the biliary tree B and the flow through it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BileTerminalFlow {
    /// The row of the vessel set's `T.arrow` that lists the terminal, from 0.
    pub row: u64,
    /// The terminal point in um, as the vessel set gives it (in mm there).
    pub at_um: [f64; 3],
    /// The flow in um^3/s from the terminal's vessel into the tissue, negative: the bile the
    /// terminal drains.
    pub flow_um3_per_s: f64,
}

/// The balance of the fluid of a study with the bile phase: the blood that enters at A and P
/// leaves at V and, secreted into the bile, at B. Flows in um^3/s, positive.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoxelFluidBalance {
    /// The inflow of the blood at the roots of A and P, `A + P`.
    pub inflow_um3_per_s: f64,
    /// The outflow of the blood at the root of V, `V`.
    pub venous_um3_per_s: f64,
    /// The outflow of the bile at the root of B, `B`.
    pub biliary_um3_per_s: f64,
    /// The secretion, the water the blood loses to the bile
    /// ([`VoxelBileSummary::secretion_um3_per_s`]): `B` to the bile's imbalance.
    pub secretion_um3_per_s: f64,
    /// `(A + P - V - B) / (A + P)`.
    pub residual: f64,
    /// The bound of `|residual|`: the sum of the blood's and the bile's imbalance tolerances,
    /// what the two solves hold their flows to, both relative to `A + P`: the blood's as it is,
    /// the bile's, relative to the secretion, times `secretion / (A + P)`.
    pub tolerance: f64,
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

/// The transport of one field of a voxel run, the implicit sweep and the implicit diffusion: its
/// step, the steps it took, its diffusion, the depth of its sweep, its balance and its timings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoxelTransportSummary {
    /// The field, its `id` in the study.
    pub field: String,
    /// The phase of the tissue the field lives in, the field's `phase`.
    pub phase: Phase,
    /// The step in s, the study's `time.dt`. A step that ends past an output or a curve time is
    /// shortened to it; a rest of one to two steps before it takes two equal steps.
    pub dt: f64,
    /// The implicit diffusion of the field's steps: its diffusion number, its preconditioner and
    /// the iterations of its conjugate gradient, on the CPU and on a CUDA device alike. `None`
    /// (`null`) where nothing diffuses (a diffusion of 0, or no cell with a diffusive face).
    pub diffusion: Option<VoxelDiffusionSummary>,
    /// The steps taken from time 0 to `time.end`.
    pub steps: u64,
    /// The depth of the sweep: the wavefronts of the order `order` names, each a set of cells
    /// solved together after the cells upwind of them (with the trees apart the inflow trees',
    /// the tissue's and the draining trees' wavefronts together).
    pub depth: u64,
    /// How the sweep on a CUDA device came by the well links of the trees mode: from their
    /// compact table where the table holds the wells and the run with it leaves a tenth of the
    /// card free or takes no more than with the bins, else walking the bins of the wells' balls,
    /// with the same bits; `None` (`null`) on the CPU and without wells (the beads mode).
    pub well_links: Option<VoxelWellLinks>,
    /// How the sweep ordered the trees' nodes and the tissue, chosen before the run from the
    /// perfusion's well links; the same bits either way.
    pub order: VoxelSweepOrder,
    /// The Courant number of the step, `dt max (sum Q_in) / S` over the cells with the flows into
    /// each: how many times its own blood volume the fastest cell takes in during a step, which
    /// the implicit sweep allows at any value.
    pub courant: f64,
    /// The largest balance residual over the curve times, in magnitude: `|amount(t) -
    /// amount(0) - inflow + outflow - continuity| / (amount(0) + inflow)`, the totals'
    /// `<field>.residual`. For a field whose link closes a conservation law of the cell model,
    /// the balance of the law: the field's amounts and the cells' and every other linked field of
    /// the law (in the closing field's units), which reports it too, having none of its own (the
    /// bile's field of the gadoxetate variant reports the blood's, `P` of the SPT model `S`'s).
    /// For a field whose linked species is in no law, the field's own balance less the amount
    /// the cells gave it, `<field>.exchanged.cells`.
    pub residual: f64,
    /// The wall time of the transport of the field.
    pub timings: VoxelTransportTimings,
}

/// The implicit diffusion of a field's steps in a voxel run: one backward Euler step of the
/// diffusion after each sweep, solved by the conjugate gradient.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoxelDiffusionSummary {
    /// The diffusion number of the step, `dt max D / S` over the cells with a cell's blood volume
    /// `S` and the sum `D` of the diffusive conductances of its faces: how far a step spreads a
    /// cell into its neighbours (0.088 or less for the vessel sets at their shipped step, about
    /// 1680 in a lobule at 5 um and 10 s).
    pub kappa: f64,
    /// The preconditioner of the conjugate gradient: a V-cycle of the tissue multigrid where
    /// `kappa` is above 1, else the diagonal (the two cost a step alike on a CUDA device from
    /// `kappa` 0.35 to 1.4; on the CPU the V-cycle becomes the cheaper from 1 to 2).
    pub preconditioner: VoxelPreconditioner,
    /// The most iterations of a step.
    pub iterations_max: u32,
    /// The mean iterations of a step.
    pub iterations_mean: f64,
}

/// The preconditioner of a voxel run's implicit diffusion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VoxelPreconditioner {
    /// The diagonal of the system.
    Jacobi,
    /// One V-cycle of the tissue multigrid.
    VCycle,
}

/// The way the sweep of a voxel run on a CUDA device came by the well links of the trees mode,
/// the links between the wells' nodes and the voxels of their balls; each link's flow is found
/// from the pressures at each use, with the same bits either way.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum VoxelWellLinks {
    /// Read from their compact table, a well and its voxel's samples per link: the faster step.
    Table,
    /// Found walking the bins of the wells' balls: fewer bytes per voxel, a slower step.
    Bins,
}

/// How the sweep of a voxel run ordered the nodes of the vessel trees and the tissue cells; each
/// cell is swept after every cell whose flow runs into it either way, with the same bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VoxelSweepOrder {
    /// The trees apart from the tissue: the nodes of the inflow trees (arterial and portal)
    /// first, then the tissue with its in-flows from the terminals' balls summed in a pass before
    /// it, then the nodes of the draining trees (hepatic vein, bile) with their in-flows from
    /// their balls summed in a pass after it. The order of every run where no tissue drains into
    /// an inflow tree's terminal and no draining tree's terminal feeds tissue, and of every run
    /// without trees (the beads mode: the tissue alone).
    TreesApart,
    /// The trees in one chain with the tissue, the well links on it: the cells in the wavefronts
    /// of the whole upwind graph. The order of a run where some tissue drains into an inflow
    /// tree's terminal or a draining tree's terminal feeds tissue, against the order of the
    /// trees apart; the CPU's and a CUDA device's alike.
    Chain,
}

/// The wall time in s of the transport of one field.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoxelTransportTimings {
    /// The plan (the finite volumes, the order of the sweep) and the transport on its device; on
    /// a CUDA device the plan of the first field of a phase also builds the flows of the phase,
    /// which its fields share.
    pub plan: f64,
    /// The steps from time 0 to `time.end`, with the totals at the curve times.
    pub steps: f64,
    /// The wall time the transport waited for its output at the output times: the field's levels
    /// made (on a CUDA device only queued there) and they and its lumen concentrations handed to
    /// the store's writer, which writes them while the steps go on (also counted in the phase
    /// `output`).
    pub output: f64,
}

/// The cells of a voxel run: in every tissue voxel one instance of the study's cell model,
/// coupled to the fields its species are linked to, in the voxel's blood and bile, by Strang
/// splitting (half a split step of the transport, the cells over the whole split step, the other
/// half of the transport), each integrated by Rodas3.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoxelCellsSummary {
    /// The SBML model, `cells.model` as the study names it.
    pub model: String,
    /// The links of the model's species to the fields the cells exchange with, in the order of
    /// `cells.species`.
    pub links: Vec<VoxelCellLink>,
    /// The ids of the states each tissue voxel stores, every state of the model but the linked
    /// species (which the fields hold), in the order of the model's states.
    pub states: Vec<String>,
    /// The conservation laws of the model, each the ids of its states in the order of the model's
    /// states: the voxel keeps each law's total, the linked fields' amounts in it among them.
    pub laws: Vec<Vec<String>>,
    /// The split step in s, `cells.split_step`: the split steps keep to its multiples from time
    /// 0, and an output time inside one ends it there.
    pub split_step: f64,
    /// The split steps the cells took from time 0 to `time.end`.
    pub split_steps: u64,
    /// The relative tolerance of the integration, `cells.rtol`.
    pub rtol: f64,
    /// The absolute tolerance of the integration, `cells.atol`.
    pub atol: f64,
    /// The accepted steps of the integration, over the voxels and the split steps.
    pub steps_accepted: u64,
    /// The rejected steps of the integration, over the voxels and the split steps.
    pub steps_rejected: u64,
    /// The largest move of the projection onto a conservation law after a split step, `|T - s| /
    /// max(T, atol sum_k |w_k|)` of the law's total `T` before and its sum `s` after the
    /// integration (`w_k` its coefficients, `atol` the integration's): what the integration's
    /// error moved of a conserved pool, relative to the pool, or to the law's absolute tolerance
    /// where the pool is below it; over the voxels, the laws and the split steps.
    pub projection: f64,
    /// The time of the cells.
    pub timings: VoxelCellsTimings,
}

/// A species of the cell model linked to a field: the voxel's amount of the field in its phase is
/// the species' state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoxelCellLink {
    /// The field, of `phase`.
    pub field: String,
    /// The species of the model that is the field in the voxel's phase.
    pub species: String,
    /// The phase of the field: the species is in the voxel's blood (`cells.volumes.blood`) or
    /// its bile (`cells.volumes.bile`).
    pub phase: Phase,
    /// Whether the link closes its conservation law: its field takes what the law leaves for it
    /// after the cells' step, and its totals (`<field>.amount.cells`, `<field>.residual`) count
    /// the cells and every other field of the law. The first link of the blood phase in a law
    /// closes it, else its first link; a link in no law closes none.
    pub closes: bool,
}

/// The time in s of the cells of a voxel run: the wall time on the CPU; on a CUDA device the
/// setup's wall time and the time the device ran the kernels of the split steps.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoxelCellsTimings {
    /// The model's code generated and compiled for the device the run is on, and the cells'
    /// states made.
    pub setup: f64,
    /// The split steps of the cells, their exchange with the blood included, and their totals at
    /// the output and the curve times: on a CUDA device the time the device ran their kernels,
    /// from CUDA events around each launch, the copies of their counts and amounts aside.
    pub steps: f64,
}

/// The observation of a voxel run: the region curves at every output and curve time, and the
/// images of the MRI signal and the CT attenuation at every output time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoxelObservationSummary {
    /// The regions of the curves, `all` (the whole grid) first, then the study's
    /// `voxel.regions` in their order.
    pub regions: Vec<String>,
    /// The level of the image `mri` that is the MRI volume, `voxel.mri.level`; `None` (`null`)
    /// without MRI.
    pub mri_level: Option<u32>,
    /// The voxels with lumen of each phase's lumen map.
    pub lumen: VoxelLumenPhases,
    /// The time of the observation.
    pub timings: VoxelObservationTimings,
}

/// The voxels with lumen of each phase's lumen map of a voxel run's observation: a voxel holding
/// the lumen of both phases counts in each.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoxelLumenPhases {
    /// The blood's: the voxels with lumen of the trees A, P and V (their share of the voxel's
    /// lumen, B's share left out).
    pub blood: VoxelLumenCounts,
    /// The bile's: the voxels with lumen of the biliary tree B; `None` (`null`) without a field
    /// of the bile phase, whose lumen map the run does not make.
    pub bile: Option<VoxelLumenCounts>,
}

/// The voxels with lumen of a phase's lumen map.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoxelLumenCounts {
    /// The voxels with lumen of the phase that reach a voxel holding vessel pieces of the phase
    /// through its voxels with lumen: their lumen counts at the concentration of those pieces.
    pub reached: u64,
    /// The voxels with lumen of the phase that reach none: their lumen counts with concentration
    /// 0.
    pub unreached: u64,
}

/// The wall time in s of the observation of a voxel run.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoxelObservationTimings {
    /// The region curves at the output and curve times.
    pub curves: f64,
    /// The images at the output times: the signals, the attenuation and the cells' states per
    /// voxel and their levels (handing them to the store's writer counts as output).
    pub volumes: f64,
}

/// The JSON schema of [`VoxelSummary`].
pub fn schema_voxel_summary() -> serde_json::Value {
    serde_json::to_value(schemars::schema_for!(VoxelSummary)).expect("schema is JSON")
}
