//! The sweep of a [`Partition`] emulated on the CPU ([`PartedSweep`]): each step repeats passes
//! of every part's sweep until no value read across a cut changes, which measures the passes a
//! step takes with the data of a run rather than the structural bound of [`super::passes`].
//!
//! A pass sweeps every part in the plan's order, each with the values it reads from the other
//! parts as they were after the previous pass (the values at the step's start before the first):
//! a tissue cell reads an upwind tissue cell of its own part at its new value of this pass and one
//! of another part at its value of the previous pass; a node has a copy on every part, which reads
//! the copies of its upwind nodes on that part and its ball's voxels as a tissue cell of that part
//! reads them. With the trees apart ([`Partition::trees_apart`]) a node has one copy: an A or P
//! node, swept before the tissue, reads its ball's draining voxels from the previous pass, the
//! tissue reads it from this pass and a V node from the previous pass, and a V node reads its
//! ball's voxels from this pass. The values read across a cut (the cut values) start at the step's
//! start; after a pass that changes none of them, the next pass would repeat it, so the sweep ends
//! there. The upwind graph is acyclic, so the values then are those of the one-card sweep bit for
//! bit, by induction along the order. The implicit diffusion follows the sweep on the whole grid,
//! as the CPU's transport runs it ([`crate::transport::Diffusion`]): it needs no pass.
//!
//! In double the values and sums are the CPU sweep's ([`crate::transport`]). In single the
//! emulation computes what a device's sweep computes (`kernels/sweep.cu`) in `f32` and `i64`
//! (`emulate/fixed.rs`): the values, every flow and every sum in float, each cell's amount in
//! fixed point, the passes over the values alone (a cell's amount at the step's start is fixed
//! through the step) and the amounts booked once from the values the passes settle on; the
//! diffusion then moves the amounts in integers ([`crate::transport::Diffusion`] in single); a
//! test on a CUDA device checks the bits against the device's sweep.
//!
//! The emulation and the partitioned CPU sweep ([`crate::transport::Transport::on_parts`]) both
//! cut the sweep by a partition; both stay. The partitioned sweep is the reference of the cards'
//! structure in double (ranks, the exchange, the segments' sums received, the booking per part),
//! the emulation the measure of the passes at scale (in shared memory, computing only where a
//! pass's values differ) and the one CPU copy of the single precision sweep. In double both take
//! their sums and updates from the CPU sweep's own functions, so they cannot drift apart; in
//! single only the emulation computes.

mod fixed;

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use contracts::{ContractError, Precision};
use rayon::prelude::*;

use super::Partition;
use crate::VoxelError;
use crate::transport::DiffusedStep;
use crate::transport::TransportPlan;
use crate::transport::diffusion::DiffusionSteps;
use crate::transport::gpu::{FixedBounds, fixed_scale};
use crate::transport::order::{Spatial, TreesApart, phase_of};
use crate::transport::sweep::{
    CELLS_PER_TASK, LinkSums, Rows, Whole, ball_in_flow, link_in_flow, new_value, sums_in,
};

pub(crate) use fixed::units;
use fixed::{BallIn, Fixed, LinksIn};

/// The most passes a step may take before it is an error: the structural count of a partition
/// of set 1000 at 100 um stays below 256.
pub const MAX_EMULATED_PASSES: u32 = 4096;

/// The state of an emulated sweep: the value of each cell (tissue cells, then nodes) and, in
/// single precision, its amount in fixed point.
#[derive(Debug, Clone)]
pub struct EmulatedState {
    /// The value of each cell in mM: a `float`'s in single precision.
    pub u: Vec<f64>,
    /// The amount of each cell in fixed point in single precision, a unit `2^-e` mM um^3
    /// ([`PartedSweep::scale`]); empty in double.
    pub amount: Vec<i64>,
    /// In single precision the units the boundary faces moved into the cells (less those they
    /// took out) and the compensation of the continuity residual added, booked apart from the
    /// cells' amounts over the steps since the state was set; 0 in double.
    pub moved: i128,
}

impl EmulatedState {
    /// Whether the values and amounts of `self` and `other` have the same bits.
    pub fn same_bits(&self, other: &EmulatedState) -> bool {
        let bits = |a: &[f64], b: &[f64]| {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
        };
        bits(&self.u, &other.u) && self.amount == other.amount && self.moved == other.moved
    }

    /// The balance in fixed point of the steps from `first` to `self` in single precision: the
    /// cells' amounts less those of `first` less the units booked in between ([`EmulatedState::
    /// moved`]), 0 where every unit a step moves between cells leaves one cell as it enters the
    /// other (a device's `fixed_balance`).
    pub fn fixed_balance(&self, first: &EmulatedState) -> i128 {
        let total = |s: &EmulatedState| s.amount.iter().map(|&a| i128::from(a)).sum::<i128>();
        total(self) - total(first) - (self.moved - first.moved)
    }
}

/// The largest change of a cut value in a pass: from the value the other parts read in the pass
/// to the new one.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Change {
    /// The largest absolute change in mM.
    pub abs: f64,
    /// The largest change relative to the larger magnitude of the two values.
    pub rel: f64,
}

impl Change {
    /// The change from `old` to `new`, values that differ in their bits: relative to the larger
    /// magnitude, 0 between the zeros of the two signs (the only values of different bits that
    /// are equal), never NaN.
    fn of(new: f64, old: f64) -> Change {
        let abs = (new - old).abs();
        let rel = if abs == 0.0 {
            0.0
        } else {
            abs / new.abs().max(old.abs())
        };
        Change { abs, rel }
    }

    /// The larger of `self` and `other` in each of the two.
    fn max(self, other: Change) -> Change {
        Change {
            abs: self.abs.max(other.abs),
            rel: self.rel.max(other.rel),
        }
    }
}

/// The passes of one emulated step.
#[derive(Debug, Clone, PartialEq)]
pub struct StepPasses {
    /// The passes until no cut value changed: the last changed none.
    pub passes: u32,
    /// The largest change of a cut value in each pass, in their order.
    pub changes: Vec<Change>,
}

impl StepPasses {
    /// The passes of a step that stops after the first pass whose largest relative change of a
    /// cut value is below `rel` (at most [`StepPasses::passes`]).
    pub fn within(&self, rel: f64) -> u32 {
        (self.changes.iter().position(|c| c.rel < rel)).map_or(self.passes, |k| k as u32 + 1)
    }
}

/// The sweep of a transport plan cut by a partition, emulated on the CPU in a precision.
#[derive(Debug)]
pub struct PartedSweep<'a> {
    /// The plan, with its step.
    plan: &'a TransportPlan,
    /// Whether the values are `float` (single) or double.
    single: bool,
    /// The parts.
    parts: usize,
    /// The copies of each node: one on every part with the trees in the chain, one with the
    /// trees apart ([`Partition::trees_apart`]).
    copies: usize,
    /// With the trees apart, the phase of each node in a pass ([`phase_of`]): 0 for a node swept
    /// before the tissue (A and P, [`super::swept_before`]), 2 for one swept after it; empty with
    /// the trees in the chain.
    node_phase: Vec<u8>,
    /// With the trees apart the wavefronts of each phase's cells (the inflow trees' nodes, the
    /// tissue, the draining trees' nodes) of the order with the trees apart (the plan's own,
    /// [`TransportPlan::trees_apart`], else [`TreesApart::with_drains`]); empty with the trees in
    /// the chain.
    phase_fronts: Vec<Vec<Vec<u32>>>,
    /// The part of each tissue cell.
    part: Vec<u32>,
    /// The slots another part reads from the pass before: a tissue cell across a tissue face,
    /// or across a ball link into a node (whose copies are on every part); with the trees apart
    /// a tissue cell draining into an A or P node and a V node feeding a tissue cell.
    cut: Vec<u32>,
    /// Whether each slot is in `cut`.
    is_cut: Vec<bool>,
    /// The fixed point of single precision, `None` in double.
    fixed: Option<Fixed>,
    /// The implicit diffusion after the sweep, `None` where the field does not diffuse.
    diffusion: Option<Mutex<DiffusionSteps>>,
}

/// The working arrays of [`PartedSweep::passes`], kept from step to step and from partition to
/// partition: per slot (a tissue cell, or a node's copy on a part) its value in the last two
/// passes where it differs from the one-card step's, stamped with the pass, and the buckets of
/// the slots to compute by their depth in the order.
#[derive(Debug)]
pub struct PassScratch {
    /// The values of the passes, the pass `g` in `values[g % 2]`.
    values: [Vec<AtomicU64>; 2],
    /// The pass that wrote each slot's value in `values`.
    stamps: [Vec<AtomicU32>; 2],
    /// The pass that queued each slot last.
    queued: Vec<u32>,
    /// The slots to compute in a pass, by their depth.
    buckets: Vec<Vec<usize>>,
    /// The last pass of all the steps so far: the stamps of a new step are above it.
    pass: u32,
}

impl PassScratch {
    /// The value of `slot` in the layer `layer` where the pass `stamp` wrote it, else `whole`, the
    /// one-card step's.
    fn value_in(&self, layer: usize, stamp: u32, slot: usize, whole: f64) -> f64 {
        if self.stamps[layer][slot].load(Ordering::Relaxed) == stamp {
            f64::from_bits(self.values[layer][slot].load(Ordering::Relaxed))
        } else {
            whole
        }
    }

    /// The working arrays for `slots` slots and an order of `depth` wavefronts.
    pub fn new(slots: usize, depth: usize) -> PassScratch {
        let atomic64 = || (0..slots).map(|_| AtomicU64::new(0)).collect::<Vec<_>>();
        let atomic32 = || (0..slots).map(|_| AtomicU32::new(0)).collect::<Vec<_>>();
        PassScratch {
            values: [atomic64(), atomic64()],
            stamps: [atomic32(), atomic32()],
            queued: vec![0; slots],
            buckets: vec![Vec::new(); depth],
            pass: 0,
        }
    }
}

impl<'a> PartedSweep<'a> {
    /// The sweep of `plan` cut by `partition` in `precision` (single or double), and the
    /// diffusion after it.
    ///
    /// Errors: [`VoxelError::Contract`] for a partition of another grid and, in single precision,
    /// a plan whose fixed point is refused (`transport::gpu::fixed_scale`); those of
    /// [`crate::transport::Diffusion::new`].
    pub fn new(
        plan: &'a TransportPlan,
        partition: &Partition,
        precision: Precision,
    ) -> Result<PartedSweep<'a>, VoxelError> {
        if partition.dims() != plan.dims {
            return Err(VoxelError::Contract(ContractError::Invalid(format!(
                "a partition of a grid of {:?} voxels for a plan of {:?}",
                partition.dims(),
                plan.dims
            ))));
        }
        let parts = partition.parts();
        let layer_part = partition.layer_parts();
        let a = partition.axis().index();
        let [nx, ny, _] = plan.dims;
        let stride = [1, nx, nx * ny][a];
        let tissue_cells = plan.tissue_cells;
        let nodes = plan.cells() - tissue_cells;
        let mut part = vec![0u32; tissue_cells];
        for (v, &c) in plan.voxel_cell.iter().enumerate() {
            if c != crate::transport::plan::NONE {
                part[c as usize] = layer_part[v / stride % plan.dims[a]] as u32;
            }
        }
        let apart = partition.has_trees_apart();
        let node_phase: Vec<u8> = match apart {
            true => (tissue_cells..plan.cells())
                .map(|c| phase_of(plan, c) as u8)
                .collect(),
            false => Vec::new(),
        };
        let copies = if apart { 1 } else { parts };
        // The phases' wavefronts of the order with the trees apart, the plan's own where it
        // takes them apart; else a flow against the phases read from the pass before.
        let phase_fronts: Vec<Vec<Vec<u32>>> = match apart {
            true => {
                let built;
                let order = match plan.trees_apart() {
                    Some(order) => order,
                    None => {
                        built = TreesApart::with_drains(plan, &Spatial::of(plan)?);
                        &built
                    }
                };
                let fronts = [
                    order.inflow_fronts(),
                    order.tissue_fronts(),
                    order.draining_fronts(),
                ];
                (fronts.into_iter())
                    .map(|range| order.fronts(range).map(<[u32]>::to_vec).collect())
                    .collect()
            }
            false => Vec::new(),
        };
        // A cell is a cut value where a cell reads it as upwind from the pass before: with the
        // trees in the chain a tissue cell another part reads (a node's copies are on every
        // part), with the trees apart also a tissue cell an A or P node reads and a V node a
        // tissue cell reads.
        let read_across = |u: usize| -> bool {
            let mut across = false;
            if u < tissue_cells {
                let (faces, _) = plan.row(u);
                for &f in faces {
                    let face = &plan.faces[f as usize];
                    let down = face.down as usize;
                    if face.up as usize == u && face.flow > 0.0 {
                        across |= down >= tissue_cells || part[down] != part[u];
                    }
                }
                plan.well_links_of(u, |link, _| {
                    // Into the node.
                    if link.q < 0.0 {
                        across |= !apart || node_phase[link.node as usize] == 0;
                    }
                });
                across && (parts > 1 || apart)
            } else if apart && node_phase[u - tissue_cells] == 2 {
                // Into the voxel.
                plan.well_links_of(u, |link, _| across |= link.q > 0.0);
                across
            } else {
                false
            }
        };
        // The slots are the cells where a node has one copy, and only those can be cut values.
        let cut_cells = if apart { plan.cells() } else { tissue_cells };
        let cut: Vec<u32> = (0..cut_cells as u32)
            .into_par_iter()
            .filter(|&u| read_across(u as usize))
            .collect();
        let mut is_cut = vec![false; tissue_cells + nodes * copies];
        for &u in &cut {
            is_cut[u as usize] = true;
        }
        let single = precision == Precision::Single;
        let fixed = match single {
            true => Some(Fixed::new(plan, fixed_scale(&FixedBounds::of_plan(plan))?)),
            false => None,
        };
        let diffusion = DiffusionSteps::new(plan, precision)?.map(Mutex::new);
        Ok(PartedSweep {
            plan,
            single,
            parts,
            copies,
            node_phase,
            phase_fronts,
            part,
            cut,
            is_cut,
            fixed,
            diffusion,
        })
    }

    /// The exponent `e` of the fixed point of single precision, a unit `2^-e` mM um^3: a
    /// device's for the plan's flows (`transport::gpu::fixed_scale`); `None` in double.
    pub fn scale(&self) -> Option<i32> {
        self.fixed.as_ref().map(|f| f.e)
    }

    /// In single precision the least denominator `S + h q_out` in float of the tissue cells at the
    /// step `h` as a device's sweep computes it, which must be above 0 (a device refuses the step
    /// where it is not); `None` in double.
    pub fn least_denominator(&self, h: f64) -> Option<f64> {
        let fixed = self.fixed.as_ref()?;
        Some(f64::from(fixed.least_denominator(self.plan, h as f32)))
    }

    /// The state at the plan's initial value, rounded to `float` in single precision, with its
    /// amounts in fixed point.
    pub fn initial(&self) -> EmulatedState {
        let cells = self.plan.cells();
        self.with_values(vec![self.round(self.plan.initial); cells])
    }

    /// The state of the values `u` (rounded as they are held), its amounts in fixed point in
    /// single precision (`rint(2^e S u)`, a device's state set).
    pub fn with_values(&self, u: Vec<f64>) -> EmulatedState {
        let u: Vec<f64> = u.into_iter().map(|x| self.round(x)).collect();
        let amount = match &self.fixed {
            Some(fixed) => fixed.amounts_of(self.plan, &u),
            None => Vec::new(),
        };
        EmulatedState {
            u,
            amount,
            moved: 0,
        }
    }

    /// The cut values: the slots a cell reads from the pass before. The tissue cells another part
    /// reads, and with the trees apart also the ball voxels draining into an A or P node and the
    /// V nodes feeding a voxel.
    pub fn cut_values(&self) -> usize {
        self.cut.len()
    }

    /// The slots of the sweep: the tissue cells and a copy of each node on each part (one copy
    /// with the trees apart).
    pub fn slots(&self) -> usize {
        self.plan.tissue_cells + (self.plan.cells() - self.plan.tissue_cells) * self.copies
    }

    /// The slot of the cell `c` as part `q` reads it: a tissue cell's own, a node's copy on `q`
    /// (its one copy with the trees apart).
    #[inline]
    fn slot_of(&self, c: usize, q: usize) -> usize {
        let tissue_cells = self.plan.tissue_cells;
        if c < tissue_cells || self.copies == 1 {
            c
        } else {
            tissue_cells + (c - tissue_cells) * self.copies + q
        }
    }

    /// The phase of the cell `c` in a pass with the trees apart: 0 for an A or P node, 1 for a
    /// tissue cell, 2 for another node; 1 for every cell with the trees in the chain.
    fn phase(&self, c: usize) -> u8 {
        let tissue_cells = self.plan.tissue_cells;
        if c < tissue_cells || self.node_phase.is_empty() {
            1
        } else {
            self.node_phase[c - tissue_cells]
        }
    }

    /// Whether the slot of the cell `c` on part `q` reads its upwind cell `u` at its value of
    /// the same pass, else at the pass before's: a cell swept before it in the pass (an upwind
    /// cell of its own part, a node's copy on its part; with the trees apart an A or P node read
    /// by the tissue, a tissue cell read by a V node), not one swept after it (a tissue cell of
    /// another part; with the trees apart a tissue cell draining into an A or P node, a V node
    /// feeding a tissue cell).
    #[inline]
    fn reads_ahead(&self, c: usize, q: usize, u: usize) -> bool {
        let tissue_cells = self.plan.tissue_cells;
        if self.node_phase.is_empty() {
            // The trees in the chain: every cell in one phase.
            return u >= tissue_cells || self.part[u] as usize == q;
        }
        let (pc, pu) = (self.phase(c), self.phase(u));
        if pc != pu {
            pu < pc
        } else if u < tissue_cells {
            self.part[u] as usize == q
        } else {
            true
        }
    }

    /// Calls `f` with each slot that reads the slot `slot` (of the cell `c` on part `q`) as
    /// upwind and whether it reads it in the same pass: the slots of the cells `c` flows into,
    /// a node's copies on every part, those of a node's copy on `q` alone reading it.
    fn reader_slots(&self, slot: usize, mut f: impl FnMut(usize, bool)) {
        let tissue_cells = self.plan.tissue_cells;
        let (c, q) = self.cell_of_slot(slot);
        let alone = c < tissue_cells || self.copies == 1;
        self.readers(c, |r| {
            if r < tissue_cells {
                let p = self.part[r] as usize;
                if alone || p == q {
                    f(r, self.reads_ahead(r, p, c));
                }
            } else {
                for p in 0..self.copies {
                    if alone || p == q {
                        f(self.slot_of(r, p), self.reads_ahead(r, p, c));
                    }
                }
            }
        });
    }

    /// `x` as a value is held: rounded to `float` in single precision.
    fn round(&self, x: f64) -> f64 {
        if self.single { x as f32 as f64 } else { x }
    }

    /// The state after the step of `h` s from `t` from `state`, its passes and its diffusion: the
    /// sweep ([`PartedSweep::sweep`]), then the diffusion on the whole grid, what it took and
    /// moved returned with the step (`None` where the field does not diffuse) and booked nowhere,
    /// so a step taken twice gives the same results. The diffusion's vectors are working arrays
    /// the steps share, one step at a time.
    ///
    /// Errors: those of [`PartedSweep::sweep`] and of the diffusion
    /// ([`crate::transport::Diffusion::step`]).
    pub fn step(
        &self,
        state: &EmulatedState,
        t: f64,
        h: f64,
    ) -> Result<(EmulatedState, StepPasses, Option<DiffusedStep>), VoxelError> {
        let (mut next, passes) = self.sweep(state, t, h)?;
        let diffused = match &self.diffusion {
            Some(diffusion) => {
                let mut diffusion = diffusion.lock().unwrap_or_else(|e| e.into_inner());
                let tissue = self.plan.tissue_cells;
                Some(match self.fixed {
                    Some(_) => diffusion.diffuse_fixed(
                        self.plan,
                        &mut next.u,
                        &mut next.amount[..tissue],
                        t,
                        h,
                    )?,
                    None => diffusion.diffuse(self.plan, &mut next.u, t, h)?,
                })
            }
            None => None,
        };
        Ok((next, passes, diffused))
    }

    /// The state after the sweep of the step of `h` s from `t` from `state`, without the
    /// diffusion, and its passes.
    ///
    /// Errors: [`VoxelError::Solver`] for more than [`MAX_EMULATED_PASSES`] passes.
    pub fn sweep(
        &self,
        state: &EmulatedState,
        t: f64,
        h: f64,
    ) -> Result<(EmulatedState, StepPasses), VoxelError> {
        let plan = self.plan;
        let end: Vec<f64> = plan.boundaries.iter().map(|b| b.inflow.at(t + h)).collect();
        let p = self.parts;
        let slots = self.slots();
        let cur: Vec<AtomicU64> = (0..slots).map(|_| AtomicU64::new(0)).collect();
        // The value of each slot in the pass before, the step's start before the first.
        let mut prev: Vec<f64> = (0..slots)
            .into_par_iter()
            .map(|s| state.u[self.cell_of_slot(s).0])
            .collect();
        let mut changes = Vec::new();
        loop {
            self.pass(state, &prev, &cur, h, &end);
            let load = |c: usize| f64::from_bits(cur[c].load(Ordering::Relaxed));
            let (changed, change) = (self.cut.par_iter())
                .map(|&u| {
                    let (new, old) = (load(u as usize), prev[u as usize]);
                    if new.to_bits() == old.to_bits() {
                        (false, Change::default())
                    } else {
                        (true, Change::of(new, old))
                    }
                })
                .reduce(
                    || (false, Change::default()),
                    |a, b| (a.0 || b.0, a.1.max(b.1)),
                );
            changes.push(change);
            if !changed {
                break;
            }
            if changes.len() as u32 >= MAX_EMULATED_PASSES {
                return Err(VoxelError::Solver(format!(
                    "the emulated sweep of {p} parts did not settle in {MAX_EMULATED_PASSES} passes"
                )));
            }
            (prev.par_iter_mut().enumerate()).for_each(|(c, v)| *v = load(c));
        }
        // The node's copy on part 0 (every copy is alike once nothing changes).
        let take = |a: &[AtomicU64]| -> Vec<f64> {
            (0..plan.cells())
                .into_par_iter()
                .map(|c| f64::from_bits(a[self.slot_of(c, 0)].load(Ordering::Relaxed)))
                .collect()
        };
        let u = take(&cur);
        let (amount, moved) = match &self.fixed {
            Some(fixed) => fixed.book(plan, &state.u, &u, &state.amount, &floats(&end), h as f32),
            None => (Vec::new(), 0),
        };
        let next = EmulatedState {
            u,
            amount,
            moved: state.moved + moved,
        };
        let passes = StepPasses {
            passes: changes.len() as u32,
            changes,
        };
        Ok((next, passes))
    }

    /// One pass of every part's sweep from `state` with the cut values `prev`, writing each
    /// tissue cell's and each node copy's new value to `cur`. With the trees apart the pass sweeps
    /// the inflow trees' nodes, sums the tissue cells' in-flows from their nodes (the pass before
    /// the tissue), sweeps the tissue, sums the draining trees' nodes' in-flows from their balls
    /// (the pass after it) and sweeps those nodes, each read as [`PartedSweep::reads_ahead`]
    /// says.
    fn pass(&self, state: &EmulatedState, prev: &[f64], cur: &[AtomicU64], h: f64, end: &[f64]) {
        let plan = self.plan;
        let tissue_cells = plan.tissue_cells;
        let load = |s: usize| f64::from_bits(cur[s].load(Ordering::Relaxed));
        // The new value of the upwind cell `u` as the cell `c` on part `q` reads it.
        let ahead = |c: usize, q: usize, u: usize| -> f64 {
            let s = self.slot_of(u, q);
            if self.reads_ahead(c, q, u) {
                load(s)
            } else {
                prev[s]
            }
        };
        let end_f = floats(end);
        let sweep = |fronts: &mut dyn Iterator<Item = &[u32]>, summed: &Summed| {
            let cell = |c: usize, q: usize, slot: usize, rows: &mut Rows| {
                let ahead = |u| ahead(c, q, u);
                let value = self.new_value(state, c, ahead, end, &end_f, h, rows, summed);
                cur[slot].store(value.to_bits(), Ordering::Relaxed);
            };
            let run = |rows: &mut Rows, cells: &[u32]| {
                for &c in cells {
                    let c = c as usize;
                    if c < tissue_cells {
                        cell(c, self.part[c] as usize, c, rows);
                    } else {
                        for q in 0..self.copies {
                            cell(c, q, self.slot_of(c, q), rows);
                        }
                    }
                }
            };
            for cells in fronts {
                if cells.len() <= CELLS_PER_TASK {
                    run(&mut Rows::default(), cells);
                } else {
                    cells
                        .par_chunks(CELLS_PER_TASK)
                        .for_each_init(Rows::default, run);
                }
            }
        };
        if self.phase_fronts.is_empty() {
            let order = plan.order();
            let mut fronts = (0..order.depth()).map(|d| order.wavefront(d));
            sweep(&mut fronts, &Summed::default());
            return;
        }
        let fronts = |phase: usize| self.phase_fronts[phase].iter().map(Vec::as_slice);
        sweep(&mut fronts(0), &Summed::default());
        let summed = self.links_before(&ahead, h);
        sweep(&mut fronts(1), &summed);
        let summed = self.balls_after(state, &ahead, h, summed);
        sweep(&mut fronts(2), &summed);
    }

    /// The pass before the tissue with the trees apart: each tissue cell's in-flows from the nodes
    /// of its well links, `ahead(c, q, u)` the new value of the cell `u` as the cell `c` on part
    /// `q` reads it, in double [`link_in_flow`]'s, in single [`Fixed::links_in`]'s.
    fn links_before(&self, ahead: &(impl Fn(usize, usize, usize) -> f64 + Sync), h: f64) -> Summed {
        let plan = self.plan;
        let mut summed = Summed::default();
        if plan.wells.is_none() {
            return summed;
        }
        let cells = 0..plan.tissue_cells;
        match &self.fixed {
            Some(fixed) => {
                let k = fixed.k(h as f32);
                summed.links_single = Some(
                    (cells.into_par_iter())
                        .map(|c| {
                            let q = self.part[c] as usize;
                            let ahead = |u: usize| ahead(c, q, u) as f32;
                            fixed.links_in(plan, c, &ahead, k, &mut |_, _| {})
                        })
                        .collect(),
                );
            }
            None => {
                summed.links = Some(
                    (cells.into_par_iter())
                        .map(|c| {
                            let q = self.part[c] as usize;
                            link_in_flow(plan, c, &|u| ahead(c, q, u), &|x| x)
                        })
                        .collect(),
                );
            }
        }
        summed
    }

    /// The pass after the tissue with the trees apart: the in-flows of each draining tree's node
    /// from its balls, `ahead(c, q, u)` as in [`PartedSweep::links_before`], into `summed`: in
    /// double per well ([`ball_in_flow`]), in single per node ([`Fixed::ball_in`]).
    fn balls_after(
        &self,
        state: &EmulatedState,
        ahead: &(impl Fn(usize, usize, usize) -> f64 + Sync),
        h: f64,
        mut summed: Summed,
    ) -> Summed {
        let plan = self.plan;
        let Some(wells) = &plan.wells else {
            return summed;
        };
        let tissue_cells = plan.tissue_cells;
        let draining = |c: usize| self.phase(c) == 2;
        match &self.fixed {
            Some(fixed) => {
                let k = fixed.k(h as f32);
                summed.balls_single = Some(
                    (tissue_cells..plan.cells())
                        .into_par_iter()
                        .map(|c| match draining(c) {
                            true => {
                                let ahead = |u: usize| ahead(c, 0, u) as f32;
                                let uc = state.u[c] as f32;
                                fixed.ball_in(plan, c, uc, &ahead, k, &mut |_, _| {})
                            }
                            false => BallIn::default(),
                        })
                        .collect(),
                );
            }
            None => {
                let all = wells.wells.wells();
                summed.balls = Some(
                    (0..all.len())
                        .into_par_iter()
                        .map_init(Rows::default, |rows, w| {
                            let c = tissue_cells + all[w].node as usize;
                            if !draining(c) {
                                return [0.0; 2];
                            }
                            let ahead = |u: usize| ahead(c, 0, u);
                            ball_in_flow(plan, w, &ahead, &|x| x, rows, &Whole)
                        })
                        .collect(),
                );
            }
        }
        summed
    }

    /// The passes of the step of `h` s from `t` from `state`, whose one-card sweep gave `next`
    /// ([`PartedSweep::sweep`] of a whole partition): the passes and changes of
    /// [`PartedSweep::sweep`], computed only where a pass's values differ from `next`.
    ///
    /// A pass's value of a slot differs from the one-card step's only downstream of a cut value
    /// that differs from it: the passes start from the cut values whose value at `t` is not their
    /// new one, compute the slots reading them in the order's depth, and go on downstream from
    /// each slot whose new value differs, within its part. The values of the cut after a pass are
    /// those of the slots computed and the one-card step's elsewhere.
    ///
    /// Errors: [`VoxelError::Solver`] for more than [`MAX_EMULATED_PASSES`] passes.
    pub fn passes(
        &self,
        scratch: &mut PassScratch,
        state: &EmulatedState,
        next: &EmulatedState,
        t: f64,
        h: f64,
    ) -> Result<StepPasses, VoxelError> {
        self.passes_with(scratch, state, next, t, h, |_, _| {})
    }

    /// [`PartedSweep::passes`], calling `computed(pass, cell)` with each slot's cell the pass
    /// `pass` (1 for the step's first) computes, on the calling thread: the cells whose value in
    /// a pass may differ from the one-card step's, every cell whose value changes from one pass
    /// to the next among those of the two passes.
    ///
    /// Errors: those of [`PartedSweep::passes`].
    #[allow(clippy::too_many_arguments)]
    pub fn passes_with(
        &self,
        scratch: &mut PassScratch,
        state: &EmulatedState,
        next: &EmulatedState,
        t: f64,
        h: f64,
        mut computed: impl FnMut(u32, usize),
    ) -> Result<StepPasses, VoxelError> {
        let plan = self.plan;
        let end: Vec<f64> = plan.boundaries.iter().map(|b| b.inflow.at(t + h)).collect();
        let p = self.parts;
        let whole = &next.u;
        // A pass of its own for the cut values at `t`, which no earlier step stamped.
        let end_f = floats(&end);
        let first = scratch.pass + 1;
        // The cut values at `t` that differ from their new ones: the values the first pass reads
        // from the pass before, as the pass `first`'s. A cut value is a slot of its cell alone.
        let mut deviating: Vec<usize> = (self.cut.par_iter())
            .map(|&u| u as usize)
            .filter(|&u| state.u[u].to_bits() != whole[u].to_bits())
            .collect();
        {
            let layer = (first % 2) as usize;
            for &u in &deviating {
                scratch.values[layer][u].store(state.u[u].to_bits(), Ordering::Relaxed);
                scratch.stamps[layer][u].store(first, Ordering::Relaxed);
            }
        }
        let mut changes = Vec::new();
        loop {
            let pass = first + changes.len() as u32 + 1;
            let (cur, prev) = ((pass % 2) as usize, ((pass - 1) % 2) as usize);
            // The slots reading the deviating cut values from the pass before.
            let mut queue: Vec<usize> = Vec::new();
            for &u in deviating.iter().filter(|&&u| self.is_cut[u]) {
                self.reader_slots(u, |r, ahead| {
                    if !ahead {
                        queue.push(r);
                    }
                });
            }
            let mut computed_slots: Vec<usize> = Vec::new();
            self.enqueue(scratch, pass, queue);
            let mut d = 0;
            while d < scratch.buckets.len() {
                if scratch.buckets[d].is_empty() {
                    d += 1;
                    continue;
                }
                let bucket = std::mem::take(&mut scratch.buckets[d]);
                for &slot in &bucket {
                    computed(pass - first, self.cell_of_slot(slot).0);
                }
                let scratch_ref = &*scratch;
                let value_in =
                    |layer, stamp, slot, c| scratch_ref.value_in(layer, stamp, slot, whole[c]);
                // Computes `slot`; where its value differs from the one-card step's, adds it to
                // `found.0` and the slots reading it in the same pass to `found.1`.
                let work = |rows: &mut Rows, found: &mut (Vec<usize>, Vec<usize>), slot: usize| {
                    let (c, q) = self.cell_of_slot(slot);
                    let ahead = |u: usize| -> f64 {
                        let s = self.slot_of(u, q);
                        if self.reads_ahead(c, q, u) {
                            value_in(cur, pass, s, u)
                        } else {
                            value_in(prev, pass - 1, s, u)
                        }
                    };
                    let inline = &Summed::default();
                    let value = self.new_value(state, c, ahead, &end, &end_f, h, rows, inline);
                    if value.to_bits() == whole[c].to_bits() {
                        return;
                    }
                    scratch_ref.values[cur][slot].store(value.to_bits(), Ordering::Relaxed);
                    scratch_ref.stamps[cur][slot].store(pass, Ordering::Relaxed);
                    found.0.push(slot);
                    self.reader_slots(slot, |r, ahead| {
                        if ahead {
                            found.1.push(r);
                        }
                    });
                };
                let found: Vec<(Vec<usize>, Vec<usize>)> = (bucket.par_chunks(CELLS_PER_TASK))
                    .map_init(Rows::default, |rows, chunk| {
                        let mut found = (Vec::new(), Vec::new());
                        for &slot in chunk {
                            work(rows, &mut found, slot);
                        }
                        found
                    })
                    .collect();
                for (slots, readers) in found {
                    computed_slots.extend(slots);
                    self.enqueue(scratch, pass, readers);
                }
                d += 1;
            }
            // The cut values that changed in the pass: among those that differ from the one-card
            // step's after it or before it.
            let value_in = |layer, stamp, slot: usize| {
                let c = self.cell_of_slot(slot).0;
                scratch.value_in(layer, stamp, slot, whole[c])
            };
            let change = (computed_slots.iter().chain(&deviating))
                .filter(|&&u| self.is_cut[u])
                .map(|&u| (value_in(cur, pass, u), value_in(prev, pass - 1, u)))
                .filter(|(new, old)| new.to_bits() != old.to_bits())
                .fold(None, |acc: Option<Change>, (new, old)| {
                    Some(acc.unwrap_or_default().max(Change::of(new, old)))
                });
            changes.push(change.unwrap_or_default());
            if change.is_none() {
                scratch.pass = pass;
                break;
            }
            if changes.len() as u32 >= MAX_EMULATED_PASSES {
                // The stamps of this step's passes stay below those of the scratch's next step.
                scratch.pass = pass;
                return Err(VoxelError::Solver(format!(
                    "the emulated sweep of {p} parts did not settle in {MAX_EMULATED_PASSES} passes"
                )));
            }
            deviating = computed_slots;
        }
        Ok(StepPasses {
            passes: changes.len() as u32,
            changes,
        })
    }

    /// Queues `slots` for the pass `pass` in the buckets of their depth, each once.
    fn enqueue(&self, scratch: &mut PassScratch, pass: u32, slots: Vec<usize>) {
        let order = self.plan.order();
        for slot in slots {
            if scratch.queued[slot] != pass {
                scratch.queued[slot] = pass;
                let (c, _) = self.cell_of_slot(slot);
                scratch.buckets[order.depth_of(c) as usize].push(slot);
            }
        }
    }

    /// The cell and the part of the slot `slot`.
    fn cell_of_slot(&self, slot: usize) -> (usize, usize) {
        let tissue_cells = self.plan.tissue_cells;
        if slot < tissue_cells {
            (slot, self.part[slot] as usize)
        } else {
            let n = slot - tissue_cells;
            (tissue_cells + n / self.copies, n % self.copies)
        }
    }

    /// Calls `f` with each cell the cell `c` flows into: the downwind cells of its faces and
    /// edges, and of its well links (into the node from a voxel, into a voxel from a node).
    fn readers(&self, c: usize, mut f: impl FnMut(usize)) {
        let plan = self.plan;
        let (faces, _) = plan.row(c);
        for &f_ in faces {
            let face = &plan.faces[f_ as usize];
            if face.up as usize == c && face.flow > 0.0 {
                f(face.down as usize);
            }
        }
        plan.well_links_of(c, |link, node| {
            if (node && link.q > 0.0) || (!node && link.q < 0.0) {
                f(plan.other_cell(&link, node) as usize);
            }
        });
    }

    /// The new value of the cell `c` after the step `h` from `state`, `ahead` the new value of a
    /// cell upwind of it, the boundaries' inflow at the step's end `end` (in single precision as
    /// floats, `end_f`), the in-flows the passes before and after the tissue summed as `summed`
    /// holds them (each summed by the cell where it holds none): the CPU's in double, a device's
    /// in single ([`Fixed::value`]).
    #[allow(clippy::too_many_arguments)]
    fn new_value(
        &self,
        state: &EmulatedState,
        c: usize,
        ahead: impl Fn(usize) -> f64,
        end: &[f64],
        end_f: &[f32],
        h: f64,
        rows: &mut Rows,
        summed: &Summed,
    ) -> f64 {
        let plan = self.plan;
        let tissue_cells = plan.tissue_cells;
        match &self.fixed {
            Some(fixed) => {
                let old = |o: usize| state.u[o] as f32;
                let ahead = |u: usize| ahead(u) as f32;
                let links = (summed.links_single.as_ref())
                    .filter(|_| c < tissue_cells)
                    .map(|links| links[c]);
                let ball = c
                    .checked_sub(tissue_cells)
                    .and_then(|n| summed.balls_single.as_ref().map(|balls| balls[n]));
                let (amount, h) = (state.amount[c], h as f32);
                let value = fixed.value(plan, c, amount, &old, &ahead, end_f, h, links, ball);
                f64::from(value)
            }
            None => {
                let old = |o: usize| state.u[o];
                let s = sums_in(plan, c, old, ahead, |x| x, end, rows, summed);
                new_value(state.u[c], plan.storage[c], s, h)
            }
        }
    }
}

/// The in-flows the passes before and after the tissue sum with the trees apart, which the cells
/// then read instead of summing them; each `None` where its cells sum their own (the trees in the
/// chain, the inflow trees' phase, the passes' recomputation, the other precision, no wells).
#[derive(Debug, Default)]
struct Summed {
    /// In double, each tissue cell's in-flows `[q, q u']` from its nodes ([`link_in_flow`]).
    links: Option<Vec<[f64; 2]>>,
    /// In double, each well's in-flows `[q, q u']` from its ball into its node, the draining
    /// trees' wells' ([`ball_in_flow`]).
    balls: Option<Vec<[f64; 2]>>,
    /// In single, each tissue cell's in-flows from its nodes ([`Fixed::links_in`]).
    links_single: Option<Vec<LinksIn>>,
    /// In single, each node's in-flows from its balls, the draining trees' nodes'
    /// ([`Fixed::ball_in`]).
    balls_single: Option<Vec<BallIn>>,
}

impl LinkSums for Summed {
    fn own(&self, _: u64) -> bool {
        true
    }

    fn received(&self, well: usize, k: usize) -> [f64; 2] {
        unreachable!("segment {k} of well {well}: the emulation's are its own")
    }

    fn links(&self, c: usize) -> Option<[f64; 2]> {
        self.links.as_ref().map(|links| links[c])
    }

    fn ball(&self, w: usize) -> Option<[f64; 2]> {
        self.balls.as_ref().map(|balls| balls[w])
    }
}

/// `values` rounded to float, as a device in single precision holds the boundaries' inflows.
fn floats(values: &[f64]) -> Vec<f32> {
    values.iter().map(|&x| x as f32).collect()
}
