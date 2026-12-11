//! The sweep order of a transport plan ([`SweepOrder`]): its cells in wavefronts of their depth in
//! the upwind graph of the flows, each cell after every cell upwind of it.
//!
//! Every flow of the transport, a tissue face's, an edge's and a well link's (with the series
//! conductance of its terminal), is `g (p_a - p_b)` with `g > 0` of one pressure field, the
//! perfusion's; the beads and the roots are boundaries, no cells. A flow therefore runs from a
//! cell of a higher pressure to one of a lower, and the upwind graph, an edge from each cell to
//! every cell its flows run into, is acyclic: visited by falling pressure, every cell comes
//! after the cells upwind of it. The depth of a cell is the longest upwind path into it, 0 for a
//! cell nothing flows into, and the cells of one depth, a wavefront, depend on cells of earlier
//! wavefronts alone: a sweep in this order solves the implicit upwind transport exactly, one
//! wavefront at a time. The flows' directions are read from the plan's flows, which the
//! perfusion computed from the same stored pressures (in double) as the order compares; a flow
//! whose direction disagrees with them is refused ([`VoxelError::Cycle`]).
//!
//! Within a wavefront the tissue cells follow the Morton order of their voxels (`morton`),
//! then the nodes ascending: the cells a warp of the device's sweep takes together lie close in
//! the grid, so their neighbours' values, their bins of the wells' balls and their nodes are
//! shared (`docs/methods/voxel/transport.md`). No cell's value depends on the order within its
//! wavefront.

use std::cmp::Ordering::Greater;
use std::ops::Range;
use std::time::Instant;

use rayon::prelude::*;
use vessels::TreeId;

use super::plan::{NONE, TransportPlan};
use crate::VoxelError;
use crate::partition::Partition;
use crate::perfusion::PerfusionSolution;
use contracts::ContractError;

/// The cells of a transport plan in wavefronts of their depth in the upwind graph of its flows:
/// the reference order of the implicit sweep, which every device's order must equal.
///
/// The order is built in two passes. The cells are sorted by their pressure `p_c`, a tissue
/// cell's its voxel's ([`PerfusionSolution::tissue_pa`]), a node's its node's
/// ([`PerfusionSolution::node_pa`]): by `p_c` descending and then by the cell ascending, a total
/// order (`f64::total_cmp`), on the threads of the rayon pool. Then, in that order, each cell's
/// depth is one more than the greatest depth of the cells upwind of it (the cells of its faces
/// and well links whose flow into it is above 0), 0 where there are none; an upwind cell whose
/// pressure is not above the cell's is refused. The wavefront `d` holds the cells of depth `d`:
/// the tissue cells by the Morton key of their voxel (`morton`), then the nodes ascending.
#[derive(Debug, Clone)]
pub struct SweepOrder {
    /// The depth of each cell.
    depth: Vec<u32>,
    /// The cells by depth and then in the order of a wavefront ([`spatial_order`]): the
    /// wavefront `d` is `cells[offsets[d]..offsets[d + 1]]`.
    cells: Vec<u32>,
    /// Where each wavefront starts in `cells`, and the end of the last.
    offsets: Vec<usize>,
    /// The runs of nodes of an order with node runs ([`SweepOrder::with_node_runs`]), each a
    /// range of `cells` within one wavefront; empty for an order whose every cell is swept alone.
    runs: Vec<Range<usize>>,
    /// The wall-clock times of the passes that built the order.
    times: OrderTimes,
}

/// The wall-clock times in s of the passes that built a [`SweepOrder`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrderTimes {
    /// Gathering the cells' pressures and sorting the cells by them, on the threads of the rayon
    /// pool.
    pub sort: f64,
    /// The depths of the cells in the sorted order, on one thread, and the wavefronts.
    pub depth: f64,
}

impl SweepOrder {
    /// The sweep order of `plan`'s cells for the flows of `plan`, which `flow` (the perfusion
    /// solution the plan was built of) drives, as [`TransportPlan::new`] builds it at its end
    /// ([`TransportPlan::order`]): the cells sorted by the pressures of `flow`, then
    /// each cell's depth from the cells upwind of it over its faces and well links. The boundary
    /// faces (beads and roots) join no two cells and add no edge; a field without advection has
    /// no flow, and every cell is in the one wavefront.
    ///
    /// Errors: [`VoxelError::Cycle`] for a flow above 0 from a cell whose pressure is not above
    /// its downwind cell's (a flow against the pressures, which would close a cycle), naming
    /// the first such flow met in the order; [`VoxelError::Contract`] for pressures of `flow`
    /// that are not those of the plan's problem (their lengths).
    pub(crate) fn new(
        plan: &TransportPlan,
        flow: &PerfusionSolution,
        spatial: &Spatial,
    ) -> Result<SweepOrder, VoxelError> {
        let sorting = Instant::now();
        let pressures = pressures(plan, flow)?;
        let visit = visit_order(&pressures);
        let sort = sorting.elapsed().as_secs_f64() + spatial.time;
        let deepening = Instant::now();
        let depth = depths(plan, &visit, Some(&pressures), |_| true)?;
        drop(visit);
        drop(pressures);
        let (cells, offsets) = wavefronts(&depth, &spatial.cells);
        let times = OrderTimes {
            sort,
            depth: deepening.elapsed().as_secs_f64(),
        };
        Ok(SweepOrder {
            depth,
            cells,
            offsets,
            runs: Vec::new(),
            times,
        })
    }

    /// The sweep order of the part `part` of `partition` for the flows of `plan`, which `flow`
    /// drives: the part's tissue cells (those of its layers along the partition's axis) and every
    /// node, each cell's depth the longest upwind path into it through cells of the part alone.
    /// The cells are visited as the plan's own order visits them, by the pressures of `flow`; an
    /// upwind cell of another part counts for no depth, its value arriving across a cut
    /// ([`crate::transport::Transport::on_parts`]). A cell of no wavefront has the depth
    /// `u32::MAX` ([`SweepOrder::depth_of`]).
    ///
    /// Errors: [`VoxelError::Cycle`] for a flow against the pressures of `flow`, as the plan's own
    /// order refuses it; [`VoxelError::Contract`] for pressures of `flow` that are not those of
    /// the plan's problem, a partition of another grid, a part not below its parts and a
    /// partition with the trees apart ([`Partition::trees_apart`]: its parts take the order of the
    /// trees apart, [`TreesApart`], of their own cells).
    pub fn of_part(
        plan: &TransportPlan,
        flow: &PerfusionSolution,
        partition: &Partition,
        part: usize,
    ) -> Result<SweepOrder, VoxelError> {
        if partition.dims() != plan.dims || part >= partition.parts() {
            return Err(VoxelError::Contract(ContractError::Invalid(format!(
                "part {part} of a partition of {} parts of a grid of {:?} voxels for a plan of \
                 {:?}",
                partition.parts(),
                partition.dims(),
                plan.dims
            ))));
        }
        super::refuse_trees_apart(partition)?;
        let tissue_part = tissue_parts(plan, partition);
        let member = |c: usize| c >= plan.tissue_cells || tissue_part[c] as usize == part;
        SweepOrder::of_members(plan, flow, member, &spatial_order(plan)?)
    }

    /// [`SweepOrder::of_part`] of the part `part` whose tissue cells are those of `tissue_part`
    /// (the part of each tissue cell, [`tissue_parts`]), its cells visited in the order of
    /// `plan`'s own ([`TransportPlan::order`]), each after the cells upwind of it, without the
    /// pressures: the same wavefronts, each in the order of `spatial` (the plan's
    /// [`spatial_order`], which the caller sorts once for all the parts).
    pub(crate) fn of_part_in_plan(
        plan: &TransportPlan,
        tissue_part: &[u32],
        spatial: &[u32],
        part: usize,
    ) -> SweepOrder {
        let member = |c: usize| c >= plan.tissue_cells || tissue_part[c] as usize == part;
        let visit: Vec<u32> = (plan.order.cells().iter().copied())
            .filter(|&c| member(c as usize))
            .collect();
        let depth = depths(plan, &visit, None, member)
            .expect("without the pressures no upwind cell is refused");
        let (cells, offsets) = wavefronts(&depth, spatial);
        SweepOrder {
            depth,
            cells,
            offsets,
            runs: Vec::new(),
            times: OrderTimes {
                sort: 0.0,
                depth: 0.0,
            },
        }
    }

    /// The sweep order of the nodes of the tree `tree` alone for the flows of `plan`, which `flow`
    /// drives: each node's depth the longest upwind path into it through nodes of that tree, the
    /// tissue and the other trees' nodes in no wavefront (depth `u32::MAX`), the wavefronts' nodes
    /// ascending. The order of a tree swept apart from the tissue
    /// ([`crate::partition::Partition::trees_apart`]).
    ///
    /// Errors: those of [`TransportPlan::new`]'s order: [`VoxelError::Cycle`] for a flow against
    /// the pressures, [`VoxelError::Contract`] for pressures not of the plan's problem.
    pub fn of_tree(
        plan: &TransportPlan,
        flow: &PerfusionSolution,
        tree: TreeId,
    ) -> Result<SweepOrder, VoxelError> {
        let tissue_cells = plan.tissue_cells;
        let member = |c: usize| c >= tissue_cells && plan.node_tree[c - tissue_cells] == tree;
        let nodes: Vec<u32> = (tissue_cells..plan.cells()).map(|c| c as u32).collect();
        SweepOrder::of_members(plan, flow, member, &nodes)
    }

    /// The sweep order of the tissue cells alone for the flows of `plan`, which `flow` drives:
    /// each tissue cell's depth the longest upwind path into it through tissue cells, the nodes
    /// in no wavefront (depth `u32::MAX`), each wavefront in the Morton order of its voxels. The
    /// order of the tissue swept apart from the trees
    /// ([`crate::partition::Partition::trees_apart`]).
    ///
    /// Errors: those of [`TransportPlan::new`]'s order: [`VoxelError::Cycle`] for a flow against
    /// the pressures, [`VoxelError::Contract`] for pressures not of the plan's problem.
    pub fn of_tissue(
        plan: &TransportPlan,
        flow: &PerfusionSolution,
    ) -> Result<SweepOrder, VoxelError> {
        let tissue_cells = plan.tissue_cells;
        let spatial = spatial_order(plan)?;
        SweepOrder::of_members(plan, flow, |c| c < tissue_cells, &spatial)
    }

    /// The order of the cells `member` keeps, visited by the pressures of `flow`, each one's
    /// depth from its upwind cells that `member` keeps, each wavefront in the order of `spatial`.
    fn of_members(
        plan: &TransportPlan,
        flow: &PerfusionSolution,
        member: impl Fn(usize) -> bool,
        spatial: &[u32],
    ) -> Result<SweepOrder, VoxelError> {
        let sorting = Instant::now();
        let pressures = pressures(plan, flow)?;
        let mut visit = visit_order(&pressures);
        visit.retain(|&c| member(c as usize));
        let sort = sorting.elapsed().as_secs_f64();
        let deepening = Instant::now();
        let depth = depths(plan, &visit, Some(&pressures), member)?;
        let (cells, offsets) = wavefronts(&depth, spatial);
        let times = OrderTimes {
            sort,
            depth: deepening.elapsed().as_secs_f64(),
        };
        Ok(SweepOrder {
            depth,
            cells,
            offsets,
            runs: Vec::new(),
            times,
        })
    }

    /// The sweep order of `plan`'s cells with runs of nodes: a node whose only upwind node is `m`
    /// continues `m`'s run in `m`'s wavefront, swept after `m` by the same thread, where no other
    /// upwind cell holds it back,
    ///
    /// ```text
    /// depth(n) = max(depth(m), max over other upwind u: depth(u) + 1)
    /// ```
    ///
    /// and starts a run of its own where one does (`depth(n) > depth(m)`); every other cell's depth
    /// is one more than its deepest upwind cell's (0 without one), the runs' depths counted, so the
    /// cells below a run lie shallower than in [`TransportPlan::order`]: that is the gain. A run
    /// holds every node reached from its first over such links (a node whose only upwind node
    /// branches continues it too), in the order of the pressures, which sweeps each after its
    /// upwind nodes. A wavefront holds its tissue cells in the Morton order of their voxels, then
    /// its runs by their first node ascending ([`SweepOrder::node_runs`]).
    ///
    /// Errors: those of [`TransportPlan::new`]'s order: [`VoxelError::Cycle`] for a flow against
    /// the pressures, [`VoxelError::Contract`] for pressures not of the plan's problem.
    pub fn with_node_runs(
        plan: &TransportPlan,
        flow: &PerfusionSolution,
    ) -> Result<SweepOrder, VoxelError> {
        SweepOrder::with_runs(plan, flow, false)
    }

    /// [`SweepOrder::with_node_runs`] with runs along the chains of the trees alone: a node
    /// continues the run of its only upwind node `m` only where it is also `m`'s only downwind
    /// node, so that a run follows the pieces of one vessel segment and stops at a branching,
    /// and one thread sweeps at most the pieces between two branchings, not a whole subtree.
    ///
    /// Errors: those of [`TransportPlan::new`]'s order: [`VoxelError::Cycle`] for a flow against
    /// the pressures, [`VoxelError::Contract`] for pressures not of the plan's problem.
    pub fn with_node_chains(
        plan: &TransportPlan,
        flow: &PerfusionSolution,
    ) -> Result<SweepOrder, VoxelError> {
        SweepOrder::with_runs(plan, flow, true)
    }

    /// The order with runs of nodes, along the chains of the trees alone where `chains`
    /// ([`SweepOrder::with_node_runs`], [`SweepOrder::with_node_chains`]).
    fn with_runs(
        plan: &TransportPlan,
        flow: &PerfusionSolution,
        chains: bool,
    ) -> Result<SweepOrder, VoxelError> {
        let sorting = Instant::now();
        let pressures = pressures(plan, flow)?;
        let visit = visit_order(&pressures);
        let sort = sorting.elapsed().as_secs_f64();
        let deepening = Instant::now();
        let (depth, head) = run_depths(plan, &visit, &pressures, chains)?;
        drop(pressures);
        let tissue_cells = plan.tissue_cells;
        // The tissue cells' wavefronts in the Morton order.
        let spatial = spatial_order(plan)?;
        let tissue_depth: Vec<u32> = (depth.iter().enumerate())
            .map(|(c, &d)| if c < tissue_cells { d } else { NONE })
            .collect();
        let (tissue, tissue_offsets) = wavefronts(&tissue_depth, &spatial);
        drop(tissue_depth);
        // The runs by their wavefront, then their first node; each run's nodes in the visit.
        let mut firsts: Vec<(u32, u32)> = (tissue_cells..plan.cells())
            .filter(|&c| head[c - tissue_cells] as usize == c)
            .map(|c| (depth[c], c as u32))
            .collect();
        firsts.sort_unstable();
        let mut length = vec![0usize; plan.cells() - tissue_cells];
        for c in tissue_cells..plan.cells() {
            length[head[c - tissue_cells] as usize - tissue_cells] += 1;
        }
        let fronts = (depth.iter().max()).map_or(0, |&d| d as usize + 1);
        let fronts = fronts.max(tissue_offsets.len() - 1);
        let mut cells = Vec::with_capacity(plan.cells());
        let mut offsets = Vec::with_capacity(fronts + 1);
        let mut runs = Vec::with_capacity(firsts.len());
        // Where each run's next node goes in `cells`.
        let mut next = vec![0usize; plan.cells() - tissue_cells];
        let mut first = firsts.iter().peekable();
        for d in 0..fronts {
            offsets.push(cells.len());
            if d + 1 < tissue_offsets.len() {
                cells.extend_from_slice(&tissue[tissue_offsets[d]..tissue_offsets[d + 1]]);
            }
            while let Some(&(_, c)) = first.next_if(|&&(e, _)| e as usize == d) {
                let n = c as usize - tissue_cells;
                next[n] = cells.len();
                runs.push(cells.len()..cells.len() + length[n]);
                cells.resize(cells.len() + length[n], 0);
            }
        }
        offsets.push(cells.len());
        for &c in &visit {
            let c = c as usize;
            if c >= tissue_cells {
                let at = &mut next[head[c - tissue_cells] as usize - tissue_cells];
                cells[*at] = c as u32;
                *at += 1;
            }
        }
        let times = OrderTimes {
            sort,
            depth: deepening.elapsed().as_secs_f64(),
        };
        Ok(SweepOrder {
            depth,
            cells,
            offsets,
            runs,
            times,
        })
    }

    /// The order of no cells, which a plan holds until it has built its own.
    pub(crate) fn empty() -> SweepOrder {
        SweepOrder {
            depth: Vec::new(),
            cells: Vec::new(),
            offsets: vec![0],
            runs: Vec::new(),
            times: OrderTimes {
                sort: 0.0,
                depth: 0.0,
            },
        }
    }

    /// The number of wavefronts `D`: one more than the greatest depth of a cell (0 for a plan
    /// without cells).
    pub fn depth(&self) -> usize {
        self.offsets.len() - 1
    }

    /// The cells of depth `d`, the tissue cells by the Morton key of their voxel (`morton`),
    /// then the nodes ascending.
    ///
    /// # Panics
    ///
    /// Where `d` is not below [`SweepOrder::depth`].
    pub fn wavefront(&self, d: usize) -> &[u32] {
        &self.cells[self.offsets[d]..self.offsets[d + 1]]
    }

    /// The cells by wavefront, each wavefront's in the order of [`SweepOrder::wavefront`]: the
    /// wavefronts one after the other.
    pub fn cells(&self) -> &[u32] {
        &self.cells
    }

    /// The depth of the cell `c`: the length of the longest upwind path into it; `u32::MAX` for a
    /// cell of another part ([`SweepOrder::of_part`]).
    ///
    /// # Panics
    ///
    /// Where `c` is no cell of the plan.
    pub fn depth_of(&self, c: usize) -> u32 {
        self.depth[c]
    }

    /// The runs of nodes of an order with node runs ([`SweepOrder::with_node_runs`]), each a
    /// range of [`SweepOrder::cells`] within one wavefront that one thread sweeps in its order,
    /// by wavefront and then by their first node; empty for an order whose every cell is swept
    /// alone.
    pub fn node_runs(&self) -> &[Range<usize>] {
        &self.runs
    }

    /// The cells of each wavefront one thread sweeps after one another: the longest of its runs
    /// of nodes ([`SweepOrder::node_runs`]), 1 for a wavefront of cells swept alone.
    pub fn longest_runs(&self) -> Vec<usize> {
        let mut longest = vec![1usize; self.depth()];
        for run in &self.runs {
            let d = self.offsets.partition_point(|&o| o <= run.start) - 1;
            longest[d] = longest[d].max(run.len());
        }
        longest
    }

    /// The cells of each wavefront.
    pub fn wavefront_sizes(&self) -> Vec<u64> {
        (self.offsets.windows(2))
            .map(|w| (w[1] - w[0]) as u64)
            .collect()
    }

    /// The number of cells of the largest wavefront.
    pub fn largest_wavefront(&self) -> usize {
        (self.offsets.windows(2))
            .map(|w| w[1] - w[0])
            .max()
            .unwrap_or(0)
    }

    /// The wall-clock times of the passes that built the order.
    pub fn times(&self) -> OrderTimes {
        self.times
    }
}

/// The phases of a sweep with the trees apart ([`TreesApart`]): the nodes of the inflow trees,
/// the tissue, the nodes of the draining trees.
const PHASES: usize = 3;

/// The phase of the cell `c` of `plan` in a sweep with the trees apart: 0 for a node of an
/// inflow tree (A or P, [`crate::partition::swept_before`]), 1 for a tissue cell, 2 for a node of
/// a draining tree (V, and B in the bile phase).
pub(crate) fn phase_of(plan: &TransportPlan, c: usize) -> usize {
    if c < plan.tissue_cells {
        1
    } else if crate::partition::swept_before(plan.node_tree[c - plan.tissue_cells]) {
        0
    } else {
        2
    }
}

/// The order of a sweep with the trees apart from the tissue: the nodes of the inflow trees (A
/// and P) first, each one's depth from the upwind nodes of those trees; then the tissue cells,
/// each one's depth from its upwind tissue cells; then the nodes of the draining trees (V, and B
/// in the bile phase), each one's depth from their upwind nodes. One [`SweepOrder`] holds the
/// three in turn, the tissue's wavefronts after the inflow trees' and the draining trees' after
/// the tissue's, each wavefront in the order of the plan's (the tissue cells by the Morton key of
/// their voxel, the nodes ascending).
///
/// The well links run between the phases: a tissue cell's in-flows from the inflow trees' nodes
/// are summed in a pass before the tissue's wavefronts, which then sweep without the links, and
/// the draining trees' nodes' in-flows from their balls in a pass after them
/// (`docs/methods/voxel/transport.md`, "The trees and the chain"). The order holds only where
/// every flow runs from an earlier phase or the same one: no tissue cell drains into a node of
/// an inflow tree, and no node of a draining tree feeds a tissue cell. Where one does, the sweep
/// keeps the trees in the chain ([`TransportPlan::order`]), with the links on it.
#[derive(Debug, Clone)]
pub struct TreesApart {
    /// The order: the inflow trees' wavefronts, the tissue's, the draining trees'.
    order: SweepOrder,
    /// The first wavefront of the tissue and of the draining trees in `order`.
    starts: [usize; 2],
}

impl TreesApart {
    /// The order of `plan`'s cells with the trees apart, built from its own order
    /// ([`TransportPlan::order`]) without the pressures, each wavefront in the order of `spatial`
    /// (the plan's own order's, its sort's time the order's); `None` where a flow runs against
    /// the phases (a tissue cell draining into a node of an inflow tree, a node of a draining
    /// tree feeding a tissue cell), whose sweep keeps the trees in the chain.
    pub(crate) fn of_plan(plan: &TransportPlan, spatial: &Spatial) -> Option<TreesApart> {
        TreesApart::of_members(plan, |_| true, spatial)
    }

    /// [`TreesApart::of_plan`] of the cells `member` keeps, each one's depth from its upwind cells
    /// of its own phase that `member` keeps, each wavefront in the order of `spatial`; `None`
    /// where a flow into one of them runs against the phases, from a cell `member` keeps or not.
    pub(crate) fn of_members(
        plan: &TransportPlan,
        member: impl Fn(usize) -> bool,
        spatial: &Spatial,
    ) -> Option<TreesApart> {
        let started = Instant::now();
        let mut depth = vec![NONE; plan.cells()];
        let mut fronts = [0u32; PHASES];
        // The plan's order visits each cell after the cells upwind of it.
        for &c in plan.order.cells() {
            let c = c as usize;
            if !member(c) {
                continue;
            }
            let phase = phase_of(plan, c);
            let (mut deepest, mut against) = (None::<u32>, false);
            each_upwind(plan, c, |u| {
                let u = u as usize;
                let up = phase_of(plan, u);
                against |= up > phase;
                if up == phase && member(u) {
                    deepest = Some(deepest.map_or(depth[u], |d| d.max(depth[u])));
                }
            });
            if against {
                return None;
            }
            let d = deepest.map_or(0, |d| d + 1);
            depth[c] = d;
            fronts[phase] = fronts[phase].max(d + 1);
        }
        // Each phase's wavefronts after the earlier phases'.
        let first = [0, fronts[0], fronts[0] + fronts[1]];
        for (c, d) in depth.iter_mut().enumerate() {
            if *d != NONE {
                *d += first[phase_of(plan, c)];
            }
        }
        let (cells, mut offsets) = wavefronts(&depth, &spatial.cells);
        // A last phase without cells leaves its wavefronts out of `wavefronts`' count.
        let all = (first[2] + fronts[2]) as usize;
        offsets.resize(all + 1, cells.len());
        let order = SweepOrder {
            depth,
            cells,
            offsets,
            runs: Vec::new(),
            times: OrderTimes {
                sort: spatial.time,
                depth: started.elapsed().as_secs_f64(),
            },
        };
        Some(TreesApart {
            order,
            starts: [first[1] as usize, first[2] as usize],
        })
    }

    /// The order: the inflow trees' wavefronts, then the tissue's, then the draining trees'.
    pub fn order(&self) -> &SweepOrder {
        &self.order
    }

    /// The wavefronts of the nodes of the inflow trees (A and P) in [`TreesApart::order`].
    pub fn inflow_fronts(&self) -> Range<usize> {
        0..self.starts[0]
    }

    /// The wavefronts of the tissue cells in [`TreesApart::order`].
    pub fn tissue_fronts(&self) -> Range<usize> {
        self.starts[0]..self.starts[1]
    }

    /// The wavefronts of the nodes of the draining trees (V, and B in the bile phase) in
    /// [`TreesApart::order`].
    pub fn draining_fronts(&self) -> Range<usize> {
        self.starts[1]..self.order.depth()
    }

    /// The cells of the wavefronts `fronts` of [`TreesApart::order`], one after the other.
    pub(crate) fn fronts(&self, fronts: Range<usize>) -> impl Iterator<Item = &[u32]> {
        fronts.map(|d| self.order.wavefront(d))
    }
}

/// The pressure of each cell of `plan` in Pa: a tissue cell's its voxel's in `flow`, a node's its
/// node's.
fn pressures(plan: &TransportPlan, flow: &PerfusionSolution) -> Result<Vec<f64>, VoxelError> {
    let nodes = plan.cells() - plan.tissue_cells;
    let tissue_ok = plan.tissue_cells == 0 || flow.tissue_pa.len() == plan.voxel_cell.len();
    if !tissue_ok || flow.node_pa.len() != nodes {
        return Err(VoxelError::Contract(ContractError::Invalid(format!(
            "the perfusion solution is not that of the plan's problem: {} voxel and {} node \
             pressures for {} voxels and {nodes} nodes",
            flow.tissue_pa.len(),
            flow.node_pa.len(),
            plan.voxel_cell.len()
        ))));
    }
    let mut pressures: Vec<f64> = if plan.tissue_cells == 0 {
        Vec::new()
    } else {
        (plan.voxel_cell.par_iter().zip(&flow.tissue_pa[..]))
            .filter_map(|(&c, &p)| (c != NONE).then_some(p))
            .collect()
    };
    debug_assert_eq!(
        pressures.len(),
        plan.tissue_cells,
        "a voxel per tissue cell"
    );
    pressures.extend_from_slice(&flow.node_pa);
    Ok(pressures)
}

/// The cells by `pressures` descending and then by the cell ascending, sorted on the threads of
/// the rayon pool.
pub(crate) fn visit_order(pressures: &[f64]) -> Vec<u32> {
    let mut keys: Vec<(f64, u32)> = (pressures.par_iter().enumerate())
        .map(|(c, &p)| (p, c as u32))
        .collect();
    keys.par_sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    keys.into_par_iter().map(|(_, c)| c).collect()
}

/// The depth of each cell of `plan` that `member` keeps, the cells visited in the order `visit`,
/// each after the cells upwind of it: one more than the greatest depth of its upwind cells that
/// `member` keeps, 0 without one; [`NONE`] for a cell `member` leaves out. With the `pressures`,
/// `visit` falls by them and an upwind cell whose pressure is not above the cell's is refused.
fn depths(
    plan: &TransportPlan,
    visit: &[u32],
    pressures: Option<&[f64]>,
    member: impl Fn(usize) -> bool,
) -> Result<Vec<u32>, VoxelError> {
    let mut depth = vec![NONE; plan.cells()];
    for &c in visit {
        let c = c as usize;
        let mut deepest: Option<u32> = None;
        // The first upwind cell whose pressure is not above the cell's.
        let mut against: Option<u32> = None;
        let mut upwind = |u: u32| {
            // Not above: below, equal or no number.
            let above = |p: &[f64]| p[u as usize].partial_cmp(&p[c]) == Some(Greater);
            if pressures.is_some_and(|p| !above(p)) {
                if against.is_none() {
                    against = Some(u);
                }
            } else if member(u as usize) {
                let d = depth[u as usize];
                deepest = Some(deepest.map_or(d, |e| e.max(d)));
            }
        };
        each_upwind(plan, c, &mut upwind);
        if let (Some(u), Some(p)) = (against, pressures) {
            return Err(VoxelError::Cycle {
                up: name(plan, u as usize),
                down: name(plan, c),
                up_pa: p[u as usize],
                down_pa: p[c],
            });
        }
        depth[c] = deepest.map_or(0, |d| d + 1);
    }
    Ok(depth)
}

/// Calls `upwind` with each cell upwind of the cell `c` of `plan`, whose flow into `c` is above
/// 0: over its tissue faces and edges, then over its well links (into a node from a voxel of its
/// ball, into a voxel from a node), in the order of its row.
fn each_upwind(plan: &TransportPlan, c: usize, mut upwind: impl FnMut(u32)) {
    let (faces, _) = plan.row(c);
    for &f in faces {
        let face = &plan.faces[f as usize];
        if face.down as usize == c && face.flow > 0.0 {
            upwind(face.up);
        }
    }
    plan.well_links_of(c, |link, node| {
        // Into the node where the flow runs from the voxel, into the voxel where it runs from
        // the node.
        if (node && link.q < 0.0) || (!node && link.q > 0.0) {
            upwind(plan.other_cell(&link, node));
        }
    });
}

/// The depth of each cell of `plan` with runs of nodes ([`SweepOrder::with_node_runs`]), the
/// cells visited in the order `visit`, falling by `pressures`, and the first node of each node's
/// run (the node itself where it starts one), by node.
fn run_depths(
    plan: &TransportPlan,
    visit: &[u32],
    pressures: &[f64],
    chains: bool,
) -> Result<(Vec<u32>, Vec<u32>), VoxelError> {
    let tissue_cells = plan.tissue_cells;
    // Where `chains`, the downwind nodes of each node over its edges.
    let mut downwind = vec![
        0u32;
        if chains {
            plan.cells() - tissue_cells
        } else {
            0
        }
    ];
    if chains {
        for face in &plan.faces[plan.tissue_faces..] {
            if face.flow > 0.0 {
                downwind[face.up as usize - tissue_cells] += 1;
            }
        }
    }
    let mut depth = vec![NONE; plan.cells()];
    let mut head = vec![NONE; plan.cells() - tissue_cells];
    for &c in visit {
        let c = c as usize;
        // The deepest upwind cell but the one upwind node, that node, and whether there are
        // several upwind nodes.
        let mut deepest: Option<u32> = None;
        let mut only: Option<u32> = None;
        let mut several = false;
        let mut against: Option<u32> = None;
        let mut upwind = |u: u32| {
            if pressures[u as usize].partial_cmp(&pressures[c]) != Some(Greater) {
                if against.is_none() {
                    against = Some(u);
                }
                return;
            }
            if c >= tissue_cells && u as usize >= tissue_cells && !several {
                match only {
                    None => return only = Some(u),
                    Some(m) if m == u => return,
                    Some(m) => {
                        // The first upwind node counts as any other.
                        several = true;
                        let d = depth[m as usize];
                        deepest = Some(deepest.map_or(d, |e| e.max(d)));
                    }
                }
            }
            let d = depth[u as usize];
            deepest = Some(deepest.map_or(d, |e| e.max(d)));
        };
        let (faces, _) = plan.row(c);
        for &f in faces {
            let face = &plan.faces[f as usize];
            if face.down as usize == c && face.flow > 0.0 {
                upwind(face.up);
            }
        }
        plan.well_links_of(c, |link, node| {
            if (node && link.q < 0.0) || (!node && link.q > 0.0) {
                upwind(plan.other_cell(&link, node));
            }
        });
        if let Some(u) = against {
            return Err(VoxelError::Cycle {
                up: name(plan, u as usize),
                down: name(plan, c),
                up_pa: pressures[u as usize],
                down_pa: pressures[c],
            });
        }
        let others = deepest.map(|d| d + 1);
        match (only, several) {
            (Some(m), false) => {
                let m = m as usize;
                // Along the chains a node after a branching starts a run of its own, after `m`.
                let alone = !chains || downwind[m - tissue_cells] == 1;
                let after_m = if alone { depth[m] } else { depth[m] + 1 };
                let d = others.map_or(after_m, |o| o.max(after_m));
                depth[c] = d;
                head[c - tissue_cells] = if d == depth[m] {
                    head[m - tissue_cells]
                } else {
                    c as u32
                };
            }
            _ => {
                depth[c] = others.unwrap_or(0);
                if c >= tissue_cells {
                    head[c - tissue_cells] = c as u32;
                }
            }
        }
    }
    Ok((depth, head))
}

/// The time in ms of a chain of wavefronts whose fronts hold `fronts[d]` cells each, by the fit
/// of a wavefront's time `a + b c` (`docs/methods/voxel/transport.md`, "The wavefront chain"):
/// `sum_d (a + b c_d)` with `a_us` in us per wavefront and `b_ns` in ns per cell.
pub fn chain_model(a_us: f64, b_ns: f64, fronts: &[u64]) -> f64 {
    let cells: u64 = fronts.iter().sum();
    (a_us * fronts.len() as f64 + b_ns * 1e-3 * cells as f64) * 1e-3
}

/// The most voxels along an axis of a grid whose voxels take Morton keys ([`morton`]): 2^21,
/// indices of 21 bits.
pub(crate) const MORTON_AXIS: usize = 1 << 21;

/// The Morton key of the voxel `(i, j, k)`: the bits of `i`, `j` and `k` interleaved, bit `b` of
/// `i` at `3 b`, of `j` at `3 b + 1`, of `k` at `3 b + 2`: voxels close in the grid are close in
/// the key (`plan.cu`'s `morton`). `None` for an index at or above [`MORTON_AXIS`], whose bits
/// past the 21st no key holds.
pub(crate) fn morton(ijk: [usize; 3]) -> Option<u64> {
    if ijk.iter().any(|&x| x >= MORTON_AXIS) {
        return None;
    }
    let [i, j, k] = ijk.map(spread);
    Some(i | j << 1 | k << 2)
}

/// The 21 bits of `x` (below [`MORTON_AXIS`]), each moved to three times its place.
fn spread(x: usize) -> u64 {
    let mut x = x as u64;
    x = (x | x << 32) & 0x1f_0000_0000_ffff;
    x = (x | x << 16) & 0x1f_0000_ff00_00ff;
    x = (x | x << 8) & 0x100f_00f0_0f00_f00f;
    x = (x | x << 4) & 0x10c3_0c30_c30c_30c3;
    x = (x | x << 2) & 0x1249_2492_4924_9249;
    x
}

/// The index whose bits are every third bit of `key` from its lowest: [`spread`] undone.
fn gather(key: u64) -> usize {
    let mut x = key & 0x1249_2492_4924_9249;
    x = (x | x >> 2) & 0x10c3_0c30_c30c_30c3;
    x = (x | x >> 4) & 0x100f_00f0_0f00_f00f;
    x = (x | x >> 8) & 0x1f_0000_ff00_00ff;
    x = (x | x >> 16) & 0x1f_0000_0000_ffff;
    x = (x | x >> 32) & 0x1f_ffff;
    x as usize
}

/// Refuses a grid of `dims` whose voxels take no Morton key ([`morton`]): more voxels along an
/// axis than [`MORTON_AXIS`].
///
/// Errors: [`VoxelError::Capacity`] naming the axis's voxels and the limit.
pub(crate) fn check_morton(dims: [usize; 3]) -> Result<(), VoxelError> {
    let most = dims.into_iter().max().unwrap_or(0);
    if most > MORTON_AXIS {
        return Err(VoxelError::Capacity {
            what: "voxels along an axis".into(),
            count: most as u64,
            limit: MORTON_AXIS as u64,
            within: "the Morton key of a voxel, which orders each wavefront, holds",
        });
    }
    Ok(())
}

/// The cells of `plan` in the order of the cells of a wavefront: the tissue cells by the Morton
/// key of their voxel ([`morton`]), then the nodes ascending. The keys, distinct per voxel, are
/// computed once and sorted on the threads of the rayon pool (8 bytes per tissue cell), each
/// voxel read back from its key.
///
/// Errors: [`VoxelError::Capacity`] for a grid of more voxels along an axis than [`MORTON_AXIS`]
/// ([`check_morton`]).
pub(crate) fn spatial_order(plan: &TransportPlan) -> Result<Vec<u32>, VoxelError> {
    Ok(Spatial::of(plan)?.cells)
}

/// The order of a wavefront's cells ([`spatial_order`]) and the wall-clock time in s of its sort,
/// which the orders built from it record ([`OrderTimes::sort`]).
pub(crate) struct Spatial {
    /// The cells.
    pub(crate) cells: Vec<u32>,
    /// The time of the sort.
    pub(crate) time: f64,
}

impl Spatial {
    /// The order of `plan`'s cells in a wavefront, timed.
    ///
    /// Errors: those of [`spatial_order`].
    pub(crate) fn of(plan: &TransportPlan) -> Result<Spatial, VoxelError> {
        let sorting = Instant::now();
        let cells = spatial_cells(plan)?;
        Ok(Spatial {
            cells,
            time: sorting.elapsed().as_secs_f64(),
        })
    }
}

/// [`spatial_order`].
fn spatial_cells(plan: &TransportPlan) -> Result<Vec<u32>, VoxelError> {
    check_morton(plan.dims)?;
    let [nx, ny, _] = plan.dims;
    let key = |v: usize| morton([v % nx, (v / nx) % ny, v / (nx * ny)]);
    let mut keys: Vec<u64> = (plan.voxel_cell.par_iter().enumerate())
        .filter_map(|(v, &c)| (c != NONE).then(|| key(v).expect("checked dims")))
        .collect();
    keys.par_sort_unstable();
    let voxel = |key: u64| gather(key) + nx * (gather(key >> 1) + ny * gather(key >> 2));
    Ok((keys.par_iter().map(|&k| plan.voxel_cell[voxel(k)]))
        .chain(
            (plan.tissue_cells..plan.cells())
                .into_par_iter()
                .map(|c| c as u32),
        )
        .collect())
}

/// The cells by `depth` and then in the order of `spatial` (every cell once, [`spatial_order`]),
/// those of the depth [`NONE`] left out, and where each depth's start (and the end of the last):
/// a counting sort.
fn wavefronts(depth: &[u32], spatial: &[u32]) -> (Vec<u32>, Vec<usize>) {
    let kept = || depth.iter().filter(|&&d| d != NONE);
    let count = kept().max().map_or(0, |&d| d as usize + 1);
    let mut offsets = vec![0usize; count + 1];
    for &d in kept() {
        offsets[d as usize + 1] += 1;
    }
    for d in 0..count {
        offsets[d + 1] += offsets[d];
    }
    let mut next = offsets.clone();
    let mut cells = vec![0u32; offsets[count]];
    for &c in spatial {
        let d = depth[c as usize];
        if d != NONE {
            let at = &mut next[d as usize];
            cells[*at] = c;
            *at += 1;
        }
    }
    (cells, offsets)
}

/// The part of `partition` of each tissue cell of `plan`, that of its voxel's layer along the
/// partition's axis, on the threads of the rayon pool.
pub(crate) fn tissue_parts(plan: &TransportPlan, partition: &Partition) -> Vec<u32> {
    let [nx, ny, _] = plan.dims;
    let a = partition.axis().index();
    let (stride, layers) = ([1, nx, nx * ny][a], plan.dims[a]);
    let layer_parts = partition.layer_parts();
    (plan.voxel_cell.par_iter().enumerate())
        .filter(|&(_, &c)| c != NONE)
        .map(|(v, _)| layer_parts[v / stride % layers] as u32)
        .collect()
}

/// The name of the cell `c` of `plan`: `voxel [i, j, k]` for a tissue cell, `node n` for a node.
fn name(plan: &TransportPlan, c: usize) -> String {
    if c >= plan.tissue_cells {
        return format!("node {}", c - plan.tissue_cells);
    }
    let v = (plan.voxel_cell.iter())
        .position(|&cell| cell as usize == c)
        .expect("a voxel per tissue cell");
    let [i, j, k] = crate::grid::ijk(plan.dims, v);
    format!("voxel [{i}, {j}, {k}]")
}

#[cfg(test)]
mod tests {
    use super::{MORTON_AXIS, check_morton, gather, morton};

    #[test]
    fn the_morton_key_interleaves_the_bits_of_the_three_indices() {
        // Each bit `b` of i, j and k at 3 b, 3 b + 1 and 3 b + 2, up to 2^21 - 1 along each
        // axis, the key a bit at a time.
        let naive = |ijk: [usize; 3]| {
            (0..21).fold(0u64, |key, b| {
                (0..3).fold(key, |key, axis| {
                    key | ((ijk[axis] as u64 >> b) & 1) << (3 * b + axis)
                })
            })
        };
        let top = (1 << 21) - 1;
        for ijk in [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [5, 9, 3],
            [top, 0, top],
        ] {
            assert_eq!(morton(ijk), Some(naive(ijk)), "{ijk:?}");
        }
        assert_eq!(morton([top, top, top]), Some((1 << 63) - 1));
        for n in 0..4096usize {
            let ijk = [n * 2_654_435_761 % top, n * 40_503 % top, n * 977 % top];
            let key = morton(ijk).unwrap();
            assert_eq!(key, naive(ijk), "{ijk:?}");
            // Each index read back from the key.
            assert_eq!([gather(key), gather(key >> 1), gather(key >> 2)], ijk);
        }
    }

    #[test]
    fn the_morton_key_refuses_an_index_of_2_to_the_21_and_above() {
        // An index of 2^21 has a 22nd bit, which the key would drop: no key, where masking it
        // would give the voxel (0, j, k) a second voxel's key.
        for ijk in [
            [MORTON_AXIS, 0, 0],
            [0, MORTON_AXIS, 0],
            [0, 0, MORTON_AXIS + 5],
        ] {
            assert_eq!(morton(ijk), None, "{ijk:?}");
        }
        assert!(morton([MORTON_AXIS - 1, 0, 0]).is_some());
        // A grid of 2^21 voxels along an axis takes keys, one more does not.
        assert!(check_morton([MORTON_AXIS, 1, 1]).is_ok());
        let error = check_morton([1, MORTON_AXIS + 1, 1])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("2097153 voxels along an axis, more than the 2097152"),
            "{error}"
        );
    }
}
