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
use std::time::Instant;

use rayon::prelude::*;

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
    ) -> Result<SweepOrder, VoxelError> {
        let sorting = Instant::now();
        let pressures = pressures(plan, flow)?;
        let visit = visit_order(&pressures);
        let sort = sorting.elapsed().as_secs_f64();
        let deepening = Instant::now();
        let depth = depths(plan, &visit, Some(&pressures), |_| true)?;
        drop(visit);
        drop(pressures);
        let (cells, offsets) = wavefronts(&depth, &spatial_order(plan));
        let times = OrderTimes {
            sort,
            depth: deepening.elapsed().as_secs_f64(),
        };
        Ok(SweepOrder {
            depth,
            cells,
            offsets,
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
    /// the plan's problem, a partition of another grid or a part not below its parts.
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
        let sorting = Instant::now();
        let tissue_part = tissue_parts(plan, partition);
        let member = |c: usize| c >= plan.tissue_cells || tissue_part[c] as usize == part;
        let pressures = pressures(plan, flow)?;
        let mut visit = visit_order(&pressures);
        visit.retain(|&c| member(c as usize));
        let sort = sorting.elapsed().as_secs_f64();
        let deepening = Instant::now();
        let depth = depths(plan, &visit, Some(&pressures), member)?;
        let (cells, offsets) = wavefronts(&depth, &spatial_order(plan));
        let times = OrderTimes {
            sort,
            depth: deepening.elapsed().as_secs_f64(),
        };
        Ok(SweepOrder {
            depth,
            cells,
            offsets,
            times,
        })
    }

    /// [`SweepOrder::of_part`] of the part `part` whose tissue cells are those of `tissue_part`
    /// (the part of each tissue cell, [`tissue_parts`]), its cells visited in the order of
    /// `plan`'s own ([`TransportPlan::order`]), each after the cells upwind of it, without the
    /// pressures: the same wavefronts.
    pub(crate) fn of_part_in_plan(
        plan: &TransportPlan,
        tissue_part: &[u32],
        part: usize,
    ) -> SweepOrder {
        let member = |c: usize| c >= plan.tissue_cells || tissue_part[c] as usize == part;
        let visit: Vec<u32> = (plan.order.cells().iter().copied())
            .filter(|&c| member(c as usize))
            .collect();
        let depth = depths(plan, &visit, None, member)
            .expect("without the pressures no upwind cell is refused");
        let (cells, offsets) = wavefronts(&depth, &spatial_order(plan));
        SweepOrder {
            depth,
            cells,
            offsets,
            times: OrderTimes {
                sort: 0.0,
                depth: 0.0,
            },
        }
    }

    /// The order of no cells, which a plan holds until it has built its own.
    pub(crate) fn empty() -> SweepOrder {
        SweepOrder {
            depth: Vec::new(),
            cells: Vec::new(),
            offsets: vec![0],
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
        let (faces, _) = plan.row(c);
        for &f in faces {
            let face = &plan.faces[f as usize];
            if face.down as usize == c && face.flow > 0.0 {
                upwind(face.up);
            }
        }
        plan.well_links_of(c, |link, node| {
            // Into the node where the flow runs from the voxel, into the voxel where it runs
            // from the node.
            if (node && link.q < 0.0) || (!node && link.q > 0.0) {
                upwind(plan.other_cell(&link, node));
            }
        });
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

/// The Morton key of the voxel `(i, j, k)`: the bits of `i`, `j` and `k` interleaved, bit `b` of
/// `i` at `3 b`, of `j` at `3 b + 1`, of `k` at `3 b + 2` (up to 2^21 voxels along each axis):
/// voxels close in the grid are close in the key (`plan.cu`'s `morton`).
pub(crate) fn morton([i, j, k]: [usize; 3]) -> u64 {
    /// The low 21 bits of `x`, each moved to three times its place.
    fn spread(x: usize) -> u64 {
        let mut x = x as u64 & 0x1f_ffff;
        x = (x | x << 32) & 0x1f_0000_0000_ffff;
        x = (x | x << 16) & 0x1f_0000_ff00_00ff;
        x = (x | x << 8) & 0x100f_00f0_0f00_f00f;
        x = (x | x << 4) & 0x10c3_0c30_c30c_30c3;
        x = (x | x << 2) & 0x1249_2492_4924_9249;
        x
    }
    spread(i) | spread(j) << 1 | spread(k) << 2
}

/// The cells of `plan` in the order of the cells of a wavefront: the tissue cells by the Morton
/// key of their voxel ([`morton`]), then the nodes ascending; sorted on the threads of the rayon
/// pool.
fn spatial_order(plan: &TransportPlan) -> Vec<u32> {
    let [nx, ny, _] = plan.dims;
    let key = |v: usize| morton([v % nx, (v / nx) % ny, v / (nx * ny)]);
    let mut voxels: Vec<usize> = (plan.voxel_cell.par_iter().enumerate())
        .filter_map(|(v, &c)| (c != NONE).then_some(v))
        .collect();
    voxels.par_sort_unstable_by_key(|&v| key(v));
    (voxels.par_iter().map(|&v| plan.voxel_cell[v]))
        .chain(
            (plan.tissue_cells..plan.cells())
                .into_par_iter()
                .map(|c| c as u32),
        )
        .collect()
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
    use super::morton;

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
            assert_eq!(morton(ijk), naive(ijk), "{ijk:?}");
        }
        assert_eq!(morton([top, top, top]), (1 << 63) - 1);
        for n in 0..4096usize {
            let ijk = [n * 2_654_435_761 % top, n * 40_503 % top, n * 977 % top];
            assert_eq!(morton(ijk), naive(ijk), "{ijk:?}");
        }
    }
}
