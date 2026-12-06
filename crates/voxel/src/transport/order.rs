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

use std::time::Instant;

use rayon::prelude::*;

use super::plan::{NONE, TransportPlan};
use crate::VoxelError;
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
/// pressure is not above the cell's is refused. The wavefront `d` holds the cells of depth `d`,
/// ascending.
#[derive(Debug, Clone)]
pub struct SweepOrder {
    /// The depth of each cell.
    depth: Vec<u32>,
    /// The cells by depth and then ascending: the wavefront `d` is
    /// `cells[offsets[d]..offsets[d + 1]]`.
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
    /// the first such flow met in the order; [`VoxelError::Contract`] for a plan whose faces are
    /// released ([`TransportPlan::faces_released`]) and for pressures of `flow` that are not
    /// those of the plan's problem (their lengths).
    pub(crate) fn new(
        plan: &TransportPlan,
        flow: &PerfusionSolution,
    ) -> Result<SweepOrder, VoxelError> {
        plan.ensure_faces()?;
        let sorting = Instant::now();
        let pressures = pressures(plan, flow)?;
        let visit = visit_order(&pressures);
        let sort = sorting.elapsed().as_secs_f64();
        let deepening = Instant::now();
        let depth = depths(plan, &pressures, &visit)?;
        drop(visit);
        drop(pressures);
        let (cells, offsets) = wavefronts(&depth);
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

    /// The cells of depth `d`, ascending.
    ///
    /// # Panics
    ///
    /// Where `d` is not below [`SweepOrder::depth`].
    pub fn wavefront(&self, d: usize) -> &[u32] {
        &self.cells[self.offsets[d]..self.offsets[d + 1]]
    }

    /// The cells by wavefront, each wavefront's ascending: the wavefronts one after the other.
    pub fn cells(&self) -> &[u32] {
        &self.cells
    }

    /// The depth of the cell `c`: the length of the longest upwind path into it.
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
fn visit_order(pressures: &[f64]) -> Vec<u32> {
    let mut keys: Vec<(f64, u32)> = (pressures.par_iter().enumerate())
        .map(|(c, &p)| (p, c as u32))
        .collect();
    keys.par_sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    keys.into_par_iter().map(|(_, c)| c).collect()
}

/// The depth of each cell of `plan`, the cells visited in the order `visit` of falling
/// `pressures`: one more than the greatest depth of its upwind cells, 0 without one.
fn depths(plan: &TransportPlan, pressures: &[f64], visit: &[u32]) -> Result<Vec<u32>, VoxelError> {
    let mut depth = vec![0u32; plan.cells()];
    for &c in visit {
        let c = c as usize;
        let p_c = pressures[c];
        let mut deepest: Option<u32> = None;
        // The first upwind cell whose pressure is not above the cell's.
        let mut against: Option<u32> = None;
        let mut upwind = |u: u32| {
            if pressures[u as usize] > p_c {
                let d = depth[u as usize];
                deepest = Some(deepest.map_or(d, |e| e.max(d)));
            } else if against.is_none() {
                against = Some(u);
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
        if let Some(u) = against {
            return Err(VoxelError::Cycle {
                up: name(plan, u as usize),
                down: name(plan, c),
                up_pa: pressures[u as usize],
                down_pa: p_c,
            });
        }
        depth[c] = deepest.map_or(0, |d| d + 1);
    }
    Ok(depth)
}

/// The cells by `depth` and then ascending, and where each depth's start (and the end of the
/// last): a counting sort.
fn wavefronts(depth: &[u32]) -> (Vec<u32>, Vec<usize>) {
    let count = depth.iter().max().map_or(0, |&d| d as usize + 1);
    let mut offsets = vec![0usize; count + 1];
    for &d in depth {
        offsets[d as usize + 1] += 1;
    }
    for d in 0..count {
        offsets[d + 1] += offsets[d];
    }
    let mut next = offsets.clone();
    let mut cells = vec![0u32; depth.len()];
    for (c, &d) in depth.iter().enumerate() {
        let at = &mut next[d as usize];
        cells[*at] = c as u32;
        *at += 1;
    }
    (cells, offsets)
}

/// The name of the cell `c` of `plan`: `voxel [i, j, k]` for a tissue cell, `node n` for a node.
fn name(plan: &TransportPlan, c: usize) -> String {
    if c >= plan.tissue_cells {
        return format!("node {}", c - plan.tissue_cells);
    }
    let v = (plan.voxel_cell.iter())
        .position(|&cell| cell as usize == c)
        .expect("a voxel per tissue cell");
    let [nx, ny, _] = plan.dims;
    format!("voxel [{}, {}, {}]", v % nx, v / nx % ny, v / (nx * ny))
}
