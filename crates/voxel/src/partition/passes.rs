//! The passes a sweep cut by a [`Partition`] needs ([`count_crossings`], [`PassCount`]).
//!
//! Each part sweeps its own cells in the order of the upwind graph; what flows into a part from
//! another reaches it only after the other part's sweep, so a cell whose upwind paths cross the
//! cuts `x` times at most is final after `x + 1` passes of all the parts. A node of the trees
//! has a copy on every part, finished from what reaches that part. The count reads the upwind
//! graph from the perfusion's own arrays, as the transport's plan does, without the plan: it
//! fits set 1000 trees at 50 um on the host.

use contracts::ContractError;
use rayon::prelude::*;

use super::Partition;
use crate::perfusion::PerfusionSolution;
use crate::transport::order::visit_order;
use crate::transport::plan::{NONE, cells_of_voxels};
use crate::{PerfusionProblem, VoxelError};

/// The crossings of the cuts of a partition along the upwind paths into each cell: the most cuts
/// a flow path into the cell crosses ([`count_crossings`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Crossings {
    /// The crossings of each tissue cell, in the order of their voxels (the transport's tissue
    /// cells).
    pub tissue: Vec<u8>,
    /// The crossings of each node's copy on each part: node `n`'s copy on part `q` at
    /// `n * parts + q`.
    pub nodes: Vec<u8>,
}

/// The passes of a sweep cut by a partition, from its [`Crossings`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PassCount {
    /// The passes: one more than the most crossings of a tissue cell, 1 without a crossing.
    pub passes: u32,
    /// The tissue cells each repeated pass revisits: at `p - 1` those of at least `p`
    /// crossings, for the passes `p = 1 .. passes - 1` after the first.
    pub revisited: Vec<u64>,
}

impl PassCount {
    /// The passes and the revisited cells of the crossings `c`.
    pub fn of(c: &Crossings) -> PassCount {
        let mut counts = [0u64; 256];
        for &x in &c.tissue {
            counts[usize::from(x)] += 1;
        }
        let most = (0..256).rev().find(|&x| counts[x] > 0).unwrap_or(0);
        // The cells of at least `p` crossings, `p` from the most down to 1.
        let mut revisited = vec![0u64; most];
        let mut above = 0;
        for p in (1..=most).rev() {
            above += counts[p];
            revisited[p - 1] = above;
        }
        PassCount {
            passes: most as u32 + 1,
            revisited,
        }
    }
}

/// The crossings of the cuts of `partition` along the upwind paths into each cell of
/// `problem`'s transport with the perfusion `flow`: [`FlowOrder::crossings`] of
/// [`FlowOrder::new`].
///
/// Errors: those of [`FlowOrder::new`] and of [`FlowOrder::crossings`].
pub fn count_crossings(
    problem: &PerfusionProblem,
    flow: &PerfusionSolution,
    partition: &Partition,
) -> Result<Crossings, VoxelError> {
    FlowOrder::new(problem, flow)?.crossings(partition)
}

/// The cells of a problem's transport in the order a sweep visits them for a perfusion, with
/// what their upwind cells are found from: built once and counted for many partitions
/// ([`FlowOrder::crossings`]).
///
/// The upwind graph is the transport plan's
/// ([`crate::transport::TransportPlan::upwind_flows`]): a tissue face's flow from
/// `flow.face_flux`, an edge's from `flow.edge_flow`, a well link's `g (p_node - p_voxel)`
/// ([`PerfusionSolution::well_flows`]), each into the cell it runs to where it is above 0. The
/// cells are visited by their pressure descending, then by the cell ascending, as
/// [`crate::transport::SweepOrder`] sorts them.
#[derive(Debug)]
pub struct FlowOrder<'a> {
    /// The problem.
    problem: &'a PerfusionProblem,
    /// Its perfusion.
    flow: &'a PerfusionSolution,
    /// The cell of each voxel, [`NONE`] for none.
    voxel_cell: Vec<u32>,
    /// The voxel of each tissue cell.
    voxel_of: Vec<usize>,
    /// The cells, the tissue cells then the nodes, in the order of the visit.
    visit: Vec<u32>,
    /// Where each node's upwind nodes start in `up_nodes`, and their end.
    up_offsets: Vec<usize>,
    /// The nodes upwind of each node over its edges, in the order of the edges.
    up_nodes: Vec<u32>,
    /// Where each node's wells start in `node_wells`, and their end.
    well_offsets: Vec<u32>,
    /// The wells of each node.
    node_wells: Vec<u32>,
}

impl<'a> FlowOrder<'a> {
    /// The visit of the cells of `problem`'s transport with the perfusion `flow`, sorted on the
    /// threads of the rayon pool.
    ///
    /// Errors: [`VoxelError::Contract`] for a `flow` that is not the solution of `problem` (its
    /// arrays' lengths); [`VoxelError::Capacity`] for more cells than a 32-bit index holds.
    pub fn new(
        problem: &'a PerfusionProblem,
        flow: &'a PerfusionSolution,
    ) -> Result<FlowOrder<'a>, VoxelError> {
        check(problem, flow)?;
        let nodes = problem.graph.nodes.len();
        let (voxel_cell, tissue_cells) = cells_of_voxels(problem);
        let cells = tissue_cells as u64 + nodes as u64;
        if cells >= u64::from(NONE) {
            return Err(VoxelError::Capacity {
                what: "transport cells".into(),
                count: cells,
                limit: u64::from(NONE),
                within: "a 32-bit index holds",
            });
        }
        let voxel_of: Vec<usize> = (voxel_cell.par_iter().enumerate())
            .filter(|&(_, &c)| c != NONE)
            .map(|(v, _)| v)
            .collect();
        let pressures: Vec<f64> = (voxel_of.par_iter())
            .map(|&v| flow.tissue_pa[v])
            .chain(flow.node_pa.par_iter().copied())
            .collect();
        let visit = visit_order(&pressures);
        drop(pressures);
        let (up_offsets, up_nodes) = upwind_nodes(problem, flow);
        let (well_offsets, node_wells) = problem.wells.by_node(nodes);
        Ok(FlowOrder {
            problem,
            flow,
            voxel_cell,
            voxel_of,
            visit,
            up_offsets,
            up_nodes,
            well_offsets,
            node_wells,
        })
    }

    /// The tissue cells.
    pub fn tissue_cells(&self) -> usize {
        self.voxel_of.len()
    }

    /// The pressure of the cell `c` in Pa.
    fn pressure(&self, c: usize) -> f64 {
        let tissue_cells = self.voxel_of.len();
        if c < tissue_cells {
            self.flow.tissue_pa[self.voxel_of[c]]
        } else {
            self.flow.node_pa[c - tissue_cells]
        }
    }

    /// The crossings of the cuts of `partition` along the upwind paths into each cell. In the
    /// order of the visit
    ///
    /// ```text
    /// tissue v in part Q:   x_v     = max over upwind u: x_u + [part(u) != Q] (tissue u),
    ///                                                    x_{n,Q} (node n)
    /// node n, copy on Q:    x_{n,Q} = max over upwind: x_{m,Q} (edge from node m),
    ///                                 x_v + [part(v) != Q] (ball link from voxel v)
    /// ```
    ///
    /// 0 without an upwind cell. A node upwind of no tissue (the venous tree) counts through no
    /// tissue cell and adds no pass. The visit runs on one thread.
    ///
    /// Errors: [`VoxelError::Contract`] for a partition of another grid;
    /// [`VoxelError::Capacity`] for more than 255 crossings into a cell; [`VoxelError::Cycle`]
    /// for a flow against the pressures, as the sweep order refuses it, naming the first met.
    pub fn crossings(&self, partition: &Partition) -> Result<Crossings, VoxelError> {
        let (problem, flow) = (self.problem, self.flow);
        let grid = &problem.grid;
        if partition.dims() != grid.dims {
            return Err(VoxelError::Contract(ContractError::Invalid(format!(
                "a partition of a grid of {:?} voxels for a problem of {:?}",
                partition.dims(),
                grid.dims
            ))));
        }
        let [nx, ny, _] = grid.dims;
        let stride = [1, nx, nx * ny];
        let nodes = problem.graph.nodes.len();
        let parts = partition.parts();
        let tissue_cells = self.voxel_of.len();
        let voxel_cell = &self.voxel_cell;

        // The part of each layer along the axis, and of each voxel.
        let layer_part = partition.layer_parts();
        let a = partition.axis().index();
        let part = |v: usize| layer_part[v / stride[a] % grid.dims[a]];
        let wells = problem.wells.wells();
        let tissue = &problem.fractions;

        let mut x_tissue = vec![0u8; tissue_cells];
        let mut x_nodes = vec![0u8; nodes * parts];
        let mut x_node = vec![0u32; parts];
        for &c in &self.visit {
            let c = c as usize;
            let p_c = self.pressure(c);
            // The first upwind cell whose pressure is not above the cell's.
            let mut against: Option<usize> = None;
            let mut upwind = |u: usize| {
                let ok = self.pressure(u) > p_c;
                if !ok && against.is_none() {
                    against = Some(u);
                }
                ok
            };
            if c < tissue_cells {
                let v = self.voxel_of[c];
                let q = part(v);
                let ijk = grid.ijk(v);
                let mut x = 0u32;
                let mut from_tissue = |w: usize, x: &mut u32| {
                    let u = voxel_cell[w];
                    if u != NONE && upwind(u as usize) {
                        let crossed = u32::from(part(w) != q);
                        *x = (*x).max(u32::from(x_tissue[u as usize]) + crossed);
                    }
                };
                // The row's order: the faces towards -z, -y, -x, then +x, +y, +z.
                for d in (0..3).rev() {
                    if ijk[d] > 0 && flow.face_flux[d][v - stride[d]] > 0.0 {
                        from_tissue(v - stride[d], &mut x);
                    }
                }
                for d in 0..3 {
                    if ijk[d] + 1 < grid.dims[d] && flow.face_flux[d][v] < 0.0 {
                        from_tissue(v + stride[d], &mut x);
                    }
                }
                problem
                    .wells
                    .for_each_covering(v, tissue.tissue(v), |w, g| {
                        let n = wells[w].node as usize;
                        if g * (flow.node_pa[n] - flow.tissue_pa[v]) > 0.0
                            && upwind(tissue_cells + n)
                        {
                            x = x.max(u32::from(x_nodes[n * parts + q]));
                        }
                    });
                if let Some(u) = against {
                    return Err(self.cycle(u, c));
                }
                x_tissue[c] = byte(x)?;
            } else {
                let n = c - tissue_cells;
                x_node.fill(0);
                for &m in &self.up_nodes[self.up_offsets[n]..self.up_offsets[n + 1]] {
                    let m = m as usize;
                    if upwind(tissue_cells + m) {
                        let copies = &x_nodes[m * parts..(m + 1) * parts];
                        for (x, &y) in x_node.iter_mut().zip(copies) {
                            *x = (*x).max(u32::from(y));
                        }
                    }
                }
                let p_n = flow.node_pa[n];
                let own = self.well_offsets[n] as usize..self.well_offsets[n + 1] as usize;
                for &w in &self.node_wells[own] {
                    problem.wells.for_each_link(w as usize, tissue, |v, g| {
                        let u = voxel_cell[v];
                        if g * (p_n - flow.tissue_pa[v]) < 0.0 && u != NONE && upwind(u as usize) {
                            let (x_v, p_v) = (u32::from(x_tissue[u as usize]), part(v));
                            for (q, x) in x_node.iter_mut().enumerate() {
                                *x = (*x).max(x_v + u32::from(p_v != q));
                            }
                        }
                    });
                }
                if let Some(u) = against {
                    return Err(self.cycle(u, c));
                }
                for (out, &x) in x_nodes[n * parts..(n + 1) * parts].iter_mut().zip(&x_node) {
                    *out = byte(x)?;
                }
            }
        }
        Ok(Crossings {
            tissue: x_tissue,
            nodes: x_nodes,
        })
    }

    /// The cycle of a flow from the cell `up` into the cell `down` against their pressures, the
    /// cells named as [`crate::transport::SweepOrder`] names them.
    fn cycle(&self, up: usize, down: usize) -> VoxelError {
        let tissue_cells = self.voxel_of.len();
        let name = |c: usize| {
            if c < tissue_cells {
                let [i, j, k] = self.problem.grid.ijk(self.voxel_of[c]);
                format!("voxel [{i}, {j}, {k}]")
            } else {
                format!("node {}", c - tissue_cells)
            }
        };
        VoxelError::Cycle {
            up: name(up),
            down: name(down),
            up_pa: self.pressure(up),
            down_pa: self.pressure(down),
        }
    }
}

/// Checks that `flow` has the arrays of the solution of `problem`.
fn check(problem: &PerfusionProblem, flow: &PerfusionSolution) -> Result<(), VoxelError> {
    let n = problem.grid.len();
    let alike = flow.tissue_pa.len() == n
        && flow.face_flux.iter().all(|q| q.len() == n)
        && flow.edge_flow.len() == problem.graph.edges.len()
        && flow.node_pa.len() == problem.graph.nodes.len();
    if !alike {
        return Err(VoxelError::Contract(ContractError::Invalid(
            "the perfusion solution is not that of the problem whose crossings are counted: the \
             lengths of its pressures, face fluxes or edge flows differ from the problem's \
             voxels, nodes or edges"
                .into(),
        )));
    }
    Ok(())
}

/// The nodes upwind of each node of `problem` over its edges with the flows of `flow`, in the
/// order of the edges, in compressed rows: node `n`'s are `nodes[offsets[n]..offsets[n + 1]]`.
fn upwind_nodes(problem: &PerfusionProblem, flow: &PerfusionSolution) -> (Vec<usize>, Vec<u32>) {
    let nodes = problem.graph.nodes.len();
    // The edge's (upwind, downwind) nodes, none where nothing flows.
    let directed = |e: usize| {
        let edge = &problem.graph.edges[e];
        let q = flow.edge_flow[e];
        if q > 0.0 {
            Some((edge.a, edge.b))
        } else if q < 0.0 {
            Some((edge.b, edge.a))
        } else {
            None
        }
    };
    let mut offsets = vec![0usize; nodes + 1];
    for (_, down) in (0..problem.graph.edges.len()).filter_map(directed) {
        offsets[down as usize + 1] += 1;
    }
    for n in 0..nodes {
        offsets[n + 1] += offsets[n];
    }
    let mut next = offsets.clone();
    let mut up = vec![0u32; offsets[nodes]];
    for (u, down) in (0..problem.graph.edges.len()).filter_map(directed) {
        let at = &mut next[down as usize];
        up[*at] = u;
        *at += 1;
    }
    (offsets, up)
}

/// The crossings `x` as a byte. Errors: [`VoxelError::Capacity`] above 255.
fn byte(x: u32) -> Result<u8, VoxelError> {
    u8::try_from(x).map_err(|_| VoxelError::Capacity {
        what: "crossings of the cuts along a flow path".into(),
        count: u64::from(x),
        limit: u64::from(u8::MAX),
        within: "a byte holds",
    })
}
