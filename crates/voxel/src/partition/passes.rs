//! The passes a sweep cut by a [`Partition`] needs ([`count_crossings`], [`PassCount`]).
//!
//! Each part sweeps its own cells in the order of the upwind graph; what flows into a part from
//! another reaches it only after the other part's sweep, so a cell whose upwind paths cross the
//! cuts `x` times at most is final after `x + 1` passes of all the parts. A node of the trees
//! has a copy on every part, finished from what reaches that part; with the trees apart
//! ([`Partition::trees_apart`]) one copy, swept before (A and P) or after (V) the tissue of every
//! part, so that a ball voxel draining into an A or P node and a V node feeding a ball voxel
//! cross to the next pass ([`FlowOrder::crossings`], [`FlowOrder::tree_links`]). The count reads
//! the upwind graph from the perfusion's own arrays, as the transport's plan does, without the
//! plan: it fits set 1000 trees at 50 um on the host.

use contracts::ContractError;
use rayon::prelude::*;

use super::{Partition, swept_before};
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
    /// `n * parts + q`; with the trees apart ([`Partition::trees_apart`]) the one copy of node
    /// `n` at `n`.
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

/// The well links that run against the order of the trees swept apart from the tissue
/// ([`Partition::trees_apart`], [`FlowOrder::tree_links`]): those whose value crosses to the
/// next pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TreeLinks {
    /// The well links between a node and a tissue cell.
    pub links: u64,
    /// The links of a ball voxel draining into an A or P node.
    pub into_inflow_nodes: u64,
    /// The A and P nodes a ball voxel drains into.
    pub inflow_nodes_drained: u64,
    /// The links of a V (or B) node feeding a ball voxel.
    pub from_draining_nodes: u64,
    /// The V (or B) nodes that feed a ball voxel.
    pub draining_nodes_feeding: u64,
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

    /// The well links that run against the order of the trees swept apart: a ball voxel's into
    /// an A or P node, a V node's into a ball voxel, counted over the nodes on the threads of the
    /// rayon pool.
    pub fn tree_links(&self) -> TreeLinks {
        let (problem, flow) = (self.problem, self.flow);
        let nodes = problem.graph.nodes.len();
        (0..nodes)
            .into_par_iter()
            .map(|n| {
                let before = swept_before(problem.graph.nodes[n].tree);
                let p_n = flow.node_pa[n];
                let (mut links, mut into, mut out) = (0u64, 0u64, 0u64);
                let own = self.well_offsets[n] as usize..self.well_offsets[n + 1] as usize;
                for &w in &self.node_wells[own] {
                    problem
                        .wells
                        .for_each_link(w as usize, &problem.fractions, |v, g| {
                            if self.voxel_cell[v] == NONE {
                                return;
                            }
                            links += 1;
                            let q = g * (p_n - flow.tissue_pa[v]);
                            into += u64::from(q < 0.0 && before);
                            out += u64::from(q > 0.0 && !before);
                        });
                }
                TreeLinks {
                    links,
                    into_inflow_nodes: into,
                    inflow_nodes_drained: u64::from(into > 0),
                    from_draining_nodes: out,
                    draining_nodes_feeding: u64::from(out > 0),
                }
            })
            .reduce(TreeLinks::default, |a, b| TreeLinks {
                links: a.links + b.links,
                into_inflow_nodes: a.into_inflow_nodes + b.into_inflow_nodes,
                inflow_nodes_drained: a.inflow_nodes_drained + b.inflow_nodes_drained,
                from_draining_nodes: a.from_draining_nodes + b.from_draining_nodes,
                draining_nodes_feeding: a.draining_nodes_feeding + b.draining_nodes_feeding,
            })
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
    /// order of the visit, with the trees in the chain
    ///
    /// ```text
    /// tissue v in part Q:   x_v     = max over upwind u: x_u + [part(u) != Q] (tissue u),
    ///                                                    x_{n,Q} (node n)
    /// node n, copy on Q:    x_{n,Q} = max over upwind: x_{m,Q} (edge from node m),
    ///                                 x_v + [part(v) != Q] (ball link from voxel v)
    /// ```
    ///
    /// and with the trees apart ([`Partition::trees_apart`]), one copy of each node, the A and P
    /// nodes swept before every part's tissue and the V nodes after it
    /// ([`super::swept_before`])
    ///
    /// ```text
    /// A or P node n:        x_n = max over upwind: x_m (edge from node m),
    ///                             x_v + 1 (ball link from voxel v), 0 (root)
    /// tissue v in part Q:   x_v = max over upwind: x_u + [part(u) != Q] (tissue u),
    ///                             x_n (A or P node n), x_n + 1 (V node n: a venous ball
    ///                             feeding tissue, which puts the V tree in the passes)
    /// V node n:             x_n = max over upwind: x_m (edge), x_v (ball link from voxel v)
    /// ```
    ///
    /// 0 without an upwind cell. A node upwind of no tissue (the venous tree in the chain)
    /// counts through no tissue cell and adds no pass. The visit runs on one thread.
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
        // With the trees apart a node has one copy, read the same from every part; the A and P
        // nodes are swept before the tissue, the others after it.
        let apart = partition.has_trees_apart();
        let copies = if apart { 1 } else { parts };
        let before = |n: usize| swept_before(problem.graph.nodes[n].tree);

        let mut x_tissue = vec![0u8; tissue_cells];
        let mut x_nodes = vec![0u8; nodes * copies];
        let mut x_node = vec![0u32; copies];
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
                            let x_n = match apart {
                                false => u32::from(x_nodes[n * parts + q]),
                                true => u32::from(x_nodes[n]) + u32::from(!before(n)),
                            };
                            x = x.max(x_n);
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
                        let ups = &x_nodes[m * copies..(m + 1) * copies];
                        for (x, &y) in x_node.iter_mut().zip(ups) {
                            *x = (*x).max(u32::from(y));
                        }
                    }
                }
                let p_n = flow.node_pa[n];
                // With the trees apart a ball voxel draining into an A or P node is read from
                // the pass before, into a V node from this pass.
                let drained = u32::from(apart && before(n));
                let own = self.well_offsets[n] as usize..self.well_offsets[n + 1] as usize;
                for &w in &self.node_wells[own] {
                    problem.wells.for_each_link(w as usize, tissue, |v, g| {
                        let u = voxel_cell[v];
                        if g * (p_n - flow.tissue_pa[v]) < 0.0 && u != NONE && upwind(u as usize) {
                            let x_v = u32::from(x_tissue[u as usize]);
                            if apart {
                                x_node[0] = x_node[0].max(x_v + drained);
                            } else {
                                let p_v = part(v);
                                for (q, x) in x_node.iter_mut().enumerate() {
                                    *x = (*x).max(x_v + u32::from(p_v != q));
                                }
                            }
                        }
                    });
                }
                if let Some(u) = against {
                    return Err(self.cycle(u, c));
                }
                for (out, &x) in x_nodes[n * copies..(n + 1) * copies]
                    .iter_mut()
                    .zip(&x_node)
                {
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
