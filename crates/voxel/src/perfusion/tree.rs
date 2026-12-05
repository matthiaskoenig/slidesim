//! The exact solve of the trees' pressures with the tissue held fixed: Gaussian elimination from
//! the leaves to the roots, O(n) in the nodes.
//!
//! The trees' matrix is the graph Laplacian of their edges' conductances plus a diagonal: each
//! root's conductance to its Dirichlet point and each well's conductances to its voxels. On a
//! tree that elimination creates no fill: a node's equation, once its children are eliminated,
//! couples it to its parent alone, by the conductance of its subtree to the Dirichlet points in
//! series with its edge.

use crate::{VesselGraph, VoxelError, Well};

/// The parent of a node that has none: the top of its tree's elimination.
const TOP: u32 = u32::MAX;

/// The factorization of the trees' pressure matrix, for solves with any right-hand side and any
/// tissue pressures at the wells.
///
/// The elimination runs over each connected part of the graph from the node of its first root
/// (the first in [`VesselGraph::roots`] on it, else its first node), breadth first: the order and
/// the pivots are fixed when it is built, so every solve is the same sequence of operations.
#[derive(Debug, Clone)]
pub struct TreeSolver {
    /// The nodes in breadth-first order from the top of each part, part after part.
    order: Vec<u32>,
    /// The parent of each node in the elimination, [`TOP`] for the top of its part.
    parent: Vec<u32>,
    /// The conductance of the edge from each node to its parent, 0 for a top.
    g_up: Vec<f64>,
    /// The pivot of each node: the conductance of its edge to the parent plus that of its subtree
    /// to the Dirichlet points (its roots and wells and those below it, in series with the edges
    /// between).
    pivot: Vec<f64>,
    /// Each root's node, conductance and pressure in Pa.
    roots: Vec<(u32, f64, f64)>,
    /// Each well's node and its conductances to its voxels.
    wells: Vec<(u32, Vec<f64>)>,
}

impl TreeSolver {
    /// The solver of the trees of `graph` with the roots held at `root_pa` (one per
    /// [`VesselGraph::roots`], each through its [`crate::Root::conductance`]) and the wells of
    /// `wells` coupling their nodes to voxels at pressures [`TreeSolver::solve`] takes.
    ///
    /// Errors: [`VoxelError::Topology`] for a graph that is no forest (an edge closing a cycle),
    /// and naming the tree and a node for a connected part of the graph that neither a root nor
    /// a well of positive conductance holds: its pressure is not determined.
    ///
    /// Panics if `root_pa` does not hold a pressure per root.
    pub fn new(
        graph: &VesselGraph,
        wells: &[Well],
        root_pa: &[f64],
    ) -> Result<TreeSolver, VoxelError> {
        assert_eq!(root_pa.len(), graph.roots.len(), "a pressure per root");
        let n = graph.nodes.len();
        // The undirected adjacency of the edges, in compressed rows.
        let mut offsets = vec![0usize; n + 1];
        for edge in &graph.edges {
            offsets[edge.a as usize + 1] += 1;
            offsets[edge.b as usize + 1] += 1;
        }
        for v in 0..n {
            offsets[v + 1] += offsets[v];
        }
        let mut fill = offsets.clone();
        let mut adjacent = vec![(0u32, 0.0f64); offsets[n]];
        for edge in &graph.edges {
            for (from, to) in [(edge.a, edge.b), (edge.b, edge.a)] {
                adjacent[fill[from as usize]] = (to, edge.conductance);
                fill[from as usize] += 1;
            }
        }

        // The conductance of each node to its own Dirichlet points.
        let mut dirichlet = vec![0.0; n];
        for (root, _) in graph.roots.iter().zip(root_pa) {
            dirichlet[root.node as usize] += root.conductance;
        }
        for well in wells {
            dirichlet[well.node as usize] += well.g.iter().sum::<f64>();
        }

        // Breadth first from the roots' nodes, then from any node not reached.
        let mut order = Vec::with_capacity(n);
        let mut parent = vec![TOP; n];
        let mut g_up = vec![0.0; n];
        let mut seen = vec![false; n];
        let tops = (graph.roots.iter().map(|root| root.node)).chain(0..n as u32);
        let mut part_starts = Vec::new();
        for top in tops {
            if seen[top as usize] {
                continue;
            }
            seen[top as usize] = true;
            part_starts.push(order.len());
            let mut head = order.len();
            order.push(top);
            while head < order.len() {
                let v = order[head] as usize;
                head += 1;
                for &(u, g) in &adjacent[offsets[v]..offsets[v + 1]] {
                    if !seen[u as usize] {
                        seen[u as usize] = true;
                        parent[u as usize] = v as u32;
                        g_up[u as usize] = g;
                        order.push(u);
                    }
                }
            }
        }

        // A tree of `m` nodes has `m - 1` edges; a part with more holds a cycle, which the
        // breadth-first parents would leave out.
        let mut part = vec![0usize; n];
        let ends = (part_starts.iter().skip(1).copied()).chain([order.len()]);
        for (index, (&start, end)) in part_starts.iter().zip(ends).enumerate() {
            for &v in &order[start..end] {
                part[v as usize] = index;
            }
        }
        let mut edges_of = vec![0usize; part_starts.len()];
        for edge in &graph.edges {
            edges_of[part[edge.a as usize]] += 1;
        }
        let ends = (part_starts.iter().skip(1).copied()).chain([order.len()]);
        for ((&start, end), &edges) in part_starts.iter().zip(ends).zip(&edges_of) {
            let nodes = end - start;
            if edges >= nodes {
                let top = order[start] as usize;
                return Err(VoxelError::Topology {
                    tree: graph.nodes[top].tree,
                    message: format!(
                        "the part of the graph holding node {top} has {nodes} nodes and {edges} \
                         edges: it closes a cycle and is no tree"
                    ),
                });
            }
        }

        // From the leaves up: each subtree's conductance to its Dirichlet points, in series with
        // the edge to its parent.
        let mut below = dirichlet;
        let mut pivot = vec![0.0; n];
        for &v in order.iter().rev() {
            let v = v as usize;
            pivot[v] = g_up[v] + below[v];
            let p = parent[v];
            if p != TOP && below[v] > 0.0 {
                below[p as usize] += g_up[v] * below[v] / pivot[v];
            }
        }
        for &start in &part_starts {
            let top = order[start] as usize;
            if pivot[top] <= 0.0 {
                return Err(VoxelError::Topology {
                    tree: graph.nodes[top].tree,
                    message: format!(
                        "the part of the graph holding node {top} has no root and no well: its \
                         pressure is not determined"
                    ),
                });
            }
        }
        Ok(TreeSolver {
            order,
            parent,
            g_up,
            pivot,
            roots: (graph.roots.iter().zip(root_pa))
                .map(|(root, &pa)| (root.node, root.conductance, pa))
                .collect(),
            wells: wells
                .iter()
                .map(|well| (well.node, well.g.clone()))
                .collect(),
        })
    }

    /// The node pressures in Pa of the trees with the sources `rhs_nodes` (um^3/s into each node,
    /// 0 for the plain flow problem), the roots at their pressures and each well's voxels at
    /// `tissue_pa_at_wells` (a pressure per voxel of each well, in the order of
    /// [`Well::voxels`]). Double precision, on the calling thread.
    ///
    /// Panics if `rhs_nodes` does not hold a value per node, or `tissue_pa_at_wells` a pressure
    /// per voxel of each well.
    pub fn solve(&self, rhs_nodes: &[f64], tissue_pa_at_wells: &[Vec<f64>]) -> Vec<f64> {
        assert_eq!(rhs_nodes.len(), self.order.len(), "a value per node");
        assert_eq!(
            tissue_pa_at_wells.len(),
            self.wells.len(),
            "pressures per well"
        );
        let mut rhs = rhs_nodes.to_vec();
        for &(node, g, pa) in &self.roots {
            rhs[node as usize] += g * pa;
        }
        for ((node, g), pa) in self.wells.iter().zip(tissue_pa_at_wells) {
            assert_eq!(g.len(), pa.len(), "a pressure per voxel of a well");
            rhs[*node as usize] += g.iter().zip(pa).map(|(g, p)| g * p).sum::<f64>();
        }
        let mut x = vec![0.0; rhs.len()];
        self.solve_in_place(&mut rhs, &mut x);
        x
    }

    /// The node values `x` of the trees' matrix times `x` equal to `rhs`: the roots and the wells'
    /// voxels at 0, the solve the preconditioner applies to a residual. `rhs` is overwritten by
    /// the elimination.
    pub(crate) fn solve_in_place(&self, rhs: &mut [f64], x: &mut [f64]) {
        for &v in self.order.iter().rev() {
            let v = v as usize;
            let p = self.parent[v];
            if p != TOP {
                rhs[p as usize] += self.g_up[v] * rhs[v] / self.pivot[v];
            }
        }
        for &v in &self.order {
            let v = v as usize;
            let p = self.parent[v];
            let from_parent = if p == TOP {
                0.0
            } else {
                self.g_up[v] * x[p as usize]
            };
            x[v] = (rhs[v] + from_parent) / self.pivot[v];
        }
    }
}
