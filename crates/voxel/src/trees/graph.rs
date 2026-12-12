//! The trees' graph of the delays ([`TreeGraph`]): the vessel pieces with their storages, and the
//! edges, the roots and the wells' balls oriented by the sign of the perfusion's flows, each with
//! the flow it carries in double, the routes' input ([`crate::trees::Routes::build`]).

use rayon::prelude::*;
use vessels::TreeId;

use crate::PerfusionProblem;
use crate::perfusion::PerfusionSolution;
use crate::wells::BallSum;

/// The trees of a phase as a graph of pieces with the perfusion's flows, oriented by their signs.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TreeGraph {
    /// The pieces, in the order of the graph's nodes ([`crate::VesselGraph::nodes`]).
    pub pieces: Vec<GraphPiece>,
    /// The edges that carry a flow (above 0 in magnitude), in the order of the graph's edges,
    /// each oriented along its flow.
    pub edges: Vec<GraphEdge>,
    /// The roots, in the order of the graph's roots ([`crate::VesselGraph::roots`]).
    pub roots: Vec<GraphRoot>,
    /// The wells, in the order of the problem's wells ([`crate::Wells::wells`]).
    pub wells: Vec<GraphWell>,
}

/// A vessel piece of a [`TreeGraph`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GraphPiece {
    /// The tree the piece belongs to.
    pub tree: TreeId,
    /// The piece's lumen volume in um^3, the blood or bile it stores.
    pub storage_um3: f64,
}

/// An edge of a [`TreeGraph`] between two pieces, oriented along its flow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GraphEdge {
    /// The piece the flow leaves, by its index in [`TreeGraph::pieces`].
    pub a: u32,
    /// The piece the flow enters.
    pub b: u32,
    /// The flow from `a` to `b` in um^3/s, above 0.
    pub flow: f64,
}

/// A root of a [`TreeGraph`]: where the circulation outside the graph feeds a piece or takes its
/// flow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GraphRoot {
    /// The root's piece, by its index in [`TreeGraph::pieces`].
    pub piece: u32,
    /// The root's boundary, by its index in the transport plan's boundaries: after the held
    /// boundaries of the problem ([`PerfusionProblem::held`], none in the trees mode), the roots
    /// in their order.
    pub boundary: u32,
    /// The flow from the root point into the piece in um^3/s: above 0 into the piece, below 0
    /// out of it.
    pub flow: f64,
}

/// The well of a terminal of a [`TreeGraph`]: the links of its ball with the tissue.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GraphWell {
    /// The terminal's piece, by its index in [`TreeGraph::pieces`].
    pub piece: u32,
    /// The flow out of the piece into the tissue in um^3/s: the sum of the links' flows above 0
    /// in the shape of every ball sum ([`crate::wells::ball_sum`]), at least 0.
    pub out: f64,
    /// The flow from the tissue into the piece in um^3/s: the sum of the magnitudes of the
    /// links' flows below 0 in the shape of every ball sum, at least 0.
    pub into: f64,
}

impl TreeGraph {
    /// The graph of the trees of `problem` with the flows of `flow`: each edge with a flow
    /// oriented along it, each root with its flow, and each well with the sums of its links'
    /// flows out of its piece and into it, the links' flows `g (p_node - p_voxel)` as the
    /// perfusion's ([`PerfusionSolution::well_flows`]), the wells on the threads of the rayon
    /// pool (the same bits on any number). Empty where the problem has no wells (the beads mode
    /// and a lobules scene).
    pub fn of(problem: &PerfusionProblem, flow: &PerfusionSolution) -> TreeGraph {
        let wells = problem.wells.wells();
        if wells.is_empty() {
            return TreeGraph::default();
        }
        let graph = &problem.graph;
        let pieces = (graph.nodes.iter())
            .map(|node| GraphPiece {
                tree: node.tree,
                storage_um3: node.volume_um3,
            })
            .collect();
        let edges = (graph.edges.iter().zip(&flow.edge_flow))
            .filter_map(|(edge, &q)| {
                if q > 0.0 {
                    Some(GraphEdge {
                        a: edge.a,
                        b: edge.b,
                        flow: q,
                    })
                } else if q < 0.0 {
                    Some(GraphEdge {
                        a: edge.b,
                        b: edge.a,
                        flow: -q,
                    })
                } else {
                    None
                }
            })
            .collect();
        let held = problem.held.len();
        let roots = (graph.roots.iter().zip(&flow.root_flow).enumerate())
            .map(|(r, (root, &q))| GraphRoot {
                piece: root.node,
                boundary: u32::try_from(held + r).expect("the boundaries have 32-bit indices"),
                flow: q,
            })
            .collect();
        let tissue = &problem.fractions;
        let wells = (0..wells.len())
            .into_par_iter()
            .map_init(BallSum::default, |scratch, w| {
                let piece = wells[w].node;
                let p = flow.node_pa[piece as usize];
                let q = |v: usize, g: f64| g * (p - flow.tissue_pa[v]);
                let out = (problem.wells).sum_links(w, tissue, scratch, |v, g| positive(q(v, g)));
                let into = (problem.wells).sum_links(w, tissue, scratch, |v, g| positive(-q(v, g)));
                GraphWell {
                    piece,
                    out: positive(out),
                    into: positive(into),
                }
            })
            .collect();
        TreeGraph {
            pieces,
            edges,
            roots,
            wells,
        }
    }
}

/// `x` where it is above 0, else 0 (for -0.0 and NaN too).
fn positive(x: f64) -> f64 {
    if x > 0.0 { x } else { 0.0 }
}
