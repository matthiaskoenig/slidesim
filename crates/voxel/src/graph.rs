//! The vascular trees as graphs of vessel pieces over the voxels.
//!
//! Every segment of the arterial, portal and venous trees is clipped against the voxels along its
//! centerline ([`clip_segment`]); each piece inside one voxel becomes a node with its true length,
//! radius and lumen volume, linked to the pieces before and after it along the segment, and the
//! segments are linked to each other where they meet. A part of a segment outside the grid's box,
//! on the way from the root to the box or to a terminal, is pieces without a voxel. The trees
//! stay trees: a node per piece, not per voxel, so a vessel thinner than a voxel keeps its exact
//! length and resistance, and the tree part of the pressure solve is a sweep from the leaves to
//! the roots.

use std::collections::{HashMap, VecDeque};
use std::f64::consts::PI;

use contracts::Phase;
use vessels::{
    Capsule, RawSegment, RawTerminal, RawTree, TreeId, VesselError, VesselTrees, radius_um,
};

use crate::clip::{MIN_PIECE_OVER_VOXEL, Piece, clip_segment, meets_box};
use crate::{Grid, VoxelError};

/// Micrometres per millimetre: the vessel sets state their positions in mm.
const UM_PER_MM: f64 = 1000.0;

/// The most vessel pieces the graph's `u32` indices hold, 2^32.
pub(crate) const INDEX_LIMIT: u64 = 1 << 32;

/// Some vessel trees of a set as one graph of pieces, tree by tree in the order of the set
/// ([`VesselGraph::rasterize`]): the blood's graph holds the arterial, portal and venous trees,
/// the arterial tree's nodes first, then those of the portal and of the venous tree; the bile's
/// holds the biliary tree alone.
#[derive(Debug, Clone, PartialEq)]
pub struct VesselGraph {
    /// The vessel pieces, tree by tree, each tree's from its root to its leaves.
    pub nodes: Vec<Node>,
    /// The links between pieces: along a segment, and from the last piece of a segment to the
    /// first piece of each segment it branches into.
    pub edges: Vec<Edge>,
    /// The roots, where the circulation outside the graph sets the pressure: one per segment of
    /// the graph leaving its tree's root point (one per tree in the real sets, whose roots are
    /// leaves), in the order of the trees.
    pub roots: Vec<Root>,
    /// The terminals of the graph's trees, where they exchange with the tissue, in the order of
    /// `T.arrow`.
    pub terminals: Vec<GraphTerminal>,
}

/// One vessel piece: the part of a segment's centerline inside one voxel or one of the equal
/// pieces, none longer than a voxel, of a part outside the box, or several such parts merged
/// where one of them is a sliver shorter than [`MIN_PIECE_OVER_VOXEL`] voxels.
///
/// A piece outside the box has no voxel: it holds the lumen of its vessel and carries its flow
/// as any piece, but exchanges with no tissue and fills no voxel.
///
/// The pressure of a piece is that of its pressure point: its midpoint, but for the last piece
/// of a segment, whose pressure point is the segment's end away from the root (the bifurcation
/// where its children leave, or its terminal point). The edges and the roots' conductances run
/// between pressure points ([`Edge::conductance`], [`Root::conductance`]), so the resistance of
/// every path from a root to a terminal is the true Poiseuille sum of its segments, and a
/// bifurcation joins its branches at the true junction, at any voxel size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Node {
    /// The tree the piece belongs to.
    pub tree: TreeId,
    /// The voxel the piece lies in, by its linear index in the whole grid ([`Grid::index`],
    /// 64-bit): that of its midpoint
    /// (for merged parts too), `None` where the midpoint lies outside the box. A midpoint on an
    /// upper face of the box, which holds no voxel, lies in the voxel of the part holding it.
    pub voxel: Option<u64>,
    /// The midpoint of the piece along the centerline, in um.
    pub centre_um: [f64; 3],
    /// The end of the piece towards the root, on the centerline, in um: the end of the piece
    /// before it along the segment, or the segment's first point.
    pub start_um: [f64; 3],
    /// The end of the piece away from the root, in um: the start of the piece after it along
    /// the segment, or the segment's last point.
    pub end_um: [f64; 3],
    /// The length of the piece along the centerline, in um.
    pub length_um: f64,
    /// The radius of its segment, in um.
    pub radius_um: f64,
    /// Its lumen volume `pi r^2 L`, in um^3.
    pub volume_um3: f64,
}

/// A link between two consecutive pieces of a tree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Edge {
    /// The piece nearer the root, by its index in [`VesselGraph::nodes`].
    pub a: u32,
    /// The piece farther from the root.
    pub b: u32,
    /// The Poiseuille conductance between the two pieces' pressure points ([`Node`]), in
    /// um^3/(s Pa): `1/G = 8 mu / pi (D_a / r_a^4 + U_b / r_b^4)` with `D_a` the length of piece
    /// `a` beyond its pressure point (`L_a / 2`, 0 for the last piece of a segment) and `U_b`
    /// that of piece `b` before its pressure point (`L_b / 2`, `L_b` for the last piece of a
    /// segment). Along a segment that is the two half pieces, or the half before the last piece
    /// and the whole last piece; from a parent's last piece to a child's first piece only the
    /// child's half piece, or its whole length where the child is a single piece.
    pub conductance: f64,
}

/// Where a tree is fed: its root point, and the node of the graph the root feeds.
///
/// The tree solve treats the root as a Dirichlet point at the root's pressure, connected to
/// `node` by `conductance`. The root point is the tree's root ([`RawTree::root`]), in or outside
/// the box, and the node is the first piece at it of a segment leaving it: inside the box, or
/// outside it without a voxel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Root {
    /// The tree.
    pub tree: TreeId,
    /// The node, by its index in [`VesselGraph::nodes`].
    pub node: u32,
    /// The pressure at the root point in Pa, the root node's pressure where the tree's graph
    /// states one; `None` where it states none, and the study gives it.
    pub pressure_pa: Option<f64>,
    /// The Poiseuille conductance from the root point to the pressure point of `node` ([`Node`]),
    /// in um^3/(s Pa): `1/G = 8 mu / pi U / r^4`, with `U` the node's piece up to its pressure
    /// point, its half, or the whole piece where it is also the last piece of its segment.
    pub conductance: f64,
}

/// A terminal of a tree, where its blood exchanges with the tissue.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GraphTerminal {
    /// The tree.
    pub tree: TreeId,
    /// The row of `T.arrow` that lists the terminal ([`vessels::RawTerminal::row`]).
    pub row: usize,
    /// The last piece of the segment ending at the terminal, by its index in
    /// [`VesselGraph::nodes`].
    pub node: u32,
    /// The terminal point in um, the end of that segment.
    pub at_um: [f64; 3],
    /// The radius of that segment in um.
    pub radius_um: f64,
    /// The pressure at the terminal in Pa, where the vessel set states one.
    pub pressure_pa: Option<f64>,
    /// The flow through the terminal in um^3/s, as `T.arrow` states it.
    pub flow_um3_per_s: Option<f64>,
}

impl VesselGraph {
    /// The trees of the blood's graph: the arterial, the portal and the venous tree.
    pub const BLOOD_TREES: &'static [TreeId] = &[TreeId::A, TreeId::P, TreeId::V];

    /// The tree of the bile's graph: the biliary tree.
    pub const BILE_TREES: &'static [TreeId] = &[TreeId::B];

    /// The trees that carry `phase`: [`VesselGraph::BLOOD_TREES`] the blood,
    /// [`VesselGraph::BILE_TREES`] the bile.
    pub fn trees_of(phase: Phase) -> &'static [TreeId] {
        match phase {
            Phase::Blood => VesselGraph::BLOOD_TREES,
            Phase::Bile => VesselGraph::BILE_TREES,
        }
    }

    /// The graph of the pieces of `self` and then those of `other`, `other`'s edges, roots and
    /// terminals by its nodes' places after `self`'s: two phases' graphs as one, the store's
    /// vessels ([`crate::store::Store::write_vessels`]). Of a node of `other` the joined graph's
    /// is the node `self.nodes.len()` places further.
    pub fn joined(&self, other: &VesselGraph) -> VesselGraph {
        let offset = u32::try_from(self.nodes.len()).expect("a graph's nodes have 32-bit indices");
        let mut joined = self.clone();
        joined.nodes.extend_from_slice(&other.nodes);
        joined.edges.extend(other.edges.iter().map(|e| Edge {
            a: e.a + offset,
            b: e.b + offset,
            ..*e
        }));
        joined.roots.extend(other.roots.iter().map(|r| Root {
            node: r.node + offset,
            ..*r
        }));
        joined
            .terminals
            .extend(other.terminals.iter().map(|t| GraphTerminal {
                node: t.node + offset,
                ..*t
            }));
        joined
    }

    /// The graph of pieces of the trees that carry `phase` ([`VesselGraph::trees_of`]) of `raw`
    /// over the voxels of `grid`, with the viscosity `viscosity_pa_s` of the phase for the
    /// conductances: its pieces, roots and terminals are those of the phase's trees alone, tree
    /// by tree in the order of the set, so a graph never mixes the blood's trees and the bile's.
    /// The blood's graph is that of the arterial, portal and venous trees with the blood's
    /// viscosity, the bile's that of the biliary tree with the bile's. A tree of the phase the set
    /// does not have adds nothing.
    ///
    /// Each tree's topology comes from the segment ends, which meet where their positions in mm are
    /// equal to the bit, and is oriented from [`RawTree::root`]. A segment's radius is its
    /// `radius_mm` where the file states one, else the radius of a cylinder of its volume and
    /// length ([`radius_um`]).
    ///
    /// Each segment is clipped to the box, and a segment end or a terminal on an upper face of the
    /// box counts as in it (in the voxel its piece ends in). Every segment on a path from the root
    /// to a part inside the box or to a terminal is in the graph: its pieces in the box, and each
    /// part outside the box (before the box, after it, or the whole segment) as `ceil(L / h)`
    /// equal pieces without a voxel, none longer than the voxel size `h` ([`Node`]), so a tree may
    /// branch outside the box and enter it any number of times, as the arterial tree of set 1000
    /// does its box. A segment that leaves the box and a later one that comes back are pieces
    /// outside the box between pieces inside. A terminal lies in the closed box, so one on a face
    /// of the box reached from outside, or along an upper face, ends pieces without a voxel. A
    /// part outside the box beyond which no part inside and no terminal follows, and the segments
    /// that lead to neither, are left out: where a segment leaves the box for good the tree in
    /// the box ends there, and no flow goes on beyond the cut. A path that runs along an upper
    /// face of the box, which belongs to no voxel, lies outside it. The cut ends of a window are
    /// left to the window runs (plan 5), which feed them from a coarse run.
    ///
    /// A piece shorter than [`MIN_PIECE_OVER_VOXEL`] times the voxel size, inside the box or
    /// outside, merges into the longer of its neighbours along the segment, until every piece is
    /// at least that long or the segment is one piece (pieces never merge across segment ends);
    /// the merged piece keeps the summed length and lies in the voxel of its midpoint, by the
    /// convention of [`Grid::voxel_of`] (a midpoint on a voxel face lies in the voxel above it; on
    /// an upper face of the box, in the voxel of the piece holding it; outside the box, in none).
    ///
    /// Where segments meet, the last piece of the segment towards the root links to the first piece
    /// of each segment it branches into, and the pressure point of a segment's last piece is the
    /// segment's far end ([`Node`]). Each segment leaving a tree's root point has a [`Root`] of
    /// its own there, whose node is the segment's first piece: one per tree where the root is a
    /// leaf, as in the real sets, and one per branch at a root where several segments meet (the
    /// hub of the test fixture), so that every path resistance is exact. A terminal sits on the
    /// last piece of the segment ending at its point, whose pressure is the terminal point's.
    ///
    /// Errors: [`VoxelError::Topology`] naming the tree for a tree with segments and no root, a
    /// root at no segment end, a segment of length zero (its two ends equal), a cycle, or a segment
    /// not reached from the root; [`VoxelError::Terminal`] naming the tree and the point for a
    /// terminal at a position that is not finite, outside the box, at no node of its tree or on
    /// its root; [`VoxelError::Vessels`] naming the tree and the segment for an end that is not
    /// finite or a radius that is not finite and positive; [`VoxelError::Capacity`] for a graph of
    /// more than 2^32 pieces, what its 32-bit node indices hold (the pieces' voxels are 64-bit:
    /// any grid).
    pub fn rasterize(
        raw: &VesselTrees,
        grid: &Grid,
        viscosity_pa_s: f64,
        phase: Phase,
    ) -> Result<VesselGraph, VoxelError> {
        let trees = VesselGraph::trees_of(phase);
        let mut builder = Builder {
            raw,
            grid,
            viscosity_pa_s,
            graph: VesselGraph {
                nodes: Vec::new(),
                edges: Vec::new(),
                roots: Vec::new(),
                terminals: Vec::new(),
            },
            before: Vec::new(),
            after: Vec::new(),
        };
        let mut built = HashMap::new();
        for tree in raw.trees.iter().filter(|tree| trees.contains(&tree.id)) {
            let topology = Topology::of(tree)?;
            let last_pieces = builder.add_tree(tree, &topology)?;
            built.insert(tree.id, (topology, last_pieces));
        }
        for terminal in raw.terminals.iter().filter(|t| trees.contains(&t.tree)) {
            let topology = built.get(&terminal.tree).map(|(topology, _)| topology);
            let (at_um, segment) = place_terminal(terminal, grid, topology)?;
            // A terminal in the closed box ends its segment's pieces ([`Builder::add_tree`]).
            let node = built[&terminal.tree].1[segment]
                .expect("the graph goes on to every terminal in the closed box");
            builder.graph.terminals.push(GraphTerminal {
                tree: terminal.tree,
                row: terminal.row,
                node,
                at_um,
                radius_um: builder.graph.nodes[node as usize].radius_um,
                pressure_pa: terminal.pressure_pa,
                flow_um3_per_s: terminal.flow_um3_per_s,
            });
        }
        Ok(builder.graph)
    }
}

/// A terminal of the arterial, portal or venous tree with the radius of its vessel, where it
/// exchanges with the tissue; what the beads need of it, without the graph of the trees.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TerminalPoint {
    /// The tree.
    pub tree: TreeId,
    /// The terminal point in um.
    pub at_um: [f64; 3],
    /// The radius in um of the segment ending at the terminal, as [`GraphTerminal::radius_um`].
    pub radius_um: f64,
}

/// The terminals of the arterial, portal and venous trees of `raw`, in the order of `T.arrow`,
/// each with the radius of the segment it ends: the terminals [`VesselGraph::rasterize`] places
/// in the blood's graph, with the same checks of the trees' topology and of the terminals and the
/// same radius, but no vessel pieces.
///
/// Errors: those of [`VesselGraph::rasterize`] for the topology of a tree and for a terminal;
/// [`VoxelError::Vessels`] for the radius of a segment ending at a terminal that is not finite
/// and positive.
pub(crate) fn terminal_points(
    raw: &VesselTrees,
    grid: &Grid,
) -> Result<Vec<TerminalPoint>, VoxelError> {
    let mut trees = HashMap::new();
    let blood = VesselGraph::BLOOD_TREES;
    for tree in raw.trees.iter().filter(|tree| blood.contains(&tree.id)) {
        trees.insert(tree.id, (tree, Topology::of(tree)?));
    }
    (raw.terminals.iter())
        .filter(|t| blood.contains(&t.tree))
        .map(|terminal| {
            let found = trees.get(&terminal.tree);
            let (at_um, s) = place_terminal(terminal, grid, found.map(|(_, t)| t))?;
            let tree = found.expect("a placed terminal has a tree").0;
            let segment = &tree.segments[s];
            let radius_um = segment_radius_um(tree.id, s, segment, um(segment.a), um(segment.b))?;
            Ok(TerminalPoint {
                tree: tree.id,
                at_um,
                radius_um,
            })
        })
        .collect()
}

/// The point in um of `terminal` and the segment of its tree that ends there, coming from the
/// root, with `topology` the topology of its tree where the set has the tree. An error naming the
/// terminal for a position that is not finite, outside the box of `grid`, of a tree not in the
/// set, at no node of its tree or on its root.
fn place_terminal(
    terminal: &RawTerminal,
    grid: &Grid,
    topology: Option<&Topology>,
) -> Result<([f64; 3], usize), VoxelError> {
    let at_um = um(terminal.at);
    let error = |message: String| VoxelError::Terminal {
        tree: terminal.tree,
        at_um,
        message,
    };
    if !at_um.iter().all(|x| x.is_finite()) {
        return Err(error("its position is not finite".to_string()));
    }
    if !grid.in_closed_box(at_um) {
        return Err(error(format!(
            "outside the box of the grid, {:?} to {:?} um",
            grid.min_um,
            grid.upper_um()
        )));
    }
    let Some(topology) = topology else {
        return Err(error("its tree is not in the vessel set".to_string()));
    };
    let Some(&vertex) = topology.vertex.get(&key(terminal.at)) else {
        return Err(error("at no node of its tree".to_string()));
    };
    let Some(segment) = topology.parent[vertex] else {
        return Err(error("on the root of its tree".to_string()));
    };
    Ok((at_um, segment))
}

/// The key a node position is matched by: its bits, as `vessels` keys the node pressures.
fn key(at_mm: [f64; 3]) -> [u64; 3] {
    at_mm.map(f64::to_bits)
}

/// The topology of one tree: its nodes (the distinct segment ends), and its segments oriented
/// from the root, in breadth-first order.
struct Topology {
    /// The index of each node, by its key.
    vertex: HashMap<[u64; 3], usize>,
    /// The position of each node in mm.
    position: Vec<[f64; 3]>,
    /// The segment ending at each node coming from the root; `None` at the root.
    parent: Vec<Option<usize>>,
    /// The segments in breadth-first order from the root, each as `(segment, from, to)` with
    /// `from` the node nearer the root.
    order: Vec<(usize, usize, usize)>,
}

impl Topology {
    /// The topology of `tree`; an error naming the tree where it is no tree rooted at its root.
    fn of(tree: &RawTree) -> Result<Topology, VoxelError> {
        let error = |message: String| VoxelError::Topology {
            tree: tree.id,
            message,
        };
        let mut vertex = HashMap::new();
        let mut position = Vec::new();
        let mut incident: Vec<Vec<usize>> = Vec::new();
        let mut ends = Vec::with_capacity(tree.segments.len());
        for (s, segment) in tree.segments.iter().enumerate() {
            if !segment.a.iter().chain(&segment.b).all(|x| x.is_finite()) {
                return Err(VoxelError::Vessels(VesselError::Geometry {
                    message: format!(
                        "tree {}: segment {s} runs from {:?} to {:?} mm, not finite",
                        tree.id.letter(),
                        segment.a,
                        segment.b
                    ),
                }));
            }
            if key(segment.a) == key(segment.b) {
                return Err(error(format!(
                    "segment {s} at {:?} um has length zero",
                    um(segment.a)
                )));
            }
            let [a, b] = [segment.a, segment.b].map(|at| {
                *vertex.entry(key(at)).or_insert_with(|| {
                    position.push(at);
                    incident.push(Vec::new());
                    position.len() - 1
                })
            });
            incident[a].push(s);
            incident[b].push(s);
            ends.push([a, b]);
        }
        let mut topology = Topology {
            parent: vec![None; position.len()],
            vertex,
            position,
            order: Vec::with_capacity(tree.segments.len()),
        };
        if tree.segments.is_empty() {
            return Ok(topology);
        }
        let Some(root_mm) = tree.root else {
            return Err(error("no root, so no direction of flow".to_string()));
        };
        let Some(&root) = topology.vertex.get(&key(root_mm)) else {
            return Err(error(format!(
                "the root at {:?} um is the end of none of its segments",
                um(root_mm)
            )));
        };

        let mut reached = vec![false; topology.position.len()];
        let mut used = vec![false; tree.segments.len()];
        let mut queue = VecDeque::from([root]);
        reached[root] = true;
        while let Some(from) = queue.pop_front() {
            for &s in &incident[from] {
                if std::mem::replace(&mut used[s], true) {
                    continue;
                }
                let to = if ends[s][0] == from {
                    ends[s][1]
                } else {
                    ends[s][0]
                };
                if reached[to] {
                    return Err(error(format!(
                        "a cycle closes at {:?} um, reached a second time by the segment from \
                         {:?} um",
                        um(topology.position[to]),
                        um(topology.position[from])
                    )));
                }
                reached[to] = true;
                topology.parent[to] = Some(s);
                topology.order.push((s, from, to));
                queue.push_back(to);
            }
        }
        if let Some(s) = used.iter().position(|&used| !used) {
            let segment = &tree.segments[s];
            return Err(error(format!(
                "the segment from {:?} to {:?} um is not reached from the root at {:?} um",
                um(segment.a),
                um(segment.b),
                um(root_mm)
            )));
        }
        Ok(topology)
    }
}

/// A position in mm in um, as the errors name it.
fn um(at_mm: [f64; 3]) -> [f64; 3] {
    at_mm.map(|x| x * UM_PER_MM)
}

/// The graph as it is built, tree by tree.
struct Builder<'a> {
    raw: &'a VesselTrees,
    grid: &'a Grid,
    viscosity_pa_s: f64,
    graph: VesselGraph,
    /// Each node's `L / r^4` (um^-3) of the part of its piece before its pressure point
    /// ([`Node`]), towards the root.
    before: Vec<f64>,
    /// Each node's `L / r^4` (um^-3) of the part of its piece after its pressure point.
    after: Vec<f64>,
}

impl Builder<'_> {
    /// Adds the nodes, edges and roots of one tree. Returns the last piece of each segment, by
    /// the segment's index, where the segment is in the graph up to its end away from the root.
    fn add_tree(
        &mut self,
        tree: &RawTree,
        topology: &Topology,
    ) -> Result<Vec<Option<u32>>, VoxelError> {
        let mut last_pieces = vec![None; tree.segments.len()];
        let Some(root_mm) = tree.root else {
            return Ok(last_pieces);
        };
        let root_pa = (self.raw.node_pressures_pa)
            .get(&(tree.id, key(root_mm)))
            .copied();
        let floor_um = MIN_PIECE_OVER_VOXEL * self.grid.voxel_um;
        let ends_um =
            |from: usize, to: usize| (um(topology.position[from]), um(topology.position[to]));

        // For each node of the tree whether the graph goes on beyond it: a terminal in the closed
        // box sits on it, or a segment leaving it leads to a part inside the box or to such a
        // terminal. From the leaves to the root, with the box test alone, no piece held.
        let mut goes_on = vec![false; topology.position.len()];
        for terminal in self.raw.terminals.iter().filter(|t| t.tree == tree.id) {
            if let Some(&vertex) = topology.vertex.get(&key(terminal.at))
                && self.grid.in_closed_box(um(terminal.at))
            {
                goes_on[vertex] = true;
            }
        }
        for &(_, from, to) in topology.order.iter().rev() {
            let (a_um, b_um) = ends_um(from, to);
            if goes_on[to] || meets_box(self.grid, a_um, b_um) {
                goes_on[from] = true;
            }
        }

        // The piece at each node of the tree the segments leaving it link to: the last piece of
        // the segment arriving from the root. At the root none arrives, and each segment leaving
        // it has a root of its own.
        let mut at_vertex: Vec<Option<u32>> = vec![None; topology.position.len()];
        for &(s, from, to) in &topology.order {
            let (a_um, b_um) = ends_um(from, to);
            let pieces = clip_segment(self.grid, a_um, b_um);
            let beyond = goes_on[to];
            if pieces.is_empty() && !beyond {
                continue;
            }
            let segment = &tree.segments[s];
            let length_um = distance(a_um, b_um);
            let radius_um = segment_radius_um(tree.id, s, segment, a_um, b_um)?;
            let parts = parts_of(&pieces, beyond, length_um, self.grid.voxel_um);
            let parts = merge_slivers(&parts, length_um, floor_um);

            // Every index of this segment's pieces fits a u32, checked before any is made.
            let count = (self.graph.nodes.len() + parts.len()) as u64;
            if count > INDEX_LIMIT {
                return Err(VoxelError::Capacity {
                    what: "vessel pieces".into(),
                    count,
                    limit: INDEX_LIMIT,
                    within: "a 32-bit index holds",
                });
            }
            let start = self.graph.nodes.len() as u32;
            for (k, part) in parts.iter().enumerate() {
                let t_mid = 0.5 * (part.t0 + part.t1);
                let piece_um = (part.t1 - part.t0) * length_um;
                // The point at `t` along the segment, its ends exactly.
                let at = |t: f64| -> [f64; 3] {
                    if t == 1.0 {
                        return b_um;
                    }
                    std::array::from_fn(|axis| a_um[axis] + t * (b_um[axis] - a_um[axis]))
                };
                let centre_um = at(t_mid);
                // The voxel of the midpoint by the grid's convention; on an upper face of the
                // box, which holds no voxel, that of the part holding it; outside the box none.
                let voxel = (self.grid.voxel_of(centre_um))
                    .map_or(part.voxel, |ijk| Some(self.grid.index(ijk) as u64));
                self.graph.nodes.push(Node {
                    tree: tree.id,
                    voxel,
                    centre_um,
                    start_um: at(part.t0),
                    end_um: at(part.t1),
                    length_um: piece_um,
                    radius_um,
                    volume_um3: PI * radius_um * radius_um * piece_um,
                });
                // The pressure point: the midpoint, or the segment's far end for its last piece.
                let whole = piece_um / radius_um.powi(4);
                let is_last = k + 1 == parts.len();
                self.before.push(if is_last { whole } else { whole / 2.0 });
                self.after.push(if is_last { 0.0 } else { whole / 2.0 });
                if k > 0 {
                    let n = start + k as u32;
                    self.link(n - 1, n);
                }
            }

            // The first piece links to the piece at the node the segment leaves, the end of the
            // segment arriving there: the graph goes on beyond a node only where it reaches the
            // node, so the segment arriving is in the graph up to its end. At the root none
            // arrives, and the first piece is the node of a root of its own.
            match at_vertex[from] {
                Some(parent) => self.link(parent, start),
                None => {
                    let path = self.before[start as usize];
                    self.graph.roots.push(Root {
                        tree: tree.id,
                        node: start,
                        pressure_pa: root_pa,
                        conductance: PI / (8.0 * self.viscosity_pa_s * path),
                    });
                }
            }
            if parts.last().is_some_and(|last| last.t1 == 1.0) {
                let end = start + (parts.len() - 1) as u32;
                at_vertex[to] = Some(end);
                last_pieces[s] = Some(end);
            }
        }
        Ok(last_pieces)
    }

    /// Adds the edge from node `a` to node `b`, between their pressure points: the part of `a`
    /// after its pressure point and the part of `b` before its own in series ([`Edge`]).
    fn link(&mut self, a: u32, b: u32) {
        let path = self.after[a as usize] + self.before[b as usize];
        let resistance = 8.0 * self.viscosity_pa_s / PI * path;
        self.graph.edges.push(Edge {
            a,
            b,
            conductance: 1.0 / resistance,
        });
    }
}

/// The lumen of every tree of `raw`, the biliary tree's with the blood's, as capsules in um, a
/// capsule per segment of the radius the graph gives it ([`VesselGraph::rasterize`]), in the
/// order of the trees and of their segments: the space the vessels and the bile ducts take from
/// the tissue; and those of the biliary tree B among them, its lumen
/// ([`crate::Fractions::bile_lumen`]).
///
/// Errors: [`VoxelError::Vessels`] naming the tree and the segment for a radius that is not
/// finite and positive.
pub(crate) fn lumen_capsules(
    raw: &VesselTrees,
) -> Result<(Vec<Capsule>, Vec<Capsule>), VoxelError> {
    let (mut capsules, mut bile) = (Vec::new(), Vec::new());
    for tree in &raw.trees {
        for (s, segment) in tree.segments.iter().enumerate() {
            let (a, b) = (um(segment.a), um(segment.b));
            let r = segment_radius_um(tree.id, s, segment, a, b)?;
            capsules.push(Capsule { a, b, r });
            if tree.id == TreeId::B {
                bile.push(Capsule { a, b, r });
            }
        }
    }
    Ok((capsules, bile))
}

/// The radius of a segment in um: its `radius_mm` where the file states one, else that of a
/// cylinder of its volume and length. An error naming the segment where it is not finite and
/// positive.
fn segment_radius_um(
    tree: TreeId,
    s: usize,
    segment: &RawSegment,
    a_um: [f64; 3],
    b_um: [f64; 3],
) -> Result<f64, VoxelError> {
    let radius = match segment.radius_mm {
        Some(radius_mm) => radius_mm * UM_PER_MM,
        None => radius_um(segment.volume_l, distance(a_um, b_um) / UM_PER_MM),
    };
    if !(radius.is_finite() && radius > 0.0) {
        return Err(VoxelError::Vessels(VesselError::Geometry {
            message: format!(
                "tree {}: segment {s} from {a_um:?} to {b_um:?} um has the radius {radius} um",
                tree.letter()
            ),
        }));
    }
    Ok(radius)
}

/// A part of a segment's centerline in the graph: a piece inside one voxel ([`Piece`]), or a part
/// outside the box (`voxel` `None`), from `t0` to `t1` along the segment as [`Piece`] states it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Part {
    /// The voxel, by its linear index ([`Grid::index`]); `None` outside the box.
    voxel: Option<u64>,
    /// Where the part starts along the segment, from 0 at its first point to 1 at its last.
    t0: f64,
    /// Where the part ends along the segment.
    t1: f64,
}

/// The parts of a segment of length `length_um` in the graph, in order along it, with `pieces` its
/// pieces in the box ([`clip_segment`], contiguous) and `beyond` whether a part inside the box
/// follows its end: the part before the box, the pieces, and the part after the box where
/// `beyond` holds; the whole segment outside the box where it has no piece in the box. Each part
/// outside the box is split into `ceil(L / voxel_um)` equal parts, none longer than a voxel, as
/// the pieces inside resolve the vessel.
fn parts_of(pieces: &[Piece], beyond: bool, length_um: f64, voxel_um: f64) -> Vec<Part> {
    let mut parts = Vec::with_capacity(pieces.len() + 2);
    let outside = |t0: f64, t1: f64| {
        let n = ((t1 - t0) * length_um / voxel_um).ceil().max(1.0) as usize;
        let t = move |k: usize| {
            if k == n {
                t1
            } else {
                t0 + (t1 - t0) * k as f64 / n as f64
            }
        };
        (0..n).map(move |k| Part {
            voxel: None,
            t0: t(k),
            t1: t(k + 1),
        })
    };
    let (Some(first), Some(last)) = (pieces.first(), pieces.last()) else {
        return outside(0.0, 1.0).collect();
    };
    if first.t0 > 0.0 {
        parts.extend(outside(0.0, first.t0));
    }
    parts.extend(pieces.iter().map(|piece| Part {
        voxel: Some(piece.voxel),
        t0: piece.t0,
        t1: piece.t1,
    }));
    if beyond && last.t1 < 1.0 {
        parts.extend(outside(last.t1, 1.0));
    }
    parts
}

/// The parts of one segment with the slivers merged: while a part is shorter than `floor_um`
/// and the segment has more than one, the shortest such part (the first of equals) merges into
/// the longer of its neighbours (the one before it of equals), inside the box or outside. A merged
/// part spans both, and lies in the voxel of the part holding its midpoint, or outside the box
/// with it (the node takes the voxel of its midpoint by the grid's convention where that differs,
/// on a voxel face).
fn merge_slivers(parts: &[Part], length_um: f64, floor_um: f64) -> Vec<Part> {
    // Runs of consecutive parts, `[start, end)`.
    let mut runs: Vec<(usize, usize)> = (0..parts.len()).map(|i| (i, i + 1)).collect();
    let length = |(start, end): (usize, usize)| (parts[end - 1].t1 - parts[start].t0) * length_um;
    while runs.len() > 1 {
        let Some(i) = (0..runs.len())
            .filter(|&i| length(runs[i]) < floor_um)
            .min_by(|&i, &j| length(runs[i]).total_cmp(&length(runs[j])))
        else {
            break;
        };
        let j = if i == 0 {
            1
        } else if i + 1 == runs.len() || length(runs[i - 1]) >= length(runs[i + 1]) {
            i - 1
        } else {
            i + 1
        };
        let (lo, hi) = (i.min(j), i.max(j));
        runs[lo] = (runs[lo].0, runs[hi].1);
        runs.remove(hi);
    }
    (runs.into_iter())
        .map(|(start, end)| {
            let (t0, t1) = (parts[start].t0, parts[end - 1].t1);
            let t_mid = 0.5 * (t0 + t1);
            let voxel = (parts[start..end].iter())
                .find(|part| part.t1 >= t_mid)
                .map_or(parts[end - 1].voxel, |part| part.voxel);
            Part { voxel, t0, t1 }
        })
        .collect()
}

/// The distance between two points.
fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3)
        .map(|axis| (b[axis] - a[axis]).powi(2))
        .sum::<f64>()
        .sqrt()
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use contracts::Phase;
    use vessels::{RawSegment, RawTerminal, RawTree, TreeId, VesselTrees};

    use super::{VesselGraph, terminal_points};
    use crate::{Grid, VoxelError};

    #[test]
    fn a_joined_graph_has_the_second_graphs_pieces_after_the_first() {
        // Two straight trees on a grid of 4 x 1 x 1 voxels of 100 um: A's graph and then B's,
        // B's edges, root and terminal on its pieces in their new places.
        let grid = Grid::new([[0.0; 3], [400.0, 100.0, 100.0]], 100.0).unwrap();
        let tree = |id: TreeId, y: f64| RawTree {
            id,
            is_inflow: id == TreeId::A,
            root: Some([0.0, y, 0.05]),
            segments: vec![RawSegment {
                a: [0.0, y, 0.05],
                b: [0.35, y, 0.05],
                volume_l: 0.0,
                radius_mm: Some(0.01),
            }],
        };
        let terminal = |tree: TreeId, y: f64| RawTerminal {
            tree,
            row: 0,
            at: [0.35, y, 0.05],
            pressure_pa: None,
            flow_um3_per_s: None,
            pressure_flow_um3_per_s: None,
        };
        let raw = VesselTrees {
            trees: vec![tree(TreeId::A, 0.03), tree(TreeId::B, 0.07)],
            terminals: vec![terminal(TreeId::A, 0.03), terminal(TreeId::B, 0.07)],
            node_pressures_pa: HashMap::new(),
        };
        let blood = VesselGraph::rasterize(&raw, &grid, 0.0024, Phase::Blood).unwrap();
        let bile = VesselGraph::rasterize(&raw, &grid, 0.001, Phase::Bile).unwrap();
        let joined = blood.joined(&bile);
        let n = blood.nodes.len();
        assert_eq!(joined.nodes[..n], blood.nodes[..]);
        assert_eq!(joined.nodes[n..], bile.nodes[..]);
        assert_eq!(joined.edges[..blood.edges.len()], blood.edges[..]);
        for (e, edge) in joined.edges[blood.edges.len()..].iter().zip(&bile.edges) {
            assert_eq!((e.a, e.b), (edge.a + n as u32, edge.b + n as u32));
            assert_eq!(e.conductance, edge.conductance);
        }
        assert_eq!(joined.roots.len(), 2);
        assert_eq!(joined.roots[1].node, bile.roots[0].node + n as u32);
        assert_eq!(joined.roots[1].tree, TreeId::B);
        assert_eq!(joined.terminals[1].node, bile.terminals[0].node + n as u32);
        let at = |g: &VesselGraph, node: u32| g.nodes[node as usize].tree;
        assert_eq!(at(&joined, joined.terminals[1].node), TreeId::B);
    }

    /// The beads need only the terminals: a radius that is no radius on a segment no terminal
    /// ends keeps the trees from being a graph, which a beads run then writes no vessels of, but
    /// not the terminals from being placed.
    #[test]
    fn a_bad_radius_away_from_the_terminals_stops_the_graph_but_not_the_terminals() {
        let grid = Grid::new([[0.0; 3], [400.0, 100.0, 100.0]], 100.0).unwrap();
        let (root, joint, tip) = ([0.05; 3], [0.2, 0.05, 0.05], [0.35, 0.05, 0.05]);
        let segment = |a, b, radius_mm| RawSegment {
            a,
            b,
            volume_l: 0.0,
            radius_mm: Some(radius_mm),
        };
        let raw = VesselTrees {
            trees: vec![RawTree {
                id: TreeId::A,
                is_inflow: true,
                root: Some(root),
                segments: vec![segment(root, joint, 0.0), segment(joint, tip, 0.01)],
            }],
            terminals: vec![RawTerminal {
                tree: TreeId::A,
                row: 0,
                at: tip,
                pressure_pa: Some(1000.0),
                flow_um3_per_s: None,
                pressure_flow_um3_per_s: None,
            }],
            node_pressures_pa: HashMap::new(),
        };
        let terminals = terminal_points(&raw, &grid).unwrap();
        assert_eq!(terminals.len(), 1);
        assert_eq!(terminals[0].radius_um, 10.0);
        let error = VesselGraph::rasterize(&raw, &grid, 0.0024, Phase::Blood).unwrap_err();
        assert!(matches!(error, VoxelError::Vessels(_)), "{error:?}");
        assert!(error.to_string().contains("segment 0"), "{error}");
    }
}
