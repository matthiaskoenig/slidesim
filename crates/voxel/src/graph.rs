//! The vascular trees as graphs of vessel pieces over the voxels.
//!
//! Every segment of the arterial, portal and venous trees is clipped against the voxels along its
//! centerline ([`clip_segment`]); each piece inside one voxel becomes a node with its true length,
//! radius and lumen volume, linked to the pieces before and after it along the segment, and the
//! segments are linked to each other where they meet. The trees stay trees: a node per piece, not
//! per voxel, so a vessel thinner than a voxel keeps its exact length and resistance, and the tree
//! part of the pressure solve is a sweep from the leaves to the roots.

use std::collections::{HashMap, VecDeque};
use std::f64::consts::PI;

use vessels::{
    Capsule, RawSegment, RawTerminal, RawTree, TreeId, VesselError, VesselTrees, radius_um,
};

use crate::clip::{MIN_PIECE_OVER_VOXEL, Piece, clip_segment};
use crate::{Grid, VoxelError};

/// Micrometres per millimetre: the vessel sets state their positions in mm.
const UM_PER_MM: f64 = 1000.0;

/// The most voxels and the most vessel pieces the graph's `u32` indices hold, 2^32.
pub(crate) const INDEX_LIMIT: u64 = 1 << 32;

/// The vessel trees of a set as one graph of pieces: the nodes of the arterial tree first, then
/// those of the portal and of the venous tree. The biliary tree carries no flow and has no nodes.
#[derive(Debug, Clone, PartialEq)]
pub struct VesselGraph {
    /// The vessel pieces, tree by tree, each tree's from its roots to its leaves.
    pub nodes: Vec<Node>,
    /// The links between pieces: along a segment, and from the last piece of a segment to the
    /// first piece of each segment it branches into.
    pub edges: Vec<Edge>,
    /// Where each tree enters the box, the nodes whose pressure the circulation outside sets.
    pub roots: Vec<Root>,
    /// The terminals of the three trees, where they exchange with the tissue, in the order of
    /// `T.arrow`.
    pub terminals: Vec<GraphTerminal>,
}

/// One vessel piece: the part of a segment's centerline inside one voxel, or several such parts
/// merged where one of them is a sliver shorter than [`MIN_PIECE_OVER_VOXEL`] voxels.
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
    /// The voxel the piece lies in, by its linear index ([`Grid::index`]): for merged parts, the
    /// voxel of the merged piece's midpoint.
    pub voxel: u32,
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
/// `node` by `conductance`. The root point is the tree's root ([`RawTree::root`]) in or outside
/// the box: for a root inside the box the node is the first piece at it, and for a root outside
/// the node is the first piece where the tree enters the box, with the vessels between the two
/// in `conductance`.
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
    /// in um^3/(s Pa): the vessels in series along the way, `1/G = 8 mu / pi (sum L_i / r_i^4 +
    /// U / r^4)`, the sum over the parts outside the box (whole segments with their true lengths
    /// and radii, and the part of the entering segment before the box) and the last term the
    /// node's piece up to its pressure point: its half, or the whole piece where it is also the
    /// last piece of its segment. For a root inside the box only that last term.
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
    /// The graph of pieces of the arterial, portal and venous trees of `raw` over the voxels of
    /// `grid`, with the blood viscosity `viscosity_pa_s` for the conductances. The biliary tree is
    /// left out.
    ///
    /// Each tree's topology comes from the segment ends, which meet where their positions in mm are
    /// equal to the bit, and is oriented from [`RawTree::root`]. A segment's radius is its
    /// `radius_mm` where the file states one, else the radius of a cylinder of its volume and
    /// length ([`radius_um`]).
    ///
    /// Each segment is clipped to the box: the parts outside it are dropped, and a segment end or a
    /// terminal on an upper face of the box counts as in it (in the voxel its piece ends in). Where
    /// the path from a root outside the box enters it (as the inlet of each tree of set 10 does the
    /// box of the finite element study), the first piece inside is the node of a [`Root`], whose
    /// conductance holds the vessels outside. Where a segment leaves the box elsewhere, the tree in
    /// the box ends there: no flow goes on beyond the cut. A path that runs along an upper face of
    /// the box, which belongs to no voxel, leaves the box there, and the segment taking it back
    /// inside is a re-entry, an error below. The cut ends of a window, and so trees cut by the box,
    /// are left to the window runs (plan 5), which feed them from a coarse run.
    ///
    /// A piece shorter than [`MIN_PIECE_OVER_VOXEL`] times the voxel size merges into the longer of
    /// its neighbours along the segment, until every piece is at least that long or the segment is
    /// one piece; the merged piece keeps the summed length and lies in the voxel of its midpoint,
    /// by the convention of [`Grid::voxel_of`] (a midpoint on a voxel face lies in the voxel above
    /// it; on an upper face of the box, in the voxel of the piece holding it).
    ///
    /// Where segments meet, the last piece of the segment towards the root links to the first piece
    /// of each segment it branches into. At a root inside the box with several segments (the hub of
    /// the test fixture; the roots of the real sets are leaves), the first piece of the first
    /// segment is the root node and the others link to it: an approximation of the resistance,
    /// adding the whole root piece to the paths of the others, which keeps the tree one tree.
    /// Their path runs from the root point to the root piece's pressure point (its half, or all
    /// of a single piece) and on through the rest of it (the other half, or nothing). Elsewhere
    /// the pressure point of a segment's last piece is the segment's far end ([`Node`]), so the
    /// path resistances are exact. A terminal sits on the last piece of the segment ending at its
    /// point, whose pressure is the terminal point's.
    ///
    /// Errors: [`VoxelError::Topology`] naming the tree for a tree with segments and no root, a
    /// root at no segment end, a segment of length zero (its two ends equal), a cycle, a segment
    /// not reached from the root, a segment that enters the box after its path from the root has
    /// crossed the box (a cut end no root feeds), or two entries into the box sharing a vessel
    /// outside it (which two roots cannot represent); [`VoxelError::Terminal`] naming the tree and
    /// the point for a terminal at a position that is not finite, outside the box, at no node of
    /// its tree, or on its root; [`VoxelError::Vessels`] naming the tree and the segment for an end
    /// that is not finite or a radius that is not finite and positive; [`VoxelError::Capacity`] for
    /// a grid of more than 2^32 voxels or a graph of more than 2^32 pieces, what its 32-bit indices
    /// hold.
    pub fn rasterize(
        raw: &VesselTrees,
        grid: &Grid,
        viscosity_pa_s: f64,
    ) -> Result<VesselGraph, VoxelError> {
        if grid.len() as u64 > INDEX_LIMIT {
            return Err(VoxelError::Capacity {
                what: "voxels",
                count: grid.len() as u64,
                limit: INDEX_LIMIT,
                within: "a 32-bit index holds",
            });
        }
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
        let mut trees = HashMap::new();
        for tree in raw.trees.iter().filter(|tree| tree.id != TreeId::B) {
            let topology = Topology::of(tree)?;
            let last_pieces = builder.add_tree(tree, &topology)?;
            trees.insert(tree.id, (topology, last_pieces));
        }
        for terminal in raw.terminals.iter().filter(|t| t.tree != TreeId::B) {
            let topology = trees.get(&terminal.tree).map(|(topology, _)| topology);
            let (at_um, segment) = place_terminal(terminal, grid, topology)?;
            let Some(node) = trees[&terminal.tree].1[segment] else {
                return Err(VoxelError::Terminal {
                    tree: terminal.tree,
                    at_um,
                    message: "its segment has no piece in the box".to_string(),
                });
            };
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
/// each with the radius of the segment it ends: the terminals [`VesselGraph::rasterize`] places,
/// with the same checks of the trees' topology and of the terminals and the same radius, but no
/// vessel pieces.
///
/// Errors: those of [`VesselGraph::rasterize`] for the topology of a tree and for a terminal,
/// but for a terminal whose segment has no piece in the box; [`VoxelError::Vessels`] for the
/// radius of a segment ending at a terminal that is not finite and positive.
pub(crate) fn terminal_points(
    raw: &VesselTrees,
    grid: &Grid,
) -> Result<Vec<TerminalPoint>, VoxelError> {
    let mut trees = HashMap::new();
    for tree in raw.trees.iter().filter(|tree| tree.id != TreeId::B) {
        trees.insert(tree.id, (tree, Topology::of(tree)?));
    }
    (raw.terminals.iter())
        .filter(|t| t.tree != TreeId::B)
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
    /// the segment's index, where its part in the box reaches the segment's end away from the
    /// root.
    fn add_tree(
        &mut self,
        tree: &RawTree,
        topology: &Topology,
    ) -> Result<Vec<Option<u32>>, VoxelError> {
        // The piece at each node of the tree the segments leaving it link to: the last piece of
        // the segment arriving from the root, or the first piece of the first segment leaving a
        // node that none arrives at inside the box.
        let mut at_vertex: Vec<Option<u32>> = vec![None; topology.position.len()];
        // For each node whose path from the root lies wholly outside the box, the sum of
        // `L / r^4` along that path (um^-3); `None` once the path has crossed the box.
        let mut outside: Vec<Option<f64>> = vec![None; topology.position.len()];
        // The node each segment leaves, and whether a root's path outside the box runs along it.
        let mut upstream = vec![0; tree.segments.len()];
        let mut feeds_root = vec![false; tree.segments.len()];
        let mut last_pieces = vec![None; tree.segments.len()];
        let Some(root_mm) = tree.root else {
            return Ok(last_pieces);
        };
        if let Some(&root) = topology.vertex.get(&key(root_mm)) {
            outside[root] = Some(0.0);
        }
        let root_pa = (self.raw.node_pressures_pa)
            .get(&(tree.id, key(root_mm)))
            .copied();
        let floor_um = MIN_PIECE_OVER_VOXEL * self.grid.voxel_um;
        for &(s, from, to) in &topology.order {
            upstream[s] = from;
            let segment = &tree.segments[s];
            let (a_um, b_um) = (um(topology.position[from]), um(topology.position[to]));
            let length_um = distance(a_um, b_um);
            let radius_um = segment_radius_um(tree.id, s, segment, a_um, b_um)?;
            let pieces = merge_slivers(&clip_segment(self.grid, a_um, b_um), length_um, floor_um);
            let (Some(first), Some(last)) = (pieces.first(), pieces.last()) else {
                outside[to] = outside[from].map(|sum| sum + length_um / radius_um.powi(4));
                continue;
            };

            // Every index of this segment's pieces fits a u32, checked before any is made.
            let count = (self.graph.nodes.len() + pieces.len()) as u64;
            if count > INDEX_LIMIT {
                return Err(VoxelError::Capacity {
                    what: "vessel pieces",
                    count,
                    limit: INDEX_LIMIT,
                    within: "a 32-bit index holds",
                });
            }
            let start = self.graph.nodes.len() as u32;
            for (k, piece) in pieces.iter().enumerate() {
                let t_mid = 0.5 * (piece.t0 + piece.t1);
                let piece_um = (piece.t1 - piece.t0) * length_um;
                // The point at `t` along the segment, its ends exactly.
                let at = |t: f64| -> [f64; 3] {
                    if t == 1.0 {
                        return b_um;
                    }
                    std::array::from_fn(|axis| a_um[axis] + t * (b_um[axis] - a_um[axis]))
                };
                let centre_um = at(t_mid);
                // The voxel of the midpoint by the grid's convention; on an upper face of the
                // box, which holds no voxel, that of the piece of the clip holding it.
                let voxel = (self.grid.voxel_of(centre_um))
                    .map_or(piece.voxel, |ijk| self.grid.index(ijk) as u32);
                self.graph.nodes.push(Node {
                    tree: tree.id,
                    voxel,
                    centre_um,
                    start_um: at(piece.t0),
                    end_um: at(piece.t1),
                    length_um: piece_um,
                    radius_um,
                    volume_um3: PI * radius_um * radius_um * piece_um,
                });
                // The pressure point: the midpoint, or the segment's far end for its last piece.
                let whole = piece_um / radius_um.powi(4);
                let is_last = k + 1 == pieces.len();
                self.before.push(if is_last { whole } else { whole / 2.0 });
                self.after.push(if is_last { 0.0 } else { whole / 2.0 });
                if k > 0 {
                    let n = start + k as u32;
                    self.link(n - 1, n);
                }
            }

            // The first piece links to the piece at the node the segment leaves; else the tree
            // enters the box here, fed from the root along a path outside the box.
            match (first.t0 == 0.0, at_vertex[from]) {
                (true, Some(parent)) => self.link(parent, start),
                (starts_at_node, _) => {
                    let error = |message: String| VoxelError::Topology {
                        tree: tree.id,
                        message,
                    };
                    let entry_um: [f64; 3] = std::array::from_fn(|axis| {
                        a_um[axis] + first.t0 * (b_um[axis] - a_um[axis])
                    });
                    let Some(sum) = outside[from] else {
                        return Err(error(format!(
                            "the segment from {a_um:?} to {b_um:?} um enters the box at \
                             {entry_um:?} um after its path from the root has crossed the box: \
                             no root feeds that cut end"
                        )));
                    };
                    // The path outside the box of this entry is its own: walk it to the root.
                    let mut node = from;
                    while let Some(p) = topology.parent[node] {
                        if std::mem::replace(&mut feeds_root[p], true) {
                            return Err(error(format!(
                                "the tree enters the box at {entry_um:?} um and elsewhere, both \
                                 through the segment from {:?} to {:?} um outside it",
                                um(topology.position[upstream[p]]),
                                um(topology.position[node])
                            )));
                        }
                        node = upstream[p];
                    }
                    if starts_at_node {
                        at_vertex[from] = Some(start);
                    }
                    let path = sum
                        + first.t0 * length_um / radius_um.powi(4)
                        + self.before[start as usize];
                    self.graph.roots.push(Root {
                        tree: tree.id,
                        node: start,
                        pressure_pa: root_pa,
                        conductance: PI / (8.0 * self.viscosity_pa_s * path),
                    });
                }
            }
            if last.t1 == 1.0 {
                let end = start + (pieces.len() - 1) as u32;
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

/// The lumen of the arterial, portal and venous trees of `raw` as capsules in um, a capsule per
/// segment of the radius the graph gives it ([`VesselGraph::rasterize`]), in the order of the
/// trees and of their segments. The biliary tree is left out, as the graph leaves it out.
///
/// Errors: [`VoxelError::Vessels`] naming the tree and the segment for a radius that is not
/// finite and positive.
pub(crate) fn lumen_capsules(raw: &VesselTrees) -> Result<Vec<Capsule>, VoxelError> {
    let mut capsules = Vec::new();
    for tree in raw.trees.iter().filter(|tree| tree.id != TreeId::B) {
        for (s, segment) in tree.segments.iter().enumerate() {
            let (a, b) = (um(segment.a), um(segment.b));
            let r = segment_radius_um(tree.id, s, segment, a, b)?;
            capsules.push(Capsule { a, b, r });
        }
    }
    Ok(capsules)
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

/// The pieces of one segment with the slivers merged: while a piece is shorter than `floor_um`
/// and the segment has more than one, the shortest such piece (the first of equals) merges into
/// the longer of its neighbours (the one before it of equals). A merged piece spans both, and
/// lies in the voxel of the piece of the clip holding its midpoint (the node takes the voxel of
/// its midpoint by the grid's convention where that differs, on a voxel face).
fn merge_slivers(pieces: &[Piece], length_um: f64, floor_um: f64) -> Vec<Piece> {
    // Runs of consecutive pieces of the clip, `[start, end)`.
    let mut runs: Vec<(usize, usize)> = (0..pieces.len()).map(|i| (i, i + 1)).collect();
    let length = |(start, end): (usize, usize)| (pieces[end - 1].t1 - pieces[start].t0) * length_um;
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
            let (t0, t1) = (pieces[start].t0, pieces[end - 1].t1);
            let t_mid = 0.5 * (t0 + t1);
            let voxel = (pieces[start..end].iter())
                .find(|piece| piece.t1 >= t_mid)
                .map_or(pieces[end - 1].voxel, |piece| piece.voxel);
            Piece { voxel, t0, t1 }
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
