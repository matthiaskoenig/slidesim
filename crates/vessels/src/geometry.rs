//! The vessel trees as one solid: a union of capsules, in micrometres.
//!
//! A segment is a capsule - a cylinder with a hemisphere at each end - of the segment's own
//! radius. The hemispheres are what the design asks for at the joints: two segments that share a
//! node share the ball at that node, so a union of capsules joins the tree without any special
//! treatment of the branch points. The union is read through its signed distance, which is what
//! the mesher's level sets take.

use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

use rstar::AABB;
use rstar::RTree;
use rstar::primitives::{GeomWithData, Rectangle};

use crate::random::Random;
use crate::read::{RawTree, TreeId, VOLUME_UNIT_MM3, VesselError, VesselTrees};

type P3 = [f64; 3];
type Boxes = RTree<GeomWithData<Rectangle<P3>, usize>>;

/// Micrometres per millimetre. The vessel files are in mm and the mesher works in um, so this is
/// the only scale in the crate and it appears here alone.
const UM_PER_MM: f64 = 1000.0;

/// Samples per axis of the jittered grid [`Vessels::union_volume_um3`] draws, so a million
/// samples in all. One sample per cell of a regular grid, offset inside its cell, keeps the
/// estimate off the axis-aligned structure of the trees; at a million samples the standard error
/// is below 0.7 % of a union that fills at least 2 % of its own bounding box, which every real
/// set does.
const UNION_SAMPLES_PER_AXIS: usize = 100;

/// The seed of that jitter, fixed so the reported volume is the same on every run.
const UNION_SEED: u64 = 0x5851_f42d_4c95_7f2d;

/// How far past a disc, as a fraction of its own radius, [`Vessels::is_swallowed`] looks for
/// tissue. Small enough that a disc on the boundary is never called swallowed, large enough to be
/// clear of the plane itself.
const SWALLOW_PROBE: f64 = 0.01;

/// One vessel segment as a solid: the capsule of radius `r` around the axis from `a` to `b`, in
/// micrometres.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Capsule {
    /// The first end of the axis, in um.
    pub a: P3,
    /// The second end of the axis, in um.
    pub b: P3,
    /// The radius, in um.
    pub r: f64,
}

impl Capsule {
    /// The signed distance from `x` to the capsule's surface, in um: negative inside, zero on the
    /// surface, positive outside. A capsule whose ends coincide is the ball around them.
    pub fn distance(&self, x: P3) -> f64 {
        let axis = sub(self.b, self.a);
        let from_a = sub(x, self.a);
        let length2 = dot(axis, axis);
        // A segment of zero length after the scaling to um is a ball at `a`, not a division.
        let t = if length2 > 0.0 {
            (dot(from_a, axis) / length2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let to_axis = sub(from_a, scale(axis, t));
        dot(to_axis, to_axis).sqrt() - self.r
    }

    /// The axis box widened by the radius: the smallest box holding the capsule.
    pub fn bounds(&self) -> [P3; 2] {
        let mut lo = [0.0; 3];
        let mut hi = [0.0; 3];
        for k in 0..3 {
            lo[k] = self.a[k].min(self.b[k]) - self.r;
            hi[k] = self.a[k].max(self.b[k]) + self.r;
        }
        [lo, hi]
    }

    /// The capsule's own volume in um^3: the cylinder and its two hemispherical caps. The union
    /// of the capsules is smaller than the sum of these, because neighbours share their joints.
    pub fn volume_um3(&self) -> f64 {
        let length = dot(sub(self.b, self.a), sub(self.b, self.a)).sqrt();
        PI * self.r * self.r * length + 4.0 / 3.0 * PI * self.r.powi(3)
    }
}

/// A terminal disc: the flat face where one tree exchanges with the tissue, in um.
///
/// A capsule ends in a ball, not a flat cap, so the disc is not part of the plain capsule union
/// and has to be made: the lumen of the segment it ends is truncated by the half-space behind the
/// disc, which turns the ball end into the disc.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Disc {
    /// The terminal node, in um.
    pub at: P3,
    /// The unit normal, pointing out of the tree along the segment the disc ends.
    pub normal: P3,
    /// The radius of the segment the disc ends, in um, which is also the disc's.
    pub r: f64,
    /// The tree the disc belongs to, never [`TreeId::B`].
    pub tree: TreeId,
}

/// The radius in um of a cylinder of `volume_l` litres over `length_mm` millimetres.
///
/// The sets that do not carry a `radius_mm` column state only the volume, and the generator's own
/// radius is this one: the files that carry both agree with it to rounding.
pub fn radius_um(volume_l: f64, length_mm: f64) -> f64 {
    UM_PER_MM * (VOLUME_UNIT_MM3 * volume_l / (PI * length_mm)).sqrt()
}

/// Every vessel of a set as one solid, with the index that makes its distance cheap to ask for.
pub struct Vessels {
    pub(crate) capsules: Vec<Capsule>,
    pub(crate) trees: Vec<TreeId>,
    boxes: Boxes,
    /// The capsules the cutoff dropped, with their own index: they are not part of the mesh, but
    /// their volume is reported.
    dropped: Vec<Capsule>,
    dropped_boxes: Boxes,
    pub(crate) discs: Vec<Disc>,
    /// Per capsule, the discs that truncate it: an index into `discs`.
    planes: Vec<Vec<usize>>,
    /// Per disc, whether another lumen covers the tissue side of it.
    swallowed: Vec<bool>,
    /// Per disc, whether another disc sits at the same point.
    coincident: Vec<bool>,
    /// How many of `dropped` are at or above the cutoff and went only because the root could no
    /// longer reach them.
    unreachable: usize,
}

/// Its sizes, not its contents: a set of 10000 holds 85252 capsules and its index is not worth
/// printing.
impl std::fmt::Debug for Vessels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Vessels")
            .field("capsules", &self.capsules.len())
            .field("dropped", &self.dropped.len())
            .field("discs", &self.discs.len())
            .field("swallowed", &self.swallowed())
            .finish()
    }
}

impl Vessels {
    /// The capsules of `raw`, in um, pruned at `cutoff_um`, with a terminal disc at every leaf of
    /// what survives except each tree's root.
    ///
    /// The cutoff is what makes the large sets meshable: the thinnest segments of a set of 10000
    /// are far below the size a mesh of the whole block can resolve, and a wall it cannot resolve
    /// is a wall the mesher would spend its budget on for nothing. It prunes rather than
    /// punctures: a segment is kept when it is at or above the cutoff and the tree's root still
    /// reaches it through segments which are, so what is left is a connected tree hanging off the
    /// root, never a floating island behind a vessel which is gone.
    ///
    /// The terminals move with it. A terminal is a reference point where flow enters or leaves
    /// the tissue, not a fixed point of the anatomy, so a terminal whose own vessel the cutoff
    /// dropped moves up to the end of the vessel which carried it, and several terminals behind
    /// one dropped vessel become one. At a cutoff of zero the discs are exactly the terminals the
    /// table lists.
    ///
    /// Errors with [`VesselError::Geometry`] for a cutoff that is not finite and non-negative, for
    /// a segment whose radius is not finite and positive - a segment of zero length with no radius
    /// column, for instance, whose radius cannot be derived from its volume - for a terminal that
    /// is not a node of its own tree or is not a leaf of it, for a tree whose root cannot be told
    /// apart, and for a cutoff which leaves a tree with no vessel at all.
    pub fn new(raw: &VesselTrees, cutoff_um: f64) -> Result<Vessels, VesselError> {
        if !(cutoff_um.is_finite() && cutoff_um >= 0.0) {
            return Err(VesselError::Geometry {
                message: format!("the radius cutoff must be finite and >= 0, got {cutoff_um}"),
            });
        }

        // Every segment as a capsule first, before the cutoff, with its nodes indexed so that a
        // terminal can find the segment it ends.
        let mut all = Vec::new();
        let mut all_trees = Vec::new();
        let mut nodes_of: Vec<[[u64; 3]; 2]> = Vec::new();
        let mut ends: HashMap<(TreeId, [u64; 3]), Vec<usize>> = HashMap::new();
        for RawTree { id, segments, .. } in &raw.trees {
            for segment in segments {
                let length_mm = {
                    let d = sub(segment.b, segment.a);
                    dot(d, d).sqrt()
                };
                let r = match segment.radius_mm {
                    Some(r) => r * UM_PER_MM,
                    None => radius_um(segment.volume_l, length_mm),
                };
                if !(r.is_finite() && r > 0.0) {
                    return Err(VesselError::Geometry {
                        message: format!(
                            "tree {}: the segment from {:?} to {:?} mm, {length_mm} mm long and \
                             {} L, has a radius of {r} um",
                            id.letter(),
                            segment.a,
                            segment.b,
                            segment.volume_l
                        ),
                    });
                }
                let index = all.len();
                for node in [segment.a, segment.b] {
                    ends.entry((*id, key(node))).or_default().push(index);
                }
                nodes_of.push([key(segment.a), key(segment.b)]);
                all.push(Capsule {
                    a: segment.a.map(|x| x * UM_PER_MM),
                    b: segment.b.map(|x| x * UM_PER_MM),
                    r,
                });
                all_trees.push(*id);
            }
        }

        // The terminal table says where each tree exchanges, and it is checked against the
        // trees, but it is the topology which places the discs: every leaf of what survives the
        // cutoff, except the root. At a cutoff of zero those are exactly the leaves the table
        // lists; above it a terminal whose own vessel is gone moves up to the end of the vessel
        // which carried it, because a terminal is a reference point where flow enters or leaves,
        // not a fixed point of the anatomy.
        let mut claimed: HashSet<(TreeId, [u64; 3])> = HashSet::new();
        let mut listed: HashMap<TreeId, HashSet<[u64; 3]>> = HashMap::new();
        for terminal in &raw.terminals {
            let node = (terminal.tree, key(terminal.at));
            listed.entry(terminal.tree).or_default().insert(node.1);
            if terminal.tree == TreeId::B {
                continue;
            }
            let Some(segments) = ends.get(&node) else {
                return Err(VesselError::Geometry {
                    message: format!(
                        "tree {}: the terminal at {:?} mm is not a node of that tree",
                        terminal.tree.letter(),
                        terminal.at
                    ),
                });
            };
            // A terminal is a leaf. A node where several segments of its own tree meet is no leaf
            // of it, so it is not a place the tree can end, and the table is wrong about it.
            if segments.len() != 1 {
                return Err(VesselError::Geometry {
                    message: format!(
                        "tree {}: the terminal at {:?} mm is a node of {} segments of that tree, \
                         so it is no leaf and the tree does not end there",
                        terminal.tree.letter(),
                        terminal.at,
                        segments.len()
                    ),
                });
            }
            if !claimed.insert(node) {
                return Err(VesselError::Geometry {
                    message: format!(
                        "tree {}: the terminal at {:?} mm is listed twice, so its condition would \
                         be imposed on one disc twice",
                        terminal.tree.letter(),
                        terminal.at
                    ),
                });
            }
        }

        // The root of each tree: where it meets the rest of the circulation instead of the
        // tissue. Only the file knows it, through `start_edge`; a set which states none leaves
        // the cutoff to prune by radius alone, without the walk below.
        let mut roots: HashMap<TreeId, [u64; 3]> = HashMap::new();
        for RawTree { id, root, .. } in &raw.trees {
            let Some(at) = root else { continue };
            let node = key(*at);
            if !ends.contains_key(&(*id, node)) {
                return Err(VesselError::Geometry {
                    message: format!(
                        "tree {}: the root at {at:?} mm, which start_edge names, is not a node of \
                         that tree",
                        id.letter()
                    ),
                });
            }
            roots.insert(*id, node);
        }

        // The cutoff, walked from the root: a segment is kept when it is thick enough and the
        // root still reaches it through segments which are. A thick segment behind a thin one is
        // dropped with it, because no flow could reach it once the thin one is gone.
        let mut kept = vec![false; all.len()];
        for RawTree { id, segments, .. } in &raw.trees {
            if segments.is_empty() {
                continue;
            }
            match roots.get(id) {
                // Walked from the root: a segment is kept when it is thick enough and the root
                // still reaches it through segments which are.
                Some(&root) => {
                    let mut seen: HashSet<[u64; 3]> = HashSet::from([root]);
                    let mut stack = vec![root];
                    while let Some(node) = stack.pop() {
                        for &i in ends.get(&(*id, node)).into_iter().flatten() {
                            if kept[i] || all[i].r < cutoff_um {
                                continue;
                            }
                            kept[i] = true;
                            let [a, b] = nodes_of[i];
                            let far = if a == node { b } else { a };
                            if seen.insert(far) {
                                stack.push(far);
                            }
                        }
                    }
                }
                // No root to walk from, so the radius is the whole of the cutoff.
                None => {
                    for i in 0..all.len() {
                        kept[i] |= all_trees[i] == *id && all[i].r >= cutoff_um;
                    }
                }
            }
            // A tree which exchanges must keep something to exchange through. The biliary tree
            // is closed and only excludes volume, so losing it whole is a loss of volume, not of
            // a boundary condition; a tree with no root exchanges nowhere either way.
            if *id != TreeId::B
                && listed.contains_key(id)
                && !(0..all.len()).any(|i| kept[i] && all_trees[i] == *id)
            {
                return Err(VesselError::Geometry {
                    message: format!(
                        "tree {}: the radius cutoff of {cutoff_um} um leaves no vessel of it, so \
                         it has no lumen and nowhere to exchange",
                        id.letter()
                    ),
                });
            }
        }

        // One disc per leaf of what survives, except the root. The biliary tree is closed, so it
        // has none and its capsules keep their ball ends.
        let mut degree: HashMap<(TreeId, [u64; 3]), usize> = HashMap::new();
        for i in 0..all.len() {
            if kept[i] {
                for node in nodes_of[i] {
                    *degree.entry((all_trees[i], node)).or_default() += 1;
                }
            }
        }
        let mut discs: Vec<Disc> = Vec::new();
        let mut discs_of = vec![Vec::new(); all.len()];
        let mut placed: HashSet<(TreeId, [u64; 3])> = HashSet::new();
        for i in 0..all.len() {
            let tree = all_trees[i];
            if !kept[i] || tree == TreeId::B {
                continue;
            }
            for (k, node) in nodes_of[i].into_iter().enumerate() {
                // A leaf of the whole tree which the table does not list is where the tree meets
                // the circulation, not the tissue: the root. A leaf the cutoff made is new, and
                // it is where the terminals behind it have moved to.
                let was_a_leaf = ends[&(tree, node)].len() == 1;
                let is_a_terminal = listed.get(&tree).is_some_and(|set| set.contains(&node));
                if degree[&(tree, node)] != 1
                    || (was_a_leaf && !is_a_terminal)
                    || !placed.insert((tree, node))
                {
                    continue;
                }
                let (at, other) = if k == 0 {
                    (all[i].a, all[i].b)
                } else {
                    (all[i].b, all[i].a)
                };
                let axis = sub(at, other);
                let length = dot(axis, axis).sqrt();
                if !(length > 0.0 && length.is_finite()) {
                    return Err(VesselError::Geometry {
                        message: format!(
                            "tree {}: the segment which ends at {at:?} um has no length, so its \
                             disc has no normal",
                            tree.letter()
                        ),
                    });
                }
                discs_of[i].push(discs.len());
                discs.push(Disc {
                    at,
                    normal: scale(axis, 1.0 / length),
                    r: all[i].r,
                    tree,
                });
            }
        }

        let mut capsules = Vec::with_capacity(all.len());
        let mut trees = Vec::with_capacity(all.len());
        let mut planes = Vec::with_capacity(all.len());
        let mut dropped = Vec::new();
        let mut unreachable = 0usize;
        for (i, capsule) in all.into_iter().enumerate() {
            if !kept[i] {
                if capsule.r >= cutoff_um {
                    unreachable += 1;
                }
                dropped.push(capsule);
                continue;
            }
            capsules.push(capsule);
            trees.push(all_trees[i]);
            planes.push(std::mem::take(&mut discs_of[i]));
        }

        let boxes = index(&capsules);
        let dropped_boxes = index(&dropped);
        let mut vessels = Vessels {
            capsules,
            trees,
            boxes,
            dropped,
            dropped_boxes,
            discs,
            planes,
            swallowed: Vec::new(),
            coincident: Vec::new(),
            unreachable,
        };
        // A disc is swallowed when another lumen still covers the tissue side of it: then it is
        // not on the boundary of the tissue and its condition has nowhere to live.
        vessels.swallowed = (0..vessels.discs.len())
            .map(|i| {
                let disc = vessels.discs[i];
                let probe = add(disc.at, scale(disc.normal, disc.r * SWALLOW_PROBE));
                vessels.distance(probe) < 0.0
            })
            .collect();
        let mut at_point: HashMap<[u64; 3], usize> = HashMap::new();
        for disc in &vessels.discs {
            *at_point.entry(key(disc.at)).or_default() += 1;
        }
        vessels.coincident = (vessels.discs.iter())
            .map(|disc| at_point[&key(disc.at)] > 1)
            .collect();
        Ok(vessels)
    }

    /// The terminal discs, in the order of the terminal table, without the biliary tree's.
    pub fn discs(&self) -> &[Disc] {
        &self.discs
    }

    /// Whether disc `i` has another lumen on its tissue side, so that it does not reach the
    /// boundary of the tissue. Panics if `i` is not a disc.
    pub fn is_swallowed(&self, i: usize) -> bool {
        self.swallowed[i]
    }

    /// How many discs are swallowed.
    pub fn swallowed(&self) -> usize {
        self.swallowed.iter().filter(|&&yes| yes).count()
    }

    /// Whether any part of disc `i` lies outside the box `bounds_um`, in um, so that clipping to
    /// the box cuts some of its condition away. Panics if `i` is not a disc.
    ///
    /// The whole disc is tested and not only its centre: a disc whose centre is just inside a
    /// face still loses the part of its area past it, and that part is exchange surface the run
    /// does not have. The extent of a circle of radius `r` and normal `n` along axis `k` is
    /// `r sqrt(1 - n_k^2)`, which is exact, so a disc that only touches a face is not clipped.
    pub fn is_clipped(&self, i: usize, [lo, hi]: [P3; 2]) -> bool {
        let disc = &self.discs[i];
        (0..3).any(|k| {
            let reach = disc.r * (1.0 - disc.normal[k] * disc.normal[k]).max(0.0).sqrt();
            disc.at[k] - reach < lo[k] || disc.at[k] + reach > hi[k]
        })
    }

    /// Whether another disc sits at the same point as disc `i`. Panics if `i` is not a disc.
    ///
    /// Two discs through one point make the faces of the tissue between them lie within
    /// tolerance of both planes, so which of the two tags such a face takes, and with it which
    /// tree's pressure it carries, is decided by a comparison of two near-zero distances. The
    /// geometry is accepted as what the data is, as the merged walls are, and counted.
    pub fn is_coincident(&self, i: usize) -> bool {
        self.coincident[i]
    }

    /// How many discs sit at the same point as another disc.
    pub fn coincident(&self) -> usize {
        self.coincident.iter().filter(|&&yes| yes).count()
    }

    /// How many terminal discs lie outside the box `bounds_um`, in um. Meshing refuses them
    /// unless the scene asks to clip.
    pub fn clipped(&self, bounds_um: [P3; 2]) -> usize {
        (0..self.discs.len())
            .filter(|&i| self.is_clipped(i, bounds_um))
            .count()
    }

    /// The kept capsules, in the order of [`TreeId::ALL`] and then of the files.
    pub fn capsules(&self) -> &[Capsule] {
        &self.capsules
    }

    /// The tree capsule `i` belongs to. Panics if `i` is not a capsule.
    pub fn tree_of(&self, i: usize) -> TreeId {
        self.trees[i]
    }

    /// How many of the dropped segments are at or above the cutoff, and went only because the
    /// root could no longer reach them through segments which are.
    pub fn unreachable(&self) -> usize {
        self.unreachable
    }

    /// How many segments the cutoff dropped, those below it and those it cut off from the root
    /// together.
    pub fn dropped_below_cutoff(&self) -> usize {
        self.dropped.len()
    }

    /// The signed distance from `x` to the union, in um: negative inside any capsule, positive
    /// outside every one of them, and `+inf` when the set holds no capsule at all.
    pub fn distance(&self, x: P3) -> f64 {
        self.nearest_wall(x).0
    }

    /// The radius of the capsule whose surface is nearest to `x`, which is the radius the wall
    /// size at `x` follows. `+inf` when the set holds no capsule.
    pub fn nearest_radius(&self, x: P3) -> f64 {
        self.nearest_wall(x).1
    }

    /// The signed distance to the union and the radius of the capsule it comes from, in one
    /// search. The size field needs both at every vertex and the search is what it costs.
    /// `(+inf, +inf)` when the set holds no capsule.
    pub fn nearest_wall(&self, x: P3) -> (f64, f64) {
        self.nearest(x)
            .map_or((f64::INFINITY, f64::INFINITY), |(d, i)| {
                (d, self.capsules[i].r)
            })
    }

    /// Whether `x` is in the union, surface included.
    pub fn contains(&self, x: P3) -> bool {
        self.boxes
            .locate_in_envelope_intersecting(AABB::from_point(x))
            .any(|found| self.contribution(found.data, x) <= 0.0)
    }

    /// Capsule `i` as it enters the union: its own distance, raised by the half-space behind each
    /// disc that truncates it, so a lumen stops flat where its tree ends.
    fn contribution(&self, i: usize, x: P3) -> f64 {
        let mut distance = self.capsules[i].distance(x);
        for &disc in &self.planes[i] {
            let disc = &self.discs[disc];
            distance = distance.max(dot(sub(x, disc.at), disc.normal));
        }
        distance
    }

    /// The smallest box holding every capsule, in um, or `None` when there is none.
    pub fn bounds(&self) -> Option<[P3; 2]> {
        bounds_of(&self.capsules)
    }

    /// The volume of the union in um^3, by [`UNION_SAMPLES_PER_AXIS`] cubed jittered samples of
    /// the box [`Vessels::bounds`] gives.
    ///
    /// This is the volume the tissue mesh loses to the vessels. It is not the sum of
    /// [`Capsule::volume_um3`], which counts every shared joint twice and over-reports by several
    /// per cent on the real sets.
    pub fn union_volume_um3(&self) -> f64 {
        sampled_volume_um3(bounds_of(&self.capsules), |x| self.contains(x))
    }

    /// The volume in um^3 of the union of the capsules the cutoff dropped: the vessel volume the
    /// mesh does not have, sampled the same way as [`Vessels::union_volume_um3`].
    ///
    /// The cutoff leaves these vessels as tissue rather than as lumen, and the spec asks for that
    /// loss to be reported rather than compensated. A dropped capsule carries no disc, so nothing
    /// truncates it and its own distance is what counts. The part of a dropped twig that lies
    /// inside a capsule the mesh keeps is not lost and is left out: dropping it costs the mesh
    /// nothing.
    pub fn unmeshed_volume_um3(&self) -> f64 {
        sampled_volume_um3(bounds_of(&self.dropped), |x| {
            self.dropped_boxes
                .locate_in_envelope_intersecting(AABB::from_point(x))
                .any(|found| self.dropped[found.data].distance(x) <= 0.0)
                && !self.contains(x)
        })
    }

    /// The nearest capsule to `x`: its signed distance and its index, of two equally near the
    /// smaller index.
    fn nearest(&self, x: P3) -> Option<(f64, usize)> {
        let mut best: Option<(f64, usize)> = None;
        for (found, box_distance2) in self.boxes.nearest_neighbor_iter_with_distance_2(x) {
            // A capsule lies inside its own box, so the distance to the box is a lower bound on
            // the distance to the capsule: once it exceeds the best so far, nothing later can
            // beat it. Inside the union the best is negative and the first positive box ends it.
            if let Some((best_distance, _)) = best {
                let bound = best_distance.max(0.0);
                if box_distance2 > bound * bound {
                    break;
                }
            }
            let distance = self.contribution(found.data, x);
            let better = match best {
                None => true,
                Some((best_distance, best_index)) => {
                    distance < best_distance
                        || (distance == best_distance && found.data < best_index)
                }
            };
            if better {
                best = Some((distance, found.data));
            }
        }
        best
    }
}

/// The exact bits of a node position, so a terminal can be matched to the node it is.
fn key(p: P3) -> [u64; 3] {
    p.map(f64::to_bits)
}

fn add(a: P3, b: P3) -> P3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: P3, b: P3) -> P3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: P3, s: f64) -> P3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot(a: P3, b: P3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The capsules of `capsules` as an R-tree over their boxes, each carrying its own index.
fn index(capsules: &[Capsule]) -> Boxes {
    RTree::bulk_load(
        capsules
            .iter()
            .enumerate()
            .map(|(i, capsule)| {
                let [lo, hi] = capsule.bounds();
                GeomWithData::new(Rectangle::from_corners(lo, hi), i)
            })
            .collect(),
    )
}

/// The smallest box holding every capsule of `capsules`, in um, or `None` when there is none.
fn bounds_of(capsules: &[Capsule]) -> Option<[P3; 2]> {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for capsule in capsules {
        let [a, b] = capsule.bounds();
        for k in 0..3 {
            lo[k] = lo[k].min(a[k]);
            hi[k] = hi[k].max(b[k]);
        }
    }
    (!capsules.is_empty()).then_some([lo, hi])
}

/// The volume in um^3 of the solid `inside` describes, by one jittered sample per cell of a
/// [`UNION_SAMPLES_PER_AXIS`] cubed grid over `bounds`. Zero without bounds, which is a solid
/// with nothing in it.
fn sampled_volume_um3(bounds: Option<[P3; 2]>, inside: impl Fn(P3) -> bool) -> f64 {
    let Some([lo, hi]) = bounds else {
        return 0.0;
    };
    let n = UNION_SAMPLES_PER_AXIS;
    let step = [
        (hi[0] - lo[0]) / n as f64,
        (hi[1] - lo[1]) / n as f64,
        (hi[2] - lo[2]) / n as f64,
    ];
    let mut random = Random(UNION_SEED);
    let mut found = 0u64;
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                // One sample per cell, offset inside it: the three draws are taken in this order,
                // so the result only depends on the seed.
                let (u, v, w) = (random.uniform(), random.uniform(), random.uniform());
                let probe = [
                    lo[0] + (i as f64 + u) * step[0],
                    lo[1] + (j as f64 + v) * step[1],
                    lo[2] + (k as f64 + w) * step[2],
                ];
                if inside(probe) {
                    found += 1;
                }
            }
        }
    }
    found as f64 * step[0] * step[1] * step[2]
}
