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
// `node_key` is the exact bits of a node position, so a terminal can be matched to the node it
// is. It is the reader's own, so the key here and the key its pressure table is built with
// cannot drift apart.
use crate::read::{RawTree, TreeId, VOLUME_UNIT_MM3, VesselError, VesselTrees, node_key as key};

type P3 = [f64; 3];
type Boxes = RTree<GeomWithData<Rectangle<P3>, usize>>;

/// How many of the nearest bead centres [`Vessels::bead_areas`] ranks by surface distance. Beads
/// of one tree are a vessel apart unless the file puts their nodes at one point, so the bead a
/// face came from is among the first few centres whatever the radii are.
#[cfg(feature = "mesh")]
const BEAD_CANDIDATES: usize = 8;

/// Micrometres per millimetre. The vessel files are in mm and the mesher works in um, so this is
/// the only scale in the crate and it appears here alone.
const UM_PER_MM: f64 = 1000.0;

/// Samples per axis of the jittered grid [`Vessels::union_volume_um3`] draws, so a million
/// samples in all. One sample per cell of a regular grid, offset inside its cell, keeps the
/// estimate off the axis-aligned structure of the trees; at a million samples the standard error
/// is below 0.7 % of a union that fills at least 2 % of its own bounding box, which every real
/// set does.
pub const UNION_SAMPLES_PER_AXIS: usize = 100;

/// The seed of that jitter, fixed so the reported volume is the same on every run.
const UNION_SEED: u64 = 0x5851_f42d_4c95_7f2d;

/// How far past a bead, as a fraction of its own radius, [`Vessels::is_swallowed`] looks for
/// tissue. Small enough that a bead on the boundary is never called swallowed, large enough to be
/// clear of the sphere itself.
const SWALLOW_PROBE: f64 = 0.01;

/// One segment of one tree as the mesh leaves it: its solid, whether the mesh carved it out or
/// the radius cutoff left it to the porosity field, and the pressure its graph states at each
/// end.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Segment {
    /// The tree the segment belongs to.
    pub tree: TreeId,
    /// The segment as a solid, in um.
    pub capsule: Capsule,
    /// Whether the mesh carved the segment out.
    pub meshed: bool,
    /// The pressure in Pa at `capsule.a` and at `capsule.b`, where the tree's graph states one.
    pub pressure_pa: [Option<f64>; 2],
}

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

/// A terminal bead: the sphere where one tree exchanges with the tissue, in um.
///
/// The bead stands in for the terminal, it is not the terminal's own geometry. Its radius is a
/// scene parameter raised to the vessel's own radius where that is larger, so the element size
/// the mesh needs at a terminal is chosen rather than dictated by the thinnest vessel of the
/// file, and so a terminal whose branch the radius cutoff dropped still has a surface to carry
/// its condition. The exchange area is wrong by construction and the true one is reported
/// beside it, for a solver to correct the transfer with.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Terminal {
    /// The terminal node, in um, exactly where the file puts it.
    pub at: P3,
    /// The unit normal, pointing out of the tree along the segment the terminal ends. The bead
    /// is a sphere and does not use it; it is the true direction of the exchange, reported.
    pub normal: P3,
    /// The radius in um of the segment the terminal ends, which is the true terminal radius.
    pub r: f64,
    /// The radius in um of the bead as it is meshed, `bead_um` raised to `r`. Zero where the
    /// scene asks for point terminals, which carve no bead at all.
    pub bead_r: f64,
    /// The tree the terminal belongs to, never [`TreeId::B`].
    pub tree: TreeId,
    /// Whether the radius cutoff dropped the segment this terminal ends, so that the bead
    /// stands in the tissue with no lumen of its own leading to it.
    pub unmeshed_branch: bool,
    /// The pressure in Pa its tree's graph states for this node, where it states one.
    pub pressure_pa: Option<f64>,
    /// The flow in um^3/s through this terminal, where the terminal table states one.
    pub flow_um3_per_s: Option<f64>,
}

/// The radius in um of a cylinder of `volume_l` litres over `length_mm` millimetres.
///
/// The sets that do not carry a `radius_mm` column state only the volume, and the generator's own
/// radius is this one: the files that carry both agree with it to rounding.
pub fn radius_um(volume_l: f64, length_mm: f64) -> f64 {
    UM_PER_MM * (VOLUME_UNIT_MM3 * volume_l / (PI * length_mm)).sqrt()
}

/// One terminal of the table matched to the tree it ends: the segment it is the end of, the node
/// it sits on, its tree, and the pressure and the flow the files state for it.
type Found = (usize, [u64; 3], TreeId, Option<f64>, Option<f64>);

/// Every vessel of a set as one solid, with the index that makes its distance cheap to ask for.
pub struct Vessels {
    /// The lumen: the kept vessel capsules first, then one zero-length capsule per terminal,
    /// which is its bead. A sphere is a capsule whose ends coincide, so the union, its distance
    /// and its volume need no separate treatment of the beads.
    capsules: Vec<Capsule>,
    /// How many of `capsules` are vessel walls; the rest are beads.
    wall_count: usize,
    /// The tree of each entry of `capsules`, beads included.
    trees: Vec<TreeId>,
    boxes: Boxes,
    /// The capsules the cutoff dropped, with their own index: they are not part of the mesh, so
    /// the porosity field accounts for their volume instead.
    pub(crate) dropped: Vec<Capsule>,
    /// The tree of each entry of `dropped`.
    dropped_trees: Vec<TreeId>,
    /// The pressure in Pa at the two ends of each entry of `capsules` up to `wall_count`, and of
    /// each entry of `dropped`, where the tree's graph states one.
    wall_pressures: Vec<[Option<f64>; 2]>,
    dropped_pressures: Vec<[Option<f64>; 2]>,
    pub(crate) dropped_boxes: Boxes,
    terminals: Vec<Terminal>,
    /// Per terminal, whether it has no tissue where its condition belongs: with a bead, whether
    /// another lumen covers the outward side of it; with a point, whether the point itself is
    /// inside a carved lumen.
    swallowed: Vec<bool>,
    /// Per terminal, whether another terminal sits at the same point.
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
            .field("walls", &self.wall_count)
            .field("dropped", &self.dropped.len())
            .field("terminals", &self.terminals.len())
            .field("swallowed", &self.swallowed())
            .finish()
    }
}

impl Vessels {
    /// The capsules of `raw`, in um, pruned at `cutoff_um`, with a terminal bead of radius
    /// `bead_um` (raised to the vessel's own radius where that is larger) at every terminal the
    /// table lists.
    ///
    /// The cutoff is what makes the large sets meshable: the thinnest segments of a set of 10000
    /// are far below the size a mesh of the whole block can resolve, and a wall it cannot resolve
    /// is a wall the mesher would spend its budget on for nothing. It prunes rather than
    /// punctures: a segment is kept when it is at or above the cutoff and the tree's root still
    /// reaches it through segments which are, so what is left is a connected tree hanging off the
    /// root, never a floating island behind a vessel which is gone.
    ///
    /// The terminals do not move with it. Every terminal the table lists keeps its own place and
    /// its own bead whatever the cutoff does to the branch it sits on, because a terminal is the
    /// whole boundary condition of the transport problem and the cutoff is a mesh decision. A
    /// terminal whose branch is gone reports `unmeshed_branch`.
    ///
    /// Errors with [`VesselError::Geometry`] for a cutoff or a bead radius that is not finite and
    /// non-negative, for a segment whose radius is not finite and positive (a segment of zero
    /// length with no radius column, for instance, whose radius cannot be derived from its
    /// volume), for a terminal that is not a node of its own tree or is not a leaf of it, for a
    /// terminal listed twice, and for a tree whose root cannot be told apart.
    pub fn new(
        raw: &VesselTrees,
        cutoff_um: f64,
        bead_um: Option<f64>,
    ) -> Result<Vessels, VesselError> {
        if !(cutoff_um.is_finite() && cutoff_um >= 0.0) {
            return Err(VesselError::Geometry {
                message: format!("the radius cutoff must be finite and >= 0, got {cutoff_um}"),
            });
        }
        if let Some(bead_um) = bead_um
            && !(bead_um.is_finite() && bead_um >= 0.0)
        {
            return Err(VesselError::Geometry {
                message: format!("the bead radius must be finite and >= 0, got {bead_um}"),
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

        // The terminal table says where each tree exchanges, it is checked against the trees,
        // and it is what places the beads: one per listed terminal of a tree which exchanges, at
        // the node the file names, in the order of the table. `found` carries the segment each
        // one ends, which gives it its radius and its outward normal.
        let mut claimed: HashSet<(TreeId, [u64; 3])> = HashSet::new();
        let mut listed: HashMap<TreeId, HashSet<[u64; 3]>> = HashMap::new();
        let mut found: Vec<Found> = Vec::new();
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
                         be imposed on one bead twice",
                        terminal.tree.letter(),
                        terminal.at
                    ),
                });
            }
            found.push((
                segments[0],
                node.1,
                terminal.tree,
                terminal.pressure_pa,
                terminal.flow_um3_per_s,
            ));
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
        }

        // One bead per listed terminal, at the node the file names, whatever the cutoff did to
        // the branch it sits on. The biliary tree is closed, so it has none and its capsules
        // keep their ball ends.
        let mut terminals: Vec<Terminal> = Vec::with_capacity(found.len());
        for (i, node, tree, pressure_pa, flow_um3_per_s) in found {
            let (at, other) = if nodes_of[i][0] == node {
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
                         terminal has no normal",
                        tree.letter()
                    ),
                });
            }
            terminals.push(Terminal {
                at,
                normal: scale(axis, 1.0 / length),
                r: all[i].r,
                bead_r: bead_um.map_or(0.0, |bead_um| bead_um.max(all[i].r)),
                tree,
                unmeshed_branch: !kept[i],
                pressure_pa,
                flow_um3_per_s,
            });
        }

        let mut capsules = Vec::with_capacity(all.len() + terminals.len());
        let mut trees = Vec::with_capacity(all.len() + terminals.len());
        let mut wall_pressures = Vec::with_capacity(all.len());
        let mut dropped = Vec::new();
        let mut dropped_trees = Vec::new();
        let mut dropped_pressures = Vec::new();
        let mut unreachable = 0usize;
        for (i, capsule) in all.into_iter().enumerate() {
            // The pressure the tree's graph states at each end of the segment, carried along so
            // that the vessel file beside the mesh can show the gradient down the tree.
            let pressure =
                nodes_of[i].map(|node| raw.node_pressures_pa.get(&(all_trees[i], node)).copied());
            if !kept[i] {
                if capsule.r >= cutoff_um {
                    unreachable += 1;
                }
                dropped.push(capsule);
                dropped_trees.push(all_trees[i]);
                dropped_pressures.push(pressure);
                continue;
            }
            capsules.push(capsule);
            trees.push(all_trees[i]);
            wall_pressures.push(pressure);
        }
        // The beads join the lumen behind the walls: a sphere is a capsule whose ends coincide,
        // so the union, its distance and its volume take them without a second index.
        let wall_count = capsules.len();
        if bead_um.is_some() {
            for terminal in &terminals {
                capsules.push(Capsule {
                    a: terminal.at,
                    b: terminal.at,
                    r: terminal.bead_r,
                });
                trees.push(terminal.tree);
            }
        }

        let boxes = index(&capsules);
        let dropped_boxes = index(&dropped);
        let mut vessels = Vessels {
            capsules,
            wall_count,
            trees,
            boxes,
            dropped,
            dropped_trees,
            wall_pressures,
            dropped_pressures,
            dropped_boxes,
            terminals,
            swallowed: Vec::new(),
            coincident: Vec::new(),
            unreachable,
        };
        // A terminal whose condition has nowhere to live: with a bead, one another lumen still
        // covers just outside its own sphere, so that the bead is not on the boundary of the
        // tissue; with a point, whose reach is zero, the point itself inside a carved lumen - its
        // own among them - where the mesh has no cell to hold a source. The probe goes outward
        // along the terminal's normal, which is the direction furthest from the vessel the
        // terminal ends and so the last place a bead loses its boundary.
        vessels.swallowed = (0..vessels.terminals.len())
            .map(|i| {
                let terminal = vessels.terminals[i];
                let reach = terminal.bead_r * (1.0 + SWALLOW_PROBE);
                vessels.distance(add(terminal.at, scale(terminal.normal, reach))) < 0.0
            })
            .collect();
        let mut at_point: HashMap<[u64; 3], usize> = HashMap::new();
        for terminal in &vessels.terminals {
            *at_point.entry(key(terminal.at)).or_default() += 1;
        }
        vessels.coincident = (vessels.terminals.iter())
            .map(|terminal| at_point[&key(terminal.at)] > 1)
            .collect();
        Ok(vessels)
    }

    /// Every segment of every tree: the kept walls first, then the ones the cutoff dropped. The
    /// terminal beads are not segments and are not among them.
    pub fn segments(&self) -> impl Iterator<Item = Segment> + '_ {
        let walls = (self.walls().iter())
            .zip(&self.trees)
            .zip(&self.wall_pressures)
            .map(|((&capsule, &tree), &pressure_pa)| Segment {
                tree,
                capsule,
                meshed: true,
                pressure_pa,
            });
        let dropped = (self.dropped.iter())
            .zip(&self.dropped_trees)
            .zip(&self.dropped_pressures)
            .map(|((&capsule, &tree), &pressure_pa)| Segment {
                tree,
                capsule,
                meshed: false,
                pressure_pa,
            });
        walls.chain(dropped)
    }

    /// The bead of each terminal as a capsule, empty when the terminals are points.
    pub fn beads(&self) -> &[Capsule] {
        &self.capsules[self.wall_count..]
    }

    /// The terminal beads, in the order of the terminal table, without the biliary tree's.
    pub fn terminals(&self) -> &[Terminal] {
        &self.terminals
    }

    /// The area in um^2 of the mesh faces each terminal bead carries, in the order of
    /// [`Vessels::terminals`].
    ///
    /// `face_tags` are the tags [`Vessels::domain`] gave the mesh, so the tag of a face already
    /// says which tree's beads it can belong to; among those the face goes to the bead whose
    /// own surface is nearest its centroid. Only the beads [`Vessels::domain`] built a surface
    /// for are candidates, which are those whose centre is inside `bounds_um`: a bead the block
    /// cut away entirely is on no face of this mesh and must not be credited with one.
    ///
    /// A bead with no face of its own gets zero: another lumen swallows it, the block clips it
    /// away, or a terminal at the same point that the table lists earlier took every face of the
    /// sphere they share.
    ///
    /// With the feature `mesh`, as the tags of [`Vessels::domain`] are.
    #[cfg(feature = "mesh")]
    pub fn bead_areas(
        &self,
        [lo, hi]: [P3; 2],
        vertices: &[P3],
        faces: &[[u32; 3]],
        face_tags: &[u16],
    ) -> Vec<f64> {
        let meshed = |terminal: &Terminal| {
            (0..3).all(|k| terminal.at[k] >= lo[k] && terminal.at[k] <= hi[k])
        };
        let mut index: HashMap<u16, RTree<GeomWithData<P3, usize>>> = HashMap::new();
        for tree in [TreeId::A, TreeId::P, TreeId::V] {
            let of: Vec<GeomWithData<P3, usize>> = (self.terminals.iter().enumerate())
                .filter(|(_, terminal)| terminal.tree == tree && meshed(terminal))
                .map(|(i, terminal)| GeomWithData::new(terminal.at, i))
                .collect();
            if !of.is_empty() {
                index.insert(crate::domain::terminal_tag(tree), RTree::bulk_load(of));
            }
        }
        let mut areas = vec![0.0; self.terminals.len()];
        for (face, tag) in faces.iter().zip(face_tags) {
            let Some(beads) = index.get(tag) else {
                continue;
            };
            let p = face.map(|v| vertices[v as usize]);
            let mid = scale(add(add(p[0], p[1]), p[2]), 1.0 / 3.0);
            // The nearest centre is the right bead while every bead of a tree has the same
            // radius, which is the usual case, but `bead_r` rises to the vessel's own radius
            // where that is larger. Ranking the nearest few centres by the distance to their
            // surfaces costs little and is right whatever the radii are.
            let best = (beads.nearest_neighbor_iter(mid).take(BEAD_CANDIDATES)).min_by(|a, b| {
                let off = |bead: &GeomWithData<P3, usize>| {
                    let d: f64 = (0..3).map(|k| (mid[k] - bead.geom()[k]).powi(2)).sum();
                    (d.sqrt() - self.terminals[bead.data].bead_r).abs()
                };
                off(a).total_cmp(&off(b))
            });
            if let Some(bead) = best {
                areas[bead.data] += triangle_area(p);
            }
        }
        areas
    }

    /// Whether terminal `i` has no tissue where its condition belongs: with a bead, another
    /// lumen just outside it, so that the bead does not reach the boundary of the tissue; with a
    /// point, a carved lumen around the point itself. Panics if `i` is not a terminal.
    pub fn is_swallowed(&self, i: usize) -> bool {
        self.swallowed[i]
    }

    /// How many terminals have no tissue where their condition belongs.
    pub fn swallowed(&self) -> usize {
        self.swallowed.iter().filter(|&&yes| yes).count()
    }

    /// Whether any part of the bead of terminal `i` lies outside the box `bounds_um`, in um, so
    /// that clipping to the box cuts some of its condition away. Panics if `i` is not a
    /// terminal.
    ///
    /// The whole sphere is tested and not only its centre: a bead whose centre is just inside a
    /// face still loses the part of its surface past it, and that part is exchange surface the
    /// run does not have. A sphere reaches its own radius along every axis, so a bead that only
    /// touches a face is not clipped.
    pub fn is_clipped(&self, i: usize, [lo, hi]: [P3; 2]) -> bool {
        let terminal = &self.terminals[i];
        (0..3).any(|k| {
            terminal.at[k] - terminal.bead_r < lo[k] || terminal.at[k] + terminal.bead_r > hi[k]
        })
    }

    /// Whether another terminal sits at the same point as terminal `i`. Panics if `i` is not a
    /// terminal.
    ///
    /// Two beads at one point overlap, and with one bead radius for every tree they are the same
    /// sphere, so which of the two tags a face on it takes, and with it which tree's pressure it
    /// carries, is decided by a comparison of two near-equal distances. The geometry is accepted
    /// as what the data is, as the merged walls are, and counted.
    pub fn is_coincident(&self, i: usize) -> bool {
        self.coincident[i]
    }

    /// How many beads sit at the same point as another bead.
    pub fn coincident(&self) -> usize {
        self.coincident.iter().filter(|&&yes| yes).count()
    }

    /// How many terminal beads reach outside the box `bounds_um`, in um. Meshing refuses them
    /// unless the scene asks to clip.
    pub fn clipped(&self, bounds_um: [P3; 2]) -> usize {
        (0..self.terminals.len())
            .filter(|&i| self.is_clipped(i, bounds_um))
            .count()
    }

    /// The kept vessel capsules, the walls of the lumen, in the order of [`TreeId::ALL`] and then
    /// of the files. The beads are not among them; they are [`Vessels::terminals`].
    pub fn walls(&self) -> &[Capsule] {
        &self.capsules[..self.wall_count]
    }

    /// The capsules the radius cutoff dropped, which the mesh does not carve and the porosity
    /// field accounts for instead.
    pub fn unmeshed(&self) -> &[Capsule] {
        &self.dropped
    }

    /// The tree wall `i` belongs to. Panics if `i` is not a wall.
    pub fn tree_of(&self, i: usize) -> TreeId {
        assert!(i < self.wall_count, "{i} is no wall");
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

    /// The signed distance from `x` to the lumen, in um: negative inside any wall or bead,
    /// positive outside every one of them, and `+inf` when the set holds neither.
    pub fn distance(&self, x: P3) -> f64 {
        self.nearest_wall(x).0
    }

    /// The radius of the wall or bead whose surface is nearest to `x`, which is the radius the
    /// element size at `x` follows. `+inf` when the set holds neither.
    pub fn nearest_radius(&self, x: P3) -> f64 {
        self.nearest_wall(x).1
    }

    /// The signed distance to the lumen and the radius of the wall or bead it comes from, in
    /// one search. The size field needs both at every vertex and the search is what it costs.
    /// `(+inf, +inf)` when the set holds neither.
    pub fn nearest_wall(&self, x: P3) -> (f64, f64) {
        self.nearest(x)
            .map_or((f64::INFINITY, f64::INFINITY), |(d, i)| {
                (d, self.capsules[i].r)
            })
    }

    /// Whether `x` is in the lumen, surface included.
    pub fn contains(&self, x: P3) -> bool {
        self.boxes
            .locate_in_envelope_intersecting(AABB::from_point(x))
            .any(|found| self.capsules[found.data].distance(x) <= 0.0)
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

    /// The volume in um^3 of tissue the terminal beads take: the part of the union which is
    /// inside a bead and outside every vessel wall, sampled the same way as
    /// [`Vessels::union_volume_um3`].
    ///
    /// A bead is not anatomy. It is a sphere the mesh carves so that the element size at a
    /// terminal follows a parameter rather than the thinnest vessel of the file, and everything
    /// it takes beyond the vessel it stands on is tissue the mesh does not have. That is the
    /// price of the beads and it is reported rather than hidden; it is part of
    /// [`Vessels::union_volume_um3`], which is the whole carved void.
    pub fn bead_volume_um3(&self) -> f64 {
        let beads = &self.capsules[self.wall_count..];
        sampled_volume_um3(bounds_of(beads), |x| {
            self.boxes
                .locate_in_envelope_intersecting(AABB::from_point(x))
                .any(|found| {
                    found.data >= self.wall_count && self.capsules[found.data].distance(x) <= 0.0
                })
                && !(self.boxes)
                    .locate_in_envelope_intersecting(AABB::from_point(x))
                    .any(|found| {
                        found.data < self.wall_count && self.capsules[found.data].distance(x) <= 0.0
                    })
        })
    }

    /// The volume in um^3 of the union of the capsules the cutoff dropped: the vessel volume the
    /// mesh does not have, sampled the same way as [`Vessels::union_volume_um3`].
    ///
    /// The cutoff leaves these vessels as tissue rather than as lumen, and the porosity field
    /// accounts for them. The part of a dropped twig that lies inside a wall or a bead the mesh
    /// does carve is not lost and is left out: dropping it costs the mesh nothing.
    pub fn unmeshed_volume_um3(&self) -> f64 {
        sampled_volume_um3(bounds_of(&self.dropped), |x| {
            self.dropped_boxes
                .locate_in_envelope_intersecting(AABB::from_point(x))
                .any(|found| self.dropped[found.data].distance(x) <= 0.0)
                && !self.contains(x)
        })
    }

    /// The nearest wall or bead to `x`: its signed distance and its index into `capsules`, of
    /// two equally near the smaller index.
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
            let distance = self.capsules[found.data].distance(x);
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

fn add(a: P3, b: P3) -> P3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: P3, b: P3) -> P3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: P3, s: f64) -> P3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// The area of the triangle `p`, half the length of the cross product of two of its edges.
#[cfg(feature = "mesh")]
fn triangle_area(p: [P3; 3]) -> f64 {
    let (u, v) = (sub(p[1], p[0]), sub(p[2], p[0]));
    let c = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    0.5 * dot(c, c).sqrt()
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
