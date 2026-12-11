//! The tissue domain: the block of a [`VesselSpec`] with the vessel lumina removed.
//!
//! The domain is handed to `mesher::generate_volume`, which cuts the two level sets in order -
//! first the lateral sides of the block, then the vessels - and tags every boundary face with the
//! surface that claims it.

use contracts::{VesselSize, VesselSpec};
use lobules::MAX_WALL_OVER_RADIUS;
use mesher::{LevelSet, MeshTag, Surface, VolumeDomain};

use crate::geometry::Vessels;
use crate::read::{TreeId, VesselError};

type P3 = [f64; 3];

/// The wall element size as a fraction of the vessel's own radius, so about 13 elements around
/// each vessel. A vessel thin enough that this falls below `wall_um` gets `wall_um`.
pub const WALL_OVER_RADIUS: f64 = 0.5;

/// How fast the element size may grow with the distance from a wall, as a length per length.
/// From a wall size `h` to an interior size `H` this takes about `ln(H / h) / GRADING` elements,
/// around nine for the sizes the real sets use, which keeps the transition gentle enough that
/// Mmg does not have to flatten it.
pub const GRADING: f64 = 0.3;

/// How far a crease displaces Mmg's cut, as a multiple of the element size there, and so the
/// allowance a surface with a crease on it takes for a face no surface claims within its own
/// tolerance (see [`mesher::Surface::crease_tol`]).
///
/// A crease is a sharp feature: the cut strays there by a fraction of an element however fine the
/// mesh is, and the error does not fall with `h^2 / r` the way a chord does. One element is not
/// enough. Measured on set 10 at 1.04, 1.08 and 1.15 times the element size, each of them a
/// boundary face the tagging then had to refuse, and once at 1.40 times the element the face was
/// actually cut in (a wall 594.483 um off with a longest edge of 424.125 um). This value covers
/// all four with a margin of about a third. An overrun beyond it is a
/// `MesherError::UntaggedFace` naming the wall and its distance, never a wrong tag: the crease
/// allowance is offered only to a face no surface claims within its own tolerance, so a disc,
/// whose faces lie within its own, keeps them.
pub const CREASE_OVER_SIZE: f64 = 1.5;

/// The chord, as a multiple of the target element size, whose distance from a wall's own circle
/// bounds how far Mmg's cut strays from it: a wall's tolerance is `(LONGEST_EDGE h)^2 / (8 r)`.
///
/// The cut lies on the zero of the level set's P1 interpolant along an edge, and Mmg makes edges
/// up to about 1.7 times the target size, which is the first-principles value. It is not a proven
/// bound, and measurement on the fixture of `tests/domain.rs` needed more: the lobules' chord of
/// `sqrt(2) h` was exceeded by a factor of 1.01 and the chord of `1.7 h` by 1.045. At 2.0 the
/// margin is about a third. An overrun beyond it is a `MesherError::UntaggedFace` naming the wall
/// and its distance, never a wrong tag.
pub const LONGEST_EDGE: f64 = 2.0;

/// The most the interior size may be above the smallest wall size. Beyond this the background
/// grid, whose spacing is the interior size, cannot be adapted down to the walls in the one
/// `mmg3d` pass before the cuts, and the mesher would run for a long time and then fail.
pub const MAX_GRADING: f64 = 64.0;

/// The tags of a vessel mesh, in the order [`Vessels::domain`] builds them; the index in this
/// array is the `u16` tag of a surface or of the volume.
pub const TAGS: [(&str, u8); 7] = [
    ("tissue", 3),
    ("A_terminal", 2),
    ("P_terminal", 2),
    ("V_terminal", 2),
    ("vessel_wall", 2),
    ("bile_wall", 2),
    ("block", 2),
];

const TISSUE: u16 = 0;
const VESSEL_WALL: u16 = 4;
const BILE_WALL: u16 = 5;
const BLOCK: u16 = 6;

/// The face tag of a tree's terminal beads. `B` has none: its tree is closed.
pub(crate) fn terminal_tag(tree: TreeId) -> u16 {
    match tree {
        TreeId::A => 1,
        TreeId::P => 2,
        TreeId::V => 3,
        TreeId::B => BILE_WALL,
    }
}

/// `Err(VesselError::Geometry)` with `message`.
fn invalid<T>(message: String) -> Result<T, VesselError> {
    Err(VesselError::Geometry { message })
}

/// The radius in um of the bead every terminal is meshed as: `size.bead_um` when the scene
/// states one, and `size.wall_um / MAX_WALL_OVER_RADIUS` otherwise, which is the thinnest vessel
/// the given wall size can mesh and so the floor that wall size already implies.
///
/// This is the one place the default lives: [`Vessels::new`] takes the resolved radius.
///
/// Errors with [`VesselError::Geometry`] for a stated `bead_um` that is not finite and positive.
pub fn bead_radius(size: &VesselSize) -> Result<f64, VesselError> {
    match size.bead_um {
        None => Ok(size.wall_um / MAX_WALL_OVER_RADIUS),
        Some(bead_um) if bead_um.is_finite() && bead_um > 0.0 => Ok(bead_um),
        Some(bead_um) => invalid(format!(
            "size.bead_um must be finite and > 0, got {bead_um}"
        )),
    }
}

impl Vessels {
    /// The tissue domain of `spec`: its block with every kept lumen and every terminal bead
    /// removed, the beads and the walls tagged, and the element size graded to each surface's
    /// own radius.
    ///
    /// Errors with [`VesselError::Geometry`] for bounds that are no box, sizes that are not
    /// finite and positive or an `interior_um` below `wall_um`, an interior size more than
    /// [`MAX_GRADING`] times the smallest wall size, a `wall_um` above
    /// `MAX_WALL_OVER_RADIUS` times the thinnest radius of a wall or a bead, a cutoff that
    /// leaves no lumen at all, and bounds that cut a bead unless `spec.clip` is set.
    pub fn domain<'a>(&'a self, spec: &'a VesselSpec) -> Result<VolumeDomain<'a>, VesselError> {
        let [lo, hi] = spec.bounds_um;
        if !(0..3).all(|k| lo[k].is_finite() && hi[k].is_finite() && lo[k] < hi[k]) {
            return invalid(format!("the bounds {:?} um are no box", spec.bounds_um));
        }
        let VesselSize {
            wall_um,
            interior_um,
            bead_um: _,
        } = spec.size;
        if !(wall_um.is_finite() && wall_um > 0.0) {
            return invalid(format!(
                "size.wall_um must be finite and > 0, got {wall_um}"
            ));
        }
        if !(interior_um.is_finite() && interior_um >= wall_um) {
            return invalid(format!(
                "size.interior_um must be finite and >= size.wall_um {wall_um}, got {interior_um}"
            ));
        }
        if self.walls().is_empty() && self.terminals().is_empty() {
            return invalid(format!(
                "the radius cutoff {} um leaves no vessel at all, of the {} the set holds, and \
                 the set lists no terminal either",
                spec.radius_cutoff_um,
                self.dropped_below_cutoff()
            ));
        }

        // The wall size of one surface, and the smallest the field can ask for anywhere. A bead
        // is a surface the mesh has to resolve like a wall, so it counts here too.
        let wall_size = move |r: f64| (WALL_OVER_RADIUS * r).clamp(wall_um, interior_um);
        let thinnest = (self.walls().iter().map(|capsule| capsule.r))
            .chain(self.beads().iter().map(|capsule| capsule.r))
            .fold(f64::INFINITY, f64::min);
        // Compared as a division and not as `wall_um > MAX_WALL_OVER_RADIUS * thinnest`, so
        // that the default bead radius of `bead_radius`, which is this same division, is never
        // refused by a rounding of its own value.
        if thinnest < wall_um / MAX_WALL_OVER_RADIUS {
            // With point terminals there is no bead to raise: `size.bead_um` is refused outright
            // there, so advice to raise it would send the reader into a second refusal.
            let surface = if self.beads().is_empty() {
                "wall"
            } else {
                "wall or bead"
            };
            let raise = if self.beads().is_empty() {
                "radius_cutoff_um"
            } else {
                "radius_cutoff_um and size.bead_um"
            };
            return invalid(format!(
                "size.wall_um {wall_um} um is above {MAX_WALL_OVER_RADIUS} times the radius of \
                 the thinnest {surface} in the mesh, {thinnest} um: the cut would stray farther \
                 from it than its own tolerance and leave faces untagged. Lower size.wall_um \
                 below {} um, or raise {raise} above {} um",
                MAX_WALL_OVER_RADIUS * thinnest,
                wall_um / MAX_WALL_OVER_RADIUS
            ));
        }
        let smallest = wall_size(thinnest);
        if interior_um > MAX_GRADING * smallest {
            return invalid(format!(
                "size.interior_um {interior_um} um is more than {MAX_GRADING} times the smallest \
                 wall size {smallest} um, which the background grid cannot be adapted down to; \
                 raise size.wall_um above {} um or lower size.interior_um",
                interior_um / MAX_GRADING
            ));
        }

        // A bead the block cuts is a boundary condition that would partly vanish without a word.
        let inside = move |x: P3| (0..3).all(|k| x[k] >= lo[k] && x[k] <= hi[k]);
        let outside = self.clipped(spec.bounds_um);
        if outside > 0 && !spec.clip {
            let what = if self.beads().is_empty() {
                "terminals"
            } else {
                "terminal beads"
            };
            return invalid(format!(
                "{outside} of the {} {what} reach outside the bounds {:?} um, so part of their \
                 conditions would be lost; widen bounds_um, or set clip to true to cut them away",
                self.terminals().len(),
                spec.bounds_um
            ));
        }

        // The tolerance of a wall of radius `r` at the size `h`: the distance from its own
        // circle of the longest chord Mmg makes there, with each vessel's own `h` and `r`.
        let tolerance = move |r: f64| {
            let h = LONGEST_EDGE * wall_size(r);
            h * h / (8.0 * r)
        };

        // The bottom and top planes are vertices of the background grid, so a face of them lies
        // on them up to the drift of Mmg's arithmetic over three passes. That drift is not the
        // lobules' absolute 1e-6 um: on the fixture of `tests/domain.rs`, 1200 um wide with 30 um
        // elements, a vertex of the top plane came out 0.018 um above it. A hundredth of the
        // smallest element size covers that with a margin of about 17 and is still far finer than
        // any feature the mesh can resolve.
        let plane = move |z: f64| Surface {
            tag: BLOCK,
            distance: Box::new(move |x: P3| x[2] - z),
            tol: smallest / 100.0,
            crease_tol: smallest / 100.0,
            precedence: 0,
            near: None,
        };
        // The lateral sides, positive inside the block.
        let lateral = move |x: P3| {
            (x[0] - lo[0])
                .min(hi[0] - x[0])
                .min(x[1] - lo[1])
                .min(hi[1] - x[1])
        };
        let span = (hi[0] - lo[0]).max(hi[1] - lo[1]);
        // Each side is its own surface, a plane in a slab of its own, rather than one surface for
        // the minimum of the four. Each plane is cut exactly, but their minimum is kinked along
        // the four vertical edges of the block, and there the cut strays by about an element -
        // measured 38 um at an interior size of 200 on the fixture of `tests/domain.rs`. So the
        // tolerance has to be of the order of the interior size, and a tolerance that large would
        // be dangerous on a surface evaluated everywhere: it would quietly take a wall face deep
        // inside the block that its own wall failed to claim, instead of reporting it. The slab
        // keeps it to the side it belongs to, and the lowest precedence keeps it behind the
        // walls and the beads even there.
        let reach = LONGEST_EDGE * interior_um;
        let side = move |axis: usize, at: f64, inward: f64| {
            let mut near_lo = [lo[0] - reach, lo[1] - reach, lo[2] - reach];
            let mut near_hi = [hi[0] + reach, hi[1] + reach, hi[2] + reach];
            near_lo[axis] = at - 2.0 * reach;
            near_hi[axis] = at + 2.0 * reach;
            Surface {
                tag: BLOCK,
                distance: Box::new(move |x: P3| inward * (x[axis] - at)),
                tol: reach,
                crease_tol: reach,
                precedence: 3,
                near: Some([near_lo, near_hi]),
            }
        };

        // A bead is a sphere, so it is smooth and takes a chord tolerance like a wall, not the
        // whole element a flat disc's rim needed. Where its own vessel runs into it the union is
        // creased, as it is at every joint, and the crease allowance covers that.
        //
        // A bead is tagged before the walls, which is the opposite of what the discs did, and
        // it is clipped where its vessel takes over. It has to claim first because a bead whose
        // radius is its vessel's own is that vessel's end cap: a wall tagged first would take
        // every face of it and leave the terminal with no boundary at all. It has to be clipped
        // because the chord tolerance is a distance along the sphere's own normal, and where the
        // sphere runs tangent to its vessel it reaches the cylinder for a whole element behind
        // the terminal node: a point of the cylinder at axial distance s behind the node is only
        // sqrt(s^2 + r^2) - R away from a sphere of radius R. Unclipped and claiming first, a
        // bead of the fixture took half its own area again as a ring of vessel wall, and the
        // terminal pressure of the study would have landed on that wall.
        //
        // The clip is the circle where the sphere leaves its vessel, at s0 = sqrt(R^2 - r^2)
        // behind the node with r the preterminal radius. In front of it the sphere is the
        // boundary of the union and the bead owns it; behind it the cylinder is, and the bead
        // does not reach there at any tolerance. A bead whose branch the cutoff dropped has no
        // vessel behind it and is not clipped at all.
        let has_beads = !self.beads().is_empty();
        let beads = (self.terminals().iter())
            .filter(|terminal| has_beads && inside(terminal.at))
            .map(|&terminal| {
                let (at, r) = (terminal.at, terminal.bead_r);
                let tol = tolerance(r);
                let crease_tol = tol.max(CREASE_OVER_SIZE * wall_size(r));
                let margin = r + 2.0 * crease_tol;
                let axis = terminal.normal;
                let reach = if terminal.unmeshed_branch {
                    f64::INFINITY
                } else {
                    (r * r - terminal.r * terminal.r).max(0.0).sqrt() + 0.5 * wall_size(r)
                };
                Surface {
                    tag: terminal_tag(terminal.tree),
                    distance: Box::new(move |x: P3| {
                        let behind: f64 = (0..3).map(|k| (at[k] - x[k]) * axis[k]).sum();
                        if behind > reach {
                            return f64::INFINITY;
                        }
                        ((0..3).map(|k| (x[k] - at[k]).powi(2)).sum::<f64>()).sqrt() - r
                    }),
                    tol,
                    crease_tol,
                    precedence: 1,
                    near: Some([at.map(|c| c - margin), at.map(|c| c + margin)]),
                }
            });
        let walls = (0..self.walls().len()).map(|i| {
            let capsule = self.walls()[i];
            let tol = tolerance(capsule.r);
            // Where two lumina cross, and at every joint of a tree, the union has a concave
            // crease, and the cut strays there by a fraction of an element however fine the
            // mesh is. Measured on set 10 at 0.26 and 0.29 of the element size, against a chord
            // tolerance of 0.125 of it, and at more than a whole element three times over; see
            // CREASE_OVER_SIZE. It costs a bead nothing, because a bead claims its own faces
            // within its own tolerance and the crease allowance is offered only to a face no
            // surface claims that way.
            let crease_tol = tol.max(CREASE_OVER_SIZE * wall_size(capsule.r));
            let [blo, bhi] = capsule.bounds();
            let margin = 2.0 * crease_tol;
            Surface {
                tag: if self.tree_of(i) == TreeId::B {
                    BILE_WALL
                } else {
                    VESSEL_WALL
                },
                distance: Box::new(move |x: P3| capsule.distance(x)),
                tol,
                crease_tol,
                precedence: 2,
                near: Some([blo.map(|c| c - margin), bhi.map(|c| c + margin)]),
            }
        });

        // With no wall and no bead there is nothing to cut, and a level set of `+inf` has no
        // Hausdorff distance to resolve: the mesh is the block itself.
        let mut level_sets = vec![LevelSet {
            value: Box::new(lateral),
            surfaces: vec![
                side(0, lo[0], 1.0),
                side(0, hi[0], -1.0),
                side(1, lo[1], 1.0),
                side(1, hi[1], -1.0),
            ],
            hausdorff_um: interior_um * interior_um / (4.0 * span),
        }];
        if thinnest.is_finite() {
            level_sets.push(LevelSet {
                value: Box::new(|x| self.distance(x)),
                surfaces: walls.chain(beads).collect(),
                hausdorff_um: smallest * smallest / (8.0 * thinnest),
            });
        }

        Ok(VolumeDomain {
            tags: TAGS
                .map(|(name, dim)| MeshTag {
                    name: name.to_string(),
                    value: 1,
                    dim,
                })
                .to_vec(),
            volume_tag: TISSUE,
            bounds: spec.bounds_um,
            level_sets,
            size: Box::new(move |x| {
                let (distance, radius) = self.nearest_wall(x);
                (wall_size(radius) + GRADING * distance.max(0.0)).min(interior_um)
            }),
            surfaces: vec![plane(lo[2]), plane(hi[2])],
            background_um: interior_um,
        })
    }
}
