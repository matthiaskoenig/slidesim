//! The vessel trees as one solid: a union of capsules, in micrometres.
//!
//! A segment is a capsule - a cylinder with a hemisphere at each end - of the segment's own
//! radius. The hemispheres are what the design asks for at the joints: two segments that share a
//! node share the ball at that node, so a union of capsules joins the tree without any special
//! treatment of the branch points. The union is read through its signed distance, which is what
//! the mesher's level sets take.

use std::f64::consts::PI;

use rstar::AABB;
use rstar::RTree;
use rstar::primitives::{GeomWithData, Rectangle};

use crate::random::Random;
use crate::read::{TreeId, VOLUME_UNIT_MM3, VesselError, VesselTrees};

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

/// The radius in um of a cylinder of `volume_l` litres over `length_mm` millimetres.
///
/// The sets that do not carry a `radius_mm` column state only the volume, and the generator's own
/// radius is this one: the files that carry both agree with it to rounding.
pub fn radius_um(volume_l: f64, length_mm: f64) -> f64 {
    UM_PER_MM * (VOLUME_UNIT_MM3 * volume_l / (PI * length_mm)).sqrt()
}

/// Every vessel of a set as one solid, with the index that makes its distance cheap to ask for.
pub struct Vessels {
    capsules: Vec<Capsule>,
    trees: Vec<TreeId>,
    boxes: Boxes,
    dropped: usize,
}

impl Vessels {
    /// The capsules of `raw`, in um, dropping every segment thinner than `cutoff_um`.
    ///
    /// The cutoff is what makes the large sets meshable: the thinnest segments of a set of 10000
    /// are far below the size a mesh of the whole block can resolve, and a wall they cannot
    /// resolve is a wall the mesher would spend its budget on for nothing.
    ///
    /// Errors with [`VesselError::Geometry`] for a cutoff that is not finite and non-negative, and
    /// for a segment whose radius is not finite and positive - a segment of zero length with no
    /// radius column, for instance, whose radius cannot be derived from its volume.
    pub fn new(raw: &VesselTrees, cutoff_um: f64) -> Result<Vessels, VesselError> {
        if !(cutoff_um.is_finite() && cutoff_um >= 0.0) {
            return Err(VesselError::Geometry {
                message: format!("the radius cutoff must be finite and >= 0, got {cutoff_um}"),
            });
        }
        let mut capsules = Vec::new();
        let mut trees = Vec::new();
        let mut dropped = 0;
        for (id, _, segments) in &raw.trees {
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
                if r < cutoff_um {
                    dropped += 1;
                    continue;
                }
                capsules.push(Capsule {
                    a: segment.a.map(|x| x * UM_PER_MM),
                    b: segment.b.map(|x| x * UM_PER_MM),
                    r,
                });
                trees.push(*id);
            }
        }
        let boxes = RTree::bulk_load(
            capsules
                .iter()
                .enumerate()
                .map(|(i, capsule)| {
                    let [lo, hi] = capsule.bounds();
                    GeomWithData::new(Rectangle::from_corners(lo, hi), i)
                })
                .collect(),
        );
        Ok(Vessels {
            capsules,
            trees,
            boxes,
            dropped,
        })
    }

    /// The kept capsules, in the order of [`TreeId::ALL`] and then of the files.
    pub fn capsules(&self) -> &[Capsule] {
        &self.capsules
    }

    /// The tree capsule `i` belongs to. Panics if `i` is not a capsule.
    pub fn tree_of(&self, i: usize) -> TreeId {
        self.trees[i]
    }

    /// How many segments the cutoff dropped.
    pub fn dropped_below_cutoff(&self) -> usize {
        self.dropped
    }

    /// The signed distance from `x` to the union, in um: negative inside any capsule, positive
    /// outside every one of them, and `+inf` when the set holds no capsule at all.
    pub fn distance(&self, x: P3) -> f64 {
        self.nearest(x).map_or(f64::INFINITY, |(d, _)| d)
    }

    /// The radius of the capsule whose surface is nearest to `x`, which is the radius the wall
    /// size at `x` follows. `+inf` when the set holds no capsule.
    pub fn nearest_radius(&self, x: P3) -> f64 {
        self.nearest(x)
            .map_or(f64::INFINITY, |(_, i)| self.capsules[i].r)
    }

    /// Whether `x` is in the union, surface included.
    pub fn contains(&self, x: P3) -> bool {
        self.boxes
            .locate_in_envelope_intersecting(AABB::from_point(x))
            .any(|found| self.capsules[found.data].distance(x) <= 0.0)
    }

    /// The smallest box holding every capsule, in um, or `None` when there is none.
    pub fn bounds(&self) -> Option<[P3; 2]> {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for capsule in &self.capsules {
            let [a, b] = capsule.bounds();
            for k in 0..3 {
                lo[k] = lo[k].min(a[k]);
                hi[k] = hi[k].max(b[k]);
            }
        }
        (!self.capsules.is_empty()).then_some([lo, hi])
    }

    /// The volume of the union in um^3, by [`UNION_SAMPLES_PER_AXIS`] cubed jittered samples of
    /// the box [`Vessels::bounds`] gives.
    ///
    /// This is the volume the tissue mesh loses to the vessels. It is not the sum of
    /// [`Capsule::volume_um3`], which counts every shared joint twice and over-reports by several
    /// per cent on the real sets.
    pub fn union_volume_um3(&self) -> f64 {
        let Some([lo, hi]) = self.bounds() else {
            return 0.0;
        };
        let n = UNION_SAMPLES_PER_AXIS;
        let step = [
            (hi[0] - lo[0]) / n as f64,
            (hi[1] - lo[1]) / n as f64,
            (hi[2] - lo[2]) / n as f64,
        ];
        let mut random = Random(UNION_SEED);
        let mut inside = 0u64;
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    // One sample per cell, offset inside it: the three draws are taken in this
                    // order, so the result only depends on the seed.
                    let (u, v, w) = (random.uniform(), random.uniform(), random.uniform());
                    let probe = [
                        lo[0] + (i as f64 + u) * step[0],
                        lo[1] + (j as f64 + v) * step[1],
                        lo[2] + (k as f64 + w) * step[2],
                    ];
                    if self.contains(probe) {
                        inside += 1;
                    }
                }
            }
        }
        let cells = (n * n * n) as f64;
        inside as f64 / cells * step[0] * step[1] * step[2] * cells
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

fn sub(a: P3, b: P3) -> P3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: P3, s: f64) -> P3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot(a: P3, b: P3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
