//! Parametric ideal lobules in 3D: a filled volume of height `H` whose vessels wander and tilt
//! along z, its signed distances, size field and zonation.
//!
//! The lobules of a [`LobuleSpec`] are drawn at the control heights `z_k = k H / m`, `k = 0..m`,
//! `m = max(1, round(H / s))` (`s` the spacing `spacing_um`, so the heights are `H / m` apart, not
//! `s`: a spacing above the height gives one interval, the heights 0 and `H`; more than 1000
//! intervals are refused). At each height the veins are the 2D generator's (the
//! hexagonal lattice out to the ghost ring `rings + 1`, each vein displaced by its own uniform
//! point of the disc of radius `jitter R`, two draws per vein in lattice order) and the corners
//! the circumcentres of their Delaunay triangles around a vein within `rings`, by the function
//! [`Lobules`](crate::Lobules) calls: height 0 draws from SplitMix64 of `seed`, so the plane
//! `z = 0` is the 2D lobule of the same spec bit for bit, height `k >= 1` from SplitMix64 of the
//! first output of SplitMix64 of `seed ^ k * 0xd1b5_4a32_d192_ed03`. A corner is matched across
//! the heights by the three veins which meet there.
//!
//! Each vessel's axis is the centripetal Catmull-Rom [`Curve`] through its points of the control
//! heights: the central veins (within `rings`), the ghost veins of the outer ring (which bound the
//! tissue and are no vessels) and the portal tracts (the corners). A vessel is the tube of its
//! radius around its axis; the tissue is the part of `0 <= z <= H` outside every tube whose
//! nearest central axis (3D distance) is one within `rings`, so its lateral border is the 3D
//! bisector between the last ring and the ghost ring.
//!
//! The generator refuses lobules whose walls come too close, along the whole axes and to within
//! `TOLERANCE_UM` (1e-3 um), in the order of the checks:
//!
//! - every central vein and portal tract bends no more tightly than its tube allows: the smallest
//!   radius of curvature of its axis, by branch and bound on its Bezier pieces
//!   ([`Curve::tightest`]), is at least its radius plus `2 wall_um` (so the inner side of the tube
//!   does not fold, and its wall keeps `2 wall_um` from the centre of curvature);
//! - every two vessels (central veins and portal tracts) keep their walls `2 wall_um` apart: the
//!   smallest distance of their axes is the global minimum by branch and bound on the Bezier
//!   pieces of the curves;
//! - every central vein and interior portal tract (whose three veins are all within `rings`; the
//!   portal tracts on the border are cut open by it) keeps its wall `2 wall_um` from the lateral
//!   border, measured as the smallest [`Lobules3d::border_distance`] along its axis less its
//!   radius: a lower bound of the distance of the wall to the bisector (the one the level set
//!   sees), found by branch and bound on the 1-Lipschitz border distance;
//! - and last, `wall_um` is at most [`MAX_WALL_OVER_RADIUS`] (0.8) times the smaller vessel
//!   radius: a larger wall size lets the tube tolerance take border faces at the creases.
//!
//! Accepted lobules have the radii of curvature and both clearances at least the required ones
//! less 1e-3 um (up to rounding: at radii of curvature of thousands of um the cross product of
//! nearly parallel derivatives is exact to about 1e-5 relative only, far above any required
//! radius). A refusal names a point below the required value, unless a search stopped at its
//! limit of splits (2^20) without deciding, which refuses as well (and says that it did not prove
//! the value).
//!
//! The cost of a query ([`Lobules3d::vessel_distance`], [`Lobules3d::border_distance`],
//! [`Lobules3d::level_set`], [`Lobules3d::size`], [`Lobules3d::position`]): per kind of axis
//! (central, portal, ghost) the R-tree of the boxes of the whole curves gives the few curves which
//! may be the nearest, and each of them costs a scan of the boxes of its `m` segments and about
//! one or two quintic solves of the nearest point (the segments whose box is farther than the best
//! found are skipped). Each query searches its kinds anew: `level_set` searches the central axes
//! twice (in the vessel and in the border distance), and a caller of several queries at one point
//! pays each of them.

use std::collections::BTreeMap;

use contracts::LobuleSpec;
use rstar::AABB;
use rstar::RTree;
use rstar::primitives::{GeomWithData, Rectangle};

use crate::curve::{Curve, TOLERANCE_UM, bounding_box, closest};
use crate::lobules::{Cells, cells, check_spec};
use crate::random::Random;
use crate::{LobuleError, Vessel, ramp};

type P3 = [f64; 3];
type Boxes = RTree<GeomWithData<Rectangle<P3>, usize>>;

/// The most intervals `m` of the control heights (see the module): `round(H / s)` above it is
/// refused, so a tiny spacing cannot ask for an unbounded number of heights.
const MAX_INTERVALS: usize = 1000;

/// The largest `wall_um` against the smaller vessel radius in 3D. Without the 2D floor of 12
/// segments around a wall, nothing else bounds the tube tolerance `wall_um^2 / (4 r)` against the
/// radius, and a tube claims the faces within its tolerance before the lateral border (see
/// `mesher::lobule_volume_domain`): at a large `wall_um` it can take border faces at the creases of
/// the portal tracts on the border as portal wall, with no error. Measured on the slab of one
/// lobule (R 300, H 150, `interior_um` 50, the final optimisation pass) as the portal faces whose
/// normal turns more than 45 degrees from the radial direction, for portal tracts of 25 and 20 um:
/// none in the 5 meshes at 0.6 to 0.8 r, some (4 to 29) in 6 of the 7 at 0.9 to 1.2 r (none at 1.0
/// r of the 25 um tracts), some already at 0.9 r of both (5 faces for the 25 um tracts, 29 for the
/// 20 um tracts). The examples use 0.8 r.
pub const MAX_WALL_OVER_RADIUS: f64 = 0.8;

/// The multiplier of the height in the seed of a control height (the odd constant of
/// SplitMix64's relatives), so the heights draw unrelated streams.
const HEIGHT_SEED: u64 = 0xd1b5_4a32_d192_ed03;

/// The size field of the walls: [`LobuleSpec::size_field`] (`wall_um` up to `2 wall_um` from a
/// wall, linear to `interior_um` at `10 interior_um`), in 3D distances from the wall. Unlike the
/// 2D lobules (whose wall size is `min(wall_um, 2 pi r / 12)`) it has no floor of 12 segments
/// around a small vessel: the size at every wall is `wall_um`.
#[derive(Clone, Copy, Debug)]
struct WallSize {
    min: f64,
    max: f64,
    dist_min: f64,
    dist_max: f64,
}

impl WallSize {
    fn at(&self, d: f64) -> f64 {
        ramp(self.min, self.max, self.dist_min, self.dist_max, d)
    }
}

/// Ideal lobules in 3D: the control heights, the vessel axes and the geometry the volume
/// mesher cuts (see the module).
#[derive(Clone, Debug)]
pub struct Lobules3d {
    heights: Vec<f64>,
    centrals: Vec<Curve>,
    portals: Vec<Curve>,
    ghosts: Vec<Curve>,
    central_boxes: Boxes,
    portal_boxes: Boxes,
    ghost_boxes: Boxes,
    centre_radius: f64,
    corner_radius: f64,
    size: WallSize,
    bounds: [P3; 2],
}

/// The R-tree of the boxes of `curves`, each with its index.
fn boxes(curves: &[Curve]) -> Boxes {
    RTree::bulk_load(
        curves
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let [lo, hi] = c.bounds();
                GeomWithData::new(Rectangle::from_corners(lo, hi), i)
            })
            .collect(),
    )
}

/// The nearest of `curves` to `x` (by the R-tree of their boxes): its distance and index, of
/// two equally near the smaller index.
fn nearest(tree: &Boxes, curves: &[Curve], x: P3) -> (f64, usize) {
    let mut best = (f64::INFINITY, usize::MAX);
    for (g, d2) in tree.nearest_neighbor_iter_with_distance_2(x) {
        if d2 > best.0 * best.0 {
            break;
        }
        let d = curves[g.data].nearest(x).distance;
        if d < best.0 || (d == best.0 && g.data < best.1) {
            best = (d, g.data);
        }
    }
    best
}

impl Lobules3d {
    /// The lobules of `spec` in 3D: geometry only (no mesh), deterministic, and the same on
    /// every process.
    ///
    /// Errors as [`Lobules::new`](crate::Lobules::new) for the radii, the jitter, the tags and
    /// the sizes; [`LobuleError::InvalidLobules`] for a height or spacing which is not finite and
    /// positive, more than 1000 intervals of the control heights, or cells which change their
    /// neighbours between heights (the triangles of the veins differ, which the jitter bound of
    /// the contract rules out; the message names the height and the veins);
    /// [`LobuleError::VesselBendsTooTightly`] if an axis bends with a radius of curvature below
    /// its tube's radius plus `2 wall_um`, with the vessel and the point of the smallest radius
    /// found; [`LobuleError::VesselsTooClose`] if the walls of two vessels (central veins and
    /// portal tracts) come closer than `2 wall_um` along their axes (see the module for the
    /// tolerance), with the two vessels at the closest points of the pair of the smallest
    /// clearance;
    /// [`LobuleError::VesselReachesBorder`] if the wall of a central vein or an interior portal
    /// tract comes closer than `2 wall_um` to the lateral border, with the vessel and the point of
    /// its axis (its z the height) of the smallest clearance found;
    /// and, after these, [`LobuleError::InvalidLobules`] for a `wall_um` above
    /// [`MAX_WALL_OVER_RADIUS`] times the smaller vessel radius, naming the kind of vessel.
    pub fn new(spec: &LobuleSpec) -> Result<Lobules3d, LobuleError> {
        check_spec(spec)?;
        let axial = spec.axial();
        let (height, spacing) = (axial.height_um, axial.spacing_um);
        for (key, v) in [("height_um", height), ("spacing_um", spacing)] {
            if !(v.is_finite() && v > 0.0) {
                return Err(LobuleError::InvalidLobules(format!(
                    "axial.{key} must be finite and > 0, got {v}"
                )));
            }
        }
        let intervals = (height / spacing).round().max(1.0);
        if intervals > MAX_INTERVALS as f64 {
            return Err(LobuleError::InvalidLobules(format!(
                "axial.height_um {height} over axial.spacing_um {spacing} gives {intervals} \
                 intervals of the control heights, more than {MAX_INTERVALS}"
            )));
        }
        let m = intervals as usize;
        let heights: Vec<f64> = (0..=m)
            .map(|k| {
                if k == m {
                    height
                } else {
                    k as f64 * height / m as f64
                }
            })
            .collect();

        let layers: Vec<Cells> = (0..=m)
            .map(|k| {
                let seed = if k == 0 {
                    spec.seed
                } else {
                    Random(spec.seed ^ (k as u64).wrapping_mul(HEIGHT_SEED)).next_u64()
                };
                cells(spec, &mut Random(seed))
            })
            .collect::<Result<_, _>>()?;

        // The corners of every height in the order of height 0, matched by their veins.
        let base = &layers[0];
        let order: Vec<Vec<usize>> = (layers.iter().enumerate())
            .map(|(k, layer)| match_corners(&base.triples, &layer.triples, k))
            .collect::<Result<_, _>>()?;

        let curve = |point: &dyn Fn(usize) -> [f64; 2]| {
            Curve::new(
                (0..=m)
                    .map(|k| {
                        let [x, y] = point(k);
                        [x, y, heights[k]]
                    })
                    .collect(),
            )
        };
        let veins = |tissue: bool| -> Result<Vec<Curve>, LobuleError> {
            (0..base.positions.len())
                .filter(|&i| base.tissue[i] == tissue)
                .map(|i| curve(&|k| layers[k].positions[i]))
                .collect()
        };
        let centrals = veins(true)?;
        let ghosts = veins(false)?;
        let portals = (0..base.corners.len())
            .map(|c| curve(&|k| layers[k].corners[order[k][c]]))
            .collect::<Result<Vec<Curve>, LobuleError>>()?;

        let (rc, rk) = (spec.centre.radius_um, spec.corner.radius_um);
        check_bends(spec, &centrals, &portals)?;
        check_clearance(spec, &centrals, &portals)?;

        // The box of the portal tubes: the lateral extremes of the tissue are where its border
        // meets the portal tracts on it (see `bounds`).
        let [lo, hi] = bounding_box(portals.iter().flat_map(|p| p.bounds()));
        let (lo, hi) = (lo.map(|v| v - rk), hi.map(|v| v + rk));
        let f = spec.size_field();
        let size = WallSize {
            min: f.min_um,
            max: f.max_um,
            dist_min: f.dist_min_um,
            dist_max: f.dist_max_um,
        };
        let lobules = Lobules3d {
            heights,
            central_boxes: boxes(&centrals),
            portal_boxes: boxes(&portals),
            ghost_boxes: boxes(&ghosts),
            centrals,
            portals,
            ghosts,
            centre_radius: rc,
            corner_radius: rk,
            size,
            bounds: [[lo[0], lo[1], 0.0], [hi[0], hi[1], height]],
        };
        lobules.check_border(spec, &base.interior)?;
        let wall = spec.size.wall_um;
        let (kind, radius) = if spec.corner.radius_um <= spec.centre.radius_um {
            ("portal tracts (corner)", spec.corner.radius_um)
        } else {
            ("central veins (centre)", spec.centre.radius_um)
        };
        if wall > MAX_WALL_OVER_RADIUS * radius {
            return Err(LobuleError::InvalidLobules(format!(
                "size.wall_um {wall} is more than {MAX_WALL_OVER_RADIUS} times the radius of the \
                 {kind}, {radius} um: in 3D a wall size above that lets the tolerance of a tube \
                 take faces of the lateral border at its creases; use a wall_um of at most {} um \
                 or larger vessels",
                MAX_WALL_OVER_RADIUS * radius
            )));
        }
        Ok(lobules)
    }

    /// [`LobuleError::VesselReachesBorder`] for the smallest border clearance below `2 wall_um`
    /// of a central vein or an interior portal tract (`interior` of the corners of height 0).
    fn check_border(&self, spec: &LobuleSpec, interior: &[bool]) -> Result<(), LobuleError> {
        let required = 2.0 * spec.size.wall_um;
        let vessels = (self.centrals.iter())
            .map(|c| (c, self.centre_radius, &spec.centre.tag))
            .chain(
                (self.portals.iter().zip(interior))
                    .filter(|(_, interior)| **interior)
                    .map(|(c, _)| (c, self.corner_radius, &spec.corner.tag)),
            );
        let mut worst: Option<(f64, &String, P3)> = None;
        for (axis, r, tag) in vessels {
            let below = r + required;
            let low = axis.lowest(|x| self.border_distance(x), below);
            let close = low.value < below || low.lower < below - TOLERANCE_UM;
            let clearance = low.value - r;
            if close && worst.is_none_or(|w| clearance < w.0) {
                worst = Some((clearance, tag, low.at));
            }
        }
        match worst {
            None => Ok(()),
            Some((clearance, tag, at)) => Err(LobuleError::VesselReachesBorder {
                vessel: tag.clone(),
                at,
                border: spec.outer_tag.clone(),
                clearance_um: clearance,
                required_um: required,
            }),
        }
    }

    /// The control heights `z_k = k H / m` (see the module), from 0 to `H` exactly.
    pub fn heights(&self) -> &[f64] {
        &self.heights
    }

    /// The axes of the central veins within `rings`, ring by ring (as
    /// [`Lobules::veins`](crate::Lobules::veins)).
    pub fn centrals(&self) -> &[Curve] {
        &self.centrals
    }

    /// The axes of the portal tracts, in the order of the corners of height 0 (as
    /// [`Lobules::corners`](crate::Lobules::corners)).
    pub fn portals(&self) -> &[Curve] {
        &self.portals
    }

    /// The distances from `x` to the nearest central and portal axis, with their indices.
    fn axes(&self, x: P3) -> [(f64, usize); 2] {
        [
            nearest(&self.central_boxes, &self.centrals, x),
            nearest(&self.portal_boxes, &self.portals, x),
        ]
    }

    /// The signed distance from `x` to the nearest vessel wall, `|x - c(z*)| - r` (`c(z*)` the
    /// nearest point of the vessel's axis, `r` its radius): negative inside a vessel. Of a
    /// central vein and a portal tract at the same distance, the central vein.
    pub fn vessel_distance(&self, x: P3) -> (f64, Vessel) {
        let [(dc, c), (dp, p)] = self.axes(x);
        let (dc, dp) = (dc - self.centre_radius, dp - self.corner_radius);
        if dc <= dp {
            (dc, Vessel::Central(c))
        } else {
            (dp, Vessel::Portal(p))
        }
    }

    /// The signed distance to the lateral border, `(d_g - d_t) / 2` with `d_t` the distance to
    /// the nearest central axis within `rings` and `d_g` to the nearest axis of the ghost ring:
    /// zero on the 3D bisector, positive in the tissue (a lower bound of the distance to the
    /// bisector, exact between two straight parallel axes).
    pub fn border_distance(&self, x: P3) -> f64 {
        let (dt, _) = nearest(&self.central_boxes, &self.centrals, x);
        let (dg, _) = nearest(&self.ghost_boxes, &self.ghosts, x);
        0.5 * (dg - dt)
    }

    /// The level set of the tissue across z: the smaller of [`Lobules3d::vessel_distance`] and
    /// [`Lobules3d::border_distance`], positive in the tissue, zero on its walls and lateral
    /// border. The planes `z = 0` and `z = H` bound it as [`Lobules3d::bounds`] does.
    pub fn level_set(&self, x: P3) -> f64 {
        self.vessel_distance(x).0.min(self.border_distance(x))
    }

    /// The element size at `x` in um: the size field of the scene
    /// ([`LobuleSpec::size_field`]) in 3D distances, `wall_um` up to `2 wall_um` from the
    /// nearest vessel wall, linear to `interior_um` at `10 interior_um`; the smaller of the
    /// values at the nearest central and portal wall. Unlike 2D, the size at the wall of a small
    /// vessel is `wall_um` too, not `min(wall_um, 2 pi r / 12)`: no floor of 12 segments
    /// around a vessel (it set the size of the examples beyond their caps).
    pub fn size(&self, x: P3) -> f64 {
        let [(dc, _), (dp, _)] = self.axes(x);
        let d = [dc - self.centre_radius, dp - self.corner_radius].map(|d| d.max(0.0));
        // The size grows with the distance (wall_um <= interior_um), so the smaller distance.
        self.size.at(d[0].min(d[1]))
    }

    /// The relative position of `x` between the walls: `d_p / (d_p + d_c)` with `d_p` the 3D
    /// distance to the nearest portal wall and `d_c` to the nearest central wall (both clamped
    /// at 0 inside a vessel): 0 on the portal walls, 1 on the central walls.
    pub fn position(&self, x: P3) -> f64 {
        let [(dc, _), (dp, _)] = self.axes(x);
        let d_c = (dc - self.centre_radius).max(0.0);
        let d_p = (dp - self.corner_radius).max(0.0);
        if d_p + d_c > 0.0 {
            d_p / (d_p + d_c)
        } else {
            // On both walls at once, which the clearance rules out.
            0.5
        }
    }

    /// A box which contains the tissue: in x and y the box of the portal tubes (the boxes of the
    /// Bezier control points of the portal axes, widened by the corner radius), in z exactly `[0,
    /// H]`. In 2D the tissue is the union of the cells within `rings`, a polygon whose vertices
    /// are corners, so the box of the corners contains it; in 3D the border is the bisector of
    /// curved axes, which this does not prove to stay inside (measured: on a 4 um grid of 48
    /// specs of R 300, rings 0 to 2, jitter 0.25, spacings 300 and 75, the tissue stays at least
    /// 0.14 um inside the box of the portal axes alone).
    /// The mesher's `generate_volume` checks it on its mesh (a level set is negative on the sides
    /// of its box).
    pub fn bounds(&self) -> [P3; 2] {
        self.bounds
    }
}

/// The index in `layer` (the corners of height `k`) of each corner of `base` (of height 0),
/// matched by the veins which meet there. Errors ([`LobuleError::InvalidLobules`]) unless the
/// two have the same triples of veins, naming `k` and the first triple of one which the other
/// lacks.
fn match_corners(
    base: &[[usize; 3]],
    layer: &[[usize; 3]],
    k: usize,
) -> Result<Vec<usize>, LobuleError> {
    let changed = |triple: &[usize; 3], at: usize, not: usize| {
        LobuleError::InvalidLobules(format!(
            "the cells change their neighbours between heights: the veins {triple:?} meet at \
             height {at}, not at height {not}"
        ))
    };
    let index: BTreeMap<[usize; 3], usize> =
        (layer.iter().enumerate()).map(|(i, t)| (*t, i)).collect();
    let matched = (base.iter())
        .map(|t| index.get(t).copied().ok_or_else(|| changed(t, 0, k)))
        .collect::<Result<Vec<usize>, _>>()?;
    if layer.len() != base.len() {
        let base: std::collections::BTreeSet<&[usize; 3]> = base.iter().collect();
        let extra = (layer.iter())
            .find(|t| !base.contains(t))
            .expect("a layer of more distinct triples than height 0 has one height 0 lacks");
        return Err(changed(extra, k, 0));
    }
    Ok(matched)
}

/// [`LobuleError::VesselBendsTooTightly`] for the smallest radius of curvature of an axis below
/// its tube's radius plus `2 wall_um` ([`Curve::tightest`] on every central vein and portal
/// tract).
fn check_bends(
    spec: &LobuleSpec,
    centrals: &[Curve],
    portals: &[Curve],
) -> Result<(), LobuleError> {
    let wall = 2.0 * spec.size.wall_um;
    let vessels = (centrals.iter())
        .map(|c| (c, &spec.centre))
        .chain(portals.iter().map(|c| (c, &spec.corner)));
    let mut worst: Option<(f64, f64, &String, P3)> = None;
    for (axis, hole) in vessels {
        let required = hole.radius_um + wall;
        let found = axis.tightest(required);
        let close = found.value < required || found.lower < required - TOLERANCE_UM;
        if close && worst.is_none_or(|w| found.value < w.0) {
            worst = Some((found.value, required, &hole.tag, found.at));
        }
    }
    match worst {
        None => Ok(()),
        Some((radius, required, tag, at)) => Err(LobuleError::VesselBendsTooTightly {
            vessel: tag.clone(),
            at,
            radius_um: radius,
            required_um: required,
        }),
    }
}

/// [`LobuleError::VesselsTooClose`] for the smallest clearance below `2 wall_um` between two
/// vessel axes: candidate pairs by the boxes of the curves, then [`closest`] on them.
fn check_clearance(
    spec: &LobuleSpec,
    centrals: &[Curve],
    portals: &[Curve],
) -> Result<(), LobuleError> {
    let required = 2.0 * spec.size.wall_um;
    let (rc, rk) = (spec.centre.radius_um, spec.corner.radius_um);
    let vessels: Vec<(&Curve, f64, &str)> = centrals
        .iter()
        .map(|c| (c, rc, spec.centre.tag.as_str()))
        .chain(portals.iter().map(|c| (c, rk, spec.corner.tag.as_str())))
        .collect();
    let tree = RTree::bulk_load(
        vessels
            .iter()
            .enumerate()
            .map(|(i, (c, _, _))| {
                let [lo, hi] = c.bounds();
                GeomWithData::new(Rectangle::from_corners(lo, hi), i)
            })
            .collect(),
    );
    let r_max = rc.max(rk);
    let mut worst: Option<(f64, usize, usize, [P3; 2])> = None;
    for (i, &(a, ra, _)) in vessels.iter().enumerate() {
        let reach = ra + r_max + required;
        let [lo, hi] = a.bounds();
        let envelope = AABB::from_corners(lo.map(|v| v - reach), hi.map(|v| v + reach));
        let mut candidates: Vec<usize> = tree
            .locate_in_envelope_intersecting(envelope)
            .map(|g| g.data)
            .filter(|&j| j > i)
            .collect();
        candidates.sort_unstable();
        for j in candidates {
            let (b, rb, _) = vessels[j];
            let Some(found) = closest(a, b, ra + rb + required) else {
                continue;
            };
            let clearance = found.distance - ra - rb;
            let close = clearance < required || found.lower - ra - rb < required - TOLERANCE_UM;
            if close && worst.is_none_or(|w| clearance < w.0) {
                worst = Some((clearance, i, j, found.at));
            }
        }
    }
    match worst {
        None => Ok(()),
        Some((clearance, i, j, [a_at, b_at])) => Err(LobuleError::VesselsTooClose {
            a: vessels[i].2.to_string(),
            a_at,
            b: vessels[j].2.to_string(),
            b_at,
            clearance_um: clearance,
            required_um: required,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corners_are_matched_by_their_veins() {
        let base = [[0, 1, 2], [0, 2, 3], [1, 2, 4]];
        let layer = [[1, 2, 4], [0, 1, 2], [0, 2, 3]];
        assert_eq!(match_corners(&base, &layer, 1).unwrap(), vec![1, 2, 0]);
        // A triple of height 0 which height 3 lacks.
        let lacks = [[1, 2, 4], [0, 1, 2], [0, 2, 5]];
        assert_eq!(
            match_corners(&base, &lacks, 3).unwrap_err().to_string(),
            "lobules: the cells change their neighbours between heights: the veins [0, 2, 3] \
             meet at height 0, not at height 3"
        );
        // Height 2 has every triple of height 0, and one more.
        let more = [[1, 2, 4], [0, 1, 2], [0, 2, 3], [2, 3, 4]];
        assert_eq!(
            match_corners(&base, &more, 2).unwrap_err().to_string(),
            "lobules: the cells change their neighbours between heights: the veins [2, 3, 4] \
             meet at height 2, not at height 0"
        );
    }
}
