//! Parametric ideal lobules in 3D: a filled volume of height `H` whose vessels wander and tilt
//! along z, its signed distances, size field and zonation.
//!
//! The lobules of a [`LobuleSpec`] are drawn at the control heights `z_k = k H / m`, `k = 0..m`,
//! `m = max(1, round(H / s))` (`s` the spacing `spacing_um`: a spacing above the height gives one
//! interval, the heights 0 and `H`). At each height the veins are the 2D generator's (the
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
//! `TOLERANCE_UM` (1e-3 um):
//!
//! - every two vessels (central veins and portal tracts) keep their walls `2 wall_um` apart: the
//!   smallest distance of their axes is the global minimum by branch and bound on the Bezier
//!   pieces of the curves;
//! - every central vein and interior portal tract (whose three veins are all within `rings`; the
//!   portal tracts on the border are cut open by it) keeps its wall `2 wall_um` from the lateral
//!   border, measured as the smallest [`Lobules3d::border_distance`] along its axis less its
//!   radius: a lower bound of the distance of the wall to the bisector (the one the level set
//!   sees), found by branch and bound on the 1-Lipschitz border distance.
//!
//! Accepted lobules have both clearances at least `2 wall_um - 1e-3 um`. A refusal names a point
//! closer than `2 wall_um`, unless a search stopped at its limit of splits (2^20) without
//! deciding, which refuses as well.

use std::collections::BTreeMap;

use contracts::LobuleSpec;
use rstar::AABB;
use rstar::RTree;
use rstar::primitives::{GeomWithData, Rectangle};

use crate::MesherError;
use crate::curve::{Curve, TOLERANCE_UM, bounding_box, closest};
use crate::lobules::{Cells, cells, check_spec, wall_field};
use crate::random::Random;
use crate::size::ramp;

type P3 = [f64; 3];
type Boxes = RTree<GeomWithData<Rectangle<P3>, usize>>;

/// The multiplier of the height in the seed of a control height (the odd constant of
/// SplitMix64's relatives), so the heights draw unrelated streams.
const HEIGHT_SEED: u64 = 0xd1b5_4a32_d192_ed03;

/// A vessel of [`Lobules3d`]: a central vein (an index of [`Lobules3d::centrals`]) or a portal
/// tract (of [`Lobules3d::portals`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vessel {
    Central(usize),
    Portal(usize),
}

/// The size of one kind of wall: [`LobuleSpec::size_field`] with the wall's size (see
/// [`wall_field`]), in 3D distances from the wall.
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
    sizes: [WallSize; 2],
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
    /// the sizes; [`MesherError::InvalidLobules`] for a height or spacing which is not finite and
    /// positive, or cells which change their neighbours between heights (the triangles of the
    /// veins differ, which the jitter bound of the contract rules out);
    /// [`MesherError::VesselsTooClose`] if the walls of two vessels (central veins and portal
    /// tracts) come closer than `2 wall_um` along their axes (see the module for the tolerance),
    /// with the two vessels at the closest points of the pair of the smallest clearance;
    /// [`MesherError::VesselReachesBorder`] if the wall of a central vein or an interior portal
    /// tract comes closer than `2 wall_um` to the lateral border, with the vessel and the point of
    /// its axis (its z the height) of the smallest clearance found.
    pub fn new(spec: &LobuleSpec) -> Result<Lobules3d, MesherError> {
        check_spec(spec)?;
        let axial = spec.axial();
        let (height, spacing) = (axial.height_um, axial.spacing_um);
        for (key, v) in [("height_um", height), ("spacing_um", spacing)] {
            if !(v.is_finite() && v > 0.0) {
                return Err(MesherError::InvalidLobules(format!(
                    "axial.{key} must be finite and > 0, got {v}"
                )));
            }
        }
        let m = ((height / spacing).round() as usize).max(1);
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
        let mut order: Vec<Vec<usize>> = Vec::with_capacity(layers.len());
        for layer in &layers {
            let index: BTreeMap<[usize; 3], usize> = layer
                .triples
                .iter()
                .enumerate()
                .map(|(i, t)| (*t, i))
                .collect();
            let matched: Option<Vec<usize>> =
                base.triples.iter().map(|t| index.get(t).copied()).collect();
            match matched {
                Some(matched) if layer.triples.len() == base.triples.len() => order.push(matched),
                _ => {
                    return Err(MesherError::InvalidLobules(
                        "the cells change their neighbours between heights".into(),
                    ));
                }
            }
        }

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
        let veins = |tissue: bool| -> Result<Vec<Curve>, MesherError> {
            (0..base.positions.len())
                .filter(|&i| base.tissue[i] == tissue)
                .map(|i| curve(&|k| layers[k].positions[i]))
                .collect()
        };
        let centrals = veins(true)?;
        let ghosts = veins(false)?;
        let portals = (0..base.corners.len())
            .map(|c| curve(&|k| layers[k].corners[order[k][c]]))
            .collect::<Result<Vec<Curve>, MesherError>>()?;

        let (rc, rk) = (spec.centre.radius_um, spec.corner.radius_um);
        check_clearance(spec, &centrals, &portals)?;

        let [lo, hi] = bounding_box(ghosts.iter().flat_map(|g| g.bounds()));
        let sizes = [&spec.centre, &spec.corner].map(|hole| {
            let f = wall_field(spec, hole);
            WallSize {
                min: f.min_um,
                max: f.max_um,
                dist_min: f.dist_min_um,
                dist_max: f.dist_max_um,
            }
        });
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
            sizes,
            bounds: [[lo[0], lo[1], 0.0], [hi[0], hi[1], height]],
        };
        lobules.check_border(spec, &base.interior)?;
        Ok(lobules)
    }

    /// [`MesherError::VesselReachesBorder`] for the smallest border clearance below `2 wall_um`
    /// of a central vein or an interior portal tract (`interior` of the corners of height 0).
    fn check_border(&self, spec: &LobuleSpec, interior: &[bool]) -> Result<(), MesherError> {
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
            Some((clearance, tag, at)) => Err(MesherError::VesselReachesBorder {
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

    /// The element size at `x` in um: per kind of wall the 2D size field of the lobules (see
    /// [`Lobules::size`](crate::Lobules::size)) in 3D distances, `h_w = min(wall_um, 2 pi r /
    /// 12)` up to `2 h_w` from the nearest wall of the kind, linear to `interior_um` at `10
    /// interior_um`; the smaller of the two kinds.
    pub fn size(&self, x: P3) -> f64 {
        let [(dc, _), (dp, _)] = self.axes(x);
        let d = [dc - self.centre_radius, dp - self.corner_radius].map(|d| d.max(0.0));
        self.sizes[0].at(d[0]).min(self.sizes[1].at(d[1]))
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

    /// A box which contains the tissue: in x and y the box of the ghost axes (the tissue lies
    /// inside the ghost ring), in z exactly `[0, H]`.
    pub fn bounds(&self) -> [P3; 2] {
        self.bounds
    }
}

/// [`MesherError::VesselsTooClose`] for the smallest clearance below `2 wall_um` between two
/// vessel axes: candidate pairs by the boxes of the curves, then [`closest`] on them.
fn check_clearance(
    spec: &LobuleSpec,
    centrals: &[Curve],
    portals: &[Curve],
) -> Result<(), MesherError> {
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
        Some((clearance, i, j, [a_at, b_at])) => Err(MesherError::VesselsTooClose {
            a: vessels[i].2.to_string(),
            a_at,
            b: vessels[j].2.to_string(),
            b_at,
            clearance_um: clearance,
            required_um: required,
        }),
    }
}
