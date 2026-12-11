//! The ideal lobules of a lobules scene on a voxel grid ([`LobuleVoxels`]): each voxel's share of
//! tissue, the voxels the veins hold at their walls' pressures, the faces from the tissue to the
//! walls and each voxel's zonation.
//!
//! The grid covers the box of the lobules ([`lobules::Lobules::bounds`],
//! [`lobules::Lobules3d::bounds`]) from its lower corner, in whole voxels: `ceil(extent / h)`
//! along each axis for the voxel edge `h`, so the box's upper side is rounded up. A 2D scene is
//! one voxel thick, `z` in `[0, h]`, its geometry the same at every `z`; a 3D slab of height `H`
//! runs over `z` in `[0, ceil(H / h) h]`, its top layer partial where `H` is no whole number of
//! voxels.
//!
//! - **Tissue.** Each voxel's tissue fraction is the share of its [`SAMPLES`] stratified samples
//!   (those of [`crate::Fractions`]) where the lobules' level set is above 0 (in the tissue, off
//!   the veins and inside the outer border) and, in 3D, `z <= H`. A voxel whose centre lies
//!   farther from the level set's zero than its samples reach is decided by its centre: the
//!   level set is a signed distance (or a lower bound of one), 1-Lipschitz.
//! - **Held voxels.** A voxel whose centre lies in a vein (the signed distance to the nearest
//!   vessel wall below 0, [`lobules::Lobules::vessel_distance`]) is held at the pressure and
//!   concentration of the vein's wall: [`PORTAL_VEIN`] for a portal vein (`corner.tag`, where the
//!   blood enters), [`CENTRAL_VEIN`] for a central vein (`centre.tag`, where it leaves). In 3D
//!   the centre's `z` is taken within `[0, H]`, so a vein holds its column up to the top layer
//!   and no voxel above `H` is held by the rounded cap of a tube.
//! - **Wall faces.** A face between a free voxel `v` (some tissue, not held) and a held voxel
//!   `w` is a [`WallFace`]: the distance `d` from `v`'s centre to the wall along the face's axis,
//!   found by bisecting the signed distance to the vessel walls between the two centres to
//!   [`BISECTION_TOLERANCE`] of the voxel edge, sets `theta = max(d / h, MIN_THETA)`. The
//!   perfusion's conductance of the face is `sigma h t_v / theta`
//!   ([`crate::PerfusionProblem::assemble_lobule`]) and the transport's diffusive conductance
//!   `D phi h t_v / theta`, in place of the harmonic mean of the two voxels' tissue fractions: the
//!   pressure and the concentration drop from `v`'s centre to the wall, through `v`'s tissue.
//! - **Zonation.** Each voxel's zonation is the lobules' relative position at its centre (0 on
//!   the portal walls, 1 on the central walls), as the finite elements sample the zonation map.
//!
//! Every vein must hold a voxel beside the tissue, or its wall would hold no voxel and no blood
//! would cross it: a voxel edge too coarse for a vein's radius, or a portal vein at a corner of
//! the outer border cut to a sliver, is refused naming the vein ([`LobuleVoxels::new`]).
//!
//! The voxels run one layer at a time on the threads of the rayon pool `new` is called in; the
//! result is the same bit for bit on any number of them.

use contracts::{ContractError, LobuleSpec};
use lobules::{Lobules, Lobules3d, Vessel};
use rayon::prelude::*;

use crate::fractions::{MARGIN_OVER_VOXEL, REACH_OVER_VOXEL, SAMPLES, SAMPLES_PER_AXIS};
use crate::problem::WallFace;
use crate::{Fractions, Grid, VoxelError};

/// The value of [`LobuleVoxels::held_tag`] of a voxel whose centre lies in a portal vein: the
/// first held boundary of a lobules scene's problem, its `corner.tag`.
pub const PORTAL_VEIN: u8 = 1;

/// The value of [`LobuleVoxels::held_tag`] of a voxel whose centre lies in a central vein: the
/// second held boundary of a lobules scene's problem, its `centre.tag`.
pub const CENTRAL_VEIN: u8 = 2;

/// The least `theta` of a wall face ([`WallFace::theta`]): a wall closer to a free voxel's centre
/// than an eighth of the voxel edge takes this distance, which bounds the face's conductance at
/// 8 times that of a face between two voxels of the same tissue fraction.
pub const MIN_THETA: f32 = 0.125;

/// The tolerance of the bisection of a wall face's distance, over the voxel edge.
pub const BISECTION_TOLERANCE: f64 = 1e-6;

/// The lobules of a lobules scene on a voxel grid (see the module): every per-voxel array runs
/// over the voxels of `grid` in the order of their indices ([`Grid::index`]).
#[derive(Debug, Clone)]
pub struct LobuleVoxels {
    /// The grid over the box of the lobules.
    pub grid: Grid,
    /// The voxels' tissue fractions, the rest of each voxel lumen (a vein's) or outside the
    /// lobules; no lumen of a biliary tree.
    pub fractions: Fractions,
    /// The vein each voxel's centre lies in: 0 none, [`PORTAL_VEIN`] or [`CENTRAL_VEIN`]
    /// ([`crate::PerfusionProblem::held_tag`]).
    pub held_tag: Vec<u8>,
    /// The faces between a free voxel and a held one, sorted by their keys
    /// ([`crate::PerfusionProblem::wall_faces`]).
    pub wall_faces: Vec<WallFace>,
    /// The relative position between the walls at each voxel's centre, 0 on the portal walls and
    /// 1 on the central walls ([`lobules::Lobules::position`]).
    pub zonation: Vec<f32>,
}

/// The geometry of the lobules of a scene of either dimension.
enum Geometry {
    /// 2D lobules, the same at every `z`.
    Flat(Lobules),
    /// A 3D slab of lobules of the height `height` um.
    Slab {
        /// The lobules.
        lobules: Lobules3d,
        /// Their height `H` in um.
        height: f64,
    },
}

impl Geometry {
    /// The level set of the tissue at `p` ([`Lobules::level_set`]); in 3D taken where `p` lies,
    /// whatever its `z`.
    fn level_set(&self, p: [f64; 3]) -> f64 {
        match self {
            Geometry::Flat(lobules) => lobules.level_set([p[0], p[1]]),
            Geometry::Slab { lobules, .. } => lobules.level_set(p),
        }
    }

    /// The point `p` with its `z` within the slab, `[0, H]`; as it is in 2D.
    fn within(&self, p: [f64; 3]) -> [f64; 3] {
        match self {
            Geometry::Flat(_) => p,
            Geometry::Slab { height, .. } => [p[0], p[1], p[2].clamp(0.0, *height)],
        }
    }

    /// The signed distance from `p` to the nearest vessel wall and that vessel
    /// ([`Lobules::vessel_distance`]), `p`'s `z` within the slab.
    fn vessel(&self, p: [f64; 3]) -> (f64, Vessel) {
        let p = self.within(p);
        match self {
            Geometry::Flat(lobules) => lobules.vessel_distance([p[0], p[1]]),
            Geometry::Slab { lobules, .. } => lobules.vessel_distance(p),
        }
    }

    /// The relative position of `p` between the walls ([`Lobules::position`]), `p`'s `z` within
    /// the slab.
    fn position(&self, p: [f64; 3]) -> f64 {
        let p = self.within(p);
        match self {
            Geometry::Flat(lobules) => lobules.position([p[0], p[1]]),
            Geometry::Slab { lobules, .. } => lobules.position(p),
        }
    }

    /// The height of the samples' tissue: `H` in 3D, none in 2D.
    fn top(&self) -> f64 {
        match self {
            Geometry::Flat(_) => f64::INFINITY,
            Geometry::Slab { height, .. } => *height,
        }
    }

    /// The lower and upper corner of the box of the lobules, `z` from 0 to `h` in 2D (one voxel
    /// of the edge `h`) and to `H` in 3D.
    fn bounds(&self, h: f64) -> [[f64; 3]; 2] {
        match self {
            Geometry::Flat(lobules) => {
                let [lo, hi] = lobules.bounds();
                [[lo[0], lo[1], 0.0], [hi[0], hi[1], h]]
            }
            Geometry::Slab { lobules, .. } => lobules.bounds(),
        }
    }

    /// Each vein with a point of it to name it by: the centre of a 2D vein, the point of a 3D
    /// vein's axis at height 0.
    fn veins(&self) -> Vec<(Vessel, Vec<f64>)> {
        let mut veins = Vec::new();
        match self {
            Geometry::Flat(lobules) => {
                for (c, at) in lobules.veins().iter().enumerate() {
                    veins.push((Vessel::Central(c), at.to_vec()));
                }
                for (p, at) in lobules.corners().iter().enumerate() {
                    veins.push((Vessel::Portal(p), at.to_vec()));
                }
            }
            Geometry::Slab { lobules, .. } => {
                for (c, axis) in lobules.centrals().iter().enumerate() {
                    veins.push((Vessel::Central(c), axis.points()[0].to_vec()));
                }
                for (p, axis) in lobules.portals().iter().enumerate() {
                    veins.push((Vessel::Portal(p), axis.points()[0].to_vec()));
                }
            }
        }
        veins
    }
}

/// The held tag of a voxel whose centre lies at the signed distance `d` from the wall of
/// `vessel`: 0 outside it.
fn tag_of(d: f64, vessel: Vessel) -> u8 {
    match vessel {
        _ if d >= 0.0 => 0,
        Vessel::Portal(_) => PORTAL_VEIN,
        Vessel::Central(_) => CENTRAL_VEIN,
    }
}

/// The grid of the lobules of `spec` in `dimension` (2 or 3) at the voxel edge `voxel_um`
/// ([`LobuleVoxels::grid`], see the module), without the voxels: a run checks its observation
/// and its outputs against it before it voxelizes.
///
/// Errors: those of [`LobuleVoxels::new`] but the veins' refusal.
pub fn lobule_grid(spec: &LobuleSpec, dimension: u8, voxel_um: f64) -> Result<Grid, VoxelError> {
    Ok(geometry_and_grid(spec, dimension, voxel_um)?.1)
}

/// The geometry of the lobules of `spec` in `dimension` and their grid at `voxel_um`
/// ([`lobule_grid`]).
fn geometry_and_grid(
    spec: &LobuleSpec,
    dimension: u8,
    voxel_um: f64,
) -> Result<(Geometry, Grid), VoxelError> {
    if !(voxel_um.is_finite() && voxel_um > 0.0) {
        return Err(VoxelError::Grid(format!(
            "the voxel edge must be finite and > 0, got {voxel_um} um"
        )));
    }
    let geometry = match dimension {
        2 => Geometry::Flat(Lobules::new(spec)?),
        3 => Geometry::Slab {
            lobules: Lobules3d::new(spec)?,
            height: spec.axial().height_um,
        },
        other => {
            return Err(VoxelError::Contract(ContractError::Invalid(format!(
                "lobules of dimension {other}: the voxel engine voxelizes lobules in 2D and 3D"
            ))));
        }
    };
    let h = voxel_um;
    let [lo, hi] = geometry.bounds(h);
    let dims: [usize; 3] = std::array::from_fn(|a| (((hi[a] - lo[a]) / h).ceil() as usize).max(1));
    let count = dims.iter().map(|&n| n as u64).product::<u64>();
    if count >= u64::from(u32::MAX) {
        return Err(VoxelError::Capacity {
            what: "voxels of the lobules' grid".into(),
            count,
            limit: u64::from(u32::MAX) - 1,
            within: "a 32-bit index holds",
        });
    }
    let grid = Grid {
        min_um: lo,
        voxel_um: h,
        dims,
    };
    Ok((geometry, grid))
}

impl LobuleVoxels {
    /// The lobules of `spec` in `dimension` (2 or 3) on a grid of voxels of the edge `voxel_um`
    /// (see the module), the grid [`lobule_grid`]'s.
    ///
    /// Errors: [`VoxelError::Grid`] for a `voxel_um` that is not finite and > 0;
    /// [`VoxelError::Contract`] for a dimension other than 2 and 3, and for veins whose walls
    /// hold no voxel (no voxel centre in the vein beside a voxel with tissue), naming each vein's
    /// kind and centre and `voxel_um`; [`VoxelError::Capacity`] for a grid of more voxels than a
    /// 32-bit index holds; [`VoxelError::Lobules`] for lobules that cannot be built from `spec`.
    pub fn new(
        spec: &LobuleSpec,
        dimension: u8,
        voxel_um: f64,
    ) -> Result<LobuleVoxels, VoxelError> {
        let (geometry, grid) = geometry_and_grid(spec, dimension, voxel_um)?;
        let dims = grid.dims;
        let layer = dims[0] * dims[1];
        let n = grid.len();

        let mut tissue = vec![0u8; n];
        let mut held_tag = vec![0u8; n];
        let mut zonation = vec![0f32; n];
        (
            tissue.par_chunks_mut(layer),
            held_tag.par_chunks_mut(layer),
            zonation.par_chunks_mut(layer),
        )
            .into_par_iter()
            .enumerate()
            .for_each(|(k, (tissue, held, zonation))| {
                for m in 0..layer {
                    let ijk = grid.ijk(m + layer * k);
                    let centre = grid.centre_um(ijk);
                    tissue[m] = tissue_samples(&geometry, &grid, ijk);
                    let (d, vessel) = geometry.vessel(centre);
                    held[m] = tag_of(d, vessel);
                    zonation[m] = geometry.position(centre) as f32;
                }
            });
        let fractions = Fractions::from_tissue_samples(&tissue);
        drop(tissue);

        let (wall_faces, reached) = walls(&geometry, &grid, &fractions, &held_tag);
        let missing = unwalled(&geometry, &reached);
        if !missing.is_empty() {
            let wall = if missing.len() == 1 {
                "its wall"
            } else {
                "their walls"
            };
            return Err(VoxelError::Contract(ContractError::Invalid(format!(
                "voxel.voxel_um {voxel_um}: no voxel beside the tissue has its centre in {}, so \
                 no voxel would hold {wall}: take a voxel edge well below the veins' radii ({} um \
                 portal, {} um central)",
                missing.join(", "),
                spec.corner.radius_um,
                spec.centre.radius_um
            ))));
        }
        Ok(LobuleVoxels {
            grid,
            fractions,
            held_tag,
            wall_faces,
            zonation,
        })
    }
}

/// The wall faces of the free voxels of `grid` (some tissue of `fractions`, not held by
/// `held_tag`) beside the held voxels of `geometry`'s veins, in the order of their keys, and the
/// veins they reach, in [`vessel_order`]: one layer at a time on the threads of the rayon pool.
fn walls(
    geometry: &Geometry,
    grid: &Grid,
    fractions: &Fractions,
    held_tag: &[u8],
) -> (Vec<WallFace>, Vec<Vessel>) {
    let dims = grid.dims;
    let layer = dims[0] * dims[1];
    let free = |v: usize| held_tag[v] == 0 && fractions.tissue(v) > 0.0;
    let stride = [1, dims[0], layer];
    // Per layer its wall faces in the order of their keys, and the veins they reach.
    let layers: Vec<(Vec<WallFace>, Vec<Vessel>)> = (0..dims[2])
        .into_par_iter()
        .map(|k| {
            let (mut faces, mut veins) = (Vec::new(), Vec::new());
            for v in k * layer..(k + 1) * layer {
                if !free(v) {
                    continue;
                }
                let ijk = grid.ijk(v);
                for direction in 0..6 {
                    let (axis, below) = if direction < 3 {
                        (2 - direction, true)
                    } else {
                        (direction - 3, false)
                    };
                    let w = if below {
                        if ijk[axis] == 0 {
                            continue;
                        }
                        v - stride[axis]
                    } else {
                        if ijk[axis] + 1 == dims[axis] {
                            continue;
                        }
                        v + stride[axis]
                    };
                    if held_tag[w] == 0 {
                        continue;
                    }
                    let from = grid.centre_um(ijk);
                    let to = grid.centre_um(grid.ijk(w));
                    faces.push(WallFace {
                        key: 6 * v as u64 + direction as u64,
                        theta: wall_theta(geometry, from, to),
                    });
                    veins.push(geometry.vessel(to).1);
                }
            }
            (faces, veins)
        })
        .collect();
    let mut wall_faces = Vec::new();
    let mut reached = Vec::new();
    for (faces, veins) in layers {
        wall_faces.extend(faces);
        reached.extend(veins);
    }
    reached.sort_unstable_by_key(|&vessel| vessel_order(vessel));
    reached.dedup();
    (wall_faces, reached)
}

/// Each vein of `geometry` that no wall face reaches (`reached`, in [`vessel_order`]), as the
/// refusal names it: its kind and the point of [`Geometry::veins`].
fn unwalled(geometry: &Geometry, reached: &[Vessel]) -> Vec<String> {
    (geometry.veins().into_iter())
        .filter(|(vessel, _)| {
            reached
                .binary_search_by_key(&vessel_order(*vessel), |&r| vessel_order(r))
                .is_err()
        })
        .map(|(vessel, at)| {
            let kind = match vessel {
                Vessel::Portal(_) => "portal",
                Vessel::Central(_) => "central",
            };
            let at: Vec<String> = at.iter().map(|x| format!("{x:.1}")).collect();
            format!("the {kind} vein at ({}) um", at.join(", "))
        })
        .collect()
}

/// An order of the vessels: the central veins by their index, then the portal veins.
fn vessel_order(vessel: Vessel) -> (u8, usize) {
    match vessel {
        Vessel::Central(c) => (0, c),
        Vessel::Portal(p) => (1, p),
    }
}

/// The samples of the voxel `ijk` of `grid` in the tissue of `geometry` (see the module), at
/// most [`SAMPLES`].
fn tissue_samples(geometry: &Geometry, grid: &Grid, ijk: [usize; 3]) -> u8 {
    let h = grid.voxel_um;
    let n = SAMPLES_PER_AXIS;
    let at = |axis: usize, s: usize| {
        grid.min_um[axis] + (ijk[axis] as f64 + (s as f64 + 0.5) / n as f64) * h
    };
    // The samples' heights within the tissue's top, the same for every sample of a height.
    let top = geometry.top();
    let heights = (0..n).filter(|&c| at(2, c) <= top).count();
    if heights == 0 {
        return 0;
    }
    let reach = (REACH_OVER_VOXEL + MARGIN_OVER_VOXEL) * h;
    let centre = geometry.level_set(grid.centre_um(ijk));
    let per_height = if centre > reach {
        n * n
    } else if centre < -reach {
        0
    } else if let Geometry::Flat(_) = geometry {
        // The same at every height: the samples of one.
        let z = at(2, 0);
        (0..n)
            .flat_map(|b| (0..n).map(move |a| (a, b)))
            .filter(|&(a, b)| geometry.level_set([at(0, a), at(1, b), z]) > 0.0)
            .count()
    } else {
        let mut inside = 0;
        for c in (0..n).filter(|&c| at(2, c) <= top) {
            let z = at(2, c);
            for b in 0..n {
                for a in 0..n {
                    inside += usize::from(geometry.level_set([at(0, a), at(1, b), z]) > 0.0);
                }
            }
        }
        debug_assert!(inside <= SAMPLES);
        return inside as u8;
    };
    (per_height * heights) as u8
}

/// The `theta` of the wall face from the free voxel's centre `from` to the held voxel's centre
/// `to` (see the module): the signed distance to the vessel walls, at least 0 at `from` and below
/// 0 at `to`, bisected along the segment to [`BISECTION_TOLERANCE`] of its length, the voxel
/// edge.
fn wall_theta(geometry: &Geometry, from: [f64; 3], to: [f64; 3]) -> f32 {
    let at = |s: f64| std::array::from_fn(|a| from[a] + s * (to[a] - from[a]));
    let (mut outside, mut inside) = (0.0, 1.0);
    while inside - outside > BISECTION_TOLERANCE {
        let mid = 0.5 * (outside + inside);
        if geometry.vessel(at(mid)).0 < 0.0 {
            inside = mid;
        } else {
            outside = mid;
        }
    }
    ((0.5 * (outside + inside)) as f32).max(MIN_THETA)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use contracts::{MeshSource, Scene};

    use super::*;

    /// The 2D lobule of rings 0 (`testdata/studies/lobules/scene.json`).
    fn flat() -> LobuleSpec {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/lobules/scene.json");
        let MeshSource::Lobules(spec) = Scene::load(path).unwrap().mesh else {
            panic!("no lobules scene");
        };
        spec
    }

    #[test]
    fn a_vein_whose_held_voxels_lie_beside_no_tissue_reaches_no_wall_face() {
        // The refusal's own case beyond a vein without a voxel centre: the first portal vein
        // holds voxels, but every voxel around them is made lumen (as where the outer border
        // cuts a corner's vein to a sliver), so no wall face reaches it and it is named, while
        // the untouched lobule reaches every vein.
        let spec = flat();
        let h = 5.0;
        let voxels = LobuleVoxels::new(&spec, 2, h).unwrap();
        let lobules = Lobules::new(&spec).unwrap();
        let corner = lobules.corners()[0];
        let geometry = Geometry::Flat(lobules);
        let grid = voxels.grid;
        let centre = |v: usize| grid.centre_um(grid.ijk(v));
        let holds = (0..grid.len()).any(|v| {
            voxels.held_tag[v] == PORTAL_VEIN && geometry.vessel(centre(v)).1 == Vessel::Portal(0)
        });
        assert!(holds, "the first portal vein holds no voxel");
        let (_, reached) = walls(&geometry, &grid, &voxels.fractions, &voxels.held_tag);
        assert!(unwalled(&geometry, &reached).is_empty());

        let reach = spec.corner.radius_um + 2.0 * h;
        let tissue: Vec<u8> = (0..grid.len())
            .map(|v| {
                let c = centre(v);
                let near = (c[0] - corner[0]).hypot(c[1] - corner[1]) < reach;
                if near && voxels.held_tag[v] == 0 {
                    0
                } else {
                    (voxels.fractions.tissue(v) * SAMPLES as f32).round() as u8
                }
            })
            .collect();
        let fractions = Fractions::from_tissue_samples(&tissue);
        let (_, reached) = walls(&geometry, &grid, &fractions, &voxels.held_tag);
        assert_eq!(
            unwalled(&geometry, &reached),
            vec![format!(
                "the portal vein at ({:.1}, {:.1}) um",
                corner[0], corner[1]
            )]
        );
    }
}
