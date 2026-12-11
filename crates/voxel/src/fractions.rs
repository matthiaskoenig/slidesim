//! The volume fractions of the voxels: how much of each voxel the vessels' lumen fills, and the
//! tissue the rest of it holds, kept as the samples of each voxel in the lumen ([`Fractions`]).
//!
//! A voxel's lumen fraction is the share of its [`SAMPLES_PER_AXIS`] cubed stratified samples
//! inside any of the vessels' capsules, the sampling of `vessels`' porosity field on cubes: the
//! samples are the centres of the cells of a cube of `SAMPLES_PER_AXIS` cells per axis, equal in
//! weight, the same on every run. A sample is a bit of a mask per voxel, and the masks of the
//! capsules are joined by OR, so a point inside several capsules (two neighbours at their joint,
//! or a capsule given twice) is counted once, and the result does not depend on the order of the
//! capsules or of the threads.

use std::ops::RangeInclusive;
use std::sync::Arc;

use contracts::ContractError;
use rayon::prelude::*;
use vessels::Capsule;

use crate::{Grid, VoxelError};

/// Samples per voxel axis, so 64 samples per voxel, as `vessels::porosity` samples a
/// tetrahedron.
///
/// Sample `(a, b, c)` of voxel `(i, j, k)` is at `min_um + (i + (a + 1/2) / SAMPLES_PER_AXIS)
/// voxel_um` along x, and alike along y with `b` and `j` and along z with `c` and `k`.
pub const SAMPLES_PER_AXIS: usize = 4;

/// The samples of a voxel, each one bit of a `u64` mask: a voxel's fractions are multiples of
/// `1 / SAMPLES`, its samples in the lumen at most `SAMPLES`, a byte.
pub const SAMPLES: usize = SAMPLES_PER_AXIS * SAMPLES_PER_AXIS * SAMPLES_PER_AXIS;
const _: () = assert!(
    SAMPLES <= 64,
    "the samples of a voxel are the bits of a u64"
);

/// The mask of a voxel with every sample inside.
const ALL: u64 = u64::MAX >> (64 - SAMPLES);

/// The distance from a voxel's centre to its farthest samples, over the voxel edge:
/// `sqrt(3) (1 - 1/SAMPLES_PER_AXIS) / 2`.
pub(crate) const REACH_OVER_VOXEL: f64 = 0.75 * 0.866_025_403_784_438_6;

/// The margin, over the voxel edge, by which a voxel's centre must lie farther than its samples
/// reach outside or inside a capsule for the voxel to be decided without its samples: far above
/// the rounding of a distance, so the decision is always the one the samples would give.
pub(crate) const MARGIN_OVER_VOXEL: f64 = 1e-6;

/// The lumen fraction of a voxel of which `samples` of the [`SAMPLES`] lie in the lumen:
/// `samples / SAMPLES` as `f32`.
pub fn lumen_of(samples: u8) -> f32 {
    f32::from(samples) / SAMPLES as f32
}

/// The tissue fraction of a voxel of which `samples` of the [`SAMPLES`] lie in the lumen: `1 -`
/// its lumen fraction ([`lumen_of`]) as `f32`, which the CUDA kernels compute alike
/// (`wells.cuh`'s `fraction`), bit for bit.
pub fn tissue_of(samples: u8) -> f32 {
    1.0 - lumen_of(samples)
}

/// The lumen and tissue volume fractions of each voxel of a grid, in the order of its indices
/// ([`Grid::index`]): of each voxel the samples of the [`SAMPLES`] in the vessels' lumen, from
/// which its lumen fraction ([`lumen_of`]) and its tissue fraction ([`tissue_of`]) follow, every
/// fraction a multiple of `1 / SAMPLES`, and the samples of the lumen of the biliary tree B.
/// Cheap to clone, both shared: the run's problem, its observation and the transport's plan share
/// them ([`crate::observe::Observation`]), and keep them after the problem is dropped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fractions {
    /// The samples of each voxel in the lumen, at most [`SAMPLES`].
    lumen: Arc<[u8]>,
    /// The samples of each voxel in the lumen of the biliary tree B, where it has some: the
    /// voxels ascending ([`Grid::index`]) with their samples, each at most the voxel's in the
    /// lumen, those inside a capsule of B ([`lumen_shares`]). The rest of a voxel's lumen is the
    /// blood's trees' (A, P and V): a sample inside a capsule of B and one of another tree is B's.
    bile_lumen: Arc<[(u64, u8)]>,
}

impl Fractions {
    /// The fractions of the voxels of `grid` with the lumen of `capsules` (in um) carved out of
    /// the tissue, `bile` those of them of the biliary tree B, or with `carve_lumen` false
    /// (beads, which leave the trees' lumen to the tissue) none carved: lumen 0 and tissue 1
    /// everywhere, no lumen of B.
    ///
    /// The fractions are sampled, 64 points per voxel: a vessel of a radius of a few voxels has
    /// its volume within a few percent, depending on where its axis lies against the samples
    /// (2.1 % at most and 0.37 % on average for a radius of 3 voxels, over the axis shifted
    /// against them), and a vessel thinner than a voxel fills it by a coarser share. The vessel
    /// graph ([`crate::VesselGraph`]) carries the exact volume of each vessel piece; the
    /// fractions only carve the vessels' space out of the tissue.
    ///
    /// Runs on the threads of the rayon pool it is called in ([`lumen_samples`]).
    pub fn new(
        grid: &Grid,
        capsules: &[Capsule],
        bile: &[Capsule],
        carve_lumen: bool,
    ) -> Fractions {
        let (lumen, bile_lumen) = if carve_lumen {
            (lumen_samples(grid, capsules), lumen_shares(grid, bile))
        } else {
            (vec![0; grid.len()], Vec::new())
        };
        Fractions {
            lumen: lumen.into(),
            bile_lumen: bile_lumen.into(),
        }
    }

    /// The fractions of the voxels of which `lumen` samples each lie in the lumen, none of them
    /// in the lumen of B.
    ///
    /// Errors: [`VoxelError::Contract`] where a voxel has more than [`SAMPLES`], naming it.
    pub fn from_lumen_samples(lumen: Vec<u8>) -> Result<Fractions, VoxelError> {
        match lumen.iter().position(|&m| usize::from(m) > SAMPLES) {
            None => Ok(Fractions {
                lumen: lumen.into(),
                bile_lumen: Arc::new([]),
            }),
            Some(v) => Err(VoxelError::Contract(ContractError::Invalid(format!(
                "voxel {v} has {} lumen samples, more than the {SAMPLES} of a voxel",
                lumen[v]
            )))),
        }
    }

    /// The fractions of the voxels of which `tissue` samples each lie in the tissue, the rest of
    /// the [`SAMPLES`] in the lumen, none of them in the lumen of B: a lobules scene's
    /// ([`crate::lobule::LobuleVoxels`]), whose veins and outside are its lumen.
    ///
    /// # Panics
    ///
    /// Where a voxel has more than [`SAMPLES`] samples in the tissue.
    pub(crate) fn from_tissue_samples(tissue: &[u8]) -> Fractions {
        let lumen: Vec<u8> = (tissue.par_iter())
            .map(|&t| {
                assert!(usize::from(t) <= SAMPLES, "{t} of {SAMPLES} samples");
                SAMPLES as u8 - t
            })
            .collect();
        Fractions {
            lumen: lumen.into(),
            bile_lumen: Arc::new([]),
        }
    }

    /// Voxel `v` of `samples` samples in the lumen: for the tests
    /// ([`crate::testing::set_lumen_samples`]).
    ///
    /// # Panics
    ///
    /// Where `v` is no voxel or `samples` passes [`SAMPLES`].
    pub(crate) fn set_lumen_samples(&mut self, v: usize, samples: u8) {
        assert!(
            usize::from(samples) <= SAMPLES,
            "{samples} of {SAMPLES} samples"
        );
        Arc::make_mut(&mut self.lumen)[v] = samples;
    }

    /// The voxels.
    pub fn len(&self) -> usize {
        self.lumen.len()
    }

    /// Whether there are no voxels.
    pub fn is_empty(&self) -> bool {
        self.lumen.is_empty()
    }

    /// The samples of each voxel in the lumen, at most [`SAMPLES`] each.
    pub fn lumen_samples(&self) -> &[u8] {
        &self.lumen
    }

    /// The tissue fraction of voxel `v` ([`tissue_of`]).
    ///
    /// # Panics
    ///
    /// Where `v` is no voxel.
    pub fn tissue(&self, v: usize) -> f32 {
        tissue_of(self.lumen[v])
    }

    /// The lumen fraction of voxel `v` ([`lumen_of`]).
    ///
    /// # Panics
    ///
    /// Where `v` is no voxel.
    pub fn lumen(&self, v: usize) -> f32 {
        lumen_of(self.lumen[v])
    }

    /// The tissue fraction of each voxel ([`tissue_of`]), on the threads of the rayon pool it is
    /// called in.
    pub fn tissue_values(&self) -> Vec<f32> {
        self.lumen.par_iter().map(|&m| tissue_of(m)).collect()
    }

    /// The tissue fraction of each voxel ([`tissue_of`]), made in place in one shared
    /// allocation (4 bytes per voxel, no `Vec` copied into it): a weight the store's writer
    /// shares across its jobs (a run's velocities, [`crate::perfusion::velocity`]).
    pub fn tissue_shared(&self) -> Arc<[f32]> {
        self.lumen.iter().map(|&m| tissue_of(m)).collect()
    }

    /// The lumen fraction of each voxel ([`lumen_of`]), on the threads of the rayon pool it is
    /// called in.
    pub fn lumen_values(&self) -> Vec<f32> {
        self.lumen.par_iter().map(|&m| lumen_of(m)).collect()
    }

    /// Whether `other` shares these fractions' samples ([`Fractions::lumen_samples`],
    /// [`Fractions::bile_lumen_samples`]): a clone of them, not merely equal ones; a
    /// constant-time check.
    pub fn shares_samples_with(&self, other: &Fractions) -> bool {
        Arc::ptr_eq(&self.lumen, &other.lumen) && Arc::ptr_eq(&self.bile_lumen, &other.bile_lumen)
    }

    /// The samples of each voxel in the lumen of the biliary tree B where it has some: the voxels
    /// ascending ([`Grid::index`]) with their samples ([`lumen_shares`]).
    pub fn bile_lumen_samples(&self) -> &[(u64, u8)] {
        &self.bile_lumen
    }

    /// The share of each voxel the lumen of the biliary tree B fills where it fills some: the
    /// voxels ascending ([`Grid::index`]) with their shares ([`lumen_of`] of their samples).
    pub fn bile_lumen(&self) -> Vec<(u64, f32)> {
        (self.bile_lumen.iter())
            .map(|&(v, m)| (v, lumen_of(m)))
            .collect()
    }

    /// The share of the voxel `voxel` (its index, [`Grid::index`]) the lumen of the biliary tree
    /// B fills ([`Fractions::bile_lumen`]), 0 where it fills none.
    pub fn bile_lumen_of(&self, voxel: u64) -> f32 {
        match self.bile_lumen.binary_search_by_key(&voxel, |&(v, _)| v) {
            Ok(i) => lumen_of(self.bile_lumen[i].1),
            Err(_) => 0.0,
        }
    }
}

/// The capsules of `capsules` (in um) that each layer of voxels of `grid` meets by their boxes,
/// and the voxels each capsule's box meets.
struct Layers<'a> {
    grid: &'a Grid,
    capsules: &'a [Capsule],
    /// The voxels along x, y and z each capsule's box meets ([`voxel_ranges`]).
    ranges: Vec<Option<[RangeInclusive<usize>; 3]>>,
    /// The capsules each layer of voxels (one `k`) meets.
    by_layer: Vec<Vec<usize>>,
}

impl<'a> Layers<'a> {
    /// The layers of `grid` with `capsules`.
    fn new(grid: &'a Grid, capsules: &'a [Capsule]) -> Layers<'a> {
        let ranges: Vec<Option<[RangeInclusive<usize>; 3]>> = capsules
            .iter()
            .map(|capsule| voxel_ranges(grid, capsule))
            .collect();
        let mut by_layer: Vec<Vec<usize>> = vec![Vec::new(); grid.dims[2]];
        for (c, range) in ranges.iter().enumerate() {
            if let Some([_, _, along_z]) = range {
                for k in along_z.clone() {
                    by_layer[k].push(c);
                }
            }
        }
        Layers {
            grid,
            capsules,
            ranges,
            by_layer,
        }
    }

    /// The masks of the samples inside a capsule of each voxel of the layer `k` into `masks` (a
    /// mask per voxel of a layer, [`samples_inside`] of each capsule joined by OR): `false`, the
    /// masks untouched, where no capsule meets the layer.
    fn masks(&self, k: usize, masks: &mut [u64]) -> bool {
        let found = &self.by_layer[k];
        if found.is_empty() {
            return false;
        }
        let nx = self.grid.dims[0];
        masks.fill(0);
        for &c in found {
            let [along_x, along_y, _] = self.ranges[c].as_ref().expect("a capsule of a layer");
            for j in along_y.clone() {
                for i in along_x.clone() {
                    masks[i + nx * j] |= samples_inside(self.grid, &self.capsules[c], [i, j, k]);
                }
            }
        }
        true
    }
}

/// The samples of each voxel of `grid` inside any of `capsules` (in um), in the order of the
/// voxels' indices: of each voxel's [`SAMPLES_PER_AXIS`] cubed samples, those whose signed
/// distance to some capsule ([`Capsule::distance`]) is at most 0.
///
/// Only the voxels in a capsule's box are visited for it, and of those the voxels whose centre
/// lies farther outside or inside the capsule than their samples reach are decided at once,
/// without testing the samples, which gives the same samples. A capsule wholly outside the box
/// of the grid, or with a coordinate or radius that is not a number, fills no voxel.
///
/// The grid is computed one layer of voxels at a time (one `k`), the layers on the threads of
/// the rayon pool it is called in (`ThreadPool::install`; the global pool outside one), each
/// with the mask of its voxels: a buffer of a `u64` per voxel of one layer for each part of the
/// layers rayon splits off for a thread (`for_each_init`, a few per thread), reused over the
/// layers of that part, never a `u64` per voxel of the grid. The masks are joined by OR, so the
/// result is the same bit for bit on any number of threads.
pub fn lumen_samples(grid: &Grid, capsules: &[Capsule]) -> Vec<u8> {
    let layer = grid.dims[0] * grid.dims[1];
    let layers = Layers::new(grid, capsules);
    let mut lumen = vec![0u8; grid.len()];
    lumen.par_chunks_mut(layer).enumerate().for_each_init(
        || vec![0u64; layer],
        |masks, (k, out)| {
            if !layers.masks(k, masks) {
                return;
            }
            for (samples, mask) in out.iter_mut().zip(masks.iter()) {
                *samples = mask.count_ones() as u8;
            }
        },
    );
    lumen
}

/// The samples of each voxel of `grid` inside any of `capsules` (in um) where it has some: the
/// voxels ascending ([`Grid::index`]) with the samples [`lumen_samples`] gives them, without a
/// value per voxel of the grid: a capsule's box meets a small part of it (B's lumen,
/// [`Fractions::bile_lumen_samples`]). On the threads of the rayon pool it is called in, a layer
/// of voxels at a time as [`lumen_samples`]; the same on any number of them.
pub fn lumen_shares(grid: &Grid, capsules: &[Capsule]) -> Vec<(u64, u8)> {
    let layer = grid.dims[0] * grid.dims[1];
    let layers = Layers::new(grid, capsules);
    let per_layer: Vec<Vec<(u64, u8)>> = (0..grid.dims[2])
        .into_par_iter()
        .map_init(
            || vec![0u64; layer],
            |masks, k| {
                if !layers.masks(k, masks) {
                    return Vec::new();
                }
                (masks.iter().enumerate())
                    .filter(|&(_, &mask)| mask != 0)
                    .map(|(i, mask)| ((k * layer + i) as u64, mask.count_ones() as u8))
                    .collect()
            },
        )
        .collect();
    per_layer.concat()
}

/// The voxels along x, y and z that the box of `capsule` meets, or `None` for a capsule wholly
/// outside the box of the grid or whose box is not a box of numbers.
pub(crate) fn voxel_ranges(grid: &Grid, capsule: &Capsule) -> Option<[RangeInclusive<usize>; 3]> {
    let [lo, hi] = capsule.bounds();
    let mut ranges = [0..=0, 0..=0, 0..=0];
    for axis in 0..3 {
        let first = (lo[axis] - grid.min_um[axis]) / grid.voxel_um;
        let last = (hi[axis] - grid.min_um[axis]) / grid.voxel_um;
        let n = grid.dims[axis];
        // Also false for a coordinate or radius that is not a number.
        if !(first <= last && last >= 0.0 && first < n as f64) {
            return None;
        }
        // `as` saturates: an infinite extent clamps to the grid.
        ranges[axis] = (first.floor().max(0.0) as usize)..=(last.floor() as usize).min(n - 1);
    }
    Some(ranges)
}

/// The mask of the samples of voxel `ijk` inside `capsule`: bit `a + n (b + n c)` for sample
/// `(a, b, c)`, `n` = [`SAMPLES_PER_AXIS`].
pub(crate) fn samples_inside(grid: &Grid, capsule: &Capsule, ijk: [usize; 3]) -> u64 {
    let h = grid.voxel_um;
    let reach = REACH_OVER_VOXEL * h;
    let margin = MARGIN_OVER_VOXEL * h;
    let centre = capsule.distance(grid.centre_um(ijk));
    if centre > reach + margin {
        return 0;
    }
    if centre < -(reach + margin) {
        return ALL;
    }
    let n = SAMPLES_PER_AXIS;
    let at = |axis: usize, s: usize| {
        grid.min_um[axis] + (ijk[axis] as f64 + (s as f64 + 0.5) / n as f64) * h
    };
    let mut mask = 0;
    for c in 0..n {
        let z = at(2, c);
        for b in 0..n {
            let y = at(1, b);
            for a in 0..n {
                if capsule.distance([at(0, a), y, z]) <= 0.0 {
                    mask |= 1 << (a + n * (b + n * c));
                }
            }
        }
    }
    mask
}
