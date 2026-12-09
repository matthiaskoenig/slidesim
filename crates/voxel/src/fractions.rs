//! The volume fractions of the voxels: how much of each voxel the vessels' lumen fills, and the
//! tissue the rest of it holds.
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

use rayon::prelude::*;
use vessels::Capsule;

use crate::Grid;

/// Samples per voxel axis, so 64 samples per voxel, as `vessels::porosity` samples a
/// tetrahedron.
///
/// Sample `(a, b, c)` of voxel `(i, j, k)` is at `min_um + (i + (a + 1/2) / SAMPLES_PER_AXIS)
/// voxel_um` along x, and alike along y with `b` and `j` and along z with `c` and `k`.
pub const SAMPLES_PER_AXIS: usize = 4;

/// The samples of a voxel, each one bit of a `u64` mask.
pub(crate) const SAMPLES: usize = SAMPLES_PER_AXIS * SAMPLES_PER_AXIS * SAMPLES_PER_AXIS;
const _: () = assert!(
    SAMPLES <= 64,
    "the samples of a voxel are the bits of a u64"
);

/// The mask of a voxel with every sample inside.
const ALL: u64 = u64::MAX >> (64 - SAMPLES);

/// The distance from a voxel's centre to its farthest samples, over the voxel edge:
/// `sqrt(3) (1 - 1/SAMPLES_PER_AXIS) / 2`.
const REACH_OVER_VOXEL: f64 = 0.75 * 0.866_025_403_784_438_6;

/// The margin, over the voxel edge, by which a voxel's centre must lie farther than its samples
/// reach outside or inside a capsule for the voxel to be decided without its samples: far above
/// the rounding of a distance, so the decision is always the one the samples would give.
const MARGIN_OVER_VOXEL: f64 = 1e-6;

/// The lumen and tissue volume fractions of each voxel of a grid, in the order of its indices
/// ([`Grid::index`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Fractions {
    /// The share of each voxel the vessels' lumen fills, in `[0, 1]`: a multiple of 1/64, the
    /// share of its samples inside a capsule ([`lumen_fraction`]).
    pub lumen: Vec<f32>,
    /// The share of each voxel the tissue fills, `1 - lumen`: shared with the run's observation
    /// ([`crate::observe::Observation`]), which keeps it after the problem is dropped.
    pub tissue: Arc<[f32]>,
    /// The share of each voxel the lumen of the biliary tree B fills, where it fills some: the
    /// voxels ascending ([`Grid::index`]) with their shares, each a multiple of 1/64 at most the
    /// voxel's `lumen`, the share of its samples inside a capsule of B ([`lumen_shares`]). The
    /// rest of a voxel's lumen is the blood's trees' (A, P and V): a sample inside a capsule of
    /// B and one of another tree is B's.
    pub bile_lumen: Vec<(u64, f32)>,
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
    /// Runs on the threads of the rayon pool it is called in ([`lumen_fraction`]).
    pub fn new(
        grid: &Grid,
        capsules: &[Capsule],
        bile: &[Capsule],
        carve_lumen: bool,
    ) -> Fractions {
        let (lumen, bile_lumen) = if carve_lumen {
            (lumen_fraction(grid, capsules), lumen_shares(grid, bile))
        } else {
            (vec![0.0; grid.len()], Vec::new())
        };
        let tissue = lumen.iter().map(|&f| 1.0 - f).collect();
        Fractions {
            lumen,
            tissue,
            bile_lumen,
        }
    }

    /// The share of the voxel `voxel` (its index, [`Grid::index`]) the lumen of the biliary tree
    /// B fills ([`Fractions::bile_lumen`]), 0 where it fills none.
    pub fn bile_lumen_of(&self, voxel: u64) -> f32 {
        match self.bile_lumen.binary_search_by_key(&voxel, |&(v, _)| v) {
            Ok(i) => self.bile_lumen[i].1,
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

/// The share of each voxel of `grid` inside any of `capsules` (in um), in the order of the
/// voxels' indices: of each voxel's [`SAMPLES_PER_AXIS`] cubed samples, those whose signed
/// distance to some capsule ([`Capsule::distance`]) is at most 0.
///
/// Only the voxels in a capsule's box are visited for it, and of those the voxels whose centre
/// lies farther outside or inside the capsule than their samples reach are decided at once,
/// without testing the samples, which gives the same fractions. A capsule wholly outside the box
/// of the grid, or with a coordinate or radius that is not a number, fills no voxel.
///
/// The grid is computed one layer of voxels at a time (one `k`), the layers on the threads of
/// the rayon pool it is called in (`ThreadPool::install`; the global pool outside one), each
/// with the mask of its voxels: a buffer of a `u64` per voxel of one layer for each part of the
/// layers rayon splits off for a thread (`for_each_init`, a few per thread), reused over the
/// layers of that part, never a `u64` per voxel of the grid. The masks are joined by OR, so the
/// result is the same bit for bit on any number of threads.
pub fn lumen_fraction(grid: &Grid, capsules: &[Capsule]) -> Vec<f32> {
    let layer = grid.dims[0] * grid.dims[1];
    let layers = Layers::new(grid, capsules);
    let mut lumen = vec![0.0f32; grid.len()];
    lumen.par_chunks_mut(layer).enumerate().for_each_init(
        || vec![0u64; layer],
        |masks, (k, out)| {
            if !layers.masks(k, masks) {
                return;
            }
            for (fraction, mask) in out.iter_mut().zip(masks.iter()) {
                *fraction = mask.count_ones() as f32 / SAMPLES as f32;
            }
        },
    );
    lumen
}

/// The share of each voxel of `grid` inside any of `capsules` (in um) where it is above 0: the
/// voxels ascending ([`Grid::index`]) with the shares [`lumen_fraction`] gives them, the same
/// bits, without a value per voxel of the grid: a capsule's box meets a small part of it (B's
/// lumen, [`Fractions::bile_lumen`]). On the threads of the rayon pool it is called in, a layer
/// of voxels at a time as [`lumen_fraction`]; the same on any number of them.
pub fn lumen_shares(grid: &Grid, capsules: &[Capsule]) -> Vec<(u64, f32)> {
    let layer = grid.dims[0] * grid.dims[1];
    let layers = Layers::new(grid, capsules);
    let per_layer: Vec<Vec<(u64, f32)>> = (0..grid.dims[2])
        .into_par_iter()
        .map_init(
            || vec![0u64; layer],
            |masks, k| {
                if !layers.masks(k, masks) {
                    return Vec::new();
                }
                (masks.iter().enumerate())
                    .filter(|&(_, &mask)| mask != 0)
                    .map(|(i, mask)| {
                        let v = (k * layer + i) as u64;
                        (v, mask.count_ones() as f32 / SAMPLES as f32)
                    })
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
