//! The levels of a multiscale image of the voxel grid: their sizes, and each coarser level from
//! the one before it.
//!
//! Level 0 is the voxel grid; level `k + 1` halves each axis of level `k`, rounding up, so its
//! voxel `(i, j, k)` is the block of the up to 8 voxels `(2i + a, 2j + b, 2k + c)` of level `k`
//! (`a, b, c` 0 or 1) that lie in it. The levels go on until one fits a chunk ([`CHUNK`] voxels
//! per axis).
//!
//! A coarse voxel holds the weighted mean of its block's values: each value of level 0 has a
//! weight (the caller's, or 1 for the plain mean), a NaN value has none, and the weight of a
//! coarse voxel is the sum of those of its block. The mean of a coarse voxel is so the weighted
//! mean over the voxels of level 0 in its block, whatever the levels between, and NaN where its
//! weight is 0. The sums run in `f64` over the block in a fixed order (z, then y, then x), so a
//! level is the same bit for bit on any number of threads.

use rayon::prelude::*;

/// The edge of a chunk of a level, in voxels.
pub const CHUNK: usize = 64;

/// The most voxels along an axis of a shard of a level: [`SHARD`] / [`CHUNK`] = 4 chunks
/// ([`shard_dims`]).
pub const SHARD: usize = 256;

/// The voxels along x, y and z of each level of an image of `dims` voxels: level 0 is `dims`,
/// each next one halves every axis rounding up, and the last is the first that fits a chunk.
pub fn level_dims(dims: [usize; 3]) -> Vec<[usize; 3]> {
    let mut levels = vec![dims];
    let mut d = dims;
    while d.iter().any(|&n| n > CHUNK) {
        d = d.map(|n| n.div_ceil(2));
        levels.push(d);
    }
    levels
}

/// The voxels along x, y and z of a shard of a level of `dims` voxels: [`SHARD`] (4 chunks) per
/// axis, or the whole chunks the level needs where fewer, so a shard never reaches far past its
/// level.
pub fn shard_dims(dims: [usize; 3]) -> [usize; 3] {
    dims.map(|n| SHARD.min(n.div_ceil(CHUNK) * CHUNK))
}

/// A coarse level: its values and their weights, a value per voxel in the order of
/// [`crate::Grid::index`] over the level's dims.
#[derive(Debug, Clone)]
pub(crate) struct Level {
    /// The voxels along x, y and z.
    pub dims: [usize; 3],
    /// The weighted mean of each voxel's block, NaN where its weight is 0.
    pub values: Vec<f64>,
    /// The weight of each voxel: the sum of those of its block.
    pub weights: Vec<f64>,
}

/// The level after the one of `dims` voxels whose voxel `n` has the value `value(n)` and the
/// weight `weight(n)` (0 for a voxel left out: a NaN value, or no weight), on the threads of the
/// rayon pool it is called in.
pub(crate) fn coarsen(
    dims: [usize; 3],
    value: impl Fn(usize) -> f64 + Sync,
    weight: impl Fn(usize) -> f64 + Sync,
) -> Level {
    let [nx, ny, nz] = dims;
    let coarse = dims.map(|n| n.div_ceil(2));
    let [cx, cy, _] = coarse;
    let len = coarse.iter().product();
    let mut values = vec![0.0; len];
    let mut weights = vec![0.0; len];
    (values.par_chunks_mut(cx))
        .zip(weights.par_chunks_mut(cx))
        .enumerate()
        .for_each(|(row, (values, weights))| {
            let (j, k) = (row % cy, row / cy);
            for i in 0..cx {
                let (mut sum, mut w) = (0.0, 0.0);
                for kk in 2 * k..(2 * k + 2).min(nz) {
                    for jj in 2 * j..(2 * j + 2).min(ny) {
                        for ii in 2 * i..(2 * i + 2).min(nx) {
                            let n = ii + nx * (jj + ny * kk);
                            let wn = weight(n);
                            if wn > 0.0 {
                                sum += wn * value(n);
                                w += wn;
                            }
                        }
                    }
                }
                values[i] = if w > 0.0 { sum / w } else { f64::NAN };
                weights[i] = w;
            }
        });
    Level {
        dims: coarse,
        values,
        weights,
    }
}

/// The smallest and the largest finite value of `values`, `None` where none is finite.
pub(crate) fn range(values: &[f32]) -> Option<[f32; 2]> {
    const BLOCK: usize = 1 << 16;
    (values.par_chunks(BLOCK))
        .map(|block| {
            // `-0.0` as `0.0`: `min` and `max` of the two may give either, by the order of the
            // blocks' reduction, which depends on the threads.
            (block.iter().filter(|v| v.is_finite()).map(|&v| v + 0.0))
                .fold(None, |r: Option<[f32; 2]>, v| {
                    Some(r.map_or([v, v], |[lo, hi]| [lo.min(v), hi.max(v)]))
                })
        })
        .reduce(
            || None,
            |a, b| match (a, b) {
                (Some([a0, a1]), Some([b0, b1])) => Some([a0.min(b0), a1.max(b1)]),
                (a, None) => a,
                (None, b) => b,
            },
        )
}
