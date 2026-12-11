//! Sums over the voxels of a grid that give the same bits on any partition of the grid into
//! slabs, on any number of threads, and on the CPU and the GPU alike.
//!
//! The grid is cut into fixed bricks of [`BRICK`]^3 voxels. A brick's sum has a fixed shape, that
//! of `kernels/reduce.cuh`: the voxels of the brick at the in-brick position
//! `q = x + 16 (y + 16 z)` go to [`LANES`] lanes, lane `j` adding the voxels `q = j, j + 32,
//! j + 64, ...` in ascending order, those inside the grid only, and the lanes are merged in the
//! order 0, 1, .., 31. The bricks' sums, in the order of their ids ([`brick_of`], x fastest),
//! are combined in a fixed tree ([`tree_combine`]). No step depends on how the voxels are split
//! over threads, slabs or devices, so the sum does not either.
//!
//! A list that is not cut by a partition (the nodes of the trees, which every card holds) is
//! summed in the same shape ([`list_sum`]): per chunk of [`CHUNK`] items, as many as a brick's
//! voxels, lane `j` adding the items `j, j + 32, ..` of the chunk, the lanes merged in order and
//! the chunks combined in the fixed tree.

use rayon::prelude::*;

use crate::partition;

/// The voxels of a brick along each axis: the partition's [`partition::ALIGN`], so that every
/// cut of a partition falls between bricks and each brick lies whole in one part.
pub const BRICK: usize = partition::ALIGN;

const _: () = assert!(BRICK == partition::ALIGN);

/// The lanes a brick's voxels are dealt to.
pub const LANES: usize = 32;

/// The voxels of a brick.
const BRICK_VOXELS: usize = BRICK * BRICK * BRICK;

/// The items of a chunk of a list ([`chunk_sum`]): as many as a brick's voxels, 4096.
pub const CHUNK: usize = BRICK_VOXELS;

/// A running sum of values that two sums can be merged into, in a fixed order.
pub trait Accumulator: Copy + Default + Send + Sync {
    /// `x` added.
    fn add(&mut self, x: f64);

    /// The sum `other` added. The result depends on the order of adds and merges only.
    fn merge(&mut self, other: Self);

    /// The sum.
    fn value(self) -> f64;
}

/// A plain sum: one rounding per addition.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Plain(pub f64);

impl Accumulator for Plain {
    fn add(&mut self, x: f64) {
        self.0 += x;
    }

    fn merge(&mut self, other: Self) {
        self.0 += other.0;
    }

    fn value(self) -> f64 {
        self.0
    }
}

/// A compensated (Neumaier) sum: the running sum and the rounding errors of its additions,
/// carried apart and added at the end.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Neumaier {
    /// The running sum.
    sum: f64,
    /// The rounding errors of the additions to `sum`.
    compensation: f64,
}

impl Neumaier {
    /// The sum of the running sum `sum` and the rounding errors `compensation` of its additions,
    /// as a device keeps them.
    pub fn from_parts(sum: f64, compensation: f64) -> Neumaier {
        Neumaier { sum, compensation }
    }

    /// The running sum and the rounding errors of its additions ([`Neumaier::from_parts`]).
    pub fn parts(self) -> (f64, f64) {
        (self.sum, self.compensation)
    }
}

impl Accumulator for Neumaier {
    fn add(&mut self, x: f64) {
        let t = self.sum + x;
        self.compensation += if self.sum.abs() >= x.abs() {
            (self.sum - t) + x
        } else {
            (x - t) + self.sum
        };
        self.sum = t;
    }

    /// The running sum of `other` added, then its compensation.
    fn merge(&mut self, other: Self) {
        self.add(other.sum);
        self.add(other.compensation);
    }

    fn value(self) -> f64 {
        self.sum + self.compensation
    }
}

/// The bricks along each axis of a grid of `dims` voxels, the last one cut short by the grid.
pub fn bricks(dims: [usize; 3]) -> [usize; 3] {
    dims.map(|n| n.div_ceil(BRICK))
}

/// The bricks of a grid of `dims` voxels: 0 for a grid with a dimension of 0.
pub fn brick_count(dims: [usize; 3]) -> usize {
    bricks(dims).iter().product()
}

/// The id of the brick holding voxel `ijk` of a grid of `dims` voxels, the bricks numbered x
/// fastest.
pub fn brick_of(dims: [usize; 3], ijk: [usize; 3]) -> u64 {
    let [bx, by, _] = bricks(dims);
    let [i, j, k] = ijk.map(|c| (c / BRICK) as u64);
    i + bx as u64 * (j + by as u64 * k)
}

/// The sum of brick `brick` of a grid of `dims` voxels in the shape of the module: `value` of a
/// voxel by its global index `i + nx (j + ny k)`, `None` adding nothing.
///
/// # Panics
///
/// When `brick` is not a brick of the grid: a grid with a dimension of 0 has none (its
/// [`grid_sum`] is `A::default()`).
pub fn brick_sum<A: Accumulator>(
    dims: [usize; 3],
    brick: u64,
    value: impl Fn(u64) -> Option<f64>,
) -> A {
    let at = brick_origin(dims, brick);
    let mut total = A::default();
    for lane in 0..LANES {
        let mut sum = A::default();
        for q in (lane..BRICK_VOXELS).step_by(LANES) {
            let ijk = [
                at[0] + q % BRICK,
                at[1] + q / BRICK % BRICK,
                at[2] + q / (BRICK * BRICK),
            ];
            if ijk[0] < dims[0] && ijk[1] < dims[1] && ijk[2] < dims[2] {
                let global = ijk[0] as u64
                    + dims[0] as u64 * (ijk[1] as u64 + dims[1] as u64 * ijk[2] as u64);
                if let Some(x) = value(global) {
                    sum.add(x);
                }
            }
        }
        total.merge(sum);
    }
    total
}

/// The global indices of the voxels of brick `brick` of a grid of `dims` voxels, those inside the
/// grid, in ascending in-brick position `x + BRICK (y + BRICK z)`: the order in which the device
/// numbers a brick's cells (`kernels/reduce.cuh`'s `brick_lane_sum_ranked`).
///
/// # Panics
///
/// When `brick` is not a brick of the grid.
pub fn brick_voxels(dims: [usize; 3], brick: u64) -> impl Iterator<Item = u64> {
    let at = brick_origin(dims, brick);
    let end = [0, 1, 2].map(|a| dims[a].min(at[a] + BRICK));
    (at[2]..end[2]).flat_map(move |k| {
        (at[1]..end[1]).flat_map(move |j| {
            (at[0]..end[0])
                .map(move |i| i as u64 + dims[0] as u64 * (j as u64 + dims[1] as u64 * k as u64))
        })
    })
}

/// The voxel at the lowest corner of brick `brick` of a grid of `dims` voxels.
///
/// # Panics
///
/// When `brick` is not a brick of the grid.
fn brick_origin(dims: [usize; 3], brick: u64) -> [usize; 3] {
    let [bx, by, bz] = bricks(dims);
    assert!(
        brick < (bx as u64) * (by as u64) * (bz as u64),
        "a brick of the grid"
    );
    [
        brick % bx as u64,
        (brick / bx as u64) % by as u64,
        brick / (bx as u64 * by as u64),
    ]
    .map(|c| c as usize * BRICK)
}

/// The partial sums combined in a fixed tree: aligned pairs `(0, 1), (2, 3), ..` merged level by
/// level, an odd last one carried up unchanged; `A::default()` for none.
///
/// Level `k` merges into each partial at a multiple of `2^(k + 1)` the one `2^k` after it, where
/// there is one: the pairs of the level before, in place (`kernels/reduce.cuh`'s
/// `block_tree_combine` alike).
pub fn tree_combine<A: Accumulator>(partials: &[A]) -> A {
    let mut values = partials.to_vec();
    let n = values.len();
    let mut stride = 1;
    while stride < n {
        for i in (0..n - stride).step_by(2 * stride) {
            let right = values[i + stride];
            values[i].merge(right);
        }
        stride *= 2;
    }
    values.first().copied().unwrap_or_default()
}

/// The sum over the voxels of a grid of `dims` voxels: every brick's sum on the threads of the
/// rayon pool, combined by [`tree_combine`] over the brick ids.
pub fn grid_sum<A: Accumulator>(dims: [usize; 3], value: impl Fn(u64) -> Option<f64> + Sync) -> A {
    let [bx, by, bz] = bricks(dims);
    let partials: Vec<A> = (0..(bx as u64 * by as u64 * bz as u64))
        .into_par_iter()
        .map(|brick| brick_sum(dims, brick, &value))
        .collect();
    tree_combine(&partials)
}

/// `N` sums over the voxels of a grid of `dims` voxels in one pass: each component the bits of
/// [`grid_sum`] of [`Plain`] of that component of `value` (each brick's lanes and the fixed tree
/// alike), `None` adding nothing to any.
pub fn grid_sums<const N: usize>(
    dims: [usize; 3],
    value: impl Fn(u64) -> Option<[f64; N]> + Sync,
) -> [f64; N] {
    let [bx, by, bz] = bricks(dims);
    let partials: Vec<[Plain; N]> = (0..(bx as u64 * by as u64 * bz as u64))
        .into_par_iter()
        .map(|brick| {
            let at = brick_origin(dims, brick);
            let mut total = [Plain::default(); N];
            for lane in 0..LANES {
                let mut sum = [Plain::default(); N];
                for q in (lane..BRICK_VOXELS).step_by(LANES) {
                    let ijk = [
                        at[0] + q % BRICK,
                        at[1] + q / BRICK % BRICK,
                        at[2] + q / (BRICK * BRICK),
                    ];
                    if ijk[0] < dims[0] && ijk[1] < dims[1] && ijk[2] < dims[2] {
                        let global = ijk[0] as u64
                            + dims[0] as u64 * (ijk[1] as u64 + dims[1] as u64 * ijk[2] as u64);
                        if let Some(x) = value(global) {
                            for (s, x) in sum.iter_mut().zip(x) {
                                s.add(x);
                            }
                        }
                    }
                }
                for (t, s) in total.iter_mut().zip(sum) {
                    t.merge(s);
                }
            }
            total
        })
        .collect();
    std::array::from_fn(|k| {
        let component: Vec<Plain> = partials.iter().map(|p| p[k]).collect();
        tree_combine(&component).value()
    })
}

/// The chunks of [`CHUNK`] items of a list of `len` items, the last one cut short.
pub fn chunks(len: usize) -> usize {
    len.div_ceil(CHUNK)
}

/// The sum of chunk `chunk` of a list of `len` items in the shape of a brick: `value` of each
/// item by its index, lane `j` of the [`LANES`] adding the chunk's items `j, j + 32, ..`
/// ascending (those in the list), the lanes merged in their order.
///
/// # Panics
///
/// When `chunk` is not a chunk of the list.
pub fn chunk_sum<A: Accumulator>(len: usize, chunk: usize, value: impl Fn(usize) -> f64) -> A {
    assert!(chunk < chunks(len), "a chunk of the list");
    let first = chunk * CHUNK;
    let end = len.min(first + CHUNK);
    let mut total = A::default();
    for lane in 0..LANES {
        let mut sum = A::default();
        for i in (first + lane..end).step_by(LANES) {
            sum.add(value(i));
        }
        total.merge(sum);
    }
    total
}

/// The sum over a list of `len` items: every chunk's sum ([`chunk_sum`]) on the threads of the
/// rayon pool, combined by [`tree_combine`] over the chunks in their order.
pub fn list_sum<A: Accumulator>(len: usize, value: impl Fn(usize) -> f64 + Sync) -> A {
    let partials: Vec<A> = (0..chunks(len))
        .into_par_iter()
        .map(|chunk| chunk_sum(len, chunk, &value))
        .collect();
    tree_combine(&partials)
}
