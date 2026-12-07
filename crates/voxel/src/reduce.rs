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

use rayon::prelude::*;

/// The voxels of a brick along each axis.
pub const BRICK: usize = 16;

/// The lanes a brick's voxels are dealt to.
pub const LANES: usize = 32;

/// The voxels of a brick.
const BRICK_VOXELS: usize = BRICK * BRICK * BRICK;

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
    let [bx, by, bz] = bricks(dims);
    assert!(
        brick < (bx as u64) * (by as u64) * (bz as u64),
        "a brick of the grid"
    );
    let at = [
        brick % bx as u64,
        (brick / bx as u64) % by as u64,
        brick / (bx as u64 * by as u64),
    ]
    .map(|c| c as usize * BRICK);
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

/// The partial sums combined in a fixed tree: aligned pairs `(0, 1), (2, 3), ..` merged level by
/// level, an odd last one carried up unchanged; `A::default()` for none.
pub fn tree_combine<A: Accumulator>(partials: &[A]) -> A {
    let mut level = partials.to_vec();
    while level.len() > 1 {
        level = level
            .chunks(2)
            .map(|pair| {
                let mut left = pair[0];
                if let Some(&right) = pair.get(1) {
                    left.merge(right);
                }
                left
            })
            .collect();
    }
    level.first().copied().unwrap_or_default()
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
