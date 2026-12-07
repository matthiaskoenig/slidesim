//! The sums over the voxels of a grid per fixed brick: the same bits on any partition.

use rayon::ThreadPoolBuilder;
use voxel::reduce::{
    Accumulator, BRICK, LANES, Neumaier, Plain, brick_of, brick_sum, bricks, grid_sum, tree_combine,
};

/// `f` on a rayon pool of `threads` threads, so that a test takes the CPUs it states.
fn on_threads<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    pool.install(f)
}

/// A value of voxel `index` of mixed magnitudes and signs, `None` for one voxel in ten: a hash
/// of the index, so that it needs no state.
fn random_value(index: u64) -> Option<f64> {
    let mut h = index.wrapping_add(0x9e37_79b9_7f4a_7c15);
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;
    if h.is_multiple_of(10) {
        return None;
    }
    let unit = (h >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
    Some(unit * 10f64.powi((h % 7) as i32 - 3))
}

#[test]
fn a_grid_sum_is_the_same_on_one_and_eight_threads() {
    let dims = [83, 47, 37];
    let one = on_threads(1, || grid_sum::<Neumaier>(dims, random_value));
    let eight = on_threads(8, || grid_sum::<Neumaier>(dims, random_value));
    assert_eq!(one, eight);
    let one = on_threads(1, || grid_sum::<Plain>(dims, random_value));
    let eight = on_threads(8, || grid_sum::<Plain>(dims, random_value));
    assert_eq!(one.0.to_bits(), eight.0.to_bits());
}

/// The sum of the grid cut into `cuts` along `axis` (voxel positions, multiples of 16): each
/// slab's bricks summed apart and placed by brick id, then combined.
fn slab_sum<A: Accumulator>(dims: [usize; 3], axis: usize, cuts: &[usize]) -> A {
    let [bx, by, bz] = bricks(dims);
    let mut partials = vec![A::default(); bx * by * bz];
    let mut edges = vec![0];
    edges.extend_from_slice(cuts);
    edges.push(dims[axis]);
    for slab in edges.windows(2) {
        let (lo, hi) = (slab[0] / BRICK, slab[1].div_ceil(BRICK));
        for k in 0..bz {
            for j in 0..by {
                for i in 0..bx {
                    let c = [i, j, k][axis];
                    if c >= lo && c < hi {
                        let id = brick_of(dims, [i * BRICK, j * BRICK, k * BRICK]);
                        partials[id as usize] = brick_sum(dims, id, random_value);
                    }
                }
            }
        }
    }
    tree_combine(&partials)
}

#[test]
fn a_grid_sum_does_not_depend_on_slabs() {
    let dims = [83, 47, 37];
    let plain = grid_sum::<Plain>(dims, random_value);
    let neumaier = grid_sum::<Neumaier>(dims, random_value);
    for axis in 0..3 {
        let bricks_along = dims[axis].div_ceil(BRICK);
        for slabs in 2..=5usize {
            // Slabs of whole bricks, the cuts at multiples of 16 spread over the axis.
            let cuts: Vec<usize> = (1..slabs)
                .map(|s| (s * bricks_along / slabs).max(1) * BRICK)
                .collect();
            assert!(cuts.iter().all(|c| c % BRICK == 0 && *c < dims[axis]));
            assert_eq!(
                slab_sum::<Plain>(dims, axis, &cuts),
                plain,
                "axis {axis}, {slabs} slabs"
            );
            assert_eq!(
                slab_sum::<Neumaier>(dims, axis, &cuts),
                neumaier,
                "axis {axis}, {slabs} slabs"
            );
        }
    }
}

#[test]
fn a_brick_sums_in_32_lanes_of_every_32nd_voxel() {
    // One full brick: the grid is the brick.
    let dims = [BRICK; 3];
    let values: Vec<f64> = (0..BRICK * BRICK * BRICK)
        .map(|q| random_value(q as u64).unwrap_or(0.0))
        .collect();
    let value = |q: u64| Some(values[q as usize]);
    let mut by_hand = Neumaier::default();
    for lane in 0..LANES {
        let mut sum = Neumaier::default();
        let mut q = lane;
        while q < values.len() {
            sum.add(values[q]);
            q += LANES;
        }
        by_hand.merge(sum);
    }
    let got: Neumaier = brick_sum(dims, 0, value);
    assert_eq!(got, by_hand);
    assert_eq!(got.value().to_bits(), by_hand.value().to_bits());
}

#[test]
fn grid_sum_of_ones_counts_the_voxels() {
    let dims = [83, 47, 37];
    let count = (83 * 47 * 37) as f64;
    assert_eq!(grid_sum::<Plain>(dims, |_| Some(1.0)).value(), count);
    assert_eq!(grid_sum::<Neumaier>(dims, |_| Some(1.0)).value(), count);
}
