//! The sums over the voxels of a grid per fixed brick: the same bits on any partition.

use std::cell::{Cell, RefCell};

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

/// The voxel position of global index `global` in a grid of `dims`.
fn ijk_of(dims: [usize; 3], global: u64) -> [usize; 3] {
    let (nx, ny) = (dims[0] as u64, dims[1] as u64);
    [
        (global % nx) as usize,
        (global / nx % ny) as usize,
        (global / (nx * ny)) as usize,
    ]
}

/// The sum of the grid cut into slabs at the voxel positions `cuts` along `axis`: each slab
/// sums the bricks that begin inside it from a value function that knows only its own voxels
/// (`None` outside), and the partials are placed by brick id, each slot filled once. The slabs
/// are summed one after the other here, as the cards of a partitioned run each sum theirs.
fn slab_sum<A: Accumulator>(dims: [usize; 3], axis: usize, cuts: &[usize]) -> A {
    let [bx, by, bz] = bricks(dims);
    let mut partials: Vec<Option<A>> = vec![None; bx * by * bz];
    let mut edges = vec![0];
    edges.extend_from_slice(cuts);
    edges.push(dims[axis]);
    for slab in edges.windows(2) {
        let inside = |ijk: [usize; 3]| ijk[axis] >= slab[0] && ijk[axis] < slab[1];
        let slab_value = |global: u64| {
            inside(ijk_of(dims, global))
                .then(|| random_value(global))
                .flatten()
        };
        for k in 0..bz {
            for j in 0..by {
                for i in 0..bx {
                    let corner = [i * BRICK, j * BRICK, k * BRICK];
                    if inside(corner) {
                        let id = brick_of(dims, corner) as usize;
                        assert!(partials[id].is_none(), "brick {id} is in two slabs");
                        partials[id] = Some(brick_sum(dims, id as u64, slab_value));
                    }
                }
            }
        }
    }
    let partials: Vec<A> = partials
        .into_iter()
        .enumerate()
        .map(|(id, p)| p.unwrap_or_else(|| panic!("brick {id} is in no slab")))
        .collect();
    tree_combine(&partials)
}

#[test]
fn a_grid_sum_does_not_depend_on_slabs() {
    // Cuts at multiples of 16 put every brick whole into one slab: no brick is shared by two
    // slabs, so a slab's partial of its brick is the brick's sum and nothing is merged across a
    // cut (slab_sum asserts that each brick is in exactly one slab).
    let dims = [83, 47, 37];
    let plain = grid_sum::<Plain>(dims, random_value);
    let neumaier = grid_sum::<Neumaier>(dims, random_value);
    for axis in 0..3 {
        let bricks_along = dims[axis].div_ceil(BRICK);
        for slabs in 2..=5usize {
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
fn brick_ids_number_the_bricks_x_fastest() {
    let dims = [83, 47, 37];
    let [bx, by, bz] = bricks(dims);
    assert_eq!([bx, by, bz], [6, 3, 3]);
    for k in 0..bz {
        for j in 0..by {
            for i in 0..bx {
                let id = (i + bx * (j + by * k)) as u64;
                assert_eq!(brick_of(dims, [BRICK * i, BRICK * j, BRICK * k]), id);
                // The last voxel of the brick, cut short by the grid, is in it too.
                let last = [
                    (BRICK * (i + 1) - 1).min(dims[0] - 1),
                    (BRICK * (j + 1) - 1).min(dims[1] - 1),
                    (BRICK * (k + 1) - 1).min(dims[2] - 1),
                ];
                assert_eq!(brick_of(dims, last), id);
            }
        }
    }
}

#[test]
fn a_brick_sum_touches_exactly_the_voxels_of_its_brick() {
    let dims = [83, 47, 37];
    let [bx, by, bz] = bricks(dims);
    let touched = RefCell::new(Vec::new());
    for id in 0..(bx * by * bz) as u64 {
        touched.borrow_mut().clear();
        let _: Plain = brick_sum(dims, id, |global| {
            touched.borrow_mut().push(global);
            Some(1.0)
        });
        let mut got = touched.borrow().clone();
        for &g in &got {
            assert_eq!(
                brick_of(dims, ijk_of(dims, g)),
                id,
                "voxel {g} of brick {id}"
            );
        }
        // Each voxel of the brick inside the grid exactly once.
        let corner = [
            id as usize % bx,
            id as usize / bx % by,
            id as usize / (bx * by),
        ];
        let voxels: usize = (0..3)
            .map(|a| (dims[a] - corner[a] * BRICK).min(BRICK))
            .product();
        got.sort_unstable();
        got.dedup();
        assert_eq!(got.len(), voxels, "brick {id}");
        assert_eq!(touched.borrow().len(), voxels, "brick {id}");
    }
}

/// The sum of brick `brick` as the module's shape states it, written out: lane `j` adds the
/// in-brick positions `j, j + 32, ..` ascending that are inside the grid, the lanes merged 0 to
/// 31.
fn by_hand<A: Accumulator>(dims: [usize; 3], brick: u64, value: impl Fn(u64) -> Option<f64>) -> A {
    let [bx, by, _] = bricks(dims);
    let b = [
        brick as usize % bx,
        brick as usize / bx % by,
        brick as usize / (bx * by),
    ];
    let mut total = A::default();
    for lane in 0..LANES {
        let mut sum = A::default();
        let mut q = lane;
        while q < 4096 {
            let ijk = [
                b[0] * 16 + q % 16,
                b[1] * 16 + q / 16 % 16,
                b[2] * 16 + q / 256,
            ];
            if (0..3).all(|a| ijk[a] < dims[a]) {
                let global = ijk[0] as u64
                    + dims[0] as u64 * (ijk[1] as u64 + dims[1] as u64 * ijk[2] as u64);
                if let Some(x) = value(global) {
                    sum.add(x);
                }
            }
            q += LANES;
        }
        total.merge(sum);
    }
    total
}

#[test]
fn a_brick_sums_in_32_lanes_of_every_32nd_voxel() {
    // One full brick (the grid is the brick), and every brick of a grid with partial edge bricks
    // along all three axes (20 x 19 x 18 voxels), for the order-sensitive plain sum and the
    // compensated one.
    for dims in [[BRICK; 3], [20, 19, 18]] {
        let [bx, by, bz] = bricks(dims);
        for id in 0..(bx * by * bz) as u64 {
            let got: Plain = brick_sum(dims, id, random_value);
            let want: Plain = by_hand(dims, id, random_value);
            assert_eq!(
                got.0.to_bits(),
                want.0.to_bits(),
                "plain {dims:?} brick {id}"
            );
            let got: Neumaier = brick_sum(dims, id, random_value);
            let want: Neumaier = by_hand(dims, id, random_value);
            assert_eq!(got, want, "neumaier {dims:?} brick {id}");
        }
    }
}

/// `partials` combined level by level, written out: aligned pairs, an odd last one carried up.
fn reference_tree(partials: &[Plain]) -> Plain {
    let mut level = partials.to_vec();
    while level.len() > 1 {
        let mut next = Vec::new();
        let mut i = 0;
        while i + 1 < level.len() {
            next.push(Plain(level[i].0 + level[i + 1].0));
            i += 2;
        }
        if i < level.len() {
            next.push(level[i]);
        }
        level = next;
    }
    level.first().copied().unwrap_or_default()
}

#[test]
fn tree_combine_pairs_aligned_and_carries_an_odd_last_one_up() {
    assert_eq!(tree_combine::<Plain>(&[]), Plain::default());
    for n in 0..=300u64 {
        let values: Vec<Plain> = (0..n)
            .map(|i| Plain(random_value(1000 + i).unwrap_or(1e-3)))
            .collect();
        assert_eq!(
            tree_combine(&values).0.to_bits(),
            reference_tree(&values).0.to_bits(),
            "{n} values"
        );
    }
}

#[test]
fn grid_sum_of_ones_counts_the_voxels() {
    let dims = [83, 47, 37];
    let count = (83 * 47 * 37) as f64;
    assert_eq!(grid_sum::<Plain>(dims, |_| Some(1.0)).value(), count);
    assert_eq!(grid_sum::<Neumaier>(dims, |_| Some(1.0)).value(), count);
}

#[test]
fn brick_ids_and_voxel_indices_pass_32_bits() {
    // 2048^3 = 8.6e9 voxels: the last brick's voxels are all past u32::MAX. Nothing is
    // allocated per voxel: the sum visits the 4096 voxels of one brick.
    let dims = [2048; 3];
    let n = 2048u64;
    let bricks_along = 128u64;
    let last = bricks_along * bricks_along * bricks_along - 1;
    assert_eq!(brick_of(dims, [2047; 3]), last);
    assert_eq!(brick_of(dims, [2047, 0, 0]), bricks_along - 1);
    assert_eq!(
        brick_of(dims, [0, 0, 2047]),
        last - (bricks_along * bricks_along - 1)
    );
    let visited = Cell::new(0u64);
    let sum: Plain = brick_sum(dims, last, |global| {
        assert!(global > u32::MAX as u64, "voxel {global} fits 32 bits");
        visited.set(visited.get() + 1);
        Some(global as f64)
    });
    assert_eq!(visited.get(), 4096);
    let mut want = 0u64;
    for k in 2032..2048u64 {
        for j in 2032..2048u64 {
            for i in 2032..2048u64 {
                want += i + n * (j + n * k);
            }
        }
    }
    assert_eq!(sum.0, want as f64);
}

#[test]
fn an_empty_grid_has_no_bricks_and_sums_to_the_default() {
    for dims in [[0, 5, 5], [5, 0, 5], [5, 5, 0], [0, 0, 0]] {
        assert_eq!(bricks(dims).iter().product::<usize>(), 0);
        assert_eq!(grid_sum::<Plain>(dims, |_| Some(1.0)), Plain::default());
        assert_eq!(
            grid_sum::<Neumaier>(dims, |_| Some(1.0)),
            Neumaier::default()
        );
    }
}

#[test]
#[should_panic(expected = "a brick of the grid")]
fn a_brick_sum_of_a_brick_outside_the_grid_is_refused() {
    let _: Plain = brick_sum([5, 0, 5], 0, |_| Some(1.0));
}
