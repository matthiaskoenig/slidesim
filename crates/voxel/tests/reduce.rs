//! The sums over the voxels of a grid per fixed brick: the same bits on any partition.

use std::cell::{Cell, RefCell};

use rayon::ThreadPoolBuilder;
use voxel::partition::{Axis, Partition};
use voxel::reduce::{
    Accumulator, BRICK, CHUNK, LANES, Neumaier, Plain, brick_of, brick_sum, brick_voxels, bricks,
    chunk_sum, chunks, grid_sum, grid_sums, list_sum, tree_combine,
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

/// The sum of the grid cut by `partition`: each part (a block of a card's slab) sums the bricks
/// whose lowest corner lies inside it from a value function that knows only its own voxels
/// (`None` outside), and the partials are placed by brick id, each slot filled once. The parts
/// are summed one after the other here, as the cards of a partitioned run each sum theirs.
fn parted_sum<A: Accumulator>(partition: &Partition) -> A {
    let dims = partition.dims();
    let [bx, by, bz] = bricks(dims);
    let mut partials: Vec<Option<A>> = vec![None; bx * by * bz];
    for part in 0..partition.parts() {
        let inside = |ijk: [usize; 3]| partition.part_of(ijk) == part;
        let part_value = |global: u64| {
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
                        assert!(partials[id].is_none(), "brick {id} is in two parts");
                        partials[id] = Some(brick_sum(dims, id as u64, part_value));
                    }
                }
            }
        }
    }
    let partials: Vec<A> = partials
        .into_iter()
        .enumerate()
        .map(|(id, p)| p.unwrap_or_else(|| panic!("brick {id} is in no part")))
        .collect();
    tree_combine(&partials)
}

#[test]
fn a_grid_sum_does_not_depend_on_the_partition() {
    // The cuts of a partition sit at multiples of ALIGN = BRICK voxels, so every brick lies whole
    // in one part: a part's partial of its brick is the brick's sum and nothing is merged across
    // a cut (parted_sum asserts that each brick is in exactly one part). The grid has 5 groups of
    // 16 layers along x and 2 along y and z: 11 of the 18 partitions into 1 to 3 cards of 1 or 2
    // blocks are possible, the others refused.
    let dims = [83, 47, 37];
    let (plain, neumaier) = on_threads(1, || {
        (
            grid_sum::<Plain>(dims, random_value),
            grid_sum::<Neumaier>(dims, random_value),
        )
    });
    let mut partitions = 0;
    for axis in Axis::ALL {
        let weights = vec![1; dims[axis.index()]];
        for cards in 1..=3 {
            for blocks in 1..=2 {
                let Ok(partition) = Partition::new(dims, axis, cards, blocks, &weights) else {
                    assert!(cards * blocks > dims[axis.index()] / BRICK);
                    continue;
                };
                let what = format!("{} cards of {blocks} blocks along {}", cards, axis.letter());
                assert_eq!(
                    parted_sum::<Plain>(&partition).0.to_bits(),
                    plain.0.to_bits(),
                    "{what}"
                );
                assert_eq!(parted_sum::<Neumaier>(&partition), neumaier, "{what}");
                partitions += 1;
            }
        }
    }
    assert_eq!(partitions, 11);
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
fn brick_ids_pass_32_bits() {
    // The grid of 20 um over the block of 100 x 100 x 20 mm: 2.5e10 voxels.
    let dims = [5000, 5000, 1000];
    let [bx, by, bz] = bricks(dims);
    assert_eq!([bx, by, bz], [313, 313, 63]);
    let last = [4999, 4999, 999];
    let id = (4999 / BRICK) as u64
        + bx as u64 * ((4999 / BRICK) as u64 + by as u64 * (999 / BRICK) as u64);
    assert_eq!(brick_of(dims, last), id);
    assert_eq!(
        id,
        (bx * by * bz) as u64 - 1,
        "the last voxel is in the last brick"
    );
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

#[test]
fn a_bricks_voxels_are_those_of_its_sum_in_ascending_in_brick_position() {
    let dims = [83, 47, 37];
    let [bx, by, bz] = bricks(dims);
    let mut every = Vec::new();
    for id in 0..(bx * by * bz) as u64 {
        let voxels: Vec<u64> = brick_voxels(dims, id).collect();
        let summed = RefCell::new(Vec::new());
        let _: Plain = brick_sum(dims, id, |global| {
            summed.borrow_mut().push(global);
            Some(1.0)
        });
        let mut summed = summed.into_inner();
        summed.sort_unstable();
        let mut sorted = voxels.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, summed, "brick {id}");
        // Ascending in-brick position q = x + 16 (y + 16 z): z, then y, then x.
        let q = |g: u64| {
            let [i, j, k] = ijk_of(dims, g).map(|c| c % BRICK);
            i + BRICK * (j + BRICK * k)
        };
        assert!(voxels.windows(2).all(|w| q(w[0]) < q(w[1])), "brick {id}");
        every.extend(voxels);
    }
    every.sort_unstable();
    assert_eq!(every, (0..(83 * 47 * 37) as u64).collect::<Vec<_>>());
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
fn a_plain_tree_combine_adds_pairs_round_by_round_over_many_decades() {
    // Values over 17 decades, so that a different grouping rounds differently: the shape in
    // which a node sums its well links' terms over the rows of its ball (the transport's sweep),
    // on the CPU and on a device alike.
    let values: Vec<Plain> = (0..300u32)
        .map(|i| {
            let x = f64::from(i.wrapping_mul(2_654_435_761) % 1000) + 0.1;
            Plain(x * 10f64.powi((i % 17) as i32 - 8))
        })
        .collect();
    for n in 0..values.len() {
        let rows = &values[..n];
        assert_eq!(
            tree_combine(rows).0.to_bits(),
            reference_tree(rows).0.to_bits(),
            "{n} rows"
        );
    }
    let five = [1.0, 2.0, 3.0, 4.0, 5.0].map(Plain);
    assert_eq!(tree_combine(&five).0, ((1.0 + 2.0) + (3.0 + 4.0)) + 5.0);
}

/// The sum of chunk `chunk` of a list of `len` items as the module's shape states it, written
/// out: lane `j` adds the items `j, j + 32, ..` of the chunk ascending that are in the list, the
/// lanes merged 0 to 31.
fn chunk_by_hand<A: Accumulator>(len: usize, chunk: usize, value: impl Fn(usize) -> f64) -> A {
    let mut total = A::default();
    for lane in 0..LANES {
        let mut sum = A::default();
        let mut q = lane;
        while q < 4096 && chunk * 4096 + q < len {
            sum.add(value(chunk * 4096 + q));
            q += LANES;
        }
        total.merge(sum);
    }
    total
}

/// A value of list item `i` of mixed magnitudes and signs.
fn item_value(i: usize) -> f64 {
    random_value(i as u64).unwrap_or(-1e-5)
}

#[test]
fn a_chunk_sums_in_32_lanes_of_every_32nd_item() {
    assert_eq!(CHUNK, 4096);
    for len in [1, 31, 4096, 5000, 3 * 4096 + 77] {
        assert_eq!(chunks(len), len.div_ceil(4096), "{len} items");
        for chunk in 0..chunks(len) {
            let got: Plain = chunk_sum(len, chunk, item_value);
            let want: Plain = chunk_by_hand(len, chunk, item_value);
            assert_eq!(
                got.0.to_bits(),
                want.0.to_bits(),
                "plain {len} chunk {chunk}"
            );
            let got: Neumaier = chunk_sum(len, chunk, item_value);
            let want: Neumaier = chunk_by_hand(len, chunk, item_value);
            assert_eq!(got, want, "neumaier {len} chunk {chunk}");
        }
    }
}

#[test]
fn a_list_sum_is_the_tree_of_its_chunks() {
    for len in [0, 1, 4096, 5000, 9 * 4096 + 1] {
        let partials: Vec<Neumaier> = (0..chunks(len))
            .map(|chunk| chunk_sum(len, chunk, item_value))
            .collect();
        let got = on_threads(1, || list_sum::<Neumaier>(len, item_value));
        assert_eq!(got, tree_combine(&partials), "{len} items");
    }
    assert_eq!(
        on_threads(1, || list_sum::<Plain>(0, item_value)),
        Plain::default()
    );
}

#[test]
fn grid_sum_of_ones_counts_the_voxels() {
    let dims = [83, 47, 37];
    let count = (83 * 47 * 37) as f64;
    on_threads(1, || {
        assert_eq!(grid_sum::<Plain>(dims, |_| Some(1.0)).value(), count);
        assert_eq!(grid_sum::<Neumaier>(dims, |_| Some(1.0)).value(), count);
    });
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
        on_threads(1, || {
            assert_eq!(grid_sum::<Plain>(dims, |_| Some(1.0)), Plain::default());
            assert_eq!(
                grid_sum::<Neumaier>(dims, |_| Some(1.0)),
                Neumaier::default()
            );
        });
    }
}

#[test]
#[should_panic(expected = "a brick of the grid")]
fn a_brick_sum_of_a_brick_outside_the_grid_is_refused() {
    let _: Plain = brick_sum([5, 0, 5], 0, |_| Some(1.0));
}

#[test]
fn grid_sums_are_the_grid_sums_of_their_components_bit_for_bit() {
    // Three sums in one pass on grids that end inside a brick: each the bits of its own
    // `grid_sum` of plain sums, `None` adding to none.
    for dims in [[37, 21, 18], [16, 16, 16], [70, 3, 1]] {
        let value = |v: u64| random_value(v).map(|x| [x, x * x, -2.5 * x]);
        let sums = on_threads(1, || grid_sums::<3>(dims, value));
        for k in 0..3 {
            let one = on_threads(1, || {
                grid_sum::<Plain>(dims, |v| value(v).map(|x| x[k])).value()
            });
            assert_eq!(sums[k].to_bits(), one.to_bits(), "{dims:?}, sum {k}");
        }
    }
}
