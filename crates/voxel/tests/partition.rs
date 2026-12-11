//! The partition of the grid into slabs and blocks along one axis, cut at multiples of 16 voxels
//! and balancing the tissue, and the count of the passes a sweep cut by it needs: the crossings of
//! the cuts along the flow paths of the upwind graph.

mod common;

use common::box_with_bead_faces;
use common::transport::{on_one_thread, set_10_flow_at};
use contracts::{PERFUSION_RTOL, Precision};
use voxel::partition::passes::{Crossings, PassCount, count_crossings};
use voxel::partition::{ALIGN, Axis, Partition, layer_weights};
use voxel::perfusion::{self, PerfusionSolution};
use voxel::transport::{TransportPlan, Upwind};
use voxel::{PerfusionProblem, VoxelError};

/// The grid of set 10 at 400 um.
const DIMS: [usize; 3] = [250, 250, 50];

/// The uniform weights of the layers of `DIMS` along `axis`: the voxels of each layer.
fn uniform(axis: Axis) -> Vec<u64> {
    let a = axis.index();
    let layer: usize = (0..3).filter(|&d| d != a).map(|d| DIMS[d]).product();
    vec![layer as u64; DIMS[a]]
}

/// The weight of the layers `range` in `weights`.
fn weight_of(weights: &[u64], range: std::ops::Range<usize>) -> u64 {
    weights[range].iter().sum()
}

#[test]
fn cuts_sit_at_multiples_of_16_and_balance_the_tissue() {
    let weights = uniform(Axis::X);
    let partition = Partition::new(DIMS, Axis::X, 5, 1, &weights).unwrap();
    assert_eq!(partition.parts(), 5);
    let total: u64 = weights.iter().sum();
    let group = weights[0] * ALIGN as u64;
    let mut end = 0;
    for card in 0..5 {
        let slab = partition.slab(card);
        assert_eq!(slab.range.start, end, "slabs follow each other");
        end = slab.range.end;
        if card > 0 {
            assert_eq!(slab.range.start % 16, 0, "cut {}", slab.range.start);
        }
        let w = weight_of(&weights, slab.range.clone());
        assert!(
            (5 * w).abs_diff(total) <= 5 * group,
            "slab {card}: {w} against W / 5 = {}",
            total / 5
        );
    }
    assert_eq!(end, DIMS[0]);
}

#[test]
fn a_partition_with_more_parts_than_aligned_groups_is_refused_naming_the_axis() {
    let refused = Partition::new(DIMS, Axis::Z, 4, 1, &uniform(Axis::Z));
    let Err(error @ VoxelError::Partition { .. }) = refused else {
        panic!("4 slabs of 50 voxels along z: {refused:?}");
    };
    let message = error.to_string();
    for part in ["z", "50", "16"] {
        assert!(message.contains(part), "{part} in {message}");
    }
    assert!(Partition::new(DIMS, Axis::Z, 3, 1, &uniform(Axis::Z)).is_ok());
    // 18 parts of 15 groups of 16 voxels along x.
    let refused = Partition::new(DIMS, Axis::X, 3, 6, &uniform(Axis::X));
    assert!(
        matches!(refused, Err(VoxelError::Partition { .. })),
        "{refused:?}"
    );
}

#[test]
fn blocks_cut_each_slab_again_by_the_same_rule() {
    let weights = uniform(Axis::X);
    let partition = Partition::new(DIMS, Axis::X, 2, 3, &weights).unwrap();
    assert_eq!(
        (partition.cards(), partition.blocks(), partition.parts()),
        (2, 3, 6)
    );
    let mut end = 0;
    for p in 0..6 {
        let range = partition.part_range(p);
        assert_eq!(range.start, end, "parts follow each other");
        assert!(range.len() >= 16, "part {p}: {range:?}");
        if p > 0 {
            assert_eq!(range.start % 16, 0, "part {p}: {range:?}");
        }
        let slab = partition.slab(p / 3);
        assert!(
            slab.range.start <= range.start && range.end <= slab.range.end,
            "part {p} {range:?} in slab {:?}",
            slab.range
        );
        for x in range.clone() {
            assert_eq!(partition.part_of([x, 7, 3]), p, "layer {x}");
        }
        end = range.end;
    }
    assert_eq!(end, DIMS[0]);
    // Each slab is cut into its blocks as a grid of its layers alone would be.
    for card in 0..2 {
        let slab = partition.slab(card);
        let alone = Partition::new(
            [slab.range.len(), DIMS[1], DIMS[2]],
            Axis::X,
            3,
            1,
            &weights[slab.range.clone()],
        )
        .unwrap();
        for b in 0..3 {
            let r = alone.part_range(b);
            let start = slab.range.start;
            assert_eq!(
                partition.part_range(card * 3 + b),
                start + r.start..start + r.end
            );
        }
    }
}

#[test]
fn one_part_takes_one_pass() {
    let (problem, flow, _) = set_10_flow_at("trees", 1000.0);
    let partition = Partition::whole(problem.grid.dims);
    let crossings = on_one_thread(|| count_crossings(&problem, &flow, &partition)).unwrap();
    let count = PassCount::of(&crossings);
    assert_eq!(count.passes, 1);
    assert!(count.revisited.is_empty());
}

/// The crossings of `partition` by the test's own count over the upwind graph of `plan` in its
/// order ([`TransportPlan::upwind_flows`]): the rule of [`count_crossings`].
fn crossings_of_plan(
    problem: &PerfusionProblem,
    plan: &TransportPlan,
    partition: &Partition,
) -> Crossings {
    let tissue_cells = plan.tissue_cells();
    let parts = partition.parts();
    let mut part = vec![0usize; tissue_cells];
    for v in 0..problem.grid.len() {
        if let Some(c) = plan.cell_of_voxel(v) {
            part[c] = partition.part_of(problem.grid.ijk(v));
        }
    }
    let upwind = plan.upwind_flows();
    let mut tissue = vec![0u8; tissue_cells];
    let mut nodes = vec![0u8; (plan.cells() - tissue_cells) * parts];
    for &c in plan.order().cells() {
        let c = c as usize;
        let cells = upwind[c].iter().filter_map(|&(u, _)| match u {
            Upwind::Cell(u) => Some(u as usize),
            Upwind::Boundary(_) => None,
        });
        if c < tissue_cells {
            let q = part[c];
            tissue[c] = cells
                .map(|u| {
                    if u < tissue_cells {
                        tissue[u] + u8::from(part[u] != q)
                    } else {
                        nodes[(u - tissue_cells) * parts + q]
                    }
                })
                .max()
                .unwrap_or(0);
        } else {
            let n = c - tissue_cells;
            let ups: Vec<usize> = cells.collect();
            for q in 0..parts {
                nodes[n * parts + q] = (ups.iter())
                    .map(|&u| {
                        if u < tissue_cells {
                            tissue[u] + u8::from(part[u] != q)
                        } else {
                            nodes[(u - tissue_cells) * parts + q]
                        }
                    })
                    .max()
                    .unwrap_or(0);
            }
        }
    }
    Crossings { tissue, nodes }
}

#[test]
fn the_crossings_follow_the_plans_upwind_graph() {
    for mode in ["trees", "beads"] {
        let (problem, flow, field) = set_10_flow_at(mode, 1000.0);
        let options = Default::default();
        let plan = on_one_thread(|| TransportPlan::new(&problem, &flow, &field, &options)).unwrap();
        let weights = on_one_thread(|| layer_weights(&problem, Axis::X));
        let partition = Partition::new(problem.grid.dims, Axis::X, 3, 2, &weights).unwrap();
        let counted = on_one_thread(|| count_crossings(&problem, &flow, &partition)).unwrap();
        let expected = crossings_of_plan(&problem, &plan, &partition);
        assert_eq!(counted.tissue.len(), plan.tissue_cells(), "{mode}");
        assert_eq!(counted.nodes.len(), expected.nodes.len(), "{mode}");
        for (c, (a, b)) in counted.tissue.iter().zip(&expected.tissue).enumerate() {
            assert_eq!(a, b, "{mode}: tissue cell {c}");
        }
        for (i, (a, b)) in counted.nodes.iter().zip(&expected.nodes).enumerate() {
            let parts = partition.parts();
            assert_eq!(a, b, "{mode}: node {} on part {}", i / parts, i % parts);
        }
        let count = PassCount::of(&counted);
        assert!(count.passes > 1, "{mode}: the cuts cross the flow");
        assert_eq!(count.revisited.len(), count.passes as usize - 1, "{mode}");
    }
}

/// A box of 64 x 32 x 4 voxels of 100 um of tissue held at 1000 Pa on its last `x` and at 0 on
/// `x = 0`, with its faces across `y` and `z` closed: a flow along `-x` alone, through every
/// layer of `x`, and its perfusion.
fn flow_along_x() -> (PerfusionProblem, PerfusionSolution) {
    let mut problem = box_with_bead_faces([64, 32, 4], 100.0, 0.0, 1000.0);
    problem.face_g[1].fill(0.0);
    problem.face_g[2].fill(0.0);
    let device = voxel::Device::Cpu { threads: 1 };
    let flow = perfusion::solve(&problem, &device, Precision::Double, PERFUSION_RTOL).unwrap();
    (problem, flow)
}

#[test]
fn a_box_cut_three_times_along_its_flow_takes_four_passes() {
    let (problem, flow) = flow_along_x();
    let dims = problem.grid.dims;
    let weights = |axis| on_one_thread(|| layer_weights(&problem, axis));
    let along = Partition::new(dims, Axis::X, 4, 1, &weights(Axis::X)).unwrap();
    let count = PassCount::of(&on_one_thread(|| count_crossings(&problem, &flow, &along)).unwrap());
    assert_eq!(count.passes, 4);
    // The tissue cells downwind of one, two and three cuts: x = 1 to 47, 1 to 31 and 1 to 15.
    let layer = 32 * 4;
    assert_eq!(count.revisited, vec![47 * layer, 31 * layer, 15 * layer]);
    let across = Partition::new(dims, Axis::Y, 2, 1, &weights(Axis::Y)).unwrap();
    let count =
        PassCount::of(&on_one_thread(|| count_crossings(&problem, &flow, &across)).unwrap());
    assert_eq!(count.passes, 1);
    assert!(count.revisited.is_empty());
}

/// The grid of 20 um over the block of 100 x 100 x 20 mm: 2.5e10 voxels.
const BLOCK_20_UM: [usize; 3] = [5000, 5000, 1000];

#[test]
fn a_partition_of_2_5e10_voxels_cuts_by_its_weights() {
    // Synthetic weights along x: three times the tissue in the first half of the layers.
    let layer = (BLOCK_20_UM[1] * BLOCK_20_UM[2]) as u64;
    let weights: Vec<u64> = (0..BLOCK_20_UM[0])
        .map(|x| if x < 2500 { 3 * layer / 5 } else { layer / 5 })
        .collect();
    let partition = Partition::new(BLOCK_20_UM, Axis::X, 16, 1, &weights).unwrap();
    let total: u64 = weights.iter().sum();
    let group = 3 * layer / 5 * ALIGN as u64;
    let mut voxels = 0;
    for card in 0..16 {
        let slab = partition.slab(card);
        assert!(
            slab.voxels() <= u64::from(u32::MAX),
            "card {card}: {}",
            slab.voxels()
        );
        let w = weight_of(&weights, slab.range.clone());
        assert!(
            (16 * w).abs_diff(total) <= 16 * group,
            "slab {card}: {w} against W / 16 = {}",
            total / 16
        );
        voxels += slab.voxels();
    }
    assert_eq!(voxels, 25_000_000_000);
    // The dense half holds more slabs than the sparse one.
    assert!(
        partition.slab(7).range.end <= 2500,
        "{:?}",
        partition.slab(7)
    );

    // In the last slab, a voxel's position in the whole grid passes 32 bits, its position in the
    // slab does not.
    let last = partition.slab(15);
    let index = |[i, j, k]: [usize; 3]| (i + 5000 * (j + 5000 * k)) as u64;
    for ijk in [
        [4500, 2500, 500],
        [4999, 4999, 999],
        [last.range.start, 0, 0],
    ] {
        let global = index(ijk);
        let local = last.local(global).unwrap();
        let [i, j, k] = [ijk[0] - last.range.start, ijk[1], ijk[2]];
        assert_eq!(
            u64::from(local),
            (i + last.dims[0] * (j + 5000 * k)) as u64,
            "{ijk:?}"
        );
        assert_eq!(last.global(local), global, "{ijk:?}");
    }
    assert!(index([4500, 2500, 500]) > u64::from(u32::MAX));
    assert_eq!(
        u64::from(last.local(index([4999, 4999, 999])).unwrap()),
        last.voxels() - 1
    );
    // A voxel of another slab and a position past the grid are in none.
    assert_eq!(last.local(index([last.range.start - 1, 0, 0])), None);
    assert_eq!(last.local(25_000_000_000), None);
    assert_eq!(partition.slab(0).local(index([4999, 0, 0])), None);
}

#[test]
fn a_slab_past_32_bits_is_refused_naming_the_card() {
    // Five slabs of some 1000 layers of 5000 x 1000 voxels: some 5e9 voxels each.
    let weights = vec![5_000_000u64; BLOCK_20_UM[0]];
    let refused = Partition::new(BLOCK_20_UM, Axis::X, 5, 1, &weights);
    let Err(error @ VoxelError::Capacity { .. }) = refused else {
        panic!("five slabs of 2.5e10 voxels: {refused:?}");
    };
    // Card 0 takes 62 groups of 16 layers (the first of two cuts as close to a fifth), and its
    // halo a layer above them.
    let VoxelError::Capacity { count, limit, .. } = &error else {
        unreachable!()
    };
    assert_eq!((*count, *limit), (993 * 5_000_000, u64::from(u32::MAX)));
    let message = error.to_string();
    for part in ["card 0", "4965000000", "halo", "slab"] {
        assert!(message.contains(part), "{part} in {message}");
    }
}
