//! The CPU sweep cut into the parts of a partition ([`Transport::on_parts`]): one rank per card on
//! the host's exchange, each rank's blocks on it, equal to the sweep of the whole grid bit for bit
//! within the passes the crossings of its cuts allow.

mod common;

use common::box_with_bead_faces;
use common::reference::{Case, Perfused};
use common::sweep::{cut, results};
use common::transport::{field, plan_at};
use contracts::{Precision, VoxelOptions};
use rayon::ThreadPoolBuilder;
use voxel::partition::passes::{PassCount, count_crossings};
use voxel::partition::{Axis, Partition};
use voxel::perfusion::{self, PerfusionSolution};
use voxel::transport::{SweepOrder, Transport, TransportPlan};
use voxel::{Device, PerfusionProblem};

/// The steps each test takes, of [`DT`] each: the first 5 s, while the bolus enters.
const STEPS: usize = 20;

/// The step in s.
const DT: f64 = 0.25;

/// The threads of the sweeps' pool and of the pool each test runs on.
const THREADS: usize = 4;

/// `f` on a rayon pool of [`THREADS`] threads: the partitions' weights and orders are built on it.
fn on_pool<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    let pool = ThreadPoolBuilder::new()
        .num_threads(THREADS)
        .build()
        .unwrap();
    pool.install(f)
}

/// Set 10 in `mode` at 400 um with the bolus of [`Case::options`]: the problem, its perfusion and
/// the plan at [`DT`].
fn set_10_bolus(mode: &'static str) -> (PerfusionProblem, PerfusionSolution, TransportPlan) {
    let case = Case {
        mode,
        voxel_um: 400.0,
        bolus: true,
    };
    let Perfused {
        problem,
        flow,
        field,
        ..
    } = Perfused::new(&case);
    let plan = plan_at(&problem, &flow, &field, &case.options(), DT);
    (problem, flow, plan)
}

/// The partitions of the tests: along x 2 to 5 cards and 2 cards of 3 blocks, along y 3 cards
/// of 2 blocks, along z 2 and 3 cards (set 10 at 400 um has 50 voxels along z: at most 3 parts).
fn partitions(problem: &PerfusionProblem) -> Vec<Partition> {
    let mut all: Vec<Partition> = (2..=5).map(|n| cut(problem, Axis::X, n, 1)).collect();
    all.push(cut(problem, Axis::X, 2, 3));
    all.push(cut(problem, Axis::Y, 3, 2));
    all.push(cut(problem, Axis::Z, 2, 1));
    all.push(cut(problem, Axis::Z, 3, 1));
    all
}

/// The name of a partition in a message: its axis, cards and blocks.
fn named(partition: &Partition) -> String {
    format!(
        "{} cards of {} blocks along {}",
        partition.cards(),
        partition.blocks(),
        partition.axis().letter()
    )
}

/// `transport` after [`STEPS`] steps, one at a time, with the most passes of each step.
fn stepped(mut transport: Transport) -> (Transport, Vec<u32>) {
    let mut passes = Vec::with_capacity(STEPS);
    let mut before = 0;
    for k in 1..=STEPS {
        transport.advance(k as f64 * DT).unwrap();
        let stats = transport.passes();
        // One step since the last: its passes are the new most or not above it, and the mean
        // over the steps gives them exactly.
        let total = (stats.mean * k as f64).round() as u32;
        passes.push(total - before);
        before = total;
        assert!(stats.min >= 1 && stats.max >= passes[k - 1], "{stats:?}");
    }
    (transport, passes)
}

/// The results of `plan` on the whole grid after [`STEPS`] steps ([`results`]).
fn whole(plan: &TransportPlan) -> Vec<u64> {
    let (transport, passes) = stepped(Transport::new(plan.clone(), THREADS).unwrap());
    assert!(passes.iter().all(|&p| p == 1), "{passes:?}");
    results(&transport)
}

#[test]
fn the_partitioned_cpu_sweep_equals_the_whole_bit_for_bit() {
    on_pool(|| {
        for mode in ["beads", "trees"] {
            let (problem, _, plan) = set_10_bolus(mode);
            let reference = whole(&plan);
            let mut crossed = false;
            for partition in partitions(&problem) {
                let parted = Transport::on_parts(plan.clone(), &partition, THREADS).unwrap();
                let (parted, passes) = stepped(parted);
                assert!(
                    results(&parted) == reference,
                    "{mode}, {}: not the whole grid's bits",
                    named(&partition)
                );
                crossed |= passes.iter().any(|&p| p > 1);
            }
            assert!(crossed, "{mode}: some step took more than one pass");
        }
    });
}

#[test]
fn the_passes_never_exceed_the_count() {
    on_pool(|| {
        for mode in ["beads", "trees"] {
            let (problem, flow, plan) = set_10_bolus(mode);
            for partition in partitions(&problem) {
                let crossings = count_crossings(&problem, &flow, &partition).unwrap();
                let count = PassCount::of(&crossings).passes;
                let parted = Transport::on_parts(plan.clone(), &partition, THREADS).unwrap();
                let (_, passes) = stepped(parted);
                assert!(
                    passes.iter().all(|&p| (1..=count).contains(&p)),
                    "{mode}, {}: passes {passes:?} beyond 1..={count}",
                    named(&partition)
                );
            }
        }
    });
}

#[test]
fn a_part_without_tissue_takes_part_in_every_exchange() {
    on_pool(|| {
        let dims = [48, 4, 4];
        let mut problem = box_with_bead_faces(dims, 100.0, 0.0, 1.0);
        let mut tissue = problem.fractions.tissue.to_vec();
        for (v, t) in tissue.iter_mut().enumerate() {
            if problem.grid.ijk(v)[0] < 16 {
                *t = 0.0;
            }
        }
        problem.fractions.tissue = tissue.into();
        let device = Device::Cpu { threads: 1 };
        let flow = perfusion::solve(&problem, &device, Precision::Double, 1e-10).unwrap();
        let field = field(0.0, true, &["V_terminal"], 1.0);
        let plan = plan_at(&problem, &flow, &field, &VoxelOptions::default(), DT);
        let partition = cut(&problem, Axis::X, 3, 1);
        assert_eq!(partition.part_range(0), 0..16, "part 0 holds no tissue");
        let reference = whole(&plan);
        let parted = Transport::on_parts(plan, &partition, THREADS).unwrap();
        let (parted, passes) = stepped(parted);
        assert!(results(&parted) == reference, "not the whole grid's bits");
        assert!(
            passes.iter().any(|&p| p > 1),
            "the flows cross the cuts: {passes:?}"
        );
    });
}

#[test]
fn a_field_without_advection_takes_one_pass_and_equals_the_whole() {
    on_pool(|| {
        let case = Case {
            mode: "trees",
            voxel_um: 400.0,
            bolus: true,
        };
        let Perfused {
            problem,
            flow,
            mut field,
            ..
        } = Perfused::new(&case);
        field.advection = false;
        let plan = plan_at(&problem, &flow, &field, &case.options(), DT);
        let reference = whole(&plan);
        let partition = cut(&problem, Axis::X, 4, 1);
        let parted = Transport::on_parts(plan, &partition, THREADS).unwrap();
        let (parted, passes) = stepped(parted);
        assert!(passes.iter().all(|&p| p == 1), "{passes:?}");
        assert!(results(&parted) == reference, "not the whole grid's bits");
    });
}

#[test]
fn a_ball_across_a_cut_feeds_its_node_from_both_sides() {
    on_pool(|| {
        let (problem, flow, plan) = set_10_bolus("trees");
        let partition = cut(&problem, Axis::X, 3, 1);
        // A well whose links flowing into its node (q < 0) lie in two parts.
        let fed_across = (0..problem.wells.len()).any(|w| {
            let (voxels, flows) = flow.well_flows(&problem, w);
            let mut parts: Vec<usize> = (voxels.iter().zip(&flows))
                .filter(|&(_, &q)| q < 0.0)
                .map(|(&v, _)| partition.part_of(problem.grid.ijk(v as usize)))
                .collect();
            parts.sort_unstable();
            parts.dedup();
            parts.len() > 1
        });
        assert!(
            fed_across,
            "a ball across a cut feeds its node from both sides"
        );
        let reference = whole(&plan);
        let parted = Transport::on_parts(plan, &partition, THREADS).unwrap();
        let (parted, _) = stepped(parted);
        assert!(results(&parted) == reference, "not the whole grid's bits");
    });
}

#[test]
fn a_parts_order_from_the_pressures_is_that_of_the_plans_order() {
    on_pool(|| {
        let (problem, flow, plan) = set_10_bolus("trees");
        let partition = cut(&problem, Axis::Y, 3, 2);
        let mut cells = 0;
        for part in 0..partition.parts() {
            let of_part = SweepOrder::of_part(&plan, &flow, &partition, part).unwrap();
            let in_plan = voxel::testing::part_order_in_plan(&plan, &partition, part);
            assert_eq!(of_part.depth(), in_plan.depth(), "part {part}");
            assert_eq!(of_part.cells(), in_plan.cells(), "part {part}");
            cells += of_part.cells().len();
        }
        let nodes = plan.cells() - plan.tissue_cells();
        assert_eq!(
            cells,
            plan.tissue_cells() + partition.parts() * nodes,
            "each tissue cell in its part, every node in every part"
        );
    });
}
