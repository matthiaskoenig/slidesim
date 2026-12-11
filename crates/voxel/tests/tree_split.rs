//! The trees swept apart from the tissue: the orders of the tissue alone, of each tree alone and
//! of the cells with runs of nodes, the crossings of a sweep with the trees apart, its emulated
//! passes, which settle on the one-chain bits, and the CPU's sweep with the trees apart and the
//! well links summed in passes before and after the tissue, equal to the links-first chain.

mod common;

use std::collections::HashSet;

use common::balls::{overlapping_wells, venous_ball_feeding_tissue};
use common::sweep::results;
use common::transport::{field, on_one_thread, plan_at, set_10_flow_at, set_10_recorded_flow_at};
use contracts::{FieldSpec, Precision, VoxelSweepOrder};
use rayon::ThreadPoolBuilder;
use vessels::TreeId;
use voxel::partition::emulate::{PartedSweep, PassScratch};
use voxel::partition::passes::{Crossings, FlowOrder, PassCount, count_crossings};
use voxel::partition::{Axis, Partition, layer_weights, swept_before};
use voxel::perfusion::{self, PerfusionSolution};
use voxel::testing::transport_in_one_chain;
use voxel::transport::{SweepOrder, Transport, TransportPlan, Upwind, chain_model};
use voxel::{Device, PerfusionProblem};

/// The study's step in s.
const DT: f64 = 0.25;

/// Set 10 with trees at 1000 um: the problem, its perfusion and the plan of the study's field.
fn set_10_trees_1000() -> (PerfusionProblem, PerfusionSolution, TransportPlan) {
    let (problem, flow, field) = set_10_flow_at("trees", 1000.0);
    let options = Default::default();
    let plan = on_one_thread(|| TransportPlan::new(&problem, &flow, &field, &options)).unwrap();
    (problem, flow, plan)
}

/// The cells upwind of each cell of `plan` ([`TransportPlan::upwind_flows`], on one thread), the
/// boundaries left out.
fn upwind_cells(plan: &TransportPlan) -> Vec<Vec<usize>> {
    (on_one_thread(|| plan.upwind_flows()).into_iter())
        .map(|ups| {
            (ups.into_iter())
                .filter_map(|(u, _)| match u {
                    Upwind::Cell(u) => Some(u as usize),
                    Upwind::Boundary(_) => None,
                })
                .collect()
        })
        .collect()
}

/// The cells of the wavefronts of `order`, each once, as a set, and their count.
fn cells_of(order: &SweepOrder) -> (HashSet<usize>, usize) {
    let cells: Vec<usize> = order.cells().iter().map(|&c| c as usize).collect();
    let count = cells.len();
    (cells.into_iter().collect(), count)
}

#[test]
fn the_tissue_order_has_no_node() {
    let (_, flow, plan) = set_10_trees_1000();
    let tissue = on_one_thread(|| SweepOrder::of_tissue(&plan, &flow)).unwrap();
    let (cells, count) = cells_of(&tissue);
    assert_eq!(count, plan.tissue_cells(), "every tissue cell once");
    assert_eq!(cells, (0..plan.tissue_cells()).collect::<HashSet<_>>());
    assert!(tissue.depth() <= plan.order().depth());
    assert!(tissue.depth() > 1, "the tissue's flow has a depth");
    // Each tissue cell's depth is the longest path through upwind tissue cells.
    let upwind = upwind_cells(&plan);
    for (c, ups) in upwind.iter().enumerate().take(plan.tissue_cells()) {
        let expected = (ups.iter())
            .filter(|&&u| u < plan.tissue_cells())
            .map(|&u| tissue.depth_of(u) + 1)
            .max()
            .unwrap_or(0);
        assert_eq!(tissue.depth_of(c), expected, "tissue cell {c}");
    }
}

#[test]
fn each_tree_order_holds_its_nodes() {
    let (problem, flow, plan) = set_10_trees_1000();
    let tissue_cells = plan.tissue_cells();
    let upwind = upwind_cells(&plan);
    let mut all = HashSet::new();
    let mut total = 0;
    for tree in [TreeId::A, TreeId::P, TreeId::V] {
        let order = on_one_thread(|| SweepOrder::of_tree(&plan, &flow, tree)).unwrap();
        let (cells, count) = cells_of(&order);
        assert!(count > 0, "{tree:?}: nodes");
        for &c in &cells {
            assert!(c >= tissue_cells, "{tree:?}: a tissue cell");
            let n = c - tissue_cells;
            assert_eq!(problem.graph.nodes[n].tree, tree, "node {n}");
            assert_eq!(plan.node_tree(n), tree, "node {n}");
            // Its depth is the longest path through upwind nodes of its tree.
            let expected = (upwind[c].iter())
                .filter(|&&u| u >= tissue_cells && plan.node_tree(u - tissue_cells) == tree)
                .map(|&u| order.depth_of(u) + 1)
                .max()
                .unwrap_or(0);
            assert_eq!(order.depth_of(c), expected, "{tree:?}: node {n}");
        }
        total += count;
        all.extend(cells);
    }
    let nodes = plan.cells() - tissue_cells;
    assert_eq!(total, nodes, "the trees' orders are disjoint");
    assert_eq!(all, (tissue_cells..plan.cells()).collect::<HashSet<_>>());
}

/// The crossings of `partition` with the trees apart by the test's own count over the upwind
/// graph of `plan` in its order, the rule of [`count_crossings`].
fn crossings_apart(
    problem: &PerfusionProblem,
    plan: &TransportPlan,
    partition: &Partition,
) -> Crossings {
    let tissue_cells = plan.tissue_cells();
    let mut part = vec![0usize; tissue_cells];
    for v in 0..problem.grid.len() {
        if let Some(c) = plan.cell_of_voxel(v) {
            part[c] = partition.part_of(problem.grid.ijk(v));
        }
    }
    let before = |c: usize| swept_before(problem.graph.nodes[c - tissue_cells].tree);
    let upwind = upwind_cells(plan);
    // The crossings of each cell, the tissue cells then the nodes.
    let mut x = vec![0u8; plan.cells()];
    for &c in plan.order().cells() {
        let c = c as usize;
        let ups = upwind[c].iter().map(|&u| {
            match (c < tissue_cells, u < tissue_cells) {
                // Tissue from tissue: across the cut of the parts.
                (true, true) => x[u] + u8::from(part[u] != part[c]),
                // Tissue from a node: an A or P node swept before it, a V node after it.
                (true, false) => x[u] + u8::from(!before(u)),
                // A node from a ball voxel: an A or P node before the tissue, a V node after.
                (false, true) => x[u] + u8::from(before(c)),
                // A node from a node of its tree.
                (false, false) => x[u],
            }
        });
        x[c] = ups.max().unwrap_or(0);
    }
    Crossings {
        nodes: x.split_off(tissue_cells),
        tissue: x,
    }
}

#[test]
fn the_crossings_with_the_trees_apart_follow_the_rule() {
    let (problem, flow, plan) = set_10_trees_1000();
    let dims = problem.grid.dims;
    let weights = on_one_thread(|| layer_weights(&problem, Axis::X));
    let cut = Partition::new(dims, Axis::X, 3, 1, &weights).unwrap();
    for partition in [Partition::whole(dims).trees_apart(), cut.trees_apart()] {
        let name = format!("{} parts", partition.parts());
        assert!(partition.has_trees_apart());
        let counted = on_one_thread(|| count_crossings(&problem, &flow, &partition)).unwrap();
        let expected = crossings_apart(&problem, &plan, &partition);
        assert_eq!(counted.tissue.len(), plan.tissue_cells(), "{name}");
        assert_eq!(
            counted.nodes.len(),
            plan.cells() - plan.tissue_cells(),
            "{name}"
        );
        for (c, (a, b)) in counted.tissue.iter().zip(&expected.tissue).enumerate() {
            assert_eq!(a, b, "{name}: tissue cell {c}");
        }
        for (n, (a, b)) in counted.nodes.iter().zip(&expected.nodes).enumerate() {
            assert_eq!(a, b, "{name}: node {n}");
        }
        let count = PassCount::of(&counted);
        assert_eq!(count.revisited.len(), count.passes as usize - 1, "{name}");
        // No ball voxel of set 10 drains into an A or P node and no V node feeds the tissue
        // (the venous ball's test builds one): the one-card split takes one pass, the slabs
        // more.
        let least = if partition.parts() == 1 { 1 } else { 2 };
        assert!(count.passes >= least, "{name}: {} passes", count.passes);
    }
    // The trees in the chain take one pass on one card.
    let chain = on_one_thread(|| count_crossings(&problem, &flow, &Partition::whole(dims)));
    assert_eq!(PassCount::of(&chain.unwrap()).passes, 1);
}

/// The emulated sweeps of `plan` on the whole grid of `dims` voxels in the chain and cut by each
/// of `partitions` (the trees apart), in `precision` over `steps` steps of [`DT`] from the
/// start: every step's values and amounts cut are the chain's bits, and its passes counted
/// where the values differ are those of the full passes. The most passes of a step of each
/// partition.
fn apart_equals_the_chain(
    plan: &TransportPlan,
    dims: [usize; 3],
    partitions: &[Partition],
    precision: Precision,
    steps: usize,
) -> Vec<u32> {
    let whole_partition = Partition::whole(dims);
    let whole = PartedSweep::new(plan, &whole_partition, precision).unwrap();
    let sweeps: Vec<PartedSweep> = (partitions.iter())
        .map(|p| PartedSweep::new(plan, p, precision).unwrap())
        .collect();
    let slots = sweeps.iter().map(PartedSweep::slots).max().unwrap();
    let mut scratch = PassScratch::new(slots, plan.order().depth());
    let mut state = whole.initial();
    let mut most = vec![0u32; sweeps.len()];
    for k in 0..steps {
        let t = k as f64 * DT;
        let (next, one) = whole.step(&state, t, DT).unwrap();
        assert_eq!(one.passes, 1, "{precision:?}: the chain, step {k}");
        for (i, sweep) in sweeps.iter().enumerate() {
            let (apart, full) = sweep.step(&state, t, DT).unwrap();
            assert!(
                apart.same_bits(&next),
                "{precision:?}: partition {i}, step {k}: not the chain's bits"
            );
            let counted = sweep.passes(&mut scratch, &state, &next, t, DT).unwrap();
            assert_eq!(counted, full, "{precision:?}: partition {i}, step {k}");
            most[i] = most[i].max(full.passes);
        }
        state = next;
    }
    most
}

#[test]
fn a_venous_ball_feeding_tissue_puts_the_v_tree_in_the_passes() {
    let problem = venous_ball_feeding_tissue();
    let flow = perfusion::solve(
        &problem,
        &Device::Cpu { threads: 1 },
        Precision::Double,
        1e-10,
    )
    .unwrap();
    let field = field(0.0, true, &["A_root"], 1.0);
    let plan = plan_at(&problem, &flow, &field, &Default::default(), DT);
    let tissue_cells = plan.tissue_cells();
    // A V node feeds a tissue cell of its ball.
    let upwind = upwind_cells(&plan);
    let fed = (0..tissue_cells).any(|c| {
        (upwind[c].iter())
            .any(|&u| u >= tissue_cells && plan.node_tree(u - tissue_cells) == TreeId::V)
    });
    assert!(fed, "a venous node feeds the tissue");
    let links = on_one_thread(|| FlowOrder::new(&problem, &flow).map(|o| o.tree_links())).unwrap();
    assert!(
        links.from_draining_nodes > 0 && links.draining_nodes_feeding > 0,
        "{links:?}"
    );
    assert_eq!(links.into_inflow_nodes, 0, "{links:?}");
    let partition = Partition::whole(problem.grid.dims).trees_apart();
    let crossings = on_one_thread(|| count_crossings(&problem, &flow, &partition)).unwrap();
    let count = PassCount::of(&crossings);
    assert!(count.passes >= 2, "{} passes", count.passes);
    let expected = crossings_apart(&problem, &plan, &partition);
    assert_eq!(crossings, expected);
    for precision in [Precision::Double, Precision::Single] {
        let dims = problem.grid.dims;
        let parts = [partition.clone()];
        let most = on_one_thread(|| apart_equals_the_chain(&plan, dims, &parts, precision, 12));
        assert!(
            2 <= most[0] && most[0] <= count.passes,
            "{precision:?}: {most:?} passes, {} counted",
            count.passes
        );
    }
}

#[test]
fn a_ball_draining_into_an_inflow_node_puts_the_a_and_p_trees_in_the_passes() {
    // The perfusion of the frozen references: a terminal of an inflow tree drains the tissue.
    let (problem, flow, field) = set_10_recorded_flow_at("trees", 1000.0);
    let plan = plan_at(&problem, &flow, &field, &Default::default(), DT);
    let links = on_one_thread(|| FlowOrder::new(&problem, &flow).map(|o| o.tree_links())).unwrap();
    assert!(
        links.into_inflow_nodes > 0 && links.inflow_nodes_drained > 0,
        "{links:?}"
    );
    let partition = Partition::whole(problem.grid.dims).trees_apart();
    let crossings = on_one_thread(|| count_crossings(&problem, &flow, &partition)).unwrap();
    assert_eq!(crossings, crossings_apart(&problem, &plan, &partition));
    let count = PassCount::of(&crossings);
    assert!(count.passes >= 2, "{} passes", count.passes);
    for precision in [Precision::Double, Precision::Single] {
        let dims = problem.grid.dims;
        let parts = [partition.clone()];
        let most = on_one_thread(|| apart_equals_the_chain(&plan, dims, &parts, precision, 12));
        assert!(
            2 <= most[0] && most[0] <= count.passes,
            "{precision:?}: {most:?} passes, {} counted",
            count.passes
        );
    }
}

/// Every cell of `order` (of `plan`'s cells with runs of nodes) once, each after its upwind
/// cells: in an earlier wavefront or earlier in its run; the depth no more than the plan's. The
/// longest run.
fn runs_keep_every_upwind_before_its_cell(plan: &TransportPlan, order: &SweepOrder) -> usize {
    let tissue_cells = plan.tissue_cells();
    let (cells, count) = cells_of(order);
    assert_eq!(count, plan.cells(), "every cell once");
    assert_eq!(cells.len(), plan.cells());
    assert!(order.depth() <= plan.order().depth());
    // The run of each node and its place in it.
    let mut run_of = vec![None; plan.cells()];
    let mut in_runs = 0;
    for (r, run) in order.node_runs().iter().enumerate() {
        let d = order.depth_of(order.cells()[run.start] as usize);
        for (i, &c) in order.cells()[run.clone()].iter().enumerate() {
            let c = c as usize;
            assert!(c >= tissue_cells, "a tissue cell in a run");
            assert_eq!(order.depth_of(c), d, "a run within one wavefront");
            run_of[c] = Some((r, i));
            in_runs += 1;
        }
    }
    assert_eq!(
        in_runs,
        plan.cells() - tissue_cells,
        "every node in one run"
    );
    assert!(
        order.node_runs().iter().any(|r| r.len() > 1),
        "some node continues a run"
    );
    let upwind = upwind_cells(plan);
    for c in 0..plan.cells() {
        for &u in &upwind[c] {
            let earlier_front = order.depth_of(u) < order.depth_of(c);
            let earlier_in_run = match (run_of[u], run_of[c]) {
                (Some((ru, iu)), Some((rc, ic))) => ru == rc && iu < ic,
                _ => false,
            };
            assert!(
                earlier_front || earlier_in_run,
                "cell {u} upwind of {c}: depths {} and {}, runs {:?} and {:?}",
                order.depth_of(u),
                order.depth_of(c),
                run_of[u],
                run_of[c]
            );
        }
    }
    // The longest run of each wavefront.
    let longest = order.longest_runs();
    assert_eq!(longest.len(), order.depth());
    let most = order.node_runs().iter().map(|r| r.len()).max().unwrap();
    assert_eq!(longest.iter().copied().max(), Some(most));
    most
}

#[test]
fn node_runs_keep_every_upwind_before_its_cell() {
    let (_, flow, plan) = set_10_trees_1000();
    let runs = on_one_thread(|| SweepOrder::with_node_runs(&plan, &flow)).unwrap();
    let longest = runs_keep_every_upwind_before_its_cell(&plan, &runs);
    // Along the chains alone a run stops at a branching: shorter runs, the depth no less.
    let chains = on_one_thread(|| SweepOrder::with_node_chains(&plan, &flow)).unwrap();
    let longest_chain = runs_keep_every_upwind_before_its_cell(&plan, &chains);
    assert!(
        longest_chain < longest,
        "{longest_chain} and {longest} nodes"
    );
    assert!(runs.depth() <= chains.depth());
}

/// Set 10 with trees at 400 um cut by `partition` with the trees apart, emulated in double and
/// single over `steps` steps against the chain: the most passes of a step, within the count of
/// the crossings, and at least `least`.
fn set_10_apart_equals_the_chain(
    partition: impl Fn(&PerfusionProblem) -> Partition + Sync,
    steps: usize,
    least: u32,
) {
    let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let (problem, flow, field) = set_10_flow_at("trees", 400.0);
    let plan = plan_at(&problem, &flow, &field, &Default::default(), DT);
    let dims = problem.grid.dims;
    let partitions = [pool.install(|| partition(&problem)).trees_apart()];
    let counted = pool.install(|| count_crossings(&problem, &flow, &partitions[0]));
    let count = PassCount::of(&counted.unwrap());
    for precision in [Precision::Double, Precision::Single] {
        let most =
            pool.install(|| apart_equals_the_chain(&plan, dims, &partitions, precision, steps));
        assert!(
            least <= most[0] && most[0] <= count.passes,
            "{precision:?}: {most:?} passes, {} counted",
            count.passes
        );
    }
}

#[test]
fn the_emulated_trees_apart_step_equals_the_chain_bit_for_bit() {
    set_10_apart_equals_the_chain(|problem| Partition::whole(problem.grid.dims), 20, 1);
}

#[test]
fn the_emulated_trees_apart_on_three_slabs_equals_the_chain_bit_for_bit() {
    let cut = |problem: &PerfusionProblem| {
        let weights = layer_weights(problem, Axis::X);
        Partition::new(problem.grid.dims, Axis::X, 3, 1, &weights).unwrap()
    };
    set_10_apart_equals_the_chain(cut, 6, 2);
}

#[test]
fn a_parts_order_with_every_node_refuses_the_trees_apart() {
    let (problem, flow, field) = set_10_flow_at("trees", 1000.0);
    let plan = plan_at(&problem, &flow, &field, &Default::default(), DT);
    let apart = Partition::whole(problem.grid.dims).trees_apart();
    let message = (on_one_thread(|| SweepOrder::of_part(&plan, &flow, &apart, 0)))
        .unwrap_err()
        .to_string();
    assert!(message.contains("trees apart"), "{message}");
}

#[test]
fn the_order_apart_takes_each_phase_in_its_own_order() {
    // The inflow trees' nodes in their own orders, the tissue in its own after them, the
    // draining tree's nodes in its own after the tissue.
    let (_, flow, plan) = set_10_trees_1000();
    let apart = plan
        .trees_apart()
        .expect("set 10 trees at 1000 um takes the trees apart");
    let order = apart.order();
    let (cells, count) = cells_of(order);
    assert_eq!(
        (cells.len(), count),
        (plan.cells(), plan.cells()),
        "every cell once"
    );
    let tissue = on_one_thread(|| SweepOrder::of_tissue(&plan, &flow)).unwrap();
    let trees = [TreeId::A, TreeId::P, TreeId::V]
        .map(|tree| on_one_thread(|| SweepOrder::of_tree(&plan, &flow, tree)).unwrap());
    let (inflow, middle, draining) = (
        apart.inflow_fronts(),
        apart.tissue_fronts(),
        apart.draining_fronts(),
    );
    assert_eq!(inflow.len(), trees[0].depth().max(trees[1].depth()));
    assert_eq!(middle.len(), tissue.depth());
    assert_eq!(draining.len(), trees[2].depth());
    assert_eq!(order.depth(), inflow.len() + middle.len() + draining.len());
    let tissue_cells = plan.tissue_cells();
    for c in 0..plan.cells() {
        let expected = if c < tissue_cells {
            middle.start as u32 + tissue.depth_of(c)
        } else {
            match plan.node_tree(c - tissue_cells) {
                TreeId::A => trees[0].depth_of(c),
                TreeId::P => trees[1].depth_of(c),
                _ => draining.start as u32 + trees[2].depth_of(c),
            }
        };
        assert_eq!(order.depth_of(c), expected, "cell {c}");
    }
}

/// The transports of `plan` on the CPU on 4 threads with the trees apart ([`Transport::new`])
/// and in the one chain, `steps` steps of [`DT`]: after each the same bits of the state, the
/// amounts, the boundary's totals and the compensation; the transport of `plan` itself.
fn the_cpu_apart_equals_the_chain(what: &str, plan: &TransportPlan, steps: usize) -> Transport {
    let mut apart = Transport::new(plan.clone(), 4).unwrap();
    let mut chain = transport_in_one_chain(plan.clone(), 4).unwrap();
    assert_eq!(chain.sweep_order(), VoxelSweepOrder::Chain, "{what}");
    for k in 1..=steps {
        let t = k as f64 * DT;
        apart.advance(t).unwrap();
        chain.advance(t).unwrap();
        assert!(
            results(&apart) == results(&chain),
            "{what}, step {k}: not the chain's bits"
        );
    }
    apart
}

/// The emulated sweeps of `plan` on the whole grid of `dims` voxels with the trees apart (the
/// links in passes before and after the tissue) and in the chain, in `precision`, `steps` steps
/// of [`DT`]: after each the same bits, in one pass.
fn the_emulated_apart_equals_the_chain(
    what: &str,
    plan: &TransportPlan,
    dims: [usize; 3],
    precision: Precision,
    steps: usize,
) {
    let whole = Partition::whole(dims);
    let chain = PartedSweep::new(plan, &whole, precision).unwrap();
    let apart = PartedSweep::new(plan, &whole.clone().trees_apart(), precision).unwrap();
    let mut state = chain.initial();
    for k in 0..steps {
        let t = k as f64 * DT;
        let (next, _) = chain.step(&state, t, DT).unwrap();
        let (passes_apart, passes) = apart.step(&state, t, DT).unwrap();
        assert!(
            passes_apart.same_bits(&next),
            "{what}, {precision:?}, step {k}: not the chain's bits"
        );
        assert_eq!(passes.passes, 1, "{what}, {precision:?}, step {k}");
        state = next;
    }
    assert!(state.u.iter().any(|&u| u > 0.0), "{what}: the field moved");
}

#[test]
fn the_trees_apart_with_the_links_in_passes_equal_the_links_first_chain_bit_for_bit() {
    let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    for mode in ["trees", "beads"] {
        let (problem, flow, field) = set_10_flow_at(mode, 400.0);
        let plan = plan_at(&problem, &flow, &field, &Default::default(), DT);
        assert!(plan.trees_apart().is_some(), "{mode}: the trees apart");
        let what = format!("set 10 {mode} at 400 um");
        let apart = the_cpu_apart_equals_the_chain(&what, &plan, 20);
        assert_eq!(apart.sweep_order(), VoxelSweepOrder::TreesApart, "{what}");
        let depth = plan.trees_apart().unwrap().order().depth();
        assert_eq!(apart.depth(), depth, "{what}: the wavefronts apart");
        assert!(apart.state().unwrap().iter().any(|&u| u > 0.0), "{what}");
        for precision in [Precision::Double, Precision::Single] {
            let dims = problem.grid.dims;
            pool.install(|| the_emulated_apart_equals_the_chain(&what, &plan, dims, precision, 20));
        }
    }
}

#[test]
fn a_plan_without_trees_runs_as_before() {
    // Beads: no node, the order apart is the tissue's, the plan's own.
    let (problem, flow, beads) = set_10_flow_at("beads", 1000.0);
    let plan = plan_at(&problem, &flow, &beads, &Default::default(), DT);
    let apart = plan.trees_apart().expect("beads take the trees apart");
    assert_eq!(plan.cells(), plan.tissue_cells(), "no node");
    assert!(apart.inflow_fronts().is_empty() && apart.draining_fronts().is_empty());
    assert_eq!(
        apart.order().cells(),
        plan.order().cells(),
        "the plan's own order"
    );
    assert_eq!(apart.order().depth(), plan.order().depth());
    let transport = the_cpu_apart_equals_the_chain("set 10 beads", &plan, 12);
    assert_eq!(transport.sweep_order(), VoxelSweepOrder::TreesApart);
    // No portal tree: an arterial and a venous tree, the inflow trees' phase the arterial alone.
    let problem = overlapping_wells();
    let device = Device::Cpu { threads: 1 };
    let flow = perfusion::solve(&problem, &device, Precision::Double, 1e-10).unwrap();
    let field = field(0.0, true, &["A_root"], 1.0);
    let plan = plan_at(&problem, &flow, &field, &Default::default(), DT);
    let trees: HashSet<TreeId> = (0..plan.cells() - plan.tissue_cells())
        .map(|n| plan.node_tree(n))
        .collect();
    assert_eq!(trees, [TreeId::A, TreeId::V].into());
    let apart = plan
        .trees_apart()
        .expect("no link runs against the trees apart");
    let tissue_cells = plan.tissue_cells();
    let inflow: Vec<u32> = (apart.inflow_fronts())
        .flat_map(|d| apart.order().wavefront(d).to_vec())
        .collect();
    assert!(!inflow.is_empty(), "the arterial nodes first");
    assert!(
        (inflow.iter()).all(|&c| plan.node_tree(c as usize - tissue_cells) == TreeId::A),
        "the arterial nodes alone"
    );
    let transport = the_cpu_apart_equals_the_chain("no portal tree", &plan, 12);
    assert!(transport.state().unwrap().iter().any(|&u| u > 0.0));
    for precision in [Precision::Double, Precision::Single] {
        let dims = problem.grid.dims;
        the_emulated_apart_equals_the_chain("no portal tree", &plan, dims, precision, 12);
    }
}

/// A study with draining terminals (`name`): the plan keeps the trees in the chain, its
/// transport says so and equals the one chain bit for bit, alone and on parts with the trees
/// apart.
fn falls_back_to_the_chain(
    name: &str,
    problem: &PerfusionProblem,
    flow: &PerfusionSolution,
    field: &FieldSpec,
) {
    let plan = plan_at(problem, flow, field, &Default::default(), DT);
    assert!(
        plan.trees_apart().is_none(),
        "{name}: the trees in the chain"
    );
    let transport = the_cpu_apart_equals_the_chain(name, &plan, 12);
    assert_eq!(transport.sweep_order(), VoxelSweepOrder::Chain, "{name}");
    assert_eq!(transport.depth(), plan.order().depth(), "{name}");
    assert!(
        transport.state().unwrap().iter().any(|&u| u > 0.0),
        "{name}"
    );
    let apart = Partition::whole(problem.grid.dims).trees_apart();
    let mut parted = Transport::on_parts(plan.clone(), &apart, 4).unwrap();
    assert_eq!(
        parted.sweep_order(),
        VoxelSweepOrder::Chain,
        "{name}: on parts"
    );
    parted.advance(12.0 * DT).unwrap();
    assert!(results(&parted) == results(&transport), "{name}: on parts");
}

#[test]
fn a_study_with_draining_terminals_is_refused_or_falls_back() {
    // The fallback, chosen as the plan is built: the one chain with the links on it, named by
    // the transport (and the run's summary, `order`).
    let problem = venous_ball_feeding_tissue();
    let device = Device::Cpu { threads: 1 };
    let flow = perfusion::solve(&problem, &device, Precision::Double, 1e-10).unwrap();
    let field = field(0.0, true, &["A_root"], 1.0);
    falls_back_to_the_chain("a venous ball feeding tissue", &problem, &flow, &field);
    let (problem, flow, field) = set_10_recorded_flow_at("trees", 1000.0);
    falls_back_to_the_chain(
        "a ball draining into an inflow node",
        &problem,
        &flow,
        &field,
    );
}

#[test]
fn the_chain_model_sums_a_term_per_front_and_per_cell() {
    // 3 fronts of 10 us and 1000 + 0 + 2000 cells of 2 ns: 30 us + 6 us.
    assert!((chain_model(10.0, 2.0, &[1000, 0, 2000]) - 0.036).abs() < 1e-12);
    assert_eq!(chain_model(10.0, 2.0, &[]), 0.0);
}
