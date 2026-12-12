//! The vessel trees as pure delays on the shipped studies: the trees' graph of a perfusion and
//! the routes built from it.

mod common;

use std::path::Path;

use common::balls::overlapping_wells;
use common::bile::on_threads;
use common::transport::{no_flow, set_10_flow_on, set_10_recorded_flow_at, tube};
use contracts::{MeshSource, PERFUSION_RTOL, Precision, Scene, Study};
use vessels::TreeId;
use vessels::VesselTrees;
use voxel::perfusion::{self, PerfusionSolution};
use voxel::trees::{GraphEdge, PREFIX_ONE, Routes, TreeGraph};
use voxel::{Device, PerfusionProblem, bile};

/// The threads of these tests.
const THREADS: usize = 4;

/// The problems of the shipped bile study of set 10 trees at 1000 um, the blood's and the
/// bile's, each with its perfusion on [`THREADS`] CPU threads.
fn bile_study_1000() -> Vec<(PerfusionProblem, PerfusionSolution)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/voxels");
    let study = Study::load(dir.join("vessels_10_ged_trees_bile.study.json")).unwrap();
    let scene = Scene::load(&study.scene).unwrap();
    let MeshSource::Voxels(mut spec) = scene.mesh else {
        panic!("not a voxels scene");
    };
    spec.voxel_um = 1000.0;
    let raw = VesselTrees::load(&spec.path).unwrap();
    let (perfusion, bile) = (study.perfusion.unwrap(), study.bile.unwrap());
    let phases = on_threads(THREADS, || bile::assemble(&spec, &perfusion, &bile, &raw)).unwrap();
    let device = Device::Cpu { threads: THREADS };
    [phases.blood, phases.bile]
        .into_iter()
        .map(|problem| {
            let flow = on_threads(THREADS, || {
                perfusion::solve(&problem, &device, Precision::Double, PERFUSION_RTOL)
            })
            .unwrap();
            (problem, flow)
        })
        .collect()
}

/// A perfusion of `problem` by hand: the edges' flows `edge_flow(e)`, each root's flow `1` um^3/s
/// into an inflow tree and `-1` out of the venous tree, the pressure of each node
/// `node_pa(n)` and the tissue's 0 Pa (its terminals' links flow out of a node above 0 Pa and
/// into one below).
fn flow_by_hand(
    problem: &PerfusionProblem,
    edge_flow: impl Fn(usize) -> f64,
    node_pa: impl Fn(usize) -> f64,
) -> PerfusionSolution {
    let graph = &problem.graph;
    PerfusionSolution {
        node_pa: (0..graph.nodes.len()).map(node_pa).collect(),
        edge_flow: (0..graph.edges.len()).map(edge_flow).collect(),
        root_flow: (graph.roots.iter())
            .map(|r| if r.tree == TreeId::V { -1.0 } else { 1.0 })
            .collect(),
        ..no_flow(problem)
    }
}

/// Whether the piece `n` of `problem` lies on the arterial branch of [`overlapping_wells`] towards
/// the terminal at `x` 950 um (`left`) or 1050 um, past the fork at 1000 um.
fn on_branch(problem: &PerfusionProblem, n: u32, left: bool) -> bool {
    let node = &problem.graph.nodes[n as usize];
    let x = node.centre_um[0] - 1000.0;
    node.tree == TreeId::A && if left { x < -1e-6 } else { x > 1e-6 }
}

#[test]
fn the_tree_graph_leaves_out_edges_without_flow_and_turns_those_against_their_order() {
    let problem = overlapping_wells();
    let graph = &problem.graph;
    let tree = |e: usize| graph.nodes[graph.edges[e].a as usize].tree;
    // Down the arterial tree but on the edge from the fork into the left branch, which carries
    // nothing; up the venous tree, against the edges' order.
    let into_left = (0..graph.edges.len())
        .find(|&e| {
            let edge = &graph.edges[e];
            !on_branch(&problem, edge.a, true) && on_branch(&problem, edge.b, true)
        })
        .unwrap();
    let edge_flow = |e: usize| match tree(e) {
        TreeId::V => -1.0,
        _ if e == into_left => 0.0,
        _ => 1.0,
    };
    let node_pa = |n: usize| {
        if graph.nodes[n].tree == TreeId::V {
            -1.0
        } else {
            1.0
        }
    };
    let flow = flow_by_hand(&problem, edge_flow, node_pa);
    let tree_graph = on_threads(1, || TreeGraph::of(&problem, &flow));

    let expected: Vec<GraphEdge> = (graph.edges.iter().enumerate())
        .filter(|&(e, _)| e != into_left)
        .map(|(e, edge)| match tree(e) {
            TreeId::V => GraphEdge {
                a: edge.b,
                b: edge.a,
                flow: 1.0,
            },
            _ => GraphEdge {
                a: edge.a,
                b: edge.b,
                flow: 1.0,
            },
        })
        .collect();
    assert!((0..graph.edges.len()).any(|e| tree(e) == TreeId::V));
    assert_eq!(tree_graph.edges, expected);
    assert_eq!(tree_graph.pieces.len(), graph.nodes.len());
    let roots: Vec<(u32, u32, f64)> = (tree_graph.roots.iter())
        .map(|r| (r.piece, r.boundary, r.flow))
        .collect();
    assert_eq!(
        roots,
        [
            (graph.roots[0].node, 0, 1.0),
            (graph.roots[1].node, 1, -1.0)
        ]
    );
    assert_eq!(tree_graph.wells.len(), 3);
    for (w, well) in tree_graph.wells.iter().enumerate() {
        assert_eq!(well.piece, graph.terminals[w].node);
        if graph.terminals[w].tree == TreeId::V {
            assert!(well.into > 0.0 && well.out == 0.0, "well {w}: {well:?}");
        } else {
            assert!(well.out > 0.0 && well.into == 0.0, "well {w}: {well:?}");
        }
    }
    Routes::build(&tree_graph).unwrap();
}

#[test]
fn the_tree_graph_leaves_out_a_dead_end_s_round_off_inflow() {
    let problem = overlapping_wells();
    let graph = &problem.graph;
    // The right branch's terminal at the tissue's pressure, its edges with a round-off flow.
    let right = graph.terminals[1].node as usize;
    assert!(on_branch(&problem, right as u32, false));
    let on_right = |e: usize| on_branch(&problem, graph.edges[e].b, false);
    let edge_flow = |e: usize| {
        let edge = &graph.edges[e];
        match graph.nodes[edge.a as usize].tree {
            TreeId::V => -1.0,
            _ if on_right(e) => 1e-20,
            _ => 1.0,
        }
    };
    let node_pa = |n: usize| match graph.nodes[n].tree {
        TreeId::V => -1.0,
        _ if n == right => 0.0,
        _ => 1.0,
    };
    let flow = flow_by_hand(&problem, edge_flow, node_pa);
    let tree_graph = on_threads(1, || TreeGraph::of(&problem, &flow));
    let dropped = (0..graph.edges.len()).filter(|&e| on_right(e)).count();
    assert!(dropped > 1, "the right branch has a chain of edges");
    assert_eq!(tree_graph.edges.len(), graph.edges.len() - dropped);
    assert!(
        (tree_graph.edges.iter()).all(|e| !on_branch(&problem, e.b, false)),
        "an edge into the dead end is left: {:?}",
        tree_graph.edges
    );
    assert_eq!(tree_graph.wells[1].out, 0.0);
    let routes = Routes::build(&tree_graph).unwrap();
    assert_eq!(routes.pieces[right].own, f64::INFINITY);

    // With those edges kept, the walk from the root runs into the dead end.
    let mut kept = tree_graph.clone();
    kept.edges = (graph.edges.iter().zip(&flow.edge_flow))
        .map(|(edge, &q)| {
            let (a, b) = if q > 0.0 {
                (edge.a, edge.b)
            } else {
                (edge.b, edge.a)
            };
            GraphEdge {
                a,
                b,
                flow: q.abs(),
            }
        })
        .collect();
    let error = Routes::build(&kept).unwrap_err();
    assert!(error.to_string().contains("no out-flow"), "{error}");
}

#[test]
fn the_tree_graph_of_a_problem_without_wells_is_empty() {
    let problem = tube(20.0, 100.0);
    assert!(problem.wells.wells().is_empty());
    assert_eq!(
        TreeGraph::of(&problem, &no_flow(&problem)),
        TreeGraph::default()
    );
}

#[test]
fn the_tree_graph_of_set_10_balances_each_piece() {
    let (problem, flow, _) = set_10_flow_on("trees", 1000.0, THREADS);
    let graph = on_threads(THREADS, || TreeGraph::of(&problem, &flow));
    assert_eq!(graph, on_threads(1, || TreeGraph::of(&problem, &flow)));
    assert_eq!(graph.pieces.len(), problem.graph.nodes.len());
    assert_eq!(graph.wells.len(), problem.wells.wells().len());
    let n = graph.pieces.len();
    let (mut q_in, mut q_out) = (vec![0.0; n], vec![0.0; n]);
    for edge in &graph.edges {
        assert!(edge.flow > 0.0);
        q_out[edge.a as usize] += edge.flow;
        q_in[edge.b as usize] += edge.flow;
    }
    for root in &graph.roots {
        if root.flow > 0.0 {
            q_in[root.piece as usize] += root.flow;
        } else {
            q_out[root.piece as usize] -= root.flow;
        }
    }
    for well in &graph.wells {
        assert!(well.out >= 0.0 && well.into >= 0.0, "{well:?}");
        q_out[well.piece as usize] += well.out;
        q_in[well.piece as usize] += well.into;
    }
    let mut worst: f64 = 0.0;
    for p in 0..n {
        let (a, b) = (q_in[p], q_out[p]);
        assert!(
            (a - b).abs() <= 1e-6 * a.max(b),
            "piece {p}: in {a:e}, out {b:e} um^3/s"
        );
        if a.max(b) > 0.0 {
            worst = worst.max((a - b).abs() / a.max(b));
        }
    }
    eprintln!("set 10 trees at 1000 um: {n} pieces, worst imbalance of a piece {worst:.3e}");
}

#[test]
fn every_inlet_s_shares_sum_to_one() {
    let (problem, flow, _) = set_10_flow_on("trees", 1000.0, THREADS);
    let mut cases = vec![("set 10 trees", problem, flow)];
    // The frozen references' perfusion, whose arterial terminals drain their balls.
    let (problem, flow, _) = set_10_recorded_flow_at("trees", 1000.0);
    cases.push(("set 10 trees, draining", problem, flow));
    for (k, (problem, flow)) in bile_study_1000().into_iter().enumerate() {
        cases.push((
            ["the bile study's blood", "the bile study's bile"][k],
            problem,
            flow,
        ));
    }
    for (what, problem, flow) in &cases {
        let graph = on_threads(THREADS, || TreeGraph::of(problem, flow));
        let routes = Routes::build(&graph).unwrap();
        assert!(!routes.inlets.is_empty(), "{what}: no inlet");
        for (i, inlet) in routes.inlets.iter().enumerate() {
            let mine = &routes.routes[inlet.routes.start as usize..inlet.routes.end as usize];
            assert!(!mine.is_empty(), "{what}: inlet {i} has no route");
            let sum: f64 = mine.iter().map(|r| r.share).sum();
            assert!(
                (sum - 1.0).abs() <= 1e-12,
                "{what}: inlet {i}: shares sum to {sum}"
            );
            assert_eq!(mine.last().unwrap().prefix, PREFIX_ONE, "{what}: inlet {i}");
        }
        for stats in routes.stats(0.25) {
            eprintln!("{what}: {stats:?}");
        }
    }
}
