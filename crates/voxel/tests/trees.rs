//! The vessel trees as pure delays on the shipped studies: the trees' graph of a perfusion and
//! the routes built from it.

mod common;

use std::path::Path;

use common::bile::on_threads;
use common::transport::{set_10_flow_on, set_10_recorded_flow_at};
use contracts::{MeshSource, PERFUSION_RTOL, Precision, Scene, Study};
use vessels::VesselTrees;
use voxel::perfusion::{self, PerfusionSolution};
use voxel::trees::{PREFIX_ONE, Routes, TreeGraph};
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
