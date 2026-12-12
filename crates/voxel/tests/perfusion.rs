//! The steady perfusion solve on the CPU: Darcy flow in the tissue, Poiseuille flow in the trees,
//! the preconditioned CG with its exact tree solve and its tissue multigrid.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::path::Path;
use std::time::Instant;

use contracts::{MeshSource, PERFUSION_RTOL, Perfusion, Phase, Precision, Scene, Study, VoxelSpec};
use rayon::ThreadPoolBuilder;
use vessels::{RawSegment, RawTerminal, RawTree, TreeId, VesselTrees};
use voxel::multigrid::{Multigrid, level_dims};
use voxel::perfusion::tree::TreeSolver;
use voxel::perfusion::{self, IMBALANCE_CEILING, PerfusionSolution, Tolerances};
use voxel::{Device, Edge, Fractions, Grid, Node, PerfusionProblem, Root, VesselGraph, VoxelError};

mod common;

use common::entries::{
    FACE_TERMINAL, assert_three_entries_balance, three_entries, three_entries_problem,
    with_a_terminal_at_the_face,
};
use common::{MU, SIGMA, box_with_bead_faces, empty_graph, rough_box};

/// The total flow of the finite element study of set 10, 0.20 L/min, in um^3/s.
const FEM_TOTAL_FLOW: f64 = 3.33e12;

/// How much more conductive than the vessels the link is by which a test holds a node at a
/// pressure: the node's pressure then differs from the held one by about 1e-12 of the drop
/// along the vessels.
const HELD: f64 = 1e12;

/// One CPU thread.
const ONE: Device = Device::Cpu { threads: 1 };

/// `f` on a rayon pool of one thread: what the multigrid runs on outside a solve.
fn on_one_thread<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    pool.install(f)
}

fn assert_close(actual: f64, expected: f64, rel: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= rel * expected.abs(),
        "{what}: {actual} against {expected}, relative {:e}",
        ((actual - expected) / expected).abs()
    );
}

#[test]
fn darcy_box_with_two_bead_faces_is_linear() {
    // 13 voxels along x, odd: the last coarse cells along x have single children.
    let dims = [13, 6, 5];
    let (p_low, p_high) = (900.0, 500.0);
    let problem = box_with_bead_faces(dims, 50.0, p_low, p_high);
    let solution = perfusion::solve(&problem, &ONE, Precision::Double, 1e-12).unwrap();
    let grid = &problem.grid;
    let step = (p_high - p_low) / (dims[0] - 1) as f64;
    for (i, &p) in solution.tissue_pa.iter().enumerate() {
        let expected = p_low + step * grid.ijk(i)[0] as f64;
        assert!(
            (p - expected).abs() <= 1e-10 * p_low,
            "voxel {i}: {p} against {expected}"
        );
    }
    // The flux of each face along x is the same, `g dp`, and none crosses y or z.
    let q = SIGMA * 50.0 * -step;
    for (i, &flux) in solution.face_flux[0].iter().enumerate() {
        let expected = if grid.ijk(i)[0] + 1 < dims[0] { q } else { 0.0 };
        assert!((flux - expected).abs() <= 1e-10 * q, "face {i}: {flux}");
    }
    for (d, flux) in solution.face_flux.iter().enumerate().skip(1) {
        let largest = flux.iter().fold(0.0f64, |m, f| m.max(f.abs()));
        assert!(largest <= 1e-10 * q, "axis {d}: {largest}");
    }
    let total = q * (dims[1] * dims[2]) as f64;
    assert_eq!(solution.held_flow.len(), 3);
    assert_close(
        solution.held_flow[0],
        total,
        1e-10,
        "the flow out of bead 1",
    );
    assert_close(
        solution.held_flow[2],
        -total,
        1e-10,
        "the flow out of bead 3",
    );
    assert_eq!(solution.held_flow[1], 0.0);
    assert!(solution.imbalance < 1e-10, "{}", solution.imbalance);
    assert!(solution.residual <= 1e-12, "{}", solution.residual);
}

/// A deterministic sequence of numbers in `[-1, 1)`.
fn noise(n: usize) -> Vec<f64> {
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        })
        .collect()
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

#[test]
#[should_panic(expected = "the right-hand side is a value per voxel")]
fn a_vcycle_refuses_a_short_right_hand_side() {
    let problem = box_with_bead_faces([9, 5, 4], 100.0, 0.0, 1000.0);
    on_one_thread(|| {
        let mut multigrid = Multigrid::new(&problem);
        let mut x = vec![0.0; problem.grid.len()];
        multigrid.vcycle(&vec![0.0; problem.grid.len() - 1], &mut x);
    });
}

#[test]
#[should_panic(expected = "the iterate is a value per voxel")]
fn a_residual_refuses_a_short_iterate() {
    let problem = box_with_bead_faces([9, 5, 4], 100.0, 0.0, 1000.0);
    on_one_thread(|| {
        let multigrid = Multigrid::new(&problem);
        multigrid.residual(
            &vec![0.0; problem.grid.len()],
            &vec![0.0; problem.grid.len() - 1],
        );
    });
}

#[test]
fn vcycle_contracts_by_at_least_five() {
    // Constant coefficients held at two faces, on a cube, a cube of odd side (whose last coarse
    // cells have single children on every level) and a flat box (whose short axis reaches 1 cell
    // while the others coarsen on): from a random error, each of 20 V-cycles shrinks the residual
    // by a factor 5 or more, the last ones at the asymptotic rate.
    for dims in [[64; 3], [65; 3], [256, 256, 24]] {
        let problem = box_with_bead_faces(dims, 100.0, 0.0, 0.0);
        let factors = on_one_thread(|| {
            let mut multigrid = Multigrid::new(&problem);
            let rhs = vec![0.0; problem.grid.len()];
            let mut x = noise(problem.grid.len());
            for (x, &tag) in x.iter_mut().zip(&problem.held_tag) {
                if tag != 0 {
                    *x = 0.0;
                }
            }
            let mut last = norm(&multigrid.residual(&rhs, &x));
            let mut factors = Vec::new();
            for _ in 0..20 {
                multigrid.vcycle(&rhs, &mut x);
                let now = norm(&multigrid.residual(&rhs, &x));
                factors.push(now / last);
                last = now;
            }
            factors
        });
        eprintln!("{dims:?}: residual factors per V-cycle: {factors:.4?}");
        for (cycle, factor) in factors.iter().enumerate() {
            assert!(*factor < 0.2, "{dims:?}, cycle {cycle}: {factor}");
        }
    }
}

#[test]
fn a_flat_grid_vcycle_contracts_by_at_least_five() {
    // A grid one voxel thick (the 2D lobule's), held at two edges: its thin axis stays one cell
    // on every level, whose coarse faces lie on two fine faces each; from a random error, each of
    // 20 V-cycles shrinks the residual by a factor 5 or more.
    let dims = [256, 256, 1];
    let problem = box_with_bead_faces(dims, 100.0, 0.0, 0.0);
    assert!(
        level_dims(dims).iter().all(|d| d[2] == 1),
        "{:?}",
        level_dims(dims)
    );
    let factors = on_one_thread(|| {
        let mut multigrid = Multigrid::new(&problem);
        let rhs = vec![0.0; problem.grid.len()];
        let mut x = noise(problem.grid.len());
        for (x, &tag) in x.iter_mut().zip(&problem.held_tag) {
            if tag != 0 {
                *x = 0.0;
            }
        }
        let mut last = norm(&multigrid.residual(&rhs, &x));
        let mut factors = Vec::new();
        for _ in 0..20 {
            multigrid.vcycle(&rhs, &mut x);
            let now = norm(&multigrid.residual(&rhs, &x));
            factors.push(now / last);
            last = now;
        }
        factors
    });
    eprintln!("{dims:?}: residual factors per V-cycle: {factors:.4?}");
    for (cycle, factor) in factors.iter().enumerate() {
        assert!(*factor <= 0.2, "{dims:?}, cycle {cycle}: {factor}");
    }
}

#[test]
fn multigrid_levels_store_no_padding() {
    // Each level ceil(n / 2) cells along each axis of the one before, down to at most 8 along
    // each: the finest is the grid itself, and all levels together hold at most 8/7 of it and a
    // few cells per level more (the last cells of odd sides).
    for (dims, levels) in [
        ([500, 500, 65], 7),
        ([1000, 1000, 129], 8),
        ([513, 513, 513], 8),
        ([100, 100, 20], 5),
        ([8, 8, 8], 1),
    ] {
        let all = level_dims(dims);
        assert_eq!(all.len(), levels, "{dims:?}: {all:?}");
        assert_eq!(all[0], dims);
        for pair in all.windows(2) {
            assert_eq!(pair[1], pair[0].map(|n: usize| n.div_ceil(2)), "{dims:?}");
        }
        assert!(all.last().unwrap().iter().all(|&n| n <= 8), "{all:?}");
        let cells = |d: &[usize; 3]| d.iter().product::<usize>() as f64;
        let total: f64 = all.iter().map(cells).sum();
        let ratio = total / cells(&dims);
        eprintln!("{dims:?}: {levels} levels, all levels {ratio:.4} times the grid");
        assert!(ratio < 8.0 / 7.0 * 1.06, "{dims:?}: {ratio}");
    }
}

/// A point given in um, as the files state it: in mm.
fn mm(p_um: [f64; 3]) -> [f64; 3] {
    p_um.map(|x| x / 1000.0)
}

/// The perfusion problem of a single vessel of radius `r_um` from `a_um` to `b_um` in a box of
/// 2000 x 1000 x 1000 um of voxels of 100 um, without tissue (every face closed, no well), held
/// at `dp` Pa at `a` and at 0 at `b`: its root at `a`, and a second root on the node at `b`, the
/// vessel's last piece, whose pressure point is `b` itself, through a conductance [`HELD`] times
/// the vessel's: a Dirichlet point at `b`. The pieces between the two ends make up the whole
/// length.
fn tube(a_um: [f64; 3], b_um: [f64; 3], r_um: f64, dp: f64) -> PerfusionProblem {
    let grid = Grid::new([[0.0; 3], [2000.0, 1000.0, 1000.0]], 100.0).unwrap();
    let raw = VesselTrees {
        trees: vec![RawTree {
            id: TreeId::A,
            is_inflow: true,
            root: Some(mm(a_um)),
            segments: vec![RawSegment {
                a: mm(a_um),
                b: mm(b_um),
                volume_l: 0.0,
                radius_mm: Some(r_um / 1000.0),
            }],
        }],
        terminals: vec![RawTerminal {
            tree: TreeId::A,
            row: 0,
            at: mm(b_um),
            pressure_pa: None,
            flow_um3_per_s: None,
            pressure_flow_um3_per_s: None,
        }],
        node_pressures_pa: HashMap::new(),
    };
    let mut graph = VesselGraph::rasterize(&raw, &grid, MU, Phase::Blood).unwrap();
    assert!(graph.nodes.len() > 5, "{} pieces", graph.nodes.len());
    let end = graph.terminals[0].node;
    graph.roots.push(Root {
        tree: TreeId::A,
        node: end,
        pressure_pa: Some(0.0),
        conductance: HELD
            * graph
                .edges
                .iter()
                .map(|e| e.conductance)
                .fold(0.0, f64::max),
    });
    PerfusionProblem {
        grid,
        face_g: std::array::from_fn(|_| vec![0.0; grid.len()]),
        held_tag: Vec::new(),
        held: Vec::new(),
        wall_faces: Vec::new(),
        wells: Default::default(),
        graph,
        root_pa: vec![dp, 0.0],
        fractions: Fractions::new(&grid, &[], &[], false),
        phase: Phase::Blood,
        volume_source: None,
        bile: None,
    }
}

#[test]
fn a_tube_along_x_and_along_a_diagonal_has_its_poiseuille_flow() {
    let (r, dp) = (30.0, 1000.0);
    for (a, b) in [
        ([150.0, 450.0, 520.0], [1850.0, 450.0, 520.0]),
        ([130.0, 170.0, 110.0], [1730.0, 870.0, 910.0]),
    ] {
        let problem = tube(a, b, r, dp);
        let solution = perfusion::solve(&problem, &ONE, Precision::Double, 1e-12).unwrap();
        let length: f64 = (0..3)
            .map(|k| (b[k] / 1000.0 * 1000.0 - a[k] / 1000.0 * 1000.0).powi(2))
            .sum::<f64>()
            .sqrt();
        let poiseuille = PI * r.powi(4) * dp / (8.0 * MU * length);
        assert_close(solution.root_flow[0], poiseuille, 1e-6, "the inflow");
        assert_close(solution.root_flow[1], -poiseuille, 1e-6, "the outflow");
        for (e, &flow) in solution.edge_flow.iter().enumerate() {
            assert_close(flow, poiseuille, 1e-6, &format!("edge {e}"));
        }
        assert!(solution.imbalance < 1e-10, "{}", solution.imbalance);
        assert!(solution.tissue_pa.iter().all(|p| p.is_nan()));
    }
}

/// The study, the scene's voxel grid at `voxel_um` and the vessel set of set 10 in a mode.
fn set_10(mode: &str, voxel_um: f64) -> (VoxelSpec, Perfusion, VesselTrees) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/voxels");
    let study = Study::load(dir.join(format!("vessels_10_ged_{mode}.study.json"))).unwrap();
    let scene = Scene::load(&study.scene).unwrap();
    let MeshSource::Voxels(mut spec) = scene.mesh else {
        panic!("not a voxels scene");
    };
    spec.voxel_um = voxel_um;
    let raw = VesselTrees::load(&spec.path).unwrap();
    (spec, study.perfusion.unwrap(), raw)
}

/// The problem of set 10 in a mode at `voxel_um`, assembled on one thread.
fn set_10_problem(mode: &str, voxel_um: f64) -> PerfusionProblem {
    let (spec, perfusion, raw) = set_10(mode, voxel_um);
    on_one_thread(|| PerfusionProblem::assemble(&spec, &perfusion, &raw)).unwrap()
}

/// The resident set of the process at its peak, in MB, from `/proc/self/status` (Linux).
fn peak_rss_mb() -> f64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    (status.lines())
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .and_then(|kb| kb.trim().trim_end_matches("kB").trim().parse::<f64>().ok())
        .map_or(f64::NAN, |kb| kb / 1024.0)
}

/// Solves `problem` on `device` and prints what the report of the solve states.
fn solve_and_report(what: &str, problem: &PerfusionProblem, device: &Device) -> PerfusionSolution {
    let start = Instant::now();
    let solution = perfusion::solve(problem, device, Precision::Double, PERFUSION_RTOL).unwrap();
    let inflow: f64 = (solution.root_flow.iter().chain(&solution.held_flow))
        .filter(|q| **q > 0.0)
        .sum();
    eprintln!(
        "{what}: {} voxels, {} nodes, {} iterations, residual {:.3e}, imbalance {:.3e}, inflow \
         {:.4e} um^3/s, {:.2} s, peak RSS {:.0} MB",
        problem.grid.len(),
        problem.graph.nodes.len(),
        solution.iterations,
        solution.residual,
        solution.imbalance,
        inflow,
        start.elapsed().as_secs_f64(),
        peak_rss_mb()
    );
    solution
}

#[test]
fn tree_flow_shares_match_the_generator() {
    // The voxel graph of set 10's trees alone at 1000 um: the roots at their pressures in the
    // vessel set, each terminal node (whose pressure point is the terminal point) held at its
    // pressure there, the tissue off. Each terminal's share of its tree's flow is the share in
    // the generator's own pressure solution, the tree files' `pressure_flows_L_per_min`: the
    // flows the stored node pressures drive, which conserve mass at every node. `T.arrow`'s
    // flows are the generator's design flows (an equal flow per terminal of a tree), which the
    // stored pressures do not drive: no Poiseuille network held at those pressures has them.
    let (spec, _, raw) = set_10("trees", 1000.0);
    let grid = Grid::new(spec.bounds_um, spec.voxel_um).unwrap();
    let graph = VesselGraph::rasterize(&raw, &grid, MU, Phase::Blood).unwrap();
    let root_pa: Vec<f64> = (graph.roots.iter())
        .map(|root| root.pressure_pa.expect("set 10 states its root pressures"))
        .collect();
    let held = HELD
        * graph
            .edges
            .iter()
            .map(|e| e.conductance)
            .fold(0.0, f64::max);
    let wells: Vec<(u32, f64)> = (graph.terminals.iter())
        .map(|terminal| (terminal.node, held))
        .collect();
    // Each terminal held at its pressure through the link: the flow into its node with the node
    // at 0.
    let terminal_flow: Vec<f64> = (graph.terminals.iter())
        .map(|terminal| {
            held * terminal
                .pressure_pa
                .expect("set 10 states its terminal pressures")
        })
        .collect();
    let solver = TreeSolver::new(&graph, &wells, &root_pa).unwrap();
    let node_pa = solver.solve(&vec![0.0; graph.nodes.len()], &terminal_flow);
    // The flow into each terminal node along its one edge: the difference of the held link
    // would lose the digits.
    let flows: Vec<f64> = (graph.terminals.iter())
        .map(|terminal| {
            let t = terminal.node;
            let edge = (graph.edges.iter())
                .find(|e| e.b == t)
                .expect("a terminal's edge");
            edge.conductance * (node_pa[edge.a as usize] - node_pa[t as usize])
        })
        .collect();
    // The graph's terminals are those of `T.arrow` but the biliary, in their order.
    let generator: Vec<f64> = (raw.terminals.iter())
        .filter(|t| t.tree != TreeId::B)
        .map(|t| {
            t.pressure_flow_um3_per_s
                .expect("set 10 states the pressure flows")
        })
        .collect();
    assert_eq!(generator.len(), flows.len());
    let mut worst: f64 = 0.0;
    for tree in [TreeId::A, TreeId::P, TreeId::V] {
        let of_tree: Vec<usize> = (0..graph.terminals.len())
            .filter(|&t| graph.terminals[t].tree == tree)
            .collect();
        let total: f64 = of_tree.iter().map(|&t| flows[t]).sum();
        let generator_total: f64 = of_tree.iter().map(|&t| generator[t]).sum();
        for &t in &of_tree {
            // Both into the terminal along the tree: out of the arterial and portal trees, into
            // the venous one.
            assert_eq!(
                flows[t].signum(),
                generator[t].signum(),
                "tree {} terminal {t}: flow {:e}, generator {:e}",
                tree.letter(),
                flows[t],
                generator[t]
            );
            let share = flows[t] / total;
            let expected = generator[t] / generator_total;
            let error = ((share - expected) / expected).abs();
            eprintln!(
                "tree {} terminal {t}: share {share:.12}, generator {expected:.12}, relative \
                 error {error:.2e}",
                tree.letter()
            );
            worst = worst.max(error);
        }
    }
    eprintln!("the largest relative error of a share: {worst:.2e}");
    assert!(
        worst <= 1e-6,
        "the largest relative error of a share: {worst:e}"
    );
}

#[test]
fn the_tree_solve_on_the_segments_of_set_10_has_the_generators_node_pressures() {
    // The trees of set 10 as the generator's graph, a node per segment end and an edge per
    // segment (not the voxel pieces): the root point and the terminal points held at their
    // pressures in the vessel set, each through its segment, the other nodes solved. The
    // generator's node pressures (`nodes_pressures_mmHg`) are the Poiseuille solution of its
    // graph, so they are the tree solve's to round-off: the viscosity and a scale of all radii
    // alike (the file's pressures belong to `radius_scaled_mm`, `radius_mm` times 0.5109) leave
    // the pressures unchanged.
    let (_, _, raw) = set_10("trees", 1000.0);
    let key = |p: [f64; 3]| p.map(f64::to_bits);
    for tree in raw.trees.iter().filter(|tree| tree.id != TreeId::B) {
        let pressure = |p: [f64; 3]| raw.node_pressures_pa[&(tree.id, key(p))];
        let root = tree.root.unwrap();
        let held: HashMap<[u64; 3], f64> = (raw.terminals.iter())
            .filter(|t| t.tree == tree.id)
            .map(|t| (key(t.at), t.pressure_pa.unwrap()))
            .chain([(key(root), pressure(root))])
            .collect();
        let mut graph = empty_graph();
        let mut index: HashMap<[u64; 3], u32> = HashMap::new();
        let mut points = Vec::new();
        let mut wells = Vec::new();
        let mut held_pa = Vec::new();
        let mut root_pa = Vec::new();
        let mut node_of = |p: [f64; 3], graph: &mut VesselGraph| {
            *index.entry(key(p)).or_insert_with(|| {
                graph.nodes.push(Node {
                    tree: tree.id,
                    voxel: Some(0),
                    centre_um: p.map(|x| x * 1000.0),
                    start_um: p.map(|x| x * 1000.0),
                    end_um: p.map(|x| x * 1000.0),
                    length_um: 0.0,
                    radius_um: 0.0,
                    volume_um3: 0.0,
                });
                points.push(p);
                graph.nodes.len() as u32 - 1
            })
        };
        for segment in &tree.segments {
            let length_um: f64 = (0..3)
                .map(|k| ((segment.b[k] - segment.a[k]) * 1000.0).powi(2))
                .sum::<f64>()
                .sqrt();
            let r_um = segment.radius_mm.unwrap() * 1000.0;
            let g = PI * r_um.powi(4) / (8.0 * MU * length_um);
            match (held.get(&key(segment.a)), held.get(&key(segment.b))) {
                (None, None) => {
                    let (a, b) = (
                        node_of(segment.a, &mut graph),
                        node_of(segment.b, &mut graph),
                    );
                    graph.edges.push(Edge {
                        a,
                        b,
                        conductance: g,
                    });
                }
                (Some(&pa), None) | (None, Some(&pa)) => {
                    let free = if held.contains_key(&key(segment.a)) {
                        segment.b
                    } else {
                        segment.a
                    };
                    let node = node_of(free, &mut graph);
                    let is_root = key(segment.a) == key(root) || key(segment.b) == key(root);
                    if is_root {
                        graph.roots.push(Root {
                            tree: tree.id,
                            node,
                            pressure_pa: Some(pa),
                            conductance: g,
                        });
                        root_pa.push(pa);
                    } else {
                        wells.push((node, g));
                        held_pa.push(g * pa);
                    }
                }
                (Some(_), Some(_)) => panic!("a segment between two held points"),
            }
        }
        let solver = TreeSolver::new(&graph, &wells, &root_pa).unwrap();
        let node_pa = solver.solve(&vec![0.0; graph.nodes.len()], &held_pa);
        let scale = pressure(root);
        for (p, &pa) in points.iter().zip(&node_pa) {
            let expected = pressure(*p);
            assert!(
                (pa - expected).abs() <= 1e-9 * scale,
                "tree {} at {p:?} mm: {pa} Pa against the generator's {expected} Pa",
                tree.id.letter()
            );
        }
    }
}

#[test]
fn inflow_equals_outflow() {
    let problem = set_10_problem("trees", 1000.0);
    // The default solve holds the imbalance to its tolerance: the run's, or the rounding floor
    // where that is above it (1.9e-9 here, loose in the trees mode: the trees' rows dominate the
    // magnitudes).
    let default = perfusion::solve(&problem, &ONE, Precision::Double, PERFUSION_RTOL).unwrap();
    assert!(
        default.imbalance <= default.imbalance_tolerance,
        "{} > {}",
        default.imbalance,
        default.imbalance_tolerance
    );
    assert!(default.imbalance_tolerance >= PERFUSION_RTOL);
    // Held to the run's tolerance itself, without the rounding floor.
    let exact = Tolerances {
        residual: PERFUSION_RTOL,
        imbalance: PERFUSION_RTOL,
        rounding: 0.0,
    };
    let solution = perfusion::solve_with(&problem, &ONE, Precision::Double, &exact).unwrap();
    eprintln!(
        "set 10 trees at 1000 um: {} iterations, residual {:.3e}, imbalance {:.3e}",
        solution.iterations, solution.residual, solution.imbalance
    );
    assert!(
        solution.imbalance < PERFUSION_RTOL,
        "{}",
        solution.imbalance
    );
    assert!(solution.residual <= PERFUSION_RTOL, "{}", solution.residual);
    // The terminals' flows are their wells' flows.
    for (w, well) in problem.wells.wells().iter().enumerate() {
        let sum: f64 = solution.well_flows(&problem, w).1.iter().sum();
        assert_close(
            solution.terminal_flow[well.terminal as usize],
            sum,
            1e-12,
            "a terminal's flow",
        );
    }
    let roots: f64 = solution.root_flow.iter().sum();
    let terminals: f64 = solution.terminal_flow.iter().sum();
    let inflow: f64 = solution.root_flow.iter().filter(|q| **q > 0.0).sum();
    assert!(
        (roots - terminals).abs() <= 1e-9 * inflow,
        "{roots} against {terminals}"
    );
}

#[test]
fn a_tree_entering_the_box_three_times_through_a_shared_vessel_balances() {
    // The arterial tree branches outside the box and enters it three times; its vessels outside
    // are nodes without a voxel and take part in the tree solve as any other.
    let problem = three_entries_problem();
    let solution = solve_and_report("three entries", &problem, &ONE);
    assert_three_entries_balance(&problem, &solution, "three entries, CPU");
}

#[test]
fn a_terminal_on_a_piece_without_a_voxel_couples_through_its_well() {
    // A terminal 10 um inside the box whose segment enters from outside: the sliver inside merges
    // into the last piece outside, so the terminal's node has no voxel. Its well is built from the
    // terminal point as any well and couples the node to the tissue of its ball.
    let (spec, perfusion, _, mut raw) = three_entries();
    with_a_terminal_at_the_face(&mut raw);
    let problem = on_one_thread(|| PerfusionProblem::assemble(&spec, &perfusion, &raw)).unwrap();
    let t = (problem.graph.terminals.iter())
        .position(|t| (0..3).all(|i| (t.at_um[i] - FACE_TERMINAL[i]).abs() < 1e-9))
        .unwrap();
    let node = problem.graph.terminals[t].node;
    assert_eq!(problem.graph.nodes[node as usize].voxel, None);
    assert_eq!(problem.wells.wells()[t].node, node);
    let (voxels, g) = problem.wells.links(t, &problem.fractions);
    assert!(!voxels.is_empty() && g.iter().sum::<f64>() > 0.0);
    let solution = solve_and_report("a terminal at the face", &problem, &ONE);
    assert_three_entries_balance(&problem, &solution, "a terminal at the face, CPU");
    let q = solution.terminal_flow[t];
    let sum: f64 = solution.well_flows(&problem, t).1.iter().sum();
    assert!(q > 0.0, "the arterial terminal at the face carries {q:e}");
    assert_close(q, sum, 1e-12, "the terminal's flow, its well's");
}

/// um^3/s in mL/min.
const ML_PER_MIN: f64 = 60.0 / 1e12;

/// The shipped trees study of set 10 at 1000 um, solved on one thread, and the flow from each
/// tree's roots into it.
fn set_10_trees_flows() -> (PerfusionProblem, PerfusionSolution, [f64; 3]) {
    let problem = set_10_problem("trees", 1000.0);
    let solution = solve_and_report("set 10 trees at 1000 um", &problem, &ONE);
    let per_tree = |tree: TreeId| -> f64 {
        (problem.graph.roots.iter().zip(&solution.root_flow))
            .filter(|(root, _)| root.tree == tree)
            .map(|(_, q)| q)
            .sum()
    };
    let flows = [TreeId::A, TreeId::P, TreeId::V].map(per_tree);
    eprintln!(
        "set 10 trees at 1000 um, root flows: A {:+.1} mL/min, P {:+.1} mL/min, V {:+.1} mL/min",
        flows[0] * ML_PER_MIN,
        flows[1] * ML_PER_MIN,
        flows[2] * ML_PER_MIN
    );
    (problem, solution, flows)
}

#[test]
fn set_10_trees_meets_the_calibration_targets() {
    // The shipped trees study is calibrated (docs/methods/voxel/perfusion.md, "Calibration";
    // scripts/calibration/perfusion.py) to the liver's flows: about 1 mL/min per mL of tissue,
    // a quarter of it arterial, the sinusoids at about 6 mmHg between the portal root's 10 and the
    // venous root's 4 mmHg, every terminal flowing with its tree. Before it the arterial terminals
    // alone had a conductance: 2.1 mL/min/mL, 80 % arterial, one portal terminal draining.
    let (problem, solution, [a, p, v]) = set_10_trees_flows();
    assert!(a > 0.0 && p > 0.0 && v < 0.0, "A {a:e}, P {p:e}, V {v:e}");
    let h = problem.grid.voxel_um;
    let tissue: f64 = (problem.fractions.tissue_values().iter())
        .map(|&t| f64::from(t) * h * h * h)
        .sum();
    let perfusion = (a + p) / tissue * 60.0;
    let share = a / (a + p);
    let (mut weighted, mut weight) = (0.0, 0.0);
    for (&theta, &pa) in problem
        .fractions
        .tissue_values()
        .iter()
        .zip(solution.tissue_pa.iter())
    {
        if theta > 0.0 && pa.is_finite() {
            weighted += f64::from(theta) * pa;
            weight += f64::from(theta);
        }
    }
    let mmhg = weighted / weight / 133.322;
    eprintln!(
        "set 10 trees at 1000 um: {perfusion:.3} mL/min/mL over {:.1} mL, arterial share \
         {share:.3}, mean tissue pressure {mmhg:.2} mmHg",
        tissue * 1e-12
    );
    assert!(
        (0.9..1.1).contains(&perfusion),
        "perfusion {perfusion} mL/min/mL"
    );
    assert!((0.22..0.28).contains(&share), "arterial share {share}");
    assert!(
        (5.0..7.0).contains(&mmhg),
        "mean tissue pressure {mmhg} mmHg"
    );
    for (terminal, q) in problem.graph.terminals.iter().zip(&solution.terminal_flow) {
        let with_its_tree = if terminal.tree == TreeId::V {
            *q < 0.0
        } else {
            *q > 0.0
        };
        assert!(
            with_its_tree,
            "terminal {} of tree {:?} at {:?} carries {q:e} against its tree",
            terminal.row, terminal.tree, terminal.at_um
        );
    }
}

#[test]
fn beads_mode_set_10_flows_like_the_fem_in_total() {
    let problem = set_10_problem("beads", 400.0);
    let solution = solve_and_report("set 10 beads at 400 um", &problem, &ONE);
    assert!(
        solution.imbalance < PERFUSION_RTOL,
        "{}",
        solution.imbalance
    );
    let inflow = solution.held_flow[0] + solution.held_flow[1];
    eprintln!(
        "set 10 beads at 400 um: total flow {inflow:.4e} um^3/s, {:+.2} % against the finite \
         elements' {FEM_TOTAL_FLOW:.3e}",
        (inflow / FEM_TOTAL_FLOW - 1.0) * 100.0
    );
    assert_close(inflow, FEM_TOTAL_FLOW, 0.1, "the total flow");
}

#[test]
fn set_10_beads_at_1000_um_solves() {
    let problem = set_10_problem("beads", 1000.0);
    let solution = solve_and_report("set 10 beads at 1000 um", &problem, &ONE);
    assert!(
        solution.imbalance < PERFUSION_RTOL,
        "{}",
        solution.imbalance
    );
}

/// The bits of each value, NaN included.
fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|x| x.to_bits()).collect()
}

/// Every value of a solution as bits, in a fixed order.
fn solution_bits(solution: &PerfusionSolution) -> Vec<u64> {
    let mut all = bits(&solution.tissue_pa);
    all.extend(bits(&solution.node_pa));
    for flux in &solution.face_flux {
        all.extend(bits(flux));
    }
    all.extend(bits(&solution.edge_flow));
    all.extend(bits(&solution.held_flow));
    all.extend(bits(&solution.root_flow));
    all.extend(bits(&solution.terminal_flow));
    all.extend(bits(&[solution.residual, solution.imbalance]));
    all.push(u64::from(solution.iterations));
    all
}

#[test]
fn perfusion_is_bitwise_alike_on_one_and_four_threads() {
    for mode in ["beads", "trees"] {
        let problem = set_10_problem(mode, 1000.0);
        let one = perfusion::solve(&problem, &ONE, Precision::Double, PERFUSION_RTOL).unwrap();
        let four = perfusion::solve(
            &problem,
            &Device::Cpu { threads: 4 },
            Precision::Double,
            PERFUSION_RTOL,
        )
        .unwrap();
        assert!(solution_bits(&one) == solution_bits(&four), "{mode}");
    }
}

#[test]
fn a_cpu_of_no_threads_is_refused() {
    let problem = box_with_bead_faces([4, 3, 3], 50.0, 1.0, 0.0);
    let error = perfusion::solve(
        &problem,
        &Device::Cpu { threads: 0 },
        Precision::Double,
        PERFUSION_RTOL,
    )
    .unwrap_err();
    assert!(matches!(error, VoxelError::Contract(_)), "{error}");
    assert!(error.to_string().contains("threads"), "{error}");
}

#[test]
fn single_precision_on_the_cpu_is_double() {
    // The CPU reference runs in double whatever the precision asked for.
    let problem = box_with_bead_faces([7, 4, 3], 50.0, 900.0, 500.0);
    let double = perfusion::solve(&problem, &ONE, Precision::Double, 1e-12).unwrap();
    let single = perfusion::solve(&problem, &ONE, Precision::Single, 1e-12).unwrap();
    assert!(solution_bits(&double) == solution_bits(&single));
}

#[test]
fn a_rounding_floor_above_the_ceiling_fails_naming_its_cause() {
    // A common offset of the pressures raises the magnitudes `S` and leaves the inflow: at 1e7
    // Pa the imbalance's tolerance rises with its floor, at 1e10 Pa the floor passes
    // IMBALANCE_CEILING and the solve fails, naming the cause, instead of checking nothing.
    for (offset, fails) in [(1e7, false), (1e10, true)] {
        let problem = box_with_bead_faces([33, 17, 9], 100.0, offset + 1000.0, offset + 200.0);
        let outcome =
            on_one_thread(|| perfusion::solve(&problem, &ONE, Precision::Double, PERFUSION_RTOL));
        match outcome {
            Ok(solution) => {
                assert!(!fails, "{offset:e}: no failure");
                let tolerance = solution.imbalance_tolerance;
                eprintln!(
                    "{offset:e}: imbalance {:e}, tolerance {tolerance:e}",
                    solution.imbalance
                );
                assert!(
                    PERFUSION_RTOL < tolerance && tolerance <= IMBALANCE_CEILING,
                    "{tolerance:e}"
                );
                assert!(solution.imbalance <= tolerance, "{:e}", solution.imbalance);
            }
            Err(error) => {
                assert!(fails, "{offset:e}: {error}");
                eprintln!("{offset:e}: {error}");
                let VoxelError::ImbalanceFloor {
                    floor,
                    ceiling,
                    inflow,
                    magnitude,
                } = error
                else {
                    panic!("{offset:e}: {error}")
                };
                assert_eq!(ceiling, IMBALANCE_CEILING);
                assert!(floor > ceiling, "{floor:e}");
                assert!(inflow > 0.0, "{inflow:e}");
                assert_eq!(floor, f64::EPSILON * magnitude / inflow);
            }
        }
    }
}

#[test]
fn an_imbalance_tolerance_below_the_rounding_floor_rises_to_it() {
    // A stated imbalance tolerance of 1e-30 is far below what the residual's rounding lets the
    // imbalance reach: the solve holds the imbalance to `eps * S / inflow` instead and converges.
    // With the floor's factor at 0 the same tolerance cannot be met.
    let problem = box_with_bead_faces([33, 17, 9], 100.0, 1000.0, 200.0);
    let tolerances = Tolerances {
        residual: 1e-10,
        imbalance: 1e-30,
        rounding: 1.0,
    };
    let solution =
        on_one_thread(|| perfusion::solve_with(&problem, &ONE, Precision::Double, &tolerances))
            .unwrap();
    eprintln!(
        "{} iterations, residual {:e}, imbalance {:e}, imbalance tolerance {:e}",
        solution.iterations, solution.residual, solution.imbalance, solution.imbalance_tolerance
    );
    assert!(solution.residual <= 1e-10, "{}", solution.residual);
    assert!(
        solution.imbalance_tolerance > 1e-20 && solution.imbalance_tolerance < 1e-10,
        "the rounding floor of a small box: {:e}",
        solution.imbalance_tolerance
    );
    assert!(
        solution.imbalance <= solution.imbalance_tolerance,
        "{:e} against {:e}",
        solution.imbalance,
        solution.imbalance_tolerance
    );
    // The default tolerances: the run's is above the floor and is the one used.
    let solution =
        on_one_thread(|| perfusion::solve(&problem, &ONE, Precision::Double, PERFUSION_RTOL))
            .unwrap();
    assert_eq!(solution.imbalance_tolerance, PERFUSION_RTOL);
}

/// The tolerances under which the conjugate gradient on [`rough_box`] meets the residual's
/// many iterations before the imbalance's: a residual of 1e-4, an imbalance of 1e-12 without
/// the rounding floor (the imbalance's floor is about 2e-14 there).
const LAGGING: Tolerances = Tolerances {
    residual: 1e-4,
    imbalance: 1e-12,
    rounding: 0.0,
};

/// The first iteration of a solve of `problem` on `device` in `precision` whose residual is
/// within [`LAGGING`]'s, where an imbalance of 1 or less holds too.
fn residual_converged_at(problem: &PerfusionProblem, device: &Device, precision: Precision) -> u32 {
    let tolerances = Tolerances {
        imbalance: 1.0,
        ..LAGGING
    };
    let solution =
        on_one_thread(|| perfusion::solve_with(problem, device, precision, &tolerances)).unwrap();
    solution.iterations
}

#[test]
fn the_imbalance_may_take_many_iterations_after_the_residual() {
    // The trees of 10,000 terminals per tree at 100 um meet the residual's tolerance while the
    // imbalance is still far above its own and falling: the solve goes on while it falls, past
    // the 10 iterations it once gave it. On the rough box the residual's 1e-4 holds at
    // iteration 6, the imbalance's 1e-12 at iteration 18.
    let problem = rough_box([33, 17, 9], 100.0, 1000.0, 200.0);
    let first = residual_converged_at(&problem, &ONE, Precision::Double);
    let solution =
        on_one_thread(|| perfusion::solve_with(&problem, &ONE, Precision::Double, &LAGGING))
            .unwrap();
    eprintln!(
        "rough box: the residual within 1e-4 at iteration {first}, the imbalance {:e} within \
         1e-12 at iteration {}",
        solution.imbalance, solution.iterations
    );
    assert!(
        solution.iterations > first + 10,
        "{first} {}",
        solution.iterations
    );
    assert!(solution.imbalance <= 1e-12, "{:e}", solution.imbalance);
    assert!(solution.residual <= 1e-4, "{:e}", solution.residual);
    assert_eq!(solution.imbalance_tolerance, 1e-12);
}

#[test]
fn an_unreachable_imbalance_stops_on_the_best_iterate() {
    // An imbalance tolerance of 1e-30 without the rounding floor cannot be met: the solve stops
    // where 10 iterations have not lowered the imbalance below 0.9 times its lowest, and names
    // the iterate of the lowest imbalance, whose residual is within its tolerance, not the last.
    let problem = box_with_bead_faces([33, 17, 9], 100.0, 1000.0, 200.0);
    let tolerances = Tolerances {
        residual: 1e-10,
        imbalance: 1e-30,
        rounding: 0.0,
    };
    let error =
        on_one_thread(|| perfusion::solve_with(&problem, &ONE, Precision::Double, &tolerances))
            .unwrap_err();
    eprintln!("{error}");
    let VoxelError::Imbalance {
        solver,
        first,
        fell,
        factor,
        more,
        best,
        residual,
        imbalance,
        tolerance,
    } = error
    else {
        panic!("{error}")
    };
    assert_eq!(solver, "the perfusion's conjugate gradient");
    assert_eq!(more, 10);
    assert!(
        first <= fell && fell <= best && best <= fell + more,
        "{first} {fell} {best}"
    );
    assert_eq!(factor, 0.9);
    assert!(residual <= 1e-10, "{residual:e}");
    assert!(imbalance > 0.0 && imbalance < 1e-10, "{imbalance:e}");
    assert_eq!(tolerance, 1e-30);
}

#[test]
fn an_unreachable_tolerance_stops_on_stagnation() {
    // A relative residual of 1e-300 is below the round-off of the double solve: the true
    // residual stops falling, and the solve stops with the residual and the imbalance reached
    // instead of running to its last iteration.
    let problem = box_with_bead_faces([13, 6, 5], 50.0, 900.0, 500.0);
    let error = perfusion::solve(&problem, &ONE, Precision::Double, 1e-300).unwrap_err();
    let message = error.to_string();
    assert!(matches!(error, VoxelError::Solver(_)), "{message}");
    assert!(message.contains("stagnated"), "{message}");
    assert!(
        message.contains("relative residual") && message.contains("imbalance"),
        "{message}"
    );
}

/// A node of tree `tree` at `x_um` along x, a piece of 100 um of radius 10 um.
fn node(tree: TreeId, x_um: f64) -> Node {
    Node {
        tree,
        voxel: Some(0),
        centre_um: [x_um, 0.0, 0.0],
        start_um: [x_um - 50.0, 0.0, 0.0],
        end_um: [x_um + 50.0, 0.0, 0.0],
        length_um: 100.0,
        radius_um: 10.0,
        volume_um3: PI * 100.0 * 100.0,
    }
}

#[test]
fn a_graph_with_a_cycle_is_an_error_naming_its_tree() {
    // An arterial chain, and a portal triangle: the error names the portal tree.
    let mut graph = empty_graph();
    graph.nodes = vec![
        node(TreeId::A, 0.0),
        node(TreeId::A, 100.0),
        node(TreeId::P, 0.0),
        node(TreeId::P, 100.0),
        node(TreeId::P, 200.0),
    ];
    let edge = |a, b| Edge {
        a,
        b,
        conductance: 1.0,
    };
    graph.edges = vec![edge(0, 1), edge(2, 3), edge(3, 4), edge(4, 2)];
    for (tree, node) in [(TreeId::A, 0), (TreeId::P, 2)] {
        graph.roots.push(Root {
            tree,
            node,
            pressure_pa: Some(1.0),
            conductance: 1.0,
        });
    }
    let error = TreeSolver::new(&graph, &[], &[1.0, 1.0]).unwrap_err();
    let VoxelError::Topology { tree, message } = &error else {
        panic!("{error}");
    };
    assert_eq!(*tree, TreeId::P, "{message}");
    assert!(message.contains("cycle"), "{message}");
}

/// Debug lines of the `voxel` crate to stderr: the solves' iterations.
struct StderrLog;

impl log::Log for StderrLog {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= log::Level::Debug && metadata.target().starts_with("voxel")
    }

    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            eprintln!("{}", record.args());
        }
    }

    fn flush(&self) {}
}

/// A Neumaier sum of `values` in their order.
fn compensated(values: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut compensation) = (0.0f64, 0.0f64);
    for v in values {
        let t = sum + v;
        compensation += if sum.abs() >= v.abs() {
            (sum - t) + v
        } else {
            (v - t) + sum
        };
        sum = t;
    }
    sum + compensation
}

/// The imbalance's rounding floor on set 10 beads at `VOXSTRATA_VOXEL_UM` (default 100) on
/// `VOXSTRATA_CPU_THREADS` threads (default 32), for the report: the solve's iterations at the
/// debug level (the residual and, past the residual's convergence, the imbalance), then the
/// converged solution's bead flows summed plainly and compensated, and the bound
/// `eps sum |q| / inflow`; then solves to tighter tolerances, which show where the imbalance
/// stops falling; solves to an imbalance no iterate reaches, whose iterations past the
/// residual's convergence show the true residual and the imbalance there, on the CPU and the
/// GPU; and the GPU's solves in both precisions where a device opens. Run with
/// `--ignored --nocapture`.
#[test]
#[ignore = "minutes and tens of GB at 100 um, for the report"]
fn imbalance_floor_on_set_10_beads() {
    log::set_logger(&StderrLog).unwrap();
    log::set_max_level(log::LevelFilter::Debug);
    let env = |name: &str, default: f64| {
        (std::env::var(name).ok())
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let voxel_um = env("VOXSTRATA_VOXEL_UM", 100.0);
    let threads = env("VOXSTRATA_CPU_THREADS", 32.0) as usize;
    let (spec, perfusion, raw) = set_10("beads", voxel_um);
    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    let problem = pool
        .install(|| PerfusionProblem::assemble(&spec, &perfusion, &raw))
        .unwrap();
    let cpu = Device::Cpu { threads };
    for rtol in [PERFUSION_RTOL, 1e-12] {
        eprintln!(
            "set 10 beads at {voxel_um} um, {} voxels, rtol {rtol:e}",
            problem.grid.len()
        );
        let start = Instant::now();
        let solution = match perfusion::solve(&problem, &cpu, Precision::Double, rtol) {
            Ok(solution) => solution,
            Err(e) => {
                eprintln!("rtol {rtol:e}: {e}");
                continue;
            }
        };
        eprintln!(
            "rtol {rtol:e}: {} iterations, residual {:e}, imbalance {:e}, {:.1} s",
            solution.iterations,
            solution.residual,
            solution.imbalance,
            start.elapsed().as_secs_f64()
        );
        // Every bead face's flow out of its bead (tags 1 and 2 in, 3 out of the domain), in the
        // order of the faces.
        let grid = &problem.grid;
        let tags = &problem.held_tag;
        let stride = [1, grid.dims[0], grid.dims[0] * grid.dims[1]];
        let mut flows: Vec<f64> = Vec::new();
        // `|A| |x|` of each free voxel's row: the magnitude the rounding of `A x` scales with.
        let mut rows = vec![0.0; grid.len()];
        let p = &solution.tissue_pa;
        for at in 0..grid.len() {
            let ijk = grid.ijk(at);
            for d in 0..3 {
                let q = solution.face_flux[d][at];
                let g = problem.face_g[d][at];
                if ijk[d] + 1 == grid.dims[d] || g == 0.0 {
                    continue;
                }
                let next = at + stride[d];
                let size = g * (p[at].abs() + p[next].abs());
                for side in [at, next] {
                    if tags[side] == 0 && size.is_finite() {
                        rows[side] += size;
                    }
                }
                let (a, b) = (tags[at], tags[next]);
                if a != b {
                    if a != 0 {
                        flows.push(q);
                    }
                    if b != 0 {
                        flows.push(-q);
                    }
                }
            }
        }
        let plain_net: f64 = flows.iter().sum();
        let inflow = compensated(flows.iter().copied().filter(|&q| q > 0.0));
        let magnitude: f64 = flows.iter().map(|q| q.abs()).sum();
        let row_sum = compensated(rows.iter().copied());
        let row_norm = compensated(rows.iter().map(|r| r * r)).sqrt();
        eprintln!(
            "rtol {rtol:e}: the rounding of A x over the inflow: eps sum_i (|A||x|)_i / inflow \
             {:e}, eps |(|A||x|)|_2 / inflow {:e}",
            f64::EPSILON * row_sum / inflow,
            f64::EPSILON * row_norm / inflow
        );
        eprintln!(
            "rtol {rtol:e}: {} bead face flows, inflow {inflow:e}, sum |q| / inflow {:.3}; \
             imbalance plain {:e}, compensated {:e}; bound eps sum |q| / inflow {:e}, times \
             the faces {:e}",
            flows.len(),
            magnitude / inflow,
            plain_net.abs() / inflow,
            compensated(flows.iter().copied()).abs() / inflow,
            f64::EPSILON * magnitude / inflow,
            f64::EPSILON * magnitude / inflow * flows.len() as f64,
        );
    }
    // Past the residual's convergence: an imbalance no iterate reaches runs the
    // past-convergence iterations to their cap, each one's true residual and imbalance in the
    // log.
    let unreachable = Tolerances {
        residual: 1e-10,
        imbalance: 1e-30,
        rounding: 0.0,
    };
    let past = |device: &Device, precision: Precision| {
        let start = Instant::now();
        let outcome =
            pool.install(|| perfusion::solve_with(&problem, device, precision, &unreachable));
        match outcome {
            Ok(solution) => eprintln!("unreachable imbalance: {} iterations", solution.iterations),
            Err(e) => eprintln!(
                "unreachable imbalance, {:.1} s: {e}",
                start.elapsed().as_secs_f64()
            ),
        }
    };
    past(&cpu, Precision::Double);
    // The GPU's iterations and the parts of its solve, where a device opens.
    if let Some(dev) = voxel::testing::cuda_or_skip() {
        let gpu = Device::Cuda(dev);
        for precision in [Precision::Double, Precision::Single] {
            past(&gpu, precision);
            let start = Instant::now();
            let solution = pool
                .install(|| perfusion::solve(&problem, &gpu, precision, PERFUSION_RTOL))
                .unwrap();
            eprintln!(
                "GPU {precision:?}: {} iterations, residual {:e}, imbalance {:e}, {:.3} s",
                solution.iterations,
                solution.residual,
                solution.imbalance,
                start.elapsed().as_secs_f64()
            );
        }
    }
}
