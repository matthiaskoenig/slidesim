//! The vessel trees as pure delays on the shipped studies: the trees' graph of a perfusion, the
//! routes built from it and the delays over them.

mod common;

use std::path::Path;
use std::sync::Arc;

use common::balls::overlapping_wells;
use common::bile::on_threads;
use common::transport::{no_flow, set_10_flow_on, set_10_recorded_flow_at, tube};
use contracts::{MeshSource, PERFUSION_RTOL, Precision, Scene, Study};
use vessels::TreeId;
use vessels::VesselTrees;
use voxel::perfusion::{self, PerfusionSolution};
use voxel::reduce::Accumulator;
use voxel::trees::{Delays, End, GraphEdge, PREFIX_ONE, Routes, TreeGraph};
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

/// The routes of the shipped trees at 1000 um: set 10's, those of the frozen references'
/// perfusion (whose arterial terminals drain their balls) and the bile study's blood and bile.
fn shipped_routes() -> Vec<(&'static str, Routes)> {
    let (problem, flow, _) = set_10_flow_on("trees", 1000.0, THREADS);
    let mut cases = vec![("set 10 trees", problem, flow)];
    let (problem, flow, _) = set_10_recorded_flow_at("trees", 1000.0);
    cases.push(("set 10 trees, draining", problem, flow));
    for (k, (problem, flow)) in bile_study_1000().into_iter().enumerate() {
        cases.push((
            ["the bile study's blood", "the bile study's bile"][k],
            problem,
            flow,
        ));
    }
    (cases.into_iter())
        .map(|(what, problem, flow)| {
            let graph = on_threads(THREADS, || TreeGraph::of(&problem, &flow));
            (what, Routes::build(&graph).unwrap())
        })
        .collect()
}

#[test]
fn every_inlet_s_shares_sum_to_one() {
    for (what, routes) in &shipped_routes() {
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

/// SplitMix64: uniform numbers in `[0, 1)`.
struct SplitMix64(u64);

impl SplitMix64 {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[test]
fn the_shipped_trees_delays_deliver_every_packet_once_and_keep_a_constant_inflow() {
    let (dt, lanes, c0) = (1.0, 2, 0.1);
    // The worst piece's value off c0 under a constant inflow, relative.
    let mut worst: f64 = 0.0;
    for (what, routes) in shipped_routes() {
        let routes = Arc::new(routes);
        let tissue: Vec<usize> = (0..routes.inlets.len())
            .filter(|&i| routes.inlets[i].tissue)
            .collect();
        let roots: Vec<usize> = (0..routes.inlets.len())
            .filter(|&i| !routes.inlets[i].tissue)
            .collect();
        let longest = (routes.routes.iter())
            .map(|r| {
                if r.tissue_to_tissue {
                    r.tau.max(dt)
                } else {
                    r.tau
                }
            })
            .fold(0.0, f64::max);
        // Random packets while `busy`, then the full step until every packet has left; and a
        // constant inflow at c0 from trees full at c0.
        for constant in [false, true] {
            let prefill = |i: usize, _| {
                let c = if constant { c0 } else { 0.0 };
                (c * routes.inlets[i].flow * dt, c)
            };
            let mut delays = Delays::<f64>::new(Arc::clone(&routes), lanes, dt, 0, prefill);
            let mut random = SplitMix64(5);
            let (mut entered, mut delivered) = (vec![0.0; lanes], vec![0.0; lanes]);
            let initial: Vec<f64> = (0..lanes).map(|k| delays.content(k).value()).collect();
            let (busy, mut t, mut s) = (60.0, 0.0, 0);
            while t < busy + longest + 2.0 * dt {
                let h = if t < busy {
                    dt / 64.0 + random.uniform() * (dt - dt / 64.0)
                } else {
                    dt
                };
                let mut packet = |q: f64| -> (f64, f64) {
                    if constant {
                        (c0 * q * h, c0)
                    } else if t < busy {
                        let c = random.uniform();
                        (c * q * h, c)
                    } else {
                        (0.0, 0.0)
                    }
                };
                let root_packets: Vec<(f64, f64)> = (roots.iter())
                    .flat_map(|&i| [0; 2].map(|_| packet(routes.inlets[i].flow)))
                    .collect();
                let collects: Vec<(f64, f64)> = (tissue.iter())
                    .flat_map(|&i| [0; 2].map(|_| packet(routes.inlets[i].flow)))
                    .collect();
                delays.begin(h, &root_packets);
                for (o, outlet) in routes.outlets.iter().enumerate() {
                    if !outlet.tissue {
                        continue;
                    }
                    for (k, delivered) in delivered.iter_mut().enumerate() {
                        let (value, units) = delays.outlet(o, k);
                        delays.take(o, k, units);
                        *delivered += units;
                        if constant {
                            assert_eq!(value.to_bits(), c0.to_bits(), "{what}: outlet {o}");
                        }
                    }
                }
                for (n, &i) in tissue.iter().enumerate() {
                    for k in 0..lanes {
                        let (packet, value) = collects[n * lanes + k];
                        delays.collect(i, k, packet);
                        delays.set_value(i, k, value);
                    }
                }
                for (k, entered) in entered.iter_mut().enumerate() {
                    *entered += (root_packets.iter().skip(k).step_by(lanes))
                        .map(|p| p.0)
                        .sum::<f64>()
                        + (collects.iter().skip(k).step_by(lanes))
                            .map(|c| c.0)
                            .sum::<f64>();
                }
                let books = delays.finish();
                for (k, delivered) in delivered.iter_mut().enumerate() {
                    assert_eq!(books.continuity(k), 0.0, "{what}");
                    for outlet in routes.outlets.iter() {
                        if let End::Root { boundary } = outlet.end {
                            *delivered += books.root_outflow(boundary as usize, k);
                        }
                    }
                }
                for k in 0..lanes {
                    let content = delays.content(k).value();
                    let pending = initial[k] + entered[k] - delivered[k];
                    let scale = initial[k] + entered[k];
                    assert!(
                        (content - pending).abs() <= 1e-12 * scale,
                        "{what}: step {s}, lane {k}: content {content}, pending {pending}"
                    );
                    // The pieces tile the content.
                    let pieces: f64 = delays.piece_amounts(k).iter().sum();
                    assert!(
                        (pieces - content).abs() <= 1e-12 * scale,
                        "{what}: step {s}, lane {k}: pieces {pieces}, content {content}"
                    );
                    if constant {
                        for (p, &value) in delays.piece_values(k, 1.0, c0).iter().enumerate() {
                            let off = (value - c0).abs() / c0;
                            worst = worst.max(off);
                            // Every piece, a lagged route's last too: its amount over its
                            // routes' storage with a lagged route's wait.
                            assert!(off <= 1e-9, "{what}: step {s}, piece {p}: {value}");
                        }
                    }
                }
                t += h;
                s += 1;
            }
            if !constant {
                for k in 0..lanes {
                    assert!(entered[k] > 0.0, "{what}");
                    let left = (delivered[k] - entered[k]).abs();
                    assert!(
                        left <= 1e-12 * entered[k],
                        "{what}: lane {k}: {left:e} left"
                    );
                }
            }
            eprintln!(
                "{what}: {} inlets, {} outlets, longest delay {longest:.2} s, {s} steps, constant {constant}",
                routes.inlets.len(),
                routes.outlets.len()
            );
        }
    }
    eprintln!("the worst piece under a constant inflow is off by {worst:e} relative");
    assert!(worst > 0.0, "the pieces' values were checked");
}

#[test]
fn the_draining_perfusion_tiles_and_reads_a_constant_inflow_in_fixed_point() {
    // Set 10's frozen references' perfusion, whose arterial terminals drain their balls (lagged
    // routes at dt = 1 s), full at c0 and fed at c0 in fixed point: the pieces tile the content
    // to the unit, every outlet carries c0 to the bit and every piece reads c0 within the 32-bit
    // time fractions' cut of its packets (within 1e-9 in double:
    // `the_shipped_trees_delays_deliver_every_packet_once_and_keep_a_constant_inflow`).
    let (dt, c0) = (1.0, 0.1);
    let (problem, flow, _) = set_10_recorded_flow_at("trees", 1000.0);
    let graph = on_threads(THREADS, || TreeGraph::of(&problem, &flow));
    let routes = Arc::new(Routes::build(&graph).unwrap());
    // The largest scale 2^e units per mM um^3 whose step of all the inlets' flows at c0 stays
    // within 2^58 units, as the transport picks its own within its bounds.
    let total: f64 = routes.inlets.iter().map(|i| i.flow).sum();
    let scale = (58.0 - (total * dt * c0).log2()).floor().exp2();
    eprintln!("{total:e} um^3/s into the trees, scale {scale:e}");
    let lagged = (routes.routes.iter()).filter(|r| r.tissue_to_tissue && r.tau < dt);
    assert!(lagged.count() > 0, "no lagged route");
    let units = |i: usize, h: f64| (c0 * routes.inlets[i].flow * h * scale).round() as i64;
    let (tissue, roots): (Vec<usize>, Vec<usize>) =
        (0..routes.inlets.len()).partition(|&i| routes.inlets[i].tissue);
    let mut delays = Delays::<i64>::new(Arc::clone(&routes), 1, dt, 0, |i, _| {
        (units(i, dt), c0 as f32)
    });
    let mut random = SplitMix64(11);
    let routes_through: Vec<usize> = (routes.block_offsets.windows(2))
        .map(|w| {
            let blocks = &routes.blocks[w[0] as usize..w[1] as usize];
            blocks.iter().map(|b| b.routes.len()).sum()
        })
        .collect();
    let mut worst: f64 = 0.0;
    for s in 0..200 {
        let h = if s % 2 == 0 {
            dt / 64.0 + random.uniform() * (dt - dt / 64.0)
        } else {
            dt
        };
        let root_packets: Vec<(i64, f32)> =
            roots.iter().map(|&i| (units(i, h), c0 as f32)).collect();
        delays.begin(h, &root_packets);
        for (o, outlet) in routes.outlets.iter().enumerate() {
            if outlet.tissue {
                let (value, taken) = delays.outlet(o, 0);
                assert_eq!(
                    value.to_bits(),
                    (c0 as f32).to_bits(),
                    "step {s}: outlet {o}"
                );
                delays.take(o, 0, taken);
            }
        }
        for &i in &tissue {
            delays.collect(i, 0, units(i, h));
            delays.set_value(i, 0, c0 as f32);
        }
        assert_eq!(delays.finish().continuity(0), 0, "step {s}");
        let amounts = delays.piece_amounts(0);
        let sum: i128 = amounts.iter().map(|&x| i128::from(x)).sum();
        assert_eq!(sum, delays.content(0), "step {s}");
        for (p, value) in delays.piece_values(0, scale, c0).into_iter().enumerate() {
            let off = (value - c0).abs() / c0;
            worst = worst.max(off);
            // The 32-bit time fractions cut each packet `x` to `x 2^-32` units: over a window of
            // `own` s the packets in it and the two it cuts are off by up to `2^-31 (1 + 2 dt /
            // own)` of the piece's amount, and each term's floors by a unit.
            let own = routes.pieces[p].own;
            let fractions = (-31.0f64).exp2() * (1.0 + 2.0 * dt / own);
            let terms = routes_through[p] as f64 * (own * 64.0 / dt + 3.0);
            let bound = 1e-9 + 2.0 * fractions + 2.0 * terms / amounts[p].max(1) as f64;
            assert!(
                off <= bound,
                "step {s}, piece {p}: {value}, bound {bound:e}"
            );
        }
    }
    eprintln!("the worst piece of the draining perfusion is off by {worst:e} relative");
}
