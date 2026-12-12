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
    bile_study_on(None)
}

/// [`bile_study_1000`] on the vessel set in the directory `vessels` in place of the scene's set
/// 10 where given (as `scripts/slurm/derive_study.py --vessels` swaps it), the calibrated
/// perfusion of set 10 kept.
fn bile_study_on(vessels: Option<&Path>) -> Vec<(PerfusionProblem, PerfusionSolution)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/voxels");
    let study = Study::load(dir.join("vessels_10_ged_trees_bile.study.json")).unwrap();
    let scene = Scene::load(&study.scene).unwrap();
    let MeshSource::Voxels(mut spec) = scene.mesh else {
        panic!("not a voxels scene");
    };
    spec.voxel_um = 1000.0;
    if let Some(vessels) = vessels {
        spec.path = vessels.to_path_buf();
    }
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
    // to the unit, every outlet carries c0 to the bit and every piece reads c0 within 1e-9.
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
            assert!(off <= 1e-9, "step {s}, piece {p}: {value}");
        }
    }
    eprintln!("the worst piece of the draining perfusion is off by {worst:e} relative");
}

#[test]
fn the_pieces_keep_the_content_over_an_hour_on_set_10_s_arterial_tree_in_double() {
    // Set 10's arterial tree at 1000 um fed at its root with random packets for an hour of steps
    // of 0.25 s: its root inlet's shares do not sum to exactly 1, yet the route parts of every
    // packet sum to it (the cumulative prefix weights telescope), so the content keeps no part
    // of a packet that no piece shows. The pieces' amounts against the content, relative to the
    // content (not to the hour's throughput, which is ~1000 times it), within 1e-13.
    let (dt, hour) = (0.25, 3600.0);
    let (problem, flow, _) = set_10_flow_on("trees", 1000.0, THREADS);
    let graph = on_threads(THREADS, || TreeGraph::of(&problem, &flow));
    let routes = Arc::new(Routes::build(&graph).unwrap());
    let arterial: Vec<bool> = (routes.inlets.iter())
        .map(|i| i.tree == TreeId::A && !i.tissue)
        .collect();
    assert_eq!(
        arterial.iter().filter(|&&a| a).count(),
        1,
        "the arterial root"
    );
    let a = arterial.iter().position(|&a| a).unwrap();
    let inlet = &routes.inlets[a];
    let shares: f64 = (routes.routes[inlet.routes.start as usize..inlet.routes.end as usize])
        .iter()
        .map(|r| r.share)
        .sum();
    eprintln!(
        "the arterial root's {} routes: shares sum to 1 {:+e}",
        inlet.routes.len(),
        shares - 1.0
    );
    let (tissue, roots): (Vec<usize>, Vec<usize>) =
        (0..routes.inlets.len()).partition(|&i| routes.inlets[i].tissue);
    let mut delays = Delays::<f64>::new(Arc::clone(&routes), 1, dt, 0, |_, _| (0.0, 0.0));
    let mut random = SplitMix64(23);
    let steps = (hour / dt) as usize;
    let mut worst: f64 = 0.0;
    for s in 0..steps {
        let root_packets: Vec<(f64, f64)> = (roots.iter())
            .map(|&i| {
                let c = if arterial[i] { random.uniform() } else { 0.0 };
                (c * routes.inlets[i].flow * dt, c)
            })
            .collect();
        delays.begin(dt, &root_packets);
        for (o, outlet) in routes.outlets.iter().enumerate() {
            if outlet.tissue {
                let (_, units) = delays.outlet(o, 0);
                delays.take(o, 0, units);
            }
        }
        for &i in &tissue {
            delays.collect(i, 0, 0.0);
            delays.set_value(i, 0, 0.0);
        }
        delays.finish();
        if (s + 1) % 1200 == 0 {
            let content = delays.content(0).value();
            let pieces: f64 = delays.piece_amounts(0).iter().sum();
            let off = (pieces - content).abs() / content;
            worst = worst.max(off);
            assert!(
                off <= 1e-13,
                "step {s}: pieces {pieces}, content {content}, off {off:e} relative"
            );
        }
    }
    eprintln!("over {steps} steps the pieces are off the content by {worst:e} relative");
}

/// The step of the measured delays' ring slots in s, the study's.
const MEASURED_DT: f64 = 0.25;

/// The routes of each tree of the shipped bile study on set 10 at 1000 um at [`MEASURED_DT`], as
/// `tree_delays` measured them on main's code (aa99423a with the trees, Ruling T-d): the tree,
/// its terminals (the outlets of A and P, the inlets of V and B), the least, the median and the
/// largest delay in s, and the ring slots. The design's values, measured on the spike's base
/// (docs/superpowers/specs/2026-12-12-voxel-delay-trees-design.md, "The delays of every tree"),
/// agree to their digits: A 0.614, 3.537, 5.302 s and 23 slots; P 0.641, 2.394, 4.264 s and 19;
/// V 0.214, 2.569, 3.158 s and 105; B 4.204, 19.941, 28.740 s and 739.
const SET_10_DELAYS: [(TreeId, u32, [f64; 3], u64); 4] = [
    (TreeId::A, 11, [0.613630, 3.536613, 5.302424], 23),
    (TreeId::P, 11, [0.640920, 2.393688, 4.264280], 19),
    (TreeId::V, 11, [0.214299, 2.568631, 3.158376], 105),
    (TreeId::B, 11, [4.204342, 19.941297, 28.739713], 739),
];

/// The least, the median and the largest delay in s of set 10000's biliary routes from a
/// terminal to the root at 1000 um, as `tree_delays` measured them on main's code (Ruling T-d):
/// the design's 2.51, 46.1 and 709.479 s on the spike's base, which counted these routes alone.
const SET_10000_B_TO_ROOT_S: [f64; 3] = [2.508212, 46.108817, 709.478948];

/// The step at which set 10000's shortest biliary route from the tissue to the tissue, 0.483 s,
/// is lagged; at [`MEASURED_DT`] none is.
const SET_10000_LAGGED_DT: f64 = 0.5;

#[test]
fn the_routes_of_set_10_have_the_measured_delays() {
    // The bile study of set 10 at 1000 um on the CPU: per tree its terminals, its delays within
    // 1e-3 s and its ring slots at 0.25 s as measured, and no lagged route.
    let stats: Vec<_> = (bile_study_1000().iter())
        .flat_map(|(problem, flow)| {
            let graph = on_threads(THREADS, || TreeGraph::of(problem, flow));
            Routes::build(&graph).unwrap().stats(MEASURED_DT)
        })
        .collect();
    let trees: Vec<TreeId> = stats.iter().map(|s| s.tree).collect();
    assert_eq!(trees, SET_10_DELAYS.map(|(tree, ..)| tree));
    for (stats, &(tree, terminals, tau_s, ring_slots)) in stats.iter().zip(&SET_10_DELAYS) {
        eprintln!("{stats:?}");
        let ends = match tree {
            TreeId::A | TreeId::P => stats.outlets,
            _ => stats.inlets,
        };
        assert_eq!(ends, terminals, "{tree:?}: terminals");
        assert_eq!(stats.lagged, 0, "{tree:?}: lagged routes");
        for (k, (&got, want)) in stats.tau_s.iter().zip(tau_s).enumerate() {
            assert!(
                (got - want).abs() <= 1e-3,
                "{tree:?}: delay {k} is {got} s, not {want} s"
            );
        }
        assert_eq!(stats.ring_slots, ring_slots, "{tree:?}: ring slots");
    }
}

#[test]
#[ignore = "heavy: set 10000 (VOXSTRATA_VESSELS_10000), hu-gpu"]
fn set_10000_s_biliary_tree_has_feeding_terminals() {
    // The bile study on set 10000 at 1000 um: the biliary tree's 10 001 terminals drain their
    // balls and 1723 of them also feed theirs (a draining tree's terminal feeding the tissue).
    // Each of those takes a route from its ball back to its ball through its own piece, the
    // shortest 0.483 s: none is lagged at 0.25 s, one at 0.5 s. The routes to the root keep the
    // design's delays.
    let vessels = std::env::var_os("VOXSTRATA_VESSELS_10000")
        .expect("VOXSTRATA_VESSELS_10000: the directory of the vessel set 10000");
    let phases = bile_study_on(Some(Path::new(&vessels)));
    let (problem, flow) = &phases[1];
    let graph = on_threads(THREADS, || TreeGraph::of(problem, flow));
    let routes = Routes::build(&graph).unwrap();
    let feeding = |w: u32| {
        let well = &graph.wells[w as usize];
        graph.pieces[well.piece as usize].tree == TreeId::B && well.out > 0.0
    };
    let wells = (0..graph.wells.len() as u32)
        .filter(|&w| feeding(w))
        .count();
    assert_eq!(wells, 1723, "the biliary terminals that feed their balls");
    let (mut to_root, mut back) = (Vec::new(), 0);
    for (r, route) in routes.routes.iter().enumerate() {
        let inlet = routes.inlets[route.inlet as usize].end;
        match routes.outlets[route.outlet as usize].end {
            End::Root { .. } => to_root.push(route.tau),
            End::Well { well } => {
                assert_eq!(inlet, End::Well { well }, "route {r}: not back to its ball");
                assert!(feeding(well), "route {r}: well {well}");
                back += 1;
            }
        }
    }
    assert_eq!(back, wells, "the routes from a ball back to it");
    // One block per piece: a feeding terminal's inlet has two routes (back to its ball, then to
    // the root), so the root's routes are no contiguous range of the routes, but they are of
    // the root outlet's routes, the inlets upstream of a piece contiguous in depth-first order.
    let on_route = (0..routes.pieces.len())
        .filter(|&p| routes.block_offsets[p] < routes.block_offsets[p + 1])
        .count();
    eprintln!(
        "{} blocks over {on_route} pieces on a route",
        routes.blocks.len()
    );
    assert_eq!(routes.blocks.len(), on_route, "the blocks of the pieces");
    to_root.sort_by(f64::total_cmp);
    let measured = [
        to_root[0],
        to_root[to_root.len() / 2],
        to_root[to_root.len() - 1],
    ];
    eprintln!(
        "{} routes to the root: delays {measured:?} s",
        to_root.len()
    );
    assert_eq!(to_root.len(), 10_001, "the routes to the root");
    for (k, (got, want)) in measured.into_iter().zip(SET_10000_B_TO_ROOT_S).enumerate() {
        assert!(
            (got - want).abs() <= 1e-3,
            "delay {k} to the root is {got} s, not {want} s"
        );
    }
    for (dt, lagged) in [(MEASURED_DT, false), (SET_10000_LAGGED_DT, true)] {
        let stats = routes.stats(dt);
        eprintln!("at {dt} s: {stats:?}");
        let [b] = &stats[..] else {
            panic!("the bile phase's trees: {stats:?}");
        };
        assert_eq!(b.tree, TreeId::B);
        assert_eq!(b.inlets, 10_001, "the biliary tree's inlets");
        assert_eq!(b.outlets, 1724, "the root and the feeding terminals");
        assert_eq!(b.lagged >= 1, lagged, "at {dt} s: {} lagged", b.lagged);
        assert!(
            (b.tau_s[2] - SET_10000_B_TO_ROOT_S[2]).abs() <= 1.0,
            "the longest delay {} s",
            b.tau_s[2]
        );
    }
}
