//! The chain of a step without the trees: the measurement that decides whether the trees are
//! swept apart from the tissue ([`Partition::trees_apart`]) or kept in the chain with runs of
//! nodes ([`SweepOrder::with_node_runs`]).
//!
//! Usage: `tree_split --study PATH --voxel-um UM [--device cpu|cuda] [--threads N]
//! [--steps LIST] [--fit A_US:B_NS,..] [--fronts PATH]`. Assembles the study's problem at `UM`
//! um, solves its perfusion on the device (the CPU's threads `N`, all by default; CUDA on card
//! 0) in the study's precision, builds the plan of its first field with the study's step and
//! prints:
//!
//! - the fronts of today's chain (the plan's order), of the tissue alone
//!   ([`SweepOrder::of_tissue`]), of each tree alone ([`SweepOrder::of_tree`]) and of the A and
//!   P trees together, and with runs of nodes ([`SweepOrder::with_node_runs`], whole subtrees)
//!   and with runs along the trees' chains alone ([`SweepOrder::with_node_chains`]), with their
//!   longest runs (the cells one thread sweeps one after the other);
//! - the well links against the split's order ([`FlowOrder::tree_links`]): ball voxels draining
//!   into A and P nodes, V nodes feeding ball voxels;
//! - the structural passes of the one-card split ([`count_crossings`]) and the tissue cells each
//!   repeated pass revisits;
//! - the passes on data ([`PartedSweep`] of the one-card split in the study's precision,
//!   measured at the steps `LIST`, comma-separated step numbers or ranges `a-b` counted from 0;
//!   by default every step of the first 5 s and the steps at 30 and 120 s): their maximum and
//!   mean, and the cells each repeated pass computes. The state before a measured step is the
//!   emulated chain's, stepped from 0 on the CPU, or with `--device cuda` the device's
//!   transport's (the table of the links), advanced from 0 to the step and set into the
//!   emulation ([`PartedSweep::with_values`]);
//! - the modelled chains ([`chain_model`], `sum (a + b c)` over the fronts, for each fit
//!   `a:b` of `--fit`, by default the walked chain's after the walk's levers): today's; the
//!   split's with whole-part repeats (the mean passes times the A and P trees' and the tissue's
//!   fronts, the V tree's once or in every pass where a V node feeds the tissue); the split's
//!   with each repeat starting at the first front of each part that reads a changed value (from
//!   the cells the passes compute, an upper bound); and with node runs and node chains, each
//!   with the serial cost per node `s` at which its chain takes today's time (a front with a
//!   run of `L` nodes taking `a + max(b c, s (L - 1))`).
//!
//! `--fronts` writes the cells of each front of each order and its longest run of nodes, a
//! line `order,front,cells,longest` each (`today`, `tissue`, `A`, `P`, `V`, `B`, `runs`,
//! `chains`; `longest` 1 outside the runs' orders), for the fit of a traced chain.
//!
//! [`count_crossings`]: voxel::partition::passes::count_crossings

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use contracts::VoxelWellLinks;
use contracts::{MeshSource, Scene, Study};
use vessels::{TreeId, VesselTrees};
use voxel::partition::Partition;
use voxel::partition::emulate::{PartedSweep, PassScratch};
use voxel::partition::passes::{FlowOrder, PassCount};
use voxel::perfusion;
use voxel::perfusion::DevicePerfusion;
use voxel::transport::{DeviceFlows, SweepOrder, Transport, TransportPlan, chain_model};
use voxel::{CudaDevice, Device, PerfusionProblem, VoxelError};

/// The perfusion's relative tolerance, a run's.
const RTOL: f64 = 1e-10;

/// The fit of a wavefront's time `a + b c` of the walked chain after the walk's levers (set 1000
/// trees at 100 um on the calibrated perfusion, RTX 4090, `docs/methods/voxel/transport.md`,
/// "The trees and the chain"): `a` in us, `b` in ns.
const WALKED_FIT: (f64, f64) = (8.13, 0.419);

fn main() -> ExitCode {
    match run(std::env::args().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

/// The arguments of the example.
struct Args {
    /// The study.
    study: PathBuf,
    /// The voxel size in um.
    voxel_um: f64,
    /// Whether the perfusion is solved on CUDA.
    cuda: bool,
    /// The threads of the CPU.
    threads: usize,
    /// The steps whose passes are measured, counted from 0; `None` for the default.
    steps: Option<Vec<usize>>,
    /// The fits `(a, b)` of a wavefront's time, `a` in us and `b` in ns.
    fits: Vec<(f64, f64)>,
    /// Where the fronts of the orders are written.
    fronts: Option<PathBuf>,
}

/// The time (ms) of a chain whose fronts hold `fronts[d]` cells, the longest run of nodes of
/// front `d` `longest[d]` of them, where a run's node after its first costs `s_ns`:
/// `sum_d (a + max(b c_d, s (L_d - 1)))`.
fn chain_with_runs(a_us: f64, b_ns: f64, fronts: &[u64], longest: &[usize], s_ns: f64) -> f64 {
    let fronts = fronts.iter().zip(longest);
    let us: f64 = fronts
        .map(|(&c, &l)| a_us + (b_ns * c as f64).max(s_ns * (l - 1) as f64) * 1e-3)
        .sum();
    us * 1e-3
}

/// The serial cost per node (ns) at which [`chain_with_runs`] takes `target_ms`: 0 where the
/// runs take more even without it, infinity where no cost reaches it.
fn break_even(a_us: f64, b_ns: f64, fronts: &[u64], longest: &[usize], target_ms: f64) -> f64 {
    let time = |s| chain_with_runs(a_us, b_ns, fronts, longest, s);
    if time(0.0) >= target_ms {
        return 0.0;
    }
    let (mut low, mut high) = (0.0, 1e7);
    if time(high) < target_ms {
        return f64::INFINITY;
    }
    for _ in 0..100 {
        let mid = 0.5 * (low + high);
        if time(mid) < target_ms {
            low = mid;
        } else {
            high = mid;
        }
    }
    low
}

/// The steps of `value`: comma-separated numbers or ranges `a-b`.
fn steps(value: &str) -> Result<Vec<usize>, String> {
    let mut steps = Vec::new();
    for item in value.split(',') {
        let number =
            |s: &str| (s.trim().parse::<usize>()).map_err(|e| format!("--steps {value}: {e}"));
        match item.split_once('-') {
            Some((a, b)) => steps.extend(number(a)?..=number(b)?),
            None => steps.push(number(item)?),
        }
    }
    steps.sort_unstable();
    steps.dedup();
    Ok(steps)
}

/// The fits of `value`: comma-separated `a:b`.
fn fits(value: &str) -> Result<Vec<(f64, f64)>, String> {
    (value.split(','))
        .map(|fit| {
            let (a, b) = (fit.split_once(':')).ok_or(format!("--fit {fit}: a:b"))?;
            let number =
                |s: &str| (s.trim().parse::<f64>()).map_err(|e| format!("--fit {fit}: {e}"));
            Ok((number(a)?, number(b)?))
        })
        .collect()
}

/// The arguments `args`.
fn parse(args: Vec<String>) -> Result<Args, String> {
    let usage = "usage: tree_split --study PATH --voxel-um UM [--device cpu|cuda] [--threads N] \
                 [--steps LIST] [--fit A_US:B_NS,..] [--fronts PATH]";
    let mut study = None;
    let mut voxel_um = None;
    let mut cuda = false;
    let mut threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut chosen = None;
    let mut fit = vec![WALKED_FIT];
    let mut fronts = None;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(usage.to_string());
        match arg.as_str() {
            "--study" => study = Some(PathBuf::from(value()?)),
            "--voxel-um" => {
                voxel_um = Some(
                    value()?
                        .parse::<f64>()
                        .map_err(|e| format!("--voxel-um: {e}"))?,
                )
            }
            "--device" => {
                cuda = match value()?.as_str() {
                    "cpu" => false,
                    "cuda" => true,
                    other => return Err(format!("--device {other}: cpu or cuda; {usage}")),
                }
            }
            "--threads" => threads = value()?.parse().map_err(|e| format!("--threads: {e}"))?,
            "--steps" => chosen = Some(steps(&value()?)?),
            "--fit" => fit = fits(&value()?)?,
            "--fronts" => fronts = Some(PathBuf::from(value()?)),
            _ => return Err(usage.into()),
        }
    }
    Ok(Args {
        study: study.ok_or(usage)?,
        voxel_um: voxel_um.ok_or(usage)?,
        cuda,
        threads,
        steps: chosen,
        fits: fit,
        fronts,
    })
}

/// The part of a pass a cell is swept in with the trees apart: the A and P trees, the tissue,
/// the other trees.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Part {
    /// The A and P trees, before the tissue.
    Inflow,
    /// The tissue.
    Tissue,
    /// The V tree (and the B tree), after the tissue.
    Draining,
}

/// The fronts of `order`, its cells, its largest front and its chain modelled by each fit.
fn describe(name: &str, fronts: &[u64], fits: &[(f64, f64)]) {
    let cells: u64 = fronts.iter().sum();
    let largest = fronts.iter().copied().max().unwrap_or(0);
    let models: Vec<String> = (fits.iter())
        .map(|&(a, b)| format!("{:.1}", chain_model(a, b, fronts)))
        .collect();
    println!(
        "{name}: {} fronts, {cells} cells, largest {largest}, chain {} ms",
        fronts.len(),
        models.join(" / ")
    );
}

/// The fronts of the A and P trees swept together: front `d` holds both trees' fronts `d`.
fn merged(a: &[u64], b: &[u64]) -> Vec<u64> {
    (0..a.len().max(b.len()))
        .map(|d| a.get(d).copied().unwrap_or(0) + b.get(d).copied().unwrap_or(0))
        .collect()
}

/// Measures the study of `args` and prints it.
fn run(args: Vec<String>) -> Result<(), String> {
    let args = parse(args)?;
    let error = |e: VoxelError| e.to_string();
    let study = Study::load(&args.study).map_err(|e| e.to_string())?;
    let scene = Scene::load(&study.scene).map_err(|e| e.to_string())?;
    let MeshSource::Voxels(mut spec) = scene.mesh else {
        return Err("the study's scene has no voxels".into());
    };
    spec.voxel_um = args.voxel_um;
    let perfusion_spec = study.perfusion.ok_or("the study has no perfusion")?;
    let options = study.voxel.clone().unwrap_or_default();
    let field = study.fields.first().ok_or("the study has no field")?;
    let dt = study.time.dt;
    let device = if args.cuda {
        Device::Cuda(CudaDevice::open(0).map_err(error)?)
    } else {
        Device::Cpu {
            threads: args.threads,
        }
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build()
        .map_err(|e| e.to_string())?;
    let fits = &args.fits;
    pool.install(|| {
        let started = Instant::now();
        let raw = VesselTrees::load(&spec.path).map_err(|e| e.to_string())?;
        let problem = PerfusionProblem::assemble(&spec, &perfusion_spec, &raw).map_err(error)?;
        drop(raw);
        let flow = perfusion::solve(&problem, &device, options.precision, RTOL).map_err(error)?;
        let plan = TransportPlan::new(&problem, &flow, field, &options)
            .and_then(|p| p.with_step(dt))
            .map_err(error)?;
        // On a card the states before the measured steps are its transport's.
        let mut on_card = match &device {
            Device::Cuda(card) => {
                let perfusion = DevicePerfusion::upload(&problem, &flow, card)
                    .map_err(error)?
                    .with_precision(options.precision);
                let flows = DeviceFlows::build(&problem, perfusion, card, VoxelWellLinks::Table)
                    .map_err(error)?;
                let transport =
                    Transport::on_device(&flows, &problem, field, &options, dt, options.precision)
                        .map_err(error)?;
                Some((flows, transport))
            }
            Device::Cpu { .. } => None,
        };
        let [nx, ny, nz] = problem.grid.dims;
        let tissue_cells = plan.tissue_cells();
        let nodes = plan.cells() - tissue_cells;
        println!(
            "{} at {} um, {:?}: grid {nx} x {ny} x {nz}, {tissue_cells} tissue cells, {nodes} \
             nodes, dt {dt} s; set up in {:.1} s; fits (a us, b ns) {fits:?}",
            args.study.display(),
            spec.voxel_um,
            options.precision,
            started.elapsed().as_secs_f64()
        );

        // The orders.
        let ordering = Instant::now();
        let today = plan.order().wavefront_sizes();
        describe("today", &today, fits);
        let tissue = SweepOrder::of_tissue(&plan, &flow).map_err(error)?;
        let tissue_fronts = tissue.wavefront_sizes();
        describe("tissue", &tissue_fronts, fits);
        let trees: Vec<(TreeId, SweepOrder)> = [TreeId::A, TreeId::P, TreeId::V, TreeId::B]
            .into_iter()
            .map(|t| SweepOrder::of_tree(&plan, &flow, t).map(|o| (t, o)))
            .collect::<Result<_, _>>()
            .map_err(error)?;
        let fronts_of = |t: TreeId| {
            let order = &trees.iter().find(|(u, _)| *u == t).expect("each tree").1;
            order.wavefront_sizes()
        };
        for (t, order) in &trees {
            if !order.cells().is_empty() {
                describe(
                    &format!("tree {}", t.letter()),
                    &order.wavefront_sizes(),
                    fits,
                );
            }
        }
        let inflow_fronts = merged(&fronts_of(TreeId::A), &fronts_of(TreeId::P));
        describe("trees A and P together", &inflow_fronts, fits);
        let draining_fronts = merged(&fronts_of(TreeId::V), &fronts_of(TreeId::B));
        // The orders with runs of nodes: subtrees and chains. The cells of each front, and the
        // cells one thread sweeps after one another beyond the first of each front's longest run.
        let mut run_orders: Vec<(&str, Vec<u64>, Vec<usize>)> = Vec::new();
        for (name, chains) in [("node runs", false), ("node chains", true)] {
            let runs = match chains {
                false => SweepOrder::with_node_runs(&plan, &flow),
                true => SweepOrder::with_node_chains(&plan, &flow),
            }
            .map_err(error)?;
            let fronts = runs.wavefront_sizes();
            describe(name, &fronts, fits);
            let longest = runs.longest_runs();
            let beyond: usize = longest.iter().map(|&l| l - 1).sum();
            let multi = runs.node_runs().iter().filter(|r| r.len() > 1).count();
            println!(
                "{name}: {} runs ({multi} of more than one node), the longest {} nodes; the \
                 longest runs of the fronts hold {beyond} cells beyond their first",
                runs.node_runs().len(),
                longest.iter().max().copied().unwrap_or(0),
            );
            run_orders.push((name, fronts, longest));
        }
        println!("ordered in {:.1} s", ordering.elapsed().as_secs_f64());

        if let Some(path) = &args.fronts {
            let mut lines = String::new();
            let mut write = |name: &str, fronts: &[u64], longest: Option<&[usize]>| {
                for (d, c) in fronts.iter().enumerate() {
                    let l = longest.map_or(1, |l| l[d]);
                    lines.push_str(&format!("{name},{d},{c},{l}\n"));
                }
            };
            write("today", &today, None);
            write("tissue", &tissue_fronts, None);
            for (t, order) in &trees {
                write(t.letter(), &order.wavefront_sizes(), None);
            }
            write("runs", &run_orders[0].1, Some(&run_orders[0].2));
            write("chains", &run_orders[1].1, Some(&run_orders[1].2));
            std::fs::write(path, lines).map_err(|e| e.to_string())?;
        }

        // The links against the split's order and its structural passes.
        let counting = Instant::now();
        let flow_order = FlowOrder::new(&problem, &flow).map_err(error)?;
        let links = flow_order.tree_links();
        let share = |n: u64| 100.0 * n as f64 / links.links.max(1) as f64;
        println!(
            "links: {} well links; {} drain into {} A and P nodes ({:.4} %); {} from {} V nodes \
             feed the tissue ({:.4} %)",
            links.links,
            links.into_inflow_nodes,
            links.inflow_nodes_drained,
            share(links.into_inflow_nodes),
            links.from_draining_nodes,
            links.draining_nodes_feeding,
            share(links.from_draining_nodes),
        );
        let split = Partition::whole(problem.grid.dims).trees_apart();
        let count = PassCount::of(&flow_order.crossings(&split).map_err(error)?);
        drop(flow_order);
        println!(
            "structural passes: {}, revisited by each repeated pass {:?} of {tissue_cells} tissue \
             cells; counted in {:.1} s",
            count.passes,
            count.revisited,
            counting.elapsed().as_secs_f64()
        );
        let draining_in_passes = links.draining_nodes_feeding > 0;
        drop(flow);

        // The passes on data.
        let precision = options.precision;
        let chain_partition = Partition::whole(problem.grid.dims);
        let chain = PartedSweep::new(&plan, &chain_partition, precision).map_err(error)?;
        let apart = PartedSweep::new(&plan, &split, precision).map_err(error)?;
        let mut scratch = PassScratch::new(apart.slots(), plan.order().depth());
        // Each cell's part of a pass and its depth in its part's own order.
        let part_of = |c: usize| {
            if c < tissue_cells {
                Part::Tissue
            } else if voxel::partition::swept_before(plan.node_tree(c - tissue_cells)) {
                Part::Inflow
            } else {
                Part::Draining
            }
        };
        let own_depth = |c: usize| {
            if c < tissue_cells {
                tissue.depth_of(c)
            } else {
                let tree = plan.node_tree(c - tissue_cells);
                let order = &trees.iter().find(|(u, _)| *u == tree).expect("each tree").1;
                order.depth_of(c)
            }
        };
        let measured = match &args.steps {
            Some(steps) => steps.clone(),
            None => {
                let at = |s: f64| (s / dt).round() as usize;
                let mut steps: Vec<usize> = (0..at(5.0)).collect();
                steps.extend([at(30.0), at(120.0)]);
                steps
            }
        };
        let last = measured.iter().copied().max().unwrap_or(0);
        let parts = [Part::Inflow, Part::Tissue, Part::Draining];
        let part_fronts = [&inflow_fronts, &tissue_fronts, &draining_fronts];
        // The modelled chain of a step of the split with repeats from each part's first front
        // reading a changed value, by fit; the passes and the cells computed in each pass.
        let mut partial = vec![0.0f64; fits.len()];
        let mut passes = Vec::new();
        let mut computed_cells: Vec<Vec<u64>> = Vec::new();
        let mut state = chain.initial();
        let stepping = Instant::now();
        for k in 0..=last {
            let t = k as f64 * dt;
            if on_card.is_some() && !measured.contains(&k) {
                continue;
            }
            if let Some((_, transport)) = &mut on_card {
                if k > 0 {
                    transport.advance(t).map_err(error)?;
                }
                state = chain.with_values(transport.state().map_err(error)?);
            }
            let (next, _) = chain.step(&state, t, dt).map_err(error)?;
            if measured.contains(&k) {
                // The least own depth of the cells each pass computes, by part, and their count.
                let mut least: Vec<[u32; 3]> = Vec::new();
                let mut cells: Vec<u64> = Vec::new();
                let step = apart
                    .passes_with(&mut scratch, &state, &next, t, dt, |pass, c| {
                        let pass = pass as usize;
                        if least.len() < pass {
                            least.resize(pass, [u32::MAX; 3]);
                            cells.resize(pass, 0);
                        }
                        let i = parts.iter().position(|&p| p == part_of(c)).expect("a part");
                        let at = &mut least[pass - 1][i];
                        *at = (*at).min(own_depth(c));
                        cells[pass - 1] += 1;
                    })
                    .map_err(error)?;
                let n = step.passes as usize;
                least.resize(n, [u32::MAX; 3]);
                cells.resize(n, 0);
                for (f, &(a, b)) in fits.iter().enumerate() {
                    let mut time = 0.0;
                    for pass in 0..n {
                        for (i, fronts) in part_fronts.iter().enumerate() {
                            let in_passes = parts[i] != Part::Draining || draining_in_passes;
                            if pass == 0 {
                                // The first pass sweeps every part whole, the V tree once
                                // where it feeds no tissue.
                                time += chain_model(a, b, fronts);
                            } else if in_passes {
                                // From the first front of the part a cell this pass or the
                                // pass before computes.
                                let from = least[pass][i].min(least[pass - 1][i]) as usize;
                                time += chain_model(a, b, &fronts[from.min(fronts.len())..]);
                            }
                        }
                    }
                    partial[f] += time;
                }
                println!(
                    "step {k} (t {t} s): {} passes, cells computed by pass {:?}",
                    step.passes, cells
                );
                passes.push(step.passes);
                computed_cells.push(cells);
            }
            state = next;
        }
        let steps_measured = passes.len().max(1) as f64;
        let mean = passes.iter().map(|&p| f64::from(p)).sum::<f64>() / steps_measured;
        let most = passes.iter().copied().max().unwrap_or(0);
        println!(
            "passes on data over {} steps: max {most}, mean {mean:.3}; stepped to step {last} in \
             {:.0} s",
            passes.len(),
            stepping.elapsed().as_secs_f64()
        );
        // The mean cells each repeated pass computes.
        let repeats = computed_cells.iter().map(Vec::len).max().unwrap_or(0);
        let revisits: Vec<String> = (1..repeats)
            .map(|p| {
                let sum: u64 = computed_cells.iter().filter_map(|c| c.get(p)).sum();
                format!("{:.0}", sum as f64 / steps_measured)
            })
            .collect();
        println!(
            "cells each repeated pass computes (mean over the measured steps): [{}]",
            revisits.join(", ")
        );
        println!(
            "model (a us, b ns): today, split whole-part repeats, split from the first front \
             read, node runs, node chains (ms); the runs with the serial cost per node `s` at \
             which they take today's time"
        );
        for (f, &(a, b)) in fits.iter().enumerate() {
            let inflow = chain_model(a, b, &inflow_fronts);
            let tissue = chain_model(a, b, &tissue_fronts);
            let draining = chain_model(a, b, &draining_fronts);
            let draining_passes = if draining_in_passes { mean } else { 1.0 };
            let whole = mean * (inflow + tissue) + draining_passes * draining;
            // A front with a run of `L` nodes takes `a + max(b c, s (L - 1))`: the run's thread
            // sweeps its nodes one after the other at `s` each, beside the front's other cells.
            // The serial cost `s` at which the runs' chain equals today's.
            let today_ms = chain_model(a, b, &today);
            let runs: Vec<String> = (run_orders.iter())
                .map(|(_, fronts, longest)| {
                    let model = chain_model(a, b, fronts);
                    let even = break_even(a, b, fronts, longest, today_ms);
                    format!("{model:.1} (even at s {even:.0} ns)")
                })
                .collect();
            println!(
                "{a}:{b}: {today_ms:.1}, {whole:.1}, {:.1}, {}",
                partial[f] / steps_measured,
                runs.join(", "),
            );
        }
        Ok(())
    })
}
