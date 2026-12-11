//! The depth `D` of the sweep order of a voxel study: the number of wavefronts of its upwind
//! graph ([`SweepOrder`]), which sets the synchronizations of a sweep on a GPU.
//!
//! Usage: `sweep_depth --study PATH [--voxel-um UM] [--device cpu|cuda] [--threads N]`. Assembles
//! the study's problem (its scene's voxels at `UM` um where given), solves its perfusion on the
//! device (the CPU's threads `N`, all by default), builds the transport plan of its first field
//! with its sweep order on the host, and prints the cells, `D`, the largest and the median
//! wavefront, the time the order took within the plan's (its sort and its depth pass), and the
//! longest upwind path into a deepest cell: its tissue cells and nodes, and its runs of either.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use contracts::{MeshSource, Scene, Study};
use vessels::VesselTrees;
use voxel::perfusion::{self, PerfusionSolution};
use voxel::transport::{SweepOrder, TransportPlan};
use voxel::{CudaDevice, Device, PerfusionProblem};

/// The perfusion's relative tolerance, a run's.
const RTOL: f64 = contracts::PERFUSION_RTOL;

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
    /// The voxel size in um, else the scene's.
    voxel_um: Option<f64>,
    /// Whether the perfusion is solved on CUDA.
    cuda: bool,
    /// The threads of the CPU.
    threads: usize,
}

/// The arguments `args`.
fn parse(args: Vec<String>) -> Result<Args, String> {
    let usage = "usage: sweep_depth --study PATH [--voxel-um UM] [--device cpu|cuda] [--threads N]";
    let mut study = None;
    let mut voxel_um = None;
    let mut cuda = false;
    let mut threads = std::thread::available_parallelism().map_or(1, |n| n.get());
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
            "--threads" => {
                threads = value()?.parse().map_err(|e| format!("--threads: {e}"))?;
            }
            _ => return Err(usage.into()),
        }
    }
    Ok(Args {
        study: study.ok_or(usage)?,
        voxel_um,
        cuda,
        threads,
    })
}

/// Builds the order of the study of `args` and prints its depth.
fn run(args: Vec<String>) -> Result<(), String> {
    let args = parse(args)?;
    let error = |e: voxel::VoxelError| e.to_string();
    let study = Study::load(&args.study).map_err(|e| e.to_string())?;
    let scene = Scene::load(&study.scene).map_err(|e| e.to_string())?;
    let MeshSource::Voxels(mut spec) = scene.mesh else {
        return Err("the study's scene has no voxels".into());
    };
    if let Some(um) = args.voxel_um {
        spec.voxel_um = um;
    }
    let perfusion_spec = study.perfusion.ok_or("the study has no perfusion")?;
    let options = study.voxel.unwrap_or_default();
    let field = study.fields.first().ok_or("the study has no field")?;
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
    pool.install(|| {
        let started = Instant::now();
        let raw = VesselTrees::load(&spec.path).map_err(|e| e.to_string())?;
        let problem = PerfusionProblem::assemble(&spec, &perfusion_spec, &raw).map_err(error)?;
        drop(raw);
        let assembled = started.elapsed().as_secs_f64();
        let solving = Instant::now();
        let flow = perfusion::solve(&problem, &device, options.precision, RTOL).map_err(error)?;
        let solved = solving.elapsed().as_secs_f64();
        let planning = Instant::now();
        // The plan builds the order at its end.
        let plan = TransportPlan::new(&problem, &flow, field, &options).map_err(error)?;
        let planned = planning.elapsed().as_secs_f64();
        let order = plan.order();
        let times = order.times();
        let [nx, ny, nz] = problem.grid.dims;
        println!(
            "{} at {} um: grid {nx} x {ny} x {nz} (nx + ny + nz = {}), {} tissue cells, {} nodes, \
             {} wells; assembled in {assembled:.1} s, perfusion in {solved:.1} s, plan in \
             {planned:.1} s",
            args.study.display(),
            spec.voxel_um,
            nx + ny + nz,
            plan.tissue_cells(),
            plan.cells() - plan.tissue_cells(),
            problem.wells.wells().len(),
        );
        let mut sizes: Vec<usize> = (0..order.depth())
            .map(|d| order.wavefront(d).len())
            .collect();
        sizes.sort_unstable();
        let median = sizes.get(sizes.len() / 2).copied().unwrap_or(0);
        println!(
            "cells {}, D {}, largest wavefront {}, median wavefront {median}, order built in \
             {:.2} s (sort {:.2} s, depth {:.2} s)",
            plan.cells(),
            order.depth(),
            order.largest_wavefront(),
            times.sort + times.depth,
            times.sort,
            times.depth
        );
        let path = longest_path(&problem, &flow, &plan, order);
        let tissue = path.iter().filter(|&&c| c < plan.tissue_cells()).count();
        let runs = runs(&path, plan.tissue_cells());
        let shown: Vec<String> = (runs.iter().take(40))
            .map(|&(node, n)| format!("{}{n}", if node { "n" } else { "t" }))
            .collect();
        println!(
            "longest path: {} cells, {tissue} tissue cells, {} nodes, {} runs (t: tissue, n: \
             nodes, from the upwind end): {}{}",
            path.len(),
            path.len() - tissue,
            runs.len(),
            shown.join(" "),
            if runs.len() > shown.len() { " ..." } else { "" }
        );
        Ok(())
    })
}

/// A longest upwind path into a deepest cell of `order`, from its upwind end: from that cell, a
/// cell upwind of it one wavefront earlier at each step. The upwind cells are found from the
/// perfusion's own arrays: the tissue faces' fluxes, the edges' flows and the wells' links.
fn longest_path(
    problem: &PerfusionProblem,
    flow: &PerfusionSolution,
    plan: &TransportPlan,
    order: &SweepOrder,
) -> Vec<usize> {
    let Some(last) = order.depth().checked_sub(1) else {
        return Vec::new();
    };
    let grid = &problem.grid;
    let [nx, ny, _] = grid.dims;
    let stride = [1, nx, nx * ny];
    let tissue_cells = plan.tissue_cells();
    let mut voxel_of = vec![0usize; tissue_cells];
    for v in 0..grid.len() {
        if let Some(c) = plan.cell_of_voxel(v) {
            voxel_of[c] = v;
        }
    }
    let nodes = problem.graph.nodes.len();
    let mut edges_at: Vec<Vec<usize>> = vec![Vec::new(); nodes];
    for (e, edge) in problem.graph.edges.iter().enumerate() {
        edges_at[edge.a as usize].push(e);
        edges_at[edge.b as usize].push(e);
    }
    let mut wells_at: Vec<Vec<usize>> = vec![Vec::new(); nodes];
    for (w, well) in problem.wells.wells().iter().enumerate() {
        wells_at[well.node as usize].push(w);
    }
    let tissue = &problem.fractions;
    // The cells upwind of the cell `c`.
    let upwind = |c: usize| -> Vec<usize> {
        let mut up = Vec::new();
        if c < tissue_cells {
            let v = voxel_of[c];
            let ijk = grid.ijk(v);
            for d in 0..3 {
                if ijk[d] + 1 < grid.dims[d] && flow.face_flux[d][v] < 0.0 {
                    up.extend(plan.cell_of_voxel(v + stride[d]));
                }
                if ijk[d] > 0 && flow.face_flux[d][v - stride[d]] > 0.0 {
                    up.extend(plan.cell_of_voxel(v - stride[d]));
                }
            }
            let wells = problem.wells.wells();
            problem
                .wells
                .for_each_covering(v, tissue.tissue(v), |w, g| {
                    let node = wells[w].node as usize;
                    if g * (flow.node_pa[node] - flow.tissue_pa[v]) > 0.0 {
                        up.push(tissue_cells + node);
                    }
                });
        } else {
            let n = c - tissue_cells;
            for &e in &edges_at[n] {
                let edge = &problem.graph.edges[e];
                let q = flow.edge_flow[e];
                if edge.b as usize == n && q > 0.0 {
                    up.push(tissue_cells + edge.a as usize);
                } else if edge.a as usize == n && q < 0.0 {
                    up.push(tissue_cells + edge.b as usize);
                }
            }
            for &w in &wells_at[n] {
                let (voxels, g) = problem.wells.links(w, tissue);
                for (&v, &g) in voxels.iter().zip(&g) {
                    if g * (flow.node_pa[n] - flow.tissue_pa[v as usize]) < 0.0 {
                        up.extend(plan.cell_of_voxel(v as usize));
                    }
                }
            }
        }
        up
    };
    let mut c = order.wavefront(last)[0] as usize;
    let mut path = vec![c];
    while order.depth_of(c) > 0 {
        let d = order.depth_of(c) - 1;
        c = (upwind(c).into_iter())
            .find(|&u| order.depth_of(u) == d)
            .expect("a cell of depth d + 1 has an upwind cell of depth d");
        path.push(c);
    }
    path.reverse();
    path
}

/// The runs of tissue cells and nodes along `path` (the nodes the cells from `tissue_cells` on):
/// whether each run is of nodes, and its length.
fn runs(path: &[usize], tissue_cells: usize) -> Vec<(bool, usize)> {
    let mut runs: Vec<(bool, usize)> = Vec::new();
    for &c in path {
        let node = c >= tissue_cells;
        match runs.last_mut() {
            Some((kind, n)) if *kind == node => *n += 1,
            _ => runs.push((node, 1)),
        }
    }
    runs
}
