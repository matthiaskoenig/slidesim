//! The passes a sweep cut into slabs and blocks needs on a voxel study ([`count_crossings`]): the
//! measurement that sets the partition's default axis.
//!
//! Usage: `cut_passes --study PATH [--voxel-um UM] [--device cpu|cuda] [--threads N]
//! [--axes x,y,z] [--cards 2,3,4,5] [--blocks 1,2,4,8,16]`. Assembles the study's problem (its
//! scene's voxels at `UM` um where given), solves its perfusion on the device (the CPU's threads
//! `N`, all by default; CUDA on card 0 where it fits one card), and prints for each axis, number
//! of cards and blocks per card `K` the partition takes ([`Partition::new`], one line for each it
//! refuses): the passes (`>256` where a cell has more crossings than a byte counts), the mean of
//! the tissue cells each repeated pass revisits, and the imbalance of the slabs' tissue cells (the
//! largest over the mean). The partitions of an axis are counted together on the threads of the
//! pool, each on one.
//!
//! [`count_crossings`]: voxel::partition::passes::count_crossings

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use contracts::{MeshSource, Scene, Study};
use rayon::prelude::*;
use vessels::VesselTrees;
use voxel::partition::passes::{FlowOrder, PassCount};
use voxel::partition::{Axis, Partition, layer_weights};
use voxel::perfusion;
use voxel::{CudaDevice, Device, PerfusionProblem, VoxelError};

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
    /// The axes to cut along.
    axes: Vec<Axis>,
    /// The numbers of cards.
    cards: Vec<usize>,
    /// The numbers of blocks per card.
    blocks: Vec<usize>,
}

/// The comma-separated numbers `value` of the option `name`.
fn numbers(name: &str, value: &str) -> Result<Vec<usize>, String> {
    (value.split(','))
        .map(|n| n.trim().parse().map_err(|e| format!("{name} {value}: {e}")))
        .collect()
}

/// The arguments `args`.
fn parse(args: Vec<String>) -> Result<Args, String> {
    let usage = "usage: cut_passes --study PATH [--voxel-um UM] [--device cpu|cuda] [--threads N] \
                 [--axes x,y,z] [--cards 2,3,4,5] [--blocks 1,2,4,8,16]";
    let mut study = None;
    let mut voxel_um = None;
    let mut cuda = false;
    let mut threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut axes = Axis::ALL.to_vec();
    let mut cards = vec![2, 3, 4, 5];
    let mut blocks = vec![1, 2, 4, 8, 16];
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
            "--axes" => {
                axes = (value()?.split(','))
                    .map(|a| match a.trim() {
                        "x" => Ok(Axis::X),
                        "y" => Ok(Axis::Y),
                        "z" => Ok(Axis::Z),
                        other => Err(format!("--axes: {other} is no axis x, y or z")),
                    })
                    .collect::<Result<_, _>>()?
            }
            "--cards" => cards = numbers("--cards", &value()?)?,
            "--blocks" => blocks = numbers("--blocks", &value()?)?,
            _ => return Err(usage.into()),
        }
    }
    Ok(Args {
        study: study.ok_or(usage)?,
        voxel_um,
        cuda,
        threads,
        axes,
        cards,
        blocks,
    })
}

/// Counts the passes of the study of `args` and prints them.
fn run(args: Vec<String>) -> Result<(), String> {
    let args = parse(args)?;
    let error = |e: VoxelError| e.to_string();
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
        let ordering = Instant::now();
        let order = FlowOrder::new(&problem, &flow).map_err(error)?;
        let ordered = ordering.elapsed().as_secs_f64();
        let [nx, ny, nz] = problem.grid.dims;
        println!(
            "{} at {} um: grid {nx} x {ny} x {nz}, {} tissue cells, {} nodes; assembled in \
             {assembled:.1} s, perfusion in {solved:.1} s ({} iterations), visit sorted in \
             {ordered:.1} s",
            args.study.display(),
            spec.voxel_um,
            order.tissue_cells(),
            problem.graph.nodes.len(),
            flow.iterations,
        );
        let tissue = order.tissue_cells() as f64;
        println!("axis cards K parts passes revisited_mean revisited_mean_% imbalance count_s");
        for &axis in &args.axes {
            let weights = layer_weights(&problem, axis);
            let mut partitions = Vec::new();
            for &cards in &args.cards {
                for &blocks in &args.blocks {
                    match Partition::new(problem.grid.dims, axis, cards, blocks, &weights) {
                        Ok(p) => partitions.push(p),
                        Err(e) => println!("{} {cards} {blocks} refused: {e}", axis.letter()),
                    }
                }
            }
            let counted: Vec<Result<(PassCount, f64), VoxelError>> = (partitions.par_iter())
                .map(|partition| {
                    let counting = Instant::now();
                    let crossings = order.crossings(partition)?;
                    Ok((PassCount::of(&crossings), counting.elapsed().as_secs_f64()))
                })
                .collect();
            for (partition, counted) in partitions.iter().zip(counted) {
                let slabs: Vec<u64> = (0..partition.cards())
                    .map(|card| weights[partition.slab(card).range].iter().sum())
                    .collect();
                let largest = slabs.iter().copied().max().unwrap_or(0) as f64;
                let imbalance = largest * slabs.len() as f64 / slabs.iter().sum::<u64>() as f64;
                let line = format!(
                    "{} {} {} {}",
                    axis.letter(),
                    partition.cards(),
                    partition.blocks(),
                    partition.parts()
                );
                match counted {
                    Ok((count, seconds)) => {
                        let mean = if count.revisited.is_empty() {
                            0.0
                        } else {
                            count.revisited.iter().sum::<u64>() as f64
                                / count.revisited.len() as f64
                        };
                        println!(
                            "{line} {} {mean:.0} {:.2} {imbalance:.3} {seconds:.1}",
                            count.passes,
                            100.0 * mean / tissue,
                        );
                    }
                    // More crossings into a cell than a byte counts: more than 256 passes.
                    Err(VoxelError::Capacity { .. }) => {
                        println!("{line} >256 - - {imbalance:.3} -");
                    }
                    Err(e) => return Err(error(e)),
                }
            }
        }
        Ok(())
    })
}
