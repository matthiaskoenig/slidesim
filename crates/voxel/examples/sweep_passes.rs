//! The passes a sweep cut into slabs and blocks takes with the data of a run
//! ([`PartedSweep`]): each step of the study's transport emulated on the CPU, repeating every
//! part's sweep until no value read across a cut changes ([`PartedSweep::passes`], computed where
//! a pass's values differ from the one-card step's; the tests check that its passes are those of
//! the full passes and that these settle on the one-card bits).
//!
//! Usage: `sweep_passes --study PATH [--voxel-um UM] [--device cpu|cuda] [--threads N]
//! [--precision single|double] [--axes x,y] [--cards 2,3,4,5] [--blocks AXIS:CARDS:K,..]
//! [--end S] [--dense S] [--every N] [--steps K,..] [--csv PATH]`. Assembles the study's problem,
//! solves its perfusion on the device (in the precision, as a run in it does), builds the plan
//! of its first field with the study's step and steps it from time 0 to `--end` (the study's end
//! by default) on the CPU in the precision. The partitions are each axis with each number of
//! cards (`K = 1`) and the `--blocks` ones; a step is measured where it starts before `--dense`
//! s, or is every `--every`-th, or is listed in `--steps` (0 from the first), and each partition
//! then takes its passes from the step's start. It prints per partition the passes over the
//! measured steps (min, mean, max and the times of the steps of the most), the same for a stop
//! after the first pass whose largest relative change of a cut value is below `2^-24`, and the
//! changes pass by pass of the step of the most passes; `--csv` writes a line per measured step
//! and partition. The partitions of a step are counted together on the threads of the pool.

use std::fmt::Write as _;
use std::io::Write as _;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use contracts::{MeshSource, Precision, Scene, Study};
use rayon::prelude::*;
use vessels::VesselTrees;
use voxel::partition::emulate::{PartedSweep, PassScratch, StepPasses};
use voxel::partition::{Axis, Partition, layer_weights};
use voxel::perfusion;
use voxel::transport::TransportPlan;
use voxel::{CudaDevice, Device, PerfusionProblem, VoxelError};

/// The perfusion's relative tolerance, a run's.
const RTOL: f64 = contracts::PERFUSION_RTOL;

/// The tolerance stop: the largest relative change of a cut value below half a `float` ulp.
const TOLERANCE: f64 = 1.0 / (1u64 << 24) as f64;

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
    /// The precision of the emulated sweep.
    precision: Precision,
    /// The axes cut along.
    axes: Vec<Axis>,
    /// The numbers of cards, each with one block.
    cards: Vec<usize>,
    /// The partitions with blocks: axis, cards, blocks.
    blocks: Vec<(Axis, usize, usize)>,
    /// The time to step to in s, else the study's end.
    end: Option<f64>,
    /// The steps starting before this time in s are all measured.
    dense: f64,
    /// Every this many steps one is measured after `dense`.
    every: usize,
    /// Steps measured besides.
    steps: Vec<usize>,
    /// A file to write a line per measured step and partition to.
    csv: Option<PathBuf>,
}

/// The axis of the letter `a`.
fn axis(a: &str) -> Result<Axis, String> {
    match a.trim() {
        "x" => Ok(Axis::X),
        "y" => Ok(Axis::Y),
        "z" => Ok(Axis::Z),
        other => Err(format!("{other} is no axis x, y or z")),
    }
}

/// The comma-separated numbers `value` of the option `name`.
fn numbers(name: &str, value: &str) -> Result<Vec<usize>, String> {
    (value.split(','))
        .map(|n| n.trim().parse().map_err(|e| format!("{name} {value}: {e}")))
        .collect()
}

/// The arguments `args`.
fn parse(args: Vec<String>) -> Result<Args, String> {
    let usage = "usage: sweep_passes --study PATH [--voxel-um UM] [--device cpu|cuda] \
                 [--threads N] [--precision single|double] [--axes x,y] [--cards 2,3,4,5] \
                 [--blocks AXIS:CARDS:K,..] [--end S] [--dense S] [--every N] [--steps K,..] \
                 [--csv PATH]";
    let number = |name: &str, v: String| -> Result<f64, String> {
        v.parse::<f64>().map_err(|e| format!("{name}: {e}"))
    };
    let mut parsed = Args {
        study: PathBuf::new(),
        voxel_um: None,
        cuda: false,
        threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
        precision: Precision::Single,
        axes: vec![Axis::X, Axis::Y],
        cards: vec![2, 3, 4, 5],
        blocks: Vec::new(),
        end: None,
        dense: f64::INFINITY,
        every: 1,
        steps: Vec::new(),
        csv: None,
    };
    let mut study = None;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(usage.to_string());
        match arg.as_str() {
            "--study" => study = Some(PathBuf::from(value()?)),
            "--voxel-um" => parsed.voxel_um = Some(number("--voxel-um", value()?)?),
            "--device" => {
                parsed.cuda = match value()?.as_str() {
                    "cpu" => false,
                    "cuda" => true,
                    other => return Err(format!("--device {other}: cpu or cuda; {usage}")),
                }
            }
            "--threads" => {
                parsed.threads = value()?.parse().map_err(|e| format!("--threads: {e}"))?;
            }
            "--precision" => {
                parsed.precision = match value()?.as_str() {
                    "single" => Precision::Single,
                    "double" => Precision::Double,
                    other => return Err(format!("--precision {other}: single or double")),
                }
            }
            "--axes" => {
                parsed.axes = (value()?.split(',')).map(axis).collect::<Result<_, _>>()?;
            }
            "--cards" => parsed.cards = numbers("--cards", &value()?)?,
            "--blocks" => {
                parsed.blocks = (value()?.split(','))
                    .map(|spec| {
                        let parts: Vec<&str> = spec.split(':').collect();
                        let [a, c, k] = parts[..] else {
                            return Err(format!("--blocks {spec}: AXIS:CARDS:K"));
                        };
                        let n = |s: &str| s.parse::<usize>().map_err(|e| format!("{spec}: {e}"));
                        Ok((axis(a)?, n(c)?, n(k)?))
                    })
                    .collect::<Result<_, _>>()?
            }
            "--end" => parsed.end = Some(number("--end", value()?)?),
            "--dense" => parsed.dense = number("--dense", value()?)?,
            "--every" => parsed.every = value()?.parse().map_err(|e| format!("--every: {e}"))?,
            "--steps" => parsed.steps = numbers("--steps", &value()?)?,
            "--csv" => parsed.csv = Some(PathBuf::from(value()?)),
            _ => return Err(usage.into()),
        }
    }
    parsed.study = study.ok_or(usage)?;
    Ok(parsed)
}

/// What a partition's measured steps gave.
#[derive(Default)]
struct Record {
    /// The passes of each measured step, with its time.
    passes: Vec<(f64, u32)>,
    /// The passes of each measured step with the tolerance stop.
    within: Vec<u32>,
    /// The step of the most passes.
    most: Option<StepPasses>,
}

/// Min, mean and max of `xs`.
fn stats(xs: impl Iterator<Item = u32> + Clone) -> (u32, f64, u32) {
    let n = xs.clone().count().max(1) as f64;
    let min = xs.clone().min().unwrap_or(0);
    let max = xs.clone().max().unwrap_or(0);
    let mean = xs.map(f64::from).sum::<f64>() / n;
    (min, mean, max)
}

/// Emulates the study of `args` and prints the passes.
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
    let options = study.voxel.clone().unwrap_or_default();
    let field = study.fields.first().ok_or("the study has no field")?;
    let time = &study.time;
    let (dt, end) = (time.dt, args.end.unwrap_or(time.end));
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
        let flow = perfusion::solve(&problem, &device, args.precision, RTOL).map_err(error)?;
        let plan = TransportPlan::new(&problem, &flow, field, &options)
            .and_then(|p| p.with_step(dt))
            .map_err(error)?;
        drop(flow);
        let dims = problem.grid.dims;
        let mut partitions = Vec::new();
        for &a in &args.axes {
            let weights = layer_weights(&problem, a);
            for &cards in &args.cards {
                partitions.push(Partition::new(dims, a, cards, 1, &weights).map_err(error)?);
            }
        }
        for &(a, cards, k) in &args.blocks {
            let weights = layer_weights(&problem, a);
            partitions.push(Partition::new(dims, a, cards, k, &weights).map_err(error)?);
        }
        let whole_partition = Partition::whole(dims);
        let whole = PartedSweep::new(&plan, &whole_partition, args.precision).map_err(error)?;
        let sweeps: Vec<PartedSweep> = (partitions.iter())
            .map(|p| PartedSweep::new(&plan, p, args.precision))
            .collect::<Result<_, _>>()
            .map_err(error)?;
        let name = |p: &Partition| format!("{} {} {}", p.axis().letter(), p.cards(), p.blocks());
        println!(
            "{} at {} um, {:?}: {} cells, depth {}, dt {dt} s to {end} s; set up in {:.1} s",
            args.study.display(),
            spec.voxel_um,
            args.precision,
            plan.cells(),
            plan.order().depth(),
            started.elapsed().as_secs_f64()
        );
        for (p, s) in partitions.iter().zip(&sweeps) {
            println!("partition {}: {} cut values", name(p), s.cut_values());
        }
        let mut csv = match &args.csv {
            Some(path) => Some(std::fs::File::create(path).map_err(|e| e.to_string())?),
            None => None,
        };
        // A scratch per partition: the partitions of a step are counted together on the pool.
        let mut scratches: Vec<PassScratch> = (sweeps.iter())
            .map(|s| PassScratch::new(s.slots(), plan.order().depth()))
            .collect();
        let mut records: Vec<Record> = partitions.iter().map(|_| Record::default()).collect();
        let mut state = whole.initial();
        let steps = (end / dt).round() as usize;
        let stepping = Instant::now();
        for k in 0..steps {
            let t = k as f64 * dt;
            let measured = t < args.dense || k % args.every == 0 || args.steps.contains(&k);
            if measured {
                // The passes count the sweep's, which the one-card sweep's values decide.
                let (swept, _) = whole.sweep(&state, t, dt).map_err(error)?;
                let counted: Vec<Result<StepPasses, VoxelError>> = (sweeps.par_iter())
                    .zip(scratches.par_iter_mut())
                    .map(|(sweep, scratch)| sweep.passes(scratch, &state, &swept, t, dt))
                    .collect();
                for ((p, passes), record) in partitions.iter().zip(counted).zip(&mut records) {
                    let passes = passes.map_err(error)?;
                    let within = passes.within(TOLERANCE);
                    if let Some(file) = &mut csv {
                        let mut line = format!("{k},{t},{},{},{within}", name(p), passes.passes);
                        for c in &passes.changes {
                            let _ = write!(line, ",{:.3e}:{:.3e}", c.abs, c.rel);
                        }
                        writeln!(file, "{line}").map_err(|e| e.to_string())?;
                    }
                    record.passes.push((t, passes.passes));
                    record.within.push(within);
                    if record
                        .most
                        .as_ref()
                        .is_none_or(|m| passes.passes > m.passes)
                    {
                        record.most = Some(passes);
                    }
                }
            }
            state = whole.step(&state, t, dt).map_err(error)?.0;
            if (k + 1) % 100 == 0 {
                eprintln!(
                    "step {} of {steps}, {:.0} s",
                    k + 1,
                    stepping.elapsed().as_secs_f64()
                );
            }
        }
        println!(
            "stepped {steps} steps in {:.0} s",
            stepping.elapsed().as_secs_f64()
        );
        println!(
            "partition measured passes_min passes_mean passes_max tol_min tol_mean tol_max \
             times_of_max"
        );
        for (p, record) in partitions.iter().zip(&records) {
            let (min, mean, max) = stats(record.passes.iter().map(|&(_, n)| n));
            let (tmin, tmean, tmax) = stats(record.within.iter().copied());
            let at: Vec<String> = (record.passes.iter())
                .filter(|&&(_, n)| n == max)
                .take(8)
                .map(|&(t, _)| format!("{t}"))
                .collect();
            println!(
                "{} {} {min} {mean:.2} {max} {tmin} {tmean:.2} {tmax} {}",
                name(p),
                record.passes.len(),
                at.join(",")
            );
        }
        for (p, record) in partitions.iter().zip(&records) {
            if let Some(most) = &record.most {
                let changes: Vec<String> = (most.changes.iter())
                    .map(|c| format!("{:.2e}/{:.2e}", c.abs, c.rel))
                    .collect();
                println!(
                    "decay {} (abs/rel per pass): {}",
                    name(p),
                    changes.join(" ")
                );
            }
        }
        Ok(())
    })
}
