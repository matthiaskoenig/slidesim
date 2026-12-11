//! The time of a step of the transport on the CPU (the whole grid, the production fallback and
//! the reference), for comparing two builds of the sweep.
//!
//! Usage: `cpu_step_timing --study PATH [--voxel-um UM] [--threads N] [--warm N] [--steps N]`.
//! Assembles the study's problem at the voxel size (the scene's by default), solves its perfusion
//! on the CPU in double, builds the plan of its first field with the study's options and step,
//! takes `--warm` steps (5 by default), then times `--steps` steps (40 by default) and prints
//! the mean step in ms and an FNV-1a hash of the state, which tells whether two builds step the
//! same bits.
//!
//! The method of Task 8b of scale-up A (`.superpowers` ledger, the CPU sweep against main): one
//! release build of this example per tree, each in its own target dir, uninstrumented; on a
//! quiet machine (hu-gpu's EPYC: 4 cores of one NUMA node that `top` shows idle), the builds
//! alternated within a round and their order reversed every other round, at least 5 rounds, the
//! medians compared. On set 10 at 400 um and 4 threads the runs of a build spread by about
//! 1 ms; a shared, loaded workstation gives outliers of several times the step. For example:
//!
//! ```text
//! for round in 1 2 3 4 5 6 7 8; do
//!   for build in main branch; do  # reversed every other round
//!     nice -n 10 taskset -c 100-103 ./cpu_step_timing_$build \
//!       --study testdata/studies/voxels/vessels_10_ged_trees.study.json --voxel-um 400 \
//!       --threads 4
//!   done
//! done
//! ```

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use contracts::{MeshSource, Precision, Scene, Study};
use vessels::VesselTrees;
use voxel::transport::{Transport, TransportPlan};
use voxel::{Device, PerfusionProblem, perfusion};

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
    /// The threads of the CPU.
    threads: usize,
    /// The steps taken before the timed ones.
    warm: usize,
    /// The steps timed.
    steps: usize,
}

/// The arguments `args`.
fn parse(args: Vec<String>) -> Result<Args, String> {
    let usage = "usage: cpu_step_timing --study PATH [--voxel-um UM] [--threads N] [--warm N] \
                 [--steps N]";
    let count = |name: &str, v: String| -> Result<usize, String> {
        v.parse().map_err(|e| format!("{name}: {e}"))
    };
    let mut parsed = Args {
        study: PathBuf::new(),
        voxel_um: None,
        threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
        warm: 5,
        steps: 40,
    };
    let mut study = None;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(usage.to_string());
        match arg.as_str() {
            "--study" => study = Some(PathBuf::from(value()?)),
            "--voxel-um" => {
                parsed.voxel_um = Some(value()?.parse().map_err(|e| format!("--voxel-um: {e}"))?);
            }
            "--threads" => parsed.threads = count("--threads", value()?)?,
            "--warm" => parsed.warm = count("--warm", value()?)?,
            "--steps" => parsed.steps = count("--steps", value()?)?,
            _ => return Err(usage.into()),
        }
    }
    parsed.study = study.ok_or(usage)?;
    if parsed.steps == 0 {
        return Err("--steps: at least 1".into());
    }
    Ok(parsed)
}

/// The FNV-1a hash of the bits of `values`.
fn fnv1a(values: &[f64]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for v in values {
        for b in v.to_bits().to_le_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
    }
    hash
}

/// Builds the transport of the study of `args` and times its steps.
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
    let perfusion_spec = study
        .perfusion
        .clone()
        .ok_or("the study has no perfusion")?;
    let options = study.voxel.clone().unwrap_or_default();
    let field = study.fields.first().ok_or("the study has no field")?;
    let dt = study.time.dt;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build()
        .map_err(|e| e.to_string())?;
    let raw = VesselTrees::load(&spec.path).map_err(|e| e.to_string())?;
    let problem = pool
        .install(|| PerfusionProblem::assemble(&spec, &perfusion_spec, &raw))
        .map_err(error)?;
    drop(raw);
    let device = Device::Cpu {
        threads: args.threads,
    };
    let flow = perfusion::solve(&problem, &device, Precision::Double, RTOL).map_err(error)?;
    let plan = pool
        .install(|| TransportPlan::new(&problem, &flow, field, &options)?.with_step(dt))
        .map_err(error)?;
    let cells = plan.cells();
    drop((problem, flow));
    let mut transport = Transport::new(plan, args.threads).map_err(error)?;
    transport.advance(args.warm as f64 * dt).map_err(error)?;
    let started = Instant::now();
    (transport.advance((args.warm + args.steps) as f64 * dt)).map_err(error)?;
    let step_ms = started.elapsed().as_secs_f64() * 1e3 / args.steps as f64;
    let hash = fnv1a(&transport.state().map_err(error)?);
    println!(
        "{} at {} um, {} threads: {cells} cells, dt {dt} s, {} warm and {} timed steps, \
         step_ms {step_ms:.3} state_hash {hash:#018x}",
        args.study.display(),
        spec.voxel_um,
        args.threads,
        args.warm,
        args.steps
    );
    Ok(())
}
