//! The calibration of the bile's permeability `k`: the value at which the highest bile pressure of
//! a study's bile solve meets a target (docs/methods/voxel/perfusion.md, "The bile's
//! permeability").
//!
//! Usage: `bile_calibration --study PATH --target-pa PA [--voxel-um UM] [--device cpu|cuda]
//! [--threads N] [--precision single|double] [--k-start UM2]`. Assembles the study's blood and
//! bile problems (its scene's voxels at `UM` um where given) and the voxels that secrete, then
//! solves the bile's problem alone for one `k` after the other: from `--k-start` (the study's
//! `bile.k` by default), a first step that takes the drop from the highest bile pressure to the
//! root as proportional to `1 / k`, then secant steps on `ln k` of
//! `ln(p_max - p_root) - ln(target - p_root)`, until the highest bile pressure `p_max` (the
//! highest of the tissue voxels', as the run's summary reports it) is within 1 % of the target.
//! Prints a line per solve (its `k`, its highest pressure and the solve's iterations) and, at the
//! end, one JSON object with every solve and the calibrated `k`.
//!
//! The drop is that of the tissue and the wells, whose conductances are proportional to `k`, and
//! of B's edges, which do not depend on it (Poiseuille at the bile's viscosity), so it is nearly
//! `c / k`: the first step lands close and the secant ends it.

#[cfg(test)]
use std::path::Path;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use contracts::{Bile, MeshSource, Precision, Scene, Study};
use serde_json::{Value, json};
use vessels::VesselTrees;
use voxel::bile::{self, Secreting};
use voxel::perfusion;
use voxel::{CudaDevice, Device, PerfusionProblem};

/// The solve's relative tolerance, a run's.
const RTOL: f64 = 1e-10;

/// The relative distance of the highest bile pressure from the target at which the calibration
/// ends.
const WITHIN: f64 = 0.01;

/// The most solves of a calibration.
const MOST_SOLVES: usize = 20;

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
    /// The study, with a `bile` section.
    study: PathBuf,
    /// The voxel size in um, else the scene's.
    voxel_um: Option<f64>,
    /// The highest bile pressure in Pa to calibrate `k` for, above the root's pressure.
    target_pa: f64,
    /// Whether the bile is solved on CUDA.
    cuda: bool,
    /// The threads of the CPU.
    threads: usize,
    /// The precision, else the study's.
    precision: Option<Precision>,
    /// The first `k` in um^2, else the study's `bile.k`.
    k_start: Option<f64>,
}

/// The arguments `args`.
fn parse(args: Vec<String>) -> Result<Args, String> {
    let usage = "usage: bile_calibration --study PATH --target-pa PA [--voxel-um UM] \
                 [--device cpu|cuda] [--threads N] [--precision single|double] [--k-start UM2]";
    let mut study = None;
    let mut voxel_um = None;
    let mut target_pa = None;
    let mut cuda = false;
    let mut threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut precision = None;
    let mut k_start = None;
    let mut args = args.into_iter();
    let number = |what: &str, value: String| -> Result<f64, String> {
        value.parse::<f64>().map_err(|e| format!("{what}: {e}"))
    };
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(usage.to_string());
        match arg.as_str() {
            "--study" => study = Some(PathBuf::from(value()?)),
            "--voxel-um" => voxel_um = Some(number("--voxel-um", value()?)?),
            "--target-pa" => target_pa = Some(number("--target-pa", value()?)?),
            "--k-start" => k_start = Some(number("--k-start", value()?)?),
            "--device" => {
                cuda = match value()?.as_str() {
                    "cpu" => false,
                    "cuda" => true,
                    other => return Err(format!("--device {other}: cpu or cuda; {usage}")),
                }
            }
            "--precision" => {
                precision = Some(match value()?.as_str() {
                    "single" => Precision::Single,
                    "double" => Precision::Double,
                    other => {
                        return Err(format!("--precision {other}: single or double; {usage}"));
                    }
                })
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
        target_pa: target_pa.ok_or(usage)?,
        cuda,
        threads,
        precision,
        k_start,
    })
}

/// Calibrates `k` for the study of `args` and prints its solves.
fn run(args: Vec<String>) -> Result<(), String> {
    let out = calibrate(&parse(args)?, &mut |solve| {
        println!(
            "k {:.6e} um^2: highest bile pressure {:.1} Pa ({} iterations, {:.1} s)",
            solve["k_um2"].as_f64().unwrap_or(f64::NAN),
            solve["highest_pressure_pa"].as_f64().unwrap_or(f64::NAN),
            solve["iterations"],
            solve["seconds"].as_f64().unwrap_or(f64::NAN),
        );
    })?;
    println!("{out}");
    Ok(())
}

/// The bile's problem of `k` of the study's `bile` beside `blood`, with the secretion in the
/// voxels of `secreting`.
fn bile_problem(
    spec: &contracts::VoxelSpec,
    bile: &Bile,
    k: f64,
    raw: &VesselTrees,
    blood: &PerfusionProblem,
    secreting: &Secreting,
) -> Result<PerfusionProblem, String> {
    let bile = Bile { k, ..bile.clone() };
    let problem =
        PerfusionProblem::assemble_bile(spec, &bile, raw, blood).map_err(|e| e.to_string())?;
    Ok(problem.with_secretion(secreting, bile.secretion_per_s))
}

/// The calibration of the study of `args`: every solve, as `on_solve` is given it, and the
/// calibrated `k`, which is the last solve's.
fn calibrate(args: &Args, on_solve: &mut (dyn FnMut(&Value) + Send)) -> Result<Value, String> {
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
    let bile = study.bile.ok_or("the study has no bile")?;
    let root = bile.root_pressure_pa;
    if args.target_pa.is_nan() || args.target_pa <= root {
        return Err(format!(
            "--target-pa {} is not above the root's pressure, bile.root_pressure_pa {root} Pa",
            args.target_pa
        ));
    }
    let options = study.voxel.unwrap_or_default();
    let precision = args.precision.unwrap_or(options.precision);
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
        let phases = bile::assemble(&spec, &perfusion_spec, &bile, &raw).map_err(error)?;
        let (blood, secreting) = (phases.blood, phases.secreting);
        drop(phases.bile);
        let assembled = started.elapsed().as_secs_f64();

        // A solve at `k` gives its highest pressure; its drop above the root's pressure is
        // `distance` from the target's in `ln`.
        let target_drop = args.target_pa - root;
        let mut solves: Vec<Value> = Vec::new();
        let mut solve = |k: f64| -> Result<f64, String> {
            let solving = Instant::now();
            let problem = bile_problem(&spec, &bile, k, &raw, &blood, &secreting)?;
            let flow = perfusion::solve(&problem, &device, precision, RTOL).map_err(error)?;
            let highest = (flow.tissue_pa.iter())
                .filter(|p| !p.is_nan())
                .fold(f64::NEG_INFINITY, |m, &p| m.max(p));
            let entry = json!({
                "k_um2": k,
                "highest_pressure_pa": highest,
                "iterations": flow.iterations,
                "residual": flow.residual,
                "imbalance": flow.imbalance,
                "imbalance_tolerance": flow.imbalance_tolerance,
                "seconds": solving.elapsed().as_secs_f64(),
            });
            on_solve(&entry);
            solves.push(entry);
            if highest.is_nan() || highest <= root {
                return Err(format!(
                    "k {k:e} um^2: the highest bile pressure {highest} Pa is not above the \
                     root's {root} Pa"
                ));
            }
            Ok(highest)
        };
        let distance = |highest: f64| (highest - root).ln() - target_drop.ln();
        let within = |highest: f64| (highest - args.target_pa).abs() <= WITHIN * args.target_pa;

        // The points `(k, highest pressure)` solved so far.
        let first = args.k_start.unwrap_or(bile.k);
        let mut points = vec![(first, solve(first)?)];
        loop {
            let (k1, p1) = points[points.len() - 1];
            if within(p1) {
                break;
            }
            if points.len() >= MOST_SOLVES {
                return Err(format!(
                    "no k within {WITHIN} of {} Pa after {MOST_SOLVES} solves",
                    args.target_pa
                ));
            }
            let next = match points.len() {
                // The drop as `c / k`: a step of slope -1 in `ln k`.
                1 => k1.ln() + distance(p1),
                n => {
                    let (k0, p0) = points[n - 2];
                    let (f0, f1) = (distance(p0), distance(p1));
                    k1.ln() - f1 * (k1.ln() - k0.ln()) / (f1 - f0)
                }
            }
            .exp();
            points.push((next, solve(next)?));
        }
        let (k, highest) = points[points.len() - 1];
        drop(solve);
        Ok(json!({
            "study": args.study.display().to_string(),
            "voxel_um": spec.voxel_um,
            "dims": blood.grid.dims,
            "precision": format!("{precision:?}").to_lowercase(),
            "device": if args.cuda { "cuda" } else { "cpu" },
            "target_pa": args.target_pa,
            "root_pressure_pa": root,
            "secretion_per_s": bile.secretion_per_s,
            "dry_tissue_um3": secreting.dry_tissue_um3,
            "solves": solves,
            "k_um2": k,
            "highest_pressure_pa": highest,
            "seconds": {"assemble": assembled, "total": started.elapsed().as_secs_f64()},
        }))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_calibration_of_set_10_at_1000_um_meets_its_target_within_1_percent() {
        // The shipped bile study of set 10 at 1000 um on two threads in double, from the k of
        // the tests, 1e-3 um^2 (about 84 kPa): the first step lands within 12 %, the
        // secant within 1 %; each solve's highest pressure is above the root, and the last is
        // the calibrated one.
        let study = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/studies/voxels/vessels_10_ged_trees_bile.study.json");
        let args = Args {
            study,
            voxel_um: Some(1000.0),
            target_pa: 2000.0,
            cuda: false,
            threads: 2,
            precision: Some(Precision::Double),
            k_start: Some(1e-3),
        };
        let mut seen = 0;
        let out = calibrate(&args, &mut |_| seen += 1).unwrap();
        let number = |v: &Value, pointer: &str| {
            (v.pointer(pointer).and_then(Value::as_f64))
                .unwrap_or_else(|| panic!("no number at {pointer} in {v}"))
        };
        let solves = out["solves"].as_array().unwrap();
        assert_eq!(seen, solves.len());
        assert!((2..=6).contains(&solves.len()), "{out}");
        assert_eq!(number(&solves[0], "/k_um2"), 1e-3);
        assert!(
            number(&solves[0], "/highest_pressure_pa") > 10_000.0,
            "{out}"
        );
        for solve in solves {
            assert!(number(solve, "/highest_pressure_pa") > 1000.0, "{solve}");
            assert!(number(solve, "/imbalance") <= number(solve, "/imbalance_tolerance"));
        }
        let last = solves.last().unwrap();
        let highest = number(&out, "/highest_pressure_pa");
        assert_eq!(highest, number(last, "/highest_pressure_pa"));
        assert_eq!(number(&out, "/k_um2"), number(last, "/k_um2"));
        assert!((highest - 2000.0).abs() <= 20.0, "{out}");
        assert_eq!(number(&out, "/voxel_um"), 1000.0);
    }

    #[test]
    fn a_target_at_or_below_the_root_is_refused() {
        let study = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/studies/voxels/vessels_10_ged_trees_bile.study.json");
        let args = Args {
            study,
            voxel_um: Some(2000.0),
            target_pa: 1000.0,
            cuda: false,
            threads: 1,
            precision: Some(Precision::Double),
            k_start: None,
        };
        assert_eq!(
            calibrate(&args, &mut |_| {}).unwrap_err(),
            "--target-pa 1000 is not above the root's pressure, bile.root_pressure_pa 1000 Pa"
        );
    }
}
