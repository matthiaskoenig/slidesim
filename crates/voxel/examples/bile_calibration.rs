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

use contracts::{Bile, MeshSource, Perfusion, Precision, Scene, Study, VoxelSpec};
use serde_json::{Value, json};
use vessels::VesselTrees;
use voxel::bile::{self, Secreting};
use voxel::perfusion::{self, PerfusionSolution};
use voxel::{CudaDevice, Device, PerfusionProblem};

/// The perfusion's relative tolerance, a run's.
const RTOL: f64 = contracts::PERFUSION_RTOL;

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
    let positive = |what: &str, value: Option<f64>| match value {
        Some(x) if !(x.is_finite() && x > 0.0) => {
            Err(format!("{what} must be finite and > 0, got {x}"))
        }
        _ => Ok(()),
    };
    positive("--voxel-um", voxel_um)?;
    positive("--k-start", k_start)?;
    if let Some(x) = target_pa.filter(|x| !x.is_finite()) {
        return Err(format!("--target-pa must be finite, got {x}"));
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
    spec: &VoxelSpec,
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

/// Where the drop from the highest bile pressure of `flow`, a solution of the bile's `problem`, to
/// the root's pressure `root` sits: on the path from the highest tissue voxel to the terminal of B
/// nearest it, the tissue's part from the voxel to the mean pressure of the terminal's ball (its
/// links' conductance-weighted mean, the pressure the well sees), the well's from the ball's mean
/// to the terminal's node, and that of B's edges from the node to the root; the three sum to the
/// drop. And per terminal of B: its vessel's radius, its flow, its ball's mean, its node's
/// pressure and its well's conductance.
fn drop_split(problem: &PerfusionProblem, flow: &PerfusionSolution, root: f64) -> Value {
    let tissue = &problem.fractions;
    let mut terminals = Vec::new();
    for (w, well) in problem.wells.wells().iter().enumerate() {
        let (mut g_sum, mut gp_sum) = (0.0, 0.0);
        problem.wells.for_each_link(w, tissue, |v, g| {
            g_sum += g;
            gp_sum += g * flow.tissue_pa[v];
        });
        let terminal = &problem.graph.terminals[well.terminal as usize];
        terminals.push(json!({
            "at_um": terminal.at_um,
            "radius_um": terminal.radius_um,
            "flow_um3_per_s": flow.terminal_flow[well.terminal as usize],
            "ball_pa": gp_sum / g_sum,
            "node_pa": flow.node_pa[well.node as usize],
            "conductance_um3_per_s_pa": well.conductance,
        }));
    }
    let Some((v, highest)) = (flow.tissue_pa.iter().copied().enumerate())
        .filter(|(_, p)| !p.is_nan())
        .max_by(|a, b| a.1.total_cmp(&b.1))
    else {
        return Value::Null;
    };
    let at = problem.grid.centre_um(problem.grid.ijk(v));
    let distance = |t: &Value| -> f64 {
        (0..3)
            .map(|d| (t["at_um"][d].as_f64().unwrap_or(f64::NAN) - at[d]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let nearest = (terminals.iter())
        .min_by(|a, b| distance(a).total_cmp(&distance(b)))
        .expect("B has a terminal, PerfusionProblem::assemble_bile checks");
    let number = |key: &str| nearest[key].as_f64().unwrap_or(f64::NAN);
    let (ball, node) = (number("ball_pa"), number("node_pa"));
    json!({
        "highest_at_um": at,
        "nearest_terminal_um": distance(nearest),
        "tissue_pa": highest - ball,
        "well_pa": ball - node,
        "edges_pa": node - root,
        "terminals": terminals,
    })
}

/// What the calibration of the study of `args` solves: the scene's voxel grid (at `--voxel-um`
/// where given), the blood's perfusion, the bile and the precision.
#[derive(Debug)]
struct Setup {
    /// The voxel grid.
    spec: VoxelSpec,
    /// The blood's perfusion.
    perfusion: Perfusion,
    /// The bile, whose `k` the calibration varies.
    bile: Bile,
    /// The precision of the solves.
    precision: Precision,
}

/// The study of `args` loaded, its target checked against its root's pressure.
fn setup(args: &Args) -> Result<Setup, String> {
    let study = Study::load(&args.study).map_err(|e| e.to_string())?;
    let scene = Scene::load(&study.scene).map_err(|e| e.to_string())?;
    let MeshSource::Voxels(mut spec) = scene.mesh else {
        return Err("the study's scene has no voxels".into());
    };
    if let Some(um) = args.voxel_um {
        spec.voxel_um = um;
    }
    let perfusion = study.perfusion.ok_or("the study has no perfusion")?;
    let bile = study.bile.ok_or("the study has no bile")?;
    let root = bile.root_pressure_pa;
    if args.target_pa <= root {
        return Err(format!(
            "--target-pa {} is not above the root's pressure, bile.root_pressure_pa {root} Pa",
            args.target_pa
        ));
    }
    let precision = (args.precision).unwrap_or(study.voxel.unwrap_or_default().precision);
    Ok(Setup {
        spec,
        perfusion,
        bile,
        precision,
    })
}

/// The next `k` after the solves `points` (`(k, highest pressure)`, at least one) with the
/// distance `distance` of a highest pressure from the target's in `ln`: after one solve a step of
/// slope -1 in `ln k` (the drop as `c / k`), after more the secant on `ln k` through the last
/// two.
///
/// Errors: a step that gives no positive finite `k` (two solves of the same pressure, the secant
/// flat), naming the points.
fn next_k(points: &[(f64, f64)], distance: &dyn Fn(f64) -> f64) -> Result<f64, String> {
    let n = points.len();
    let (k1, p1) = points[n - 1];
    let next = match n {
        1 => k1.ln() + distance(p1),
        _ => {
            let (k0, p0) = points[n - 2];
            let (f0, f1) = (distance(p0), distance(p1));
            k1.ln() - f1 * (k1.ln() - k0.ln()) / (f1 - f0)
        }
    }
    .exp();
    if next.is_finite() && next > 0.0 {
        return Ok(next);
    }
    Err(match n {
        1 => format!("the first step from k {k1:e} um^2 ({p1} Pa) gives no positive finite k"),
        _ => {
            let (k0, p0) = points[n - 2];
            format!(
                "the secant through k {k0:e} um^2 ({p0} Pa) and {k1:e} um^2 ({p1} Pa) gives no \
                 positive finite k: the highest pressure does not move with k"
            )
        }
    })
}

/// The calibration of the study of `args`: every solve, as `on_solve` is given it, and the
/// calibrated `k`, which is the last solve's.
fn calibrate(args: &Args, on_solve: &mut (dyn FnMut(&Value) + Send)) -> Result<Value, String> {
    let error = |e: voxel::VoxelError| e.to_string();
    let Setup {
        spec,
        perfusion: perfusion_spec,
        bile,
        precision,
    } = setup(args)?;
    let root = bile.root_pressure_pa;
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
        // A solve at `k`: its highest pressure and the drop along B's edges of its split.
        let mut solve = |k: f64| -> Result<(f64, f64), String> {
            let solving = Instant::now();
            let problem = bile_problem(&spec, &bile, k, &raw, &blood, &secreting)?;
            let flow = perfusion::solve(&problem, &device, precision, RTOL).map_err(error)?;
            let highest = (flow.tissue_pa.iter())
                .filter(|p| !p.is_nan())
                .fold(f64::NEG_INFINITY, |m, &p| m.max(p));
            let split = drop_split(&problem, &flow, root);
            let edges = split["edges_pa"].as_f64().unwrap_or(f64::NAN);
            let entry = json!({
                "k_um2": k,
                "highest_pressure_pa": highest,
                "drop": split,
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
            Ok((highest, edges))
        };
        let distance = |highest: f64| (highest - root).ln() - target_drop.ln();
        let within = |highest: f64| (highest - args.target_pa).abs() <= WITHIN * args.target_pa;

        // The points `(k, highest pressure)` solved so far.
        let first = args.k_start.unwrap_or(bile.k);
        let (highest, edges) = solve(first)?;
        // The highest pressure stays above the root's and B's edges' drop to the terminal nearest
        // the highest voxel: the edges' conductances are Poiseuille's, not k's. The drop moves a
        // little with k (the flows among the terminals and the highest voxel shift: 340 Pa at
        // 0.0609 um^2, 328 Pa at 0.108 on set 10), so the first solve's is the bound's estimate.
        if args.target_pa <= root + edges {
            return Err(format!(
                "--target-pa {} is not above the root's pressure and the drop along B's edges to \
                 the terminal nearest the highest pressure, {:.1} Pa at the first k, which k \
                 changes little",
                args.target_pa,
                root + edges
            ));
        }
        let mut points = vec![(first, highest)];
        loop {
            let p1 = points[points.len() - 1].1;
            if within(p1) {
                break;
            }
            if points.len() >= MOST_SOLVES {
                return Err(format!(
                    "no k within {WITHIN} of {} Pa after {MOST_SOLVES} solves",
                    args.target_pa
                ));
            }
            let next = next_k(&points, &distance)?;
            points.push((next, solve(next)?.0));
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
        // the tests, 1e-3 um^2 (about 84 kPa, the root at 400 Pa): the first step lands within
        // 12 %, the secant within 1 %; each solve's highest pressure is above the root, and the
        // last is the calibrated one.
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
            assert!(number(solve, "/highest_pressure_pa") > 400.0, "{solve}");
            assert!(number(solve, "/imbalance") <= number(solve, "/imbalance_tolerance"));
        }
        let last = solves.last().unwrap();
        let highest = number(&out, "/highest_pressure_pa");
        assert_eq!(highest, number(last, "/highest_pressure_pa"));
        assert_eq!(number(&out, "/k_um2"), number(last, "/k_um2"));
        assert!((highest - 2000.0).abs() <= 20.0, "{out}");
        // The drop to the root: little of it in the tissue, most across the opening of the well
        // of B's terminal nearest the highest voxel, the rest along B's edges; the three sum
        // to it.
        let drop = &last["drop"];
        let parts = ["tissue_pa", "well_pa", "edges_pa"].map(|p| number(drop, &format!("/{p}")));
        let sum: f64 = parts.iter().sum();
        assert!((sum - (highest - 400.0)).abs() <= 1e-9 * highest, "{drop}");
        assert!(parts.iter().all(|&p| p > 0.0), "{drop}");
        assert!(parts[0] < 0.1 * sum && parts[1] > 0.5 * sum, "{drop}");
        assert_eq!(drop["terminals"].as_array().unwrap().len(), 11);
        assert_eq!(number(&out, "/voxel_um"), 1000.0);
    }

    /// The shipped bile study of set 10 at `voxel_um` in double on two threads, to `target_pa`.
    fn shipped(voxel_um: f64, target_pa: f64) -> Args {
        Args {
            study: Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../testdata/studies/voxels/vessels_10_ged_trees_bile.study.json"),
            voxel_um: Some(voxel_um),
            target_pa,
            cuda: false,
            threads: 2,
            precision: Some(Precision::Double),
            k_start: None,
        }
    }

    #[test]
    fn a_target_at_or_below_the_root_is_refused() {
        for target in [400.0, 300.0] {
            assert_eq!(
                setup(&shipped(2000.0, target)).unwrap_err(),
                format!(
                    "--target-pa {target} is not above the root's pressure, \
                     bile.root_pressure_pa 400 Pa"
                )
            );
        }
        setup(&shipped(2000.0, 400.5)).unwrap();
    }

    #[test]
    fn a_target_no_k_reaches_is_refused_naming_the_drop_along_b() {
        // B's edges carry 328 to 340 Pa from the terminal nearest the highest voxel to the root
        // between k 0.108 and 0.0609: a highest pressure of 700 Pa, 300 Pa above the root, is
        // out of reach.
        let error = calibrate(&shipped(1000.0, 700.0), &mut |_| {}).unwrap_err();
        let prefix = "--target-pa 700 is not above the root's pressure and the drop along B's \
                      edges to the terminal nearest the highest pressure, ";
        assert!(error.starts_with(prefix), "{error}");
        assert!(
            error.ends_with(" Pa at the first k, which k changes little"),
            "{error}"
        );
    }

    #[test]
    fn the_numbers_of_the_arguments_are_checked() {
        let args = |extra: &[&str]| {
            let mut all = vec!["--study", "s.json", "--target-pa", "2000"];
            all.extend_from_slice(extra);
            parse(all.iter().map(|a| a.to_string()).collect())
        };
        args(&["--voxel-um", "400", "--k-start", "0.1"]).unwrap();
        for (extra, error) in [
            (
                ["--voxel-um", "0"],
                "--voxel-um must be finite and > 0, got 0",
            ),
            (
                ["--voxel-um", "-400"],
                "--voxel-um must be finite and > 0, got -400",
            ),
            (
                ["--voxel-um", "inf"],
                "--voxel-um must be finite and > 0, got inf",
            ),
            (
                ["--k-start", "0"],
                "--k-start must be finite and > 0, got 0",
            ),
            (
                ["--k-start", "NaN"],
                "--k-start must be finite and > 0, got NaN",
            ),
            (
                ["--target-pa", "inf"],
                "--target-pa must be finite, got inf",
            ),
            (
                ["--target-pa", "NaN"],
                "--target-pa must be finite, got NaN",
            ),
        ] {
            assert_eq!(args(&extra).err().as_deref(), Some(error), "{extra:?}");
        }
    }

    #[test]
    fn a_secant_step_that_leaves_the_positive_numbers_is_refused() {
        // Two solves with the same pressure: the secant's slope is 0, its step infinite.
        let distance = |p: f64| (p - 1000.0).ln() - 1000.0f64.ln();
        let flat = [(0.1, 1500.0), (0.2, 1500.0)];
        assert_eq!(
            next_k(&flat, &distance).unwrap_err(),
            "the secant through k 1e-1 um^2 (1500 Pa) and 2e-1 um^2 (1500 Pa) gives no positive \
             finite k: the highest pressure does not move with k"
        );
        // The first step, of slope -1 in ln k, and an ordinary secant step.
        let first = next_k(&[(1e-3, 101_000.0)], &distance).unwrap();
        assert!((first - 0.1).abs() < 1e-12, "{first}");
        let second = next_k(&[(0.05, 3000.0), (0.1, 2000.0)], &distance).unwrap();
        assert!(second > 0.1 && second.is_finite(), "{second}");
    }
}
