//! The routes of a voxel study's vessel trees as pure delays, and what they take
//! (docs/methods/voxel/trees.md, "The routes").
//!
//! Usage: `tree_delays --study PATH --voxel-um UM [--threads N] [--dt S]...`. Assembles the
//! study's problems (its scene's voxels at `UM` um; the blood's, and the bile's where the study
//! has a bile phase), solves each one's perfusion on the CPU in double on `N` threads (all by
//! default), builds the routes of its trees from the flows ([`TreeGraph::of`],
//! [`Routes::build`]) and prints, per phase, a line of its pieces and routes, then one line per
//! tree and step `S` (the study's step by default; `--dt` may be given more than once) from
//! [`Routes::stats`]: its inlets, outlets, routes and lagged routes, the least, the median and
//! the largest delay in s, the ring slots of its inlets, the median and the most pieces on a
//! route and their sum over its routes.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use contracts::{MeshSource, PERFUSION_RTOL, Precision, Scene, Study};
use vessels::VesselTrees;
use voxel::perfusion;
use voxel::trees::{Routes, TreeGraph, TreeStats};
use voxel::{Device, PerfusionProblem, bile};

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
    /// The threads of the CPU.
    threads: usize,
    /// The steps in s at which the trees' rings are counted, else the study's.
    dt: Vec<f64>,
}

/// The arguments `args`.
fn parse(args: Vec<String>) -> Result<Args, String> {
    let usage = "usage: tree_delays --study PATH --voxel-um UM [--threads N] [--dt S]...";
    let mut study = None;
    let mut voxel_um = None;
    let mut threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut dt = Vec::new();
    let mut args = args.into_iter();
    let number = |what: &str, value: String| -> Result<f64, String> {
        let x = value.parse::<f64>().map_err(|e| format!("{what}: {e}"))?;
        if x > 0.0 && x.is_finite() {
            Ok(x)
        } else {
            Err(format!("{what}: {x} is not above 0"))
        }
    };
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(usage.to_string());
        match arg.as_str() {
            "--study" => study = Some(PathBuf::from(value()?)),
            "--voxel-um" => voxel_um = Some(number("--voxel-um", value()?)?),
            "--threads" => {
                threads = value()?.parse().map_err(|e| format!("--threads: {e}"))?;
                if threads == 0 {
                    return Err("--threads: 0 is not above 0".into());
                }
            }
            "--dt" => dt.push(number("--dt", value()?)?),
            _ => return Err(usage.into()),
        }
    }
    Ok(Args {
        study: study.ok_or(usage)?,
        voxel_um: voxel_um.ok_or(usage)?,
        threads,
        dt,
    })
}

/// Measures the routes of the study of `args` and prints their lines.
fn run(args: Vec<String>) -> Result<(), String> {
    for line in lines(&parse(args)?)? {
        println!("{line}");
    }
    Ok(())
}

/// The line of a tree's routes `stats` at the step `dt` s in the phase `phase`.
fn line(phase: &str, dt: f64, stats: &TreeStats) -> String {
    let [least, median, largest] = stats.tau_s;
    format!(
        "{phase} {tree} dt {dt}: inlets {}, outlets {}, routes {}, lagged {}, tau_s {least:.6} \
         {median:.6} {largest:.6}, ring_slots {}, path_pieces {} {}, path_sum {}",
        stats.inlets,
        stats.outlets,
        stats.routes,
        stats.lagged,
        stats.ring_slots,
        stats.path_pieces[0],
        stats.path_pieces[1],
        stats.path_sum,
        tree = stats.tree.letter(),
    )
}

/// The lines of the routes of the study of `args`: per phase its pieces and routes, then one
/// line per tree and step.
fn lines(args: &Args) -> Result<Vec<String>, String> {
    let error = |e: voxel::VoxelError| e.to_string();
    let study = Study::load(&args.study).map_err(|e| e.to_string())?;
    let scene = Scene::load(&study.scene).map_err(|e| e.to_string())?;
    let MeshSource::Voxels(mut spec) = scene.mesh else {
        return Err("the study's scene has no voxels".into());
    };
    spec.voxel_um = args.voxel_um;
    let perfusion_spec = study.perfusion.ok_or("the study has no perfusion")?;
    let steps = if args.dt.is_empty() {
        vec![study.time.dt]
    } else {
        args.dt.clone()
    };
    let device = Device::Cpu {
        threads: args.threads,
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build()
        .map_err(|e| e.to_string())?;
    pool.install(|| {
        let raw = VesselTrees::load(&spec.path).map_err(|e| e.to_string())?;
        let phases: Vec<(&str, PerfusionProblem)> = match &study.bile {
            Some(bile_spec) => {
                let phases = bile::assemble(&spec, &perfusion_spec, bile_spec, &raw);
                let phases = phases.map_err(error)?;
                vec![("blood", phases.blood), ("bile", phases.bile)]
            }
            None => {
                let problem = PerfusionProblem::assemble(&spec, &perfusion_spec, &raw);
                vec![("blood", problem.map_err(error)?)]
            }
        };
        drop(raw);
        let mut lines = Vec::new();
        for (phase, problem) in phases {
            let solving = Instant::now();
            let flow = perfusion::solve(&problem, &device, Precision::Double, PERFUSION_RTOL)
                .map_err(error)?;
            let solved = solving.elapsed().as_secs_f64();
            let building = Instant::now();
            let graph = TreeGraph::of(&problem, &flow);
            let routes = Routes::build(&graph).map_err(error)?;
            let built = building.elapsed().as_secs_f64();
            lines.push(format!(
                "{phase}: {} voxels of {} um, {} pieces, {} inlets, {} outlets, {} routes; \
                 perfusion {solved:.1} s, routes {built:.2} s",
                problem.grid.len(),
                spec.voxel_um,
                routes.pieces.len(),
                routes.inlets.len(),
                routes.outlets.len(),
                routes.routes.len(),
            ));
            for &dt in &steps {
                for stats in routes.stats(dt) {
                    lines.push(line(phase, dt, &stats));
                }
            }
        }
        Ok(lines)
    })
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    #[test]
    fn no_threads_is_an_argument_error() {
        let args = ["--study", "s.json", "--voxel-um", "1000", "--threads", "0"];
        let error = parse(args.map(String::from).to_vec()).err();
        assert_eq!(error.as_deref(), Some("--threads: 0 is not above 0"));
    }

    #[test]
    fn the_bile_study_of_set_10_gives_a_line_per_phase_tree_and_step() {
        // The shipped bile study of set 10 at 2000 um on two threads at two steps: the blood's
        // phase line, its A, P and V at each step, then the bile's and its B; each tree's 11
        // terminals, no lagged route, and the rings no longer at the shorter step.
        let study = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/studies/voxels/vessels_10_ged_trees_bile.study.json");
        let args = parse(
            [
                "--study",
                study.to_str().unwrap(),
                "--voxel-um",
                "2000",
                "--threads",
                "2",
                "--dt",
                "0.25",
                "--dt",
                "0.5",
            ]
            .map(String::from)
            .to_vec(),
        )
        .unwrap();
        let lines = lines(&args).unwrap();
        for line in &lines {
            eprintln!("{line}");
        }
        let heads: Vec<&str> = (lines.iter())
            .map(|l| l.split(':').next().unwrap())
            .collect();
        assert_eq!(
            heads,
            [
                "blood",
                "blood A dt 0.25",
                "blood P dt 0.25",
                "blood V dt 0.25",
                "blood A dt 0.5",
                "blood P dt 0.5",
                "blood V dt 0.5",
                "bile",
                "bile B dt 0.25",
                "bile B dt 0.5",
            ]
        );
        let field = |line: &str, key: &str| -> u64 {
            let rest = line.split(&format!(" {key} ")).nth(1).unwrap();
            rest.split([',', ' ']).next().unwrap().parse().unwrap()
        };
        for line in lines.iter().filter(|l| l.contains(" dt ")) {
            let terminals = if line.contains(" A ") || line.contains(" P ") {
                field(line, "outlets")
            } else {
                field(line, "inlets")
            };
            assert_eq!(terminals, 11, "{line}");
            assert_eq!(field(line, "lagged"), 0, "{line}");
        }
        for (fine, coarse) in [(1, 4), (2, 5), (3, 6), (8, 9)] {
            let slots = |k: usize| field(&lines[k], "ring_slots");
            assert!(slots(fine) >= slots(coarse), "{lines:?}");
        }
        assert!(parse(vec!["--study".into(), "x".into()]).is_err());
        assert!(
            parse(
                ["--study", "x", "--voxel-um", "0"]
                    .map(String::from)
                    .to_vec()
            )
            .is_err()
        );
    }
}
