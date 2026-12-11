//! The perfusion of a voxel study alone, and the numbers its calibration is held to
//! (`scripts/calibration/perfusion.py`, docs/methods/voxel/perfusion.md).
//!
//! Usage: `perfusion_flows --study PATH [--voxel-um UM] [--device cpu|cuda] [--threads N]
//! [--precision single|double]`. Assembles the study's problem (its scene's
//! voxels at `UM` um where given), solves its perfusion on the device (the CPU's threads `N`, all
//! by default; in the study's precision unless `--precision` says otherwise) and prints one JSON
//! object on stdout:
//!
//! - `roots`: per tree the root flow into the block (um^3/s, positive in) and the root pressure;
//! - `terminals`: per tree the terminals, their flow into the tissue, those that flow against
//!   their tree (an inflow tree's terminal draining the tissue, a venous one feeding it) and
//!   their flow, and the pressures of the terminal nodes;
//! - `tissue`: the tissue volume (the sum of `theta h^3`, um^3) and the percentiles of the tissue
//!   pressure (Pa) weighted by each voxel's tissue volume;
//! - `delivered`: the blood the arterial and portal wells put into each voxel per its tissue
//!   volume (1/s), percentiles weighted by tissue volume, and the share of the tissue that gets
//!   any: the local perfusion, the blood the trees deliver to each voxel (the flow through the
//!   tissue from there on is not counted again);
//! - the solve's iterations, residual, imbalance and its tolerance, and its time.

use std::collections::BTreeMap;
#[cfg(test)]
use std::path::Path;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use contracts::{MeshSource, Precision, Scene, Study};
use serde_json::{Value, json};
use vessels::{TreeId, VesselTrees};
use voxel::perfusion::{self, PerfusionSolution};
use voxel::{CudaDevice, Device, PerfusionProblem};

/// The perfusion's relative tolerance, a run's.
const RTOL: f64 = contracts::PERFUSION_RTOL;

/// The percentiles reported, in percent.
const PERCENTILES: [f64; 9] = [1.0, 5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 99.0];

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
    /// The precision, else the study's.
    precision: Option<Precision>,
}

/// The arguments `args`.
fn parse(args: Vec<String>) -> Result<Args, String> {
    let usage = "usage: perfusion_flows --study PATH [--voxel-um UM] [--device cpu|cuda] \
                 [--threads N] [--precision single|double]";
    let mut study = None;
    let mut voxel_um = None;
    let mut cuda = false;
    let mut threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut precision = None;
    let mut args = args.into_iter();
    let number = |what: &str, value: String| -> Result<f64, String> {
        value.parse::<f64>().map_err(|e| format!("{what}: {e}"))
    };
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(usage.to_string());
        match arg.as_str() {
            "--study" => study = Some(PathBuf::from(value()?)),
            "--voxel-um" => voxel_um = Some(number("--voxel-um", value()?)?),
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
        cuda,
        threads,
        precision,
    })
}

/// Solves the perfusion of the study of `args` and prints its numbers.
fn run(args: Vec<String>) -> Result<(), String> {
    println!("{}", flows(&parse(args)?)?);
    Ok(())
}

/// The numbers of the perfusion of the study of `args`, solved.
fn flows(args: &Args) -> Result<Value, String> {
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
        let problem = PerfusionProblem::assemble(&spec, &perfusion_spec, &raw).map_err(error)?;
        drop(raw);
        let assembled = started.elapsed().as_secs_f64();
        let solving = Instant::now();
        let flow = perfusion::solve(&problem, &device, precision, RTOL).map_err(error)?;
        let solved = solving.elapsed().as_secs_f64();
        let mut out = report(&problem, &flow);
        out["study"] = json!(args.study.display().to_string());
        out["voxel_um"] = json!(spec.voxel_um);
        out["dims"] = json!(problem.grid.dims);
        out["precision"] = json!(format!("{precision:?}").to_lowercase());
        out["seconds"] = json!({"assemble": assembled, "solve": solved});
        Ok(out)
    })
}

/// The numbers of the solution `flow` of `problem`.
fn report(problem: &PerfusionProblem, flow: &PerfusionSolution) -> Value {
    let grid = &problem.grid;
    let h = grid.voxel_um;
    let voxel_volume = h * h * h;
    let tissue = problem.fractions.tissue_values();
    let trees = [TreeId::A, TreeId::P, TreeId::V];

    let mut roots = BTreeMap::new();
    for tree in trees {
        let (mut q, mut pa) = (0.0, f64::NAN);
        for (r, root) in problem.graph.roots.iter().enumerate() {
            if root.tree == tree {
                q += flow.root_flow[r];
                pa = problem.root_pa[r];
            }
        }
        roots.insert(
            tree.letter(),
            json!({"flow_um3_per_s": q, "pressure_pa": pa}),
        );
    }

    let mut terminals = BTreeMap::new();
    for tree in trees {
        let (mut n, mut q, mut against, mut q_against) = (0u64, 0.0, 0u64, 0.0);
        let mut node_pa = Vec::new();
        for (t, terminal) in problem.graph.terminals.iter().enumerate() {
            if terminal.tree != tree {
                continue;
            }
            let qt = flow.terminal_flow[t];
            n += 1;
            q += qt;
            let backwards = if tree == TreeId::V {
                qt > 0.0
            } else {
                qt < 0.0
            };
            if backwards {
                against += 1;
                q_against += qt;
            }
            node_pa.push(flow.node_pa[terminal.node as usize]);
        }
        let ones = vec![1.0; node_pa.len()];
        terminals.insert(
            tree.letter(),
            json!({
                "count": n,
                "flow_um3_per_s": q,
                "against": against,
                "against_flow_um3_per_s": q_against,
                "node_pa": stats(&node_pa, &ones),
            }),
        );
    }

    // The tissue pressure, weighted by tissue volume.
    let (mut pressures, mut weights) = (Vec::new(), Vec::new());
    let mut tissue_volume = 0.0;
    for (v, &theta) in tissue.iter().enumerate() {
        let theta = f64::from(theta);
        tissue_volume += theta * voxel_volume;
        if theta > 0.0 && flow.tissue_pa[v].is_finite() {
            pressures.push(flow.tissue_pa[v]);
            weights.push(theta * voxel_volume);
        }
    }

    // The flows of the arterial and portal wells into each voxel.
    let mut delivered = vec![0.0f64; grid.len()];
    for (w, well) in problem.wells.wells().iter().enumerate() {
        if problem.graph.terminals[well.terminal as usize].tree == TreeId::V {
            continue;
        }
        let (voxels, flows) = flow.well_flows(problem, w);
        for (&v, &q) in voxels.iter().zip(&flows) {
            delivered[v as usize] += q.max(0.0);
        }
    }
    let (mut per_volume, mut per_weight) = (Vec::new(), Vec::new());
    let mut reached = 0.0;
    for (v, &theta) in tissue.iter().enumerate() {
        let volume = f64::from(theta) * voxel_volume;
        if volume > 0.0 {
            per_volume.push(delivered[v] / volume);
            per_weight.push(volume);
            if delivered[v] > 0.0 {
                reached += volume;
            }
        }
    }

    json!({
        "roots": roots,
        "terminals": terminals,
        "tissue": {
            "volume_um3": tissue_volume,
            "pressure_pa": stats(&pressures, &weights),
        },
        "delivered": {
            "per_s": stats(&per_volume, &per_weight),
            "reached_share": reached / tissue_volume,
        },
        "iterations": flow.iterations,
        "residual": flow.residual,
        "imbalance": flow.imbalance,
        "imbalance_tolerance": flow.imbalance_tolerance,
    })
}

/// The weighted mean, minimum, maximum and [`PERCENTILES`] of `values` with the weights
/// `weights`: the percentile `p` is the smallest value whose cumulative weight reaches `p` percent
/// of the total.
fn stats(values: &[f64], weights: &[f64]) -> Value {
    if values.is_empty() {
        return Value::Null;
    }
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_unstable_by(|&a, &b| values[a].total_cmp(&values[b]));
    let total: f64 = weights.iter().sum();
    let mean = values.iter().zip(weights).map(|(x, w)| x * w).sum::<f64>() / total;
    let mut percentiles = BTreeMap::new();
    let mut cumulative = 0.0;
    let mut next = 0;
    for &i in &order {
        cumulative += weights[i];
        while next < PERCENTILES.len() && cumulative >= PERCENTILES[next] / 100.0 * total {
            percentiles.insert(format!("p{}", PERCENTILES[next]), values[i]);
            next += 1;
        }
    }
    for &p in &PERCENTILES[next..] {
        percentiles.insert(format!("p{p}"), values[order[order.len() - 1]]);
    }
    json!({
        "mean": mean,
        "min": values[order[0]],
        "max": values[order[order.len() - 1]],
        "percentiles": percentiles,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shipped_trees_study_gives_every_number_the_calibration_reads() {
        // Set 10 with the shipped trees study at 2000 um on two threads: every key that
        // scripts/calibration/perfusion.py reads (`numbers`) is there, the roots balance, each
        // tree has its 11 terminals and none flows against its tree, and the percentiles rise.
        let study = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/studies/voxels/vessels_10_ged_trees.study.json");
        let args = Args {
            study,
            voxel_um: Some(2000.0),
            cuda: false,
            threads: 2,
            precision: Some(Precision::Double),
        };
        let out = flows(&args).unwrap();
        let number = |pointer: &str| {
            (out.pointer(pointer).and_then(Value::as_f64))
                .unwrap_or_else(|| panic!("no number at {pointer} in {out}"))
        };
        let mut sum = 0.0;
        for tree in ["A", "P", "V"] {
            sum += number(&format!("/roots/{tree}/flow_um3_per_s"));
            assert!(number(&format!("/roots/{tree}/pressure_pa")) > 0.0);
            assert_eq!(number(&format!("/terminals/{tree}/count")), 11.0, "{tree}");
            assert_eq!(number(&format!("/terminals/{tree}/against")), 0.0, "{tree}");
            assert_eq!(
                number(&format!("/terminals/{tree}/against_flow_um3_per_s")),
                0.0,
                "{tree}"
            );
        }
        let inflow = number("/roots/A/flow_um3_per_s") + number("/roots/P/flow_um3_per_s");
        assert!(
            inflow > 0.0 && sum.abs() <= 1e-6 * inflow,
            "{sum} of {inflow}"
        );
        assert!(number("/tissue/volume_um3") > 0.0);
        assert!(number("/tissue/pressure_pa/mean") > 0.0);
        let pressure: Vec<f64> = ["p5", "p50", "p95"]
            .map(|p| number(&format!("/tissue/pressure_pa/percentiles/{p}")))
            .into();
        assert!(pressure.is_sorted(), "{pressure:?}");
        let delivered: Vec<f64> = ["p10", "p50", "p90", "p99"]
            .map(|p| number(&format!("/delivered/per_s/percentiles/{p}")))
            .into();
        assert!(delivered.is_sorted(), "{delivered:?}");
        let reached = number("/delivered/reached_share");
        assert!(reached > 0.0 && reached <= 1.0, "{reached}");
        assert!(number("/iterations") >= 1.0);
        assert!(number("/imbalance") <= number("/imbalance_tolerance"));
        assert!(number("/seconds/solve") >= 0.0);
        assert_eq!(number("/voxel_um"), 2000.0);
    }
}
