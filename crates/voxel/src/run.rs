//! A voxel study end to end ([`run`]): the steady perfusion, the store `result/3` and the summary
//! `voxel-summary/1`, without PETSc.

use std::path::Path;
use std::time::Instant;

use contracts::{
    ContractError, GridMeta, MeshOptions, MeshSource, RESULT_3_CONTRACT, Result3Meta, Scene,
    SolverOptions, Study, TagFlow, TerminalFlow, ThreadsSource, ThreadsSummary,
    VOXEL_SUMMARY_VERSION, VoxelDevice, VoxelOptions, VoxelPerfusionSummary, VoxelPhases,
    VoxelSummary, VoxelTerminals, check_voxels,
};
use rayon::ThreadPoolBuilder;
use vessels::{TreeId, VesselTrees};

use crate::perfusion::{self, PerfusionSolution};
use crate::problem::terminal_tree;
use crate::store::{RESULT_STORE, Store, Total};
use crate::{CudaDevice, Device, PerfusionProblem, VesselGraph, VoxelError, host};

pub use contracts::DeviceChoice;

/// The environment variable of the number of threads, below `--threads` and above the default.
pub const THREADS_ENV: &str = "SLIDESIM_THREADS";

/// The name of the summary in the output directory.
pub const SUMMARY_FILE: &str = "summary.json";

/// The relative tolerance of the perfusion: of the pressure system's residual and of the flows'
/// imbalance.
const PERFUSION_RTOL: f64 = 1e-10;

/// The properties of a run's store, in their order; `bead_tag` only with beads.
const PROPERTIES: [&str; 4] = ["pressure", "lumen_fraction", "tissue_fraction", "bead_tag"];

/// Runs the voxel study of the file `study_path` and writes `<out>/result.zarr` (`result/3`) and
/// `<out>/summary.json` (`voxel-summary/1`, also returned), `out` created if missing and the
/// store and the summary of an earlier run there removed once the study, its scene and the
/// vessel set are read and checked (a run that fails before leaves them in place).
///
/// The run takes the study and its scene (`format: "voxels"`, checked against the study by
/// [`check_voxels`]) first, before it opens a device, so their errors are the run's whatever
/// `device` asks for; then the vessel set. It assembles the perfusion problem and solves it on
/// `device` ([`DeviceChoice::Cuda`] CUDA device 0, [`DeviceChoice::Auto`] that device where it
/// opens and else the CPU, with a line on stderr saying why) with `threads` host threads (else
/// [`THREADS_ENV`], else the CPUs the process may use), in the study's `voxel.precision` on CUDA
/// and in double on the CPU, then writes the store:
///
/// - the properties `pressure` (the tissue's, Pa, NaN in a voxel without one), `lumen_fraction`
///   and `tissue_fraction` (each voxel's share, 1), and with beads `bead_tag` (the bead each
///   voxel lies in: 0 none, 1 arterial, 2 portal, 3 venous), every coarse level the plain mean;
/// - the vessel pieces of the trees with the flow into each from the side of its tree's root (in
///   um^3/s, negative where the blood flows towards the root, as in the venous tree); with
///   beads, which do not simulate the trees, the pieces of the same graph with the flow NaN,
///   rasterized as the store is written, and none where the trees do not rasterize as that
///   graph (a line on stderr says why; the beads need only the terminals);
/// - the totals: `time` alone, no time courses yet.
///
/// Every step but the summary's file runs on a rayon pool of the run's threads; the store and
/// the numbers of the summary (but its timings) are the same on any number of them.
///
/// Errors: [`VoxelError::Cuda`] for [`DeviceChoice::Cuda`] where no CUDA device opens;
/// [`VoxelError::Contract`] for a number of threads of 0 or a [`THREADS_ENV`] that is no number,
/// and for a study or scene that cannot be read or is not a voxel study;
/// [`VoxelError::HostMemory`] for a grid the host has too little memory for
/// ([`host::ensure_host_fits`]), before the vessel set is read; and every error of
/// [`PerfusionProblem::assemble`], [`perfusion::solve`] and [`Store`].
pub fn run(
    study_path: &Path,
    out: &Path,
    device: DeviceChoice,
    threads: Option<usize>,
) -> Result<VoxelSummary, VoxelError> {
    let started = Instant::now();
    let threads = run_threads(threads)?;
    // The study first: its own error comes before any of the device.
    let study = Study::load(study_path)?;
    let scene = Scene::load(&study.scene)?;
    check_voxels(&study, &scene)?;
    let MeshSource::Voxels(spec) = &scene.mesh else {
        unreachable!("check_voxels refuses a scene of another format");
    };
    let Some(perfusion) = &study.perfusion else {
        unreachable!("check_voxels refuses a study without perfusion");
    };
    let precision = (study.voxel.as_ref())
        .map(|v| v.precision)
        .unwrap_or_default();
    let not_run = parts_not_run(&study);
    if !not_run.is_empty() {
        eprintln!(
            "slidesim: this version of the voxel engine runs the steady perfusion alone, not the \
             study's {}",
            not_run.join(", ")
        );
    }
    let on = match device {
        DeviceChoice::Cuda => Device::Cuda(CudaDevice::open(0)?),
        // Auto falls back to the CPU only where no CUDA device opens, saying why; an error of
        // the solve on a device that opened is the run's.
        DeviceChoice::Auto => match CudaDevice::open(0) {
            Ok(gpu) => Device::Cuda(gpu),
            Err(e) => {
                eprintln!("slidesim: the voxel run is on the CPU, no CUDA device opens: {e}");
                Device::Cpu {
                    threads: threads.count,
                }
            }
        },
        DeviceChoice::Cpu => Device::Cpu {
            threads: threads.count,
        },
    };
    let used = match on {
        Device::Cpu { .. } => VoxelDevice::Cpu,
        Device::Cuda(_) => VoxelDevice::Cuda,
    };
    // The host memory the run takes at least, before it reads or allocates anything large.
    let voxels = spec.dims()?.iter().map(|&n| n as u64).product();
    host::ensure_host_fits(voxels, &on, host::available_host_memory())?;
    let raw = VesselTrees::load(&spec.path)?;
    prepare_out(out)?;
    let pool = (ThreadPoolBuilder::new().num_threads(threads.count).build())
        .map_err(|e| VoxelError::Solver(format!("a pool of {} threads: {e}", threads.count)))?;
    pool.install(|| {
        let problem = PerfusionProblem::assemble(spec, perfusion, &raw)?;
        let grid = problem.grid;
        let beads = spec.terminals == VoxelTerminals::Beads;
        let setup = started.elapsed().as_secs_f64();

        let solving = Instant::now();
        let solution = perfusion::solve(&problem, &on, precision, PERFUSION_RTOL)?;
        let solve = solving.elapsed().as_secs_f64();

        let writing = Instant::now();
        let properties: Vec<String> = (PROPERTIES[..if beads { 4 } else { 3 }].iter())
            .map(|p| p.to_string())
            .collect();
        let meta = Result3Meta {
            contract: RESULT_3_CONTRACT.to_string(),
            grid: GridMeta {
                min_um: grid.min_um,
                voxel_um: grid.voxel_um,
                dims: grid.dims,
            },
            times: study.time.outputs.clone(),
            fields: Vec::new(),
            properties,
        };
        let mut store = Store::create(out, &grid, &meta)?;
        let pressure: Vec<f32> = solution.tissue_pa.iter().map(|&p| p as f32).collect();
        store.write_property("pressure", &pressure, None)?;
        drop(pressure);
        store.write_property("lumen_fraction", &problem.fractions.lumen, None)?;
        store.write_property("tissue_fraction", &problem.fractions.tissue, None)?;
        if beads {
            let tag: Vec<f32> = problem.bead_tag.iter().map(|&t| f32::from(t)).collect();
            store.write_property("bead_tag", &tag, None)?;
        }
        if beads {
            // The pieces of the trees, which the beads do not simulate, for a viewer's tubes:
            // where the trees are no graph the run can rasterize, the store has none, and the
            // run goes on (the beads need only the terminals).
            match VesselGraph::rasterize(&raw, &grid, perfusion.viscosity) {
                Ok(graph) => store.write_vessels(&graph, &vec![f64::NAN; graph.nodes.len()])?,
                Err(e) => eprintln!(
                    "slidesim: the store has no vessels for a viewer's tubes: the trees do not \
                     rasterize as a graph: {e}"
                ),
            }
        } else {
            store.write_vessels(&problem.graph, &node_flows(&problem.graph, &solution))?;
        }
        store.write_totals(&[Total {
            name: "time".into(),
            units: "s".into(),
            description: "the times of the time courses".into(),
            values: Vec::new(),
        }])?;
        store.finish()?;
        let output = writing.elapsed().as_secs_f64();

        let summary = VoxelSummary {
            version: VOXEL_SUMMARY_VERSION.to_string(),
            device: contracts::DeviceSummary {
                requested: device,
                used,
                precision: on.precision_used(precision),
            },
            threads,
            grid: meta.grid,
            perfusion: perfusion_summary(spec.terminals, &problem, &solution),
            phases: VoxelPhases {
                setup,
                perfusion: solve,
                output,
                total: started.elapsed().as_secs_f64(),
            },
        };
        let path = out.join(SUMMARY_FILE);
        let text = serde_json::to_string_pretty(&summary).expect("a summary is JSON") + "\n";
        std::fs::write(&path, text)
            .map_err(|e| VoxelError::Store(format!("cannot write {}: {e}", path.display())))?;
        Ok(summary)
    })
}

/// The parts of `study` this version of the engine does not run, as the study names them: its
/// fields (their transport over the time), `cells`, `result.raster`, the finite elements'
/// `solver` and `mesh` options where the study sets them, and every option of `voxel` but
/// `precision` the study sets to other than its default. The run prints them in one line on
/// stderr; a study has at least one field, so the line is there until the engine transports
/// fields.
pub fn parts_not_run(study: &Study) -> Vec<String> {
    let ids: Vec<&str> = study.fields.iter().map(|f| f.id.as_str()).collect();
    let mut parts = vec![format!(
        "fields [{}] (their transport to time.end {} s)",
        ids.join(", "),
        study.time.end
    )];
    if study.cells.is_some() {
        parts.push("cells".into());
    }
    if (study.result.as_ref()).is_some_and(|r| r.raster.is_some()) {
        parts.push("result.raster".into());
    }
    if study.solver != SolverOptions::default() {
        parts.push("solver".into());
    }
    if study.mesh != MeshOptions::default() {
        parts.push("mesh.refinements".into());
    }
    if let Some(voxel) = &study.voxel {
        let default = VoxelOptions::default();
        for (name, set) in [
            ("levels_max", voxel.levels_max != default.levels_max),
            ("cfl", voxel.cfl != default.cfl),
            ("inflow", voxel.inflow != default.inflow),
            (
                "full_resolution_times",
                voxel.full_resolution_times != default.full_resolution_times,
            ),
            ("curve_dt", voxel.curve_dt != default.curve_dt),
        ] {
            if set {
                parts.push(format!("voxel.{name}"));
            }
        }
    }
    parts
}

/// The threads of the run: `cli` (`--threads`), else [`THREADS_ENV`], else the CPUs the process
/// may use (its affinity mask and its cgroup's CPU quota, `std::thread::available_parallelism`).
fn run_threads(cli: Option<usize>) -> Result<ThreadsSummary, VoxelError> {
    let invalid = |message: String| VoxelError::Contract(ContractError::Invalid(message));
    let (count, source) = match cli {
        Some(count) => (count, ThreadsSource::Cli),
        None => match std::env::var(THREADS_ENV) {
            Ok(text) => {
                let count = text.trim().parse::<usize>().map_err(|_| {
                    invalid(format!(
                        "{THREADS_ENV}={text:?} is not a number of threads (an integer, at least \
                         1)"
                    ))
                })?;
                (count, ThreadsSource::Env)
            }
            Err(std::env::VarError::NotPresent) => {
                let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
                (cpus, ThreadsSource::Default)
            }
            Err(std::env::VarError::NotUnicode(text)) => {
                return Err(invalid(format!(
                    "{THREADS_ENV}={text:?} is not a number of threads"
                )));
            }
        },
    };
    if count == 0 {
        return Err(invalid(format!(
            "a run needs at least 1 thread, got 0 ({})",
            match source {
                ThreadsSource::Cli => "--threads",
                ThreadsSource::Env => THREADS_ENV,
                ThreadsSource::Default => "the CPUs of the process",
            }
        )));
    }
    Ok(ThreadsSummary { count, source })
}

/// The flow into each node of `graph` from the side of its tree's root: along the edge from its
/// parent, or from its root's point; NaN for a node of neither.
fn node_flows(graph: &VesselGraph, solution: &PerfusionSolution) -> Vec<f64> {
    let mut flows = vec![f64::NAN; graph.nodes.len()];
    for (edge, &q) in graph.edges.iter().zip(&solution.edge_flow) {
        flows[edge.b as usize] = q;
    }
    for (root, &q) in graph.roots.iter().zip(&solution.root_flow) {
        flows[root.node as usize] = q;
    }
    flows
}

/// The perfusion of the summary: the roots and their flows (trees), the beads of each tag and
/// theirs (beads), the terminals' flows, and the solve.
fn perfusion_summary(
    terminals: VoxelTerminals,
    problem: &PerfusionProblem,
    solution: &PerfusionSolution,
) -> VoxelPerfusionSummary {
    let tags = terminals.tags();
    let tree_tag = |tree: TreeId| match tree {
        TreeId::A => tags[0],
        TreeId::P => tags[1],
        TreeId::V => tags[2],
        TreeId::B => unreachable!("the biliary tree carries no flow and has no root in the graph"),
    };
    let roots = (problem.graph.roots.iter())
        .zip(&problem.root_pa)
        .zip(&solution.root_flow)
        .map(|((root, &pressure_pa), &flow_um3_per_s)| TagFlow {
            tag: tree_tag(root.tree).to_string(),
            pressure_pa,
            flow_um3_per_s,
        })
        .collect();
    let beads = (solution.bead_flow.iter().enumerate())
        .map(|(n, &flow_um3_per_s)| TagFlow {
            tag: tags[n].to_string(),
            pressure_pa: problem.bead_pa[n + 1],
            flow_um3_per_s,
        })
        .collect();
    VoxelPerfusionSummary {
        terminals,
        nodes: problem.graph.nodes.len(),
        roots,
        beads,
        terminal_flows: (problem.graph.terminals.iter())
            .zip(&solution.terminal_flow)
            .map(|(terminal, &flow_um3_per_s)| TerminalFlow {
                tree: terminal_tree(terminal.tree)
                    .expect("the biliary tree has no terminals in the graph"),
                row: terminal.row as u64,
                at_um: terminal.at_um,
                flow_um3_per_s,
            })
            .collect(),
        iterations: solution.iterations,
        residual: solution.residual,
        imbalance: solution.imbalance,
        imbalance_tolerance: solution.imbalance_tolerance,
    }
}

/// Makes the output directory `out` if missing and removes the outputs of an earlier run in it,
/// the store and the summary, so a run that fails leaves none of them behind.
fn prepare_out(out: &Path) -> Result<(), VoxelError> {
    let failed = |what: &str, path: &Path, e: std::io::Error| {
        VoxelError::Store(format!("cannot {what} {}: {e}", path.display()))
    };
    std::fs::create_dir_all(out).map_err(|e| failed("create", out, e))?;
    let store = out.join(RESULT_STORE);
    if store.is_dir() {
        std::fs::remove_dir_all(&store).map_err(|e| failed("remove the earlier", &store, e))?;
    } else if store.exists() {
        std::fs::remove_file(&store).map_err(|e| failed("remove the earlier", &store, e))?;
    }
    let summary = out.join(SUMMARY_FILE);
    if summary.exists() {
        std::fs::remove_file(&summary).map_err(|e| failed("remove the earlier", &summary, e))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use contracts::{Inflow, Study, VoxelOptions};

    use super::parts_not_run;

    /// The trees study of set 10, as loaded.
    fn study() -> Study {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/voxels");
        Study::load(dir.join("vessels_10_ged_trees.study.json")).unwrap()
    }

    #[test]
    fn the_parts_not_run_are_those_the_study_names() {
        let mut study = study();
        let end = study.time.end;
        assert_eq!(
            parts_not_run(&study),
            [format!(
                "fields [ged] (their transport to time.end {end} s)"
            )]
        );
        // The precision is run, and options at their defaults name nothing.
        study.voxel = Some(VoxelOptions {
            precision: contracts::Precision::Double,
            ..VoxelOptions::default()
        });
        assert_eq!(parts_not_run(&study).len(), 1);
        study.voxel = Some(VoxelOptions {
            cfl: 0.3,
            inflow: vec![Inflow {
                tag: "A_root".into(),
                field: "ged".into(),
                points: vec![[0.0, 1.0]],
            }],
            ..VoxelOptions::default()
        });
        study.mesh.refinements = 1;
        study.solver.linear_rtol = 1e-8;
        let parts = parts_not_run(&study);
        assert_eq!(
            parts[1..],
            ["solver", "mesh.refinements", "voxel.cfl", "voxel.inflow"]
        );
    }
}
