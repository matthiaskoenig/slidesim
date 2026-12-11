//! `slidesim`: spatial simulations of diffusing fields on tissue meshes.
//!
//! `slidesim run <study.json> --out <dir> [--threads <n>] [-- <petsc options>]` runs a `study/1`
//! end to end (see [`run`], over the library `simulation`), on one process or under `mpiexec`, on
//! `n` threads per process. `slidesim mesh <scene.json> --out <dir>` writes the mesh of a
//! `scene/1` and its quality ([`mesh_command`]), on one process.
//!
//! A study whose scene is a voxel grid (`mesh.format` `voxels`) or which has a `voxel` section
//! (read from the raw JSON of the study and its scene, `contracts::runs_on_voxels`) runs on the
//! voxel engine instead
//! (`voxel::run::run`, `--device auto|cpu|cuda`), before and without PETSc, on one process: it
//! writes `result/3` and the summary `voxel-summary/2`, and tells its progress on stderr
//! ([`progress`]); its loading reports a mistake of the study. It takes no PETSc options,
//! `--no-vtu` or `--no-zarr`, and a study of the finite elements takes no `--device` (a study
//! that does not load reports its own error first). `--engine fem|voxel` names the engine
//! ([`engine_of`]): a lobule study of the finite elements runs on the voxel engine with
//! `--engine voxel --voxel-um UM`, mapped at that voxel edge (`contracts::lobule_voxel_study`),
//! the differences of the mapping printed before the run.
//!
//! Exit code 0 on success. Otherwise 1, with the error (and its causes) on stderr. On several
//! processes an error ends every process (`MPI_Abort`, exit code 1), since the others may wait
//! for the failing one in a collective call forever; each failing process prints its error
//! prefixed with its rank. So does a panic (a bug): `[rank <k>] panic: <message> (at <location>)`,
//! which ends every process; a panic in a block of work of a thread of the pool (the cells)
//! prints that line too and then ends the run as an error, `a bug: a thread panicked: <message>`
//! (exit code 1, through `MPI_Abort` on several processes).
//! An error which every process meets at the same point ([`simulation::OnEveryProcess`], as an
//! error of the mesher on process 0, which reaches the others) ends each process alone: each
//! prints it prefixed with its rank and exits with 1, without `MPI_Abort`.

mod mesh_command;
mod progress;
pub mod run;

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use clap::{Args, Parser, Subcommand, ValueEnum};
use contracts::{DeviceChoice, Study};
use petsc::Petsc;

#[derive(Debug, Parser)]
#[command(
    name = "slidesim",
    version,
    about = "Spatial simulations of diffusing fields and cell models on tissue meshes"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Run a study/1 and write its results.
    #[command(
        override_usage = "slidesim run <STUDY> --out <DIR> [--threads <N>] [--engine <ENGINE>] [--voxel-um <UM>] [--device <DEVICE>] [--no-vtu] [--no-zarr] [-- <PETSC OPTIONS>...]",
        after_help = RUN_HELP
    )]
    Run(RunArgs),
    /// Write the mesh of a scene/1 and its quality.
    #[command(
        override_usage = "slidesim mesh <SCENE> --out <DIR>",
        after_help = MESH_HELP
    )]
    Mesh(MeshArgs),
}

const MESH_HELP: &str = "\
Output files in DIR, of a 2D scene (triangles) or a 3D scene (tetrahedra):
  mesh.json     the mesh and its tags (name, value, dim: the dimension of the tagged entity).
                2D: vertices (um, x y), triangles, the index of the area tag of each triangle
                (triangle_tags), the tagged edges (edges) with the index of their tag
                (edge_tags). 3D: vertices (um, x y z), tetrahedra, tetrahedron_tags, the tagged
                faces (faces) and face_tags
  mesh.vtu      for ParaView: the triangles or tetrahedra, one cell array per area tag (2D) or
                volume tag (3D), named after it, with the value of the tag in its cells and NaN
                elsewhere
  faces.vtu     for ParaView: the tagged edges (2D, lines) or faces (3D, triangles) on the points
                of the mesh, one cell array per edge or face tag, named after it, with the value
                of the tag in its cells and NaN elsewhere (ASCII)
  quality.json  2D: the numbers of triangles and vertices, the smallest angle (min_angle_deg),
                the smallest and mean SICN. 3D: the numbers of tetrahedra and vertices, the
                smallest and largest dihedral angle (min_dihedral_deg, max_dihedral_deg), the
                centroid of the tetrahedron of the smallest (min_dihedral_at), the share of the
                dihedral angles of at least 15 deg (dihedral_15_share), the number of pieces
                (components) and for generated lobules the largest distance of a wall vertex
                from its surface against the tolerance (wall_deviation). For a generated mesh
                the smallest and largest ratio of an edge length to the size field (edge_ratio)
The quality is also printed in one line; for 3D lobules after a line per step of the mesher
(background box, adaptation, each cut, tagging, quality) with its counts and seconds.

A gmsh mesh is read and converted; tagged polygons and lobules are meshed (the mesh a run
makes of the scene, before the refinements of the study). Runs on one process.";

#[derive(Debug, Args)]
struct MeshArgs {
    /// The scene/1 file.
    scene: PathBuf,
    /// The output directory, created if missing. mesh.json, mesh.vtu, faces.vtu and
    /// quality.json in it are overwritten.
    #[arg(long, value_name = "DIR")]
    out: PathBuf,
}

const RUN_HELP: &str = "\
Output files in DIR:
  <field id>_<index>.vtu  the field at the output time number <index> (of time.outputs, from 0),
                          for ParaView: point data '<field id>.mM'
  cells_<index>.vtu       with cells: the cells at the output time, cell data of the coarse
                          elements named after the values: the states of the model (species
                          as concentrations), cells.outputs and the parameters of the element
  summary.json            per field and output time: times (s), l2_norm (mM*um in 2D,
                          mM*um^(3/2) in 3D), total_mass (mM*um^2 in 2D, mM*um^3 in 3D, the
                          integral of the field weighed by the porosity) and mass_balance
                          (mM*um^2/s in 2D, mM*um^3/s in 3D, over the interval since the output
                          time before, each term its mean rate there; null at time 0, and
                          throughout if PETSc options chose another time integration than
                          BDF2):
                          storage_rate, source, advection_defect, exchange (given by the cells),
                          positivity (added where values within the solver tolerance below zero
                          were set to zero) and, per boundary tag, the advective and diffusive
                          inflow and the resupply of Dirichlet values next to the cells
                          (storage_rate = source + inflows + exchange + positivity -
                          advection_defect); with perfusion also
                          perfusion.tag_flows (um^2/s in 2D, um^3/s in 3D, per pressure tag,
                          positive into the domain) and perfusion.pressure_islands (the count
                          and area_um2 of the parts no pressure tag reaches, their volume in um^3
                          in 3D: pressure 0, no flow); with cells also
                          cells: their count, steps and rejected steps, seconds (the time of
                          each process in its cells: mean and max over the processes), per
                          output time the amount each linked field got from them since t = 0
                          (exchanged) and the amounts of the species of the cell compartment
                          (amounts, mM*um^2 in 2D, mM*um^3 in 3D); threads: the count of the
                          threads of process 0 and its source (cli, env or default); phases:
                          the wall time (s) of process 0 in setup, pressure (the flow),
                          transport, exchange, cells and output
  pressure.vtu            with perfusion: the pressure, point data 'pressure.Pa'
  velocity.vtu            with perfusion: the Darcy velocity (um/s), the point vector 'velocity'
  result.zarr             the store result/2 for viewers (Zarr v3, zstd): the finest mesh
                          (triangles or tetrahedra, with its tagged cells and facets), and per
                          output time every field at its vertices, the values of the cells and
                          the range of each; written by process 0 as the output times are
                          reached (its attributes 'written' and 'complete' tell how far)
Files <field id>_<index>.vtu, cells_<index>.vtu, pressure.vtu and velocity.vtu of an earlier run
in DIR are removed first for enabled formats, result.zarr whole. Disabling a format preserves
its existing files. With both formats disabled only summary.json is written.

A study whose scene has mesh.format voxels, or which has a voxel section, runs on the voxel
engine, on one process, without PETSc (no PETSc options, --no-vtu or --no-zarr), on the device
of --device (auto: a CUDA device where one opens, else the CPU). So does a lobule study (a scene
of mesh.format lobules) of the finite elements with --engine voxel --voxel-um UM, mapped to
voxels of UM um: the differences of the mapping from the finite elements' run (an anisotropic
perfusion made isotropic, the mesh, the cell and the linear solvers, the model's outputs) are
printed first. It writes in DIR:
  summary.json            voxel-summary/2: the device asked for and used, the threads, the grid,
                          the perfusion (flows per root, held tag (bead or vein) and terminal in
                          um^3/s, the solver's iterations, residual and imbalance; with bile
                          B_root, the bile's solve, its secretion and the fluid balance A + P =
                          V + B), each field's transport and phase, and the time (s) of each
                          phase: setup, perfusion, bile, transport, cells, observation, output
                          and total (the wall time; on a GPU the cells' split steps the time of
                          their kernels); with cells their split steps, Rodas3 steps and largest
                          projection; with voxel.regions, mri or ct the observation: its regions
                          (all first), the MRI's level, per phase the lumen voxels and those no
                          vessel piece of the phase reaches, and its times
  result.zarr             the store result/3 (Zarr v3, OME-Zarr 0.5 multiscale images in shards,
                          zstd), each image a pyramid of levels down to one chunk of 64^3
                          voxels: the properties pressure (Pa), lumen_fraction, tissue_fraction,
                          with beads and for lobules held_tag (the bead or the vein each voxel
                          lies in, its attribute tags their names), for lobules zonation; at the
                          output times and from the levels voxel.images chooses (default every
                          output time from level 0) the images fields/<field> (mM), with cells
                          fields/cells.<state> (each species state of the cells, mM in its
                          compartment), with mri fields/mri (the signal, its level mri_level of
                          the root attributes the MRI volume) and with ct fields/ct (HU); the
                          vessel pieces (the blood's trees, then with bile B's) with their flow
                          and per field their lumen's concentration (NaN in the other phase's
                          trees; none for lobules); the totals per field in its phase (a bile
                          field's outflow.B_root the excreted amount, a lobule's in and out
                          through its walls, inflow.portal_wall and outflow.central_wall), with
                          regions per region

The cell model of a study with cells is compiled at the start of the run: by the finite elements
with $CC (or cc); by the voxel engine on the CPU as C++17 with $CXX -x c++ -std=c++17 (or c++),
both cached in $SBMLSIM_C_CACHE (default: $XDG_CACHE_HOME/sbmlsim/c or ~/.cache/sbmlsim/c); by
the voxel engine on a GPU with NVRTC, the model and its coupling in one program, its PTX cached
in $XDG_CACHE_HOME/slidesim/nvrtc (or ~/.cache/slidesim/nvrtc) as the engine's other kernels.

PETSc options after '--' go to PETSc's options database. The solvers of a field take the
prefix '<field id>_', for example '-oxygen_ksp_monitor' (residuals of the linear solves of the
field 'oxygen'), '-oxygen_ts_monitor' (its time steps) or '-oxygen_ksp_rtol 1e-8'. Precedence,
lowest first: slidesim's defaults ('-ksp_rtol 1e-10', solvers which do not converge are
errors), solver.petsc_options of the study, the options after '--'.";

#[derive(Debug, Args)]
struct RunArgs {
    /// The study/1 file.
    study: PathBuf,
    /// The output directory, created if missing. Outputs of an earlier run in it are removed or
    /// overwritten.
    #[arg(long, value_name = "DIR")]
    out: PathBuf,
    /// The threads of each process, its own included. Default: $SLIDESIM_THREADS, else the CPUs
    /// it may use (its affinity mask, or its cgroup's CPU quota where lower), divided between the
    /// processes of its node when their masks overlap.
    #[arg(long, value_name = "N")]
    threads: Option<NonZeroUsize>,
    /// The engine: fem (the finite elements) or voxel (the voxel engine). Default: voxel for a
    /// study whose scene is a voxel grid or which has a voxel section, else fem. voxel runs a
    /// lobule study of the finite elements mapped to a voxel grid of the edge --voxel-um.
    #[arg(long, value_enum, value_name = "ENGINE")]
    engine: Option<EngineArg>,
    /// The voxel edge in um a lobule study of the finite elements is mapped to with --engine
    /// voxel: its differences from the finite elements' run are printed before the run.
    #[arg(long, value_name = "UM")]
    voxel_um: Option<f64>,
    /// The device of a voxel study: auto (default: a CUDA device where one opens, else the
    /// CPU), cpu or cuda. Not for a study of the finite elements.
    #[arg(long, value_enum, value_name = "DEVICE")]
    device: Option<DeviceArg>,
    #[command(flatten)]
    outputs: run::OutputOptions,
    /// PETSc options, for example -oxygen_ksp_monitor.
    #[arg(last = true, value_name = "PETSC OPTIONS")]
    petsc_options: Vec<String>,
}

/// The values of `--engine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum EngineArg {
    Fem,
    Voxel,
}

/// The values of `--device`.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum DeviceArg {
    Auto,
    Cpu,
    Cuda,
}

impl From<DeviceArg> for DeviceChoice {
    fn from(arg: DeviceArg) -> DeviceChoice {
        match arg {
            DeviceArg::Auto => DeviceChoice::Auto,
            DeviceArg::Cpu => DeviceChoice::Cpu,
            DeviceArg::Cuda => DeviceChoice::Cuda,
        }
    }
}

fn main() -> ExitCode {
    // The start of the run, for the phases of its summary.
    let started = Instant::now();
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(e) => {
            // Help and version go to stdout and succeed; usage errors go to stderr.
            let _ = e.print();
            return if e.use_stderr() {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            };
        }
    };
    match cli.command {
        Command::Run(args) => {
            let on_voxels = contracts::runs_on_voxels(&args.study);
            match engine_of(args.engine, args.voxel_um, on_voxels) {
                Ok(Engine::Fem) => run_command(&args, started),
                Ok(Engine::Voxel { map_at }) => voxel_command(&args, map_at),
                Err(message) => {
                    eprintln!("error: {message}");
                    ExitCode::FAILURE
                }
            }
        }
        Command::Mesh(args) => mesh(&args),
    }
}

/// The engine of a run.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Engine {
    /// The finite elements.
    Fem,
    /// The voxel engine, the study mapped at the voxel edge `map_at` in um where given (a lobule
    /// study of the finite elements).
    Voxel {
        /// The voxel edge of the mapping.
        map_at: Option<f64>,
    },
}

/// The engine of a run of `--engine` `engine` and `--voxel-um` `voxel_um` for a study which
/// runs on voxels as it is (`on_voxels`, `contracts::runs_on_voxels`) or not: by default the
/// study's own, `voxel` with a study of the finite elements its mapping at `--voxel-um`.
///
/// Errors: the message of `--engine fem` for a study of the voxel engine, of `--engine voxel` for
/// a study of the finite elements without `--voxel-um`, and of `--voxel-um` with anything but
/// that mapping.
fn engine_of(
    engine: Option<EngineArg>,
    voxel_um: Option<f64>,
    on_voxels: bool,
) -> Result<Engine, String> {
    match (engine, voxel_um, on_voxels) {
        (Some(EngineArg::Fem), _, true) => Err(
            "--engine fem: this study runs on the voxel engine (its scene is a voxel grid or it \
             has a voxel section), which the finite elements do not run"
                .into(),
        ),
        (Some(EngineArg::Voxel), None, false) => Err(
            "--engine voxel runs a study of the finite elements mapped to a voxel grid: give its \
             voxel edge with --voxel-um UM"
                .into(),
        ),
        (Some(EngineArg::Voxel), Some(_), true) => Err(
            "--voxel-um maps a study of the finite elements to the voxel engine, and this study \
             runs on it as it is: leave --voxel-um out"
                .into(),
        ),
        (Some(EngineArg::Fem) | None, Some(_), _) => Err(
            "--voxel-um maps a lobule study to the voxel engine: give it with --engine voxel"
                .into(),
        ),
        (Some(EngineArg::Voxel), Some(um), false) => Ok(Engine::Voxel { map_at: Some(um) }),
        (Some(EngineArg::Voxel) | None, None, true) => Ok(Engine::Voxel { map_at: None }),
        (Some(EngineArg::Fem) | None, None, false) => Ok(Engine::Fem),
    }
}

fn mesh(args: &MeshArgs) -> ExitCode {
    let petsc = match Petsc::init(&[]) {
        Ok(petsc) => petsc,
        Err(e) => {
            eprintln!("error: cannot initialize PETSc: {e}");
            return ExitCode::FAILURE;
        }
    };
    let comm = petsc.comm();
    if comm.size() > 1 {
        // Each process finds this alone, and ends.
        if comm.rank() == 0 {
            eprintln!(
                "error: slidesim mesh runs on one process, not on {}",
                comm.size()
            );
        }
        return ExitCode::FAILURE;
    }
    match mesh_command::mesh(&petsc, &args.scene, &args.out) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {}", simulation::causes(&e));
            ExitCode::FAILURE
        }
    }
}

/// `slidesim run` of a voxel study: `voxel::run::run`, without PETSc; a lobule study of the
/// finite elements mapped at the voxel edge `map_at` in um where given, its differences from the
/// finite elements' run printed first.
fn voxel_command(args: &RunArgs, map_at: Option<f64>) -> ExitCode {
    let refused = if !args.petsc_options.is_empty() {
        Some(format!(
            "a voxel study runs without PETSc, and takes no PETSc options (got {})",
            args.petsc_options.join(" ")
        ))
    } else if args.outputs.no_vtu || args.outputs.no_zarr {
        Some(
            "a voxel study writes no VTU files and always writes result.zarr: --no-vtu and \
             --no-zarr are for the finite elements"
                .to_string(),
        )
    } else {
        let processes = petsc::launched_processes().unwrap_or(1);
        (processes > 1)
            .then(|| format!("a voxel study runs on one process, not on {processes} (mpiexec)"))
    };
    if let Some(message) = refused {
        eprintln!("error: {message}");
        return ExitCode::FAILURE;
    }
    if let Some(voxel_um) = map_at {
        match mapping(&args.study, voxel_um) {
            Ok(mapping) => print_mapping(&mapping, voxel_um),
            Err(e) => {
                eprintln!("error: {}", simulation::causes(&anyhow::Error::from(e)));
                return ExitCode::FAILURE;
            }
        }
    }
    let device = args.device.map_or(DeviceChoice::Auto, DeviceChoice::from);
    let threads = args.threads.map(NonZeroUsize::get);
    progress::install();
    // The command line for the run's record, which cuts its directories; an argument that is no
    // UTF-8 (a path, say) with each byte that is none replaced (U+FFFD).
    let command = (std::env::args_os())
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    let options = voxel::run::RunOptions {
        device,
        threads,
        voxel_um: map_at,
        command,
    };
    match voxel::run::run(&args.study, &args.out, &options) {
        Ok(summary) => {
            let p = &summary.perfusion;
            // The device and the precision as the summary spells them.
            let spelled = |value: serde_json::Value| value.as_str().unwrap_or_default().to_owned();
            let device = spelled(serde_json::json!(summary.device.used));
            let precision = spelled(serde_json::json!(summary.device.precision));
            let threads = summary.threads.count;
            let way = |links: Option<contracts::VoxelWellLinks>| match links {
                Some(contracts::VoxelWellLinks::Table) => " (well links from their table)",
                Some(contracts::VoxelWellLinks::Bins) => " (well links from the bins)",
                None => "",
            };
            println!(
                "perfusion: {} iterations{}, residual {:.3e}, imbalance {:.3e} (tolerance \
                 {:.3e}); {device} in {precision} precision, {threads} thread{}",
                p.iterations,
                way(p.well_links),
                p.residual,
                p.imbalance,
                p.imbalance_tolerance,
                if threads == 1 { "" } else { "s" }
            );
            if let Some(b) = &p.bile {
                println!(
                    "bile: {} iterations{}, residual {:.3e}, imbalance {:.3e} (tolerance \
                     {:.3e}); secretion {:.6e} um^3/s, highest pressure {:.1} Pa, {:.3e} um^3 of \
                     tissue without secretion",
                    b.iterations,
                    way(b.well_links),
                    b.residual,
                    b.imbalance,
                    b.imbalance_tolerance,
                    b.secretion_um3_per_s,
                    b.highest_pressure_pa,
                    b.dry_tissue_um3
                );
            }
            if let Some(f) = &p.fluid {
                println!(
                    "fluid: A + P {:.6e}, V {:.6e}, B {:.6e} um^3/s, residual {:.3e} (tolerance \
                     {:.3e})",
                    f.inflow_um3_per_s,
                    f.venous_um3_per_s,
                    f.biliary_um3_per_s,
                    f.residual,
                    f.tolerance
                );
            }
            for t in &summary.transport {
                let diffusion = match &t.diffusion {
                    Some(d) => format!(
                        "diffusion number {:.3e}, {} iterations at most, {:.1} mean ({})",
                        d.kappa,
                        d.iterations_max,
                        d.iterations_mean,
                        match d.preconditioner {
                            contracts::VoxelPreconditioner::Jacobi => "jacobi",
                            contracts::VoxelPreconditioner::VCycle => "v-cycle",
                        }
                    ),
                    None => "nothing diffuses".to_string(),
                };
                let links = way(t.well_links);
                let order = match t.order {
                    contracts::VoxelSweepOrder::TreesApart => " with the trees apart",
                    contracts::VoxelSweepOrder::Chain => " in one chain",
                };
                println!(
                    "transport of {}: {} steps of {:.3e} s ({diffusion}), sweep depth {}{order}{links}, \
                     Courant number {:.3e}, balance residual {:.3e}",
                    t.field, t.steps, t.dt, t.depth, t.courant, t.residual
                );
            }
            if let Some(o) = &summary.observation {
                let mri = o
                    .mri_level
                    .map_or("no MRI".to_string(), |l| format!("MRI at level {l}"));
                let phases = [("blood", Some(o.lumen.blood)), ("bile", o.lumen.bile)];
                let lumen: Vec<String> = (phases.iter())
                    .filter_map(|(phase, c)| {
                        c.map(|c| {
                            format!(
                                "{phase}'s lumen {} voxels, {} unreached",
                                c.reached + c.unreached,
                                c.unreached
                            )
                        })
                    })
                    .collect();
                println!(
                    "observation: {} region{} ({}), {mri}, {}",
                    o.regions.len(),
                    if o.regions.len() == 1 { "" } else { "s" },
                    o.regions.join(", "),
                    lumen.join(", ")
                );
                for (phase, counts) in phases {
                    if let Some(c) = counts.filter(|c| c.unreached > 0) {
                        eprintln!(
                            "warning: {} of the {} voxels with the {phase}'s lumen reach no voxel \
                             holding vessel pieces of the {phase} through them: their lumen \
                             counts with concentration 0",
                            c.unreached,
                            c.reached + c.unreached
                        );
                    }
                }
            }
            if let Some(c) = &summary.cells {
                let fields: Vec<&str> = c.links.iter().map(|l| l.field.as_str()).collect();
                println!(
                    "cells of {}: {} split step{} of at most {:.3e} s, {} steps accepted and {} \
                     rejected (rtol {:.1e}), largest projection {:.3e}",
                    fields.join(", "),
                    c.split_steps,
                    if c.split_steps == 1 { "" } else { "s" },
                    c.split_step,
                    c.steps_accepted,
                    c.steps_rejected,
                    c.rtol,
                    c.projection
                );
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            let hint = cpu_hint(&e, args.device);
            // The error and its causes, as the finite elements print theirs.
            eprintln!("error: {}", simulation::causes(&anyhow::Error::from(e)));
            if let Some(hint) = hint {
                eprintln!("{hint}");
            }
            ExitCode::FAILURE
        }
    }
}

/// The mapping of the lobule study of the file `study` to the voxel engine at `voxel_um`
/// (`contracts::lobule_voxel_study`).
///
/// Errors: those of loading the study and its scene, and of the mapping.
fn mapping(
    study: &std::path::Path,
    voxel_um: f64,
) -> Result<contracts::LobuleMapping, contracts::ContractError> {
    let study = Study::load(study)?;
    let scene = contracts::Scene::load(&study.scene)?;
    contracts::lobule_voxel_study(&study, &scene, voxel_um)
}

/// Prints `mapping`, at `voxel_um`, on stdout: a line, then per difference its key, what the
/// finite elements run, what the voxel engine runs, and why.
fn print_mapping(mapping: &contracts::LobuleMapping, voxel_um: f64) {
    let count = mapping.differences.len();
    println!(
        "the voxel engine runs the study mapped to voxels of {voxel_um} um, {count} difference{} \
         from the finite elements:",
        if count == 1 { "" } else { "s" }
    );
    for d in &mapping.differences {
        println!(
            "  {}: the finite elements {}; the voxel engine {}",
            d.key, d.fem, d.voxel
        );
        println!("    why: {}", d.why);
    }
}

/// The hint after an error of the GPU (CUDA, or too little device memory) of a run that did not
/// ask for the CPU: `--device cpu` runs it there. `auto` falls back to the CPU only where no
/// CUDA device opens; an error on a device that opened is the run's.
fn cpu_hint(error: &voxel::VoxelError, device: Option<DeviceArg>) -> Option<&'static str> {
    let on_gpu = matches!(
        error,
        voxel::VoxelError::Cuda(_) | voxel::VoxelError::Memory { .. }
    );
    (on_gpu && !matches!(device, Some(DeviceArg::Cpu))).then_some(
        "hint: --device cpu runs the voxel engine on the CPU (--device auto falls back to it only \
         where no CUDA device opens)",
    )
}

fn run_command(args: &RunArgs, started: Instant) -> ExitCode {
    if args.device.is_some() {
        // The study's own error first, before PETSc: a study that does not load may be meant
        // for either engine.
        if let Err(e) = Study::load(&args.study) {
            eprintln!("error: {}", simulation::causes(&anyhow::Error::from(e)));
        } else {
            eprintln!(
                "error: --device picks the device of the voxel engine, and this study's scene is \
                 run by the finite elements"
            );
        }
        return ExitCode::FAILURE;
    }
    let options: Vec<&str> = args.petsc_options.iter().map(String::as_str).collect();
    let petsc = match Petsc::init(&options) {
        Ok(petsc) => petsc,
        Err(e) => {
            eprintln!("error: cannot initialize PETSc: {e}");
            return ExitCode::FAILURE;
        }
    };
    if petsc.comm().size() > 1 {
        // A panic is a bug, but it must not leave the other processes waiting forever.
        petsc.abort_world_on_panic(1);
    }
    let threads = args.threads.map(NonZeroUsize::get);
    match run::run_with_outputs(
        &petsc,
        &args.study,
        &args.out,
        threads,
        started,
        None,
        &args.outputs,
    ) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            let comm = petsc.comm();
            if comm.size() > 1 {
                // One write of the whole line: the lines of the processes share stderr, and a
                // line written in pieces interleaves with those of the others.
                let line = format!("[rank {}] error: {}\n", comm.rank(), simulation::causes(&e));
                let _ = std::io::Write::write_all(&mut std::io::stderr().lock(), line.as_bytes());
                if e.downcast_ref::<simulation::OnEveryProcess>().is_some() {
                    // Every process has it: none waits for another.
                    return ExitCode::FAILURE;
                }
                petsc.abort_world(1);
            }
            eprintln!("error: {}", simulation::causes(&e));
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use voxel::VoxelError;

    use super::{DeviceArg, cpu_hint};

    #[test]
    fn an_error_of_the_gpu_hints_at_the_cpu_unless_the_run_asked_for_it() {
        let memory = VoxelError::Memory {
            part: "the transport of field 'ged'".into(),
            needed: 2,
            free: 1,
        };
        let kernels = VoxelError::Cuda("NVRTC cannot compile the kernels vector".into());
        for error in [&memory, &kernels] {
            for device in [None, Some(DeviceArg::Auto), Some(DeviceArg::Cuda)] {
                let hint = cpu_hint(error, device).unwrap();
                assert!(hint.contains("--device cpu"), "{hint}");
            }
            assert_eq!(cpu_hint(error, Some(DeviceArg::Cpu)), None);
        }
        assert_eq!(cpu_hint(&VoxelError::Solver("x".into()), None), None);
    }
}
