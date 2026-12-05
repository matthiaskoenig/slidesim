//! A voxel study end to end ([`run`]): the steady perfusion, the transport of the fields, the
//! store `result/3` and the summary `voxel-summary/1`, without PETSc.

use std::path::Path;
use std::time::Instant;

use contracts::{
    Coefficient, ContractError, FieldSpec, GridMeta, MeshOptions, MeshSource, Precision,
    RESULT_3_CONTRACT, Result3Meta, Scene, SolverOptions, Study, TagFlow, TerminalFlow,
    ThreadsSource, ThreadsSummary, VOXEL_SUMMARY_VERSION, VoxelDevice, VoxelLevel, VoxelOptions,
    VoxelPerfusionSummary, VoxelPhases, VoxelSummary, VoxelTerminals, VoxelTransportSummary,
    VoxelTransportTimings, check_voxels,
};
use rayon::ThreadPoolBuilder;
use rayon::prelude::*;
use vessels::{TreeId, VesselTrees};

use crate::perfusion::{self, PerfusionSolution};
use crate::problem::terminal_tree;
use crate::store::{FieldLevels, RESULT_STORE, Store, Total};
use crate::transport::{Transport, TransportPlan};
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
/// vessel set are read and checked (a run that fails before leaves them in place; one that
/// fails after removes what it wrote of its own store).
///
/// The run takes the study and its scene (`format: "voxels"`, checked against the study by
/// [`check_voxels`]) first, before it opens a device, so their errors are the run's whatever
/// `device` asks for; then the vessel set. It assembles the perfusion problem and solves it on
/// `device` ([`DeviceChoice::Cuda`] CUDA device 0, [`DeviceChoice::Auto`] that device where it
/// opens and else the CPU, with a line on stderr saying why) with `threads` host threads (else
/// [`THREADS_ENV`], else the CPUs the process may use), in the study's `voxel.precision` on CUDA
/// and in double on the CPU. Then it transports each field of the study, one after the other,
/// on the same device and in the same precision, from time 0 to `time.end` (its base step the
/// step at which the median tissue cell is stable, at most `voxel.curve_dt` and `time.end`,
/// stopping at every output and curve time), and writes the store:
///
/// - the properties `pressure` (the tissue's, Pa, NaN in a voxel without one), `lumen_fraction`
///   and `tissue_fraction` (each voxel's share, 1), and with beads `bead_tag` (the bead each
///   voxel lies in: 0 none, 1 arterial, 2 portal, 3 venous), every coarse level the plain mean;
/// - each field's concentration in the blood at every output time (mM, NaN in a voxel outside
///   the blood: a bead, no tissue), every coarse level the mean weighted by the blood volume
///   `porosity * tissue_fraction`; at an output time not in `voxel.full_resolution_times` (where
///   the study lists them) without levels 0 and 1 ([`FieldLevels::Coarse`]);
/// - the vessel pieces of the trees with the flow into each from the side of its tree's root (in
///   um^3/s, negative where the blood flows towards the root, as in the venous tree) and each
///   field's concentration in their lumen at every output time; with beads, which do not
///   simulate the trees, the pieces of the same graph with the flow and the concentrations NaN,
///   rasterized as the store is written, and none where the trees do not rasterize as that
///   graph (a line on stderr says why; the beads need only the terminals);
/// - the totals at every curve time (`voxel.curve_dt` from 0, and `time.end`): per field the
///   amounts in the blood and in the lumen, the amounts that entered and left through each tag
///   (the beads of a tag, the roots of a tree), the amount the compensation of the flows'
///   continuity residual added, and the balance residual `amount - amount(0) - inflow +
///   outflow - continuity` relative to `amount(0) + inflow`.
///
/// Every step but the summary's file runs on a rayon pool of the run's threads; the store and
/// the numbers of the summary (but its timings) are the same on any number of them, and on a
/// CUDA device the same on every run of the same build.
///
/// Errors: [`VoxelError::Cuda`] for [`DeviceChoice::Cuda`] where no CUDA device opens;
/// [`VoxelError::Contract`] for a number of threads of 0 or a [`THREADS_ENV`] that is no number,
/// and for a study or scene that cannot be read or is not a voxel study;
/// [`VoxelError::HostMemory`] for a grid the host has too little memory for
/// ([`host::ensure_host_fits`]), before the vessel set is read; and every error of
/// [`PerfusionProblem::assemble`], [`perfusion::solve`], [`TransportPlan::new`],
/// [`TransportPlan::with_dt`], [`Transport`] and [`Store`].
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
    let options = study.voxel.clone().unwrap_or_default();
    let precision = options.precision;
    let not_run = parts_not_run(&study);
    if !not_run.is_empty() {
        eprintln!(
            "slidesim: the voxel engine does not run the study's {}",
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
    let ran = pool.install(|| {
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
            fields: study.fields.iter().map(|f| f.id.clone()).collect(),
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
        let mut output = writing.elapsed().as_secs_f64();

        let stops = stops(&study.time.outputs, study.time.end, options.curve_dt);
        let mut totals = vec![Total {
            name: "time".into(),
            units: "s".into(),
            description: "the times of the time courses".into(),
            values: (stops.iter()).filter(|s| s.curve).map(|s| s.t).collect(),
        }];
        let mut transport = Vec::new();
        let mut transport_time = 0.0;
        for field in &study.fields {
            let run = Transported {
                problem: &problem,
                flow: &solution,
                field,
                options: &options,
                device: &on,
                precision,
                end: study.time.end,
                stops: &stops,
                lumen: !beads,
            };
            let (summary, courses) = transport_field(&run, &mut store)?;
            transport_time += summary.timings.plan + summary.timings.steps;
            output += summary.timings.output;
            totals.extend(courses);
            transport.push(summary);
        }

        let writing = Instant::now();
        store.write_totals(&totals)?;
        store.finish()?;
        output += writing.elapsed().as_secs_f64();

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
            transport,
            phases: VoxelPhases {
                setup,
                perfusion: solve,
                transport: transport_time,
                output,
                total: started.elapsed().as_secs_f64(),
            },
        };
        let path = out.join(SUMMARY_FILE);
        let text = serde_json::to_string_pretty(&summary).expect("a summary is JSON") + "\n";
        std::fs::write(&path, text)
            .map_err(|e| VoxelError::Store(format!("cannot write {}: {e}", path.display())))?;
        Ok(summary)
    });
    if ran.is_err() {
        // A run that fails leaves no partial store behind (the properties of a perfusion whose
        // transport failed, say): the store and the summary are a finished run's alone. The
        // run's own error is the one reported, whatever the removal meets.
        let _ = prepare_out(out);
    }
    ran
}

/// A time the transport of a run stops at: an output time, a curve time of the totals, or both.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Stop {
    /// The time in s.
    t: f64,
    /// The index of the output time, where it is one.
    output: Option<usize>,
    /// Whether the totals are taken.
    curve: bool,
}

/// The times a run's transport stops at, ascending from 0: the output times `outputs` and the
/// curve times `k curve_dt` below `end` and `end` itself. A curve time within `1e-9 curve_dt` of
/// an output time is that time, so that rounding does not put a sliver of a step between them.
fn stops(outputs: &[f64], end: f64, curve_dt: f64) -> Vec<Stop> {
    let near = 1e-9 * curve_dt;
    let mut curve: Vec<f64> = (0u64..)
        .map(|k| k as f64 * curve_dt)
        .take_while(|&t| t < end - near)
        .collect();
    curve.push(end);
    let mut stops: Vec<Stop> = (outputs.iter().enumerate())
        .map(|(i, &t)| Stop {
            t,
            output: Some(i),
            curve: false,
        })
        .collect();
    for t in curve {
        match stops.iter_mut().find(|s| (s.t - t).abs() <= near) {
            Some(stop) => stop.curve = true,
            None => stops.push(Stop {
                t,
                output: None,
                curve: true,
            }),
        }
    }
    stops.sort_by(|a, b| a.t.total_cmp(&b.t));
    stops
}

/// The transport of one field of a run ([`transport_field`]): what it needs from the run.
struct Transported<'a> {
    /// The perfusion problem.
    problem: &'a PerfusionProblem,
    /// Its steady flows.
    flow: &'a PerfusionSolution,
    /// The field.
    field: &'a FieldSpec,
    /// The study's `voxel` options.
    options: &'a VoxelOptions,
    /// The device.
    device: &'a Device,
    /// The precision on a CUDA device.
    precision: Precision,
    /// `time.end`.
    end: f64,
    /// The times the transport stops at ([`stops`]).
    stops: &'a [Stop],
    /// Whether the store's vessels are the transport's nodes (trees), whose lumen
    /// concentrations it writes; with beads they stay NaN.
    lumen: bool,
}

/// The transport of the field of `run` from time 0 to `time.end`: its plan
/// ([`TransportPlan::new`]) with the base step at which the median tissue cell is stable
/// ([`TransportPlan::base_dt`]), at most `voxel.curve_dt` and `time.end`, and its levels;
/// advanced from stop to stop ([`stops`], [`Transport::advance`]: the base steps of the plan's
/// step, the last before a stop shortened to it). At each output time it writes the field into
/// `store`, weighted by the blood volume `porosity * tissue_fraction`, every level or without
/// levels 0 and 1 ([`FieldLevels::Coarse`]) at a time `voxel.full_resolution_times` does not
/// list, and in trees mode the lumen concentrations of the vessel pieces; at each curve time it
/// takes its totals ([`field_totals`]).
fn transport_field(
    run: &Transported<'_>,
    store: &mut Store,
) -> Result<(VoxelTransportSummary, Vec<Total>), VoxelError> {
    let field = run.field;
    let planning = Instant::now();
    let plan = TransportPlan::new(run.problem, run.flow, field, run.options)?;
    let stable_dt = plan.stable_dt();
    let dt = plan.base_dt().min(run.options.curve_dt).min(run.end);
    let plan = plan.with_dt(dt)?;
    let tags = boundary_tags(&plan);
    let mut transport = Transport::new(plan, run.device, run.precision)?;
    let plan_time = planning.elapsed().as_secs_f64();

    let Coefficient::Constant(porosity) = field.porosity else {
        unreachable!("the plan refuses a porosity by map");
    };
    let weight: Vec<f32> = (run.problem.fractions.tissue.par_iter())
        .map(|&t| (porosity * f64::from(t)) as f32)
        .collect();
    let full = |t: f64| match &run.options.full_resolution_times {
        Some(times) => times.contains(&t),
        None => true,
    };

    let mut curves = Curves::new(&tags);
    let (mut steps_time, mut output_time) = (0.0, 0.0);
    for stop in run.stops {
        let stepping = Instant::now();
        transport.advance(stop.t)?;
        if stop.curve {
            curves.take(&transport, &tags)?;
        }
        steps_time += stepping.elapsed().as_secs_f64();
        if let Some(i) = stop.output {
            let writing = Instant::now();
            let values = transport.tissue()?;
            let levels = if full(stop.t) {
                FieldLevels::All
            } else {
                FieldLevels::Coarse
            };
            store.write_field(&field.id, i, &values, Some(&weight), levels)?;
            drop(values);
            if run.lumen {
                store.write_vessel_field(&field.id, i, &transport.nodes()?)?;
            }
            output_time += writing.elapsed().as_secs_f64();
        }
    }

    let base_steps = transport.steps();
    let levels = transport.plan().levels();
    let counts = levels.histogram();
    let mut faces = vec![0u64; counts.len()];
    for &l in &levels.face {
        faces[usize::from(l)] += 1;
    }
    let levels = (counts.iter().zip(&faces).enumerate())
        .map(|(l, (&cells, &faces))| {
            let steps = base_steps.saturating_mul(1u64 << l);
            VoxelLevel {
                level: l as u32,
                cells,
                faces,
                steps,
                face_events: faces.saturating_mul(steps),
            }
        })
        .collect();
    let residual = curves.residual.iter().fold(0.0, |m: f64, r| m.max(r.abs()));
    let summary = VoxelTransportSummary {
        field: field.id.clone(),
        base_dt: dt,
        stable_dt,
        base_steps,
        levels,
        residual,
        timings: VoxelTransportTimings {
            plan: plan_time,
            steps: steps_time,
            output: output_time,
        },
    };
    Ok((summary, field_totals(&field.id, &tags, curves)))
}

/// The tags of the boundaries of `plan` ([`TransportPlan::boundaries`]), each once, in the order
/// of their first boundary: the bead tags, or the roots' tags (a tree of several roots has one
/// tag).
fn boundary_tags(plan: &TransportPlan) -> Vec<String> {
    let mut tags: Vec<String> = Vec::new();
    for b in plan.boundaries() {
        if !tags.contains(&b.tag) {
            tags.push(b.tag.clone());
        }
    }
    tags
}

/// The time courses of a field's totals, a value per curve time ([`field_totals`]).
struct Curves {
    /// The amount in the tissue's blood.
    blood: Vec<f64>,
    /// The amount in the trees' lumen.
    lumen: Vec<f64>,
    /// The amount that entered through each tag since time 0.
    inflow: Vec<Vec<f64>>,
    /// The amount that left through each tag since time 0.
    outflow: Vec<Vec<f64>>,
    /// The amount the compensation of the continuity residual added since time 0.
    continuity: Vec<f64>,
    /// The balance residual.
    residual: Vec<f64>,
    /// The amount at time 0, the first taken.
    start: Option<f64>,
}

impl Curves {
    /// No values yet, of the tags `tags`.
    fn new(tags: &[String]) -> Curves {
        Curves {
            blood: Vec::new(),
            lumen: Vec::new(),
            inflow: vec![Vec::new(); tags.len()],
            outflow: vec![Vec::new(); tags.len()],
            continuity: Vec::new(),
            residual: Vec::new(),
            start: None,
        }
    }

    /// Takes the totals of `transport` now, its boundaries summed per tag of `tags`
    /// ([`boundary_tags`]) in their order.
    ///
    /// Errors: those of [`Transport::amounts`] and [`Transport::boundary`].
    fn take(&mut self, transport: &Transport, tags: &[String]) -> Result<(), VoxelError> {
        let amounts = transport.amounts()?;
        let boundary = transport.boundary()?;
        let mut inflow = vec![0.0; tags.len()];
        let mut outflow = vec![0.0; tags.len()];
        for (b, boundary_of) in transport.plan().boundaries().iter().enumerate() {
            let tag = (tags.iter())
                .position(|t| *t == boundary_of.tag)
                .expect("every boundary's tag is one of the tags");
            inflow[tag] += boundary.inflow[b];
            outflow[tag] += boundary.outflow[b];
        }
        let amount = amounts.blood + amounts.lumen;
        let start = *self.start.get_or_insert(amount);
        let entered: f64 = boundary.inflow.iter().sum();
        let left: f64 = boundary.outflow.iter().sum();
        let balance = amount - start - entered + left - boundary.continuity;
        let scale = start + entered;
        self.residual.push(if scale > 0.0 {
            balance / scale
        } else {
            balance
        });
        self.blood.push(amounts.blood);
        self.lumen.push(amounts.lumen);
        for (tag, (i, o)) in inflow.into_iter().zip(outflow).enumerate() {
            self.inflow[tag].push(i);
            self.outflow[tag].push(o);
        }
        self.continuity.push(boundary.continuity);
        Ok(())
    }
}

/// The totals of the field `id` from its time courses `curves` over the tags `tags`, in this
/// order (amounts in mM um^3, the residual relative):
///
/// - `<id>.amount.blood`, `<id>.amount.lumen`: the amounts in the tissue's blood and in the
///   trees' lumen;
/// - `<id>.inflow.<tag>`, `<id>.outflow.<tag>` for each tag: the amounts that entered and left
///   through the tag's beads or roots since time 0;
/// - `<id>.continuity`: the amount the compensation of the flows' continuity residual added
///   since time 0 (negative where it removed);
/// - `<id>.residual`: the balance `amount(t) - amount(0) - inflow + outflow - continuity`
///   relative to `amount(0) + inflow` (absolute where that is 0), rounding alone.
fn field_totals(id: &str, tags: &[String], curves: Curves) -> Vec<Total> {
    let total = |name: String, units: &str, description: String, values: Vec<f64>| Total {
        name,
        units: units.into(),
        description,
        values,
    };
    let amount = "mM um^3";
    let mut totals = vec![
        total(
            format!("{id}.amount.blood"),
            amount,
            format!("the amount of {id} in the tissue's blood"),
            curves.blood,
        ),
        total(
            format!("{id}.amount.lumen"),
            amount,
            format!("the amount of {id} in the lumen of the trees"),
            curves.lumen,
        ),
    ];
    for ((tag, inflow), outflow) in tags.iter().zip(curves.inflow).zip(curves.outflow) {
        totals.push(total(
            format!("{id}.inflow.{tag}"),
            amount,
            format!("the amount of {id} that entered through {tag} since time 0"),
            inflow,
        ));
        totals.push(total(
            format!("{id}.outflow.{tag}"),
            amount,
            format!("the amount of {id} that left through {tag} since time 0"),
            outflow,
        ));
    }
    totals.push(total(
        format!("{id}.continuity"),
        amount,
        format!(
            "the amount of {id} the compensation of the flows' continuity residual added since \
             time 0"
        ),
        curves.continuity,
    ));
    totals.push(total(
        format!("{id}.residual"),
        "1",
        format!(
            "the balance of {id}, amount - amount(0) - inflow + outflow - continuity, relative \
             to amount(0) + inflow"
        ),
        curves.residual,
    ));
    totals
}

/// The parts of `study` the voxel engine does not run, as the study names them: `cells`,
/// `result.raster`, and the finite elements' `solver` and `mesh` options where the study sets
/// them. The run prints them in one line on stderr.
pub fn parts_not_run(study: &Study) -> Vec<String> {
    let mut parts = Vec::new();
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

    use contracts::Study;

    use super::{Stop, parts_not_run, stops};

    /// The trees study of set 10, as loaded.
    fn study() -> Study {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/voxels");
        Study::load(dir.join("vessels_10_ged_trees.study.json")).unwrap()
    }

    #[test]
    fn the_parts_not_run_are_those_the_study_names() {
        let mut study = study();
        // The fields, the time and every voxel option are run.
        assert!(parts_not_run(&study).is_empty());
        study.mesh.refinements = 1;
        study.solver.linear_rtol = 1e-8;
        assert_eq!(parts_not_run(&study), ["solver", "mesh.refinements"]);
    }

    #[test]
    fn the_transport_stops_at_the_output_and_the_curve_times() {
        let at = |t: f64, output: Option<usize>, curve: bool| Stop { t, output, curve };
        assert_eq!(
            stops(&[0.0, 1.5, 3.0], 3.0, 1.0),
            [
                at(0.0, Some(0), true),
                at(1.0, None, true),
                at(1.5, Some(1), false),
                at(2.0, None, true),
                at(3.0, Some(2), true),
            ]
        );
        // A curve time within rounding of an output time is that time; the last curve time is
        // the end, however short its interval; an output time after 0 alone.
        let tenth = 0.1;
        assert_eq!(
            stops(&[0.3, 0.35], 0.35, tenth),
            [
                at(0.0, None, true),
                at(tenth, None, true),
                at(2.0 * tenth, None, true),
                at(0.3, Some(0), true),
                at(0.35, Some(1), true),
            ]
        );
    }
}
