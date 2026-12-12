//! A voxel run end to end on a CUDA device in single precision ([`voxel::run::run`]): the same
//! store bit for bit and the same numbers on every run of the same build, the balance of its totals
//! closed to 1e-6 by their double sums, no concentration below 0, the step of `time.dt` as on the
//! CPU, and a run the device's free memory cannot hold refused before the perfusion; and the
//! output's levels, made on the device and copied to the host while it steps on, the bits of the
//! host's. With cells, a run in double gives the totals of the CPU's run to 1e-10, its balance
//! closes in double and in single, and the cells take at most their model's budget of bytes of the
//! device per voxel ([`cells_bytes_per_voxel_max`]); so with the SPT model's two fields in one law
//! and with a field linked in no law. With the bile phase, a run in double gives the totals of the
//! CPU's run to 1e-10, and the device memory it adds is the buffers the engine counts.
//!
//! Each test needs a CUDA device: without one it prints `SKIP: no CUDA device` and passes, and
//! fails where `VOXSTRATA_REQUIRE_CUDA=1` ([`voxel::testing::cuda_or_skip`]).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLockWriteGuard};

use contracts::{
    PERFUSION_RTOL, Precision, Study, VoxelPhases, VoxelSummary, VoxelWellLinks, voxel_field,
};
use cudarc::driver::CudaContext;
use serde_json::{Value, json};
use voxel::cells::CellModel;
use voxel::cuda::memory::{
    BYTES_PER_VOXEL_MAX, Diffusing, FieldNeed, FlowCounts, GRANULE, POOL_CHUNK, PhaseNeed,
    cells_bytes, cells_bytes_per_voxel_max, early_need, ensure_run_fits, flows_buffers,
    observe_buffers, observe_bytes, output_buffers, solve_bytes, transport_buffers,
};
use voxel::observe::Observation;
use voxel::run::{
    DeviceChoice, RunOptions, SUMMARY_FILE, run, run_with, run_with_flows_hook,
    run_with_perfusion_rtol,
};
use voxel::store::{RESULT_STORE, multiscale};
use voxel::testing::{self, cuda_or_skip, device_pyramid};
use voxel::transport::{DeviceFlows, PlanSizes, Transport, diffusing_of};
use voxel::{PerfusionProblem, VoxelError, perfusion};
use zarrs::array::Array;
use zarrs::filesystem::FilesystemStore;

mod common;

use common::bile::bile_study;
use common::cells::{bolus, cells_section, cubic, decay_study, spt_study, two_links};
use common::reference::{Case, DEFAULT_DT};
use common::studies;
use common::sweep::{on_cuda, perfused_on_device, random_state};
use common::transport::{on_one_thread, set_10, set_10_flow_on};

/// The threads of the runs with cells, on the CPU and on the host of a CUDA run.
const THREADS: usize = 8;

/// An empty directory for the test `name`.
fn scratch(name: &str) -> PathBuf {
    studies::scratch("run-cuda", name)
}

/// The shipped study of set 10 in `mode` at `voxel_um` over 20 s, its output times 0, 10 and
/// 20 s, written into `dir`. Its field enters an empty tissue at 0.5 mM: a field that moves.
fn study(dir: &Path, mode: &str, voxel_um: f64) -> PathBuf {
    studies::shipped_study(dir, mode, voxel_um, |study| {
        assert_eq!(study["fields"][0]["initial"], 0.0);
        study["time"]["end"] = Value::from(20.0);
        study["time"]["outputs"] = serde_json::json!([0.0, 10.0, 20.0]);
    })
}

/// Every file under `dir` by its path relative to it, with its bytes.
fn files(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut files = BTreeMap::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(at) = pending.pop() {
        for entry in std::fs::read_dir(&at).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else {
                let bytes = std::fs::read(&path).unwrap();
                files.insert(path.strip_prefix(dir).unwrap().to_path_buf(), bytes);
            }
        }
    }
    files
}

/// Every file of the store of a run `dir` ([`files`]), its root's metadata without the sections
/// of the run's record that differ from run to run ([`common::without_run_details`]).
fn store_files(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut files = files(dir);
    let root = (files.get_mut(Path::new("zarr.json"))).expect("the root's metadata");
    *root = common::without_run_details(root);
    files
}

/// The summary in `out` without its timings, which differ from run to run.
fn numbers(out: &Path) -> Value {
    let text = std::fs::read_to_string(out.join(SUMMARY_FILE)).unwrap();
    let mut summary: Value = serde_json::from_str(&text).unwrap();
    summary.as_object_mut().unwrap().remove("phases");
    for transport in summary["transport"].as_array_mut().unwrap() {
        transport.as_object_mut().unwrap().remove("timings");
    }
    summary
}

#[test]
fn a_single_precision_run_is_the_same_on_every_run() {
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    for mode in ["trees", "beads"] {
        let dir = scratch(mode);
        let study = study(&dir, mode, 1000.0);
        let outs = ["first", "second"].map(|name| dir.join(name));
        for out in &outs {
            let summary = run(&study, out, &RunOptions::new(DeviceChoice::Cuda, Some(1))).unwrap();
            assert_eq!(summary.device.precision, contracts::Precision::Single);
            for transport in &summary.transport {
                // The trees' well links from their compact table, which the card has room for.
                let table = (mode == "trees").then_some(VoxelWellLinks::Table);
                assert_eq!(transport.well_links, table, "{mode}: the well links");
                assert!(
                    transport.residual <= 1e-6,
                    "{mode}: balance residual {:e}",
                    transport.residual
                );
            }
        }
        let [first, second] = [0, 1].map(|n| store_files(&outs[n].join(RESULT_STORE)));
        assert!(first.len() > 10, "{mode}: {} files", first.len());
        assert_eq!(
            first.keys().collect::<Vec<_>>(),
            second.keys().collect::<Vec<_>>(),
            "{mode}"
        );
        for (path, bytes) in &first {
            assert!(second[path] == *bytes, "{mode}: {path:?} differs");
        }
        assert_eq!(numbers(&outs[0]), numbers(&outs[1]), "{mode}");
        // The record names the card and the most the run held on it.
        let root = std::fs::read(outs[0].join(RESULT_STORE).join("zarr.json")).unwrap();
        let root: Value = serde_json::from_slice(&root).unwrap();
        let record: contracts::Provenance =
            serde_json::from_value(root["attributes"]["voxstrata"]["provenance"].clone()).unwrap();
        let devices = &record.infrastructure.devices;
        assert_eq!(devices.len(), 1, "{mode}: {devices:?}");
        assert_eq!(devices[0].name, dev.name(), "{mode}");
        let runtimes = record.runtimes.expect("the run's runtimes");
        assert_eq!(runtimes.device_peak_bytes.len(), 1, "{mode}");
        assert!(runtimes.device_peak_bytes[0] > 0, "{mode}: {runtimes:?}");

        // The field at level 0: 0 in the blood at time 0, entering it after, never below 0.
        let storage = Arc::new(FilesystemStore::new(outs[0].join(RESULT_STORE)).unwrap());
        let array = Array::open(storage, "/fields/ged/0").unwrap();
        let values: Vec<f32> = array.retrieve_array_subset(&array.subset_all()).unwrap();
        let per_time = values.len() / 3;
        let blood = |t: usize| {
            values[t * per_time..(t + 1) * per_time]
                .iter()
                .filter(|v| !v.is_nan())
        };
        assert!(blood(0).all(|&c| c == 0.0), "{mode}: the field at time 0");
        assert!(blood(2).any(|&c| c > 0.0), "{mode}: the field at 20 s");
        let low = values
            .iter()
            .filter(|v| !v.is_nan())
            .fold(f32::INFINITY, |m, &c| m.min(c));
        assert!(low >= 0.0, "{mode}: a concentration of {low}");
        eprintln!(
            "{mode}: {} files of the store the same on two runs, residual {}",
            first.len(),
            serde_json::to_string(&numbers(&outs[0])["transport"][0]["residual"]).unwrap()
        );
    }
}

#[test]
fn a_run_short_of_room_for_the_table_walks_the_bins() {
    // Set 10 trees at 200 um with balls of 20000 um, some 3 links per voxel, so that walking the
    // bins takes fewer bytes than the compact table of the well links, by more than the pool's
    // step the early check counts in. On the whole card the run reads the table; with the
    // device's free memory capped a byte below the table's need and a tenth of the card (the
    // early check's own count) it walks the bins, its balance closed and its summary naming
    // `bins`, and its store and numbers are the table's run's bit for bit.
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let dir = scratch("bins");
    let path = study(&dir, "trees", 200.0);
    let scene_path = dir.join("vessels_10_ged_trees.scene.json");
    let mut scene: Value =
        serde_json::from_str(&std::fs::read_to_string(&scene_path).unwrap()).unwrap();
    scene["mesh"]["terminal_ball_um"] = Value::from(20000.0);
    std::fs::write(&scene_path, scene.to_string()).unwrap();
    // The early check's needs, from the problem's sizes (its one field, no cells, no curves).
    let study_spec = Study::load(&path).unwrap();
    let contracts::MeshSource::Voxels(spec) = contracts::Scene::load(&scene_path).unwrap().mesh
    else {
        panic!("not a voxels scene");
    };
    let raw = vessels::VesselTrees::load(&spec.path).unwrap();
    let problem = rayon::ThreadPoolBuilder::new()
        .num_threads(THREADS)
        .build()
        .unwrap()
        .install(|| PerfusionProblem::assemble(&spec, &study_spec.perfusion.unwrap(), &raw))
        .unwrap();
    let sizes = PlanSizes::of(&problem);
    assert!(
        study_spec
            .voxel
            .as_ref()
            .is_none_or(|v| v.regions.is_empty() && v.mri.is_none())
    );
    let field = &study_spec.fields[0];
    let diffusing = diffusing_of(field, spec.voxel_um, sizes.dims, study_spec.time.dt);
    let need = |table| early_need(&sizes, &[diffusing], None, None, Precision::Single, table);
    let (table, bins) = (need(true), need(false));
    eprintln!(
        "{:.2} links per voxel: the table {table} bytes, the bins {bins}",
        sizes.well_links as f64 / sizes.voxels as f64
    );
    assert!(bins < table, "the bins take fewer bytes");
    let summaries = [(false, "table"), (true, "bins")].map(|(capped, name)| {
        let _cap = capped.then(|| testing::cap_free_memory(table + dev.total_memory() / 10 - 1));
        run(
            &path,
            &dir.join(name),
            &RunOptions::new(DeviceChoice::Cuda, Some(1)),
        )
        .unwrap()
    });
    let [on_the_card, short] = summaries;
    assert_eq!(
        on_the_card.transport[0].well_links,
        Some(VoxelWellLinks::Table)
    );
    assert_eq!(short.transport[0].well_links, Some(VoxelWellLinks::Bins));
    // The perfusion's solve chooses by the same rule on its own, smaller, need: the table on the
    // whole card; either way under the cap, named in the summary.
    assert_eq!(
        on_the_card.perfusion.well_links,
        Some(VoxelWellLinks::Table)
    );
    let solve_way = short.perfusion.well_links;
    eprintln!("the capped run's solve: {solve_way:?}");
    assert!(solve_way.is_some());
    let residual = short.transport[0].residual;
    assert!(residual <= 1e-12, "the balance residual {residual:e}");
    let [first, second] =
        ["table", "bins"].map(|name| store_files(&dir.join(name).join(RESULT_STORE)));
    assert_eq!(first, second, "the stores");
    let mut bins_numbers = numbers(&dir.join("bins"));
    bins_numbers["transport"][0]["well_links"] = Value::from("table");
    bins_numbers["perfusion"]["well_links"] = Value::from("table");
    assert_eq!(numbers(&dir.join("table")), bins_numbers, "the numbers");
}

/// A run on a CUDA device steps with the study's `time.dt` as the CPU does: the same step, steps
/// and sweep depth, the Courant number to 1e-6; and its summary reports the implicit diffusion as
/// the CPU's does, by Jacobi at the same diffusion number to 1e-6 in single, and in double the
/// CPU's diffusion bit for bit (its diffusion number, preconditioner and iterations).
#[test]
fn a_cuda_run_steps_with_time_dt_as_the_cpu() {
    let Some(_dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let dir = scratch("time-dt");
    let path = study(&dir, "trees", 1000.0);
    let on_cuda = run(
        &path,
        &dir.join("cuda"),
        &RunOptions::new(DeviceChoice::Cuda, Some(1)),
    )
    .unwrap();
    let on_cpu = run(
        &path,
        &dir.join("cpu"),
        &RunOptions::new(DeviceChoice::Cpu, Some(1)),
    )
    .unwrap();
    let (g, c) = (&on_cuda.transport[0], &on_cpu.transport[0]);
    eprintln!(
        "{} steps of {} s, depth {}, Courant number {:.4e}",
        g.steps, g.dt, g.depth, g.courant
    );
    let value: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(g.dt, value["time"]["dt"].as_f64().unwrap());
    assert_eq!((g.dt, g.steps, g.depth), (c.dt, c.steps, c.depth));
    // The well links named on the device alone, the sweep's and the perfusion's solve's.
    let table = Some(VoxelWellLinks::Table);
    assert_eq!((g.well_links, c.well_links), (table, None));
    assert_eq!(
        (on_cuda.perfusion.well_links, on_cpu.perfusion.well_links),
        (table, None)
    );
    // The device's Courant number is of its flows in single precision, rounded once from the
    // host's.
    assert!(
        (g.courant / c.courant - 1.0).abs() <= 1e-6,
        "{} on the device, {} on the CPU",
        g.courant,
        c.courant
    );
    assert!(g.residual <= 1e-6, "{:e}", g.residual);
    let (gd, cd) = (g.diffusion.unwrap(), c.diffusion.unwrap());
    eprintln!("the diffusion on the device {gd:?}, on the CPU {cd:?}");
    assert_eq!(gd.preconditioner, contracts::VoxelPreconditioner::Jacobi);
    assert_eq!(gd.preconditioner, cd.preconditioner);
    assert!(
        (gd.kappa / cd.kappa - 1.0).abs() <= 1e-6,
        "{gd:?} against {cd:?}"
    );
    assert!(gd.iterations_max >= 1, "{gd:?}");
    // In double the device's diffusion is the CPU's, each run solving its own perfusion.
    let double = dir.join("double");
    std::fs::create_dir_all(&double).unwrap();
    let path = studies::shipped_study(&double, "trees", 1000.0, |study| {
        study["time"]["end"] = Value::from(20.0);
        study["time"]["outputs"] = json!([0.0, 10.0, 20.0]);
        study["voxel"]["precision"] = json!("double");
    });
    let on_cuda = run(
        &path,
        &double.join("cuda"),
        &RunOptions::new(DeviceChoice::Cuda, Some(1)),
    )
    .unwrap();
    let on_cpu = run(
        &path,
        &double.join("cpu"),
        &RunOptions::new(DeviceChoice::Cpu, Some(1)),
    )
    .unwrap();
    assert_eq!(on_cuda.device.precision, Precision::Double);
    let (gd, cd) = (
        on_cuda.transport[0].diffusion,
        on_cpu.transport[0].diffusion,
    );
    assert!(gd.is_some() && gd == cd, "{gd:?} against {cd:?}");
}

/// The lines the run logs at the info level and above, its progress on stderr in the CLI.
static LINES: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// A logger which keeps the run's lines in [`LINES`].
struct Lines;

impl log::Log for Lines {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= log::Level::Info
    }

    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            LINES.lock().unwrap().push(record.args().to_string());
        }
    }

    fn flush(&self) {}
}

/// Keeps the runs' lines in [`LINES`] from now on, the lines kept before dropped: a test holding
/// the devices alone (`_alone`, [`voxel::testing::device_alone`]), so that the lines kept from
/// then on are those of its own runs, though the logger is the process's and the tests run as
/// threads of one process under `cargo test`.
fn keep_lines(_alone: &RwLockWriteGuard<'static, ()>) {
    // The logger of a process is set once: a test after another in the same process keeps it.
    let _ = log::set_logger(&Lines);
    log::set_max_level(log::LevelFilter::Info);
    LINES.lock().unwrap().clear();
}

/// The device memory the refusals' tests leave free, below what a transport of set 10 trees
/// needs at 400 um and at 1000 um.
const LEFT: u64 = 64 << 20;

#[test]
fn a_run_beyond_the_free_memory_is_refused_before_the_perfusion() {
    // Set 10 trees at 400 um, whose parts on the device need at most 302 MB, the transport's
    // flows and arrays at the higher of their build's peak and the sweep's (above the blood's
    // perfusion solve, within 64 bytes per voxel), nine times the driver pool's step
    // (`POOL_CHUNK`), with all the device's memory but 64 MiB taken by a buffer of the test: the
    // run is refused with the transport's need and the free bytes once the problem is assembled,
    // before the perfusion is solved (no progress line of it), and leaves no output. The free
    // memory is the device's: the test runs alone (.config/nextest.toml, and `device_alone` among
    // the tests of a process) and needs an idle GPU, which no other process allocates on
    // meanwhile (`CUDA_VISIBLE_DEVICES`).
    let Some(dev) = cuda_or_skip() else { return };
    let alone = voxel::testing::device_alone();
    keep_lines(&alone);
    let dir = scratch("refused");
    let study = study(&dir, "trees", 400.0);
    let out = dir.join("out");
    let stream = CudaContext::new(dev.ordinal()).unwrap().default_stream();
    // The memory the device's pool holds for the process, which the run counts as free.
    voxel::testing::trim_pool(&dev).unwrap();
    let free = dev.free_memory().unwrap();
    let taken = stream.alloc_zeros::<u8>((free - LEFT) as usize).unwrap();
    stream.synchronize().unwrap();
    let left = dev.free_memory().unwrap();
    let error = run(&study, &out, &RunOptions::new(DeviceChoice::Cuda, Some(1))).unwrap_err();
    drop(taken);
    eprintln!("{left} bytes free: {error}");
    let VoxelError::Memory { part, needed, free } = &error else {
        panic!("not a memory error: {error}");
    };
    // The run's part of the largest need, the transport: its estimate, not the pool's floor, is
    // what refuses the run.
    assert_eq!(
        part,
        "the transport of field 'ged' (the build of its flows and its arrays, before the depth \
         of its sweep is known)"
    );
    assert!(free < needed && *needed > 4 * POOL_CHUNK, "{error}");
    let lines = LINES.lock().unwrap().clone();
    assert_eq!(lines, ["voxel run: setup"]);
    assert!(
        !out.exists() || files(&out).is_empty(),
        "the run left outputs"
    );
}

#[test]
fn a_run_counts_the_device_memory_freed_before_it_as_free() {
    // All the device's memory but LEFT taken by a buffer of the test on the context's default
    // stream and freed, the stream not synchronized: the device's memory pool, which the
    // process's code shares, keeps it, and the driver counts it as taken, as after another
    // part of the process freed its buffers. A run of set 10 trees at 1000 um, whose transport
    // needs more than LEFT, gives the pool's memory back before it reads the free memory, as its
    // parts do before they allocate, and is not refused. The test takes the device alone
    // (.config/nextest.toml, and `device_alone` among the tests of a process).
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let dir = scratch("freed");
    let study = study(&dir, "trees", 1000.0);
    let stream = CudaContext::new(dev.ordinal()).unwrap().default_stream();
    voxel::testing::trim_pool(&dev).unwrap();
    let free = dev.free_memory().unwrap();
    drop(stream.alloc_zeros::<u8>((free - LEFT) as usize).unwrap());
    let kept = dev.free_memory().unwrap();
    assert!(
        kept < free / 2,
        "the pool keeps the freed buffer: {kept} bytes free of {free}"
    );
    run(
        &study,
        &dir.join("out"),
        &RunOptions::new(DeviceChoice::Cuda, Some(1)),
    )
    .unwrap();
}

/// The bits of each value of each level of `levels`.
fn level_bits(levels: &[Vec<f32>]) -> Vec<Vec<u32>> {
    (levels.iter())
        .map(|level| level.iter().map(|v| v.to_bits()).collect())
        .collect()
}

/// The levels from `first` on of the image of the levels `dims` with level 0 `values` and the
/// weights `weights`, made on the host as the store makes them.
fn host_levels(
    dims: &[[usize; 3]],
    values: &[f32],
    weights: &[f32],
    first: usize,
) -> Vec<Vec<f32>> {
    let mut levels = Vec::new();
    if first == 0 {
        levels.push(values.to_vec());
    }
    levels.extend(multiscale::coarse_levels(
        dims,
        values,
        Some(weights),
        first,
    ));
    levels
}

#[test]
fn the_device_pyramid_equals_the_host_pyramid_bit_for_bit() {
    // Random values with NaN (no cell, or a cell whose value is a NaN of other bits) and weights
    // with zeros on grids of odd dims, halved down to one voxel (four and seven levels: all made
    // on the device, and the device's up to the alignment with the host's after them), from every
    // first level: the device's levels are the host's bits, its NaN `f32::NAN`. Then set 10
    // with beads and with trees (each voxel's slot word the bits of its tissue fraction) at 400
    // um (three levels) in single and double after 40 steps, every level and the coarse ones:
    // the transport's levels are those of its concentrations and the blood volume fractions,
    // made on the host.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    for (dims, seed) in [([7, 5, 3], 1), ([37, 21, 13], 2), ([200, 180, 90], 3)] {
        let mut levels = vec![dims];
        while levels.last().unwrap().iter().any(|&n| n > 1) {
            levels.push(levels.last().unwrap().map(|n: usize| n.div_ceil(2)));
        }
        let n: usize = dims.iter().product();
        let draws = random_state(3 * n, seed);
        let values: Vec<f32> = (0..n)
            .map(|v| {
                if draws[v] < 0.2 {
                    f32::NAN
                } else {
                    (10.0 * draws[n + v]) as f32
                }
            })
            .collect();
        let weights: Vec<f32> = (0..n)
            .map(|v| {
                let w = draws[2 * n + v];
                if w < 0.2 { 0.0 } else { (0.15 * w) as f32 }
            })
            .collect();
        for (first, nan_cells) in (0..levels.len()).flat_map(|f| [(f, false), (f, true)]) {
            let device =
                device_pyramid(&dev, &levels, &values, &weights, first, nan_cells).unwrap();
            let host = host_levels(&levels, &values, &weights, first);
            assert_eq!(
                level_bits(&device),
                level_bits(&host),
                "{dims:?} from level {first}, NaN cells {nan_cells}"
            );
        }
    }

    for mode in ["beads", "trees"] {
        let (problem, flow, field) = set_10_flow_on(mode, 400.0, 8);
        let options = Case::named(&format!("set10_{mode}_400um_bolus")).options();
        let dims = contracts::level_dims(problem.grid.dims);
        assert_eq!(dims.len(), 3);
        let porosity = voxel_field(&field, None).unwrap().porosity;
        let weights: Vec<f32> = (problem.fractions.tissue_values().iter())
            .map(|&t| (porosity * f64::from(t)) as f32)
            .collect();
        for precision in [Precision::Single, Precision::Double] {
            let mut transport = on_cuda(
                &problem, &flow, &field, &options, DEFAULT_DT, &dev, precision,
            );
            transport.advance(40.0 * DEFAULT_DT).unwrap();
            let values = transport.tissue().unwrap();
            assert!(
                values.iter().any(|&v| v > 0.0),
                "{mode} {precision:?}: the field moved"
            );
            for first in [0, 1, 2] {
                let device = transport.field_levels(first).unwrap();
                assert_eq!(device.first(), first);
                let device = device.wait().unwrap();
                let host = host_levels(&dims, &values, &weights, first);
                assert_eq!(
                    level_bits(&device),
                    level_bits(&host),
                    "{mode} {precision:?} from level {first}"
                );
            }
        }
    }
}

#[test]
fn a_cuda_run_writes_what_its_fields_read() {
    // Runs of set 10 with beads and with trees at 400 um in single precision, their outputs at
    // 0, 10 and 20 s: `fields/ged/<k>` at each output time holds the field's concentrations of a
    // second transport, built as the run builds it and stepped to that time, and their coarse
    // levels, bit for bit: the levels copied while the run stepped on are those of the time. In
    // the trees mode `vessels/ged` holds its lumen concentrations at each output time, written by
    // the store's writer as the levels.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    for mode in ["beads", "trees"] {
        let dir = scratch(&format!("writes-what-it-reads-{mode}"));
        let path = study(&dir, mode, 400.0);
        let out = dir.join("out");
        run(&path, &out, &RunOptions::new(DeviceChoice::Cuda, Some(1))).unwrap();

        let study = Study::load(&path).unwrap();
        let (spec, perfusion_spec, _, raw) = set_10(mode, 400.0);
        let field = &study.fields[0];
        let options = study.voxel.clone().unwrap_or_default();
        // The problem and the flows as the run builds them, on one thread as it did.
        let (problem, flows) = on_one_thread(|| {
            let problem = PerfusionProblem::assemble(&spec, &perfusion_spec, &raw).unwrap();
            let (_, on_device) =
                perfusion::solve_on_device(&problem, &dev, Precision::Single, PERFUSION_RTOL)
                    .unwrap();
            let flows =
                DeviceFlows::build(&problem, on_device, &dev, VoxelWellLinks::Table).unwrap();
            (problem, flows)
        });
        let mut transport = Transport::on_device(
            &flows,
            &problem,
            field,
            &options,
            study.time.dt,
            Precision::Single,
        )
        .unwrap();
        let dims = contracts::level_dims(problem.grid.dims);
        let porosity = voxel_field(field, None).unwrap().porosity;
        let weights: Vec<f32> = (problem.fractions.tissue_values().iter())
            .map(|&t| (porosity * f64::from(t)) as f32)
            .collect();
        let storage = Arc::new(FilesystemStore::new(out.join(RESULT_STORE)).unwrap());
        let retrieve = |path: &str| -> Vec<f32> {
            let array = Array::open(storage.clone(), path).unwrap();
            array.retrieve_array_subset(&array.subset_all()).unwrap()
        };
        let stored: Vec<Vec<f32>> = (0..dims.len())
            .map(|k| retrieve(&format!("/fields/ged/{k}")))
            .collect();
        let lumen = (mode == "trees").then(|| retrieve("/vessels/ged"));
        for (i, &t) in study.time.outputs.iter().enumerate() {
            transport.advance(t).unwrap();
            let values = transport.tissue().unwrap();
            let read = host_levels(&dims, &values, &weights, 0);
            for (k, level) in read.iter().enumerate() {
                let at = &stored[k][i * level.len()..(i + 1) * level.len()];
                assert_eq!(
                    level_bits(&[at.to_vec()]),
                    level_bits(std::slice::from_ref(level)),
                    "{mode}: level {k} at {t} s"
                );
            }
            if let Some(lumen) = &lumen {
                let nodes = transport.nodes().unwrap();
                assert!(!nodes.is_empty());
                let at = &lumen[i * nodes.len()..(i + 1) * nodes.len()];
                assert_eq!(
                    level_bits(&[at.to_vec()]),
                    level_bits(&[nodes]),
                    "{mode}: the lumen at {t} s"
                );
            }
        }
    }
}

#[test]
fn the_output_stays_within_64_bytes_per_voxel_with_the_sweep() {
    // Set 10 trees at 200 um in single precision (2.5e7 voxels), the perfusion solved on the
    // device, without and with a volume source (a secretion on every other voxel): from the
    // flows built, which hold the run's one pyramid, through ten steps of a transport with an
    // output's levels made after the fifth (every level, read once the steps are done), the
    // well links found walking the bins (the way BYTES_PER_VOXEL_MAX bounds), the device holds at
    // most BYTES_PER_VOXEL_MAX bytes per voxel at its peak, the graph of a step among them: the
    // output's live bytes counted with the sweep's, not beside them.
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    // in a process of its own, this one's other tests off the device meanwhile: a graph captured
    // before in a process hides the memory of the next
    if !voxel::testing::own_process("the_output_stays_within_64_bytes_per_voxel_with_the_sweep") {
        return;
    }
    let (spec, perfusion_spec, field, raw) = set_10("trees", 200.0);
    let options = Case::named("set10_trees_400um_bolus").options();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(THREADS)
        .build()
        .unwrap();
    let problem =
        pool.install(|| PerfusionProblem::assemble(&spec, &perfusion_spec, &raw).unwrap());
    let dims = contracts::level_dims(problem.grid.dims);
    // A second capture in the process takes the driver's memory the first graph gave back,
    // which the free memory does not show: the graphs are of the same launches, and the first's
    // memory counts for both.
    let mut first_graph = 0;
    for sourced in [false, true] {
        let perfusion = pool.install(|| perfused_on_device(&problem, &dev, sourced));
        let voxels = problem.grid.len() as f64;
        // The perfusion's pressures and conductances (32 bytes per voxel), which the build frees.
        let before = dev.live_bytes() - 32 * problem.grid.len() as u64;
        let flows = pool
            .install(|| DeviceFlows::build(&problem, perfusion, &dev, VoxelWellLinks::Bins))
            .unwrap();
        let sizes = PlanSizes {
            source: sourced,
            ..PlanSizes::of(&problem)
        };
        let output: u64 = output_buffers(&sizes).iter().sum();
        dev.reset_peak_bytes();
        let mut transport = Transport::on_device(
            &flows,
            &problem,
            &field,
            &options,
            DEFAULT_DT,
            Precision::Single,
        )
        .unwrap();
        let mut pending = None;
        for k in 1..=10 {
            transport.advance(k as f64 * DEFAULT_DT).unwrap();
            if k == 5 {
                pending = Some(transport.field_levels(0).unwrap());
            }
        }
        let levels = pool.install(|| pending.unwrap().wait()).unwrap();
        assert_eq!(levels.len(), dims.len(), "every level read");
        let graph = transport.graph_memory().unwrap().max(first_graph);
        assert!(graph > 0, "the graph's memory measured");
        first_graph = graph;
        let peak = dev.peak_bytes() - before + graph;
        eprintln!(
            "set 10 trees at 200 um, source {sourced}: {} voxels, the flows, the transport and \
             the output {peak} bytes at the peak with the graph's {graph} ({:.2} per voxel), the \
             output's buffers {output} ({:.2} per voxel)",
            problem.grid.len(),
            peak as f64 / voxels,
            output as f64 / voxels,
        );
        // Three steps of the free memory below the limit (a GRANULE each, 0.084 bytes per voxel
        // here): a driver's page more, or a few more nodes of the graph, fails no run.
        assert!(
            peak + 3 * GRANULE <= BYTES_PER_VOXEL_MAX * problem.grid.len() as u64,
            "source {sourced}: {:.2} bytes per voxel at the peak, the engine's buffers {:.2} and \
             the driver's graph {:.2}, less than three steps of the free memory below the limit",
            peak as f64 / voxels,
            (peak - graph) as f64 / voxels,
            graph as f64 / voxels
        );
        drop((transport, flows));
        assert_eq!(
            dev.live_bytes(),
            before,
            "the flows and the transport freed all"
        );
    }
}

/// The shipped study of set 10 in `mode` at `voxel_um` with the cells of the study of set 10
/// (split steps of 5 s, [`cells_section`], at rtol 1e-6 in double and 1e-4 in single, the least
/// single precision takes) and the bolus ([`bolus`]) in `precision`, its output times `outputs`
/// (the last `time.end`), its curves every 5 s, written into `dir`.
fn cells_study(
    dir: &Path,
    mode: &str,
    voxel_um: f64,
    precision: Precision,
    outputs: &[f64],
) -> PathBuf {
    studies::shipped_study(dir, mode, voxel_um, |study| {
        let mut cells = cells_section();
        cells["split_step"] = Value::from(5.0);
        if precision == Precision::Single {
            cells["rtol"] = Value::from(1e-4);
        }
        study["cells"] = cells;
        study["time"]["end"] = Value::from(*outputs.last().unwrap());
        study["time"]["outputs"] = Value::from(outputs);
        study["voxel"] = json!({
            "precision": precision,
            "inflow": bolus(mode),
            "curve_dt": 5.0,
        });
    })
}

#[test]
fn a_cuda_run_in_single_refuses_the_default_cells_rtol_before_the_perfusion() {
    // The shipped beads cell study with the cells' tolerances and the precision at their
    // defaults: in single on the device, where the default rtol of 1e-6 cannot hold, the run is
    // refused naming the tolerance and writes no store (the CPU runs it, in double: the test
    // of cells_run.rs).
    let Some(_dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let dir = scratch("cells-default-rtol");
    let study = studies::shipped_named_study(&dir, "vessels_10_ged_beads_cells", 1000.0, |study| {
        let cells = study["cells"].as_object_mut().unwrap();
        cells.remove("rtol");
        cells.remove("atol");
        study["voxel"].as_object_mut().unwrap().remove("precision");
        study["voxel"]["mri"]["level"] = Value::from(1);
    });
    let out = dir.join("out");
    let error = run(
        &study,
        &out,
        &RunOptions::new(DeviceChoice::Cuda, Some(THREADS)),
    )
    .unwrap_err();
    assert!(matches!(error, VoxelError::Contract(_)), "{error}");
    assert!(
        error
            .to_string()
            .contains("cells.rtol (1e-6) is below 1e-4, which the cells in single precision"),
        "{error}"
    );
    assert!(!out.join(RESULT_STORE).exists(), "the run wrote a store");
}

/// The totals of the store in `out` by their names.
fn totals(out: &Path) -> BTreeMap<String, Vec<f64>> {
    let store = out.join(RESULT_STORE);
    let storage = Arc::new(FilesystemStore::new(&store).unwrap());
    (std::fs::read_dir(store.join("totals")).unwrap())
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.is_dir())
        .map(|path| {
            let name = path.file_name().unwrap().to_str().unwrap().to_string();
            let array = Array::open(storage.clone(), &format!("/totals/{name}")).unwrap();
            let values: Vec<f64> = array.retrieve_array_subset(&array.subset_all()).unwrap();
            (name, values)
        })
        .collect()
}

/// The relative tolerance both runs of
/// `a_cuda_run_with_cells_equals_the_cpu_run_to_1e_10_in_double` solve their own perfusion to.
/// The conjugate gradient's path depends on its tolerance: the iteration it stops at, and the
/// iteration at which the true residual `b - A x`, each device's own rounding of it, replaces
/// the recurrence's in the search direction. At the run's 1e-10 the two devices may swap at an
/// earlier iteration than they stop, which moved their root inflows apart by 1.3e-10 of
/// `ged.inflow.P_root` with B's lumen carved; at 1e-12 both stop and swap at the same last
/// iteration, so the two runs differ by their transport and cells rather than by their
/// perfusions.
const CELLS_PERFUSION_RTOL: f64 = 1e-12;

/// The largest difference of a total of `on_gpu` from the same total of `on_cpu` (the same
/// names), each on its own scale (the largest magnitude of the CPU's time course) but two: a
/// balance residual `<id>.residual` is itself relative, so its difference is taken as it is; the
/// compensation of the flows' continuity residual `<id>.continuity` is a near-cancelling
/// difference of flows (each run solves its own perfusion, and what the two solves leave of the
/// flows' continuity, some 1e-8 of the amounts, differs by some 1e-3 of itself), which enters a
/// balance beside the amounts, so it is compared on the largest balance's scale, `amount(0) +
/// inflow` of a field with a balance (the amount at time 0 in every part and what entered since,
/// at its largest), as the residual is. Returns the difference and the total's name.
fn worst_total(
    on_gpu: &BTreeMap<String, Vec<f64>>,
    on_cpu: &BTreeMap<String, Vec<f64>>,
) -> (f64, String) {
    assert_eq!(
        on_gpu.keys().collect::<Vec<_>>(),
        on_cpu.keys().collect::<Vec<_>>()
    );
    let balanced = (on_cpu.keys()).filter_map(|name| name.strip_suffix(".residual"));
    let balance = balanced
        .map(|id| {
            let of = |what: &str| -> Vec<&Vec<f64>> {
                (on_cpu.iter())
                    .filter(|(name, _)| name.starts_with(&format!("{id}.{what}.")))
                    .map(|(_, values)| values)
                    .collect()
            };
            let start: f64 = of("amount").iter().map(|v| v[0]).sum();
            let inflows = of("inflow");
            (0..on_cpu["time"].len())
                .map(|i| start + inflows.iter().map(|v| v[i]).sum::<f64>())
                .fold(0.0f64, f64::max)
        })
        .fold(0.0f64, f64::max);
    let mut worst = (0.0f64, String::new());
    for (name, expected) in on_cpu {
        let actual = &on_gpu[name];
        assert_eq!(actual.len(), expected.len(), "{name}");
        let difference = (actual.iter().zip(expected))
            .map(|(a, e)| (a - e).abs())
            .fold(0.0f64, f64::max);
        let scale = if name.ends_with(".residual") {
            1.0
        } else if name.ends_with(".continuity") {
            balance
        } else {
            expected.iter().fold(0.0f64, |m, e| m.max(e.abs()))
        };
        let relative = match (difference, scale) {
            (0.0, _) => 0.0,
            (_, 0.0) => f64::INFINITY,
            _ => difference / scale,
        };
        eprintln!("{name}: largest {scale:.6e}, relative difference {relative:.3e}");
        if relative >= worst.0 {
            worst = (relative, name.clone());
        }
    }
    worst
}

#[test]
fn a_cuda_run_with_cells_equals_the_cpu_run_to_1e_10_in_double() {
    // Set 10 trees at 400 um with the cells and the bolus over 60 s in double, on the device and
    // on the CPU, each solving its own perfusion to CELLS_PERFUSION_RTOL, so that the flows they
    // transport over are the same far below the gate: every total of the store within 1e-10 of
    // the CPU's, relative to the largest magnitude of the CPU's time course; the balance
    // residual, itself relative, to 1e-10 absolute; the compensation of the flows' continuity
    // residual relative to the balance's scale, `amount(0) + inflow`, as the residual: the
    // continuity residual of the flows, a small share of the amounts, is what each solve leaves,
    // its own difference of near-cancelling flows.
    let Some(_dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let dir = scratch("cells-double");
    let study = cells_study(&dir, "trees", 400.0, Precision::Double, &[0.0, 20.0, 60.0]);
    let (gpu_out, cpu_out) = (dir.join("cuda"), dir.join("cpu"));
    let rtol = CELLS_PERFUSION_RTOL;
    let gpu = run_with_perfusion_rtol(
        &study,
        &gpu_out,
        &RunOptions::new(DeviceChoice::Cuda, Some(THREADS)),
        rtol,
    )
    .unwrap();
    let cpu = run_with_perfusion_rtol(
        &study,
        &cpu_out,
        &RunOptions::new(DeviceChoice::Cpu, Some(THREADS)),
        rtol,
    )
    .unwrap();
    for (on, summary) in [("GPU", &gpu), ("CPU", &cpu)] {
        let p = &summary.perfusion;
        eprintln!(
            "{on} perfusion: {} iterations, residual {:.3e}, imbalance {:.3e} (tolerance {:.3e})",
            p.iterations, p.residual, p.imbalance, p.imbalance_tolerance
        );
    }
    // The premise of the gate: both solves take the same path, to the same last iteration.
    assert_eq!(
        gpu.perfusion.iterations, cpu.perfusion.iterations,
        "the perfusion's iterations on the GPU and on the CPU"
    );
    assert_eq!(gpu.device.precision, Precision::Double);
    let (g, c) = (gpu.cells.unwrap(), cpu.cells.unwrap());
    eprintln!(
        "split steps {} / {}, step attempts accepted {} / {}, rejected {} / {}, projection \
         {:.3e} / {:.3e} (GPU / CPU)",
        g.split_steps,
        c.split_steps,
        g.steps_accepted,
        c.steps_accepted,
        g.steps_rejected,
        c.steps_rejected,
        g.projection,
        c.projection
    );
    // In double the device's step attempts are the CPU's: the same integrator, the same steps.
    assert_eq!(
        (g.split_steps, g.steps_accepted, g.steps_rejected),
        (c.split_steps, c.steps_accepted, c.steps_rejected),
        "the split steps and the step attempts accepted and rejected"
    );
    let (on_gpu, on_cpu) = (totals(&gpu_out), totals(&cpu_out));
    assert!(
        on_cpu.contains_key("ged.amount.cells"),
        "{:?}",
        on_cpu.keys()
    );
    let worst = worst_total(&on_gpu, &on_cpu);
    eprintln!(
        "the largest relative difference of a total: {:.3e} ({})",
        worst.0, worst.1
    );
    assert!(worst.0 <= 1e-10, "{worst:?}");
}

#[test]
fn a_cuda_run_with_cells_closes_its_balance() {
    // Set 10 in both modes at 400 um with the cells and the bolus over 60 s on the device: the
    // balance residual of the field (the blood, the lumen and the cells) at every curve time is
    // at most 1e-12 in double and 1e-6 in single, the design's gates; in single too at most
    // 1e-12, the rounding of double sums, since the registers keep what the rounding of the
    // values to `float` leaves out (a register lost shows above it); the cells take up agent,
    // and their phase is their setup and their split steps, the latter timed and not 0; the
    // phases add up to the total within 0.5 s and 2 % of it (the gaps measured 0.016 to 0.029 s
    // of totals of 2.4 to 3.8 s; the transport's last half step before a stop, waited for at the
    // cells' totals there, once fell between them: 1.2 s of 3.8 s here, some 55 s of a run at
    // 100 um), also with a second field beside the cells' one. The test takes the device alone
    // among the tests of a process: beside their runs, which share the context's default stream
    // and the CPUs, the gap reached 0.72 s of 7.7 s under plain `cargo test`.
    let Some(_dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    for mode in ["trees", "beads"] {
        // The design's gate and the rounding of double sums.
        for (precision, gate) in [(Precision::Double, 1e-12), (Precision::Single, 1e-6)] {
            let rounding = 1e-12;
            let dir = scratch(&format!("cells-balance-{mode}-{precision:?}"));
            let study = cells_study(&dir, mode, 400.0, precision, &[0.0, 20.0, 60.0]);
            let out = dir.join("out");
            let summary = run(
                &study,
                &out,
                &RunOptions::new(DeviceChoice::Cuda, Some(THREADS)),
            )
            .unwrap();
            assert_eq!(summary.device.precision, precision);
            let totals = totals(&out);
            let worst = (totals["ged.residual"].iter()).fold(0.0f64, |m, r| m.max(r.abs()));
            let in_cells = &totals["ged.amount.cells"];
            eprintln!(
                "{mode} in {precision:?}: the worst balance residual {worst:.3e}; the cells \
                 hold {:.6e} mM um^3 at the end; the largest projection {:.3e}",
                in_cells.last().unwrap(),
                (summary.cells.as_ref()).map_or(f64::NAN, |cells| cells.projection)
            );
            assert!(
                worst <= gate,
                "{mode} in {precision:?}: {worst:e} above the design's gate"
            );
            assert!(
                worst <= rounding,
                "{mode} in {precision:?}: {worst:e} above the rounding of double sums"
            );
            assert_eq!(
                summary.transport[0].residual, worst,
                "{mode} in {precision:?}"
            );
            assert!(*in_cells.last().unwrap() > 0.0, "{mode} in {precision:?}");
            let cells = summary.cells.as_ref().expect("the summary has the cells");
            assert_eq!(cells.split_steps, 12, "{mode} in {precision:?}");
            let timings = cells.timings;
            assert!(
                timings.steps > 0.0 && summary.phases.cells == timings.setup + timings.steps,
                "{mode} in {precision:?}: {timings:?}, the phase {}",
                summary.phases.cells
            );
            phases_add_up(&summary.phases, &format!("{mode} in {precision:?}"));
        }
    }
    // A second field beside the cells' one (trees, single): it steps from stop to stop, and its
    // steps' work, waited for at the stop, counts in the transport's phase too.
    let dir = scratch("cells-balance-two-fields");
    let study = cells_study(&dir, "trees", 400.0, Precision::Single, &[0.0, 20.0, 60.0]);
    let mut doc: Value = serde_json::from_str(&std::fs::read_to_string(&study).unwrap()).unwrap();
    let mut other = doc["fields"][0].clone();
    other["id"] = Value::from("other");
    doc["fields"].as_array_mut().unwrap().push(other);
    let mut inflow = doc["voxel"]["inflow"].as_array().unwrap().clone();
    for table in inflow.clone() {
        let mut table = table.clone();
        table["field"] = Value::from("other");
        inflow.push(table);
    }
    doc["voxel"]["inflow"] = Value::from(inflow);
    std::fs::write(&study, serde_json::to_string_pretty(&doc).unwrap()).unwrap();
    let summary = run(
        &study,
        &dir.join("out"),
        &RunOptions::new(DeviceChoice::Cuda, Some(THREADS)),
    )
    .unwrap();
    assert_eq!(summary.transport.len(), 2);
    phases_add_up(&summary.phases, "trees in Single with two fields");
}

/// The runs of `study` on the device and on the CPU into `dir`, each solving its own perfusion to
/// [`CELLS_PERFUSION_RTOL`], both with the cells: the device's summary and totals, then the
/// CPU's. Asserts the premise of a comparison, the same perfusion's iterations, and that the
/// device's split steps and step attempts are the CPU's.
fn cells_runs(dir: &Path, study: &Path) -> [(VoxelSummary, BTreeMap<String, Vec<f64>>); 2] {
    let runs = [("cuda", DeviceChoice::Cuda), ("cpu", DeviceChoice::Cpu)].map(|(name, on)| {
        let out = dir.join(name);
        let options = RunOptions::new(on, Some(THREADS));
        let summary = run_with_perfusion_rtol(study, &out, &options, CELLS_PERFUSION_RTOL).unwrap();
        (summary, totals(&out))
    });
    let [(gpu, _), (cpu, _)] = &runs;
    assert_eq!(
        gpu.perfusion.iterations, cpu.perfusion.iterations,
        "the perfusion's iterations on the GPU and on the CPU"
    );
    let (g, c) = (gpu.cells.as_ref().unwrap(), cpu.cells.as_ref().unwrap());
    assert_eq!(
        (g.split_steps, g.steps_accepted, g.steps_rejected),
        (c.split_steps, c.steps_accepted, c.steps_rejected),
        "the split steps and the step attempts accepted and rejected"
    );
    runs
}

#[test]
fn a_cuda_spt_run_equals_the_cpu_run_in_double_and_closes_its_balance_in_single() {
    // Set 10 beads at 1000 um with the SPT model (S_ext linked to the field S, held at 5 mM at
    // the terminals, P_ext to P: one law, closed by S) over 60 s at a step of 1 s and split steps
    // of 4 s. On the device in double every total within 1e-10 of the CPU run's, each run solving
    // its own perfusion to CELLS_PERFUSION_RTOL, with the same step attempts; in single on the
    // device S's balance, the law's with the cells and P, within 1e-12 at every curve time (the
    // rounding of double sums), and the cells made P.
    let Some(_dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let dir = scratch("cells-spt-double");
    let study = spt_study(&dir, "beads", 60.0, 1.0, 4.0, 4.0, Precision::Double);
    let [(gpu, on_gpu), (_, on_cpu)] = cells_runs(&dir, &study);
    assert_eq!(gpu.device.precision, Precision::Double);
    assert!(on_cpu.contains_key("S.amount.cells") && !on_cpu.contains_key("P.residual"));
    let worst = worst_total(&on_gpu, &on_cpu);
    eprintln!(
        "the largest relative difference of a total in double: {:.3e} ({})",
        worst.0, worst.1
    );
    assert!(worst.0 <= 1e-10, "{worst:?}");
    let dir = scratch("cells-spt-single");
    let study = spt_study(&dir, "beads", 60.0, 1.0, 4.0, 4.0, Precision::Single);
    let out = dir.join("out");
    let summary = run(
        &study,
        &out,
        &RunOptions::new(DeviceChoice::Cuda, Some(THREADS)),
    )
    .unwrap();
    assert_eq!(summary.device.precision, Precision::Single);
    let totals = totals(&out);
    let worst = (totals["S.residual"].iter()).fold(0.0f64, |m, r| m.max(r.abs()));
    let made = *totals["P.amount.blood"].last().unwrap();
    eprintln!(
        "in single: the worst balance residual of S's law {worst:.3e}; P in the blood {made:.6e}"
    );
    assert!(worst <= 1e-12, "{worst:e}");
    assert!(made > 0.0, "the cells made no P");
}

#[test]
fn a_2d_lobule_runs_on_cuda_as_on_the_cpu() {
    // The SPT study of the 2D lobule mapped to the voxel engine at 10 um (`--voxel-um 10`) over
    // 600 s, its cells taking `position` and `protein_ext` at their voxel's zonation. In double
    // (the mapping's choice for the study's cells.rtol 1e-6) every total on the device within
    // 1e-10 of the CPU run's, each run solving its own perfusion to CELLS_PERFUSION_RTOL, with the
    // same split steps and step attempts. The fields' bits are the CPU's on the same flows (the
    // device plan's lobule test); here each run has its own perfusion and the device's libm
    // differs from the host's in the cells. In single (cells.rtol 1e-4, the mapping's choice
    // then) the law of S and P closes to the rounding of its double sums at every curve time.
    let Some(_dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let dir = scratch("lobule-spt");
    let study = |rtol: f64| {
        common::lobule::lobule_study(&dir, "spt_batched.study.json", |study| {
            study["time"]["end"] = Value::from(600.0);
            study["time"]["outputs"] = json!([0.0, 300.0, 600.0]);
            study["cells"]["rtol"] = Value::from(rtol);
        })
    };
    let mapped = |on: DeviceChoice| RunOptions {
        voxel_um: Some(10.0),
        ..RunOptions::new(on, Some(THREADS))
    };
    let double = study(1e-6);
    let runs = [("cuda", DeviceChoice::Cuda), ("cpu", DeviceChoice::Cpu)].map(|(name, on)| {
        let out = dir.join(name);
        let summary =
            run_with_perfusion_rtol(&double, &out, &mapped(on), CELLS_PERFUSION_RTOL).unwrap();
        (summary, totals(&out))
    });
    let [(gpu, on_gpu), (cpu, on_cpu)] = &runs;
    assert_eq!(gpu.device.precision, Precision::Double);
    assert_eq!(gpu.perfusion.iterations, cpu.perfusion.iterations);
    let (g, c) = (gpu.cells.as_ref().unwrap(), cpu.cells.as_ref().unwrap());
    assert_eq!(
        (g.split_steps, g.steps_accepted, g.steps_rejected),
        (c.split_steps, c.steps_accepted, c.steps_rejected),
        "the split steps and the step attempts accepted and rejected"
    );
    assert!(
        on_cpu.contains_key("S.inflow.portal_wall")
            && on_cpu.contains_key("P.outflow.central_wall")
    );
    let worst = worst_total(on_gpu, on_cpu);
    eprintln!(
        "the lobule in double: the largest relative difference of a total {:.3e} ({})",
        worst.0, worst.1
    );
    assert!(worst.0 <= 1e-10, "{worst:?}");
    let single = study(1e-4);
    let out = dir.join("single");
    let summary = run(&single, &out, &mapped(DeviceChoice::Cuda)).unwrap();
    assert_eq!(summary.device.precision, Precision::Single);
    let totals = totals(&out);
    let worst = (totals["S.residual"].iter()).fold(0.0f64, |m, r| m.max(r.abs()));
    let made = *totals["P.outflow.central_wall"].last().unwrap();
    eprintln!("the lobule in single: the worst balance residual {worst:.3e}; P out {made:.6e}");
    assert!(worst <= 1e-12, "{worst:e}");
    assert!(made > 0.0, "no P left at the central walls");
}

#[test]
fn a_cuda_spt_run_in_the_trees_mode_builds_one_flows_per_phase_for_its_two_fields() {
    // Set 10 trees at 1000 um with the SPT model's two fields of the blood, S and P, on the device
    // in single over 60 s: the run builds one flows for the phase, which both fields' transports
    // share, so the cells take both (they refuse fields of the blood on two flows); S's balance,
    // its law's with the cells and P, within 1e-12 at every curve time, and the cells made P.
    let Some(_dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let dir = scratch("cells-spt-trees");
    let study = spt_study(&dir, "trees", 60.0, 1.0, 4.0, 4.0, Precision::Single);
    let out = dir.join("out");
    let summary = run(
        &study,
        &out,
        &RunOptions::new(DeviceChoice::Cuda, Some(THREADS)),
    )
    .unwrap();
    assert_eq!(summary.device.precision, Precision::Single);
    let fields: Vec<&str> = summary.transport.iter().map(|t| t.field.as_str()).collect();
    assert_eq!(fields, ["S", "P"]);
    let totals = totals(&out);
    let worst = (totals["S.residual"].iter()).fold(0.0f64, |m, r| m.max(r.abs()));
    let made = *totals["P.amount.blood"].last().unwrap();
    eprintln!(
        "trees in single: the worst residual of S's law {worst:.3e}; P in the blood {made:.6e}"
    );
    assert!(worst <= 1e-12, "{worst:e}");
    assert!(made > 0.0, "the cells made no P");
}

#[test]
fn a_cuda_run_with_a_link_in_no_law_equals_the_cpu_run_in_double_and_closes_in_single() {
    // Set 10 beads at 1000 um, its field ged linked to a species S which decays in the blood and
    // is in no law, over 60 s in split steps of 5 s: the cells on the device book what they gave
    // ged per fixed brick each split step (`ged.exchanged.cells`). In double every total within
    // 1e-10 of the CPU run's, that among them; in single ged's balance with it within 1e-12 at
    // every curve time, and the cells took agent.
    let Some(_dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let dir = scratch("cells-no-law-double");
    let study = decay_study(&dir, Precision::Double);
    let [(_, on_gpu), (_, on_cpu)] = cells_runs(&dir, &study);
    assert!(on_cpu.contains_key("ged.exchanged.cells"));
    let worst = worst_total(&on_gpu, &on_cpu);
    eprintln!(
        "the largest relative difference of a total in double: {:.3e} ({})",
        worst.0, worst.1
    );
    assert!(worst.0 <= 1e-10, "{worst:?}");
    let dir = scratch("cells-no-law-single");
    let study = decay_study(&dir, Precision::Single);
    let out = dir.join("out");
    run(
        &study,
        &out,
        &RunOptions::new(DeviceChoice::Cuda, Some(THREADS)),
    )
    .unwrap();
    let totals = totals(&out);
    let worst = (totals["ged.residual"].iter()).fold(0.0f64, |m, r| m.max(r.abs()));
    let gave = *totals["ged.exchanged.cells"].last().unwrap();
    eprintln!("in single: the worst balance residual {worst:.3e}; the cells gave {gave:.6e}");
    assert!(worst <= 1e-12, "{worst:e}");
    assert!(gave < 0.0, "the cells took nothing");
}

/// The time each build of a phase's flows on the device is lengthened by in
/// `a_cuda_bile_run_equals_the_cpu_run_to_1e_10_in_double`: above the 0.5 s and the 2 % the
/// phases may miss of the total ([`phases_add_up`]).
const FLOWS_DELAY: std::time::Duration = std::time::Duration::from_millis(1500);

/// Asserts that the phases `phases` of the run `what` add up to its total, within 0.5 s and 2 %
/// of it.
fn phases_add_up(phases: &VoxelPhases, what: &str) {
    let sum = phases.setup
        + phases.perfusion
        + phases.bile
        + phases.transport
        + phases.cells
        + phases.observation
        + phases.output;
    eprintln!(
        "{what}: the phases {sum:.3} s of the total {:.3} s",
        phases.total
    );
    assert!(
        sum <= phases.total && phases.total - sum <= 0.5 + 0.02 * phases.total,
        "{what}: {phases:?}"
    );
}

#[test]
fn a_failed_cell_model_on_the_gpu_leaves_no_store() {
    // The CPU's case (`cells_run.rs`) on the device in either precision: a cell model whose
    // state grows without bound within a split step in every voxel fails the run with the error
    // of the cell step after it has created its store and queued the output at time 0 on the
    // copy stream and to the writer, and leaves neither the store nor a summary behind.
    let Some(_dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    for precision in [Precision::Double, Precision::Single] {
        let dir = scratch(&format!("cells-failed-{precision:?}"));
        let model = dir.join("cubic.xml");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&model, cubic(1e6)).unwrap();
        let study = studies::shipped_study(&dir, "beads", 1000.0, |study| {
            study["cells"] = json!({
                "model": model.display().to_string(),
                "time_unit_s": 60.0,
                "species": [{"species": "S", "field": "ged"}],
                "volumes": {"blood": "Vb", "cells": "Vc"},
                "parameters": [],
                "split_step": 5.0,
                "rtol": if precision == Precision::Single { 1e-4 } else { 1e-6 },
            });
            study["time"]["end"] = Value::from(5.0);
            study["time"]["outputs"] = json!([0.0, 5.0]);
            study["voxel"] = json!({"precision": precision, "curve_dt": 5.0});
        });
        let out = dir.join("out");
        let created = AtomicBool::new(false);
        let error = run_with(
            &study,
            &out,
            &RunOptions::new(DeviceChoice::Cuda, Some(THREADS)),
            |store| {
                created.store(store.is_dir(), Ordering::Relaxed);
            },
        )
        .unwrap_err();
        eprintln!("{precision:?}: {error}");
        assert!(
            matches!(&error, VoxelError::CellStep { t0, t1, .. } if *t0 == 0.0 && *t1 == 5.0),
            "{precision:?}: {error:?}"
        );
        assert!(created.load(Ordering::Relaxed), "{precision:?}: no store");
        assert!(
            !out.join(RESULT_STORE).exists(),
            "{precision:?}: the failed run left its store"
        );
        assert!(
            !out.join(SUMMARY_FILE).exists(),
            "{precision:?}: the failed run left a summary"
        );
    }
}

/// A case of the device memory of the cells and the observation: the study of set 10 in `mode`
/// at `voxel_um` with the cells ([`cells_study`]) changed by `cells`, its `voxel` section by
/// `voxel` (the observation's regions, MRI and CT).
struct BytesCase {
    /// The case's name.
    name: &'static str,
    /// The mode.
    mode: &'static str,
    /// The edge of a voxel in um.
    voxel_um: f64,
    /// The change of the study's `cells` section.
    cells: fn(&mut Value),
    /// The change of the study's `voxel` section.
    voxel: fn(&mut Value),
}

/// The observation of the gadoxetate cells' study: four regions, MRI at level 1 and CT, the
/// agent's cell species `ged`.
fn observe_all(voxel: &mut Value) {
    let options = common::observe::options(1, true, common::observe::four_regions());
    voxel["regions"] = serde_json::to_value(options.regions).unwrap();
    voxel["mri"] = serde_json::to_value(options.mri).unwrap();
    voxel["ct"] = serde_json::to_value(options.ct).unwrap();
}

/// The cases of [`the_cells_and_the_observation_take_at_most_30_bytes_per_voxel`]: the cells
/// alone, and with the observation in each mode.
const BYTES_CASES: [BytesCase; 3] = [
    BytesCase {
        name: "gadoxetate",
        mode: "trees",
        voxel_um: 200.0,
        cells: |_| {},
        voxel: |_| {},
    },
    BytesCase {
        name: "gadoxetate-mri-ct-four-regions",
        mode: "trees",
        voxel_um: 200.0,
        cells: |_| {},
        voxel: observe_all,
    },
    BytesCase {
        name: "gadoxetate-mri-ct-four-regions-beads",
        mode: "beads",
        voxel_um: 200.0,
        cells: |_| {},
        voxel: observe_all,
    },
];

/// The prefix of the run's line of the device's peak from the transports' build to the end of
/// their steps.
const STEPS_PEAK: &str = "voxel run: the steps' peak on the device: ";

/// The mark of the bytes of the device's peak in the run's line of the build of its flows.
const BUILD_PEAK: &str = "; the build's peak ";

/// The bytes the last line the runs logged ([`LINES`]) with `mark` gives right after it.
fn logged_bytes(mark: &str) -> u64 {
    let lines = LINES.lock().unwrap();
    let line = (lines.iter().rev())
        .find_map(|line| line.split_once(mark).map(|(_, rest)| rest))
        .unwrap_or_else(|| panic!("a CUDA run logs a line with {mark:?}"));
    let bytes = line.split_whitespace().next().unwrap();
    bytes.parse().unwrap()
}

/// The device's peaks of the last run logged ([`LINES`]): of the build of its flows and of its
/// steps.
fn peaks() -> (u64, u64) {
    (logged_bytes(BUILD_PEAK), logged_bytes(STEPS_PEAK))
}

/// The device's peak of the steps of a run of `case` over 5 s in single precision, with the
/// cells and the observation or without them, and its summary: the run's peak from the build of
/// its flows on, the build's peak below the steps' (checked).
fn bytes_of_a_run(case: &BytesCase, with_cells: bool) -> (u64, VoxelSummary, PathBuf) {
    let dir = scratch(&format!("cells-bytes-{}-{with_cells}", case.name));
    let study = cells_study(
        &dir,
        case.mode,
        case.voxel_um,
        Precision::Single,
        &[0.0, 5.0],
    );
    let mut doc: Value = serde_json::from_str(&std::fs::read_to_string(&study).unwrap()).unwrap();
    if with_cells {
        (case.cells)(&mut doc["cells"]);
        (case.voxel)(&mut doc["voxel"]);
    } else {
        doc.as_object_mut().unwrap().remove("cells");
    }
    std::fs::write(&study, doc.to_string()).unwrap();
    let summary = run(
        &study,
        &dir.join("out"),
        &RunOptions::new(DeviceChoice::Cuda, Some(THREADS)),
    )
    .unwrap();
    let (build, steps) = peaks();
    assert!(
        build <= steps,
        "{} with the cells {with_cells}: the build's peak {build} above the steps' {steps}",
        case.name
    );
    (steps, summary, study)
}

#[test]
fn the_cells_and_the_observation_take_at_most_30_bytes_per_voxel() {
    // Per case, single precision: the device's peak from the transports' build to the end of
    // their steps of a run with the cells and the observation less that of the run without them,
    // over the voxels, is at most the model's budget (`cells_bytes_per_voxel_max`,
    // CELLS_BYTES_PER_VOXEL_MAX for the gadoxetate model's). The engine's count of their buffers
    // (`cells_bytes` and the observation's buffers, `observe_buffers`, from the sizes of the
    // problem) is at or above what they added and within 2 % of it; their estimate of the run's
    // check (`cells_bytes` and `observe_bytes`) at or above that count, with what the driver
    // takes beyond the observation's buffers (the pool's 32 MiB at the least, measured by
    // `the_observation_takes_of_the_driver_what_it_counts`).
    let Some(_dev) = cuda_or_skip() else { return };
    let alone = voxel::testing::device_alone();
    keep_lines(&alone);
    for case in &BYTES_CASES {
        let (without, _, _) = bytes_of_a_run(case, false);
        let (with, summary, study) = bytes_of_a_run(case, true);
        let voxels: usize = summary.grid.dims.iter().product();
        let added = (with.checked_sub(without)).unwrap_or_else(|| {
            panic!(
                "{}: the steps' peak with the cells {with} below the one without them {without}",
                case.name
            )
        });
        let per_voxel = added as f64 / voxels as f64;
        let loaded = Study::load(&study).unwrap();
        let model = CellModel::load(
            loaded.cells.as_ref().unwrap(),
            &loaded.fields,
            study.parent().unwrap(),
        )
        .unwrap();
        let (spec, perfusion_spec, _, raw) = set_10(case.mode, case.voxel_um);
        let (sizes, observe) = rayon::ThreadPoolBuilder::new()
            .num_threads(THREADS)
            .build()
            .unwrap()
            .install(|| {
                let problem = PerfusionProblem::assemble(&spec, &perfusion_spec, &raw).unwrap();
                let options = loaded.voxel.clone().unwrap_or_default();
                let observation =
                    Observation::new(&problem, None, &options, &loaded.fields, Some(&model))
                        .unwrap();
                // The run's observation on the device where it takes the curves, as the run
                // counts it; the cells' images alone take the run's pyramid.
                let observe = (observation.takes_curves()).then(|| observation.device_sizes());
                (PlanSizes::of(&problem), observe)
            });
        assert_eq!(sizes.voxels as usize, voxels, "{}", case.name);
        let cells = cells_bytes(&sizes, &model, Precision::Single);
        let observed = observe.map_or(0, |o| observe_bytes(&o));
        let buffers = observe.map_or(0, |o| observe_buffers(&o).iter().sum::<u64>());
        let (counted, estimate) = (cells + buffers, cells + observed);
        eprintln!(
            "{}: the steps' peak {without} bytes without the cells, {with} with them: {added} \
             bytes added, {per_voxel:.3} per voxel ({:.3} per cell); counted {counted} ({:.3} \
             per voxel, {:+.3} % of the added), the observation's buffers {buffers}, its \
             estimate {observed} ({:.3} per voxel)",
            case.name,
            added as f64 / sizes.cells as f64,
            counted as f64 / voxels as f64,
            100.0 * (counted as f64 / added as f64 - 1.0),
            observed as f64 / voxels as f64
        );
        assert!(
            per_voxel <= cells_bytes_per_voxel_max(&model) as f64,
            "{}: {per_voxel} bytes per voxel",
            case.name
        );
        assert!(
            counted >= added && counted as f64 <= 1.02 * added as f64,
            "{}: counted {counted}, added {added}",
            case.name
        );
        assert!(estimate >= counted, "{}: estimate {estimate}", case.name);
    }
}

/// The device's peaks of a run of set 10 trees at 400 um over 5 s in `precision` with the blood's
/// field `ged` and, `with_bile`, the bile phase of the tests and its field `ged_bile`
/// ([`bile_study`]): of the build of its last phase's flows and of its steps.
fn peaks_of_a_bile_run(precision: Precision, with_bile: bool) -> (u64, u64) {
    let dir = scratch(&format!("bile-bytes-{precision:?}-{with_bile}"));
    let study = bile_study(&dir, 400.0, 1.0, &[0.0, 5.0], |study| {
        study["voxel"] = json!({ "precision": precision });
        if !with_bile {
            study.as_object_mut().unwrap().remove("bile");
            study["fields"].as_array_mut().unwrap().pop();
        }
    });
    let summary = run(
        &study,
        &dir.join("out"),
        &RunOptions::new(DeviceChoice::Cuda, Some(THREADS)),
    )
    .unwrap();
    assert_eq!(summary.perfusion.bile.is_some(), with_bile);
    assert_eq!(summary.transport.len(), 1 + usize::from(with_bile));
    // Both solves read their compact tables, which the card has room for.
    let table = Some(VoxelWellLinks::Table);
    assert_eq!(summary.perfusion.well_links, table);
    if let Some(bile) = &summary.perfusion.bile {
        assert_eq!(bile.well_links, table, "the bile's solve");
    }
    peaks()
}

/// The diffusion of the bile run's fields at 400 um and a step of 1 s: Jacobi's.
const JACOBI: Diffusing = Diffusing::Jacobi;

/// A field `id` of the bile run as its early check counts it, diffusing by Jacobi ([`JACOBI`]).
fn field(id: &str) -> FieldNeed<'_> {
    FieldNeed {
        id,
        diffusing: JACOBI,
    }
}

#[test]
fn the_bile_phase_counts_what_it_adds() {
    // Set 10 trees at 400 um with the blood's field over 5 s, in single and in double precision,
    // with the bile phase and its field and without them. The device's peak of the steps grows
    // by what the bile phase adds: the bile's flows and their output's images, the bile field's
    // transport, and the blood's sink, the voxels' bits of its source in the blood's flows, a
    // word per 64 voxels. The engine's count of those buffers (`flows_buffers`, `output_buffers`,
    // `transport_buffers` with the counts of the bile's flows built on the device) is at or above
    // what they added and within 2 % of it.
    // The run's early check (`ensure_run_fits` of the problems), the need of its largest part,
    // is at or above the steps' peak of the run with the bile and the peak of the build of the
    // bile's flows beside the blood's.
    let Some(dev) = cuda_or_skip() else { return };
    let alone = voxel::testing::device_alone();
    keep_lines(&alone);
    let (spec, perfusion_spec, bile_spec, raw) = common::bile::set_10_bile(400.0);
    let phases = common::bile::on_threads(THREADS, || {
        voxel::bile::assemble(&spec, &perfusion_spec, &bile_spec, &raw)
    })
    .unwrap();
    let (blood, bile) = (PlanSizes::of(&phases.blood), PlanSizes::of(&phases.bile));
    for precision in [Precision::Single, Precision::Double] {
        let (_, without) = peaks_of_a_bile_run(precision, false);
        let (build, with) = peaks_of_a_bile_run(precision, true);
        let added = (with.checked_sub(without)).unwrap_or_else(|| {
            panic!("{precision:?}: the steps' peak with the bile {with} below without {without}")
        });
        // The counts of the bile's flows, as the run builds them: its well links from their
        // compact table, as a run of this grid chooses on an idle card (`ensure_run_fits`).
        let counts = common::bile::on_threads(THREADS, || {
            let (_, on_device) =
                perfusion::solve_on_device(&phases.bile, &dev, precision, PERFUSION_RTOL).unwrap();
            DeviceFlows::build(&phases.bile, on_device, &dev, VoxelWellLinks::Table)
                .unwrap()
                .counts()
        });
        let sink = blood.voxels.div_ceil(64) * 8;
        let counted: u64 = (flows_buffers(&bile, &counts, precision).iter())
            .chain(&output_buffers(&bile))
            .chain(&transport_buffers(&bile, &counts, JACOBI, precision))
            .sum::<u64>()
            + sink;
        // The run's own early check of the run with the bile: the need of its largest part, the
        // whole run's, which the check refuses below.
        let need = |problem: &PerfusionProblem, fields| PhaseNeed {
            sizes: PlanSizes::of(problem),
            solve: solve_bytes(problem, false, precision).unwrap(),
            fields,
        };
        let early = match ensure_run_fits(
            &need(&phases.blood, &[field("ged")]),
            Some(&need(&phases.bile, &[field("ged_bile")])),
            None,
            None,
            precision,
            0,
            0,
        ) {
            Err(VoxelError::Memory { needed, .. }) => needed,
            other => panic!("{precision:?}: nothing fits in no byte: {other:?}"),
        };
        let voxels = blood.voxels as f64;
        eprintln!(
            "{precision:?}: {} voxels, the bile's {} cells, the blood's {}: the steps' peak \
             {without} bytes without the bile, {with} with it: {added} added ({:.2} per voxel); \
             counted {counted} ({:+.3} % of the added); the bile's build's peak {build} ({:.2} \
             per voxel); the run's early check {early} ({:.2} per voxel); the bile's flows' \
             counts {counts:?}, the room {:?}",
            blood.voxels,
            bile.cells,
            blood.cells,
            added as f64 / voxels,
            100.0 * (counted as f64 / added as f64 - 1.0),
            build as f64 / voxels,
            early as f64 / voxels,
            FlowCounts::room(&bile),
        );
        assert!(
            counted >= added && counted as f64 <= 1.02 * added as f64,
            "{precision:?}: counted {counted}, added {added}"
        );
        assert!(
            early >= with && early >= build,
            "{precision:?}: the early check's {early} below the steps' peak {with} or the bile's \
             build's {build}"
        );
    }
}

#[test]
fn a_cuda_bile_run_equals_the_cpu_run_to_1e_10_in_double() {
    // Set 10 trees at 1000 um with the blood field and the bile field at 1 mM over 20 s in
    // double, on the device and on the CPU, each solving its own perfusions to
    // CELLS_PERFUSION_RTOL: on the device the blood's transport flows are built before the
    // bile's solve and the bile's after it; the bile's solve takes the CPU's iterations, its
    // root flow and the fluid balance agree to 1e-10, and every total of the store is within
    // 1e-10 of the CPU's, relative to the largest magnitude of its time course (the residuals
    // absolute, each continuity on its field's balance scale, as
    // `a_cuda_run_with_cells_equals_the_cpu_run_to_1e_10_in_double` compares them). Each build
    // of a phase's flows on the device is lengthened by FLOWS_DELAY: it counts in the plan of
    // the phase's first field and in the transport, so the phases still add up to the total.
    let Some(_dev) = cuda_or_skip() else { return };
    let alone = voxel::testing::device_alone();
    keep_lines(&alone);
    let dir = scratch("bile-double");
    let study = bile_study(&dir, 1000.0, 1.0, &[0.0, 10.0, 20.0], |study| {
        study["voxel"] = json!({ "precision": "double" });
    });
    let (gpu_out, cpu_out) = (dir.join("cuda"), dir.join("cpu"));
    let rtol = CELLS_PERFUSION_RTOL;
    LINES.lock().unwrap().clear();
    let delay = |_| std::thread::sleep(FLOWS_DELAY);
    let gpu = run_with_flows_hook(
        &study,
        &gpu_out,
        &RunOptions::new(DeviceChoice::Cuda, Some(THREADS)),
        rtol,
        &delay,
    )
    .unwrap();
    let lines = LINES.lock().unwrap().clone();
    phases_add_up(&gpu.phases, "trees with bile in Double");
    for transport in &gpu.transport {
        assert!(
            transport.timings.plan >= FLOWS_DELAY.as_secs_f64(),
            "{} of the {} phase: the plan {} s lacks its phase's build of the flows",
            transport.field,
            transport.phase.name(),
            transport.timings.plan
        );
    }
    let at = |mark: &str| {
        (lines.iter().position(|l| l.contains(mark)))
            .unwrap_or_else(|| panic!("no line with {mark:?}: {lines:#?}"))
    };
    let (blood_flows, bile_solve, bile_flows) = (
        at("voxel run: the blood's transport flows on the device"),
        at("voxel run: the bile's solve"),
        at("voxel run: the bile's transport flows on the device"),
    );
    assert!(
        blood_flows < bile_solve && bile_solve < bile_flows,
        "{lines:#?}"
    );
    let cpu = run_with_perfusion_rtol(
        &study,
        &cpu_out,
        &RunOptions::new(DeviceChoice::Cpu, Some(THREADS)),
        rtol,
    )
    .unwrap();
    assert_eq!(gpu.device.precision, Precision::Double);
    let (g, c) = (&gpu.perfusion, &cpu.perfusion);
    let (gb, cb) = (g.bile.as_ref().unwrap(), c.bile.as_ref().unwrap());
    eprintln!("bile: GPU {gb:?}\nCPU {cb:?}");
    assert_eq!(
        (g.iterations, gb.iterations),
        (c.iterations, cb.iterations),
        "the solves' iterations"
    );
    let close = |a: f64, b: f64, what: &str| {
        assert!(
            (a - b).abs() <= 1e-10 * b.abs(),
            "{what}: {a:e} against {b:e}"
        );
    };
    for (gr, cr) in g.roots.iter().zip(&c.roots) {
        assert_eq!(gr.tag, cr.tag);
        close(gr.flow_um3_per_s, cr.flow_um3_per_s, &gr.tag);
    }
    close(
        gb.secretion_um3_per_s,
        cb.secretion_um3_per_s,
        "the secretion",
    );
    close(
        gb.highest_pressure_pa,
        cb.highest_pressure_pa,
        "the highest bile pressure",
    );
    for summary in [&gpu, &cpu] {
        let fluid = summary.perfusion.fluid.as_ref().unwrap();
        assert!(fluid.residual.abs() <= fluid.tolerance, "{fluid:?}");
    }

    let (on_gpu, on_cpu) = (totals(&gpu_out), totals(&cpu_out));
    assert_eq!(
        on_gpu.keys().collect::<Vec<_>>(),
        on_cpu.keys().collect::<Vec<_>>()
    );
    assert!(on_cpu.contains_key("ged_bile.outflow.B_root"));
    // Each field's balance scale: its amount at time 0 and what entered since, at its largest.
    let scale_of = |field: &str, phase: &str| {
        let start = on_cpu[&format!("{field}.amount.{phase}")][0]
            + on_cpu[&format!("{field}.amount.lumen")][0];
        let inflows: Vec<&Vec<f64>> = (on_cpu.iter())
            .filter(|(name, _)| name.starts_with(&format!("{field}.inflow.")))
            .map(|(_, values)| values)
            .collect();
        (0..on_cpu["time"].len())
            .map(|i| start + inflows.iter().map(|v| v[i]).sum::<f64>())
            .fold(0.0f64, f64::max)
    };
    let mut worst = (0.0f64, String::new());
    for (name, expected) in &on_cpu {
        let actual = &on_gpu[name];
        assert_eq!(actual.len(), expected.len(), "{name}");
        let difference = (actual.iter().zip(expected))
            .map(|(a, e)| (a - e).abs())
            .fold(0.0f64, f64::max);
        let scale = match name.as_str() {
            "ged.residual" | "ged_bile.residual" => 1.0,
            "ged.continuity" => scale_of("ged", "blood"),
            "ged_bile.continuity" => scale_of("ged_bile", "bile"),
            _ => expected.iter().fold(0.0f64, |m, e| m.max(e.abs())),
        };
        let relative = match (difference, scale) {
            (0.0, _) => 0.0,
            (_, 0.0) => f64::INFINITY,
            _ => difference / scale,
        };
        eprintln!("{name}: largest {scale:.6e}, relative difference {relative:.3e}");
        if relative >= worst.0 {
            worst = (relative, name.clone());
        }
    }
    eprintln!(
        "the largest relative difference of a total: {:.3e} ({})",
        worst.0, worst.1
    );
    assert!(worst.0 <= 1e-10, "{worst:?}");
}

/// Set 10 trees at 1000 um with the bile phase and the variant of the gadoxetate model linked to
/// the blood's field ged and the bile's field ged_bile, the bolus over `end` s with curves every
/// 10 s in `precision` (the cells at rtol 1e-4 in single, the least it takes, and 1e-6 in
/// double), in `dir`.
fn two_link_bile_study(dir: &Path, precision: Precision, end: f64) -> PathBuf {
    let (spec, study_dir) = two_links();
    let model = study_dir.join(&spec.model).canonicalize().unwrap();
    bile_study(dir, 1000.0, 0.0, &[0.0, end / 2.0, end], |study| {
        let mut cells = cells_section();
        cells["model"] = Value::from(model.display().to_string());
        cells["species"] = serde_json::to_value(&spec.species).unwrap();
        cells["volumes"]["bile"] = Value::from("Vbi");
        cells["split_step"] = Value::from(5.0);
        if precision == Precision::Single {
            cells["rtol"] = Value::from(1e-4);
        }
        study["cells"] = cells;
        study["voxel"] = json!({
            "precision": precision,
            "inflow": bolus("trees"),
            "curve_dt": 10.0,
        });
    })
}

#[test]
fn a_bile_run_past_its_fixed_point_fails_naming_the_field() {
    // The bile of `two_link_bile_study` in single with the scale of its fixed point set for 1e-10
    // mM (`bound_the_bile`), far below what the cells feed it from the bolus of 0.5 mM: the run
    // fails at a stop with `VoxelError::FixedPoint` naming the field ged_bile, the times between
    // which its amounts left their range and the remedy, double precision.
    let Some(_dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let dir = scratch("bile-fixed-point");
    let study = two_link_bile_study(&dir, Precision::Single, 60.0);
    let bound = voxel::testing::bound_the_bile(1e-10);
    let out = dir.join("out");
    let failed = run(
        &study,
        &out,
        &RunOptions::new(DeviceChoice::Cuda, Some(THREADS)),
    );
    drop(bound);
    let Err(error) = failed else {
        panic!("the run went on past the bile's fixed point: {failed:?}");
    };
    let message = error.to_string();
    eprintln!("{message}");
    let VoxelError::FixedPoint {
        field,
        from,
        to,
        c_max,
    } = error
    else {
        panic!("another error: {message}");
    };
    assert_eq!(field, "ged_bile");
    assert!(from < to && to <= 60.0, "{from} s to {to} s");
    assert_eq!(c_max, 1e-10);
    for part in [
        "field 'ged_bile'",
        &format!("between {from} s and {to} s"),
        "voxel.precision \"double\"",
    ] {
        assert!(message.contains(part), "{message:?} lacks {part:?}");
    }
}

#[test]
fn a_single_bile_run_with_cells_closes_its_balance_and_follows_the_double_run() {
    // `two_link_bile_study` over 60 s on the device in single and in double: in single the bile's
    // transport takes its fixed point with its volume source, its well links from their compact
    // table (the links out of the tissue into B's terminals booked by the tissue cells,
    // `book_link_out`), the two-link cells' exchange into its slots and the observation's
    // amounts, and its scale set for what the cells feed it (`BILE_ENRICHMENT`). Both phases read
    // the table; each
    // field's balance residual, at every curve time and in the summary, is at most 1e-12 (the
    // bile's is the blood's, the balance of the law over both fields and the cells); no amount
    // leaves the fixed point's range (the run's check at each stop, which would fail it); and
    // every total of the store is within SINGLE_BILE_TOLERANCE of the double run's, relative to
    // the largest magnitude of its time course (the residual absolute, each continuity on the
    // balance's scale), as the double runs are compared.
    let Some(_dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let mut outs = Vec::new();
    for precision in [Precision::Single, Precision::Double] {
        let dir = scratch(&format!("bile-cells-balance-{precision:?}"));
        let study = two_link_bile_study(&dir, precision, 60.0);
        let out = dir.join("out");
        let rtol = CELLS_PERFUSION_RTOL;
        let summary = run_with_perfusion_rtol(
            &study,
            &out,
            &RunOptions::new(DeviceChoice::Cuda, Some(THREADS)),
            rtol,
        )
        .unwrap();
        assert_eq!(summary.device.precision, precision);
        for transport in &summary.transport {
            assert_eq!(
                transport.well_links,
                Some(VoxelWellLinks::Table),
                "{precision:?}: {} of the {} phase",
                transport.field,
                transport.phase.name()
            );
        }
        let residuals: Vec<f64> = summary.transport.iter().map(|t| t.residual).collect();
        let on = totals(&out);
        let worst = (on["ged.residual"].iter()).fold(0.0f64, |m, r| m.max(r.abs()));
        eprintln!(
            "{precision:?}: the residuals of ged and ged_bile {residuals:?}, the worst at a curve \
             time {worst:.3e}, the bile's amount at the end {:.6e} mM um^3",
            on["ged_bile.amount.bile"].last().unwrap()
        );
        assert_eq!(
            residuals[0], residuals[1],
            "{precision:?}: the bile's is the blood's"
        );
        assert!(residuals[0] <= 1e-12, "{precision:?}: {residuals:?}");
        assert!(worst <= 1e-12, "{precision:?}: {worst:e}");
        assert_eq!(residuals[0], worst, "{precision:?}");
        assert!(
            *on["ged_bile.amount.bile"].last().unwrap() > 0.0,
            "{precision:?}: nothing excreted"
        );
        outs.push(on);
    }
    let (single, double) = (&outs[0], &outs[1]);
    assert_eq!(
        single.keys().collect::<Vec<_>>(),
        double.keys().collect::<Vec<_>>()
    );
    // The balance's scale: the amount at time 0 of both fields and the cells, and what entered
    // since, at its largest.
    let start: f64 = [
        "ged.amount.blood",
        "ged.amount.lumen",
        "ged.amount.cells",
        "ged_bile.amount.bile",
        "ged_bile.amount.lumen",
    ]
    .map(|name| double[name][0])
    .iter()
    .sum();
    let inflows: Vec<&Vec<f64>> = (double.iter())
        .filter(|(name, _)| name.starts_with("ged.inflow.") || name.starts_with("ged_bile.inflow."))
        .map(|(_, values)| values)
        .collect();
    let balance = (0..double["time"].len())
        .map(|i| start + inflows.iter().map(|v| v[i]).sum::<f64>())
        .fold(0.0f64, f64::max);
    let mut worst = (0.0f64, String::new());
    for (name, expected) in double {
        let actual = &single[name];
        assert_eq!(actual.len(), expected.len(), "{name}");
        let difference = (actual.iter().zip(expected))
            .map(|(a, e)| (a - e).abs())
            .fold(0.0f64, f64::max);
        let scale = match name.as_str() {
            "ged.residual" => 1.0,
            "ged.continuity" | "ged_bile.continuity" => balance,
            _ => expected.iter().fold(0.0f64, |m, e| m.max(e.abs())),
        };
        let relative = match (difference, scale) {
            (0.0, _) => 0.0,
            (_, 0.0) => f64::INFINITY,
            _ => difference / scale,
        };
        eprintln!("{name}: largest {scale:.6e}, relative difference {relative:.3e}");
        if relative >= worst.0 {
            worst = (relative, name.clone());
        }
    }
    eprintln!(
        "the largest relative difference of a total, single against double: {:.3e} ({})",
        worst.0, worst.1
    );
    assert!(worst.0 <= SINGLE_BILE_TOLERANCE, "{worst:?}");
}

/// How far a total of a run with cells in single precision may lie from the double run's,
/// relative to the largest magnitude of its time course: the gate of the cells in `float` at
/// rtol 1e-4 against the engine (`gpu_cells_follow_the_engine`, docs/methods/voxel/cells.md),
/// which the transport's own 1e-5 of single against double
/// (`gpu_single_sweep_within_1e_5_of_double`) stays below.
const SINGLE_BILE_TOLERANCE: f64 = 1e-3;

#[test]
fn a_cuda_bile_run_with_cells_equals_the_cpu_run_to_1e_10_in_double() {
    // Set 10 trees at 1000 um with the bile phase and the variant of the gadoxetate model linked
    // to the blood's field ged and the bile's field ged_bile, the bolus over 60 s in double, on
    // the device and on the CPU, each solving its own perfusions to CELLS_PERFUSION_RTOL: the
    // same split steps and step attempts; the balance of the law over both fields and the cells,
    // the blood field's residual, within 1e-12 on both; and every total of the store within
    // 1e-10 of the CPU's, relative to the largest magnitude of its time course (the residual
    // absolute, each field's continuity on the balance's scale, the amount at time 0 of both
    // fields and the cells and what entered since), as with one link.
    let Some(_dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let dir = scratch("bile-cells-double");
    let study = two_link_bile_study(&dir, Precision::Double, 60.0);
    let (gpu_out, cpu_out) = (dir.join("cuda"), dir.join("cpu"));
    let rtol = CELLS_PERFUSION_RTOL;
    let gpu = run_with_perfusion_rtol(
        &study,
        &gpu_out,
        &RunOptions::new(DeviceChoice::Cuda, Some(THREADS)),
        rtol,
    )
    .unwrap();
    let cpu = run_with_perfusion_rtol(
        &study,
        &cpu_out,
        &RunOptions::new(DeviceChoice::Cpu, Some(THREADS)),
        rtol,
    )
    .unwrap();
    assert_eq!(gpu.device.precision, Precision::Double);
    let (gp, cp) = (&gpu.perfusion, &cpu.perfusion);
    let (gb, cb) = (gp.bile.as_ref().unwrap(), cp.bile.as_ref().unwrap());
    assert_eq!(
        (gp.iterations, gb.iterations),
        (cp.iterations, cb.iterations),
        "the solves' iterations"
    );
    let (g, c) = (gpu.cells.as_ref().unwrap(), cpu.cells.as_ref().unwrap());
    eprintln!(
        "split steps {} / {}, step attempts accepted {} / {}, rejected {} / {}, projection \
         {:.3e} / {:.3e} (GPU / CPU)",
        g.split_steps,
        c.split_steps,
        g.steps_accepted,
        c.steps_accepted,
        g.steps_rejected,
        c.steps_rejected,
        g.projection,
        c.projection
    );
    assert_eq!(
        (g.split_steps, g.steps_accepted, g.steps_rejected),
        (c.split_steps, c.steps_accepted, c.steps_rejected),
        "the split steps and the step attempts accepted and rejected"
    );
    let bile: Vec<&str> = (g.links.iter())
        .filter(|l| l.phase == contracts::Phase::Bile)
        .map(|l| l.field.as_str())
        .collect();
    assert_eq!(bile, ["ged_bile"]);
    for (on, summary) in [("GPU", &gpu), ("CPU", &cpu)] {
        let residuals: Vec<f64> = summary.transport.iter().map(|t| t.residual).collect();
        eprintln!("{on}: the residuals of ged and ged_bile {residuals:?}");
        assert_eq!(
            residuals[0], residuals[1],
            "{on}: the bile's is the blood's"
        );
        assert!(residuals[0] <= 1e-12, "{on}: {residuals:?}");
    }

    let (on_gpu, on_cpu) = (totals(&gpu_out), totals(&cpu_out));
    assert_eq!(
        on_gpu.keys().collect::<Vec<_>>(),
        on_cpu.keys().collect::<Vec<_>>()
    );
    assert!(!on_cpu.contains_key("ged_bile.residual"));
    assert!(
        *on_cpu["ged_bile.amount.bile"].last().unwrap() > 0.0,
        "nothing excreted"
    );
    // The balance's scale: the amount at time 0 of both fields and the cells, and what entered
    // since, at its largest.
    let start: f64 = [
        "ged.amount.blood",
        "ged.amount.lumen",
        "ged.amount.cells",
        "ged_bile.amount.bile",
        "ged_bile.amount.lumen",
    ]
    .map(|name| on_cpu[name][0])
    .iter()
    .sum();
    let inflows: Vec<&Vec<f64>> = (on_cpu.iter())
        .filter(|(name, _)| name.starts_with("ged.inflow.") || name.starts_with("ged_bile.inflow."))
        .map(|(_, values)| values)
        .collect();
    let balance = (0..on_cpu["time"].len())
        .map(|i| start + inflows.iter().map(|v| v[i]).sum::<f64>())
        .fold(0.0f64, f64::max);
    let mut worst = (0.0f64, String::new());
    for (name, expected) in &on_cpu {
        let actual = &on_gpu[name];
        assert_eq!(actual.len(), expected.len(), "{name}");
        let difference = (actual.iter().zip(expected))
            .map(|(a, e)| (a - e).abs())
            .fold(0.0f64, f64::max);
        let scale = match name.as_str() {
            "ged.residual" => 1.0,
            "ged.continuity" | "ged_bile.continuity" => balance,
            _ => expected.iter().fold(0.0f64, |m, e| m.max(e.abs())),
        };
        let relative = match (difference, scale) {
            (0.0, _) => 0.0,
            (_, 0.0) => f64::INFINITY,
            _ => difference / scale,
        };
        eprintln!("{name}: largest {scale:.6e}, relative difference {relative:.3e}");
        if relative >= worst.0 {
            worst = (relative, name.clone());
        }
    }
    eprintln!(
        "the largest relative difference of a total: {:.3e} ({})",
        worst.0, worst.1
    );
    assert!(worst.0 <= 1e-10, "{worst:?}");
}

/// A device's record names the card, its compute capability and memory, the driver as
/// `major.minor` and the NVRTC the engine compiles its kernels with; and the physical card, by its
/// PCI bus id and UUID, those `nvidia-smi` gives the card (its ordinal is the process's, which
/// `CUDA_VISIBLE_DEVICES` renumbers).
#[test]
fn a_device_record_names_its_card_and_versions() {
    let Some(dev) = cuda_or_skip() else { return };
    let machine = voxel::provenance::infrastructure(&[&dev]);
    assert_eq!(machine.devices.len(), 1);
    let card = &machine.devices[0];
    eprintln!("{card:?}");
    assert_eq!(card.index, dev.ordinal());
    assert!(!card.name.is_empty());
    assert!(
        card.compute_capability >= [7, 0],
        "{:?}",
        card.compute_capability
    );
    assert_eq!(card.memory_bytes, dev.total_memory());
    let major_minor = |v: &str| {
        let mut parts = v.split('.');
        let ok = |p: Option<&str>| {
            p.is_some_and(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
        };
        ok(parts.next()) && ok(parts.next()) && parts.next().is_none()
    };
    assert!(major_minor(&card.driver), "{}", card.driver);
    if let Some(runtime) = &card.cuda_runtime {
        assert!(major_minor(runtime), "{runtime}");
    }
    let nvrtc = card
        .nvrtc
        .as_deref()
        .expect("the NVRTC the device compiles with");
    assert!(major_minor(nvrtc), "{nvrtc}");

    let uuid = card.uuid.as_deref().expect("the card's UUID");
    assert_eq!(uuid, dev.uuid().unwrap());
    let bus = card.pci_bus_id.as_deref().expect("the card's PCI bus id");
    let numbers = pci_numbers(bus).unwrap_or_else(|| panic!("not a PCI bus id: {bus}"));
    // nvidia-smi's id of the card of that UUID (`00000000:41:00.0`, a longer domain): the same
    match std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=pci.bus_id",
            "--format=csv,noheader",
            "-i",
            uuid,
        ])
        .output()
    {
        Ok(out) if out.status.success() => {
            let smi = String::from_utf8_lossy(&out.stdout).trim().to_string();
            assert_eq!(pci_numbers(&smi), Some(numbers), "{smi} vs {bus}");
        }
        other => eprintln!("nvidia-smi does not tell the card's bus id: {other:?}"),
    }
}

/// The domain, bus, device and function of a PCI bus id `domain:bus:device.function` in hex.
fn pci_numbers(id: &str) -> Option<[u32; 4]> {
    let (domain, rest) = id.split_once(':')?;
    let (bus, rest) = rest.split_once(':')?;
    let (device, function) = rest.split_once('.')?;
    let hex = |p: &str| (!p.is_empty()).then(|| u32::from_str_radix(p, 16).ok())?;
    Some([hex(domain)?, hex(bus)?, hex(device)?, hex(function)?])
}
