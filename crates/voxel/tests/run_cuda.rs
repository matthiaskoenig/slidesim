//! A voxel run end to end on a CUDA device in single precision ([`voxel::run::run`]): the same
//! store bit for bit and the same numbers on every run of the same build, the balance of its
//! totals closed to 1e-6 by their double sums, no concentration below 0, a base step the
//! levels it takes shorten, and a transport the device's free memory cannot hold refused before
//! the perfusion.
//!
//! Each test needs a CUDA device: without one it prints `SKIP: no CUDA device` and passes, and
//! fails where `SLIDESIM_REQUIRE_CUDA=1` ([`voxel::testing::cuda_or_skip`]).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use cudarc::driver::CudaContext;
use serde_json::Value;
use voxel::VoxelError;
use voxel::run::{DeviceChoice, SUMMARY_FILE, run};
use voxel::store::RESULT_STORE;
use voxel::testing::cuda_or_skip;
use zarrs::array::Array;
use zarrs::filesystem::FilesystemStore;

/// An empty directory for the test `name`.
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("voxel-run-cuda-{name}"));
    if dir.exists() {
        std::fs::remove_dir_all(&dir).unwrap();
    }
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The shipped study of set 10 in `mode` at 1000 um over 20 s, its output times 0, 10 and 20 s,
/// written into `dir` with its scene (the vessel set by its absolute path). Its field enters an
/// empty tissue at 0.5 mM: a field that moves.
fn study(dir: &Path, mode: &str) -> PathBuf {
    let voxels = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/voxels");
    let read = |name: &str| -> Value {
        serde_json::from_str(&std::fs::read_to_string(voxels.join(name)).unwrap()).unwrap()
    };
    let mut scene = read(&format!("vessels_10_ged_{mode}.scene.json"));
    let set = voxels.join(scene["mesh"]["path"].as_str().unwrap());
    scene["mesh"]["path"] = Value::from(set.canonicalize().unwrap().display().to_string());
    scene["mesh"]["voxel_um"] = Value::from(1000.0);
    let mut study = read(&format!("vessels_10_ged_{mode}.study.json"));
    assert_eq!(study["fields"][0]["initial"], 0.0);
    study["scene"] = Value::from(format!("{mode}.scene.json"));
    study["time"]["end"] = Value::from(20.0);
    study["time"]["outputs"] = serde_json::json!([0.0, 10.0, 20.0]);
    std::fs::write(dir.join(format!("{mode}.scene.json")), scene.to_string()).unwrap();
    let path = dir.join(format!("{mode}.study.json"));
    std::fs::write(&path, study.to_string()).unwrap();
    path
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
    let Some(_dev) = cuda_or_skip() else { return };
    for mode in ["trees", "beads"] {
        let dir = scratch(mode);
        let study = study(&dir, mode);
        let outs = ["first", "second"].map(|name| dir.join(name));
        for out in &outs {
            let summary = run(&study, out, DeviceChoice::Cuda, Some(1)).unwrap();
            assert_eq!(summary.device.precision, contracts::Precision::Single);
            for transport in &summary.transport {
                assert!(
                    transport.residual <= 1e-6,
                    "{mode}: balance residual {:e}",
                    transport.residual
                );
            }
        }
        let [first, second] = [0, 1].map(|n| files(&outs[n].join(RESULT_STORE)));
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

/// The levels a run takes cap its base step, on a CUDA device as on the CPU: with
/// `voxel.levels_max` 3 the run completes on 4 levels, its base step 8 stable steps of its
/// fastest cell, shorter than the median tissue cell's.
#[test]
fn levels_max_shortens_the_base_step_on_a_cuda_device() {
    let Some(_dev) = cuda_or_skip() else { return };
    let dir = scratch("levels-max");
    let free = study(&dir, "trees");
    let capped = dir.join("capped.study.json");
    let mut value: Value = serde_json::from_str(&std::fs::read_to_string(&free).unwrap()).unwrap();
    value["voxel"] = serde_json::json!({"levels_max": 3});
    std::fs::write(&capped, value.to_string()).unwrap();
    let unshortened = run(&free, &dir.join("free"), DeviceChoice::Cuda, Some(1)).unwrap();
    let shortened = run(&capped, &dir.join("capped"), DeviceChoice::Cuda, Some(1)).unwrap();
    let (u, s) = (&unshortened.transport[0], &shortened.transport[0]);
    eprintln!(
        "base step {:.4e} s on {} levels, capped {:.4e} s on {} levels",
        u.base_dt,
        u.levels.len(),
        s.base_dt,
        s.levels.len()
    );
    assert!(u.levels.len() > 4, "{} levels", u.levels.len());
    assert_eq!(s.levels.len(), 4);
    assert_eq!(s.base_dt, 8.0 * s.stable_dt);
    assert!(s.base_dt < u.base_dt);
    assert!(s.residual <= 1e-6, "{:e}", s.residual);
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

#[test]
fn a_transport_beyond_the_free_memory_is_refused_before_the_perfusion() {
    // Set 10 trees at 1000 um, whose transport needs some 105 MB of device memory, with all the
    // device's memory but 48 MiB taken by a buffer of the test: the run is refused with the
    // transport's need and the free bytes once the problem is assembled, before the perfusion is
    // solved (no progress line of it), and leaves no output. The free memory is the device's: the
    // test runs alone (.config/nextest.toml) and needs an idle GPU, which no other process
    // allocates on meanwhile (`CUDA_VISIBLE_DEVICES`).
    let Some(dev) = cuda_or_skip() else { return };
    log::set_logger(&Lines).unwrap();
    log::set_max_level(log::LevelFilter::Info);
    let dir = scratch("refused");
    let study = study(&dir, "trees");
    let out = dir.join("out");
    let stream = CudaContext::new(dev.ordinal()).unwrap().default_stream();
    const LEFT: u64 = 48 << 20;
    let free = dev.free_memory().unwrap();
    let taken = stream.alloc_zeros::<u8>((free - LEFT) as usize).unwrap();
    stream.synchronize().unwrap();
    let left = dev.free_memory().unwrap();
    let error = run(&study, &out, DeviceChoice::Cuda, Some(1)).unwrap_err();
    drop(taken);
    eprintln!("{left} bytes free: {error}");
    let VoxelError::Memory { part, needed, free } = &error else {
        panic!("not a memory error: {error}");
    };
    // The bound of the assembled problem's, not the exact need of the plan's levels.
    assert_eq!(
        part,
        "the transport of field 'ged' (at most, before its time step levels are known)"
    );
    assert!(free < needed && *needed < 4 * LEFT, "{error}");
    let lines = LINES.lock().unwrap().clone();
    assert_eq!(lines, ["voxel run: setup"]);
    assert!(
        !out.exists() || files(&out).is_empty(),
        "the run left outputs"
    );
}
