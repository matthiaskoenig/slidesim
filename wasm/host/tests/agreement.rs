//! The browser build against the native build: `slidesim.wasm` in wasmtime ([`slidesim_host::run`])
//! with the batched kernel of the SPT cell model, and the native `slidesim`, both from
//! `scripts/wasm/build.sh` (their paths in `target/wasm/artifacts.env`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use serde_json::{Value, json};
use slidesim_host::{Outputs, probe, run};
use zarrs::array::Array;
use zarrs::filesystem::FilesystemStore;
use zarrs::group::Group;

/// The repository.
fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The artifacts of `scripts/wasm/build.sh`.
struct Artifacts {
    slidesim_wasm: PathBuf,
    slidesim_native: PathBuf,
    /// `slidesim.wasm` with the export `slidesim_cells_probe`.
    probe_wasm: PathBuf,
    /// The example `cells_probe` of `crates/slidesim`, natively.
    probe_native: PathBuf,
    mathlib: PathBuf,
    kernels: PathBuf,
}

impl Artifacts {
    fn load() -> Artifacts {
        let path = root().join("target/wasm/artifacts.env");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("{}: {e}; run scripts/wasm/build.sh", path.display()));
        let values: BTreeMap<&str, &str> = text
            .lines()
            .filter(|l| !l.starts_with('#'))
            .filter_map(|l| l.split_once('='))
            .collect();
        let get = |key: &str| PathBuf::from(values.get(key).unwrap_or_else(|| panic!("{key}")));
        Artifacts {
            slidesim_wasm: get("SLIDESIM_WASM"),
            slidesim_native: get("SLIDESIM_NATIVE"),
            probe_wasm: get("SLIDESIM_PROBE_WASM"),
            probe_native: get("CELLS_PROBE_NATIVE"),
            mathlib: get("SBMLSIM_MATHLIB"),
            kernels: get("SBMLSIM_KERNELS"),
        }
    }

    /// The kernel of the SPT cell model.
    fn spt_kernel(&self) -> PathBuf {
        self.kernels.join("spt_liver_cell")
    }

    /// The kernel of the SPT cell model with its linked species `S_ext` and `P_ext` driven.
    fn spt_driven_kernel(&self) -> PathBuf {
        self.kernels.join("spt_liver_cell_driven")
    }

    /// The kernel of the SPT cell model for the coupling of `study` (`cells.coupling`, driven by
    /// default): the linked species driven, or (split) states.
    fn spt_kernel_of(&self, study: &Value) -> PathBuf {
        if study["cells"]["coupling"] == "split" {
            self.spt_kernel()
        } else {
            self.spt_driven_kernel()
        }
    }

    /// Runs `inputs` in `slidesim.wasm` with the SPT kernel of the coupling of its study.
    fn run_wasm(&self, inputs: &Value, max_pages: Option<u64>) -> anyhow::Result<Outputs> {
        run(
            &self.slidesim_wasm,
            &self.spt_kernel_of(&inputs["study"]),
            &self.mathlib,
            &inputs.to_string(),
            max_pages,
        )
    }

    /// Runs the native `slidesim` with `args`, on one process.
    fn native(&self, args: &[&Path]) {
        let output = Command::new(&self.slidesim_native)
            .args(args)
            // OpenMPI's hwloc probes X displays without this.
            .env("HWLOC_COMPONENTS", "-gl")
            .output()
            .expect("the native slidesim runs");
        assert!(
            output.status.success(),
            "slidesim {args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

/// An empty directory of the test `name`.
fn fresh_dir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn read_json(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

fn lobules() -> PathBuf {
    root().join("testdata/studies/lobules")
}

/// A study of one field on the lobule, without flow and cells, of one step: cheap.
fn diffusion_study() -> Value {
    json!({
        "version": "study/1",
        "scene": "scene.json",
        "fields": [{
            "id": "S",
            "diffusion": 700.0,
            "decay": 0.0,
            "source": 0.0,
            "porosity": 0.15,
            "advection": false,
            "initial": 0.0,
            "boundaries": [{"tag": "portal_wall", "dirichlet": 5.0}]
        }],
        "time": {"end": 15.0, "dt": 15.0, "adaptive": false, "outputs": [0.0, 15.0]},
        "mesh": {"refinements": 0}
    })
}

/// The arrays of a native `result.zarr`.
struct Store {
    meta: Value,
    time: Vec<f64>,
    vertices: Vec<f64>,
    triangles: Vec<u32>,
    element: Vec<u64>,
    tags: BTreeMap<String, Vec<u32>>,
    /// Per field, `[T, V]`.
    fields: BTreeMap<String, Vec<f64>>,
    cell_elements: Vec<u64>,
    /// Per cell value, `[T, C]`.
    cells: BTreeMap<String, Vec<f64>>,
}

fn read_store(path: &Path) -> Store {
    let storage = Arc::new(FilesystemStore::new(path).unwrap());
    let root = Group::open(storage.clone(), "/").unwrap();
    let meta = Value::Object(root.attributes().clone());
    fn all<T: zarrs::array::ElementOwned>(storage: &Arc<FilesystemStore>, path: &str) -> Vec<T> {
        let array = Array::open(storage.clone(), path).unwrap();
        array.retrieve_array_subset(&array.subset_all()).unwrap()
    }
    let names = |key: &str, field: &str| -> Vec<String> {
        meta[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| {
                v.as_str()
                    .or_else(|| v[field].as_str())
                    .unwrap()
                    .to_string()
            })
            .collect()
    };
    Store {
        time: all(&storage, "/time"),
        vertices: all(&storage, "/mesh/vertices"),
        triangles: all(&storage, "/mesh/triangles"),
        element: all(&storage, "/mesh/element"),
        tags: names("tags", "name")
            .into_iter()
            .map(|n| {
                let values = all(&storage, &format!("/mesh/tags/{n}"));
                (n, values)
            })
            .collect(),
        fields: names("fields", "id")
            .into_iter()
            .map(|id| {
                let values = all(&storage, &format!("/fields/{id}"));
                (id, values)
            })
            .collect(),
        cell_elements: all(&storage, "/cells/element"),
        cells: names("cell_values", "")
            .into_iter()
            .map(|name| {
                let values = all(&storage, &format!("/cells/{name}"));
                (name, values)
            })
            .collect(),
        meta,
    }
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// Asserts that `a` and `b` (the arrays `what`) are equal bitwise, else reports how many values
/// differ and by how much at most.
fn assert_bitwise(what: &str, a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{what}: lengths");
    let differ: Vec<f64> = a
        .iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .map(|(x, y)| (x - y).abs())
        .collect();
    assert!(
        differ.is_empty(),
        "{what}: {} of {} values differ, by at most {:e}",
        differ.len(),
        a.len(),
        differ.iter().fold(0.0_f64, |m, d| m.max(*d))
    );
}

/// The native run of the SPT study of one hour on the lobule (one process) by Strang splitting
/// (`cells.coupling` `split`) and the wasm run on the native mesh (the kernel without driven
/// species) agree: the mesh arrays bitwise, the fields within 1e-5 of each field's maximum at
/// every output time, the cell values within `1e-4 |y| + 1e-8`.
#[test]
fn lobule_matches_native() {
    let study = spt_study("lobule_matches_native", "split");
    let (native, wasm) = native_and_wasm("lobule_matches_native", &study);
    assert_agreement(&native, &wasm);
}

/// [`lobule_matches_native`] by the driven coupling (`cells.coupling` `driven`, the default),
/// the kernel with `S_ext` and `P_ext` driven: the passes of the coupling decide alike in both
/// builds, and the results agree within the same bounds.
#[test]
fn driven_lobule_matches_native() {
    let study = spt_study("driven_lobule_matches_native", "driven");
    let (native, wasm) = native_and_wasm("driven_lobule_matches_native", &study);
    assert_agreement(&native, &wasm);
}

/// The SPT study of one hour on the lobule with the coupling `coupling`, written into
/// `target/tmp/<name>` with the paths of its scene and its model made absolute.
fn spt_study(name: &str, coupling: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::create_dir_all(&dir).unwrap();
    let mut study = read_json(&lobules().join("spt_1h.study.json"));
    study["scene"] = json!(lobules().join("scene.json"));
    study["cells"]["model"] = json!(root().join("testdata/models/spt_liver_cell.xml"));
    study["cells"]["coupling"] = json!(coupling);
    let path = dir.join("study.json");
    std::fs::write(&path, study.to_string()).unwrap();
    path
}

/// The targets of assignment rules among the outputs of the cells, evaluated by the kernel
/// (`sbmlsim_kernel_assign`) at the time and the states of the cells, agree with the native ones
/// (`model_assign`) within the bound of [`lobule_matches_native`]: the SPT study of one hour with
/// `necrosis_trigger` (a ramp of the state T between `T_threshold` and `T_threshold (1 + w)`)
/// among the outputs, its threshold lowered to 1.2 mM and the ramp widened to w 0.5 so that it
/// moves within the hour.
#[test]
fn rule_outputs_match_native() {
    let dir = fresh_dir("rule_outputs_match_native");
    let mut study = read_json(&lobules().join("spt_1h.study.json"));
    study["scene"] = json!(lobules().join("scene.json"));
    study["cells"]["model"] = json!(root().join("testdata/models/spt_liver_cell.xml"));
    study["cells"]["outputs"] = json!(["protein", "necrosis_trigger"]);
    let parameters = study["cells"]["parameters"].as_array_mut().unwrap();
    parameters.push(json!({"id": "T_threshold", "value": 1.2}));
    parameters.push(json!({"id": "necrosis_w", "value": 0.5}));
    let path = dir.join("rules.study.json");
    std::fs::write(&path, study.to_string()).unwrap();
    let (native, wasm) = native_and_wasm("rule_outputs_match_native", &path);
    // The trigger moves: 0 everywhere at the start, in the ramp or past it in some cells at the
    // end, and the same in both runs.
    let trigger = &native.cells["necrosis_trigger"];
    let c = native.cell_elements.len();
    let last = &trigger[trigger.len() - c..];
    assert!(trigger[..c].iter().all(|&v| v == 0.0), "at t = 0");
    let moving = last.iter().filter(|&&v| v > 0.0 && v < 1.0).count();
    assert!(moving > 0, "no cell in the ramp at the end");
    eprintln!("necrosis_trigger at the end: {moving} of {c} cells in the ramp");
    assert_agreement(&native, &wasm);
}

/// A cell model which fails (SPT with a negative `SIM_Km_S`, a pole of its import rate) is the
/// error of the browser build as of the native build: the same element, centroid and message
/// of the batched path (the controls of the kernel read as those of its QFunction), the time
/// the cell reached within 1e-9 relative (mathlib and the C library differ in the last bits); on
/// the native mesh (the mesher's meshes of the targets differ).
#[test]
fn cell_failure_matches_native() {
    let a = Artifacts::load();
    let dir = fresh_dir("cell_failure_matches_native");
    let mut study = read_json(&lobules().join("spt_1h.study.json"));
    study["scene"] = json!(lobules().join("scene.json"));
    study["cells"]["model"] = json!(root().join("testdata/models/spt_liver_cell.xml"));
    study["time"] = json!({"end": 60.0, "dt": 15.0, "adaptive": false, "outputs": [0.0, 60.0]});
    let parameters = study["cells"]["parameters"].as_array_mut().unwrap();
    parameters.push(json!({"id": "SIM_Km_S", "value": -1.0}));
    let path = dir.join("failing.study.json");
    std::fs::write(&path, study.to_string()).unwrap();
    let scene = lobules().join("scene.json");
    a.native(&[
        Path::new("mesh"),
        &scene,
        Path::new("--out"),
        &dir.join("mesh"),
    ]);
    let output = Command::new(&a.slidesim_native)
        .arg("run")
        .arg(&path)
        .arg("--out")
        .arg(dir.join("native"))
        .env("HWLOC_COMPONENTS", "-gl")
        .output()
        .expect("the native slidesim runs");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{stderr}");
    let native = stderr
        .lines()
        .find_map(|l| l.strip_prefix("error: "))
        .unwrap_or_else(|| panic!("no error: {stderr}"));
    let inputs = json!({
        "scene": read_json(&scene),
        "study": study,
        "mesh": read_json(&dir.join("mesh/mesh.json")),
    });
    let wasm = format!("{:#}", a.run_wasm(&inputs, None).unwrap_err());
    eprintln!("native: {native}\nwasm: {wasm}");
    // `element <id> at (<x>, <y>) um: the cell model failed from t = 0 s to t = 30 s at t =
    // <reached> s: its rejected steps ...`, from `element` on.
    let parts = |message: &str| {
        let message = &message[message.find("element ").expect("an element")..];
        let (head, tail) = message
            .split_once(" s: its rejected")
            .expect("a failed cell");
        let (head, reached) = head.rsplit_once("at t = ").expect("the time reached");
        (
            head.to_string(),
            reached.parse::<f64>().unwrap(),
            tail.to_string(),
        )
    };
    let (native_head, native_t, native_tail) = parts(native);
    let (wasm_head, wasm_t, wasm_tail) = parts(&wasm);
    assert_eq!(wasm_head, native_head);
    assert!(native_head.contains("the cell model failed from t = 0 s to t = 30 s"));
    assert!(
        (wasm_t - native_t).abs() <= 1e-9 * native_t,
        "{wasm_t} against {native_t}"
    );
    assert_eq!(wasm_tail, native_tail);
}

/// The SPT study of one hour with the coupling `coupling` in `slidesim.wasm` with the kernel in
/// `kernel_dir`: its error.
fn wasm_error(a: &Artifacts, kernel_dir: &Path, coupling: &str) -> String {
    let mut study = read_json(&lobules().join("spt_1h.study.json"));
    study["cells"]["coupling"] = json!(coupling);
    let inputs = json!({
        "scene": read_json(&lobules().join("scene.json")),
        "study": study,
    });
    let e = run(
        &a.slidesim_wasm,
        kernel_dir,
        &a.mathlib,
        &inputs.to_string(),
        None,
    )
    .unwrap_err();
    format!("{e:#}")
}

/// A kernel of another contract than `kernel/2` (sbmlsim-core before 0.44.0 compiled
/// `kernel/1`, without driven species) is refused, naming both contracts.
#[test]
fn kernel_1_is_refused() {
    let a = Artifacts::load();
    let dir = fresh_dir("kernel_1_is_refused");
    let mut layout = read_json(&a.spt_kernel().join("kernel.json"));
    assert_eq!(layout["version"], "kernel/2");
    layout["version"] = json!("kernel/1");
    std::fs::write(dir.join("kernel.json"), layout.to_string()).unwrap();
    std::fs::copy(a.spt_kernel().join("kernel.wasm"), dir.join("kernel.wasm")).unwrap();
    let message = wasm_error(&a, &dir, "split");
    assert!(
        message.contains("the kernel is of the contract 'kernel/1', slidesim reads 'kernel/2'"),
        "{message}"
    );
}

/// The kernel of the SPT model with the linked species driven (`S_ext` and `P_ext`,
/// `compileKernel(sbml, { driven })`) gives cells of the driven coupling: the kernel initializes
/// them (the paths and the accumulators among its parameters and states), and a study of the
/// split coupling refuses it when it starts, instead of running a model whose linked species
/// are no states.
#[test]
fn driven_kernel_is_the_driven_coupling() {
    let a = Artifacts::load();
    let layout = read_json(&a.spt_driven_kernel().join("kernel.json"));
    let driven: Vec<&str> = layout["model"]["driven"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d["id"].as_str().unwrap())
        .collect();
    assert_eq!(driven, ["S_ext", "P_ext"]);
    let states: Vec<&str> = layout["state_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap())
        .collect();
    assert!(states.contains(&"S_ext__exchange") && !states.contains(&"S_ext"));
    let message = wasm_error(&a, &a.spt_driven_kernel(), "split");
    assert!(
        message.contains(
            "cells: the kernel drives the linked species, and cells.coupling \"split\" needs a \
             kernel which drives none"
        ),
        "{message}"
    );
}

/// SplitMix64, a seeded generator of uniform numbers in `[0, 1)`, as the tests of the cells have
/// it.
struct Random(u64);

impl Random {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }

    fn between(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.uniform()
    }

    /// Random paths of `n` values over an advance of `interval` s: a value in `[0, 5]` mM and a
    /// slope which keeps the path positive over the advance.
    fn paths(&mut self, n: usize, interval: f64) -> Value {
        let paths: Vec<[f64; 2]> = (0..n)
            .map(|_| {
                let value = self.between(0.0, 5.0);
                [value, self.between(-value, 5.0) / interval]
            })
            .collect();
        json!(paths)
    }
}

/// The kernel path of the driven coupling (`cells::KernelCells::advance_driven`, in
/// `slidesim-probe.wasm`) against the batched path of the native build (the example
/// `cells_probe`): the SPT model with `S_ext` and `P_ext` driven, 50 cells of random
/// parameters, 6 advances of 10 min along random paths, then a checkpoint, an advance, a
/// restore, an advance along other paths, a restore and the first advance again. Every state
/// (the accumulators included) and every exchange of every advance within `4e-6 |y| + 4e-9` of
/// the native ones (the bound of the driven paths of the native tests), and the repeated advance
/// the first bit for bit in both builds (states, exchanges, steps).
#[test]
fn kernel_driven_matches_native() {
    let a = Artifacts::load();
    let dir = fresh_dir("kernel_driven_matches_native");
    let study = read_json(&lobules().join("spt_1h.study.json"));
    let cells = study["cells"].clone();
    let interval = 600.0;
    let n = 50;
    let mut random = Random(7);
    let parameters: Vec<Value> = (0..n)
        .map(|_| {
            json!([
                ["pattern", 7.0],
                ["protein_ext", random.uniform()],
                ["position", random.uniform()],
                ["Vext", 0.15],
                ["Vli", 0.85]
            ])
        })
        .collect();
    let advance = |k: usize, path: &Value| {
        json!({"advance": {
            "t0": interval * k as f64,
            "t1": interval * (k + 1) as f64,
            "path": path,
        }})
    };
    let mut steps: Vec<Value> = (0..6)
        .map(|k| advance(k, &random.paths(2 * n, interval)))
        .collect();
    let (first, other) = (random.paths(2 * n, interval), random.paths(2 * n, interval));
    steps.extend([
        json!("checkpoint"),
        advance(6, &first),
        json!("restore"),
        advance(6, &other),
        json!("restore"),
        advance(6, &first),
    ]);
    let request = json!({"cells": cells, "parameters": parameters, "steps": steps});
    let path = dir.join("probe.json");
    std::fs::write(&path, request.to_string()).unwrap();
    let output = Command::new(&a.probe_native)
        .arg(&path)
        .arg(root().join("testdata/models/spt_liver_cell.xml"))
        .env("HWLOC_COMPONENTS", "-gl")
        .output()
        .expect("cells_probe runs");
    assert!(
        output.status.success(),
        "cells_probe: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let native: Value = serde_json::from_slice(&output.stdout).unwrap();
    let wasm = probe(
        &a.probe_wasm,
        &a.spt_driven_kernel(),
        &a.mathlib,
        &request.to_string(),
    )
    .unwrap();
    let advances = |v: &Value| v.as_array().unwrap().clone();
    let (native, wasm) = (advances(&native), advances(&wasm));
    assert_eq!(native.len(), 9);
    assert_eq!(wasm.len(), 9);
    let floats = |v: &Value| -> Vec<f64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    let mut worst: f64 = 0.0;
    for (k, (w, n)) in wasm.iter().zip(&native).enumerate() {
        for key in ["states", "exchange"] {
            let (w, n) = (floats(&w[key]), floats(&n[key]));
            assert_eq!(w.len(), n.len(), "{key} of advance {k}");
            for (x, y) in w.iter().zip(&n) {
                worst = worst.max((x - y).abs() / (4e-6 * y.abs() + 4e-9));
            }
        }
        eprintln!(
            "advance {k}: steps {} (native {}), rejected {} (native {})",
            w["steps"], n["steps"], w["rejected"], n["rejected"]
        );
    }
    eprintln!("the worst value of the kernel is {worst:.3e} times the bound");
    assert!(worst <= 1.0, "{worst} times the bound");
    for (name, run) in [("wasm", &wasm), ("native", &native)] {
        assert_ne!(run[6], run[7], "{name}: other paths");
        for key in ["states", "exchange"] {
            let bits = |v: &Value| -> Vec<u64> { floats(v).iter().map(|x| x.to_bits()).collect() };
            assert_eq!(
                bits(&run[8][key]),
                bits(&run[6][key]),
                "{name}: {key} repeated"
            );
        }
        assert_eq!(run[8]["steps"], run[6]["steps"], "{name}: steps repeated");
        assert_eq!(
            run[8]["rejected"], run[6]["rejected"],
            "{name}: rejected repeated"
        );
    }
}

/// The native mesh of the lobule scene, the native run of the study `study` on one process, and
/// the wasm run of it on the native mesh (in `target/tmp/<name>`).
fn native_and_wasm(name: &str, study: &Path) -> (Store, Outputs) {
    let a = Artifacts::load();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::create_dir_all(&dir).unwrap();
    let scene = lobules().join("scene.json");
    a.native(&[
        Path::new("mesh"),
        &scene,
        Path::new("--out"),
        &dir.join("mesh"),
    ]);
    a.native(&[
        Path::new("run"),
        study,
        Path::new("--out"),
        &dir.join("native"),
    ]);
    let native = read_store(&dir.join("native/result.zarr"));
    let inputs = json!({
        "scene": read_json(&scene),
        "study": read_json(study),
        "mesh": read_json(&dir.join("mesh/mesh.json")),
    });
    let wasm = a.run_wasm(&inputs, None).unwrap();
    (native, wasm)
}

/// The wasm run `wasm` agrees with the native store `native`: the mesh arrays and the output
/// times bitwise, the fields within 1e-5 of each field's maximum at every output time, the cell
/// values within `1e-4 |y| + 1e-8`; neither prints, both finished.
fn assert_agreement(native: &Store, wasm: &Outputs) {
    assert_eq!(wasm.stdout, "", "slidesim.wasm prints nothing");
    assert_eq!(wasm.quality, Value::Null, "a mesh of the inputs");
    for key in ["times", "fields", "cell_values", "tags", "refinements"] {
        assert_eq!(wasm.meta[key], native.meta[key], "meta.{key}");
    }
    assert_eq!(wasm.meta["complete"], json!(true));
    assert_eq!(wasm.meta["written"], native.meta["written"]);
    assert_bitwise("time", &wasm.time, &native.time);
    assert_bitwise("mesh/vertices", &wasm.mesh.vertices, &native.vertices);
    assert_eq!(wasm.mesh.triangles, native.triangles);
    assert_eq!(wasm.mesh.element, native.element);
    assert_eq!(wasm.mesh.tags, native.tags);
    assert_eq!(wasm.cell_elements, native.cell_elements);
    assert!(!native.cell_elements.is_empty());
    let t = native.time.len();
    assert_eq!(wasm.outputs.len(), t);

    for (id, values) in &native.fields {
        let max = values.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let rows: Vec<&[f64]> = wasm
            .outputs
            .iter()
            .enumerate()
            .map(|(k, output)| {
                assert_eq!(output.index, k);
                assert_eq!(output.time, native.time[k]);
                output.fields[id].as_slice()
            })
            .collect();
        let worst =
            compare(values, &rows, |_| 1e-5 * max).unwrap_or_else(|e| panic!("field {id}: {e}"));
        eprintln!(
            "field {id}: max |wasm - native| / (1e-5 max) {:.3e} (wasm {:e}, native {:e}), field \
             maximum {max:.6e}",
            worst.ratio, worst.wasm, worst.native
        );
        assert!(worst.ratio <= 1.0, "field {id}: {worst:?}, maximum {max:e}");
    }
    for (name, values) in &native.cells {
        assert_eq!(values.len(), t * native.cell_elements.len(), "cells {name}");
        let rows: Vec<&[f64]> = wasm
            .outputs
            .iter()
            .map(|output| output.cells[name].as_slice())
            .collect();
        let worst = compare(values, &rows, |n| 1e-4 * n.abs() + 1e-8)
            .unwrap_or_else(|e| panic!("cells {name}: {e}"));
        eprintln!(
            "cells {name}: largest |wasm - native| / (1e-4 |y| + 1e-8) {:.3e} (wasm {:e}, native \
             {:e})",
            worst.ratio, worst.wasm, worst.native
        );
        assert!(worst.ratio <= 1.0, "cells {name}: {worst:?}");
    }
}

/// The largest difference of a comparison against its bound ([`compare`]), and the values there.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Worst {
    ratio: f64,
    wasm: f64,
    native: f64,
}

/// The rows `rows` of the wasm run (one per output time) against the native values `native`
/// (`[T, n]`, row by row): the largest `|wasm - native| / bound(native)` (a difference of 0 is 0,
/// also against a bound of 0). Errors: another number of rows or a row of another length, and a
/// value which is not finite (unless both are NaN, as the fill of a value no cell has).
fn compare(native: &[f64], rows: &[&[f64]], bound: impl Fn(f64) -> f64) -> Result<Worst, String> {
    let t = rows.len();
    if t == 0 || !native.len().is_multiple_of(t) {
        return Err(format!("{t} rows for {} native values", native.len()));
    }
    let n = native.len() / t;
    let mut worst = Worst {
        ratio: 0.0,
        wasm: 0.0,
        native: 0.0,
    };
    for (k, row) in rows.iter().enumerate() {
        if row.len() != n {
            return Err(format!("row {k} has {} values, native {n}", row.len()));
        }
        for (i, (&w, &v)) in row.iter().zip(&native[k * n..(k + 1) * n]).enumerate() {
            if w.is_nan() && v.is_nan() {
                continue;
            }
            if !(w.is_finite() && v.is_finite()) {
                return Err(format!("row {k} value {i}: wasm {w}, native {v}"));
            }
            let d = (w - v).abs();
            let ratio = if d == 0.0 { 0.0 } else { d / bound(v) };
            // Not `ratio > worst.ratio` alone: a ratio which is NaN (a bound which is) must be the
            // worst too, so that it fails.
            if ratio.is_nan() || ratio > worst.ratio {
                worst = Worst {
                    ratio,
                    wasm: w,
                    native: v,
                };
            }
        }
    }
    Ok(worst)
}

/// The comparison fails on NaN against a number, on infinities, on short or missing rows; a
/// difference within the bound passes, both NaN pass.
#[test]
fn compare_fails_on_nan_and_short_rows() {
    let native = [1.0, 2.0, 3.0, 4.0];
    let bound = |_: f64| 1e-3;
    let ok = compare(&native, &[&[1.0, 2.0005], &[3.0, 4.0]], bound).unwrap();
    assert!((ok.ratio - 0.5).abs() < 1e-9, "{ok:?}");
    assert!(compare(&native, &[&[1.0, f64::NAN], &[3.0, 4.0]], bound).is_err());
    assert!(compare(&native, &[&[1.0, 2.0], &[3.0, f64::INFINITY]], bound).is_err());
    assert!(compare(&native, &[&[1.0], &[3.0, 4.0]], bound).is_err());
    assert!(compare(&native, &[&[1.0, 2.0]], bound).is_err());
    let nan = [f64::NAN, 2.0];
    assert_eq!(
        compare(&nan, &[&[f64::NAN, 2.0]], bound).unwrap().ratio,
        0.0
    );
    // A difference against a bound of 0 is past it, no difference is not.
    assert!(compare(&[0.0], &[&[1e-300]], |_| 0.0).unwrap().ratio > 1.0);
    assert_eq!(compare(&[0.0], &[&[0.0]], |_| 0.0).unwrap().ratio, 0.0);
}

/// The wasm build meshes the lobule itself within the mesher's bounds, the same mesh twice.
#[test]
fn wasm_generated_lobule_is_valid() {
    let a = Artifacts::load();
    let inputs = json!({
        "scene": read_json(&lobules().join("scene.json")),
        "study": diffusion_study(),
    });
    let first = a.run_wasm(&inputs, None).unwrap();
    let q = &first.quality;
    eprintln!(
        "wasm lobule (rings 0): {q}; create {:.2} s",
        first.create_seconds
    );
    assert!(q["min_angle_deg"].as_f64().unwrap() >= 20.0, "{q}");
    assert!(q["min_sicn"].as_f64().unwrap() >= 0.4, "{q}");
    let ratio = q["edge_ratio"].as_array().unwrap();
    assert!(
        ratio[0].as_f64().unwrap() >= 0.4 && ratio[1].as_f64().unwrap() <= 2.0,
        "{q}"
    );
    let tags: Vec<&str> = first.mesh.tags.keys().map(String::as_str).collect();
    assert_eq!(tags, ["central_wall", "field_cut", "portal_wall", "tissue"]);
    assert!(
        first.mesh.tags.values().all(|t| !t.is_empty()),
        "every tag has entities"
    );
    assert!(
        first.log.starts_with("mesh: "),
        "the quality line is logged: {}",
        first.log
    );
    assert_eq!(first.stdout, "", "slidesim.wasm prints nothing");

    let second = a.run_wasm(&inputs, None).unwrap();
    assert_eq!(first.quality, second.quality);
    assert_eq!(bits(&first.mesh.vertices), bits(&second.mesh.vertices));
    assert_eq!(first.mesh.triangles, second.mesh.triangles);
    assert_eq!(first.mesh.element, second.mesh.element);
    assert_eq!(first.mesh.tags, second.mesh.tags);
    for (x, y) in first.outputs.iter().zip(&second.outputs) {
        assert_eq!(bits(&x.fields["S"]), bits(&y.fields["S"]));
    }
}

/// The engine path needs native code: the browser build refuses it, naming the path it runs.
#[test]
fn engine_solver_is_refused() {
    let a = Artifacts::load();
    let mut study = read_json(&lobules().join("spt_1h.study.json"));
    study["cells"]["solver"] = json!("engine");
    let inputs = json!({"scene": read_json(&lobules().join("scene.json")), "study": study});
    let e = a.run_wasm(&inputs, None).unwrap_err();
    assert!(
        format!("{e:#}").contains(
            r#"cells.solver "engine" needs native code; the browser build runs "batched""#
        ),
        "{e:#}"
    );
}

/// The browser build reads no files: a gmsh scene is refused, naming its path.
#[test]
fn file_scene_is_refused() {
    let a = Artifacts::load();
    let scene = json!({
        "version": "scene/1",
        "dimension": 2,
        "units": {"length": "um"},
        "mesh": {"format": "gmsh", "path": "lobule_toy.msh"}
    });
    let inputs = json!({"scene": scene, "study": diffusion_study()});
    let e = a.run_wasm(&inputs, None).unwrap_err();
    let message = format!("{e:#}");
    eprintln!("{message}");
    assert!(message.contains("lobule_toy.msh"), "{message}");
}

/// A run which needs more memory than the cap fails with an error naming the cap, and the host
/// lives on.
#[test]
fn memory_cap_is_an_error() {
    let a = Artifacts::load();
    let inputs = json!({
        "scene": read_json(&lobules().join("scene.json")),
        "study": diffusion_study(),
    });
    // Enough to instantiate slidesim, not to mesh and run.
    let pages = 600;
    let e = a.run_wasm(&inputs, Some(pages)).unwrap_err();
    let message = format!("{e:#}");
    eprintln!("{message}");
    assert!(message.contains("maximum of 600 wasm pages"), "{message}");
    // The same host process runs the study without the cap.
    a.run_wasm(&inputs, None).unwrap();
}

/// The wall time of the mesher in wasm for 0 and 1 rings of lobules (measured for the report,
/// not checked): the time of `slidesim_create` of a cheap study.
#[test]
#[ignore]
fn mesher_wall_times() {
    let a = Artifacts::load();
    for scene in ["scene.json", "ring1.scene.json"] {
        let inputs =
            json!({"scene": read_json(&lobules().join(scene)), "study": diffusion_study()});
        let out = a.run_wasm(&inputs, None).unwrap();
        eprintln!(
            "{scene}: create {:.2} s, {}",
            out.create_seconds,
            out.log.trim_end()
        );
    }
}
