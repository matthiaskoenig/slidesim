//! A 3D lobule in the browser build: `slidesim.wasm` in wasmtime ([`slidesim_host::run`]) meshes
//! and runs a 3D scene as the native build does. The artifacts are those of
//! `scripts/wasm/build.sh`, as for `agreement.rs`.

mod common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use common::{Artifacts, read_json, root};
use serde_json::{Value, json};
use slidesim_host::{Outputs, PAGE, mmg_memory_limit};
use zarrs::array::Array;
use zarrs::filesystem::FilesystemStore;
use zarrs::group::Group;

/// The 3D lobule scenes and studies.
fn lobules3d() -> PathBuf {
    root().join("testdata/studies/lobules3d")
}

/// The cap of the browser's memory: 2 GiB (`CreateOptions.memory` of the JavaScript API).
const CAP_BYTES: u64 = 2 << 30;

/// The arrays of a native `result.zarr` the comparison reads.
struct Store {
    meta: Value,
    time: Vec<f64>,
    vertices: Vec<f64>,
    cells: Vec<u32>,
    element: Vec<u64>,
    /// Per field, `[T, V]`.
    fields: BTreeMap<String, Vec<f64>>,
}

fn read_store(path: &Path) -> Store {
    let storage = Arc::new(FilesystemStore::new(path).unwrap());
    let meta = Value::Object(
        Group::open(storage.clone(), "/")
            .unwrap()
            .attributes()
            .clone(),
    );
    fn all<T: zarrs::array::ElementOwned>(storage: &Arc<FilesystemStore>, path: &str) -> Vec<T> {
        let array = Array::open(storage.clone(), path).unwrap();
        array.retrieve_array_subset(&array.subset_all()).unwrap()
    }
    let fields = (meta["fields"].as_array().unwrap().iter())
        .map(|f| {
            let id = f["id"].as_str().unwrap().to_string();
            let values = all(&storage, &format!("/fields/{id}"));
            (id, values)
        })
        .collect();
    Store {
        time: all(&storage, "/time"),
        vertices: all(&storage, "/mesh/vertices"),
        cells: all(&storage, "/mesh/cells"),
        element: all(&storage, "/mesh/element"),
        fields,
        meta,
    }
}

/// The largest `|wasm - native|` of the field `id` over every output time against `1e-5` of the
/// field's largest magnitude (the tolerance of `agreement.rs`): the ratio, which passes at most 1.
fn field_ratio(id: &str, native: &[f64], wasm: &Outputs) -> f64 {
    let max = native.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    assert!(max > 0.0, "field {id}: all zero");
    let t = wasm.outputs.len();
    let n = native.len() / t;
    let mut worst = 0.0_f64;
    for (k, output) in wasm.outputs.iter().enumerate() {
        let row = &output.fields[id];
        assert_eq!(row.len(), n, "field {id}: row {k}");
        for (w, v) in row.iter().zip(&native[k * n..(k + 1) * n]) {
            assert!(
                w.is_finite() && v.is_finite(),
                "field {id}: {w} against {v}"
            );
            worst = worst.max((w - v).abs() / (1e-5 * max));
        }
    }
    eprintln!("field {id}: max |wasm - native| / (1e-5 max) {worst:.3e}, maximum {max:.6e}");
    worst
}

/// The tiny 3D study (the tracer with its flow on the small lobule) in the browser build: once on
/// the native mesh, its fields within the tolerance of `agreement.rs` of the native run (one
/// process), the mesh arrays and the times bitwise; and once meshed by the browser build itself
/// (Mmg's `mmg3d` and its level-set mode in wasm): the native mesh bitwise, its quality, its run
/// as close.
#[test]
fn lobule_3d_runs_in_the_browser_build() {
    let a = Artifacts::load();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("lobule_3d_runs_in_the_browser_build");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (scene, study) = (
        lobules3d().join("small.scene.json"),
        lobules3d().join("small.study.json"),
    );
    a.native(&[
        Path::new("mesh"),
        &scene,
        Path::new("--out"),
        &dir.join("mesh"),
    ]);
    a.native(&[
        Path::new("run"),
        &study,
        Path::new("--out"),
        &dir.join("native"),
    ]);
    let native = read_store(&dir.join("native/result.zarr"));

    let inputs = json!({
        "scene": read_json(&scene),
        "study": read_json(&study),
        "mesh": read_json(&dir.join("mesh/mesh.json")),
    });
    let wasm = a.run_wasm(&inputs, None).unwrap();
    assert_eq!(wasm.stdout, "", "slidesim.wasm prints nothing");
    for key in [
        "version",
        "dimension",
        "times",
        "fields",
        "tags",
        "refinements",
    ] {
        assert_eq!(wasm.meta[key], native.meta[key], "meta.{key}");
    }
    assert_eq!(wasm.meta["dimension"], json!(3));
    assert_eq!(wasm.meta["complete"], json!(true));
    assert_eq!(wasm.mesh.dimension, 3);
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&wasm.time), bits(&native.time), "time");
    assert_eq!(
        bits(&wasm.mesh.vertices),
        bits(&native.vertices),
        "mesh/vertices"
    );
    assert_eq!(wasm.mesh.cells, native.cells, "mesh/cells");
    assert_eq!(wasm.mesh.element, native.element, "mesh/element");
    assert_eq!(wasm.outputs.len(), native.time.len());
    for (id, values) in &native.fields {
        let ratio = field_ratio(id, values, &wasm);
        assert!(ratio <= 1.0, "field {id}: {ratio}");
    }

    // Meshed in wasm (no mesh in the inputs): Mmg's mmg3d and its level-set mode give the native
    // mesh, bit for bit, of the same quality, and the same run.
    let inputs = json!({"scene": read_json(&scene), "study": read_json(&study)});
    let own = a.run_wasm(&inputs, None).unwrap();
    eprintln!(
        "wasm-meshed small lobule: {} tetrahedra, create {:.2} s",
        own.mesh.cells.len() / 4,
        own.create_seconds
    );
    assert_eq!(own.quality, read_json(&dir.join("mesh/quality.json")));
    assert!(
        own.log.contains("mesh: "),
        "the quality line is logged: {}",
        own.log
    );
    assert_eq!(
        bits(&own.mesh.vertices),
        bits(&native.vertices),
        "mesh/vertices"
    );
    assert_eq!(own.mesh.cells, native.cells, "mesh/cells");
    assert_eq!(own.mesh.tags, wasm.mesh.tags);
    assert_eq!(own.mesh.facets, wasm.mesh.facets);
    for (id, values) in &native.fields {
        let ratio = field_ratio(id, values, &own);
        assert!(ratio <= 1.0, "field {id}: {ratio}");
    }
}

/// The study of the live demo (`demoStudy` of `viewer/src/live/study.ts`): its
/// `viewer/src/live/demo.study.json`, which the page runs, to `end` (s) with the outputs
/// `outputs`.
fn demo_study(end: f64, outputs: &[f64]) -> Value {
    let mut study = read_json(&root().join("viewer/src/live/demo.study.json"));
    study["time"]["end"] = json!(end);
    study["time"]["outputs"] = json!(outputs);
    study
}

/// The MiB of `bytes`.
fn mib(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1 << 20)
}

/// The slab of the live demo (`slab_h75.scene.json`, one lobule 75 um high) meshed in wasm, at
/// most 10^5 tetrahedra (32,035, as natively), with the demo's study (S, P and the SPT cells)
/// within the 2 GiB the browser build is held to: the peak (a wasm memory never shrinks: its
/// size at the end), printed. To its second output time: the mesh, the flow, the setup and the
/// first split steps, after which the memory hardly grows. The slab of part A
/// (`slab.scene.json`, 150 um, 63,974 tetrahedra) meshes alike in wasm, but its run takes about
/// 3.6 GiB (two fields at about 24 kB per tetrahedron each, the memory of the solver natively
/// too): the demo's slab is half as high.
#[test]
fn slab_fits_the_browser() {
    let a = Artifacts::load();
    let dir = lobules3d();
    let inputs = json!({
        "scene": read_json(&dir.join("slab_h75.scene.json")),
        "study": demo_study(60.0, &[0.0, 60.0]),
    });
    let out = a.run_wasm(&inputs, Some(CAP_BYTES / PAGE)).unwrap();
    let tets = out.mesh.cells.len() / 4;
    eprintln!(
        "slab_h75: {tets} tetrahedra, {} vertices, {} cells, create {:.1} s, peak memory {} \
         bytes ({:.0} MiB) of the cap {CAP_BYTES}",
        out.mesh.vertices.len() / 3,
        out.cell_elements.len(),
        out.create_seconds,
        out.memory_bytes,
        mib(out.memory_bytes)
    );
    assert_eq!(out.mesh.dimension, 3);
    assert_eq!(tets, 32_035, "the tetrahedra of the native mesh");
    assert!(tets <= 100_000);
    assert!(out.memory_bytes < CAP_BYTES, "{} bytes", out.memory_bytes);
    assert_eq!(out.meta["complete"], json!(true));

    // Part A's slab, meshed in wasm with a study of one field which does not step.
    let mut study = read_json(&dir.join("perfusion_one.study.json"));
    study["time"] = json!({"end": 0.5, "dt": 0.5, "adaptive": false, "outputs": [0.5]});
    let inputs = json!({"scene": read_json(&dir.join("slab.scene.json")), "study": study});
    let out = a.run_wasm(&inputs, Some(CAP_BYTES / PAGE)).unwrap();
    eprintln!(
        "slab: {} tetrahedra, create {:.1} s, {:.0} MiB",
        out.mesh.cells.len() / 4,
        out.create_seconds,
        mib(out.memory_bytes)
    );
    assert_eq!(out.mesh.cells.len() / 4, 63_974, "the tetrahedra of part A");
}

/// Mmg, the remesher of the mesher, allows itself the whole address space of wasm32 (4 GiB less
/// a byte), not half of it as of the physical memory natively: the memory the host allows is the
/// limit which holds (`scripts/deps/patches/mmg-0001-memory-size-on-wasm.patch`).
#[test]
fn mmg_allows_itself_the_address_space() {
    let a = Artifacts::load();
    let limit = mmg_memory_limit(&a.probe_wasm, &a.spt_kernel(), &a.mathlib).unwrap();
    assert_eq!(limit, u64::from(u32::MAX), "4 GiB less a byte");
}

/// Past the 2 GiB of the browser build, part A's slab (150 um, 63,974 tetrahedra) with the demo's
/// study fails with an error naming the cap, and what failed: an allocation of Rust's in the
/// setup (a trap, slidesim's stderr), not a hang. Under a cap of 160 MiB the mesher fails
/// first, in Mmg's own allocation (C's calloc, which Mmg reports as an error of slidesim): named
/// as well, and quickly (the mesh's first steps).
#[test]
fn slab_past_the_cap_names_it() {
    let a = Artifacts::load();
    let inputs = json!({
        "scene": read_json(&lobules3d().join("slab.scene.json")),
        "study": demo_study(60.0, &[0.0, 60.0]),
    });
    let e = format!(
        "{:#}",
        a.run_wasm(&inputs, Some(CAP_BYTES / PAGE)).unwrap_err()
    );
    eprintln!("2 GiB: {e}");
    assert!(
        e.contains("needs more memory than its maximum of 32768 wasm pages (2048 MiB)"),
        "{e}"
    );
    assert!(e.contains("memory allocation of"), "{e}");
    let e = format!(
        "{:#}",
        a.run_wasm(&inputs, Some((160 << 20) / PAGE)).unwrap_err()
    );
    eprintln!("160 MiB: {e}");
    assert!(
        e.contains("needs more memory than its maximum of 2560 wasm pages (160 MiB)"),
        "{e}"
    );
    assert!(e.contains("cannot mesh the lobules: Mmg failed"), "{e}");
}
