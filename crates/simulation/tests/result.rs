//! Tests of `result/4`, the store `result.zarr` of a run ([`ResultWriter`], [`read_result`]): the
//! mesh is the canonical mesh (triangles or tetrahedra, the tags of the cells and of the facets),
//! every field and cell value at every output time is the value the simulation had, bitwise,
//! with its extent, the steady flow is there, each output time is a chunk of its own, the root
//! attributes are a valid `ResultMeta`, a run on 2 or 3 processes writes the same store, and an
//! unfinished run is marked as such. nextest runs each test in its own process, so every test
//! initializes PETSc once; `result_is_partition_independent` runs itself again under `mpiexec`.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use contracts::{MeshSource, RESULT_VERSION, RasterOptions, ResultMeta, ResultOptions};
use mesh::CanonicalMesh;
use petsc::Petsc;
use simulation::raster::Raster;
use simulation::{
    Inputs, OnEveryProcess, RESULT_STORE, ResultData, ResultWriter, Simulation, Threads, extent,
    read_result,
};
use zarrs::array::{Array, ArrayBuilder, data_type};
use zarrs::filesystem::FilesystemStore;

/// The output times of the shortened `cells_toy/spt` study.
const TIMES: [f64; 4] = [0.0, 60.0, 120.0, 240.0];

/// Set in the runs of [`result_is_partition_independent`] under `mpiexec`: the directory of the
/// store of one process.
const REFERENCE: &str = "VOXSTRATA_TEST_RESULT_REFERENCE";

fn studies(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/studies")
        .join(path)
}

/// The study file of the tests.
fn spt() -> PathBuf {
    studies("cells_toy/spt.study.json")
}

/// The threads of the runs of the tests: one, the tests run beside each other.
fn one_thread(petsc: &Petsc) -> Threads {
    Threads::from_options(Some(1), None, &petsc.comm()).unwrap()
}

/// Sets the cache of the compiled cell models to the target directory, not the user's cache.
/// First in each test, before PETSc starts threads or anything reads the environment.
fn c_cache() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("sbmlsim-c-cache");
    // SAFETY: nextest runs each test in its own process; this is the first thing it does.
    unsafe { std::env::set_var("SBMLSIM_C_CACHE", dir) };
}

/// An empty directory for the files of the test `name` (made by process 0, which writes the
/// store; the others wait for it at the first collective call).
fn scratch(name: &str, petsc: Option<&Petsc>) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("result")
        .join(name);
    if petsc.is_none_or(|p| p.comm().rank() == 0) {
        if dir.exists() {
            std::fs::remove_dir_all(&dir).unwrap();
        }
        std::fs::create_dir_all(&dir).unwrap();
    }
    dir
}

/// `cells_toy/spt` shortened to the output times [`TIMES`]; with `tight`, the linear solves to
/// 1e-12 and the cells to 1e-14 (rtol; atol 1e-16), the settings of an agreement across
/// processes to 1e-10. The cells decide it: at a cell rtol of 1e-12 the cells' substrate
/// `S_ext` of 2 and 3 processes differs from one process by 9e-11 (cells whose step control
/// decides otherwise on inputs which differ in the last digits), at 1e-14 by 1e-12; the linear
/// tolerance changes nothing there (1e-14 as 1e-12).
fn inputs(tight: bool) -> Inputs {
    let mut inputs = Inputs::load(&spt()).unwrap();
    inputs.study.time.outputs = TIMES.to_vec();
    inputs.study.time.end = 240.0;
    if tight {
        inputs.study.solver.linear_rtol = 1e-12;
        let cells = inputs.study.cells.as_mut().unwrap();
        cells.rtol = 1e-14;
        cells.atol = 1e-16;
        // The partition independence includes the raster.
        inputs.study.result = raster_options(3.0, 2);
    }
    inputs
}

/// The values the simulation has now, gathered on process 0 in the order of the store: each
/// field at the canonical vertices, the element ids of the cells and the column of each cell
/// value. `None` on the other processes.
type Gathered = (Vec<Vec<f64>>, Vec<u64>, Vec<Vec<f64>>);

fn gathered(simulation: &Simulation) -> Option<Gathered> {
    let mesh = simulation.mesh();
    let mut fields = Vec::new();
    for field in 0..simulation.field_ids().len() {
        let values = simulation.field_values(field).unwrap();
        fields.push(mesh.gather_vertex_values(&values).unwrap());
    }
    let width = simulation.cell_value_names().len();
    let (ids, table) = simulation.cell_values().expect("a study with cells");
    let rows = mesh.gather_element_values(ids, &table, width).unwrap();
    let fields: Option<Vec<Vec<f64>>> = fields.into_iter().collect();
    let (ids, table) = rows?;
    let columns = (0..width)
        .map(|k| table.iter().skip(k).step_by(width).copied().collect())
        .collect();
    Some((fields?, ids, columns))
}

/// Runs `inputs` and writes its store into `out`, stopping after `outputs` output times; the
/// canonical mesh and the values of each output time written, gathered on process 0.
fn run(
    petsc: &Petsc,
    inputs: Inputs,
    out: &Path,
    outputs: usize,
) -> (Option<CanonicalMesh>, Vec<Option<Gathered>>) {
    let mut simulation = Simulation::new(
        petsc,
        inputs,
        one_thread(petsc),
        Instant::now(),
        &mut |_| {},
    )
    .unwrap();
    let mut writer = ResultWriter::create(out, &simulation, &spt()).unwrap();
    let canonical = simulation.mesh().canonical().unwrap();
    let mut values = Vec::new();
    while let Some(index) = simulation.next_output().unwrap() {
        if index == outputs {
            break;
        }
        writer.write(&simulation, index).unwrap();
        values.push(gathered(&simulation));
    }
    (canonical, values)
}

/// Whether `a` and `b` are the same numbers, bitwise.
fn bitwise(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The row `t` of a `[T, n]` array, row by row.
fn row(values: &[f64], t: usize, n: usize) -> &[f64] {
    &values[t * n..(t + 1) * n]
}

/// The store of a finished run holds the canonical mesh, the output times and every field and
/// cell value at every output time, bitwise as the simulation had them; its root attributes
/// name the study and the scene by their file names.
#[test]
fn result_round_trip() {
    c_cache();
    let petsc = Petsc::init(&[]).unwrap();
    let out = scratch("result_round_trip", None);
    let (canonical, values) = run(&petsc, inputs(false), &out, TIMES.len());
    let canonical = canonical.unwrap();
    let data = read_result(&out.join(RESULT_STORE)).unwrap();
    let meta = &data.meta;
    assert_eq!(meta.version, RESULT_VERSION);
    assert_eq!(meta.study, "spt.study.json");
    assert_eq!(meta.scene, "scene.json");
    assert_eq!(meta.refinements, 1);
    assert_eq!(meta.dimension, 2);
    assert_eq!(meta.times, TIMES);
    assert_eq!((meta.written, meta.complete), (TIMES.len(), true));
    let ids: Vec<&str> = meta.fields.iter().map(|f| f.id.as_str()).collect();
    assert_eq!(ids, ["S", "P"]);
    assert!(meta.fields.iter().all(|f| f.units == "mM"));
    assert!(meta.cell_values.iter().any(|v| v == "protein"));
    assert!(meta.raster.is_none());
    let tags: Vec<(&str, u32)> = meta.tags.iter().map(|t| (t.name.as_str(), t.dim)).collect();
    let expected: Vec<(&str, u32)> = canonical
        .tags
        .iter()
        .filter(|t| t.dim > 0)
        .map(|t| (t.name.as_str(), u32::from(t.dim)))
        .collect();
    assert_eq!(tags, expected);
    assert!(!tags.is_empty());
    // the contract's order: by name, whatever order the scene declares them in
    assert!(
        tags.windows(2).all(|w| w[0].0 < w[1].0),
        "tags not sorted by name: {tags:?}"
    );
    assert_eq!(data.time, TIMES);
    let mut canonical = canonical;
    canonical.tags.retain(|t| t.dim > 0);
    assert!(data.mesh == canonical, "the mesh is not the canonical mesh");
    let n = data.mesh.vertex_count();
    let c = data.cell_elements.len();
    for (t, gathered) in values.iter().enumerate() {
        let (fields, ids, columns) = gathered.as_ref().unwrap();
        for ((id, stored), field) in data.fields.iter().zip(fields) {
            assert!(bitwise(row(stored, t, n), field), "field {id} at {t}");
        }
        assert_eq!(&data.cell_elements, ids);
        for ((name, stored), column) in data.cells.iter().zip(columns) {
            assert!(
                bitwise(row(stored, t, c), column),
                "cell value {name} at {t}"
            );
        }
    }
    let names: Vec<&str> = data.cells.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, meta.cell_values);
    // The study has perfusion and no vessel trees.
    let flow = data.flow.expect("the flow");
    assert_eq!(flow.pressure.len(), n);
    assert_eq!(flow.velocity.len(), 2 * data.mesh.cell_count());
    assert!(
        flow.pressure
            .iter()
            .chain(&flow.velocity)
            .all(|x| x.is_finite())
    );
    assert_eq!(data.vessels, None);
}

/// The root attributes of the store are a valid `ResultMeta`: by the committed schema
/// `schemas/result-4.schema.json` and by `ResultMeta::check`, also before the first output.
#[test]
fn result_metadata_is_schema_valid() {
    c_cache();
    let petsc = Petsc::init(&[]).unwrap();
    let out = scratch("result_metadata_is_schema_valid", None);
    let schema = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../schemas/result-4.schema.json");
    let schema: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(schema).unwrap()).unwrap();
    let validator = jsonschema::validator_for(&schema).unwrap();
    let attributes = || {
        let text = std::fs::read_to_string(out.join(RESULT_STORE).join("zarr.json")).unwrap();
        let root: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(root["node_type"], "group");
        assert_eq!(root["zarr_format"], 3);
        root["attributes"].clone()
    };
    let mut simulation = Simulation::new(
        &petsc,
        inputs(false),
        one_thread(&petsc),
        Instant::now(),
        &mut |_| {},
    )
    .unwrap();
    let mut writer = ResultWriter::create(&out, &simulation, &spt()).unwrap();
    let mut written = 0;
    loop {
        let doc = attributes();
        assert!(validator.is_valid(&doc), "{doc}");
        let meta: ResultMeta = serde_json::from_value(doc).unwrap();
        meta.check().unwrap();
        assert_eq!(meta.written, written);
        let Some(index) = simulation.next_output().unwrap() else {
            break;
        };
        writer.write(&simulation, index).unwrap();
        written += 1;
    }
    assert!(read_result(&out.join(RESULT_STORE)).unwrap().meta.complete);
}

/// Each output time of a field and of a cell value is one chunk (`[1, V]` and `[1, C]`, zstd),
/// readable alone as soon as it is written: the later ones read as the fill value, NaN, until
/// they are written.
#[test]
fn one_output_time_reads_alone() {
    c_cache();
    let petsc = Petsc::init(&[]).unwrap();
    let out = scratch("one_output_time_reads_alone", None);
    let store = out.join(RESULT_STORE);
    let mut simulation = Simulation::new(
        &petsc,
        inputs(false),
        one_thread(&petsc),
        Instant::now(),
        &mut |_| {},
    )
    .unwrap();
    let mut writer = ResultWriter::create(&out, &simulation, &spt()).unwrap();
    let open = |path: &str| {
        let storage = Arc::new(FilesystemStore::new(&store).unwrap());
        Array::open(storage, path).unwrap()
    };
    let (v, c) = {
        let field = open("/fields/S");
        let cells = open("/cells/element");
        (field.shape()[1], cells.shape()[0])
    };
    assert!(v > 0 && c > 0);
    let t_all = TIMES.len() as u64;
    for path in ["/fields/S", "/fields/P", "/cells/protein"] {
        let array = open(path);
        let n = if path.starts_with("/fields") { v } else { c };
        assert_eq!(array.shape(), [t_all, n], "{path}");
        assert_eq!(array.chunk_grid_shape(), [t_all, 1], "{path}");
        let shape: Vec<u64> = array
            .chunk_shape(&[0, 0])
            .unwrap()
            .iter()
            .map(|s| s.get())
            .collect();
        assert_eq!(shape, [1, n], "{path}");
        let metadata = std::fs::read_to_string(store.join(&path[1..]).join("zarr.json")).unwrap();
        assert!(metadata.contains("\"zstd\""), "{path}: {metadata}");
    }
    while let Some(index) = simulation.next_output().unwrap() {
        writer.write(&simulation, index).unwrap();
        let (fields, _, columns) = gathered(&simulation).unwrap();
        let t = index as u64;
        for (path, expected) in [("/fields/S", &fields[0]), ("/fields/P", &fields[1])] {
            let chunk: Vec<f64> = open(path).retrieve_chunk(&[t, 0]).unwrap();
            assert!(bitwise(&chunk, expected), "{path} at {index}");
        }
        let names = simulation.cell_value_names();
        let k = names.iter().position(|n| n == "protein").unwrap();
        let chunk: Vec<f64> = open("/cells/protein").retrieve_chunk(&[t, 0]).unwrap();
        assert!(bitwise(&chunk, &columns[k]), "protein at {index}");
        if t + 1 < t_all {
            let later: Vec<f64> = open("/fields/S").retrieve_chunk(&[t + 1, 0]).unwrap();
            assert!(later.iter().all(|x| x.is_nan()), "fields/S at {}", t + 1);
        }
    }
}

/// A writer dropped after 2 of the 4 output times leaves a store marked unfinished: `written`
/// 2 and `complete` false, the 2 output times readable.
#[test]
fn unfinished_result_is_marked() {
    c_cache();
    let petsc = Petsc::init(&[]).unwrap();
    let out = scratch("unfinished_result_is_marked", None);
    let (_, values) = run(&petsc, inputs(false), &out, 2);
    assert_eq!(values.len(), 2);
    let data = read_result(&out.join(RESULT_STORE)).unwrap();
    assert_eq!((data.meta.written, data.meta.complete), (2, false));
    assert_eq!(data.meta.times, TIMES);
    let n = data.mesh.vertex_count();
    let (fields, _, _) = values[1].as_ref().unwrap();
    assert!(bitwise(row(&data.fields[0].1, 1, n), &fields[0]));
    assert!(row(&data.fields[0].1, 2, n).iter().all(|x| x.is_nan()));
    // The totals of the output times reached, NaN for the others.
    let amount = &data
        .totals
        .iter()
        .find(|t| t.name == "S.amount")
        .unwrap()
        .values;
    assert_eq!(amount.len(), TIMES.len());
    assert!(amount[..2].iter().all(|x| x.is_finite()), "{amount:?}");
    assert!(amount[2..].iter().all(|x| x.is_nan()), "{amount:?}");
}

/// The reader checks the shape of every array against the attributes: a tag of the cells of two
/// dimensions is refused, naming the array; a store of `result/1` is refused, saying what to do.
#[test]
fn reader_checks_the_shapes() {
    c_cache();
    let petsc = Petsc::init(&[]).unwrap();
    let out = scratch("reader_checks_the_shapes", None);
    run(&petsc, inputs(false), &out, 1);
    let store = out.join(RESULT_STORE);
    let meta = read_result(&store).unwrap().meta;
    let tag = meta
        .tags
        .iter()
        .find(|t| t.dim == 2)
        .expect("a tag of the cells");
    let path = format!("/mesh/tags/{}", tag.name);
    let storage = Arc::new(FilesystemStore::new(&store).unwrap());
    ArrayBuilder::new(vec![1, 1], vec![1, 1], data_type::uint32(), 0u32)
        .build(storage, &path)
        .unwrap()
        .store_metadata()
        .unwrap();
    let e = read_result(&store).unwrap_err();
    assert!(
        format!("{e:#}").contains(&format!("the array {path} has the shape [1, 1], not [_]")),
        "{e:#}"
    );
    // A store of result/1 (its attributes without `dimension`) is refused with what to do.
    let root = store.join("zarr.json");
    let mut doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&root).unwrap()).unwrap();
    doc["attributes"]["version"] = "result/1".into();
    doc["attributes"]
        .as_object_mut()
        .unwrap()
        .remove("dimension");
    std::fs::write(&root, doc.to_string()).unwrap();
    let e = read_result(&store).unwrap_err();
    assert!(
        format!("{e:#}").ends_with("result/1 is no longer read: rerun with this voxstrata"),
        "{e:#}"
    );
}

/// A failure of process 0 to write an output time is an error of every process, the same, with
/// `OnEveryProcess`: on 2 processes (and on one).
#[test]
fn write_failure_of_process_0_is_on_every_process() {
    c_cache();
    test_support::parallel(2, &["write_failure_of_process_0_is_on_every_process"]);
    let petsc = Petsc::init(&[]).unwrap();
    let ranks = petsc.comm().size();
    let out = scratch(
        &format!("write_failure_of_process_0_is_on_every_process-{ranks}"),
        Some(&petsc),
    );
    let mut simulation = Simulation::new(
        &petsc,
        inputs(false),
        one_thread(&petsc),
        Instant::now(),
        &mut |_| {},
    )
    .unwrap();
    let mut writer = ResultWriter::create(&out, &simulation, &spt()).unwrap();
    // The attributes are written to this file and renamed: a directory there fails the write.
    if petsc.comm().rank() == 0 {
        std::fs::create_dir(out.join(RESULT_STORE).join(".zarr.json.partial")).unwrap();
    }
    assert_eq!(simulation.next_output().unwrap(), Some(0));
    let e = writer.write(&simulation, 0).unwrap_err();
    assert!(e.downcast_ref::<OnEveryProcess>().is_some(), "{e:#}");
    let message = format!("{e:#}");
    assert!(
        message.starts_with("cannot write result.zarr: cannot write ")
            && message.contains(".zarr.json.partial"),
        "{message}"
    );
}

/// The writer refuses an output time the simulation is not at, and an output time out of turn.
#[test]
fn writer_follows_the_simulation() {
    c_cache();
    let petsc = Petsc::init(&[]).unwrap();
    let out = scratch("writer_follows_the_simulation", None);
    let mut simulation = Simulation::new(
        &petsc,
        inputs(false),
        one_thread(&petsc),
        Instant::now(),
        &mut |_| {},
    )
    .unwrap();
    let mut writer = ResultWriter::create(&out, &simulation, &spt()).unwrap();
    assert_eq!(simulation.next_output().unwrap(), Some(0));
    let e = writer.write(&simulation, 1).unwrap_err();
    assert!(format!("{e:#}").contains("output time 1"), "{e:#}");
    assert!(e.downcast_ref::<OnEveryProcess>().is_some(), "{e:#}");
    writer.write(&simulation, 0).unwrap();
    let e = writer.write(&simulation, 0).unwrap_err();
    assert!(format!("{e:#}").contains("output time 0"), "{e:#}");
    assert_eq!(simulation.next_output().unwrap(), Some(1));
    writer.write(&simulation, 1).unwrap();
}

/// A run which writes its store has the same results as one which does not: the summary and
/// the fields at the last output time, bitwise.
#[test]
fn writing_does_not_change_the_run() {
    c_cache();
    let petsc = Petsc::init(&[]).unwrap();
    let out = scratch("writing_does_not_change_the_run", None);
    let mut plain = Simulation::new(
        &petsc,
        inputs(false),
        one_thread(&petsc),
        Instant::now(),
        &mut |_| {},
    )
    .unwrap();
    while plain.next_output().unwrap().is_some() {}
    let without: Vec<Vec<f64>> = (0..2).map(|f| plain.field_values(f).unwrap()).collect();
    let mut summary = serde_json::to_value(plain.summary()).unwrap();
    drop(plain);
    let mut simulation = Simulation::new(
        &petsc,
        inputs(false),
        one_thread(&petsc),
        Instant::now(),
        &mut |_| {},
    )
    .unwrap();
    let mut writer = ResultWriter::create(&out, &simulation, &spt()).unwrap();
    while let Some(index) = simulation.next_output().unwrap() {
        writer.write(&simulation, index).unwrap();
    }
    let with: Vec<Vec<f64>> = (0..2)
        .map(|f| simulation.field_values(f).unwrap())
        .collect();
    let mut written = serde_json::to_value(simulation.summary()).unwrap();
    for s in [&mut summary, &mut written] {
        let s = s.as_object_mut().unwrap();
        s.remove("phases");
        s["cells"].as_object_mut().unwrap().remove("seconds");
    }
    assert_eq!(summary, written);
    for (a, b) in without.iter().zip(&with) {
        assert!(bitwise(a, b));
    }
}

/// The store of a run on 2 and 3 processes is that of one process: the mesh arrays and the
/// cell element ids bitwise, the fields and the cell values within 1e-10 relative to the
/// largest value (at the tight settings of [`inputs`]).
#[test]
fn result_is_partition_independent() {
    c_cache();
    match std::env::var(REFERENCE) {
        Err(_) => {
            let dir = scratch("result_is_partition_independent", None);
            {
                let petsc = Petsc::init(&[]).unwrap();
                run(&petsc, inputs(true), &dir.join("1"), TIMES.len());
                // MPI is finalized before mpiexec starts.
            }
            for ranks in [2, 3] {
                test_support::parallel_with_env(
                    ranks,
                    &["result_is_partition_independent"],
                    &[(REFERENCE, dir.to_str().unwrap())],
                );
            }
        }
        Ok(dir) => {
            let petsc = Petsc::init(&[]).unwrap();
            let ranks = petsc.comm().size();
            let out = Path::new(&dir).join(ranks.to_string());
            run(&petsc, inputs(true), &out, TIMES.len());
            if petsc.comm().rank() == 0 {
                let one = read_result(&Path::new(&dir).join("1").join(RESULT_STORE)).unwrap();
                let many = read_result(&out.join(RESULT_STORE)).unwrap();
                compare(&one, &many, ranks);
            }
        }
    }
}

/// [`result_is_partition_independent`]: `many` of `ranks` processes against `one`.
fn compare(one: &ResultData, many: &ResultData, ranks: usize) {
    assert_eq!(one.meta, many.meta);
    assert_eq!(one.time, many.time);
    assert!(one.mesh == many.mesh, "the mesh of {ranks} processes");
    assert_eq!(one.cell_elements, many.cell_elements);
    let relative = |a: &[f64], b: &[f64]| {
        assert_eq!(a.len(), b.len());
        let scale = a.iter().chain(b).fold(0.0_f64, |m, x| m.max(x.abs()));
        let largest = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max);
        if scale > 0.0 {
            largest / scale
        } else {
            largest
        }
    };
    let mut differences = Vec::new();
    for ((id, a), (_, b)) in one.fields.iter().zip(&many.fields) {
        let d = relative(a, b);
        assert!(d < 1e-10, "field {id} on {ranks} processes: {d:e}");
        differences.push(format!("{id} {d:.1e}"));
    }
    for ((name, a), (_, b)) in one.cells.iter().zip(&many.cells) {
        let d = relative(a, b);
        assert!(d < 1e-10, "cell value {name} on {ranks} processes: {d:e}");
        differences.push(format!("{name} {d:.1e}"));
    }
    let (x, y) = (&one.extents, &many.extents);
    for ((name, a), (_, b)) in x
        .fields
        .iter()
        .chain(&x.cells)
        .zip(y.fields.iter().chain(&y.cells))
    {
        let d = relative(a, b);
        assert!(d < 1e-10, "extent of {name} on {ranks} processes: {d:e}");
    }
    let (a, b) = (one.flow.as_ref().unwrap(), many.flow.as_ref().unwrap());
    for (name, a, b) in [
        ("flow/pressure", &a.pressure, &b.pressure),
        ("flow/velocity", &a.velocity, &b.velocity),
    ] {
        let d = relative(a, b);
        assert!(d < 1e-10, "{name} on {ranks} processes: {d:e}");
        differences.push(format!("{name} {d:.1e}"));
    }
    assert_eq!(one.rasters.len(), one.fields.len());
    for ((id, a), (_, b)) in one.rasters.iter().zip(&many.rasters) {
        for (k, (a, b)) in a.iter().zip(b).enumerate() {
            assert_eq!(a.len(), b.len());
            let same = a.iter().zip(b).all(|(x, y)| {
                (x.is_nan() && y.is_nan()) || (x - y).abs() <= 1e-6 * x.abs().max(1e-3)
            });
            assert!(same, "raster of {id} level {k} on {ranks} processes");
        }
    }
    eprintln!(
        "result on {ranks} processes against 1, relative differences: {}",
        differences.join(", ")
    );
}

/// An L shaped mesh of three squares of side 2 um ([0, 2] x [0, 2], [2, 4] x [0, 2] and
/// [0, 2] x [2, 4]; the square [2, 4] x [2, 4] is missing), each split into two triangles,
/// counterclockwise.
fn l_mesh() -> CanonicalMesh {
    let mut vertices: Vec<[f64; 2]> = Vec::new();
    let mut index = |x: f64, y: f64| {
        let k = vertices
            .iter()
            .position(|v| *v == [x, y])
            .unwrap_or_else(|| {
                vertices.push([x, y]);
                vertices.len() - 1
            });
        k as u32
    };
    let mut triangles = Vec::new();
    for (x, y) in [(0.0, 0.0), (2.0, 0.0), (0.0, 2.0)] {
        let a = index(x, y);
        let b = index(x + 2.0, y);
        let c = index(x + 2.0, y + 2.0);
        let d = index(x, y + 2.0);
        triangles.extend([a, b, c]);
        triangles.extend([a, c, d]);
    }
    CanonicalMesh {
        dimension: 2,
        vertices: vertices.concat(),
        element: vec![0; triangles.len() / 3],
        cells: triangles,
        tags: Vec::new(),
    }
}

/// `x + 2 y` at the vertices.
fn linear(mesh: &CanonicalMesh) -> Vec<f64> {
    (mesh.vertices.as_chunks::<2>().0.iter())
        .map(|v| v[0] + 2.0 * v[1])
        .collect()
}

/// A level 0 pixel of a linear field is the field at its centre (within f32 rounding), NaN
/// outside the mesh; row 0 is at the smallest y; the shapes follow the bounding box.
#[test]
fn raster_of_a_linear_field_is_exact() {
    let mesh = l_mesh();
    let raster = Raster::new(&mesh, 0.5, None, 3).unwrap();
    let meta = raster.meta();
    assert_eq!(
        (meta.um_per_px, meta.origin_um, meta.levels),
        (0.5, [0.0, 0.0], 3)
    );
    assert_eq!(meta.shapes, [[8, 8], [4, 4], [2, 2]]);
    let level0 = &raster.pyramid(&linear(&mesh))[0];
    let mut inside = 0;
    for r in 0..8 {
        for c in 0..8 {
            let (x, y) = ((c as f64 + 0.5) * 0.5, (r as f64 + 0.5) * 0.5);
            let v = level0[r * 8 + c];
            if x > 2.0 && y > 2.0 {
                assert!(v.is_nan(), "({r}, {c}) is outside: {v}");
            } else {
                inside += 1;
                assert!(
                    (f64::from(v) - (x + 2.0 * y)).abs() < 1e-6,
                    "({r}, {c}): {v}"
                );
            }
        }
    }
    assert_eq!(inside, 48);
    // An extent that is no multiple of the pixel: ceil, and a pixel size beyond the mesh is one
    // pixel.
    assert_eq!(
        Raster::new(&mesh, 0.7, None, 1).unwrap().meta().shapes,
        [[6, 6]]
    );
    assert_eq!(
        Raster::new(&mesh, 100.0, None, 3).unwrap().meta().shapes,
        [[1, 1]; 3]
    );
    // The origin given: the pixels start there, pixel centres at origin + (c + 0.5) h.
    let shifted = Raster::new(&mesh, 0.5, Some([1.0, -1.0]), 1).unwrap();
    assert_eq!(shifted.meta().origin_um, [1.0, -1.0]);
    assert_eq!(shifted.meta().shapes, [[10, 6]]);
    let level0 = &shifted.pyramid(&linear(&mesh))[0];
    for r in 0..10 {
        for c in 0..6 {
            let (x, y) = (1.0 + (c as f64 + 0.5) * 0.5, -1.0 + (r as f64 + 0.5) * 0.5);
            let v = level0[r * 6 + c];
            if y < 0.0 || (x > 2.0 && y > 2.0) {
                assert!(v.is_nan(), "({r}, {c}): {v}");
            } else {
                assert!(
                    (f64::from(v) - (x + 2.0 * y)).abs() < 1e-6,
                    "({r}, {c}): {v}"
                );
            }
        }
    }
}

/// A pixel centre on the boundary of the mesh is inside (the outer edges and those of the
/// missing square), and so is one just outside an edge as the module documents it: barycentric
/// coordinates of at least -1e-9.
#[test]
fn pixel_centres_on_the_boundary_are_inside() {
    let mesh = l_mesh();
    // Centres at 0, 1, 2, 3 and 4 um along each axis.
    let raster = Raster::new(&mesh, 1.0, Some([-0.5, -0.5]), 1).unwrap();
    assert_eq!(raster.meta().shapes, [[5, 5]]);
    let level0 = &raster.pyramid(&linear(&mesh))[0];
    for r in 0..5 {
        for c in 0..5 {
            let (x, y) = (c as f64, r as f64);
            let v = level0[r * 5 + c];
            if x > 2.0 && y > 2.0 {
                assert!(v.is_nan(), "({x}, {y}) is outside: {v}");
            } else {
                assert!(
                    (f64::from(v) - (x + 2.0 * y)).abs() < 1e-6,
                    "({x}, {y}): {v}"
                );
            }
        }
    }
    // Pixels of 0.5 um, the last column's centres 1.5e-9 um right of the edge x = 4 of the
    // triangles of side 2 (barycentric -7.5e-10): inside up to y = 2, outside above.
    let x0 = -0.25 + 1.5e-9;
    let raster = Raster::new(&mesh, 0.5, Some([x0, -0.25]), 1).unwrap();
    assert_eq!(raster.meta().shapes, [[9, 9]]);
    let level0 = &raster.pyramid(&linear(&mesh))[0];
    for r in 0..9 {
        let (x, y) = (x0 + 8.5 * 0.5, r as f64 * 0.5);
        let v = level0[r * 9 + 8];
        if y > 2.0 {
            assert!(v.is_nan(), "({x}, {y}) is outside: {v}");
        } else {
            assert!(
                (f64::from(v) - (x + 2.0 * y)).abs() < 1e-6,
                "({x}, {y}): {v}"
            );
        }
    }
}

/// Level k + 1 is the mean of the valid pixels of 2 x 2 of level k (the edge blocks of an odd
/// shape the pixels they have, a block without a valid pixel is NaN).
#[test]
fn pyramid_levels_are_means() {
    let mesh = l_mesh();
    let raster = Raster::new(&mesh, 0.6, None, 4).unwrap();
    let shapes = raster.meta().shapes;
    assert_eq!(shapes, [[7, 7], [4, 4], [2, 2], [1, 1]]);
    let levels = raster.pyramid(&linear(&mesh));
    assert_eq!(levels.len(), 4);
    let mut nan_blocks = 0;
    let mut partial_blocks = 0;
    for k in 0..3 {
        let [rows, cols] = shapes[k].map(|n| n as usize);
        let [next_rows, next_cols] = shapes[k + 1].map(|n| n as usize);
        assert_eq!(levels[k].len(), rows * cols);
        assert_eq!(levels[k + 1].len(), next_rows * next_cols);
        for r in 0..next_rows {
            for c in 0..next_cols {
                let mut values = Vec::new();
                for (dr, dc) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let (rr, cc) = (2 * r + dr, 2 * c + dc);
                    if rr < rows && cc < cols && !levels[k][rr * cols + cc].is_nan() {
                        values.push(f64::from(levels[k][rr * cols + cc]));
                    }
                }
                let got = levels[k + 1][r * next_cols + c];
                if values.is_empty() {
                    nan_blocks += 1;
                    assert!(got.is_nan(), "level {} ({r}, {c}): {got}", k + 1);
                } else {
                    partial_blocks += usize::from(values.len() < 4);
                    let mean = values.iter().sum::<f64>() / values.len() as f64;
                    assert!(
                        (f64::from(got) - mean).abs() < 1e-6,
                        "level {} ({r}, {c}): {got} against {mean}",
                        k + 1
                    );
                }
            }
        }
    }
    assert!(nan_blocks > 0 && partial_blocks > 0);
}

fn raster_options(um_per_px: f64, levels: u32) -> Option<ResultOptions> {
    Some(ResultOptions {
        raster: Some(RasterOptions {
            um_per_px,
            origin_um: None,
            levels,
        }),
    })
}

/// A study without `result.raster` writes no `raster` group and no `raster` attribute.
#[test]
fn no_raster_without_the_option() {
    c_cache();
    let petsc = Petsc::init(&[]).unwrap();
    let out = scratch("no_raster_without_the_option", None);
    run(&petsc, inputs(false), &out, 2);
    let store = out.join(RESULT_STORE);
    assert!(!store.join("raster").exists());
    let data = read_result(&store).unwrap();
    assert!(data.meta.raster.is_none() && data.rasters.is_empty());
    let text = std::fs::read_to_string(store.join("zarr.json")).unwrap();
    assert!(!text.contains("raster"), "{text}");
}

/// With `result.raster` every field has its pyramid in the store, an output time a chunk of each
/// 256 x 256 block, written before `written` is raised; the arrays are those of
/// [`Raster::pyramid`] of the fields of the store, and the attributes validate.
#[test]
fn store_holds_the_raster_pyramid() {
    c_cache();
    let petsc = Petsc::init(&[]).unwrap();
    let out = scratch("store_holds_the_raster_pyramid", None);
    let mut inputs = inputs(false);
    inputs.study.result = raster_options(3.0, 3);
    run(&petsc, inputs, &out, 3);
    let store = out.join(RESULT_STORE);
    let data = read_result(&store).unwrap();
    let meta = data.meta.raster.clone().expect("raster attributes");
    assert_eq!(meta.um_per_px, 3.0);
    assert_eq!((meta.levels, meta.shapes.len()), (3, 3));
    let [rows, cols] = meta.shapes[0];
    assert!(
        rows > 256 || cols > 256 || rows * cols > 1000,
        "{rows} x {cols}"
    );
    let raster = Raster::new(&data.mesh, 3.0, None, 3).unwrap();
    assert_eq!(raster.meta(), meta);
    assert_eq!(data.rasters.len(), data.fields.len());
    let storage = Arc::new(FilesystemStore::new(&store).unwrap());
    for ((id, nodal), (rid, levels)) in data.fields.iter().zip(&data.rasters) {
        assert_eq!(id, rid);
        assert_eq!(levels.len(), 3);
        let v = data.mesh.vertex_count();
        for t in 0..data.meta.written {
            let expected = raster.pyramid(&nodal[t * v..(t + 1) * v]);
            for (k, level) in levels.iter().enumerate() {
                let [r, c] = meta.shapes[k].map(|n| n as usize);
                let got = &level[t * r * c..(t + 1) * r * c];
                assert!(
                    got.iter()
                        .zip(&expected[k])
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "field {id} level {k} time {t}"
                );
            }
        }
        let array = Array::open(storage.clone(), &format!("/raster/{id}/0")).unwrap();
        assert_eq!(array.shape(), [4, rows, cols]);
        assert_eq!(array.chunk_shape(&[0, 0, 0]).unwrap()[0].get(), 1);
        assert_eq!(
            array.chunk_grid_shape(),
            [4, rows.div_ceil(256), cols.div_ceil(256)]
        );
    }
    // The time not reached is NaN everywhere, the others have values inside the mesh.
    let first = &data.rasters[0].1[0];
    let [r, c] = meta.shapes[0].map(|n| n as usize);
    assert!(first[..r * c].iter().any(|v| v.is_finite()));
    assert!(first[3 * r * c..].iter().all(|v| v.is_nan()));
}

/// A raster whose level 0 would have more than 2^28 pixels is refused by name of the option,
/// before anything is written to the store.
#[test]
fn huge_raster_is_refused() {
    c_cache();
    let petsc = Petsc::init(&[]).unwrap();
    let out = scratch("huge_raster_is_refused", None);
    let mut inputs = inputs(false);
    inputs.study.result = raster_options(1e-3, 1);
    let simulation = Simulation::new(
        &petsc,
        inputs,
        one_thread(&petsc),
        Instant::now(),
        &mut |_| {},
    )
    .unwrap();
    let e = ResultWriter::create(&out, &simulation, &spt())
        .err()
        .expect("refused");
    assert!(
        format!("{e:#}").contains("result.raster.um_per_px"),
        "{e:#}"
    );
}

/// The shape of the array `path` of the store `store`, and that of its chunk at the origin.
fn shapes(store: &Path, path: &str) -> (Vec<u64>, Vec<u64>) {
    let storage = Arc::new(FilesystemStore::new(store).unwrap());
    let array = Array::open(storage, path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let origin = vec![0; array.shape().len()];
    let chunk = (array.chunk_shape(&origin).unwrap().iter())
        .map(|s| s.get())
        .collect();
    (array.shape().to_vec(), chunk)
}

/// The store of a 2D run holds the triangles as `mesh/cells` `[N, 3]` beside `mesh/vertices`
/// `[V, 2]`, each tag of the triangles as `mesh/tags/<name>` `[k]` and each tag of the edges as
/// `mesh/facets/<name>` `[k, 2]` (each edge its vertex indices ascending, the edges ascending),
/// and the extents of every field and cell value `[T, 2]`, one chunk `[T, 2]` of all the output
/// times.
#[test]
fn two_d_store_has_cells_and_facets() {
    c_cache();
    let petsc = Petsc::init(&[]).unwrap();
    let out = scratch("two_d_store_has_cells_and_facets", None);
    run(&petsc, inputs(false), &out, 1);
    let store = out.join(RESULT_STORE);
    let data = read_result(&store).unwrap();
    assert_eq!(data.meta.dimension, 2);
    let (v, n) = (
        data.mesh.vertex_count() as u64,
        data.mesh.cell_count() as u64,
    );
    assert!(v > 0 && n > 0);
    assert_eq!(shapes(&store, "/mesh/vertices").0, [v, 2]);
    assert_eq!(shapes(&store, "/mesh/cells").0, [n, 3]);
    assert_eq!(shapes(&store, "/mesh/element").0, [n]);
    assert!(!store.join("mesh/triangles").exists());
    let mut facets = 0;
    for (tag, stored) in data.meta.tags.iter().zip(&data.mesh.tags) {
        assert_eq!(tag.name, stored.name);
        let (cells, facet) = (store.join("mesh/tags"), store.join("mesh/facets"));
        if tag.dim == 2 {
            let k = stored.cells.len() as u64;
            assert_eq!(shapes(&store, &format!("/mesh/tags/{}", tag.name)).0, [k]);
            assert!(!facet.join(&tag.name).exists(), "{}", tag.name);
            continue;
        }
        assert_eq!(tag.dim, 1, "{}", tag.name);
        facets += 1;
        let pairs = stored.facets.as_chunks::<2>().0;
        let k = pairs.len() as u64;
        assert!(k > 0, "{}", tag.name);
        assert_eq!(
            shapes(&store, &format!("/mesh/facets/{}", tag.name)).0,
            [k, 2]
        );
        assert!(!cells.join(&tag.name).exists(), "{}", tag.name);
        assert!(pairs.iter().all(|[a, b]| a < b && u64::from(*b) < v));
        assert!(pairs.is_sorted());
    }
    assert!(facets > 0, "{:?}", data.meta.tags);
    let t = TIMES.len() as u64;
    for path in [
        "/extents/fields/S",
        "/extents/fields/P",
        "/extents/cells/protein",
    ] {
        assert_eq!(shapes(&store, path), (vec![t, 2], vec![t, 2]), "{path}");
        // one chunk, and nothing of the writer's scratch left in the store
        assert!(
            store
                .join(path.trim_start_matches('/'))
                .join("c/0/0")
                .is_file()
        );
    }
    assert!(!store.join(".scratch").exists());
}

/// Asserts that every extent of `data` is the smallest and the largest value of its array at
/// that output time, bitwise, and `[NaN, NaN]` at the output times not written; returns the
/// number of extents checked.
fn assert_extents(data: &ResultData) -> usize {
    let t_all = data.meta.times.len();
    let mut checked = 0;
    let arrays = [
        (&data.fields, &data.extents.fields),
        (&data.cells, &data.extents.cells),
    ];
    for (values, extents) in arrays {
        let names = |v: &[(String, Vec<f64>)]| v.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>();
        assert_eq!(names(values), names(extents));
        for ((name, values), (_, extents)) in values.iter().zip(extents) {
            assert_eq!(extents.len(), 2 * t_all, "{name}");
            let n = values.len() / t_all;
            for t in 0..t_all {
                let [lo, hi] = [extents[2 * t], extents[2 * t + 1]];
                let row = row(values, t, n);
                if t < data.meta.written {
                    let min = row.iter().copied().fold(f64::INFINITY, f64::min);
                    let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    assert!(row.iter().all(|x| x.is_finite()), "{name} at {t}");
                    assert_eq!(
                        (lo.to_bits(), hi.to_bits()),
                        (min.to_bits(), max.to_bits()),
                        "{name} at {t}: [{lo}, {hi}] against [{min}, {max}]"
                    );
                    checked += 1;
                } else {
                    assert!(lo.is_nan() && hi.is_nan(), "{name} at {t}: [{lo}, {hi}]");
                }
            }
        }
    }
    checked
}

/// The extent of every field and cell value at every output time written is the smallest and
/// the largest of its values at that time, NaN before the time is written: on 1 and 2
/// processes (where process 0 has the values of both).
#[test]
fn extents_match_the_values() {
    c_cache();
    test_support::parallel(2, &["extents_match_the_values"]);
    let petsc = Petsc::init(&[]).unwrap();
    let ranks = petsc.comm().size();
    let out = scratch(&format!("extents_match_the_values-{ranks}"), Some(&petsc));
    // 3 of the 4 output times: the last stays NaN.
    run(&petsc, inputs(false), &out, 3);
    if petsc.comm().rank() == 0 {
        let data = read_result(&out.join(RESULT_STORE)).unwrap();
        assert_eq!(data.meta.written, 3);
        let checked = assert_extents(&data);
        assert_eq!(checked, 3 * (data.fields.len() + data.cells.len()));
        assert!(!data.cells.is_empty());
        // The values move: S is not uniform at the last time written.
        let s = &data.extents.fields[0].1;
        assert!(s[5] > s[4], "{s:?}");
    }
}

/// Set in the runs of [`three_d_run_writes_result_4`] and
/// [`three_d_refined_store_is_partition_independent`] under `mpiexec`: the directory of the store
/// of one process.
const REFERENCE_3D: &str = "VOXSTRATA_TEST_RESULT_3D_REFERENCE";

/// The linear study of the tiny 3D lobule (`lobules3d/linear.study.json`: perfusion, the
/// substrate, cells), to 10 s with 3 output times, its mesh refined `refinements` times.
fn tiny_3d(refinements: u32) -> (Inputs, PathBuf) {
    let study = studies("lobules3d/linear.study.json");
    let mut inputs = Inputs::load(&study).unwrap();
    inputs.study.time.end = 10.0;
    inputs.study.time.outputs = vec![0.0, 5.0, 10.0];
    inputs.study.mesh.refinements = refinements;
    (inputs, study)
}

/// In a run under `mpiexec` of a test with [`REFERENCE_3D`] set to `dir`: runs [`tiny_3d`] of
/// `refinements` and asserts on process 0 that its store has the attributes, the mesh and the
/// element ids of the cells of the store of one process in `dir/1`, bitwise.
fn tiny_3d_against_one_process(dir: &str, refinements: u32) {
    let petsc = Petsc::init(&[]).unwrap();
    let ranks = petsc.comm().size();
    let out = Path::new(dir).join(ranks.to_string());
    let (inputs, study) = tiny_3d(refinements);
    run_to_end(&petsc, inputs, &study, &out);
    if petsc.comm().rank() == 0 {
        let one = read_result(&Path::new(dir).join("1").join(RESULT_STORE)).unwrap();
        let many = read_result(&out.join(RESULT_STORE)).unwrap();
        assert_eq!(one.meta, many.meta);
        assert!(one.mesh == many.mesh, "the mesh of {ranks} processes");
        assert_eq!(one.cell_elements, many.cell_elements);
    }
}

/// Runs `inputs` of the study file `study` to the end and writes its store into `out`.
fn run_to_end(petsc: &Petsc, inputs: Inputs, study: &Path, out: &Path) {
    let mut simulation = Simulation::new(
        petsc,
        inputs,
        one_thread(petsc),
        Instant::now(),
        &mut |_| {},
    )
    .unwrap();
    let mut writer = ResultWriter::create(out, &simulation, study).unwrap();
    while let Some(index) = simulation.next_output().unwrap() {
        writer.write(&simulation, index).unwrap();
    }
}

/// A run on the tiny 3D lobule writes `result/4`: `dimension` 3, `mesh/vertices` `[V, 3]`,
/// `mesh/cells` `[N, 4]` (tetrahedra of positive volume), the tag of the tetrahedra
/// `mesh/tags/tissue` (every cell) and the tags of their faces `mesh/facets/portal_wall` and
/// `central_wall` `[k, 3]`, every vertex of each face on the surface of its wall within the
/// mesher's tolerance of that surface; the fields, the cell values and their extents at every
/// output time. On 2 processes the attributes and the mesh are those of one, bitwise.
#[test]
fn three_d_run_writes_result_4() {
    c_cache();
    if let Ok(dir) = std::env::var(REFERENCE_3D) {
        tiny_3d_against_one_process(&dir, 0);
        return;
    }
    let dir = scratch("three_d_run_writes_result_4", None);
    {
        let petsc = Petsc::init(&[]).unwrap();
        let (inputs, study) = tiny_3d(0);
        let scene = inputs.scene.clone();
        let out = dir.join("1");
        run_to_end(&petsc, inputs, &study, &out);
        let store = out.join(RESULT_STORE);
        let data = read_result(&store).unwrap();
        let meta = &data.meta;
        assert_eq!((meta.version.as_str(), meta.dimension), (RESULT_VERSION, 3));
        assert_eq!((meta.written, meta.complete), (3, true));
        assert_eq!(
            (meta.study.as_str(), meta.scene.as_str()),
            ("linear.study.json", "tiny.scene.json")
        );
        let tags: Vec<(&str, u32)> = meta.tags.iter().map(|t| (t.name.as_str(), t.dim)).collect();
        assert_eq!(
            tags,
            [
                ("central_wall", 2),
                ("field_cut", 2),
                ("portal_wall", 2),
                ("tissue", 3)
            ]
        );
        let mesh = &data.mesh;
        let (v, n) = (mesh.vertex_count() as u64, mesh.cell_count() as u64);
        assert!(n > 100, "{n} tetrahedra");
        assert_eq!(shapes(&store, "/mesh/vertices").0, [v, 3]);
        assert_eq!(shapes(&store, "/mesh/cells").0, [n, 4]);
        assert_eq!(shapes(&store, "/mesh/element").0, [n]);
        assert_eq!(shapes(&store, "/mesh/tags/tissue").0, [n]);
        for t in mesh.cells.as_chunks::<4>().0 {
            let [a, b, c, d] = t.map(|i| mesh.vertex(i as usize));
            let e = |p: &[f64]| [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
            let (u, v, w) = (e(b), e(c), e(d));
            let six = (u[1] * v[2] - u[2] * v[1]) * w[0]
                + (u[2] * v[0] - u[0] * v[2]) * w[1]
                + (u[0] * v[1] - u[1] * v[0]) * w[2];
            assert!(six > 0.0, "{t:?} has no positive volume");
        }
        // The surfaces of the walls, as the mesher tags the faces on them.
        let MeshSource::Lobules(spec) = &scene.mesh else {
            panic!("the tiny scene is of lobules");
        };
        let lobules = lobules::Lobules3d::new(spec).unwrap();
        let domain = mesher::lobule_volume_domain(&lobules, spec);
        let surfaces: Vec<&mesher::Surface> = (domain.surfaces.iter())
            .chain(domain.level_sets.iter().flat_map(|l| &l.surfaces))
            .collect();
        for wall in ["portal_wall", "central_wall"] {
            let tag = mesh.tags.iter().find(|t| t.name == wall).unwrap();
            let triples = tag.facets.as_chunks::<3>().0;
            let k = triples.len() as u64;
            assert!(k > 0, "{wall}");
            assert_eq!(shapes(&store, &format!("/mesh/facets/{wall}")).0, [k, 3]);
            assert!(triples.is_sorted() && triples.iter().all(|[a, b, c]| a < b && b < c));
            let on = || {
                surfaces
                    .iter()
                    .filter(|s| domain.tags[s.tag as usize].name == wall)
            };
            assert!(on().count() > 0, "{wall}");
            for facet in triples {
                // Within the tolerance of one surface of the wall (of the tube it lies on).
                let deviation = on()
                    .map(|s| {
                        (facet.iter())
                            .map(|&i| {
                                let x = mesh.vertex(i as usize);
                                (s.distance)([x[0], x[1], x[2]]).abs() / s.tol
                            })
                            .fold(0.0, f64::max)
                    })
                    .fold(f64::INFINITY, f64::min);
                assert!(deviation <= 1.0 + 1e-9, "{wall} {facet:?}: {deviation}");
            }
        }
        assert_eq!(data.fields.len(), 1);
        assert!(!data.cells.is_empty());
        assert_eq!(assert_extents(&data), 3 * (1 + data.cells.len()));
        // The substrate comes in through the portal tracts.
        let substrate = &data.extents.fields[0].1;
        assert!(substrate[5] > 0.0, "{substrate:?}");
        // MPI is finalized before mpiexec starts.
    }
    test_support::parallel_with_env(
        2,
        &["three_d_run_writes_result_4"],
        &[(REFERENCE_3D, dir.to_str().unwrap())],
    );
}

/// The store of the tiny 3D lobule refined once: 8 tetrahedra of each coarse one, its children
/// together (the fine element ids sorted, `mesh/element` their coarse ids, each coarse element 8
/// times in order), each of positive volume; on 2 processes the attributes, the mesh and the
/// element ids of the cells are those of one process, bitwise (the fine ids of the refinement
/// are partition independent).
#[test]
fn three_d_refined_store_is_partition_independent() {
    c_cache();
    if let Ok(dir) = std::env::var(REFERENCE_3D) {
        tiny_3d_against_one_process(&dir, 1);
        return;
    }
    let dir = scratch("three_d_refined_store_is_partition_independent", None);
    {
        let petsc = Petsc::init(&[]).unwrap();
        let (inputs, study) = tiny_3d(1);
        let out = dir.join("1");
        run_to_end(&petsc, inputs, &study, &out);
        let data = read_result(&out.join(RESULT_STORE)).unwrap();
        assert_eq!((data.meta.dimension, data.meta.refinements), (3, 1));
        let mesh = &data.mesh;
        let coarse = mesh.element.last().map_or(0, |&e| e as usize + 1);
        assert!(coarse > 100, "{coarse} coarse tetrahedra");
        assert_eq!(mesh.cell_count(), 8 * coarse);
        let expected: Vec<u64> = (0..8 * coarse as u64).map(|c| c / 8).collect();
        assert_eq!(mesh.element, expected);
        for t in mesh.cells.as_chunks::<4>().0 {
            let [a, b, c, d] = t.map(|i| mesh.vertex(i as usize));
            let e = |p: &[f64]| [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
            let (u, v, w) = (e(b), e(c), e(d));
            let six = (u[1] * v[2] - u[2] * v[1]) * w[0]
                + (u[2] * v[0] - u[0] * v[2]) * w[1]
                + (u[0] * v[1] - u[1] * v[0]) * w[2];
            assert!(six > 0.0, "{t:?} has no positive volume");
        }
        assert_eq!(assert_extents(&data), 3 * (1 + data.cells.len()));
        // MPI is finalized before mpiexec starts.
    }
    test_support::parallel_with_env(
        2,
        &["three_d_refined_store_is_partition_independent"],
        &[(REFERENCE_3D, dir.to_str().unwrap())],
    );
}

/// Set in the run of [`stored_cells_are_where_the_solver_has_them`] under `mpiexec`.
const CELLS_RUN: &str = "VOXSTRATA_TEST_STORED_CELLS";

/// The centroid of each local cell of the finest level of `mesh`, in the order of the local
/// cells.
fn local_centroids(mesh: &mesh::Mesh) -> Vec<[f64; 3]> {
    let dm = mesh.finest();
    let dim = mesh.dimension();
    let vertices = dm.depth_stratum(0).unwrap();
    let coordinate_dm = dm.coordinate_dm().unwrap();
    let coordinates = dm.local_coordinates().unwrap();
    dm.height_stratum(0)
        .unwrap()
        .map(|cell| {
            let corners: Vec<_> = (dm.closure(cell).unwrap().into_iter())
                .filter(|p| vertices.contains(p))
                .collect();
            let mut x = [0.0; 3];
            for &v in &corners {
                let i = coordinate_dm.local_dofs(v).unwrap().start;
                for c in 0..dim {
                    x[c] += coordinates[i + c] / corners.len() as f64;
                }
            }
            x
        })
        .collect()
}

/// Asserts that the store of `simulation` in `out`, just made, holds the flow and a property of
/// each cell at the canonical cell where the solver has it: every process sends the centroid of
/// each of its cells with the mean velocity of the flow there and the principal permeability
/// along (values which vary from cell to cell), and process 0 finds the canonical cell of each
/// by its centroid and compares, bitwise. Collective.
fn assert_cells_where_the_solver_has_them(simulation: &Simulation, out: &Path) {
    let mesh = simulation.mesh();
    let flow = simulation.flow().expect("a study with perfusion");
    let dim = mesh.dimension();
    let mut rows = Vec::new();
    for ((x, u), k) in local_centroids(mesh)
        .iter()
        .zip(flow.cell_velocity())
        .zip(flow.cell_permeability())
    {
        rows.extend_from_slice(x);
        rows.extend_from_slice(&u[..dim]);
        rows.push(k[0]);
    }
    let width = 3 + dim + 1;
    let ids = vec![0; rows.len() / width];
    let gathered = mesh.gather_element_values(&ids, &rows, width).unwrap();
    // Process 0 compares; every process fails with it, none waits for it in a later call.
    let compared = gathered.map_or(Ok(()), |(_, rows)| compare_cells(&rows, width, dim, out));
    let failed = mesh
        .finest()
        .comm()
        .max_int(compared.is_err().into())
        .unwrap();
    if let Err(e) = compared {
        panic!("{e}");
    }
    assert_eq!(
        failed, 0,
        "process 0 found a cell elsewhere than the solver has it"
    );
}

/// [`assert_cells_where_the_solver_has_them`] on process 0: the rows `rows` (each the centroid,
/// the `dim` components of the velocity and the permeability of a cell, `width` values) against
/// the store in `out`.
fn compare_cells(rows: &[f64], width: usize, dim: usize, out: &Path) -> Result<(), String> {
    let data = read_result(&out.join(RESULT_STORE)).unwrap();
    let canonical = &data.mesh;
    let key = |x: &[f64]| -> [i64; 3] { std::array::from_fn(|c| (x[c] * 1e6).round() as i64) };
    let mut at: std::collections::HashMap<[i64; 3], usize> = std::collections::HashMap::new();
    for c in 0..canonical.cell_count() {
        let mut x = [0.0; 3];
        for &v in canonical.cell(c) {
            for (k, coordinate) in canonical.vertex(v as usize).iter().enumerate() {
                x[k] += coordinate / (dim + 1) as f64;
            }
        }
        if at.insert(key(&x), c).is_some() {
            return Err(format!("two cells at {x:?}"));
        }
    }
    let flow = data.flow.ok_or("no flow")?;
    let along = (data.properties.iter())
        .find(|p| p.name == "perfusion.permeability_along")
        .ok_or("no permeability")?;
    let spread = extent(&along.values);
    let velocity = extent(&flow.velocity);
    if !(spread[1] > spread[0] && velocity[1] > velocity[0]) {
        return Err("a permeability and a velocity which do not vary".to_string());
    }
    if rows.len() / width != canonical.cell_count() {
        return Err(format!(
            "{} cells, {} canonical",
            rows.len() / width,
            canonical.cell_count()
        ));
    }
    for row in rows.chunks_exact(width) {
        let c = *at
            .get(&key(&row[..3]))
            .ok_or("a cell at no canonical centroid")?;
        if flow.velocity[c * dim..(c + 1) * dim] != row[3..3 + dim] {
            return Err(format!("the velocity of cell {c}"));
        }
        if along.values[c] != row[3 + dim] {
            return Err(format!("the permeability of cell {c}"));
        }
    }
    Ok(())
}

/// Makes the store of `inputs` of the study `study` in `out` and asserts
/// [`assert_cells_where_the_solver_has_them`]. Collective.
fn store_cells(petsc: &Petsc, inputs: Inputs, study: &Path, out: &Path) {
    let simulation = Simulation::new(
        petsc,
        inputs,
        one_thread(petsc),
        Instant::now(),
        &mut |_| {},
    )
    .unwrap();
    ResultWriter::create(out, &simulation, study).unwrap();
    assert_cells_where_the_solver_has_them(&simulation, out);
}

/// The flow and the properties per cell are where the solver has them, in the order of the
/// canonical cells (the gather by fine element ids, which the canonical mesh is sorted by):
/// [`assert_cells_where_the_solver_has_them`] on the SPT toy (2D, refined once) and the tiny 3D
/// lobule refined once, on 1 process and again on 2.
#[test]
fn stored_cells_are_where_the_solver_has_them() {
    c_cache();
    let run = |petsc: &Petsc, dir: &Path| {
        let ranks = petsc.comm().size().to_string();
        store_cells(
            petsc,
            inputs(false),
            &spt(),
            &dir.join(format!("2d_{ranks}")),
        );
        let (tiny, study) = tiny_3d(1);
        store_cells(petsc, tiny, &study, &dir.join(format!("3d_{ranks}")));
    };
    match std::env::var(CELLS_RUN) {
        Ok(dir) => run(&Petsc::init(&[]).unwrap(), Path::new(&dir)),
        Err(_) => {
            let dir = scratch("stored_cells_are_where_the_solver_has_them", None);
            {
                let petsc = Petsc::init(&[]).unwrap();
                run(&petsc, &dir);
                // MPI is finalized before mpiexec starts.
            }
            test_support::parallel_with_env(
                2,
                &["stored_cells_are_where_the_solver_has_them"],
                &[(CELLS_RUN, dir.to_str().unwrap())],
            );
        }
    }
}
