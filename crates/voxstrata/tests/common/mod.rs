//! Helpers of the end to end tests: running the binary (`voxstrata`, `voxstrata_parallel`, their
//! arguments) and reading the `.vtu` files of a run (raw appended data, 64 bit headers, one piece
//! per process).

#![allow(dead_code)]

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;
use test_support::{Mpiexec, Run, run_with_timeout};

/// `voxstrata` with `args`, on one process, without `LD_LIBRARY_PATH` (it finds PETSc and libCEED
/// by its rpath) and with the C compiler cache [`c_cache`].
pub fn voxstrata(args: &[String]) -> Run {
    voxstrata_with_env(args, &[])
}

/// The C compiler cache of the tests: in the target directory, not the user's cache.
pub fn c_cache() -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join("sbmlsim-c-cache")
}

/// [`voxstrata`] with the environment variables `env` (name, value), on one thread unless `env`
/// sets `VOXSTRATA_THREADS` (the tests run beside each other).
pub fn voxstrata_with_env(args: &[impl AsRef<OsStr>], env: &[(&str, &Path)]) -> Run {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_voxstrata"));
    cmd.args(args)
        .env_remove("LD_LIBRARY_PATH")
        .env("SBMLSIM_C_CACHE", c_cache())
        .env("VOXSTRATA_THREADS", "1")
        .envs(env.iter().copied());
    finished(run_with_timeout(cmd))
}

/// `voxstrata` on `ranks` processes, or `None` without `mpiexec`.
pub fn voxstrata_parallel(ranks: usize, args: &[String]) -> Option<Run> {
    voxstrata_parallel_with_env(ranks, args, &[])
}

/// [`voxstrata_parallel`] with the environment variables `env` (name, value), one thread per
/// process unless `env` sets `VOXSTRATA_THREADS`.
pub fn voxstrata_parallel_with_env(
    ranks: usize,
    args: &[String],
    env: &[(&str, &Path)],
) -> Option<Run> {
    let Some(mpiexec) = Mpiexec::find() else {
        eprintln!("skipped: no mpiexec");
        return None;
    };
    let mut cmd = mpiexec.command(ranks, env!("CARGO_BIN_EXE_voxstrata"));
    cmd.args(args)
        .env_remove("LD_LIBRARY_PATH")
        .env("SBMLSIM_C_CACHE", c_cache())
        .env("VOXSTRATA_THREADS", "1")
        .envs(env.iter().copied());
    Some(finished(run_with_timeout(cmd)))
}

/// `run`, which did not time out.
pub fn finished(run: Run) -> Run {
    assert!(
        run.status.is_some(),
        "timed out after {:?}:\n{}\n{}",
        run.limit,
        run.stdout,
        run.stderr
    );
    run
}

/// Asserts that `run` exited with 0, else shows its status and output.
pub fn assert_success(run: &Run) {
    assert!(
        run.status.unwrap().success(),
        "{:?}:\n{}\n{}",
        run.status,
        run.stdout,
        run.stderr
    );
}

/// `voxstrata mesh <scene> --out <out>`.
pub fn mesh_args(scene: &Path, out: &Path) -> Vec<String> {
    vec![
        "mesh".to_string(),
        scene.display().to_string(),
        "--out".to_string(),
        out.display().to_string(),
    ]
}

/// The study `path` with its scene and cell model as absolute paths, changed by `change`,
/// written into `dir` as `<name>.study.json`.
pub fn variant(path: &Path, dir: &Path, name: &str, change: impl FnOnce(&mut Value)) -> PathBuf {
    let mut doc: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let base = path.parent().unwrap();
    let absolute = |v: &Value| Value::from(base.join(v.as_str().unwrap()).display().to_string());
    doc["scene"] = absolute(&doc["scene"]);
    if doc["cells"]["model"].is_string() {
        doc["cells"]["model"] = absolute(&doc["cells"]["model"]);
    }
    change(&mut doc);
    let study = dir.join(format!("{name}.study.json"));
    std::fs::write(&study, doc.to_string()).unwrap();
    study
}

/// `<out>/summary.json` as JSON.
pub fn summary_json(out: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(out.join("summary.json")).unwrap()).unwrap()
}

/// The numbers of the JSON array `value`.
pub fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap_or_else(|| panic!("not an array: {value}"))
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

/// The terms of a mass balance of `summary.json` and its residual: storage minus the sum of
/// the others, and the largest term.
pub fn residual(balance: &Value) -> (f64, f64) {
    let term = |name: &str| balance[name].as_f64().unwrap();
    let mut terms = vec![
        term("source"),
        term("exchange"),
        term("positivity"),
        -term("advection_defect"),
    ];
    for inflow in balance["boundary"].as_object().unwrap().values() {
        for part in ["advective", "diffusive", "resupply"] {
            terms.push(inflow[part].as_f64().unwrap());
        }
    }
    let storage = term("storage_rate");
    let scale = terms.iter().fold(storage.abs(), |m, t| m.max(t.abs()));
    (storage - terms.iter().sum::<f64>(), scale)
}

/// The smallest value of the fields (their ids `fields`) and of the states of the cells at
/// every one of the first `outputs` outputs of the run in `out`: the accumulators of the exchange
/// (`__exchange`, signed by their nature) and the parameters of the cells left out. With `cells`
/// every output has its `cells_<index>.vtu` (a missing one panics); without, the cells are not
/// read and their minimum is infinity.
pub fn minima(out: &Path, fields: &[&str], outputs: usize, cells: bool) -> (f64, f64) {
    let (mut field_min, mut cell_min) = (f64::INFINITY, f64::INFINITY);
    for index in 0..outputs {
        for id in fields {
            let values = vtu_array(&out.join(format!("{id}_{index}.vtu")), &format!("{id}.mM"));
            field_min = values.iter().fold(field_min, |m, v| m.min(*v));
        }
        if !cells {
            continue;
        }
        let path = out.join(format!("cells_{index}.vtu"));
        assert!(
            path.exists(),
            "no cells at output {index}: {}",
            path.display()
        );
        for name in vtu_names(&path) {
            if name.ends_with("__exchange") {
                continue;
            }
            let values = vtu_array(&path, &name);
            cell_min = values
                .iter()
                .filter(|v| !v.is_nan())
                .fold(cell_min, |m, v| m.min(*v));
        }
    }
    (field_min, cell_min)
}

/// The raw bytes of every piece of the data array `name` of the `.vtu` file `path`, piece by
/// piece.
fn raw_pieces(path: &Path, name: &str) -> Vec<Vec<u8>> {
    let bytes = std::fs::read(path).unwrap();
    let marker = find(&bytes, b"<AppendedData", 0).expect("appended data");
    let text = String::from_utf8_lossy(&bytes[..marker]).into_owned();
    // The data starts after the underscore which follows the tag.
    let data = marker + find(&bytes, b"_", marker).unwrap() - marker + 1;
    let pattern = format!("Name=\"{name}\"");
    let pieces: Vec<Vec<u8>> = text
        .match_indices(&pattern)
        .map(|(at, _)| {
            let rest = &text[at..];
            let offset: usize = rest[rest.find("offset=\"").unwrap() + 8..]
                .split('"')
                .next()
                .unwrap()
                .parse()
                .unwrap();
            let start = data + offset;
            let len = u64::from_le_bytes(bytes[start..start + 8].try_into().unwrap()) as usize;
            bytes[start + 8..start + 8 + len].to_vec()
        })
        .collect();
    assert!(!pieces.is_empty(), "no array {name} in {}", path.display());
    pieces
}

fn find(bytes: &[u8], what: &[u8], from: usize) -> Option<usize> {
    bytes[from..]
        .windows(what.len())
        .position(|w| w == what)
        .map(|i| i + from)
}

/// The values of the `Float64` data array `name` of every piece of the `.vtu` file `path`.
pub fn vtu_array(path: &Path, name: &str) -> Vec<f64> {
    raw_pieces(path, name)
        .iter()
        .flat_map(|piece| {
            piece
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| f64::from_le_bytes(*b))
                .collect::<Vec<_>>()
        })
        .collect()
}

/// The values of the `Int32` data array `name` of each piece of the `.vtu` file `path`.
fn vtu_ints(path: &Path, name: &str) -> Vec<Vec<i32>> {
    raw_pieces(path, name)
        .iter()
        .map(|piece| {
            piece
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| i32::from_le_bytes(*b))
                .collect()
        })
        .collect()
}

/// The centroid of every cell of the `.vtu` file `path` (x, y and z; z 0 in 2D), in the order of
/// the cell data.
pub fn cell_centroids(path: &Path) -> Vec<[f64; 3]> {
    let positions = raw_pieces(path, "Position");
    let connectivity = vtu_ints(path, "connectivity");
    let offsets = vtu_ints(path, "offsets");
    let mut centroids = Vec::new();
    for ((points, connectivity), offsets) in positions.iter().zip(&connectivity).zip(&offsets) {
        let points: Vec<f64> = points
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| f64::from_le_bytes(*b))
            .collect();
        let mut start = 0;
        for &end in offsets {
            let end = end as usize;
            let vertices = &connectivity[start..end];
            let mut c = [0.0; 3];
            for &v in vertices {
                for (k, c) in c.iter_mut().enumerate() {
                    *c += points[3 * v as usize + k];
                }
            }
            centroids.push(c.map(|x| x / vertices.len() as f64));
            start = end;
        }
    }
    centroids
}

/// The cell data `names` of the `.vtu` file `path` by cell, keyed by the centroid of the cell
/// (rounded to 1e-6 um), so that the files of runs on different numbers of processes compare.
pub fn cells_by_centroid(path: &Path, names: &[&str]) -> Vec<([i64; 3], Vec<f64>)> {
    let centroids = cell_centroids(path);
    let columns: Vec<Vec<f64>> = names.iter().map(|n| vtu_array(path, n)).collect();
    let mut cells: Vec<([i64; 3], Vec<f64>)> = centroids
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let key = c.map(|x| (x * 1e6).round() as i64);
            (key, columns.iter().map(|column| column[i]).collect())
        })
        .collect();
    cells.sort_by_key(|(key, _)| *key);
    cells
}

/// The point data `name` of the `.vtu` file `path` by point, keyed by its coordinates (x, y and
/// z, rounded to 1e-6 um), each point once (the pieces share points).
pub fn points_by_position(path: &Path, name: &str) -> Vec<([i64; 3], f64)> {
    let positions = vtu_array(path, "Position");
    let values = vtu_array(path, name);
    assert_eq!(positions.len(), 3 * values.len());
    let mut points: Vec<([i64; 3], f64)> = positions
        .as_chunks::<3>()
        .0
        .iter()
        .zip(&values)
        .map(|(x, &v)| (x.map(|x| (x * 1e6).round() as i64), v))
        .collect();
    points.sort_by_key(|a| a.0);
    points.dedup_by_key(|(key, _)| *key);
    points
}

/// The largest difference of `a` and `b` relative to the largest absolute value of both.
pub fn relative_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let scale = a.iter().chain(b).fold(0.0_f64, |m, x| m.max(x.abs()));
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
        / scale
}

/// The names of the cell data arrays of the `.vtu` file `path` (of its first piece; with
/// appended data or ASCII).
pub fn vtu_names(path: &Path) -> Vec<String> {
    let bytes = std::fs::read(path).unwrap();
    let marker = find(&bytes, b"<AppendedData", 0).unwrap_or(bytes.len());
    let text = String::from_utf8_lossy(&bytes[..marker]).into_owned();
    let start = text.find("<CellData").expect("cell data");
    let end = start
        + text[start..]
            .find("</CellData>")
            .expect("end of the cell data");
    text[start..end]
        .match_indices("Name=\"")
        .map(|(at, m)| {
            let rest = &text[start + at + m.len()..];
            rest[..rest.find('"').unwrap()].to_string()
        })
        .collect()
}

/// Files by their path, with their bytes.
pub type Files = Vec<(PathBuf, Vec<u8>)>;

/// Every file of the directory `dir` and below, by its path in `dir`, with its bytes.
pub fn files_below(dir: &Path) -> Files {
    let mut files = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(next) = pending.pop() {
        for entry in std::fs::read_dir(&next).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else {
                let bytes = std::fs::read(&path).unwrap();
                files.push((path.strip_prefix(dir).unwrap().to_path_buf(), bytes));
            }
        }
    }
    files.sort();
    files
}

/// Every file of the store `store` (a `result.zarr`) but the run information, `run/zarr.json`
/// (when, on how many threads and processes, how long), by its path in `store`, with its bytes:
/// what runs alike write alike.
pub fn store_files(store: &Path) -> Files {
    let mut files = files_below(store);
    files.retain(|(path, _)| path != Path::new("run/zarr.json"));
    files
}

/// The field `field` of `<out>/summary.json`: its arrays by name.
pub fn summary(out: &Path, field: &str) -> [Vec<f64>; 3] {
    let text = std::fs::read_to_string(out.join("summary.json")).unwrap();
    let summary: Value = serde_json::from_str(&text).unwrap();
    let field = &summary["fields"][field];
    ["times", "l2_norm", "total_mass"].map(|key| {
        field[key]
            .as_array()
            .unwrap_or_else(|| panic!("no {key} in {text}"))
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect()
    })
}

/// The mass balances of the field `field` of `<out>/summary.json`, one per output time: `None`
/// for an interval of no length, else the terms by name (`storage_rate`, `source`,
/// `advection_defect`, `exchange`, `positivity`, `<tag>.advective`, `<tag>.diffusive`,
/// `<tag>.resupply`), in the order of the file.
pub fn balances(out: &Path, field: &str) -> Vec<Option<Vec<(String, f64)>>> {
    let summary = summary_json(out);
    let balances = summary["fields"][field]["mass_balance"]
        .as_array()
        .unwrap_or_else(|| panic!("no mass_balance in {summary}"))
        .clone();
    balances
        .iter()
        .map(|balance| {
            if balance.is_null() {
                return None;
            }
            let number = |v: &Value| v.as_f64().unwrap_or_else(|| panic!("{balance}"));
            let mut terms: Vec<(String, f64)> = [
                "storage_rate",
                "source",
                "advection_defect",
                "exchange",
                "positivity",
            ]
            .iter()
            .map(|key| (key.to_string(), number(&balance[key])))
            .collect();
            for (tag, inflow) in balance["boundary"].as_object().unwrap() {
                for part in ["advective", "diffusive", "resupply"] {
                    terms.push((format!("{tag}.{part}"), number(&inflow[part])));
                }
            }
            Some(terms)
        })
        .collect()
}

/// The largest absolute term of the balance `terms`.
pub fn scale(terms: &[(String, f64)]) -> f64 {
    terms.iter().fold(0.0, |m, (_, x)| m.max(x.abs()))
}

/// The largest difference of the balances `a` and `b` (of the same output times), term by term,
/// relative to the largest term of the balance: terms which are rounding (zero flow, no source)
/// have no relative difference of their own.
pub fn max_balance_difference(
    a: &[Option<Vec<(String, f64)>>],
    b: &[Option<Vec<(String, f64)>>],
) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut largest = 0.0_f64;
    for (a, b) in a.iter().zip(b) {
        let (Some(a), Some(b)) = (a, b) else {
            assert!(a.is_none() && b.is_none(), "{a:?}\n{b:?}");
            continue;
        };
        let names = |t: &[(String, f64)]| t.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>();
        assert_eq!(names(a), names(b));
        let scale = scale(a).max(scale(b));
        for ((_, x), (_, y)) in a.iter().zip(b) {
            largest = largest.max((x - y).abs() / scale);
        }
    }
    largest
}

/// The largest relative difference of `a` and `b`, entry by entry.
pub fn max_relative_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs() / x.abs().max(y.abs()))
        .fold(0.0, f64::max)
}

/// The store `result.zarr` of the run in `out`, with its steady flow, which it must have:
/// `flow/pressure` one value per canonical vertex, the pressure of `pressure.vtu` at the same
/// place within 1e-12 relative (the same values, gathered into the canonical order), and
/// `flow/velocity` `dim` finite components per canonical cell.
pub fn assert_stored_flow(out: &Path) -> simulation::ResultData {
    let data = simulation::read_result(&out.join(simulation::RESULT_STORE)).unwrap();
    let flow = data
        .flow
        .as_ref()
        .expect("the flow of a study with perfusion");
    let mesh = &data.mesh;
    let dim = mesh.dimension;
    assert_eq!(flow.pressure.len(), mesh.vertex_count());
    assert_eq!(flow.velocity.len(), dim * mesh.cell_count());
    assert!(flow.velocity.iter().all(|u| u.is_finite()));
    let vtu = points_by_position(&out.join("pressure.vtu"), "pressure.Pa");
    let expected: Vec<f64> = (0..mesh.vertex_count())
        .map(|v| {
            let x = mesh.vertex(v);
            let key = [0, 1, 2].map(|c| (x.get(c).copied().unwrap_or(0.0) * 1e6).round() as i64);
            let at = vtu.binary_search_by_key(&key, |p| p.0);
            vtu[at.unwrap_or_else(|_| panic!("no point of pressure.vtu at {x:?}"))].1
        })
        .collect();
    let difference = relative_difference(&flow.pressure, &expected);
    assert!(
        difference <= 1e-12,
        "flow/pressure against pressure.vtu: {difference:e}"
    );
    data
}

/// The property `name` of `data`, which it must have.
pub fn property<'a>(data: &'a simulation::ResultData, name: &str) -> &'a simulation::Property {
    data.properties
        .iter()
        .find(|p| p.name == name)
        .unwrap_or_else(|| panic!("no property {name}"))
}
