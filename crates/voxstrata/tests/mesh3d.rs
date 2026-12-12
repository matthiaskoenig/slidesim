//! End to end tests of 3D lobules through the binary: `voxstrata mesh` of a 3D scene (its
//! `mesh.json`, `mesh.vtu`, `faces.vtu` and `quality.json`), `faces.vtu` of a 2D scene, and
//! `voxstrata run` of 3D studies: a tracer carried by the Darcy flow, a tracer diffusing without
//! perfusion, the refusal of raster output, the vessel trees of a vessels scene in its store,
//! and, on two processes, the run with perfusion (as on one) and an error of the generator.

mod common;

use std::path::{Path, PathBuf};
use std::time::Instant;

use common::{
    assert_stored_flow, assert_success, balances, max_balance_difference, max_relative_difference,
    mesh_args, minima, numbers, property, relative_difference, residual, summary, summary_json,
    variant, voxstrata, voxstrata_parallel, vtu_array, vtu_names,
};
use serde_json::Value;

/// The file `path` of `testdata/studies`.
fn studies(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/studies")
        .join(path)
}

/// An empty directory for the files of the test `name`.
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("mesh3d")
        .join(name);
    if dir.exists() {
        std::fs::remove_dir_all(&dir).unwrap();
    }
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The `NumberOfCells` of the pieces of the `.vtu` file `path`, summed.
fn number_of_cells(path: &Path) -> usize {
    let text = String::from_utf8_lossy(&std::fs::read(path).unwrap()).into_owned();
    text.match_indices("NumberOfCells=\"")
        .map(|(at, m)| {
            let rest = &text[at + m.len()..];
            rest[..rest.find('"').unwrap()].parse::<usize>().unwrap()
        })
        .sum()
}

/// The values of the ASCII data array `name` of the `.vtu` file `path` (of its one piece).
fn ascii_array(path: &Path, name: &str) -> Vec<f64> {
    let text = std::fs::read_to_string(path).unwrap();
    let at = text
        .find(&format!("Name=\"{name}\""))
        .unwrap_or_else(|| panic!("no array {name} in {}", path.display()));
    let start = at + text[at..].find('>').unwrap() + 1;
    let end = start + text[start..].find("</DataArray>").unwrap();
    text[start..end]
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect()
}

/// The cell types (`types`, UInt8) of the one piece of the `.vtu` file `path` which PETSc's VTK
/// viewer writes (raw appended data, 64 bit headers).
fn appended_types(path: &Path) -> Vec<u8> {
    let bytes = std::fs::read(path).unwrap();
    let find = |what: &[u8], from: usize| {
        bytes[from..]
            .windows(what.len())
            .position(|w| w == what)
            .map(|i| i + from)
            .unwrap()
    };
    let marker = find(b"<AppendedData", 0);
    let data = find(b"_", marker) + 1;
    let header = String::from_utf8_lossy(&bytes[..marker]).into_owned();
    let at = header.find("Name=\"types\"").expect("a types array");
    let rest = &header[at..];
    let offset: usize = rest[rest.find("offset=\"").unwrap() + 8..]
        .split('"')
        .next()
        .unwrap()
        .parse()
        .unwrap();
    let start = data + offset;
    let len = u64::from_le_bytes(bytes[start..start + 8].try_into().unwrap()) as usize;
    bytes[start + 8..start + 8 + len].to_vec()
}

/// The names of `names`, sorted.
fn sorted(mut names: Vec<String>) -> Vec<String> {
    names.sort_unstable();
    names
}

/// The steps of the 3D mesher which `voxstrata mesh` and `voxstrata run` print, in order.
const MESHER_STEPS: [&str; 7] = [
    "meshing: background box: ",
    "meshing: adapted: ",
    "meshing: cut 1 of 2: ",
    "meshing: cut 2 of 2: ",
    "meshing: optimized: ",
    "meshing: tagged: ",
    "meshing: quality: ",
];

/// Whether `lines` start with one line per step of the 3D mesher, each with its seconds.
fn has_mesher_steps(lines: &[&str]) -> bool {
    lines.len() >= MESHER_STEPS.len()
        && (MESHER_STEPS.iter().zip(lines))
            .all(|(step, line)| line.starts_with(step) && line.ends_with(" s)"))
}

/// `voxstrata mesh` of the small 3D lobule scene: a line per step of the mesher, then one line
/// of the quality of its tetrahedra; the `TetMesh` with the tags of the scene, its quality (one
/// piece, the walls within the tolerance), `mesh.vtu` of its tetrahedra (a cell array per volume
/// tag) and `faces.vtu` of its tagged faces, an array per face tag.
#[test]
fn mesh_writes_a_3d_lobule() {
    let out = scratch("mesh_writes_a_3d_lobule").join("out");
    let run = voxstrata(&mesh_args(&studies("lobules3d/small.scene.json"), &out));
    assert_success(&run);
    let lines: Vec<&str> = run.stdout.lines().collect();
    assert_eq!(lines.len(), MESHER_STEPS.len() + 1, "{}", run.stdout);
    assert!(has_mesher_steps(&lines), "{}", run.stdout);
    let last = lines[MESHER_STEPS.len()];
    assert!(
        last.starts_with("mesh: ") && last.contains("tetrahedra"),
        "{}",
        run.stdout
    );
    let mesh: mesher::TetMesh =
        serde_json::from_str(&std::fs::read_to_string(out.join("mesh.json")).unwrap()).unwrap();
    let tags: Vec<(&str, u8)> = mesh.tags.iter().map(|t| (t.name.as_str(), t.dim)).collect();
    assert_eq!(
        tags,
        [
            ("central_wall", 2),
            ("field_cut", 2),
            ("portal_wall", 2),
            ("tissue", 3)
        ]
    );
    let quality = read_json(&out.join("quality.json"));
    assert_eq!(
        quality["tetrahedra"].as_u64().unwrap() as usize,
        mesh.tetrahedra.len()
    );
    assert!(
        quality["min_dihedral_deg"].as_f64().unwrap() > 0.0,
        "{quality}"
    );
    assert_eq!(quality["components"].as_u64(), Some(1));
    assert!(
        quality["wall_deviation"].as_f64().unwrap() <= 1.0,
        "{quality}"
    );

    let cells = out.join("mesh.vtu");
    assert_eq!(number_of_cells(&cells), mesh.tetrahedra.len());
    assert!(appended_types(&cells).iter().all(|&t| t == 10));
    let tissue = vtu_array(&cells, "tissue");
    assert_eq!(tissue.len(), mesh.tetrahedra.len());
    assert!(tissue.iter().all(|&v| v == 1.0));

    let faces = out.join("faces.vtu");
    assert_eq!(number_of_cells(&faces), mesh.faces.len());
    let types = ascii_array(&faces, "types");
    assert_eq!(types.len(), mesh.faces.len());
    assert!(types.iter().all(|&t| t == 5.0));
    assert_eq!(
        sorted(vtu_names(&faces)),
        ["central_wall", "field_cut", "portal_wall"]
    );
    // Each face in the array of its tag, with the tag's value, and NaN in the others.
    for (k, tag) in mesh.tags.iter().enumerate().filter(|(_, t)| t.dim == 2) {
        let values = ascii_array(&faces, &tag.name);
        assert_eq!(values.len(), mesh.faces.len());
        for (v, &t) in values.iter().zip(&mesh.face_tags) {
            if usize::from(t) == k {
                assert_eq!(*v, f64::from(tag.value), "{}", tag.name);
            } else {
                assert!(v.is_nan(), "{}: {v}", tag.name);
            }
        }
    }
    // The points are the mesh's.
    let points = ascii_array(&faces, "Position");
    assert_eq!(points, mesh.vertices.concat());
}

/// `faces.vtu` of a 2D scene: its tagged edges as lines, an array per edge tag.
#[test]
fn mesh_writes_faces_in_2d() {
    let out = scratch("mesh_writes_faces_in_2d").join("out");
    assert_success(&voxstrata(&mesh_args(&studies("lobules/scene.json"), &out)));
    let mesh: mesher::TaggedMesh =
        serde_json::from_str(&std::fs::read_to_string(out.join("mesh.json")).unwrap()).unwrap();
    let faces = out.join("faces.vtu");
    assert_eq!(number_of_cells(&faces), mesh.edges.len());
    let types = ascii_array(&faces, "types");
    assert_eq!(types.len(), mesh.edges.len());
    assert!(types.iter().all(|&t| t == 3.0));
    assert_eq!(
        sorted(vtu_names(&faces)),
        ["central_wall", "field_cut", "portal_wall"]
    );
    // The points of the mesh at z = 0.
    let points = ascii_array(&faces, "Position");
    let flat: Vec<f64> = mesh
        .vertices
        .iter()
        .flat_map(|&[x, y]| [x, y, 0.0])
        .collect();
    assert_eq!(points, flat);
}

/// `voxstrata run` of the tracer study with perfusion on the small 3D lobule scene, the first 3D
/// run: it meshes (the steps of the mesher and the quality line of the tetrahedra), solves the
/// Darcy flow on the tetrahedra with its conservative velocity, and carries the tracer from the
/// portal tracts (AFC and BDF2 in 3D). Exit code 0; the pressure, the velocity (3 components) and
/// the tracer at each output time on the tetrahedra, `result.zarr` (`result/4` of dimension 3, its
/// tetrahedra those of the VTU files, every output time written) and `summary.json`: the tracer not
/// below zero, every interval balance closed to 1e-10 of its largest term, its amount growing, and
/// the flow in through the portal tracts and out through the central vein, balanced.
#[test]
fn run_of_a_3d_lobule_writes_vtu_and_summary() {
    let out = scratch("run_of_a_3d_lobule_writes_vtu_and_summary").join("out");
    let study = studies("lobules3d/small.study.json");
    let run = voxstrata(&[
        "run".to_string(),
        study.display().to_string(),
        "--out".to_string(),
        out.display().to_string(),
    ]);
    assert_success(&run);
    let lines: Vec<&str> = run.stdout.lines().collect();
    assert!(has_mesher_steps(&lines), "{}", run.stdout);
    let quality = lines
        .iter()
        .find(|l| l.starts_with("mesh: ") && l.contains("tetrahedra"))
        .unwrap_or_else(|| panic!("no quality line: {}", run.stdout));
    let tetrahedra: usize = quality["mesh: ".len()..]
        .split(' ')
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert!(!run.stdout.contains("result.zarr"), "{}", run.stdout);
    for file in [
        "pressure.vtu",
        "velocity.vtu",
        "tracer_0.vtu",
        "tracer_1.vtu",
        "tracer_2.vtu",
        "summary.json",
    ] {
        assert!(out.join(file).exists(), "{file}");
    }
    assert_eq!(number_of_cells(&out.join("tracer_2.vtu")), tetrahedra);
    assert_result_3d(&out, tetrahedra, 3);
    let data = assert_stored_flow(&out);
    // The zonation of the generated lobules at the vertices: 0 on the portal walls, 1 on the
    // central walls.
    let zonation = property(&data, "zonation");
    for (wall, value) in [("portal_wall", 0.0), ("central_wall", 1.0)] {
        let tag = data.mesh.tags.iter().find(|t| t.name == wall).unwrap();
        let largest = (tag.facets.iter())
            .map(|&v| (zonation.values[v as usize] - value).abs())
            .fold(0.0, f64::max);
        eprintln!("zonation on {wall}: at most {largest:e} from {value}");
        // The walls of the mesh lie within the mesher's tolerance of the analytic ones.
        assert!(largest < 0.01, "{wall}: {largest}");
    }
    assert_eq!(property(&data, "mesh.volume").units, "um^3");
    let header = String::from_utf8_lossy(&std::fs::read(out.join("velocity.vtu")).unwrap())
        .split("<AppendedData")
        .next()
        .unwrap()
        .to_string();
    let velocity = header
        .find("Name=\"velocity\"")
        .map(|at| &header[at..at + header[at..].find('>').unwrap()])
        .unwrap_or_else(|| panic!("no velocity array: {header}"));
    assert!(velocity.contains("NumberOfComponents=\"3\""), "{velocity}");
    let summary = summary_json(&out);
    assert_tracer(&out, &summary, 3);
    let flows = &summary["perfusion"]["tag_flows"];
    let (portal, central) = (
        flows["portal_wall"].as_f64().unwrap(),
        flows["central_wall"].as_f64().unwrap(),
    );
    eprintln!("{tetrahedra} tetrahedra, flows {flows}");
    assert!(portal > 0.0 && central < 0.0, "{flows}");
    assert!((portal + central).abs() <= 1e-8 * portal, "{flows}");
}

/// `voxstrata run` of the tracer study with perfusion on the small 3D lobule, shortened to 5 s
/// (outputs at 0, 2.5 and 5 s), on one process and on two: the same output times, and
/// `l2_norm`, `total_mass`, the flows through the portal tracts and the central vein and every
/// term of the mass balances within 1e-10 relative (the bounds of the 2D twin,
/// `two_ranks_match_one_with_perfusion`).
#[test]
fn two_ranks_match_one_3d() {
    let dir = scratch("two_ranks_match_one_3d");
    let study = variant(
        &studies("lobules3d/small.study.json"),
        &dir,
        "short",
        |doc| {
            doc["time"]["end"] = Value::from(5.0);
            doc["time"]["outputs"] = serde_json::json!([0.0, 2.5, 5.0]);
        },
    );
    let args = |out: &Path| {
        [
            "run".to_string(),
            study.display().to_string(),
            "--out".to_string(),
            out.display().to_string(),
        ]
    };
    let serial = dir.join("serial");
    let started = Instant::now();
    assert_success(&voxstrata(&args(&serial)));
    eprintln!("1 process: {:.1} s", started.elapsed().as_secs_f64());
    let parallel = dir.join("parallel");
    let started = Instant::now();
    let Some(run) = voxstrata_parallel(2, &args(&parallel)) else {
        return;
    };
    assert_success(&run);
    eprintln!("2 processes: {:.1} s", started.elapsed().as_secs_f64());
    for name in ["pressure.vtu", "velocity.vtu", "tracer_2.vtu"] {
        assert!(parallel.join(name).exists(), "{name}");
    }
    let [times_1, l2_norm_1, total_mass_1] = summary(&serial, "tracer");
    let [times_2, l2_norm_2, total_mass_2] = summary(&parallel, "tracer");
    assert_eq!(times_1, [0.0, 2.5, 5.0]);
    assert_eq!(times_1, times_2);
    // The tracer starts at zero: no relative difference at t = 0.
    let l2_norm = max_relative_difference(&l2_norm_1[1..], &l2_norm_2[1..]);
    let total_mass = max_relative_difference(&total_mass_1[1..], &total_mass_2[1..]);
    let flows = |out: &Path| {
        let flows = summary_json(out)["perfusion"]["tag_flows"].clone();
        ["portal_wall", "central_wall"].map(|tag| flows[tag].as_f64().unwrap())
    };
    let flow = max_relative_difference(&flows(&serial), &flows(&parallel));
    let balance =
        max_balance_difference(&balances(&serial, "tracer"), &balances(&parallel, "tracer"));
    eprintln!(
        "relative differences, 2 processes against 1: l2_norm {l2_norm:e}, \
         total_mass {total_mass:e}, flow {flow:e}, mass_balance {balance:e}"
    );
    assert!(l2_norm < 1e-10, "{l2_norm_1:?}\n{l2_norm_2:?}");
    assert!(total_mass < 1e-10, "{total_mass_1:?}\n{total_mass_2:?}");
    assert!(flow < 1e-10, "{flow}");
    assert!(balance < 1e-10, "{balance:e}");
    // The stored flow, gathered from 2 processes, is that of one.
    let one = assert_stored_flow(&serial).flow.unwrap();
    let two = assert_stored_flow(&parallel).flow.unwrap();
    let pressure = relative_difference(&one.pressure, &two.pressure);
    let velocity = relative_difference(&one.velocity, &two.velocity);
    eprintln!("stored flow, 2 processes against 1: pressure {pressure:e}, velocity {velocity:e}");
    assert!(
        pressure < 1e-10 && velocity < 1e-10,
        "{pressure:e}, {velocity:e}"
    );
}

/// `voxstrata run` of a tracer diffusing from the portal tracts of the small 3D lobule, without
/// perfusion: exit code 0, the field at each output time, `result.zarr` (without `flow` and
/// `vessels`) and `summary.json` (no flow), the tracer not below zero, its amount growing, every
/// interval balance closed to 1e-10 of its largest term.
#[test]
fn run_of_a_3d_lobule_without_perfusion_writes_vtu_and_summary() {
    let dir = scratch("run_of_a_3d_lobule_without_perfusion_writes_vtu_and_summary");
    let study = variant(
        &studies("lobules3d/small.study.json"),
        &dir,
        "diffusion",
        |doc| {
            doc.as_object_mut().unwrap().remove("perfusion");
            doc["fields"][0]["advection"] = Value::from(false);
            doc["time"] = serde_json::json!({"end": 2.0, "dt": 0.5, "adaptive": false,
                                             "outputs": [0.0, 1.0, 2.0]});
        },
    );
    let out = dir.join("out");
    let run = voxstrata(&[
        "run".to_string(),
        study.display().to_string(),
        "--out".to_string(),
        out.display().to_string(),
    ]);
    assert_success(&run);
    for index in 0..3 {
        assert!(out.join(format!("tracer_{index}.vtu")).exists(), "{index}");
    }
    for file in ["pressure.vtu", "velocity.vtu"] {
        assert!(!out.join(file).exists(), "{file}");
    }
    assert_result_3d(&out, number_of_cells(&out.join("tracer_2.vtu")), 3);
    // Neither flow nor vessel trees: the group of each is absent.
    let store = out.join(simulation::RESULT_STORE);
    let data = simulation::read_result(&store).unwrap();
    assert_eq!((data.flow, data.vessels), (None, None));
    for group in ["flow", "vessels"] {
        assert!(!store.join(group).exists(), "{group}");
    }
    let summary = summary_json(&out);
    assert!(summary.get("perfusion").is_none(), "{summary}");
    assert_tracer(&out, &summary, 3);
}

/// Asserts of `result.zarr` of a finished 3D run in `out` of `tetrahedra` tetrahedra and
/// `outputs` output times: `result/4` of dimension 3, complete, its mesh of as many tetrahedra
/// (`[N, 4]`) on vertices of three coordinates, the faces of the walls tagged (`[k, 3]`), and the
/// tracer and its extent at every output time.
fn assert_result_3d(out: &Path, tetrahedra: usize, outputs: usize) {
    let data = simulation::read_result(&out.join(simulation::RESULT_STORE)).unwrap();
    let meta = &data.meta;
    assert_eq!((meta.version.as_str(), meta.dimension), ("result/4", 3));
    assert_eq!((meta.written, meta.complete), (outputs, true));
    assert_eq!(data.mesh.dimension, 3);
    assert_eq!(data.mesh.cell_count(), tetrahedra);
    assert_eq!(data.mesh.cells.len(), 4 * tetrahedra);
    assert_eq!(data.mesh.vertices.len(), 3 * data.mesh.vertex_count());
    for wall in ["portal_wall", "central_wall"] {
        let tag = data.mesh.tags.iter().find(|t| t.name == wall).unwrap();
        assert_eq!(tag.dim, 2, "{wall}");
        assert!(
            !tag.facets.is_empty() && tag.facets.len() % 3 == 0,
            "{wall}"
        );
    }
    let (id, values) = &data.fields[0];
    assert_eq!(id, "tracer");
    assert_eq!(values.len(), outputs * data.mesh.vertex_count());
    let extent = &data.extents.fields[0].1;
    assert!(extent.iter().all(|x| x.is_finite()), "{extent:?}");
}

/// Asserts of the tracer of a run of the small 3D lobule in `out` with the summary `summary` and
/// `outputs` output times: its minimum at every output is at least 0.0, every interval balance
/// after the first closes to 1e-10 of its largest term, and its amount increases.
fn assert_tracer(out: &Path, summary: &Value, outputs: usize) {
    let (minimum, _) = minima(out, &["tracer"], outputs, false);
    assert!(minimum >= 0.0, "tracer minimum {minimum:e}");
    let field = &summary["fields"]["tracer"];
    let balances = field["mass_balance"].as_array().unwrap();
    assert_eq!(balances.len(), outputs);
    assert!(balances[0].is_null());
    for (k, b) in balances.iter().enumerate().skip(1) {
        let (residual, scale) = residual(b);
        assert!(
            residual.abs() <= 1e-10 * scale,
            "output {k}: {residual:e} of {scale:e}: {b}"
        );
    }
    let mass = numbers(&field["total_mass"]);
    assert!(mass.windows(2).all(|m| m[1] > m[0]), "{mass:?}");
}

/// `voxstrata run` of the small 3D lobule study with raster output: refused before anything is
/// meshed or written (the raster of `result/4` is 2D only), exit code 1 with the error naming
/// `result.raster`, not a panic.
#[test]
fn raster_output_of_a_3d_run_is_refused() {
    let dir = scratch("raster_output_of_a_3d_run_is_refused");
    let study = variant(
        &studies("lobules3d/small.study.json"),
        &dir,
        "raster",
        |doc| doc["result"] = serde_json::json!({"raster": {"um_per_px": 2.0, "levels": 1}}),
    );
    let out = dir.join("out");
    let run = voxstrata(&[
        "run".to_string(),
        study.display().to_string(),
        "--out".to_string(),
        out.display().to_string(),
    ]);
    assert_eq!(run.status.unwrap().code(), Some(1), "{}", run.stderr);
    assert!(run.stderr.contains("result.raster"), "{}", run.stderr);
    assert!(run.stderr.contains("3D"), "{}", run.stderr);
    assert!(!run.stderr.contains("panicked"), "{}", run.stderr);
    assert!(!out.exists(), "{}", out.display());
}

/// `voxstrata mesh` of a scene of vessel trees writes `terminals.json`: one row per terminal of
/// the synthetic set, in the order of the trees, each with the place and area of the terminal
/// itself and the radius and meshed face area of the bead which stands in for it.
///
/// The cutoff is above every vessel of the fixture, so the mesh is the three beads alone: the
/// file is what this test is about, and meshing the walls as well would cost it a minute.
#[test]
fn mesh_writes_the_terminal_table_of_a_vessels_scene() {
    let dir = scratch("mesh_writes_the_terminal_table_of_a_vessels_scene");
    let set = dir.join("set");
    vessels::fixture::write_fixture(&set, 1, vessels::fixture::FixtureSchema::Regenerated).unwrap();
    let scene = dir.join("scene.json");
    std::fs::write(
        &scene,
        serde_json::to_string(&serde_json::json!({
            "version": "scene/1",
            "dimension": 3,
            "units": {"length": "um"},
            "mesh": {
                "format": "vessels",
                "path": set.display().to_string(),
                "bounds_um": [[-5000.0, -5000.0, -5000.0], [315000.0, 25000.0, 8000.0]],
                "radius_cutoff_um": 1e6,
                "size": {"wall_um": 400.0, "interior_um": 10000.0, "bead_um": 500.0}
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let out = dir.join("out");
    let run = voxstrata(&mesh_args(&scene, &out));
    assert_success(&run);

    let table = read_json(&out.join("terminals.json"));
    let rows = table.as_array().unwrap();
    let trees: Vec<&str> = rows.iter().map(|r| r["tree"].as_str().unwrap()).collect();
    assert_eq!(trees, ["A", "P", "V"]);
    for row in rows {
        assert_eq!(row["bead_radius_um"].as_f64().unwrap(), 500.0, "{row}");
        assert!(row["unmeshed_branch"].as_bool().unwrap(), "{row}");
        assert_eq!(row["at_um"].as_array().unwrap().len(), 3, "{row}");
        assert!(row["disc_area_mm2"].as_f64().unwrap() > 0.0, "{row}");
        assert!(row["bead_area_mm2"].as_f64().unwrap() > 0.0, "{row}");
    }
}

/// `voxstrata mesh` of a scene whose terminals are points writes the anatomy the mesh no longer
/// holds: `vessels.vtp`, the trees as polylines a viewer can draw as tubes, and `terminals.vtu`,
/// the terminals as points with the pressure and the flow their files state.
///
/// The cutoff is above every vessel and the terminals are points, so nothing is carved at all
/// and the mesh is the block: the files are what this test is about.
#[test]
fn mesh_writes_the_trees_and_the_terminals_of_a_vessels_scene() {
    let dir = scratch("mesh_writes_the_trees_and_the_terminals_of_a_vessels_scene");
    let set = dir.join("set");
    vessels::fixture::write_fixture(&set, 1, vessels::fixture::FixtureSchema::Regenerated).unwrap();
    let scene = dir.join("scene.json");
    std::fs::write(
        &scene,
        serde_json::to_string(&serde_json::json!({
            "version": "scene/1",
            "dimension": 3,
            "units": {"length": "um"},
            "mesh": {
                "format": "vessels",
                "path": set.display().to_string(),
                "bounds_um": [[-5000.0, -5000.0, -5000.0], [315000.0, 25000.0, 8000.0]],
                "radius_cutoff_um": 1e6,
                "terminals": "points",
                "size": {"wall_um": 400.0, "interior_um": 10000.0}
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let out = dir.join("out");
    let run = voxstrata(&mesh_args(&scene, &out));
    assert_success(&run);

    // One line per segment of all four trees, the biliary one among them.
    let vtp = std::fs::read_to_string(out.join("vessels.vtp")).unwrap();
    assert!(vtp.contains("NumberOfLines=\"4\""), "{}", &vtp[..400]);
    for name in ["tree", "radius_um", "meshed", "pressure_Pa"] {
        assert!(
            vtp.contains(&format!("Name=\"{name}\"")),
            "{name} missing from vessels.vtp"
        );
    }

    // One vertex cell per row of the terminal table, which the biliary tree has no part in.
    let rows = read_json(&out.join("terminals.json"));
    let rows = rows.as_array().unwrap();
    assert_eq!(rows.len(), 3);
    let vtu = std::fs::read_to_string(out.join("terminals.vtu")).unwrap();
    assert!(vtu.contains("NumberOfCells=\"3\""), "{}", &vtu[..400]);
    // On the points, not the cells: ParaView's Glyph carries point data onto the glyph it draws.
    let (_, after) = vtu.split_once("<PointData>").expect("point data");
    let (point_data, _) = after.split_once("</PointData>").expect("point data");
    for name in [
        "tree",
        "radius_um",
        "pressure_Pa",
        "flow_um3_per_s",
        "inside_block",
    ] {
        assert!(
            point_data.contains(&format!("Name=\"{name}\"")),
            "{name} is no point array of terminals.vtu"
        );
    }

    // Points carve no bead, and the fixture states a pressure for its inflow trees only.
    for row in rows {
        assert!(row.get("bead_radius_um").is_none(), "{row}");
        assert!(row.get("bead_area_mm2").is_none(), "{row}");
        assert!(row["flow_um3_per_s"].as_f64().unwrap() > 0.0, "{row}");
        // The block of this scene holds every terminal of the fixture.
        assert_eq!(row["inside_block"], serde_json::json!(true), "{row}");
    }
    assert!(
        rows[0]["pressure_pa"].as_f64().unwrap() > 0.0,
        "{}",
        rows[0]
    );
    assert!(rows[2].get("pressure_pa").is_none(), "{}", rows[2]);
}

/// A study of a tracer without perfusion in `dir` on the vessel trees of `vessels_10`, the cutoff
/// above every vessel and the terminals points, so that the mesh is the block, coarse, and every
/// segment still in the trees: the study file and its scene.
fn vessels_study(dir: &Path) -> (PathBuf, PathBuf) {
    let original = studies("vessels/vessels_10.scene.json");
    let mut scene = read_json(&original);
    let mesh = &mut scene["mesh"];
    let set = original.with_file_name(mesh["path"].as_str().unwrap());
    mesh["path"] = Value::from(set.display().to_string());
    mesh["radius_cutoff_um"] = Value::from(1e6);
    mesh["terminals"] = Value::from("points");
    mesh["size"] = serde_json::json!({"wall_um": 20000.0, "interior_um": 20000.0});
    let scene_path = dir.join("vessels.scene.json");
    std::fs::write(&scene_path, scene.to_string()).unwrap();
    let study = dir.join("vessels.study.json");
    std::fs::write(
        &study,
        serde_json::json!({
            "version": "study/1",
            "scene": scene_path.display().to_string(),
            "fields": [{"id": "tracer", "diffusion": 700.0, "decay": 0.0, "source": 0.0,
                        "porosity": 0.15, "advection": false, "initial": 1.0,
                        "boundaries": []}],
            "time": {"end": 1.0, "dt": 1.0, "adaptive": false, "outputs": [0.0, 1.0]},
            "mesh": {"refinements": 0}
        })
        .to_string(),
    )
    .unwrap();
    (study, scene_path)
}

/// `voxstrata run` of the study of [`vessels_study`] on 2 processes writes the vessel trees of 1,
/// byte for byte (process 0 meshes the scene and writes them).
#[test]
fn vessels_alike_on_two_processes() {
    let dir = scratch("vessels_alike_on_two_processes");
    let (study, _) = vessels_study(&dir);
    let args = |out: &Path| {
        [
            "run".to_string(),
            study.display().to_string(),
            "--out".to_string(),
            out.display().to_string(),
        ]
    };
    let (one, two) = (dir.join("one"), dir.join("two"));
    assert_success(&voxstrata(&args(&one)));
    let Some(run) = voxstrata_parallel(2, &args(&two)) else {
        return;
    };
    assert_success(&run);
    let vessels =
        |out: &Path| common::files_below(&out.join(simulation::RESULT_STORE).join("vessels"));
    let (a, b) = (vessels(&one), vessels(&two));
    assert!(a.len() >= 5, "{} files", a.len());
    assert!(
        a == b,
        "the vessel trees of 2 processes differ from those of 1"
    );
}

/// `voxstrata run` of a study on the vessel trees of `vessels_10` writes the trees into
/// `result.zarr`, the segments of `vessels.vtp` of `voxstrata mesh` of the same scene: as many,
/// each with its two nodes and its radius (um) and its tree, `trees` naming the four trees in the
/// order of the set.
///
/// The cutoff is above every vessel and the terminals are points, so nothing is carved and the
/// mesh is the block, coarse: every segment is still in the trees, which are what this test is
/// about.
#[test]
fn run_writes_the_vessel_trees_of_a_vessels_scene() {
    let dir = scratch("run_writes_the_vessel_trees_of_a_vessels_scene");
    let (study, scene_path) = vessels_study(&dir);
    let out = dir.join("run");
    let run = |args: Vec<String>| assert_success(&voxstrata(&args));
    run(vec![
        "run".to_string(),
        study.display().to_string(),
        "--out".to_string(),
        out.display().to_string(),
    ]);
    let meshed = dir.join("mesh");
    run(mesh_args(&scene_path, &meshed));

    let data = simulation::read_result(&out.join(simulation::RESULT_STORE)).unwrap();
    let vessels = data
        .vessels
        .as_ref()
        .expect("the vessel trees of a vessels scene");
    // The root attributes name the group; its attribute `trees` names the trees, not the array
    // `vessels/tree`.
    assert!(data.meta.vessels && !data.meta.flow);
    let store = out.join(simulation::RESULT_STORE);
    let group = read_json(&store.join("vessels/zarr.json"));
    assert_eq!(
        group["attributes"]["trees"],
        serde_json::json!(["A", "P", "V", "B"])
    );
    let array = read_json(&store.join("vessels/tree/zarr.json"));
    assert!(array["attributes"].get("trees").is_none(), "{array}");
    let vtp = meshed.join("vessels.vtp");
    let positions = ascii_array(&vtp, "Position");
    let n = positions.len() / 6;
    assert!(n > 10, "{n} segments");
    assert_eq!(vessels.trees, ["A", "P", "V", "B"]);
    assert_eq!(vessels.radius.len(), n);
    assert_eq!(vessels.tree.len(), n);
    for (k, node) in positions.as_chunks::<3>().0.iter().enumerate() {
        let stored = if k % 2 == 0 {
            &vessels.start
        } else {
            &vessels.end
        };
        assert_eq!(
            &stored[3 * (k / 2)..3 * (k / 2) + 3],
            node,
            "segment {}",
            k / 2
        );
    }
    let radius: Vec<f64> = ascii_array(&vtp, "radius_um")
        .into_iter()
        .step_by(2)
        .collect();
    assert_eq!(vessels.radius, radius);
    // `vessels.vtp` numbers the trees A, P, V, B from 0, the order of `trees` here.
    let tree: Vec<u8> = ascii_array(&vtp, "tree").iter().map(|&t| t as u8).collect();
    assert_eq!(vessels.tree, tree);
    // The porosity of the lumina the cutoff left in the tissue, per coarse element as the mesh's
    // cells.vtu has it, and the cells filling the block.
    let porosity = ascii_array(&meshed.join("cells.vtu"), "porosity");
    assert_eq!(property(&data, "mesh.porosity").values, porosity);
    assert!(porosity.iter().any(|&p| p < 1.0));
    // The volume of each tetrahedron of the mesh of `voxstrata mesh`, in the order of the coarse
    // elements (no refinement), as the run has it.
    let mesh_json = read_json(&meshed.join("mesh.json"));
    let point = |v: &Value| -> [f64; 3] { std::array::from_fn(|k| v[k].as_f64().unwrap()) };
    let vertices: Vec<[f64; 3]> = mesh_json["vertices"]
        .as_array()
        .unwrap()
        .iter()
        .map(point)
        .collect();
    let volumes: Vec<f64> = (mesh_json["tetrahedra"].as_array().unwrap().iter())
        .map(|t| {
            let [a, b, c, d] = std::array::from_fn(|k| vertices[t[k].as_u64().unwrap() as usize]);
            let e = |p: [f64; 3]| [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
            let (u, v, w) = (e(b), e(c), e(d));
            let cross = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            (cross[0] * w[0] + cross[1] * w[1] + cross[2] * w[2]).abs() / 6.0
        })
        .collect();
    let d = relative_difference(&property(&data, "mesh.volume").values, &volumes);
    assert!(
        d < 1e-12,
        "mesh.volume against the tetrahedra of mesh.json: {d:e}"
    );
    for letter in 0..4 {
        assert!(
            vessels.tree.contains(&letter),
            "no segment of {}",
            vessels.trees[letter as usize]
        );
    }
}

/// A 3D lobule scene which the generator refuses (vessels of 20 um radius 100 um apart, 60 um
/// between their walls, less than the 70 um of `2 wall_um`) in a study on two processes: process
/// 0 meshes alone, and both end with exit code 1 and the error, none waiting for the other, and
/// nothing written.
#[test]
fn failure_of_a_3d_lobule_on_process_0_stops_all() {
    let dir = scratch("failure_of_a_3d_lobule_on_process_0_stops_all");
    let mut scene = read_json(&studies("lobules3d/small.scene.json"));
    let mesh = &mut scene["mesh"];
    mesh["size"] = serde_json::json!({"wall_um": 35.0, "interior_um": 40.0});
    mesh["centre"]["radius_um"] = Value::from(20.0);
    mesh["corner"]["radius_um"] = Value::from(20.0);
    std::fs::write(dir.join("scene.json"), scene.to_string()).unwrap();
    let mut study = read_json(&studies("lobules3d/small.study.json"));
    study["scene"] = Value::from(dir.join("scene.json").display().to_string());
    let path = dir.join("study.json");
    std::fs::write(&path, study.to_string()).unwrap();
    let out = dir.join("out");
    let Some(run) = voxstrata_parallel(
        2,
        &[
            "run".to_string(),
            path.display().to_string(),
            "--out".to_string(),
            out.display().to_string(),
        ],
    ) else {
        return;
    };
    assert_eq!(run.status.unwrap().code(), Some(1), "{}", run.stderr);
    for rank in 0..2 {
        let line = run
            .stderr
            .lines()
            .find(|l| l.starts_with(&format!("[rank {rank}] error:")))
            .unwrap_or_else(|| panic!("no error of rank {rank}: {}", run.stderr));
        assert!(line.contains("the walls of"), "{line}");
        assert!(line.contains("are 60.00 um apart"), "{line}");
    }
    assert!(!run.stderr.contains("panicked"), "{}", run.stderr);
    assert!(!out.exists(), "{}", out.display());
}
