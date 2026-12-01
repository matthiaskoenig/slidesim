//! End to end tests of 3D lobules through the binary: `slidesim mesh` of a 3D scene (its
//! `mesh.json`, `mesh.vtu`, `faces.vtu` and `quality.json`), `faces.vtu` of a 2D scene, and
//! `slidesim run` of a 3D study, which meshes and then stops at the solvers (2D only), on one
//! process and, for an error of the generator, on two.

mod common;

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use common::{assert_success, mesh_args, slidesim, slidesim_parallel, vtu_array, vtu_names};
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

/// The steps of the 3D mesher which `slidesim mesh` and `slidesim run` print, in order.
const MESHER_STEPS: [&str; 6] = [
    "meshing: background box: ",
    "meshing: adapted: ",
    "meshing: cut 1 of 2: ",
    "meshing: cut 2 of 2: ",
    "meshing: tagged: ",
    "meshing: quality: ",
];

/// Whether `lines` start with one line per step of the 3D mesher, each with its seconds.
fn has_mesher_steps(lines: &[&str]) -> bool {
    lines.len() >= MESHER_STEPS.len()
        && (MESHER_STEPS.iter().zip(lines))
            .all(|(step, line)| line.starts_with(step) && line.ends_with(" s)"))
}

/// `slidesim mesh` of the small 3D lobule scene: a line per step of the mesher, then one line
/// of the quality of its tetrahedra; the `TetMesh` with the tags of the scene, its quality (one
/// piece, the walls within the tolerance), `mesh.vtu` of its tetrahedra (a cell array per volume
/// tag) and `faces.vtu` of its tagged faces, an array per face tag.
#[test]
fn mesh_writes_a_3d_lobule() {
    let out = scratch("mesh_writes_a_3d_lobule").join("out");
    let run = slidesim(&mesh_args(&studies("lobules3d/small.scene.json"), &out));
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
    assert_success(&slidesim(&mesh_args(&studies("lobules/scene.json"), &out)));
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

/// `slidesim run` of a tracer study with perfusion on the small 3D lobule scene: it meshes (the
/// steps of the mesher and the quality line of the tetrahedra), reads the zonation of the 3D
/// lobules, and stops at the solvers, which are 2D only, with exit code 1 and the error, not a
/// panic, before it writes anything.
#[test]
fn run_of_a_3d_lobule_stops_at_the_solver() {
    let out = scratch("run_of_a_3d_lobule_stops_at_the_solver").join("out");
    let study = studies("lobules3d/small.study.json");
    let run = slidesim(&[
        "run".to_string(),
        study.display().to_string(),
        "--out".to_string(),
        out.display().to_string(),
    ]);
    assert_eq!(run.status.unwrap().code(), Some(1), "{}", run.stderr);
    let lines: Vec<&str> = run.stdout.lines().collect();
    assert!(has_mesher_steps(&lines), "{}", run.stdout);
    assert!(
        lines
            .iter()
            .any(|l| l.starts_with("mesh: ") && l.contains("tetrahedra")),
        "{}",
        run.stdout
    );
    assert!(
        run.stderr
            .contains("meshes of dimension 3 (only dimension 2 is supported)"),
        "{}",
        run.stderr
    );
    assert!(!run.stderr.contains("panicked"), "{}", run.stderr);
    // It stops before the output directory is made: no partial output.
    assert!(!out.exists(), "{}", out.display());
}

/// `slidesim mesh` of a scene of vessel trees writes `terminals.json`: one row per terminal of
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
    let run = slidesim(&mesh_args(&scene, &out));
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

/// `slidesim mesh` of a scene whose terminals are points writes the anatomy the mesh no longer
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
    let run = slidesim(&mesh_args(&scene, &out));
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
    let started = Instant::now();
    let Some(run) = slidesim_parallel(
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
    assert!(started.elapsed() < Duration::from_secs(120));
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
