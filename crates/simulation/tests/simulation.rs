//! Tests of the library: a simulation steps from output time to output time, and a mesh given in
//! its inputs replaces the meshing of the scene. nextest runs each test in its own process, so
//! every test initializes PETSc once. The agreement of the library with `voxstrata run` is a test
//! of the command line (`crates/voxstrata/tests/simulation.rs`), whose binary it runs.

use std::path::{Path, PathBuf};
use std::time::Instant;

use mesher::{GeneratedMesh, TaggedMesh, TetMesh};
use petsc::Petsc;
use simulation::{Inputs, OnEveryProcess, Simulation, Threads};

fn studies(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/studies")
        .join(path)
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

/// `summary.json` of `simulation` as `voxstrata run` writes it, without its wall times and threads.
fn summary_without_run_details(simulation: &Simulation) -> String {
    test_support::without_run_details(&serde_json::to_string_pretty(simulation.summary()).unwrap())
}

/// The simulation of `cells_toy/spt` shortened to 4 output times, the last at the end:
/// `next_output` returns the indices in order, the first at time 0 without a step, each at its
/// output time, then `None` without a step (the summary of the whole run complete), and `None`
/// again after it.
#[test]
fn next_output_visits_every_output() {
    c_cache();
    let mut inputs = Inputs::load(&studies("cells_toy/spt.study.json")).unwrap();
    let times = [0.0, 60.0, 120.0, 240.0];
    inputs.study.time.outputs = times.to_vec();
    inputs.study.time.end = 240.0;
    let petsc = Petsc::init(&[]).unwrap();
    let mut simulation = Simulation::new(
        &petsc,
        inputs,
        one_thread(&petsc),
        Instant::now(),
        &mut |_| {},
    )
    .unwrap();
    assert_eq!(simulation.output_times(), times);
    assert_eq!(simulation.time(), 0.0);
    assert_eq!(simulation.field_ids(), ["S", "P"]);
    let names = simulation.cell_value_names();
    assert!(names.iter().any(|n| n == "protein"), "{names:?}");
    let vertices = simulation.mesh().finest().depth_stratum(0).unwrap().len();
    for (index, &t) in times.iter().enumerate() {
        assert_eq!(simulation.next_output().unwrap(), Some(index));
        assert_eq!(simulation.time(), t);
        let summary = serde_json::to_value(simulation.summary()).unwrap();
        let recorded = summary["fields"]["S"]["times"].as_array().unwrap();
        assert_eq!(recorded.len(), index + 1);
        assert_eq!(recorded[index].as_f64(), Some(t));
        let amounts = summary["cells"]["amounts"]["T"].as_array().unwrap();
        assert_eq!(amounts.len(), index + 1);
        for field in 0..2 {
            assert_eq!(simulation.field_values(field).unwrap().len(), vertices);
        }
        let (elements, values) = simulation.cell_values().expect("a study with cells");
        assert!(!elements.is_empty());
        assert_eq!(values.len(), elements.len() * names.len());
        if index == 0 {
            // The initial state: the cells start from the model's values, the fields from 0.
            assert!(simulation.field_values(0).unwrap().contains(&0.0));
            assert_eq!(summary["cells"]["steps"].as_u64(), Some(0));
        }
    }
    let last = simulation.field_values(0).unwrap();
    assert_eq!(simulation.next_output().unwrap(), None);
    assert_eq!(simulation.time(), 240.0);
    assert_eq!(
        simulation.field_values(0).unwrap(),
        last,
        "no step after the last output"
    );
    let summary = serde_json::to_value(simulation.summary()).unwrap();
    assert!(summary["cells"]["steps"].as_u64().unwrap() > 0);
    let phases = summary["phases"].as_object().unwrap();
    assert_eq!(phases.len(), 6);
    assert!(phases["cells"].as_f64().unwrap() > 0.0);
    assert_eq!(simulation.next_output().unwrap(), None);
    assert_eq!(simulation.time(), 240.0);
}

/// A study whose first output time is after the start: the first `next_output` steps to it.
/// `write_vtu` writes the output time the simulation is at, and refuses any other.
#[test]
fn first_output_after_the_start_steps() {
    let mut inputs = Inputs::load(&studies("tissue_oxygen/study.json")).unwrap();
    inputs.study.time.outputs = vec![1.0, 2.0];
    inputs.study.time.end = 2.0;
    let out = Path::new(env!("CARGO_TARGET_TMPDIR")).join("first_output_after_the_start_steps");
    let _ = std::fs::remove_dir_all(&out);
    std::fs::create_dir_all(&out).unwrap();
    let refused = |simulation: &Simulation, index: usize| {
        let e = simulation.write_vtu(&out, index).unwrap_err();
        assert!(
            e.to_string()
                .contains(&format!("the simulation is not at the output time {index}")),
            "{e}"
        );
    };
    let petsc = Petsc::init(&[]).unwrap();
    let mut simulation = Simulation::new(
        &petsc,
        inputs,
        one_thread(&petsc),
        Instant::now(),
        &mut |_| {},
    )
    .unwrap();
    assert_eq!(simulation.time(), 0.0);
    assert!(simulation.cell_values().is_none());
    refused(&simulation, 0);
    assert_eq!(simulation.next_output().unwrap(), Some(0));
    assert_eq!(simulation.time(), 1.0);
    simulation.write_vtu(&out, 0).unwrap();
    assert!(out.join("oxygen_0.vtu").exists());
    refused(&simulation, 1);
    assert_eq!(simulation.next_output().unwrap(), Some(1));
    assert_eq!(simulation.time(), 2.0);
    refused(&simulation, 0);
    assert_eq!(simulation.next_output().unwrap(), None);
    assert_eq!(simulation.time(), 2.0);
}

/// The linear lobule study (shortened) on the mesh `voxstrata mesh` writes for its scene, read
/// back from its JSON, has the summary of the run which meshes the scene itself, bitwise.
#[test]
fn mesh_override_matches_generated() {
    c_cache();
    let load = || {
        let mut inputs = Inputs::load(&studies("lobules/linear.study.json")).unwrap();
        inputs.study.time.outputs = vec![0.0, 150.0, 300.0];
        inputs.study.time.end = 300.0;
        inputs
    };
    let petsc = Petsc::init(&[]).unwrap();
    // The summary and the log.
    let run = |inputs: Inputs| {
        let mut log = Vec::new();
        let mut simulation = Simulation::new(
            &petsc,
            inputs,
            one_thread(&petsc),
            Instant::now(),
            &mut |line| log.push(line.to_string()),
        )
        .unwrap();
        while simulation.next_output().unwrap().is_some() {}
        (summary_without_run_details(&simulation), log)
    };
    let (generated, log) = run(load());
    // The quality of the generated mesh, to the log only.
    assert_eq!(log.len(), 1, "{log:?}");
    assert!(
        log[0].starts_with("mesh: ") && log[0].contains("min angle"),
        "{log:?}"
    );
    let mut inputs = load();
    let (tagged, _) = mesh::mesh_serial(&petsc, &inputs.scene, &mut |_| {}).unwrap();
    // As `voxstrata mesh` writes `mesh.json` and a reader reads it.
    let json = serde_json::to_string(&tagged).unwrap();
    inputs.mesh = Some(serde_json::from_str(&json).unwrap());
    let (given, log) = run(inputs);
    assert_eq!(given, generated);
    assert!(log.is_empty(), "no generated mesh, nothing to log: {log:?}");
}

/// A mesh of the inputs of another dimension than the scene is an error on every process, before
/// anything is made (so before the mesh is used: hand-made meshes do): a tetrahedron in the linear
/// lobule study (2D), and two triangles with the small 3D lobule scene.
#[test]
fn input_mesh_dimension_must_match_the_scene() {
    c_cache();
    let petsc = Petsc::init(&[]).unwrap();
    let scene3 = contracts::Scene::load(studies("lobules3d/small.scene.json")).unwrap();
    let tag = |name: &str, dim| mesher::MeshTag {
        name: name.to_string(),
        value: 1,
        dim,
    };
    let tetrahedra = GeneratedMesh::Tetrahedra(TetMesh {
        tags: vec![tag("tissue", 3)],
        vertices: vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        tetrahedra: vec![[0, 1, 2, 3]],
        tetrahedron_tags: vec![0],
        faces: Vec::new(),
        face_tags: Vec::new(),
        cell_fields: Vec::new(),
    });
    let triangles = GeneratedMesh::Triangles(TaggedMesh {
        tags: vec![tag("tissue", 2)],
        vertices: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        triangles: vec![[0, 1, 2], [0, 2, 3]],
        triangle_tags: vec![0, 0],
        edges: Vec::new(),
        edge_tags: Vec::new(),
    });
    let fails = |inputs: Inputs, expected: &str| {
        let e = Simulation::new(
            &petsc,
            inputs,
            one_thread(&petsc),
            Instant::now(),
            &mut |_| {},
        )
        .err()
        .expect("a mesh of another dimension");
        assert!(e.downcast_ref::<OnEveryProcess>().is_some(), "{e:#}");
        assert!(format!("{e:#}").contains(expected), "{e:#}");
    };
    let mut inputs = Inputs::load(&studies("lobules/linear.study.json")).unwrap();
    inputs.mesh = Some(tetrahedra);
    fails(inputs, "the mesh of the inputs is 3D, the scene 2D");
    let mut inputs = Inputs::load(&studies("lobules/linear.study.json")).unwrap();
    inputs.scene = scene3;
    inputs.mesh = Some(triangles);
    fails(inputs, "the mesh of the inputs is 2D, the scene 3D");
}

/// Inputs built in memory (as the browser build builds them from JSON) are checked before
/// anything is made, with errors which every process has: a study with cells but no cell model,
/// a study without fields (whose time would be no field's), output times changed in code which
/// `study/1` refuses (an end after the last), and a map the scene does not have.
#[test]
fn invalid_inputs_fail_on_every_process() {
    let petsc = Petsc::init(&[]).unwrap();
    let mut inputs = Inputs::load(&studies("cells_toy/spt.study.json")).unwrap();
    inputs.model_sbml = None;
    let e = Simulation::new(
        &petsc,
        inputs,
        one_thread(&petsc),
        Instant::now(),
        &mut |_| {},
    )
    .err()
    .expect("no cell model");
    assert!(e.downcast_ref::<OnEveryProcess>().is_some(), "{e:#}");
    assert!(
        format!("{e:#}").contains("the inputs have no cell model"),
        "{e:#}"
    );

    let mut inputs = Inputs::load(&studies("tissue_oxygen/study.json")).unwrap();
    inputs.study.fields.clear();
    let e = Simulation::new(
        &petsc,
        inputs,
        one_thread(&petsc),
        Instant::now(),
        &mut |_| {},
    )
    .err()
    .expect("no fields");
    assert!(e.downcast_ref::<OnEveryProcess>().is_some(), "{e:#}");
    assert!(
        format!("{e:#}").contains("the study has no fields"),
        "{e:#}"
    );

    let mut inputs = Inputs::load(&studies("tissue_oxygen/study.json")).unwrap();
    inputs.study.time.outputs = vec![0.0, 1.0];
    inputs.study.time.end = 2.0;
    let e = Simulation::new(
        &petsc,
        inputs,
        one_thread(&petsc),
        Instant::now(),
        &mut |_| {},
    )
    .err()
    .expect("an end after the last output time");
    assert!(e.downcast_ref::<OnEveryProcess>().is_some(), "{e:#}");
    assert_eq!(
        format!("{e:#}"),
        "invalid study: time.outputs must end at time.end 2, got 1"
    );

    let mut inputs = Inputs::load(&studies("lobule_toy/study.json")).unwrap();
    inputs.scene.maps.clear();
    let e = Simulation::new(
        &petsc,
        inputs,
        one_thread(&petsc),
        Instant::now(),
        &mut |_| {},
    )
    .err()
    .expect("a map the scene does not have");
    assert!(e.downcast_ref::<OnEveryProcess>().is_some(), "{e:#}");
    assert!(format!("{e:#}").starts_with("invalid study: "), "{e:#}");
}
