//! End to end tests of `voxstrata run`: the binary as a user runs it, on one process and under
//! `mpiexec`, on `testdata/studies/tissue_oxygen` (oxygen from the vessel walls of
//! `tissue_small.msh`) and `testdata/studies/lobule_toy` (a tracer carried by the Darcy flow
//! between two holes, with a map), and with cell models on `testdata/studies/cells_toy`. The
//! binary runs without `LD_LIBRARY_PATH`: it finds PETSc and libCEED by its rpath. The cell
//! models are compiled into a cache in the target directory (`SBMLSIM_C_CACHE`).

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

use common::{
    Files, assert_stored_flow, assert_success, balances, c_cache, cells_by_centroid, finished,
    max_balance_difference, max_relative_difference, mesh_args, numbers, points_by_position,
    property, relative_difference, scale, store_files, summary, summary_json, variant, voxstrata,
    voxstrata_parallel, voxstrata_parallel_with_env, voxstrata_with_env, vtu_array,
};
use serde_json::Value;
use test_support::{Run, run_with_timeout};

/// The output times of the study.
const OUTPUTS: [f64; 4] = [0.0, 10.0, 30.0, 60.0];

fn study() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/tissue_oxygen/study.json")
}

/// An empty directory for the files of the test `name`.
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("cli")
        .join(name);
    if dir.exists() {
        std::fs::remove_dir_all(&dir).unwrap();
    }
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// `voxstrata run <study> --out <out> -- <petsc_options>`, without `LD_LIBRARY_PATH`.
fn args(study: &Path, out: &Path, petsc_options: &[&str]) -> Vec<String> {
    let mut args = vec![
        "run".to_string(),
        study.display().to_string(),
        "--out".to_string(),
        out.display().to_string(),
    ];
    if !petsc_options.is_empty() {
        args.push("--".to_string());
        args.extend(petsc_options.iter().map(|o| o.to_string()));
    }
    args
}

/// Whether the stderr of an `mpiexec` run tells of `MPI_Abort` (Open MPI writes `MPI_ABORT was
/// invoked`, MPICH `application called MPI_Abort`).
fn aborted(stderr: &str) -> bool {
    stderr.to_lowercase().contains("mpi_abort")
}

/// A copy of the tissue_oxygen study in `dir` with `refinements` mesh refinements and the other
/// settings of the original (the full study is too slow for the debug build of PETSc).
fn coarse_study(dir: &Path, refinements: u32) -> PathBuf {
    let mut doc: Value = serde_json::from_str(&std::fs::read_to_string(study()).unwrap()).unwrap();
    doc["scene"] = Value::from(study().with_file_name("scene.json").display().to_string());
    doc["mesh"]["refinements"] = Value::from(refinements);
    let path = dir.join("coarse_study.json");
    std::fs::write(&path, doc.to_string()).unwrap();
    path
}

/// The two field study of the toy slide with cells, whose field ids are `S` and `P`.
fn spt_study() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/cells_toy/spt.study.json")
}

fn lobule_study() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/lobule_toy/study.json")
}

/// The centre of the central hole of `lobule_toy.msh`, um.
const CENTRAL: [f64; 2] = [310.0, 310.0];

/// The names of the point data arrays of the `.vtu` file `path`.
fn point_data(path: &Path) -> Vec<String> {
    let bytes = std::fs::read(path).unwrap();
    let text = String::from_utf8_lossy(&bytes);
    let start = text.find("<PointData>").expect("point data");
    let end = start
        + text[start..]
            .find("</PointData>")
            .expect("end of point data");
    text[start..end]
        .split("Name=\"")
        .skip(1)
        .map(|rest| rest[..rest.find('"').unwrap()].to_string())
        .collect()
}

/// A time integration the integral cannot follow, chosen by PETSc options (another TS type, a
/// BDF order above 2): the run goes on to the end, with a note in the log and `null` for the
/// mass balances, which follow the steps of BDF of order 1 and 2.
#[test]
fn other_time_integration_runs_without_balance() {
    for (name, options) in [
        ("cn", ["-oxygen_ts_type", "cn"]),
        ("bdf_order_3", ["-oxygen_ts_bdf_order", "3"]),
    ] {
        let out = scratch(&format!(
            "other_time_integration_runs_without_balance_{name}"
        ));
        let run = voxstrata(&args(&coarse_study(&out, 1), &out, &options));
        assert_success(&run);
        let notes: Vec<&str> = run
            .stdout
            .lines()
            .filter(|line| line.contains("no mass balance"))
            .collect();
        assert_eq!(notes.len(), 1, "{name}: {}", run.stdout);
        assert!(notes[0].starts_with("field 'oxygen': "), "{}", notes[0]);
        println!("{}", notes[0]);
        let [times, _, _] = summary(&out, "oxygen");
        assert_eq!(times, OUTPUTS, "{name}");
        assert!(
            balances(&out, "oxygen").iter().all(Option::is_none),
            "{name}: {:?}",
            balances(&out, "oxygen")
        );
    }
}

/// Backward Euler is a time integration the integral does follow (order 1 keeps the two history
/// points of order 2 and takes `a_2 = 0`), so the run has its mass balances as under order 2 and
/// says nothing about leaving them out.
#[test]
fn backward_euler_keeps_the_mass_balance() {
    let out = scratch("backward_euler_keeps_the_mass_balance");
    let options = ["-oxygen_ts_bdf_order", "1"];
    let run = voxstrata(&args(&coarse_study(&out, 1), &out, &options));
    assert_success(&run);
    assert!(!run.stdout.contains("no mass balance"), "{}", run.stdout);
    let [times, _, _] = summary(&out, "oxygen");
    assert_eq!(times, OUTPUTS);
    let balances = balances(&out, "oxygen");
    // The first output is the start, which no interval ends at.
    assert!(balances[0].is_none(), "{balances:?}");
    assert!(balances[1..].iter().all(Option::is_some), "{balances:?}");
}

/// The term `name` of the balance `terms` (see [`balances`]).
fn term(terms: &[(String, f64)], name: &str) -> f64 {
    terms
        .iter()
        .find(|(n, _)| n == name)
        .unwrap_or_else(|| panic!("no {name} in {terms:?}"))
        .1
}

/// Asserts that the balance `terms` closes, `storage_rate = source + inflows + exchange +
/// positivity - advection_defect`, within 1e-8 of its largest term.
fn assert_closes(terms: &[(String, f64)]) {
    let inflows: f64 = terms
        .iter()
        .filter(|(name, _)| {
            [".advective", ".diffusive", ".resupply"]
                .iter()
                .any(|part| name.ends_with(part))
        })
        .map(|(_, x)| x)
        .sum();
    let residual = term(terms, "storage_rate")
        - term(terms, "source")
        - inflows
        - term(terms, "exchange")
        - term(terms, "positivity")
        + term(terms, "advection_defect");
    assert!(
        residual.abs() <= 1e-8 * scale(terms),
        "residual {residual:e}: {terms:?}"
    );
}

#[test]
fn lobule_toy_flows_from_portal_to_central() {
    let out = scratch("lobule_toy_flows_from_portal_to_central");
    assert_success(&voxstrata(&args(&lobule_study(), &out, &[])));
    let summary = summary_json(&out);
    let islands = &summary["perfusion"]["pressure_islands"];
    assert_eq!(islands["count"].as_u64(), Some(0), "{islands}");
    assert_eq!(islands["area_um2"].as_f64(), Some(0.0), "{islands}");
    let flows = &summary["perfusion"]["tag_flows"];
    let portal = flows["portal_wall"].as_f64().unwrap();
    let central = flows["central_wall"].as_f64().unwrap();
    assert!(portal > 0.0, "{flows}");
    assert!(central < 0.0, "{flows}");
    assert!((portal + central).abs() < 1e-8 * portal, "{flows}");
    assert_eq!(point_data(&out.join("pressure.vtu")), ["pressure.Pa"]);
    assert_eq!(
        point_data(&out.join("velocity.vtu")),
        ["velocity", "primal_velocity"]
    );
    // The mass balance of the tracer at each output time (none before the first step).
    let balances = balances(&out, "sucrose");
    assert_eq!(balances.len(), 3, "{balances:?}");
    assert!(balances[0].is_none(), "{balances:?}");
    for terms in balances[1..].iter().map(|b| b.as_ref().unwrap()) {
        assert_closes(terms);
        // The conservative velocity has no advection defect (the primal velocity of milestone
        // 2 had -411 and -229 against an inflow of 2105 um^2/s at 1 mM, about 20 % and 11 %).
        let defect = term(terms, "advection_defect");
        assert!(defect.abs() < 1e-10 * portal, "{defect} against {portal}");
        // The tracer enters at the portal wall (1 mM), carried and by diffusion, and leaves by
        // the flow through the central wall; none crosses the section edge, a wall without
        // flow (no diffusive flux there either: no condition).
        assert!(term(terms, "portal_wall.advective") > 0.0, "{terms:?}");
        assert!(term(terms, "portal_wall.diffusive") > 0.0, "{terms:?}");
        assert!(term(terms, "central_wall.advective") < 0.0, "{terms:?}");
        for tag in ["central_wall", "section_edge"] {
            assert_eq!(term(terms, &format!("{tag}.diffusive")), 0.0, "{terms:?}");
        }
        let section_edge = term(terms, "section_edge.advective");
        assert!(section_edge.abs() <= 1e-12 * portal, "{terms:?}");
        // The advective inflow at the portal wall is the flow times 1 mM: the normal component
        // of the conservative velocity there is the flux through each edge over its length.
        let advective = term(terms, "portal_wall.advective");
        assert!(
            (advective - portal).abs() < 1e-10 * portal,
            "{advective} against {portal}"
        );
    }
}

/// The mean of the tracer in the output `path` over the nodes within `radius` um of `centre`.
fn mean_near(path: &Path, centre: [f64; 2], radius: f64) -> f64 {
    let points = vtu_array(path, "Position");
    let sucrose = vtu_array(path, "sucrose.mM");
    assert_eq!(points.len(), 3 * sucrose.len());
    let near: Vec<f64> = points
        .as_chunks::<3>()
        .0
        .iter()
        .zip(&sucrose)
        .filter(|(x, _)| ((x[0] - centre[0]).powi(2) + (x[1] - centre[1]).powi(2)).sqrt() < radius)
        .map(|(_, &c)| c)
        .collect();
    assert!(near.len() > 10, "{}", near.len());
    near.iter().sum::<f64>() / near.len() as f64
}

/// The study of `lobule_study` on `island.msh` (whose rest has `portal_wall` and `central_wall`,
/// and an island of 1 um^2 bounded by `vessel_wall` alone, which no pressure reaches), with the
/// zonation map of `lobule_toy` scaled over it, written into `dir` with its scene.
fn island_study(dir: &Path) -> PathBuf {
    let lobule = lobule_study();
    let mut scene: Value = serde_json::from_str(
        &std::fs::read_to_string(lobule.with_file_name("scene.json")).unwrap(),
    )
    .unwrap();
    let testdata = lobule.parent().unwrap().join("../..");
    scene["mesh"]["path"] = Value::from(testdata.join("meshes/island.msh").display().to_string());
    let map = &mut scene["maps"][0];
    map["path"] = Value::from(lobule.with_file_name("zonation.zarr").display().to_string());
    // 106 pixels over [-0.1, 6.3] um.
    map["um_per_px"] = Value::from(0.0625);
    map["origin_um"] = serde_json::json!([-0.1, -0.1]);
    let scene_path = dir.join("scene.json");
    std::fs::write(&scene_path, scene.to_string()).unwrap();
    let mut study: Value =
        serde_json::from_str(&std::fs::read_to_string(&lobule).unwrap()).unwrap();
    study["scene"] = Value::from(scene_path.display().to_string());
    study["time"] =
        serde_json::json!({"end": 0.1, "dt": 0.05, "adaptive": false, "outputs": [0.0, 0.1]});
    let path = dir.join("island_study.json");
    std::fs::write(&path, study.to_string()).unwrap();
    path
}

/// A floating island of the mesh, which no pressure boundary reaches, has no flow: the run
/// succeeds, reports it in `summary.json` (`perfusion.pressure_islands`: one, its area) and says
/// so in one line.
#[test]
fn island_reports_pressure_islands() {
    let dir = scratch("island_reports_pressure_islands");
    let out = dir.join("out");
    let run = voxstrata(&args(&island_study(&dir), &out, &[]));
    assert_success(&run);
    let islands = &summary_json(&out)["perfusion"]["pressure_islands"];
    assert_eq!(islands["count"].as_u64(), Some(1), "{islands}");
    let area = islands["area_um2"].as_f64().unwrap();
    assert!((area - 1.0).abs() < 1e-12, "{islands}");
    let lines: Vec<&str> = run
        .stdout
        .lines()
        .filter(|line| line.contains("pressure island"))
        .collect();
    assert_eq!(lines.len(), 1, "{}", run.stdout);
    assert!(
        lines[0].contains("1 pressure island of 1.000 um^2 in all"),
        "{}",
        lines[0]
    );
    // The mass balance of the tracer stays exact: the island exchanges nothing by advection.
    let portal = summary_json(&out)["perfusion"]["tag_flows"]["portal_wall"]
        .as_f64()
        .unwrap();
    assert!(portal > 0.0);
    for terms in balances(&out, "sucrose")[1..]
        .iter()
        .map(|b| b.as_ref().unwrap())
    {
        assert_closes(terms);
        let defect = term(terms, "advection_defect");
        assert!(defect.abs() < 1e-10 * portal, "{defect} against {portal}");
    }
}

/// `summary.json` reports the tolerance of the linear solves of the transport: 1e-10 by default,
/// `solver.linear_rtol` of the study, and `-ksp_rtol` of its PETSc options over it.
#[test]
fn summary_reports_linear_rtol() {
    let dir = scratch("summary_reports_linear_rtol");
    for (name, solver, expected) in [
        ("default", serde_json::json!({}), 1e-10),
        ("loose", serde_json::json!({"linear_rtol": 1e-6}), 1e-6),
        (
            "overridden",
            serde_json::json!({"linear_rtol": 1e-6, "petsc_options": "-ksp_rtol 1e-8"}),
            1e-8,
        ),
    ] {
        let study = variant(&lobule_study(), &dir, name, |doc| doc["solver"] = solver);
        let out = dir.join(name);
        assert_success(&voxstrata(&args(&study, &out, &[])));
        let summary = summary_json(&out);
        assert_eq!(
            summary["solver"]["linear_rtol"].as_f64(),
            Some(expected),
            "{name}: {}",
            summary["solver"]
        );
    }
}

/// `voxstrata run` of the arguments `args` with `VOXSTRATA_THREADS` set to `env`, or not set.
fn voxstrata_with_threads_env(args: &[String], env: Option<&str>) -> Run {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_voxstrata"));
    cmd.args(args)
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("VOXSTRATA_THREADS")
        .env("SBMLSIM_C_CACHE", c_cache());
    if let Some(env) = env {
        cmd.env("VOXSTRATA_THREADS", env);
    }
    finished(run_with_timeout(cmd))
}

/// The threads of a run in `summary.json`, their count and its source: `--threads` before
/// `VOXSTRATA_THREADS` before the default, the CPUs of the process (here alone on its node). A
/// count of 0 is an error before anything is solved, of either.
#[test]
fn summary_records_threads() {
    let dir = scratch("summary_records_threads");
    let cpus = std::thread::available_parallelism().unwrap().get();
    for (name, cli, env, count, source) in [
        ("cli", Some("2"), Some("3"), 2, "cli"),
        ("env", None, Some("3"), 3, "env"),
        ("default", None, None, cpus, "default"),
    ] {
        let out = dir.join(name);
        let mut args = args(&lobule_study(), &out, &[]);
        if let Some(threads) = cli {
            args.extend(["--threads".to_string(), threads.to_string()]);
        }
        assert_success(&voxstrata_with_threads_env(&args, env));
        assert_summary_contract(&out);
        let summary = summary_json(&out);
        assert_eq!(
            summary["threads"],
            serde_json::json!({"count": count, "source": source}),
            "{name}"
        );
    }
    let out = dir.join("zero");
    let mut zero = args(&lobule_study(), &out, &[]);
    zero.extend(["--threads".to_string(), "0".to_string()]);
    let run = voxstrata_with_threads_env(&zero, None);
    assert_eq!(run.status.unwrap().code(), Some(1), "{}", run.stderr);
    assert!(run.stderr.contains("--threads"), "{}", run.stderr);
    let run = voxstrata_with_threads_env(&args(&lobule_study(), &out, &[]), Some("0"));
    assert_eq!(run.status.unwrap().code(), Some(1), "{}", run.stderr);
    assert!(
        run.stderr
            .contains("VOXSTRATA_THREADS=\"0\" is not a number of threads"),
        "{}",
        run.stderr
    );
    assert!(!out.join("summary.json").exists());
}

/// The store `result.zarr` of a run of 5 min of the SPT model on the generated lobule is the
/// same, byte for byte, on 1, 3 and 4 threads, every chunk and every metadata file: neither the
/// numbers nor the bytes of a chunk depend on the threads. So is `summary.json`, but for the wall
/// times and the threads. Local only; [`toy_output_bytes_equal_across_threads`] is its run in CI.
#[test]
fn output_bytes_equal_across_threads() {
    outputs_equal_across_threads(
        &lobules("spt_quick.study.json"),
        "output_bytes_equal_across_threads",
        &[1, 3, 4],
    );
}

/// As [`output_bytes_equal_across_threads`], on the SPT toy study on 1 and 3 threads: short
/// enough for CI.
#[test]
fn toy_output_bytes_equal_across_threads() {
    outputs_equal_across_threads(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/studies/cells_toy/spt.study.json"),
        "toy_output_bytes_equal_across_threads",
        &[1, 3],
    );
}

/// Runs `study`, shortened to 5 min, on each of `threads`: `result.zarr` the same, byte for byte,
/// with cells, and `summary.json` but for the wall times and the threads.
fn outputs_equal_across_threads(study: &Path, name: &str, threads: &[usize]) {
    let dir = scratch(name);
    let study = variant(study, &dir, "five_minutes", |doc| {
        doc["time"]["end"] = Value::from(300.0);
        doc["time"]["outputs"] = serde_json::json!([0.0, 150.0, 300.0]);
    });
    let runs: Vec<(Files, String)> = threads
        .iter()
        .map(|&threads| {
            let out = dir.join(format!("threads_{threads}"));
            let mut args = args(&study, &out, &[]);
            args.extend(["--threads".to_string(), threads.to_string()]);
            assert_success(&voxstrata_with_threads_env(&args, None));
            assert_eq!(summary_json(&out)["threads"]["count"], threads);
            let summary = std::fs::read_to_string(out.join("summary.json")).unwrap();
            (
                store_files(&out.join("result.zarr")),
                test_support::without_run_details(&summary),
            )
        })
        .collect();
    let names =
        |files: &Files| -> Vec<PathBuf> { files.iter().map(|(path, _)| path.clone()).collect() };
    let one = &runs[0];
    assert!(
        one.0.iter().any(|(path, _)| path.starts_with("cells")),
        "{:?}",
        names(&one.0)
    );
    for (other, &count) in runs.iter().zip(threads).skip(1) {
        assert_eq!(names(&one.0), names(&other.0), "{count} threads");
        for ((path, a), (_, b)) in one.0.iter().zip(&other.0) {
            assert!(a == b, "{} differs on {count} threads", path.display());
        }
        assert_eq!(one.1, other.1, "{count} threads");
    }
}

/// The phases of a run in `summary.json`, the wall time of process 0 in each: together the time
/// of the run until it writes the summary. (Not until the process ends: it then still destroys
/// its objects and finalizes PETSc and MPI, about 0.1 s, which no phase can hold, and which would
/// be more than a tenth of this short run.)
#[test]
fn summary_has_phases() {
    phases_sum_to_the_run(&lobule_study(), "summary_has_phases");
}

/// As [`summary_has_phases`], with cells: the phases of the exchange and the cells.
#[test]
fn summary_has_phases_with_cells() {
    phases_sum_to_the_run(&cells_study(), "summary_has_phases_with_cells");
}

/// `<out>/summary.json` parses as the contract ([`contracts::Summary`], unknown keys are errors),
/// and every field has the builds of its multigrid by their reason, one of them the first.
fn assert_summary_contract(out: &Path) {
    let text = std::fs::read_to_string(out.join("summary.json")).unwrap();
    let parsed: contracts::Summary = serde_json::from_str(&text).unwrap();
    let summary = summary_json(out);
    let fields = summary["fields"].as_object().unwrap();
    assert_eq!(parsed.fields.len(), fields.len());
    for (id, field) in fields {
        let builds = field["preconditioner_builds"]
            .as_object()
            .unwrap_or_else(|| panic!("{id}: no preconditioner_builds in {field}"));
        let mut keys: Vec<&str> = builds.keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            ["initial", "out_of_range", "repeated_shift", "sink"],
            "{id}"
        );
        assert!(
            builds.values().all(|v| v.as_u64().is_some()),
            "{id}: {builds:?}"
        );
        assert_eq!(builds["initial"], 1, "{id}: {builds:?}");
    }
}

fn phases_sum_to_the_run(study: &Path, name: &str) {
    let out = scratch(name);
    // The cell model compiled before the clock starts.
    assert_success(&voxstrata(&args(study, &out, &[])));
    let start = SystemTime::now();
    let run = voxstrata(&args(study, &out, &[]));
    assert_success(&run);
    let written = std::fs::metadata(out.join("summary.json"))
        .and_then(|m| m.modified())
        .unwrap();
    let wall = written.duration_since(start).unwrap().as_secs_f64();
    let summary = summary_json(&out);
    let phases = summary["phases"]
        .as_object()
        .unwrap_or_else(|| panic!("no phases in {summary}"));
    let mut sum = 0.0;
    for name in [
        "setup",
        "pressure",
        "transport",
        "exchange",
        "cells",
        "output",
    ] {
        let seconds = phases
            .get(name)
            .and_then(Value::as_f64)
            .unwrap_or_else(|| panic!("no phase {name} in {phases:?}"));
        assert!(seconds >= 0.0, "{name}: {seconds}");
        sum += seconds;
    }
    println!("phases {phases:?} sum to {sum} s, the summary written after {wall} s");
    assert_summary_contract(&out);
    // Plus half a second for what a loaded machine adds outside the phases (the start of the
    // process before its clock, the summary written after it).
    assert!(
        (sum - wall).abs() <= 0.1 * wall + 0.5,
        "phases {phases:?} sum to {sum} s, the run wrote its summary after {wall} s"
    );
}

#[test]
fn lobule_toy_tracer_reaches_central() {
    let out = scratch("lobule_toy_tracer_reaches_central");
    assert_success(&voxstrata(&args(&lobule_study(), &out, &[])));
    // Nodes within 10 um of the wall of a hole (radius 20 um). The portal hole is at (90, 90).
    let portal = [90.0, 90.0];
    let end = mean_near(&out.join("sucrose_2.vtu"), CENTRAL, 30.0);
    assert!(end > 0.1, "{end}");
    // The front is still on its way at t = 5: more tracer at the portal than at the central hole.
    let middle = out.join("sucrose_1.vtu");
    let (at_portal, at_central) = (
        mean_near(&middle, portal, 30.0),
        mean_near(&middle, CENTRAL, 30.0),
    );
    assert!(at_portal > 0.9, "{at_portal}");
    assert!(
        at_central < 0.5 * at_portal,
        "{at_central} against {at_portal}"
    );
}

#[test]
fn unknown_map_fails_before_solving() {
    let dir = scratch("unknown_map_fails_before_solving");
    let mut doc: Value =
        serde_json::from_str(&std::fs::read_to_string(lobule_study()).unwrap()).unwrap();
    doc["scene"] = Value::from(
        lobule_study()
            .with_file_name("scene.json")
            .display()
            .to_string(),
    );
    doc["perfusion"]["direction"]["map"] = Value::from("zonation2");
    let bad = dir.join("study.json");
    std::fs::write(&bad, doc.to_string()).unwrap();
    let out = dir.join("out");

    let run = voxstrata(&args(&bad, &out, &[]));
    assert_eq!(run.status.unwrap().code(), Some(1), "{}", run.stderr);
    assert!(run.stderr.contains("zonation2"), "{}", run.stderr);
    assert!(
        run.stderr.contains("the scene defines: [zonation]"),
        "{}",
        run.stderr
    );
    assert!(!run.stderr.contains("panicked"), "{}", run.stderr);
    let vtus = std::fs::read_dir(&out)
        .map(|d| {
            d.flatten()
                .filter(|e| e.path().extension().is_some_and(|x| x == "vtu"))
                .count()
        })
        .unwrap_or(0);
    assert_eq!(vtus, 0);
}

#[test]
fn runs_tissue_oxygen() {
    // Existing files in the output directory are overwritten.
    let out = scratch("runs_tissue_oxygen");
    std::fs::write(out.join("oxygen_0.vtu"), "stale").unwrap();
    std::fs::write(out.join("summary.json"), "stale").unwrap();
    // PETSc options after `--`, per field with the prefix `<field id>_`.
    let run = voxstrata(&args(&coarse_study(&out, 1), &out, &["-oxygen_ts_monitor"]));
    assert_success(&run);
    assert!(
        run.stdout.contains("120 TS (oxygen_) dt 0.5 time 60."),
        "{}",
        run.stdout
    );

    for index in 0..OUTPUTS.len() {
        let path = out.join(format!("oxygen_{index}.vtu"));
        assert_eq!(point_data(&path), ["oxygen.mM"], "{}", path.display());
    }
    assert!(!out.join(format!("oxygen_{}.vtu", OUTPUTS.len())).exists());

    let [times, l2_norm, total_mass] = summary(&out, "oxygen");
    assert_eq!(times, OUTPUTS);
    assert_eq!(l2_norm.len(), OUTPUTS.len());
    assert!(l2_norm.iter().all(|&n| n > 0.0), "{l2_norm:?}");
    // From zero inside, oxygen enters from the vessel walls towards a steady state.
    assert!(total_mass[0] > 0.0, "{total_mass:?}");
    assert!(total_mass.windows(2).all(|w| w[1] > w[0]), "{total_mass:?}");
    let change = (total_mass[3] - total_mass[2]).abs() / total_mass[3];
    assert!(change < 0.01, "{change}: {total_mass:?}");
    // The mass balance of each step without flow: no advective terms, the oxygen enters by
    // diffusion through the vessel walls (dirichlet) and nothing crosses the section edge
    // (no condition: no flux).
    let balances = balances(&out, "oxygen");
    assert_eq!(balances.len(), OUTPUTS.len());
    assert!(balances[0].is_none());
    for terms in balances[1..].iter().map(|b| b.as_ref().unwrap()) {
        assert_closes(terms);
        for (name, x) in terms {
            if name == "advection_defect" || name.ends_with(".advective") {
                assert_eq!(*x, 0.0, "{name}: {terms:?}");
            }
        }
        assert!(term(terms, "vessel_wall.diffusive") > 0.0, "{terms:?}");
        assert_eq!(term(terms, "section_edge.diffusive"), 0.0, "{terms:?}");
    }
}

#[test]
fn outputs_of_an_earlier_run_are_removed() {
    // A short run with two output times, in a directory with the outputs of a run with more.
    let dir = scratch("outputs_of_an_earlier_run_are_removed");
    let mut doc: Value = serde_json::from_str(&std::fs::read_to_string(study()).unwrap()).unwrap();
    doc["scene"] = Value::from(study().with_file_name("scene.json").display().to_string());
    doc["mesh"]["refinements"] = Value::from(0);
    doc["time"] = serde_json::json!({"end": 1.0, "dt": 0.5, "outputs": [0.5, 1.0]});
    let short = dir.join("study.json");
    std::fs::write(&short, doc.to_string()).unwrap();
    let out = dir.join("out");
    let stale = ["oxygen_2.vtu", "oxygen_10.vtu"];
    // Not outputs of voxstrata for the field 'oxygen': kept.
    let other = ["oxygen_final.vtu", "oxygen_2.vtu.bak", "notes.txt"];

    for ranks in [1, 2] {
        std::fs::create_dir_all(&out).unwrap();
        for file in stale.iter().chain(&other) {
            std::fs::write(out.join(file), "earlier").unwrap();
        }
        let command = args(&short, &out, &[]);
        let run = if ranks == 1 {
            voxstrata(&command)
        } else {
            let Some(run) = voxstrata_parallel(ranks, &command) else {
                return;
            };
            run
        };
        assert_success(&run);
        for index in 0..2 {
            let path = out.join(format!("oxygen_{index}.vtu"));
            assert_eq!(point_data(&path), ["oxygen.mM"], "{}", path.display());
        }
        for file in stale {
            assert!(!out.join(file).exists(), "{file} is left");
        }
        for file in other {
            assert!(out.join(file).exists(), "{file} is removed");
        }
    }
}

#[test]
fn snapshot_formats_can_be_disabled_independently() {
    let dir = scratch("snapshot_formats_can_be_disabled_independently");
    let study = coarse_study(&dir, 0);
    for (name, flags, vtu, zarr) in [
        ("vtu", &["--no-zarr"][..], true, false),
        ("zarr", &["--no-vtu"][..], false, true),
        ("summary", &["--no-vtu", "--no-zarr"][..], false, false),
    ] {
        let out = dir.join(name);
        let store = out.join("result.zarr");
        std::fs::create_dir_all(&store).unwrap();
        let old_zarr = store.join("old");
        let old_vtu = out.join("oxygen_999.vtu");
        std::fs::write(&old_zarr, "earlier").unwrap();
        std::fs::write(&old_vtu, "earlier").unwrap();
        let mut command = args(&study, &out, &[]);
        command.extend(flags.iter().map(|s| s.to_string()));
        assert_success(&voxstrata(&command));
        assert_eq!(out.join("oxygen_0.vtu").exists(), vtu);
        assert_eq!(store.join("zarr.json").exists(), zarr);
        assert_eq!(old_vtu.exists(), !vtu);
        assert_eq!(old_zarr.exists(), !zarr);
        assert_eq!(summary(&out, "oxygen")[0], OUTPUTS);
    }
}

#[test]
fn dm_vector_and_matrix_types_reach_the_solver() {
    let dir = scratch("dm_vector_and_matrix_types_reach_the_solver");
    let study = coarse_study(&dir, 1);
    let default = dir.join("default");
    let standard = dir.join("standard");
    assert_success(&voxstrata(&args(&study, &default, &[])));
    assert_success(&voxstrata(&args(
        &study,
        &standard,
        &["-dm_vec_type", "standard", "-dm_mat_type", "aij"],
    )));
    assert_eq!(summary(&standard, "oxygen"), summary(&default, "oxygen"));
    for (option, value) in [
        ("-dm_vec_type", "invalid_vec_type"),
        ("-dm_mat_type", "invalid_mat_type"),
    ] {
        let invalid = voxstrata(&args(&study, &dir.join(value), &[option, value]));
        assert!(!invalid.status.unwrap().success());
        assert!(invalid.stderr.contains(value), "{}", invalid.stderr);
    }
}

#[test]
fn unknown_tag_fails_cleanly() {
    let dir = scratch("unknown_tag_fails_cleanly");
    let text = std::fs::read_to_string(study()).unwrap();
    let mut doc: Value = serde_json::from_str(&text).unwrap();
    let scene = study().with_file_name("scene.json");
    doc["scene"] = Value::from(scene.display().to_string());
    doc["fields"][0]["boundaries"][0]["tag"] = Value::from("portal_wall");
    let bad = dir.join("study.json");
    std::fs::write(&bad, serde_json::to_string(&doc).unwrap()).unwrap();
    let out = dir.join("out");
    let expected = "mesh has no tag 'portal_wall'; available:";

    let run = voxstrata(&args(&bad, &out, &[]));
    assert_eq!(run.status.unwrap().code(), Some(1), "{}", run.stderr);
    assert!(run.stderr.contains(expected), "{}", run.stderr);
    assert!(!run.stderr.contains("panicked"), "{}", run.stderr);

    // On two processes every process fails: the run ends, no process waits for another.
    if let Some(run) = voxstrata_parallel(2, &args(&bad, &out, &[])) {
        assert!(!run.status.unwrap().success(), "{}", run.stderr);
        assert!(run.stderr.contains(expected), "{}", run.stderr);
        assert!(!run.stderr.contains("panicked"), "{}", run.stderr);
    }
}

/// Errors which every process meets end a run on two processes without `MPI_Abort`: each
/// process prints the error and exits with 1. A study naming a map its scene lacks (the checks
/// before anything is made) and a map which no process can read (agreed between the processes).
#[test]
fn errors_on_every_process_end_without_abort() {
    let dir = scratch("errors_on_every_process_end_without_abort");
    let toy = lobule_study().parent().unwrap().to_path_buf();
    let mut scene: Value =
        serde_json::from_str(&std::fs::read_to_string(toy.join("scene.json")).unwrap()).unwrap();
    let mesh = std::path::absolute(toy.join(scene["mesh"]["path"].as_str().unwrap())).unwrap();
    scene["mesh"]["path"] = Value::from(mesh.display().to_string());
    // A map store without arrays: the scene names it, reading it fails.
    std::fs::create_dir_all(dir.join("broken.zarr")).unwrap();
    scene["maps"][0]["path"] = Value::from(dir.join("broken.zarr").display().to_string());
    std::fs::write(dir.join("scene.json"), scene.to_string()).unwrap();
    let study = |name: &str, edit: &dyn Fn(&mut Value)| {
        let mut doc: Value =
            serde_json::from_str(&std::fs::read_to_string(lobule_study()).unwrap()).unwrap();
        doc["scene"] = Value::from(dir.join("scene.json").display().to_string());
        edit(&mut doc);
        let path = dir.join(name);
        std::fs::write(&path, doc.to_string()).unwrap();
        path
    };
    let unknown = study("unknown_map.json", &|doc| {
        doc["perfusion"]["direction"]["map"] = Value::from("nope");
    });
    let unreadable = study("unreadable_map.json", &|_| {});
    for (path, expected) in [
        (unknown, "invalid study: "),
        (unreadable, "cannot read the maps: "),
    ] {
        let Some(run) = voxstrata_parallel(2, &args(&path, &dir.join("out"), &[])) else {
            return;
        };
        assert_eq!(run.status.unwrap().code(), Some(1), "{}", run.stderr);
        for rank in 0..2 {
            let prefix = format!("[rank {rank}] error: {expected}");
            assert!(
                run.stderr.lines().any(|l| l.starts_with(&prefix)),
                "no '{prefix}': {}",
                run.stderr
            );
        }
        assert!(!aborted(&run.stderr), "{}", run.stderr);
        assert!(!run.stderr.contains("panicked"), "{}", run.stderr);
    }
}

#[test]
fn abort_keeps_the_monitor_output() {
    // Process 0 alone fails, at the end (it writes summary.json, here a directory): it ends every
    // process (`MPI_Abort`), and the output of the monitors up to then is printed.
    let dir = scratch("abort_keeps_the_monitor_output");
    let mut doc: Value = serde_json::from_str(&std::fs::read_to_string(study()).unwrap()).unwrap();
    doc["scene"] = Value::from(study().with_file_name("scene.json").display().to_string());
    doc["mesh"]["refinements"] = Value::from(0);
    doc["time"] = serde_json::json!({"end": 2.0, "dt": 0.5, "outputs": [2.0]});
    let short = dir.join("study.json");
    std::fs::write(&short, doc.to_string()).unwrap();
    let out = dir.join("out");
    std::fs::create_dir_all(out.join("summary.json")).unwrap();

    let Some(run) = voxstrata_parallel(2, &args(&short, &out, &["-oxygen_ts_monitor"])) else {
        return;
    };
    assert!(!run.status.unwrap().success(), "{}", run.stderr);
    assert!(
        run.stderr.contains("[rank 0] error: cannot write"),
        "{}",
        run.stderr
    );
    assert!(!run.stderr.contains("panicked"), "{}", run.stderr);
    assert!(
        run.stdout.contains("4 TS (oxygen_) dt 0.5 time 2."),
        "{}",
        run.stdout
    );
}

/// An option of `solver.petsc_options` which no solver reads ends the run at its first step and
/// names the option, whatever made it land nowhere. PETSc sets an option whatever its name says,
/// so without this a study is measured without the setting it asks for and nothing says so.
#[test]
fn a_study_option_no_solver_reads_fails_the_run() {
    for (name, options, dead) in [
        // The field's prefix is added by the problem: this is set as `-oxygen_oxygen_ksp_type`.
        ("prefixed", "-oxygen_ksp_type bcgs", "-oxygen_ksp_type"),
        ("misspelt", "-ksp_tyep bcgs", "-ksp_tyep"),
        (
            "another_field",
            "-substrate_ksp_type bcgs",
            "-substrate_ksp_type",
        ),
        // An option of a solver these options did not build.
        (
            "absent_solver",
            "-pc_type jacobi -mg_levels_ksp_max_it 3",
            "-mg_levels_ksp_max_it",
        ),
    ] {
        let dir = scratch(&format!(
            "a_study_option_no_solver_reads_fails_the_run_{name}"
        ));
        let study = variant(&study(), &dir, name, |doc| {
            doc["solver"] = serde_json::json!({ "petsc_options": options });
        });
        let out = dir.join(name);
        let run = voxstrata(&args(&study, &out, &[]));
        assert_eq!(
            run.status.unwrap().code(),
            Some(1),
            "{name}: {}",
            run.stderr
        );
        let line = run
            .stderr
            .lines()
            .find(|l| l.starts_with("error: "))
            .unwrap_or_else(|| panic!("{name}: no error: {}", run.stderr));
        assert!(line.contains("no solver read"), "{name}: {line}");
        // Named as the study writes it, which is the text to go and correct.
        assert!(line.contains(dead), "{name}: {dead} not in {line}");
        assert!(!run.stderr.contains("panicked"), "{name}: {}", run.stderr);
        println!("{name}: {line}");
    }
}

/// An option a solver reads only where it is built counts as read. The levels and the coarse
/// grid of the multigrid preconditioner are built at the first solve (`PCSetUp_MG`), so their
/// options are unread while the fields stand at the start time, which the first output of a
/// study is: asking there made valid options, these two among them, end the run at t = 0.
#[test]
fn an_option_read_at_the_first_solve_is_not_dead() {
    let dir = scratch("an_option_read_at_the_first_solve_is_not_dead");
    for (name, ranks, refinements, options) in [
        ("smoother", 1, 2, "-mg_levels_ksp_max_it 3"),
        // The coarse solver is an LU on one process and `gamg`, which reads this, on several;
        // without refinements the hierarchy is the one level whose coarse solver that is.
        ("coarse", 2, 0, "-mg_coarse_pc_gamg_coarse_eq_limit 1000"),
    ] {
        let study = variant(&study(), &dir, name, |doc| {
            // The study outputs at its start time, where nothing has stepped.
            assert_eq!(doc["time"]["outputs"][0], 0.0);
            doc["mesh"]["refinements"] = Value::from(refinements);
            doc["solver"] = serde_json::json!({ "petsc_options": options });
        });
        let out = dir.join(name);
        let args = args(&study, &out, &[]);
        match ranks {
            1 => assert_success(&voxstrata(&args)),
            ranks => match voxstrata_parallel(ranks, &args) {
                Some(run) => assert_success(&run),
                None => eprintln!("{name}: skipped, no mpiexec"),
            },
        }
    }
}

/// An option voxstrata reads itself counts as read, under the prefix of every field of a study
/// whose ids are upper case (`S` and `P` here). The prefix of a scope keeps the case it was made
/// with and PETSc matches an option name without regard to case, so a read recorded in one case
/// and an option set in another are the same option; counting them apart made
/// `-afc_courant_limit`, which no PETSc solver reads, look dead and ended the run.
#[test]
fn an_option_voxstrata_reads_is_not_dead_under_an_upper_case_field() {
    let dir = scratch("an_option_voxstrata_reads_is_not_dead_under_an_upper_case_field");
    let study = variant(&spt_study(), &dir, "limit", |doc| {
        assert_eq!(doc["fields"][0]["id"], "S");
        assert_eq!(doc["fields"][1]["id"], "P");
        doc["time"]["end"] = Value::from(30.0);
        doc["time"]["outputs"] = serde_json::json!([0.0, 15.0, 30.0]);
        doc["solver"] = serde_json::json!({ "petsc_options": "-afc_courant_limit 2" });
    });
    let out = dir.join("limit");
    assert_success(&voxstrata(&args(&study, &out, &[])));
}

#[test]
fn bad_petsc_option_fails_cleanly() {
    let out = scratch("bad_petsc_option_fails_cleanly").join("out");
    let run = voxstrata(&args(&study(), &out, &["-oxygen_ksp_type", "no_such_ksp"]));
    assert_eq!(run.status.unwrap().code(), Some(1), "{}", run.stderr);
    assert!(run.stderr.contains("no_such_ksp"), "{}", run.stderr);
    assert!(!run.stderr.contains("panicked"), "{}", run.stderr);
}

/// A failed time integration (the linear solves of `oxygen` cut to one iteration) ends the run
/// with the error of the transport, which names the field, the time and the reason, the field
/// once.
#[test]
fn failed_step_names_the_field_once() {
    let out = scratch("failed_step_names_the_field_once").join("out");
    let options = ["-oxygen_ksp_type", "gmres", "-oxygen_ksp_max_it", "1"];
    let run = voxstrata(&args(&study(), &out, &options));
    assert_eq!(run.status.unwrap().code(), Some(1), "{}", run.stderr);
    let line = run
        .stderr
        .lines()
        .find(|l| l.starts_with("error: "))
        .unwrap_or_else(|| panic!("no error: {}", run.stderr));
    assert!(
        line.starts_with("error: time integration of field 'oxygen' failed at t = "),
        "{line}"
    );
    assert_eq!(line.matches("field 'oxygen'").count(), 1, "{line}");
    assert!(line.contains("KSP DIVERGED_ITS"), "{line}");
}

/// The relative tolerances of the solves of the steps of the field `oxygen` (its nonlinear
/// solver, whose tolerance follows `-ksp_rtol`; its linear solves take the tolerance of Eisenstat
/// and Walker) in the output of `-oxygen_snes_view`, one per solve.
fn outer_rtols(stdout: &str) -> Vec<String> {
    let mut lines = stdout.lines();
    let mut rtols = Vec::new();
    while lines.any(|line| line.starts_with("SNES Object: (oxygen_)")) {
        let tolerances = lines
            .find_map(|line| line.trim().strip_prefix("tolerances: relative="))
            .expect("tolerances of the SNES");
        rtols.push(tolerances.split(',').next().unwrap().to_string());
    }
    rtols
}

#[test]
fn petsc_options_precedence() {
    // A short run of the study: no refinement, one step.
    let dir = scratch("petsc_options_precedence");
    let mut doc: Value = serde_json::from_str(&std::fs::read_to_string(study()).unwrap()).unwrap();
    doc["scene"] = Value::from(study().with_file_name("scene.json").display().to_string());
    doc["mesh"]["refinements"] = Value::from(0);
    doc["time"] = serde_json::json!({"end": 0.5, "dt": 0.5, "outputs": [0.5]});
    let defaults = dir.join("defaults.json");
    std::fs::write(&defaults, doc.to_string()).unwrap();
    doc["solver"] = serde_json::json!({"petsc_options": "-ksp_rtol 1e-6"});
    let with_options = dir.join("with_options.json");
    std::fs::write(&with_options, doc.to_string()).unwrap();
    let out = dir.join("out");
    let rtols = |study: &Path, command_line: &[&str]| {
        let mut options = vec!["-oxygen_snes_view"];
        options.extend(command_line);
        let run = voxstrata(&args(study, &out, &options));
        assert_success(&run);
        let rtols = outer_rtols(&run.stdout);
        assert!(!rtols.is_empty(), "{}", run.stdout);
        rtols
    };

    // Lowest first: the defaults of the problem, the study, the command line.
    assert!(rtols(&defaults, &[]).iter().all(|r| r == "1e-10"));
    assert!(rtols(&with_options, &[]).iter().all(|r| r == "1e-06"));
    let rtols = rtols(&with_options, &["-oxygen_ksp_rtol", "1e-2"]);
    assert!(rtols.iter().all(|r| r == "0.01"), "{rtols:?}");
}

#[test]
fn usage_error_exits_1() {
    let run = voxstrata(&["frobnicate".to_string()]);
    assert_eq!(run.status.unwrap().code(), Some(1), "{}", run.stderr);
    assert!(run.stderr.contains("Usage"), "{}", run.stderr);
    let run = voxstrata(&["run".to_string(), "--help".to_string()]);
    assert_success(&run);
    assert!(run.stdout.contains("oxygen_ksp_monitor"), "{}", run.stdout);
}

#[test]
fn two_ranks_match_one() {
    let dir = scratch("two_ranks_match_one");
    // A missing output directory is created, with its parents.
    let study = coarse_study(&dir, 1);
    let serial = dir.join("serial/out");
    assert_success(&voxstrata(&args(&study, &serial, &[])));
    let parallel = dir.join("parallel/out");
    let Some(run) = voxstrata_parallel(2, &args(&study, &parallel, &[])) else {
        return;
    };
    assert_success(&run);
    for index in 0..OUTPUTS.len() {
        let path = parallel.join(format!("oxygen_{index}.vtu"));
        assert_eq!(point_data(&path), ["oxygen.mM"], "{}", path.display());
    }

    let [times_1, l2_norm_1, total_mass_1] = summary(&serial, "oxygen");
    let [times_2, l2_norm_2, total_mass_2] = summary(&parallel, "oxygen");
    assert_eq!(times_1, times_2);
    let l2_norm = max_relative_difference(&l2_norm_1, &l2_norm_2);
    let total_mass = max_relative_difference(&total_mass_1, &total_mass_2);
    let balance =
        max_balance_difference(&balances(&serial, "oxygen"), &balances(&parallel, "oxygen"));
    eprintln!(
        "relative differences, 2 processes against 1: l2_norm {l2_norm:e}, \
         total_mass {total_mass:e}, mass_balance {balance:e}"
    );
    assert!(l2_norm < 1e-10, "{l2_norm_1:?}\n{l2_norm_2:?}");
    assert!(total_mass < 1e-10, "{total_mass_1:?}\n{total_mass_2:?}");
    assert!(balance < 1e-10, "{balance:e}");
}

#[test]
fn two_ranks_match_one_with_perfusion() {
    let dir = scratch("two_ranks_match_one_with_perfusion");
    let serial = dir.join("serial");
    assert_success(&voxstrata(&args(&lobule_study(), &serial, &[])));
    let parallel = dir.join("parallel");
    let Some(run) = voxstrata_parallel(2, &args(&lobule_study(), &parallel, &[])) else {
        return;
    };
    assert_success(&run);
    for name in ["pressure.vtu", "velocity.vtu", "sucrose_2.vtu"] {
        assert!(parallel.join(name).exists(), "{name}");
    }
    let [times_1, l2_norm_1, total_mass_1] = summary(&serial, "sucrose");
    let [times_2, l2_norm_2, total_mass_2] = summary(&parallel, "sucrose");
    assert_eq!(times_1, times_2);
    let l2_norm = max_relative_difference(&l2_norm_1[1..], &l2_norm_2[1..]);
    let total_mass = max_relative_difference(&total_mass_1[1..], &total_mass_2[1..]);
    let flows = |out: &Path| {
        let flows = summary_json(out)["perfusion"]["tag_flows"].clone();
        ["portal_wall", "central_wall"].map(|tag| flows[tag].as_f64().unwrap())
    };
    let flow = max_relative_difference(&flows(&serial), &flows(&parallel));
    // The mass balance, advection_defect included: each term against the largest of its
    // balance.
    let balance = max_balance_difference(
        &balances(&serial, "sucrose"),
        &balances(&parallel, "sucrose"),
    );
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
    let processes = |out: &Path| {
        let store = simulation::read_result(&out.join(simulation::RESULT_STORE)).unwrap();
        store.run.unwrap().processes
    };
    assert_eq!((processes(&serial), processes(&parallel)), (1, 2));
    // The properties, gathered from 2 processes, are those of one.
    let read = |out: &Path| simulation::read_result(&out.join(simulation::RESULT_STORE)).unwrap();
    let (one, two) = (read(&serial), read(&parallel));
    assert_eq!(one.properties.len(), two.properties.len());
    for (a, b) in one.properties.iter().zip(&two.properties) {
        assert_eq!(a.name, b.name);
        let d = relative_difference(&a.values, &b.values);
        assert!(d < 1e-12, "{} on 2 processes: {d:e}", a.name);
    }
}

/// The first-order uptake model in the straight channel of 1000 x 40 um.
fn channel_study() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/channel/study.json")
}

fn cells_study() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/cells_toy/cells.study.json")
}

/// The study `study` with the cells on the path `solver` (`engine` or `batched`), written into
/// `dir` with the paths of its scene and its model made absolute.
fn with_solver(study: &Path, solver: &str, dir: &Path) -> PathBuf {
    let mut json: Value = serde_json::from_str(&std::fs::read_to_string(study).unwrap()).unwrap();
    let base = study.parent().unwrap();
    let absolute = |v: &Value| Value::from(base.join(v.as_str().unwrap()).display().to_string());
    json["scene"] = absolute(&json["scene"]);
    json["cells"]["model"] = absolute(&json["cells"]["model"]);
    json["cells"]["solver"] = Value::from(solver);
    let path = dir.join(format!("{solver}.study.json"));
    std::fs::write(&path, serde_json::to_string_pretty(&json).unwrap()).unwrap();
    path
}

/// The cells of `study` on 2 and 3 processes against one, with the outputs in `dir`: the fields,
/// the states of the cells and the integrals of `summary.json` agree within 1e-10; `false`
/// without `mpiexec`. The steps and the rejected steps of the cells may differ from those of one
/// process by `steps_tolerance` times the steps (0: the same counts).
fn cells_parallel_matches_one_on(study: &Path, dir: &Path, steps_tolerance: f64) -> bool {
    let serial = dir.join("serial");
    assert_success(&voxstrata(&args(study, &serial, &[])));
    let last = 3;
    let cell_values = ["A_ext", "A", "uptake_rate", "k", "Vext"];
    let one = summary_json(&serial);
    for ranks in [2, 3] {
        let parallel = dir.join(format!("parallel_{ranks}"));
        let Some(run) = voxstrata_parallel(ranks, &args(study, &parallel, &[])) else {
            return false;
        };
        assert_success(&run);
        let many = summary_json(&parallel);
        let field = |s: &Value, key: &str| numbers(&s["fields"]["substrate"][key]);
        let mut largest = 0.0_f64;
        for key in ["l2_norm", "total_mass"] {
            largest = largest.max(relative_difference(&field(&one, key), &field(&many, key)));
        }
        for (group, key) in [("amounts", "A"), ("exchanged", "substrate")] {
            let (a, b) = (&one["cells"][group][key], &many["cells"][group][key]);
            largest = largest.max(relative_difference(&numbers(a), &numbers(b)));
        }
        let balance = max_balance_difference(
            &balances(&serial, "substrate"),
            &balances(&parallel, "substrate"),
        );
        assert_eq!(one["cells"]["count"], many["cells"]["count"]);
        let steps = one["cells"]["steps"].as_u64().unwrap() as f64;
        for key in ["steps", "rejected"] {
            let (a, b) = (
                one["cells"][key].as_u64().unwrap(),
                many["cells"][key].as_u64().unwrap(),
            );
            assert!(
                a.abs_diff(b) as f64 <= steps_tolerance * steps,
                "{key}: {a} against {b} of {steps} steps"
            );
        }
        // The fields, point by point.
        let path = |out: &Path| out.join(format!("substrate_{last}.vtu"));
        let (a, b) = (
            points_by_position(&path(&serial), "substrate.mM"),
            points_by_position(&path(&parallel), "substrate.mM"),
        );
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(&b).all(|(x, y)| x.0 == y.0));
        let values = |p: &[([i64; 3], f64)]| p.iter().map(|x| x.1).collect::<Vec<_>>();
        let fields = relative_difference(&values(&a), &values(&b));
        // The cells, element by element.
        let path = |out: &Path| out.join(format!("cells_{last}.vtu"));
        let (a, b) = (
            cells_by_centroid(&path(&serial), &cell_values),
            cells_by_centroid(&path(&parallel), &cell_values),
        );
        assert_eq!(a.len(), b.len());
        let mut cells = 0.0_f64;
        let mut columns = Vec::new();
        for k in 0..cell_values.len() {
            assert!(a.iter().zip(&b).all(|(x, y)| x.0 == y.0));
            let column = |c: &[([i64; 3], Vec<f64>)]| c.iter().map(|x| x.1[k]).collect::<Vec<_>>();
            let difference = relative_difference(&column(&a), &column(&b));
            columns.push(format!("{} {difference:e}", cell_values[k]));
            cells = cells.max(difference);
        }
        eprintln!(
            "{}: relative differences, {ranks} processes against 1: integrals {largest:e}, \
             mass_balance {balance:e}, field {fields:e}, cells {cells:e} ({})",
            study.display(),
            columns.join(", ")
        );
        assert!(largest < 1e-10, "{largest:e}");
        assert!(balance < 1e-10, "{balance:e}");
        assert!(fields < 1e-10, "{fields:e}");
        assert!(cells < 1e-10, "{cells:e}");
    }
    true
}

/// On 3 processes with an empty cache of compiled models, each library of the cell model is
/// compiled once, by one process, which the others load from the cache: one compilation of the
/// model on the engine path, two on the batched path (the model and its QFunction). `CC` is a
/// script which logs its arguments and calls the compiler; each process asks it for its version
/// and its predefined macros (the key of the cache), which compile nothing.
#[test]
fn compile_once_on_cold_cache() {
    use std::os::unix::fs::PermissionsExt;
    let dir = scratch("compile_once_on_cold_cache");
    let log = dir.join("cc.log");
    let cc = dir.join("cc.sh");
    let real = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    std::fs::write(
        &cc,
        format!(
            "#!/bin/sh\necho \"$*\" >> '{}'\nexec {real} \"$@\"\n",
            log.display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&cc, std::fs::Permissions::from_mode(0o755)).unwrap();
    for (solver, libraries) in [("engine", 1), ("batched", 2)] {
        let study = with_solver(&cells_study(), solver, &dir);
        let cache = dir.join(format!("cache_{solver}"));
        let _ = std::fs::remove_file(&log);
        let out = dir.join(solver);
        let env = [("CC", cc.as_path()), ("SBMLSIM_C_CACHE", cache.as_path())];
        let Some(run) = voxstrata_parallel_with_env(3, &args(&study, &out, &[]), &env) else {
            return;
        };
        assert_success(&run);
        let text = std::fs::read_to_string(&log).unwrap();
        let compilations: Vec<&str> = text.lines().filter(|l| l.contains(" -o ")).collect();
        assert_eq!(
            compilations.len(),
            libraries,
            "{solver}: {} compilations:\n{text}",
            compilations.len()
        );
    }
}

/// Without a C compiler for the cell model, the run fails at the start, before anything is
/// solved or written: exit code 1, an error naming the compiler.
#[test]
fn run_without_compiler_fails_before_solving() {
    let dir = scratch("run_without_compiler_fails_before_solving");
    let out = dir.join("out");
    // A cache of its own, so that the model is compiled.
    let cache = dir.join("cache");
    let run = voxstrata_with_env(
        &args(&cells_study(), &out, &[]),
        &[
            ("CC", Path::new("/nonexistent/cc")),
            ("SBMLSIM_C_CACHE", &cache),
        ],
    );
    assert_eq!(
        run.status.unwrap().code(),
        Some(1),
        "{}\n{}",
        run.stdout,
        run.stderr
    );
    assert!(run.stderr.contains("/nonexistent/cc"), "{}", run.stderr);
    assert!(
        !out.exists(),
        "{:?}",
        std::fs::read_dir(&out).map(|d| d.count())
    );
}

/// The SPT cell model on `cells_toy` for 60 min, 5 mM of substrate at the portal wall: necrosis
/// starts in the cells of high protein (the central end of the zonation) and has not reached
/// those of low protein by the end.
#[test]
fn spt_toy_runs() {
    let study = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/studies/cells_toy/spt.study.json");
    let out = scratch("spt_toy_runs");
    assert_success(&voxstrata(&args(&study, &out, &[])));
    let summary = summary_json(&out);
    assert_eq!(numbers(&summary["fields"]["S"]["times"]).len(), 5);
    let mut started = None;
    for index in 0..5 {
        let path = out.join(format!("cells_{index}.vtu"));
        let protein = vtu_array(&path, "protein");
        let necrosis = vtu_array(&path, "necrosis");
        let mut cells: Vec<(f64, f64)> = protein.into_iter().zip(necrosis).collect();
        cells.sort_by(|a, b| a.0.total_cmp(&b.0));
        let quarter = cells.len() / 4;
        let mean = |c: &[(f64, f64)]| c.iter().map(|x| x.1).sum::<f64>() / c.len() as f64;
        let (low, high) = (
            mean(&cells[..quarter]),
            mean(&cells[cells.len() - quarter..]),
        );
        eprintln!("output {index}: necrosis {low} in low protein, {high} in high protein");
        assert!(low <= high, "output {index}: {low} against {high}");
        if high > 0.1 && started.is_none() {
            started = Some(index);
            assert!(low < 0.01 * high, "output {index}: {low} against {high}");
        }
    }
    assert!(started.is_some(), "no necrosis");
    assert!(summary["cells"]["amounts"]["T"].as_array().is_some());
}

/// The file `name` of `testdata/studies/lobules`, the studies on the meshes voxstrata generates.
fn lobules(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/studies/lobules")
        .join(name)
}

/// `voxstrata mesh` of the lobule scene: the mesh as JSON (a `TaggedMesh` with the tags of the
/// scene), as VTU (a cell array per area tag) and its quality (also in one line on stdout).
#[test]
fn mesh_command_writes_mesh_and_quality() {
    let out = scratch("mesh_command_writes_mesh_and_quality").join("out");
    let run = voxstrata(&mesh_args(&lobules("scene.json"), &out));
    assert_success(&run);
    for file in ["mesh.json", "mesh.vtu", "quality.json"] {
        assert!(out.join(file).is_file(), "{file}");
    }
    let quality: Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("quality.json")).unwrap()).unwrap();
    let min_angle = quality["min_angle_deg"].as_f64().unwrap();
    assert!(min_angle >= 20.0, "{quality}");
    let mesh: mesher::TaggedMesh =
        serde_json::from_str(&std::fs::read_to_string(out.join("mesh.json")).unwrap()).unwrap();
    let mut names: Vec<&str> = mesh.tags.iter().map(|t| t.name.as_str()).collect();
    names.sort_unstable();
    assert_eq!(
        names,
        ["central_wall", "field_cut", "portal_wall", "tissue"]
    );
    assert_eq!(
        quality["triangles"].as_u64().unwrap() as usize,
        mesh.triangles.len()
    );
    // One cell array per area tag, its value in every triangle.
    let tissue = vtu_array(&out.join("mesh.vtu"), "tissue");
    assert_eq!(tissue.len(), mesh.triangles.len());
    assert!(tissue.iter().all(|&v| v == 1.0), "{:?}", &tissue[..10]);
    assert!(run.stdout.contains("min angle"), "{}", run.stdout);

    // A polygons scene: the tags of the polygons file, the area tags in the VTU.
    let scene = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/contracts/scene-polygons-two-areas.json");
    let out = out.with_file_name("polygons");
    assert_success(&voxstrata(&mesh_args(&scene, &out)));
    let mesh: mesher::TaggedMesh =
        serde_json::from_str(&std::fs::read_to_string(out.join("mesh.json")).unwrap()).unwrap();
    let names: Vec<&str> = mesh.tags.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "border",
            "divider",
            "hole_wall",
            "interface",
            "lower",
            "upper"
        ]
    );
    let quality: Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("quality.json")).unwrap()).unwrap();
    assert!(
        quality["min_angle_deg"].as_f64().unwrap() >= 20.0,
        "{quality}"
    );
    let (lower, upper) = (
        vtu_array(&out.join("mesh.vtu"), "lower"),
        vtu_array(&out.join("mesh.vtu"), "upper"),
    );
    assert_eq!(lower.len(), mesh.triangles.len());
    // Every triangle in exactly one area: value 2 in `lower`, 1 in `upper`, NaN in the other.
    for (l, u) in lower.iter().zip(&upper) {
        assert!(
            (*l == 2.0 && u.is_nan()) || (l.is_nan() && *u == 1.0),
            "{l} {u}"
        );
    }
}

/// `voxstrata mesh` meshes on one process: on two it is a usage error, and no process waits.
#[test]
fn mesh_command_on_two_processes_is_a_usage_error() {
    let out = scratch("mesh_command_on_two_processes_is_a_usage_error").join("out");
    let Some(run) = voxstrata_parallel(2, &mesh_args(&lobules("scene.json"), &out)) else {
        return;
    };
    assert!(!run.status.unwrap().success(), "{}", run.stderr);
    assert!(run.stderr.contains("one process"), "{}", run.stderr);
    assert!(!out.exists());
}

/// The SPT study of the generated lobule on the batched path, shortened to 30 min: it runs, and
/// every mass balance closes. The linear solves to 1e-10, not to the study's 1e-6: the residual
/// of a balance scales with the tolerance, and 1e-8 of its largest term is the bound at 1e-10
/// (at 1e-6 the balance of `P`, whose terms are small beside its storage, closes to 6e-7).
#[test]
fn lobule_spt_runs() {
    let dir = scratch("lobule_spt_runs");
    let study = variant(&lobules("spt_batched.study.json"), &dir, "short", |doc| {
        doc["time"]["end"] = Value::from(1800.0);
        doc["time"]["outputs"] = serde_json::json!([0.0, 900.0, 1800.0]);
        doc["solver"]["linear_rtol"] = Value::from(1e-10);
    });
    let out = dir.join("out");
    let run = voxstrata(&args(&study, &out, &[]));
    assert_success(&run);
    assert!(run.stdout.contains("min angle"), "{}", run.stdout);
    for field in ["S", "P"] {
        let balances = balances(&out, field);
        assert_eq!(balances.len(), 3);
        assert!(balances[0].is_none());
        for terms in balances.iter().flatten() {
            assert_closes(terms);
        }
    }
    let summary = summary_json(&out);
    assert!(
        summary["cells"]["count"].as_u64().unwrap() > 1000,
        "{summary}"
    );
}

/// The real-slide fields of `testdata/studies/slide_fields`: slideviz's tagged polygons around a
/// central vein with portal fields, one control and two dosed slides.
const SLIDE_FIELDS: [&str; 3] = ["000mg_m1", "281mg_m1", "500mg_m1"];

/// The file `name` of the real-slide field `field` (see [`SLIDE_FIELDS`]).
fn slide_field(field: &str, name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/studies/slide_fields")
        .join(field)
        .join(name)
}

/// The area of the area features of a polygons/1 file: each polygon's exterior ring less its
/// holes (shoelace).
fn polygons_area(path: &Path) -> f64 {
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let ring_area = |ring: &Value| {
        let points: Vec<[f64; 2]> = ring
            .as_array()
            .unwrap()
            .iter()
            .map(|p| [p[0].as_f64().unwrap(), p[1].as_f64().unwrap()])
            .collect();
        let twice: f64 = points
            .windows(2)
            .map(|w| w[0][0] * w[1][1] - w[1][0] * w[0][1])
            .sum();
        (twice / 2.0).abs()
    };
    let polygon_area = |rings: &Value| {
        let rings = rings.as_array().unwrap();
        ring_area(&rings[0]) - rings[1..].iter().map(ring_area).sum::<f64>()
    };
    doc["features"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|f| f["properties"]["kind"] == "area")
        .map(|f| {
            let geometry = &f["geometry"];
            match geometry["type"].as_str().unwrap() {
                "Polygon" => polygon_area(&geometry["coordinates"]),
                "MultiPolygon" => geometry["coordinates"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(polygon_area)
                    .sum(),
                other => panic!("{other} is no area geometry"),
            }
        })
        .sum()
}

/// `voxstrata mesh` of each real-slide field: the mesh has portal and central walls, covers the
/// polygons exactly (the area of its triangles is that of the area features), and meets the
/// quality bounds of the mesher (min angle 20 deg, SICN 0.4, edge length / size within [0.4,
/// 2.0]): the polygons keep pixel steps of 1.77 um under 5 um triangles, which the cap of the
/// size by the segment lengths resolves (measured: min angle 22.4 deg, SICN 0.50, edge ratios
/// 0.41 to 1.67).
#[test]
fn slide_field_examples_mesh() {
    let dir = scratch("slide_field_examples_mesh");
    for field in SLIDE_FIELDS {
        let out = dir.join(field);
        let run = voxstrata(&mesh_args(&slide_field(field, "scene.json"), &out));
        assert_success(&run);
        let mesh: mesher::TaggedMesh =
            serde_json::from_str(&std::fs::read_to_string(out.join("mesh.json")).unwrap()).unwrap();
        let names: Vec<&str> = mesh.tags.iter().map(|t| t.name.as_str()).collect();
        for wall in ["portal_wall", "central_wall"] {
            assert!(names.contains(&wall), "{field}: {names:?}");
        }
        let area: f64 = mesh
            .triangles
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|k| mesh.vertices[k as usize]);
                0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs()
            })
            .sum();
        let expected = polygons_area(&slide_field(field, "polygons.geojson"));
        assert!(
            relative_difference(&[area], &[expected]) <= 1e-9,
            "{field}: {area} against {expected}"
        );
        let quality: Value =
            serde_json::from_str(&std::fs::read_to_string(out.join("quality.json")).unwrap())
                .unwrap();
        let number = |key: &str| quality[key].as_f64().unwrap();
        assert!(number("min_angle_deg") >= 20.0, "{field}: {quality}");
        assert!(number("min_sicn") >= 0.4, "{field}: {quality}");
        let ratio = &quality["edge_ratio"];
        let (lo, hi) = (ratio[0].as_f64().unwrap(), ratio[1].as_f64().unwrap());
        assert!(lo >= 0.4 && hi <= 2.0, "{field}: {quality}");
    }
}

/// The SPT study of the dosed field `281mg_m1` on the batched path, shortened to 3 min: it runs,
/// and every mass balance closes (the linear solves to 1e-10, as in [`lobule_spt_runs`]). In a
/// few elements of a small blood volume the cells take up and give back several times what the
/// blood holds per step; the coefficients of the coupling keep the slope of that exchange in the
/// blood from step to step, so that their passes do not cycle: the coupling makes passes, and
/// the drive of the cells is never clamped at zero.
#[test]
fn slide_field_spt_runs() {
    let dir = scratch("slide_field_spt_runs");
    let study = variant(
        &slide_field("281mg_m1", "spt_batched.study.json"),
        &dir,
        "short",
        |doc| {
            doc["time"]["end"] = Value::from(180.0);
            doc["time"]["outputs"] = serde_json::json!([0.0, 90.0, 180.0]);
            doc["solver"]["linear_rtol"] = Value::from(1e-10);
        },
    );
    let out = dir.join("out");
    assert_success(&voxstrata(&args(&study, &out, &[])));
    for field in ["S", "P"] {
        let balances = balances(&out, field);
        assert_eq!(balances.len(), 3);
        assert!(balances[0].is_none());
        for terms in balances.iter().flatten() {
            assert_closes(terms);
        }
    }
    let cells = &summary_json(&out)["cells"];
    eprintln!(
        "passes {}, halvings {}, unconverged {}, guarded {}",
        cells["passes"], cells["halvings"], cells["unconverged"], cells["guarded"]
    );
    assert!(cells["passes"]["total"].as_u64().unwrap() > 0, "{cells}");
    assert_eq!(cells["clamped_drives"], 0, "{cells}");
}

/// [`cells_parallel_matches_one_on`] on the mesh voxstrata generates for one lobule (process 0
/// meshes, every process gets its part), with the linear study shortened to 15 min, the linear
/// solves to 1e-12 and the cells to 1e-12 (rtol; atol 1e-16).
///
/// The tolerances are those of an agreement to 1e-10. With the linear solves to 1e-10 the
/// fields of other partitions differ by 5e-11, which the cells carry to 1.4e-10 in `A` and
/// `uptake_rate`. And a cell whose step control decides otherwise (inputs which differ in the
/// last digits; a few of millions of steps) differs by its integration error: 4e-10 in `A` at
/// the study's rtol 1e-8, 9e-11 at 1e-11. So the counts of the steps and of the rejected steps
/// may differ by 1e-4 of the steps (measured: up to 76 of 4.4 million).
#[test]
fn cells_parallel_matches_one_on_generated_lobule() {
    let dir = scratch("cells_parallel_matches_one_on_generated_lobule");
    let study = variant(&lobules("linear.study.json"), &dir, "short", |doc| {
        doc["time"]["end"] = Value::from(900.0);
        doc["time"]["outputs"] = serde_json::json!([0.0, 300.0, 600.0, 900.0]);
        doc["solver"] = serde_json::json!({"linear_rtol": 1e-12});
        doc["cells"]["rtol"] = Value::from(1e-12);
        doc["cells"]["atol"] = Value::from(1e-16);
    });
    // `false` without mpiexec: skipped, as the run says.
    let _ = cells_parallel_matches_one_on(&study, &dir, 1e-4);
}

/// A polygons scene which the mesher rejects (a ring crossing itself) on two processes: process
/// 0 meshes alone, and every process ends with exit code 1 and the error, which names the
/// polygons file and the crossing; none waits for another.
#[test]
fn mesher_failure_on_process_0_stops_all() {
    let dir = scratch("mesher_failure_on_process_0_stops_all");
    let contracts = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/contracts");
    let scene = contracts.join("scene-polygons-self-intersecting.json");
    let study = dir.join("study.json");
    let doc = serde_json::json!({
        "version": "study/1",
        "scene": scene.display().to_string(),
        "fields": [{
            "id": "u", "diffusion": 1.0, "decay": 0.0, "source": 0.0, "initial": 0.0,
            "boundaries": [{"tag": "section_edge", "dirichlet": 1.0}]
        }],
        "time": {"end": 1.0, "dt": 0.5, "outputs": [1.0]}
    });
    std::fs::write(&study, doc.to_string()).unwrap();
    let out = dir.join("out");
    let Some(run) = voxstrata_parallel(2, &args(&study, &out, &[])) else {
        return;
    };
    assert_eq!(run.status.unwrap().code(), Some(1), "{}", run.stderr);
    let file = std::path::absolute(contracts.join("polygons-self-intersecting.geojson")).unwrap();
    for rank in 0..2 {
        let line = run
            .stderr
            .lines()
            .find(|l| l.starts_with(&format!("[rank {rank}] error:")))
            .unwrap_or_else(|| panic!("no error of rank {rank}: {}", run.stderr));
        assert!(line.contains(&file.display().to_string()), "{line}");
        assert!(line.contains("cross at (50, 50) um"), "{line}");
    }
    assert!(!run.stderr.contains("panicked"), "{}", run.stderr);
    assert!(!aborted(&run.stderr), "{}", run.stderr);
}

/// A study with `result.raster` writes the raster pyramid into `result.zarr`; one without it
/// writes none, and a raster too large for the mesh is refused by name of the option.
#[test]
fn run_writes_the_raster_when_asked() {
    let dir = scratch("run_writes_the_raster_when_asked");
    let with = variant(&lobule_study(), &dir, "raster", |doc| {
        doc["result"] = serde_json::json!({"raster": {"um_per_px": 10.0, "levels": 3}});
    });
    let out = dir.join("out");
    assert_success(&voxstrata(&args(&with, &out, &[])));
    let data = simulation::read_result(&out.join(simulation::RESULT_STORE)).unwrap();
    let raster = data.meta.raster.expect("raster attributes");
    assert_eq!((raster.um_per_px, raster.levels), (10.0, 3));
    assert_eq!(raster.shapes.len(), 3);
    let (id, levels) = &data.rasters[0];
    assert_eq!(id, "sucrose");
    let [rows, cols] = raster.shapes[0];
    let last = data.meta.written - 1;
    let level0 = &levels[0][last * (rows * cols) as usize..];
    assert!(level0.iter().any(|v| v.is_finite()) && level0.iter().any(|v| v.is_nan()));
    let huge = variant(&lobule_study(), &dir, "huge", |doc| {
        doc["result"] = serde_json::json!({"raster": {"um_per_px": 1e-5, "levels": 1}});
    });
    let run = voxstrata(&args(&huge, &dir.join("huge_out"), &[]));
    assert!(!run.status.unwrap().success(), "{}", run.stderr);
    assert!(
        run.stderr.contains("result.raster.um_per_px"),
        "{}",
        run.stderr
    );
    let plain = dir.join("plain");
    assert_success(&voxstrata(&args(&lobule_study(), &plain, &[])));
    assert!(!plain.join(simulation::RESULT_STORE).join("raster").exists());
}

/// `result.zarr` of a run with perfusion holds the steady flow: `flow/pressure`, the pressure of
/// `pressure.vtu` at each canonical vertex, and `flow/velocity`, the mean of the conservative
/// velocity over each canonical cell. In the channel (1000 x 40 um, 10 Pa at the inlet, 0 at the
/// outlet, `k / mu` 1000 um^2/(Pa s)) the flow is uniform, which P1 and the lowest-order
/// Raviart-Thomas field hold exactly: the pressure is `10 (1 - x / 1000)` Pa and the velocity
/// (10, 0) um/s in every cell. A run without perfusion has no `flow` (and a scene without vessel
/// trees no `vessels`).
#[test]
fn run_writes_the_steady_flow() {
    let dir = scratch("run_writes_the_steady_flow");
    let lobule = dir.join("lobule");
    assert_success(&voxstrata(&args(&lobule_study(), &lobule, &[])));
    let meta = assert_stored_flow(&lobule).meta;
    // The root attributes name the groups there, and those alone.
    let groups = |m: &contracts::ResultMeta| [m.flow, m.vessels, m.properties, m.totals, m.run];
    assert_eq!(groups(&meta), [true, false, true, true, true]);

    let channel = variant(&channel_study(), &dir, "channel", |doc| {
        doc.as_object_mut().unwrap().remove("cells");
        doc["time"] = serde_json::json!({"end": 5.0, "dt": 5.0, "adaptive": false,
                                         "outputs": [0.0, 5.0]});
    });
    let out = dir.join("channel");
    assert_success(&voxstrata(&args(&channel, &out, &[])));
    let data = assert_stored_flow(&out);
    let flow = data.flow.unwrap();
    for (v, p) in flow.pressure.iter().enumerate() {
        let x = data.mesh.vertex(v)[0];
        let exact = 10.0 * (1.0 - x / 1000.0);
        assert!(
            (p - exact).abs() <= 1e-10 * 10.0,
            "at x = {x}: {p} Pa, not {exact}"
        );
    }
    for (cell, u) in flow.velocity.as_chunks::<2>().0.iter().enumerate() {
        let error = (u[0] - 10.0).abs().max(u[1].abs());
        assert!(
            error <= 1e-10 * 10.0,
            "cell {cell}: {u:?} um/s, not (10, 0)"
        );
    }

    let still = variant(&lobule_study(), &dir, "still", |doc| {
        doc.as_object_mut().unwrap().remove("perfusion");
        doc["fields"][0]["advection"] = Value::from(false);
    });
    let out = dir.join("still");
    assert_success(&voxstrata(&args(&still, &out, &[])));
    let store = out.join(simulation::RESULT_STORE);
    let data = simulation::read_result(&store).unwrap();
    assert_eq!(groups(&data.meta), [false, false, true, true, true]);
    let root: Value =
        serde_json::from_str(&std::fs::read_to_string(store.join("zarr.json")).unwrap()).unwrap();
    for key in ["flow", "vessels"] {
        assert!(root["attributes"].get(key).is_none(), "{key}");
    }
    assert_eq!((data.flow, data.vessels), (None, None));
    for group in ["flow", "vessels"] {
        assert!(!store.join(group).exists(), "{group}");
    }
}

/// `result.zarr` holds the fixed properties the solvers used, per canonical cell or vertex: the
/// lobule toy with a porosity which is a table over its zonation map and the tracer at 1 mM at
/// the start: its amount at time 0, `int phi`, is the sum over the cells of `mesh.volume` times
/// `sucrose.porosity` (the cell mean of the porosity at the quadrature points, the values the
/// solver integrated); the map `zonation` at every vertex within its range; the principal
/// permeabilities, across `k_across` and along between `k_along` and `k_across`. The cells of the
/// channel add up to its 1000 x 40 um, its isotropic permeability 1 um^2 both ways.
#[test]
fn run_writes_the_properties() {
    let dir = scratch("run_writes_the_properties");
    let study = variant(&lobule_study(), &dir, "zonated", |doc| {
        doc["fields"][0]["initial"] = Value::from(1.0);
        doc["fields"][0]["porosity"] =
            serde_json::json!({"map": "zonation", "points": [[0.0, 0.1], [1.0, 0.3]]});
    });
    let out = dir.join("out");
    assert_success(&voxstrata(&args(&study, &out, &[])));
    let data = simulation::read_result(&out.join(simulation::RESULT_STORE)).unwrap();
    let names: Vec<&str> = data.properties.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "mesh.volume",
            "zonation",
            "sucrose.porosity",
            "perfusion.permeability_along",
            "perfusion.permeability_across"
        ]
    );
    let (n, v) = (data.mesh.cell_count(), data.mesh.vertex_count());
    for p in &data.properties {
        let expected = match p.location {
            simulation::Location::Cell => n,
            simulation::Location::Point => v,
        };
        assert_eq!(p.values.len(), expected, "{}", p.name);
        assert!(
            !p.description.is_empty() && !p.units.is_empty(),
            "{}",
            p.name
        );
    }
    let volume = property(&data, "mesh.volume");
    assert_eq!(volume.units, "um^2");
    let porosity = property(&data, "sucrose.porosity");
    let range = simulation::extent;
    let [low, high] = range(&porosity.values);
    assert!(
        low >= 0.1 - 1e-15 && high <= 0.3 + 1e-15 && high > low,
        "{low} to {high}"
    );
    let amount: f64 = (volume.values.iter().zip(&porosity.values))
        .map(|(a, p)| a * p)
        .sum();
    let total_mass = numbers(&summary_json(&out)["fields"]["sucrose"]["total_mass"])[0];
    let difference = (amount - total_mass).abs() / total_mass;
    assert!(
        difference < 1e-12,
        "{amount} against {total_mass}: {difference:e}"
    );
    let zonation = property(&data, "zonation");
    assert_eq!(zonation.location, simulation::Location::Point);
    let [low, high] = range(&zonation.values);
    assert!(low >= 0.0 && high <= 1.0 && high > low, "{low} to {high}");
    assert!(zonation.values.iter().all(|z| z.is_finite()));
    let along = property(&data, "perfusion.permeability_along");
    let across = property(&data, "perfusion.permeability_across");
    assert!(across.values.iter().all(|&k| (k - 0.0175).abs() < 1e-15));
    let [low, high] = range(&along.values);
    assert!(
        low >= 0.0156 - 1e-15 && high <= 0.0175 + 1e-15,
        "{low} to {high}"
    );
    assert!(along.values.iter().any(|&k| k < 0.017));

    let channel = variant(&channel_study(), &dir, "channel", |doc| {
        doc.as_object_mut().unwrap().remove("cells");
        doc["time"] = serde_json::json!({"end": 5.0, "dt": 5.0, "adaptive": false,
                                         "outputs": [0.0, 5.0]});
    });
    let out = dir.join("channel");
    assert_success(&voxstrata(&args(&channel, &out, &[])));
    let data = simulation::read_result(&out.join(simulation::RESULT_STORE)).unwrap();
    let area: f64 = property(&data, "mesh.volume").values.iter().sum();
    assert!((area - 40000.0).abs() < 1e-12 * 40000.0, "{area}");
    for name in ["along", "across"] {
        let k = property(&data, &format!("perfusion.permeability_{name}"));
        assert!(k.values.iter().all(|&k| (k - 1.0).abs() < 1e-14), "{name}");
    }
}

/// `result.zarr` holds the totals of the summary per output time: on the SPT toy study (two
/// fields, perfusion and cells), shortened to 5 min, each field's amount, its balance terms, the
/// inflow through each tag of its balance and what it received from the cells, and the amount of
/// each species in the cells, at every output time the numbers of `summary.json` (NaN for the
/// balance of output 0, over no interval); the residual of every balance closes to 1e-8 of its
/// largest term.
#[test]
fn run_writes_the_totals() {
    let dir = scratch("run_writes_the_totals");
    let study = variant(&spt_study(), &dir, "five_minutes", |doc| {
        doc["time"]["end"] = Value::from(300.0);
        doc["time"]["outputs"] = serde_json::json!([0.0, 150.0, 300.0]);
    });
    let out = dir.join("out");
    assert_success(&voxstrata(&args(&study, &out, &[])));
    let data = simulation::read_result(&out.join(simulation::RESULT_STORE)).unwrap();
    let summary = summary_json(&out);
    let total = |name: &str| -> &simulation::Total {
        data.totals
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("no total {name}"))
    };
    let same = |name: &str, expected: &[f64]| {
        let values = &total(name).values;
        assert_eq!(values.len(), 3, "{name}");
        for (t, (a, b)) in values.iter().zip(expected).enumerate() {
            assert!(
                a == b || (a.is_nan() && b.is_nan()),
                "{name} at {t}: {a} against {b}"
            );
        }
    };
    let mut names = Vec::new();
    for field in ["S", "P"] {
        let fs = &summary["fields"][field];
        same(&format!("{field}.amount"), &numbers(&fs["total_mass"]));
        assert_eq!(total(&format!("{field}.amount")).units, "mM*um^2");
        let balances = fs["mass_balance"].as_array().unwrap();
        assert!(balances[0].is_null());
        let term = |key: &str| -> Vec<f64> {
            (balances.iter())
                .map(|b| b.get(key).map_or(f64::NAN, |v| v.as_f64().unwrap()))
                .collect()
        };
        for key in [
            "storage_rate",
            "source",
            "exchange",
            "positivity",
            "advection_defect",
        ] {
            same(&format!("{field}.{key}"), &term(key));
        }
        let tags: Vec<&String> = balances[1]["boundary"]
            .as_object()
            .unwrap()
            .keys()
            .collect();
        assert!(!tags.is_empty());
        for tag in tags {
            let inflow: Vec<f64> = (balances.iter())
                .map(|b| match b.get("boundary") {
                    Some(boundary) => ["advective", "diffusive", "resupply"]
                        .iter()
                        .map(|k| boundary[tag][k].as_f64().unwrap())
                        .sum(),
                    None => f64::NAN,
                })
                .collect();
            let name = match tag.as_str() {
                "(untagged)" => format!("{field}.inflow.untagged"),
                tag => format!("{field}.inflow.{tag}"),
            };
            let values = &total(&name).values;
            for (a, b) in values.iter().zip(&inflow) {
                assert!(
                    (a - b).abs() <= 1e-15 * b.abs() || (a.is_nan() && b.is_nan()),
                    "{name}"
                );
            }
            names.push(name);
        }
        for (t, b) in balances.iter().enumerate().skip(1) {
            let residual = total(&format!("{field}.residual")).values[t];
            let scale = b["storage_rate"].as_f64().unwrap().abs().max(1e-300);
            let largest = ["storage_rate", "exchange", "source"]
                .iter()
                .map(|k| b[k].as_f64().unwrap().abs())
                .fold(scale, f64::max);
            assert!(
                residual.abs() <= 1e-8 * largest,
                "{field} at {t}: {residual:e}"
            );
        }
        same(
            &format!("{field}.from_cells"),
            &numbers(&summary["cells"]["exchanged"][field]),
        );
    }
    for (species, amounts) in summary["cells"]["amounts"].as_object().unwrap() {
        same(&format!("cells.{species}.amount"), &numbers(amounts));
    }
    // The names in a fixed order: per field its amount, the terms, the inflows, the residual and
    // what it received from the cells, then the species in the cells; every inflow of the
    // balances among them.
    let groups: Vec<&str> = (data.totals.iter())
        .map(|t| t.name.split('.').next().unwrap())
        .collect();
    let mut runs = groups.clone();
    runs.dedup();
    assert_eq!(runs, ["S", "P", "cells"], "{groups:?}");
    for field in ["S", "P"] {
        let of: Vec<&str> = (data.totals.iter())
            .map(|t| t.name.as_str())
            .filter(|n| n.starts_with(&format!("{field}.")))
            .collect();
        assert_eq!(of[0], format!("{field}.amount"));
        assert_eq!(of[of.len() - 2], format!("{field}.residual"));
        assert_eq!(of[of.len() - 1], format!("{field}.from_cells"));
    }
    for name in &names {
        assert!(data.totals.iter().any(|t| t.name == *name), "{name}");
    }
    for t in &data.totals {
        assert!(
            !t.units.is_empty() && !t.description.is_empty(),
            "{}",
            t.name
        );
    }
}

/// `result.zarr` holds the information of the run, the attributes of its group `run`: the study as
/// run and its scene, which parse as `study/1` and `scene/1` and are those of the files with
/// their paths cut to file names, the build, the PETSc options of the command line, the
/// processes and threads, the wall time of each phase, and when it started and finished. No
/// attribute of the store names a directory of the machine, the user or the host: the stores are
/// published.
#[test]
fn run_writes_the_run_information() {
    let dir = scratch("run_writes_the_run_information");
    // The SPT toy study (cells, a model file), shortened, every path of it and of its scene
    // absolute, and PETSc options of the study and of the command line naming a file by its
    // absolute path.
    let toy = spt_study().parent().unwrap().to_path_buf();
    let mut scene: Value =
        serde_json::from_str(&std::fs::read_to_string(toy.join("scene.json")).unwrap()).unwrap();
    let absolute = |v: &Value| {
        let path = std::path::absolute(toy.join(v.as_str().unwrap())).unwrap();
        Value::from(path.display().to_string())
    };
    scene["mesh"]["path"] = absolute(&scene["mesh"]["path"]);
    scene["maps"][0]["path"] = absolute(&scene["maps"][0]["path"]);
    let scene_path = dir.join("scene.json");
    std::fs::write(&scene_path, scene.to_string()).unwrap();
    let reasons = dir.join("reasons.txt");
    let study_path = variant(&spt_study(), &dir, "absolute", |doc| {
        doc["scene"] = Value::from(scene_path.display().to_string());
        doc["time"]["end"] = Value::from(60.0);
        doc["time"]["outputs"] = serde_json::json!([0.0, 60.0]);
        doc["solver"]["petsc_options"] =
            Value::from(format!("-ksp_converged_reason ascii:{}", reasons.display()));
    });
    let out = dir.join("out");
    let log = dir.join("log.txt");
    let view = format!(":{}", log.display());
    assert_success(&voxstrata(&args(
        &study_path,
        &out,
        &["-ksp_atol", "1e-50", "-log_view", &view],
    )));
    let data = simulation::read_result(&out.join(simulation::RESULT_STORE)).unwrap();
    let run = data.run.expect("the run information");
    assert_eq!(run.study_file, "absolute.study.json");
    let study = contracts::Study::load(&study_path).unwrap();
    assert_eq!(run.study, study.without_directories());
    let scene = contracts::Scene::load(&study.scene).unwrap();
    assert_eq!(run.scene, scene.without_directories());
    assert_eq!(run.study.scene, Path::new("scene.json"));
    assert_eq!(
        run.study.cells.as_ref().unwrap().model,
        Path::new("spt_liver_cell.xml")
    );
    assert_eq!(
        run.study.solver.petsc_options,
        "-ksp_converged_reason reasons.txt"
    );
    assert_eq!(
        run.petsc_options,
        ["-ksp_atol", "1e-50", "-log_view", "log.txt"]
    );
    assert_eq!((run.processes, run.threads.count), (1, 1));
    assert_eq!(run.voxstrata.version, "0.1.0");
    assert!(!run.voxstrata.commit.is_empty() && run.sbmlsim_core != "unknown");
    let summary = summary_json(&out);
    assert_eq!(
        run.solver.linear_rtol,
        summary["solver"]["linear_rtol"].as_f64().unwrap()
    );
    for phase in ["setup", "pressure", "transport", "output"] {
        assert!(run.phases.contains_key(phase), "{phase}: {:?}", run.phases);
    }
    let finished = run.finished.expect("a finished run");
    assert!(
        run.started.len() == 20 && run.started.ends_with('Z'),
        "{}",
        run.started
    );
    assert!(run.started <= finished, "{} after {finished}", run.started);

    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workspace = manifest
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .display()
        .to_string();
    let mut private = vec!["/home/".to_string(), workspace, dir.display().to_string()];
    private.extend(std::env::var("USER").ok().filter(|u| u.len() >= 4));
    if let Ok(host) = std::fs::read_to_string("/etc/hostname") {
        private.extend(Some(host.trim().to_string()).filter(|h| h.len() >= 4));
    }
    let store = out.join(simulation::RESULT_STORE);
    for (path, bytes) in common::files_below(&store) {
        if path.file_name() != Some(std::ffi::OsStr::new("zarr.json")) {
            continue;
        }
        let text = String::from_utf8_lossy(&bytes);
        for word in &private {
            assert!(
                !text.contains(word.as_str()),
                "{} names {word}",
                path.display()
            );
        }
    }
}

/// The files of the directory `dir` with their contents, by name.
fn tree(dir: &Path) -> std::collections::BTreeMap<String, Vec<u8>> {
    let mut files = std::collections::BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(d).unwrap() {
            let path = e.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else {
                let name = path.strip_prefix(dir).unwrap().display().to_string();
                files.insert(name, std::fs::read(&path).unwrap());
            }
        }
    }
    files
}

/// A raster beyond the cap is refused by name of the option before anything is written or
/// removed: the outputs of an earlier run in `--out` stay as they were, and no flow is written.
#[test]
fn refused_raster_leaves_the_output_untouched() {
    let dir = scratch("refused_raster_leaves_the_output_untouched");
    let out = dir.join("out");
    let spt = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/studies/cells_toy/spt.study.json");
    let first = variant(&spt, &dir, "first", |doc| {
        doc["time"]["end"] = Value::from(60.0);
        doc["time"]["outputs"] = serde_json::json!([0.0, 60.0]);
    });
    assert_success(&voxstrata(&args(&first, &out, &[])));
    std::fs::remove_file(out.join("pressure.vtu")).ok();
    let before = tree(&out);
    assert!(before.contains_key("S_1.vtu") && before.keys().any(|k| k.starts_with("result.zarr")));
    let huge = variant(&lobule_study(), &dir, "huge", |doc| {
        doc["result"] = serde_json::json!({"raster": {"um_per_px": 1e-5, "levels": 1}});
    });
    let run = voxstrata(&args(&huge, &out, &[]));
    assert!(!run.status.unwrap().success(), "{}", run.stdout);
    assert!(
        run.stderr.contains("result.raster.um_per_px"),
        "{}",
        run.stderr
    );
    assert!(tree(&out) == before, "the output directory changed");
    assert!(!out.join("pressure.vtu").exists());
    // On two processes every process refuses, and nothing changes either.
    if let Some(run) = voxstrata_parallel(2, &args(&huge, &out, &[])) {
        assert!(!run.status.unwrap().success(), "{}", run.stdout);
        assert!(
            run.stderr.contains("result.raster.um_per_px"),
            "{}",
            run.stderr
        );
        assert!(
            tree(&out) == before,
            "the output directory changed on 2 processes"
        );
    }
}

/// A run removes the earlier `result.zarr` with the earlier VTU files, so a run which fails
/// after that and before it makes its own store (here the tag `__x` of the mesh, which cannot
/// name an array) leaves no earlier store, marked complete, beside the new files.
#[test]
fn earlier_store_goes_with_the_earlier_outputs() {
    let dir = scratch("earlier_store_goes_with_the_earlier_outputs");
    let out = dir.join("out");
    assert_success(&voxstrata(&args(&lobule_study(), &out, &[])));
    let store = out.join(simulation::RESULT_STORE);
    assert!(store.is_dir());
    let lobule = lobule_study();
    let testdata = lobule.parent().unwrap().join("../..");
    let msh = std::fs::read_to_string(testdata.join("meshes/lobule_toy.msh")).unwrap();
    assert!(msh.contains("\"section_edge\""));
    let mesh = dir.join("bad_tag.msh");
    std::fs::write(&mesh, msh.replace("\"section_edge\"", "\"__x\"")).unwrap();
    let mut scene: Value = serde_json::from_str(
        &std::fs::read_to_string(lobule.with_file_name("scene.json")).unwrap(),
    )
    .unwrap();
    scene["mesh"]["path"] = Value::from(mesh.display().to_string());
    scene["maps"][0]["path"] =
        Value::from(lobule.with_file_name("zonation.zarr").display().to_string());
    let scene_path = dir.join("scene.json");
    std::fs::write(&scene_path, scene.to_string()).unwrap();
    let failing = variant(&lobule, &dir, "failing", |doc| {
        doc["scene"] = Value::from(scene_path.display().to_string());
    });
    let run = voxstrata(&args(&failing, &out, &[]));
    assert!(!run.status.unwrap().success());
    assert!(run.stderr.contains("__x"), "{}", run.stderr);
    assert!(!store.exists(), "the earlier store is still there");
}

/// `result.zarr` of an earlier run in the output directory is replaced whole: `lobule_toy` (the
/// field `sucrose`) and then the SPT cells on `cells_toy` (the fields `S` and `P`) into one
/// `--out` leave the store of the second run alone, without `fields/sucrose`. The root
/// attributes name the files of the run by their file names.
#[test]
fn earlier_result_is_replaced() {
    let dir = scratch("earlier_result_is_replaced");
    let out = dir.join("out");
    let store = out.join(simulation::RESULT_STORE);
    assert_success(&voxstrata(&args(&lobule_study(), &out, &[])));
    assert!(store.join("fields/sucrose").is_dir());
    let first = simulation::read_result(&store).unwrap();
    assert_eq!(first.meta.study, "study.json");
    assert!(first.meta.complete);
    let spt = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/studies/cells_toy/spt.study.json");
    let short = variant(&spt, &dir, "short", |doc| {
        doc["time"]["end"] = Value::from(60.0);
        doc["time"]["outputs"] = serde_json::json!([0.0, 60.0]);
    });
    assert_success(&voxstrata(&args(&short, &out, &[])));
    let mut fields: Vec<String> = std::fs::read_dir(store.join("fields"))
        .unwrap()
        .map(|e| e.unwrap())
        .filter(|e| e.file_type().unwrap().is_dir())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    fields.sort();
    assert_eq!(fields, ["P", "S"]);
    let data = simulation::read_result(&store).unwrap();
    let ids: Vec<&str> = data.meta.fields.iter().map(|f| f.id.as_str()).collect();
    assert_eq!(ids, ["S", "P"]);
    assert_eq!(data.meta.study, "short.study.json");
    assert_eq!(data.meta.scene, "scene.json");
    assert_eq!((data.meta.written, data.meta.complete), (2, true));
    assert!(!data.cell_elements.is_empty());
}

/// `result.zarr` carries the slide of the scene in its root attributes, verbatim; the dosed field
/// is run for one short step.
#[test]
fn result_carries_the_slide() {
    let dir = scratch("result_carries_the_slide");
    let study = variant(
        &slide_field("281mg_m1", "spt.study.json"),
        &dir,
        "short",
        |doc| {
            doc["time"]["end"] = Value::from(60.0);
            doc["time"]["outputs"] = serde_json::json!([0.0, 60.0]);
        },
    );
    let out = dir.join("out");
    assert_success(&voxstrata(&args(&study, &out, &[])));
    let data = simulation::read_result(&out.join(simulation::RESULT_STORE)).unwrap();
    let slide = data.meta.slide.expect("slide attributes");
    assert_eq!(slide.name, "mouse_apap_281mg_m1_he");
    assert_eq!(slide.um_per_px, 0.2210677572676025);
    // A scene without one writes none.
    let plain = dir.join("plain");
    assert_success(&voxstrata(&args(&lobule_study(), &plain, &[])));
    let data = simulation::read_result(&plain.join(simulation::RESULT_STORE)).unwrap();
    assert!(data.meta.slide.is_none());
}

/// The study of vessel set 10 (`testdata/studies/voxels`) in the terminal mode `mode` (`beads`
/// or `trees`) at `voxel_um` over 1 s, its output times 0 and 1 s ([`voxel_study_over`]).
fn voxel_study(dir: &Path, mode: &str, voxel_um: f64) -> PathBuf {
    voxel_study_over(dir, mode, voxel_um, &[0.0, 1.0], |_| {})
}

/// The study of vessel set 10 (`testdata/studies/voxels`) in the terminal mode `mode` (`beads`
/// or `trees`) at `voxel_um` with the output times `outputs` (to `time.end`, the last), changed
/// by `change`, written into `dir` with its scene as `<mode>_<voxel_um>.study.json` and
/// `.scene.json`: the scene's vessel set by its absolute path. The shipped studies run 300 s,
/// too long for the debug build: the transport of set 10 at 1000 um takes about a second of
/// the debug build per second of the run with beads, more with trees.
fn voxel_study_over(
    dir: &Path,
    mode: &str,
    voxel_um: f64,
    outputs: &[f64],
    change: impl FnOnce(&mut Value),
) -> PathBuf {
    let voxels = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/voxels");
    let read = |name: &str| -> Value {
        serde_json::from_str(&std::fs::read_to_string(voxels.join(name)).unwrap()).unwrap()
    };
    let mut scene = read(&format!("vessels_10_ged_{mode}.scene.json"));
    let set = voxels.join(scene["mesh"]["path"].as_str().unwrap());
    scene["mesh"]["path"] = Value::from(set.canonicalize().unwrap().display().to_string());
    scene["mesh"]["voxel_um"] = Value::from(voxel_um);
    let mut study = read(&format!("vessels_10_ged_{mode}.study.json"));
    let name = format!("{mode}_{voxel_um}");
    study["scene"] = Value::from(format!("{name}.scene.json"));
    study["time"]["end"] = Value::from(*outputs.last().unwrap());
    study["time"]["outputs"] = Value::from(outputs);
    change(&mut study);
    std::fs::write(dir.join(format!("{name}.scene.json")), scene.to_string()).unwrap();
    let path = dir.join(format!("{name}.study.json"));
    std::fs::write(&path, study.to_string()).unwrap();
    path
}

/// The array `path` (`/a/b`) of the store `result.zarr` in `out`: its shape and its values.
fn zarr_array<T: zarrs::array::ElementOwned>(out: &Path, path: &str) -> (Vec<u64>, Vec<T>) {
    let storage = std::sync::Arc::new(
        zarrs::filesystem::FilesystemStore::new(out.join("result.zarr")).unwrap(),
    );
    let array = zarrs::array::Array::open(storage, path).unwrap();
    let values: Vec<T> = array.retrieve_array_subset(&array.subset_all()).unwrap();
    (array.shape().to_vec(), values)
}

/// The JSON of the metadata `zarr.json` of the node `path` (`a/b`) of the store in `out`.
fn zarr_metadata(out: &Path, path: &str) -> Value {
    let file = out.join("result.zarr").join(path).join("zarr.json");
    serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap()
}

/// The beads study of vessel set 10 at `voxel_um` ([`voxel_study`]).
fn voxel_beads_study(dir: &Path, voxel_um: f64) -> PathBuf {
    voxel_study(dir, "beads", voxel_um)
}

/// A voxel study runs on the voxel engine, before and without PETSc: PETSc's options name a file
/// that does not exist, which would fail its initialization. The run writes `summary.json` of
/// `voxel-summary/2` and the store `result/5`; the device is the one asked for.
#[test]
fn voxel_study_runs_without_petsc_and_writes_result_5() {
    let dir = scratch("voxel_study_runs_without_petsc_and_writes_result_5");
    let study = voxel_beads_study(&dir, 1000.0);
    let out = dir.join("out");
    let no_petsc = PathBuf::from(format!(
        "-options_file {}",
        dir.join("no-such-petsc-options").display()
    ));
    let mut run_args = args(&study, &out, &[]);
    run_args.extend(["--device".to_string(), "cpu".to_string()]);
    let started = std::time::Instant::now();
    let run = voxstrata_with_env(&run_args, &[("PETSC_OPTIONS", &no_petsc)]);
    assert_success(&run);
    println!("voxel run of set 10 at 1000 um: {:?}", started.elapsed());
    // The line of the solve names the device and the precision as the summary spells them.
    assert!(
        run.stdout.contains("; cpu in double precision, 1 thread\n"),
        "{}",
        run.stdout
    );
    // The engine runs the whole study: no line names parts it does not run; a line per field
    // tells of its transport.
    assert!(!run.stderr.contains("does not run"), "{}", run.stderr);
    assert!(run.stdout.contains("transport of ged: "), "{}", run.stdout);
    // A line on stderr at the start of each phase, and from the transport at each output time,
    // in their order: where the run is, and how long it has left.
    let progress: Vec<&str> = (run.stderr.lines())
        .filter_map(|l| l.strip_prefix("voxstrata: voxel run: "))
        .collect();
    let at = |start: &str| {
        (progress.iter())
            .position(|l| l.starts_with(start))
            .unwrap_or_else(|| panic!("no line '{start}' in {progress:?}"))
    };
    let phases = [
        "setup",
        "perfusion",
        "properties",
        "transport of ged: plan",
        "transport of ged: steps",
        "transport of ged: 0.000 s of 1.000 s",
        "transport of ged: 1.000 s of 1.000 s",
        "totals",
    ];
    let order: Vec<usize> = phases.iter().map(|p| at(p)).collect();
    assert!(order.is_sorted(), "{progress:?}");
    assert!(
        progress[at("transport of ged: 1.000 s")].contains(" left"),
        "{progress:?}"
    );
    // The same options stop a run of the finite elements, in PETSc's initialization.
    let fem = voxstrata_with_env(
        &args(&lobule_study(), &dir.join("fem"), &[]),
        &[("PETSC_OPTIONS", &no_petsc)],
    );
    assert_eq!(fem.status.unwrap().code(), Some(1), "{}", fem.stderr);
    assert!(fem.stderr.contains("PETSc"), "{}", fem.stderr);

    let text = std::fs::read_to_string(out.join("summary.json")).unwrap();
    let summary: Value = serde_json::from_str(&text).unwrap();
    let schema: Value = serde_json::from_str(
        &std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../schemas/voxel-summary-2.schema.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let validator = jsonschema::validator_for(&schema).unwrap();
    let errors: Vec<String> = validator
        .iter_errors(&summary)
        .map(|e| e.to_string())
        .collect();
    assert!(errors.is_empty(), "{errors:?}\n{summary}");
    let parsed: contracts::VoxelSummary = serde_json::from_str(&text).unwrap();
    assert_eq!(parsed.version, "voxel-summary/2");
    assert_eq!(parsed.device.used, contracts::VoxelDevice::Cpu);
    assert_eq!(parsed.device.requested, contracts::DeviceChoice::Cpu);
    assert_eq!(parsed.grid.dims, [100, 100, 20]);
    assert_eq!(parsed.threads.count, 1);
    // Three bead tags, flow in by the inflow beads and out by the venous one, balanced.
    let beads = &parsed.perfusion.held;
    let tags: Vec<&str> = beads.iter().map(|b| b.tag.as_str()).collect();
    assert_eq!(tags, ["A_terminal", "P_terminal", "V_terminal"]);
    assert!(beads[0].flow_um3_per_s > 0.0 && beads[1].flow_um3_per_s > 0.0);
    assert!(beads[2].flow_um3_per_s < 0.0);
    assert!(
        parsed.perfusion.imbalance <= 1e-10,
        "{}",
        parsed.perfusion.imbalance
    );
    let phases = parsed.phases;
    for phase in [
        phases.setup,
        phases.perfusion,
        phases.transport,
        phases.output,
    ] {
        assert!(phase > 0.0 && phase <= phases.total, "{phases:?}");
    }

    let store = out.join("result.zarr");
    let root: Value =
        serde_json::from_str(&std::fs::read_to_string(store.join("zarr.json")).unwrap()).unwrap();
    let meta = &root["attributes"]["voxstrata"];
    assert_eq!(meta["contract"], "result/5");
    assert_eq!(
        meta["properties"],
        serde_json::json!([
            "pressure",
            "lumen_fraction",
            "tissue_fraction",
            "held_tag",
            "velocity_x",
            "velocity_y",
            "velocity_z"
        ])
    );
    for property in [
        "pressure",
        "lumen_fraction",
        "tissue_fraction",
        "held_tag",
        "velocity_x",
        "velocity_y",
        "velocity_z",
    ] {
        let level_0 = store.join("properties").join(property).join("0");
        assert!(level_0.join("zarr.json").is_file(), "{level_0:?}");
    }
    // The pressure lies between the venous and the portal bead pressures.
    let level_0: Value = serde_json::from_str(
        &std::fs::read_to_string(store.join("properties/pressure/0/zarr.json")).unwrap(),
    )
    .unwrap();
    let range = numbers(&level_0["attributes"]["range"]);
    assert!(
        range[0] >= 540.4 - 1e-3 && range[1] <= 1113.9 + 1e-3,
        "{range:?}"
    );
    // The vessel pieces, for the tubes of a viewer, without a flow in the beads mode.
    assert!(store.join("vessels/start/zarr.json").is_file());
    // The run's record names the command line without the directories of its paths, and the
    // study it ran by the size of its file; the store holds a copy of it, its paths cut to their
    // names.
    let record = &meta["provenance"];
    let name = study.file_name().unwrap().to_str().unwrap();
    assert_eq!(
        record["run"]["command"],
        serde_json::json!(["voxstrata", "run", name, "--out", "out", "--device", "cpu"])
    );
    assert_eq!(record["simulation"]["study"]["name"], name);
    let bytes = std::fs::read(&study).unwrap();
    assert_eq!(record["simulation"]["study"]["bytes"], bytes.len());
    let mut cut: Value = serde_json::from_slice(&bytes).unwrap();
    contracts::Study::json_without_directories(&mut cut);
    let copy = std::fs::read(store.join("inputs").join(name)).unwrap();
    assert_eq!(serde_json::from_slice::<Value>(&copy).unwrap(), cut);
    assert!(record["run"]["ended_utc"].is_string(), "{record}");
}

/// A voxel run started with an argument that is no UTF-8 (the path of a study in a directory
/// whose name holds the byte 0xff, as a file system allows) runs, and its record has the command
/// line, each argument without its directories.
#[test]
fn a_voxel_run_records_a_command_line_that_is_no_utf8() {
    use std::os::unix::ffi::OsStrExt;
    let dir = scratch("a_voxel_run_records_a_command_line_that_is_no_utf8");
    let studies = dir.join(std::ffi::OsStr::from_bytes(b"studies-\xff"));
    std::fs::create_dir_all(&studies).unwrap();
    let study = voxel_beads_study(&studies, 1000.0);
    assert!(study.to_str().is_none(), "{study:?}");
    let out = dir.join("out");
    let args: Vec<std::ffi::OsString> = vec![
        "run".into(),
        study.clone().into(),
        "--out".into(),
        out.clone().into(),
        "--device".into(),
        "cpu".into(),
    ];
    let run = voxstrata_with_env(&args, &[]);
    assert_success(&run);
    let root = zarr_metadata(&out, "");
    let name = study.file_name().unwrap().to_str().unwrap();
    assert_eq!(
        root["attributes"]["voxstrata"]["provenance"]["run"]["command"],
        serde_json::json!(["voxstrata", "run", name, "--out", "out", "--device", "cpu"])
    );
}

/// A study of any file name runs: `voxstrata run "my plain.study.json"` records the study by its
/// name and stores its copy by a plain name of its own.
#[test]
fn a_voxel_study_of_any_file_name_runs() {
    let dir = scratch("a_voxel_study_of_any_file_name_runs");
    let study = voxel_beads_study(&dir, 1000.0);
    let spaced = dir.join("my plain.study.json");
    std::fs::rename(&study, &spaced).unwrap();
    let out = dir.join("out");
    let args: Vec<std::ffi::OsString> = vec![
        "run".into(),
        spaced.into(),
        "--out".into(),
        out.clone().into(),
        "--device".into(),
        "cpu".into(),
    ];
    let run = voxstrata_with_env(&args, &[]);
    assert_success(&run);
    let root = zarr_metadata(&out, "");
    let record = &root["attributes"]["voxstrata"]["provenance"]["simulation"]["study"];
    assert_eq!(record["name"], "my plain.study.json");
    assert_eq!(record["stored"], "inputs/my_plain.study.json");
    assert!(out.join("result.zarr/inputs/my_plain.study.json").is_file());
}

/// `--device cuda` where no CUDA device opens (none visible: `CUDA_VISIBLE_DEVICES=-1`, on a
/// machine with a GPU as without) stops with an error naming CUDA; a voxel run takes no PETSc
/// options, and a study of the finite elements no device.
#[test]
fn voxel_runs_refuse_what_they_cannot_do() {
    let dir = scratch("voxel_runs_refuse_what_they_cannot_do");
    let study = voxel_beads_study(&dir, 4000.0);
    let out = dir.join("out");
    let mut cuda = args(&study, &out, &[]);
    cuda.extend(["--device".to_string(), "cuda".to_string()]);
    let run = voxstrata_with_env(&cuda, &[("CUDA_VISIBLE_DEVICES", Path::new("-1"))]);
    assert_eq!(run.status.unwrap().code(), Some(1), "{}", run.stderr);
    assert!(run.stderr.contains("CUDA"), "{}", run.stderr);
    assert!(run.stderr.contains("hint: --device cpu"), "{}", run.stderr);

    let run = voxstrata(&args(&study, &out, &["-ksp_monitor"]));
    assert_eq!(run.status.unwrap().code(), Some(1), "{}", run.stderr);
    assert!(run.stderr.contains("PETSc options"), "{}", run.stderr);

    for flag in ["--no-vtu", "--no-zarr"] {
        let mut no_format = args(&study, &out, &[]);
        no_format.push(flag.to_string());
        let run = voxstrata(&no_format);
        assert_eq!(
            run.status.unwrap().code(),
            Some(1),
            "{flag}: {}",
            run.stderr
        );
        assert!(run.stderr.contains(flag), "{flag}: {}", run.stderr);
    }

    // Under mpiexec (as MPICH and Open MPI tell a process): one process only.
    for name in ["PMI_SIZE", "OMPI_COMM_WORLD_SIZE"] {
        let run = voxstrata_with_env(&args(&study, &out, &[]), &[(name, Path::new("2"))]);
        assert_eq!(
            run.status.unwrap().code(),
            Some(1),
            "{name}: {}",
            run.stderr
        );
        assert!(run.stderr.contains("one process"), "{name}: {}", run.stderr);
    }

    // Set 10 at 10 um, 2e11 voxels, needs more host memory than any host has: refused before
    // the vessel set is read or anything allocated.
    let mut huge = args(&voxel_beads_study(&dir, 10.0), &out, &[]);
    huge.extend(["--device".to_string(), "cpu".to_string()]);
    let run = voxstrata(&huge);
    assert_eq!(run.status.unwrap().code(), Some(1), "{}", run.stderr);
    assert!(
        run.stderr
            .contains("bytes of host memory for its 200000000000 voxels"),
        "{}",
        run.stderr
    );
    assert!(!out.exists(), "a refused run writes nothing");

    let mut fem = args(&lobule_study(), &out, &[]);
    fem.extend(["--device".to_string(), "cpu".to_string()]);
    let run = voxstrata(&fem);
    assert_eq!(run.status.unwrap().code(), Some(1), "{}", run.stderr);
    assert!(run.stderr.contains("--device"), "{}", run.stderr);
}

/// Terminals on the lower faces of the box, each at the end of a segment that lies wholly outside
/// it: the closed box holds them, so a beads run places their beads, and the store's vessels
/// (for a viewer's tubes) are the segments as pieces without a voxel, every one outside the box.
#[test]
fn terminals_on_the_lower_faces_reached_from_outside_end_their_vessels_there() {
    let dir = scratch("terminals_on_the_lower_faces_reached_from_outside_end_their_vessels_there");
    // Star trees of one segment: the hub of tree t at [100 t, 0, 0] mm, its terminal at
    // [100 t + 10, 20, 3] mm. The box's lower corner in y and z is the terminals' y and z.
    let set = dir.join("set");
    vessels::fixture::write_fixture(&set, 1, vessels::fixture::FixtureSchema::Regenerated).unwrap();
    let scene = serde_json::json!({
        "version": "scene/1",
        "dimension": 3,
        "units": {"length": "um"},
        "mesh": {
            "format": "voxels",
            "path": set.display().to_string(),
            "bounds_um": [[10000, 20000, 3000], [210000, 30000, 13000]],
            "voxel_um": 2000.0,
            "terminals": "beads",
            "bead_um": 4000.0
        }
    });
    std::fs::write(dir.join("stars.scene.json"), scene.to_string()).unwrap();
    let voxels = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/voxels");
    let mut study: Value = serde_json::from_str(
        &std::fs::read_to_string(voxels.join("vessels_10_ged_beads.study.json")).unwrap(),
    )
    .unwrap();
    study["scene"] = Value::from("stars.scene.json");
    let path = dir.join("stars.study.json");
    std::fs::write(&path, study.to_string()).unwrap();

    let out = dir.join("out");
    let mut run_args = args(&path, &out, &[]);
    run_args.extend(["--device".to_string(), "cpu".to_string()]);
    let run = voxstrata(&run_args);
    assert_success(&run);
    assert!(!run.stderr.contains("no vessels"), "{}", run.stderr);
    let store = out.join("result.zarr");
    assert!(store.join("properties/held_tag/0/zarr.json").is_file());
    // Each tree's one segment of about 22 mm, in pieces of at most a voxel (2 mm), the last
    // ending at the terminal on the box's lower corner in y and z; no piece lies in the box.
    let (shape, start) = zarr_array::<f64>(&out, "/vessels/start");
    let (_, end) = zarr_array::<f64>(&out, "/vessels/end");
    assert_eq!(shape, [3 * 12, 3]);
    let outside = |p: &[f64]| p[1] < 20000.0 || p[2] < 3000.0;
    for (start, end) in start.chunks(3).zip(end.chunks(3)) {
        assert!(outside(start), "{start:?}");
        assert!(
            outside(end) || (end[1] == 20000.0 && end[2] == 3000.0),
            "{end:?}"
        );
    }
    // The portal beads, at the highest pressure, feed the venous ones.
    let summary = summary_json(&out);
    let flow = |n: usize| {
        summary["perfusion"]["held"][n]["flow_um3_per_s"]
            .as_f64()
            .unwrap()
    };
    assert!(flow(1) > 0.0 && flow(2) < 0.0, "{summary}");
}

/// A beads run needs only the terminals: trees whose leaf no terminal names has a radius that is
/// no radius are no graph, so the store has no vessels for a viewer's tubes, which the run notes
/// once, and the run goes on with its beads.
#[test]
fn a_beads_run_goes_on_without_the_vessels_its_trees_cannot_give() {
    let dir = scratch("a_beads_run_goes_on_without_the_vessels_its_trees_cannot_give");
    // Star trees of two segments: the hub of tree t at [100 t, 0, 0] mm, the terminal at
    // [100 t + 10, 20, 3] mm on the box's lower corner in y and z, the leaf of radius 0 at
    // [100 t + 20, 21, 4] mm inside the box.
    let set = dir.join("set");
    vessels::fixture::write_fixture_with_a_leaf(&set, 0.0).unwrap();
    let scene = serde_json::json!({
        "version": "scene/1",
        "dimension": 3,
        "units": {"length": "um"},
        "mesh": {
            "format": "voxels",
            "path": set.display().to_string(),
            "bounds_um": [[10000, 20000, 3000], [210000, 30000, 13000]],
            "voxel_um": 2000.0,
            "terminals": "beads",
            "bead_um": 4000.0
        }
    });
    std::fs::write(dir.join("leaf.scene.json"), scene.to_string()).unwrap();
    let voxels = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/voxels");
    let mut study: Value = serde_json::from_str(
        &std::fs::read_to_string(voxels.join("vessels_10_ged_beads.study.json")).unwrap(),
    )
    .unwrap();
    study["scene"] = Value::from("leaf.scene.json");
    let path = dir.join("leaf.study.json");
    std::fs::write(&path, study.to_string()).unwrap();

    let out = dir.join("out");
    let mut run_args = args(&path, &out, &[]);
    run_args.extend(["--device".to_string(), "cpu".to_string()]);
    let run = voxstrata(&run_args);
    assert_success(&run);
    let lines: Vec<&str> = (run.stderr.lines())
        .filter(|line| line.contains("no vessels"))
        .collect();
    assert_eq!(lines.len(), 1, "{}", run.stderr);
    assert!(
        lines[0].starts_with("voxstrata: the store has no vessels for a viewer's tubes"),
        "{}",
        run.stderr
    );
    assert!(
        lines[0].contains("segment 1") && lines[0].contains("radius 0 um"),
        "{}",
        run.stderr
    );
    let store = out.join("result.zarr");
    assert!(store.join("properties/held_tag/0/zarr.json").is_file());
    assert!(!store.join("vessels").exists());
    // The portal beads, at the highest pressure, feed the venous ones.
    let summary = summary_json(&out);
    let flow = |n: usize| {
        summary["perfusion"]["held"][n]["flow_um3_per_s"]
            .as_f64()
            .unwrap()
    };
    assert!(flow(1) > 0.0 && flow(2) < 0.0, "{summary}");
}

/// A study of the finite elements' scene with a `voxel` section goes to the voxel engine, which
/// refuses it and says how to run it on the finite elements: leave `voxel` out.
#[test]
fn a_mesh_study_with_voxel_options_is_told_to_leave_them_out() {
    let dir = scratch("a_mesh_study_with_voxel_options_is_told_to_leave_them_out");
    let study = coarse_study(&dir, 0);
    let mut value: Value = serde_json::from_str(&std::fs::read_to_string(&study).unwrap()).unwrap();
    value["voxel"] = serde_json::json!({"precision": "double"});
    std::fs::write(&study, value.to_string()).unwrap();
    let out = dir.join("out");
    let run = voxstrata(&args(&study, &out, &[]));
    let stderr = &run.stderr;
    assert_eq!(run.status.unwrap().code(), Some(1), "{stderr}");
    assert!(
        stderr.contains("this scene is gmsh")
            && stderr.contains("leave voxel out to run it on the finite elements"),
        "{stderr}"
    );
    assert!(!out.exists(), "{stderr}");
}

/// A voxel study with a mistake of its own reports it, as the voxel engine loads it, whatever
/// `--device` asks for and before PETSc: not a refusal of `--device` that blames the finite
/// elements, not CUDA's missing device, not PETSc's options. A study that does not load at all
/// reports its own error with `--device` too.
#[test]
fn an_invalid_voxel_study_reports_its_own_error_before_petsc() {
    let dir = scratch("an_invalid_voxel_study_reports_its_own_error_before_petsc");
    let study = voxel_beads_study(&dir, 4000.0);
    let mut value: Value = serde_json::from_str(&std::fs::read_to_string(&study).unwrap()).unwrap();
    value["voxel"] = serde_json::json!({"curve_dt": 0});
    std::fs::write(&study, value.to_string()).unwrap();
    let out = dir.join("out");
    let no_petsc = PathBuf::from(format!(
        "-options_file {}",
        dir.join("no-such-petsc-options").display()
    ));
    let no_cuda = PathBuf::from("-1");
    for device in [None, Some("cpu"), Some("cuda"), Some("auto")] {
        let mut run_args = args(&study, &out, &[]);
        if let Some(device) = device {
            run_args.extend(["--device".to_string(), device.to_string()]);
        }
        let run = voxstrata_with_env(
            &run_args,
            &[
                ("PETSC_OPTIONS", &no_petsc),
                ("CUDA_VISIBLE_DEVICES", &no_cuda),
            ],
        );
        let stderr = &run.stderr;
        assert_eq!(run.status.unwrap().code(), Some(1), "{device:?}: {stderr}");
        assert!(
            stderr.contains("voxel.curve_dt must be finite and > 0"),
            "{device:?}: {stderr}"
        );
        for other in ["--device", "finite elements", "PETSc", "CUDA"] {
            assert!(!stderr.contains(other), "{device:?}: {other}: {stderr}");
        }
    }
    assert!(!out.exists(), "a refused run writes nothing");

    let mut absent = args(&dir.join("absent.study.json"), &out, &[]);
    absent.extend(["--device".to_string(), "cpu".to_string()]);
    let run = voxstrata_with_env(&absent, &[("PETSC_OPTIONS", &no_petsc)]);
    assert_eq!(run.status.unwrap().code(), Some(1), "{}", run.stderr);
    assert!(run.stderr.contains("absent.study.json"), "{}", run.stderr);
    assert!(!run.stderr.contains("--device"), "{}", run.stderr);
}

/// A voxel run transports the study's fields and writes each at every output time: level 0 of
/// `fields/ged` is `[T, nz, ny, nx]`, every level has a range per output time, a voxel outside
/// the blood (a bead) is NaN, and the summary has the transport's steps.
#[test]
fn voxel_run_writes_fields_at_every_output_time() {
    let dir = scratch("voxel_run_writes_fields_at_every_output_time");
    // From the study's empty tissue the beads fill it: the range grows over time.
    let study = voxel_study_over(&dir, "beads", 1000.0, &[0.0, 15.0, 30.0], |_| {});
    let out = dir.join("out");
    let mut run_args = args(&study, &out, &[]);
    run_args.extend(["--device".to_string(), "cpu".to_string()]);
    let run = voxstrata(&run_args);
    assert_success(&run);
    assert!(run.stdout.contains("transport of ged: "), "{}", run.stdout);

    let (shape, values) = zarr_array::<f32>(&out, "/fields/ged/0");
    assert_eq!(shape, [3, 20, 100, 100]);
    let (_, bead) = zarr_array::<f32>(&out, "/properties/held_tag/0");
    let voxels = bead.len();
    for (t, at) in values.chunks(voxels).enumerate() {
        for (n, (&u, &tag)) in at.iter().zip(&bead).enumerate() {
            assert_eq!(
                u.is_nan(),
                tag > 0.0,
                "time {t}, voxel {n}: {u} with bead {tag}"
            );
            assert!(u.is_nan() || u >= 0.0, "time {t}, voxel {n}: {u}");
        }
    }
    let levels =
        zarr_metadata(&out, "fields/ged")["attributes"]["ome"]["multiscales"][0]["datasets"]
            .as_array()
            .unwrap()
            .len();
    assert_eq!(levels, 2);
    for level in 0..levels {
        let range = &zarr_metadata(&out, &format!("fields/ged/{level}"))["attributes"]["range"];
        let ranges: Vec<Vec<f64>> = (range.as_array().unwrap().iter()).map(numbers).collect();
        assert_eq!(ranges.len(), 3, "level {level}: {range}");
        assert_eq!(ranges[0], [0.0, 0.0], "level {level}");
        assert!(
            ranges[1][1] > 0.0 && ranges[2][1] >= ranges[1][1] && ranges[2][1] <= 0.5 + 1e-6,
            "level {level}: {range}"
        );
    }
    // The vessels of the beads mode are the trees' graph, not transported: NaN at each time.
    let (shape, lumen) = zarr_array::<f32>(&out, "/vessels/ged");
    assert_eq!(shape[0], 3);
    assert!(lumen.iter().all(|u| u.is_nan()));

    let summary: contracts::VoxelSummary =
        serde_json::from_str(&std::fs::read_to_string(out.join("summary.json")).unwrap()).unwrap();
    let [transport] = summary.transport.as_slice() else {
        panic!("one field: {:?}", summary.transport);
    };
    assert_eq!(transport.field, "ged");
    // The shipped step, 0.25 s, to 30 s.
    assert_eq!((transport.dt, transport.steps), (0.25, 120));
    // Set 10's field hardly diffuses at the step: Jacobi, in a few iterations.
    let diffusion = transport.diffusion.expect("ged diffuses");
    assert_eq!(
        diffusion.preconditioner,
        contracts::VoxelPreconditioner::Jacobi
    );
    assert!(diffusion.kappa < 1.0, "{diffusion:?}");
    assert!(diffusion.iterations_max <= 3, "{diffusion:?}");
    assert!(summary.phases.transport > 0.0);
}

/// `voxel.images` chooses per output time the images written and their first level: here the
/// field `ged` from level 1 at every output time and every image from level 0 at time 0 alone.
/// Level 0 of `ged` has a chunk at time 0 and none after (NaN where read, its range `null`),
/// level 1 (the coarsest of the grid of 1000 um) one per time.
#[test]
fn an_image_selection_writes_what_it_names() {
    let dir = scratch("an_image_selection_writes_what_it_names");
    let study = voxel_study_over(&dir, "beads", 1000.0, &[0.0, 1.0, 2.0], |study| {
        study["voxel"] = serde_json::json!({
            "images": [{"images": ["ged"], "level": 1}, {"times": [0]}]
        });
    });
    let out = dir.join("out");
    let mut run_args = args(&study, &out, &[]);
    run_args.extend(["--device".to_string(), "cpu".to_string()]);
    assert_success(&voxstrata(&run_args));

    let level_0 = out.join("result.zarr/fields/ged/0/c");
    assert!(level_0.join("0").is_dir());
    for t in ["1", "2"] {
        assert!(
            !level_0.join(t).exists(),
            "level 0 at time {t} is not written"
        );
    }
    let level_1 = out.join("result.zarr/fields/ged/1/c");
    for t in ["0", "1", "2"] {
        assert!(level_1.join(t).is_dir(), "level 1 at time {t} is written");
    }
    let (shape, values) = zarr_array::<f32>(&out, "/fields/ged/0");
    let voxels = (shape[1] * shape[2] * shape[3]) as usize;
    let finite = |at: &[f32]| at.iter().filter(|u| u.is_finite()).count();
    let times: Vec<&[f32]> = values.chunks(voxels).collect();
    assert!(finite(times[0]) > 0);
    assert_eq!((finite(times[1]), finite(times[2])), (0, 0));
    let range = &zarr_metadata(&out, "fields/ged/0")["attributes"]["range"];
    assert!(
        range[0].is_array() && range[1].is_null() && range[2].is_null(),
        "{range}"
    );

    let (shape, values) = zarr_array::<f32>(&out, "/fields/ged/1");
    let voxels = (shape[1] * shape[2] * shape[3]) as usize;
    for (t, at) in values.chunks(voxels).enumerate() {
        assert!(finite(at) > 0, "level 1 at time {t}");
    }
}

/// The totals of a trees run, read from the store: per field the amounts in the blood and in
/// the lumen, the inflow and outflow per root tag and the continuity amount at every output and
/// curve time, and the balance residual, which closes to rounding on the CPU.
#[test]
fn totals_close_the_balance() {
    let dir = scratch("totals_close_the_balance");
    // An output time off the curve grid, 0.6 s, has its totals too.
    let study = voxel_study_over(&dir, "trees", 1000.0, &[0.0, 0.6, 1.0], |study| {
        study["voxel"] = serde_json::json!({"curve_dt": 0.25});
    });
    let out = dir.join("out");
    let mut run_args = args(&study, &out, &[]);
    run_args.extend(["--device".to_string(), "cpu".to_string()]);
    assert_success(&voxstrata(&run_args));

    let names = zarr_metadata(&out, "totals")["attributes"]["names"].clone();
    let mut expected = vec![
        "ged.amount.blood".to_string(),
        "ged.amount.lumen".to_string(),
    ];
    for tag in ["A_root", "P_root", "V_root"] {
        expected.push(format!("ged.inflow.{tag}"));
        expected.push(format!("ged.outflow.{tag}"));
    }
    expected.extend(["ged.continuity".to_string(), "ged.residual".to_string()]);
    assert_eq!(names, serde_json::json!(expected));
    let total = |name: &str| zarr_array::<f64>(&out, &format!("/totals/{name}")).1;
    assert_eq!(total("time"), [0.0, 0.25, 0.5, 0.6, 0.75, 1.0]);
    let residual = total("ged.residual");
    assert!(
        residual.iter().all(|r| r.abs() <= 1e-12),
        "the balance {residual:?}"
    );
    // The roots of the arterial and portal trees bring the field in, the lumen fills first.
    let inflow = total("ged.inflow.A_root");
    assert!(inflow[0] == 0.0 && inflow[5] > 0.0, "{inflow:?}");
    let lumen = total("ged.amount.lumen");
    let blood = total("ged.amount.blood");
    assert!(lumen[0] == 0.0 && lumen[5] > 0.0, "{lumen:?}");
    let amount = lumen[5] + blood[5];
    let entered: f64 = ["A_root", "P_root", "V_root"]
        .iter()
        .map(|tag| total(&format!("ged.inflow.{tag}"))[5] - total(&format!("ged.outflow.{tag}"))[5])
        .sum();
    let balance = (amount - entered - total("ged.continuity")[5]) / inflow[5];
    assert!(balance.abs() <= 1e-12, "{balance:e}");
    let summary = summary_json(&out);
    assert!(
        summary["transport"][0]["residual"].as_f64().unwrap() <= 1e-12,
        "{summary}"
    );
    // The lumen concentrations of the vessel pieces at each output time.
    let (shape, lumen) = zarr_array::<f32>(&out, "/vessels/ged");
    let pieces = summary["perfusion"]["nodes"].as_u64().unwrap();
    assert_eq!(shape, [3, pieces]);
    assert!(lumen.iter().all(|u| u.is_finite() && *u >= 0.0));
    assert!(lumen[pieces as usize..].iter().any(|&u| u > 0.0));
}

/// The summary reports a field's transport as the implicit sweep and the implicit diffusion ran
/// it: the step (the study's `time.dt`), the steps, the diffusion, the depth of the sweep, its
/// order (the beads' tissue alone, `trees_apart`) and its Courant number; the stdout line tells
/// the same. The multirate scheme's keys and the explicit diffusion's bound are gone.
#[test]
fn the_voxel_summary_reports_the_step_and_the_depth() {
    let dir = scratch("the_voxel_summary_reports_the_step_and_the_depth");
    let study = voxel_study_over(&dir, "beads", 1000.0, &[0.0, 1.0], |study| {
        study["time"]["dt"] = Value::from(0.25);
    });
    let out = dir.join("out");
    let mut run_args = args(&study, &out, &[]);
    run_args.extend(["--device".to_string(), "cpu".to_string()]);
    let run = voxstrata(&run_args);
    assert_success(&run);
    let transport = &summary_json(&out)["transport"][0];
    let number = |key: &str| transport[key].as_f64().unwrap();
    assert_eq!(number("dt"), 0.25, "{transport}");
    assert_eq!(transport["steps"].as_u64(), Some(4), "{transport}");
    assert!(transport["depth"].as_u64().unwrap() >= 1, "{transport}");
    assert_eq!(transport["order"], "trees_apart", "{transport}");
    assert_eq!(
        transport["diffusion"]["preconditioner"], "jacobi",
        "{transport}"
    );
    assert!(number("courant") > 0.0, "{transport}");
    assert!(number("residual") <= 1e-12, "{transport}");
    for gone in ["levels", "base_dt", "stable_dt", "base_steps", "bound_dt"] {
        assert!(transport.get(gone).is_none(), "{gone}: {transport}");
    }
    let line = (run.stdout.lines())
        .find(|l| l.starts_with("transport of ged: "))
        .unwrap_or_else(|| panic!("{}", run.stdout));
    assert!(line.contains("4 steps of 2.500e-1 s"), "{line}");
    assert!(line.contains("jacobi"), "{line}");
    assert!(line.contains("sweep depth"), "{line}");
    assert!(line.contains(" with the trees apart"), "{line}");
}

/// A voxel run of the trees mode on a CUDA device names the way its sweep and its perfusion's
/// solve came by the well links, in the summary (`well_links`, `table` on a card with room for the
/// compact table, as set 10 at 1000 um has on any) and on the transport's and the perfusion's
/// stdout lines; on the CPU it names none. On both its sweep takes the trees apart (no terminal
/// of set 10 drains against the phases), `order` in the summary and on the transport's line.
/// Skipped where no CUDA device opens, unless `VOXSTRATA_REQUIRE_CUDA=1`.
#[test]
fn a_voxel_run_on_cuda_names_the_way_to_the_well_links() {
    let dir = scratch("a_voxel_run_on_cuda_names_the_way_to_the_well_links");
    let study = voxel_study_over(&dir, "trees", 1000.0, &[0.0, 1.0], |_| {});
    for device in ["cuda", "cpu"] {
        let out = dir.join(device);
        let mut run_args = args(&study, &out, &[]);
        run_args.extend(["--device".to_string(), device.to_string()]);
        let run = voxstrata(&run_args);
        let required = std::env::var("VOXSTRATA_REQUIRE_CUDA").is_ok_and(|v| v == "1");
        if device == "cuda" && !run.status.is_some_and(|s| s.success()) && !required {
            assert!(run.stderr.contains("CUDA"), "{}", run.stderr);
            eprintln!("no CUDA device opens: skipped");
            return;
        }
        assert_success(&run);
        let summary = summary_json(&out);
        let line_of = |start: &str| {
            (run.stdout.lines())
                .find(|l| l.starts_with(start))
                .unwrap_or_else(|| panic!("{}", run.stdout))
                .to_string()
        };
        let transport = &summary["transport"][0];
        assert_eq!(transport["order"], "trees_apart", "{device}: {transport}");
        let line = line_of("transport of ged: ");
        assert!(line.contains(" with the trees apart"), "{device}: {line}");
        for (value, line) in [
            (&summary["transport"][0], line_of("transport of ged: ")),
            (&summary["perfusion"], line_of("perfusion: ")),
        ] {
            if device == "cuda" {
                assert_eq!(value["well_links"], "table", "{value}");
                assert!(line.contains("(well links from their table)"), "{line}");
            } else {
                assert_eq!(value["well_links"], Value::Null, "{value}");
                assert!(!line.contains("well links"), "{line}");
            }
        }
    }
}

/// A voxel study with regions and MRI prints its observation on stdout: the regions (`all`
/// first), the MRI's level and the blood's lumen voxels with those no vessel piece reaches, which a
/// warning on stderr names where there are any; the summary has the same. The help of `run`
/// names the observation's phase and summary and its images in the store.
#[test]
fn the_voxel_run_prints_its_observation() {
    let help = voxstrata(&["run".to_string(), "--help".to_string()]);
    assert_success(&help);
    for named in [
        "cells, observation, output",
        "with voxel.regions, mri or ct the observation",
        "fields/cells.<state>",
        "fields/mri",
        "mri_level",
        "fields/ct",
    ] {
        assert!(help.stdout.contains(named), "{named}: {}", help.stdout);
    }
    let dir = scratch("the_voxel_run_prints_its_observation");
    let study = voxel_study_over(&dir, "trees", 1000.0, &[0.0, 1.0], |study| {
        study["voxel"] = serde_json::json!({
            "regions": [{"id": "left", "min_um": [0, 0, 0], "max_um": [50000, 100000, 20000]}],
            "mri": {"field_t": 3.0, "agents": [{"field": "ged"}]},
        });
    });
    let out = dir.join("out");
    let mut run_args = args(&study, &out, &[]);
    run_args.extend(["--device".to_string(), "cpu".to_string()]);
    let run = voxstrata(&run_args);
    assert_success(&run);
    let summary = summary_json(&out);
    let observation = &summary["observation"];
    let blood = &observation["lumen"]["blood"];
    let (reached, unreached) = (
        blood["reached"].as_u64().unwrap(),
        blood["unreached"].as_u64().unwrap(),
    );
    let voxels = reached + unreached;
    assert!(reached > 0, "{observation}");
    // No field of the bile phase: no bile's lumen map.
    assert!(observation["lumen"]["bile"].is_null(), "{observation}");
    let line = (run.stdout.lines())
        .find(|l| l.starts_with("observation: "))
        .unwrap_or_else(|| panic!("{}", run.stdout));
    assert_eq!(
        line,
        format!(
            "observation: 2 regions (all, left), MRI at level 0, blood's lumen {voxels} voxels, \
             {unreached} unreached"
        )
    );
    assert_eq!(
        run.stderr.contains("warning: ") && run.stderr.contains("reach no voxel holding"),
        unreached > 0,
        "{}",
        run.stderr
    );
}

/// A voxel study with the cells of the study of set 10 of the finite elements (its model by its
/// absolute path) runs them in every tissue voxel: the summary reports their split steps and
/// their phase, valid against the schema, the stdout line tells of them, and the totals hold the
/// field's amount in the cells. Of the cells the run does not write the outputs the study names.
#[test]
fn the_voxel_summary_reports_the_cells() {
    let dir = scratch("the_voxel_summary_reports_the_cells");
    let fem = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/studies/vessels/vessels_10_ged.study.json");
    let fem: Value = serde_json::from_str(&std::fs::read_to_string(&fem).unwrap()).unwrap();
    let mut cells = fem["cells"].clone();
    let model = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/studies/vessels")
        .join(cells["model"].as_str().unwrap());
    cells["model"] = Value::from(model.canonicalize().unwrap().display().to_string());
    // A curve step that is no whole multiple of the split step (5 s) is refused, naming both.
    let refused = voxel_study_over(&dir, "beads", 1000.0, &[0.0, 12.0], |study| {
        study["cells"] = cells.clone();
        study["voxel"] = serde_json::json!({"precision": "double", "curve_dt": 1.0});
    });
    let run = voxstrata(&args(&refused, &dir.join("refused"), &[]));
    assert!(!run.status.unwrap().success(), "{}", run.stdout);
    assert!(
        run.stderr.contains(
            "voxel.curve_dt (1) must be a whole multiple of cells.split_step (5): curve times \
             in between would cut the split steps of the cells"
        ),
        "{}",
        run.stderr
    );
    assert!(!dir.join("refused").exists());
    let study = voxel_study_over(&dir, "beads", 1000.0, &[0.0, 12.0], |study| {
        study["cells"] = cells;
        study["voxel"] = serde_json::json!({"precision": "double"});
    });
    let out = dir.join("out");
    let mut run_args = args(&study, &out, &[]);
    run_args.extend(["--device".to_string(), "cpu".to_string()]);
    let run = voxstrata(&run_args);
    assert_success(&run);
    assert!(
        run.stderr
            .contains("the voxel engine does not run the study's cells.outputs"),
        "{}",
        run.stderr
    );
    let summary = summary_json(&out);
    let schema: Value = serde_json::from_str(
        &std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../schemas/voxel-summary-2.schema.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let validator = jsonschema::validator_for(&schema).unwrap();
    let errors: Vec<String> = validator
        .iter_errors(&summary)
        .map(|e| e.to_string())
        .collect();
    assert!(errors.is_empty(), "{errors:?}\n{summary}");
    let parsed: contracts::VoxelSummary = serde_json::from_value(summary).unwrap();
    let cells = parsed.cells.expect("the summary has the cells");
    // The curve step defaults to the split step of 5 s: split steps to 5, 10 and the end at
    // 12 s.
    assert_eq!(cells.split_steps, 3, "{cells:?}");
    assert!(cells.steps_accepted > 0, "{cells:?}");
    let links: Vec<(&str, &str, bool)> = (cells.links.iter())
        .map(|l| (l.field.as_str(), l.species.as_str(), l.closes))
        .collect();
    assert_eq!(links, [("ged", "ged_ext", true)]);
    assert!(parsed.phases.cells >= 0.0, "{:?}", parsed.phases);
    assert!(
        parsed.phases.cells <= parsed.phases.total,
        "{:?}",
        parsed.phases
    );
    let line = (run.stdout.lines())
        .find(|l| l.starts_with("cells of ged: "))
        .unwrap_or_else(|| panic!("{}", run.stdout));
    assert!(
        line.contains("3 split steps of at most 5.000e0 s"),
        "{line}"
    );
    let (_, amounts) = zarr_array::<f64>(&out, "/totals/ged.amount.cells");
    let (_, times) = zarr_array::<f64>(&out, "/totals/time");
    assert_eq!(times, [0.0, 5.0, 10.0, 12.0]);
    assert_eq!(amounts.len(), 4, "{amounts:?}");
    assert!(amounts[3] > 0.0, "{amounts:?}");
}

/// The short SPT study of the lobule track through `voxstrata run` on the CPU: set 10 beads at 1000
/// um, the SPT model (`testdata/models/spt_liver_cell.xml`) with `S_ext` linked to the field `S`
/// (5 mM at the terminals) and `P_ext` to `P` (0), 20 s in split steps of 4 s. The stdout line
/// names the cells of both fields, and the summary, valid against voxel-summary/2, reports the
/// two links (`S` closing the law, `P` not) and the law of the four species.
#[test]
fn a_voxel_run_of_the_spt_model_reports_both_links_and_their_law() {
    let dir = scratch("a_voxel_run_of_the_spt_model_reports_both_links_and_their_law");
    let model =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/models/spt_liver_cell.xml");
    let model = model.canonicalize().unwrap().display().to_string();
    let study = voxel_study_over(&dir, "beads", 1000.0, &[0.0, 20.0], |study| {
        let field = |id: &str, inflow: f64| {
            let mut field = study["fields"][0].clone();
            field["id"] = Value::from(id);
            for boundary in field["boundaries"].as_array_mut().unwrap() {
                boundary["dirichlet"] = Value::from(inflow);
            }
            field
        };
        study["fields"] = serde_json::json!([field("S", 5.0), field("P", 0.0)]);
        study["time"]["dt"] = Value::from(1.0);
        study["cells"] = serde_json::json!({
            "model": model,
            "solver": "batched",
            "time_unit_s": 60.0,
            "species": [
                {"species": "S_ext", "field": "S"},
                {"species": "P_ext", "field": "P"}
            ],
            "volumes": {"blood": "Vext", "cells": "Vli"},
            "parameters": [
                {"id": "pattern", "value": 7.0},
                {"id": "protein_ext", "value": 1.0}
            ],
            "split_step": 4.0
        });
        study["voxel"] = serde_json::json!({"precision": "double"});
    });
    let out = dir.join("out");
    let mut run_args = args(&study, &out, &[]);
    run_args.extend(["--device".to_string(), "cpu".to_string()]);
    let run = voxstrata(&run_args);
    assert_success(&run);
    let line = (run.stdout.lines())
        .find(|l| l.starts_with("cells of S, P: "))
        .unwrap_or_else(|| panic!("{}", run.stdout));
    assert!(
        line.contains("5 split steps of at most 4.000e0 s"),
        "{line}"
    );
    let summary = summary_json(&out);
    let schema: Value = serde_json::from_str(
        &std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../schemas/voxel-summary-2.schema.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let validator = jsonschema::validator_for(&schema).unwrap();
    let errors: Vec<String> = validator
        .iter_errors(&summary)
        .map(|e| e.to_string())
        .collect();
    assert!(errors.is_empty(), "{errors:?}\n{summary}");
    let parsed: contracts::VoxelSummary = serde_json::from_value(summary).unwrap();
    let cells = parsed.cells.expect("the summary has the cells");
    let links: Vec<(&str, &str, bool)> = (cells.links.iter())
        .map(|l| (l.field.as_str(), l.species.as_str(), l.closes))
        .collect();
    assert_eq!(links, [("S", "S_ext", true), ("P", "P_ext", false)]);
    assert!(
        (cells.links.iter()).all(|l| l.phase == contracts::Phase::Blood),
        "{:?}",
        cells.links
    );
    assert_eq!(
        cells.laws,
        [["S_ext", "P_ext", "S", "P"]],
        "{:?}",
        cells.laws
    );
    assert_eq!(cells.split_steps, 5, "{cells:?}");
    let fields: Vec<&str> = (parsed.transport.iter())
        .map(|t| t.field.as_str())
        .collect();
    assert_eq!(fields, ["S", "P"]);
    let (_, made) = zarr_array::<f64>(&out, "/totals/P.amount.blood");
    assert!(made.last().unwrap() > &0.0, "the cells made no P: {made:?}");
}

/// A voxel study with the bile phase runs its blood and its bile field: the summary, valid
/// against the schema, reports B's root beside the blood's roots, the bile's solve with the
/// secretion B's root drains, and the fluid balance within the two solves' tolerances; the
/// stdout lines tell of them, and the totals hold the bile field's excreted amount at B's root.
#[test]
fn a_bile_study_reports_the_bile_and_the_fluid_balance() {
    let dir = scratch("a_bile_study_reports_the_bile_and_the_fluid_balance");
    let study = voxel_study_over(&dir, "trees", 1000.0, &[0.0, 2.0], |study| {
        study["bile"] = serde_json::json!({"k": 1e-3});
        study["fields"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": "ged_bile", "phase": "bile", "advection": true, "diffusion": 300.0,
                "initial": 1.0
            }));
    });
    let out = dir.join("out");
    let mut run_args = args(&study, &out, &[]);
    run_args.extend(["--device".to_string(), "cpu".to_string()]);
    let run = voxstrata(&run_args);
    assert_success(&run);
    let summary = summary_json(&out);
    let schema: Value = serde_json::from_str(
        &std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../schemas/voxel-summary-2.schema.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let validator = jsonschema::validator_for(&schema).unwrap();
    let errors: Vec<String> = validator
        .iter_errors(&summary)
        .map(|e| e.to_string())
        .collect();
    assert!(errors.is_empty(), "{errors:?}\n{summary}");
    let parsed: contracts::VoxelSummary = serde_json::from_value(summary).unwrap();
    let p = &parsed.perfusion;
    let tags: Vec<&str> = p.roots.iter().map(|r| r.tag.as_str()).collect();
    assert_eq!(tags, ["A_root", "P_root", "V_root", "B_root"]);
    let b_root = -p.roots[3].flow_um3_per_s;
    let bile = p.bile.as_ref().expect("the summary has the bile");
    assert!(
        (bile.secretion_um3_per_s - b_root).abs() <= 1e-9 * b_root,
        "{bile:?}, B_root {b_root:e}"
    );
    let fluid = p.fluid.as_ref().expect("the summary has the fluid balance");
    // The bound of the balance is the two solves' own tolerances relative to A + P, the bile's
    // relative to the secretion scaled by secretion / (A + P): a fixed 1e-9 lies below the
    // blood's rounding floor at fine grids.
    assert_eq!(
        fluid.tolerance,
        p.imbalance_tolerance
            + bile.imbalance_tolerance * bile.secretion_um3_per_s / fluid.inflow_um3_per_s
    );
    assert!(fluid.residual.abs() <= fluid.tolerance, "{fluid:?}");
    assert_eq!(parsed.transport[1].phase, contracts::Phase::Bile);
    let line = |start: &str| {
        (run.stdout.lines())
            .find(|l| l.starts_with(start))
            .unwrap_or_else(|| panic!("no line {start:?}: {}", run.stdout))
            .to_string()
    };
    assert!(line("bile: ").contains("secretion"), "{}", run.stdout);
    assert!(line("fluid: ").contains("residual"), "{}", run.stdout);
    let (_, excreted) = zarr_array::<f64>(&out, "/totals/ged_bile.outflow.B_root");
    assert_eq!(excreted[0], 0.0);
    assert!(excreted.last().unwrap() > &0.0, "{excreted:?}");
}

/// A voxel run with cells builds its cell model on the host before it reads the vessel set or
/// solves anything: with a C++ compiler that fails (and a cache of its own, so no earlier build
/// is reused), the run stops with the build's error, not the vessel set's (a missing file), and
/// leaves no output directory.
#[test]
fn a_voxel_run_with_cells_builds_its_cell_model_before_the_perfusion() {
    let dir = scratch("a_voxel_run_with_cells_builds_its_cell_model_before_the_perfusion");
    let fem = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/studies/vessels/vessels_10_ged.study.json");
    let fem: Value = serde_json::from_str(&std::fs::read_to_string(&fem).unwrap()).unwrap();
    let mut cells = fem["cells"].clone();
    let model = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/studies/vessels")
        .join(cells["model"].as_str().unwrap());
    cells["model"] = Value::from(model.canonicalize().unwrap().display().to_string());
    let study = voxel_study_over(&dir, "beads", 1000.0, &[0.0, 5.0], |study| {
        study["cells"] = cells;
        study["voxel"] = serde_json::json!({"precision": "double"});
    });
    let scene_path = dir.join("beads_1000.scene.json");
    let mut scene: Value =
        serde_json::from_str(&std::fs::read_to_string(&scene_path).unwrap()).unwrap();
    scene["mesh"]["path"] = Value::from(dir.join("missing.vtp").display().to_string());
    std::fs::write(&scene_path, scene.to_string()).unwrap();
    let out = dir.join("out");
    let mut run_args = args(&study, &out, &[]);
    run_args.extend(["--device".to_string(), "cpu".to_string()]);
    let cache = dir.join("c-cache");
    let run = voxstrata_with_env(
        &run_args,
        &[
            ("CXX", Path::new("false")),
            ("SBMLSIM_C_CACHE", cache.as_path()),
        ],
    );
    assert!(!run.status.unwrap().success(), "{}", run.stdout);
    assert!(run.stderr.contains("the cell model: "), "{}", run.stderr);
    assert!(!run.stderr.contains("missing.vtp"), "{}", run.stderr);
    assert!(!out.exists());
}

/// A run into the directory of an earlier one replaces its store and summary: a trees run after
/// a beads run leaves no `held_tag`; a run refused for its study or scene alone leaves them in
/// place; and a run that fails later leaves neither behind, nor a partial store of its own.
#[test]
fn a_voxel_run_replaces_the_outputs_of_an_earlier_one() {
    let dir = scratch("a_voxel_run_replaces_the_outputs_of_an_earlier_one");
    let out = dir.join("out");
    let store = out.join("result.zarr");
    assert_success(&voxstrata(&args(
        &voxel_study(&dir, "beads", 1000.0),
        &out,
        &[],
    )));
    assert!(store.join("properties/held_tag/zarr.json").is_file());

    assert_success(&voxstrata(&args(
        &voxel_study(&dir, "trees", 1000.0),
        &out,
        &[],
    )));
    assert!(!store.join("properties/held_tag").exists());
    assert!(store.join("properties/pressure/0/zarr.json").is_file());
    let summary = summary_json(&out);
    assert_eq!(summary["perfusion"]["terminals"], "trees");
    assert!(
        summary["perfusion"]["nodes"].as_u64().unwrap() > 0,
        "{summary}"
    );
    // Each terminal's flow names its tree, its row of T.arrow and its point; the venous
    // terminals drain the tissue.
    let terminals = summary["perfusion"]["terminal_flows"].as_array().unwrap();
    assert!(!terminals.is_empty());
    for terminal in terminals {
        let tree = terminal["tree"].as_str().unwrap();
        assert!(["A", "P", "V"].contains(&tree), "{terminal}");
        assert!(terminal["row"].is_u64(), "{terminal}");
        assert_eq!(numbers(&terminal["at_um"]).len(), 3, "{terminal}");
        let flow = terminal["flow_um3_per_s"].as_f64().unwrap();
        if tree == "V" {
            assert!(flow < 0.0, "{terminal}");
        }
    }
    let root: Value =
        serde_json::from_str(&std::fs::read_to_string(store.join("zarr.json")).unwrap()).unwrap();
    assert_eq!(
        root["attributes"]["voxstrata"]["properties"],
        serde_json::json!([
            "pressure",
            "lumen_fraction",
            "tissue_fraction",
            "velocity_x",
            "velocity_y",
            "velocity_z"
        ])
    );

    // A mistake the study and the scene tell alone stops the run before it reads the vessel set
    // (here none: its directory does not exist) and before it touches the earlier outputs.
    let beads = voxel_study(&dir, "beads", 1000.0);
    let scene_path = beads.with_file_name("beads_1000.scene.json");
    let mut scene: Value =
        serde_json::from_str(&std::fs::read_to_string(&scene_path).unwrap()).unwrap();
    scene["mesh"]["path"] = Value::from(dir.join("no-such-set").display().to_string());
    std::fs::write(&scene_path, scene.to_string()).unwrap();
    let mut study: Value = serde_json::from_str(&std::fs::read_to_string(&beads).unwrap()).unwrap();
    study["perfusion"]["terminal_conductance_total_um3_per_s_pa"] =
        serde_json::json!({"A": 5.45e7});
    std::fs::write(&beads, study.to_string()).unwrap();
    let run = voxstrata(&args(&beads, &out, &[]));
    assert_eq!(run.status.unwrap().code(), Some(1), "{}", run.stderr);
    assert!(
        run.stderr
            .contains("perfusion.terminal_conductance_total_um3_per_s_pa"),
        "{}",
        run.stderr
    );
    assert!(!run.stderr.contains("no-such-set"), "{}", run.stderr);
    assert_eq!(summary_json(&out)["perfusion"]["terminals"], "trees");
    assert!(store.join("properties/pressure/0/zarr.json").is_file());

    // So does a field named as an array of the store's vessel pieces (`vessels/flow` holds the
    // pieces' flows), with the vessel set in place: refused with the study, not by the store
    // after the perfusion.
    let flow = voxel_study_over(&dir, "trees", 1000.0, &[0.0, 1.0], |study| {
        study["fields"][0]["id"] = Value::from("flow");
    });
    let run = voxstrata(&args(&flow, &out, &[]));
    assert_eq!(run.status.unwrap().code(), Some(1), "{}", run.stderr);
    assert!(run.stderr.contains("field 'flow'"), "{}", run.stderr);
    assert!(run.stderr.contains("vessel pieces"), "{}", run.stderr);
    assert_eq!(summary_json(&out)["perfusion"]["terminals"], "trees");
    assert!(store.join("properties/pressure/0/zarr.json").is_file());
    assert!(store.join("fields/ged/0/zarr.json").is_file());

    // A run that fails once its store is written (here its summary, a link to a directory that
    // does not exist) removes its own store.
    std::fs::remove_file(out.join("summary.json")).unwrap();
    std::os::unix::fs::symlink(
        dir.join("no-such-dir/summary.json"),
        out.join("summary.json"),
    )
    .unwrap();
    let run = voxstrata(&args(&voxel_study(&dir, "beads", 1000.0), &out, &[]));
    assert_eq!(run.status.unwrap().code(), Some(1), "{}", run.stderr);
    assert!(run.stderr.contains("cannot write"), "{}", run.stderr);
    assert!(!store.exists(), "a failed run leaves no partial store");
    std::fs::remove_file(out.join("summary.json")).unwrap();

    // At 4000 um a bead of 1200 um holds no voxel centre: the run fails after it has removed the
    // earlier outputs, and names the terminal.
    let run = voxstrata(&args(&voxel_study(&dir, "beads", 4000.0), &out, &[]));
    assert_eq!(run.status.unwrap().code(), Some(1), "{}", run.stderr);
    assert!(run.stderr.contains("terminal of tree"), "{}", run.stderr);
    assert!(!out.join("summary.json").exists());
    assert!(!store.exists());
}

/// The SPT study of the 2D lobule (`lobules/spt_batched.study.json`) over one split step of
/// 120 s, written into `dir` with its scene and cell model by their absolute paths.
fn spt_lobule_study(dir: &Path) -> PathBuf {
    let lobules = lobules("");
    let mut study: Value = serde_json::from_str(
        &std::fs::read_to_string(lobules.join("spt_batched.study.json")).unwrap(),
    )
    .unwrap();
    let absolute = |relative: &Value| {
        let path = lobules
            .join(relative.as_str().unwrap())
            .canonicalize()
            .unwrap();
        Value::from(path.display().to_string())
    };
    study["scene"] = absolute(&study["scene"]);
    study["cells"]["model"] = absolute(&study["cells"]["model"]);
    study["time"]["end"] = Value::from(120.0);
    study["time"]["outputs"] = Value::from(vec![0.0, 120.0]);
    let path = dir.join("spt_batched.study.json");
    std::fs::write(&path, study.to_string()).unwrap();
    path
}

/// `voxstrata run --engine voxel --voxel-um 10` of a lobule study of the finite elements: the
/// mapping's differences printed before the run, each with its key, what either engine runs and
/// why (the SPT study's five: the perfusion made isotropic, the mesh, the cell solvers, the
/// model's outputs and the linear solver), then the voxel run, which writes its summary and its
/// store, the zonation among the properties and no vessels.
#[test]
fn voxstrata_run_engine_voxel_maps_a_lobule_study() {
    let dir = scratch("voxstrata_run_engine_voxel_maps_a_lobule_study");
    let study = spt_lobule_study(&dir);
    let out = dir.join("out");
    let mut run_args = args(&study, &out, &[]);
    run_args.extend(["--engine", "voxel", "--voxel-um", "10", "--device", "cpu"].map(String::from));
    let run = voxstrata(&run_args);
    assert_eq!(run.status.unwrap().code(), Some(0), "{}", run.stderr);
    let stdout = &run.stdout;
    let head = stdout
        .find("the voxel engine runs the study mapped to voxels of 10 um, 5 differences")
        .unwrap_or_else(|| panic!("{stdout}"));
    for key in [
        "perfusion",
        "mesh",
        "cells.solver",
        "cells.outputs",
        "solver",
    ] {
        let line = format!("\n  {key}: the finite elements ");
        let at = stdout
            .find(&line)
            .unwrap_or_else(|| panic!("{key}: {stdout}"));
        assert!(at > head, "{key}: {stdout}");
    }
    assert_eq!(stdout.matches("\n    why: ").count(), 5, "{stdout}");
    let perfusion = stdout.find("\n  perfusion: the finite elements ").unwrap();
    let solved = stdout
        .find("\nperfusion: ")
        .unwrap_or_else(|| panic!("{stdout}"));
    assert!(
        perfusion < solved,
        "the differences come before the run: {stdout}"
    );
    let summary: Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("summary.json")).unwrap()).unwrap();
    assert_eq!(summary["version"], "voxel-summary/2");
    // The differences printed are the ones the summary keeps beside the results.
    assert_eq!(summary["mapping"]["voxel_um"], 10.0, "{summary}");
    let keys: Vec<&str> = (summary["mapping"]["differences"].as_array().unwrap().iter())
        .map(|d| d["key"].as_str().unwrap())
        .collect();
    assert_eq!(
        keys,
        [
            "perfusion",
            "mesh",
            "cells.solver",
            "cells.outputs",
            "solver"
        ]
    );
    assert!(summary["perfusion"]["terminals"].is_null(), "{summary}");
    let held: Vec<&str> = (summary["perfusion"]["held"].as_array().unwrap().iter())
        .map(|h| h["tag"].as_str().unwrap())
        .collect();
    assert_eq!(held, ["portal_wall", "central_wall"]);
    let root = zarr_metadata(&out, "");
    let properties = &root["attributes"]["voxstrata"]["properties"];
    assert!(
        properties
            .as_array()
            .unwrap()
            .contains(&Value::from("zonation")),
        "{properties}"
    );
    assert!(!out.join("result.zarr/vessels").exists());
    let (_, inflow) = zarr_array::<f64>(&out, "/totals/S.inflow.portal_wall");
    assert!(*inflow.last().unwrap() > 0.0, "{inflow:?}");
}

/// The engine of a run: `--engine fem` of a voxel study, `--engine voxel` of a lobule study
/// without `--voxel-um`, `--voxel-um` without `--engine voxel` or of a voxel study, and the
/// mapping of a scene of no lobules are refused, each with its reason, before anything is written.
#[test]
fn voxstrata_run_refuses_an_engine_it_cannot_give() {
    let dir = scratch("voxstrata_run_refuses_an_engine_it_cannot_give");
    let lobule = spt_lobule_study(&dir);
    let voxels = voxel_beads_study(&dir, 1000.0);
    let out = dir.join("out");
    let cases: [(&Path, &[&str], &str); 7] = [
        (
            &voxels,
            &["--engine", "fem"],
            "--engine fem: this study runs on the voxel engine",
        ),
        (
            &lobule,
            &["--engine", "voxel"],
            "give its voxel edge with --voxel-um UM",
        ),
        (
            &lobule,
            &["--voxel-um", "10"],
            "give it with --engine voxel",
        ),
        (
            &lobule,
            &["--engine", "fem", "--voxel-um", "10"],
            "give it with --engine voxel",
        ),
        (
            &voxels,
            &["--engine", "voxel", "--voxel-um", "10"],
            "leave --voxel-um out",
        ),
        // without --engine, the same: not sent to --engine voxel, which would refuse it
        (&voxels, &["--voxel-um", "10"], "leave --voxel-um out"),
        (
            &lobule_study(),
            &["--engine", "voxel", "--voxel-um", "10"],
            "takes a study of a lobules scene, and this scene is",
        ),
    ];
    for (study, flags, reason) in cases {
        let mut run_args = args(study, &out, &[]);
        run_args.extend(flags.iter().map(|f| f.to_string()));
        let run = voxstrata(&run_args);
        assert_eq!(
            run.status.unwrap().code(),
            Some(1),
            "{flags:?}: {}",
            run.stderr
        );
        assert!(run.stderr.contains(reason), "{flags:?}: {}", run.stderr);
        assert!(!out.exists(), "{flags:?}: a refused run writes nothing");
    }
}
