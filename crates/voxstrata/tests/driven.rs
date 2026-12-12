//! End to end tests of the driven coupling of the cells to their blood (`voxstrata run` with
//! `cells`): conservation and non-negativity (also on tetrahedra), the parallel
//! tube of a straight channel, the agreement of 1, 2 and 3 processes, a front into an empty
//! field, outputs off the grid of the split steps, the errors of a failing cell and of a step
//! which cannot be taken, and the same bytes from runs alike.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::{
    Files, cells_by_centroid, minima, numbers, points_by_position, relative_difference, residual,
    store_files, summary_json, variant, vtu_array,
};
use serde_json::{Value, json};
use test_support::{Mpiexec, Run, run_with_timeout};

/// The linear model (`A_ext` taken up into `A`, `uptake_rate = k (A_ext - A)`) on the toy
/// lobule.
const CELLS_TOY: &str = "studies/cells_toy/cells.study.json";

/// The SPT model on the toy lobule.
const SPT_TOY: &str = "studies/cells_toy/spt.study.json";

/// The linear model on the generated lobule.
const LOBULE: &str = "studies/lobules/linear.study.json";

/// The SPT model on the generated lobule, on the batched path.
const SPT_LOBULE: &str = "studies/lobules/spt_batched.study.json";

/// The linear model on the tiny 3D lobule (tetrahedra, `tiny.scene.json`), on the batched path.
const LINEAR_3D: &str = "studies/lobules3d/linear.study.json";

/// The SPT model on the tiny 3D lobule (tetrahedra, `tiny.scene.json`), on the batched path.
const SPT_3D: &str = "studies/lobules3d/spt.study.json";

/// The first-order uptake model in the straight channel.
const CHANNEL: &str = "studies/channel/study.json";

fn testdata(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata")
        .join(path)
}

/// An empty directory for the files of the test `name`.
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("driven")
        .join(name);
    if dir.exists() {
        std::fs::remove_dir_all(&dir).unwrap();
    }
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The threads of the runs of the tests: one, the tests run beside each other.
fn one_thread(petsc: &petsc::Petsc) -> simulation::Threads {
    simulation::Threads::from_options(Some(1), None, &petsc.comm()).unwrap()
}

/// The C compiler cache of the tests: in the target directory, not the user's cache.
fn c_cache() -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join("sbmlsim-c-cache")
}

/// `voxstrata run <study> --out <out>` on `ranks` processes (one without `mpiexec`) with the
/// environment variables `env`, on one thread per process unless `env` sets `VOXSTRATA_THREADS`
/// (the tests run beside each other); `None` for several processes without `mpiexec`.
fn run_on(ranks: usize, study: &Path, out: &Path, env: &[(&str, &str)]) -> Option<Run> {
    let program = env!("CARGO_BIN_EXE_voxstrata");
    let mut cmd = if ranks == 1 {
        Command::new(program)
    } else {
        let Some(mpiexec) = Mpiexec::find() else {
            eprintln!("skipped: no mpiexec");
            return None;
        };
        mpiexec.command(ranks, program)
    };
    cmd.args([
        "run".as_ref(),
        study.as_os_str(),
        "--out".as_ref(),
        out.as_os_str(),
    ])
    .env_remove("LD_LIBRARY_PATH")
    .env("SBMLSIM_C_CACHE", c_cache())
    .env("VOXSTRATA_THREADS", "1")
    .envs(env.iter().copied());
    let run = run_with_timeout(cmd);
    assert!(
        run.status.is_some(),
        "timed out:\n{}\n{}",
        run.stdout,
        run.stderr
    );
    Some(run)
}

/// `voxstrata run <study> --out <out>` on one process, which succeeds.
fn run(study: &Path, out: &Path) {
    let run = run_on(1, study, out, &[]).expect("one process");
    assert_success(&run);
}

fn assert_success(run: &Run) {
    assert!(
        run.status.unwrap().success(),
        "{:?}:\n{}\n{}",
        run.status,
        run.stdout,
        run.stderr
    );
}

/// Runs `study` (its files in `dir`) on `ranks` processes, once with each of `threads` threads
/// per process (a number may repeat: a run again alike), and asserts that `result.zarr` is the
/// same in each run, byte for byte, and `summary.json` but for the wall times and the threads.
/// Returns the files of `result.zarr` of the first run; `None` where several processes need an
/// `mpiexec` there is not.
fn bitwise_across_threads(
    dir: &Path,
    study: &Path,
    ranks: usize,
    threads: &[usize],
) -> Option<Files> {
    let mut runs: Vec<(usize, Files, String)> = Vec::new();
    for (i, &threads) in threads.iter().enumerate() {
        let out = dir.join(format!("{ranks}_processes_run_{i}_{threads}_threads"));
        let env = [("VOXSTRATA_THREADS", threads.to_string())];
        let env: Vec<(&str, &str)> = env.iter().map(|(k, v)| (*k, v.as_str())).collect();
        let run = run_on(ranks, study, &out, &env)?;
        assert_success(&run);
        assert_eq!(summary_json(&out)["threads"]["count"], threads);
        let text = std::fs::read_to_string(out.join("summary.json")).unwrap();
        runs.push((
            threads,
            store_files(&out.join("result.zarr")),
            test_support::without_run_details(&text),
        ));
    }
    let names =
        |files: &Files| -> Vec<PathBuf> { files.iter().map(|(path, _)| path.clone()).collect() };
    let (_, one, one_summary) = &runs[0];
    for (threads, files, summary) in &runs[1..] {
        assert_eq!(
            names(one),
            names(files),
            "{ranks} processes, {threads} threads"
        );
        for ((path, a), (_, b)) in one.iter().zip(files) {
            assert!(
                a == b,
                "{} differs on {ranks} processes of {threads} threads",
                path.display()
            );
        }
        assert_eq!(one_summary, summary, "{ranks} processes, {threads} threads");
    }
    Some(runs.swap_remove(0).1)
}

/// The driven coupling on the generated lobule (the SPT model, on the batched path) for 10 min,
/// on 1 and on 4 threads per process: `result.zarr` the same, byte for byte, every field and the
/// cells, and `summary.json` but for the wall times and the threads; on 1 process and on 2
/// (where the cells of each process are advanced on its threads). Local only (about 80 s).
#[test]
fn driven_bitwise_across_threads() {
    let dir = scratch("driven_bitwise_across_threads");
    let study = variant(&testdata(SPT_LOBULE), &dir, "ten_minutes", |doc| {
        doc["time"]["end"] = json!(600.0);
        doc["time"]["outputs"] = json!([0.0, 300.0, 600.0]);
    });
    for ranks in [1, 2] {
        let Some(files) = bitwise_across_threads(&dir, &study, ranks, &[1, 4]) else {
            return;
        };
        assert!(
            files.iter().any(|(path, _)| path.starts_with("cells")),
            "{:?}",
            files.iter().map(|(path, _)| path).collect::<Vec<_>>()
        );
    }
}

/// The transport alone (advection, diffusion and the limiter of a field with a Dirichlet inflow,
/// `lobules/linear.study.json` without its cells) on the generated lobule for 10 min, on 1, 2, 3
/// and 4 threads of 1 process and on 1 and 2 threads of each of 2 processes: `result.zarr` and
/// `summary.json` the same within each process count, as `driven_bitwise_across_threads`. The
/// threads take the limiter, the values of the Jacobian and the multiply of every matrix
/// PETSc multiplies with. Local only.
#[test]
fn transport_bitwise_across_threads() {
    let dir = scratch("transport_bitwise_across_threads");
    let study = variant(&testdata(LOBULE), &dir, "transport", |doc| {
        doc.as_object_mut().unwrap().remove("cells");
        doc["time"]["end"] = json!(600.0);
        doc["time"]["outputs"] = json!([0.0, 300.0, 600.0]);
    });
    for (ranks, threads) in [(1, &[1, 2, 3, 4][..]), (2, &[1, 2][..])] {
        if bitwise_across_threads(&dir, &study, ranks, threads).is_none() {
            return;
        }
    }
}

/// The SPT model on the toy lobule (perfusion, the transport of its fields and the cells by the
/// driven coupling) for 30 s, run 4 times alike on `ranks` processes of 1 thread: `result.zarr`
/// and `summary.json` the same in every run, as `driven_bitwise_across_threads`. A sum in the
/// order in which the messages of 2 or more processes arrive shows as a difference of the last
/// digits in most pairs of runs, so 4 runs leave it a small chance to pass. The test samples
/// that order, it does not force it: it relies on the arrival order varying by itself from run
/// to run (it did, 4 runs of 4, before the fix, on a shared machine). On idle cores with each
/// process bound to its own, the order can stay the same, and a sum in arrival order could then
/// pass; a check which reorders the messages on purpose needs a PETSc of its own.
fn reproducible_on(ranks: usize) {
    let dir = scratch(&format!("reproducible_on_{ranks}_processes"));
    let study = variant(&testdata(SPT_TOY), &dir, "half_a_minute", |doc| {
        doc["time"]["end"] = json!(30.0);
        doc["time"]["outputs"] = json!([0.0, 15.0, 30.0]);
    });
    if let Some(files) = bitwise_across_threads(&dir, &study, ranks, &[1; 4]) {
        assert!(files.iter().any(|(path, _)| path.starts_with("cells")));
    }
}

/// [`reproducible_on`] 3 processes. Local only.
#[test]
fn runs_on_three_processes_are_reproducible() {
    reproducible_on(3);
}

/// [`reproducible_on`] 4 processes. Local only.
#[test]
fn runs_on_four_processes_are_reproducible() {
    reproducible_on(4);
}

/// Whether the stderr of an `mpiexec` run tells of `MPI_Abort`.
fn aborted(stderr: &str) -> bool {
    stderr.to_lowercase().contains("mpi_abort")
}

/// The sum of the inflow through the walls of a mass balance (the resupply included).
fn boundary(balance: &Value) -> f64 {
    balance["boundary"]
        .as_object()
        .unwrap()
        .values()
        .map(|i| {
            ["advective", "diffusive", "resupply"]
                .iter()
                .map(|p| i[*p].as_f64().unwrap())
                .sum::<f64>()
        })
        .sum()
}

/// The checks of a driven run of the linear model on a lobule (`summary` of the run): every
/// interval balance of the field closes to 1e-10 of its largest term, the exchange it books is
/// what the cells took, the blood and the cells together change by the flows through the walls
/// only, within 1e-8, and the drive was never clamped.
fn assert_conserved(summary: &Value) {
    let field = &summary["fields"]["substrate"];
    let times = numbers(&field["times"]);
    let mass = numbers(&field["total_mass"]);
    let cells = numbers(&summary["cells"]["amounts"]["A"]);
    let exchanged = numbers(&summary["cells"]["exchanged"]["substrate"]);
    let balances = field["mass_balance"].as_array().unwrap();
    assert!(balances[0].is_null());
    assert!(times.len() >= 3);
    let mut moved = 0.0;
    for k in 1..times.len() {
        let b = &balances[k];
        let (residual, scale) = residual(b);
        assert!(
            residual.abs() <= 1e-10 * scale,
            "output {k}: {residual:e} of {scale:e}: {b}"
        );
        let duration = times[k] - times[k - 1];
        let taken = exchanged[k] - exchanged[k - 1];
        let booked = b["exchange"].as_f64().unwrap() * duration;
        assert!(taken < 0.0, "the cells take up: {taken}");
        assert!(
            (booked - taken).abs() <= 1e-10 * taken.abs(),
            "output {k}: booked {booked} against {taken}"
        );
        moved += boundary(b) * duration;
        let total = mass[k] + cells[k];
        let expected = mass[0] + cells[0] + moved;
        let error = (total - expected).abs() / total.abs();
        eprintln!(
            "t = {} s: blood {} cells {} error {error:e}",
            times[k], mass[k], cells[k]
        );
        assert!(error <= 1e-8, "output {k}: {total} against {expected}");
        assert!((cells[k] + exchanged[k]).abs() <= 1e-10 * cells[k]);
    }
    assert_eq!(summary["cells"]["clamped_drives"], 0);
    let passes = &summary["cells"]["passes"];
    assert!(passes["total"].as_u64().unwrap() > 0, "{passes}");
}

/// The linear model without decay on the toy lobule, the field carried from the portal to the
/// central wall, by the driven coupling: the interval balances close to 1e-10 of their largest
/// term, the blood and the cells change by the flows through the walls only.
#[test]
fn driven_conservation() {
    let dir = scratch("driven_conservation");
    let out = dir.join("out");
    run(&testdata(CELLS_TOY), &out);
    assert_conserved(&summary_json(&out));
}

/// [`driven_conservation`] on the mesh which voxstrata generates for one lobule.
#[test]
fn driven_conservation_on_generated_lobule() {
    let dir = scratch("driven_conservation_on_generated_lobule");
    let out = dir.join("out");
    run(&testdata(LOBULE), &out);
    assert_conserved(&summary_json(&out));
}

/// The SPT model on the toy lobule over 15 min with `f_metabolism` 1 (capacity-limited, the model
/// as published), 10 and 100 (filling, then dying within minutes): the minimum of every field and
/// of every state of the cells is not below zero at any output, no step of a field was taken again
/// with backward Euler, the amount the steps added by setting values below zero within the
/// tolerance of the solves to zero is within that tolerance of the amount of the field, the drive
/// of the cells was never clamped at zero (the guard that never fires), and every interval balance
/// closes to 1e-10 of its largest term; the summary counts the 15 split steps of the run and the
/// passes over them, and the safety-net retakes of the fields next to their fallbacks.
#[test]
fn driven_non_negative() {
    for f in [1.0, 10.0, 100.0] {
        non_negative(SPT_TOY, "driven_non_negative", f, 1);
    }
}

/// [`driven_non_negative`] with `f_metabolism` 100 on 2 processes.
#[test]
fn driven_non_negative_on_2_processes() {
    non_negative(SPT_TOY, "driven_non_negative_on_2_processes", 100.0, 2);
}

/// [`driven_conservation`] on the tiny 3D lobule (tetrahedra, `tiny.scene.json`).
#[test]
fn driven_conservation_3d() {
    let dir = scratch("driven_conservation_3d");
    let out = dir.join("out");
    run(&testdata(LINEAR_3D), &out);
    assert_conserved(&summary_json(&out));
}

/// [`driven_conservation_3d`] with the cells on the engine (`"solver": "engine"`, one model per
/// cell, the records of the engine of the 3D geometry) in place of the batched kernel.
#[test]
fn driven_conservation_3d_engine() {
    let dir = scratch("driven_conservation_3d_engine");
    let study = variant(&testdata(LINEAR_3D), &dir, "engine", |doc| {
        assert_eq!(doc["cells"]["solver"], "batched");
        doc["cells"]["solver"] = json!("engine");
    });
    let out = dir.join("out");
    run(&study, &out);
    assert_conserved(&summary_json(&out));
}

/// [`driven_non_negative`] on the tiny 3D lobule (tetrahedra, `tiny.scene.json`), with
/// `f_metabolism` 1 and 100.
#[test]
fn driven_non_negative_3d() {
    for f in [1.0, 100.0] {
        non_negative(SPT_3D, "driven_non_negative_3d", f, 1);
    }
}

/// [`driven_non_negative_3d`] with `f_metabolism` 100 on 2 processes.
#[test]
fn driven_non_negative_3d_on_2_processes() {
    non_negative(SPT_3D, "driven_non_negative_3d_on_2_processes", 100.0, 2);
}

/// The run of [`driven_non_negative`] of the SPT study `study` with `f_metabolism` `f` on `ranks`
/// processes (skipped without `mpiexec`), in the directory of the test `test`.
fn non_negative(study: &str, test: &str, f: f64, ranks: usize) {
    let dir = scratch(&format!("{test}_{f}"));
    let name = format!("f_metabolism_{f}");
    let study = variant(&testdata(study), &dir, &name, |doc| {
        let parameters = doc["cells"]["parameters"].as_array_mut().unwrap();
        parameters.push(json!({"id": "f_metabolism", "value": f}));
        doc["time"] = json!({"end": 900.0, "dt": 15.0, "adaptive": false,
                              "outputs": [0.0, 300.0, 600.0, 900.0]});
    });
    let out = dir.join(&name);
    let start = std::time::Instant::now();
    let Some(run) = run_on(ranks, &study, &out, &[]) else {
        return;
    };
    let wall = start.elapsed().as_secs_f64();
    assert_success(&run);
    let summary = summary_json(&out);
    let (fields, cells) = minima(&out, &["S", "P"], 4, true);
    let c = &summary["cells"];
    eprintln!(
        "{test}, f_metabolism {f} on {ranks} processes in {wall:.1} s: field minimum {fields:e}, \
         cell minimum {cells:e}, split steps {}, passes {}, halvings {}, unconverged {}, \
         fallbacks S {} P {}, recovered S {} P {}",
        c["split_steps"],
        c["passes"],
        c["halvings"],
        c["unconverged"],
        summary["fields"]["S"]["fallbacks"],
        summary["fields"]["P"]["fallbacks"],
        summary["fields"]["S"]["recovered_steps"],
        summary["fields"]["P"]["recovered_steps"]
    );
    assert!(fields >= 0.0, "f_metabolism {f}: field minimum {fields:e}");
    assert!(cells >= 0.0, "f_metabolism {f}: cell minimum {cells:e}");
    assert_eq!(c["clamped_drives"], 0, "f_metabolism {f}");
    // 300 s between the outputs in split steps of 60 s.
    assert_eq!(c["split_steps"], 15, "f_metabolism {f}");
    assert!(
        c["passes"]["total"].as_u64().unwrap() >= 15,
        "f_metabolism {f}"
    );
    let rtol = summary["solver"]["linear_rtol"].as_f64().unwrap();
    for id in ["S", "P"] {
        let field = &summary["fields"][id];
        for key in ["fallbacks", "recovered_steps", "shortened_attempts"] {
            assert_eq!(field[key].as_array().unwrap().len(), 4, "{id} {key}");
        }
        // No step went below the tolerance of the solves, to be taken again with backward
        // Euler (the count since t = 0, at the last output).
        assert_eq!(field["fallbacks"][3], 0, "f_metabolism {f}, {id}");
        for b in field["mass_balance"].as_array().unwrap().iter().skip(1) {
            let (residual, scale) = residual(b);
            assert!(
                residual.abs() <= 1e-10 * scale,
                "f_metabolism {f}, {id}: {residual:e} of {scale:e}"
            );
        }
        // The minima above are those of the steps, which set the values below zero within the
        // tolerance of the solves to zero: the amount this added over the run (its `positivity`
        // over each interval) is within that tolerance of the largest amount of the field, so
        // no step undershot.
        let times = numbers(&field["times"]);
        let clamped: f64 = field["mass_balance"].as_array().unwrap()[1..]
            .iter()
            .zip(times.windows(2))
            .map(|(b, t)| b["positivity"].as_f64().unwrap() * (t[1] - t[0]))
            .sum();
        let mass = numbers(&field["total_mass"])
            .iter()
            .fold(0.0_f64, |m, x| m.max(*x));
        eprintln!("f_metabolism {f}, {id}: set to zero {clamped:e} of the amount {mass:e}");
        assert!(
            clamped <= rtol * mass,
            "f_metabolism {f}, {id}: set to zero {clamped:e} of {mass:e}"
        );
    }
}

/// The linear model on the generated lobule over 10 min: `summary.json` gives, per field, the
/// builds of the multigrid preconditioner by their reason, four counts with one `initial` build.
#[test]
fn summary_reports_builds_by_reason() {
    let dir = scratch("summary_reports_builds_by_reason");
    let study = variant(&testdata(LOBULE), &dir, "lobule", |doc| {
        doc["time"]["end"] = json!(600.0);
        doc["time"]["outputs"] = json!([0.0, 600.0]);
    });
    let out = dir.join("out");
    run(&study, &out);
    // Every key of the file is one of the contract.
    let text = std::fs::read_to_string(out.join("summary.json")).unwrap();
    let parsed: contracts::Summary = serde_json::from_str(&text).unwrap();
    let summary = summary_json(&out);
    assert_eq!(
        parsed.fields.len(),
        summary["fields"].as_object().unwrap().len()
    );
    for (id, field) in summary["fields"].as_object().unwrap() {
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
        eprintln!("{id}: preconditioner builds {builds:?}");
        assert_eq!(builds["initial"], 1, "{id}: {builds:?}");
        assert!(
            builds.values().all(|v| v.as_u64().is_some()),
            "{id}: {builds:?}"
        );
    }
}

/// The steady concentration at the outlet of the channel relative to the inlet: the solution of
/// `d u'' - v u' - k u = 0` on `[0, l]` with `u(0) = 1` and `u'(l) = 0` (the free outflow of the
/// transport), which is `exp(-k l / v)` (the parallel tube) as the dispersion `d` vanishes.
fn channel_outlet(k: f64, l: f64, v: f64, d: f64) -> f64 {
    let root = (v * v + 4.0 * k * d).sqrt();
    let (r1, r2) = ((v + root) / (2.0 * d), (v - root) / (2.0 * d));
    (1.0 - r1 / r2) / ((-r1 * l).exp() - r1 / r2 * (-r2 * l).exp())
}

/// The channel (1000 x 40 um, porosity 0.5, Darcy velocity 10 um/s so `v` = 20 um/s, inlet 1 mM)
/// with first-order uptake `k` per blood volume, by the driven coupling at split steps of
/// 120 s, for `k L / v` = 0.1, 1 and 10 (`k` = 0.002, 0.02 and 0.2 /s; capacity- to
/// flow-limited): the concentration at the outlet at 360 and 480 s (steady) within 1 % of the
/// steady solution with the dispersion of the field (`d` = 20 um^2/s, Peclet `v L / d` = 1000),
/// at 2 and 3 refinements of the mesh of 20 um, the error falling with the mesh where it is
/// above 1e-4. The parallel tube itself (`d` -> 0) is [`channel_parallel_tube_high_peclet`].
#[test]
fn channel_parallel_tube() {
    let dir = scratch("channel_parallel_tube");
    let (l, v, d) = (1000.0, 20.0, 20.0);
    for da in [0.1_f64, 1.0, 10.0] {
        let k = da * v / l;
        let expected = channel_outlet(k, l, v, d);
        let mut errors = Vec::new();
        for refinements in [2, 3] {
            let name = format!("da_{da}_refinements_{refinements}");
            let error = channel_error(&dir, &name, k, d, refinements, expected, None);
            eprintln!(
                "k L / v = {da}, refinements {refinements}: outlet against the dispersion \
                 solution {expected:e} (parallel tube {:e}): relative error {error:e}",
                (-da).exp()
            );
            assert!(
                error <= 0.01,
                "k L / v = {da}, refinements {refinements}: {error:e}"
            );
            errors.push(error);
        }
        if errors[0] > 1e-4 {
            assert!(errors[1] < errors[0], "k L / v = {da}: {errors:?}");
        }
    }
}

/// The parallel tube without dispersion: [`channel_parallel_tube`] at the diffusion 0.1 um^2/s
/// (Peclet `v L / d` = 2e5, so that the dispersion moves the outlet by less than 1e-3 even at
/// `k L / v` = 10), against `exp(-k L / v)` within 1 %, at split steps of 120 s. The transport
/// takes steps of the upwinding Courant number 2 at most (`-afc_courant_limit 2`, which the
/// field's prefix is added to: at a
/// larger Courant number its Newton iterations need more care, and the steps agree across the
/// processes only within about 2e-4). The run at 3 refinements, 8 times that at 2 (4 times the
/// elements at half the step), only where the error at 2 is above 1e-4 (`k L / v` = 10; 5e-7
/// and 2e-5 at 0.1 and 1), to show it falls with the mesh.
#[test]
fn channel_parallel_tube_high_peclet() {
    let dir = scratch("channel_parallel_tube_high_peclet");
    let (l, v, d) = (1000.0, 20.0, 0.1);
    for da in [0.1_f64, 1.0, 10.0] {
        let k = da * v / l;
        let expected = (-da).exp();
        let mut errors = Vec::new();
        for refinements in [2, 3] {
            if errors.first().is_some_and(|&e| e <= 1e-4) {
                break;
            }
            let name = format!("da_{da}_refinements_{refinements}");
            let options = Some("-afc_courant_limit 2");
            let error = channel_error(&dir, &name, k, d, refinements, expected, options);
            eprintln!(
                "k L / v = {da}, refinements {refinements}: outlet against exp(-k L / v) = \
                 {expected:e}: relative error {error:e}"
            );
            assert!(
                error <= 0.01,
                "k L / v = {da}, refinements {refinements}: {error:e}"
            );
            errors.push(error);
        }
        if errors[0] > 1e-4 {
            assert!(errors[1] < errors[0], "k L / v = {da}: {errors:?}");
        }
    }
}

/// The relative error against `expected` of the steady outlet concentration of the channel with
/// the uptake `k`, the diffusion `d` and `refinements` refinements (the run `name` in `dir`,
/// with the PETSc options `options` if any), after checking that it is steady (360 and 480 s
/// within 1e-3) and its run clean.
fn channel_error(
    dir: &Path,
    name: &str,
    k: f64,
    d: f64,
    refinements: u32,
    expected: f64,
    options: Option<&str>,
) -> f64 {
    let study = variant(&testdata(CHANNEL), dir, name, |doc| {
        if let Some(options) = options {
            doc["solver"] = json!({"petsc_options": options});
        }
        doc["cells"]["parameters"][0]["value"] = Value::from(k);
        doc["fields"][0]["diffusion"] = Value::from(d);
        doc["mesh"]["refinements"] = Value::from(refinements);
        doc["time"]["outputs"] = json!([0.0, 360.0, 480.0]);
    });
    let out = dir.join(name);
    run(&study, &out);
    let summary = summary_json(&out);
    // The Darcy flow: 10 um/s over the width of 40 um.
    let inflow = summary["perfusion"]["tag_flows"]["inlet"].as_f64().unwrap();
    assert!((inflow - 400.0).abs() <= 1e-6 * 400.0, "{inflow}");
    assert_eq!(summary["cells"]["clamped_drives"], 0);
    let outlet = |index: usize| {
        let points =
            points_by_position(&out.join(format!("substrate_{index}.vtu")), "substrate.mM");
        let at: Vec<f64> = points
            .iter()
            .filter(|(x, _)| x[0] == 1_000_000_000)
            .map(|(_, u)| *u)
            .collect();
        assert!(!at.is_empty());
        at.iter().sum::<f64>() / at.len() as f64
    };
    let (before, last) = (outlet(1), outlet(2));
    assert!(
        (last - before).abs() <= 1e-3 * last,
        "{name}: not steady, {before} then {last}"
    );
    (last - expected).abs() / expected
}

/// [`driven_parity`] of the study `study` with the outputs in `dir`: 2 and 3 processes against 1
/// within 1e-10 (the integrals, the balances, the field at its points and the cells by element);
/// `false` without `mpiexec`.
fn parity(study: &Path, dir: &Path) -> bool {
    let serial = dir.join("serial");
    run(study, &serial);
    let one = summary_json(&serial);
    let last = one["fields"]["substrate"]["times"]
        .as_array()
        .unwrap()
        .len()
        - 1;
    let names = ["A_ext", "A", "uptake_rate"];
    // One process: no halo, every ratio 1.
    let partitioner = &one["partition"]["partitioner"];
    assert!(
        partitioner == "ptscotch" || partitioner == "simple",
        "{partitioner}"
    );
    assert_eq!(
        one["partition"]["imbalance"],
        json!({"owned_vertices": 1.0, "halo": 1.0})
    );
    for ranks in [2, 3] {
        let parallel = dir.join(format!("parallel_{ranks}"));
        let Some(run) = run_on(ranks, study, &parallel, &[]) else {
            return false;
        };
        assert_success(&run);
        let many = summary_json(&parallel);
        // The same partitioner; every process owns vertices and has a halo.
        assert_eq!(&many["partition"]["partitioner"], partitioner);
        for key in ["owned_vertices", "halo"] {
            let ratio = many["partition"]["imbalance"][key].as_f64();
            assert!(ratio.is_some_and(|r| r >= 1.0), "{key}: {ratio:?}");
        }
        let field = |s: &Value, key: &str| numbers(&s["fields"]["substrate"][key]);
        let mut largest = 0.0_f64;
        for key in ["l2_norm", "total_mass"] {
            largest = largest.max(relative_difference(&field(&one, key), &field(&many, key)));
        }
        for (group, key) in [("amounts", "A"), ("exchanged", "substrate")] {
            let (a, b) = (&one["cells"][group][key], &many["cells"][group][key]);
            largest = largest.max(relative_difference(&numbers(a), &numbers(b)));
        }
        for key in ["passes", "halvings", "unconverged", "clamped_drives"] {
            assert_eq!(one["cells"][key], many["cells"][key], "{key}");
        }
        let path = |out: &Path| out.join(format!("substrate_{last}.vtu"));
        let (a, b) = (
            points_by_position(&path(&serial), "substrate.mM"),
            points_by_position(&path(&parallel), "substrate.mM"),
        );
        assert!(a.iter().zip(&b).all(|(x, y)| x.0 == y.0));
        let values = |p: &[([i64; 3], f64)]| p.iter().map(|x| x.1).collect::<Vec<_>>();
        let fields = relative_difference(&values(&a), &values(&b));
        let path = |out: &Path| out.join(format!("cells_{last}.vtu"));
        let (a, b) = (
            cells_by_centroid(&path(&serial), &names),
            cells_by_centroid(&path(&parallel), &names),
        );
        let mut cells = 0.0_f64;
        for k in 0..names.len() {
            assert!(a.iter().zip(&b).all(|(x, y)| x.0 == y.0));
            let column = |c: &[([i64; 3], Vec<f64>)]| c.iter().map(|x| x.1[k]).collect::<Vec<_>>();
            cells = cells.max(relative_difference(&column(&a), &column(&b)));
        }
        eprintln!(
            "{ranks} processes against 1: integrals {largest:e}, field {fields:e}, cells {cells:e}"
        );
        assert!(largest < 1e-10, "{largest:e}");
        assert!(fields < 1e-10, "{fields:e}");
        assert!(cells < 1e-10, "{cells:e}");
    }
    true
}

/// The linear model on the toy lobule by the driven coupling on 1, 2 and 3 processes, on both paths
/// of the cells, the linear solves and the cells to 1e-12 (the settings of an agreement to 1e-10:
/// at the solves of the study, 1e-10, the fields of other partitions differ by 1e-9, which the
/// passes of the coupling carry into the cells, 2.7e-9): the integrals of `summary.json`, the field
/// at its points and the cells by element agree within 1e-10, and so do the passes, halvings and
/// steps without the fixed point. `summary.json` has the partition of each: the same partitioner,
/// and ratios of the owned rows and the halo of 1 on one process and of at least 1 on several.
#[test]
fn driven_parity() {
    let dir = scratch("driven_parity");
    for solver in ["engine", "batched"] {
        let study = variant(&testdata(CELLS_TOY), &dir, solver, |doc| {
            doc["cells"]["solver"] = Value::from(solver);
            doc["cells"]["rtol"] = Value::from(1e-12);
            doc["cells"]["atol"] = Value::from(1e-16);
            doc["solver"] = json!({"linear_rtol": 1e-12});
        });
        if !parity(&study, &dir.join(solver)) {
            return;
        }
    }
}

/// The linear model on the toy lobule from an empty field (the substrate enters at the portal
/// wall) at split steps of 5 s, against split steps of `time.dt` (0.25 s), the reference: the
/// front is carried into the field, the cells next to the portal see it at the first output,
/// nothing is clamped or negative, and the amount the cells took up agrees with the reference
/// within 2 % at every output.
#[test]
fn front_arrival_from_zero_field() {
    let dir = scratch("front_arrival_from_zero_field");
    let mut amounts = Vec::new();
    for split in [5.0, 0.25] {
        let name = format!("split_{split}");
        let study = variant(&testdata(CELLS_TOY), &dir, &name, |doc| {
            assert_eq!(doc["fields"][0]["initial"], 0.0);
            doc["cells"]["split_step"] = Value::from(split);
        });
        let out = dir.join(&name);
        run(&study, &out);
        let summary = summary_json(&out);
        assert_conserved(&summary);
        let (fields, cells) = minima(&out, &["substrate"], 4, true);
        assert!(fields >= 0.0 && cells >= 0.0, "{fields:e} {cells:e}");
        let blood = vtu_array(&out.join("cells_1.vtu"), "A_ext");
        let largest = blood.iter().fold(0.0_f64, |m, v| m.max(*v));
        assert!(largest > 0.5, "the front reached the cells: {largest}");
        eprintln!("split step {split} s: {}", summary["cells"]);
        amounts.push(numbers(&summary["cells"]["amounts"]["A"]));
    }
    let difference = relative_difference(&amounts[0][1..], &amounts[1][1..]);
    eprintln!("amounts {amounts:?}: relative difference {difference:e}");
    assert!(difference <= 0.02, "{difference:e}");
}

/// The linear model on the toy lobule with output times off the grid of the split steps (5 s;
/// outputs at 3.7, 10, 17.3 and 20 s): every output time is reached exactly, its balance
/// closes, and the cells at the end agree with a run of the outputs 0 and 20 s within 1e-2 (the
/// split steps end on the outputs, so they differ between the runs by the coupling error at
/// split steps of 5 s: measured 2.0e-3 of the amount, 1.9e-3 of a cell).
#[test]
fn outputs_off_the_split_grid() {
    let dir = scratch("outputs_off_the_split_grid");
    let outputs = [0.0, 3.7, 10.0, 17.3, 20.0];
    let mut ends = Vec::new();
    for (name, times) in [("off", &outputs[..]), ("ends", &[0.0, 20.0][..])] {
        let study = variant(&testdata(CELLS_TOY), &dir, name, |doc| {
            doc["cells"]["split_step"] = Value::from(5.0);
            doc["time"]["outputs"] = json!(times);
        });
        let out = dir.join(name);
        run(&study, &out);
        let summary = summary_json(&out);
        let field = &summary["fields"]["substrate"];
        assert_eq!(numbers(&field["times"]), times, "{name}");
        for b in field["mass_balance"].as_array().unwrap().iter().skip(1) {
            let (residual, scale) = residual(b);
            assert!(
                residual.abs() <= 1e-10 * scale,
                "{name}: {residual:e} of {scale:e}"
            );
        }
        let last = times.len() - 1;
        ends.push((
            numbers(&summary["cells"]["amounts"]["A"])[last],
            vtu_array(&out.join(format!("cells_{last}.vtu")), "A"),
        ));
    }
    let amount = (ends[0].0 - ends[1].0).abs() / ends[1].0;
    let cells = relative_difference(&ends[0].1, &ends[1].1);
    eprintln!("at 20 s: amount {amount:e}, cells {cells:e}");
    assert!(amount <= 1e-2 && cells <= 1e-2, "{amount:e} {cells:e}");
}

/// The blood of the cells at the outputs is the field: the linear model on the toy lobule with
/// the field 1 mM everywhere at the start (the model's initial blood is 0): at time 0 every cell
/// shows `A_ext` = 1 (the mean of the field over its element), and later values between 0 and
/// the Dirichlet value 1 of the portal wall, at most it in the cells next to the wall.
#[test]
fn blood_of_the_cells_is_the_field() {
    let dir = scratch("blood_of_the_cells_is_the_field");
    let study = variant(&testdata(CELLS_TOY), &dir, "uniform", |doc| {
        doc["fields"][0]["initial"] = Value::from(1.0);
        doc["time"] = json!({"end": 2.0, "dt": 0.25, "adaptive": false,
                              "outputs": [0.0, 1.0, 2.0]});
    });
    let out = dir.join("out");
    run(&study, &out);
    let at_start = vtu_array(&out.join("cells_0.vtu"), "A_ext");
    let cells: Vec<f64> = at_start.iter().copied().filter(|v| !v.is_nan()).collect();
    assert!(!cells.is_empty());
    for v in &cells {
        assert!((v - 1.0).abs() <= 1e-12, "{v}");
    }
    for index in 1..3 {
        let blood: Vec<f64> = vtu_array(&out.join(format!("cells_{index}.vtu")), "A_ext")
            .into_iter()
            .filter(|v| !v.is_nan())
            .collect();
        let (low, high) = blood
            .iter()
            .fold((f64::INFINITY, 0.0_f64), |(l, h), v| (l.min(*v), h.max(*v)));
        eprintln!("output {index}: A_ext from {low} to {high}");
        assert!(
            low > 0.0 && low < 1.0 && high <= 1.0 + 1e-12,
            "{low} {high}"
        );
    }
}

/// The linear model on the toy lobule on 2 processes with the cells of some elements failing (a
/// decay rate of -1e6 per s, whose growth overflows, where the zonation is not above 0.05: next
/// to the portal wall, elements of process 1 alone, 136 of its 537 cells, none of process 0):
/// every process ends with the error of the element, in a pass of the driven coupling, without
/// `MPI_Abort`.
#[test]
fn cell_failure_in_pass_stops_all() {
    let dir = scratch("cell_failure_in_pass_stops_all");
    let study = variant(&testdata(CELLS_TOY), &dir, "failing", |doc| {
        assert_eq!(doc["cells"]["parameters"][1]["id"], "d");
        doc["cells"]["parameters"][1] = json!({"id": "d", "value": -1e6,
            "replace": {"map": "zonation", "above": 0.05, "value": 0.0}});
        doc["time"] = json!({"end": 2.0, "dt": 0.25, "adaptive": false, "outputs": [0.0, 2.0]});
    });
    let Some(run) = run_on(2, &study, &dir.join("out"), &[]) else {
        return;
    };
    assert_eq!(run.status.unwrap().code(), Some(1), "{}", run.stderr);
    for rank in 0..2 {
        let prefix = format!("[rank {rank}] error: cells: element ");
        assert!(
            run.stderr
                .lines()
                .any(|l| l.starts_with(&prefix) && l.contains("failed")),
            "no '{prefix}': {}",
            run.stderr
        );
    }
    assert!(!aborted(&run.stderr), "{}", run.stderr);
    assert!(!run.stderr.contains("panicked"), "{}", run.stderr);
}

/// The study file of [`unaccepted_step_is_an_error`], from the test which starts its runs on
/// several processes to the runs.
const UNACCEPTED_STUDY: &str = "VOXSTRATA_TEST_UNACCEPTED_STUDY";

/// A flow-limited case (SPT with `f_metabolism` 100 on the toy lobule) with one pass per split
/// step and no more for a safe remainder (the limits of the driven coupling set for the test,
/// [`simulation::set_driven_limits`]): the first split step, without coefficients yet, would take
/// the whole uptake of the cells from the blood at its end, more than an element holds, also
/// when halved down to `time.dt`. On 2 processes (the library, under `mpiexec`) every process
/// ends with the same error naming the element, the species and the time, an error every
/// process meets ([`simulation::OnEveryProcess`]: `voxstrata run` ends without `MPI_Abort`); both
/// processes end the test normally (no `MPI_Abort`: the run of `mpiexec` succeeds, with a
/// passed test on each process).
#[test]
fn unaccepted_step_is_an_error() {
    if test_support::ranks() == 1 {
        let dir = scratch("unaccepted_step_is_an_error");
        let study = variant(&testdata(SPT_TOY), &dir, "flow_limited", |doc| {
            let parameters = doc["cells"]["parameters"].as_array_mut().unwrap();
            parameters.push(json!({"id": "f_metabolism", "value": 100.0}));
            doc["time"] = json!({"end": 120.0, "dt": 15.0, "adaptive": false,
                                  "outputs": [0.0, 120.0]});
        });
        let study = study.display().to_string();
        test_support::parallel_with_env(
            2,
            &["unaccepted_step_is_an_error"],
            &[(UNACCEPTED_STUDY, &study)],
        );
        return;
    }
    // A run under mpiexec: every process.
    // SAFETY: the test runs alone in this process; this is the first thing it does.
    unsafe { std::env::set_var("SBMLSIM_C_CACHE", c_cache()) };
    let study = PathBuf::from(std::env::var(UNACCEPTED_STUDY).unwrap());
    let petsc = petsc::Petsc::init(&[]).unwrap();
    simulation::set_driven_limits(Some(simulation::DrivenLimits {
        max_passes: 1,
        safe_passes: 1,
        ..simulation::DrivenLimits::default()
    }));
    let inputs = simulation::Inputs::load(&study).unwrap();
    let mut sim = simulation::Simulation::new(
        &petsc,
        inputs,
        one_thread(&petsc),
        std::time::Instant::now(),
        &mut |_| {},
    )
    .unwrap();
    let e = loop {
        match sim.next_output() {
            Ok(Some(_)) => {}
            Ok(None) => panic!("the run ended without the error"),
            Err(e) => break e,
        }
    };
    assert!(
        e.downcast_ref::<simulation::OnEveryProcess>().is_some(),
        "{e:#}"
    );
    let message = simulation::causes(&e);
    eprintln!("[rank {}] {message}", petsc.comm().rank());
    assert!(
        message.starts_with("the driven coupling cannot take a step: element "),
        "{message}"
    );
    assert!(
        message.contains("species 'S_ext' (field 'S')")
            || message.contains("species 'P_ext' (field 'P')"),
        "{message}"
    );
    assert!(message.contains("from t = 0 s to t = 15 s"), "{message}");
    // The same message on every process: that of process 0, sent to the others.
    let mut first = message.clone().into_bytes();
    petsc.comm().broadcast_bytes(0, &mut first).unwrap();
    assert_eq!(String::from_utf8(first).unwrap(), message);
}

/// [`unaccepted_step_is_an_error`] on the tiny 3D lobule, on one process: the error names the
/// element at its three coordinates and the amounts in mM*um^3.
#[test]
fn unaccepted_step_is_an_error_3d() {
    let dir = scratch("unaccepted_step_is_an_error_3d");
    let study = variant(&testdata(SPT_3D), &dir, "flow_limited", |doc| {
        let parameters = doc["cells"]["parameters"].as_array_mut().unwrap();
        parameters.push(json!({"id": "f_metabolism", "value": 100.0}));
        doc["time"] = json!({"end": 120.0, "dt": 15.0, "adaptive": false,
                              "outputs": [0.0, 120.0]});
    });
    // SAFETY: the test runs alone in this process; this is the first thing it does.
    unsafe { std::env::set_var("SBMLSIM_C_CACHE", c_cache()) };
    let petsc = petsc::Petsc::init(&[]).unwrap();
    simulation::set_driven_limits(Some(simulation::DrivenLimits {
        max_passes: 1,
        safe_passes: 1,
        ..simulation::DrivenLimits::default()
    }));
    let inputs = simulation::Inputs::load(&study).unwrap();
    let mut sim = simulation::Simulation::new(
        &petsc,
        inputs,
        one_thread(&petsc),
        std::time::Instant::now(),
        &mut |_| {},
    )
    .unwrap();
    let e = loop {
        match sim.next_output() {
            Ok(Some(_)) => {}
            Ok(None) => panic!("the run ended without the error"),
            Err(e) => break e,
        }
    };
    let message = simulation::causes(&e);
    eprintln!("{message}");
    let at = message
        .strip_prefix("the driven coupling cannot take a step: element ")
        .and_then(|rest| rest.split_once(" at ("))
        .and_then(|(_, rest)| rest.split_once(") um, species "))
        .map(|(at, _)| at)
        .unwrap_or_else(|| panic!("{message}"));
    let coordinates: Vec<f64> = at.split(", ").map(|x| x.parse().unwrap()).collect();
    assert_eq!(coordinates.len(), 3, "{message}");
    assert!(message.contains(" mM*um^3 "), "{message}");
    assert!(!message.contains("um^2"), "{message}");
}

/// The flow-limited case of [`unaccepted_step_is_an_error`] (SPT with `f_metabolism` 100 on the
/// toy lobule) with a budget of passes as large as the passes for a safe remainder (4 and 4, the
/// limits of the driven coupling set for the test, [`simulation::set_driven_limits`]): where the
/// passes do not contract, the last pass of a try need not be safe while an earlier one was; the
/// safe pass nearest to the fixed point is repeated and accepted instead of halving the step down
/// to `time.dt` and ending the run there (as before, from 15 to 30 s). The run reaches its end,
/// with a try which needed a pass beyond the budget, and the drive was never clamped.
#[test]
fn best_safe_pass_is_accepted() {
    let dir = scratch("best_safe_pass_is_accepted");
    let study = variant(&testdata(SPT_TOY), &dir, "flow_limited", |doc| {
        let parameters = doc["cells"]["parameters"].as_array_mut().unwrap();
        parameters.push(json!({"id": "f_metabolism", "value": 100.0}));
        doc["time"] = json!({"end": 120.0, "dt": 15.0, "adaptive": false,
                              "outputs": [0.0, 120.0]});
    });
    // SAFETY: the test runs alone in its process (nextest); this is the first thing it does.
    unsafe { std::env::set_var("SBMLSIM_C_CACHE", c_cache()) };
    let petsc = petsc::Petsc::init(&[]).unwrap();
    simulation::set_driven_limits(Some(simulation::DrivenLimits {
        max_passes: 4,
        safe_passes: 4,
        ..simulation::DrivenLimits::default()
    }));
    let inputs = simulation::Inputs::load(&study).unwrap();
    let mut sim = simulation::Simulation::new(
        &petsc,
        inputs,
        one_thread(&petsc),
        std::time::Instant::now(),
        &mut |_| {},
    )
    .unwrap();
    while sim
        .next_output()
        .unwrap_or_else(|e| panic!("{}", simulation::causes(&e)))
        .is_some()
    {}
    simulation::set_driven_limits(None);
    let summary = sim.summary();
    let cells = summary.cells.as_ref().unwrap();
    eprintln!(
        "passes {:?}, halvings {}, unconverged {}, guarded {}",
        cells.passes, cells.halvings, cells.unconverged, cells.guarded
    );
    assert!(cells.guarded >= 1, "no pass beyond the budget");
    assert_eq!(cells.clamped_drives, 0);
}

/// The scene of the generated lobule meshed coarser (walls 15 um, interior 60 um: 1,665 cells,
/// the coarse lobule of the split-step study, `scripts/bench/split_step.sh`), written into `dir`.
fn coarse_lobule_scene(dir: &Path) -> PathBuf {
    let path = testdata("studies/lobules/scene.json");
    let mut scene: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    scene["mesh"]["size"] = json!({"wall_um": 15.0, "interior_um": 60.0});
    let out = dir.join("coarse.scene.json");
    std::fs::write(&out, scene.to_string()).unwrap();
    out
}

/// The regime example `spt_<regime>.study.json` on the coarse lobule without refinements, with
/// the split step `split`, the transport step `dt` and the outputs `outputs` (the last the end),
/// in `dir` as the study `name`.
fn coarse_regime(
    regime: &str,
    dir: &Path,
    name: &str,
    split: f64,
    dt: f64,
    outputs: Value,
) -> PathBuf {
    let scene = coarse_lobule_scene(dir);
    let source = testdata(&format!("studies/lobules/spt_{regime}.study.json"));
    variant(&source, dir, name, |doc| {
        doc["scene"] = json!(scene);
        doc["mesh"]["refinements"] = json!(0);
        doc["cells"]["split_step"] = json!(split);
        let end = outputs.as_array().unwrap().last().unwrap().clone();
        doc["time"] = json!({"end": end, "dt": dt, "adaptive": false, "outputs": outputs});
    })
}

/// The intermediate regime (SPT with `f_metabolism` 10) on the coarse lobule at split steps of
/// 5 s and transport steps of 2 s with converged passes (budget and safe passes 100, the
/// reference of the split-step study, [`simulation::set_driven_limits`]): every element, also
/// one which releases, is driven by the time mean of the transport, so that the means of two
/// passes, whose secant gives the slope kept for the element, are of the same kind, and the
/// passes find a safe remainder. Before, the cells of a release were driven by the line of the
/// means at the ends of the step, and every pass of the first split step left an element of the
/// product unsafe (its two terms releasing 18 times what its cells gave), down to `time.dt`,
/// where the run ended.
#[test]
fn reference_finds_a_safe_pass() {
    let dir = scratch("reference_finds_a_safe_pass");
    let study = coarse_regime(
        "intermediate",
        &dir,
        "reference",
        5.0,
        2.0,
        json!([0.0, 20.0]),
    );
    // SAFETY: the test runs alone in its process (nextest); this is the first thing it does.
    unsafe { std::env::set_var("SBMLSIM_C_CACHE", c_cache()) };
    let petsc = petsc::Petsc::init(&[]).unwrap();
    simulation::set_driven_limits(Some(simulation::DrivenLimits {
        max_passes: 100,
        safe_passes: 100,
        ..simulation::DrivenLimits::default()
    }));
    let inputs = simulation::Inputs::load(&study).unwrap();
    let mut sim = simulation::Simulation::new(
        &petsc,
        inputs,
        one_thread(&petsc),
        std::time::Instant::now(),
        &mut |_| {},
    )
    .unwrap();
    while sim
        .next_output()
        .unwrap_or_else(|e| panic!("{}", simulation::causes(&e)))
        .is_some()
    {}
    simulation::set_driven_limits(None);
    let cells = sim.summary().cells.as_ref().unwrap();
    eprintln!(
        "passes {:?}, halvings {}, unconverged {}, guarded {}",
        cells.passes, cells.halvings, cells.unconverged, cells.guarded
    );
    assert_eq!(cells.clamped_drives, 0);
}

/// The flow-limited regime (SPT with `f_metabolism` 100) on the coarse lobule over 2 h 10 min at
/// split steps of 120 s: the cells of an element can exchange what it holds within their
/// absolute tolerance only, and a remainder which would take more than it holds by less than
/// that takes what it holds, so that the field stays non-negative (before, a value of the
/// product fell to -3e-10 mM at 2 h 2 min, beyond the tolerance of the solves, and the next step
/// refused it). The run reaches its end, nothing is negative and every balance closes.
#[test]
fn remainder_never_takes_more_than_the_element_holds() {
    let dir = scratch("remainder_never_takes_more_than_the_element_holds");
    let study = coarse_regime(
        "flow",
        &dir,
        "flow",
        120.0,
        10.0,
        json!([0.0, 3600.0, 7800.0]),
    );
    let out = dir.join("out");
    run(&study, &out);
    let summary = summary_json(&out);
    let (fields, cells) = minima(&out, &["S", "P"], 3, true);
    eprintln!("field minimum {fields:e}, cell minimum {cells:e}");
    assert!(fields >= 0.0 && cells >= 0.0, "{fields:e} {cells:e}");
    assert_eq!(summary["cells"]["clamped_drives"], 0);
    for id in ["S", "P"] {
        for b in summary["fields"][id]["mass_balance"]
            .as_array()
            .unwrap()
            .iter()
            .skip(1)
        {
            let (residual, scale) = residual(b);
            assert!(
                residual.abs() <= 1e-8 * scale,
                "{id}: {residual:e} of {scale:e}"
            );
        }
    }
}
