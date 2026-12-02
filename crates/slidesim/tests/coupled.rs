//! End to end tests of coupled runs of cell models and fields (`slidesim run` with `cells`): the
//! convergence of the driven coupling in the split step against the solution of a linear system
//! of ODEs (`testdata/studies/cells_manufactured`), and the conservation of the substance in the
//! blood and the cells (`testdata/studies/cells_toy/cells.study.json`; the other tests of the
//! driven coupling are `driven`).

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::{variant, vtu_array};
use serde_json::Value;
use test_support::{Run, run_with_timeout};

fn testdata(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata")
        .join(path)
}

/// An empty directory for the files of the test `name`.
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("coupled")
        .join(name);
    if dir.exists() {
        std::fs::remove_dir_all(&dir).unwrap();
    }
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The C compiler cache of the tests: in the target directory, not the user's cache.
fn c_cache() -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join("sbmlsim-c-cache")
}

/// `slidesim run <study> --out <out>` on one thread (the tests run beside each other), which
/// succeeds.
fn run(study: &Path, out: &Path) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_slidesim"));
    cmd.args([
        "run".as_ref(),
        study.as_os_str(),
        "--out".as_ref(),
        out.as_os_str(),
    ])
    .env_remove("LD_LIBRARY_PATH")
    .env("SBMLSIM_C_CACHE", c_cache())
    .env("SLIDESIM_THREADS", "1");
    let Run {
        status,
        stdout,
        stderr,
        ..
    } = run_with_timeout(cmd);
    assert!(
        status.is_some_and(|s| s.success()),
        "{status:?}:\n{stdout}\n{stderr}"
    );
}

fn summary(out: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(out.join("summary.json")).unwrap()).unwrap()
}

fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap_or_else(|| panic!("not an array: {value}"))
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

/// `exp(M t) x` for the 2x2 matrix `m` with real distinct eigenvalues.
fn exp_times(m: [[f64; 2]; 2], t: f64, x: [f64; 2]) -> [f64; 2] {
    let trace = m[0][0] + m[1][1];
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let root = (trace * trace / 4.0 - det).sqrt();
    let (l1, l2) = (trace / 2.0 + root, trace / 2.0 - root);
    // exp(M t) = (e1 (M - l2 I) - e2 (M - l1 I)) / (l1 - l2) (Sylvester).
    let (e1, e2) = ((l1 * t).exp(), (l2 * t).exp());
    let mut out = [0.0; 2];
    for (i, o) in out.iter_mut().enumerate() {
        for j in 0..2 {
            let id = if i == j { 1.0 } else { 0.0 };
            let a = (e1 * (m[i][j] - l2 * id) - e2 * (m[i][j] - l1 * id)) / (l1 - l2);
            *o += a * x[j];
        }
    }
    out
}

/// The well-mixed manufactured problem: on the unit square with closed walls, a uniform field
/// `u` (porosity 0.5, decay `k_u` = 0.05/s, initial 1 mM) and identical cells of the linear model
/// (`a` = `A`, uptake `k` = 0.1/s, decay `d` = 0.01/s, `V_c/V_b` = 1) stay uniform, with
/// `u' = -k_u u - k (u - a) V_c/V_b` and `a' = k (u - a) - d a`: the solution is that of this
/// linear system. Split steps of 8, 4, 2 and 1 s with transport steps of 1/16 of the split step,
/// the cells integrated to 1e-12, by the driven coupling: the error at 16 and 32 s falls with
/// the split step at an observed order of at least 1.7 (measured 1.83 to 2.69: second order).
#[test]
fn driven_converges_in_the_split_step() {
    let dir = scratch("driven_converges_in_the_split_step");
    let study = testdata("studies/cells_manufactured/study.json");
    let (k_u, k, d) = (0.05, 0.1, 0.01);
    let m = [[-k_u - k, k], [k, -k - d]];
    let mut errors = Vec::new();
    for split in [8.0, 4.0, 2.0, 1.0] {
        let name = format!("split_{split}");
        let study = variant(&study, &dir, &name, |doc| {
            doc["cells"]["split_step"] = Value::from(split);
            doc["time"]["dt"] = Value::from(split / 16.0);
        });
        let out = dir.join(&name);
        run(&study, &out);
        let mut error = [0.0; 2];
        for (index, t) in [(1, 16.0), (2, 32.0)] {
            let exact = exp_times(m, t, [1.0, 0.0]);
            let u = vtu_array(&out.join(format!("u_{index}.vtu")), "u.mM");
            let a = vtu_array(&out.join(format!("cells_{index}.vtu")), "A");
            // Uniform: the field and the cells.
            for values in [&u, &a] {
                let spread = values
                    .iter()
                    .fold(0.0_f64, |m, v| m.max((v - values[0]).abs()));
                assert!(spread <= 1e-11, "{spread:e}");
            }
            error[index - 1] = (u[0] - exact[0]).abs().max((a[0] - exact[1]).abs());
            eprintln!(
                "split step {split} s, t = {t} s: u {} a {} error {:e}",
                u[0],
                a[0],
                error[index - 1]
            );
        }
        errors.push(error);
    }
    for (k, t) in [16.0, 32.0].into_iter().enumerate() {
        let errors: Vec<f64> = errors.iter().map(|e| e[k]).collect();
        let orders: Vec<f64> = errors.windows(2).map(|e| (e[0] / e[1]).log2()).collect();
        eprintln!("t = {t} s: errors {errors:?}, orders {orders:?}");
        for order in &orders {
            assert!(
                *order >= 1.7,
                "t = {t} s: errors {errors:?}, orders {orders:?}"
            );
        }
    }
}

/// The linear model without decay, coupled to the field carried from the portal to the central
/// wall: at every output the amount in the blood and the cells changed by the flows through the
/// walls only (the resupply of the Dirichlet values included), within 1e-8 of the amount; the
/// mass balance of the field closes with the exchange, and the cells hold what they took.
#[test]
fn coupled_conservation() {
    conservation("coupled_conservation", CELLS_TOY, false);
}

/// As [`coupled_conservation`], with adaptive steps of the fields: each steps to the end of a
/// split step, its last step shortened to end there.
#[test]
fn coupled_conservation_with_adaptive_steps() {
    conservation("coupled_conservation_with_adaptive_steps", CELLS_TOY, true);
}

/// A study with cells whose PETSc options change the time integration runs to the end. The time
/// means the cells are driven with are taken from the same integral as the mass balance over an
/// output interval, and that integral follows the steps of BDF of order 2 only, so the run used
/// to end partway through the second split step with `the mass balance over an interval does not
/// follow the time steps`. The balance itself stays `null`, as it does for any integration but
/// BDF of order 2.
#[test]
fn cells_run_under_backward_euler() {
    let dir = scratch("cells_run_under_backward_euler");
    let study = variant(&testdata(CELLS_TOY), &dir, "be", |doc| {
        doc["solver"] = serde_json::json!({"petsc_options": "-ts_bdf_order 1"});
    });
    let out = dir.join("be");
    run(&study, &out);
    let summary = summary(&out);
    assert_eq!(
        numbers(&summary["fields"]["substrate"]["times"]),
        [0.0, 5.0, 10.0, 20.0]
    );
    let balance = summary["fields"]["substrate"]["mass_balance"]
        .as_array()
        .unwrap();
    assert_eq!(balance.len(), 4);
    assert!(balance.iter().all(Value::is_null), "{balance:?}");
    // The cells were driven: they took the substance up.
    let amounts = numbers(&summary["cells"]["amounts"]["A"]);
    assert_eq!(amounts.len(), 4);
    assert!(amounts[3] > amounts[0], "{amounts:?}");
}

/// The linear model on `cells_toy`.
const CELLS_TOY: &str = "studies/cells_toy/cells.study.json";

/// The linear model on the generated lobule.
const LOBULE: &str = "studies/lobules/linear.study.json";

/// [`coupled_conservation`] on the mesh which slidesim generates for one lobule.
#[test]
fn coupled_conservation_on_generated_lobule() {
    conservation("coupled_conservation_on_generated_lobule", LOBULE, false);
}

/// The linear model on the generated lobule for 1 h by the driven coupling with split steps of
/// 240, 120 and 60 s and the transport steps of the study: the amounts in the cells at 1 h
/// converge, those of 120 and 60 s within 1e-5 of each other (measured 2.8e-6, where Strang
/// splitting left 3 %) and the ratio of the successive differences at least 2 (measured 2.5).
#[test]
fn driven_converges_on_generated_lobule() {
    let dir = scratch("driven_converges_on_generated_lobule");
    let mut amounts = Vec::new();
    for split in [240.0, 120.0, 60.0] {
        let name = format!("split_{split}");
        let study = variant(&testdata(LOBULE), &dir, &name, |doc| {
            doc["cells"]["split_step"] = Value::from(split);
            doc["time"]["outputs"] = serde_json::json!([0.0, 3600.0]);
        });
        let out = dir.join(&name);
        run(&study, &out);
        let summary = summary(&out);
        assert_eq!(
            numbers(&summary["fields"]["substrate"]["times"]),
            [0.0, 3600.0]
        );
        let amount = numbers(&summary["cells"]["amounts"]["A"])[1];
        eprintln!("split step {split} s: cells {amount}");
        amounts.push(amount);
    }
    let ratio = (amounts[0] - amounts[1]) / (amounts[1] - amounts[2]);
    eprintln!("amounts {amounts:?}, ratio of the differences {ratio}");
    assert!(ratio >= 2.0, "{amounts:?}: {ratio}");
    assert!(
        (amounts[1] - amounts[2]).abs() <= 1e-5 * amounts[2],
        "{amounts:?}"
    );
}

/// The study `study` (of `testdata`), the linear model without decay, conserves the substance
/// (see [`coupled_conservation`]); with adaptive steps of the fields if `adaptive`.
fn conservation(name: &str, study: &str, adaptive: bool) {
    let dir = scratch(name);
    let study = variant(&testdata(study), &dir, "cells", |doc| {
        assert_eq!(doc["cells"]["parameters"][1]["id"], "d");
        assert_eq!(doc["cells"]["parameters"][1]["value"], 0.0);
        doc["time"]["adaptive"] = Value::from(adaptive);
    });
    let out = dir.join("out");
    run(&study, &out);
    let summary = summary(&out);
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
        let term = |name: &str| b[name].as_f64().unwrap();
        let boundary: f64 = b["boundary"]
            .as_object()
            .unwrap()
            .values()
            .map(|i| {
                ["advective", "diffusive", "resupply"]
                    .iter()
                    .map(|p| i[*p].as_f64().unwrap())
                    .sum::<f64>()
            })
            .sum();
        let duration = times[k] - times[k - 1];
        // The balance of the field closes with the exchange.
        let residual = term("storage_rate")
            - (term("source") + boundary + term("exchange") + term("positivity")
                - term("advection_defect"));
        let scale = term("storage_rate")
            .abs()
            .max(boundary.abs())
            .max(term("exchange").abs());
        assert!(
            residual.abs() <= 1e-8 * scale,
            "output {k}: {residual:e} of {scale:e}: {b}"
        );
        assert!(term("exchange") < 0.0, "the cells take up: {b}");
        let resupply = b["boundary"]["portal_wall"]["resupply"].as_f64().unwrap();
        assert!(resupply > 0.0, "{b}");
        // The exchange is what the cells took.
        let taken = exchanged[k] - exchanged[k - 1];
        assert!(
            (term("exchange") * duration - taken).abs() <= 1e-10 * taken.abs(),
            "{} against {taken}",
            term("exchange") * duration
        );
        // The blood and the cells: changed by the flows through the walls only.
        moved += boundary * duration;
        let total = mass[k] + cells[k];
        let expected = mass[0] + cells[0] + moved;
        let error = (total - expected).abs() / total.abs();
        eprintln!(
            "t = {} s: blood {} cells {} error {error:e}",
            times[k], mass[k], cells[k]
        );
        assert!(
            error <= 1e-8,
            "output {k}: {total} against {expected}: {error:e}"
        );
        assert!(cells[k] > cells[k - 1]);
        assert!((cells[k] + exchanged[k]).abs() <= 1e-10 * cells[k]);
    }
    // The counts of the cells, and every phase.
    assert!(summary["cells"]["count"].as_u64().unwrap() > 100);
    assert!(summary["cells"]["steps"].as_u64().unwrap() > 0);
    // The time in the cells: the largest of a process at least the mean.
    let seconds = &summary["cells"]["seconds"];
    let (mean, max) = (
        seconds["mean"].as_f64().unwrap(),
        seconds["max"].as_f64().unwrap(),
    );
    assert!(mean > 0.0 && max >= mean, "{seconds}");
    // The step attempts of a process: on one process, all of them in each step.
    let attempts = &summary["cells"]["attempts"];
    let total = summary["cells"]["steps"].as_u64().unwrap()
        + summary["cells"]["rejected"].as_u64().unwrap();
    assert_eq!(
        attempts["mean"].as_f64().unwrap(),
        total as f64,
        "{attempts}"
    );
    assert_eq!(
        attempts["max"].as_f64().unwrap(),
        total as f64,
        "{attempts}"
    );
    for phase in [
        "setup",
        "pressure",
        "transport",
        "exchange",
        "cells",
        "output",
    ] {
        assert!(summary["phases"][phase].as_f64().unwrap() > 0.0, "{phase}");
    }
}
