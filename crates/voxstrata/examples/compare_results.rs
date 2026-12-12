//! Compare complete native result stores at every saved time and spatial index.
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Result, ensure};
use clap::Parser;
use serde_json::{Value, json};
use simulation::read_result;

#[derive(Parser)]
struct Args {
    baseline: PathBuf,
    candidate: PathBuf,
    #[arg(long, default_value_t = 1e-5)]
    rtol: f64,
    #[arg(long, default_value_t = 1e-9)]
    atol: f64,
}

// A relative error for a zero reference norm is undefined unless the error is zero.
fn relative(error: f64, norm: f64) -> Option<f64> {
    if norm > 0.0 {
        Some(error / norm)
    } else {
        (error == 0.0).then_some(0.0)
    }
}

fn compare(args: &Args) -> Result<Value> {
    ensure!(
        [args.rtol, args.atol]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0),
        "tolerances must be finite and nonnegative"
    );
    let a = read_result(&args.baseline)?;
    let b = read_result(&args.candidate)?;
    ensure!(
        a.meta.complete && b.meta.complete,
        "incomplete result store"
    );
    ensure!(a.mesh == b.mesh, "meshes or tags differ");
    ensure!(
        a.time == b.time && a.time == a.meta.times && b.time == b.meta.times,
        "output times differ"
    );
    ensure!(
        a.cell_elements == b.cell_elements,
        "cell element IDs differ"
    );
    ensure!(
        a.meta.fields == b.meta.fields && a.meta.cell_values == b.meta.cell_values,
        "field or cell IDs differ"
    );
    ensure!(a.vessels == b.vessels, "vessel geometry differs");
    let (flow_a, flow_b) = match (a.flow, b.flow) {
        (None, None) => (Vec::new(), Vec::new()),
        (Some(a), Some(b)) => (
            vec![
                ("pressure".to_owned(), a.pressure),
                ("velocity".to_owned(), a.velocity),
            ],
            vec![
                ("pressure".to_owned(), b.pressure),
                ("velocity".to_owned(), b.velocity),
            ],
        ),
        _ => anyhow::bail!("flow is present in one result only"),
    };
    let mut arrays = serde_json::Map::new();
    let mut passed = true;
    for (group, baseline, candidate) in [
        ("fields", a.fields, b.fields),
        ("cells", a.cells, b.cells),
        ("flow", flow_a, flow_b),
    ] {
        ensure!(
            baseline.len() == candidate.len(),
            "{group} array count differs"
        );
        for ((id, reference), (other_id, actual)) in baseline.into_iter().zip(candidate) {
            ensure!(
                id == other_id && reference.len() == actual.len(),
                "{group}/{id} shape or ID differs"
            );
            let mut max_abs = 0_f64;
            let mut scale = 0_f64;
            let mut norm = 0_f64;
            let mut error_norm = 0_f64;
            for (&x, y) in reference.iter().zip(actual) {
                ensure!(
                    x.is_finite() && y.is_finite(),
                    "nonfinite value in {group}/{id}"
                );
                let error = (x - y).abs();
                max_abs = max_abs.max(error);
                scale = scale.max(x.abs());
                norm = norm.hypot(x);
                error_norm = error_norm.hypot(error);
            }
            let tolerance = args.atol + args.rtol * scale;
            let within = max_abs <= tolerance;
            passed &= within;
            arrays.insert(format!("{group}/{id}"), json!({
                "count": reference.len(), "reference_linf": scale, "max_abs": max_abs,
                "scaled_linf": relative(max_abs, scale), "relative_l2": relative(error_norm, norm),
                "tolerance": tolerance, "passed": within
            }));
        }
    }
    Ok(json!({"passed": passed, "rtol": args.rtol, "atol": args.atol, "arrays": arrays}))
}

fn main() -> ExitCode {
    let report = compare(&Args::parse())
        .unwrap_or_else(|e| json!({"passed": false, "error": format!("{e:#}")}));
    println!("{report}");
    if report["passed"] == true {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
