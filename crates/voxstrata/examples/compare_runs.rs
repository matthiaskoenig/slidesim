//! Two runs of `voxstrata run` compared within a relative tolerance (`simulation::compare`): the
//! yardstick of a change which may move the numbers by rounding only
//! (`scripts/bench/bitwise_vs.sh` with `RTOL`).
//!
//! Usage: `compare_runs <run_a> <run_b> [--rtol R]`. Each run is an output directory of
//! `voxstrata run` (its `result.zarr` and `summary.json`, those it has) or one part of it (a
//! `result.zarr` store or a summary `.json` file); both sides must have the same parts. Prints
//! every deviation above 0 (`<path>: <relative deviation>`) and every mismatch (`<path>: <what>`),
//! then `largest <x>`, the largest relative deviation (0 for identical runs). Exit code 0 if no
//! deviation is above `R` (default 0) and nothing mismatches, 1 otherwise, 2 on a usage error or
//! a part which cannot be read.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use simulation::compare::{Deviation, compare_results, compare_summaries};
use simulation::read_result;

fn main() -> ExitCode {
    match run(std::env::args().skip(1).collect()) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(2)
        }
    }
}

/// Compares the runs of the arguments `args`: whether they are within the tolerance.
fn run(args: Vec<String>) -> Result<bool, String> {
    let usage = "usage: compare_runs <run_a> <run_b> [--rtol R]";
    let mut runs = Vec::new();
    let mut rtol = 0.0;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        if arg == "--rtol" {
            let value = args.next().ok_or(usage)?;
            rtol = value
                .parse::<f64>()
                .ok()
                .filter(|r| *r >= 0.0)
                .ok_or_else(|| format!("--rtol {value}: not a non-negative number"))?;
        } else {
            runs.push(PathBuf::from(arg));
        }
    }
    let [a, b] = runs.as_slice() else {
        return Err(usage.to_string());
    };
    let (parts_a, parts_b) = (Parts::of(a)?, Parts::of(b)?);
    let mut deviations = Vec::new();
    match (&parts_a.result, &parts_b.result) {
        (Some(x), Some(y)) => {
            let read = |p: &Path| read_result(p).map_err(|e| format!("{e:#}"));
            deviations.extend(compare_results(&read(x)?, &read(y)?));
        }
        (None, None) => {}
        _ => return Err(format!("a result.zarr on one side only: {a:?}, {b:?}")),
    }
    match (&parts_a.summary, &parts_b.summary) {
        (Some(x), Some(y)) => deviations.extend(compare_summaries(&json(x)?, &json(y)?)),
        (None, None) => {}
        _ => return Err(format!("a summary on one side only: {a:?}, {b:?}")),
    }
    if parts_a.result.is_none() && parts_a.summary.is_none() {
        return Err(format!("no result.zarr and no summary.json in {a:?}"));
    }
    let mut largest = 0.0f64;
    let mut mismatches = 0;
    for deviation in &deviations {
        match deviation {
            // Finite by `compare_*`; a NaN would vanish in `max`, so it counts as a mismatch.
            Deviation::Relative { path, value } if !value.is_finite() => {
                println!("{path}: {value}");
                mismatches += 1;
            }
            Deviation::Relative { path, value } => {
                println!("{path}: {value:e}");
                largest = largest.max(*value);
            }
            Deviation::Mismatch { path, what } => {
                println!("{path}: {what}");
                mismatches += 1;
            }
        }
    }
    println!("largest {largest:e}");
    Ok(mismatches == 0 && largest <= rtol)
}

/// The parts of a run to compare.
struct Parts {
    result: Option<PathBuf>,
    summary: Option<PathBuf>,
}

impl Parts {
    /// The parts of `path`: a store, a summary, or the output directory of a run.
    fn of(path: &Path) -> Result<Parts, String> {
        if path.extension().is_some_and(|e| e == "zarr") {
            return Ok(Parts {
                result: Some(path.to_path_buf()),
                summary: None,
            });
        }
        if path.extension().is_some_and(|e| e == "json") {
            return Ok(Parts {
                result: None,
                summary: Some(path.to_path_buf()),
            });
        }
        if !path.is_dir() {
            return Err(format!("{path:?} is no run directory, store or summary"));
        }
        let existing = |name: &str| Some(path.join(name)).filter(|p| p.exists());
        Ok(Parts {
            result: existing(simulation::RESULT_STORE),
            summary: existing("summary.json"),
        })
    }
}

/// The JSON of the file `path`.
fn json(path: &Path) -> Result<serde_json::Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path:?}: {e}"))?;
    serde_json::from_str(&text).map_err(|e| format!("{path:?} is not JSON: {e}"))
}
