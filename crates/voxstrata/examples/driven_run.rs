//! `voxstrata run` with other limits of the driven coupling (`simulation::set_driven_limits`): for
//! the benchmarks of the pass budget (`scripts/bench/split_step.sh`), never a setting of a study.
//!
//! `--pass-counters <file>` writes solver work per driven pass as JSON at the end.
//!
//! Usage: `driven_run [--max-passes N] [--safe-passes N] [--accept-tol X]
//! [--pass-counters <file>] <study> --out <dir> [--no-vtu] [--no-zarr]
//! [-- <petsc options>]`: the same study run and outputs as `voxstrata run`, with the limits
//! given (the constants of the library for those not given). `--max-passes`
//! at least `--safe-passes` is the converged budget: passes until the fixed point, up to that
//! many. Exit code 0 on success, else 1 with the error on stderr.

#[path = "../src/run.rs"]
pub mod run;

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use petsc::Petsc;
use simulation::{DrivenLimits, set_driven_limits};

fn main() -> ExitCode {
    let started = Instant::now();
    let Parsed {
        limits,
        study,
        out,
        counters,
        outputs,
        options,
    } = match parse(std::env::args().skip(1).collect()) {
        Ok(parsed) => parsed,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    set_driven_limits(Some(limits));
    let options: Vec<&str> = options.iter().map(String::as_str).collect();
    let petsc = match Petsc::init(&options) {
        Ok(petsc) => petsc,
        Err(e) => {
            eprintln!("error: cannot initialize PETSc: {e}");
            return ExitCode::FAILURE;
        }
    };
    if petsc.comm().size() > 1 {
        petsc.abort_world_on_panic(1);
    }
    match run::run_with_outputs(
        &petsc,
        &study,
        &out,
        None,
        started,
        counters.as_deref(),
        &outputs,
    ) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!(
                "[rank {}] error: {}",
                petsc.comm().rank(),
                simulation::causes(&e)
            );
            if petsc.comm().size() > 1 && e.downcast_ref::<simulation::OnEveryProcess>().is_none() {
                petsc.abort_world(1);
            }
            ExitCode::FAILURE
        }
    }
}

struct Parsed {
    limits: DrivenLimits,
    study: PathBuf,
    out: PathBuf,
    counters: Option<PathBuf>,
    outputs: run::OutputOptions,
    options: Vec<String>,
}

fn parse(args: Vec<String>) -> Result<Parsed, String> {
    let usage = "usage: driven_run [--max-passes N] [--safe-passes N] [--accept-tol X] \
                 <study> --out <dir> [--no-vtu] [--no-zarr] [-- <petsc options>]";
    let mut outputs = run::OutputOptions::default();
    let mut limits = DrivenLimits::default();
    let (mut study, mut out, mut counters) = (None, None, None);
    let mut args = args.into_iter();
    let mut options = Vec::new();
    while let Some(arg) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("{arg} needs a value; {usage}"))
        };
        match arg.as_str() {
            "--max-passes" => limits.max_passes = number(&value()?)?,
            "--safe-passes" => limits.safe_passes = number(&value()?)?,
            "--accept-tol" => limits.accept_tol = number(&value()?)?,
            "--no-vtu" => outputs.no_vtu = true,
            "--no-zarr" => outputs.no_zarr = true,
            "--out" => out = Some(PathBuf::from(value()?)),
            "--pass-counters" => counters = Some(PathBuf::from(value()?)),
            "--" => {
                options.extend(args.by_ref());
            }
            _ if study.is_none() && !arg.starts_with('-') => study = Some(PathBuf::from(arg)),
            _ => return Err(format!("unexpected argument {arg}; {usage}")),
        }
    }
    if limits.max_passes == 0 || limits.safe_passes == 0 || limits.accept_tol <= 0.0 {
        return Err(format!("limits must be positive: {limits:?}"));
    }
    match (study, out) {
        (Some(study), Some(out)) => Ok(Parsed {
            limits,
            study,
            out,
            counters,
            outputs,
            options,
        }),
        _ => Err(usage.to_string()),
    }
}

/// A number of an argument.
fn number<T: std::str::FromStr>(text: &str) -> Result<T, String> {
    text.parse().map_err(|_| format!("not a number: {text}"))
}
