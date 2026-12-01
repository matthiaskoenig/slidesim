//! `slidesim run` with other limits of the driven coupling (`simulation::set_driven_limits`): for
//! the benchmarks of the pass budget (`scripts/bench/split_step.sh`), never a setting of a study.
//!
//! Also for the measurements of the solver (`scripts/bench/transport.sh`): `--pass-counters
//! <file>` writes the work of the solvers of the fields per pass of the driven coupling
//! (`simulation::PassCounters`, `null` for a study without cells) as JSON to `<file>` at the end.
//!
//! Usage: `driven_run [--max-passes N] [--safe-passes N] [--accept-tol X] [--pass-counters
//! <file>] <study> --out <dir> [-- <petsc options>]`: the study run as `slidesim run` runs it
//! (the same outputs), with the limits given (the constants of the library for those not given).
//! `--max-passes` at least `--safe-passes` is the converged budget: passes until the fixed point,
//! up to that many. Exit code 0 on success, else 1 with the error on stderr.

#[path = "../src/run.rs"]
mod run;

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use petsc::Petsc;
use simulation::{DrivenLimits, set_driven_limits};

fn main() -> ExitCode {
    let started = Instant::now();
    let (limits, study, out, counters, options) = match parse(std::env::args().skip(1).collect()) {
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
    // The threads of SLIDESIM_THREADS, else the default.
    match run::run(&petsc, &study, &out, None, started, counters.as_deref()) {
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

/// The parsed arguments: the limits, the study, the output directory, the file of the pass
/// counters and the PETSc options.
type Parsed = (DrivenLimits, PathBuf, PathBuf, Option<PathBuf>, Vec<String>);

/// The limits, the study, the output directory, the file of the pass counters and the PETSc
/// options of the arguments.
fn parse(args: Vec<String>) -> Result<Parsed, String> {
    let usage = "usage: driven_run [--max-passes N] [--safe-passes N] [--accept-tol X] \
                 [--pass-counters <file>] <study> --out <dir> [-- <petsc options>]";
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
        (Some(study), Some(out)) => Ok((limits, study, out, counters, options)),
        _ => Err(usage.to_string()),
    }
}

/// A number of an argument.
fn number<T: std::str::FromStr>(text: &str) -> Result<T, String> {
    text.parse().map_err(|_| format!("not a number: {text}"))
}
