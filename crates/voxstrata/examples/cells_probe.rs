//! The cells of a model alone along prescribed paths of the blood (`cells::probe`), natively: the
//! reference of the agreement test of the kernel path of the browser build (`wasm/host`, built
//! by `scripts/wasm/build.sh`).
//!
//! Usage: `cells_probe <probe.json> <model.xml>`: the probe (a `cells::probe::Probe`) and the
//! SBML of its cell model, compiled with the linked species driven. Writes the cells after each
//! advance (a JSON array of `cells::probe::ProbeAdvance`) to stdout; an error to stderr, with
//! the status 1. One process, on the threads of `VOXSTRATA_THREADS`, else the default of
//! `voxstrata run`.

use std::process::ExitCode;

use ceed::{Ceed, DEFAULT_RESOURCE};
use cells::CellModel;
use cells::probe::{self, Probe};
use petsc::Petsc;
use simulation::{THREADS_ENV, Threads};

fn main() -> ExitCode {
    match run() {
        Ok(json) => {
            println!("{json}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<String, Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [probe, model] = args.as_slice() else {
        return Err("usage: cells_probe <probe.json> <model.xml>".into());
    };
    let probe: Probe = serde_json::from_str(&std::fs::read_to_string(probe)?)?;
    let sbml = std::fs::read_to_string(model)?;
    let petsc = Petsc::init(&[])?;
    let comm = petsc.comm();
    let ceed = Ceed::new(DEFAULT_RESOURCE)?;
    let threads = Threads::from_options(None, std::env::var(THREADS_ENV).ok().as_deref(), &comm)?;
    let model = CellModel::new(&comm, &probe.cells, &sbml)?;
    let advances = probe::run(&comm, &ceed, &threads.parallel, &probe, &model)?;
    Ok(serde_json::to_string(&advances)?)
}
