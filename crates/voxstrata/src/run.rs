//! `voxstrata run`: a study end to end, a loop over the library `simulation`.
//!
//! By default the run writes both VTU and Zarr. Each format can be disabled independently,
//! preserving earlier files of that format. The simulation always advances through every
//! output time and writes the summary.
//!
//! Starts the threads of the process ([`Threads::from_options`]: `--threads`, else
//! `VOXSTRATA_THREADS`, else the default), loads the inputs of the study ([`Inputs::load`]: the
//! study, its scene and its cell model) and makes the [`Simulation`] (every check, the cell model
//! compiled, the mesh, the maps, the flow, the problems of the fields and the cells; its log, the
//! steps of the mesher of 3D lobules and the quality of a generated mesh in one line, printed).
//! Then process 0 removes the outputs `<out>/<field id>_<index>.vtu` and `<out>/cells_<index>.vtu`
//! of an earlier run (`pressure.vtu` and `velocity.vtu` included; other files in `<out>` stay) and
//! prints the notes
//! of the simulation ([`Simulation::notes`]: fields without a mass balance over the output
//! intervals, pressure islands of the flow), and the run writes the flow as `<out>/pressure.vtu`
//! and `<out>/velocity.vtu` ([`Simulation::write_flow`]). It steps to each output time in turn,
//! the last at `time.end` ([`Simulation::next_output`], output 0 at time 0 before any step), and
//! writes the fields and the cells there ([`Simulation::write_vtu`]:
//! `<out>/<field id>_<index>.vtu`, `<out>/cells_<index>.vtu`). Beside the VTU files it writes the
//! store `result/4`, `<out>/result.zarr`, of a 2D or a 3D mesh ([`ResultWriter`]: made before
//! the first output time, an earlier store removed whole, each output time written as it is
//! reached; `study` names the study by the file name given on the command line), and after the
//! end its run information again, with the phases of the whole run ([`ResultWriter::finish`]).
//! At the end, process 0 writes the summary ([`Simulation::summary`], see
//! [`contracts::Summary`]) as `<out>/summary.json`.

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use contracts::Study;
use petsc::Petsc;
use simulation::{Inputs, ResultWriter, Simulation, THREADS_ENV, Threads};

/// Snapshot formats omitted from this run. The summary is always written.
#[derive(Debug, Default, clap::Args)]
pub struct OutputOptions {
    /// Skip VTU files, including pressure, velocity and cells.
    #[arg(long)]
    pub no_vtu: bool,
    /// Skip the result.zarr store, including raster output.
    #[arg(long)]
    pub no_zarr: bool,
}

/// Runs the study of the file `study_path` and writes its results into the directory `out` (see
/// the module documentation) on `threads` threads (`--threads`, if given), for a process started
/// at `started`. With `pass_counters`, process 0 also writes the work of the solvers per pass of
/// the driven coupling ([`Simulation::pass_counters`], not a contract) as JSON to that file at
/// the end: for `driven_run --pass-counters`, never `voxstrata run`. Collective.
pub fn run(
    petsc: &Petsc,
    study_path: &Path,
    out: &Path,
    threads: Option<usize>,
    started: Instant,
    pass_counters: Option<&Path>,
) -> Result<()> {
    run_with_outputs(
        petsc,
        study_path,
        out,
        threads,
        started,
        pass_counters,
        &OutputOptions::default(),
    )
}

/// Runs the study with the selected snapshot formats.
pub fn run_with_outputs(
    petsc: &Petsc,
    study_path: &Path,
    out: &Path,
    threads: Option<usize>,
    started: Instant,
    pass_counters: Option<&Path>,
    options: &OutputOptions,
) -> Result<()> {
    let comm = petsc.comm();
    let env = match std::env::var(THREADS_ENV) {
        Ok(value) => Some(value),
        Err(std::env::VarError::NotPresent) => None,
        Err(std::env::VarError::NotUnicode(value)) => {
            anyhow::bail!("{THREADS_ENV}={value:?} is not a number of threads")
        }
    };
    let threads = Threads::from_options(threads, env.as_deref(), &comm)?;
    let inputs = Inputs::load(study_path)?;
    // The log of the simulation (the steps of the 3D mesher and the quality of a generated mesh,
    // on process 0) to stdout.
    let mut simulation = Simulation::new(petsc, inputs, threads, started, &mut |line| {
        println!("{line}");
    })?;
    // Refuse what the result store cannot hold before anything is written or removed.
    if !options.no_zarr {
        simulation.check_result_options()?;
    }
    // Clean the selected series before writing the first snapshot.
    if comm.rank() == 0 {
        std::fs::create_dir_all(out)
            .with_context(|| format!("cannot create the output directory {}", out.display()))?;
        remove_earlier_outputs(simulation.study(), out, options)?;
    }
    comm.barrier()?;
    if comm.rank() == 0 {
        for note in simulation.notes() {
            println!("{note}");
        }
    }
    if !options.no_vtu {
        simulation.write_flow(out)?;
    }
    let mut result = if options.no_zarr {
        None
    } else {
        Some(ResultWriter::create(out, &simulation, study_path)?)
    };
    while let Some(index) = simulation.next_output()? {
        if !options.no_vtu {
            simulation.write_vtu(out, index)?;
        }
        if let Some(result) = &mut result {
            result.write(&simulation, index)?;
        }
    }
    if let Some(result) = &mut result {
        result.finish(&simulation)?;
    }
    if comm.rank() == 0 {
        let path = out.join("summary.json");
        let text = serde_json::to_string_pretty(simulation.summary())? + "\n";
        std::fs::write(&path, text).with_context(|| format!("cannot write {}", path.display()))?;
    }
    if let Some(path) = pass_counters {
        let counters = simulation.pass_counters()?;
        if comm.rank() == 0 {
            let text = serde_json::to_string_pretty(&counters)? + "\n";
            std::fs::write(path, text)
                .with_context(|| format!("cannot write {}", path.display()))?;
        }
    }
    Ok(())
}

/// Removes earlier snapshots of each enabled format, including extra output times.
fn remove_earlier_outputs(study: &Study, out: &Path, options: &OutputOptions) -> Result<()> {
    if options.no_vtu && options.no_zarr {
        return Ok(());
    }
    let entries =
        std::fs::read_dir(out).with_context(|| format!("cannot read {}", out.display()))?;
    for entry in entries {
        let entry = entry.with_context(|| format!("cannot read {}", out.display()))?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if (!options.no_zarr && name == simulation::RESULT_STORE)
            || (!options.no_vtu
                && (name == "pressure.vtu"
                    || name == "velocity.vtu"
                    || is_output(name, "cells")
                    || study.fields.iter().any(|field| is_output(name, &field.id))))
        {
            let path = entry.path();
            if path.is_dir() {
                std::fs::remove_dir_all(&path)
            } else {
                std::fs::remove_file(&path)
            }
            .with_context(|| format!("cannot remove {}", path.display()))?;
        }
    }
    Ok(())
}

/// Whether the file name `name` is that of an output of the field `id`: `<id>_<index>.vtu`.
fn is_output(name: &str, id: &str) -> bool {
    name.strip_prefix(id)
        .and_then(|rest| rest.strip_prefix('_'))
        .and_then(|rest| rest.strip_suffix(".vtu"))
        .is_some_and(|index| !index.is_empty() && index.bytes().all(|b| b.is_ascii_digit()))
}

#[cfg(test)]
mod tests {
    use super::is_output;

    #[test]
    fn outputs_are_named_after_the_field_and_the_index() {
        assert!(is_output("oxygen_0.vtu", "oxygen"));
        assert!(is_output("oxygen_12.vtu", "oxygen"));
        assert!(is_output("o2_x_3.vtu", "o2_x"));
        for name in [
            "oxygen_.vtu",
            "oxygen_x.vtu",
            "oxygen_1.vtu.bak",
            "oxygen_1.pvd",
            "oxygen0.vtu",
            "oxygen_x_1.vtu",
            "summary.json",
        ] {
            assert!(!is_output(name, "oxygen"), "{name}");
        }
        assert!(!is_output("oxygen_1.vtu", "o2"));
    }
}
