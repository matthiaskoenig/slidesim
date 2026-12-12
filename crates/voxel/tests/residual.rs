//! The residual a failed perfusion solve reports is the true one, `|b - A x| / |b|` of its
//! iterate, not the conjugate gradient's recurrence: past the residual's convergence the two part
//! by orders of magnitude, and the solve's debug lines log both per iteration, which a logger of
//! this test binary captures.
//!
//! The GPU's tests need a CUDA device: without one they print `SKIP: no CUDA device` and pass, and
//! fail where `VOXSTRATA_REQUIRE_CUDA=1` ([`voxel::testing::cuda_or_skip`]).

use std::sync::{Mutex, MutexGuard};

use contracts::Precision;
use rayon::ThreadPoolBuilder;
use voxel::perfusion::{self, Tolerances};
use voxel::testing::cuda_or_skip;
use voxel::{Device, PerfusionProblem, VoxelError};

mod common;

use common::box_with_bead_faces;

/// The lines the solves logged at the debug level, in their order.
static LINES: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// The tests one after the other: they share the lines.
static SERIAL: Mutex<()> = Mutex::new(());

/// A logger that keeps every line in [`LINES`].
struct Capture;

impl log::Log for Capture {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= log::Level::Debug
    }

    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            let mut lines = LINES.lock().unwrap_or_else(|e| e.into_inner());
            lines.push(record.args().to_string());
        }
    }

    fn flush(&self) {}
}

/// Installs [`Capture`] (once per process), empties [`LINES`] and holds the tests' turn.
fn capture() -> MutexGuard<'static, ()> {
    let turn = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if log::set_logger(&Capture).is_ok() {
        log::set_max_level(log::LevelFilter::Debug);
    }
    LINES.lock().unwrap_or_else(|e| e.into_inner()).clear();
    turn
}

/// The recurrence's and the true relative residual that the solve on `on` (`CPU` or `GPU`)
/// logged at `iteration`.
fn logged(on: &str, iteration: u32) -> (f64, f64) {
    let prefix = format!("perfusion on the {on}, iteration {iteration}: ");
    let lines = LINES.lock().unwrap_or_else(|e| e.into_inner());
    let line = (lines.iter())
        .find(|line| line.starts_with(&prefix) && line.contains("true residual"))
        .unwrap_or_else(|| panic!("no true residual logged at {prefix:?} in {lines:#?}"));
    let after = |name: &str| -> f64 {
        let text = &line[line.find(name).unwrap() + name.len()..];
        let end = text.find(',').unwrap_or(text.len());
        text[..end].trim().parse().unwrap()
    };
    (after("recurrence residual"), after("true residual"))
}

/// The solve of `problem` on `device` in `precision` to a residual of 1e-10 and an imbalance
/// of 1e-30 without the rounding floor, which no iterate reaches, on one host thread: its
/// [`VoxelError::Imbalance`], 10 iterations past the residual's convergence without the
/// imbalance falling below 0.9 times its lowest.
fn unreachable_imbalance(
    problem: &PerfusionProblem,
    device: &Device,
    precision: Precision,
) -> VoxelError {
    let tolerances = Tolerances {
        residual: 1e-10,
        imbalance: 1e-30,
        rounding: 0.0,
    };
    let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    pool.install(|| perfusion::solve_with(problem, device, precision, &tolerances))
        .unwrap_err()
}

#[test]
fn an_imbalance_failure_reports_the_true_residual_of_its_best_iterate() {
    let _turn = capture();
    let problem = box_with_bead_faces([33, 17, 9], 100.0, 1000.0, 200.0);
    let error = unreachable_imbalance(&problem, &Device::Cpu { threads: 1 }, Precision::Double);
    let VoxelError::Imbalance { best, residual, .. } = error else {
        panic!("{error}")
    };
    let (recurrence, true_residual) = logged("CPU", best);
    assert_eq!(residual, true_residual, "{error}");
    // The case tells them apart: the best iterate lies past the residual's convergence, where
    // the recurrence's residual has fallen below the true one.
    assert!(
        recurrence < 0.9 * true_residual,
        "{recurrence:e} {true_residual:e}"
    );
}

#[test]
fn a_stagnated_solve_reports_the_true_residual() {
    // A relative residual of 1e-300 is below the round-off of the double solve: the solve
    // stagnates at the end of a window of iterations, and its message gives the true residual
    // logged there.
    let _turn = capture();
    let problem = box_with_bead_faces([13, 6, 5], 50.0, 900.0, 500.0);
    let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let device = Device::Cpu { threads: 1 };
    let error = pool
        .install(|| perfusion::solve(&problem, &device, Precision::Double, 1e-300))
        .unwrap_err();
    let message = error.to_string();
    assert!(message.contains("stagnated at iteration "), "{message}");
    let iteration: u32 = number(&message, "stagnated at iteration ") as u32;
    let (_, true_residual) = logged("CPU", iteration);
    assert_eq!(
        number(&message, "relative residual "),
        true_residual,
        "{message}"
    );
}

#[test]
fn an_imbalance_failure_on_the_gpu_reports_the_true_residual() {
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let gpu = Device::Cuda(dev);
    let problem = box_with_bead_faces([33, 17, 9], 100.0, 1000.0, 200.0);
    for precision in [Precision::Double, Precision::Single] {
        let _turn = capture();
        let error = unreachable_imbalance(&problem, &gpu, precision);
        let VoxelError::Imbalance { best, residual, .. } = error else {
            panic!("{precision:?}: {error}")
        };
        let (recurrence, true_residual) = logged("GPU", best);
        assert_eq!(
            residual, true_residual,
            "{precision:?}: recurrence {recurrence:e}: {error}"
        );
    }
}

/// The number after `name` in `message`, up to the next comma, colon or space.
fn number(message: &str, name: &str) -> f64 {
    let start = message
        .find(name)
        .unwrap_or_else(|| panic!("no {name:?}: {message}"));
    let text = &message[start + name.len()..];
    let end = text.find([',', ':', ' ']).unwrap_or(text.len());
    (text[..end].parse()).unwrap_or_else(|e| panic!("{name:?} {:?}: {e}", &text[..end]))
}
