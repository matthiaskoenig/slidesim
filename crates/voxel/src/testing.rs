//! Helpers of the engine's tests that need a CUDA device.

use contracts::Precision;

use crate::cuda::memory::Buffer;
use crate::perfusion::{PerfusionSolution, Tolerances, cpu, cuda};
use crate::transport::device_plan::address;
use crate::transport::plan::NONE;
use crate::transport::pyramid::Pyramid;
use crate::{CudaDevice, PerfusionProblem, VoxelError};

/// Gives the driver back the device memory `device`'s pool holds beyond its buffers, as a run's
/// parts do before they allocate ([`CudaDevice::free_memory`] then counts it).
///
/// Errors: [`VoxelError::Cuda`] where the stream's work or the driver failed.
pub fn trim_pool(device: &CudaDevice) -> Result<(), VoxelError> {
    device.release_memory()
}

/// Makes every later snapshot of an observation taking the curves on a CUDA device fail with a
/// [`VoxelError::Cuda`], in this process: a run fails in its observation at its first stop, after
/// it has created its store.
pub fn fail_device_snapshots() {
    crate::observe::gpu::FAIL_SNAPSHOTS.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// The environment variable which, set to `1`, makes a test that needs a CUDA device fail where
/// none opens instead of skipping: set on the machines with a GPU (hu-gpu).
pub const REQUIRE_CUDA_ENV: &str = "SLIDESIM_REQUIRE_CUDA";

/// The CUDA device 0 for a test, or `None` after printing `SKIP: no CUDA device` (and why) where
/// none opens: a test starts with `let Some(dev) = cuda_or_skip() else { return };`.
///
/// Panics where no device opens and [`REQUIRE_CUDA_ENV`] is `1`.
pub fn cuda_or_skip() -> Option<CudaDevice> {
    match CudaDevice::open(0) {
        Ok(device) => Some(device),
        Err(e) => {
            if std::env::var(REQUIRE_CUDA_ENV).is_ok_and(|v| v == "1") {
                panic!("{REQUIRE_CUDA_ENV}=1 and no CUDA device opens: {e}");
            }
            eprintln!("SKIP: no CUDA device ({e})");
            None
        }
    }
}

/// The levels from `first` on of an image of the levels `levels` (finest first, each the one
/// before halved rounding up) whose level 0 is `values` with the weights `weights` (a value and a
/// finite weight >= 0 per voxel of level 0), made on `device` by the kernels of a CUDA transport's
/// output ([`crate::transport::Transport::field_levels`]) in single precision: a voxel of a NaN
/// value is no cell, or where `nan_cells` a cell whose value is a NaN of other bits than
/// `f32::NAN`'s (a state that diverged), the others are cells whose tissue fraction is their
/// weight, of a porosity 1. They are the bits of [`crate::store::multiscale::coarse_levels`] (and
/// level 0 of `values`, its NaN `f32::NAN`).
///
/// Errors: [`VoxelError::Cuda`] where NVRTC or the driver fail.
pub fn device_pyramid(
    device: &CudaDevice,
    levels: &[[usize; 3]],
    values: &[f32],
    weights: &[f32],
    first: usize,
    nan_cells: bool,
) -> Result<Vec<Vec<f32>>, VoxelError> {
    let slot: Vec<u32> = (0..values.len() as u32)
        .map(|n| match values[n as usize].is_nan() && !nan_cells {
            true => NONE,
            false => n,
        })
        .collect();
    // A NaN with its sign and a payload, which a conversion keeps.
    let diverged = f32::from_bits(0xffc0_0001);
    let cells: Vec<f32> = values
        .iter()
        .map(|&v| match (v.is_nan(), nan_cells) {
            (false, _) => v,
            (true, false) => 0.0,
            (true, true) => diverged,
        })
        .collect();
    let words: Vec<u32> = weights.iter().map(|w| w.to_bits()).collect();
    let u = Buffer::from_host(device, &cells)?;
    let word = Buffer::from_host(device, &words)?;
    let slot = Buffer::from_host(device, &slot)?;
    let stream = device.stream();
    let (u, word, slot) = (
        address(&u, stream),
        address(&word, stream),
        address(&slot, stream),
    );
    let pyramid = Pyramid::new(device, Precision::Single, levels.to_vec(), slot, word)?;
    let pending = pyramid.levels(u, 1.0, first)?;
    pending.wait()
}

/// The wall times of a perfusion solve on a CUDA device in seconds ([`perfusion_timed`]).
#[derive(Debug, Clone, Copy)]
pub struct PerfusionTimes {
    /// The system built and uploaded.
    pub setup: f64,
    /// The conjugate gradient's iterations.
    pub iterations: f64,
    /// The pressures downloaded, the solution on the host and the buffers freed.
    pub finish: f64,
}

/// The steady perfusion of `problem` on `device` in `precision` converged to `rtol`
/// ([`crate::perfusion::solve`] on CUDA, without the faces' flows), with its wall times; with
/// `from_balls` the voxels' well links found from the balls at each use, not stored.
///
/// Errors: those of [`crate::perfusion::solve`].
pub fn perfusion_timed(
    problem: &PerfusionProblem,
    device: &CudaDevice,
    precision: Precision,
    rtol: f64,
    from_balls: bool,
) -> Result<(PerfusionSolution, PerfusionTimes), VoxelError> {
    let tolerances = Tolerances::new(rtol);
    let (solution, kept, times) =
        cuda::solve_timed(problem, device, precision, &tolerances, !from_balls)?;
    drop(kept);
    device.synchronize()?;
    let times = PerfusionTimes {
        setup: times.setup,
        iterations: times.iterations,
        finish: times.finish,
    };
    Ok((solution, times))
}

/// The imbalance of the flows and the magnitudes `S` of the residual's terms, which scale the
/// rounding floor of the imbalance's tolerance ([`crate::perfusion::Tolerances`]), at the
/// pressures of `solution` of `problem` (those of its unknowns, 0 at the other voxels): as the
/// solve on the CUDA `device` checks them, in double, or with `None` as the CPU's solve does.
///
/// Errors: [`VoxelError::Capacity`] for a grid with beads of more voxels than a 32-bit index
/// holds; on a device, those of [`crate::perfusion::solve`] before its iterations.
pub fn perfusion_check(
    problem: &PerfusionProblem,
    solution: &PerfusionSolution,
    device: Option<&CudaDevice>,
) -> Result<(f64, f64), VoxelError> {
    let x = cpu::iterate_of(problem, solution);
    match device {
        Some(device) => cuda::check_at(problem, device, x),
        None => cpu::check_at(problem, &x),
    }
}
