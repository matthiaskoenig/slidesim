//! The device memory of the engine's solves: what a solve needs, computed from the grid's dims
//! and counts before anything is allocated, and the buffers that count what they hold.
//!
//! The perfusion solve keeps on the device, per voxel of the grid:
//!
//! - the conjugate gradient's six vectors (`x`, `r`, `z`, `p`, `A p` and the right-hand side `b`)
//!   in double: 48 bytes;
//! - the operator's diagonal and three faces in double, 32 bytes: the outer conjugate gradient's
//!   matrix-vector product is that of the double precision problem, for it to reach the
//!   tolerance (1e-10) in single precision too; the finest level of the V-cycle reads them as
//!   its coefficients in either precision;
//! - the finest level's iterate and right-hand side in the precision's `REAL`: 8 bytes in single,
//!   16 in double;
//! - each coarser level ([`level_dims`], no padding) its diagonal, faces, iterate and right-hand
//!   side in `REAL`: 24 or 48 bytes per cell, the coarse levels together about 1/7 of the grid's
//!   cells.
//!
//! So about 91.5 bytes per voxel in single and 103 in double; and the wells' voxels and the free
//! voxels beside the beads' faces (an index and a value each), and the dot product's partial
//! sums. The trees' nodes stay on the host.

use contracts::Precision;
use cudarc::driver::{CudaSlice, DeviceRepr, ValidAsZeroBits};

use super::{CudaDevice, DOT_BLOCKS, cuda_error};
use crate::perfusion::balance::BeadFaces;
use crate::perfusion::multigrid::level_dims;
use crate::{PerfusionProblem, VoxelError};

/// The granularity a buffer is counted in: 2 MiB, the GPU's large page, by which the driver
/// rounds a large allocation. Counting each buffer so bounds what the driver takes from the free
/// memory for the solve: on an RTX 4090 (CUDA 12, the stream-ordered pool cudarc allocates from)
/// it took 2.58e9 bytes for the 2.57e9 of the buffers of a solve of 25 million voxels (estimate
/// 2.65e9), and 32 MiB ([`POOL_MINIMUM`]) for the 18 to 21 MB of a solve of 200 000.
pub const GRANULE: u64 = 2 << 20;

/// The least the driver's stream-ordered pool takes from the free memory for a solve, however
/// small: 32 MiB.
pub const POOL_MINIMUM: u64 = 32 << 20;

/// The bytes of each buffer of a perfusion solve of a grid of `dims` voxels whose wells reach
/// at most `well_voxels` voxels (the sum of the wells' voxels, each voxel counted per well) and
/// whose beads' faces have `bead_voxels` free voxels beside them, in `precision`, in the order
/// the solve allocates them; saturating at `u64::MAX`.
pub(crate) fn perfusion_buffers(
    dims: [usize; 3],
    well_voxels: usize,
    bead_voxels: usize,
    precision: Precision,
) -> Vec<u64> {
    let real: u64 = match precision {
        Precision::Single => 4,
        Precision::Double => 8,
    };
    let levels = level_dims(dims);
    let cells = |d: [usize; 3]| (d.iter()).fold(1u64, |n, &a| n.saturating_mul(a as u64));
    let voxels = cells(levels[0]);
    // The conjugate gradient's six vectors, then the operator's diagonal and three faces, in
    // double.
    let mut buffers = vec![voxels.saturating_mul(8); 10];
    // Every level's iterate and right-hand side, the finest included.
    for &level in &levels {
        buffers.extend([cells(level).saturating_mul(real); 2]);
    }
    // Every coarse level's diagonal and three faces.
    for &level in &levels[1..] {
        buffers.extend([cells(level).saturating_mul(real); 4]);
    }
    // The wells' voxels and the bead faces' voxels: an index and a value each.
    for m in [well_voxels, bead_voxels] {
        if m > 0 {
            let m = m as u64;
            buffers.extend([m.saturating_mul(4), m.saturating_mul(8)]);
        }
    }
    buffers.extend([8 * u64::from(DOT_BLOCKS), 8]);
    buffers
}

/// The device memory in bytes a perfusion solve of a grid of `dims` voxels needs in
/// `precision`, its wells reaching at most `well_voxels` voxels (the sum over the wells of
/// their voxels) and its beads' faces `bead_voxels` free voxels: each of its buffers rounded up
/// to the [`GRANULE`], at least the [`POOL_MINIMUM`], saturating at `u64::MAX`. From the dims
/// and the counts alone, so a grid too large for the device is refused before any array of it
/// exists on the device.
pub fn perfusion_bytes(
    dims: [usize; 3],
    well_voxels: usize,
    bead_voxels: usize,
    precision: Precision,
) -> u64 {
    (perfusion_buffers(dims, well_voxels, bead_voxels, precision).into_iter())
        .map(|bytes| bytes.checked_next_multiple_of(GRANULE).unwrap_or(u64::MAX))
        .fold(0u64, u64::saturating_add)
        .max(POOL_MINIMUM)
}

/// [`perfusion_bytes`] of the solve of `problem` in `precision`, its counts from the problem.
///
/// Errors: [`VoxelError::Capacity`] for a grid with beads of more voxels than a 32-bit index
/// holds, which no solve takes.
pub fn perfusion_bytes_of(
    problem: &PerfusionProblem,
    precision: Precision,
) -> Result<u64, VoxelError> {
    let wells = problem.wells.iter().map(|w| w.voxels.len()).sum();
    let beads = BeadFaces::new(problem)?.voxels.len();
    Ok(perfusion_bytes(problem.grid.dims, wells, beads, precision))
}

/// A buffer on a device, counted in its [`CudaDevice::live_bytes`] while it lives.
pub(crate) struct Buffer<T> {
    /// The device memory.
    pub(crate) slice: CudaSlice<T>,
    /// The bytes counted.
    bytes: u64,
    /// The device.
    device: CudaDevice,
}

impl<T> Drop for Buffer<T> {
    fn drop(&mut self) {
        self.device.release(self.bytes);
    }
}

impl<T: DeviceRepr + ValidAsZeroBits> Buffer<T> {
    /// A buffer of `len` zeros on `device`.
    ///
    /// Errors: [`VoxelError::Cuda`] where the allocation fails.
    pub(crate) fn zeros(device: &CudaDevice, len: usize) -> Result<Buffer<T>, VoxelError> {
        let slice = (device.stream().alloc_zeros::<T>(len.max(1)))
            .map_err(|e| cuda_error(&format!("cannot allocate {len} values"), e))?;
        let bytes = (len.max(1) * std::mem::size_of::<T>()) as u64;
        device.hold(bytes);
        Ok(Buffer {
            slice,
            bytes,
            device: device.clone(),
        })
    }

    /// Sets every value to 0.
    ///
    /// Errors: [`VoxelError::Cuda`] where the driver fails.
    pub(crate) fn zero(&mut self) -> Result<(), VoxelError> {
        (self.device.stream().memset_zeros(&mut self.slice)).map_err(|e| cuda_error("memset", e))
    }
}
