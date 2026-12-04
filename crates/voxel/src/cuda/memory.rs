//! The device memory of the engine's solves: what a solve needs, computed from the grid's dims
//! and counts before anything is allocated, and the buffers that count what they hold.
//!
//! The perfusion solve keeps on the device, per cell of the multigrid's padded grid
//! ([`crate::perfusion::multigrid::level_dims`]):
//!
//! - the conjugate gradient's six vectors (`x`, `r`, `z`, `p`, `A p` and the right-hand side `b`)
//!   in double: 48 bytes;
//! - each level of the V-cycle in the precision's `REAL`: the diagonal, the three faces, the
//!   iterate and the right-hand side, 24 bytes in single and 48 in double on the finest level,
//!   and 1/8 of that on each coarser one;
//! - in single precision the operator's diagonal and faces in double, 32 bytes: the outer
//!   conjugate gradient's matrix-vector product must be that of the double precision problem
//!   for it to reach the tolerance (1e-10) with the pressures of the CPU to 1e-8. In double the
//!   operator reads the finest level's.
//!
//! So about 107 bytes per cell in single and 103 in double, the padding of the grid to the
//! multigrid's levels included; and the wells' voxels (an index and a value each) and the dot
//! product's partial sums. The trees' nodes stay on the host.

use cudarc::driver::{CudaSlice, DeviceRepr, ValidAsZeroBits};

use super::{CudaDevice, cuda_error};
use crate::perfusion::multigrid::level_dims;
use crate::{Precision, VoxelError};

/// The granularity of the driver's allocations that a buffer is counted in: 2 MiB, the large
/// page of the GPU's memory. Counting each buffer so bounds what the driver takes for it.
pub const GRANULE: u64 = 2 << 20;

/// The partial sums of the dot product's first pass: as many as its blocks (`DOT_BLOCKS` of
/// `kernels/vector.cu`).
pub(crate) const DOT_BLOCKS: usize = 1024;

/// The bytes of each buffer of a perfusion solve of a grid of `dims` voxels whose wells reach
/// at most `well_voxels` voxels (the sum of the wells' voxels, each voxel counted per well), in
/// `precision`, in the order the solve allocates them.
pub(crate) fn perfusion_buffers(
    dims: [usize; 3],
    well_voxels: usize,
    precision: Precision,
) -> Vec<u64> {
    let real: u64 = match precision {
        Precision::Single => 4,
        Precision::Double => 8,
    };
    let levels = level_dims(dims);
    let cells = |d: [usize; 3]| d.iter().map(|&n| n as u64).product::<u64>();
    let finest = cells(levels[0]);
    let mut buffers = vec![8 * finest; 6];
    for &level in &levels {
        buffers.extend([real * cells(level); 6]);
    }
    if precision == Precision::Single {
        buffers.extend([8 * finest; 4]);
    }
    if well_voxels > 0 {
        buffers.extend([4 * well_voxels as u64, 8 * well_voxels as u64]);
    }
    buffers.extend([8 * DOT_BLOCKS as u64, 8]);
    buffers
}

/// The device memory in bytes a perfusion solve of a grid of `dims` voxels needs in
/// `precision`, its wells reaching at most `well_voxels` voxels (the sum over the wells of
/// their voxels): each of its buffers rounded up to the [`GRANULE`]. From the dims and the count
/// alone, so a grid too large for the device is refused before any array of it exists.
pub fn perfusion_bytes(dims: [usize; 3], well_voxels: usize, precision: Precision) -> u64 {
    (perfusion_buffers(dims, well_voxels, precision).into_iter())
        .map(|bytes| bytes.next_multiple_of(GRANULE))
        .sum()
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
