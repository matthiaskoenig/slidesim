//! Exclusive scans of 32-bit and 64-bit counts in place on a CUDA device ([`Scan`],
//! `kernels/scan.cuh`): the offsets of compressed rows from their counts, for the transport's plan
//! and the compact table of the wells' links ([`super::wells::CompactLinks`]).

use cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};

use super::memory::Buffer;
use super::{CudaDevice, Module, cuda_error, linear};
use crate::VoxelError;

/// The source of the scans' kernels, put after `common.cuh` (and before what uses them) in the
/// sources that scan.
pub(crate) const SCAN: &str = include_str!("../../kernels/scan.cuh");

/// The threads of a block of a scan (`scan.cuh`'s `SCAN_THREADS`).
pub(crate) const SCAN_THREADS: u32 = 256;

/// The values of a thread of a scan's tile.
pub(crate) const SCAN_ITEMS: u64 = 8;

/// The NVRTC option of a source that holds [`SCAN`].
pub(crate) fn scan_items() -> String {
    format!("-DSCAN_ITEMS={SCAN_ITEMS}")
}

/// The kernels of the scans of a module whose source holds [`SCAN`].
pub(crate) struct Scan {
    /// `scan_tiles`.
    tiles: CudaFunction,
    /// `scan_add`.
    add: CudaFunction,
    /// `scan_tiles_wide`.
    tiles_wide: CudaFunction,
    /// `scan_add_wide`.
    add_wide: CudaFunction,
}

impl Scan {
    /// The scans' kernels of `module`.
    ///
    /// Errors: [`VoxelError::Cuda`] where the module has none.
    pub(crate) fn of(module: &Module) -> Result<Scan, VoxelError> {
        Ok(Scan {
            tiles: module.function("scan_tiles")?,
            add: module.function("scan_add")?,
            tiles_wide: module.function("scan_tiles_wide")?,
            add_wide: module.function("scan_add_wide")?,
        })
    }

    /// The exclusive scan of the `n` 32-bit counts at the device address `data` on `device`'s
    /// stream, in place: per tile, then the tiles' totals scanned the same way and added.
    ///
    /// Errors: [`VoxelError::Cuda`] where an allocation or a launch fails.
    pub(crate) fn run(&self, device: &CudaDevice, data: u64, n: u64) -> Result<(), VoxelError> {
        self.scan::<u32>(device, data, n, (&self.tiles, &self.add))
    }

    /// The exclusive scan of the `n` 64-bit counts at the device address `data` on `device`'s
    /// stream, in place, as [`Scan::run`]'s.
    ///
    /// Errors: [`VoxelError::Cuda`] where an allocation or a launch fails.
    pub(crate) fn run_wide(
        &self,
        device: &CudaDevice,
        data: u64,
        n: u64,
    ) -> Result<(), VoxelError> {
        self.scan::<u64>(device, data, n, (&self.tiles_wide, &self.add_wide))
    }

    /// The exclusive scan of the `n` counts of the type `T` at the device address `data` with
    /// the kernels `(tiles, add)` of that type.
    fn scan<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
        &self,
        device: &CudaDevice,
        data: u64,
        n: u64,
        (tiles_kernel, add_kernel): (&CudaFunction, &CudaFunction),
    ) -> Result<(), VoxelError> {
        if n == 0 {
            return Ok(());
        }
        let stream = device.stream();
        let tile = u64::from(SCAN_THREADS) * SCAN_ITEMS;
        let tiles = n.div_ceil(tile);
        let sums = Buffer::<T>::zeros(device, tiles as usize)?;
        // The context does not track the streams' events (`CudaDevice::open`): the address alone.
        let s = cudarc::driver::DevicePtr::device_ptr(&sums.slice, stream).0;
        let cfg = LaunchConfig {
            grid_dim: (tiles as u32, 1, 1),
            block_dim: (SCAN_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut tiles_launch = stream.launch_builder(tiles_kernel);
        tiles_launch.arg(&data).arg(&n).arg(&s);
        // SAFETY: `data` holds `n` counts and `sums` a total per tile of them.
        unsafe { tiles_launch.launch(cfg) }.map_err(|e| cuda_error("the kernel scan_tiles", e))?;
        if tiles > 1 {
            self.scan::<T>(device, s, tiles, (tiles_kernel, add_kernel))?;
            let mut add = stream.launch_builder(add_kernel);
            add.arg(&data).arg(&n).arg(&s);
            // SAFETY: as above; `sums` now holds the tiles' scanned totals.
            unsafe { add.launch(linear(n as usize, SCAN_THREADS)) }
                .map_err(|e| cuda_error("the kernel scan_add", e))?;
        }
        Ok(())
    }
}
