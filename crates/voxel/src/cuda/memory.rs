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
//! So about 91.5 bytes per voxel in single and 103 in double; with wells the voxels' tissue
//! fractions (4 bytes per voxel) and the wells' balls, rows, surface sample counts and bins
//! ([`crate::Wells`], no record per link); the free voxels beside the beads' faces (an index and
//! a value each), and the dot product's partial sums. The trees' nodes stay on the host.
//!
//! The transport, the implicit sweep ([`crate::transport`]), keeps on the device
//! ([`sweep_buffers`]) a slot per cell (the voxels without one take none), in the order of its
//! wavefronts: the values at a step's start and at its end and the continuity residual in
//! `REAL`, in single precision the register in double, the slot's word and six neighbours, and the
//! signed flows and diffusive conductances of its three faces towards `+x`, `+y`, `+z` in `REAL`:
//! 72 bytes per cell in single, 100 in double. In the trees mode the well links' rows (per link its
//! index and flow, 8 bytes in single) and the wells' boxes and tasks come on top, and the nodes'
//! storages, in-flows and slots, the boundary faces, the blocks' sums and the CUDA graph of a step,
//! a kernel per wavefront ([`sweep_graph_bytes`]). Measured on an RTX 4090 in single precision,
//! set 10 trees at 200 um takes 72.1 bytes per voxel; estimated, set 10 beads at 100 um 72.5 and
//! set 1000 trees at 100 um 97.0, within the budget of [`SWEEP_BYTES_PER_VOXEL_MAX`].

use contracts::Precision;
use cudarc::driver::{CudaSlice, DeviceRepr, ValidAsZeroBits};

use super::wells::wells_buffers;
use super::{CudaDevice, DOT_BLOCKS, cuda_error, fits};
use crate::perfusion::balance::BeadFaces;
use crate::perfusion::multigrid::level_dims;
use crate::transport::PlanSizes;
use crate::{PerfusionProblem, VoxelError, WellSizes};

/// The part of a run a perfusion solve is, as [`VoxelError::Memory`] names it.
pub const PERFUSION_PART: &str = "the perfusion solve";

/// The part of a run the transport of the field `field` is, as [`VoxelError::Memory`] names it.
pub fn transport_part(field: &str) -> String {
    format!("the transport of field '{field}'")
}

/// The granularity a buffer is counted in: 2 MiB, the GPU's large page, by which the driver
/// rounds a large allocation. Counting each buffer so bounds what the driver takes from the free
/// memory for the solve: on an RTX 4090 (CUDA 12, the stream-ordered pool cudarc allocates from)
/// it took 2.58e9 bytes for the 2.57e9 of the buffers of a solve of 25 million voxels (estimate
/// 2.65e9), and 32 MiB ([`POOL_MINIMUM`]) for the 18 to 21 MB of a solve of 200 000.
pub const GRANULE: u64 = 2 << 20;

/// The least the driver's stream-ordered pool takes from the free memory for a solve, however
/// small: 32 MiB.
pub const POOL_MINIMUM: u64 = 32 << 20;

/// The bytes of each buffer of a perfusion solve of a grid of `dims` voxels whose wells' arrays
/// have the counts `wells` ([`crate::Wells::sizes`]) and whose beads' faces have `bead_voxels`
/// free voxels beside them, in `precision`, in the order the solve allocates them; saturating at
/// `u64::MAX`.
pub(crate) fn perfusion_buffers(
    dims: [usize; 3],
    wells: &WellSizes,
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
    // The wells' balls, rows, sample counts and bins, the voxels' tissue fractions their links'
    // conductances follow from, and a value per well each way.
    if wells.wells > 0 {
        buffers.extend(wells_buffers(wells));
        buffers.push(voxels.saturating_mul(4));
        buffers.extend([wells.wells.saturating_mul(8); 2]);
    }
    // The bead faces' voxels: an index and a value each.
    if bead_voxels > 0 {
        let m = bead_voxels as u64;
        buffers.extend([m.saturating_mul(4), m.saturating_mul(8)]);
    }
    buffers.extend([8 * u64::from(DOT_BLOCKS), 8]);
    buffers
}

/// The device memory in bytes a perfusion solve of a grid of `dims` voxels needs in
/// `precision`, its wells' arrays of the counts `wells` ([`crate::Wells::sizes`],
/// [`WellSizes::default`] without wells) and its beads' faces `bead_voxels` free voxels: each of
/// its buffers rounded up to the [`GRANULE`], at least the [`POOL_MINIMUM`], saturating at
/// `u64::MAX`. From the dims and the counts alone, so a grid too large for the device is refused
/// before any array of it exists on the device.
pub fn perfusion_bytes(
    dims: [usize; 3],
    wells: &WellSizes,
    bead_voxels: usize,
    precision: Precision,
) -> u64 {
    (perfusion_buffers(dims, wells, bead_voxels, precision).into_iter())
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
    let beads = BeadFaces::new(problem)?.voxels.len();
    Ok(perfusion_bytes(
        problem.grid.dims,
        &problem.wells.sizes(),
        beads,
        precision,
    ))
}

/// The device memory in bytes a graph of a transport takes per kernel, an upper bound with some
/// 18 % to spare: measured on an RTX 4090 (driver 580, CUDA 13) as the free memory the capture,
/// the instantiation and the upload of a graph took, 6912 bytes per kernel between graphs of
/// 2427 and 4854 kernels, and some 6.8 KB per kernel for a graph of 655000; the spare is for a
/// driver which takes more.
pub const GRAPH_NODE_BYTES: u64 = 8 << 10;

/// The most device memory the implicit sweep may take per voxel in single precision, in bytes:
/// the transport's budget of plan 1.
pub const SWEEP_BYTES_PER_VOXEL_MAX: u64 = 100;

/// The bytes of each buffer of the implicit sweep ([`crate::transport`]'s CUDA sweep) of a plan of
/// `sizes` in `precision`, in the order the sweep allocates them (each at least one value),
/// saturating at `u64::MAX`.
///
/// Per cell (a slot: the empty voxels have none) the values at a step's start and at its end in
/// `REAL`, the register in double (single precision alone), the continuity residual in `REAL`,
/// its word, its six neighbours and the signed flows and diffusive conductances of its three
/// faces towards `+x`, `+y`, `+z` in `REAL`: 72 bytes per cell in single, 100 in double. In the
/// trees mode per well link its index and flow in `REAL` (8 bytes in single), the start of each
/// cell's and each row of the wells' boxes' well links, per well its box's rows, the wells of each
/// node, and per task of the nodes' balls (a 32nd of the rows and one per well) its description
/// and its two sums and per well a node's counter. Per node its storage, its in-flows (room for
/// every edge and boundary), its slot and its value gathered; per boundary face its cell, boundary,
/// flow, diffusive conductance and its inflow and outflow as compensated sums; per block of cells
/// the compensation's sum and the amounts' partial sums; the step's buffer.
pub fn sweep_buffers(sizes: &PlanSizes, precision: Precision) -> Vec<u64> {
    let real: u64 = match precision {
        Precision::Single => 4,
        Precision::Double => 8,
    };
    let bytes = |n: u64, size: u64| n.max(1).saturating_mul(size);
    let s = sizes;
    let blocks = s.cells.div_ceil(crate::perfusion::BLOCK as u64);
    let register = match precision {
        Precision::Single => s.cells,
        Precision::Double => 1,
    };
    let mut buffers = vec![
        bytes(s.cells, real),
        bytes(s.cells, real),
        bytes(register, 8),
        bytes(s.cells, real),
    ];
    if s.wells.wells > 0 {
        buffers.extend(well_link_buffers(s, real));
    }
    buffers.extend([
        bytes(s.cells, 4),
        bytes(s.cells.saturating_mul(6), 4),
        bytes(s.nodes, 8),
        bytes(s.cells.saturating_mul(3), real),
        bytes(s.cells.saturating_mul(3), real),
    ]);
    if s.wells.wells > 0 {
        let tasks = ball_tasks(s);
        buffers.extend([
            bytes(s.wells.wells, 8),
            bytes(s.nodes.saturating_add(1), 4),
            bytes(s.wells.wells, 4),
            bytes(tasks, 24),
            bytes(tasks.saturating_mul(2), 8),
            bytes(s.wells.wells, 4),
        ]);
    }
    let entries = crate::transport::gpu::node_entries(s.edges, s.boundaries);
    buffers.extend([
        bytes(s.nodes.saturating_add(1), 4),
        bytes(s.nodes, 4),
        bytes(entries, 4),
        bytes(entries, real),
        bytes(s.boundary_faces, 4),
        bytes(s.boundary_faces, 4),
        bytes(s.boundary_faces, real),
        bytes(s.boundary_faces, real),
        bytes(s.boundary_faces.saturating_mul(2), 8),
        bytes(s.boundary_faces.saturating_mul(2), 8),
        bytes(blocks.saturating_mul(2), 8),
        bytes(blocks.saturating_mul(4), 8),
        bytes(s.nodes, 4),
        bytes(s.nodes, real),
        bytes(s.boundaries.saturating_mul(2).saturating_add(3), 8),
    ]);
    buffers
}

/// The bytes of the buffers of the well links of the implicit sweep ([`sweep_buffers`]) of a plan
/// of `sizes` with values of `real` bytes, in the order `WellCsr::of_plan` allocates them: per
/// link its index and its flow, then the starts of the cells' links and of the boxes' rows' links.
pub fn well_link_buffers(sizes: &PlanSizes, real: u64) -> [u64; 4] {
    let bytes = |n: u64, size: u64| n.max(1).saturating_mul(size);
    [
        bytes(sizes.well_links, 4),
        bytes(sizes.well_links, real),
        bytes(sizes.cells.saturating_add(1), 4),
        bytes(sizes.wells.rows.saturating_add(1), 4),
    ]
}

/// The tasks of the nodes whose balls flow into them the implicit sweep of a plan of `sizes` holds
/// room for: one per 32 rows of each well's box, at most a 32nd of the rows and one per well.
pub(crate) fn ball_tasks(sizes: &PlanSizes) -> u64 {
    sizes
        .wells
        .rows
        .div_ceil(32)
        .saturating_add(sizes.wells.wells)
}

/// The device memory in bytes the CUDA graph of a sweep of `wavefronts` wavefronts takes: a
/// kernel per wavefront and two for the step's amounts at [`GRAPH_NODE_BYTES`] each and a
/// [`GRANULE`] for the graph itself, rounded up to the [`GRANULE`]; none for no wavefront (the
/// early check of a run, before its order is known).
pub fn sweep_graph_bytes(wavefronts: u64) -> u64 {
    if wavefronts == 0 {
        return 0;
    }
    (wavefronts
        .saturating_add(2)
        .saturating_mul(GRAPH_NODE_BYTES))
    .saturating_add(GRANULE)
    .checked_next_multiple_of(GRANULE)
    .unwrap_or(u64::MAX)
}

/// The device memory in bytes the implicit sweep of a plan of `sizes` with `wavefronts`
/// wavefronts needs in `precision`: each of its buffers of a [`GRANULE`] or more
/// ([`sweep_buffers`]) rounded up to the granule, the smaller ones together rounded up to it
/// (the driver's pool places them side by side in its granules: on set 10 trees at 200 um it took
/// 8.2 MB beside the buffers and the graph, its module included, where a granule each would be
/// 36 MiB), and its graph ([`sweep_graph_bytes`]), at least the [`POOL_MINIMUM`], saturating at
/// `u64::MAX`. From the sizes alone, which the problem fixes before its perfusion is solved: a
/// run checks it with no wavefront before the solve, the transport with the order's depth before
/// it allocates.
pub fn sweep_bytes(sizes: &PlanSizes, wavefronts: u64, precision: Precision) -> u64 {
    let rounded = |bytes: u64| bytes.checked_next_multiple_of(GRANULE).unwrap_or(u64::MAX);
    let buffers = sweep_buffers(sizes, precision);
    let large = (buffers.iter().filter(|&&b| b >= GRANULE))
        .map(|&b| rounded(b))
        .fold(0, u64::saturating_add);
    let small = (buffers.iter().filter(|&&b| b < GRANULE)).sum::<u64>();
    (large.saturating_add(rounded(small)))
        .saturating_add(sweep_graph_bytes(wavefronts))
        .max(POOL_MINIMUM)
}

/// Checks that the transport of the field `field` through a problem of `sizes` fits in `free`
/// bytes of device memory in `precision`: its arrays ([`sweep_bytes`] without a wavefront), all
/// of its need but the graph of a step, as soon as the problem is assembled, so a transport too
/// large for the device is refused before the perfusion is solved. The transport checks its need
/// with its graph again before it allocates.
///
/// Errors: [`VoxelError::Memory`] naming the transport of `field` where its arrays exceed `free`.
pub fn ensure_transport_fits(
    sizes: &PlanSizes,
    field: &str,
    precision: Precision,
    free: u64,
) -> Result<(), VoxelError> {
    let part = format!(
        "{} (its arrays, before the depth of its sweep is known)",
        transport_part(field)
    );
    fits(&part, sweep_bytes(sizes, 0, precision), free)
}

/// The last field of a holder of buffers (a transport): dropped after them, it gives their
/// device memory back to the driver ([`CudaDevice::release_memory`]), so a transport dropped is a
/// transport whose memory is free, for the next part of a run and for every other process.
pub(crate) struct Released(pub(crate) CudaDevice);

impl Drop for Released {
    fn drop(&mut self) {
        // A failure here is the stream's, which the next use of the device reports.
        let _ = self.0.release_memory();
    }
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

    /// A buffer on `device` holding `values` (a single 0 where there are none).
    ///
    /// Errors: [`VoxelError::Cuda`] where the allocation or the copy fails.
    pub(crate) fn from_host(device: &CudaDevice, values: &[T]) -> Result<Buffer<T>, VoxelError> {
        let mut buffer = Buffer::zeros(device, values.len())?;
        if !values.is_empty() {
            (device.stream().memcpy_htod(values, &mut buffer.slice))
                .map_err(|e| cuda_error("values to the device", e))?;
        }
        Ok(buffer)
    }

    /// Sets every value to 0.
    ///
    /// Errors: [`VoxelError::Cuda`] where the driver fails.
    pub(crate) fn zero(&mut self) -> Result<(), VoxelError> {
        (self.device.stream().memset_zeros(&mut self.slice)).map_err(|e| cuda_error("memset", e))
    }
}
