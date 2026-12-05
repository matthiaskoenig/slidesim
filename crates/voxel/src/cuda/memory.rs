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
//!
//! The transport keeps on the device ([`transport_buffers`]), per cell (a free tissue voxel or a
//! node): its concentration, first stage, prediction and ceiling, its storage and the two rates
//! of its ceiling in `REAL`, its register and continuity residual in double (44 bytes in single,
//! 72 in double); its level (a byte); its place in the cells by level and the start of its row
//! (12 bytes). Per face: its three cells (12 bytes), its flow, diffusive conductance and flux in
//! `REAL`, and its two links from its cells (8 bytes); per boundary face besides, its inflow and
//! outflow as compensated sums in double (32 bytes). With about three faces per cell, some 153
//! bytes per cell in single and 217 in double.

use contracts::Precision;
use cudarc::driver::{CudaSlice, DeviceRepr, ValidAsZeroBits};

use super::{CudaDevice, DOT_BLOCKS, TRANSPORT_LONG_ROW, TRANSPORT_THREADS, cuda_error, fits};
use crate::perfusion::balance::BeadFaces;
use crate::perfusion::multigrid::level_dims;
use crate::transport::{CUDA_LEVELS_LIMIT, PlanSizes, TransportPlan};
use crate::{PerfusionProblem, VoxelError};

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

/// The counts the device arrays of a transport are sized by ([`transport_bytes`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransportCounts {
    /// The cells: the free tissue voxels and the nodes.
    pub cells: u64,
    /// The faces between cells.
    pub faces: u64,
    /// The boundary faces: the bead links and the roots.
    pub boundary_faces: u64,
    /// The links of the cells to their faces of their own level.
    pub own_links: u64,
    /// The links of the cells to their faces of the level above their own.
    pub fine_links: u64,
    /// The cells with a face of the level above their own.
    pub below: u64,
    /// The blocks of the transport's first stage: per level one per 256 cells of at most 64
    /// links of their level, and one per cell of more; the compensation's amounts of each are
    /// summed apart.
    pub blocks: u64,
    /// The levels, the highest plus one.
    pub levels: u64,
    /// The events of a base step: the start and the end of each interval of each level,
    /// `2 (2^levels - 1)`, saturating at `u64::MAX`.
    pub events: u64,
    /// The boundaries: the bead tags and the roots.
    pub boundaries: u64,
}

impl TransportCounts {
    /// Counts above those of the transport of any field through a problem of `sizes`
    /// ([`PlanSizes::of`]) with at most `levels_max` levels above level 0 (and at most
    /// [`CUDA_LEVELS_LIMIT`], beyond which a CUDA device refuses the plan), each buffer of
    /// [`transport_buffers`] at least as large but the two rows', which are together, so that
    /// [`transport_bytes`] of them bounds the need of any such transport: from the problem
    /// alone, before its flows and the transport's levels are known. The sizes fix the cells,
    /// the faces, the boundary faces, their links and the boundaries; of what the levels decide,
    /// they count every cell as one with faces of the level above its own (12 bytes per cell
    /// more than a transport takes where few are), every link in the rows of the own level (the
    /// other rows at their least, one value, which covers the two rows' rounding to the
    /// [`GRANULE`] apart), a block per 256 cells, per level and per 65 links (a long row's), and
    /// the events of the most levels.
    pub fn bound(sizes: &PlanSizes, levels_max: u32) -> TransportCounts {
        let links = (sizes.faces.saturating_mul(2)).saturating_add(sizes.boundary_faces);
        let levels = u64::from(levels_max.min(u32::from(CUDA_LEVELS_LIMIT))) + 1;
        TransportCounts {
            cells: sizes.cells,
            faces: sizes.faces,
            boundary_faces: sizes.boundary_faces,
            own_links: links,
            fine_links: 0,
            below: sizes.cells,
            blocks: (sizes.cells.div_ceil(u64::from(TRANSPORT_THREADS)))
                .saturating_add(levels)
                .saturating_add(links / (TRANSPORT_LONG_ROW as u64 + 1)),
            levels,
            events: 1u64
                .checked_shl(levels as u32)
                .map_or(u64::MAX, |n| (n - 1).saturating_mul(2)),
            boundaries: sizes.boundaries,
        }
    }

    /// The counts of `plan` with its levels.
    ///
    /// Errors: [`VoxelError::Contract`] for a plan without a step
    /// ([`TransportPlan::with_dt`]).
    pub fn of(plan: &TransportPlan) -> Result<TransportCounts, VoxelError> {
        if plan.dt.is_nan() {
            return Err(VoxelError::Contract(contracts::ContractError::Invalid(
                "the transport's plan has no step yet: give it one with TransportPlan::with_dt"
                    .into(),
            )));
        }
        let levels = &plan.levels;
        // The short and the long rows of each level.
        let mut rows = vec![[0u64; 2]; usize::from(levels.max) + 1];
        let (mut fine_links, mut below) = (0u64, 0u64);
        for (c, &l) in levels.cell.iter().enumerate() {
            let links = &plan.links[plan.offsets[c]..plan.offsets[c + 1]];
            let fine = (links.iter())
                .filter(|&&f| levels.face[f as usize] > l)
                .count();
            rows[usize::from(l)][usize::from(links.len() - fine > TRANSPORT_LONG_ROW)] += 1;
            fine_links += fine as u64;
            below += u64::from(fine > 0);
        }
        let threads = u64::from(TRANSPORT_THREADS);
        let count = |n: usize| n as u64;
        let levels_count = u64::from(levels.max) + 1;
        Ok(TransportCounts {
            cells: count(plan.cells()),
            faces: count(plan.faces.len()),
            boundary_faces: count(plan.boundary_faces.len()),
            own_links: count(plan.links.len()) - fine_links,
            fine_links,
            below,
            blocks: rows
                .iter()
                .map(|[short, long]| short.div_ceil(threads) + long)
                .sum(),
            levels: levels_count,
            events: 1u64
                .checked_shl(levels_count as u32)
                .map_or(u64::MAX, |n| (n - 1).saturating_mul(2)),
            boundaries: count(plan.boundaries.len()),
        })
    }
}

/// The bytes of each buffer of a transport of `counts` on a device in `precision`, in the order
/// the transport allocates them (each at least one value), saturating at `u64::MAX`.
pub fn transport_buffers(counts: &TransportCounts, precision: Precision) -> Vec<u64> {
    let real: u64 = match precision {
        Precision::Single => 4,
        Precision::Double => 8,
    };
    let c = counts;
    let bytes = |n: u64, size: u64| n.max(1).saturating_mul(size);
    // Per cell: the concentration, the first stage, the register (double), the prediction, the
    // ceiling, the storage, the continuity residual (double) and the two rates; the level; the
    // cells by level and the starts of their rows.
    let mut buffers = vec![bytes(c.cells, real); 9];
    buffers[2] = bytes(c.cells, 8);
    buffers[6] = bytes(c.cells, 8);
    buffers.extend([
        bytes(c.cells, 1),
        bytes(c.cells, 4),
        bytes(c.cells.saturating_add(1), 8),
    ]);
    // The cells with faces of the level above theirs and the starts of their rows of them; the
    // rows.
    buffers.extend([
        bytes(c.below, 4),
        bytes(c.below.saturating_add(1), 8),
        bytes(c.own_links, 4),
        bytes(c.fine_links, 4),
    ]);
    // The faces' cells, flows and diffusive conductances; the boundary faces' cells,
    // boundaries, flows, diffusive conductances, inflows and outflows.
    buffers.extend([bytes(c.faces, 4); 3]);
    buffers.extend([bytes(c.faces, real); 2]);
    buffers.extend([bytes(c.boundary_faces, 4); 2]);
    buffers.extend([bytes(c.boundary_faces, real); 2]);
    buffers.extend([bytes(c.boundary_faces.saturating_mul(2), 8); 2]);
    // The fluxes; the compensation's sums; the steps of the levels and the inflow
    // concentrations of each event; the amount's partial sums.
    buffers.extend([
        bytes(c.faces.saturating_add(c.boundary_faces), real),
        bytes(c.blocks.saturating_mul(2), 8),
        bytes(c.levels, 8),
        bytes(c.events.saturating_mul(c.boundaries), real),
        bytes(u64::from(DOT_BLOCKS), 8),
        bytes(1, 8),
    ]);
    buffers
}

/// The device memory in bytes a transport of `counts` needs in `precision`: each of its buffers
/// rounded up to the [`GRANULE`], at least the [`POOL_MINIMUM`], saturating at `u64::MAX`. The
/// CUDA graph of its base step is the driver's, beside it.
pub fn transport_bytes(counts: &TransportCounts, precision: Precision) -> u64 {
    (transport_buffers(counts, precision).into_iter())
        .map(|bytes| bytes.checked_next_multiple_of(GRANULE).unwrap_or(u64::MAX))
        .fold(0u64, u64::saturating_add)
        .max(POOL_MINIMUM)
}

/// Checks that the transport of the field `field` through a problem of `sizes` fits in `free`
/// bytes of device memory, its need bounded by [`transport_bytes`] of
/// [`TransportCounts::bound`] with at most `levels_max` levels above level 0 in `precision`: as
/// soon as the problem is assembled, so a transport too large for the device is refused before
/// the perfusion is solved. The transport checks its exact need ([`transport_bytes_of`]) again
/// before it allocates.
///
/// Errors: [`VoxelError::Memory`] naming the transport of `field` where the bound exceeds
/// `free`.
pub fn ensure_transport_fits(
    sizes: &PlanSizes,
    field: &str,
    levels_max: u32,
    precision: Precision,
    free: u64,
) -> Result<(), VoxelError> {
    let part = format!(
        "{} (at most, before its time step levels are known)",
        transport_part(field)
    );
    let needed = transport_bytes(&TransportCounts::bound(sizes, levels_max), precision);
    fits(&part, needed, free)
}

/// [`transport_bytes`] of the transport of `plan` in `precision`, its counts from the plan.
///
/// Errors: [`VoxelError::Contract`] for a plan without a step ([`TransportPlan::with_dt`]).
pub fn transport_bytes_of(plan: &TransportPlan, precision: Precision) -> Result<u64, VoxelError> {
    Ok(transport_bytes(&TransportCounts::of(plan)?, precision))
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
