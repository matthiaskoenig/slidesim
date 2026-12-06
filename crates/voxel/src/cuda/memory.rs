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
//! The transport keeps on the device ([`transport_buffers`], [`crate::transport`]'s layout) a
//! slot per voxel of the grid and per node: its concentration, first stage, prediction, ceiling
//! and the two rates of its ceiling in `REAL`, its register and continuity residual in double,
//! the byte of its level and its voxel's tissue faces (41 bytes in single, 65 in double). Per
//! voxel: its tissue fraction (`float`), whose storage and diffusive conductances the kernels
//! compute, and the signed flows and the fluxes of its three tissue faces towards `+x`, `+y`,
//! `+z` in `REAL` (28 bytes in single, 52 in double); per plain cell (a tissue cell without
//! another face) its place in the cells by level (4 bytes). So some 69 bytes per voxel and 4 per
//! cell in single, 117 and 4 in double, without the wells: on set 10 at 200 um 77.6 bytes per cell
//! with beads in single (125.8 in double), and in the trees mode with its wells 90.8 (141.8). Per
//! linked cell (a node, a tissue cell beside a bead) its place and the starts of its rows; per
//! explicit face (an edge, a bead link) its three slots, its flow, diffusive conductance and flux
//! in `REAL` and its two links; per boundary face besides its inflow and outflow as compensated
//! sums in double (32 bytes). The well links keep nothing: their wells' balls, rows, sample counts
//! and bins, two sums per row of a ball's box and the voxels' pressures (8 bytes per voxel) do
//! ([`well_bytes`]). The CUDA graph of the finer levels' events comes on top ([`graph_bytes`]:
//! bounded by 44 MB, 36 MB measured).

use contracts::Precision;
use cudarc::driver::{CudaSlice, DeviceRepr, ValidAsZeroBits};

use super::wells::wells_buffers;
use super::{CudaDevice, DOT_BLOCKS, TRANSPORT_LONG_ROW, TRANSPORT_THREADS, cuda_error, fits};
use crate::perfusion::balance::BeadFaces;
use crate::perfusion::multigrid::level_dims;
use crate::transport::cuda::{LevelWells, ROW_LANES_MAX};
use crate::transport::layout::{LevelCounts, graph_nodes, graph_nodes_bound, level_counts};
use crate::transport::{CUDA_LEVELS_LIMIT, PlanSizes, TransportPlan};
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

/// The counts the device arrays of a transport are sized by ([`transport_bytes`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransportCounts {
    /// The voxels of the grid, a slot each.
    pub voxels: u64,
    /// The nodes, a slot each after the voxels.
    pub nodes: u64,
    /// The plain cells: the tissue cells without a face that is no tissue face.
    pub plain: u64,
    /// The linked cells: the nodes and the tissue cells with a bead link.
    pub linked: u64,
    /// The linked cells with a face of the level above their own.
    pub below: u64,
    /// The explicit faces: the edges.
    pub faces: u64,
    /// The boundary faces: the bead links and the roots.
    pub boundary_faces: u64,
    /// The links of the linked cells to their explicit faces and boundary faces of their own
    /// level.
    pub own_links: u64,
    /// The links of the linked cells to their explicit faces of the level above their own.
    pub fine_links: u64,
    /// The blocks of the transport's first stage: per level one per 256 plain cells and per 256
    /// linked cells of at most 64 links of their level, and one per linked cell of more; the
    /// compensation's amounts of each are summed apart.
    pub blocks: u64,
    /// The levels, the highest plus one.
    pub levels: u64,
    /// The events of a base step: the start and the end of each interval of each level,
    /// `2 (2^levels - 1)`, saturating at `u64::MAX`.
    pub events: u64,
    /// The boundaries: the bead tags and the roots.
    pub boundaries: u64,
    /// The kernels of the graph of the finer levels' events ([`graph_bytes`]).
    pub graph_nodes: u64,
    /// The counts of the wells' arrays (none in the beads mode).
    pub wells: WellSizes,
    /// The voxels whose pressures the well links' flows read: every voxel where the field is
    /// advected through wells, else none.
    pub well_pressures: u64,
    /// The faces kernel's blocks of the rows of the wells' boxes over the levels
    /// ([`crate::transport`]'s wells of each level), at least one where there are wells.
    pub well_blocks: u64,
}

/// The events of a base step of `levels` levels, `2 (2^levels - 1)`, saturating at `u64::MAX`.
fn events_of(levels: u64) -> u64 {
    1u64.checked_shl(levels as u32)
        .map_or(u64::MAX, |n| (n - 1).saturating_mul(2))
}

impl TransportCounts {
    /// Counts above those of the transport of any field through a problem of `sizes`
    /// ([`PlanSizes::of`]) with at most `levels_max` levels above level 0 (and at most
    /// [`CUDA_LEVELS_LIMIT`], beyond which a CUDA device refuses the plan), each buffer of
    /// [`transport_buffers`] at least as large but the two rows' links, which are together, so
    /// that [`transport_bytes`] of them bounds the need of any such transport: from the problem
    /// alone, before its flows and the transport's levels are known. The sizes fix the slots,
    /// the plain and the linked cells, the explicit and the boundary faces, their links and the
    /// boundaries, nearly all of the need; of what the levels decide, they count every linked cell
    /// as one with faces of the level above its own, every link in the rows of the own level (the
    /// other rows at their least, one value, which covers the two rows' rounding to the
    /// [`GRANULE`] apart), the blocks of the most levels and of the most long rows (a row of more
    /// than 64 links has more than 58 explicit links and well links), the events of the most
    /// levels, the graph's most kernels ([`crate::transport`]'s graphs of at most 9 levels) and
    /// the voxels' pressures of an advected field.
    pub fn bound(sizes: &PlanSizes, levels_max: u32) -> TransportCounts {
        let links = (sizes.explicit_faces.saturating_mul(2)).saturating_add(sizes.boundary_faces);
        let max = levels_max.min(u32::from(CUDA_LEVELS_LIMIT));
        let levels = u64::from(max) + 1;
        let tissue = sizes.cells - sizes.nodes;
        let plain = tissue - (sizes.linked - sizes.nodes);
        let threads = u64::from(TRANSPORT_THREADS);
        let long = links.saturating_add(sizes.well_links) / (TRANSPORT_LONG_ROW as u64 + 1 - 6);
        TransportCounts {
            voxels: sizes.voxels,
            nodes: sizes.nodes,
            plain,
            linked: sizes.linked,
            below: sizes.linked,
            faces: sizes.explicit_faces,
            boundary_faces: sizes.boundary_faces,
            own_links: links,
            fine_links: 0,
            blocks: (plain.div_ceil(threads) + sizes.linked.div_ceil(threads))
                .saturating_add(2 * levels)
                .saturating_add(long),
            levels,
            events: events_of(levels),
            boundaries: sizes.boundaries,
            graph_nodes: graph_nodes_bound(max),
            wells: sizes.wells,
            well_pressures: if sizes.wells.wells > 0 {
                sizes.voxels
            } else {
                0
            },
            // Each well at two levels at most, its rows in blocks of at least a row per warp.
            well_blocks: (sizes
                .wells
                .rows
                .div_ceil(u64::from(TRANSPORT_THREADS / ROW_LANES_MAX)))
            .saturating_add(sizes.wells.wells)
            .saturating_mul(2)
            .max(1),
        }
    }

    /// The counts of `plan` with its levels.
    ///
    /// Errors: [`VoxelError::Contract`] for a plan without a step
    /// ([`TransportPlan::with_dt`]) or whose faces are released
    /// ([`TransportPlan::faces_released`]).
    pub fn of(plan: &TransportPlan) -> Result<TransportCounts, VoxelError> {
        plan.ensure_faces()?;
        if plan.dt.is_nan() {
            return Err(VoxelError::Contract(contracts::ContractError::Invalid(
                "the transport's plan has no step yet: give it one with TransportPlan::with_dt"
                    .into(),
            )));
        }
        let (levels, [own_links, fine_links]) = level_counts(plan);
        let count = |n: usize| n as u64;
        let sum = |f: fn(&LevelCounts) -> u64| levels.iter().map(f).sum::<u64>();
        let max = u32::from(plan.levels.max);
        let levels_count = u64::from(max) + 1;
        Ok(TransportCounts {
            voxels: count(plan.voxel_cell.len()),
            nodes: count(plan.cells() - plan.tissue_cells),
            plain: sum(|l| l.plain),
            linked: sum(|l| l.linked_short + l.linked_long),
            below: sum(|l| l.below_short + l.below_long),
            faces: count(plan.faces.len() - plan.tissue_faces),
            boundary_faces: count(plan.boundary_faces.len()),
            own_links,
            fine_links,
            blocks: sum(LevelCounts::blocks),
            levels: levels_count,
            events: events_of(levels_count),
            boundaries: count(plan.boundaries.len()),
            graph_nodes: graph_nodes(max, &levels),
            wells: (plan.wells.as_ref()).map_or_else(WellSizes::default, |w| w.wells.sizes()),
            well_pressures: match &plan.wells {
                Some(w) if w.advected => count(plan.voxel_cell.len()),
                _ => 0,
            },
            well_blocks: count(LevelWells::of(plan)?.block_entry.len()),
        })
    }
}

/// The indices in [`transport_buffers`] of the two rows' links, of the linked cells' own levels
/// and of the levels above, which [`TransportCounts::bound`] bounds together.
pub const LINK_BUFFERS: [usize; 2] = [18, 19];

/// The bytes of each buffer of a transport of `counts` on a device in `precision`, in the order
/// the transport allocates them (each at least one value), saturating at `u64::MAX`.
pub fn transport_buffers(counts: &TransportCounts, precision: Precision) -> Vec<u64> {
    let real: u64 = match precision {
        Precision::Single => 4,
        Precision::Double => 8,
    };
    let c = counts;
    let bytes = |n: u64, size: u64| n.max(1).saturating_mul(size);
    let slots = c.voxels.saturating_add(c.nodes);
    // Per slot: the concentration, the first stage, the register (double), the prediction, the
    // ceiling, the continuity residual (double), the two rates, the byte of the level and the
    // tissue faces; per voxel its tissue fraction, per node its storage; per voxel the flows and
    // the fluxes of its three tissue faces.
    let mut buffers = vec![bytes(slots, real); 8];
    buffers[2] = bytes(slots, 8);
    buffers[5] = bytes(slots, 8);
    buffers.extend([
        bytes(slots, 1),
        bytes(c.voxels, 4),
        bytes(c.nodes, real),
        bytes(c.voxels.saturating_mul(3), real),
        bytes(c.voxels.saturating_mul(3), real),
    ]);
    // The plain cells, the linked cells and the starts of their rows, the linked cells below and
    // the starts of their rows; the rows ([`LINK_BUFFERS`]).
    buffers.extend([
        bytes(c.plain, 4),
        bytes(c.linked, 4),
        bytes(c.linked.saturating_add(1), 4),
        bytes(c.below, 4),
        bytes(c.below.saturating_add(1), 4),
        bytes(c.own_links, 4),
        bytes(c.fine_links, 4),
    ]);
    // The explicit faces' cells, flows and diffusive conductances; the boundary faces' cells,
    // boundaries, flows, diffusive conductances, inflows and outflows.
    buffers.extend([bytes(c.faces, 4); 3]);
    buffers.extend([bytes(c.faces, real); 2]);
    buffers.extend([bytes(c.boundary_faces, 4); 2]);
    buffers.extend([bytes(c.boundary_faces, real); 2]);
    buffers.extend([bytes(c.boundary_faces.saturating_mul(2), 8); 2]);
    // The fluxes; the compensation's sums; the steps of the levels and the inflow
    // concentrations of each event; the bases of the graph's launches and of the others; the
    // amount's partial sums.
    buffers.extend([
        bytes(c.faces.saturating_add(c.boundary_faces), real),
        bytes(c.blocks.saturating_mul(2), 8),
        bytes(c.levels, 8),
        bytes(c.events.saturating_mul(c.boundaries), real),
        bytes(2, 8),
        bytes(2, 8),
        bytes(u64::from(DOT_BLOCKS), 8),
        bytes(1, 8),
    ]);
    // The wells' balls, rows, sample counts and bins, their nodes' pressures, the wells of each
    // node, the two fluxes of each row of their boxes, the wells of each level and their first
    // blocks (room for two levels per well), the blocks of each level and their wells, the levels
    // of each bin's wells, the level of each well's node and, where the field is advected, the
    // voxels' pressures.
    if c.wells.wells > 0 {
        buffers.extend(wells_buffers(&c.wells));
        buffers.extend(well_extras(c).into_iter().map(|(n, size)| bytes(n, size)));
        if c.well_pressures > 0 {
            buffers.push(bytes(c.well_pressures, 8));
        }
    }
    buffers
}

/// The bytes of the device arrays of a transport of `counts` that the wells' balls size, in
/// either precision: their balls, rows, surface sample counts and bins, their nodes' pressures,
/// the wells of each node, the two fluxes of each row of their boxes, the wells and blocks of each
/// level and the levels of each bin's wells and of each well's node ([`transport_buffers`]' last
/// arrays but the per node starts and the voxels' pressures, which
/// the bytes per cell count). No array has an entry per link: the links' share of the memory is
/// these bytes over the links ([`PlanSizes::well_links`]).
pub fn well_bytes(counts: &TransportCounts) -> u64 {
    if counts.wells.wells == 0 {
        return 0;
    }
    // All but the wells' starts of each node (the second), a value per node.
    (wells_buffers(&counts.wells).into_iter())
        .chain(
            (well_extras(counts).into_iter().enumerate())
                .filter(|&(i, _)| i != 1)
                .map(|(_, (n, size))| n.max(1).saturating_mul(size)),
        )
        .fold(0, u64::saturating_add)
}

/// The values and their bytes of the transport's arrays of the wells after their balls, in the
/// order of [`transport_buffers`], but the voxels' pressures: the nodes' pressures, the wells'
/// starts of each node, the wells of each node, the two fluxes of each row, the entries of each
/// level, their wells and first blocks, the blocks of each level, their entries, the levels of
/// each bin's wells and the level of each well's node.
fn well_extras(c: &TransportCounts) -> [(u64, u64); 11] {
    let w = &c.wells;
    let levels = c.levels.saturating_add(1);
    [
        (w.wells, 8),
        (c.nodes.saturating_add(1), 4),
        (w.wells, 4),
        (w.rows.saturating_mul(2), 8),
        (levels, 4),
        (w.wells.saturating_mul(2), 4),
        (w.wells.saturating_mul(2), 4),
        (levels, 4),
        (c.well_blocks, 4),
        (w.bins, 4),
        (w.wells, 1),
    ]
}

/// The device memory in bytes a graph of a transport takes per kernel, an upper bound with some
/// 18 % to spare: measured on an RTX 4090 (driver 580, CUDA 13) as the free memory the capture,
/// the instantiation and the upload of a graph took, 6912 bytes per kernel between graphs of
/// 2427 and 4854 kernels, and some 6.8 KB per kernel for a graph of 655000; the spare is for a
/// driver which takes more.
pub const GRAPH_NODE_BYTES: u64 = 8 << 10;

/// The device memory in bytes the graph of a transport of `counts` takes: [`GRAPH_NODE_BYTES`]
/// per kernel and a [`GRANULE`] for the graph itself (measured as 2 MiB beside its kernels),
/// rounded up to the [`GRANULE`], saturating at `u64::MAX`.
pub fn graph_bytes(counts: &TransportCounts) -> u64 {
    (counts.graph_nodes.saturating_mul(GRAPH_NODE_BYTES))
        .saturating_add(GRANULE)
        .checked_next_multiple_of(GRANULE)
        .unwrap_or(u64::MAX)
}

/// The device memory in bytes a transport of `counts` needs in `precision`: each of its buffers
/// rounded up to the [`GRANULE`], and its graph ([`graph_bytes`]), at least the [`POOL_MINIMUM`],
/// saturating at `u64::MAX`.
pub fn transport_bytes(counts: &TransportCounts, precision: Precision) -> u64 {
    (transport_buffers(counts, precision).into_iter())
        .map(|bytes| bytes.checked_next_multiple_of(GRANULE).unwrap_or(u64::MAX))
        .fold(graph_bytes(counts), u64::saturating_add)
        .max(POOL_MINIMUM)
}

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
/// faces towards `+x`, `+y`, `+z` in `REAL`: 72 bytes per cell in single, 108 in double. In the
/// trees mode the start of each cell's and each row of the wells' boxes' well links and per link
/// its index and flow in `REAL` (8 bytes in single), per well its box's rows, the wells of each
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
    let entries = crate::transport::gpu::node_entries(s.explicit_faces, s.boundaries);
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
/// of `sizes` with values of `real` bytes: the starts of the cells' links and of the boxes' rows'
/// links, and per link its index and its flow.
pub fn well_link_buffers(sizes: &PlanSizes, real: u64) -> [u64; 4] {
    let bytes = |n: u64, size: u64| n.max(1).saturating_mul(size);
    [
        bytes(sizes.cells.saturating_add(1), 4),
        bytes(sizes.wells.rows.saturating_add(1), 4),
        bytes(sizes.well_links, 4),
        bytes(sizes.well_links, real),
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
/// Errors: [`VoxelError::Contract`] for a plan without a step ([`TransportPlan::with_dt`]) or
/// whose faces are released ([`TransportPlan::faces_released`]).
pub fn transport_bytes_of(plan: &TransportPlan, precision: Precision) -> Result<u64, VoxelError> {
    Ok(transport_bytes(&TransportCounts::of(plan)?, precision))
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
