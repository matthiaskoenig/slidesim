//! The transport's plan built on a CUDA device ([`DeviceFlows`]) from the perfusion's pressures
//! and conductances, copied to the device after the solve ([`DevicePerfusion`]): the order of
//! the implicit sweep, its slots and the arrays of each slot the sweep reads, shared by every
//! field of a run, its bits those of the host's plan ([`super::TransportPlan`] and its
//! [`super::SweepOrder`]), which stays the CPU's and the reference (`kernels/plan.cu`).
//!
//! The build runs in phases, each freeing what the next does not need:
//!
//! 1. the order: the cells sorted by pressure descending (a stable radix sort of 64-bit keys, each
//!    read from the pressure of the cell sorted, none stored), each cell's depth in the upwind
//!    graph (a pass over the sorted cells that waits for each upwind cell's depth, a ball's node a
//!    warp over the voxels of its links into it, listed before the pass), and the cells by depth
//!    (the same sort of the depths, after one by the Morton keys of their voxels, the order of a
//!    wavefront's cells), the slots;
//! 2. the flows: per slot the flows of its tissue faces towards `+x`, `+y` and `+z`, `g (p_v -
//!    p_w)` in double rounded to `REAL` once, and the held links, numbered by their cell's voxel
//!    and direction, with the records a cell finds its own from (`kernels/held.cuh`); the
//!    conductances are freed;
//! 3. the rows: per slot its word, its voxel and its continuity residual, net of a tissue cell's
//!    volume source where the perfusion has one (from the voxels' bits of the source, which the
//!    flows keep for the sweep); the links of each ball into its node counted; per node its word
//!    and residual; and where the run reads the well links from their compact table, the table
//!    by slot. The voxels' pressures and fractions stay: the sweep finds each well link's flow
//!    from them at each use.
//!
//! A cell's neighbours are the slots of its voxel's neighbours in the grid, through the slot of
//! each voxel, the run's one map: 8 bytes per cell in place of six slots. The host keeps the slot
//! of each voxel and node, which the readback of a field's values needs, the wavefronts and the
//! boundary of each boundary face.

use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use contracts::{ContractError, Precision, VoxelWellLinks};
use cudarc::driver::{
    CudaFunction, CudaStream, DevicePtr, DeviceRepr, LaunchConfig, PushKernelArg,
};
use rayon::prelude::*;

use super::gpu::WAVEFRONT_THREADS;
use super::plan::{NONE, PlanSizes, boundary_order};
use super::pyramid::Pyramid;
use crate::cuda::memory::{
    Buffer, FlowCounts, HELD_GROUP, OUTPUT_PART, Released, TABLE_BALL_BYTES, WALK_BALL_BYTES,
    WALK_BYTES, ball_tasks, output_bytes, plan_build_bytes, stage_stride, summed_slots,
};
use crate::cuda::scan::{SCAN, Scan, scan_items};
use crate::cuda::wells::{CompactLinks, DeviceWells, WellsArg, check_table, wells_source};
use crate::cuda::{CudaDevice, EXTREMUM_BLOCKS, REDUCE, Real, cuda_error, linear};
use crate::fractions::REACH_OVER_VOXEL;
use crate::partition::{ONE_CARD, one_card_slab};
use crate::perfusion::{DevicePerfusion, VolumeSource};
use crate::reduce::{self, LANES};
use crate::wells::split_pressure;
use crate::{Grid, PerfusionProblem, VoxelError, Wells};

mod view;

pub use view::{FlowsView, Upwind};

/// The source of the build's kernels.
const SOURCE: &str = include_str!("../../kernels/plan.cu");

/// The source of the records of the held links (`kernels/held.cuh`), which the build writes and
/// the sweep reads.
const HELD_LINKS: &str = include_str!("../../kernels/held.cuh");

/// The source of `kernels/held.cuh` with the voxels of a record ([`HELD_GROUP`]).
pub(crate) fn held_links_source() -> String {
    format!("#define HELD_GROUP {HELD_GROUP}u\n{HELD_LINKS}")
}

/// The sorts of the build (`plan.cu`'s `BY_PRESSURE`, `BY_DEPTH`, `BY_MORTON`): the key a pass
/// reads from a cell's id.
#[derive(Debug, Clone, Copy)]
#[repr(u32)]
enum SortBy {
    /// The cell's pressure, descending.
    Pressure = 0,
    /// The cell's depth, once known.
    Depth = 1,
    /// The Morton key of the cell's voxel ([`super::order::morton`]), the nodes after the voxels.
    Morton = 2,
}

/// The passes of a byte of the radix sort by the Morton keys of the cells of a grid of `dims`
/// (`plan.cu`'s `key_of`): the voxels' keys below 2^(3 bits) for the `bits` bits of the greatest
/// index along an axis, the nodes' 2^(3 bits).
fn morton_passes(dims: [usize; 3]) -> u32 {
    let most = dims.into_iter().max().unwrap_or(1).max(1) - 1;
    let bits = usize::BITS - most.leading_zeros();
    (3 * bits + 1).div_ceil(8)
}

/// The threads of a block of the build's kernels (`plan.cu`'s `THREADS`): one per digit of a
/// radix pass.
const THREADS: u32 = 256;

/// The keys of a thread of a radix pass's tile.
const RADIX_ITEMS: u64 = 16;

/// A node's word: `NODE | n` (`sweep.cu`).
pub(crate) const NODE: u32 = 1 << 31;

/// A node's word's bit for a node whose balls flow into it.
pub(crate) const BALL: u32 = 1 << 30;

/// A tissue cell's word's bit for a cell with held links (`common.cuh`'s `SLOT_HELD`): the
/// word is the bits of its tissue fraction, a float in (0, 1] whose bit 30 is always 0, with this
/// bit set where the cell has held links.
pub(crate) const SLOT_HELD: u32 = 1 << 30;

/// The tissue fraction of a tissue cell of the word `word` ([`SLOT_HELD`]).
pub(crate) fn slot_tissue(word: u32) -> f32 {
    f32::from_bits(word & !SLOT_HELD)
}

/// The faces of a tissue cell's row: towards -z, -y, -x, +x, +y, +z.
pub(crate) const FACES: usize = 6;

/// Launches the kernel `$f` on `$stream` with `$cfg` and the arguments `$arg`.
macro_rules! launch {
    ($stream:expr, $f:expr, $cfg:expr, $($arg:expr),+ $(,)?) => {{
        let mut builder = $stream.launch_builder(&$f);
        $(builder.arg($arg);)+
        // SAFETY: the arguments match the kernel's parameters in number, type and order (the
        // struct [`PlanArg`] that of the kernels, field for field, its size asserted on both
        // sides), and the buffers they point at hold every value the kernel reads and writes:
        // the counts passed are those the buffers were allocated with, alive until the launch
        // has run (a buffer is freed in the stream's order).
        unsafe { builder.launch($cfg) }
            .map(|_| ())
            .map_err(|e| cuda_error(concat!("the kernel ", stringify!($f)), e))
    }};
}

/// A wavefront of the sweep on the device: its slots and its tasks.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Wavefront {
    /// The first slot.
    pub(crate) start: u32,
    /// The slots, the cells of the wavefront.
    pub(crate) cells: u32,
    /// The first task, 64-bit: the tasks grow with the balls' rows.
    pub(crate) task_first: u64,
    /// The tasks: of each node of the wavefront whose balls flow into it, a task per 32 rows of
    /// each of its wells' boxes.
    pub(crate) tasks: u32,
}

/// A task of a node whose balls flow into it, as the kernels read it (`sweep.cu`'s `BallTask`):
/// the node's first task 64-bit (the tasks grow with the balls' rows), the rest the node's own.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct BallTaskArg {
    /// The node's first task, where its tasks' sums start.
    pub(crate) first: u64,
    /// The node's slot.
    pub(crate) slot: u32,
    /// The well.
    pub(crate) well: u32,
    /// The rows' first over 32.
    pub(crate) chunk: u32,
    /// The node's tasks.
    pub(crate) count: u32,
    /// The node's counter of its tasks finished: the nodes whose balls flow into them, counted
    /// in the order of the slots.
    pub(crate) ball: u32,
    /// Nothing: the kernels' layout of 32 bytes.
    pub(crate) unused: u32,
}

/// The bytes of a [`BallTaskArg`], the kernels' `BallTask` (its size asserted on both sides).
pub(crate) const BALL_TASK_BYTES: u64 = 32;

const _: () = assert!(std::mem::size_of::<BallTaskArg>() as u64 == BALL_TASK_BYTES);

// SAFETY: plain old data of the kernels' `BallTask`.
unsafe impl DeviceRepr for BallTaskArg {}
// SAFETY: zero bits are a valid task.
unsafe impl cudarc::driver::ValidAsZeroBits for BallTaskArg {}

/// The arrays of the build and its sizes as the kernels take them: `plan.cu`'s `Plan`, field for
/// field; an address of 0 for an array the problem has none of, or that is not allocated.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct PlanArg {
    voxels: u64,
    nodes: u64,
    tissue_cells: u64,
    cells: u64,
    nx: u64,
    ny: u64,
    nz: u64,
    p: u64,
    g: [u64; 3],
    lumen: u64,
    held: u64,
    node_p: u64,
    well_p: u64,
    edge_start: u64,
    edge_other: u64,
    edge_into: u64,
    root_start: u64,
    root_flow: u64,
    node_well_start: u64,
    node_wells: u64,
    index: u64,
    level: u64,
    cycle: u64,
    node_slot: u64,
    held_links: u64,
    word: u64,
    voxel: u64,
    flow: u64,
    residual: u64,
    bound_cell: u64,
    bound_of: u64,
    bound_flow: u64,
    bound_weight: u64,
    bound_key: u64,
    into_node: u64,
    rate: f64,
    volume: f64,
    source_voxels: u64,
    p2: u64,
    well_p2: u64,
    wall_key: u64,
    wall_theta: u64,
    walls: u64,
    outflow: u64,
    wells: WellsArg,
}

// The kernels' `Plan`: 46 fields of 8 bytes and the wells.
const _: () = assert!(std::mem::size_of::<PlanArg>() == 46 * 8 + 72);

// SAFETY: plain old data of the kernels' `Plan`, field for field.
unsafe impl DeviceRepr for PlanArg {}

/// The device address of `buffer`'s values.
pub(crate) fn address<T>(buffer: &Buffer<T>, stream: &CudaStream) -> u64 {
    // The context does not track the streams' events (`CudaDevice::open`): the address alone.
    buffer.slice.device_ptr(stream).0
}

/// A capacity error of `count` of `what` in the slab of the card [`ONE_CARD`], beyond `limit`,
/// what a 32-bit index inside a slab (less the bits a slot's word or a neighbour keeps) holds.
pub(crate) fn too_many(what: &str, count: u64, limit: u64) -> VoxelError {
    VoxelError::Capacity {
        what: format!("{what} of card {ONE_CARD}'s slab"),
        count,
        limit,
        within: "a 32-bit index inside a slab holds",
    }
}

/// The values `range` of `buffer` on the host.
///
/// Errors: [`VoxelError::Cuda`] where the copy fails.
pub(crate) fn download<T: DeviceRepr + Default + Clone>(
    device: &CudaDevice,
    buffer: &Buffer<T>,
    range: std::ops::Range<usize>,
    what: &str,
) -> Result<Vec<T>, VoxelError> {
    let mut host = vec![T::default(); range.len()];
    if !range.is_empty() {
        (device
            .stream()
            .memcpy_dtoh(&buffer.slice.slice(range), &mut host))
        .map_err(|e| cuda_error(what, e))?;
    }
    device.synchronize()?;
    Ok(host)
}

/// The cell `id` of the build (a voxel's linear index, or the voxels' count plus a node's index)
/// as the host's order names it.
fn name(id: u64, voxels: u64, dims: [usize; 3]) -> String {
    if id >= voxels {
        return format!("node {}", id - voxels);
    }
    let [i, j, k] = crate::grid::ijk(dims, id as usize);
    format!("voxel [{i}, {j}, {k}]")
}

/// The kernels of the build.
struct Kernels {
    scan: Scan,
    radix_counts: CudaFunction,
    radix_scatter: CudaFunction,
    cell_flags: CudaFunction,
    cell_ids: CudaFunction,
    depths: CudaFunction,
    depths_apart: CudaFunction,
    apart_levels: CudaFunction,
    cycle_of: CudaFunction,
    level_max: CudaFunction,
    no_slots: CudaFunction,
    slots_of: CudaFunction,
    held_masks: CudaFunction,
    held_firsts: CudaFunction,
    tissue_flows: CudaFunction,
    tissue_rows: CudaFunction,
    table_counts: CudaFunction,
    table_fill: CudaFunction,
    row_counts: CudaFunction,
    node_rows: CudaFunction,
    row_voxels: CudaFunction,
    brick_residual: CudaFunction,
    split_pressures: CudaFunction,
}

/// The scans and sorts of the build on its device.
struct Builder<'a> {
    device: &'a CudaDevice,
    k: Kernels,
}

impl Builder<'_> {
    /// The stream of the device.
    fn stream(&self) -> &Arc<CudaStream> {
        self.device.stream()
    }

    /// The exclusive scan of the `n` counts at `data`, in place ([`Scan::run`]).
    ///
    /// Errors: [`VoxelError::Cuda`] where an allocation or a launch fails.
    fn scan(&self, data: u64, n: u64) -> Result<(), VoxelError> {
        self.k.scan.run(self.device, data, n)
    }

    /// The `n` cells' ids of `values[0]` sorted by the `passes` lowest bytes of their keys `by`,
    /// each read from the arrays of `a` (a cell's pressure or depth), ascending and stable, the
    /// other buffer the passes' scratch: returns which of the two holds the sorted ids.
    ///
    /// Errors: [`VoxelError::Cuda`] where an allocation or a launch fails.
    fn sort(
        &self,
        a: &PlanArg,
        by: SortBy,
        values: [&Buffer<u32>; 2],
        n: u64,
        passes: u32,
    ) -> Result<usize, VoxelError> {
        if n == 0 || passes == 0 {
            return Ok(0);
        }
        let stream = self.stream();
        let tiles = n.div_ceil(u64::from(THREADS) * RADIX_ITEMS);
        let digits = 256 * tiles;
        let counts = Buffer::<u32>::zeros(self.device, digits as usize)?;
        let c = address(&counts, stream);
        let cfg = LaunchConfig {
            grid_dim: (tiles as u32, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let tiles = tiles as u32;
        let kind = by as u32;
        for pass in 0..passes {
            let (from, to) = ((pass % 2) as usize, 1 - (pass % 2) as usize);
            let shift = 8 * pass;
            let (vf, vt) = (address(values[from], stream), address(values[to], stream));
            launch!(
                stream,
                self.k.radix_counts,
                cfg,
                a,
                &kind,
                &vf,
                &n,
                &shift,
                &tiles,
                &c
            )?;
            self.scan(c, digits)?;
            launch!(
                stream,
                self.k.radix_scatter,
                cfg,
                a,
                &kind,
                &vf,
                &n,
                &shift,
                &tiles,
                &c,
                &vt
            )?;
        }
        Ok((passes % 2) as usize)
    }

    /// The value at `at` of the device's `u32` array at `data`.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    fn read(&self, buffer: &Buffer<u32>, at: usize, what: &str) -> Result<u32, VoxelError> {
        Ok(download(self.device, buffer, at..at + 1, what)?[0])
    }
}

/// The flows of the transport on the device in the precision of `R`, its order and its slots:
/// what every field's sweep reads and none writes ([`DeviceFlows`]).
pub(crate) struct Flows<R: Real> {
    /// The device.
    pub(crate) device: CudaDevice,
    /// The cells, the slots.
    pub(crate) cells: usize,
    /// The nodes, the last cells.
    pub(crate) nodes: usize,
    /// The boundaries: the held tags where the problem has held voxels, then the roots.
    pub(crate) boundaries: usize,
    /// The word of each slot: a tissue cell's fraction's bits, a node's `NODE | n` (`| BALL`
    /// where a link of one of its wells flows into it).
    pub(crate) word: Buffer<u32>,
    /// The voxel of each slot: a tissue cell's, [`NONE`] for a node. A tissue cell's neighbours
    /// are the slots ([`Flows::voxel_slots`]) of its voxel's neighbours in the grid.
    pub(crate) voxel: Buffer<u32>,
    /// The records of the held links where the problem has held voxels (`kernels/held.cuh`): per
    /// group of [`HELD_GROUP`] voxels its first held link and the directions of each voxel's. The
    /// held links are the first boundary faces, in the order of their cells' voxels and
    /// directions.
    pub(crate) held_links: Option<Buffer<u32>>,
    /// The signed flow of each slot's tissue face towards `+x`, `+y`, `+z` (an axis after the
    /// other), from the cell to its neighbour, in um^3/s; 0 where there is no face.
    pub(crate) flow: Buffer<R>,
    /// The continuity residual of each cell in `REAL`, held in `REAL`, net of a tissue cell's
    /// volume source ([`Flows::source`]): in double in the order of the bricks of the grid
    /// ([`crate::reduce`]), each brick's tissue cells in ascending in-brick position from
    /// [`Flows::brick_first`] on, then the nodes in their order, which the sweeps' compensation
    /// reads side by side; in single per slot, which each cell reads in the sweep.
    pub(crate) residual: Buffer<R>,
    /// The first of each brick's tissue cells in [`Flows::residual`], and after the last the
    /// tissue cells: the first node's.
    pub(crate) brick_first: Buffer<u32>,
    /// The volume source of the tissue cells ([`super::TransportPlan::source`]); `None` where
    /// the perfusion has none.
    pub(crate) source: Option<FlowSource>,
    /// The longest step in s at which the sinks of the tissue cells were checked and carried
    /// (`sweep.cu`'s `sinks`), per storage of a tissue cell (the bits of a field's porosity and
    /// of the voxel's volume): the flows are fixed, so a step up to it needs no check.
    pub(crate) sinks_carried: Mutex<Vec<([u64; 2], f64)>>,
    /// The storage of each node in um^3.
    pub(crate) node_storage: Buffer<f64>,
    /// In single precision the storage of each node in um^3 as a float, the sweep's; `None` in
    /// double.
    pub(crate) node_storage_single: Option<Buffer<f32>>,
    /// In single precision the sum of each node's in-flows in um^3/s as a float (`plan.cu`'s
    /// `node_rows`): the sweep's `q_in` of the node, which the flows fix; `None` in double.
    pub(crate) node_in_flow: Option<Buffer<f32>>,
    /// The wells in the trees mode.
    pub(crate) wells: Option<FlowWells>,
    /// Where each node's in-flows start, and the end of the last.
    pub(crate) node_start: Buffer<u32>,
    /// Where each node's roots start among its in-flows.
    pub(crate) node_split: Buffer<u32>,
    /// The upwind slot of each in-flowing edge, the boundary of each in-flowing root.
    pub(crate) node_from: Buffer<u32>,
    /// The flow of each in-flow.
    pub(crate) node_flow: Buffer<R>,
    /// The slot of each node.
    pub(crate) node_slots: Buffer<u32>,
    /// The slot of each boundary face's cell: the held links, then the roots.
    pub(crate) bound_cell: Buffer<u32>,
    /// The boundary of each boundary face.
    pub(crate) bound_of: Buffer<u32>,
    /// The flow into the cell of each boundary face in um^3/s.
    pub(crate) bound_flow: Buffer<R>,
    /// The weight of each boundary face (`plan.cu`'s `held_weight`): the harmonic mean of the
    /// tissue fractions of a held link's voxels, a wall face's `t / theta`, 0 for an outflow and a
    /// root: a field's diffusive conductance of the face is its `open` times it.
    pub(crate) bound_weight: Buffer<f64>,
    /// The boundary of each boundary face, on the host: the totals sum the faces per boundary.
    pub(crate) bound_of_host: Vec<u32>,
    /// The boundary faces in the order the totals sum them in, on the host: the held links by
    /// their keys, then the roots ([`super::plan::boundary_order`]).
    pub(crate) bound_order: Vec<u32>,
    /// The key of each held link, the first boundary faces, on the host
    /// ([`super::plan::held_link_key`]): what [`Flows::bound_order`] sorts them by.
    pub(crate) bound_keys: Vec<u64>,
    /// The slot of each voxel, [`NONE`] where it is no cell (and a value past the last voxel's,
    /// the build's, which no kernel reads): the one map of a run, which every field's image and
    /// the cells read the voxels' slots through.
    pub(crate) voxel_slots: Buffer<u32>,
    /// The slot of each voxel, [`NONE`] where it is no cell, on the host: the readback gathers
    /// the voxels from the slots through it.
    pub(crate) voxel_slot: Vec<u32>,
    /// The slot of each node, on the host.
    pub(crate) node_slot: Vec<u32>,
    /// The slot of each cell, on the host once a readback asked for it ([`Flows::cell_slots`]).
    cell_slots: OnceLock<Vec<u32>>,
    /// The wavefronts.
    pub(crate) wavefronts: Vec<Wavefront>,
    /// With the trees apart from the tissue (the host's [`super::TreesApart`]) the first of
    /// `wavefronts` of the tissue and of the draining trees, the inflow trees' before them;
    /// `None` for the one chain, the well links on it.
    pub(crate) apart: Option<[usize; 2]>,
    /// The run's one pyramid: the multiscale images of every field, every cell state and the
    /// observation at the output times, one after the other.
    pub(crate) pyramid: Pyramid,
    /// The sizes of the plan ([`PlanSizes::of`] of its problem, with
    /// [`PlanSizes::source`] from the perfusion).
    pub(crate) sizes: PlanSizes,
    /// The counts its buffers hold beside the sizes.
    pub(crate) counts: FlowCounts,
    /// The device memory of the buffers given back when they are dropped: the last field.
    _released: Released,
}

/// What the sweep finds the well links with on the device as the kernels read it: `sweep.cu`'s
/// `Walk`, the compact table of the links where the flows hold it, else the bins of the balls to
/// walk.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct WalkArg {
    /// The pressure of each voxel ([`FoundLinks::pressure`]).
    p: u64,
    /// In double the samples in the lumen of each voxel ([`FoundLinks::lumen`]), else 0.
    lumen: u64,
    /// The pressure of each well's node ([`FoundLinks::well_p`]).
    well_p: u64,
    /// The slot of each node ([`Flows::node_slots`]).
    node_slots: u64,
    /// In single precision each ball's `G / W` as a float ([`FoundLinks::gw`]), else 0.
    gw: u64,
    /// In single precision the balls of the bins' entries ([`FoundLinks::balls`]), else 0.
    balls: u64,
    /// The starts of the compact table of the well links ([`CompactLinks::start`]), else 0 (the
    /// bins walked).
    link_start: u64,
    /// The entry of each link of the compact table ([`CompactLinks::entry`]), else 0.
    link_entry: u64,
    /// In single precision with the compact table each well's ball as the sweep reads it
    /// ([`FoundLinks::table_balls`]), else 0.
    table_balls: u64,
    /// In single precision the squared distances in voxels from a ball's centre within which
    /// every sample of a voxel lies inside the ball, and beyond which none ([`walk_reach`]).
    reach: [f32; 2],
    /// The wells' balls, rows, sample counts and bins.
    wells: WellsArg,
}

const _: () = assert!(std::mem::size_of::<WalkArg>() as u64 == WALK_BYTES);

/// A ball as an entry of the bins lists it for the single precision walk of the sweep
/// (`wells.cuh`'s `WalkBall`): what a voxel needs of each ball of its bin, in a sector.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct WalkBallArg {
    /// The ball's centre, its well's ([`crate::wells::Well::centre_um`]), from the lower corner of
    /// the bin, in voxels, rounded to float.
    centre: [f32; 3],
    /// The well.
    ball: u32,
    /// The ball's `G / W` rounded to float once.
    gw: f32,
    /// The slot of the well's node.
    slot: u32,
    /// The node's pressure as its pair of floats ([`crate::wells::split_pressure`]).
    p: [f32; 2],
}

const _: () = assert!(std::mem::size_of::<WalkBallArg>() as u64 == WALK_BALL_BYTES);
const _: () = assert!(std::mem::offset_of!(WalkBallArg, gw) == 16);
const _: () = assert!(std::mem::offset_of!(WalkBallArg, p) == 24);

// SAFETY: plain old data of the kernels' `WalkBall`.
unsafe impl DeviceRepr for WalkBallArg {}
// SAFETY: zero bits are a ball (of well 0, which the walk reads only for a voxel in it).
unsafe impl cudarc::driver::ValidAsZeroBits for WalkBallArg {}

/// A well's ball as the single precision sweep reads it through the compact table of the well
/// links (`wells.cuh`'s `TableBall`): what a link needs of its ball, in a sector.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct TableBallArg {
    /// Padding to the record of 32 bytes the sweep reads fastest.
    unused: [u32; 3],
    /// The ball's `G / W` rounded to float once.
    gw: f32,
    /// The slot of the well's node.
    slot: u32,
    /// The well's node.
    node: u32,
    /// The node's pressure as its pair of floats ([`crate::wells::split_pressure`]).
    p: [f32; 2],
}

const _: () = assert!(std::mem::size_of::<TableBallArg>() as u64 == TABLE_BALL_BYTES);
const _: () = assert!(std::mem::offset_of!(TableBallArg, slot) == 16);
const _: () = assert!(std::mem::offset_of!(TableBallArg, p) == 24);

// SAFETY: plain old data of the kernels' `TableBall`.
unsafe impl DeviceRepr for TableBallArg {}
// SAFETY: zero bits are a ball (of node 0, which no link reads past its table).
unsafe impl cudarc::driver::ValidAsZeroBits for TableBallArg {}

/// The balls of the wells of `problem` in their order as the single precision sweep reads them
/// through the compact table ([`TableBallArg`]), of the nodes' pressures `node_pa` and slots
/// `node_slot`.
fn table_balls(
    problem: &PerfusionProblem,
    node_pa: &[f64],
    node_slot: &[u32],
) -> Vec<TableBallArg> {
    (problem.wells.wells().iter())
        .map(|well| {
            let node = well.node as usize;
            let (hi, lo) = split_pressure(node_pa[node]);
            TableBallArg {
                unused: [0; 3],
                gw: (well.conductance / well.weight) as f32,
                slot: node_slot[node],
                node: well.node,
                p: [hi, lo],
            }
        })
        .collect()
}

/// The balls of the entries of the bins of `wells` on `grid`, in their order, as the single
/// precision walk reads them ([`WalkBallArg`]): of the nodes' pressures `node_pa` and slots
/// `node_slot`, each centre the well's own ([`crate::wells::Well::centre_um`]), the point its
/// rows and sample counts were found from.
fn walk_balls(grid: &Grid, wells: &Wells, node_pa: &[f64], node_slot: &[u32]) -> Vec<WalkBallArg> {
    let (all, bins) = (wells.wells(), &wells.bins);
    let edge = f64::from(bins.edge);
    let [nx, ny, _] = bins.dims.map(|n| n as usize);
    let mut balls = Vec::with_capacity(bins.wells.len());
    for (b, range) in bins.offsets.windows(2).enumerate() {
        let corner = [b % nx, b / nx % ny, b / (nx * ny)].map(|n| n as f64 * edge);
        for &w in &bins.wells[range[0] as usize..range[1] as usize] {
            let well = &all[w as usize];
            let node = well.node as usize;
            let (hi, lo) = split_pressure(node_pa[node]);
            balls.push(WalkBallArg {
                centre: std::array::from_fn(|a| {
                    let voxels = (well.centre_um[a] - grid.min_um[a]) / grid.voxel_um;
                    (voxels - corner[a]) as f32
                }),
                ball: w,
                gw: (well.conductance / well.weight) as f32,
                slot: node_slot[node],
                p: [hi, lo],
            });
        }
    }
    balls
}

/// The squared distances in voxels from a ball's centre within which every sample of a voxel
/// lies inside the balls of `problem` and beyond which none (`wells.cuh`'s `walk_inside`): a
/// voxel's samples lie within [`crate::fractions::REACH_OVER_VOXEL`] of its centre, and each
/// bound keeps a sixty-fourth of a voxel more, so that the distance of a voxel's centre from the
/// ball's in float (both from the bin's corner, some 1e-5 voxels of rounding for balls of 100
/// voxels, a sixth of the margin for those of 32 767, the widest a box holds) decides as the
/// samples do. Within the reach of the radius, -1 (no voxel within).
fn walk_reach(problem: &PerfusionProblem) -> [f32; 2] {
    let r = problem.wells.ball_um() / problem.grid.voxel_um;
    let reach = REACH_OVER_VOXEL + 1.0 / 64.0;
    let inner = r - reach;
    let inner2 = if inner > 0.0 {
        (inner * inner) as f32
    } else {
        -1.0
    };
    [inner2, ((r + reach) * (r + reach)) as f32]
}

// SAFETY: plain old data of the kernels' `Walk`.
unsafe impl DeviceRepr for WalkArg {}
// SAFETY: zero bits are a walk of no wells (null addresses, no ball).
unsafe impl cudarc::driver::ValidAsZeroBits for WalkArg {}

/// What the sweep finds the well links with at each use, from their compact table
/// ([`FoundLinks::table`]) or walking the bins of the wells' balls, the same links in the same
/// order: a link's flow `g (p_n - p_v)` from its node's and its voxel's pressures and its
/// conductance, which follows from the ball and the voxel's tissue fraction, the host plan's bits.
/// In double in double, rounded to `REAL` once; in single in float (`wells.cuh`'s
/// `link_flow_single`), the pressures held as pairs of floats and each ball's `G / W` as a float.
pub(crate) struct FoundLinks {
    /// The wells' balls, rows, sample counts and bins.
    pub(crate) wells: DeviceWells,
    /// In double the samples in the lumen of each voxel, of which its tissue fraction follows,
    /// which the nodes' tasks read as they walk their balls' rows; a single value in single,
    /// whose tissue cells take their fractions from their slots' words and whose nodes walk no
    /// rows.
    pub(crate) lumen: Buffer<u8>,
    /// The pressure of each well's node: a double, in single precision its pair of floats in the
    /// same 8 bytes (`plan.cu`'s `split_pressures`).
    pub(crate) well_p: Buffer<f64>,
    /// In single precision each ball's `G / W` rounded to float once; a single value in double.
    pub(crate) gw: Buffer<f32>,
    /// In single precision the balls of the bins' entries ([`WalkBallArg`]); a single one in
    /// double or with the compact table.
    pub(crate) balls: Buffer<WalkBallArg>,
    /// The compact table of the well links by slot, which the sweep reads in place of walking
    /// the bins: `None` where the run walks them ([`contracts::VoxelWellLinks`]).
    pub(crate) table: Option<CompactLinks>,
    /// In single precision with the compact table each well's ball as the sweep reads it
    /// ([`TableBallArg`]); a single one else.
    pub(crate) table_balls: Buffer<TableBallArg>,
    /// The perfusion's pressure of each voxel: a double, in single precision its pair of floats.
    pub(crate) pressure: Buffer<f64>,
    /// The walk's argument, the addresses of the others.
    pub(crate) walk: Buffer<WalkArg>,
}

/// What the sweep finds the well links of the flows with in the trees mode, and the wells' rows
/// and tasks.
pub(crate) struct FlowWells {
    /// What the sweep finds the links with: their compact table, or the bins of the balls.
    pub(crate) links: Box<FoundLinks>,
    /// The rows of each well's box ([`crate::Wells::box_rows`]), its own: 32-bit.
    pub(crate) rows: Buffer<u32>,
    /// Where each node's wells start, and the end of the last.
    pub(crate) node_start: Buffer<u32>,
    /// The wells of each node.
    pub(crate) node_wells: Buffer<u32>,
    /// The tasks of the wavefronts, one wavefront's after the other's.
    pub(crate) tasks: Buffer<BallTaskArg>,
    /// The number of tasks.
    pub(crate) task_count: usize,
    /// The number of wells.
    pub(crate) count: usize,
}

impl<R: Real> std::fmt::Debug for Flows<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Flows")
            .field("device", &self.device)
            .field("precision", &R::PRECISION)
            .field("cells", &self.cells)
            .field("wavefronts", &self.wavefronts.len())
            .finish()
    }
}

/// The flows of the transport of a problem on a CUDA device, its sweep's order and slots, built
/// on the device from the perfusion's pressures ([`DeviceFlows::build`]) in the precision of the
/// perfusion, shared by every field of a run ([`super::Transport::on_device`]).
#[derive(Debug, Clone)]
pub struct DeviceFlows {
    /// The flows in their precision.
    pub(crate) inner: FlowsIn,
    /// The wall time of the build in s.
    build_time: f64,
}

/// The flows in either precision.
#[derive(Debug, Clone)]
pub(crate) enum FlowsIn {
    /// In single precision.
    Single(Arc<Flows<f32>>),
    /// In double precision.
    Double(Arc<Flows<f64>>),
}

/// The device addresses of the arrays of flows the observation reads ([`FlowsIn::arrays`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FlowArrays {
    /// The slot of each voxel ([`Flows::voxel_slots`]).
    pub(crate) voxel_slots: u64,
    /// The word of each slot ([`Flows::word`]).
    pub(crate) word: u64,
    /// The slot of each node ([`Flows::node_slots`]).
    pub(crate) node_slots: u64,
    /// The storage of each node ([`Flows::node_storage`]).
    pub(crate) node_storage: u64,
    /// The slots.
    pub(crate) slots: u64,
}

impl FlowsIn {
    /// The way the flows come by the well links; `None` without wells.
    pub(crate) fn well_links(&self) -> Option<VoxelWellLinks> {
        fn of<R: Real>(f: &Flows<R>) -> Option<VoxelWellLinks> {
            f.wells.as_ref().map(|w| match w.links.table {
                Some(_) => VoxelWellLinks::Table,
                None => VoxelWellLinks::Bins,
            })
        }
        match self {
            FlowsIn::Single(f) => of(f),
            FlowsIn::Double(f) => of(f),
        }
    }

    /// The run's one pyramid ([`Flows::pyramid`]).
    pub(crate) fn pyramid(&self) -> &Pyramid {
        match self {
            FlowsIn::Single(f) => &f.pyramid,
            FlowsIn::Double(f) => &f.pyramid,
        }
    }

    /// With the trees apart the first wavefront of the tissue and of the draining trees
    /// ([`Flows::apart`]).
    pub(crate) fn apart(&self) -> Option<[usize; 2]> {
        match self {
            FlowsIn::Single(f) => f.apart,
            FlowsIn::Double(f) => f.apart,
        }
    }

    /// The number of voxels of the grid ([`Flows::voxel_slot`]).
    pub(crate) fn voxels(&self) -> usize {
        match self {
            FlowsIn::Single(f) => f.voxel_slot.len(),
            FlowsIn::Double(f) => f.voxel_slot.len(),
        }
    }

    /// The device of the flows.
    pub(crate) fn device(&self) -> &CudaDevice {
        match self {
            FlowsIn::Single(f) => &f.device,
            FlowsIn::Double(f) => &f.device,
        }
    }

    /// The precision of the flows.
    pub(crate) fn precision(&self) -> Precision {
        match self {
            FlowsIn::Single(_) => Precision::Single,
            FlowsIn::Double(_) => Precision::Double,
        }
    }

    /// The device addresses of the arrays the observation reads.
    pub(crate) fn arrays(&self) -> FlowArrays {
        fn of<R: Real>(f: &Flows<R>) -> FlowArrays {
            let s = f.device.stream();
            FlowArrays {
                voxel_slots: address(&f.voxel_slots, s),
                word: address(&f.word, s),
                node_slots: address(&f.node_slots, s),
                node_storage: address(&f.node_storage, s),
                slots: f.cells as u64,
            }
        }
        match self {
            FlowsIn::Single(f) => of(f),
            FlowsIn::Double(f) => of(f),
        }
    }

    /// Whether `self` and `other` are the same flows.
    pub(crate) fn same(&self, other: &FlowsIn) -> bool {
        match (self, other) {
            (FlowsIn::Single(a), FlowsIn::Single(b)) => Arc::ptr_eq(a, b),
            (FlowsIn::Double(a), FlowsIn::Double(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

impl DeviceFlows {
    /// The flows of the transport through `problem` with the perfusion `perfusion` on `device`
    /// ([`crate::perfusion::solve_on_device`]), in the perfusion's precision: the cells sorted by
    /// pressure, their depths in the upwind graph, the wavefronts and the slots, and per slot the
    /// flows `g (p_v - p_w)` of its faces in double rounded to `REAL` once, its well links and held
    /// links, its continuity residual net of its volume source, and the source where the perfusion
    /// has one ([`DevicePerfusion::upload`]); per node its in-flows. The sweep finds the well
    /// links at each use the way `links` says: from their compact table by slot, built here
    /// (wherever the table holds the plan's wells, [`crate::cuda::memory::can_table_well_links`];
    /// else walking the bins), or walking the bins of the wells' balls, each way with the same
    /// bits; a run takes the way its early check chose
    /// ([`crate::cuda::memory::ensure_run_fits`]). The conductances are freed once the flows are
    /// built: of the perfusion the flows keep nothing but, in the trees mode, the voxels'
    /// pressures, from which the sweep finds the links' flows.
    ///
    /// Errors: [`VoxelError::Contract`] for a perfusion that is not that of `problem` (its arrays'
    /// lengths, its volume source's bits), wells beside held voxels and a node without a finite
    /// positive volume; [`VoxelError::Capacity`] naming the card for more voxels, cells, nodes or
    /// boundary faces in its slab (the whole grid on one card) than the device's 32-bit indices
    /// inside a slab hold ([`check_sizes`]), before anything is built; [`VoxelError::Memory`] where
    /// the build does not fit the device's free memory; [`VoxelError::Cycle`] for a flow against
    /// the pressures, naming its cells as the host's order does; [`VoxelError::Cuda`] where NVRTC
    /// or the driver fail.
    pub fn build(
        problem: &PerfusionProblem,
        perfusion: DevicePerfusion,
        device: &CudaDevice,
        links: VoxelWellLinks,
    ) -> Result<DeviceFlows, VoxelError> {
        let start = Instant::now();
        let inner = match perfusion.precision {
            Precision::Single => {
                FlowsIn::Single(Arc::new(Flows::build(problem, perfusion, device, links)?))
            }
            Precision::Double => {
                FlowsIn::Double(Arc::new(Flows::build(problem, perfusion, device, links)?))
            }
        };
        let build_time = start.elapsed().as_secs_f64();
        log::debug!("the transport's plan on the device in {build_time:.3} s");
        Ok(DeviceFlows { inner, build_time })
    }

    /// The precision of the flows, and of every transport on them.
    pub fn precision(&self) -> Precision {
        match &self.inner {
            FlowsIn::Single(_) => Precision::Single,
            FlowsIn::Double(_) => Precision::Double,
        }
    }

    /// The number of wavefronts of the sweep.
    pub fn depth(&self) -> usize {
        match &self.inner {
            FlowsIn::Single(f) => f.wavefronts.len(),
            FlowsIn::Double(f) => f.wavefronts.len(),
        }
    }

    /// The kernel launches of a step of an advected field's sweep on the flows, the nodes of the
    /// step's graph its wavefronts and passes take ([`crate::cuda::memory::sweep_graph_bytes`]):
    /// with the trees apart a launch per wavefront of the tissue, one per 256 wavefronts of each
    /// phase of the trees, one per part of the tissue's wavefronts summed before it and the pass
    /// after; in the one chain a launch per wavefront and one more.
    pub fn launches(&self) -> u64 {
        match &self.inner {
            FlowsIn::Single(f) => super::gpu::step_launches(f),
            FlowsIn::Double(f) => super::gpu::step_launches(f),
        }
    }

    /// With the trees apart from the tissue (the host's [`super::TreesApart`]) the first
    /// wavefront of the tissue and of the draining trees, the inflow trees' before them; `None`
    /// where the sweep keeps the trees in the one chain.
    pub fn apart(&self) -> Option<[usize; 2]> {
        self.inner.apart()
    }

    /// The number of cells: the tissue cells, then the nodes.
    pub fn cells(&self) -> usize {
        match &self.inner {
            FlowsIn::Single(f) => f.cells,
            FlowsIn::Double(f) => f.cells,
        }
    }

    /// The wall time of the build in s.
    pub fn build_time(&self) -> f64 {
        self.build_time
    }

    /// The way the flows come by the well links, their compact table or the bins walked;
    /// `None` without wells.
    pub fn well_links(&self) -> Option<VoxelWellLinks> {
        self.inner.well_links()
    }

    /// The counts its buffers hold beside its plan's sizes: the balls' tasks and the nodes'
    /// in-flows, and how the sweep finds the well links
    /// ([`crate::cuda::memory::flows_buffers`]).
    pub fn counts(&self) -> FlowCounts {
        match &self.inner {
            FlowsIn::Single(f) => f.counts,
            FlowsIn::Double(f) => f.counts,
        }
    }
}

/// The edges of each node in the order of its row (the edges' order), each with its other node
/// and the flow into the node (the host's plan's `into`: `+q` at the edge's `b`, `-q` at its
/// `a`, a flow of 0 or none `+0` at `b`); and the roots of each node with their flow into it.
struct NodeRows {
    edge_start: Vec<u32>,
    edge_other: Vec<u32>,
    edge_into: Vec<f64>,
    root_start: Vec<u32>,
    root_flow: Vec<f64>,
    /// The root of each entry of `root_flow`.
    root_of: Vec<u32>,
}

impl NodeRows {
    /// The rows of the nodes of `problem` with the edges' flows `edge_flow` and the roots'
    /// `root_flow`.
    fn new(problem: &PerfusionProblem, edge_flow: &[f64], root_flow: &[f64]) -> NodeRows {
        let graph = &problem.graph;
        let nodes = graph.nodes.len();
        let mut edge_start = vec![0u32; nodes + 1];
        for e in &graph.edges {
            edge_start[e.a as usize + 1] += 1;
            edge_start[e.b as usize + 1] += 1;
        }
        for n in 0..nodes {
            edge_start[n + 1] += edge_start[n];
        }
        let mut next = edge_start.clone();
        let entries = edge_start[nodes] as usize;
        let (mut edge_other, mut edge_into) = (vec![0u32; entries], vec![0.0; entries]);
        for (e, edge) in graph.edges.iter().enumerate() {
            let q = edge_flow[e];
            let q = if q.is_nan() || q == 0.0 { 0.0 } else { q };
            for (node, other, into) in [(edge.a, edge.b, -q), (edge.b, edge.a, q)] {
                let at = &mut next[node as usize];
                edge_other[*at as usize] = other;
                edge_into[*at as usize] = into;
                *at += 1;
            }
        }
        let mut root_start = vec![0u32; nodes + 1];
        for r in &graph.roots {
            root_start[r.node as usize + 1] += 1;
        }
        for n in 0..nodes {
            root_start[n + 1] += root_start[n];
        }
        let mut next = root_start.clone();
        let mut flows = vec![0.0; graph.roots.len()];
        let mut root_of = vec![0u32; graph.roots.len()];
        for (r, root) in graph.roots.iter().enumerate() {
            let at = &mut next[root.node as usize];
            flows[*at as usize] = root_flow[r];
            root_of[*at as usize] = r as u32;
            *at += 1;
        }
        NodeRows {
            edge_start,
            edge_other,
            edge_into,
            root_start,
            root_flow: flows,
            root_of,
        }
    }
}

/// What decides whether the trees sweep apart from the tissue on the device (the host's
/// [`super::TreesApart`]): the phase of each node, 0 for an inflow tree's (A, P), 2 for a draining
/// tree's (V, B; [`super::order::phase_of`]), the node of each well, and whether an edge runs
/// into a node from a node of a later phase.
struct Phases {
    /// The phase of each node.
    phase: Vec<u8>,
    /// The node of each well.
    well_nodes: Vec<u32>,
    /// Whether an edge's flow runs into a node from a node of a later phase.
    edges_against: bool,
}

/// A well's flags (`plan.cu`'s `row_counts`): a link flows into its node, a link flows out of it.
const INTO_NODE: u32 = 1;
const OUT_OF_NODE: u32 = 2;

impl Phases {
    /// The phases of the nodes of `problem` with the nodes' rows `rows`.
    fn of(problem: &PerfusionProblem, rows: &NodeRows) -> Phases {
        let phase: Vec<u8> = (problem.graph.nodes.iter())
            .map(|n| {
                if crate::partition::swept_before(n.tree) {
                    0
                } else {
                    2
                }
            })
            .collect();
        let edges_against = (0..phase.len()).any(|n| {
            let edges = rows.edge_start[n] as usize..rows.edge_start[n + 1] as usize;
            edges
                .into_iter()
                .any(|e| rows.edge_into[e] > 0.0 && phase[rows.edge_other[e] as usize] > phase[n])
        });
        Phases {
            phase,
            well_nodes: problem.wells.wells().iter().map(|w| w.node).collect(),
            edges_against,
        }
    }

    /// Whether the trees sweep apart with the wells' flags `flags`: no edge runs against the
    /// phases, no link into an inflow tree's node and none out of a draining tree's.
    fn apart(&self, flags: &[u32]) -> bool {
        !self.edges_against
            && (flags.iter().zip(&self.well_nodes)).all(|(&f, &n)| match self.phase[n as usize] {
                0 => f & INTO_NODE == 0,
                _ => f & OUT_OF_NODE == 0,
            })
    }
}

/// Errors: [`VoxelError::Contract`] with `message`.
fn invalid(message: String) -> VoxelError {
    VoxelError::Contract(ContractError::Invalid(message))
}

/// The held tags of `problem` that are outflows ([`crate::problem::HeldBoundary::inflow`]), bit
/// `tag - 1` each: the held links whose diffusion the build sets to 0.
///
/// Errors: [`VoxelError::Contract`] for more held boundaries than the 64 bits hold.
fn outflow_bits(problem: &PerfusionProblem) -> Result<u64, VoxelError> {
    if problem.held.len() > 64 {
        return Err(invalid(format!(
            "{} held boundaries: the device's plan takes at most 64",
            problem.held.len()
        )));
    }
    Ok((problem.held.iter().enumerate())
        .filter(|(_, held)| !held.inflow)
        .fold(0, |bits, (n, _)| bits | 1 << n))
}

/// The checks of `problem` and `perfusion` before a build ([`DeviceFlows::build`]): the sizes of
/// its plan, with the perfusion's source.
///
/// Errors: those of [`DeviceFlows::build`] but the memory's, the cycles' and the driver's.
fn check(problem: &PerfusionProblem, perfusion: &DevicePerfusion) -> Result<PlanSizes, VoxelError> {
    let grid = &problem.grid;
    let graph = &problem.graph;
    let voxels = grid.len();
    let nodes = graph.nodes.len();
    let has_held = !problem.held_tag.is_empty();
    if !problem.wells.is_empty() && has_held {
        return Err(invalid(
            "a problem with both wells and held voxels: the transport takes the one or the other"
                .into(),
        ));
    }
    let alike = perfusion.voxels == voxels
        && perfusion.node_pa.len() == nodes
        && perfusion.edge_flow.len() == graph.edges.len()
        && perfusion.root_flow.len() == graph.roots.len();
    if !alike {
        return Err(invalid(
            "the perfusion on the device is not that of the transport's problem: its \
                 voxels, nodes, edges or roots differ from the problem's"
                .into(),
        ));
    }
    let bits = (perfusion.volume_source.as_ref()).and_then(|source| source.voxels.as_ref());
    if let Some(bits) = bits
        && bits.len() != voxels.div_ceil(64)
    {
        return Err(invalid(format!(
            "the volume source of the perfusion on the device has bits for {} voxels in its \
             words of 64, the problem's {voxels} voxels need {} words",
            64 * bits.len(),
            voxels.div_ceil(64)
        )));
    }
    for (n, node) in graph.nodes.iter().enumerate() {
        let s = node.volume_um3;
        if !(s.is_finite() && s > 0.0) {
            return Err(invalid(format!(
                "the vessel node {n} of tree {} has the lumen volume {s} um^3: a cell of the \
                     transport needs a finite volume > 0",
                node.tree.letter()
            )));
        }
    }
    let sizes = PlanSizes {
        source: perfusion.volume_source.is_some(),
        ..PlanSizes::of(problem)
    };
    check_sizes(&sizes)?;
    Ok(sizes)
}

/// Checks that a plan of `sizes` on one card ([`DeviceFlows::build`]) has its indices within
/// their widths, from its sizes alone: a run checks it before its perfusion.
///
/// Every index that grows with the well links, the balls' rows, their segments, the bins'
/// entries or the balls' tasks is 64-bit and needs no check: a compact table's starts, the starts
/// of the links into the balls' nodes per row, the bins' offsets and a task's node's first task
/// (`BallTaskArg`), a wavefront's first task. The indices
/// that stay 32-bit, each checked here or bounded by what is:
///
/// - the slots (the cells) and the voxels inside the card's slab (`one_card_slab`), with the
///   nodes' ids after the voxels below `NONE` (`u32::MAX`), the sorted positions' and the slots'
///   "none"; the boundary faces below `NONE` too, which a held record's first indexes;
/// - the nodes below `BALL` (2^30), the bit of a slot's word above a node's index;
/// - the voxels' Morton keys, 21 bits an axis (`check_morton`);
/// - the threads of a wavefront's launch, its cells, a warp per task of its nodes' balls and the
///   next wavefront's staged cells, bounded by the plan's cells, tasks (a 32nd of the boxes' rows
///   and one per well, in either precision) and staged cells together, in whole blocks of a
///   wavefront's threads: at most `u32::MAX - WAVEFRONT_THREADS + 1`;
/// - per ball, its box's rows and segments of a row, a row's voxels and samples from the ball's
///   first (`BallRow`, a 32-bit offset of its sample counts checked as the wells are made), a
///   task's chunk of 32 rows and a node's tasks: each relative to one ball or node;
/// - the wells and a node's wells, the bins' wells: counted in terminals.
///
/// Errors: [`VoxelError::Capacity`] naming card 0's slab where a 32-bit index would not hold.
pub fn check_sizes(sizes: &PlanSizes) -> Result<(), VoxelError> {
    one_card_slab(sizes.dims)?;
    // An id per voxel and node, below the sorted positions' NONE.
    let ids = sizes.voxels.saturating_add(sizes.nodes);
    if ids >= u64::from(NONE) {
        return Err(too_many("voxels and nodes", ids, u64::from(NONE)));
    }
    if sizes.cells >= u64::from(NONE) {
        return Err(too_many("cells", sizes.cells, u64::from(NONE)));
    }
    if sizes.nodes >= u64::from(BALL) {
        return Err(too_many("transport nodes", sizes.nodes, u64::from(BALL)));
    }
    // The Morton keys of the voxels, which order each wavefront, take 21 bits of an index.
    super::order::check_morton(sizes.dims)?;
    // The cells' slots and voxels are below NONE with the ids; the boundary faces' indices, a held
    // record's first among them, too.
    if sizes.boundary_faces >= u64::from(NONE) {
        let count = sizes.boundary_faces;
        return Err(too_many("boundary faces", count, u64::from(NONE)));
    }
    // A wavefront's launch indexes its threads in 32 bits: its cells, a warp per task of its
    // nodes' balls and the next wavefront's staged cells, each at most the plan's, in blocks of
    // WAVEFRONT_THREADS, whose last thread (`blockIdx.x * WAVEFRONT_THREADS + threadIdx.x`) must
    // stay below 2^32 too.
    let threads = (sizes.cells.next_multiple_of(32))
        .saturating_add(ball_tasks(sizes).saturating_mul(32))
        .saturating_add(stage_stride(sizes));
    let most = u64::from(u32::MAX - WAVEFRONT_THREADS + 1);
    if threads > most {
        return Err(too_many(
            "threads of a wavefront's launch (its cells, 32 per task of its balls, the next \
             wavefront's staged cells, in whole blocks)",
            threads,
            most,
        ));
    }
    Ok(())
}

impl<'a> Builder<'a> {
    /// The builder on `device` with the kernels compiled in `precision`.
    ///
    /// Errors: [`VoxelError::Cuda`] where NVRTC or the driver fail.
    fn new(device: &'a CudaDevice, precision: Precision) -> Result<Builder<'a>, VoxelError> {
        let scan_items = scan_items();
        let radix_items = format!("-DRADIX_ITEMS={RADIX_ITEMS}");
        let flags = [scan_items.as_str(), radix_items.as_str()];
        let source = format!(
            "{REDUCE}\n{}\n{}\n{SCAN}\n{SOURCE}",
            wells_source(),
            held_links_source()
        );
        let module = device.module("plan", &source, precision, &flags)?;
        let function = |name: &str| module.function(name);
        let k = Kernels {
            scan: Scan::of(&module)?,
            radix_counts: function("radix_counts")?,
            radix_scatter: function("radix_scatter")?,
            cell_flags: function("cell_flags")?,
            cell_ids: function("cell_ids")?,
            depths: function("depths")?,
            depths_apart: function("depths_apart")?,
            apart_levels: function("apart_levels")?,
            cycle_of: function("cycle_of")?,
            level_max: function("level_max")?,
            no_slots: function("no_slots")?,
            slots_of: function("slots_of")?,
            held_masks: function("held_masks")?,
            held_firsts: function("held_firsts")?,
            tissue_flows: function("tissue_flows")?,
            tissue_rows: function("tissue_rows")?,
            table_counts: function("table_counts")?,
            table_fill: function("table_fill")?,
            row_counts: function("row_counts")?,
            node_rows: function("node_rows")?,
            brick_residual: function("brick_residual")?,
            split_pressures: function("split_pressures")?,
            row_voxels: function("row_voxels")?,
        };
        Ok(Builder { device, k })
    }
}

/// The problem's arrays on the device the build reads: what the kernels' argument points at
/// before the build's own arrays.
struct Inputs {
    /// The samples in the lumen of each voxel, of which its tissue fraction follows.
    lumen: Buffer<u8>,
    /// The held tag of each voxel, where the problem has held voxels.
    held: Option<Buffer<u8>>,
    /// The keys and distances of a lobule's wall faces, where it has some
    /// ([`PerfusionProblem::wall_faces`]).
    walls: Option<(Buffer<u64>, Buffer<f32>)>,
    wells: Option<DeviceWells>,
    well_p: Buffer<f64>,
    node_p: Buffer<f64>,
    edge_start: Buffer<u32>,
    edge_other: Buffer<u32>,
    edge_into: Buffer<f64>,
    root_start: Buffer<u32>,
    root_flow: Buffer<f64>,
    node_well_start: Option<Buffer<u32>>,
    node_wells: Option<Buffer<u32>>,
}

/// The order of the sweep: the slot of each voxel (in `index`, [`NONE`] for no cell) and of each
/// node, and the wavefronts.
struct Order {
    /// The slot of each voxel, and one past the last.
    index: Buffer<u32>,
    /// The slot of each node.
    node_slot_d: Buffer<u32>,
    /// The slot of each node, on the host.
    node_slot: Vec<u32>,
    /// The first slot of each wavefront, and the end of the last.
    offsets: Vec<u32>,
    /// The cells.
    cells: usize,
    /// With the trees apart the first wavefront of the tissue and of the draining trees
    /// ([`Flows::apart`]); `None` for the one chain.
    apart: Option<[usize; 2]>,
    /// The flags of each well (`plan.cu`'s `row_counts`, INTO_NODE and OUT_OF_NODE), `None`
    /// without wells.
    into_node: Option<Buffer<u32>>,
}

/// The flows of the slots' faces and the boundary faces.
struct Faces<R: Real> {
    flow: Buffer<R>,
    bound_cell: Buffer<u32>,
    bound_of: Buffer<u32>,
    bound_flow: Buffer<R>,
    bound_weight: Buffer<f64>,
    /// The records of the held links (held voxels alone, [`Flows::held_links`]).
    held_links: Option<Buffer<u32>>,
    /// The boundary faces in the order the totals sum them in.
    order: Vec<u32>,
    /// The key of each held link ([`super::plan::held_link_key`]).
    keys: Vec<u64>,
    /// The boundary faces: the held links, then the roots.
    count: usize,
    /// The first boundary of the roots, after the held voxels'.
    first_root: usize,
}

/// The slots' rows: their words, voxels and continuity residuals.
struct Rows<R: Real> {
    word: Buffer<u32>,
    voxel: Buffer<u32>,
    residual: Buffer<R>,
}

/// The volume source of the tissue cells of the flows: per voxel a bit, set where the voxel has
/// the source (every bit where the perfusion's source has none, [`VolumeSource::voxels`]), and
/// its rate. A tissue cell's source is `rate t volume` in double rounded to `REAL` where its
/// voxel's bit is set, `t` its tissue fraction and `volume` the voxel's (`common.cuh`'s
/// `volume_source`, the host's [`VolumeSource::at`]): the build takes it into the continuity
/// residuals, the sweep into the out-flows.
pub(crate) struct FlowSource {
    /// The voxels' bits, the bit `v % 64` of the word `v / 64` the voxel `v`'s.
    pub(crate) voxels: Buffer<u64>,
    /// The volume added per s and um^3 of tissue in 1/s.
    pub(crate) rate_per_s: f64,
    /// The volume of a voxel in um^3.
    pub(crate) volume: f64,
}

impl FlowSource {
    /// The volume source `source` of a grid of `voxels` voxels of `volume` um^3 on `device`.
    ///
    /// Errors: [`VoxelError::Cuda`] where an allocation or a copy fails.
    fn upload(
        device: &CudaDevice,
        source: &VolumeSource,
        voxels: usize,
        volume: f64,
    ) -> Result<FlowSource, VoxelError> {
        let bits = match source.voxels.as_deref() {
            Some(bits) => Buffer::from_host(device, bits)?,
            None => Buffer::from_host(device, &vec![u64::MAX; voxels.div_ceil(64).max(1)])?,
        };
        Ok(FlowSource {
            voxels: bits,
            rate_per_s: source.rate_per_s,
            volume,
        })
    }
}

impl Builder<'_> {
    /// The problem's arrays of `problem` on the device, with the nodes' rows `rows` and the
    /// nodes' pressures `node_pa`, into `a`.
    ///
    /// Errors: [`VoxelError::Cuda`] where an allocation or a copy fails.
    fn inputs(
        &self,
        a: &mut PlanArg,
        problem: &PerfusionProblem,
        rows: &NodeRows,
        node_pa: &[f64],
    ) -> Result<Inputs, VoxelError> {
        let (device, s) = (self.device, self.stream());
        let nodes = problem.graph.nodes.len();
        let held = if problem.held_tag.is_empty() {
            None
        } else {
            Some(Buffer::from_host(device, &problem.held_tag)?)
        };
        let walls = if problem.wall_faces.is_empty() {
            None
        } else {
            let keys: Vec<u64> = problem.wall_faces.iter().map(|w| w.key).collect();
            let theta: Vec<f32> = problem.wall_faces.iter().map(|w| w.theta).collect();
            Some((
                Buffer::from_host(device, &keys)?,
                Buffer::from_host(device, &theta)?,
            ))
        };
        let well_p: Vec<f64> = (problem.wells.wells().iter())
            .map(|w| node_pa[w.node as usize])
            .collect();
        let (node_well_start, node_wells) = if problem.wells.is_empty() {
            (None, None)
        } else {
            let (start, wells) = problem.wells.by_node(nodes);
            (
                Some(Buffer::from_host(device, &start)?),
                Some(Buffer::from_host(device, &wells)?),
            )
        };
        let inputs = Inputs {
            lumen: Buffer::from_host(device, problem.fractions.lumen_samples())?,
            held,
            walls,
            wells: DeviceWells::new(device, &problem.wells)?,
            well_p: Buffer::from_host(device, &well_p)?,
            node_p: Buffer::from_host(device, node_pa)?,
            edge_start: Buffer::from_host(device, &rows.edge_start)?,
            edge_other: Buffer::from_host(device, &rows.edge_other)?,
            edge_into: Buffer::from_host(device, &rows.edge_into)?,
            root_start: Buffer::from_host(device, &rows.root_start)?,
            root_flow: Buffer::from_host(device, &rows.root_flow)?,
            node_well_start,
            node_wells,
        };
        let opt = |buffer: &Option<Buffer<u32>>| buffer.as_ref().map_or(0, |b| address(b, s));
        a.lumen = address(&inputs.lumen, s);
        a.held = inputs.held.as_ref().map_or(0, |b| address(b, s));
        if let Some((keys, theta)) = &inputs.walls {
            a.wall_key = address(keys, s);
            a.wall_theta = address(theta, s);
            a.walls = problem.wall_faces.len() as u64;
        }
        a.outflow = outflow_bits(problem)?;
        a.node_p = address(&inputs.node_p, s);
        a.well_p = address(&inputs.well_p, s);
        a.edge_start = address(&inputs.edge_start, s);
        a.edge_other = address(&inputs.edge_other, s);
        a.edge_into = address(&inputs.edge_into, s);
        a.root_start = address(&inputs.root_start, s);
        a.root_flow = address(&inputs.root_flow, s);
        a.node_well_start = opt(&inputs.node_well_start);
        a.node_wells = opt(&inputs.node_wells);
        a.wells = (inputs.wells.as_ref()).map_or_else(WellsArg::default, |w| w.arg(s));
        Ok(inputs)
    }

    /// The order of the sweep of the cells of `a` (phase 1): the cells sorted by pressure
    /// descending, each cell's depth in the upwind graph by ticket in that order, the cells by
    /// depth, each wavefront's by the Morton keys of their voxels and then the nodes ascending
    /// (the host's [`super::SweepOrder`]), the slots. The pressures `pressure` and `node_pa` and
    /// the grid's `dims` name the cells of a flow against the pressures; `wells` and `rows` are
    /// the problem's wells and their boxes' rows.
    ///
    /// With the trees apart (the host's [`super::TreesApart`]) the inflow trees' nodes come
    /// first, then the tissue, then the draining trees' nodes, each cell's depth within its phase
    /// (`apart.phase`, per node); the order keeps the one chain where a flow runs against the
    /// phases: an edge from a later phase's node (`apart.edges_against`), a link of an inflow
    /// tree's well into its node or of a draining tree's well out of it (the wells' flags,
    /// `row_counts`, of the wells' nodes `apart.well_nodes`).
    ///
    /// Errors: [`VoxelError::Cycle`] for a flow against the pressures; [`VoxelError::Cuda`]
    /// where an allocation, a launch or a copy fails.
    fn order(
        &self,
        a: &mut PlanArg,
        pressure: &Buffer<f64>,
        node_pa: &[f64],
        dims: [usize; 3],
        (wells, rows): (usize, usize),
        apart: &Phases,
    ) -> Result<Order, VoxelError> {
        let (device, s) = (self.device, &self.stream().clone());
        let (voxels, nodes) = (a.voxels as usize, a.nodes as usize);
        let ordering = Instant::now();
        let index = Buffer::<u32>::zeros(device, voxels + 1)?;
        a.index = address(&index, s);
        launch!(s, self.k.cell_flags, linear(voxels + 1, THREADS), &*a)?;
        self.scan(a.index, voxels as u64 + 1)?;
        let tissue_cells = self.read(&index, voxels, "the tissue cells")? as usize;
        let cells = tissue_cells + nodes;
        a.tissue_cells = tissue_cells as u64;
        a.cells = cells as u64;
        let ids = voxels + nodes;
        let values = [
            Buffer::<u32>::zeros(device, cells)?,
            Buffer::zeros(device, cells)?,
        ];
        let v0 = address(&values[0], s);
        launch!(s, self.k.cell_ids, linear(ids, THREADS), &*a, &v0)?;
        let sorted = self.sort(
            a,
            SortBy::Pressure,
            [&values[0], &values[1]],
            cells as u64,
            8,
        )?;
        // The order's peak with the first sort: the values and their scratch. The scratch is
        // given back for the depths' pass, which holds the balls' voxels.
        device.synchronize()?;
        device.note_free_memory()?;
        let [first, second] = values;
        let values = if sorted == 0 {
            drop(second);
            first
        } else {
            drop(first);
            second
        };
        let sort_time = ordering.elapsed().as_secs_f64();

        // The wells' flags, which decide whether the trees sweep apart, and with the trees in the
        // one chain the depths, by ticket in the sorted order, after the voxels of each ball's
        // links whose flow runs into its node.
        let deepening = Instant::now();
        let level = Buffer::<u32>::zeros(device, ids)?;
        a.level = address(&level, s);
        let into_node = match wells {
            0 => None,
            _ => Some(Buffer::<u32>::zeros(device, wells)?),
        };
        a.into_node = into_node.as_ref().map_or(0, |b| address(b, s));
        // Per row of the wells' boxes its links into the node counted, their 64-bit starts
        // scanned: the links grow with the balls past 32 bits (set 10000 trees at 100 um).
        let start = match wells {
            0 => None,
            _ => Some(Buffer::<u64>::zeros(device, rows + 1)?),
        };
        let cfg = LaunchConfig {
            grid_dim: (wells as u32, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        if let Some(start) = &start {
            let st = address(start, s);
            launch!(s, self.k.row_counts, cfg, &*a, &st)?;
        }
        let flags = match &into_node {
            Some(into) => download(device, into, 0..wells, "the flags of the wells")?,
            None => Vec::new(),
        };
        let apart_d = match apart.apart(&flags) {
            true => Some(Buffer::from_host(device, &apart.phase)?),
            false => None,
        };
        let (ball_start, ball_voxels) = match (&apart_d, start) {
            (None, Some(start)) => {
                let st = address(&start, s);
                self.k.scan.run_wide(device, st, rows as u64 + 1)?;
                let what = "the links into the balls' nodes";
                let links = download(device, &start, rows..rows + 1, what)?[0];
                let links = usize::try_from(links).map_err(|_| {
                    VoxelError::Cuda(format!(
                        "{links} links into the nodes pass the host's words"
                    ))
                })?;
                let voxels = Buffer::<u32>::zeros(device, links)?;
                let vo = address(&voxels, s);
                launch!(s, self.k.row_voxels, cfg, &*a, &st, &vo)?;
                (Some(start), Some(voxels))
            }
            _ => (None, None),
        };
        let (bs, bv) = (
            ball_start.as_ref().map_or(0, |b| address(b, s)),
            ball_voxels.as_ref().map_or(0, |b| address(b, s)),
        );
        let cycle = Buffer::from_host(device, &[NONE])?;
        let ticket = Buffer::<u32>::zeros(device, 1)?;
        a.cycle = address(&cycle, s);
        let by_pressure = address(&values, s);
        let (n, t) = (cells as u64, address(&ticket, s));
        let cfg = linear(cells, THREADS);
        match &apart_d {
            Some(phase) => {
                let ph = address(phase, s);
                launch!(s, self.k.depths_apart, cfg, &*a, &by_pressure, &n, &t, &ph)?;
            }
            None => launch!(s, self.k.depths, cfg, &*a, &by_pressure, &n, &t, &bs, &bv)?,
        }
        let first = self.read(&cycle, 0, "the first flow against the pressures")?;
        if first != NONE {
            let out = Buffer::<u64>::zeros(device, 2)?;
            let o = address(&out, s);
            launch!(
                s,
                self.k.cycle_of,
                linear(1, 32),
                &*a,
                &by_pressure,
                &first,
                &o
            )?;
            let what = "the cells of a flow against the pressures";
            let ids = download(device, &out, 0..2, what)?;
            let (down, up) = (ids[0], ids[1]);
            let pa = |id: u64| -> Result<f64, VoxelError> {
                let id = id as usize;
                if id < voxels {
                    Ok(download(device, pressure, id..id + 1, "a pressure")?[0])
                } else {
                    Ok(node_pa[id - voxels])
                }
            };
            return Err(VoxelError::Cycle {
                up: name(up, voxels as u64, dims),
                down: name(down, voxels as u64, dims),
                up_pa: pa(up)?,
                down_pa: pa(down)?,
            });
        }
        // No kernel after the depths reads the first flow against the pressures.
        drop(cycle);
        a.cycle = 0;
        let partial = Buffer::<u32>::zeros(device, EXTREMUM_BLOCKS as usize)?;
        let cfg = LaunchConfig {
            grid_dim: (EXTREMUM_BLOCKS, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        // With the trees apart the voxels' deepest (the tissue's wavefronts), else every cell's.
        let counted = if apart_d.is_some() { voxels } else { ids };
        let (l, all, pa) = (a.level, counted as u64, address(&partial, s));
        launch!(s, self.k.level_max, cfg, &l, &all, &pa)?;
        // The depths' peak: the balls' voxels.
        device.synchronize()?;
        device.note_free_memory()?;
        let deepest = (download(device, &partial, 0..EXTREMUM_BLOCKS as usize, "the depth")?)
            .into_iter()
            .max()
            .unwrap_or(0) as usize;
        drop((ball_start, ball_voxels, partial));
        let (depth, apart_fronts) = match &apart_d {
            Some(phase) => {
                // Each phase's wavefronts: the inflow trees' and the draining trees' from their
                // nodes' flags, the tissue's the voxels' deepest; then each phase's after the
                // earlier phases'.
                let what = "the depths of the nodes";
                let node_levels = download(device, &level, voxels..voxels + nodes, what)?;
                let mut fronts = [0usize, deepest, 0];
                for (n, &l) in node_levels.iter().enumerate() {
                    let p = usize::from(apart.phase[n]);
                    fronts[p] = fronts[p].max(l as usize);
                }
                let first = [0, fronts[0], fronts[0] + fronts[1]];
                let (ph, tissue, draining) = (address(phase, s), first[1] as u32, first[2] as u32);
                launch!(
                    s,
                    self.k.apart_levels,
                    linear(ids, THREADS),
                    &*a,
                    &ph,
                    &tissue,
                    &draining
                )?;
                (first[2] + fronts[2], Some([first[1], first[2]]))
            }
            None => (deepest, None),
        };
        drop(apart_d);
        let depth_time = deepening.elapsed().as_secs_f64();

        // The cells by depth, each wavefront's in the order of the cells: the slots.
        let listing = Instant::now();
        let passes = (usize::BITS - depth.saturating_sub(1).leading_zeros()).div_ceil(8);
        let starts = Buffer::<u32>::zeros(device, depth + 1)?;
        let node_slot_d = Buffer::<u32>::zeros(device, nodes)?;
        a.node_slot = address(&node_slot_d, s);
        // The cells by the Morton keys of their voxels, the nodes after them ascending: the order
        // of the depths' sort's ties (`super::order::spatial_order`).
        let values = [values, Buffer::zeros(device, cells)?];
        let v0 = address(&values[0], s);
        launch!(s, self.k.cell_ids, linear(ids, THREADS), &*a, &v0)?;
        let by_key = self.sort(
            a,
            SortBy::Morton,
            [&values[0], &values[1]],
            n,
            morton_passes(dims),
        )?;
        let [keyed, scratch] = [&values[by_key], &values[1 - by_key]];
        let at = match self.sort(a, SortBy::Depth, [keyed, scratch], n, passes)? {
            0 => by_key,
            _ => 1 - by_key,
        };
        device.synchronize()?;
        device.note_free_memory()?;
        launch!(s, self.k.no_slots, linear(voxels, THREADS), &*a)?;
        let (va, st) = (address(&values[at], s), address(&starts, s));
        launch!(
            s,
            self.k.slots_of,
            linear(cells, THREADS),
            &*a,
            &va,
            &n,
            &st
        )?;
        let mut offsets = download(device, &starts, 0..depth, "the wavefronts")?;
        offsets.push(cells as u32);
        let node_slot = download(device, &node_slot_d, 0..nodes, "the nodes' slots")?;
        drop(level);
        a.level = 0;
        let list_time = listing.elapsed().as_secs_f64();
        log::info!(
            "the transport's order on the device: {cells} cells sorted in {sort_time:.3} s, \
             {depth} wavefronts in {depth_time:.3} s, listed in {list_time:.3} s"
        );
        Ok(Order {
            index,
            node_slot_d,
            node_slot,
            offsets,
            cells,
            apart: apart_fronts,
            into_node,
        })
    }

    /// The flows of the slots' faces of `a` and its boundary faces (phase 2): the held links of
    /// `problem` with held voxels (and their records), then its roots of the flows `root_flow` at
    /// the slots of their nodes `node_slot`.
    ///
    /// Errors: [`VoxelError::Cuda`] where an allocation, a launch or a copy fails.
    fn faces<R: Real>(
        &self,
        a: &mut PlanArg,
        problem: &PerfusionProblem,
        root_flow: &[f64],
        node_slot: &[u32],
    ) -> Result<Faces<R>, VoxelError> {
        let (device, s) = (self.device, &self.stream().clone());
        let voxels = a.voxels as usize;
        let has_held = !problem.held_tag.is_empty();
        let mut held_links = None;
        let mut links = 0;
        if has_held {
            let groups = voxels.div_ceil(HELD_GROUP as usize);
            let records = Buffer::<u32>::zeros(device, 8 * groups.max(1))?;
            a.held_links = address(&records, s);
            let counts = Buffer::<u32>::zeros(device, groups + 1)?;
            let c = address(&counts, s);
            launch!(s, self.k.held_masks, linear(groups + 1, THREADS), &*a, &c)?;
            self.scan(c, groups as u64 + 1)?;
            let g = groups as u64;
            launch!(s, self.k.held_firsts, linear(groups, THREADS), &*a, &c, &g)?;
            links = self.read(&counts, groups, "the held links")? as usize;
            held_links = Some(records);
        }
        let first_root = if has_held { problem.held.len() } else { 0 };
        let roots = problem.graph.roots.len();
        let count = links + roots;
        let mut faces = Faces {
            flow: Buffer::<R>::zeros(device, 3 * a.cells as usize)?,
            bound_cell: Buffer::zeros(device, count)?,
            bound_of: Buffer::zeros(device, count)?,
            bound_flow: Buffer::zeros(device, count)?,
            bound_weight: Buffer::zeros(device, count)?,
            held_links,
            order: Vec::new(),
            keys: Vec::new(),
            count,
            first_root,
        };
        // The held links' keys, read back for their order and given back with the phase.
        let keys = Buffer::<u64>::zeros(device, links.max(1))?;
        a.bound_cell = address(&faces.bound_cell, s);
        a.bound_of = address(&faces.bound_of, s);
        a.bound_flow = address(&faces.bound_flow, s);
        a.bound_weight = address(&faces.bound_weight, s);
        a.bound_key = address(&keys, s);
        a.flow = address(&faces.flow, s);
        launch!(s, self.k.tissue_flows, linear(voxels, THREADS), &*a)?;
        device.synchronize()?;
        device.note_free_memory()?;
        let keys = download(device, &keys, 0..links, "the held links' keys")?;
        a.bound_key = 0;
        faces.order = boundary_order(&keys, count);
        faces.keys = keys;
        // The roots after the held links, from the host.
        if roots > 0 {
            let cell: Vec<u32> = (problem.graph.roots.iter())
                .map(|r| node_slot[r.node as usize])
                .collect();
            let of: Vec<u32> = (0..roots).map(|r| (first_root + r) as u32).collect();
            let q: Vec<R> = root_flow.iter().map(|&q| R::from_f64(q)).collect();
            let range = links..count;
            let copy = |e| cuda_error("the roots to the device", e);
            let cells = &mut faces.bound_cell.slice.slice_mut(range.clone());
            s.memcpy_htod(&cell, cells).map_err(copy)?;
            let of_d = &mut faces.bound_of.slice.slice_mut(range.clone());
            s.memcpy_htod(&of, of_d).map_err(copy)?;
            let flow = &mut faces.bound_flow.slice.slice_mut(range);
            s.memcpy_htod(&q, flow).map_err(copy)?;
        }
        Ok(faces)
    }

    /// The residuals of the slots `residual` in the order of the bricks of a grid of `dims`
    /// voxels with `nodes` nodes ([`Flows::residual`]): `slots` the voxels' slots, the nodes'
    /// and each brick's first cell ([`Flows::brick_first`]).
    ///
    /// Errors: [`VoxelError::Cuda`] where an allocation or the launch fails.
    fn brick_residual<R: Real>(
        &self,
        dims: [usize; 3],
        nodes: usize,
        slots: [&Buffer<u32>; 3],
        residual: &Buffer<R>,
    ) -> Result<Buffer<R>, VoxelError> {
        let (device, s) = (self.device, self.stream());
        let out = Buffer::<R>::zeros(device, residual.slice.len())?;
        let bricks = reduce::brick_count(dims);
        let [voxel_slot, node_slot, brick_first] = slots.map(|b| address(b, s));
        let [nx, ny, nz] = dims.map(|n| n as u64);
        let counts = [bricks as u64, nodes as u64];
        let (from, to) = (address(residual, s), address(&out, s));
        // A warp per brick, then a warp per LANES nodes.
        launch!(
            s,
            self.k.brick_residual,
            linear(LANES * (bricks + nodes.div_ceil(LANES)), THREADS),
            &nx,
            &ny,
            &nz,
            &counts[0],
            &counts[1],
            &voxel_slot,
            &node_slot,
            &brick_first,
            &from,
            &to
        )?;
        Ok(out)
    }

    /// The rows of the tissue cells of `a` (phase 3): each slot's word, voxel and residual, net
    /// of the volume source `source` where the perfusion has one.
    ///
    /// Errors: [`VoxelError::Cuda`] where an allocation or a launch fails.
    fn rows<R: Real>(
        &self,
        a: &mut PlanArg,
        source: Option<&FlowSource>,
    ) -> Result<Rows<R>, VoxelError> {
        let (device, s) = (self.device, self.stream());
        let cells = a.cells as usize;
        let rows = Rows {
            word: Buffer::<u32>::zeros(device, cells)?,
            voxel: Buffer::zeros(device, cells)?,
            residual: Buffer::<R>::zeros(device, cells)?,
        };
        a.word = address(&rows.word, s);
        a.voxel = address(&rows.voxel, s);
        a.residual = address(&rows.residual, s);
        a.source_voxels = source.map_or(0, |q| address(&q.voxels, s));
        a.rate = source.map_or(0.0, |q| q.rate_per_s);
        a.volume = source.map_or(0.0, |q| q.volume);
        launch!(
            s,
            self.k.tissue_rows,
            linear(a.voxels as usize, THREADS),
            &*a
        )?;
        a.source_voxels = 0;
        Ok(rows)
    }

    /// The sweep's compact table of the well links of the tissue cells of `a` with `wells` wells
    /// by slot: per slot (of `cells` and the end) a 64-bit start, per link its well above 8 bits
    /// and its voxel's samples inside the ball below (`plan.cu`'s `table_fill`), the wells in
    /// their order.
    ///
    /// Errors: [`VoxelError::Capacity`] for `wells` wells or more than a table holds
    /// ([`check_table`]); [`VoxelError::Cuda`] where an allocation, a launch or a copy fails.
    fn table(&self, a: &PlanArg, cells: usize, wells: usize) -> Result<CompactLinks, VoxelError> {
        check_table(wells as u64)?;
        let (device, s) = (self.device, &self.stream().clone());
        let voxels = a.voxels as usize;
        let start = Buffer::<u64>::zeros(device, cells + 1)?;
        let at = address(&start, s);
        launch!(s, self.k.table_counts, linear(voxels, THREADS), a, &at)?;
        self.k.scan.run_wide(device, at, cells as u64 + 1)?;
        let mut total = [0u64];
        (s.memcpy_dtoh(&start.slice.slice(cells..), &mut total))
            .map_err(|e| cuda_error("the count of the well links", e))?;
        device.synchronize()?;
        let links = usize::try_from(total[0]).map_err(|_| {
            VoxelError::Cuda(format!("{} well links pass the host's words", total[0]))
        })?;
        let entry = Buffer::<u32>::zeros(device, links)?;
        let e = address(&entry, s);
        launch!(s, self.k.table_fill, linear(voxels, THREADS), a, &at, &e)?;
        Ok(CompactLinks { start, entry })
    }
}

/// The first of each brick's tissue cells in the order of the bricks of a grid of `dims` voxels
/// ([`Flows::brick_first`]), the voxels' slots `voxel_slot` ([`NONE`] for no cell), and after the
/// last brick the tissue cells: the bricks' cells counted on the threads of the rayon pool.
fn brick_firsts(dims: [usize; 3], voxel_slot: &[u32]) -> Vec<u32> {
    let bricks = reduce::brick_count(dims) as u64;
    let counts: Vec<u32> = (0..bricks)
        .into_par_iter()
        .map(|brick| {
            let cells =
                reduce::brick_voxels(dims, brick).filter(|&v| voxel_slot[v as usize] != NONE);
            // The slots are 32-bit: the cells number fewer than 2^32.
            cells.count() as u32
        })
        .collect();
    let mut first = Vec::with_capacity(counts.len() + 1);
    let mut at = 0u32;
    first.push(at);
    for count in counts {
        at += count;
        first.push(at);
    }
    first
}

/// The wavefronts of the slots by wavefront `offsets`, and the tasks of the nodes `balls` whose
/// balls flow into them (at their slots `node_slot`): per ball and well a task per 32 of its
/// box's rows, in the order of the balls' slots; none where not `tasked`.
fn wavefronts(
    problem: &PerfusionProblem,
    offsets: &[u32],
    balls: &[bool],
    node_slot: &[u32],
    tasked: bool,
) -> (Vec<Wavefront>, Vec<BallTaskArg>) {
    let (node_well_start, node_wells) = problem.wells.by_node(balls.len());
    let mut ball_nodes: Vec<(u32, u32)> = (0..balls.len())
        .filter(|&n| tasked && balls[n])
        .map(|n| (node_slot[n], n as u32))
        .collect();
    ball_nodes.sort_unstable();
    let depth = offsets.len() - 1;
    let mut tasks: Vec<BallTaskArg> = Vec::new();
    let mut wavefronts = Vec::with_capacity(depth);
    let (mut next_ball, mut ball) = (0, 0u32);
    for d in 0..depth {
        let (start, end) = (offsets[d], offsets[d + 1]);
        let task_first = tasks.len();
        while next_ball < ball_nodes.len() && ball_nodes[next_ball].0 < end {
            let (slot, n) = ball_nodes[next_ball];
            let first = tasks.len();
            let n = n as usize;
            for &well in &node_wells[node_well_start[n] as usize..node_well_start[n + 1] as usize] {
                let chunks = problem.wells.box_rows(well as usize).div_ceil(32) as u32;
                tasks.extend((0..chunks).map(|chunk| BallTaskArg {
                    first: first as u64,
                    slot,
                    well,
                    chunk,
                    count: 0,
                    ball,
                    unused: 0,
                }));
            }
            let count = (tasks.len() - first) as u32;
            (tasks[first..].iter_mut()).for_each(|t| t.count = count);
            ball += 1;
            next_ball += 1;
        }
        wavefronts.push(Wavefront {
            start,
            cells: end - start,
            task_first: task_first as u64,
            tasks: (tasks.len() - task_first) as u32,
        });
    }
    (wavefronts, tasks)
}

/// The in-flows of the nodes of the rows `rows` (the slots of the nodes `node_slot`, the roots'
/// boundaries from `first_root`): per node the edges whose flow runs into it, then its roots';
/// where each node's start, where its roots' start, the upwind slot or boundary and the flow of
/// each.
fn node_in_flows<R: Real>(
    rows: &NodeRows,
    node_slot: &[u32],
    first_root: usize,
) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<R>) {
    let nodes = node_slot.len();
    let (mut start, mut split) = (Vec::with_capacity(nodes + 1), Vec::with_capacity(nodes));
    let (mut from, mut flow) = (Vec::new(), Vec::new());
    start.push(0u32);
    for n in 0..nodes {
        for e in rows.edge_start[n] as usize..rows.edge_start[n + 1] as usize {
            if rows.edge_into[e] > 0.0 {
                from.push(node_slot[rows.edge_other[e] as usize]);
                flow.push(R::from_f64(rows.edge_into[e]));
            }
        }
        split.push(from.len() as u32);
        for r in rows.root_start[n] as usize..rows.root_start[n + 1] as usize {
            if rows.root_flow[r] > 0.0 {
                from.push((first_root as u32) + rows.root_of[r]);
                flow.push(R::from_f64(rows.root_flow[r]));
            }
        }
        start.push(from.len() as u32);
    }
    (start, split, from, flow)
}

impl<R: Real> Flows<R> {
    /// The flows of `problem` from `perfusion` ([`DeviceFlows::build`]), the well links found
    /// the way `links` says.
    ///
    /// Errors: those of [`DeviceFlows::build`].
    fn build(
        problem: &PerfusionProblem,
        perfusion: DevicePerfusion,
        device: &CudaDevice,
        links: VoxelWellLinks,
    ) -> Result<Flows<R>, VoxelError> {
        let sizes = check(problem, &perfusion)?;
        // The perfusion's pressures and conductances are on the device already.
        let held = perfusion.bytes();
        // The compact table where the run chose it and it holds the plan's wells.
        let room = FlowCounts::room_with(&sizes, links == VoxelWellLinks::Table);
        let table_links = room.table_links;
        device.ensure_fits(
            "the transport's plan",
            plan_build_bytes(&sizes, &room, R::PRECISION).saturating_sub(held),
        )?;
        let b = Builder::new(device, R::PRECISION)?;
        let s = &device.stream().clone();
        let grid = &problem.grid;
        let (voxels, nodes) = (grid.len(), problem.graph.nodes.len());
        let DevicePerfusion {
            pressure,
            conductance,
            node_pa,
            edge_flow,
            root_flow,
            volume_source,
            ..
        } = perfusion;
        let node_rows = NodeRows::new(problem, &edge_flow, &root_flow);
        let mut a = PlanArg {
            voxels: voxels as u64,
            nodes: nodes as u64,
            nx: grid.dims[0] as u64,
            ny: grid.dims[1] as u64,
            nz: grid.dims[2] as u64,
            p: address(&pressure, s),
            g: [0, 1, 2].map(|d| address(&conductance[d], s)),
            ..PlanArg::default()
        };
        let inputs = b.inputs(&mut a, problem, &node_rows, &node_pa)?;

        // 1. The order.
        let well_count = problem.wells.len();
        let well_rows = problem.wells.sizes().rows as usize;
        let phases = Phases::of(problem, &node_rows);
        let order = b.order(
            &mut a,
            &pressure,
            &node_pa,
            grid.dims,
            (well_count, well_rows),
            &phases,
        )?;
        let cells = order.cells;

        // 2. The faces' flows; the conductances are theirs alone.
        let facing = Instant::now();
        let faces = b.faces::<R>(&mut a, problem, &root_flow, &order.node_slot)?;
        drop(conductance);
        a.g = [0; 3];
        device.synchronize()?;
        let face_time = facing.elapsed().as_secs_f64();

        // 3. The rows: the tissue cells', the links into the balls' nodes counted, the nodes'.
        let rowing = Instant::now();
        let source = match &volume_source {
            Some(q) => Some(FlowSource::upload(
                device,
                q,
                voxels,
                grid.voxel_volume_um3(),
            )?),
            None => None,
        };
        let rows = b.rows::<R>(&mut a, source.as_ref())?;
        device.synchronize()?;
        let tissue_time = rowing.elapsed().as_secs_f64();
        let linking = Instant::now();
        // The wells' flags, of the order's.
        let into_node = order.into_node;
        // The compact table of the links by slot where the sweep reads it.
        let table = match inputs.wells.is_some() && table_links {
            true => Some(b.table(&a, cells, well_count)?),
            false => None,
        };
        let into = match &into_node {
            Some(into) => download(device, into, 0..well_count, "the wells into their nodes")?,
            None => Vec::new(),
        };
        let mut balls = vec![false; nodes];
        for (well, &into) in problem.wells.wells().iter().zip(&into) {
            balls[well.node as usize] |= into & INTO_NODE != 0;
        }
        device.synchronize()?;
        let link_time = linking.elapsed().as_secs_f64();
        let noding = Instant::now();
        let single = R::PRECISION == Precision::Single;
        let node_in_flow = if single {
            Some(Buffer::<f32>::zeros(device, nodes)?)
        } else {
            None
        };
        let in_flow = node_in_flow.as_ref().map_or(0, |b| address(b, s));
        // A warp per node, with the flags of the wells into their nodes.
        launch!(s, b.k.node_rows, linear(nodes * 32, THREADS), &a, &in_flow)?;
        device.synchronize()?;
        device.note_free_memory()?;
        drop(into_node);
        a.into_node = 0;
        let node_time = noding.elapsed().as_secs_f64();
        let voxel_slot = download(device, &order.index, 0..voxels, "the voxels' slots")?;
        device.synchronize()?;
        log::info!(
            "the transport's flows on the device: the faces in {face_time:.3} s, the tissue's \
             rows in {tissue_time:.3} s, the well links ({}) in {link_time:.3} s, the nodes' \
             rows in {node_time:.3} s",
            if table_links {
                "their compact table"
            } else {
                "the bins walked"
            }
        );
        // Of the problem's arrays and the pressures the flows keep none, but what the sweep finds
        // the well links with.
        let Inputs {
            lumen,
            held,
            walls,
            wells: device_wells,
            well_p,
            node_p,
            edge_start,
            edge_other,
            edge_into,
            root_start,
            root_flow: root_flow_d,
            node_well_start,
            node_wells,
        } = inputs;
        drop((
            held,
            walls,
            node_p,
            edge_start,
            edge_other,
            edge_into,
            root_start,
            root_flow_d,
        ));
        drop((node_well_start, node_wells));
        // No kernel reads the build's arguments after the nodes' rows: their sizes stay, and
        // every address, of an array freed now or of one the flows keep, is 0.
        a = PlanArg {
            voxels: a.voxels,
            nodes: a.nodes,
            tissue_cells: a.tissue_cells,
            cells: a.cells,
            nx: a.nx,
            ny: a.ny,
            nz: a.nz,
            ..PlanArg::default()
        };
        let found = match device_wells {
            Some(wells) => {
                let gw = if single {
                    let gw: Vec<f32> = (problem.wells.wells().iter())
                        .map(|w| (w.conductance / w.weight) as f32)
                        .collect();
                    Buffer::from_host(device, &gw)?
                } else {
                    Buffer::zeros(device, 1)?
                };
                let balls = if single && table.is_none() {
                    let balls =
                        walk_balls(&problem.grid, &problem.wells, &node_pa, &order.node_slot);
                    Buffer::from_host(device, &balls)?
                } else {
                    Buffer::zeros(device, 1)?
                };
                let table_balls = if single && table.is_some() {
                    let balls = table_balls(problem, &node_pa, &order.node_slot);
                    Buffer::from_host(device, &balls)?
                } else {
                    Buffer::zeros(device, 1)?
                };
                if single {
                    // The pressures as the single precision walk holds them, in place.
                    for (buffer, n) in [(&pressure, voxels), (&well_p, well_count)] {
                        let (at, n) = (address(buffer, s), n as u64);
                        launch!(s, b.k.split_pressures, linear(n as usize, THREADS), &at, &n)?;
                    }
                }
                let lumen = match single {
                    true => {
                        drop(lumen);
                        Buffer::zeros(device, 1)?
                    }
                    false => lumen,
                };
                Some(FoundLinks {
                    wells,
                    lumen,
                    well_p,
                    gw,
                    balls,
                    table,
                    table_balls,
                    pressure,
                    walk: Buffer::zeros(device, 1)?,
                })
            }
            None => {
                drop((lumen, well_p, pressure));
                None
            }
        };

        // 4. The residuals in the order of the bricks, which the sweeps' compensation reads.
        let brick_first = brick_firsts(grid.dims, &voxel_slot);
        let bricked = brick_first.last().copied().unwrap_or(0) as u64;
        if bricked != a.tissue_cells {
            return Err(VoxelError::Cuda(format!(
                "the bricks of the grid hold {bricked} tissue cells, the device's slots {}",
                a.tissue_cells
            )));
        }
        let brick_first = Buffer::from_host(device, &brick_first)?;
        // In single precision each cell books its own compensation in the sweep: by slot.
        let residual = if single {
            rows.residual
        } else {
            let bricked = b.brick_residual(
                grid.dims,
                nodes,
                [&order.index, &order.node_slot_d, &brick_first],
                &rows.residual,
            )?;
            drop(rows.residual);
            bricked
        };

        // The wavefronts and the balls' tasks, the nodes' in-flows, on the host. In single
        // precision the tissue cells book their links into the nodes, which have no tasks.
        // With the trees apart the tasks run in the pass after the tissue (`balls_after`), all at
        // once: no wavefront holds them.
        let (mut wavefronts, tasks) =
            wavefronts(problem, &order.offsets, &balls, &order.node_slot, !single);
        if order.apart.is_some() {
            for w in &mut wavefronts {
                (w.task_first, w.tasks) = (0, 0);
            }
        }
        let task_count = tasks.len() as u64;
        let summed = match order.apart {
            Some([tissue, draining]) if well_count > 0 => {
                let fronts = &wavefronts[tissue..draining];
                let largest = fronts.iter().map(|w| u64::from(w.cells)).max().unwrap_or(0);
                let cells = u64::from(order.offsets[draining] - order.offsets[tissue]);
                summed_slots(cells, largest, table_links)
            }
            _ => 0,
        };
        let link_of = match found {
            Some(mut found) => {
                let walk = WalkArg {
                    p: address(&found.pressure, s),
                    lumen: if single { 0 } else { address(&found.lumen, s) },
                    well_p: address(&found.well_p, s),
                    node_slots: address(&order.node_slot_d, s),
                    gw: if single { address(&found.gw, s) } else { 0 },
                    balls: match single && found.table.is_none() {
                        true => address(&found.balls, s),
                        false => 0,
                    },
                    link_start: found.table.as_ref().map_or(0, |t| address(&t.start, s)),
                    link_entry: found.table.as_ref().map_or(0, |t| address(&t.entry, s)),
                    table_balls: match single && found.table.is_some() {
                        true => address(&found.table_balls, s),
                        false => 0,
                    },
                    reach: if single {
                        walk_reach(problem)
                    } else {
                        [0.0; 2]
                    },
                    wells: found.wells.arg(s),
                };
                (s.memcpy_htod(&[walk], &mut found.walk.slice))
                    .map_err(|e| cuda_error("the walk of the balls to the device", e))?;
                Some(Box::new(found))
            }
            None => None,
        };
        let wells = match link_of {
            Some(links) => {
                let rows: Vec<u32> = (0..well_count)
                    .map(|i| problem.wells.box_rows(i) as u32)
                    .collect();
                let (node_well_start, node_wells) = problem.wells.by_node(nodes);
                Some(FlowWells {
                    links,
                    rows: Buffer::from_host(device, &rows)?,
                    node_start: Buffer::from_host(device, &node_well_start)?,
                    node_wells: Buffer::from_host(device, &node_wells)?,
                    task_count: tasks.len(),
                    tasks: Buffer::from_host(device, &tasks)?,
                    count: well_count,
                })
            }
            None => None,
        };
        let (node_start, node_split, node_from, node_flow) =
            node_in_flows::<R>(&node_rows, &order.node_slot, faces.first_root);
        let largest = wavefronts
            .iter()
            .map(|w| u64::from(w.cells))
            .max()
            .unwrap_or(1);
        let counts = FlowCounts {
            tasks: task_count,
            in_flows: node_from.len() as u64,
            table_links: table_links && wells.is_some(),
            summed,
            stage: stage_stride(&sizes).min(largest.max(1)),
        };
        let storage: Vec<f64> = problem.graph.nodes.iter().map(|n| n.volume_um3).collect();
        let node_storage_single = if single {
            let storage: Vec<f32> = storage.iter().map(|&x| x as f32).collect();
            Some(Buffer::from_host(device, &storage)?)
        } else {
            None
        };
        let what = "the boundary faces";
        let bound_of_host = download(device, &faces.bound_of, 0..faces.count, what)?;
        // The run's one pyramid, once the build's scratch is given back.
        device.ensure_fits(OUTPUT_PART, output_bytes(&sizes))?;
        let pyramid = Pyramid::new(
            device,
            R::PRECISION,
            contracts::level_dims(grid.dims),
            address(&order.index, s),
            address(&rows.word, s),
        )?;
        let flows = Flows {
            device: device.clone(),
            cells,
            nodes,
            boundaries: faces.first_root + problem.graph.roots.len(),
            word: rows.word,
            voxel: rows.voxel,
            held_links: faces.held_links,
            flow: faces.flow,
            residual,
            brick_first,
            source,
            sinks_carried: Mutex::new(Vec::new()),
            node_storage: Buffer::from_host(device, &storage)?,
            node_storage_single,
            node_in_flow,
            wells,
            node_start: Buffer::from_host(device, &node_start)?,
            node_split: Buffer::from_host(device, &node_split)?,
            node_from: Buffer::from_host(device, &node_from)?,
            node_flow: Buffer::from_host(device, &node_flow)?,
            node_slots: order.node_slot_d,
            bound_cell: faces.bound_cell,
            bound_of: faces.bound_of,
            bound_flow: faces.bound_flow,
            bound_weight: faces.bound_weight,
            bound_of_host,
            bound_order: faces.order,
            bound_keys: faces.keys,
            voxel_slots: order.index,
            voxel_slot,
            node_slot: order.node_slot,
            cell_slots: OnceLock::new(),
            wavefronts,
            apart: order.apart,
            pyramid,
            sizes,
            counts,
            _released: Released(device.clone()),
        };
        // The build's scratch back to the device before a transport allocates its state.
        device.release_memory()?;
        Ok(flows)
    }

    /// The compact table of the well links by slot that the sweep reads with `found`, made on
    /// the device from the voxels' slots, their tissue fractions in their slots' words (`word`,
    /// each slot's) and the wells' balls where the sweep walks the bins instead (`None` where the
    /// flows hold it): what a readback of the flows compares with the host's plan
    /// ([`DeviceFlows::view`]).
    ///
    /// Errors: [`VoxelError::Cuda`] where NVRTC, an allocation, a launch or a copy fails.
    fn walked_table(
        &self,
        found: &FoundLinks,
        wells: usize,
        word: &[u32],
    ) -> Result<Option<CompactLinks>, VoxelError> {
        if found.table.is_some() {
            return Ok(None);
        }
        // Each voxel's samples in the lumen from its slot's tissue fraction `1 - m / SAMPLES`,
        // exact in float, all of them where the voxel is no cell.
        let samples = crate::fractions::SAMPLES as f32;
        let lumen: Vec<u8> = (self.voxel_slot.par_iter())
            .map(|&slot| match slot {
                NONE => samples as u8,
                slot => (samples - slot_tissue(word[slot as usize]) * samples) as u8,
            })
            .collect();
        let lumen = Buffer::from_host(&self.device, &lumen)?;
        let b = Builder::new(&self.device, R::PRECISION)?;
        let s = self.device.stream();
        let [nx, ny, nz] = self.sizes.dims.map(|n| n as u64);
        let a = PlanArg {
            voxels: self.sizes.voxels,
            nodes: self.nodes as u64,
            tissue_cells: (self.cells - self.nodes) as u64,
            cells: self.cells as u64,
            nx,
            ny,
            nz,
            lumen: address(&lumen, s),
            index: address(&self.voxel_slots, s),
            wells: found.wells.arg(s),
            ..PlanArg::default()
        };
        Ok(Some(b.table(&a, self.cells, wells)?))
    }

    /// The flow into its cell of each boundary face in um^3/s as the device holds it.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    pub(crate) fn boundary_flows(&self) -> Result<Vec<f64>, VoxelError> {
        let faces = self.bound_of_host.len();
        let flows = download(
            &self.device,
            &self.bound_flow,
            0..faces,
            "the boundary's flows",
        )?;
        Ok(flows.iter().map(|q| q.to_f64()).collect())
    }

    /// The slot of each cell: the tissue cells in the order of their voxels, then the nodes;
    /// built on the first call and kept, 4 bytes per cell of host memory.
    pub(crate) fn cell_slots(&self) -> &[u32] {
        self.cell_slots.get_or_init(|| {
            let mut slots: Vec<u32> = (self.voxel_slot.par_iter())
                .copied()
                .filter(|&s| s != NONE)
                .collect();
            slots.extend_from_slice(&self.node_slot);
            slots
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Fractions;

    #[test]
    fn the_walk_takes_each_balls_centre_from_its_well() {
        // Two balls of 60 um on voxels of 10 um, their wells' centres off the voxels' centres:
        // each entry of the bins holds its well's centre in voxels from its bin's corner, the
        // point the ball's rows and samples were found from, whatever graph the problem has.
        let grid = Grid::new([[0.0; 3], [400.0, 300.0, 300.0]], 10.0).unwrap();
        let tissue = Fractions::from_lumen_samples(vec![0; grid.len()]).unwrap();
        let points = [[155.0, 150.0, 143.0], [281.5, 97.25, 200.0]];
        let wells = Wells::of_balls(
            &grid,
            &tissue,
            60.0,
            &[(0, points[0], 1.0), (1, points[1], 2.0)],
        );
        let balls = walk_balls(&grid, &wells, &[0.0, 0.0], &[7, 9]);
        assert_eq!(balls.len(), wells.bins.wells.len());
        let edge = f64::from(wells.bins.edge);
        let [nx, ny, _] = wells.bins.dims.map(|n| n as usize);
        let mut at = 0;
        for (b, range) in wells.bins.offsets.windows(2).enumerate() {
            let corner = [b % nx, b / nx % ny, b / (nx * ny)].map(|n| n as f64 * edge);
            for &w in &wells.bins.wells[range[0] as usize..range[1] as usize] {
                let ball = &balls[at];
                assert_eq!(ball.ball, w);
                let centre = wells.wells()[w as usize].centre_um;
                assert_eq!(centre, points[w as usize]);
                let want: [f32; 3] =
                    std::array::from_fn(|a| (centre[a] / grid.voxel_um - corner[a]) as f32);
                assert_eq!(ball.centre, want, "bin {b}, ball {w}");
                at += 1;
            }
        }
        assert!(at >= 2, "both balls binned");
    }

    /// The size `sweep.cu` asserts of its struct `name` (`static_assert(sizeof(name) == N`).
    fn kernel_size(name: &str) -> usize {
        let source = include_str!("../../kernels/sweep.cu");
        let assert = format!("static_assert(sizeof({name}) == ");
        let at = source.find(&assert).expect("the kernels assert the size") + assert.len();
        let digits: String = source[at..]
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        digits.parse().expect("a size")
    }

    #[test]
    fn the_task_record_is_64_bit_where_it_grows() {
        // A task's node's first task grows with the balls' rows: 64-bit, its first field, and the
        // record is the size the kernels assert of theirs.
        assert_eq!(std::mem::offset_of!(BallTaskArg, first), 0);
        assert_eq!(std::mem::size_of::<BallTaskArg>(), kernel_size("BallTask"));
        assert_eq!(std::mem::size_of::<BallTaskArg>() as u64, BALL_TASK_BYTES);
    }
}
