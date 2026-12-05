//! The multirate transport on a CUDA device: the CPU's scheme ([`super::cpu`]) step for step,
//! its concentrations, stages, predictions, ceilings and fluxes in the precision's `REAL` on the
//! device; each cell's sum of its fluxes, its register, continuity residual and update in double,
//! rounded to `REAL` once, toward zero (`kernels/transport.cu`, compiled without fused
//! multiply-adds), the amount the rounding left out, of the update's sign, kept in the cell's
//! register for its next step and counted in the amounts: in single precision no amount
//! is lost to the floats' rounding, which a cell an ulp below its upstream neighbour would
//! otherwise lose at every step; the amounts that cross the boundary and the compensation's
//! amount summed in double.
//!
//! The cells are in a slot per voxel and per node ([`super::layout`]): a tissue cell finds its
//! tissue faces by the grid's strides, each kept at its lower voxel with its signed flow and its
//! flux from its lower voxel to its upper one, and computes their diffusive conductances and its
//! storage from the tissue fractions; the edges and the well links (the explicit faces) and the
//! boundary faces keep their cells, the cells with any a compressed row of links to them. One
//! launch computes the fluxes of a level's faces, then each cell of the level sums the fluxes of
//! its faces in the order of the plan's row. No value is written by two threads, every sum runs
//! in a fixed order and no atomic adds a float: a run gives the same bits on every run of the
//! same build on the same device.
//!
//! A base step has `2 (2^(max + 1) - 1)` events, the start and the end of each interval of each
//! level, of two and three launches; 2555 launches at the 8 levels above level 0 of set 10 at 1000
//! um, most of them over a few cells of the fine levels. The launches of the finer levels' events
//! are captured once into a CUDA graph of at most [`super::layout::GRAPH_LEVELS`] levels (the
//! whole base step where it has no more), which each base step launches once per interval of the
//! level above its first, the coarser levels' events launched one by one around it: a graph takes
//! some 7 KB of device memory per kernel, 4.5 GB for the 655000 of a base step of 17 levels. The
//! step lengths of the levels and the inflow concentrations of the boundaries at each event,
//! which change from one base step to the next, are read from the device, written before each
//! base step; each launch of the graph reads the substep and the event it starts at from the
//! device. The boundary faces' inflow and outflow and the compensation's amount (per block of
//! cells) stay on the device as compensated sums, read when asked for. Each kernel takes the
//! transport's device arrays and constants as one struct ([`ArraysArg`]) and what a launch is
//! of as another ([`StepArg`]), so no list of arguments can drift from the kernels' parameters.

use std::sync::{Arc, Mutex};

use cudarc::driver::{
    CudaFunction, CudaGraph, CudaStream, DevicePtr, DeviceRepr, LaunchConfig, PushKernelArg, sys,
};

use rayon::prelude::*;

use super::cpu::capacities;
use super::layout::{
    Event, Layout, Slots, events, graph_events, graph_level, slot_bytes, tissue_flows,
};
use super::plan::{NONE, TransportPlan};
use crate::VoxelError;
use crate::cuda::memory::{Buffer, TransportCounts, transport_bytes, transport_part};
use crate::cuda::wells::{DeviceWells, WellsArg, wells_source};
use crate::cuda::{
    CudaDevice, DOT_BLOCKS, DOT_THREADS, Real, TRANSPORT_THREADS, cuda_error, linear,
};
use crate::perfusion::balance::Neumaier;

/// The source of the transport's kernels, compiled per precision.
const SOURCE: &str = include_str!("../../kernels/transport.cu");

/// The highest level a transport on a CUDA device takes: a base step has `2 (2^(max + 1) - 1)`
/// events, some 260 000 at level 16.
pub const LEVELS_LIMIT: u8 = 16;

/// Checks that the levels of `plan` are within [`LEVELS_LIMIT`].
///
/// Errors: [`VoxelError::Levels`] naming the cells above it and the longest base step within it.
fn check_levels(plan: &TransportPlan) -> Result<(), VoxelError> {
    let levels = &plan.levels;
    if levels.max <= LEVELS_LIMIT {
        return Ok(());
    }
    Err(VoxelError::Levels {
        cells: levels.cell.iter().filter(|&&l| l > LEVELS_LIMIT).count(),
        needed: u32::from(levels.max),
        cap: u32::from(LEVELS_LIMIT),
        limit: "a CUDA device (its events of a base step double with each level)",
        dt_max: plan.longest_dt(u32::from(LEVELS_LIMIT)),
    })
}

/// Launches the kernel `$f` on `$stream` with the launch configuration `$cfg` and the arguments
/// `$arg`.
macro_rules! launch {
    ($stream:expr, $f:expr, $cfg:expr, $($arg:expr),+ $(,)?) => {{
        let mut builder = $stream.launch_builder(&$f);
        $(builder.arg($arg);)+
        // SAFETY: the arguments match the kernel's parameters in number, type and order (the
        // structs [`ArraysArg`] and [`StepArg`] those of the kernels, field for field, their sizes
        // asserted on both sides), and its buffers hold every value it reads and writes: the
        // counts passed are within the layout's ranges, which index the buffers allocated from
        // the same counts, and the pointers are of the transport's buffers, alive while it is.
        unsafe { builder.launch($cfg) }
            .map(|_| ())
            .map_err(|e| cuda_error(concat!("the kernel ", stringify!($f)), e))
    }};
}

/// The grid of the voxels as the kernels take it (`kernels/transport.cu`'s `Grid`): their
/// number, the stride along y and along z.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct GridArg {
    /// The voxels.
    voxels: u64,
    /// The voxels along x.
    nx: u64,
    /// The voxels of a layer along z.
    layer: u64,
}

// SAFETY: plain old data of the kernels' `Grid`, field for field.
unsafe impl DeviceRepr for GridArg {}

/// The cells a kernel over a level runs over (`kernels/transport.cu`'s `Cells`): the level's
/// plain cells, its linked cells of short and long rows, the plain cells below it and the linked
/// cells below it of short and long rows.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct CellsArg {
    /// The level's plain cells.
    plain_n: u32,
    /// Where they start in the plain cells.
    plain0: u32,
    /// The level's linked cells of short rows.
    short_n: u32,
    /// Its linked cells of long rows.
    long_n: u32,
    /// Where they start in the linked cells.
    linked0: u32,
    /// The plain cells below the level.
    bplain_n: u32,
    /// Where they start in the plain cells.
    bplain0: u32,
    /// The linked cells below the level of short rows.
    bshort_n: u32,
    /// Those of long rows.
    blong_n: u32,
    /// Where they start in the cells below.
    below0: u32,
}

// SAFETY: plain old data of the kernels' `Cells`, field for field.
unsafe impl DeviceRepr for CellsArg {}

impl CellsArg {
    /// The launch over the cells: a block per [`TRANSPORT_THREADS`] plain cells and per as many
    /// linked cells of short rows, a block per linked cell of a long row (the kernels'
    /// `item_of`); `None` for no cell.
    fn launch(&self) -> Option<LaunchConfig> {
        let t = |n: u32| n.div_ceil(TRANSPORT_THREADS);
        let blocks = t(self.plain_n)
            + t(self.short_n)
            + self.long_n
            + t(self.bplain_n)
            + t(self.bshort_n)
            + self.blong_n;
        (blocks > 0).then_some(LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (TRANSPORT_THREADS, 1, 1),
            shared_mem_bytes: 0,
        })
    }

    /// Without the cells below the level.
    fn own(self) -> CellsArg {
        CellsArg {
            bplain_n: 0,
            bshort_n: 0,
            blong_n: 0,
            ..self
        }
    }

    /// Without the level's own cells.
    fn below(self) -> CellsArg {
        CellsArg {
            plain_n: 0,
            short_n: 0,
            long_n: 0,
            ..self
        }
    }
}

/// The device address of `buffer`'s values.
fn address<T>(buffer: &Buffer<T>, stream: &CudaStream) -> u64 {
    // The context does not track the streams' events (`CudaDevice::open`): the address alone.
    buffer.slice.device_ptr(stream).0
}

/// The device arrays of a transport and its constants, the same for every launch: the kernels'
/// `Arrays`, field for field (the fields' docs on [`Gpu`]'s buffers of the same names).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct ArraysArg {
    /// The grid of the voxels.
    grid: GridArg,
    /// What a tissue cell's storage and a tissue face's diffusive conductance are of the tissue
    /// fractions: the porosity, the volume of a voxel in um^3, and `d * porosity * h` in
    /// um^3/s.
    porosity: f64,
    volume: f64,
    open: f64,
    steps: u64,
    outside: u64,
    cell: u64,
    tissue: u64,
    node_storage: u64,
    plain: u64,
    linked: u64,
    below: u64,
    own_offsets: u64,
    own_links: u64,
    fine_offsets: u64,
    fine_links: u64,
    residual: u64,
    own_rate: u64,
    fine_rate: u64,
    tflow: u64,
    up: u64,
    down: u64,
    far: u64,
    flow: u64,
    diffusive: u64,
    bound_cell: u64,
    bound_of: u64,
    bound_flow: u64,
    bound_diffusive: u64,
    u: u64,
    stage: u64,
    register: u64,
    predicted: u64,
    ceiling: u64,
    tflux: u64,
    flux: u64,
    inflow: u64,
    outflow: u64,
    continuity: u64,
    /// Where the boundary faces' fluxes start in `flux`: the number of explicit faces.
    bound_at: u32,
    /// The number of boundaries.
    boundaries: u32,
    /// The highest level.
    max: u32,
    /// Whether the well links carry their flows (the field is advected).
    advected: u32,
    /// The wells' balls, rows, sample counts and bins (none in the beads mode).
    wells: WellsArg,
    well_pa: u64,
    tissue_pa: u64,
    node_well_start: u64,
    node_wells: u64,
    /// The flux into its node of each row of the wells' boxes, two values per row
    /// ([`WellBuffers::rows`]).
    well_rows: u64,
    level_well_start: u64,
    level_wells: u64,
    entry_block: u64,
    level_block_start: u64,
    block_entry: u64,
    bin_levels: u64,
    well_level: u64,
    /// The threads of a row of a well's box in the faces kernel ([`LevelWells::lanes`]).
    row_lanes: u32,
    /// The struct's padding to 8 bytes.
    pad: u32,
}

// The kernels' `Arrays` asserts the same size, and its kernel `layout` gives the offsets
// ([`LAYOUT`]).
const _: () = assert!(std::mem::size_of::<ArraysArg>() == 520);
const _: () = assert!(std::mem::offset_of!(ArraysArg, steps) == 48);
const _: () = assert!(std::mem::offset_of!(ArraysArg, u) == 248);
const _: () = assert!(std::mem::offset_of!(ArraysArg, bound_at) == 328);
const _: () = assert!(std::mem::offset_of!(ArraysArg, wells) == 344);
const _: () = assert!(std::mem::offset_of!(ArraysArg, node_wells) == 440);

// SAFETY: plain old data of the kernels' `Arrays`, field for field: device addresses as u64.
unsafe impl DeviceRepr for ArraysArg {}

/// What a launch of a kernel of an event is of: the kernels' `Step`, field for field.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct StepArg {
    /// The address of the substep and the event the launch starts at: the graph's base, or 0 and
    /// 0 outside the graph.
    base: u64,
    /// The event's substep from the base's.
    s: u64,
    /// The cells the kernel runs over.
    cells: CellsArg,
    /// The level.
    level: u32,
    /// Whether the event ends the level's interval.
    end: u32,
    /// The event's index from the base's.
    event: u32,
    /// Where the level's explicit faces start.
    face0: u32,
    /// The level's explicit faces.
    n_faces: u32,
    /// Where the level's boundary faces start.
    bound0: u32,
    /// The level's boundary faces.
    n_bound: u32,
    /// The level's first block of the compensation's amounts.
    block0: u32,
}

// The kernels' `Step` asserts the same size, and its kernel `layout` gives the offsets
// ([`LAYOUT`]).
const _: () = assert!(std::mem::size_of::<StepArg>() == 88);
const _: () = assert!(std::mem::offset_of!(StepArg, cells) == 16);
const _: () = assert!(std::mem::offset_of!(StepArg, level) == 56);
const _: () = assert!(std::mem::offset_of!(StepArg, block0) == 84);

/// The offsets the kernel `layout` gives of the fields of the kernels' `Arrays` and `Step`,
/// which NVRTC cannot assert at compile time: those of [`ArraysArg`] and [`StepArg`], asserted
/// above, which [`Gpu::new`] compares them with.
const LAYOUT: [u64; 8] = [48, 248, 328, 344, 440, 16, 56, 84];

// SAFETY: plain old data of the kernels' `Step`, field for field.
unsafe impl DeviceRepr for StepArg {}

/// Where each level's cells and faces are in the device's lists ([`Layout`]'s ranges), which the
/// launches take.
#[derive(Debug, Clone)]
struct Ranges {
    /// [`Layout::face_start`].
    face_start: Vec<u32>,
    /// [`Layout::bound_start`].
    bound_start: Vec<u32>,
    /// [`Layout::plain_start`].
    plain_start: Vec<u32>,
    /// [`Layout::plain_below`].
    plain_below: Vec<u32>,
    /// [`Layout::linked_start`].
    linked_start: Vec<u32>,
    /// [`Layout::linked_long`].
    linked_long: Vec<u32>,
    /// [`Layout::below_start`].
    below_start: Vec<u32>,
    /// [`Layout::below_long`].
    below_long: Vec<u32>,
    /// [`Layout::block_start`].
    block_start: Vec<u32>,
}

impl Ranges {
    /// The ranges of `layout`.
    fn of(layout: &Layout) -> Ranges {
        Ranges {
            face_start: layout.face_start.clone(),
            bound_start: layout.bound_start.clone(),
            plain_start: layout.plain_start.clone(),
            plain_below: layout.plain_below.clone(),
            linked_start: layout.linked_start.clone(),
            linked_long: layout.linked_long.clone(),
            below_start: layout.below_start.clone(),
            below_long: layout.below_long.clone(),
            block_start: layout.block_start.clone(),
        }
    }

    /// The cells of level `l` and those below it.
    fn cells(&self, l: usize) -> CellsArg {
        let (bplain0, bplain_n) = if l > 0 {
            (
                self.plain_below[l - 1],
                self.plain_start[l] - self.plain_below[l - 1],
            )
        } else {
            (0, 0)
        };
        CellsArg {
            plain_n: Layout::count(&self.plain_start, l),
            plain0: self.plain_start[l],
            short_n: self.linked_long[l] - self.linked_start[l],
            long_n: self.linked_start[l + 1] - self.linked_long[l],
            linked0: self.linked_start[l],
            bplain_n,
            bplain0,
            bshort_n: self.below_long[l] - self.below_start[l],
            blong_n: self.below_start[l + 1] - self.below_long[l],
            below0: self.below_start[l],
        }
    }
}

/// What a base step launches, in order: an event's kernels one by one, or the graph from a
/// substep and an event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Launch {
    /// The kernels of the event of this index.
    Event(usize),
    /// The graph, its events moved on to those from the substep `s` and the event `event` (the
    /// index of its first): it holds those of the first interval it covers, from 0.
    Graph {
        /// The substep its events move on by.
        s: u64,
        /// The index of its first event among the base step's.
        event: u64,
    },
}

/// What a base step of `max` levels with the events `events` launches ([`Launch`]): the events
/// of the levels above the graph's one by one, and the graph for each interval of the level
/// above its first (once, for a whole base step, where the graph has every level).
fn launches_of(events: &[Event], max: u32) -> Vec<Launch> {
    let first = graph_level(max);
    let range = graph_events(events, max);
    if first == 0 {
        return vec![Launch::Graph { s: 0, event: 0 }];
    }
    let mut launches = Vec::new();
    let mut inside = false;
    for (e, event) in events.iter().enumerate() {
        if event.level < first {
            launches.push(Launch::Event(e));
            inside = false;
        } else if !inside {
            launches.push(Launch::Graph {
                s: event.s - events[range.start].s,
                event: e as u64,
            });
            inside = true;
        }
    }
    launches
}

/// The kernels of the transport.
struct Kernels {
    /// The fluxes of a level's faces and boundary faces.
    faces: CudaFunction,
    /// The first stage of a level's cells.
    stage_cells: CudaFunction,
    /// The end of the step of a level's cells, the registers of the cells below.
    update_cells: CudaFunction,
    /// The predictions and ceilings at the start of a level's interval.
    predict_cells: CudaFunction,
    /// The substep and the event of a launch of the graph.
    set_base: CudaFunction,
    /// The amount's first pass.
    amount_partial: CudaFunction,
    /// The amount's second pass.
    amount_final: CudaFunction,
}

/// The CUDA graph of the finer levels' events.
struct Graph(CudaGraph);

// SAFETY: the graph is launched only through `&mut Gpu` (`Gpu::step`), never from two threads at
// once, and freed with it: moving it to another thread, or sharing the `Gpu` whose shared
// references never reach it, is what the driver allows of a graph object.
unsafe impl Send for Graph {}
// SAFETY: as for Send: no shared reference to a `Gpu` uses its graph.
unsafe impl Sync for Graph {}

/// The buffers of a reduction of the amount: the partial sums and the sum.
struct Scratch {
    /// The partial sums of the first pass.
    partial: Buffer<f64>,
    /// The sum.
    out: Buffer<f64>,
}

/// The values `values` rounded to `R`.
fn rounded<R: Real>(values: impl Iterator<Item = f64>) -> Vec<R> {
    values.map(R::from_f64).collect()
}

/// The values `per_cell` of the cells of `plan` in their slots: a tissue cell's at its voxel, a
/// node's after the voxels, `empty` in a voxel that is no cell.
fn slotted<T: Copy + Send + Sync>(plan: &TransportPlan, per_cell: &[T], empty: T) -> Vec<T> {
    let mut slots: Vec<T> = (plan.voxel_cell.par_iter())
        .map(|&c| {
            if c == NONE {
                empty
            } else {
                per_cell[c as usize]
            }
        })
        .collect();
    slots.extend_from_slice(&per_cell[plan.tissue_cells..]);
    slots
}

/// A transport on a CUDA device in the precision of `R`.
pub(crate) struct Gpu<R: Real> {
    /// The device.
    device: CudaDevice,
    /// The kernels.
    k: Kernels,
    /// The highest level.
    max: u32,
    /// The voxels, the first slots.
    voxels: usize,
    /// The nodes, the slots after the voxels.
    nodes: usize,
    /// Where each level's cells and faces are in the device's lists.
    ranges: Ranges,
    /// The plan's index of each boundary face in the device's order ([`Layout::bounds`]).
    bounds: Vec<u32>,
    /// The number of blocks whose compensation's amounts are summed apart.
    blocks: usize,
    /// The events of a base step, in order.
    events: Vec<Event>,
    /// What a base step launches.
    launches: Vec<Launch>,
    /// The number of boundaries, the inflow concentrations of each event.
    boundaries: u32,
    /// Whether each level has boundary faces, which read the inflow concentrations.
    bounded: Vec<bool>,
    /// The inflow concentration of each boundary at each event, on the host.
    outside_host: Vec<R>,
    /// The concentration of each slot in mM (0 in an empty one).
    u: Buffer<R>,
    /// The first stage of each cell of the level stepping.
    stage: Buffer<R>,
    /// The register of each cell, in mM um^3, in double; between base steps the amount the
    /// rounding of its last step to `REAL` left out (0 in double).
    register: Buffer<f64>,
    /// The prediction of each cell below the finest level.
    predicted: Buffer<R>,
    /// The ceiling of each cell's reads by the finer level.
    ceiling: Buffer<R>,
    /// The continuity residual of each cell in um^3/s, of the flows in `REAL`, in double.
    residual: Buffer<f64>,
    /// `K / S` of each cell over its faces of its own level, in 1/s.
    own_rate: Buffer<R>,
    /// `K / S` of each cell over its faces of the level above, in 1/s.
    fine_rate: Buffer<R>,
    /// The byte of each slot: its level, its voxel's tissue faces towards `+x`, `+y`, `+z`.
    cell: Buffer<u8>,
    /// The tissue fraction of each voxel's cell (0 for a voxel that is no cell).
    tissue: Buffer<f32>,
    /// The storage of each node in um^3.
    node_storage: Buffer<R>,
    /// The signed flow of each tissue face at its lower voxel, per axis, in um^3/s.
    tflow: Buffer<R>,
    /// The flux of each tissue face from its lower voxel to its upper one, at its lower voxel,
    /// per axis.
    tflux: Buffer<R>,
    /// [`Layout::plain`].
    plain: Buffer<u32>,
    /// [`Layout::linked`].
    linked: Buffer<u32>,
    /// [`Layout::own_offsets`].
    own_offsets: Buffer<u32>,
    /// [`Layout::below`].
    below: Buffer<u32>,
    /// [`Layout::fine_offsets`].
    fine_offsets: Buffer<u32>,
    /// [`Layout::own_links`].
    own_links: Buffer<u32>,
    /// [`Layout::fine_links`].
    fine_links: Buffer<u32>,
    /// The upwind slot of each explicit face.
    up: Buffer<u32>,
    /// The downwind slot of each explicit face.
    down: Buffer<u32>,
    /// The slot behind the upwind slot of each explicit face, `u32::MAX` for none.
    far: Buffer<u32>,
    /// The flow of each explicit face in um^3/s.
    flow: Buffer<R>,
    /// The diffusive conductance of each explicit face in um^3/s.
    diffusive: Buffer<R>,
    /// The slot of each boundary face's cell.
    bound_cell: Buffer<u32>,
    /// The boundary of each boundary face.
    bound_of: Buffer<u32>,
    /// The flow into the cell of each boundary face in um^3/s.
    bound_flow: Buffer<R>,
    /// The diffusive conductance of each boundary face in um^3/s.
    bound_diffusive: Buffer<R>,
    /// The amount that entered through each boundary face, a compensated sum (two doubles).
    inflow: Buffer<f64>,
    /// The amount that left through each boundary face, a compensated sum.
    outflow: Buffer<f64>,
    /// The fluxes of the explicit faces, then of the boundary faces.
    flux: Buffer<R>,
    /// The compensation's amount of each block of cells of each level, a compensated sum.
    continuity: Buffer<f64>,
    /// The step of each level in s.
    steps: Buffer<f64>,
    /// The inflow concentration of each boundary at each event.
    outside: Buffer<R>,
    /// The substep and the event of the graph's launch.
    graph_base: Buffer<u64>,
    /// 0 and 0, the substep and the event of a launch outside the graph.
    zero_base: Buffer<u64>,
    /// The buffers of the amount's reduction.
    scratch: Mutex<Scratch>,
    /// The addresses of the buffers and the constants, as the kernels take them.
    arrays: ArraysArg,
    /// The graph of the finer levels' events.
    graph: Option<Graph>,
    /// The free device memory the capture of the graph took, its instantiation and upload
    /// included.
    graph_memory: u64,
    /// The wells of the trees mode, `None` without.
    wells: Option<WellBuffers>,
}

/// The wells of a transport on the device: their balls ([`DeviceWells`]), the pressures their
/// links' flows follow from, the wells of each node, the fluxes of the rows of their boxes into
/// their nodes, the faces kernel's blocks of those rows ([`LevelWells`]) and the levels of the
/// wells' nodes.
struct WellBuffers {
    /// The balls, rows, sample counts and bins.
    device: DeviceWells,
    /// The pressure of each well's node in Pa.
    well_pa: Buffer<f64>,
    /// Where each node's wells start in `node_wells`, and their end.
    node_start: Buffer<u32>,
    /// The wells of each node.
    node_wells: Buffer<u32>,
    /// The flux into its node over the links of each row of the wells' boxes in a level's event,
    /// in double: of the links of its node's level, then of the level above.
    rows: Buffer<f64>,
    /// [`LevelWells::start`].
    level_start: Buffer<u32>,
    /// [`LevelWells::wells`].
    level_wells: Buffer<u32>,
    /// [`LevelWells::entry_block`].
    entry_block: Buffer<u32>,
    /// [`LevelWells::block_start`].
    block_start: Buffer<u32>,
    /// [`LevelWells::block_entry`].
    block_entry: Buffer<u32>,
    /// The levels of the nodes of the wells of each bin, bit `l` for level `l`.
    bin_levels: Buffer<u32>,
    /// The level of each well's node.
    well_level: Buffer<u8>,
    /// The faces kernel's blocks of the rows of each level, on the host.
    blocks_of_level: Vec<u32>,
    /// [`LevelWells::lanes`].
    lanes: u32,
    /// The pressure of each voxel in Pa, where the field is advected.
    tissue_pa: Option<Buffer<f64>>,
}

impl WellBuffers {
    /// The wells of `plan` on `device`, in the order of [`transport_buffers`]; `None` without.
    fn new(plan: &TransportPlan, device: &CudaDevice) -> Result<Option<WellBuffers>, VoxelError> {
        let Some(wells) = &plan.wells else {
            return Ok(None);
        };
        let Some(on_device) = DeviceWells::new(device, &wells.wells)? else {
            return Ok(None);
        };
        let well_pa = if wells.advected {
            Buffer::from_host(device, &wells.node_pa)?
        } else {
            Buffer::zeros(device, wells.wells.len())?
        };
        let node_start = Buffer::from_host(device, &wells.node_offsets)?;
        let node_wells = Buffer::from_host(device, &wells.node_wells)?;
        let sizes = wells.wells.sizes();
        let rows = Buffer::zeros(device, 2 * sizes.rows as usize)?;
        let of_level = LevelWells::of(plan)?;
        let node_level = |w: usize| {
            let node = wells.wells.wells()[w].node as usize;
            plan.levels.cell[plan.tissue_cells + node]
        };
        let levels: Vec<u8> = (0..wells.wells.len()).map(node_level).collect();
        let bin_levels = wells.wells.bin_levels(|w| levels[w]);
        let blocks_of_level = (of_level.block_start.windows(2))
            .map(|b| b[1] - b[0])
            .collect();
        Ok(Some(WellBuffers {
            device: on_device,
            well_pa,
            node_start,
            node_wells,
            rows,
            level_start: Buffer::from_host(device, &of_level.start)?,
            level_wells: Buffer::from_host(device, &of_level.wells)?,
            entry_block: Buffer::from_host(device, &of_level.entry_block)?,
            block_start: Buffer::from_host(device, &of_level.block_start)?,
            block_entry: Buffer::from_host(device, &of_level.block_entry)?,
            bin_levels: Buffer::from_host(device, &bin_levels)?,
            well_level: Buffer::from_host(device, &levels)?,
            blocks_of_level,
            lanes: of_level.lanes,
            tissue_pa: if wells.advected {
                Some(Buffer::from_host(device, &wells.tissue_pa)?)
            } else {
                None
            },
        }))
    }
}

/// The most threads of a row of a well's box: a warp, whose lanes' sums the kernel adds in a
/// fixed tree.
pub(crate) const ROW_LANES_MAX: u32 = 32;

/// The wells whose rows each level's events sum for their nodes, and the faces kernel's blocks
/// of those rows: the wells whose node is of the level, or of the level below with a link to a
/// voxel of the level ([`crate::transport::levels::Levels::well_above`]), ascending (an entry
/// each), each with the blocks of its box's rows, [`TRANSPORT_THREADS`] / `lanes` rows a block.
pub(crate) struct LevelWells {
    /// Where the entries of each level start in `wells`, and their end (levels + 1 starts).
    pub(crate) start: Vec<u32>,
    /// The well of each entry, padded to two levels per well.
    pub(crate) wells: Vec<u32>,
    /// The first block of each entry from its level's first, padded as `wells`.
    pub(crate) entry_block: Vec<u32>,
    /// Where the blocks of each level start in `block_entry`, and their end (levels + 1 starts).
    pub(crate) block_start: Vec<u32>,
    /// The entry of each block (at least one value).
    pub(crate) block_entry: Vec<u32>,
    /// The threads of a row: the least power of two not below the widest box along x, at most
    /// 32 (a warp).
    pub(crate) lanes: u32,
}

impl LevelWells {
    /// The wells of each level of `plan` with its levels (none without wells).
    ///
    /// Errors: [`VoxelError::Capacity`] where the blocks pass a 32-bit count.
    pub(crate) fn of(plan: &TransportPlan) -> Result<LevelWells, VoxelError> {
        let levels = usize::from(plan.levels.max) + 1;
        let all = plan.wells.as_ref().map_or(&[][..], |w| w.wells.wells());
        let level_of = |w: &crate::Well| plan.levels.cell[plan.tissue_cells + w.node as usize];
        let widest = all.iter().map(|w| w.size[0]).max().unwrap_or(1);
        let lanes = widest.next_power_of_two().clamp(1, ROW_LANES_MAX);
        let per_block = u64::from(TRANSPORT_THREADS / lanes);
        let (mut start, mut block_start) = (Vec::new(), Vec::new());
        let (mut wells, mut entry_block, mut block_entry) = (Vec::new(), Vec::new(), Vec::new());
        for l in 0..levels {
            start.push(wells.len() as u32);
            block_start.push(block_entry.len() as u32);
            let first = block_entry.len();
            for (w, well) in all.iter().enumerate() {
                let kn = usize::from(level_of(well));
                if kn == l || (kn + 1 == l && plan.levels.well_above[w]) {
                    let entry = wells.len() as u32;
                    wells.push(w as u32);
                    entry_block.push((block_entry.len() - first) as u32);
                    let rows = u64::from(well.size[1]) * u64::from(well.size[2]);
                    let blocks = rows.div_ceil(per_block) as usize;
                    block_entry.extend(std::iter::repeat_n(entry, blocks));
                }
            }
            let count = block_entry.len() as u64;
            if count > u64::from(u32::MAX) {
                return Err(VoxelError::Capacity {
                    what: "blocks of the rows of the wells' boxes",
                    count,
                    limit: u64::from(u32::MAX),
                    within: "a 32-bit index holds",
                });
            }
        }
        start.push(wells.len() as u32);
        block_start.push(block_entry.len() as u32);
        wells.resize(2 * all.len(), 0);
        entry_block.resize(2 * all.len(), 0);
        if block_entry.is_empty() {
            block_entry.push(0);
        }
        Ok(LevelWells {
            start,
            wells,
            entry_block,
            block_start,
            block_entry,
            lanes,
        })
    }
}

impl<R: Real> std::fmt::Debug for Gpu<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gpu")
            .field("device", &self.device)
            .field("precision", &R::PRECISION)
            .field("voxels", &self.voxels)
            .field("nodes", &self.nodes)
            .field("levels", &(self.max + 1))
            .field("events", &self.events.len())
            .finish()
    }
}

impl<R: Real> Gpu<R> {
    /// The transport of `plan` on `device`, every cell at the plan's initial concentration, the
    /// finer levels' events captured into a graph.
    ///
    /// Errors: [`VoxelError::Levels`] for more levels than [`LEVELS_LIMIT`], naming the longest
    /// base step within it; [`VoxelError::Capacity`] for more slots or explicit faces than the
    /// device's indices hold; [`VoxelError::Memory`] where the transport does not fit the
    /// device's free memory ([`transport_bytes`]), checked before anything is allocated;
    /// [`VoxelError::Cuda`] where NVRTC or the driver fail.
    pub(crate) fn new(plan: &TransportPlan, device: &CudaDevice) -> Result<Gpu<R>, VoxelError> {
        check_levels(plan)?;
        let counts = TransportCounts::of(plan)?;
        device.ensure_fits(
            &transport_part(&plan.field),
            transport_bytes(&counts, R::PRECISION),
        )?;
        let slots = Slots::new(plan)?;
        let layout = Layout::new(plan, &slots)?;
        // The memory checked is that of the buffers allocated.
        assert_eq!(
            u64::from(layout.block_start[layout.max as usize + 1]),
            counts.blocks,
            "the blocks counted"
        );
        // Without fused multiply-adds, each operation rounds as on the CPU.
        let source = format!("{}\n{SOURCE}", wells_source());
        let module = device.module("transport", &source, R::PRECISION, &["--fmad=false"])?;
        let k = Kernels {
            faces: module.function("faces")?,
            stage_cells: module.function("stage_cells")?,
            update_cells: module.function("update_cells")?,
            predict_cells: module.function("predict_cells")?,
            set_base: module.function("set_base")?,
            amount_partial: module.function("amount_partial")?,
            amount_final: module.function("amount_final")?,
        };
        let voxels = plan.voxel_cell.len();
        let nodes = plan.cells() - plan.tissue_cells;
        let [nx, ny, _] = plan.dims;
        let n_bound = plan.boundary_faces.len();
        let events = events(layout.max);
        let boundaries = plan.boundaries.len();
        let bounded = (0..=layout.max as usize)
            .map(|l| Layout::count(&layout.bound_start, l) > 0)
            .collect();
        // The buffers in the order of `transport_buffers`, each host array built just before its
        // copy and dropped after it.
        let initial = R::from_f64(plan.initial);
        let zero = R::from_f64(0.0);
        let values: Vec<R> = slotted(plan, &vec![initial; plan.cells()], zero);
        let u = Buffer::from_host(device, &values)?;
        let stage = Buffer::zeros(device, voxels + nodes)?;
        let register = Buffer::zeros(device, voxels + nodes)?;
        let predicted = Buffer::from_host(device, &values)?;
        drop(values);
        let ceiling = Buffer::from_host(device, &vec![R::from_f64(f64::INFINITY); voxels + nodes])?;
        // The continuity residual of the flows as the device holds them: in double the plan's,
        // in single that of the rounded flows, whose residual differs from the plan's by their
        // rounding, so a constant field stays constant to the sums' rounding.
        let residual = plan.net_outflows_of(|q| R::from_f64(q).to_f64());
        let residual = Buffer::from_host(device, &slotted(plan, &residual, 0.0))?;
        let (own_rate, fine_rate) = capacities(plan);
        let rates = |values: Vec<f64>| -> Result<Buffer<R>, VoxelError> {
            let values: Vec<R> = rounded(values.into_iter());
            Buffer::from_host(device, &slotted(plan, &values, zero))
        };
        let own_rate = rates(own_rate)?;
        let fine_rate = rates(fine_rate)?;
        let cell = Buffer::from_host(device, &slot_bytes(plan))?;
        let tissue: Vec<f32> = (plan.voxel_cell.par_iter().zip(&plan.tissue))
            .map(|(&c, &t)| if c == NONE { 0.0 } else { t })
            .collect();
        let tissue = Buffer::from_host(device, &tissue)?;
        let node_storage: Vec<R> = rounded(plan.storage[plan.tissue_cells..].iter().copied());
        let node_storage = Buffer::from_host(device, &node_storage)?;
        let tflow = Buffer::from_host(device, &tissue_flows(plan, R::from_f64))?;
        let tflux = Buffer::zeros(device, 3 * voxels)?;
        let explicit = |of: fn(&super::plan::Face) -> u32| -> Vec<u32> {
            (layout.faces.par_iter())
                .map(|&f| {
                    let c = of(&plan.faces[f as usize]);
                    if c == NONE { NONE } else { slots.of(c) }
                })
                .collect()
        };
        let explicit_values = |of: fn(&super::plan::Face) -> f64| -> Vec<R> {
            (layout.faces.par_iter())
                .map(|&f| R::from_f64(of(&plan.faces[f as usize])))
                .collect()
        };
        let bound = |b: u32| &plan.boundary_faces[b as usize];
        let bound_values = |of: fn(&super::plan::BoundaryFace) -> f64| -> Vec<R> {
            rounded(layout.bounds.iter().map(|&b| of(bound(b))))
        };
        let bound_cells: Vec<u32> = (layout.bounds.iter())
            .map(|&b| slots.of(bound(b).cell))
            .collect();
        let bound_of: Vec<u32> = layout.bounds.iter().map(|&b| bound(b).boundary).collect();
        let n_explicit = layout.faces.len();
        let blocks = layout.block_start[layout.max as usize + 1] as usize;
        let mut gpu = Gpu {
            device: device.clone(),
            k,
            max: layout.max,
            voxels,
            nodes,
            ranges: Ranges::of(&layout),
            bounds: layout.bounds.clone(),
            blocks,
            launches: launches_of(&events, layout.max),
            boundaries: boundaries as u32,
            bounded,
            outside_host: vec![zero; events.len() * boundaries],
            u,
            stage,
            register,
            predicted,
            ceiling,
            residual,
            own_rate,
            fine_rate,
            cell,
            tissue,
            node_storage,
            tflow,
            tflux,
            plain: Buffer::from_host(device, &layout.plain)?,
            linked: Buffer::from_host(device, &layout.linked)?,
            own_offsets: Buffer::from_host(device, &layout.own_offsets)?,
            below: Buffer::from_host(device, &layout.below)?,
            fine_offsets: Buffer::from_host(device, &layout.fine_offsets)?,
            own_links: Buffer::from_host(device, &layout.own_links)?,
            fine_links: Buffer::from_host(device, &layout.fine_links)?,
            up: Buffer::from_host(device, &explicit(|f| f.up))?,
            down: Buffer::from_host(device, &explicit(|f| f.down))?,
            far: Buffer::from_host(device, &explicit(|f| f.far))?,
            flow: Buffer::from_host(device, &explicit_values(|f| f.flow))?,
            diffusive: Buffer::from_host(device, &explicit_values(|f| f.diffusive))?,
            bound_cell: Buffer::from_host(device, &bound_cells)?,
            bound_of: Buffer::from_host(device, &bound_of)?,
            bound_flow: Buffer::from_host(device, &bound_values(|b| b.flow))?,
            bound_diffusive: Buffer::from_host(device, &bound_values(|b| b.diffusive))?,
            inflow: Buffer::zeros(device, 2 * n_bound)?,
            outflow: Buffer::zeros(device, 2 * n_bound)?,
            flux: Buffer::zeros(device, n_explicit + n_bound)?,
            continuity: Buffer::zeros(device, 2 * blocks)?,
            steps: Buffer::zeros(device, layout.max as usize + 1)?,
            outside: Buffer::zeros(device, events.len() * boundaries)?,
            graph_base: Buffer::zeros(device, 2)?,
            zero_base: Buffer::zeros(device, 2)?,
            scratch: Mutex::new(Scratch {
                partial: Buffer::zeros(device, DOT_BLOCKS as usize)?,
                out: Buffer::zeros(device, 1)?,
            }),
            arrays: ArraysArg::default(),
            graph: None,
            graph_memory: 0,
            wells: WellBuffers::new(plan, device)?,
            events,
        };
        drop(layout);
        // The addresses of the buffers, which stay where they are while the transport is.
        let grid = GridArg {
            voxels: voxels as u64,
            nx: nx as u64,
            layer: (nx * ny) as u64,
        };
        gpu.arrays = gpu.arrays_of(grid, plan, n_explicit as u32);
        gpu.check_layout(&module)?;
        // The transport holds all its buffers now: what the driver has left.
        device.synchronize()?;
        device.note_free_memory()?;
        let free = device.free_memory()?;
        let captured = gpu.capture()?;
        device.synchronize()?;
        gpu.graph_memory = free.saturating_sub(device.free_memory()?);
        assert_eq!(captured, counts.graph_nodes, "the graph's kernels counted");
        Ok(gpu)
    }

    /// Checks that the kernels' `Arrays` and `Step` have the offsets of [`ArraysArg`] and
    /// [`StepArg`] ([`LAYOUT`]), written by the kernel `layout` to the amount's partial sums,
    /// which the next amount overwrites.
    ///
    /// Errors: [`VoxelError::Cuda`] where the launch or the copy fails or the offsets differ.
    fn check_layout(&self, module: &crate::cuda::Module) -> Result<(), VoxelError> {
        let layout = module.function("layout")?;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        let stream = self.device.stream();
        let mut scratch = self.scratch.lock().expect("the scratch is not poisoned");
        launch!(stream, layout, cfg, &mut scratch.partial.slice)?;
        let offsets: Vec<u64> = (self.download(&scratch.partial, 0..LAYOUT.len(), "the layout")?)
            .into_iter()
            .map(f64::to_bits)
            .collect();
        if offsets != LAYOUT {
            return Err(VoxelError::Cuda(format!(
                "the kernels' Arrays and Step have the offsets {offsets:?}, cuda.rs's {LAYOUT:?}"
            )));
        }
        Ok(())
    }

    /// The addresses of the transport's buffers and its constants as the kernels take them, with
    /// the grid `grid`, the coefficients of `plan` and the `n_explicit` explicit faces.
    fn arrays_of(&self, grid: GridArg, plan: &TransportPlan, n_explicit: u32) -> ArraysArg {
        let stream = self.device.stream();
        ArraysArg {
            grid,
            porosity: plan.coefficients.porosity,
            volume: plan.coefficients.volume,
            open: plan.coefficients.open,
            steps: address(&self.steps, stream),
            outside: address(&self.outside, stream),
            cell: address(&self.cell, stream),
            tissue: address(&self.tissue, stream),
            node_storage: address(&self.node_storage, stream),
            plain: address(&self.plain, stream),
            linked: address(&self.linked, stream),
            below: address(&self.below, stream),
            own_offsets: address(&self.own_offsets, stream),
            own_links: address(&self.own_links, stream),
            fine_offsets: address(&self.fine_offsets, stream),
            fine_links: address(&self.fine_links, stream),
            residual: address(&self.residual, stream),
            own_rate: address(&self.own_rate, stream),
            fine_rate: address(&self.fine_rate, stream),
            tflow: address(&self.tflow, stream),
            up: address(&self.up, stream),
            down: address(&self.down, stream),
            far: address(&self.far, stream),
            flow: address(&self.flow, stream),
            diffusive: address(&self.diffusive, stream),
            bound_cell: address(&self.bound_cell, stream),
            bound_of: address(&self.bound_of, stream),
            bound_flow: address(&self.bound_flow, stream),
            bound_diffusive: address(&self.bound_diffusive, stream),
            u: address(&self.u, stream),
            stage: address(&self.stage, stream),
            register: address(&self.register, stream),
            predicted: address(&self.predicted, stream),
            ceiling: address(&self.ceiling, stream),
            tflux: address(&self.tflux, stream),
            flux: address(&self.flux, stream),
            inflow: address(&self.inflow, stream),
            outflow: address(&self.outflow, stream),
            continuity: address(&self.continuity, stream),
            bound_at: n_explicit,
            boundaries: self.boundaries,
            max: self.max,
            advected: u32::from(plan.wells.as_ref().is_some_and(|w| w.advected)),
            wells: (self.wells.as_ref()).map_or_else(WellsArg::default, |w| w.device.arg(stream)),
            well_pa: self
                .wells
                .as_ref()
                .map_or(0, |w| address(&w.well_pa, stream)),
            tissue_pa: (self.wells.as_ref())
                .and_then(|w| w.tissue_pa.as_ref())
                .map_or(0, |b| address(b, stream)),
            node_well_start: (self.wells.as_ref()).map_or(0, |w| address(&w.node_start, stream)),
            node_wells: self
                .wells
                .as_ref()
                .map_or(0, |w| address(&w.node_wells, stream)),
            well_rows: (self.wells.as_ref()).map_or(0, |w| address(&w.rows, stream)),
            level_well_start: (self.wells.as_ref()).map_or(0, |w| address(&w.level_start, stream)),
            level_wells: (self.wells.as_ref()).map_or(0, |w| address(&w.level_wells, stream)),
            entry_block: (self.wells.as_ref()).map_or(0, |w| address(&w.entry_block, stream)),
            level_block_start: (self.wells.as_ref()).map_or(0, |w| address(&w.block_start, stream)),
            block_entry: (self.wells.as_ref()).map_or(0, |w| address(&w.block_entry, stream)),
            bin_levels: (self.wells.as_ref()).map_or(0, |w| address(&w.bin_levels, stream)),
            well_level: (self.wells.as_ref()).map_or(0, |w| address(&w.well_level, stream)),
            row_lanes: (self.wells.as_ref()).map_or(32, |w| w.lanes),
            pad: 0,
        }
    }

    /// Captures the launches of the graph's events into its graph, and the number of kernels.
    ///
    /// Errors: [`VoxelError::Cuda`] where the driver fails.
    fn capture(&mut self) -> Result<u64, VoxelError> {
        let stream = self.device.capture_stream()?;
        let mode = sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL;
        (stream.begin_capture(mode)).map_err(|e| cuda_error("the capture of a base step", e))?;
        let range = graph_events(&self.events, self.max);
        let mut kernels = 0;
        let mut recorded = Ok(());
        for e in range.clone() {
            // The graph's own substeps and events: those of the first interval it holds, from
            // its first event.
            match self.record(e, range.start, true, &stream) {
                Ok(n) => kernels += n,
                Err(error) => {
                    recorded = Err(error);
                    break;
                }
            }
        }
        // The capture ends whatever the recording did, so the stream is usable again.
        let graph = stream.end_capture(sys::CUgraphInstantiate_flags(0));
        recorded?;
        let graph = graph.map_err(|e| cuda_error("the graph of a base step", e))?;
        let graph = graph
            .ok_or_else(|| VoxelError::Cuda("the capture of a base step gave no graph".into()))?;
        graph
            .upload()
            .map_err(|e| cuda_error("the graph of a base step", e))?;
        self.graph = Some(Graph(graph));
        Ok(kernels)
    }

    /// Launches the kernels of the event `e` on `stream`: in the graph (`in_graph`), its substep
    /// and its index from the graph's first event `first` (0 at substep 0), moved on by the
    /// graph's base at each launch; outside it, its own. The number of kernels launched.
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch fails.
    fn record(
        &self,
        e: usize,
        first: usize,
        in_graph: bool,
        stream: &Arc<CudaStream>,
    ) -> Result<u64, VoxelError> {
        let max = self.max;
        let event = self.events[e];
        let l = event.level as usize;
        let level = event.level;
        // In the graph its substep and its index from its first event, moved on at each launch by
        // the base of `set_base` (the first's).
        let (s, event_index) = if in_graph {
            (event.s - self.events[first].s, (e - first) as u32)
        } else {
            (event.s, e as u32)
        };
        let r = &self.ranges;
        let cells = r.cells(l);
        let n_cells = cells.plain_n + cells.short_n + cells.long_n;
        if n_cells == 0 {
            // The level has no cell: no face and no cell below it either.
            return Ok(0);
        }
        let base = if in_graph {
            &self.graph_base
        } else {
            &self.zero_base
        };
        let step = StepArg {
            base: address(base, stream),
            s,
            cells,
            level,
            end: u32::from(event.end),
            event: event_index,
            face0: r.face_start[l],
            n_faces: Layout::count(&r.face_start, l),
            bound0: r.bound_start[l],
            n_bound: Layout::count(&r.bound_start, l),
            block0: r.block_start[l],
        };
        let arrays = &self.arrays;
        let k = &self.k;
        let row_blocks = (self.wells.as_ref()).map_or(0, |w| w.blocks_of_level[l]);
        let faces = || -> Result<(), VoxelError> {
            // A thread per axis of each cell of the level and below it, then per explicit face and
            // per boundary face, then from the next whole block the blocks of the rows of the
            // boxes of the level's wells ([`LevelWells`]).
            let tissue = n_cells + cells.bplain_n + cells.bshort_n + cells.blong_n;
            let head = 3 * tissue as usize + step.n_faces as usize + step.n_bound as usize;
            let threads = TRANSPORT_THREADS as usize;
            let all = head.next_multiple_of(threads) + threads * row_blocks as usize;
            let cfg = linear(all, TRANSPORT_THREADS);
            launch!(stream, k.faces, cfg, &step, arrays)
        };
        if !event.end {
            // The first stage's fluxes, then the predictions: of the level's cells below the
            // finest level, and the share of the level's faces of the cells below it where
            // their interval starts here too.
            faces()?;
            let mut predicted = if level < max { cells } else { cells.below() };
            let starts = level > 0 && event.s.is_multiple_of(1u64 << (max - level + 1));
            if !starts {
                predicted = predicted.own();
            }
            let Some(cfg) = predicted.launch() else {
                return Ok(1);
            };
            let step = StepArg {
                cells: predicted,
                ..step
            };
            launch!(stream, k.predict_cells, cfg, &step, arrays)?;
            return Ok(2);
        }
        // The end: the first stage, the mean fluxes, the new concentrations and registers.
        let own = StepArg {
            cells: cells.own(),
            ..step
        };
        let cfg = own.cells.launch().expect("the level has cells");
        launch!(stream, k.stage_cells, cfg, &own, arrays)?;
        faces()?;
        let cfg = cells.launch().expect("the level has cells");
        launch!(stream, k.update_cells, cfg, &step, arrays)?;
        Ok(3)
    }

    /// The download of the values `range` of `buffer` into a vector.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    fn download<T: cudarc::driver::DeviceRepr + Default + Clone>(
        &self,
        buffer: &Buffer<T>,
        range: std::ops::Range<usize>,
        what: &str,
    ) -> Result<Vec<T>, VoxelError> {
        let mut host = vec![T::default(); range.len()];
        if !range.is_empty() {
            (self
                .device
                .stream()
                .memcpy_dtoh(&buffer.slice.slice(range), &mut host))
            .map_err(|e| cuda_error(what, e))?;
        }
        self.device.synchronize()?;
        Ok(host)
    }

    /// The amount `sum_c S_c u_c` over the slots `range`, in double.
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch or the copy fails.
    fn amount(&self, range: std::ops::Range<usize>) -> Result<f64, VoxelError> {
        let mut scratch = (self.scratch.lock()).unwrap_or_else(|e| e.into_inner());
        let scratch = &mut *scratch;
        let stream = self.device.stream();
        let (begin, end) = (range.start as u64, range.end as u64);
        let first = LaunchConfig {
            grid_dim: (DOT_BLOCKS, 1, 1),
            block_dim: (DOT_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        launch!(
            stream,
            self.k.amount_partial,
            first,
            &begin,
            &end,
            &self.arrays,
            &mut scratch.partial.slice,
        )?;
        let last = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (DOT_BLOCKS, 1, 1),
            shared_mem_bytes: 0,
        };
        launch!(
            stream,
            self.k.amount_final,
            last,
            &scratch.partial.slice,
            &mut scratch.out.slice,
        )?;
        Ok(self.download(&scratch.out, 0..1, "an amount from the device")?[0])
    }
}

/// A transport on a CUDA device, whichever its precision.
pub(crate) trait DeviceTransport: std::fmt::Debug + Send + Sync {
    /// One base step from `t` by `h` s of `plan`, the plan the transport was built from.
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy or a launch fails.
    fn step(&mut self, plan: &TransportPlan, t: f64, h: f64) -> Result<(), VoxelError>;

    /// Waits until the device has run every launch queued.
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch failed.
    fn synchronize(&self) -> Result<(), VoxelError>;

    /// The concentration of each cell of `plan` in mM.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    fn state(&self, plan: &TransportPlan) -> Result<Vec<f64>, VoxelError>;

    /// The concentration of each voxel of `plan` in mM, NaN where it is no cell.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    fn tissue(&self, plan: &TransportPlan) -> Result<Vec<f32>, VoxelError>;

    /// The concentration of each node in mM.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    fn nodes(&self) -> Result<Vec<f32>, VoxelError>;

    /// Sets the concentration of each cell of `plan` to `values`, one per cell.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    fn set_state(&mut self, plan: &TransportPlan, values: &[f64]) -> Result<(), VoxelError>;

    /// The amounts of the tissue's blood and of the lumen, in mM um^3.
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch or a copy fails.
    fn amounts(&self) -> Result<(f64, f64), VoxelError>;

    /// The amounts that entered and left through each boundary of `plan` and the compensation's
    /// amount, since time 0.
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy fails.
    fn totals(&self, plan: &TransportPlan) -> Result<(Vec<f64>, Vec<f64>, f64), VoxelError>;

    /// The free device memory in bytes the capture of the graph took from the driver.
    fn graph_memory(&self) -> u64;
}

impl<R: Real> DeviceTransport for Gpu<R> {
    fn synchronize(&self) -> Result<(), VoxelError> {
        self.device.synchronize()
    }

    fn step(&mut self, plan: &TransportPlan, t: f64, h: f64) -> Result<(), VoxelError> {
        let max = self.max;
        // The steps and the times of the CPU's step, computed alike.
        let level_step = |l: u32| h * 0.5f64.powi(l as i32);
        let steps: Vec<f64> = (0..=max).map(level_step).collect();
        let substep = h * 0.5f64.powi(max as i32);
        let span = |l: u32| 1u64 << (max - l);
        let boundaries = &plan.boundaries;
        let n = boundaries.len();
        if n > 0 {
            for (e, event) in self.events.iter().enumerate() {
                if !self.bounded[event.level as usize] {
                    continue;
                }
                let time = if event.end {
                    let at = t + (event.s - span(event.level)) as f64 * substep;
                    at + level_step(event.level)
                } else {
                    t + event.s as f64 * substep
                };
                for (b, boundary) in boundaries.iter().enumerate() {
                    self.outside_host[e * n + b] = R::from_f64(boundary.inflow.at(time));
                }
            }
            (self
                .device
                .stream()
                .memcpy_htod(&self.outside_host, &mut self.outside.slice))
            .map_err(|e| cuda_error("the inflow concentrations to the device", e))?;
        }
        (self
            .device
            .stream()
            .memcpy_htod(&steps, &mut self.steps.slice))
        .map_err(|e| cuda_error("the steps to the device", e))?;
        let stream = self.device.stream().clone();
        for launch in self.launches.clone() {
            match launch {
                Launch::Event(e) => {
                    self.record(e, 0, false, &stream)?;
                }
                Launch::Graph { s, event } => {
                    let one = LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (1, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    launch!(
                        stream,
                        self.k.set_base,
                        one,
                        &s,
                        &event,
                        &mut self.graph_base.slice
                    )?;
                    let graph = (self.graph.as_ref())
                        .ok_or_else(|| VoxelError::Cuda("a base step without its graph".into()))?;
                    // SAFETY: the graph's kernels use only the transport's buffers, alive while
                    // it is; it runs on the engine's stream after the copies and launches above,
                    // in order.
                    unsafe {
                        cudarc::driver::result::graph::launch(
                            graph.0.cu_graph_exec(),
                            stream.cu_stream(),
                        )
                    }
                    .map_err(|e| cuda_error("the graph of a base step", e))?;
                }
            }
        }
        Ok(())
    }

    fn state(&self, plan: &TransportPlan) -> Result<Vec<f64>, VoxelError> {
        let what = "the concentrations from the device";
        let u = self.download(&self.u, 0..self.voxels + self.nodes, what)?;
        let mut state: Vec<f64> = (plan.voxel_cell.par_iter().zip(&u))
            .filter(|&(&c, _)| c != NONE)
            .map(|(_, &u)| u.to_f64())
            .collect();
        state.extend(u[self.voxels..].iter().map(|&u| u.to_f64()));
        Ok(state)
    }

    fn tissue(&self, plan: &TransportPlan) -> Result<Vec<f32>, VoxelError> {
        let u = self.download(
            &self.u,
            0..self.voxels,
            "the concentrations from the device",
        )?;
        Ok((plan.voxel_cell.par_iter().zip(&u))
            .map(|(&c, &u)| {
                if c == NONE {
                    f32::NAN
                } else {
                    u.to_f64() as f32
                }
            })
            .collect())
    }

    fn nodes(&self) -> Result<Vec<f32>, VoxelError> {
        let range = self.voxels..self.voxels + self.nodes;
        let u = self.download(&self.u, range, "the concentrations from the device")?;
        Ok(u.into_iter().map(|u| u.to_f64() as f32).collect())
    }

    fn set_state(&mut self, plan: &TransportPlan, values: &[f64]) -> Result<(), VoxelError> {
        let values: Vec<R> = rounded(values.iter().copied());
        let values = slotted(plan, &values, R::from_f64(0.0));
        (self.device.stream().memcpy_htod(&values, &mut self.u.slice))
            .map_err(|e| cuda_error("the concentrations to the device", e))?;
        // No remainder of a rounding before them.
        self.register.zero()?;
        self.device.synchronize()
    }

    fn amounts(&self) -> Result<(f64, f64), VoxelError> {
        let blood = self.amount(0..self.voxels)?;
        let lumen = self.amount(self.voxels..self.voxels + self.nodes)?;
        Ok((blood, lumen))
    }

    fn graph_memory(&self) -> u64 {
        self.graph_memory
    }

    fn totals(&self, plan: &TransportPlan) -> Result<(Vec<f64>, Vec<f64>, f64), VoxelError> {
        let faces = self.bounds.len();
        let what = "the boundary's amounts from the device";
        let inflow_sums = self.download(&self.inflow, 0..2 * faces, what)?;
        let outflow_sums = self.download(&self.outflow, 0..2 * faces, what)?;
        let (mut inflow_of, mut outflow_of) = (vec![0.0; faces], vec![0.0; faces]);
        for (i, &b) in self.bounds.iter().enumerate() {
            let value = |sums: &[f64]| Neumaier::from_parts(sums[2 * i], sums[2 * i + 1]).value();
            inflow_of[b as usize] = value(&inflow_sums);
            outflow_of[b as usize] = value(&outflow_sums);
        }
        // As the CPU: per boundary, a compensated sum over its faces in the plan's order.
        let n = plan.boundaries.len();
        let mut inflow = vec![Neumaier::default(); n];
        let mut outflow = vec![Neumaier::default(); n];
        for (b, face) in plan.boundary_faces.iter().enumerate() {
            inflow[face.boundary as usize].add(inflow_of[b]);
            outflow[face.boundary as usize].add(outflow_of[b]);
        }
        let values = |sums: Vec<Neumaier>| sums.into_iter().map(Neumaier::value).collect();
        let sums = self.download(
            &self.continuity,
            0..2 * self.blocks,
            "the compensation's amounts",
        )?;
        let mut continuity = Neumaier::default();
        for &[sum, compensation] in sums.as_chunks::<2>().0 {
            continuity.merge(Neumaier::from_parts(sum, compensation));
        }
        Ok((values(inflow), values(outflow), continuity.value()))
    }
}

#[cfg(test)]
mod tests {
    use super::super::layout::GRAPH_LEVELS;
    use super::*;

    #[test]
    fn a_base_step_launches_the_coarse_events_and_the_graph_per_interval_above_it() {
        // Within the graph's levels, one launch of the graph for the whole base step.
        let max = GRAPH_LEVELS - 1;
        assert_eq!(
            launches_of(&events(max), max),
            [Launch::Graph { s: 0, event: 0 }]
        );
        // Two levels more: the events of levels 0 and 1 one by one, the graph (levels 2 to
        // max) once per interval of level 1, each from its first event.
        let max = GRAPH_LEVELS + 1;
        let all = events(max);
        let launches = launches_of(&all, max);
        let range = graph_events(&all, max);
        let short = |l: &Launch| match *l {
            Launch::Event(e) => (all[e].end, all[e].level, all[e].s),
            Launch::Graph { s, .. } => (false, 99, s),
        };
        let half = 1u64 << (max - 1);
        assert_eq!(
            launches.iter().map(short).collect::<Vec<_>>(),
            [
                (false, 0, 0),
                (false, 1, 0),
                (false, 99, 0),
                (true, 1, half),
                (false, 1, half),
                (false, 99, half),
                (true, 1, 2 * half),
                (true, 0, 2 * half),
            ]
        );
        // The second launch of the graph moves its events on to those of the second interval.
        let Launch::Graph { event, .. } = launches[5] else {
            panic!()
        };
        let first = event as usize;
        assert_eq!(all[first].s, half);
        assert_eq!(&all[first..first + range.len()].len(), &range.len());
        for (a, b) in all[range.clone()]
            .iter()
            .zip(&all[first..first + range.len()])
        {
            assert_eq!((a.end, a.level, a.s + half), (b.end, b.level, b.s));
        }
    }
}
