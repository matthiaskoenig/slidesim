//! The implicit sweep of one field on a CUDA device ([`Sweep`]): the CPU's sweep
//! ([`super::sweep`]) operation for operation, its values in the precision's `REAL`, its sums,
//! products and updates in double (`kernels/sweep.cu`, compiled without fused multiply-adds): in
//! double the CPU's bits, in single the rounding of each new value kept in the cell's register
//! (R26) and counted in the amounts. The sums of a cell in `float` took a tenth off a step of set
//! 10 beads at 200 um, but left the balance at 5e-8 and drifting instead of 1e-16.
//!
//! The sweep reads the flows built on the device ([`super::DeviceFlows`]), which the fields of a
//! run share: the cells in their slots (by wavefront, the empty voxels in none), per slot its word,
//! its voxel (whose neighbours' slots, through the voxels' map, are the cell's neighbours), the
//! signed flows of its tissue faces towards `+x`, `+y` and `+z`, its continuity residual in `REAL`
//! and, where the perfusion has one, the voxels' bits of its volume source, with beads the records
//! of the bead links, in the trees mode its well links, stored or walked from the wells' balls at
//! each use with the same bits; per node its storage and its in-flowing edges and roots; per
//! boundary face its cell's slot, boundary and flow; the wavefronts as ranges of slots, and the
//! nodes whose balls flow into them as tasks of 32 rows of their boxes. Of its own the sweep holds
//! the field's diffusive conductances of the same faces and of the boundary faces in `REAL`,
//! computed on the device from the slots' tissue fractions, and the values at a step's start and at
//! its end, two buffers that swap at each step, read back in the order of the cells. A field that
//! is not advected steps every slot in one launch, its flows (and its source) unread.
//!
//! A step is one launch per wavefront, then the boundary faces' amounts and the compensation's
//! amount per brick of the grid and per chunk of the nodes, captured once into a CUDA graph: the
//! step, the buffers of the values and the boundaries' inflow at the step's start and end are
//! read from a buffer written before each launch of the graph, so one graph serves every step.
//! The boundary faces' amounts (R27) and the compensation's per brick and chunk stay on the
//! device as compensated sums, combined on the host in the CPU's order when asked for; the
//! amounts are summed per brick and chunk on the device and combined so too. Every sum over the
//! cells has the shape of [`crate::reduce`], through the voxels' slots ([`Flows::voxel_slots`])
//! and the nodes': in double the CPU's bits in the values and in the amounts alike.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use cudarc::driver::{
    CudaFunction, CudaGraph, CudaStream, DeviceRepr, LaunchConfig, PushKernelArg, sys,
};
use rayon::prelude::*;

use super::device_plan::{FlowLinks, Flows, Wavefront, address, beads_source, download};
use super::plan::{Boundary, NONE, TissueCoefficients};
use super::sweep::boundary_totals;
use super::{BallChunkSums, DeviceBlood, PendingLevels};
use crate::VoxelError;
use crate::cuda::memory::{
    Buffer, Released, stage_stride, stage_words, transport_bytes, transport_part,
};
use crate::cuda::wells::wells_source;
use crate::cuda::{CudaDevice, EXTREMUM_BLOCKS, REDUCE, Real, cuda_error, linear};
use crate::reduce::{Accumulator, LANES, Neumaier, brick_count, chunks, tree_combine};

/// The source of the sweep's kernels, compiled per precision.
const SOURCE: &str = include_str!("../../kernels/sweep.cu");

/// The threads of a block of the sweep's kernels but the wavefronts' (`sweep.cu`'s
/// `SWEEP_THREADS`).
const SWEEP_THREADS: u32 = 256;

/// The threads of a block of a wavefront (`sweep.cu`'s `WAVEFRONT_THREADS`): one warp, so the
/// few thousand cells of a wavefront spread over every multiprocessor, whose double precision
/// units the cells' updates share. Measured on set 10 at 200 um on an RTX 4090, a step of the
/// beads took 27 ms with blocks of 32 threads, 31 ms with 64, 38 ms with 128 and 52 ms with 256.
const WAVEFRONT_THREADS: u32 = 32;

/// Launches the kernel `$f` on `$stream` with `$cfg` and the arguments `$arg`.
macro_rules! launch {
    ($stream:expr, $f:expr, $cfg:expr, $($arg:expr),+ $(,)?) => {{
        let mut builder = $stream.launch_builder(&$f);
        $(builder.arg($arg);)+
        // SAFETY: the arguments match the kernel's parameters in number, type and order (the
        // structs [`ArraysArg`] and [`PartsArg`] those of the kernels, field for field, their
        // sizes asserted on both sides), and its buffers hold every value it reads and writes:
        // the counts passed are within the buffers allocated from the same flows, and the
        // pointers are of the sweep's buffers and its flows', alive while it is.
        unsafe { builder.launch($cfg) }
            .map(|_| ())
            .map_err(|e| cuda_error(concat!("the kernel ", stringify!($f)), e))
    }};
}

/// A transport of one field on a CUDA device, the sweep in either precision.
pub(crate) trait DeviceTransport: std::fmt::Debug + Send + Sync {
    /// One step from `t` by `h` s with the field's boundaries `boundaries`.
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy or a launch fails.
    fn step(&mut self, boundaries: &[Boundary], t: f64, h: f64) -> Result<(), VoxelError>;

    /// Waits until the device has run every launch queued.
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch failed.
    fn synchronize(&self) -> Result<(), VoxelError>;

    /// The concentration of each cell in mM: the tissue cells in the order of their voxels, then
    /// the nodes.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    fn state(&self) -> Result<Vec<f64>, VoxelError>;

    /// The register of each cell in mM um^3 in the order of [`DeviceTransport::state`], 0 for
    /// each in double precision.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    fn registers(&self) -> Result<Vec<f64>, VoxelError>;

    /// The concentration of each voxel in mM, NaN where it is no cell.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    fn tissue(&self) -> Result<Vec<f32>, VoxelError>;

    /// The concentration of each node in mM.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    fn nodes(&self) -> Result<Vec<f32>, VoxelError>;

    /// The levels of the field's multiscale image from `first` on, made after the steps queued
    /// and on their way to the host ([`super::Transport::field_levels`]).
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch, the copy or a host buffer's allocation fails.
    fn field_levels(&mut self, first: usize) -> Result<PendingLevels, VoxelError>;

    /// Sets the concentration of each cell to `values`, one per cell.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    fn set_state(&mut self, values: &[f64]) -> Result<(), VoxelError>;

    /// The amounts of the tissue's blood and of the lumen, in mM um^3.
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch or a copy fails.
    fn amounts(&self) -> Result<(f64, f64), VoxelError>;

    /// The amounts that entered and left through each boundary and the compensation's amount,
    /// since time 0.
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy fails.
    fn totals(&self) -> Result<(Vec<f64>, Vec<f64>, f64), VoxelError>;

    /// The amounts of each part (the bricks of the grid, then the chunks of the nodes) and the
    /// compensation's amount of each since time 0, as compensated sums ([`super::SumParts`]).
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch or a copy fails.
    fn sum_parts(&self) -> Result<super::SumParts, VoxelError>;

    /// The free device memory in bytes the capture of the graph took from the driver.
    fn graph_memory(&self) -> u64;

    /// The field's diffusion bound in s, the least `0.45 S_c / sum D` over the tissue cells
    /// (infinite where nothing diffuses), and the greatest rate `q_in / S` over the cells in 1/s
    /// (0 where the field is not advected), each a fixed-order extremum on the device.
    fn bounds(&self) -> (f64, f64);

    /// The sums of the in-flows into the balls' nodes and of their terms of each task of the
    /// last step (32 rows of a well's box), by the task's well and chunk
    /// ([`super::Transport::ball_chunk_sums`]); none without wells.
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy fails.
    fn ball_chunk_sums(&self) -> Result<BallChunkSums, VoxelError>;

    /// The rate `q_in / S` of each cell in 1/s in the order of [`DeviceTransport::state`] (0
    /// where the field is not advected), whose greatest is [`DeviceTransport::bounds`]'s.
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch or a copy fails.
    fn rates(&self) -> Result<Vec<f64>, VoxelError>;

    /// The blood of the tissue cells after the steps queued, for the cells to exchange with: the
    /// buffer of the current values, the registers and the flows' words and voxels' slots.
    fn blood(&self) -> DeviceBlood;

    /// The first tissue cell, by the index of its voxel, whose sink its in-flow cannot carry at
    /// the step `dt` s (`S_c + dt (q_in + Q_c) <= 0`, the host's `TransportPlan::with_step`): its
    /// voxel, its in-flow and its source in um^3/s as the device holds them; `None` where every
    /// cell carries its sink, the flows have no source or the field is not advected. Checked on
    /// the device once per step longer than the flows' last one carried for the same storage.
    ///
    /// Errors: [`VoxelError::Cuda`] where an allocation, a launch or a copy fails.
    fn uncarried_sink(&self, dt: f64) -> Result<Option<(usize, f64, f64)>, VoxelError>;
}

/// The arrays of a sweep and its constants as the kernels take them: `sweep.cu`'s `Arrays`,
/// field for field, every field 8 bytes (the fields' docs there and on [`Flows`]' and
/// [`Sweep`]'s buffers of the same names); an address of 0 for a buffer the flows have none of.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct ArraysArg {
    cells: u64,
    boundaries: u64,
    bound_n: u64,
    porosity: f64,
    volume: f64,
    open: f64,
    advect: u64,
    step: u64,
    word: u64,
    voxel: u64,
    voxel_slot: u64,
    dims: [u32; 4],
    bead_links: u64,
    walk: u64,
    flow: u64,
    diffusive: u64,
    reg: u64,
    residual: u64,
    source_voxels: u64,
    source_rate: f64,
    node_storage: u64,
    link_start: u64,
    link_index: u64,
    link_flow: u64,
    well_rows: u64,
    segment_start: u64,
    node_well_start: u64,
    node_wells: u64,
    tasks: u64,
    task_sums: u64,
    ball_done: u64,
    node_start: u64,
    node_split: u64,
    node_from: u64,
    node_flow: u64,
    bound_cell: u64,
    bound_of: u64,
    bound_flow: u64,
    bound_diffusive: u64,
    bound_hmean: u64,
    inflow: u64,
    outflow: u64,
    continuity: u64,
}

// The kernels' `Arrays` holds 44 fields of 8 bytes, the grid's dims two.
const _: () = assert!(std::mem::size_of::<ArraysArg>() == 44 * 8);

// SAFETY: plain old data of the kernels' `Arrays`, field for field.
unsafe impl DeviceRepr for ArraysArg {}

/// The parts of the sums over the cells as the kernels that take them do: `sweep.cu`'s `Parts`,
/// field for field, apart from [`ArraysArg`] so that the wavefronts' launches keep their smaller
/// arguments (with these fields among them a wavefront took 3 % longer on set 10 beads at
/// 200 um).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct PartsArg {
    /// The bricks of the grid ([`crate::reduce`]).
    bricks: u64,
    /// The nodes, the last cells: their chunks follow the bricks.
    nodes: u64,
    /// The grid's voxels along x.
    nx: u64,
    /// ... along y.
    ny: u64,
    /// ... along z.
    nz: u64,
    /// The address of the slot of each voxel ([`Flows::voxel_slots`]).
    voxel_slot: u64,
    /// The address of the slot of each node ([`Flows::node_slots`]).
    node_slots: u64,
    /// The address of each brick's first cell in the residuals ([`Flows::brick_first`]).
    brick_first: u64,
}

// The kernels' `Parts` holds 8 fields of 8 bytes.
const _: () = assert!(std::mem::size_of::<PartsArg>() == 8 * 8);

// SAFETY: plain old data of the kernels' `Parts`, field for field.
unsafe impl DeviceRepr for PartsArg {}

/// The launch of the wavefront `w`: a thread per slot, rounded up to a whole warp, a warp per
/// task, and a thread per cell of the next wavefront it stages, `staged` of them.
fn launch_of(w: &Wavefront, staged: u32) -> LaunchConfig {
    let threads = w.cells.next_multiple_of(32) as usize + 32 * w.tasks as usize + staged as usize;
    linear(threads, WAVEFRONT_THREADS)
}

/// The words of a guard past the staged neighbours' scratch of the sweeps built while a test's
/// [`crate::testing::guard_the_stage`] lives, each [`STAGE_CANARY`]: 0, none, else the reads of a
/// sweep's state fail where a kernel wrote into it.
pub(crate) static STAGE_GUARD: AtomicUsize = AtomicUsize::new(0);

/// The word of the guard past the staged neighbours' scratch ([`STAGE_GUARD`]).
const STAGE_CANARY: u32 = 0xa5a5_a5a5;

/// Whether the cells of the wavefront `d` of `wavefronts` read their neighbours staged by the
/// launch before (`sweep.cu`'s `stage_cell`): every wavefront but the first of at most `stride`
/// cells ([`stage_stride`]).
fn staged(wavefronts: &[Wavefront], d: usize, stride: u64) -> bool {
    d > 0 && u64::from(wavefronts[d].cells) <= stride
}

/// The staged neighbours' scratch of `words` words on `device`, all 0, and past it `guard` words
/// of [`STAGE_CANARY`] ([`STAGE_GUARD`]).
///
/// Errors: [`VoxelError::Cuda`] where the allocation or the copy fails.
fn stage_scratch(
    device: &CudaDevice,
    words: usize,
    guard: usize,
) -> Result<Buffer<u32>, VoxelError> {
    if guard == 0 {
        return Buffer::zeros(device, words);
    }
    let mut host = vec![0u32; words + guard];
    host[words..].fill(STAGE_CANARY);
    Buffer::from_host(device, &host)
}

/// The kernels of the sweep.
struct Kernels {
    /// A wavefront's cells.
    wavefront: CudaFunction,
    /// Every cell of a field that is not advected.
    still: CudaFunction,
    /// The boundary faces' amounts of a step.
    book_faces: CudaFunction,
    /// The compensation's amounts of a step per brick and chunk.
    book_continuity: CudaFunction,
    /// The amounts of each brick and chunk.
    amount_bricks: CudaFunction,
    /// The values of some slots.
    gather: CudaFunction,
    /// The field's diffusive conductances.
    field_faces: CudaFunction,
    /// The field's diffusion bound and greatest rate per block.
    field_bounds: CudaFunction,
    /// The rate of each cell, for the tests.
    cell_rates: CudaFunction,
    /// The first voxel whose sink its in-flow cannot carry.
    sinks: CudaFunction,
    /// The in-flow and the source of a cell.
    sink_of: CudaFunction,
}

/// The CUDA graph of a step.
struct Graph(CudaGraph);

// SAFETY: the graph is launched only through `&mut Sweep` (`Sweep::step`), never from two threads
// at once, and freed with it: moving it to another thread, or sharing the `Sweep` whose shared
// references never reach it, is what the driver allows of a graph object.
unsafe impl Send for Graph {}
// SAFETY: as for Send: no shared reference to a `Sweep` uses its graph.
unsafe impl Sync for Graph {}

/// The buffers of a sweep's balls in the trees mode, its own: per task its sums, per well its
/// node's counter.
struct BallBuffers {
    /// The sums of each task's rows: of the in-flows and of the terms.
    task_sums: Buffer<f64>,
    /// The tasks finished of each node whose balls flow into it, 0 between steps.
    ball_done: Buffer<u32>,
}

/// The implicit sweep of one field on a CUDA device in the precision of `R`, on its flows.
pub(crate) struct Sweep<R: Real> {
    /// The device.
    device: CudaDevice,
    /// The kernels.
    k: Kernels,
    /// The flows, the order and the slots, shared with the other fields' sweeps.
    flows: Arc<Flows<R>>,
    /// Whether the field is advected: a field that is not steps every slot in one launch.
    advect: bool,
    /// The bricks of the grid, the first parts of the compensation's sums and the amounts.
    bricks: usize,
    /// The parts of the compensation's sums and the amounts: the bricks of the grid, then the
    /// chunks of the nodes ([`crate::reduce`]), a warp each.
    parts: usize,
    /// The values at the start and at the end of a step, the current at `current`, per slot.
    u: [Buffer<R>; 2],
    /// Which of `u` holds the values now.
    current: usize,
    /// The register of each slot in single precision, between steps the amount the rounding of
    /// its last new value to `float` left out; a single value in double.
    register: Buffer<f64>,
    /// The diffusive conductance of each slot's tissue face towards `+x`, `+y`, `+z` (an axis
    /// after the other) in um^3/s; 0 where there is no face.
    diffusive: Buffer<R>,
    /// The diffusive conductance of each boundary face in um^3/s.
    bound_diffusive: Buffer<R>,
    /// The balls' buffers in the trees mode.
    balls: Option<BallBuffers>,
    /// The amount that entered through each boundary face, a compensated sum (two doubles).
    inflow: Buffer<f64>,
    /// The amount that left through each boundary face, a compensated sum.
    outflow: Buffer<f64>,
    /// The compensation's amount of each brick and chunk, a compensated sum over the steps.
    continuity: Buffer<f64>,
    /// The amounts' partial sums: per brick and chunk a compensated sum.
    sums: Mutex<Buffer<f64>>,
    /// The values of the nodes, gathered from their slots.
    node_values: Mutex<Buffer<R>>,
    /// The step's buffer: the bits of the step, the addresses of the values at its start and at
    /// its end, the bits of each boundary's inflow at the start and then at the end.
    step: Buffer<u64>,
    /// The step's buffer on the host.
    step_host: Vec<u64>,
    /// The staged neighbours of two wavefronts, the one stepped and the next, a half each
    /// ([`stage_words`]): the wavefront `d` reads the half `d % 2`.
    stage: Buffer<u32>,
    /// The words of the guard past `stage` ([`STAGE_GUARD`]), 0 without one.
    stage_guard: usize,
    /// The addresses of the buffers and the constants, as the kernels take them.
    arrays: ArraysArg,
    /// The parts of the sums over the cells, as the kernels take them.
    parts_arg: PartsArg,
    /// The graph of a step, `None` for flows without cells.
    graph: Option<Graph>,
    /// The free device memory the capture of the graph took, its instantiation and upload
    /// included.
    graph_memory: u64,
    /// The field's diffusion bound in s, the least over the tissue cells.
    bound: f64,
    /// The greatest rate `q_in / S` over the cells in 1/s, 0 where the field is not advected.
    rate: f64,
    /// The device memory of the buffers and the graph given back when they are dropped: the
    /// last field.
    _released: Released,
}

impl<R: Real> std::fmt::Debug for Sweep<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sweep")
            .field("device", &self.device)
            .field("precision", &R::PRECISION)
            .field("cells", &self.flows.cells)
            .field("advect", &self.advect)
            .finish()
    }
}

impl<R: Real> Sweep<R> {
    /// The sweep of the field of the tissue coefficients `coefficients` (advected where
    /// `advect`) on `flows`, every cell at `initial`, a step captured into a graph, the field's
    /// diffusive conductances computed on the device; its diffusion bound and its greatest rate
    /// ([`Sweep::bounds`]) computed there as fixed-order extrema. Its output's levels are made by
    /// the flows' one pyramid ([`Flows::pyramid`]).
    ///
    /// Errors: [`VoxelError::Memory`] where the sweep does not fit the device's free memory
    /// beside its flows ([`transport_bytes`]), checked before anything is allocated;
    /// [`VoxelError::Cuda`] where NVRTC or the driver fail.
    pub(crate) fn new(
        flows: Arc<Flows<R>>,
        coefficients: TissueCoefficients,
        advect: bool,
        initial: f64,
        field: &str,
    ) -> Result<Sweep<R>, VoxelError> {
        let device = flows.device.clone();
        let launches = if advect { flows.wavefronts.len() } else { 1 } as u64;
        device.ensure_fits(
            &transport_part(field),
            transport_bytes(&flows.sizes, &flows.counts, launches, R::PRECISION),
        )?;
        let wt = format!("-DWAVEFRONT_THREADS={WAVEFRONT_THREADS}");
        let source = format!("{REDUCE}\n{}\n{}\n{SOURCE}", wells_source(), beads_source());
        let options = [wt.as_str()];
        let module = device.module("sweep", &source, R::PRECISION, &options)?;
        let k = Kernels {
            wavefront: module.function("wavefront")?,
            still: module.function("still")?,
            book_faces: module.function("book_faces")?,
            book_continuity: module.function("book_continuity")?,
            amount_bricks: module.function("amount_bricks")?,
            gather: module.function("gather")?,
            field_faces: module.function("field_faces")?,
            field_bounds: module.function("field_bounds")?,
            cell_rates: module.function("cell_rates")?,
            sinks: module.function("sinks")?,
            sink_of: module.function("sink_of")?,
        };
        let single = R::PRECISION == contracts::Precision::Single;
        let (cells, nodes) = (flows.cells, flows.nodes);
        let bound_n = flows.bound_of_host.len();
        let boundaries = flows.boundaries;
        let dims = flows.sizes.dims;
        let grid_bricks = brick_count(dims);
        let parts = grid_bricks + chunks(nodes);
        // The buffers in the order of `transport_buffers`.
        let u = [
            Buffer::from_host(&device, &vec![R::from_f64(initial); cells])?,
            Buffer::zeros(&device, cells)?,
        ];
        let register = Buffer::zeros(&device, if single { cells } else { 1 })?;
        let diffusive = Buffer::zeros(&device, 3 * cells)?;
        let balls = match &flows.wells {
            Some(w) => Some(BallBuffers {
                task_sums: Buffer::zeros(&device, 2 * w.task_count)?,
                ball_done: Buffer::zeros(&device, w.count.max(1))?,
            }),
            None => None,
        };
        let stage_guard = STAGE_GUARD.load(Ordering::Relaxed);
        let mut sweep = Sweep {
            device: device.clone(),
            k,
            advect,
            bricks: grid_bricks,
            parts,
            u,
            current: 0,
            register,
            diffusive,
            bound_diffusive: Buffer::zeros(&device, bound_n)?,
            balls,
            inflow: Buffer::zeros(&device, 2 * bound_n)?,
            outflow: Buffer::zeros(&device, 2 * bound_n)?,
            continuity: Buffer::zeros(&device, 2 * parts)?,
            sums: Mutex::new(Buffer::zeros(&device, 2 * parts)?),
            node_values: Mutex::new(Buffer::zeros(&device, nodes)?),
            step: Buffer::zeros(&device, 3 + 2 * boundaries)?,
            step_host: vec![0; 3 + 2 * boundaries],
            stage: stage_scratch(&device, stage_words(&flows.sizes) as usize, stage_guard)?,
            stage_guard,
            arrays: ArraysArg::default(),
            parts_arg: PartsArg::default(),
            graph: None,
            graph_memory: 0,
            bound: f64::INFINITY,
            rate: 0.0,
            flows,
            _released: Released(device.clone()),
        };
        let stream = device.stream();
        let f = &sweep.flows;
        let w = f.wells.as_ref();
        let stored = w.and_then(|w| match &w.links {
            FlowLinks::Stored(stored) => Some(stored),
            FlowLinks::Walked(_) => None,
        });
        let walked = w.and_then(|w| match &w.links {
            FlowLinks::Stored(_) => None,
            FlowLinks::Walked(walked) => Some(walked),
        });
        let b = sweep.balls.as_ref();
        sweep.arrays = ArraysArg {
            cells: cells as u64,
            boundaries: boundaries as u64,
            bound_n: bound_n as u64,
            porosity: coefficients.porosity,
            volume: coefficients.volume,
            open: coefficients.open,
            advect: u64::from(advect),
            step: address(&sweep.step, stream),
            word: address(&f.word, stream),
            voxel: address(&f.voxel, stream),
            voxel_slot: address(&f.voxel_slots, stream),
            dims: [dims[0] as u32, dims[1] as u32, dims[2] as u32, 0],
            bead_links: f.bead_links.as_ref().map_or(0, |b| address(b, stream)),
            walk: walked.map_or(0, |w| address(&w.walk, stream)),
            flow: address(&f.flow, stream),
            diffusive: address(&sweep.diffusive, stream),
            reg: if single {
                address(&sweep.register, stream)
            } else {
                0
            },
            residual: address(&f.residual, stream),
            // A field that is not advected has no flows to carry a source.
            source_voxels: match &f.source {
                Some(source) if advect => address(&source.voxels, stream),
                _ => 0,
            },
            source_rate: f.source.as_ref().map_or(0.0, |q| q.rate_per_s),
            node_storage: address(&f.node_storage, stream),
            link_start: stored.map_or(0, |w| address(&w.csr.start, stream)),
            link_index: stored.map_or(0, |w| address(&w.csr.index, stream)),
            link_flow: stored.map_or(0, |w| address(&w.flow, stream)),
            well_rows: w.map_or(0, |w| address(&w.rows, stream)),
            segment_start: stored.map_or(0, |w| address(&w.segment_start, stream)),
            node_well_start: w.map_or(0, |w| address(&w.node_start, stream)),
            node_wells: w.map_or(0, |w| address(&w.node_wells, stream)),
            tasks: w.map_or(0, |w| address(&w.tasks, stream)),
            task_sums: b.map_or(0, |b| address(&b.task_sums, stream)),
            ball_done: b.map_or(0, |b| address(&b.ball_done, stream)),
            node_start: address(&f.node_start, stream),
            node_split: address(&f.node_split, stream),
            node_from: address(&f.node_from, stream),
            node_flow: address(&f.node_flow, stream),
            bound_cell: address(&f.bound_cell, stream),
            bound_of: address(&f.bound_of, stream),
            bound_flow: address(&f.bound_flow, stream),
            bound_diffusive: address(&sweep.bound_diffusive, stream),
            bound_hmean: address(&f.bound_hmean, stream),
            inflow: address(&sweep.inflow, stream),
            outflow: address(&sweep.outflow, stream),
            continuity: address(&sweep.continuity, stream),
        };
        sweep.parts_arg = PartsArg {
            bricks: grid_bricks as u64,
            nodes: nodes as u64,
            nx: dims[0] as u64,
            ny: dims[1] as u64,
            nz: dims[2] as u64,
            voxel_slot: address(&f.voxel_slots, stream),
            node_slots: address(&f.node_slots, stream),
            brick_first: address(&f.brick_first, stream),
        };
        sweep.coefficients()?;
        // The sweep holds all its buffers now: what the driver has left.
        device.synchronize()?;
        device.note_free_memory()?;
        let free = device.free_memory()?;
        sweep.capture()?;
        device.synchronize()?;
        sweep.graph_memory = free.saturating_sub(device.free_memory()?);
        Ok(sweep)
    }

    /// The field's diffusive conductances of the slots' faces and the boundary faces, its
    /// diffusion bound and its greatest rate, on the device.
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch or a copy fails.
    fn coefficients(&mut self) -> Result<(), VoxelError> {
        let stream = self.device.stream();
        let arrays = &self.arrays;
        let n = self.flows.cells.max(self.flows.bound_of_host.len());
        let (d, bd) = (arrays.diffusive, arrays.bound_diffusive);
        launch!(
            stream,
            self.k.field_faces,
            linear(n, SWEEP_THREADS),
            arrays,
            &d,
            &bd
        )?;
        let partial = Buffer::<f64>::zeros(&self.device, 2 * EXTREMUM_BLOCKS as usize)?;
        let cfg = LaunchConfig {
            grid_dim: (EXTREMUM_BLOCKS, 1, 1),
            block_dim: (SWEEP_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let p = address(&partial, stream);
        launch!(stream, self.k.field_bounds, cfg, arrays, &p)?;
        let parts = download(
            &self.device,
            &partial,
            0..2 * EXTREMUM_BLOCKS as usize,
            "the bounds",
        )?;
        let pairs = parts.as_chunks::<2>().0;
        self.bound = pairs.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
        self.rate = pairs.iter().map(|p| p[1]).fold(0.0, f64::max);
        Ok(())
    }

    /// The amounts of each part: the bricks of the grid, then the chunks of the nodes, as
    /// compensated sums.
    ///
    /// Errors: [`VoxelError::Cuda`] where the launch or the copy fails.
    fn amount_parts(&self) -> Result<Vec<Neumaier>, VoxelError> {
        if self.parts == 0 {
            return Ok(Vec::new());
        }
        let sums = (self.sums.lock()).unwrap_or_else(|e| e.into_inner());
        let stream = self.device.stream();
        let u = address(&self.u[self.current], stream);
        let out = address(&sums, stream);
        launch!(
            stream,
            self.k.amount_bricks,
            linear(LANES * self.parts, SWEEP_THREADS),
            &self.arrays,
            &self.parts_arg,
            &u,
            &out
        )?;
        let parts = download(
            &self.device,
            &sums,
            0..2 * self.parts,
            "the amounts from the device",
        )?;
        Ok(compensated(&parts))
    }

    /// The compensation's amount of each part since time 0, as compensated sums.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    fn continuity_parts(&self) -> Result<Vec<Neumaier>, VoxelError> {
        let what = "the compensation's amounts";
        let sums = download(&self.device, &self.continuity, 0..2 * self.parts, what)?;
        Ok(compensated(&sums))
    }

    /// Captures the launches of a step into the graph.
    ///
    /// Errors: [`VoxelError::Cuda`] where the driver fails.
    fn capture(&mut self) -> Result<(), VoxelError> {
        if self.flows.cells == 0 {
            return Ok(());
        }
        let stream = self.device.capture_stream()?;
        let mode = sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL;
        (stream.begin_capture(mode)).map_err(|e| cuda_error("the capture of a step", e))?;
        let recorded = self.record(&stream);
        // The capture ends whatever the recording did, so the stream is usable again.
        let graph = stream.end_capture(sys::CUgraphInstantiate_flags(0));
        recorded?;
        let graph = graph.map_err(|e| cuda_error("the graph of a step", e))?;
        let graph =
            graph.ok_or_else(|| VoxelError::Cuda("the capture of a step gave no graph".into()))?;
        graph
            .upload()
            .map_err(|e| cuda_error("the graph of a step", e))?;
        self.graph = Some(Graph(graph));
        Ok(())
    }

    /// Launches the kernels of a step on `stream`: each wavefront's (every slot's in one launch
    /// where the field is not advected), the boundary faces' amounts and the compensation's.
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch fails.
    fn record(&self, stream: &CudaStream) -> Result<(), VoxelError> {
        let arrays = &self.arrays;
        if self.advect {
            let fronts = &self.flows.wavefronts;
            // The halves of the staged neighbours, `stride` cells per word.
            let stride = stage_stride(&self.flows.sizes);
            let stage_stride = stride as u32;
            let half = stage_words(&self.flows.sizes) / 2;
            let stage = address(&self.stage, stream);
            let halves = [stage, stage + 4 * half];
            for (d, w) in fronts.iter().enumerate() {
                let stage_in = if staged(fronts, d, stride) {
                    halves[d % 2]
                } else {
                    0
                };
                let (stage_out, next_start, next_cells) =
                    if d + 1 < fronts.len() && staged(fronts, d + 1, stride) {
                        let next = &fronts[d + 1];
                        (halves[(d + 1) % 2], next.start, next.cells)
                    } else {
                        (0, 0, 0)
                    };
                launch!(
                    stream,
                    self.k.wavefront,
                    launch_of(w, next_cells),
                    arrays,
                    &w.start,
                    &w.cells,
                    &w.task_first,
                    &w.tasks,
                    &stage_in,
                    &stage_out,
                    &stage_stride,
                    &next_start,
                    &next_cells
                )?;
            }
        } else {
            launch!(
                stream,
                self.k.still,
                linear(self.flows.cells, SWEEP_THREADS),
                arrays
            )?;
        }
        let faces = arrays.bound_n as usize;
        if faces > 0 {
            launch!(
                stream,
                self.k.book_faces,
                linear(faces, SWEEP_THREADS),
                arrays
            )?;
        }
        if self.parts > 0 {
            launch!(
                stream,
                self.k.book_continuity,
                linear(LANES * self.parts, SWEEP_THREADS),
                arrays,
                &self.parts_arg
            )?;
        }
        Ok(())
    }

    /// The concentration of each slot.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    /// Checks the guard past the staged neighbours' scratch ([`STAGE_GUARD`]), if any.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails or a kernel wrote into the guard.
    fn check_stage_guard(&self) -> Result<(), VoxelError> {
        if self.stage_guard == 0 {
            return Ok(());
        }
        let words = stage_words(&self.flows.sizes) as usize;
        let what = "the guard of the staged neighbours from the device";
        let guard = download(
            &self.device,
            &self.stage,
            words..words + self.stage_guard,
            what,
        )?;
        match guard.iter().position(|&w| w != STAGE_CANARY) {
            None => Ok(()),
            Some(k) => Err(VoxelError::Cuda(format!(
                "a kernel wrote {} of the {} words of the guard past the staged neighbours' \
                 scratch of {words} words, the first {k} words past its end",
                guard.iter().filter(|&&w| w != STAGE_CANARY).count(),
                self.stage_guard
            ))),
        }
    }

    fn values(&self) -> Result<Vec<R>, VoxelError> {
        let what = "the concentrations from the device";
        download(
            &self.device,
            &self.u[self.current],
            0..self.flows.cells,
            what,
        )
    }
}

impl<R: Real> DeviceTransport for Sweep<R> {
    fn synchronize(&self) -> Result<(), VoxelError> {
        self.device.synchronize()
    }

    fn step(&mut self, boundaries: &[Boundary], t: f64, h: f64) -> Result<(), VoxelError> {
        let Some(graph) = &self.graph else {
            return Ok(());
        };
        let stream = self.device.stream().clone();
        let n = boundaries.len();
        self.step_host[0] = h.to_bits();
        self.step_host[1] = address(&self.u[self.current], &stream);
        self.step_host[2] = address(&self.u[1 - self.current], &stream);
        for (b, boundary) in boundaries.iter().enumerate() {
            self.step_host[3 + b] = boundary.inflow.at(t).to_bits();
            self.step_host[3 + n + b] = boundary.inflow.at(t + h).to_bits();
        }
        (stream.memcpy_htod(&self.step_host, &mut self.step.slice))
            .map_err(|e| cuda_error("the step to the device", e))?;
        // SAFETY: the graph's kernels use only the sweep's buffers and its flows', alive while it
        // is; it runs on the engine's stream after the copy above, in order.
        unsafe {
            cudarc::driver::result::graph::launch(graph.0.cu_graph_exec(), stream.cu_stream())
        }
        .map_err(|e| cuda_error("the graph of a step", e))?;
        self.current = 1 - self.current;
        Ok(())
    }

    fn state(&self) -> Result<Vec<f64>, VoxelError> {
        self.check_stage_guard()?;
        let u = self.values()?;
        Ok((self.flows.cell_slots().par_iter())
            .map(|&s| u[s as usize].to_f64())
            .collect())
    }

    fn registers(&self) -> Result<Vec<f64>, VoxelError> {
        let slots = self.flows.cell_slots();
        if R::PRECISION == contracts::Precision::Double {
            return Ok(vec![0.0; slots.len()]);
        }
        let what = "the registers from the device";
        let register = download(&self.device, &self.register, 0..self.flows.cells, what)?;
        Ok(slots.par_iter().map(|&s| register[s as usize]).collect())
    }

    fn tissue(&self) -> Result<Vec<f32>, VoxelError> {
        let u = self.values()?;
        Ok((self.flows.voxel_slot.par_iter())
            .map(|&s| match s {
                NONE => f32::NAN,
                s => super::as_value(u[s as usize].to_f64()),
            })
            .collect())
    }

    fn nodes(&self) -> Result<Vec<f32>, VoxelError> {
        let nodes = self.flows.nodes;
        if nodes == 0 {
            return Ok(Vec::new());
        }
        let values = (self.node_values.lock()).unwrap_or_else(|e| e.into_inner());
        let stream = self.device.stream();
        let u = address(&self.u[self.current], stream);
        let (slots, out) = (
            address(&self.flows.node_slots, stream),
            address(&values, stream),
        );
        let n = nodes as u64;
        launch!(
            stream,
            self.k.gather,
            linear(nodes, SWEEP_THREADS),
            &u,
            &slots,
            &n,
            &out
        )?;
        let u = download(&self.device, &values, 0..nodes, "the nodes' concentrations")?;
        Ok(u.into_iter().map(|u| u.to_f64() as f32).collect())
    }

    fn field_levels(&mut self, first: usize) -> Result<PendingLevels, VoxelError> {
        let u = address(&self.u[self.current], self.device.stream());
        (self.flows.pyramid).levels(u, self.arrays.porosity, first)
    }

    fn set_state(&mut self, values: &[f64]) -> Result<(), VoxelError> {
        let mut slotted = vec![R::from_f64(0.0); self.flows.cells];
        for (&s, &v) in self.flows.cell_slots().iter().zip(values) {
            slotted[s as usize] = R::from_f64(v);
        }
        (self
            .device
            .stream()
            .memcpy_htod(&slotted, &mut self.u[self.current].slice))
        .map_err(|e| cuda_error("the concentrations to the device", e))?;
        // No remainder of a rounding before them.
        self.register.zero()?;
        self.device.synchronize()
    }

    fn amounts(&self) -> Result<(f64, f64), VoxelError> {
        if self.parts == 0 {
            return Ok((0.0, 0.0));
        }
        let parts = self.amount_parts()?;
        let (bricks, chunks) = parts.split_at(self.bricks);
        Ok((tree_combine(bricks).value(), tree_combine(chunks).value()))
    }

    fn sum_parts(&self) -> Result<super::SumParts, VoxelError> {
        Ok(super::SumParts {
            amounts: self.amount_parts()?,
            continuity: self.continuity_parts()?,
        })
    }

    fn graph_memory(&self) -> u64 {
        self.graph_memory
    }

    fn bounds(&self) -> (f64, f64) {
        (self.bound, self.rate)
    }

    fn ball_chunk_sums(&self) -> Result<BallChunkSums, VoxelError> {
        let (Some(w), Some(b)) = (&self.flows.wells, &self.balls) else {
            return Ok(Vec::new());
        };
        let what = "the sums of the balls' tasks from the device";
        let tasks = download(&self.device, &w.tasks, 0..w.task_count, what)?;
        let sums = download(&self.device, &b.task_sums, 0..2 * w.task_count, what)?;
        let mut all: Vec<_> = (tasks.iter().zip(sums.as_chunks::<2>().0))
            .map(|(t, s)| ((t.well, t.chunk), *s))
            .collect();
        all.sort_unstable_by_key(|(key, _)| *key);
        Ok(all)
    }

    fn rates(&self) -> Result<Vec<f64>, VoxelError> {
        let stream = self.device.stream();
        let cells = self.flows.cells;
        let rates = Buffer::<f64>::zeros(&self.device, cells.max(1))?;
        let r = address(&rates, stream);
        let cfg = linear(cells, SWEEP_THREADS);
        launch!(stream, self.k.cell_rates, cfg, &self.arrays, &r)?;
        let rates = download(&self.device, &rates, 0..cells, "the cells' rates")?;
        Ok((self.flows.cell_slots().par_iter())
            .map(|&s| rates[s as usize])
            .collect())
    }

    fn uncarried_sink(&self, dt: f64) -> Result<Option<(usize, f64, f64)>, VoxelError> {
        let f = &self.flows;
        if !self.advect || f.source.is_none() || f.cells == 0 {
            return Ok(None);
        }
        let key = [self.arrays.porosity.to_bits(), self.arrays.volume.to_bits()];
        let mut carried = f.sinks_carried.lock().expect("the sinks' checks");
        if carried
            .iter()
            .any(|&(k, longest)| k == key && dt <= longest)
        {
            return Ok(None);
        }
        let stream = self.device.stream();
        let voxels = f.voxel_slot.len() as u64;
        let first = Buffer::from_host(&self.device, &[u64::MAX])?;
        let (slots, at) = (address(&f.voxel_slots, stream), address(&first, stream));
        launch!(
            stream,
            self.k.sinks,
            linear(voxels as usize, SWEEP_THREADS),
            &self.arrays,
            &slots,
            &voxels,
            &dt,
            &at
        )?;
        let voxel = download(&self.device, &first, 0..1, "the first sink")?[0];
        if voxel == u64::MAX {
            match carried.iter_mut().find(|(k, _)| *k == key) {
                Some((_, longest)) => *longest = longest.max(dt),
                None => carried.push((key, dt)),
            }
            return Ok(None);
        }
        let out = Buffer::<f64>::zeros(&self.device, 2)?;
        let (slot, o) = (
            u64::from(f.voxel_slot[voxel as usize]),
            address(&out, stream),
        );
        launch!(
            stream,
            self.k.sink_of,
            linear(1, 1),
            &self.arrays,
            &slot,
            &o
        )?;
        let values = download(&self.device, &out, 0..2, "the sink")?;
        Ok(Some((voxel as usize, values[0], values[1])))
    }

    fn blood(&self) -> DeviceBlood {
        let stream = self.device.stream();
        DeviceBlood {
            u: address(&self.u[self.current], stream),
            register: address(&self.register, stream),
            word: self.arrays.word,
            voxel_slot: address(&self.flows.voxel_slots, stream),
            slots: self.flows.cells as u64,
            porosity: self.arrays.porosity,
            volume: self.arrays.volume,
            single: R::PRECISION == contracts::Precision::Single,
        }
    }

    fn totals(&self) -> Result<(Vec<f64>, Vec<f64>, f64), VoxelError> {
        let faces = self.flows.bound_of_host.len();
        let what = "the boundary's amounts from the device";
        let inflow = compensated(&download(&self.device, &self.inflow, 0..2 * faces, what)?);
        let outflow = compensated(&download(&self.device, &self.outflow, 0..2 * faces, what)?);
        // As the CPU: per boundary, a compensated sum over its faces in the order of their keys.
        let (n, order) = (self.flows.boundaries, &self.flows.bound_order);
        let of = |f: usize| self.flows.bound_of_host[f] as usize;
        let inflow = boundary_totals(n, order, of, |f| inflow[f].value());
        let outflow = boundary_totals(n, order, of, |f| outflow[f].value());
        let continuity = tree_combine(&self.continuity_parts()?).value();
        Ok((inflow, outflow, continuity))
    }
}

/// The compensated sums a device keeps as pairs of doubles, a running sum and its compensation.
fn compensated(pairs: &[f64]) -> Vec<Neumaier> {
    (pairs.as_chunks::<2>().0.iter())
        .map(|&[sum, c]| Neumaier::from_parts(sum, c))
        .collect()
}
