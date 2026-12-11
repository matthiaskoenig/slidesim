//! The implicit sweep of one field on a CUDA device ([`Sweep`]) (`kernels/sweep.cu`, compiled
//! without fused multiply-adds). In double the CPU's sweep ([`super::sweep`]) operation for
//! operation, its bits. In single every value, sum, product and update in `float` and each cell's
//! amount in i64 fixed point, a unit `2^-e` mM um^3 ([`fixed_scale`]): every amount a step moves
//! is the same integer for the two cells it moves between, so the balance closes exactly
//! ([`DeviceTransport::fixed_balance`]), and the wavefront kernel computes in no double.
//!
//! The sweep reads the flows built on the device ([`super::DeviceFlows`]), which the fields of a
//! run share: the cells in their slots (by wavefront, the empty voxels in none), per slot its word,
//! its voxel (whose neighbours' slots, through the voxels' map, are the cell's neighbours), the
//! signed flows of its tissue faces towards `+x`, `+y` and `+z`, its continuity residual in `REAL`
//! and, where the perfusion has one, the voxels' bits of its volume source, with held voxels the
//! records of the held links, in the trees mode what the sweep finds its well links with at each
//! use (their compact table, or the bins of the wells' balls), with the same bits; per node its
//! storage and its in-flowing edges and roots; per boundary face its cell's slot, boundary and
//! flow; the wavefronts as ranges of slots, and the nodes whose balls flow into them as tasks of 32
//! rows of their boxes. Of its own the sweep holds the field's diffusive conductances of the
//! boundary faces in `REAL`, computed on the device from the held links' tissue fractions, and the
//! values at a step's start and at its end, two buffers that swap at each step, read back in the
//! order of the cells. A field that is not advected steps every slot in one launch, its flows (and
//! its source) unread. The sweep carries no diffusion: a field that diffuses solves its implicit
//! diffusion after each step's graph ([`DeviceDiffusion`]), its iterate in the buffer of the values
//! at the step's start.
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

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use cudarc::driver::{
    CudaFunction, CudaGraph, CudaStream, DeviceRepr, LaunchConfig, PushKernelArg, sys,
};
use rayon::prelude::*;

use super::device_plan::{
    BALL, Flows, NODE, Wavefront, address, download, held_links_source, slot_tissue,
};
use super::diffusion::DiffusionTally;
use super::diffusion_gpu::DeviceDiffusion;
use super::plan::{Boundary, NONE, TissueCoefficients};
use super::sweep::boundary_totals;
use super::{BallChunkSums, DeviceBlood, PendingLevels};
use crate::VoxelError;
use crate::cuda::memory::{
    Buffer, Diffusing, Released, link_bit_words, stage_words, transport_bytes, transport_part,
    transport_values,
};
use crate::cuda::wells::wells_source;
use crate::cuda::{CudaDevice, EXTREMUM_BLOCKS, MULTIGRID, REDUCE, Real, cuda_error, linear};
use crate::reduce::{Accumulator, LANES, Neumaier, brick_count, chunks, tree_combine};

/// The source of the sweep's kernels, compiled per precision.
const SOURCE: &str = include_str!("../../kernels/sweep.cu");

/// The source of the implicit diffusion's kernels ([`DeviceDiffusion`]), compiled after the
/// sweep's and the multigrid's into the sweep's module.
const DIFFUSION: &str = include_str!("../../kernels/diffusion.cu");

/// The threads of a block of the sweep's kernels but the wavefronts' (`sweep.cu`'s
/// `SWEEP_THREADS`).
const SWEEP_THREADS: u32 = 256;

/// The threads of a block of a wavefront (`sweep.cu`'s `WAVEFRONT_THREADS`): one warp, so the
/// few thousand cells of a wavefront spread over every multiprocessor, whose double precision
/// units the cells' updates share. Measured on set 10 at 200 um on an RTX 4090, a step of the
/// beads took 27 ms with blocks of 32 threads, 31 ms with 64, 38 ms with 128 and 52 ms with 256.
pub(crate) const WAVEFRONT_THREADS: u32 = 32;

/// The most wavefronts of a phase of the trees, with the trees apart, one launch sweeps in one
/// block (`sweep.cu`'s `tree_wavefronts`, `TREE_FRONTS`): a node of the step's graph, some 7 kB of
/// the card, in place of one per wavefront.
pub(crate) const TREE_FRONTS: usize = 256;

/// The threads of the block of a launch of the trees' wavefronts (`sweep.cu`'s `TREE_THREADS`).
const TREE_THREADS: u32 = 256;

/// The first slots of up to [`TREE_FRONTS`] wavefronts of the trees and the end of the last, an
/// argument of a launch: `sweep.cu`'s `TreeFronts`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct TreeFrontsArg {
    /// The first slot of each wavefront, then the end of the last.
    start: [u32; TREE_FRONTS + 1],
}

// The kernels' `TreeFronts` holds `TREE_FRONTS + 1` slots of 4 bytes.
const _: () = assert!(std::mem::size_of::<TreeFrontsArg>() == (TREE_FRONTS + 1) * 4);

// SAFETY: plain old data of the kernels' `TreeFronts`, an array of the same length.
unsafe impl DeviceRepr for TreeFrontsArg {}

/// Launches the kernel `$f` on `$stream` with `$cfg` and the arguments `$arg`.
macro_rules! launch {
    ($stream:expr, $f:expr, $cfg:expr, $($arg:expr),+ $(,)?) => {{
        let mut builder = $stream.launch_builder(&$f);
        $(builder.arg($arg);)+
        // SAFETY: the arguments match the kernel's parameters in number, type and order (the
        // structs [`ArraysArg`], [`PartsArg`] and [`TreeFrontsArg`] those of the kernels, field
        // for field, their sizes asserted on both sides), and its buffers hold every value it
        // reads and writes: the counts passed are within the buffers allocated from the same
        // flows, and the pointers are of the sweep's buffers and its flows', alive while it is.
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

    /// The remainder of each cell's amount over its storage times its concentration in mM um^3,
    /// in the order of [`DeviceTransport::state`]: in single precision its fixed-point amount
    /// less `S u` (the storage in double), 0 for each in double precision.
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy fails.
    fn remainders(&self) -> Result<Vec<f64>, VoxelError>;

    /// The balance residual in the units of the fixed point in single precision ([`super::
    /// Transport::fixed_balance`]); `None` in double.
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch or a copy fails.
    fn fixed_balance(&self) -> Result<Option<i128>, VoxelError>;

    /// In single precision the exponent `e` of the fixed point and each cell's amount in it, in
    /// the order of [`DeviceTransport::state`]; `None` in double.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    fn fixed_amounts(&self) -> Result<Option<(i32, Vec<i64>)>, VoxelError>;

    /// In single precision the total of every slot of the continuity's amounts set to `units` and
    /// the base of the balance moved with them, as if a long run had booked so much continuity,
    /// for the tests ([`crate::testing::preload_continuity`]); nothing in double.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    fn preload_continuity(&mut self, units: i64) -> Result<(), VoxelError>;

    /// The value of the first tissue cell set to NaN on the device, its amount kept, past the
    /// checks of [`DeviceTransport::set_state`], as a value gone wrong in a step would be, for
    /// the tests ([`crate::testing::poison_a_value`]).
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    fn poison_a_value(&mut self) -> Result<(), VoxelError>;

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

    /// The greatest rate `q_in / S` over the cells in 1/s (0 where the field is not advected), a
    /// fixed-order extremum on the device.
    fn rate(&self) -> f64;

    /// The tally of the implicit diffusion's steps so far, `None` where the field does not
    /// diffuse ([`super::Transport::diffusion`]).
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy fails.
    fn diffusion(&self) -> Result<Option<DiffusionTally>, VoxelError>;

    /// The sums of the in-flows into the balls' nodes and of their terms of each task of the
    /// last step (32 rows of a well's box), by the task's well and chunk
    /// ([`super::Transport::ball_chunk_sums`]), in double; none without wells or in single, whose
    /// tasks add up no sums.
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy fails.
    fn ball_chunk_sums(&self) -> Result<BallChunkSums, VoxelError>;

    /// The rate `q_in / S` of each cell in 1/s in the order of [`DeviceTransport::state`] (0
    /// where the field is not advected), whose greatest is [`DeviceTransport::rate`].
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch or a copy fails.
    fn rates(&self) -> Result<Vec<f64>, VoxelError>;

    /// The blood of the tissue cells after the steps queued, for the cells to exchange with: the
    /// buffer of the current values, in single precision the amounts in fixed point and where
    /// the cells book what they exchange, and the flows' words and voxels' slots.
    fn blood(&self) -> DeviceBlood;

    /// Opens the exchange of the blood for a launch of the cells (`kernels/cells.cu`), whose
    /// amounts the next step folds into their totals (`fold_slots`): the exchange's slots hold
    /// those of one launch, within the scale's bound, so a launch of the cells runs once per
    /// step of the transport at most.
    ///
    /// Errors: [`VoxelError::Contract`] where the exchange is open already: the cells launched
    /// since the last step.
    fn open_exchange(&mut self) -> Result<(), VoxelError>;

    /// Whether an integer of the fixed point left its range since time 0 ([`OVERFLOW_WORD`]): the
    /// field's concentrations went far past the largest its scale was set for
    /// ([`DeviceTransport::concentration_bound`]), so its amounts and values cannot be trusted;
    /// `false` in double, which has no fixed point.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    fn fixed_overflow(&self) -> Result<bool, VoxelError>;

    /// In single precision the largest concentration in mM the scale of the fixed point holds
    /// ([`FixedBounds::c_max`], 1 mM where it is 0, as [`fixed_scale`] takes it); `None` in
    /// double.
    fn concentration_bound(&self) -> Option<f64>;

    /// In single precision the scale of the fixed point set anew for the concentrations up to
    /// `c_max` mM ([`fixed_scale`]), above or below the one it had: the totals so far shifted to
    /// it and the cells' amounts taken anew from their values, so the balance stays closed.
    /// Nothing in double.
    ///
    /// Errors: [`VoxelError::Contract`] where the scale refuses `c_max` ([`fixed_scale`]) or a
    /// total so far does not fit the finer scale; [`VoxelError::Cuda`] where a copy or a launch
    /// fails.
    fn bound_concentrations(&mut self, c_max: f64) -> Result<(), VoxelError>;

    /// The graph of a step dropped, as flows without cells have none, for the tests
    /// ([`crate::testing::drop_step_graph`]): each step then launches nothing.
    fn drop_graph(&mut self);

    /// Makes each step's diffusion in double restart once at its first convergence, for the tests
    /// ([`crate::testing::restart_the_diffusion_once_a_step`]); nothing where nothing diffuses.
    fn restart_once_a_step(&mut self);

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
pub(crate) struct ArraysArg {
    /// The cells, the slots.
    pub(crate) cells: u64,
    boundaries: u64,
    /// The boundary faces.
    pub(crate) bound_n: u64,
    porosity: f64,
    volume: f64,
    open: f64,
    advect: u64,
    step: u64,
    word: u64,
    voxel: u64,
    voxel_slot: u64,
    dims: [u32; 4],
    held_links: u64,
    walk: u64,
    flow: u64,
    amount: u64,
    residual: u64,
    source_voxels: u64,
    source_rate: f64,
    node_storage: u64,
    node_in_flow: u64,
    node_even: u64,
    well_rows: u64,
    node_well_start: u64,
    node_wells: u64,
    tasks: u64,
    task_sums: u64,
    ball_done: u64,
    ball_in: u64,
    node_start: u64,
    node_split: u64,
    node_from: u64,
    node_flow: u64,
    bound_cell: u64,
    bound_of: u64,
    bound_flow: u64,
    bound_diffusive: u64,
    bound_weight: u64,
    inflow: u64,
    outflow: u64,
    continuity: u64,
}

// The kernels' `Arrays` holds 42 fields of 8 bytes, the grid's dims two.
const _: () = assert!(std::mem::size_of::<ArraysArg>() == 42 * 8);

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

/// Whether the sweeps compiled now keep no walked link out of a tissue cell, for the tests
/// ([`crate::testing::rewalk_every_out_link`]).
pub(crate) static REWALK: AtomicBool = AtomicBool::new(false);

/// Whether the step graphs recorded now launch the tissue's wavefronts without their parts' sums
/// of the links' in-flows, for the tests ([`crate::testing::forget_the_link_sums`]): their cells
/// then trap.
pub(crate) static FORGET_LINK_SUMS: AtomicBool = AtomicBool::new(false);

/// The most out-flows of a tissue cell into its balls' nodes that the single precision walk of
/// the bins keeps while it walks them (`sweep.cu`'s `WALKED_OUT`); a cell with more walks them
/// again once its value is known. On set 1000 trees at 100 um a tissue cell has 2.6 links out on
/// average, and with 4 kept one cell in ten walked again (a step of 209.7 ms; 202.3 with 6, 186.6
/// with 8, 180.5 with 12, 16 or 24, at 4 balls at a time).
pub(crate) const WALKED_OUT: u32 = 16;

/// The balls of a bin that the single precision walk takes at a time (`sweep.cu`'s
/// `WALK_BATCH`): their loads issued side by side, a round of loads for all of them rather than
/// one after the other's (the walk's time is the latency of its chain of loads). On set 1000
/// trees at 100 um a bin lists at most 19 balls for a voxel, 6.3 on average, and 16 at a time take
/// a step of 160.6 ms (165.6 with 12, 170.6 with 8, 180.5 with 4; with 32 the registers spill,
/// 290 ms), 16 links out kept.
pub(crate) const WALK_BATCH: u32 = 16;

/// The links of a tissue cell that the single precision sweep takes from the compact table at a
/// time (`sweep.cu`'s `TABLE_BATCH`). On set 1000 trees at 100 um a tissue cell has 4.0 links on
/// average; in the kernel as built (no link out kept, the nodes' values fetched, the row's start
/// loaded early, one block a multiprocessor stated) 14 at a time take a step of 112.5 ms; with the
/// nodes' amounts fetched too, 12 take 114.7, 14 take 112.8 and 16 take 114.4: the registers and
/// the code the compiler lays out move the step more than the rounds of loads do
/// (`docs/methods/voxel/transport.md`, "The compact table").
pub(crate) const TABLE_BATCH: u32 = 14;

/// The source of the sweep's kernels, the files it takes before `sweep.cu` included, and its
/// NVRTC options.
fn sweep_source() -> (String, Vec<String>) {
    let source = format!(
        "{REDUCE}\n{}\n{}\n{SOURCE}\n{MULTIGRID}\n{DIFFUSION}",
        wells_source(),
        held_links_source()
    );
    let kept = match REWALK.load(Ordering::Relaxed) {
        true => 0,
        false => WALKED_OUT,
    };
    let options = vec![
        format!("-DWAVEFRONT_THREADS={WAVEFRONT_THREADS}"),
        format!("-DTREE_FRONTS={TREE_FRONTS}"),
        format!("-DSWEEP_WALKED_OUT={kept}"),
        format!("-DSWEEP_WALK_BATCH={WALK_BATCH}"),
        format!("-DSWEEP_TABLE_BATCH={TABLE_BATCH}"),
    ];
    (source, options)
}

/// The PTX of the sweep's kernels on `device` in `precision`, as a sweep compiles them, for the
/// tests ([`crate::testing::sweep_ptx`]).
///
/// Errors: [`VoxelError::Cuda`] where NVRTC fails.
pub(crate) fn sweep_ptx(
    device: &CudaDevice,
    precision: contracts::Precision,
) -> Result<String, VoxelError> {
    let (source, options) = sweep_source();
    let options: Vec<&str> = options.iter().map(String::as_str).collect();
    device.ptx("sweep", &source, precision, &options)
}

/// The registers and the bytes of local memory a thread of the sweep's kernel `name` takes on
/// `device` in `precision`, as a sweep compiles it, for the tests
/// ([`crate::testing::sweep_kernel_resources`]).
///
/// Errors: [`VoxelError::Cuda`] where NVRTC or the driver fail, or the module has no such kernel.
pub(crate) fn sweep_kernel_resources(
    device: &CudaDevice,
    precision: contracts::Precision,
    name: &str,
) -> Result<(u32, u32), VoxelError> {
    let (source, options) = sweep_source();
    let options: Vec<&str> = options.iter().map(String::as_str).collect();
    let module = device.module("sweep", &source, precision, &options)?;
    let f = module.function(name)?;
    let what = |e| cuda_error(&format!("the attributes of the kernel {name}"), e);
    let regs = f.num_regs().map_err(what)?;
    let local = f.local_size_bytes().map_err(what)?;
    Ok((regs as u32, local as u32))
}

/// The checks of the fixed point's range of the single sweep on `device` on their own
/// (`sweep.cu`'s `range_checks`): per case `(v, k, amount)` whether the check of the product
/// `v k` or of the amount fails, as a kernel's thread would set the overflow word, for the tests
/// ([`crate::testing::fixed_range_checks`]).
///
/// Errors: [`VoxelError::Cuda`] where NVRTC, an allocation, the launch or a copy fails.
pub(crate) fn fixed_range_checks(
    device: &CudaDevice,
    cases: &[(f32, f32, i64)],
) -> Result<Vec<bool>, VoxelError> {
    let (source, options) = sweep_source();
    let options: Vec<&str> = options.iter().map(String::as_str).collect();
    let module = device.module("sweep", &source, contracts::Precision::Single, &options)?;
    let range_checks = module.function("range_checks")?;
    let v: Vec<f32> = cases.iter().map(|c| c.0).collect();
    let k: Vec<f32> = cases.iter().map(|c| c.1).collect();
    let amount: Vec<i64> = cases.iter().map(|c| c.2).collect();
    let (v, k, amount) = (
        Buffer::from_host(device, &v)?,
        Buffer::from_host(device, &k)?,
        Buffer::from_host(device, &amount)?,
    );
    let failed = Buffer::<u32>::zeros(device, cases.len())?;
    let stream = device.stream();
    let n = cases.len() as u64;
    let (v, k, amount, out) = (
        address(&v, stream),
        address(&k, stream),
        address(&amount, stream),
        address(&failed, stream),
    );
    launch!(
        stream,
        range_checks,
        linear(cases.len(), SWEEP_THREADS),
        &v,
        &k,
        &amount,
        &n,
        &out
    )?;
    let failed = download(device, &failed, 0..cases.len(), "the range checks")?;
    Ok(failed.into_iter().map(|f| f != 0).collect())
}

/// The slots of the continuity's amounts and of the amounts the cells exchange in single
/// precision (`sweep.cu`'s `CONTINUITY_SLOTS`), an i64 each: a warp adds its sum to one of them,
/// so the warps' integer atomics do not wait on each other.
pub(crate) const CONTINUITY_SLOTS: usize = 1024;

/// The words of the continuity's and of the exchange's buffer in single precision: the slots, an
/// i64 each that the step's warps add to, then each slot's total, an i128 of two words, that the
/// end of each step folds the slot into (`sweep.cu`'s `fold_slots`).
const SLOT_WORDS: usize = 3 * CONTINUITY_SLOTS;

/// The word of the continuity's buffer in single precision after its slots and totals: the
/// overflow word (`sweep.cu`'s `OVERFLOW_WORD`), which a kernel sets to 1 where an integer of the
/// fixed point leaves the range the scale was set for (2^62 in magnitude, twice the scale's 2^61):
/// a step's amount `rint(k x)` (which `__float2ll_rn` would saturate), a cell's amount as a step
/// reads it and writes it, the cells' write-back of a blood's or a bile's amount, or a part's sum
/// of the amounts wrapping its i64. Never cleared: [`DeviceTransport::fixed_overflow`].
pub(crate) const OVERFLOW_WORD: usize = SLOT_WORDS;

/// The words of the step's buffer before the boundaries' inflows (`sweep.cu`'s `STEP_HEAD`): the
/// step and the addresses of the values at its start and end, in single precision also `2^e` and
/// `2^-e`, and a tissue cell's storage and volume source per tissue fraction.
pub(crate) fn step_head(precision: contracts::Precision) -> usize {
    match precision {
        contracts::Precision::Single => 5,
        contracts::Precision::Double => 3,
    }
}

/// What the scale of a field's fixed-point amounts in single precision follows from
/// ([`fixed_scale`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FixedBounds {
    /// The storage of all cells in um^3, at least theirs.
    pub(crate) storage: f64,
    /// The largest flow through a face in um^3/s, at least: the flows into the cells across the
    /// boundaries and from the volume sources, of which every face's flow is a part.
    pub(crate) flow: f64,
    /// The step in s.
    pub(crate) dt: f64,
    /// The largest concentration in mM: the initial's and the inflows'.
    pub(crate) c_max: f64,
}

impl FixedBounds {
    /// The bounds of a transport whose voxels hold `tissue_samples` samples of tissue in all
    /// (`crate::fractions::SAMPLES` per voxel, its tissue fraction their share) of the volume
    /// `volume` um^3 each at the porosity `porosity`, whose nodes hold `lumen` um^3, whose
    /// boundary faces' flows into their cells are `inflows` um^3/s (as the device holds them; the
    /// positive ones summed in ascending order, which no order of the faces changes), whose tissue
    /// has the volume source `rate` per s (none for 0), at the step `dt` s with the concentrations
    /// up to `c_max` mM: the one computation of a device's sweep and of its emulation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn of(
        tissue_samples: u64,
        volume: f64,
        porosity: f64,
        lumen: f64,
        mut inflows: Vec<f64>,
        rate: f64,
        dt: f64,
        c_max: f64,
    ) -> FixedBounds {
        let tissue = tissue_samples as f64 / crate::fractions::SAMPLES as f64 * volume;
        inflows.retain(|&q| q > 0.0);
        inflows.sort_by(f64::total_cmp);
        let inflow: f64 = inflows.iter().sum();
        FixedBounds {
            storage: porosity * tissue + lumen,
            flow: inflow + rate.max(0.0) * tissue,
            dt,
            c_max,
        }
    }
}

impl FixedBounds {
    /// What the fixed point of a device's sweep in single precision of `plan` follows from
    /// ([`FixedBounds::of`] as `transport::Transport::on_device` takes it): its tissue, its nodes'
    /// lumen, its boundary faces' flows into their cells rounded to float, its volume source, its
    /// step and the largest of its initial and inflow concentrations. The CPU's copies of single
    /// precision take their scale from it: the emulated sweep
    /// ([`crate::partition::emulate::PartedSweep`]) and the diffusion
    /// ([`crate::transport::Diffusion`]).
    pub(crate) fn of_plan(plan: &super::TransportPlan) -> FixedBounds {
        let samples = crate::fractions::SAMPLES as u64;
        let tissue_samples: u64 = (plan.fractions.lumen_samples().par_iter())
            .map(|&m| samples - u64::from(m))
            .sum();
        let lumen: f64 = plan.storage[plan.tissue_cells..].iter().sum();
        let inflows: Vec<f64> = (plan.boundary_faces.iter())
            .map(|f| f64::from(f.flow as f32))
            .collect();
        let c_max = (plan.boundaries.iter()).fold(plan.initial, |c, b| c.max(b.inflow.max()));
        FixedBounds::of(
            tissue_samples,
            plan.grid.voxel_volume_um3(),
            plan.porosity,
            lumen,
            inflows,
            plan.source_rate,
            plan.dt,
            c_max,
        )
    }
}

/// The least and the greatest exponent of the fixed point: the floats `2^e`, `2^-e` and `h 2^e`
/// of the kernels stay normal.
pub(crate) const FIXED_EXPONENTS: std::ops::RangeInclusive<i32> = -60..=100;

/// The exponent `e` of the scale of a field's fixed-point amounts in single precision, a unit
/// `2^-e` mM um^3: the largest with `storage c_max 2^e <= 2^61` (every cell's amount, and their
/// sum) and `2 dt flow c_max 2^e <= 2^61` (an amount a face moves in a step, twice the step for a
/// rest of a step taken whole), so the amounts, their sums and a step's amounts keep 2 bits of
/// room below `2^63`; a concentration of 0 everywhere is taken as 1 mM, and nothing to hold at all
/// (no storage, no flow) takes 0.
///
/// Errors: [`VoxelError::Contract`] for bounds that are not finite or below 0, and for an `e`
/// outside [`FIXED_EXPONENTS`], naming the bounds.
pub(crate) fn fixed_scale(bounds: &FixedBounds) -> Result<i32, VoxelError> {
    let c = if bounds.c_max > 0.0 {
        bounds.c_max
    } else {
        1.0
    };
    let largest = (bounds.storage * c).max(2.0 * bounds.dt * bounds.flow * c);
    let refused = |why: &str| {
        VoxelError::Contract(contracts::ContractError::Invalid(format!(
            "the fixed point of single precision: {why} (the storage {:e} um^3, the flow {:e} \
             um^3/s, the step {:e} s, the largest concentration {:e} mM)",
            bounds.storage, bounds.flow, bounds.dt, bounds.c_max
        )))
    };
    let finite = [bounds.storage, bounds.flow, bounds.dt, bounds.c_max];
    if !finite.iter().all(|x| x.is_finite() && *x >= 0.0) || !largest.is_finite() {
        return Err(refused("its bounds are not finite and at least 0"));
    }
    if largest == 0.0 {
        return Ok(0);
    }
    let mut e = (61.0 - largest.log2()).floor() as i32;
    while largest * 2f64.powi(e) > 2f64.powi(61) {
        e -= 1;
    }
    if !FIXED_EXPONENTS.contains(&e) {
        return Err(refused(&format!(
            "its scale 2^-{e} lies outside 2^-{} to 2^{}",
            FIXED_EXPONENTS.end(),
            -FIXED_EXPONENTS.start()
        )));
    }
    Ok(e)
}

/// The fixed point of a field's amounts in single precision.
#[derive(Debug, Clone, Copy)]
struct FixedPoint {
    /// What the scale follows from.
    bounds: FixedBounds,
    /// The scale's exponent: a unit is `2^-e` mM um^3.
    e: i32,
    /// The base of the balance: the cells' amount less the totals (entered less left, the
    /// continuity's and the exchanged amounts) when the state was last set.
    base: i128,
}

/// An i128 from its two words, low then high, as a sweep's kernels keep it (`add_i128`).
fn i128_of(low: f64, high: f64) -> i128 {
    (i128::from(high.to_bits() as i64) << 64) | i128::from(low.to_bits())
}

/// The two words of `x`, as [`i128_of`] reads them.
fn words_of(x: i128) -> [f64; 2] {
    [f64::from_bits(x as u64), f64::from_bits((x >> 64) as u64)]
}

/// The kernels of the sweep.
struct Kernels {
    /// A wavefront's cells: `wavefront` with the trees apart and without wells, else the one
    /// chain's, which walks the well links (`wavefront_chain`, `wavefront_walked`,
    /// `wavefront_table`).
    wavefront: CudaFunction,
    /// With the trees apart, up to [`TREE_FRONTS`] wavefronts of a phase of the trees in one
    /// block (`tree_wavefronts`).
    trees: CudaFunction,
    /// With the trees apart and wells, the passes before and after the tissue's wavefronts: the
    /// tissue cells' in-flows from their links' nodes (`links_before_table`, `links_before_bins`),
    /// and their links out (single, `links_after_table`, `links_after_bins`) or the draining
    /// nodes' in-flows from their balls (double, `balls_after`).
    passes: Option<[CudaFunction; 2]>,
    /// Every cell of a field that is not advected.
    still: CudaFunction,
    /// The boundary faces' amounts of a step.
    book_faces: CudaFunction,
    /// The compensation's amounts of a step per brick and chunk.
    book_continuity: CudaFunction,
    /// The continuity's or the exchange's slots folded into their totals, in single precision.
    fold_slots: CudaFunction,
    /// The amounts of each brick and chunk.
    amount_bricks: CudaFunction,
    /// The fixed-point amounts from the values, in single precision.
    set_amounts: CudaFunction,
    /// The values of some slots.
    gather: CudaFunction,
    /// The field's diffusive conductances of the boundary faces.
    field_faces: CudaFunction,
    /// The field's greatest diffusion rate and greatest rate per block.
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
    /// The sums of each task's rows in double precision: of the in-flows and of the terms; a
    /// single value in single, whose tasks add their links' amounts to their nodes' own.
    task_sums: Buffer<f64>,
    /// The tasks finished of each node whose balls flow into it, 0 between steps.
    ball_done: Buffer<u32>,
    /// In double per well its ball's in-flows into its node and their advected amounts, two
    /// values (`balls_after`, with the trees apart); a single value in single.
    ball_in: Buffer<f64>,
    /// With the trees apart the in-flows of the tissue cells of a part of the tissue's
    /// wavefronts from their links' nodes ([`crate::cuda::memory::FlowCounts::summed`], 16
    /// bytes each): two floats and an i64 of fixed point in single, two doubles in double; one
    /// cell's else.
    summed: Buffer<f64>,
    /// With the trees apart the flags of the well links of each group of 32 slots, two bits a
    /// group ([`link_bit_words`], `sweep.cu`'s `link_flags_*`), by which the passes and the
    /// tissue's wavefronts skip the groups without links in or out; a single value else.
    link_bits: Buffer<u32>,
}

/// A part of the tissue's wavefronts with the trees apart, whose cells' in-flows from their
/// links' nodes the pass before it sums ([`crate::cuda::memory::SUMMED_PARTS`]).
#[derive(Debug, Clone, Copy)]
struct SummedPart {
    /// Its first wavefront.
    front: usize,
    /// Its first slot.
    first: u64,
    /// Its slots.
    count: u64,
}

/// The parts of the tissue's wavefronts `fronts` of `wavefronts`, in their order, each of whole
/// wavefronts of at most `most` cells together (a wavefront of more alone).
fn summed_parts(wavefronts: &[Wavefront], fronts: Range<usize>, most: u64) -> Vec<SummedPart> {
    let mut parts: Vec<SummedPart> = Vec::new();
    for d in fronts {
        let w = &wavefronts[d];
        let cells = u64::from(w.cells);
        match parts.last_mut() {
            Some(part) if part.count + cells <= most => part.count += cells,
            _ => parts.push(SummedPart {
                front: d,
                first: u64::from(w.start),
                count: cells,
            }),
        }
    }
    parts
}

/// The parts of the tissue's wavefronts of `flows` whose cells' in-flows from their links' nodes
/// the sweep of an advected field sums in a pass before each, with the trees apart and wells
/// ([`summed_parts`]); none else.
fn summed_parts_of<R: Real>(flows: &Flows<R>) -> Vec<SummedPart> {
    match flows.apart.filter(|_| flows.wells.is_some()) {
        Some([tissue, draining]) => {
            summed_parts(&flows.wavefronts, tissue..draining, flows.counts.summed)
        }
        None => Vec::new(),
    }
}

/// The kernel launches of a step of an advected field's sweep on `flows`, the nodes of its graph
/// the wavefronts take: a launch per wavefront of the tissue (of every wavefront in the one
/// chain), with the trees apart one per [`TREE_FRONTS`] wavefronts of each phase of the trees, one
/// per part of the tissue's wavefronts summed before it ([`summed_parts_of`]) and the pass after.
pub(crate) fn step_launches<R: Real>(flows: &Flows<R>) -> u64 {
    let depth = flows.wavefronts.len();
    let fronts = match flows.apart {
        Some([tissue, draining]) => {
            (draining - tissue)
                + tissue.div_ceil(TREE_FRONTS)
                + (depth - draining).div_ceil(TREE_FRONTS)
        }
        None => depth,
    };
    (fronts + summed_parts_of(flows).len() + 1) as u64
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
    /// The amount of each slot in single precision, in fixed point ([`FixedPoint`]); a single
    /// value in double.
    amount: Buffer<i64>,
    /// The even amount of each node in single precision (`sweep.cu`'s `node_even`), 0 between
    /// steps; a single value in double.
    even: Buffer<i64>,
    /// The diffusive conductance of each boundary face in um^3/s.
    bound_diffusive: Buffer<R>,
    /// The balls' buffers in the trees mode.
    balls: Option<BallBuffers>,
    /// Whether the wavefronts walk the well links in the one chain (`wavefront_chain`,
    /// `wavefront_walked`, `wavefront_table`), with the tasks' arguments; else `wavefront`.
    chain: bool,
    /// With the trees apart and wells, the parts of the tissue's wavefronts whose cells' in-flows
    /// from their links' nodes the pass before each sums ([`SummedPart`]); empty else.
    summed_parts: Vec<SummedPart>,
    /// The amount that entered through each boundary face, a compensated sum (two doubles); in
    /// single precision an i128 of fixed point (two words, [`i128_of`]).
    inflow: Buffer<f64>,
    /// The amount that left through each boundary face, alike.
    outflow: Buffer<f64>,
    /// The compensation's amount of each brick and chunk, a compensated sum over the steps; in
    /// single precision [`CONTINUITY_SLOTS`] i64 of fixed point and their totals ([`SLOT_WORDS`]),
    /// the bits of each word.
    continuity: Buffer<f64>,
    /// Whether the cells launched since the last step ([`DeviceTransport::open_exchange`]).
    exchange_open: bool,
    /// In single precision the amounts the cells took from the blood (`kernels/cells.cu`),
    /// [`CONTINUITY_SLOTS`] i64 of fixed point and their totals ([`SLOT_WORDS`]); a single value
    /// in double.
    exchanged: Buffer<f64>,
    /// The fixed point of the amounts in single precision, `None` in double.
    fixed: Option<FixedPoint>,
    /// The amounts' partial sums: per brick and chunk a compensated sum.
    sums: Mutex<Buffer<f64>>,
    /// The values of the nodes, gathered from their slots.
    node_values: Mutex<Buffer<R>>,
    /// The check of a volume source's sink ([`DeviceTransport::uncarried_sink`]): the first voxel
    /// whose sink the step does not carry, then that sink's two values as `f64` bits. Held with
    /// the sweep, so that a check takes no buffer of its own at a step.
    sink_check: Mutex<Buffer<u64>>,
    /// The step's buffer: the bits of the step, the addresses of the values at its start and at
    /// its end (in single precision also the fixed point's constants, [`step_head`]), the bits of
    /// each boundary's inflow at the start and then at the end.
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
    /// The implicit diffusion after each step's sweep, `None` where the field does not diffuse.
    diffusion: Option<DeviceDiffusion<R>>,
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
    /// `advect`) on `flows` at the step `dt` s, every cell at `initial`, a step captured into a
    /// graph, the field's diffusive conductances of the boundary faces computed on the device;
    /// its greatest rate ([`DeviceTransport::rate`]) and its greatest diffusion rate computed
    /// there as fixed-order extrema, and with the latter its implicit diffusion
    /// ([`DeviceDiffusion`]) where the field diffuses. Its output's levels are made by the flows'
    /// one pyramid ([`Flows::pyramid`]).
    ///
    /// Errors: [`VoxelError::Memory`] where the sweep and its diffusion do not fit the device's
    /// free memory beside its flows ([`transport_bytes`]), checked before anything is allocated
    /// (the V-cycle's levels where a step first takes them); [`VoxelError::Cuda`] where NVRTC or
    /// the driver fail.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        flows: Arc<Flows<R>>,
        coefficients: TissueCoefficients,
        advect: bool,
        initial: f64,
        bounds: FixedBounds,
        field: &str,
        dt: f64,
    ) -> Result<Sweep<R>, VoxelError> {
        let device = flows.device.clone();
        // With the trees apart and wells a pass before each part of the tissue's wavefronts and
        // one after them.
        let apart_wells = flows.apart.filter(|_| flows.wells.is_some());
        let summed_parts = match advect {
            true => summed_parts_of(&flows),
            false => Vec::new(),
        };
        let launches = match advect {
            true => step_launches(&flows),
            false => 1,
        };
        // The V-cycle's levels are checked where a step first takes them.
        let diffusing = match coefficients.open > 0.0 {
            true => Diffusing::Jacobi,
            false => Diffusing::No,
        };
        device.ensure_fits(
            &transport_part(field),
            transport_bytes(
                &flows.sizes,
                &flows.counts,
                launches,
                diffusing,
                R::PRECISION,
            ),
        )?;
        let (source, options) = sweep_source();
        let options: Vec<&str> = options.iter().map(String::as_str).collect();
        let module = device.module("sweep", &source, R::PRECISION, &options)?;
        // With the trees apart, and without wells, the wavefronts walk no well link; in the one
        // chain they do, in single precision walking the wells' balls in a kernel of its own and
        // reading their compact table in another.
        let table = flows.wells.as_ref().map(|w| w.links.table.is_some());
        let single = R::PRECISION == contracts::Precision::Single;
        let wavefront = match (flows.apart.is_some(), single, table) {
            (true, _, _) | (_, _, None) => "wavefront",
            (false, true, Some(true)) => "wavefront_table",
            (false, true, Some(false)) => "wavefront_walked",
            (false, false, Some(_)) => "wavefront_chain",
        };
        let passes = match (apart_wells, single, table) {
            (Some(_), true, Some(true)) => Some(["links_before_table", "links_after_table"]),
            (Some(_), true, Some(false)) => Some(["links_before_bins", "links_after_bins"]),
            (Some(_), false, Some(true)) => Some(["links_before_table", "balls_after"]),
            (Some(_), false, Some(false)) => Some(["links_before_bins", "balls_after"]),
            _ => None,
        };
        let passes = match passes {
            Some([before, after]) => Some([module.function(before)?, module.function(after)?]),
            None => None,
        };
        let link_flags = match table {
            Some(true) if passes.is_some() => Some(module.function("link_flags_table")?),
            Some(false) if passes.is_some() => Some(module.function("link_flags_bins")?),
            _ => None,
        };
        let k = Kernels {
            wavefront: module.function(wavefront)?,
            trees: module.function("tree_wavefronts")?,
            passes,
            still: module.function("still")?,
            book_faces: module.function("book_faces")?,
            book_continuity: module.function("book_continuity")?,
            amount_bricks: module.function("amount_bricks")?,
            set_amounts: module.function("set_amounts")?,
            fold_slots: module.function("fold_slots")?,
            gather: module.function("gather")?,
            field_faces: module.function("field_faces")?,
            field_bounds: module.function("field_bounds")?,
            cell_rates: module.function("cell_rates")?,
            sinks: module.function("sinks")?,
            sink_of: module.function("sink_of")?,
        };
        let (cells, nodes) = (flows.cells, flows.nodes);
        let bound_n = flows.bound_of_host.len();
        let boundaries = flows.boundaries;
        let dims = flows.sizes.dims;
        let grid_bricks = brick_count(dims);
        let parts = grid_bricks + chunks(nodes);
        // The buffers in the order of `transport_buffers`.
        // A field that diffuses holds its iterate in the values at a step's start, a value per
        // voxel.
        let values = transport_values(&flows.sizes, diffusing);
        let u = [
            Buffer::from_host(&device, &vec![R::from_f64(initial); values])?,
            Buffer::zeros(&device, values)?,
        ];
        let amount = Buffer::zeros(&device, if single { cells } else { 1 })?;
        let even = Buffer::zeros(&device, if single { nodes } else { 1 })?;
        let balls = match &flows.wells {
            Some(w) => Some(BallBuffers {
                task_sums: Buffer::zeros(&device, if single { 0 } else { 2 * w.task_count })?,
                ball_done: Buffer::zeros(&device, w.count.max(1))?,
                ball_in: Buffer::zeros(&device, if single { 1 } else { 2 * w.count })?,
                summed: Buffer::zeros(&device, 2 * (flows.counts.summed as usize).max(1))?,
                link_bits: Buffer::zeros(
                    &device,
                    match flows.counts.summed {
                        0 => 1,
                        _ => link_bit_words(cells as u64) as usize,
                    },
                )?,
            }),
            None => None,
        };
        let stage_guard = STAGE_GUARD.load(Ordering::Relaxed);
        let head = step_head(R::PRECISION);
        let fixed = match single {
            true => Some(FixedPoint {
                bounds,
                e: fixed_scale(&bounds)?,
                base: 0,
            }),
            false => None,
        };
        // In single the overflow word after the slots and their totals.
        let continuity_words = if single { OVERFLOW_WORD + 1 } else { 2 * parts };
        let mut sweep = Sweep {
            device: device.clone(),
            k,
            advect,
            bricks: grid_bricks,
            parts,
            u,
            current: 0,
            amount,
            even,
            bound_diffusive: Buffer::zeros(&device, bound_n)?,
            balls,
            chain: wavefront != "wavefront",
            summed_parts,
            inflow: Buffer::zeros(&device, 2 * bound_n)?,
            outflow: Buffer::zeros(&device, 2 * bound_n)?,
            continuity: Buffer::zeros(&device, continuity_words)?,
            exchanged: Buffer::zeros(&device, if single { SLOT_WORDS } else { 1 })?,
            exchange_open: false,
            fixed,
            sums: Mutex::new(Buffer::zeros(&device, 2 * parts)?),
            node_values: Mutex::new(Buffer::zeros(&device, nodes)?),
            step: Buffer::zeros(&device, head + 2 * boundaries)?,
            sink_check: Mutex::new(Buffer::zeros(&device, 3)?),
            step_host: vec![0; head + 2 * boundaries],
            stage: stage_scratch(&device, stage_words(&flows.counts) as usize, stage_guard)?,
            stage_guard,
            arrays: ArraysArg::default(),
            parts_arg: PartsArg::default(),
            graph: None,
            graph_memory: 0,
            diffusion: None,
            rate: 0.0,
            flows,
            _released: Released(device.clone()),
        };
        let stream = device.stream();
        let f = &sweep.flows;
        let w = f.wells.as_ref();
        let found = w.map(|w| &w.links);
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
            held_links: f.held_links.as_ref().map_or(0, |b| address(b, stream)),
            walk: found.map_or(0, |w| address(&w.walk, stream)),
            flow: address(&f.flow, stream),
            amount: if single {
                address(&sweep.amount, stream)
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
            node_storage: match &f.node_storage_single {
                Some(storage) => address(storage, stream),
                None => address(&f.node_storage, stream),
            },
            node_in_flow: f.node_in_flow.as_ref().map_or(0, |q| address(q, stream)),
            node_even: if single {
                address(&sweep.even, stream)
            } else {
                0
            },
            well_rows: w.map_or(0, |w| address(&w.rows, stream)),
            node_well_start: w.map_or(0, |w| address(&w.node_start, stream)),
            node_wells: w.map_or(0, |w| address(&w.node_wells, stream)),
            tasks: w.map_or(0, |w| address(&w.tasks, stream)),
            task_sums: match b {
                Some(b) if !single => address(&b.task_sums, stream),
                _ => 0,
            },
            ball_done: b.map_or(0, |b| address(&b.ball_done, stream)),
            ball_in: match b {
                Some(b) if !single => address(&b.ball_in, stream),
                _ => 0,
            },
            node_start: address(&f.node_start, stream),
            node_split: address(&f.node_split, stream),
            node_from: address(&f.node_from, stream),
            node_flow: address(&f.node_flow, stream),
            bound_cell: address(&f.bound_cell, stream),
            bound_of: address(&f.bound_of, stream),
            bound_flow: address(&f.bound_flow, stream),
            bound_diffusive: address(&sweep.bound_diffusive, stream),
            bound_weight: address(&f.bound_weight, stream),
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
        let diffusion_rate = sweep.coefficients()?;
        if let Some(flags) = &link_flags {
            sweep.flag_links(flags)?;
        }
        if single {
            sweep.write_constants()?;
            sweep.start_amounts()?;
        }
        let shape = (bound_n, dims);
        sweep.diffusion = DeviceDiffusion::new(
            &device,
            &module,
            &sweep.arrays,
            field,
            coefficients,
            diffusion_rate,
            dt,
            shape,
        )?;
        // The sweep holds all its buffers now: what the driver has left.
        device.synchronize()?;
        device.note_free_memory()?;
        let free = device.free_memory()?;
        sweep.capture()?;
        device.synchronize()?;
        sweep.graph_memory = free.saturating_sub(device.free_memory()?);
        Ok(sweep)
    }

    /// The field's diffusive conductances of the boundary faces and its greatest rate on the
    /// device. Returns its greatest diffusion rate `sum D / S` over the tissue cells in 1/s, 0
    /// where it does not diffuse.
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch or a copy fails.
    fn coefficients(&mut self) -> Result<f64, VoxelError> {
        let stream = self.device.stream();
        let arrays = &self.arrays;
        let bd = arrays.bound_diffusive;
        launch!(
            stream,
            self.k.field_faces,
            linear(self.flows.bound_of_host.len(), SWEEP_THREADS),
            arrays,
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
        self.rate = pairs.iter().map(|p| p[1]).fold(0.0, f64::max);
        Ok(pairs.iter().map(|p| p[0]).fold(0.0, f64::max))
    }

    /// Writes the constants of the fixed point into the step's buffer, on the host and on the
    /// device: `2^e` and `2^-e`, and a tissue cell's storage and volume source per tissue fraction
    /// (`sweep.cu`'s `Fixed`).
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    fn write_constants(&mut self) -> Result<(), VoxelError> {
        let Some(fixed) = self.fixed else {
            return Ok(());
        };
        let pair = |low: f32, high: f32| u64::from(low.to_bits()) | u64::from(high.to_bits()) << 32;
        let two_e = 2f32.powi(fixed.e);
        self.step_host[3] = pair(two_e, 2f32.powi(-fixed.e));
        let a = &self.arrays;
        let sv = (a.porosity * a.volume) as f32;
        let src = (a.source_rate * a.volume) as f32;
        self.step_host[4] = pair(sv, src);
        let stream = self.device.stream();
        (stream.memcpy_htod(&self.step_host, &mut self.step.slice))
            .map_err(|e| cuda_error("the fixed point's constants to the device", e))
    }

    /// The fixed-point amount of each slot from its value now, `rint(2^e S u)`, and the balance's
    /// base from them and the totals so far (single precision).
    ///
    /// Errors: [`VoxelError::Cuda`] where the launch or a copy fails.
    fn start_amounts(&mut self) -> Result<(), VoxelError> {
        if self.fixed.is_none() || self.flows.cells == 0 {
            return Ok(());
        }
        let stream = self.device.stream();
        let u = address(&self.u[self.current], stream);
        launch!(
            stream,
            self.k.set_amounts,
            linear(self.flows.cells, SWEEP_THREADS),
            &self.arrays,
            &u
        )?;
        let amount = self.fixed_amount()?;
        let moved = self.fixed_moved()?;
        if let Some(fixed) = &mut self.fixed {
            fixed.base = amount - moved;
        }
        Ok(())
    }

    /// The sum of the cells' fixed-point amounts (single precision): of each part's sum.
    ///
    /// Errors: [`VoxelError::Cuda`] where the launch or the copy fails.
    fn fixed_amount(&self) -> Result<i128, VoxelError> {
        Ok(self.fixed_parts()?.iter().map(|&x| i128::from(x)).sum())
    }

    /// The fixed-point amounts of each part, the bricks of the grid and then the chunks of the
    /// nodes (single precision).
    ///
    /// Errors: [`VoxelError::Cuda`] where the launch or the copy fails.
    fn fixed_parts(&self) -> Result<Vec<i64>, VoxelError> {
        Ok((self.raw_amount_parts()?.as_chunks::<2>().0.iter())
            .map(|w| w[0].to_bits() as i64)
            .collect())
    }

    /// The fixed-point totals since time 0 of each boundary face (single precision): what entered
    /// and what left, each an i128.
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy fails.
    fn fixed_faces(&self) -> Result<(Vec<i128>, Vec<i128>), VoxelError> {
        let faces = self.flows.bound_of_host.len();
        let what = "the boundary's amounts from the device";
        let of = |buffer: &Buffer<f64>| -> Result<Vec<i128>, VoxelError> {
            let words = download(&self.device, buffer, 0..2 * faces, what)?;
            Ok(words
                .as_chunks::<2>()
                .0
                .iter()
                .map(|w| i128_of(w[0], w[1]))
                .collect())
        };
        Ok((of(&self.inflow)?, of(&self.outflow)?))
    }

    /// The sum of the fixed-point slots `buffer` ([`CONTINUITY_SLOTS`] i64, single precision).
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    fn fixed_slots(&self, buffer: &Buffer<f64>, what: &str) -> Result<i128, VoxelError> {
        let words = download(&self.device, buffer, 0..SLOT_WORDS, what)?;
        let (slots, totals) = words.split_at(CONTINUITY_SLOTS);
        let slots: i128 = slots.iter().map(|w| i128::from(w.to_bits() as i64)).sum();
        let totals: i128 = (totals.as_chunks::<2>().0.iter())
            .map(|w| i128_of(w[0], w[1]))
            .sum();
        Ok(slots + totals)
    }

    /// What the steps moved since time 0 in fixed point (single precision): the amounts entered
    /// less those left through the boundary faces, plus the continuity's amounts, less the
    /// amounts the cells took.
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy fails.
    fn fixed_moved(&self) -> Result<i128, VoxelError> {
        let (inflow, outflow) = self.fixed_faces()?;
        let continuity = self.fixed_slots(&self.continuity, "the continuity's amounts")?;
        let exchanged = self.fixed_slots(&self.exchanged, "the amounts the cells took")?;
        Ok(inflow.iter().sum::<i128>() - outflow.iter().sum::<i128>() + continuity - exchanged)
    }

    /// The fixed-point `x` in mM um^3 (single precision).
    fn units_to_amount(&self, x: i128) -> f64 {
        let e = self.fixed.map_or(0, |f| f.e);
        x as f64 * 2f64.powi(-e)
    }

    /// The fixed point lowered to take the concentrations up to `c_max` (single precision,
    /// [`Sweep::rescale`]). Nothing where the scale takes `c_max` already.
    ///
    /// Errors: those of [`Sweep::rescale`].
    fn take_concentrations(&mut self, c_max: f64) -> Result<(), VoxelError> {
        match self.fixed {
            Some(fixed) if c_max > fixed.bounds.c_max => self.rescale(c_max),
            _ => Ok(()),
        }
    }

    /// The fixed point set to take the concentrations up to `c_max` (single precision): every
    /// total in fixed point shifted by the bits the scale loses or gains (right, an arithmetic
    /// shift which rounds down; left only where no bit leaves the i128; the base of the balance
    /// is taken anew after it), and the constants rewritten. The cells' amounts are the caller's
    /// to take anew ([`Sweep::start_amounts`]).
    ///
    /// Errors: [`VoxelError::Contract`] where the scale refuses `c_max` ([`fixed_scale`]) or a
    /// total does not fit the finer scale; [`VoxelError::Cuda`] where a copy fails.
    fn rescale(&mut self, c_max: f64) -> Result<(), VoxelError> {
        let Some(fixed) = self.fixed else {
            return Ok(());
        };
        let bounds = FixedBounds {
            c_max,
            ..fixed.bounds
        };
        let e = fixed_scale(&bounds)?;
        // Each total at the new scale: right by the bits lost, left by those gained.
        let shift = fixed.e - e;
        let at = |x: i128| -> Result<i128, VoxelError> {
            match shift {
                0.. => Ok(x >> shift),
                _ => {
                    let y = x.checked_shl((-shift) as u32).filter(|y| y >> -shift == x);
                    y.ok_or_else(|| {
                        VoxelError::Contract(contracts::ContractError::Invalid(format!(
                            "the fixed point of single precision: a total so far of {x} units \
                             does not fit the scale 2^-{e} of the concentrations up to {c_max} mM"
                        )))
                    })
                }
            }
        };
        if shift != 0 {
            let (inflow, outflow) = self.fixed_faces()?;
            let stream = self.device.stream().clone();
            for (totals, buffer) in [(inflow, &mut self.inflow), (outflow, &mut self.outflow)] {
                let mut words = Vec::with_capacity(2 * totals.len());
                for &x in &totals {
                    words.extend(words_of(at(x)?));
                }
                (stream.memcpy_htod(&words, &mut buffer.slice))
                    .map_err(|e| cuda_error("the boundary's amounts to the device", e))?;
            }
            for buffer in [&mut self.continuity, &mut self.exchanged] {
                let what = "the fixed point's slots";
                let words = download(&self.device, buffer, 0..SLOT_WORDS, what)?;
                let (slots, totals) = words.split_at(CONTINUITY_SLOTS);
                // A slot holds a step's amounts, 0 between steps where the scale changes.
                let mut shifted = Vec::with_capacity(SLOT_WORDS);
                for w in slots {
                    let x = at(i128::from(w.to_bits() as i64))?;
                    let slot = i64::try_from(x).map_err(|_| {
                        VoxelError::Contract(contracts::ContractError::Invalid(format!(
                            "the fixed point of single precision: a slot of {x} units does not \
                             fit the scale 2^-{e}"
                        )))
                    })?;
                    shifted.push(f64::from_bits(slot as u64));
                }
                for w in totals.as_chunks::<2>().0 {
                    shifted.extend(words_of(at(i128_of(w[0], w[1]))?));
                }
                (stream.memcpy_htod(&shifted, &mut buffer.slice))
                    .map_err(|e| cuda_error("the fixed point's slots to the device", e))?;
            }
        }
        self.fixed = Some(FixedPoint { bounds, e, ..fixed });
        self.write_constants()
    }

    /// The amounts of each part: the bricks of the grid, then the chunks of the nodes, two words
    /// each as the kernel writes them (a compensated sum; in single precision the fixed-point sum
    /// and 0).
    ///
    /// Errors: [`VoxelError::Cuda`] where the launch or the copy fails.
    fn raw_amount_parts(&self) -> Result<Vec<f64>, VoxelError> {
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
        download(
            &self.device,
            &sums,
            0..2 * self.parts,
            "the amounts from the device",
        )
    }

    /// The amounts of each part: the bricks of the grid, then the chunks of the nodes, as
    /// compensated sums (in single precision the fixed-point sums in mM um^3).
    ///
    /// Errors: [`VoxelError::Cuda`] where the launch or the copy fails.
    fn amount_parts(&self) -> Result<Vec<Neumaier>, VoxelError> {
        if self.fixed.is_some() {
            return Ok((self.fixed_parts()?.into_iter())
                .map(|x| Neumaier::from_parts(self.units_to_amount(i128::from(x)), 0.0))
                .collect());
        }
        Ok(compensated(&self.raw_amount_parts()?))
    }

    /// The compensation's amount of each part since time 0, as compensated sums.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    fn continuity_parts(&self) -> Result<Vec<Neumaier>, VoxelError> {
        let what = "the compensation's amounts";
        if self.fixed.is_some() {
            let total = self.fixed_slots(&self.continuity, what)?;
            return Ok(vec![Neumaier::from_parts(self.units_to_amount(total), 0.0)]);
        }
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
            let stride = self.flows.counts.stage;
            let stage_stride = stride as u32;
            let half = stage_words(&self.flows.counts) / 2;
            let stage = address(&self.stage, stream);
            let halves = [stage, stage + 4 * half];
            // With the trees apart the inflow trees' wavefronts, the tissue's in launches of their
            // own, then the draining trees'; else every wavefront in a launch of its own.
            let (tissue, draining) = self.flows.apart.map_or((0, fronts.len()), |[t, d]| (t, d));
            if self.flows.apart.is_some() {
                self.record_trees(stream, 0..tissue)?;
            }
            let summed = self
                .balls
                .as_ref()
                .map_or(0, |b| address(&b.summed, stream));
            let bits = self.link_bits(stream);
            let mut part = self.summed_parts.iter().peekable();
            let mut summed_first: Option<u64> = None;
            for d in tissue..draining {
                let w = &fronts[d];
                if let Some(p) = part.next_if(|p| p.front == d) {
                    self.record_before(stream, p, summed)?;
                    summed_first = Some(p.first);
                }
                // The first of these wavefronts reads its neighbours unstaged: no launch of the
                // trees' wavefronts stages them.
                let stage_in = if d > tissue && staged(fronts, d, stride) {
                    halves[d % 2]
                } else {
                    0
                };
                let (stage_out, next_start, next_cells) =
                    if d + 1 < draining && staged(fronts, d + 1, stride) {
                        let next = &fronts[d + 1];
                        (halves[(d + 1) % 2], next.start, next.cells)
                    } else {
                        (0, 0, 0)
                    };
                let cfg = launch_of(w, next_cells);
                if self.chain {
                    launch!(
                        stream,
                        self.k.wavefront,
                        cfg,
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
                } else {
                    // A tissue wavefront's cells read the sums of their part's pass.
                    let (sums, first) = summed_first
                        .filter(|_| !FORGET_LINK_SUMS.load(Ordering::Relaxed))
                        .map_or((0, 0), |first| (summed, first));
                    launch!(
                        stream,
                        self.k.wavefront,
                        cfg,
                        arrays,
                        &w.start,
                        &w.cells,
                        &stage_in,
                        &stage_out,
                        &stage_stride,
                        &next_start,
                        &next_cells,
                        &sums,
                        &first,
                        &bits
                    )?;
                }
            }
            // With the trees apart and wells: the pass after the tissue's wavefronts, before the
            // draining trees'.
            if self.flows.apart.is_some() {
                if self.k.passes.is_some() {
                    self.record_after(stream)?;
                }
                self.record_trees(stream, draining..fronts.len())?;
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
        // In single precision each cell books its continuity's amount itself; the step's slots,
        // the continuity's and the cells' exchange's since the step before, fold into their
        // totals.
        if self.parts > 0 && self.fixed.is_none() {
            launch!(
                stream,
                self.k.book_continuity,
                linear(LANES * self.parts, SWEEP_THREADS),
                arrays,
                &self.parts_arg
            )?;
        }
        if self.fixed.is_some() {
            for slots in [arrays.continuity, address(&self.exchanged, stream)] {
                launch!(
                    stream,
                    self.k.fold_slots,
                    linear(CONTINUITY_SLOTS, SWEEP_THREADS),
                    &slots
                )?;
            }
        }
        Ok(())
    }

    /// Launches on `stream` the wavefronts `fronts` of a phase of the trees with the trees apart,
    /// up to [`TREE_FRONTS`] of them in one block (`tree_wavefronts`).
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch fails.
    fn record_trees(&self, stream: &CudaStream, fronts: Range<usize>) -> Result<(), VoxelError> {
        let wavefronts = &self.flows.wavefronts;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (TREE_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        for from in fronts.clone().step_by(TREE_FRONTS) {
            let these = &wavefronts[from..(from + TREE_FRONTS).min(fronts.end)];
            let mut arg = TreeFrontsArg {
                start: [0; TREE_FRONTS + 1],
            };
            for (start, w) in arg.start.iter_mut().zip(these) {
                *start = w.start;
            }
            let last = &these[these.len() - 1];
            arg.start[these.len()] = last.start + last.cells;
            let count = these.len() as u32;
            launch!(stream, self.k.trees, cfg, &self.arrays, &arg, &count)?;
        }
        Ok(())
    }

    /// Launches on `stream` the pass before the part `part` of the tissue's wavefronts with the
    /// trees apart: its cells' in-flows from their links' nodes into `summed`.
    ///
    /// Errors: [`VoxelError::Cuda`] where the launch fails.
    fn record_before(
        &self,
        stream: &CudaStream,
        part: &SummedPart,
        summed: u64,
    ) -> Result<(), VoxelError> {
        let Some([before, _]) = &self.k.passes else {
            return Ok(());
        };
        let bits = self.link_bits(stream);
        launch!(
            stream,
            before,
            linear(part.count as usize, SWEEP_THREADS),
            &self.arrays,
            &part.first,
            &part.count,
            &summed,
            &bits
        )
    }

    /// The address of the flags of the tissue cells' well links with the trees apart
    /// ([`BallBuffers::link_bits`]), 0 without.
    fn link_bits(&self, stream: &CudaStream) -> u64 {
        match (&self.balls, self.summed_parts.is_empty()) {
            (Some(b), false) => address(&b.link_bits, stream),
            _ => 0,
        }
    }

    /// Flags the well links of the tissue cells of every part of the tissue's wavefronts with
    /// the trees apart (`flags`, `sweep.cu`'s `link_flags_*`), once before the first step: the
    /// flows are the transport's for good.
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch fails.
    fn flag_links(&self, flags: &CudaFunction) -> Result<(), VoxelError> {
        let stream = self.device.stream();
        let bits = self.link_bits(stream);
        for part in &self.summed_parts {
            launch!(
                stream,
                flags,
                linear(part.count as usize, SWEEP_THREADS),
                &self.arrays,
                &part.first,
                &part.count,
                &bits
            )?;
        }
        Ok(())
    }

    /// Launches on `stream` the pass after the tissue's wavefronts with the trees apart: in single
    /// precision the tissue cells' links out booked into their nodes, a thread per tissue cell; in
    /// double the draining nodes' in-flows from their balls, a warp per task.
    ///
    /// Errors: [`VoxelError::Cuda`] where the launch fails.
    fn record_after(&self, stream: &CudaStream) -> Result<(), VoxelError> {
        let (Some([_, after]), Some([tissue, draining])) = (&self.k.passes, self.flows.apart)
        else {
            return Ok(());
        };
        if self.fixed.is_some() {
            let fronts = &self.flows.wavefronts;
            let first = fronts.get(tissue).map_or(0, |w| u64::from(w.start));
            let end = fronts
                .get(draining)
                .map_or(self.flows.cells as u64, |w| u64::from(w.start));
            let count = end - first;
            let bits = self.link_bits(stream);
            if count > 0 {
                launch!(
                    stream,
                    after,
                    linear(count as usize, SWEEP_THREADS),
                    &self.arrays,
                    &first,
                    &count,
                    &bits
                )?;
            }
            return Ok(());
        }
        let tasks = self.flows.wells.as_ref().map_or(0, |w| w.task_count);
        if tasks > 0 {
            let n = tasks as u64;
            launch!(
                stream,
                after,
                linear(32 * tasks, WAVEFRONT_THREADS),
                &self.arrays,
                &n
            )?;
        }
        Ok(())
    }

    /// Checks the guard past the staged neighbours' scratch ([`STAGE_GUARD`]), if any.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails or a kernel wrote into the guard.
    fn check_stage_guard(&self) -> Result<(), VoxelError> {
        if self.stage_guard == 0 {
            return Ok(());
        }
        let words = stage_words(&self.flows.counts) as usize;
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
        // The step folds the cells' exchange (its graph's `fold_slots`), also where it launches
        // nothing: flows without cells have no graph.
        self.exchange_open = false;
        let Some(graph) = &self.graph else {
            return Ok(());
        };
        let stream = self.device.stream().clone();
        let n = boundaries.len();
        let head = step_head(R::PRECISION);
        self.step_host[1] = address(&self.u[self.current], &stream);
        self.step_host[2] = address(&self.u[1 - self.current], &stream);
        match self.fixed {
            Some(fixed) => {
                // The step and `h 2^e` as floats, the inflows as floats.
                let hf = h as f32;
                let k = hf * 2f32.powi(fixed.e);
                self.step_host[0] = u64::from(hf.to_bits()) | u64::from(k.to_bits()) << 32;
                for (b, boundary) in boundaries.iter().enumerate() {
                    let [start, end] = [t, t + h].map(|t| boundary.inflow.at(t) as f32);
                    self.step_host[head + b] = u64::from(start.to_bits());
                    self.step_host[head + n + b] = u64::from(end.to_bits());
                }
            }
            None => {
                self.step_host[0] = h.to_bits();
                for (b, boundary) in boundaries.iter().enumerate() {
                    self.step_host[head + b] = boundary.inflow.at(t).to_bits();
                    self.step_host[head + n + b] = boundary.inflow.at(t + h).to_bits();
                }
            }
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
        if let Some(diffusion) = &mut self.diffusion {
            // The values at the step's start, the sweep done with them, hold the iterate, a value
            // per voxel (the step's buffer's first address; the values after the sweep its
            // second).
            diffusion.step(&self.arrays, h).map_err(|e| e.at(t + h))?;
        }
        Ok(())
    }

    fn state(&self) -> Result<Vec<f64>, VoxelError> {
        self.check_stage_guard()?;
        let u = self.values()?;
        Ok((self.flows.cell_slots().par_iter())
            .map(|&s| u[s as usize].to_f64())
            .collect())
    }

    fn remainders(&self) -> Result<Vec<f64>, VoxelError> {
        let slots = self.flows.cell_slots();
        if self.fixed.is_none() {
            return Ok(vec![0.0; slots.len()]);
        }
        let cells = self.flows.cells;
        let what = "the amounts from the device";
        let amount = download(&self.device, &self.amount, 0..cells, what)?;
        let word = download(&self.device, &self.flows.word, 0..cells, "the slots' words")?;
        let storage = download(
            &self.device,
            &self.flows.node_storage,
            0..self.flows.nodes,
            what,
        )?;
        let u = self.values()?;
        let (porosity, volume) = (self.arrays.porosity, self.arrays.volume);
        Ok((slots.par_iter())
            .map(|&s| {
                let s = s as usize;
                let w = word[s];
                let storage = if w & NODE != 0 {
                    storage[(w & !(NODE | BALL)) as usize]
                } else {
                    porosity * f64::from(slot_tissue(w)) * volume
                };
                self.units_to_amount(i128::from(amount[s])) - storage * u[s].to_f64()
            })
            .collect())
    }

    fn fixed_amounts(&self) -> Result<Option<(i32, Vec<i64>)>, VoxelError> {
        let Some(fixed) = self.fixed else {
            return Ok(None);
        };
        let what = "the amounts from the device";
        let amount = download(&self.device, &self.amount, 0..self.flows.cells, what)?;
        let slots = self.flows.cell_slots();
        Ok(Some((
            fixed.e,
            slots.par_iter().map(|&s| amount[s as usize]).collect(),
        )))
    }

    fn preload_continuity(&mut self, units: i64) -> Result<(), VoxelError> {
        let Some(fixed) = &mut self.fixed else {
            return Ok(());
        };
        // A long run's continuity is in the slots' totals: each slot's i128 set to `units`.
        let words: Vec<f64> = (0..CONTINUITY_SLOTS)
            .flat_map(|_| words_of(i128::from(units)))
            .collect();
        let totals = &mut self
            .continuity
            .slice
            .slice_mut(CONTINUITY_SLOTS..SLOT_WORDS);
        (self.device.stream().memcpy_htod(&words, totals))
            .map_err(|e| cuda_error("the continuity's totals to the device", e))?;
        fixed.base -= CONTINUITY_SLOTS as i128 * i128::from(units);
        self.device.synchronize()
    }

    fn poison_a_value(&mut self) -> Result<(), VoxelError> {
        let s = self.flows.cell_slots()[0] as usize;
        let mut value = (self.u[self.current].slice).slice_mut(s..s + 1);
        (self
            .device
            .stream()
            .memcpy_htod(&[R::from_f64(f64::NAN)], &mut value))
        .map_err(|e| cuda_error("a NaN to the device", e))?;
        self.device.synchronize()
    }

    fn fixed_balance(&self) -> Result<Option<i128>, VoxelError> {
        let Some(fixed) = self.fixed else {
            return Ok(None);
        };
        Ok(Some(
            self.fixed_amount()? - fixed.base - self.fixed_moved()?,
        ))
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
        // In single precision the amounts from the values, at a scale that takes them.
        let c_max = values.iter().copied().fold(0.0, f64::max);
        self.take_concentrations(c_max)?;
        self.start_amounts()?;
        self.device.synchronize()
    }

    fn amounts(&self) -> Result<(f64, f64), VoxelError> {
        if self.parts == 0 {
            return Ok((0.0, 0.0));
        }
        if self.fixed.is_some() {
            let parts = self.fixed_parts()?;
            let (bricks, chunks) = parts.split_at(self.bricks);
            let sum = |p: &[i64]| self.units_to_amount(p.iter().map(|&x| i128::from(x)).sum());
            return Ok((sum(bricks), sum(chunks)));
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

    fn rate(&self) -> f64 {
        self.rate
    }

    fn diffusion(&self) -> Result<Option<DiffusionTally>, VoxelError> {
        self.diffusion
            .as_ref()
            .map(DeviceDiffusion::tally)
            .transpose()
    }

    fn ball_chunk_sums(&self) -> Result<BallChunkSums, VoxelError> {
        let (Some(w), Some(b)) = (&self.flows.wells, &self.balls) else {
            return Ok(Vec::new());
        };
        if R::PRECISION == contracts::Precision::Single {
            return Ok(Vec::new());
        }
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
        let mut check = (self.sink_check.lock()).unwrap_or_else(|e| e.into_inner());
        (stream.memcpy_htod(&[u64::MAX], &mut check.slice.slice_mut(0..1)))
            .map_err(|e| cuda_error("the sink's check to the device", e))?;
        let (slots, at) = (address(&f.voxel_slots, stream), address(&check, stream));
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
        let voxel = download(&self.device, &check, 0..1, "the first sink")?[0];
        if voxel == u64::MAX {
            match carried.iter_mut().find(|(k, _)| *k == key) {
                Some((_, longest)) => *longest = longest.max(dt),
                None => carried.push((key, dt)),
            }
            return Ok(None);
        }
        // The sink's two values in the check's words after the voxel's.
        let (slot, o) = (
            u64::from(f.voxel_slot[voxel as usize]),
            address(&check, stream) + 8,
        );
        launch!(
            stream,
            self.k.sink_of,
            linear(1, 1),
            &self.arrays,
            &slot,
            &o
        )?;
        let values = download(&self.device, &check, 1..3, "the sink")?;
        let [low, high] = [values[0], values[1]].map(f64::from_bits);
        Ok(Some((voxel as usize, low, high)))
    }

    fn drop_graph(&mut self) {
        self.graph = None;
    }

    fn restart_once_a_step(&mut self) {
        if let Some(diffusion) = &mut self.diffusion {
            diffusion.restart_once = true;
        }
    }

    fn fixed_overflow(&self) -> Result<bool, VoxelError> {
        if self.fixed.is_none() {
            return Ok(false);
        }
        let what = "the fixed point's overflow word";
        let word = download(
            &self.device,
            &self.continuity,
            OVERFLOW_WORD..OVERFLOW_WORD + 1,
            what,
        )?;
        Ok(word[0].to_bits() != 0)
    }

    fn concentration_bound(&self) -> Option<f64> {
        (self.fixed).map(|f| {
            if f.bounds.c_max > 0.0 {
                f.bounds.c_max
            } else {
                1.0
            }
        })
    }

    fn bound_concentrations(&mut self, c_max: f64) -> Result<(), VoxelError> {
        if self.fixed.is_none() {
            return Ok(());
        }
        self.rescale(c_max)?;
        self.start_amounts()?;
        self.device.synchronize()
    }

    fn open_exchange(&mut self) -> Result<(), VoxelError> {
        if self.exchange_open {
            return Err(VoxelError::Contract(contracts::ContractError::Invalid(
                "the cells launch once per step of their transport at most: a second launch \
                 before the transport's next step is refused"
                    .into(),
            )));
        }
        self.exchange_open = true;
        Ok(())
    }

    fn blood(&self) -> DeviceBlood {
        let stream = self.device.stream();
        DeviceBlood {
            u: address(&self.u[self.current], stream),
            amount: address(&self.amount, stream),
            exchanged: address(&self.exchanged, stream),
            scale: 2f64.powi(self.fixed.map_or(0, |f| f.e)),
            overflow: match self.fixed {
                Some(_) => address(&self.continuity, stream) + 8 * OVERFLOW_WORD as u64,
                None => 0,
            },
            word: self.arrays.word,
            voxel_slot: address(&self.flows.voxel_slots, stream),
            slots: self.flows.cells as u64,
            porosity: self.arrays.porosity,
            volume: self.arrays.volume,
            single: R::PRECISION == contracts::Precision::Single,
        }
    }

    fn totals(&self) -> Result<(Vec<f64>, Vec<f64>, f64), VoxelError> {
        let (n, order) = (self.flows.boundaries, &self.flows.bound_order);
        let of = |f: usize| self.flows.bound_of_host[f] as usize;
        if self.fixed.is_some() {
            // Per boundary the sum of its faces' totals, exact, then in mM um^3.
            let (inflow, outflow) = self.fixed_faces()?;
            let per_boundary = |faces: &[i128]| {
                let mut sums = vec![0i128; n];
                for &f in order {
                    sums[of(f as usize)] += faces[f as usize];
                }
                sums.into_iter()
                    .map(|x| self.units_to_amount(x))
                    .collect::<Vec<f64>>()
            };
            let what = "the continuity's amounts";
            let continuity = self.units_to_amount(self.fixed_slots(&self.continuity, what)?);
            return Ok((per_boundary(&inflow), per_boundary(&outflow), continuity));
        }
        let faces = self.flows.bound_of_host.len();
        let what = "the boundary's amounts from the device";
        let inflow = compensated(&download(&self.device, &self.inflow, 0..2 * faces, what)?);
        let outflow = compensated(&download(&self.device, &self.outflow, 0..2 * faces, what)?);
        // As the CPU: per boundary, a compensated sum over its faces in the order of their keys.
        let mut inflow = boundary_totals(n, order, of, |f| inflow[f].value());
        let mut outflow = boundary_totals(n, order, of, |f| outflow[f].value());
        // As the CPU: the held links' amounts per boundary alike, added to the sweep's.
        let held = self.diffusion.as_ref().map(|d| d.held_totals(faces));
        if let Some((entered, left)) = held.transpose()?.flatten() {
            let entered = boundary_totals(n, order, of, |f| entered[f].value());
            let left = boundary_totals(n, order, of, |f| left[f].value());
            for (total, x) in inflow.iter_mut().zip(entered) {
                *total += x;
            }
            for (total, x) in outflow.iter_mut().zip(left) {
                *total += x;
            }
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The bounds of a field of `storage` um^3 and `flow` um^3/s at a step of 0.25 s up to 1 mM.
    fn bounds(storage: f64, flow: f64) -> FixedBounds {
        FixedBounds {
            storage,
            flow,
            dt: 0.25,
            c_max: 1.0,
        }
    }

    #[test]
    fn the_fixed_scale_takes_the_largest_exponent_within_its_bounds() {
        // Set 1000 at 100 um holds some 2^44 um^3 of blood: e = 17; a tube of 1e6 um^3 a larger
        // one; nothing to hold takes 0.
        for (storage, flow) in [(2f64.powi(44), 1e9), (1e6, 1e4), (2.0, 0.0)] {
            let e = fixed_scale(&bounds(storage, flow)).unwrap();
            let largest = storage.max(2.0 * 0.25 * flow);
            assert!(largest * 2f64.powi(e) <= 2f64.powi(61), "{storage:e}: {e}");
            assert!(
                largest * 2f64.powi(e + 1) > 2f64.powi(61),
                "{storage:e}: {e}"
            );
        }
        assert_eq!(fixed_scale(&bounds(0.0, 0.0)).unwrap(), 0);
    }

    #[test]
    fn a_fixed_scale_out_of_its_range_or_of_bounds_not_finite_is_refused() {
        // An exponent past 100 (a tiny storage) or below -60 (a huge one), and bounds not finite
        // or below 0, are refused naming the bounds, not clamped.
        let cases = [
            (bounds(1e-30, 0.0), "outside"),
            (bounds(1e40, 0.0), "outside"),
            (bounds(f64::NAN, 1.0), "not finite"),
            (bounds(1.0, f64::INFINITY), "not finite"),
            (bounds(-1.0, 1.0), "not finite"),
        ];
        for (b, what) in cases {
            let error = fixed_scale(&b).unwrap_err().to_string();
            assert!(
                error.contains(what) && error.contains("the storage"),
                "{b:?}: {error}"
            );
        }
    }

    /// The next value of a xorshift sequence.
    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// A float at least 0 from `state`: 0, the least subnormal, or a random mantissa at a random
    /// exponent from 2^-140 to 2^120 (subnormals among them), now and then infinite or NaN where
    /// `special`.
    fn term(state: &mut u64, special: bool) -> f32 {
        let r = next(state);
        match r % 64 {
            0 => 0.0,
            1 => f32::from_bits(1),
            2 if special => f32::INFINITY,
            3 if special => f32::NAN,
            _ => {
                let mantissa = 1.0 + (r >> 40) as f32 / (1u64 << 24) as f32;
                mantissa * 2f32.powi(((r >> 8) % 261) as i32 - 140)
            }
        }
    }

    /// `sweep.cu`'s `bound`: the bits of the magnitude of the product `v k` in float.
    fn bound(v: f32, k: f32) -> u32 {
        (v * k).to_bits() & 0x7fff_ffff
    }

    #[test]
    fn the_sums_of_the_sweeps_checks_bound_every_product_they_stand_for() {
        // `sweep.cu` checks the products of a tissue cell's faces by one sum (`tissue_fixed`):
        // in float, as the kernels compute it (round to nearest, no fused multiply-add,
        // `--fmad=false`), a sum of terms at least 0 in any order bounds each term, and its
        // product with any `k > 0` each term's, in `bound`'s bits, which order as the magnitudes
        // do and put NaN above all, so the sum fails the check where a term would: NaN or
        // infinite where one is, at 2^62 or past it where one is. A diffusion's product, which
        // the cell above a face checks for the cell below, is the same magnitude with the values
        // swapped. `check_range`'s high word holds bit 31 exactly where an amount is not within
        // 2^62 in magnitude.
        let limit = (2f32.powi(62)).to_bits();
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for case in 0..200_000 {
            let special = case % 8 == 0;
            let n = 1 + (next(&mut state) % 9) as usize;
            let terms: Vec<f32> = (0..n).map(|_| term(&mut state, special)).collect();
            let k = term(&mut state, false).max(f32::MIN_POSITIVE);
            let sum = terms.iter().fold(0.0f32, |s, t| s + t);
            let covered = bound(sum, k);
            for &t in &terms {
                let each = bound(t, k);
                assert!(each <= covered, "{terms:?} k {k:e}: {t:e}");
                assert!(each < limit || covered >= limit, "{terms:?} k {k:e}: {t:e}");
            }
            let (d, a, b) = (
                term(&mut state, false),
                term(&mut state, false),
                term(&mut state, false),
            );
            assert_eq!(
                bound(d * (a - b), k),
                bound(d * (b - a), k),
                "{d:e} {a:e} {b:e}"
            );
        }
        let high = |n: i64| ((n as u64).wrapping_add(1 << 62) >> 32) as u32;
        for n in [
            0,
            1,
            -1,
            (1 << 62) - 1,
            -(1 << 62),
            i64::MAX,
            i64::MIN,
            1 << 62,
        ] {
            let within = (-(1i64 << 62)..(1i64 << 62)).contains(&n);
            assert_eq!(high(n) >> 31 == 0, within, "{n}");
        }
        for _ in 0..200_000 {
            let n = next(&mut state) as i64 >> (next(&mut state) % 64);
            let within = (-(1i64 << 62)..(1i64 << 62)).contains(&n);
            assert_eq!(high(n) >> 31 == 0, within, "{n}");
        }
    }
}
