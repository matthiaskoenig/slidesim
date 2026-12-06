//! The implicit sweep on a CUDA device ([`Sweep`]): the CPU's sweep ([`super::sweep`]) operation
//! for operation, its values in the precision's `REAL`, its sums, products and updates in double
//! (`kernels/sweep.cu`, compiled without fused multiply-adds): in double the CPU's bits, in single
//! the rounding of each new value kept in the cell's register (R26) and counted in the amounts.
//! The sums of a cell in `float` took a tenth off a step of set 10 beads at 200 um, but left the
//! balance at 5e-8 and drifting instead of 1e-16.
//!
//! The plan is uploaded once: per voxel its tissue fraction (with its bead's boundary where it is
//! a bead beside a cell), the signed flows and the diffusive conductances of its faces towards
//! `+x`, `+y` and `+z` in `REAL` (its tissue faces and bead links), its continuity residual in
//! double and, in the trees mode, the well links ([`WellCsr`]); per node its storage and its
//! in-flowing edges and roots; per boundary face its cell, boundary, flow and diffusive
//! conductance; the cells of each wavefront of the plan's order ([`super::SweepOrder`]) as a list
//! of slots, and the nodes whose balls flow into them as tasks of 32 rows of their boxes. The
//! values at a step's start and at its end are two buffers that swap at each step.
//!
//! A step is one launch per wavefront, then the boundary faces' amounts and the compensation's
//! amount per block of cells, captured once into a CUDA graph: the step, the buffers of the
//! values and the boundaries' inflow at the step's start and end are read from a buffer written
//! before each launch of the graph, so one graph serves every step. The boundary faces' amounts
//! (R27) and the compensation's per block stay on the device as compensated sums, merged on the
//! host in the CPU's order when asked for; the amounts are summed per block on the device and
//! merged so too.

use std::sync::Mutex;

use cudarc::driver::{
    CudaFunction, CudaGraph, CudaStream, DevicePtr, DeviceRepr, LaunchConfig, PushKernelArg, sys,
};
use rayon::prelude::*;

use super::plan::{FaceKind, NONE, TransportPlan};
use super::sweep::continuity_of;
use crate::VoxelError;
use crate::cuda::memory::{Buffer, Released, ball_tasks, sweep_bytes, transport_part};
use crate::cuda::wells::WellCsr;
use crate::cuda::{CudaDevice, Real, cuda_error, linear};
use crate::perfusion::BLOCK;
use crate::perfusion::balance::Neumaier;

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
        // struct [`ArraysArg`] that of the kernels, field for field, its size asserted on both
        // sides), and its buffers hold every value it reads and writes: the counts passed are
        // within the buffers allocated from the same plan, and the pointers are of the sweep's
        // buffers, alive while it is.
        unsafe { builder.launch($cfg) }
            .map(|_| ())
            .map_err(|e| cuda_error(concat!("the kernel ", stringify!($f)), e))
    }};
}

/// A transport on a CUDA device, whichever its scheme and precision.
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

/// A well's ball's box and node as the kernels read it: `sweep.cu`'s `WellBox`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct WellBoxArg {
    /// [`crate::Well::origin`].
    origin: [u32; 3],
    /// [`crate::Well::size`].
    size: [u32; 3],
    /// The box's first row among the wells' rows.
    rows: u32,
    /// [`crate::Well::node`].
    node: u32,
}

const _: () = assert!(std::mem::size_of::<WellBoxArg>() == 32);

/// A task of a wavefront as the kernels read it, `sweep.cu`'s `BallTask`: 32 rows of the box of
/// a well of a node whose balls flow into it, summed by a warp.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct BallTaskArg {
    /// The node's slot.
    slot: u32,
    /// The well.
    well: u32,
    /// The rows' first over 32.
    chunk: u32,
    /// The node's first task, where its tasks' sums start.
    first: u32,
    /// The node's tasks.
    count: u32,
    /// The node's counter of its tasks finished.
    ball: u32,
}

const _: () = assert!(std::mem::size_of::<BallTaskArg>() == 24);

// SAFETY: plain old data of the kernels' `BallTask`.
unsafe impl DeviceRepr for BallTaskArg {}
// SAFETY: zero bits are a valid task.
unsafe impl cudarc::driver::ValidAsZeroBits for BallTaskArg {}

// SAFETY: plain old data of the kernels' `WellBox`.
unsafe impl DeviceRepr for WellBoxArg {}
// SAFETY: zero bits are a valid box.
unsafe impl cudarc::driver::ValidAsZeroBits for WellBoxArg {}

/// The arrays of a sweep and its constants as the kernels take them: `sweep.cu`'s `Arrays`,
/// field for field, every field 8 bytes (the fields' docs there and on [`Sweep`]'s buffers of
/// the same names); an address of 0 for a buffer the plan has none of.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct ArraysArg {
    voxels: u64,
    nx: u64,
    ny: u64,
    layer: u64,
    tissue_cells: u64,
    cells: u64,
    boundaries: u64,
    beads: u64,
    bound_n: u64,
    blocks: u64,
    porosity: f64,
    volume: f64,
    step: u64,
    tissue: u64,
    flow: u64,
    diffusive: u64,
    reg: u64,
    residual: u64,
    node_storage: u64,
    order: u64,
    link_start: u64,
    link_index: u64,
    link_flow: u64,
    boxes: u64,
    row_start: u64,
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
    inflow: u64,
    outflow: u64,
    block_slot: u64,
    continuity: u64,
}

// The kernels' `Arrays` holds 42 fields of 8 bytes.
const _: () = assert!(std::mem::size_of::<ArraysArg>() == 42 * 8);

// SAFETY: plain old data of the kernels' `Arrays`, field for field.
unsafe impl DeviceRepr for ArraysArg {}

/// The device address of `buffer`'s values.
fn address<T>(buffer: &Buffer<T>, stream: &CudaStream) -> u64 {
    // The context does not track the streams' events (`CudaDevice::open`): the address alone.
    buffer.slice.device_ptr(stream).0
}

/// The cells of a wavefront: from `start` in the list of slots, `plain` cells a thread each, and
/// from `task_first` in the tasks, `tasks` tasks of the nodes whose balls flow into them, a warp
/// each.
#[derive(Debug, Clone, Copy)]
struct Wavefront {
    /// Where the wavefront starts in the list.
    start: u32,
    /// The cells a thread each: the tissue cells and the nodes no ball flows into.
    plain: u32,
    /// Where the wavefront's tasks start.
    task_first: u32,
    /// The tasks.
    tasks: u32,
}

impl Wavefront {
    /// The launch of the wavefront: a thread per plain cell, rounded up to a whole warp, and a
    /// warp per task.
    fn launch(&self) -> LaunchConfig {
        let threads = self.plain.next_multiple_of(32) as usize + 32 * self.tasks as usize;
        linear(threads, WAVEFRONT_THREADS)
    }
}

/// The kernels of the sweep.
struct Kernels {
    /// A wavefront's cells.
    wavefront: CudaFunction,
    /// The boundary faces' amounts of a step.
    book_faces: CudaFunction,
    /// The compensation's amounts of a step per block.
    book_continuity: CudaFunction,
    /// The amount of each block of a range of cells.
    amount_blocks: CudaFunction,
}

/// The CUDA graph of a step.
struct Graph(CudaGraph);

// SAFETY: the graph is launched only through `&mut Sweep` (`Sweep::step`), never from two threads
// at once, and freed with it: moving it to another thread, or sharing the `Sweep` whose shared
// references never reach it, is what the driver allows of a graph object.
unsafe impl Send for Graph {}
// SAFETY: as for Send: no shared reference to a `Sweep` uses its graph.
unsafe impl Sync for Graph {}

/// The wells of a sweep in the trees mode: the voxels' well links, the wells' boxes and the rows
/// of their boxes, and the wells of each node.
struct WellBuffers<R: Real> {
    /// The well links of the voxels and of the boxes' rows.
    csr: WellCsr<R>,
    /// The box and node of each well.
    boxes: Buffer<WellBoxArg>,
    /// Where each node's wells start, and the end of the last.
    node_start: Buffer<u32>,
    /// The wells of each node.
    node_wells: Buffer<u32>,
    /// The tasks of the wavefronts, one wavefront's after the other's.
    tasks: Buffer<BallTaskArg>,
    /// The sums of each task's rows: of the in-flows and of the terms.
    task_sums: Buffer<f64>,
    /// The tasks finished of each node whose balls flow into it, 0 between steps.
    ball_done: Buffer<u32>,
}

/// The implicit sweep on a CUDA device in the precision of `R`.
pub(crate) struct Sweep<R: Real> {
    /// The device.
    device: CudaDevice,
    /// The kernels.
    k: Kernels,
    /// The voxels, the first slots.
    voxels: usize,
    /// The nodes, the slots after the voxels.
    nodes: usize,
    /// The tissue cells, the first cells.
    tissue_cells: usize,
    /// The boundaries.
    boundaries: usize,
    /// The blocks of [`BLOCK`] cells of the compensation's sums.
    blocks: usize,
    /// The blocks of the tissue cells' amount.
    tissue_blocks: usize,
    /// The blocks of the nodes' amount.
    node_blocks: usize,
    /// The values at the start and at the end of a step, the current at `current`, per slot (0
    /// in a voxel that is no cell).
    u: [Buffer<R>; 2],
    /// Which of `u` holds the values now.
    current: usize,
    /// The register of each slot in single precision, between steps the amount the rounding of
    /// its last new value to `float` left out; a single value in double.
    register: Buffer<f64>,
    /// The continuity residual of each slot of the flows in `REAL`, in double.
    residual: Buffer<f64>,
    /// The tissue fraction of each voxel's cell, 0 for a voxel that is no cell and `-(b + 1)`
    /// for a bead voxel beside a cell, of the boundary `b`.
    tissue: Buffer<f32>,
    /// The storage of each node in um^3.
    node_storage: Buffer<f64>,
    /// The signed flow of the face of each voxel towards `+x`, `+y`, `+z` (an axis after the
    /// other), from the voxel to its neighbour, in um^3/s; 0 where there is no face.
    flow: Buffer<R>,
    /// The diffusive conductance of the same faces in um^3/s.
    diffusive: Buffer<R>,
    /// The slots of the cells of each wavefront.
    order: Buffer<u32>,
    /// The wells in the trees mode.
    wells: Option<WellBuffers<R>>,
    /// Where each node's in-flows start, and the end of the last.
    node_start: Buffer<u32>,
    /// Where each node's roots start among its in-flows.
    node_split: Buffer<u32>,
    /// The upwind slot of each in-flowing edge, the boundary of each in-flowing root.
    node_from: Buffer<u32>,
    /// The flow of each in-flow.
    node_flow: Buffer<R>,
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
    /// The slot of the first cell of each block of cells, then the end of the slots.
    block_slot: Buffer<u32>,
    /// The compensation's amount of each block of cells, a compensated sum.
    continuity: Buffer<f64>,
    /// The amounts' partial sums, a compensated sum per block.
    sums: Mutex<Buffer<f64>>,
    /// The step's buffer: the bits of the step, the addresses of the values at its start and at
    /// its end, the bits of each boundary's inflow at the start and then at the end.
    step: Buffer<u64>,
    /// The step's buffer on the host.
    step_host: Vec<u64>,
    /// The wavefronts.
    wavefronts: Vec<Wavefront>,
    /// The addresses of the buffers and the constants, as the kernels take them.
    arrays: ArraysArg,
    /// The graph of a step, `None` for a plan without cells.
    graph: Option<Graph>,
    /// The free device memory the capture of the graph took, its instantiation and upload
    /// included.
    graph_memory: u64,
    /// The device memory of the buffers and the graph given back when they are dropped: the
    /// last field.
    _released: Released,
}

impl<R: Real> std::fmt::Debug for Sweep<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sweep")
            .field("device", &self.device)
            .field("precision", &R::PRECISION)
            .field("voxels", &self.voxels)
            .field("nodes", &self.nodes)
            .field("wavefronts", &self.wavefronts.len())
            .finish()
    }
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

/// The voxel of each tissue cell of `plan`.
fn voxels_of(plan: &TransportPlan) -> Vec<u32> {
    let mut voxel_of = vec![0u32; plan.tissue_cells];
    for (v, &c) in plan.voxel_cell.iter().enumerate() {
        if c != NONE {
            voxel_of[c as usize] = v as u32;
        }
    }
    voxel_of
}

/// The axis (0, 1 or 2 for x, y or z) along which the voxels `a` and `b` of a grid of `dims`
/// voxels are neighbours.
fn axis_between(a: usize, b: usize, dims: [usize; 3]) -> usize {
    let [nx, ny, _] = dims;
    let ijk = |v: usize| [v % nx, v / nx % ny, v / (nx * ny)];
    let (a, b) = (ijk(a), ijk(b));
    (0..3).find(|&d| a[d] != b[d]).expect("two voxels apart")
}

/// The per voxel arrays of `plan` the tissue cells read: the encoded tissue fractions, and the
/// signed flows and diffusive conductances of each voxel's faces towards `+x`, `+y`, `+z` (the
/// tissue faces' and the bead links'), the flows rounded to `R`.
fn voxel_arrays<R: Real>(plan: &TransportPlan, voxel_of: &[u32]) -> (Vec<f32>, Vec<R>, Vec<R>) {
    let voxels = plan.voxel_cell.len();
    let mut tissue: Vec<f32> = (plan.voxel_cell.par_iter().zip(&plan.tissue))
        .map(|(&c, &t)| if c == NONE { 0.0 } else { t })
        .collect();
    let zero = R::from_f64(0.0);
    let (mut flow, mut diffusive) = (vec![zero; 3 * voxels], vec![zero; 3 * voxels]);
    for face in &plan.faces[..plan.tissue_faces] {
        let axis = match face.kind {
            FaceKind::TissueX => 0,
            FaceKind::TissueY => 1,
            FaceKind::TissueZ => 2,
            kind => unreachable!("a tissue face of the kind {kind:?}"),
        };
        let (up, down) = (voxel_of[face.up as usize], voxel_of[face.down as usize]);
        let lower = up.min(down) as usize;
        let q = if up as usize == lower {
            face.flow
        } else {
            -face.flow
        };
        flow[axis * voxels + lower] = R::from_f64(q);
        diffusive[axis * voxels + lower] = R::from_f64(face.diffusive);
    }
    for face in &plan.boundary_faces {
        if face.outside == NONE {
            continue;
        }
        let (cell, bead) = (voxel_of[face.cell as usize] as usize, face.outside as usize);
        let axis = axis_between(cell, bead, plan.dims);
        let lower = cell.min(bead);
        // The flow into the cell: from the bead below it, or against the flow from the cell to
        // the bead above it.
        let q = if bead == lower { face.flow } else { -face.flow };
        flow[axis * voxels + lower] = R::from_f64(q);
        diffusive[axis * voxels + lower] = R::from_f64(face.diffusive);
        tissue[bead] = -((face.boundary + 1) as f32);
    }
    (tissue, flow, diffusive)
}

/// Whether some well link of each node flows into it.
fn ball_nodes(plan: &TransportPlan) -> Vec<bool> {
    let nodes = plan.cells() - plan.tissue_cells;
    let mut into = vec![false; nodes];
    if let Some(wells) = &plan.wells {
        let flowing: Vec<bool> = (0..wells.wells.len())
            .into_par_iter()
            .map(|w| {
                let mut any = false;
                wells.of_well(w, &plan.tissue, |link| any |= link.q < 0.0);
                any
            })
            .collect();
        for (w, &any) in flowing.iter().enumerate() {
            if any {
                into[wells.wells.wells()[w].node as usize] = true;
            }
        }
    }
    into
}

/// The in-flows of each node of `plan` (the edges whose flow runs into it, then its roots whose
/// flow does, each in the order of its row) of the `entries` the device holds: where each node's
/// start (and the end of the last), where its roots start, and each in-flow's upwind slot or
/// boundary and flow, padded to `entries` values.
fn node_inflows<R: Real>(
    plan: &TransportPlan,
    slot: impl Fn(u32) -> u32,
    entries: usize,
) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<R>) {
    let nodes = plan.cells() - plan.tissue_cells;
    let n_faces = plan.faces.len();
    let (mut start, mut split) = (Vec::with_capacity(nodes + 1), Vec::with_capacity(nodes));
    let (mut from, mut flow) = (Vec::with_capacity(entries), Vec::with_capacity(entries));
    start.push(0u32);
    for n in 0..nodes {
        let c = plan.tissue_cells + n;
        let (faces, bounds) = plan.row(c);
        for &f in faces {
            let face = &plan.faces[f as usize];
            assert_eq!(face.kind, FaceKind::Edge, "a node's face is an edge");
            if face.down as usize == c && face.flow > 0.0 {
                from.push(slot(face.up));
                flow.push(R::from_f64(face.flow));
            }
        }
        split.push(from.len() as u32);
        for &f in bounds {
            let face = &plan.boundary_faces[f as usize - n_faces];
            assert_eq!(face.diffusive, 0.0, "a root does not diffuse");
            if face.flow > 0.0 {
                from.push(face.boundary);
                flow.push(R::from_f64(face.flow));
            }
        }
        start.push(from.len() as u32);
    }
    assert!(from.len() <= entries, "the nodes' in-flows counted");
    from.resize(entries.max(1), 0);
    flow.resize(entries.max(1), R::from_f64(0.0));
    (start, split, from, flow)
}

/// The number of in-flows of the nodes the device holds room for: the edges and the
/// boundaries (every root a boundary).
pub(crate) fn node_entries(explicit_faces: u64, boundaries: u64) -> u64 {
    explicit_faces.saturating_add(boundaries)
}

impl<R: Real> Sweep<R> {
    /// The sweep of `plan` on `device`, every cell at the plan's initial concentration, a step
    /// captured into a graph.
    ///
    /// Errors: [`VoxelError::Capacity`] for more slots or well links than the device's 32-bit
    /// indices hold; [`VoxelError::Memory`] where the sweep does not fit the device's free memory
    /// ([`sweep_bytes`] of the plan's sizes and depth), checked before anything is allocated;
    /// [`VoxelError::Cuda`] where NVRTC or the driver fail.
    pub(crate) fn new(plan: &TransportPlan, device: &CudaDevice) -> Result<Sweep<R>, VoxelError> {
        let sizes = plan.sizes();
        let depth = plan.order.depth();
        device.ensure_fits(
            &transport_part(&plan.field),
            sweep_bytes(&sizes, depth as u64, R::PRECISION),
        )?;
        let voxels = plan.voxel_cell.len();
        let nodes = plan.cells() - plan.tissue_cells;
        let slots = voxels as u64 + nodes as u64;
        if slots >= u64::from(u32::MAX) {
            return Err(VoxelError::Capacity {
                what: "transport slots (voxels and nodes)",
                count: slots,
                limit: u64::from(u32::MAX),
                within: "a 32-bit index holds",
            });
        }
        let block = format!("-DCELL_BLOCK={BLOCK}");
        // Without fused multiply-adds, each operation rounds as on the CPU.
        let wt = format!("-DWAVEFRONT_THREADS={WAVEFRONT_THREADS}");
        let module = device.module(
            "sweep",
            SOURCE,
            R::PRECISION,
            &["--fmad=false", &block, &wt],
        )?;
        let k = Kernels {
            wavefront: module.function("wavefront")?,
            book_faces: module.function("book_faces")?,
            book_continuity: module.function("book_continuity")?,
            amount_blocks: module.function("amount_blocks")?,
        };
        let single = R::PRECISION == contracts::Precision::Single;
        let tissue_cells = plan.tissue_cells;
        let voxel_of = voxels_of(plan);
        let slot = |c: u32| -> u32 {
            if (c as usize) < tissue_cells {
                voxel_of[c as usize]
            } else {
                (voxels + c as usize - tissue_cells) as u32
            }
        };
        let zero = R::from_f64(0.0);
        // The buffers in the order of `sweep_buffers`, each host array built just before its
        // copy and dropped after it.
        let initial: Vec<R> = slotted(plan, &vec![R::from_f64(plan.initial); plan.cells()], zero);
        let u = [
            Buffer::from_host(device, &initial)?,
            Buffer::zeros(device, initial.len())?,
        ];
        drop(initial);
        let register = Buffer::zeros(device, if single { voxels + nodes } else { 1 })?;
        // The continuity residual of the flows as the device holds them: in double the plan's,
        // in single that of the rounded flows, so the balance closes with the flows the device
        // steps with.
        let residual = plan.net_outflows_of(|q| R::from_f64(q).to_f64());
        let residual = Buffer::from_host(device, &slotted(plan, &residual, 0.0))?;
        let (tissue, flow, diffusive) = voxel_arrays::<R>(plan, &voxel_of);
        let beads = tissue.iter().any(|&t| t < 0.0);
        let tissue = Buffer::from_host(device, &tissue)?;
        let node_storage = Buffer::from_host(device, &plan.storage[tissue_cells..])?;
        let flow = Buffer::from_host(device, &flow)?;
        let diffusive = Buffer::from_host(device, &diffusive)?;
        // The wavefronts: their plain cells, and the tasks of their nodes whose balls flow into
        // them, each node's wells' boxes in its wells' order, 32 rows a task.
        let into = ball_nodes(plan);
        let is_ball = |c: u32| (c as usize) >= tissue_cells && into[c as usize - tissue_cells];
        let mut list = Vec::with_capacity(plan.cells());
        let mut tasks: Vec<BallTaskArg> = Vec::new();
        let mut wavefronts = Vec::with_capacity(depth);
        let mut balls = 0u32;
        for d in 0..depth {
            let cells = plan.order.wavefront(d);
            let start = list.len() as u32;
            list.extend(cells.iter().filter(|&&c| !is_ball(c)).map(|&c| slot(c)));
            let plain = list.len() as u32 - start;
            let task_first = tasks.len() as u32;
            let w = plan.wells.as_ref();
            for &c in cells.iter().filter(|&&c| is_ball(c)) {
                let w = w.expect("a node whose balls flow into it has wells");
                let first = tasks.len() as u32;
                for &well in w.wells_of_node(c as usize - tissue_cells) {
                    let chunks = w.box_rows(well as usize).div_ceil(32) as u32;
                    tasks.extend((0..chunks).map(|chunk| BallTaskArg {
                        slot: slot(c),
                        well,
                        chunk,
                        first,
                        count: 0,
                        ball: balls,
                    }));
                }
                let count = tasks.len() as u32 - first;
                tasks[first as usize..]
                    .iter_mut()
                    .for_each(|t| t.count = count);
                balls += 1;
            }
            let n = tasks.len() as u32 - task_first;
            wavefronts.push(Wavefront {
                start,
                plain,
                task_first,
                tasks: n,
            });
        }
        // Room for every cell, as counted: the nodes whose balls flow into them are in no list.
        list.resize(plan.cells().max(1), 0);
        let order = Buffer::from_host(device, &list)?;
        drop(list);
        let wells = match &plan.wells {
            None => None,
            Some(w) => {
                let capacity = ball_tasks(&sizes) as usize;
                assert!(tasks.len() <= capacity, "the tasks within their room");
                let csr =
                    WellCsr::of_plan(plan, sizes.well_links, device)?.expect("the plan has wells");
                let mut boxes = Vec::with_capacity(w.wells.len());
                for well in w.wells.wells() {
                    let rows = u32::try_from(well.rows).map_err(|_| VoxelError::Capacity {
                        what: "rows of the wells' boxes",
                        count: well.rows,
                        limit: u64::from(u32::MAX),
                        within: "a 32-bit index holds",
                    })?;
                    boxes.push(WellBoxArg {
                        origin: well.origin,
                        size: well.size,
                        rows,
                        node: well.node,
                    });
                }
                tasks.resize(capacity.max(1), BallTaskArg::default());
                Some(WellBuffers {
                    csr,
                    boxes: Buffer::from_host(device, &boxes)?,
                    node_start: Buffer::from_host(device, &w.node_offsets)?,
                    node_wells: Buffer::from_host(device, &w.node_wells)?,
                    tasks: Buffer::from_host(device, &tasks)?,
                    task_sums: Buffer::zeros(device, 2 * capacity.max(1))?,
                    ball_done: Buffer::zeros(device, w.wells.len().max(1))?,
                })
            }
        };
        let entries = node_entries(sizes.explicit_faces, sizes.boundaries) as usize;
        let (node_start, node_split, node_from, node_flow) = node_inflows::<R>(plan, slot, entries);
        let node_start = Buffer::from_host(device, &node_start)?;
        let node_split = Buffer::from_host(device, &node_split)?;
        let node_from = Buffer::from_host(device, &node_from)?;
        let node_flow = Buffer::from_host(device, &node_flow)?;
        let bound = &plan.boundary_faces;
        let bound_cell: Vec<u32> = bound.iter().map(|f| slot(f.cell)).collect();
        let bound_of: Vec<u32> = bound.iter().map(|f| f.boundary).collect();
        let bound_flow: Vec<R> = bound.iter().map(|f| R::from_f64(f.flow)).collect();
        let bound_diffusive: Vec<R> = bound.iter().map(|f| R::from_f64(f.diffusive)).collect();
        let blocks = plan.cells().div_ceil(BLOCK);
        let tissue_blocks = tissue_cells.div_ceil(BLOCK);
        let node_blocks = nodes.div_ceil(BLOCK);
        let slots_end = (voxels + nodes) as u32;
        let block_slot: Vec<u32> = (0..blocks)
            .map(|b| slot((b * BLOCK) as u32))
            .chain([slots_end])
            .collect();
        drop(voxel_of);
        let boundaries = plan.boundaries.len();
        let mut sweep = Sweep {
            device: device.clone(),
            k,
            voxels,
            nodes,
            tissue_cells,
            boundaries,
            blocks,
            tissue_blocks,
            node_blocks,
            u,
            current: 0,
            register,
            residual,
            tissue,
            node_storage,
            flow,
            diffusive,
            order,
            wells,
            node_start,
            node_split,
            node_from,
            node_flow,
            bound_cell: Buffer::from_host(device, &bound_cell)?,
            bound_of: Buffer::from_host(device, &bound_of)?,
            bound_flow: Buffer::from_host(device, &bound_flow)?,
            bound_diffusive: Buffer::from_host(device, &bound_diffusive)?,
            inflow: Buffer::zeros(device, 2 * bound.len())?,
            outflow: Buffer::zeros(device, 2 * bound.len())?,
            block_slot: Buffer::from_host(device, &block_slot)?,
            continuity: Buffer::zeros(device, 2 * blocks)?,
            sums: Mutex::new(Buffer::zeros(device, 2 * tissue_blocks.max(node_blocks))?),
            step: Buffer::zeros(device, 3 + 2 * boundaries)?,
            step_host: vec![0; 3 + 2 * boundaries],
            wavefronts,
            arrays: ArraysArg::default(),
            graph: None,
            graph_memory: 0,
            _released: Released(device.clone()),
        };
        let [nx, ny, _] = plan.dims;
        let stream = device.stream();
        let optional = |b: Option<&Buffer<u32>>| b.map_or(0, |b| address(b, stream));
        let w = sweep.wells.as_ref();
        sweep.arrays = ArraysArg {
            voxels: voxels as u64,
            nx: nx as u64,
            ny: ny as u64,
            layer: (nx * ny) as u64,
            tissue_cells: tissue_cells as u64,
            cells: plan.cells() as u64,
            boundaries: boundaries as u64,
            beads: u64::from(beads),
            bound_n: bound.len() as u64,
            blocks: blocks as u64,
            porosity: plan.coefficients.porosity,
            volume: plan.coefficients.volume,
            step: address(&sweep.step, stream),
            tissue: address(&sweep.tissue, stream),
            flow: address(&sweep.flow, stream),
            diffusive: address(&sweep.diffusive, stream),
            reg: if single {
                address(&sweep.register, stream)
            } else {
                0
            },
            residual: address(&sweep.residual, stream),
            node_storage: address(&sweep.node_storage, stream),
            order: address(&sweep.order, stream),
            link_start: optional(w.map(|w| &w.csr.start)),
            link_index: optional(w.map(|w| &w.csr.index)),
            link_flow: w.map_or(0, |w| address(&w.csr.flows, stream)),
            boxes: w.map_or(0, |w| address(&w.boxes, stream)),
            row_start: optional(w.map(|w| &w.csr.row_start)),
            node_well_start: optional(w.map(|w| &w.node_start)),
            node_wells: optional(w.map(|w| &w.node_wells)),
            tasks: w.map_or(0, |w| address(&w.tasks, stream)),
            task_sums: w.map_or(0, |w| address(&w.task_sums, stream)),
            ball_done: optional(w.map(|w| &w.ball_done)),
            node_start: address(&sweep.node_start, stream),
            node_split: address(&sweep.node_split, stream),
            node_from: address(&sweep.node_from, stream),
            node_flow: address(&sweep.node_flow, stream),
            bound_cell: address(&sweep.bound_cell, stream),
            bound_of: address(&sweep.bound_of, stream),
            bound_flow: address(&sweep.bound_flow, stream),
            bound_diffusive: address(&sweep.bound_diffusive, stream),
            inflow: address(&sweep.inflow, stream),
            outflow: address(&sweep.outflow, stream),
            block_slot: address(&sweep.block_slot, stream),
            continuity: address(&sweep.continuity, stream),
        };
        // The sweep holds all its buffers now: what the driver has left.
        device.synchronize()?;
        device.note_free_memory()?;
        let free = device.free_memory()?;
        sweep.capture()?;
        device.synchronize()?;
        sweep.graph_memory = free.saturating_sub(device.free_memory()?);
        Ok(sweep)
    }

    /// Captures the launches of a step into the graph.
    ///
    /// Errors: [`VoxelError::Cuda`] where the driver fails.
    fn capture(&mut self) -> Result<(), VoxelError> {
        if self.wavefronts.is_empty() {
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

    /// Launches the kernels of a step on `stream`: each wavefront's, the boundary faces' amounts
    /// and the compensation's.
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch fails.
    fn record(&self, stream: &CudaStream) -> Result<(), VoxelError> {
        let arrays = &self.arrays;
        for w in &self.wavefronts {
            launch!(
                stream,
                self.k.wavefront,
                w.launch(),
                arrays,
                &w.start,
                &w.plain,
                &w.task_first,
                &w.tasks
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
        if self.blocks > 0 {
            launch!(
                stream,
                self.k.book_continuity,
                linear(32 * self.blocks, SWEEP_THREADS),
                arrays
            )?;
        }
        Ok(())
    }

    /// The download of the values `range` of `buffer` into a vector.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    fn download<T: DeviceRepr + Default + Clone>(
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

    /// The amount `sum_c S_c u_c` (and the registers) of the cells `first..end` in blocks of
    /// [`BLOCK`] from `first`, `blocks` of them, merged in their order.
    ///
    /// Errors: [`VoxelError::Cuda`] where the launch or the copy fails.
    fn amount(&self, first: usize, end: usize, blocks: usize) -> Result<f64, VoxelError> {
        if blocks == 0 {
            return Ok(0.0);
        }
        let mut sums = (self.sums.lock()).unwrap_or_else(|e| e.into_inner());
        let stream = self.device.stream();
        let u = address(&self.u[self.current], stream);
        let (first, end) = (first as u64, end as u64);
        launch!(
            stream,
            self.k.amount_blocks,
            linear(blocks, SWEEP_THREADS),
            &self.arrays,
            &first,
            &end,
            &u,
            &mut sums.slice
        )?;
        let parts = self.download(&sums, 0..2 * blocks, "an amount from the device")?;
        Ok(continuity_of(
            (parts.as_chunks::<2>().0.iter()).map(|&[sum, c]| Neumaier::from_parts(sum, c)),
        ))
    }
}

impl<R: Real> DeviceTransport for Sweep<R> {
    fn synchronize(&self) -> Result<(), VoxelError> {
        self.device.synchronize()
    }

    fn step(&mut self, plan: &TransportPlan, t: f64, h: f64) -> Result<(), VoxelError> {
        let Some(graph) = &self.graph else {
            return Ok(());
        };
        let stream = self.device.stream().clone();
        let n = self.boundaries;
        self.step_host[0] = h.to_bits();
        self.step_host[1] = address(&self.u[self.current], &stream);
        self.step_host[2] = address(&self.u[1 - self.current], &stream);
        for (b, boundary) in plan.boundaries.iter().enumerate() {
            self.step_host[3 + b] = boundary.inflow.at(t).to_bits();
            self.step_host[3 + n + b] = boundary.inflow.at(t + h).to_bits();
        }
        (stream.memcpy_htod(&self.step_host, &mut self.step.slice))
            .map_err(|e| cuda_error("the step to the device", e))?;
        // SAFETY: the graph's kernels use only the sweep's buffers, alive while it is; it runs on
        // the engine's stream after the copy above, in order.
        unsafe {
            cudarc::driver::result::graph::launch(graph.0.cu_graph_exec(), stream.cu_stream())
        }
        .map_err(|e| cuda_error("the graph of a step", e))?;
        self.current = 1 - self.current;
        Ok(())
    }

    fn state(&self, plan: &TransportPlan) -> Result<Vec<f64>, VoxelError> {
        let what = "the concentrations from the device";
        let u = self.download(&self.u[self.current], 0..self.voxels + self.nodes, what)?;
        let mut state: Vec<f64> = (plan.voxel_cell.par_iter().zip(&u))
            .filter(|&(&c, _)| c != NONE)
            .map(|(_, &u)| u.to_f64())
            .collect();
        state.extend(u[self.voxels..].iter().map(|&u| u.to_f64()));
        Ok(state)
    }

    fn tissue(&self, plan: &TransportPlan) -> Result<Vec<f32>, VoxelError> {
        let what = "the concentrations from the device";
        let u = self.download(&self.u[self.current], 0..self.voxels, what)?;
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
        let u = self.download(
            &self.u[self.current],
            range,
            "the concentrations from the device",
        )?;
        Ok(u.into_iter().map(|u| u.to_f64() as f32).collect())
    }

    fn set_state(&mut self, plan: &TransportPlan, values: &[f64]) -> Result<(), VoxelError> {
        let values: Vec<R> = values.iter().map(|&v| R::from_f64(v)).collect();
        let values = slotted(plan, &values, R::from_f64(0.0));
        (self
            .device
            .stream()
            .memcpy_htod(&values, &mut self.u[self.current].slice))
        .map_err(|e| cuda_error("the concentrations to the device", e))?;
        // No remainder of a rounding before them.
        self.register.zero()?;
        self.device.synchronize()
    }

    fn amounts(&self) -> Result<(f64, f64), VoxelError> {
        let blood = self.amount(0, self.tissue_cells, self.tissue_blocks)?;
        let cells = self.tissue_cells + self.nodes;
        let lumen = self.amount(self.tissue_cells, cells, self.node_blocks)?;
        Ok((blood, lumen))
    }

    fn graph_memory(&self) -> u64 {
        self.graph_memory
    }

    fn totals(&self, plan: &TransportPlan) -> Result<(Vec<f64>, Vec<f64>, f64), VoxelError> {
        let faces = plan.boundary_faces.len();
        let what = "the boundary's amounts from the device";
        let inflow = self.download(&self.inflow, 0..2 * faces, what)?;
        let outflow = self.download(&self.outflow, 0..2 * faces, what)?;
        // As the CPU: per boundary, a compensated sum over its faces in the plan's order.
        let n = plan.boundaries.len();
        let mut inflow_of = vec![Neumaier::default(); n];
        let mut outflow_of = vec![Neumaier::default(); n];
        let value = |sums: &[f64], f: usize| Neumaier::from_parts(sums[2 * f], sums[2 * f + 1]);
        for (f, face) in plan.boundary_faces.iter().enumerate() {
            inflow_of[face.boundary as usize].add(value(&inflow, f).value());
            outflow_of[face.boundary as usize].add(value(&outflow, f).value());
        }
        let values = |sums: Vec<Neumaier>| sums.into_iter().map(Neumaier::value).collect();
        let sums = self.download(
            &self.continuity,
            0..2 * self.blocks,
            "the compensation's amounts",
        )?;
        let continuity = continuity_of(
            (sums.as_chunks::<2>().0.iter()).map(|&[sum, c]| Neumaier::from_parts(sum, c)),
        );
        Ok((values(inflow_of), values(outflow_of), continuity))
    }
}
