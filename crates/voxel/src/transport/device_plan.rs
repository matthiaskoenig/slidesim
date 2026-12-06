//! The transport's plan built on a CUDA device ([`DeviceFlows`]) from the perfusion's pressures
//! and conductances, which stay on the device after the solve ([`DevicePerfusion`]): the order of
//! the implicit sweep, its slots and the arrays of each slot the sweep reads, shared by every
//! field of a run, its bits those of the host's plan ([`super::TransportPlan`] and its
//! [`super::SweepOrder`]), which stays the CPU's and the reference (`kernels/plan.cu`).
//!
//! The build runs in phases, each freeing what the next does not need:
//!
//! 1. the order: the cells sorted by pressure descending (a stable radix sort of 64-bit keys),
//!    each cell's depth in the upwind graph (a pass over the sorted cells that waits for each
//!    upwind cell's depth), and the cells by depth (the same sort of the depths), the slots;
//! 2. the flows: per slot the flows of its tissue faces towards `+x`, `+y` and `+z`, `g (p_v -
//!    p_w)` in double rounded to `REAL` once, and the bead links; the conductances are freed;
//! 3. the rows: per slot its word, its six neighbours and its continuity residual; the well links
//!    into each tissue cell and into each ball's node; per node its word and residual; the
//!    pressures and the voxels' fractions are freed.
//!
//! The host keeps the slot of each voxel and node, which the readback of a field's values needs,
//! the wavefronts and the boundary of each boundary face.

use std::sync::Arc;
use std::time::Instant;

use contracts::{ContractError, Precision, VoxelTerminals};
use cudarc::driver::{
    CudaFunction, CudaStream, DevicePtr, DeviceRepr, LaunchConfig, PushKernelArg,
};
use rayon::prelude::*;

use super::plan::{NONE, PlanSizes};
use crate::cuda::memory::{Buffer, Released, plan_build_bytes};
use crate::cuda::wells::{DeviceWells, WellsArg, wells_source};
use crate::cuda::{CudaDevice, DOT_BLOCKS, Real, cuda_error, linear};
use crate::perfusion::DevicePerfusion;
use crate::{PerfusionProblem, VoxelError};

/// The source of the build's kernels.
const SOURCE: &str = include_str!("../../kernels/plan.cu");

/// The threads of a block of the build's kernels (`plan.cu`'s `THREADS`): one per digit of a
/// radix pass.
const THREADS: u32 = 256;

/// The values of a thread of a scan's tile.
const SCAN_ITEMS: u64 = 8;

/// The keys of a thread of a radix pass's tile.
const RADIX_ITEMS: u64 = 16;

/// A node's word: `NODE | n` (`sweep.cu`).
pub(crate) const NODE: u32 = 1 << 31;

/// A node's word's bit for a node whose balls flow into it.
pub(crate) const BALL: u32 = 1 << 30;

/// A neighbour's bit for a bead link: `BEAD | boundary face`.
pub(crate) const BEAD: u32 = 1 << 31;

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
    /// The first task.
    pub(crate) task_first: u32,
    /// The tasks: of each node of the wavefront whose balls flow into it, a task per 32 rows of
    /// each of its wells' boxes.
    pub(crate) tasks: u32,
}

/// A task of a node whose balls flow into it, as the kernels read it (`sweep.cu`'s `BallTask`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct BallTaskArg {
    /// The node's slot.
    pub(crate) slot: u32,
    /// The well.
    pub(crate) well: u32,
    /// The rows' first over 32.
    pub(crate) chunk: u32,
    /// The node's first task, where its tasks' sums start.
    pub(crate) first: u32,
    /// The node's tasks.
    pub(crate) count: u32,
    /// The node's counter of its tasks finished: the nodes whose balls flow into them, counted
    /// in the order of the slots.
    pub(crate) ball: u32,
}

const _: () = assert!(std::mem::size_of::<BallTaskArg>() == 24);

// SAFETY: plain old data of the kernels' `BallTask`.
unsafe impl DeviceRepr for BallTaskArg {}
// SAFETY: zero bits are a valid task.
unsafe impl cudarc::driver::ValidAsZeroBits for BallTaskArg {}

/// A well's ball's rows as the kernels read them: `sweep.cu`'s `WellRows`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct WellRowsArg {
    /// The box's first row among the wells' rows.
    pub(crate) first: u32,
    /// The box's rows ([`crate::Wells::box_rows`]).
    pub(crate) count: u32,
}

const _: () = assert!(std::mem::size_of::<WellRowsArg>() == 8);

// SAFETY: plain old data of the kernels' `WellRows`.
unsafe impl DeviceRepr for WellRowsArg {}
// SAFETY: zero bits are a valid box's rows.
unsafe impl cudarc::driver::ValidAsZeroBits for WellRowsArg {}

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
    tissue: u64,
    bead: u64,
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
    bead_start: u64,
    word: u64,
    nb: u64,
    flow: u64,
    residual: u64,
    bound_cell: u64,
    bound_of: u64,
    bound_flow: u64,
    bound_hmean: u64,
    link_start: u64,
    link_index: u64,
    link_flow: u64,
    row_start: u64,
    into_node: u64,
    wells: WellsArg,
}

// The kernels' `Plan`: 40 fields of 8 bytes and the wells.
const _: () = assert!(std::mem::size_of::<PlanArg>() == 40 * 8 + 72);

// SAFETY: plain old data of the kernels' `Plan`, field for field.
unsafe impl DeviceRepr for PlanArg {}

/// The device address of `buffer`'s values.
pub(crate) fn address<T>(buffer: &Buffer<T>, stream: &CudaStream) -> u64 {
    // The context does not track the streams' events (`CudaDevice::open`): the address alone.
    buffer.slice.device_ptr(stream).0
}

/// A capacity error of `count` of `what`, beyond `limit`, what a 32-bit index (less the bits a
/// slot's word or a neighbour keeps) holds.
pub(crate) fn too_many(what: &'static str, count: u64, limit: u64) -> VoxelError {
    VoxelError::Capacity {
        what,
        count,
        limit,
        within: "a 32-bit index holds",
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
    let v = id as usize;
    let [nx, ny, _] = dims;
    format!("voxel [{}, {}, {}]", v % nx, v / nx % ny, v / (nx * ny))
}

/// The kernels of the build.
struct Kernels {
    scan_tiles: CudaFunction,
    scan_add: CudaFunction,
    add_base: CudaFunction,
    radix_counts: CudaFunction,
    radix_scatter: CudaFunction,
    cell_flags: CudaFunction,
    order_keys: CudaFunction,
    depths: CudaFunction,
    cycle_of: CudaFunction,
    level_max: CudaFunction,
    depth_keys: CudaFunction,
    no_slots: CudaFunction,
    slots_of: CudaFunction,
    bead_counts: CudaFunction,
    tissue_flows: CudaFunction,
    tissue_rows: CudaFunction,
    link_counts: CudaFunction,
    link_fill: CudaFunction,
    row_counts: CudaFunction,
    row_fill: CudaFunction,
    node_rows: CudaFunction,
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

    /// The exclusive scan of the `n` counts at `data`, in place: per tile, then the tiles'
    /// totals scanned the same way and added.
    ///
    /// Errors: [`VoxelError::Cuda`] where an allocation or a launch fails.
    fn scan(&self, data: u64, n: u64) -> Result<(), VoxelError> {
        if n == 0 {
            return Ok(());
        }
        let tile = u64::from(THREADS) * SCAN_ITEMS;
        let tiles = n.div_ceil(tile);
        let sums = Buffer::<u32>::zeros(self.device, tiles as usize)?;
        let s = address(&sums, self.stream());
        let cfg = LaunchConfig {
            grid_dim: (tiles as u32, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        launch!(self.stream(), self.k.scan_tiles, cfg, &data, &n, &s)?;
        if tiles > 1 {
            self.scan(s, tiles)?;
            let cfg = linear(n as usize, THREADS);
            launch!(self.stream(), self.k.scan_add, cfg, &data, &n, &s)?;
        }
        Ok(())
    }

    /// The `n` keys and values of `keys[0]` and `values[0]` sorted by the key's `passes` lowest
    /// bytes, ascending and stable, the other buffers the passes' scratch: returns which of the
    /// two holds the sorted keys and values.
    ///
    /// Errors: [`VoxelError::Cuda`] where an allocation or a launch fails.
    fn sort(
        &self,
        keys: [&Buffer<u64>; 2],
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
        for pass in 0..passes {
            let (from, to) = ((pass % 2) as usize, 1 - (pass % 2) as usize);
            let shift = 8 * pass;
            let (kf, vf) = (address(keys[from], stream), address(values[from], stream));
            let (kt, vt) = (address(keys[to], stream), address(values[to], stream));
            launch!(
                stream,
                self.k.radix_counts,
                cfg,
                &kf,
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
                &kf,
                &vf,
                &n,
                &shift,
                &tiles,
                &c,
                &kt,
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
    /// The boundaries: the bead tags where the problem has beads, then the roots.
    pub(crate) boundaries: usize,
    /// The word of each slot: a tissue cell's fraction's bits, a node's `NODE | n` (`| BALL`
    /// where a link of one of its wells flows into it).
    pub(crate) word: Buffer<u32>,
    /// The neighbours of each slot, a plane per face of its row: a tissue cell's slot, `BEAD |
    /// boundary face`, or [`NONE`].
    pub(crate) nb: Buffer<u32>,
    /// The signed flow of each slot's tissue face towards `+x`, `+y`, `+z` (an axis after the
    /// other), from the cell to its neighbour, in um^3/s; 0 where there is no face.
    pub(crate) flow: Buffer<R>,
    /// The continuity residual of each slot of the flows in `REAL`, held in `REAL`.
    pub(crate) residual: Buffer<R>,
    /// The storage of each node in um^3.
    pub(crate) node_storage: Buffer<f64>,
    /// The wells in the trees mode.
    pub(crate) wells: Option<FlowWells<R>>,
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
    /// The slot of each boundary face's cell: the bead links, then the roots.
    pub(crate) bound_cell: Buffer<u32>,
    /// The boundary of each boundary face.
    pub(crate) bound_of: Buffer<u32>,
    /// The flow into the cell of each boundary face in um^3/s.
    pub(crate) bound_flow: Buffer<R>,
    /// The harmonic mean of the tissue fractions of each bead link's voxels, 0 for a venous
    /// bead and a root: a field's diffusive conductance of the face is its `open` times it.
    pub(crate) bound_hmean: Buffer<f64>,
    /// The boundary of each boundary face, on the host: the totals sum the faces per boundary.
    pub(crate) bound_of_host: Vec<u32>,
    /// The slot of each voxel, [`NONE`] where it is no cell, on the host: the readback gathers
    /// the voxels from the slots through it.
    pub(crate) voxel_slot: Vec<u32>,
    /// The slot of each node, on the host.
    pub(crate) node_slot: Vec<u32>,
    /// The wavefronts.
    pub(crate) wavefronts: Vec<Wavefront>,
    /// The sizes of the plan ([`PlanSizes::of`] of its problem).
    pub(crate) sizes: PlanSizes,
    /// The device memory of the buffers given back when they are dropped: the last field.
    _released: Released,
}

/// The well links of the flows in the trees mode, and the wells' rows and tasks.
pub(crate) struct FlowWells<R: Real> {
    /// Where each slot's links (those into its tissue cell) start, and the end of the last.
    pub(crate) link_start: Buffer<u32>,
    /// The slot each link flows from: per slot the links into its tissue cell, in the order of
    /// the wells; then per row of the wells' boxes the links into the ball's node, in the order
    /// of the voxels.
    pub(crate) link_index: Buffer<u32>,
    /// The flow of each link, positive.
    pub(crate) link_flow: Buffer<R>,
    /// Where each row's links into the node start (after the slots'), and the end of the last.
    pub(crate) row_start: Buffer<u32>,
    /// The rows of each well's box.
    pub(crate) rows: Buffer<WellRowsArg>,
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

/// Where a flow into a cell comes from ([`FlowsView::in_flows`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Upwind {
    /// The cell of this index: the tissue cells in the order of their voxels, then the nodes.
    Cell(u32),
    /// The boundary of this index ([`super::TransportPlan::boundaries`]).
    Boundary(u32),
}

/// The flows of the transport on the device read back in the order of the cells, to compare
/// with the host's plan ([`DeviceFlows::view`]).
#[derive(Debug, Clone, PartialEq)]
pub struct FlowsView {
    /// The cells by wavefront, the order of the sweep: the slots' cells.
    pub cells: Vec<u32>,
    /// Where each wavefront starts in `cells`, and the end of the last.
    pub offsets: Vec<usize>,
    /// The flows into each cell above 0 in um^3/s (each as the device holds it), in the order
    /// of the cell's row: a tissue cell's tissue faces towards -z, -y, -x, +x, +y, +z, its well
    /// links, its bead links; a node's edges, its wells' links, its roots.
    pub in_flows: Vec<Vec<(Upwind, f64)>>,
    /// The continuity residual of each cell as the device holds it.
    pub continuity: Vec<f64>,
}

impl DeviceFlows {
    /// The flows of the transport through `problem` with the perfusion `perfusion` on `device`
    /// ([`crate::perfusion::solve_on_device`]), in the perfusion's precision: the cells sorted
    /// by pressure, their depths in the upwind graph, the wavefronts and the slots, and per slot
    /// the flows `g (p_v - p_w)` of its faces in double rounded to `REAL` once, its well links and
    /// bead links, its continuity residual; per node its in-flows. The conductances are freed
    /// once the flows are built, the pressures once the rows are: of the perfusion the flows
    /// keep nothing.
    ///
    /// Errors: [`VoxelError::Contract`] for a perfusion that is not that of `problem` (its
    /// arrays' lengths), wells beside beads and a node without a finite positive volume;
    /// [`VoxelError::Capacity`] for more cells, nodes, boundary faces or well links than the
    /// device's 32-bit indices hold; [`VoxelError::Memory`] where the build does not fit the
    /// device's free memory; [`VoxelError::Cycle`] for a flow against the pressures, naming its
    /// cells as the host's order does; [`VoxelError::Cuda`] where NVRTC or the driver fail.
    pub fn build(
        problem: &PerfusionProblem,
        perfusion: DevicePerfusion,
        device: &CudaDevice,
    ) -> Result<DeviceFlows, VoxelError> {
        let start = Instant::now();
        let inner = match perfusion.precision {
            Precision::Single => {
                FlowsIn::Single(Arc::new(Flows::build(problem, perfusion, device)?))
            }
            Precision::Double => {
                FlowsIn::Double(Arc::new(Flows::build(problem, perfusion, device)?))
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

    /// The flows read back in the order of the cells ([`FlowsView`]).
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy fails.
    pub fn view(&self) -> Result<FlowsView, VoxelError> {
        match &self.inner {
            FlowsIn::Single(f) => f.view(),
            FlowsIn::Double(f) => f.view(),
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

/// Errors: [`VoxelError::Contract`] with `message`.
fn invalid(message: String) -> VoxelError {
    VoxelError::Contract(ContractError::Invalid(message))
}

impl<R: Real> Flows<R> {
    /// The flows of `problem` from `perfusion` ([`DeviceFlows::build`]).
    ///
    /// Errors: those of [`DeviceFlows::build`].
    fn build(
        problem: &PerfusionProblem,
        perfusion: DevicePerfusion,
        device: &CudaDevice,
    ) -> Result<Flows<R>, VoxelError> {
        let grid = &problem.grid;
        let graph = &problem.graph;
        let voxels = grid.len();
        let nodes = graph.nodes.len();
        let beads = !problem.bead_tag.is_empty();
        if !problem.wells.is_empty() && beads {
            return Err(invalid(
                "a problem with both wells and beads: the transport takes the one or the other"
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
        // An id per voxel and node, below the sorted positions' NONE.
        let ids = voxels as u64 + nodes as u64;
        if ids >= u64::from(NONE) {
            return Err(too_many("voxels and nodes", ids, u64::from(NONE)));
        }
        if nodes as u64 >= u64::from(BALL) {
            return Err(too_many("transport nodes", nodes as u64, u64::from(BALL)));
        }
        let sizes = PlanSizes::of(problem);
        if sizes.cells >= u64::from(BEAD) {
            return Err(too_many("transport cells", sizes.cells, u64::from(BEAD)));
        }
        if sizes.boundary_faces >= u64::from(BEAD - 1) {
            let count = sizes.boundary_faces;
            return Err(too_many("boundary faces", count, u64::from(BEAD - 1)));
        }
        if sizes.well_links >= u64::from(u32::MAX) {
            return Err(too_many(
                "well links",
                sizes.well_links,
                u64::from(u32::MAX),
            ));
        }
        // The perfusion's pressures and conductances are on the device already.
        let held = perfusion.bytes();
        device.ensure_fits(
            "the transport's plan",
            plan_build_bytes(&sizes, beads, R::PRECISION).saturating_sub(held),
        )?;
        let scan_items = format!("-DSCAN_ITEMS={SCAN_ITEMS}");
        let radix_items = format!("-DRADIX_ITEMS={RADIX_ITEMS}");
        let flags = ["--fmad=false", &scan_items, &radix_items];
        let source = format!("{}\n{SOURCE}", wells_source());
        let module = device.module("plan", &source, R::PRECISION, &flags)?;
        let function = |name: &str| module.function(name);
        let k = Kernels {
            scan_tiles: function("scan_tiles")?,
            scan_add: function("scan_add")?,
            add_base: function("add_base")?,
            radix_counts: function("radix_counts")?,
            radix_scatter: function("radix_scatter")?,
            cell_flags: function("cell_flags")?,
            order_keys: function("order_keys")?,
            depths: function("depths")?,
            cycle_of: function("cycle_of")?,
            level_max: function("level_max")?,
            depth_keys: function("depth_keys")?,
            no_slots: function("no_slots")?,
            slots_of: function("slots_of")?,
            bead_counts: function("bead_counts")?,
            tissue_flows: function("tissue_flows")?,
            tissue_rows: function("tissue_rows")?,
            link_counts: function("link_counts")?,
            link_fill: function("link_fill")?,
            row_counts: function("row_counts")?,
            row_fill: function("row_fill")?,
            node_rows: function("node_rows")?,
        };
        let b = Builder { device, k };
        let stream = device.stream().clone();
        let s = &stream;
        let opt = |buffer: &Option<Buffer<u32>>| buffer.as_ref().map_or(0, |b| address(b, s));

        // The problem's arrays the build reads.
        let DevicePerfusion {
            pressure,
            conductance,
            node_pa,
            edge_flow,
            root_flow,
            ..
        } = perfusion;
        let tissue = Buffer::from_host(device, &problem.fractions.tissue)?;
        let bead = if beads {
            Some(Buffer::from_host(device, &problem.bead_tag)?)
        } else {
            None
        };
        let wells = DeviceWells::new(device, &problem.wells)?;
        let well_count = problem.wells.len();
        let well_p: Vec<f64> = (problem.wells.wells().iter())
            .map(|w| node_pa[w.node as usize])
            .collect();
        let well_p = Buffer::from_host(device, &well_p)?;
        let node_p = Buffer::from_host(device, &node_pa)?;
        let rows = NodeRows::new(problem, &edge_flow, &root_flow);
        let (node_well_start, node_wells) = problem.wells.by_node(nodes);
        let edge_start = Buffer::from_host(device, &rows.edge_start)?;
        let edge_other = Buffer::from_host(device, &rows.edge_other)?;
        let edge_into = Buffer::from_host(device, &rows.edge_into)?;
        let root_start = Buffer::from_host(device, &rows.root_start)?;
        let root_flow_d = Buffer::from_host(device, &rows.root_flow)?;
        let (node_well_start_d, node_wells_d) = if well_count > 0 {
            (
                Some(Buffer::from_host(device, &node_well_start)?),
                Some(Buffer::from_host(device, &node_wells)?),
            )
        } else {
            (None, None)
        };
        let mut a = PlanArg {
            voxels: voxels as u64,
            nodes: nodes as u64,
            nx: grid.dims[0] as u64,
            ny: grid.dims[1] as u64,
            nz: grid.dims[2] as u64,
            p: address(&pressure, s),
            g: [0, 1, 2].map(|d| address(&conductance[d], s)),
            tissue: address(&tissue, s),
            bead: bead.as_ref().map_or(0, |b| address(b, s)),
            node_p: address(&node_p, s),
            well_p: address(&well_p, s),
            edge_start: address(&edge_start, s),
            edge_other: address(&edge_other, s),
            edge_into: address(&edge_into, s),
            root_start: address(&root_start, s),
            root_flow: address(&root_flow_d, s),
            node_well_start: opt(&node_well_start_d),
            node_wells: opt(&node_wells_d),
            wells: wells.as_ref().map_or_else(WellsArg::default, |w| w.arg(s)),
            ..PlanArg::default()
        };

        // 1. The order: the cells' indices, their keys by pressure, sorted.
        let ordering = Instant::now();
        let index = Buffer::<u32>::zeros(device, voxels + 1)?;
        a.index = address(&index, s);
        launch!(s, b.k.cell_flags, linear(voxels + 1, THREADS), &a)?;
        b.scan(a.index, voxels as u64 + 1)?;
        let tissue_cells = b.read(&index, voxels, "the tissue cells")? as usize;
        let cells = tissue_cells + nodes;
        a.tissue_cells = tissue_cells as u64;
        a.cells = cells as u64;
        let ids = voxels + nodes;
        let values = [
            Buffer::<u32>::zeros(device, cells)?,
            Buffer::zeros(device, cells)?,
        ];
        let sorted = {
            let keys = [
                Buffer::<u64>::zeros(device, cells)?,
                Buffer::zeros(device, cells)?,
            ];
            let (k0, v0) = (address(&keys[0], s), address(&values[0], s));
            launch!(s, b.k.order_keys, linear(ids, THREADS), &a, &k0, &v0)?;
            let at = b.sort(
                [&keys[0], &keys[1]],
                [&values[0], &values[1]],
                cells as u64,
                8,
            )?;
            // The order's peak: the keys, the values and their scratch.
            device.synchronize()?;
            device.note_free_memory()?;
            at
        };
        device.synchronize()?;
        let sort_time = ordering.elapsed().as_secs_f64();

        // The depths, by ticket in the sorted order.
        let deepening = Instant::now();
        let level = Buffer::<u32>::zeros(device, ids)?;
        let cycle = Buffer::from_host(device, &[NONE])?;
        let ticket = Buffer::<u32>::zeros(device, 1)?;
        a.level = address(&level, s);
        a.cycle = address(&cycle, s);
        let by_pressure = address(&values[sorted], s);
        let (n, t) = (cells as u64, address(&ticket, s));
        launch!(
            s,
            b.k.depths,
            linear(cells, THREADS),
            &a,
            &by_pressure,
            &n,
            &t
        )?;
        let first = b.read(&cycle, 0, "the first flow against the pressures")?;
        if first != NONE {
            let out = Buffer::<u64>::zeros(device, 2)?;
            let o = address(&out, s);
            let cfg = linear(1, 32);
            launch!(s, b.k.cycle_of, cfg, &a, &by_pressure, &first, &o)?;
            let ids = download(
                device,
                &out,
                0..2,
                "the cells of a flow against the pressures",
            )?;
            let (down, up) = (ids[0], ids[1]);
            let pa = |id: u64| -> Result<f64, VoxelError> {
                let id = id as usize;
                if id < voxels {
                    Ok(download(device, &pressure, id..id + 1, "a pressure")?[0])
                } else {
                    Ok(node_pa[id - voxels])
                }
            };
            return Err(VoxelError::Cycle {
                up: name(up, voxels as u64, grid.dims),
                down: name(down, voxels as u64, grid.dims),
                up_pa: pa(up)?,
                down_pa: pa(down)?,
            });
        }
        let partial = Buffer::<u32>::zeros(device, DOT_BLOCKS as usize)?;
        let cfg = LaunchConfig {
            grid_dim: (DOT_BLOCKS, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let (l, all, pa) = (a.level, ids as u64, address(&partial, s));
        launch!(s, b.k.level_max, cfg, &l, &all, &pa)?;
        let depth = (download(device, &partial, 0..DOT_BLOCKS as usize, "the depth")?)
            .into_iter()
            .max()
            .unwrap_or(0) as usize;
        drop(partial);
        let depth_time = deepening.elapsed().as_secs_f64();

        // The cells by depth, each wavefront's in the order of the cells: the slots.
        let listing = Instant::now();
        let passes = (usize::BITS - depth.saturating_sub(1).leading_zeros()).div_ceil(8);
        let starts = Buffer::<u32>::zeros(device, depth + 1)?;
        let node_slot_d = Buffer::<u32>::zeros(device, nodes)?;
        a.node_slot = address(&node_slot_d, s);
        {
            let keys = [
                Buffer::<u64>::zeros(device, cells)?,
                Buffer::zeros(device, cells)?,
            ];
            let (k0, v0) = (address(&keys[0], s), address(&values[0], s));
            launch!(s, b.k.depth_keys, linear(ids, THREADS), &a, &k0, &v0)?;
            let at = b.sort([&keys[0], &keys[1]], [&values[0], &values[1]], n, passes)?;
            device.synchronize()?;
            device.note_free_memory()?;
            drop(level);
            launch!(s, b.k.no_slots, linear(voxels, THREADS), &a)?;
            let (ka, va, st) = (
                address(&keys[at], s),
                address(&values[at], s),
                address(&starts, s),
            );
            launch!(
                s,
                b.k.slots_of,
                linear(cells, THREADS),
                &a,
                &va,
                &ka,
                &n,
                &st
            )?;
        }
        drop(values);
        a.level = 0;
        let mut offsets = download(device, &starts, 0..depth, "the wavefronts")?;
        offsets.push(cells as u32);
        let node_slot = download(device, &node_slot_d, 0..nodes, "the nodes' slots")?;
        let list_time = listing.elapsed().as_secs_f64();
        log::info!(
            "the transport's order on the device: {cells} cells sorted in {sort_time:.3} s, \
             {depth} wavefronts in {depth_time:.3} s, listed in {list_time:.3} s"
        );

        // 2. The flows of the slots' faces and the bead links.
        let mut bead_start = None;
        let mut bead_links = 0;
        if beads {
            let starts = Buffer::<u32>::zeros(device, voxels + 1)?;
            a.bead_start = address(&starts, s);
            launch!(s, b.k.bead_counts, linear(voxels + 1, THREADS), &a)?;
            b.scan(a.bead_start, voxels as u64 + 1)?;
            bead_links = b.read(&starts, voxels, "the bead links")? as usize;
            bead_start = Some(starts);
        }
        let first_root = if beads {
            VoxelTerminals::Beads.tags().len()
        } else {
            0
        };
        let roots = graph.roots.len();
        let bound_n = bead_links + roots;
        let boundaries = first_root + roots;
        let mut bound_cell = Buffer::<u32>::zeros(device, bound_n)?;
        let mut bound_of = Buffer::<u32>::zeros(device, bound_n)?;
        let mut bound_flow = Buffer::<R>::zeros(device, bound_n)?;
        let bound_hmean = Buffer::<f64>::zeros(device, bound_n)?;
        a.bound_cell = address(&bound_cell, s);
        a.bound_of = address(&bound_of, s);
        a.bound_flow = address(&bound_flow, s);
        a.bound_hmean = address(&bound_hmean, s);
        let flow = Buffer::<R>::zeros(device, 3 * cells)?;
        a.flow = address(&flow, s);
        launch!(s, b.k.tissue_flows, linear(voxels, THREADS), &a)?;
        device.synchronize()?;
        device.note_free_memory()?;
        // The roots after the bead links, from the host.
        if roots > 0 {
            let cell: Vec<u32> = (graph.roots.iter())
                .map(|r| node_slot[r.node as usize])
                .collect();
            let of: Vec<u32> = (0..roots).map(|r| (first_root + r) as u32).collect();
            let q: Vec<R> = root_flow.iter().map(|&q| R::from_f64(q)).collect();
            let range = bead_links..bound_n;
            let copy = |e| cuda_error("the roots to the device", e);
            (s.memcpy_htod(&cell, &mut bound_cell.slice.slice_mut(range.clone()))).map_err(copy)?;
            (s.memcpy_htod(&of, &mut bound_of.slice.slice_mut(range.clone()))).map_err(copy)?;
            (s.memcpy_htod(&q, &mut bound_flow.slice.slice_mut(range))).map_err(copy)?;
        }
        // The conductances are the flows' alone.
        drop(conductance);
        a.g = [0; 3];

        // 3. The rows: the tissue cells' words, neighbours and residuals.
        let word = Buffer::<u32>::zeros(device, cells)?;
        let nb = Buffer::<u32>::zeros(device, FACES * cells)?;
        let residual = Buffer::<R>::zeros(device, cells)?;
        a.word = address(&word, s);
        a.nb = address(&nb, s);
        a.residual = address(&residual, s);
        launch!(s, b.k.tissue_rows, linear(voxels, THREADS), &a)?;
        drop(bead_start);
        a.bead_start = 0;

        // The well links: per slot those into its tissue cell, then per row of the boxes those
        // into the node.
        let mut flow_wells = None;
        let mut balls = vec![false; nodes];
        if wells.is_some() {
            let box_rows = problem.wells.sizes().rows as usize;
            let link_start = Buffer::<u32>::zeros(device, cells + 1)?;
            let row_start = Buffer::<u32>::zeros(device, box_rows + 1)?;
            let into_node = Buffer::<u32>::zeros(device, well_count)?;
            a.link_start = address(&link_start, s);
            a.row_start = address(&row_start, s);
            a.into_node = address(&into_node, s);
            launch!(s, b.k.link_counts, linear(voxels, THREADS), &a)?;
            b.scan(a.link_start, cells as u64 + 1)?;
            let cfg = LaunchConfig {
                grid_dim: (well_count as u32, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let r = a.row_start;
            launch!(s, b.k.row_counts, cfg, &a, &r)?;
            b.scan(a.row_start, box_rows as u64 + 1)?;
            // The rows' links after the slots'.
            let base = a.link_start + 4 * cells as u64;
            let rows_n = box_rows as u64 + 1;
            launch!(
                s,
                b.k.add_base,
                linear(box_rows + 1, THREADS),
                &r,
                &rows_n,
                &base
            )?;
            let links = b.read(&row_start, box_rows, "the well links")? as usize;
            let link_index = Buffer::<u32>::zeros(device, links)?;
            let link_flow = Buffer::<R>::zeros(device, links)?;
            a.link_index = address(&link_index, s);
            a.link_flow = address(&link_flow, s);
            launch!(s, b.k.link_fill, linear(voxels, THREADS), &a)?;
            launch!(s, b.k.row_fill, cfg, &a)?;
            let into = download(
                device,
                &into_node,
                0..well_count,
                "the wells into their nodes",
            )?;
            for (well, &into) in problem.wells.wells().iter().zip(&into) {
                balls[well.node as usize] |= into != 0;
            }
            flow_wells = Some((link_start, link_index, link_flow, row_start, into_node));
        }
        launch!(s, b.k.node_rows, linear(nodes, THREADS), &a)?;
        device.synchronize()?;
        device.note_free_memory()?;
        let voxel_slot = download(device, &index, 0..voxels, "the voxels' slots")?;
        device.synchronize()?;
        // Of the problem's arrays the flows keep none.
        drop((pressure, tissue, bead, wells, well_p, node_p));
        drop((edge_start, edge_other, edge_into, root_start, root_flow_d));
        drop((index, starts, node_well_start_d, node_wells_d));

        // The wavefronts, and the tasks of the nodes whose balls flow into them.
        let mut ball_nodes: Vec<(u32, u32)> = (0..nodes)
            .filter(|&n| balls[n])
            .map(|n| (node_slot[n], n as u32))
            .collect();
        ball_nodes.sort_unstable();
        let mut tasks: Vec<BallTaskArg> = Vec::new();
        let mut wavefronts = Vec::with_capacity(depth);
        let (mut next_ball, mut ball) = (0, 0u32);
        for d in 0..depth {
            let (start, end) = (offsets[d], offsets[d + 1]);
            let task_first = tasks.len() as u32;
            while next_ball < ball_nodes.len() && ball_nodes[next_ball].0 < end {
                let (slot, n) = ball_nodes[next_ball];
                let first = tasks.len() as u32;
                let n = n as usize;
                for &well in
                    &node_wells[node_well_start[n] as usize..node_well_start[n + 1] as usize]
                {
                    let chunks = problem.wells.box_rows(well as usize).div_ceil(32) as u32;
                    tasks.extend((0..chunks).map(|chunk| BallTaskArg {
                        slot,
                        well,
                        chunk,
                        first,
                        count: 0,
                        ball,
                    }));
                }
                let count = tasks.len() as u32 - first;
                (tasks[first as usize..].iter_mut()).for_each(|t| t.count = count);
                ball += 1;
                next_ball += 1;
            }
            wavefronts.push(Wavefront {
                start,
                cells: end - start,
                task_first,
                tasks: tasks.len() as u32 - task_first,
            });
        }
        let wells = match flow_wells {
            Some((link_start, link_index, link_flow, row_start, into_node)) => {
                drop(into_node);
                let mut rows = Vec::with_capacity(well_count);
                for (i, well) in problem.wells.wells().iter().enumerate() {
                    let first = u32::try_from(well.rows).map_err(|_| {
                        too_many("rows of the wells' boxes", well.rows, u32::MAX.into())
                    })?;
                    rows.push(WellRowsArg {
                        first,
                        count: problem.wells.box_rows(i) as u32,
                    });
                }
                Some(FlowWells {
                    link_start,
                    link_index,
                    link_flow,
                    row_start,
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

        // The nodes' in-flows: the edges whose flow runs into the node, then the roots.
        let (mut node_start, mut node_split) = (Vec::with_capacity(nodes + 1), Vec::new());
        let (mut node_from, mut node_flow) = (Vec::new(), Vec::new());
        node_start.push(0u32);
        for n in 0..nodes {
            for e in rows.edge_start[n] as usize..rows.edge_start[n + 1] as usize {
                if rows.edge_into[e] > 0.0 {
                    node_from.push(node_slot[rows.edge_other[e] as usize]);
                    node_flow.push(R::from_f64(rows.edge_into[e]));
                }
            }
            node_split.push(node_from.len() as u32);
            for r in rows.root_start[n] as usize..rows.root_start[n + 1] as usize {
                if rows.root_flow[r] > 0.0 {
                    node_from.push((first_root as u32) + rows.root_of[r]);
                    node_flow.push(R::from_f64(rows.root_flow[r]));
                }
            }
            node_start.push(node_from.len() as u32);
        }
        let storage: Vec<f64> = graph.nodes.iter().map(|n| n.volume_um3).collect();
        let bound_of_host = download(device, &bound_of, 0..bound_n, "the boundary faces")?;
        let flows = Flows {
            device: device.clone(),
            cells,
            nodes,
            boundaries,
            word,
            nb,
            flow,
            residual,
            node_storage: Buffer::from_host(device, &storage)?,
            wells,
            node_start: Buffer::from_host(device, &node_start)?,
            node_split: Buffer::from_host(device, &node_split)?,
            node_from: Buffer::from_host(device, &node_from)?,
            node_flow: Buffer::from_host(device, &node_flow)?,
            node_slots: node_slot_d,
            bound_cell,
            bound_of,
            bound_flow,
            bound_hmean,
            bound_of_host,
            voxel_slot,
            node_slot,
            wavefronts,
            sizes,
            _released: Released(device.clone()),
        };
        // The build's scratch back to the device before a transport allocates its state.
        device.release_memory()?;
        Ok(flows)
    }

    /// The cell of each slot: the tissue cells in the order of their voxels, then the nodes.
    fn slot_cells(&self) -> Vec<u32> {
        let mut cells = vec![0u32; self.cells];
        let mut c = 0u32;
        for &s in &self.voxel_slot {
            if s != NONE {
                cells[s as usize] = c;
                c += 1;
            }
        }
        for &s in &self.node_slot {
            cells[s as usize] = c;
            c += 1;
        }
        cells
    }

    /// The slot of each cell: the tissue cells in the order of their voxels, then the nodes.
    pub(crate) fn cell_slots(&self) -> Vec<u32> {
        let mut slots: Vec<u32> = (self.voxel_slot.par_iter())
            .copied()
            .filter(|&s| s != NONE)
            .collect();
        slots.extend_from_slice(&self.node_slot);
        slots
    }

    /// The flows read back in the order of the cells ([`DeviceFlows::view`]).
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy fails.
    fn view(&self) -> Result<FlowsView, VoxelError> {
        let d = &self.device;
        let what = "the flows from the device";
        let c = self.cells;
        let word = download(d, &self.word, 0..c, what)?;
        let nb = download(d, &self.nb, 0..FACES * c, what)?;
        let flow = download(d, &self.flow, 0..3 * c, what)?;
        let residual = download(d, &self.residual, 0..c, what)?;
        let bn = self.bound_of_host.len();
        let bound_flow = download(d, &self.bound_flow, 0..bn, what)?;
        let n = self.nodes;
        let node_start = download(d, &self.node_start, 0..n + 1, what)?;
        let node_split = download(d, &self.node_split, 0..n, what)?;
        let entries = node_start.last().copied().unwrap_or(0) as usize;
        let node_from = download(d, &self.node_from, 0..entries, what)?;
        let node_flow = download(d, &self.node_flow, 0..entries, what)?;
        let links = match &self.wells {
            Some(w) => {
                let rows = w.row_start.slice.len();
                let row_start = download(d, &w.row_start, 0..rows, what)?;
                let total = *row_start.last().unwrap_or(&0) as usize;
                Some((
                    download(d, &w.link_start, 0..c + 1, what)?,
                    download(d, &w.link_index, 0..total, what)?,
                    download(d, &w.link_flow, 0..total, what)?,
                    row_start,
                    download(d, &w.rows, 0..w.count, what)?,
                    download(d, &w.node_start, 0..n + 1, what)?,
                    download(d, &w.node_wells, 0..w.count, what)?,
                ))
            }
            None => None,
        };
        let slot_cell = self.slot_cells();
        let mut in_flows = vec![Vec::new(); c];
        let mut continuity = vec![0.0; c];
        for s in 0..c {
            let cell = slot_cell[s] as usize;
            continuity[cell] = residual[s].to_f64();
            let w = word[s];
            let into = &mut in_flows[cell];
            if w & NODE == 0 {
                for k in 0..FACES {
                    let other = nb[k * c + s];
                    if other >= BEAD {
                        continue;
                    }
                    let axis = if k < 3 { 2 - k } else { k - 3 };
                    let q = if k < 3 {
                        flow[axis * c + other as usize].to_f64()
                    } else {
                        -flow[axis * c + s].to_f64()
                    };
                    if q > 0.0 {
                        into.push((Upwind::Cell(slot_cell[other as usize]), q));
                    }
                }
                if let Some((start, index, q, ..)) = &links {
                    for e in start[s] as usize..start[s + 1] as usize {
                        into.push((Upwind::Cell(slot_cell[index[e] as usize]), q[e].to_f64()));
                    }
                }
                for k in 0..FACES {
                    let other = nb[k * c + s];
                    if other == NONE || other < BEAD {
                        continue;
                    }
                    let f = (other & !BEAD) as usize;
                    let q = bound_flow[f].to_f64();
                    if q > 0.0 {
                        into.push((Upwind::Boundary(self.bound_of_host[f]), q));
                    }
                }
            } else {
                let node = (w & !(NODE | BALL)) as usize;
                for e in node_start[node] as usize..node_split[node] as usize {
                    let from = Upwind::Cell(slot_cell[node_from[e] as usize]);
                    into.push((from, node_flow[e].to_f64()));
                }
                if let (true, Some((_, index, q, row_start, rows, node_well_start, node_wells))) =
                    (w & BALL != 0, &links)
                {
                    for &well in &node_wells
                        [node_well_start[node] as usize..node_well_start[node + 1] as usize]
                    {
                        let r = rows[well as usize];
                        let (first, end) = (r.first as usize, (r.first + r.count) as usize);
                        for e in row_start[first] as usize..row_start[end] as usize {
                            into.push((Upwind::Cell(slot_cell[index[e] as usize]), q[e].to_f64()));
                        }
                    }
                }
                for e in node_split[node] as usize..node_start[node + 1] as usize {
                    into.push((Upwind::Boundary(node_from[e]), node_flow[e].to_f64()));
                }
            }
        }
        let mut offsets: Vec<usize> = self.wavefronts.iter().map(|w| w.start as usize).collect();
        offsets.push(c);
        Ok(FlowsView {
            cells: slot_cell,
            offsets,
            in_flows,
            continuity,
        })
    }
}
