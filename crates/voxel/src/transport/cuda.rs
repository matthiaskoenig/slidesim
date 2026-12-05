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
//! The cells keep the plan's order. The faces are grouped by level, and within a level by kind
//! (the tissue faces along x, y and z, the edges, the well links), the boundary faces by level
//! ([`Layout`]); one launch computes the fluxes of a level's faces and boundary faces into a flux
//! array, then each cell of the level sums the fluxes of its faces through its compressed row,
//! the links in the order of the plan's row, each marked where the cell is the face's upwind cell.
//! No value is written by two threads, every sum runs in a fixed order and no atomic adds a float:
//! a run gives the same bits on every run of the same build on the same device.
//!
//! A base step has `2 (2^(max + 1) - 1)` events, the start and the end of each interval of each
//! level, of two and three launches; 2555 launches at the 8 levels above level 0 of set 10 at 1000
//! um, most of them over a few cells of the fine levels. They are captured once into a CUDA graph,
//! which each base step launches whole: the step lengths of the levels and the inflow
//! concentrations of the boundaries at each event, which change from one base step to the next,
//! are read from the device, written before each launch. The boundary faces' inflow and outflow
//! and the compensation's amount (per block of cells) stay on the device as compensated sums, read
//! when asked for.

use std::sync::{Arc, Mutex};

use cudarc::driver::{CudaFunction, CudaGraph, CudaStream, LaunchConfig, PushKernelArg, sys};

use rayon::prelude::*;

use super::cpu::capacities;
use super::plan::{FaceKind, TransportPlan};
use crate::VoxelError;
use crate::cuda::memory::{Buffer, TransportCounts, transport_bytes, transport_part};
use crate::cuda::{
    CudaDevice, DOT_BLOCKS, DOT_THREADS, Real, TRANSPORT_LONG_ROW, TRANSPORT_THREADS, cuda_error,
    linear,
};
use crate::perfusion::balance::Neumaier;

/// The source of the transport's kernels, compiled per precision.
const SOURCE: &str = include_str!("../../kernels/transport.cu");

/// The bit of a link that marks the face's upwind cell, whose flux leaves the cell
/// (`kernels/transport.cu`'s `SIGN`): a face's index in the flux array is below it.
const SIGN: u32 = 1 << 31;

/// The highest level a transport on a CUDA device takes: its base step's graph has
/// `2 (2^(max + 1) - 1)` events, some 260 000 at level 16.
pub const LEVELS_LIMIT: u8 = 16;

/// Launches the kernel `$f` on `$stream` with the launch configuration `$cfg` and the arguments
/// `$arg`.
macro_rules! launch {
    ($stream:expr, $f:expr, $cfg:expr, $($arg:expr),+ $(,)?) => {{
        let mut builder = $stream.launch_builder(&$f);
        $(builder.arg($arg);)+
        // SAFETY: the arguments match the kernel's parameters in number, type and order, and its
        // buffers hold every value it reads and writes: the counts passed are within the
        // layout's ranges, which index the buffers allocated from the same counts.
        unsafe { builder.launch($cfg) }
            .map(|_| ())
            .map_err(|e| cuda_error(concat!("the kernel ", stringify!($f)), e))
    }};
}

/// The arrays of a plan in the device's order: the faces grouped by level and kind, the boundary
/// faces by level, the cells by level and the rows of the cells over their links. A range of
/// each level is `start[l]..start[l + 1]`. Within a level the cells whose rows a thread sums come
/// first, then those of more than [`TRANSPORT_LONG_ROW`] links, a block each, each part ascending.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Layout {
    /// The highest level.
    pub(crate) max: u32,
    /// The plan's index of each face, by level, then kind, then the plan's order.
    pub(crate) faces: Vec<u32>,
    /// Where each level's faces start in `faces`, and their end.
    pub(crate) face_start: Vec<u32>,
    /// The plan's index of each boundary face, by level, then the plan's order.
    pub(crate) bounds: Vec<u32>,
    /// Where each level's boundary faces start in `bounds`, and their end.
    pub(crate) bound_start: Vec<u32>,
    /// The cells by level, each level's short rows, then its long rows.
    pub(crate) own: Vec<u32>,
    /// Where each level's cells start in `own`, and their end.
    pub(crate) own_start: Vec<u32>,
    /// Where each level's cells of long rows start in `own`.
    pub(crate) own_long: Vec<u32>,
    /// The row of each cell of `own` over `own_links`: its faces of its own level.
    pub(crate) own_offsets: Vec<u64>,
    /// The links of the cells to their faces of their own level, in the order of the plan's
    /// rows: a face's index in the flux array (the faces, then the boundary faces), with
    /// [`SIGN`] where the cell is its upwind cell.
    pub(crate) own_links: Vec<u32>,
    /// The cells with a face of the level above their own, by that level, each level's short
    /// rows, then its long rows: the cells whose registers a level's faces fill.
    pub(crate) below: Vec<u32>,
    /// Where the cells below each level start in `below`, and their end (none below level 0).
    pub(crate) below_start: Vec<u32>,
    /// Where the cells of long rows below each level start in `below`.
    pub(crate) below_long: Vec<u32>,
    /// The row of each cell of `below` over `fine_links`: its faces of the level above its own.
    pub(crate) fine_offsets: Vec<u64>,
    /// The links of the cells to their faces of the level above their own, as `own_links`.
    pub(crate) fine_links: Vec<u32>,
    /// Where each level's blocks start among the sums of the compensation's amount, and their
    /// end: a block per [`TRANSPORT_THREADS`] cells of short rows, then one per cell of a long
    /// row.
    pub(crate) block_start: Vec<u32>,
}

/// The indices of `keys` ordered by their keys, each below `buckets`, those of a key in their
/// order (a counting sort), and where each key's indices start, and their end.
fn by_key(keys: &[u8], buckets: usize) -> (Vec<u32>, Vec<u32>) {
    let mut start = vec![0u32; buckets + 1];
    for &key in keys {
        start[usize::from(key) + 1] += 1;
    }
    for k in 0..buckets {
        start[k + 1] += start[k];
    }
    let mut next = start.clone();
    let mut order = vec![0u32; keys.len()];
    for (i, &key) in keys.iter().enumerate() {
        let at = &mut next[usize::from(key)];
        order[*at as usize] = i as u32;
        *at += 1;
    }
    (order, start)
}

/// The cells of the chunks the rows are built in, on the threads of the rayon pool.
const ROW_CHUNK: usize = 1 << 16;

/// The rows of `cells` over their links, `row(c, links)` pushing the links of cell `c`: the
/// offsets of each row and the links, built by chunks of cells on the threads of the rayon pool
/// and joined in their order.
fn rows(cells: &[u32], row: impl Fn(usize, &mut Vec<u32>) + Sync) -> (Vec<u64>, Vec<u32>) {
    let parts: Vec<(Vec<u64>, Vec<u32>)> = (cells.par_chunks(ROW_CHUNK))
        .map(|chunk| {
            let (mut ends, mut links) = (Vec::with_capacity(chunk.len()), Vec::new());
            for &c in chunk {
                row(c as usize, &mut links);
                ends.push(links.len() as u64);
            }
            (ends, links)
        })
        .collect();
    let total = parts.iter().map(|(_, links)| links.len()).sum();
    let (mut offsets, mut links) = (
        Vec::with_capacity(cells.len() + 1),
        Vec::with_capacity(total),
    );
    offsets.push(0u64);
    for (ends, part) in parts {
        let base = links.len() as u64;
        offsets.extend(ends.into_iter().map(|end| base + end));
        links.extend(part);
    }
    (offsets, links)
}

impl Layout {
    /// The layout of `plan` with its levels, its orders by counting sorts and its rows built on
    /// the threads of the rayon pool, the same whatever their number.
    ///
    /// Errors: [`VoxelError::Capacity`] for more faces and boundary faces than a link holds
    /// (2^31).
    pub(crate) fn new(plan: &TransportPlan) -> Result<Layout, VoxelError> {
        let levels = &plan.levels;
        let max = usize::from(levels.max);
        let n_faces = plan.faces.len();
        let all = n_faces + plan.boundary_faces.len();
        if all as u64 >= u64::from(SIGN) {
            return Err(VoxelError::Capacity {
                what: "transport faces on a CUDA device",
                count: all as u64,
                limit: u64::from(SIGN),
                within: "a link holds (a 31-bit index and the sign bit)",
            });
        }
        // The faces by level, then kind; the boundary faces by level.
        let keys: Vec<u8> = (plan.faces.par_iter().enumerate())
            .map(|(f, face)| levels.face[f] * FaceKind::COUNT as u8 + face.kind as u8)
            .collect();
        let (faces, kind_start) = by_key(&keys, (max + 1) * FaceKind::COUNT);
        let face_start: Vec<u32> = (0..=max + 1)
            .map(|l| kind_start[l * FaceKind::COUNT])
            .collect();
        let (bounds, bound_start) = by_key(&levels.face[n_faces..], max + 1);
        // The index of each face of the plan (then each boundary face) in the flux array.
        let mut at = vec![0u32; all];
        for (i, &f) in faces.iter().enumerate() {
            at[f as usize] = i as u32;
        }
        for (i, &b) in bounds.iter().enumerate() {
            at[n_faces + b as usize] = (n_faces + i) as u32;
        }
        // The number of links of each cell of its own level and of the level above.
        let lengths: Vec<[usize; 2]> = (0..plan.cells())
            .into_par_iter()
            .map(|c| {
                let l = levels.cell[c];
                let links = &plan.links[plan.offsets[c]..plan.offsets[c + 1]];
                let fine = (links.iter())
                    .filter(|&&f| levels.face[f as usize] > l)
                    .count();
                [links.len() - fine, fine]
            })
            .collect();
        let long = |c: usize, k: usize| u8::from(lengths[c][k] > TRANSPORT_LONG_ROW);
        // The cells by level, then short rows before long ones; the cells with faces of the level
        // above theirs alike, by that level (none above the highest level).
        let keys: Vec<u8> = (0..plan.cells())
            .map(|c| 2 * levels.cell[c] + long(c, 0))
            .collect();
        let (own, own_ranges) = by_key(&keys, 2 * (max + 1));
        let below_cells: Vec<u32> = (0..plan.cells() as u32)
            .filter(|&c| lengths[c as usize][1] > 0)
            .collect();
        let keys: Vec<u8> = (below_cells.iter())
            .map(|&c| 2 * (levels.cell[c as usize] + 1) + long(c as usize, 1))
            .collect();
        let (order, below_ranges) = by_key(&keys, 2 * (max + 1));
        let below: Vec<u32> = order.iter().map(|&i| below_cells[i as usize]).collect();
        let even = |ranges: &[u32]| (0..=max + 1).map(|l| ranges[2 * l]).collect::<Vec<u32>>();
        let odd = |ranges: &[u32]| (0..=max).map(|l| ranges[2 * l + 1]).collect::<Vec<u32>>();
        let (own_start, own_long) = (even(&own_ranges), odd(&own_ranges));
        let (below_start, below_long) = (even(&below_ranges), odd(&below_ranges));
        // The links of cell `c` to its faces of level `l`, in the order of its row.
        let row = |c: usize, l: u8, links: &mut Vec<u32>| {
            for &f in &plan.links[plan.offsets[c]..plan.offsets[c + 1]] {
                let f = f as usize;
                if levels.face[f] != l {
                    continue;
                }
                let upwind = f < n_faces && plan.faces[f].up as usize == c;
                links.push(at[f] | if upwind { SIGN } else { 0 });
            }
        };
        let (own_offsets, own_links) = rows(&own, |c, links| row(c, levels.cell[c], links));
        let (fine_offsets, fine_links) = rows(&below, |c, links| row(c, levels.cell[c] + 1, links));
        // Each link is of the cell's level or of the level above (the levels of neighbours
        // differ by at most one).
        debug_assert_eq!(own_links.len() + fine_links.len(), plan.links.len());
        let mut block_start = vec![0u32; max + 2];
        for l in 0..=max {
            let (short, long) = (own_long[l] - own_start[l], own_start[l + 1] - own_long[l]);
            block_start[l + 1] = block_start[l] + short.div_ceil(TRANSPORT_THREADS) + long;
        }
        Ok(Layout {
            max: max as u32,
            faces,
            face_start,
            bounds,
            bound_start,
            own,
            own_start,
            own_long,
            own_offsets,
            own_links,
            below,
            below_start,
            below_long,
            fine_offsets,
            fine_links,
            block_start,
        })
    }

    /// The number of values of level `l` in the ranges `start`.
    fn count(start: &[u32], l: usize) -> u32 {
        start[l + 1] - start[l]
    }
}

/// The launch of a kernel over the cells of a level, `own_short` of short rows and `own_long` of
/// long rows, and the cells below it, `below_short` and `below_long`: a block per
/// [`TRANSPORT_THREADS`] short rows and a block per long row (`kernels/transport.cu`'s `item_of`);
/// `None` for no cell.
fn cells(own_short: u32, own_long: u32, below_short: u32, below_long: u32) -> Option<LaunchConfig> {
    let blocks = own_short.div_ceil(TRANSPORT_THREADS)
        + own_long
        + below_short.div_ceil(TRANSPORT_THREADS)
        + below_long;
    (blocks > 0).then_some(LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (TRANSPORT_THREADS, 1, 1),
        shared_mem_bytes: 0,
    })
}

/// An event of a base step: the start or the end of an interval of a level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Event {
    /// Whether it is the interval's end.
    end: bool,
    /// The level.
    level: u32,
    /// The substep of the finest level the event is at.
    s: u64,
}

/// The events of a base step of `max` levels above level 0 in the order of the CPU's step: at
/// each substep boundary `s`, the ends of the levels whose interval ends there from the finest
/// down, then the starts of those whose interval starts there from the coarsest up.
fn events(max: u32) -> Vec<Event> {
    let last = 1u64 << max;
    let mut events = Vec::new();
    for s in 0..=last {
        let lowest = max - s.trailing_zeros().min(max);
        if s > 0 {
            events.extend((lowest..=max).rev().map(|level| Event {
                end: true,
                level,
                s,
            }));
        }
        if s < last {
            events.extend((lowest..=max).map(|level| Event {
                end: false,
                level,
                s,
            }));
        }
    }
    events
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
    /// The amount's first pass.
    amount_partial: CudaFunction,
    /// The amount's second pass.
    amount_final: CudaFunction,
}

/// The CUDA graph of a base step.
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

/// A transport on a CUDA device in the precision of `R`.
pub(crate) struct Gpu<R: Real> {
    /// The device.
    device: CudaDevice,
    /// The kernels.
    k: Kernels,
    /// The highest level.
    max: u32,
    /// The number of cells.
    cells: usize,
    /// The plan's index of each boundary face in the device's order ([`Layout::bounds`]).
    bounds: Vec<u32>,
    /// The number of blocks whose compensation's amounts are summed apart.
    blocks: usize,
    /// The number of tissue cells, the first cells.
    tissue_cells: usize,
    /// The number of faces, where the boundary faces' fluxes start in `flux`.
    n_faces: u32,
    /// The events of a base step, in order.
    events: Vec<Event>,
    /// The number of boundaries, the inflow concentrations of each event.
    boundaries: u32,
    /// Whether each level has boundary faces, which read the inflow concentrations.
    bounded: Vec<bool>,
    /// The inflow concentration of each boundary at each event, on the host.
    outside_host: Vec<R>,
    /// The concentration of each cell in mM.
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
    /// The storage of each cell in um^3.
    storage: Buffer<R>,
    /// The continuity residual of each cell in um^3/s, of the flows in `REAL`, in double.
    residual: Buffer<f64>,
    /// `K / S` of each cell over its faces of its own level, in 1/s.
    own_rate: Buffer<R>,
    /// `K / S` of each cell over its faces of the level above, in 1/s.
    fine_rate: Buffer<R>,
    /// The level of each cell.
    level: Buffer<u8>,
    /// [`Layout::own`].
    own: Buffer<u32>,
    /// [`Layout::own_offsets`].
    own_offsets: Buffer<u64>,
    /// [`Layout::below`].
    below: Buffer<u32>,
    /// [`Layout::fine_offsets`].
    fine_offsets: Buffer<u64>,
    /// [`Layout::own_links`].
    own_links: Buffer<u32>,
    /// [`Layout::fine_links`].
    fine_links: Buffer<u32>,
    /// The upwind cell of each face.
    up: Buffer<u32>,
    /// The downwind cell of each face.
    down: Buffer<u32>,
    /// The cell behind the upwind cell of each face, `u32::MAX` for none.
    far: Buffer<u32>,
    /// The flow of each face in um^3/s.
    flow: Buffer<R>,
    /// The diffusive conductance of each face in um^3/s.
    diffusive: Buffer<R>,
    /// The cell of each boundary face.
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
    /// The fluxes of the faces, then of the boundary faces.
    flux: Buffer<R>,
    /// The compensation's amount of each block of cells of each level, a compensated sum.
    continuity: Buffer<f64>,
    /// The step of each level in s.
    steps: Buffer<f64>,
    /// The inflow concentration of each boundary at each event.
    outside: Buffer<R>,
    /// The buffers of the amount's reduction.
    scratch: Mutex<Scratch>,
    /// The graph of a base step.
    graph: Option<Graph>,
}

impl<R: Real> std::fmt::Debug for Gpu<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gpu")
            .field("device", &self.device)
            .field("precision", &R::PRECISION)
            .field("cells", &self.cells)
            .field("faces", &self.n_faces)
            .field("levels", &(self.max + 1))
            .field("events", &self.events.len())
            .finish()
    }
}

/// The values `values` rounded to `R`.
fn rounded<R: Real>(values: impl Iterator<Item = f64>) -> Vec<R> {
    values.map(R::from_f64).collect()
}

impl<R: Real> Gpu<R> {
    /// The transport of `plan` on `device`, every cell at the plan's initial concentration, its
    /// base step captured into a graph.
    ///
    /// Errors: [`VoxelError::Capacity`] for more levels than [`LEVELS_LIMIT`] or more faces than
    /// a link holds; [`VoxelError::Memory`] where the transport does not fit the device's free
    /// memory ([`transport_bytes`]), checked before anything is allocated; [`VoxelError::Cuda`]
    /// where NVRTC or the driver fail.
    pub(crate) fn new(plan: &TransportPlan, device: &CudaDevice) -> Result<Gpu<R>, VoxelError> {
        if plan.levels.max > LEVELS_LIMIT {
            return Err(VoxelError::Capacity {
                what: "levels above level 0 of a transport on a CUDA device",
                count: u64::from(plan.levels.max),
                limit: u64::from(LEVELS_LIMIT),
                within: "it takes (its graph of a base step doubles with each level): lower \
                         levels_max or run on the CPU",
            });
        }
        let counts = TransportCounts::of(plan)?;
        device.ensure_fits(
            &transport_part(&plan.field),
            transport_bytes(&counts, R::PRECISION),
        )?;
        let layout = Layout::new(plan)?;
        // Without fused multiply-adds, each operation rounds as on the CPU.
        let module = device.module("transport", SOURCE, R::PRECISION, &["--fmad=false"])?;
        let k = Kernels {
            faces: module.function("faces")?,
            stage_cells: module.function("stage_cells")?,
            update_cells: module.function("update_cells")?,
            predict_cells: module.function("predict_cells")?,
            amount_partial: module.function("amount_partial")?,
            amount_final: module.function("amount_final")?,
        };
        let cells = plan.cells();
        let n_faces = plan.faces.len();
        // The continuity residual of the flows as the device holds them, summed in double in the
        // order of each cell's row as the plan's: in double the plan's, in single that of the
        // rounded flows, so a constant field stays constant to the sums' rounding.
        let round = |q: f64| R::from_f64(q).to_f64();
        let residual: Vec<f64> = (0..cells)
            .into_par_iter()
            .map(|c| {
                let mut inflow = 0.0;
                for &f in &plan.links[plan.offsets[c]..plan.offsets[c + 1]] {
                    let f = f as usize;
                    inflow += if f < n_faces {
                        let face = &plan.faces[f];
                        if face.down as usize == c {
                            round(face.flow)
                        } else {
                            -round(face.flow)
                        }
                    } else {
                        round(plan.boundary_faces[f - n_faces].flow)
                    };
                }
                -inflow
            })
            .collect();
        let (own_rate, fine_rate) = capacities(plan);
        let real =
            |values: &[f64]| Buffer::from_host(device, &rounded::<R>(values.iter().copied()));
        let initial = vec![R::from_f64(plan.initial); cells];
        let infinite = vec![R::from_f64(f64::INFINITY); cells];
        let faces = |of: fn(&super::plan::Face) -> u32| -> Vec<u32> {
            (layout.faces.par_iter())
                .map(|&f| of(&plan.faces[f as usize]))
                .collect()
        };
        let face_values = |of: fn(&super::plan::Face) -> f64| -> Vec<R> {
            (layout.faces.par_iter())
                .map(|&f| R::from_f64(of(&plan.faces[f as usize])))
                .collect()
        };
        let bound = |b: u32| &plan.boundary_faces[b as usize];
        let bound_u32 = |of: fn(&super::plan::BoundaryFace) -> u32| -> Vec<u32> {
            layout.bounds.iter().map(|&b| of(bound(b))).collect()
        };
        let bound_values = |of: fn(&super::plan::BoundaryFace) -> f64| -> Vec<R> {
            rounded(layout.bounds.iter().map(|&b| of(bound(b))))
        };
        let n_bound = plan.boundary_faces.len();
        let events = events(layout.max);
        let boundaries = plan.boundaries.len();
        let bounded = (0..=layout.max as usize)
            .map(|l| Layout::count(&layout.bound_start, l) > 0)
            .collect();
        let mut gpu = Gpu {
            device: device.clone(),
            k,
            tissue_cells: plan.tissue_cells,
            n_faces: n_faces as u32,
            boundaries: boundaries as u32,
            bounded,
            outside_host: vec![R::from_f64(0.0); events.len() * boundaries],
            u: Buffer::from_host(device, &initial)?,
            stage: Buffer::zeros(device, cells)?,
            register: Buffer::zeros(device, cells)?,
            predicted: Buffer::from_host(device, &initial)?,
            ceiling: Buffer::from_host(device, &infinite)?,
            storage: real(&plan.storage)?,
            residual: Buffer::from_host(device, &residual)?,
            own_rate: real(&own_rate)?,
            fine_rate: real(&fine_rate)?,
            level: Buffer::from_host(device, &plan.levels.cell)?,
            own: Buffer::from_host(device, &layout.own)?,
            own_offsets: Buffer::from_host(device, &layout.own_offsets)?,
            below: Buffer::from_host(device, &layout.below)?,
            fine_offsets: Buffer::from_host(device, &layout.fine_offsets)?,
            own_links: Buffer::from_host(device, &layout.own_links)?,
            fine_links: Buffer::from_host(device, &layout.fine_links)?,
            up: Buffer::from_host(device, &faces(|f| f.up))?,
            down: Buffer::from_host(device, &faces(|f| f.down))?,
            far: Buffer::from_host(device, &faces(|f| f.far))?,
            flow: Buffer::from_host(device, &face_values(|f| f.flow))?,
            diffusive: Buffer::from_host(device, &face_values(|f| f.diffusive))?,
            bound_cell: Buffer::from_host(device, &bound_u32(|b| b.cell))?,
            bound_of: Buffer::from_host(device, &bound_u32(|b| b.boundary))?,
            bound_flow: Buffer::from_host(device, &bound_values(|b| b.flow))?,
            bound_diffusive: Buffer::from_host(device, &bound_values(|b| b.diffusive))?,
            inflow: Buffer::zeros(device, 2 * n_bound)?,
            outflow: Buffer::zeros(device, 2 * n_bound)?,
            flux: Buffer::zeros(device, n_faces + n_bound)?,
            continuity: Buffer::zeros(
                device,
                2 * layout.block_start[layout.max as usize + 1] as usize,
            )?,
            steps: Buffer::zeros(device, layout.max as usize + 1)?,
            outside: Buffer::zeros(device, events.len() * boundaries)?,
            scratch: Mutex::new(Scratch {
                partial: Buffer::zeros(device, DOT_BLOCKS as usize)?,
                out: Buffer::zeros(device, 1)?,
            }),
            graph: None,
            max: layout.max,
            cells,
            bounds: layout.bounds.clone(),
            blocks: layout.block_start[layout.max as usize + 1] as usize,
            events,
        };
        // The transport holds all its buffers now: what the driver has left.
        device.synchronize()?;
        device.note_free_memory()?;
        // The layout's orders and rows are on the device now; the host keeps what it reads.
        gpu.capture(&layout)?;
        Ok(gpu)
    }

    /// Captures the launches of a base step of `layout` into its graph.
    ///
    /// Errors: [`VoxelError::Cuda`] where the driver fails.
    fn capture(&mut self, layout: &Layout) -> Result<(), VoxelError> {
        let stream = self.device.capture_stream()?;
        let mode = sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL;
        (stream.begin_capture(mode)).map_err(|e| cuda_error("the capture of a base step", e))?;
        let recorded = self.record(layout, &stream);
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
        Ok(())
    }

    /// Launches the kernels of a base step of `layout` on `stream`, event by event.
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch fails.
    fn record(&mut self, layout: &Layout, stream: &Arc<CudaStream>) -> Result<(), VoxelError> {
        let (max, n_faces, boundaries) = (layout.max, self.n_faces, self.boundaries);
        for (e, event) in self.events.clone().into_iter().enumerate() {
            let l = event.level as usize;
            let level = event.level;
            let s = event.s;
            let n_own = Layout::count(&layout.own_start, l);
            if n_own == 0 {
                // The level has no cell: no face and no cell below it either.
                continue;
            }
            let own0 = layout.own_start[l];
            let own_short = layout.own_long[l] - own0;
            let own_long = layout.own_start[l + 1] - layout.own_long[l];
            let below0 = layout.below_start[l];
            let below_short = layout.below_long[l] - below0;
            let below_long = layout.below_start[l + 1] - layout.below_long[l];
            let face0 = layout.face_start[l];
            let n_level_faces = Layout::count(&layout.face_start, l);
            let bound0 = layout.bound_start[l];
            let n_bound = Layout::count(&layout.bound_start, l);
            let event_index = e as u32;
            let end = u32::from(event.end);
            let faces = |stream: &Arc<CudaStream>, gpu: &mut Self| -> Result<(), VoxelError> {
                let all = n_level_faces as usize + n_bound as usize;
                if all == 0 {
                    return Ok(());
                }
                let cfg = linear(all, TRANSPORT_THREADS);
                launch!(
                    stream,
                    gpu.k.faces,
                    cfg,
                    &n_level_faces,
                    &face0,
                    &n_bound,
                    &bound0,
                    &n_faces,
                    &level,
                    &s,
                    &end,
                    &max,
                    &event_index,
                    &boundaries,
                    &gpu.steps.slice,
                    &gpu.outside.slice,
                    &gpu.level.slice,
                    &gpu.u.slice,
                    &gpu.stage.slice,
                    &gpu.predicted.slice,
                    &gpu.ceiling.slice,
                    &gpu.up.slice,
                    &gpu.down.slice,
                    &gpu.far.slice,
                    &gpu.flow.slice,
                    &gpu.diffusive.slice,
                    &gpu.bound_cell.slice,
                    &gpu.bound_of.slice,
                    &gpu.bound_flow.slice,
                    &gpu.bound_diffusive.slice,
                    &mut gpu.flux.slice,
                    &mut gpu.inflow.slice,
                    &mut gpu.outflow.slice,
                )
            };
            if !event.end {
                // The first stage's fluxes, then the predictions: of the level's cells below the
                // finest level, and the share of the level's faces of the cells below it where
                // their interval starts here too.
                faces(stream, self)?;
                let predicts = level < max;
                let (own_short, own_long) = if predicts {
                    (own_short, own_long)
                } else {
                    (0, 0)
                };
                let starts = level > 0 && s.is_multiple_of(1u64 << (max - level + 1));
                let (below_short, below_long) = if starts {
                    (below_short, below_long)
                } else {
                    (0, 0)
                };
                if let Some(cfg) = cells(own_short, own_long, below_short, below_long) {
                    let gpu = &mut *self;
                    launch!(
                        stream,
                        gpu.k.predict_cells,
                        cfg,
                        &own_short,
                        &own_long,
                        &own0,
                        &below_short,
                        &below_long,
                        &below0,
                        &level,
                        &gpu.steps.slice,
                        &gpu.own.slice,
                        &gpu.own_offsets.slice,
                        &gpu.own_links.slice,
                        &gpu.below.slice,
                        &gpu.fine_offsets.slice,
                        &gpu.fine_links.slice,
                        &gpu.flux.slice,
                        &gpu.u.slice,
                        &gpu.storage.slice,
                        &gpu.residual.slice,
                        &gpu.own_rate.slice,
                        &gpu.fine_rate.slice,
                        &mut gpu.predicted.slice,
                        &mut gpu.ceiling.slice,
                    )?;
                }
                continue;
            }
            // The end: the first stage, the mean fluxes, the new concentrations and registers.
            let gpu = &mut *self;
            let block0 = layout.block_start[l];
            let cfg = cells(own_short, own_long, 0, 0).expect("the level has cells");
            launch!(
                stream,
                gpu.k.stage_cells,
                cfg,
                &own_short,
                &own_long,
                &own0,
                &level,
                &block0,
                &gpu.steps.slice,
                &gpu.own.slice,
                &gpu.own_offsets.slice,
                &gpu.own_links.slice,
                &gpu.flux.slice,
                &gpu.u.slice,
                &gpu.register.slice,
                &gpu.storage.slice,
                &gpu.residual.slice,
                &mut gpu.stage.slice,
                &mut gpu.continuity.slice,
            )?;
            faces(stream, gpu)?;
            let cfg = cells(own_short, own_long, below_short, below_long);
            launch!(
                stream,
                gpu.k.update_cells,
                cfg.expect("the level has cells"),
                &own_short,
                &own_long,
                &own0,
                &below_short,
                &below_long,
                &below0,
                &level,
                &gpu.steps.slice,
                &gpu.own.slice,
                &gpu.own_offsets.slice,
                &gpu.own_links.slice,
                &gpu.below.slice,
                &gpu.fine_offsets.slice,
                &gpu.fine_links.slice,
                &gpu.flux.slice,
                &gpu.stage.slice,
                &gpu.storage.slice,
                &gpu.residual.slice,
                &mut gpu.u.slice,
                &mut gpu.register.slice,
            )?;
        }
        Ok(())
    }

    /// The download of `len` values of `buffer` into a vector.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    fn download<T: cudarc::driver::DeviceRepr + Default + Clone>(
        &self,
        buffer: &Buffer<T>,
        len: usize,
        what: &str,
    ) -> Result<Vec<T>, VoxelError> {
        let mut host = vec![T::default(); len];
        if len > 0 {
            (self
                .device
                .stream()
                .memcpy_dtoh(&buffer.slice.slice(0..len), &mut host))
            .map_err(|e| cuda_error(what, e))?;
        }
        self.device.synchronize()?;
        Ok(host)
    }

    /// The amount `sum_c S_c u_c` over the cells `range`, in double.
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
            &self.storage.slice,
            &self.u.slice,
            &self.register.slice,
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
        Ok(self.download(&scratch.out, 1, "an amount from the device")?[0])
    }
}

/// A transport on a CUDA device, whichever its precision.
pub(crate) trait DeviceTransport: std::fmt::Debug + Send + Sync {
    /// One base step from `t` by `h` s of `plan`, the plan the transport was built from.
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy or the graph's launch fails.
    fn step(&mut self, plan: &TransportPlan, t: f64, h: f64) -> Result<(), VoxelError>;

    /// The concentration of each cell in mM.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    fn state(&self) -> Result<Vec<f64>, VoxelError>;

    /// Sets the concentration of each cell to `values`, one per cell.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    fn set_state(&mut self, values: &[f64]) -> Result<(), VoxelError>;

    /// The amounts of the tissue's blood and of the lumen, in mM um^3.
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch or a copy fails.
    fn amounts(&self) -> Result<(f64, f64), VoxelError>;

    /// The amounts that entered and left through each boundary of `plan` and the compensation's
    /// amount, since time 0.
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy fails.
    fn totals(&self, plan: &TransportPlan) -> Result<(Vec<f64>, Vec<f64>, f64), VoxelError>;
}

impl<R: Real> DeviceTransport for Gpu<R> {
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
        let graph = (self.graph.as_ref())
            .ok_or_else(|| VoxelError::Cuda("a base step without its graph".into()))?;
        // SAFETY: the graph's kernels use only the transport's buffers, alive while it is; it
        // runs on the engine's stream after the copies above, in order.
        unsafe {
            cudarc::driver::result::graph::launch(
                graph.0.cu_graph_exec(),
                self.device.stream().cu_stream(),
            )
        }
        .map_err(|e| cuda_error("the graph of a base step", e))
    }

    fn state(&self) -> Result<Vec<f64>, VoxelError> {
        let u = self.download(&self.u, self.cells, "the concentrations from the device")?;
        Ok(u.into_iter().map(R::to_f64).collect())
    }

    fn set_state(&mut self, values: &[f64]) -> Result<(), VoxelError> {
        let values: Vec<R> = rounded(values.iter().copied());
        (self.device.stream().memcpy_htod(&values, &mut self.u.slice))
            .map_err(|e| cuda_error("the concentrations to the device", e))?;
        // No remainder of a rounding before them.
        self.register.zero()?;
        self.device.synchronize()
    }

    fn amounts(&self) -> Result<(f64, f64), VoxelError> {
        let blood = self.amount(0..self.tissue_cells)?;
        let lumen = self.amount(self.tissue_cells..self.cells)?;
        Ok((blood, lumen))
    }

    fn totals(&self, plan: &TransportPlan) -> Result<(Vec<f64>, Vec<f64>, f64), VoxelError> {
        let faces = self.bounds.len();
        let what = "the boundary's amounts from the device";
        let inflow_sums = self.download(&self.inflow, 2 * faces, what)?;
        let outflow_sums = self.download(&self.outflow, 2 * faces, what)?;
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
            2 * self.blocks,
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
    use super::super::levels::{Levels, groups};
    use super::*;
    use crate::transport::plan::tests::plan;

    /// The net flux into each cell of `group` over its links with the `fluxes` of the group's
    /// faces and boundary faces, as the CPU sums it.
    fn group_nets(group: &super::super::levels::Group, fluxes: &[f64]) -> Vec<f64> {
        (0..group.cells.len())
            .map(|c| {
                let mut net = 0.0;
                for &f in &group.links[group.offsets[c]..group.offsets[c + 1]] {
                    let f = f as usize;
                    let q = fluxes[f];
                    net += if f >= group.faces.len() || group.faces[f].down as usize == c {
                        q
                    } else {
                        -q
                    };
                }
                net
            })
            .collect()
    }

    /// The net flux into a cell over `links[a..b]` with the fluxes `flux` in the device's
    /// order, as the kernels sum it.
    fn device_net(links: &[u32], a: u64, b: u64, flux: &[f64]) -> f64 {
        let mut net = 0.0;
        for &link in &links[a as usize..b as usize] {
            let q = flux[(link & !SIGN) as usize];
            net += if link & SIGN != 0 { -q } else { q };
        }
        net
    }

    #[test]
    fn the_rows_of_the_device_sum_each_cells_faces_as_the_cpus_groups() {
        // The small plan at 1.8 s: levels 0 to 3. A flux per face of the plan (then per
        // boundary face), distinct powers of two so each sum shows its terms.
        let plan = plan(1.0, 1000.0).with_dt(1.8).unwrap();
        let levels = plan.levels.clone();
        assert_eq!(levels, Levels::new(&plan, 1.8, 0.45, 24).unwrap());
        let layout = Layout::new(&plan).unwrap();
        // The memory estimate counts the blocks of the layout's first stage.
        let blocks = TransportCounts::of(&plan).unwrap().blocks;
        assert_eq!(
            u64::from(layout.block_start[layout.max as usize + 1]),
            blocks
        );
        let n_faces = plan.faces.len();
        let all = n_faces + plan.boundary_faces.len();
        let plan_flux: Vec<f64> = (0..all).map(|f| 2f64.powi(f as i32)).collect();
        // The device's flux array: the faces by level and kind, then the boundary faces.
        let mut flux = vec![0.0; all];
        for (i, &f) in layout.faces.iter().enumerate() {
            flux[i] = plan_flux[f as usize];
        }
        for (i, &b) in layout.bounds.iter().enumerate() {
            flux[n_faces + i] = plan_flux[n_faces + b as usize];
        }
        // Each level's faces and boundary faces are those of its group, in the plan's order.
        for (l, group) in groups(&plan, &levels).iter().enumerate() {
            let range = |start: &[u32]| start[l] as usize..start[l + 1] as usize;
            let faces = &layout.faces[range(&layout.face_start)];
            assert!(faces.iter().all(|&f| levels.face[f as usize] as usize == l));
            assert_eq!(faces.len(), group.faces.len());
            let bounds = &layout.bounds[range(&layout.bound_start)];
            assert_eq!(bounds, group.boundary_index);
            // The group's fluxes: its faces' in the plan's order, then its boundary faces'.
            let mut of_group: Vec<u32> = faces.to_vec();
            of_group.sort_unstable();
            let mut fluxes: Vec<f64> = of_group.iter().map(|&f| plan_flux[f as usize]).collect();
            fluxes.extend(bounds.iter().map(|&b| plan_flux[n_faces + b as usize]));
            let nets = group_nets(group, &fluxes);
            // The cells of the level: their own rows.
            let own = &layout.own[range(&layout.own_start)];
            for (o, &c) in own.iter().enumerate() {
                let o = layout.own_start[l] as usize + o;
                let i = group.cells.binary_search(&c).unwrap();
                assert!(group.own[i]);
                let net = device_net(
                    &layout.own_links,
                    layout.own_offsets[o],
                    layout.own_offsets[o + 1],
                    &flux,
                );
                assert_eq!(net, nets[i], "level {l}, cell {c}");
            }
            // The cells below the level: their fine rows.
            let below = &layout.below[range(&layout.below_start)];
            for (j, &c) in below.iter().enumerate() {
                let j = layout.below_start[l] as usize + j;
                assert_eq!(usize::from(levels.cell[c as usize]) + 1, l);
                let i = group.cells.binary_search(&c).unwrap();
                assert!(!group.own[i]);
                let net = device_net(
                    &layout.fine_links,
                    layout.fine_offsets[j],
                    layout.fine_offsets[j + 1],
                    &flux,
                );
                assert_eq!(net, nets[i], "level {l}, cell {c} below");
            }
            // Every other cell of the group has no face of the level.
            for (i, &c) in group.cells.iter().enumerate() {
                if !group.own[i] && !below.contains(&c) {
                    assert_eq!(nets[i], 0.0, "level {l}, cell {c}");
                }
            }
        }
        assert_eq!(
            layout.own_links.len() + layout.fine_links.len(),
            plan.links.len()
        );
        assert_eq!(layout.block_start, [0, 1, 2, 3, 4]);
    }

    #[test]
    fn the_faces_of_a_level_are_grouped_by_kind() {
        // At 1.8 s: level 0 holds the tissue faces 0-1 and 1-2, level 1 the tissue faces 2-3 and
        // 3-4, level 2 the root's edge and then the two wells, level 3 the edges at the
        // bifurcation.
        let plan = plan(1.0, 1000.0).with_dt(1.8).unwrap();
        let layout = Layout::new(&plan).unwrap();
        let kinds: Vec<_> = (layout.faces.iter())
            .map(|&f| (plan.levels.face[f as usize], plan.faces[f as usize].kind))
            .collect();
        let mut sorted = kinds.clone();
        sorted.sort();
        assert_eq!(kinds, sorted);
        assert_eq!(layout.face_start, [0, 2, 4, 7, 10]);
    }

    #[test]
    fn a_base_step_has_the_events_of_the_cpus_step() {
        let short = |e: &Event| (e.end, e.level, e.s);
        assert_eq!(
            events(0).iter().map(short).collect::<Vec<_>>(),
            [(false, 0, 0), (true, 0, 1)]
        );
        assert_eq!(
            events(1).iter().map(short).collect::<Vec<_>>(),
            [
                (false, 0, 0),
                (false, 1, 0),
                (true, 1, 1),
                (false, 1, 1),
                (true, 1, 2),
                (true, 0, 2)
            ]
        );
        for max in 0..6 {
            assert_eq!(events(max).len(), 2 * ((1 << (max + 1)) - 1));
        }
    }
}
