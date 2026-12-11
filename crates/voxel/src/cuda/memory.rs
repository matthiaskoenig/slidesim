//! The device memory of the engine's solves: what a solve needs, computed from the grid's dims
//! and counts before anything is allocated, and the buffers that count what they hold.
//!
//! The perfusion solve keeps on the device, per voxel of the grid:
//!
//! - the conjugate gradient's iterate and residual in double, 16 bytes, and its search direction
//!   in the precision's `REAL`, 4 bytes in single and 8 in double;
//! - a vector of two values of `REAL`, which the operator's product `A p` in double shares with
//!   the V-cycle's finest right-hand side and iterate in `REAL`, the preconditioned residual: no
//!   step of the solve needs both at once; 8 bytes in single, 16 in double;
//! - the operator's three faces in double, the problem's, 24 bytes: the outer conjugate
//!   gradient's matrix-vector product is that of the double precision problem, for it to reach
//!   the tolerance (1e-10) in single precision too. No diagonal: each kernel recomputes a voxel's
//!   from its faces, its held tag and its wells' links, with the CPU's bits; but in single
//!   precision with wells the multigrid reads it from a vector in `REAL`, 4 bytes, where the
//!   budget has room for it (`keeps_diagonal`), as walking each voxel's links at every sweep
//!   cost the solve more than any other step;
//! - with held voxels their tags, a byte per voxel; the right-hand side is 0 but at the free voxels
//!   beside the held faces, which alone hold it (with an index and a pressure gathered for the
//!   imbalance each, 20 bytes); with a volume source (the bile's secretion, or the blood's loss
//!   of it, [`crate::perfusion::VolumeSource`]) the whole right-hand side in double, 8 bytes per
//!   voxel;
//! - each coarser level ([`level_dims`], no padding) its iterate, right-hand side, diagonal and
//!   three faces in `REAL`, 24 or 48 bytes per cell, the coarse levels together about 1/7 of the
//!   grid's cells, in one buffer.
//!
//! So about 55.6 bytes per voxel in single and 71 in double; with wells the voxels' tissue
//! fractions (their samples in the lumen, a byte per voxel, [`crate::Fractions`]), the wells'
//! balls, rows, surface sample counts and bins ([`crate::Wells`]), the diagonal where it is kept,
//! and the compact table of the voxels' links (8 bytes per voxel and 4 per link,
//! [`compact_link_bytes`], [`crate::WellSizes::links`]) where the solve with it leaves a tenth of
//! the card free ([`table_fits`]), else the links are found walking the bins of the balls. Set 10
//! trees at 200 um (2.5e7 voxels, 8.2e5 links) takes 60.9 bytes per voxel in single precision
//! with the diagonal, and 68.6 measured with the table too; set 1000 trees at 100 um (2e8 voxels,
//! 6.7e8 links) 61.9 with the diagonal and 83.3 measured with the table; set 10 beads at 100 um
//! 56.5. In double precision set 10 trees at 200 um took 76.5 and set 1000 trees at 100 um 90.7
//! with the links' table of 32-bit starts, 4 bytes per voxel less than the 64-bit starts of today.
//! Measured on an RTX 4090 then, the solve's buffers peaked at 60.5, 61.8, 56.4, 76.1 and 90.7
//! bytes per voxel, each estimate within
//! 0.7 % above. Besides: the dot product's partial sums per brick and the magnitudes' sums per
//! block of voxels. The trees' nodes stay on the host.
//!
//! The transport, the implicit sweep ([`crate::transport`]), keeps on the device a slot per cell
//! (the voxels without one take none), in the order of its wavefronts. The flows, built once and
//! shared by the fields ([`flows_buffers`]), hold the slot's word and voxel, the signed flows of
//! its three faces towards `+x`, `+y`, `+z` and its continuity residual in `REAL`: 24 bytes per
//! cell in single; and the slot of each voxel, 4 bytes per voxel, the run's one map, through which
//! a cell finds its neighbours' slots. Each field's transport ([`transport_buffers`]) holds the
//! values at a step's start and at its end in `REAL` and in single precision the amount in fixed
//! point (a tissue cell's storage comes from its word, the tissue fraction): 16 bytes per cell in
//! single, 40 with the flows ([`sweep_bytes`]). A field that diffuses holds its implicit
//! diffusion's ([`diffusion_buffers`]): per voxel the conjugate gradient's residual and search
//! direction in `REAL` and a byte of its samples in the lumen, 9 bytes in single (the iterate takes
//! the values at the step's start, which the sweep is done with), and where its step takes the
//! V-cycle the preconditioned residual per voxel and the coarse levels ([`vcycle_buffers`]), about
//! 7.4 bytes more per voxel in single. With held voxels the records of the held links come on top,
//! 32 bytes per [`HELD_GROUP`] voxels. In the trees mode the wells' boxes and tasks come on top,
//! and what the sweep finds the well links with at each use: the voxels' pressures (8 bytes per
//! voxel), in double their samples in the lumen (a byte), the wells' arrays, and the links' compact
//! table by slot (8 bytes per slot and 4 per link, [`compact_link_bytes`],
//! [`FlowCounts::table_links`]) wherever the run with it leaves a tenth of the card free
//! ([`table_fits`]), else the bins of the balls to walk (their records, 32 bytes per entry of the
//! bins), the way [`BYTES_PER_VOXEL_MAX`] bounds. Besides: the nodes' storages, in-flows and slots,
//! the boundary faces, the blocks' sums and the CUDA graph of a step, a kernel per launch
//! ([`sweep_graph_bytes`]; with the trees apart the trees' wavefronts are launched up to 256 at
//! once, the tissue's one each). With the trees apart and the implicit diffusion under Jacobi,
//! measured on an RTX 4090 in single precision on 2026-12-11, set 1000 trees at 100 um held 81.7
//! bytes per voxel at the sweep's peak with the table and 60.2 walking the bins (its perfusion's
//! solve 83.3 and 61.8), set 10 trees at 200 um 70.1 and 61.5; with the explicit diffusion before
//! (12 bytes per cell of its conductances, which the implicit diffusion's 9 bytes per voxel under
//! Jacobi replace) 82.9 and 61.4, 72.0 and 63.4 at 46fd1adc (tag `measured/scale-pr2-trees`). The
//! run's output comes on top once, the one pyramid its flows hold ([`output_buffers`], 9.6 MB
//! whatever the grid): an image at an output time made a chunk of 256 blocks of 16^3 voxels at a
//! time into a staging buffer of two chunks, each chunk's level 0 as `float` gathered from the
//! values (or written by the image's kernel) and its levels up to
//! [`crate::partition::ALIGN_LEVELS`] made from it, copied to the host chunk by chunk as they are
//! made, no level 0 held whole; the coarser levels are made on the host; every field's image, every
//! cell state's and the observation's take it in turn. Measured on an RTX 4090 in single precision
//! with the explicit diffusion before, set 10 trees at 200 um held 63.43 bytes per voxel with the
//! output from the flows' build through ten steps and an output's levels between them (63.55 with a
//! volume source) at eaac8e73, 59.79 and 59.91 at b2835982, where level 0 held whole took 63.79 and
//! 63.91. The build of the flows ([`plan_build_bytes`]) peaks in the order of the cells with the
//! perfusion's pressures and conductances: 49.3 bytes per voxel estimated for set 10 trees at 200
//! um, 51.3 for set 10 beads at 100 um and 60.3 for set 1000 trees at 100 um at eaac8e73 (at
//! b2835982 48.9 measured for set 10, and 61.6 estimated for set 1000, of which the voxels of the
//! balls' links into their nodes 13.5).
//!
//! The cells of a cell model coupled to a field ([`crate::cells::Cells`]) keep per slot their
//! stored states and their step in `REAL`, and per fixed brick of the grid the partial sums of
//! their amounts ([`cells_buffers`]): 20 bytes per cell in single for four stored states, within
//! [`CELLS_BYTES_PER_VOXEL_MAX`], and with mapped parameters within the model's own budget
//! ([`cells_bytes_per_voxel_max`]). Measured on an RTX 4090 in single precision with the flows of
//! six neighbours per slot (before the voxels' map took their place, 16 bytes per cell less), the
//! gadoxetate model's cells add 18.9 bytes per voxel to the steps' peak of set 10 trees at 200 um,
//! and 20.0 with beads at 200 um and at 100 um, without an observation; the observation's arrays
//! 0.2 and 0.6 with the shipped cell studies at 100 um, which observe their regions and the MRI as
//! well. [`cells_bytes`] counts 1.1 % above the bytes the cells add.
//!
//! The observation of a run's regions, MRI and CT ([`crate::observe::Observation`]) keeps on the
//! device the lumen map of each phase, the blood's and the bile's (12 bytes per voxel with lumen of
//! the phase: its index, its share and its group; 12 per vessel piece at most), with held voxels a
//! bit per voxel, per field and group of its phase's lumen map its amount and volume, and per fixed
//! brick and region the partial sums of its quantities ([`observe_buffers`]), in three buffers; its
//! images take the run's pyramid. It makes them before the perfusion, the pool trimmed, and the
//! driver takes them in the pool's steps of 32 MiB ([`POOL_CHUNK`], [`observe_bytes`]) with a
//! granule for its program; its kernels take no local memory, the sums of a region and a part of
//! its quantities (a field's, the MRI's or the CT's, at most six) a launch each, so the driver
//! reserves none for them whatever the regions and the fields (none measured with 1 to 1000
//! regions, with three fields, and with three fields of the blood and one of the bile, in either
//! precision). With the cells its buffers stay within the cells' budget
//! ([`cells_bytes_per_voxel_max`]).
//!
//! The flows are built on the device from the perfusion's pressures and conductances
//! ([`device_perfusion_bytes`], 32 bytes per voxel), which it frees as it goes; its peak
//! ([`plan_build_bytes`]) is the highest of its phases: the order (the cells' sort keys and ids
//! in two buffers each), the faces and the rows. Before the perfusion is solved a run checks each
//! of its parts on the device in their order, each with the observation's arrays, which it holds
//! from before the perfusion ([`ensure_run_fits`]): the blood's solve ([`solve_bytes`]), the build
//! of the blood's flows, and the steps' arrays (the flows with their output, every field's
//! transport with the graph of a step at a depth from the grid's span, [`early_depth`], the
//! cells'). With the bile phase the bile's solve comes beside the blood's flows, built before it,
//! and the build of the bile's flows beside them too; the steps hold both phases' flows, each
//! with its own output's images. The check also chooses how the flows hold the well links. The
//! solves, the builds and each field's transport check their own need again before they allocate.
//!
//! The bile phase adds to the steps' peak the bile's flows (with its secretion) and their output,
//! its field's transport and the blood's sink: measured before the fixed-point sweep, when a
//! source took a `REAL` per cell,
//! on an RTX 4090 for set 10 trees at 400 um (3.1e6 voxels) over 5 s with a field in each phase,
//! 88.5 bytes per voxel in single and 122.8 in double (169.8 and 230.8 in all, 81.2 and 108.0
//! without the bile), the bytes of these buffers with the counts of the bile's flows to the byte.
//! The run's check ([`ensure_run_fits`]) needs 225.5 and 279.2 bytes per voxel for the run, its
//! steps the largest part: above their peak by the graphs of the two fields' steps at the early
//! depth (some 12 each, outside the buffers of the peak) and the pool's granules; its room for the
//! counts is that of the build within nine tasks and one in-flow. The build of the bile's flows
//! beside the blood's peaked at 125.6 and 162.3 bytes per voxel.

use std::sync::atomic::{AtomicUsize, Ordering};

use contracts::{Phase, Precision, VoxelWellLinks};
use cudarc::driver::{CudaSlice, DevicePtr, DeviceRepr, ValidAsZeroBits};

use super::scan::{SCAN_ITEMS, SCAN_THREADS};
use super::wells::wells_buffers;
use super::{CudaDevice, cuda_error, fits};
use crate::cells::CellModel;
use crate::multigrid::level_dims;
use crate::perfusion::balance::HeldFaces;
use crate::reduce;
use crate::transport::PlanSizes;
use crate::transport::device_plan::BALL_TASK_BYTES;
use crate::{PerfusionProblem, VoxelError, WellSizes};

/// The part of a run a perfusion solve is, as [`VoxelError::Memory`] names it with its phase
/// ([`solve_part`]).
pub const PERFUSION_PART: &str = "the perfusion solve";

/// The part of a run the perfusion solve of `phase` is, as [`VoxelError::Memory`] names it.
pub fn solve_part(phase: Phase) -> String {
    format!("{PERFUSION_PART} of the {}", phase.name())
}

/// The part of a run its output's images are ([`output_buffers`]), as [`VoxelError::Memory`]
/// names it.
pub const OUTPUT_PART: &str = "the images of the output";

/// The part of a run its observation is ([`observe_buffers`]), as [`VoxelError::Memory`] names
/// it.
pub const OBSERVE_PART: &str = "the observation of the regions, the MRI and the CT";

/// The part of a run the transport of the field `field` is, as [`VoxelError::Memory`] names it.
pub fn transport_part(field: &str) -> String {
    format!("the transport of field '{field}'")
}

/// The granularity a buffer is counted in: 2 MiB, the GPU's large page, by which the driver
/// rounds a large allocation. Counting each buffer so bounds what the driver takes from the free
/// memory for the solve: on an RTX 4090 (measured on 2026-12-05 through cudarc's CUDA 12.0 API,
/// the stream-ordered pool cudarc allocates from; the driver's version not recorded) it took
/// 2.58e9 bytes for the 2.57e9 of the buffers of a solve of 25 million voxels (estimate 2.65e9),
/// and 32 MiB ([`POOL_CHUNK`]) for the 18 to 21 MB of a solve of 200 000.
pub const GRANULE: u64 = 2 << 20;

/// The step by which the driver's stream-ordered pool grows, and so the least it takes from the
/// free memory for any buffer: 32 MiB. Measured on an RTX 4090 on 2026-12-07 (driver 580.173, which
/// runs CUDA 13.0, through cudarc's CUDA 12.0 API), a pool trimmed to nothing took the bytes of the
/// buffers allocated from it rounded up to a multiple of 32 MiB: 32 MiB for 1 B to 32 MiB, 64 for
/// 33 and for 63, 128 for 97.6, for two buffers of 60 and for three of 40, 160 for 129, 2080 for
/// 2049. A buffer spans the steps, so the pool rounds the sum of its buffers, not each; a part of a
/// run allocated beside others takes at most its own sum so rounded.
pub const POOL_CHUNK: u64 = 32 << 20;

/// The device memory the driver takes to load the observation's program, its code and constants:
/// one [`GRANULE`], measured 2 MiB on an RTX 4090 where it is the first program of the process
/// (none where an earlier program left room in the granule of the code).
pub const OBSERVE_PROGRAM_BYTES: u64 = GRANULE;

/// The bytes of each buffer of a perfusion solve of a grid of `dims` voxels whose wells' arrays
/// have the counts `wells` ([`crate::Wells::sizes`], its `links` 0 for a solve that finds the links
/// from the balls alone), with the held faces' free voxels `held` (those beside the held faces;
/// `None` without held voxels) and, with `source`, a volume source
/// ([`crate::perfusion::VolumeSource`]), in `precision`, in the order the solve allocates them, the
/// finest level's diagonal in `REAL` where the solve keeps it ([`keeps_diagonal`]); saturating at
/// `u64::MAX`.
pub(crate) fn perfusion_buffers(
    dims: [usize; 3],
    wells: &WellSizes,
    held: Option<usize>,
    source: bool,
    precision: Precision,
) -> Vec<u64> {
    let diagonal = keeps_diagonal(dims, wells, held, source, precision);
    perfusion_buffers_with(dims, wells, held, source, precision, diagonal)
}

/// [`perfusion_buffers`] with the finest level's diagonal in `REAL` where `diagonal`.
fn perfusion_buffers_with(
    dims: [usize; 3],
    wells: &WellSizes,
    held: Option<usize>,
    source: bool,
    precision: Precision,
    diagonal: bool,
) -> Vec<u64> {
    let real = real_bytes(precision);
    let levels = level_dims(dims);
    let cells = |d: [usize; 3]| (d.iter()).fold(1u64, |n, &a| n.saturating_mul(a as u64));
    let voxels = cells(levels[0]);
    // The conjugate gradient's iterate and residual in double, its search direction in `REAL`,
    // and the vector the operator's product in double shares with the finest level's
    // right-hand side and iterate in `REAL`: two values of `REAL` per voxel.
    let mut buffers = vec![
        voxels.saturating_mul(8),
        voxels.saturating_mul(8),
        voxels.saturating_mul(real),
        voxels.saturating_mul(2 * real),
    ];
    // The operator's faces in double.
    buffers.extend([voxels.saturating_mul(8); 3]);
    // The voxels' held tags.
    if held.is_some() {
        buffers.push(voxels);
    }
    // Every coarse level's iterate, right-hand side, diagonal and three faces in one buffer.
    let coarse = (levels[1..].iter()).fold(0u64, |n, &level| n.saturating_add(cells(level)));
    buffers.push(coarse.saturating_mul(6).max(1).saturating_mul(real));
    // The wells' balls, rows, sample counts and bins, the voxels' tissue fractions their links'
    // conductances follow from (their samples in the lumen, a byte each), and a value per well
    // each way.
    if wells.wells > 0 {
        buffers.extend(wells_buffers(wells));
        buffers.push(voxels);
        buffers.extend([wells.wells.saturating_mul(8); 2]);
    }
    // The finest level's diagonal, which the multigrid reads in place of the wells' links.
    if diagonal {
        buffers.push(voxels.saturating_mul(real));
    }
    // The compact table of the links (where the solve keeps it, `links` above 0): a 64-bit start
    // per voxel and the end, a well per link, and the totals of the scans of the starts' tiles.
    if wells.links > 0 {
        buffers.extend(compact_link_buffers(voxels, wells.links, true));
    }
    // The held faces' voxels: an index, the right-hand side and a pressure each.
    if let Some(m) = held.filter(|&m| m > 0) {
        let m = m as u64;
        buffers.extend([
            m.saturating_mul(4),
            m.saturating_mul(8),
            m.saturating_mul(8),
        ]);
    }
    // With a volume source the right-hand side is not 0 at its voxels: the whole of it in double.
    if source {
        buffers.push(voxels.saturating_mul(8));
    }
    // The dot product's sums per brick of the grid and result; the magnitudes' per block of
    // voxels and their two sums.
    let bricks = grid_bricks(dims).max(1);
    let blocks = voxels.div_ceil(crate::perfusion::BLOCK as u64).max(1);
    buffers.extend([bricks.saturating_mul(8), 8, blocks.saturating_mul(8), 16]);
    buffers
}

/// The device memory in bytes a perfusion solve of a grid of `dims` voxels needs in
/// `precision`, its wells' arrays of the counts `wells` ([`crate::Wells::sizes`],
/// [`WellSizes::default`] without wells), its held faces' free voxels `held` (those beside the
/// held faces, `None` without held voxels) and, with `source`, its volume source
/// ([`crate::perfusion::VolumeSource`]), as the driver's pool takes its buffers: each of a
/// [`GRANULE`] or more rounded up to it, the smaller ones together, their sum at least the pool's
/// step ([`POOL_CHUNK`]), saturating at `u64::MAX`. From the dims and the counts alone, so a grid
/// too large for the device is refused before any array of it exists on the device.
pub fn perfusion_bytes(
    dims: [usize; 3],
    wells: &WellSizes,
    held: Option<usize>,
    source: bool,
    precision: Precision,
) -> u64 {
    pool_bytes(&perfusion_buffers(dims, wells, held, source, precision))
}

/// Whether a perfusion solve of a grid of `dims` voxels with wells of the counts `with` (its
/// `links` aside), the held faces' free voxels `held` and the volume source `source` (as
/// [`perfusion_buffers`] takes them) in `precision` keeps the finest level's diagonal in `REAL`,
/// which the multigrid's kernels then read in place of each voxel's faces and wells' links
/// (`kernels/multigrid.cu`): in single precision with wells, where the solve with it and without
/// the links takes at most [`BYTES_PER_VOXEL_MAX`] bytes per voxel. Without wells a voxel's
/// diagonal is the sum of its faces, which the kernels read anyway; in double precision the
/// conjugate gradient's own vectors take more than the budget, which binds single precision alone.
/// The values are the same either way.
pub(crate) fn keeps_diagonal(
    dims: [usize; 3],
    with: &WellSizes,
    held: Option<usize>,
    source: bool,
    precision: Precision,
) -> bool {
    let without = WellSizes { links: 0, ..*with };
    let bytes = || {
        pool_bytes(&perfusion_buffers_with(
            dims, &without, held, source, precision, true,
        ))
    };
    with.wells > 0 && precision == Precision::Single && bytes() <= budget_bytes(dims)
}

/// The run's budget of device memory for a grid of `dims` voxels on one card in single
/// precision: [`BYTES_PER_VOXEL_MAX`] per voxel.
fn budget_bytes(dims: [usize; 3]) -> u64 {
    let voxels = (dims.iter()).fold(1u64, |n, &a| n.saturating_mul(a as u64));
    BYTES_PER_VOXEL_MAX.saturating_mul(voxels)
}

/// The bytes of a compact table of well links (`CompactLinks`) of `rows` rows (the voxels, or the
/// sweep's slots) with `links` links: a 64-bit start per row and the end, and a 32-bit entry per
/// link, saturating at `u64::MAX`. Set 10000 trees at 100 um (2e8 voxels, 6.7e9 links) takes
/// 28.4e9 bytes.
pub fn compact_link_bytes(rows: u64, links: u64) -> u64 {
    (rows.saturating_add(1).saturating_mul(8)).saturating_add(links.saturating_mul(4))
}

/// The bytes of each buffer of a compact table of well links of `rows` rows (the voxels, or the
/// sweep's slots) with `links` links, as its build allocates them: the starts and the entries;
/// with `scan` the totals of the scan of the starts' tiles too, which its build holds.
pub(crate) fn compact_link_buffers(rows: u64, links: u64, scan: bool) -> Vec<u64> {
    let mut buffers = vec![
        rows.saturating_add(1).saturating_mul(8),
        links.max(1).saturating_mul(4),
    ];
    if scan {
        buffers.extend(scan_bytes(rows.saturating_add(1), 8));
    }
    buffers
}

/// The held faces of `problem` as [`perfusion_bytes`] counts them: the free voxels beside the
/// held faces ([`HeldFaces`]), `None` without held voxels.
pub(crate) fn perfusion_held(problem: &PerfusionProblem) -> Option<usize> {
    (!problem.held_tag.is_empty()).then(|| HeldFaces::new(problem).voxels.len())
}

/// The device memory in bytes a graph of a transport takes per kernel, an upper bound with some
/// 18 % to spare: measured on an RTX 4090 (driver 580, CUDA 13) as the free memory the capture,
/// the instantiation and the upload of a graph took, 6912 bytes per kernel between graphs of
/// 2427 and 4854 kernels, and some 6.8 KB per kernel for a graph of 655000; the spare is for a
/// driver which takes more.
pub const GRAPH_NODE_BYTES: u64 = 8 << 10;

/// The most device memory a run may take per voxel of a card's slab in single precision, in
/// bytes, in every phase: the perfusion solve, the build of the flows, the sweep and the output.
pub const BYTES_PER_VOXEL_MAX: u64 = 64;

/// The counts of a transport's flows on the device beside its plan's sizes ([`PlanSizes`]), which
/// only its build knows, and how they come by the wells' links: room for every one before it
/// ([`FlowCounts::room`]), the counts its buffers hold after it
/// ([`crate::transport::DeviceFlows::counts`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlowCounts {
    /// The tasks of the nodes whose balls flow into them, per ball and well one per 32 rows of
    /// its box.
    pub tasks: u64,
    /// The nodes' in-flows: the edges and the roots whose flow runs into a node.
    pub in_flows: u64,
    /// Whether the sweep reads the well links from their compact table ([`compact_link_bytes`]);
    /// else it walks the balls' bins for them, with the same bits (the `trees` mode alone).
    pub table_links: bool,
    /// The tissue cells whose in-flows from their well links' nodes the sweep with the trees
    /// apart holds at once ([`summed_slots`]), [`SUMMED_BYTES`] each; 0 for the one chain and
    /// without wells.
    pub summed: u64,
    /// The most cells of a wavefront whose neighbours the launch before it stages
    /// ([`stage_words`]): the least of [`STAGE_CELLS`] and the largest wavefront's cells, before
    /// the build of the order the plan's ([`stage_stride`]).
    pub stage: u64,
}

/// The words of the flags of the well links of `cells` slots with the trees apart, two bits per
/// group of [`LINK_GROUP`] slots, 16 groups a word (a transport's on the device, `sweep.cu`'s
/// `link_flags_*`).
pub fn link_bit_words(cells: u64) -> u64 {
    cells.div_ceil(LINK_GROUP).div_ceil(16)
}

/// The bytes of the sums of a tissue cell's well links in with the trees apart: `q` and `q u'`
/// and in single the units they carry (`sweep.cu`'s `LinksIn`, two floats and an i64), two
/// doubles in double.
pub const SUMMED_BYTES: u64 = 16;

/// The slots of a group of the flags of the well links with the trees apart ([`link_bit_words`]).
pub const LINK_GROUP: u64 = 32;

/// The parts of the tissue's wavefronts, in their order, whose cells' in-flows from their well
/// links' nodes the sweep with the trees apart sums in a pass before each
/// (`sweep.cu`'s `links_before_*`), reading the well links from their compact table and walking
/// the bins: the sweep holds a part's sums at once, 16 bytes a cell. Reading the table, a 16th of
/// the tissue cells', a byte per tissue cell; walking the bins, the limit's way, a 256th, a 16th
/// of a byte. Before the trees' wavefronts were launched together, 256 parts kept the limit of 64
/// bytes per voxel on set 10 trees at 200 um with a volume source and the output's buffers (63.97
/// at e616af98, tag `measured/scale-t7`), where 128 did not (64.03 at 4c6c50da, tag
/// `measured/scale-t7-bile`), for 2.3 ms a step more than 128 parts on set 1000 trees at 100 um (a
/// pass's launch ends with its slowest warps); at eaac8e73 the same case holds 63.55 with 256 parts
/// and 63.61 with 128.
pub const SUMMED_PARTS: [u64; 2] = [16, 256];

/// The tissue cells whose sums the sweep with the trees apart holds at once ([`SUMMED_PARTS`])
/// with `tissue` tissue cells, the largest of the tissue's wavefronts `largest` cells, the well
/// links read from their compact table where `table`: a part holds whole wavefronts.
pub fn summed_slots(tissue: u64, largest: u64, table: bool) -> u64 {
    let parts = SUMMED_PARTS[usize::from(!table)];
    tissue.div_ceil(parts).max(largest)
}

impl FlowCounts {
    /// Room for every one of a plan of `sizes`, the well links read from their compact table
    /// wherever it holds them ([`can_table_well_links`]), as a run with room for the table holds
    /// them ([`table_fits`]): a 32nd of the boxes' rows and one per well of tasks, every edge and
    /// boundary as a node's in-flow.
    pub fn room(sizes: &PlanSizes) -> FlowCounts {
        FlowCounts::room_with(sizes, true)
    }

    /// [`FlowCounts::room`] with the well links read from their compact table where `table` and
    /// the table holds them ([`can_table_well_links`]), else found walking the bins.
    pub fn room_with(sizes: &PlanSizes, table: bool) -> FlowCounts {
        FlowCounts {
            tasks: ball_tasks(sizes),
            in_flows: node_entries(sizes.edges, sizes.boundaries),
            table_links: table && can_table_well_links(sizes),
            // A part of the tissue's cells: above its largest wavefront on the plans measured
            // (set 10 trees at 200 um walking the bins 92 252 cells, its largest wavefront fewer
            // than 32 768); the transport checks again with the flows' own count.
            summed: match sizes.wells.wells {
                0 => 0,
                _ => summed_slots(sizes.cells, 0, table && can_table_well_links(sizes)),
            },
            stage: stage_stride(sizes),
        }
    }
}

/// The voxels of a group of the held links' records of the flows (`sweep.cu`'s `HELD_GROUP`): a
/// record of 32 bytes holds the group's first held link and a byte per voxel of it, the
/// directions of its held links.
pub const HELD_GROUP: u64 = 28;

/// The bytes of a record of [`HELD_GROUP`] voxels' held links.
const HELD_RECORD_BYTES: u64 = 32;

/// The bytes of the records of the held links of a plan of `sizes` ([`HELD_GROUP`]).
fn held_records_bytes(sizes: &PlanSizes) -> u64 {
    (sizes.voxels.div_ceil(HELD_GROUP).max(1)).saturating_mul(HELD_RECORD_BYTES)
}

/// The bytes of the argument of the sweep's walk of the wells' balls on the device: nine
/// addresses, two squared distances in float and the wells' (`sweep.cu`'s `Walk`).
pub(crate) const WALK_BYTES: u64 = 10 * 8 + 72;

/// The bytes of a ball of an entry of the bins as the single precision walk reads it
/// (`wells.cuh`'s `WalkBall`).
pub(crate) const WALK_BALL_BYTES: u64 = 32;

/// The bytes of a well's ball as the single precision sweep reads it through the compact table of
/// the well links (`wells.cuh`'s `TableBall`).
pub(crate) const TABLE_BALL_BYTES: u64 = 32;

/// The bytes of the buffers of the wells of the flows of a plan of `sizes` in `precision`, with
/// which the sweep finds the well links at each use: from their compact table where `table`
/// ([`FlowCounts::table_links`]), else walking the balls' bins: the
/// wells' balls, rows, sample counts and bins ([`wells_buffers`]); with the table its starts and
/// entries (`compact_link_buffers`, 8 bytes per slot and 4 per link); per voxel in double its
/// samples in the lumen (a byte), which the nodes' tasks walk their rows with, and its pressure
/// (8 bytes: a double, or in single a pair of floats), per
/// well its node's pressure, in single its ball's `G / W` as a float; in single walking the bins
/// per entry of the bins its ball as the walk reads it ([`WALK_BALL_BYTES`]), with the table per
/// well its ball as the table's reader takes it ([`TABLE_BALL_BYTES`]), a value of the other;
/// the walk's argument.
fn well_link_buffers(sizes: &PlanSizes, table: bool, precision: Precision) -> Vec<u64> {
    let mut buffers = wells_buffers(&sizes.wells);
    if table {
        buffers.extend(compact_link_buffers(sizes.cells, sizes.well_links, false));
    }
    let wells = sizes.wells.wells.max(1);
    let single = precision == Precision::Single;
    let gw = if single { wells.saturating_mul(4) } else { 4 };
    let (bins, table_balls) = match (single, table) {
        (true, true) => (WALK_BALL_BYTES, wells.saturating_mul(TABLE_BALL_BYTES)),
        (true, false) => (
            (sizes.wells.binned.max(1)).saturating_mul(WALK_BALL_BYTES),
            TABLE_BALL_BYTES,
        ),
        (false, _) => (WALK_BALL_BYTES, TABLE_BALL_BYTES),
    };
    let lumen = if single { 1 } else { sizes.voxels.max(1) };
    buffers.extend([
        lumen,
        wells.saturating_mul(8),
        gw,
        bins,
        table_balls,
        sizes.voxels.max(1).saturating_mul(8),
        WALK_BYTES,
    ]);
    buffers
}

/// The bytes of each buffer of the flows of a transport on the device
/// ([`crate::transport::DeviceFlows`], shared by every field) of a plan of `sizes` with the
/// counts `counts` in `precision` (each at least one value), saturating at `u64::MAX`.
///
/// Per cell (a slot: the empty voxels have none) the continuity residual in `REAL`, its word, its
/// voxel and the signed flows of its three faces towards `+x`, `+y`, `+z` in `REAL`: 24 bytes per
/// cell in single, 36 in double; a cell's neighbours are the slots of its voxel's neighbours in the
/// grid. With a volume source ([`PlanSizes::source`]) its voxels' bits, a word per 64 voxels, from
/// which the sweep finds each cell's source. In the `trees` mode what the sweep finds the well
/// links with at each use (per voxel its pressure, a pair of floats in single, 8 bytes, and in
/// double a double and its samples in the lumen, 9 bytes; the wells' arrays, and their compact
/// table by slot or the bins' records, as [`FlowCounts::table_links`] says, `well_link_buffers`);
/// then per well its box's rows, the wells of each node, and per task of the nodes'
/// balls its description, 32 bytes. With held voxels per group of [`HELD_GROUP`] voxels a
/// record of the directions of their held links. Per node its storage (in single also as a float,
/// with the sum of its in-flows), its in-flows and its slot; per boundary face its cell,
/// boundary, flow and the harmonic mean of its voxels' tissue fractions; per brick of the grid its
/// first cell in the residuals (4 bytes); per voxel its slot (4 bytes), the run's one map, which
/// the fields' images and the cells read (the last buffer).
pub fn flows_buffers(sizes: &PlanSizes, counts: &FlowCounts, precision: Precision) -> Vec<u64> {
    let real = real_bytes(precision);
    let bytes = |n: u64, size: u64| n.max(1).saturating_mul(size);
    let s = sizes;
    let mut buffers = vec![bytes(s.cells, real)];
    if s.source {
        buffers.push(source_bits_bytes(s));
    }
    if s.wells.wells > 0 {
        buffers.extend(well_link_buffers(s, counts.table_links, precision));
    }
    buffers.extend([
        bytes(s.cells, 4),
        bytes(s.cells, 4),
        bytes(s.nodes, 8),
        bytes(s.cells.saturating_mul(3), real),
    ]);
    if precision == Precision::Single {
        // The nodes' storages and in-flows in float, the single precision sweep's.
        buffers.extend([bytes(s.nodes, 4), bytes(s.nodes, 4)]);
    }
    if s.wells.wells > 0 {
        buffers.extend([
            bytes(s.wells.wells, 4),
            bytes(s.nodes.saturating_add(1), 4),
            bytes(s.wells.wells, 4),
            bytes(counts.tasks, BALL_TASK_BYTES),
        ]);
    }
    if s.held > 0 {
        buffers.push(held_records_bytes(s));
    }
    let entries = counts.in_flows;
    buffers.extend([
        bytes(s.nodes.saturating_add(1), 4),
        bytes(s.nodes, 4),
        bytes(entries, 4),
        bytes(entries, real),
        bytes(s.boundary_faces, 4),
        bytes(s.boundary_faces, 4),
        bytes(s.boundary_faces, real),
        bytes(s.boundary_faces, 8),
        bytes(s.nodes, 4),
        grid_bricks(s.dims).saturating_add(1).saturating_mul(4),
        voxel_slots_bytes(s),
    ]);
    buffers
}

/// The bytes of the voxels' bits of the volume source of a plan of `sizes` on the device
/// ([`crate::transport::DeviceFlows`]): a word per 64 voxels.
fn source_bits_bytes(sizes: &PlanSizes) -> u64 {
    sizes.voxels.div_ceil(64).max(1).saturating_mul(8)
}

/// The bytes of the slot of each voxel of a plan of `sizes` on the device, and one value past
/// the last ([`crate::transport::DeviceFlows`]' map of a run, from the build's order).
fn voxel_slots_bytes(sizes: &PlanSizes) -> u64 {
    sizes.voxels.saturating_add(1).saturating_mul(4)
}

/// What the implicit diffusion of a field holds on the device
/// ([`crate::transport::Diffusion`], on a device `transport::diffusion_gpu`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Diffusing {
    /// The field does not diffuse: nothing.
    No,
    /// The conjugate gradient preconditioned by Jacobi ([`diffusion_buffers`]).
    Jacobi,
    /// The conjugate gradient preconditioned by a V-cycle: its buffers and the V-cycle's
    /// ([`vcycle_buffers`]).
    VCycle,
}

/// The bytes of each buffer of the implicit diffusion of a field (`diffusing`) on the device beside
/// its sweep, on the flows of a plan of `sizes` in `precision`, in the order it allocates them
/// (each at least one value): none where it does not diffuse. Per voxel its samples in the lumen, a
/// byte, and the conjugate gradient's residual and search direction in `REAL`, one buffer which the
/// solution's application takes as 8 bytes per voxel, its iterate in the sweep's values at a step's
/// start ([`transport_values`]); the tables of a face's conductance per pair of samples and of a
/// cell's storage over the step per samples; the bricks' sums of a pass (four per brick) and the
/// pass's four sums; per boundary face in double the amounts that entered and left through it as a
/// held link, compensated sums (a value each in single, whose amounts join the sweep's); the
/// floor's cells per block of the solution's application, in double its amounts per block (a value
/// in single), and its tally. Where its step takes the V-cycle the V-cycle's ([`vcycle_buffers`])
/// after them.
pub fn diffusion_buffers(
    sizes: &PlanSizes,
    diffusing: Diffusing,
    precision: Precision,
) -> Vec<u64> {
    if diffusing == Diffusing::No {
        return Vec::new();
    }
    let real = real_bytes(precision);
    let bytes = |n: u64, size: u64| n.max(1).saturating_mul(size);
    let samples = crate::fractions::SAMPLES as u64;
    let single = precision == Precision::Single;
    let held = match single {
        true => 1,
        false => sizes.boundary_faces.saturating_mul(2),
    };
    let bricks = grid_bricks(sizes.dims);
    let blocks = super::apply_blocks(bricks as usize) as u64;
    let mut buffers = vec![
        bytes(sizes.voxels, 1),
        bytes(samples * samples, real),
        bytes(samples, real),
        bytes(sizes.voxels.saturating_mul(2), real),
        bytes(bricks.saturating_mul(4), 8),
        bytes(4, 8),
        bytes(held, 8),
        bytes(held, 8),
        bytes(blocks, 8),
        bytes(if single { 1 } else { blocks }, 8),
        bytes(2, 8),
    ];
    if diffusing == Diffusing::VCycle {
        buffers.extend(vcycle_buffers(sizes.dims, precision));
    }
    buffers
}

/// The bytes of each buffer of the V-cycle of a field's implicit diffusion on a grid of `dims`
/// voxels in `precision`, in the order it allocates them: the preconditioned residual per voxel,
/// then per coarse level ([`level_dims`] past the grid's) its diagonal, its three faces, its
/// iterate and its right-hand side per cell, in `REAL`.
pub fn vcycle_buffers(dims: [usize; 3], precision: Precision) -> Vec<u64> {
    let real = real_bytes(precision);
    let voxels = dims.iter().fold(1u64, |n, &d| n.saturating_mul(d as u64));
    let mut buffers = vec![voxels.max(1).saturating_mul(real)];
    for level in level_dims(dims).into_iter().skip(1) {
        let cells = level.iter().fold(1u64, |n, &d| n.saturating_mul(d as u64));
        buffers.extend([cells.max(1).saturating_mul(real); 6]);
    }
    buffers
}

/// The device memory in bytes of the V-cycle's buffers ([`vcycle_buffers`]) as the pool takes
/// them, which a field's diffusion checks before it allocates them at the first step that takes
/// the V-cycle.
pub fn vcycle_bytes(dims: [usize; 3], precision: Precision) -> u64 {
    granule_bytes(&vcycle_buffers(dims, precision))
}

/// The values of each of a transport's two buffers of the values at a step's start and at its end
/// (which swap at each step) on the flows of a plan of `sizes`: a value per cell, and where its
/// field diffuses (`diffusing`) at least one per voxel, since the buffer of the values at a step's
/// start, which the sweep is done with, holds the diffusion's iterate per voxel.
pub fn transport_values(sizes: &PlanSizes, diffusing: Diffusing) -> usize {
    let values = match diffusing {
        Diffusing::No => sizes.cells,
        Diffusing::Jacobi | Diffusing::VCycle => sizes.cells.max(sizes.voxels),
    };
    values.max(1) as usize
}

/// The bytes of each buffer of the transport of one field (its implicit diffusion `diffusing`) on
/// the flows of a plan of `sizes` in `precision` ([`crate::transport::Transport::on_device`]), in
/// the order it allocates them (each at least one value), saturating at `u64::MAX`.
///
/// The values at a step's start and at its end in `REAL` ([`transport_values`]: per cell, and per
/// voxel where the field diffuses) and per cell its amount in fixed point, an i64 (single precision
/// alone): 16 bytes per cell in single and in double. In single per node its
/// even amount, an i64 (`sweep.cu`'s `node_even`). In the trees mode in double per task of the
/// nodes' balls its two sums, per well a node's counter and in double its ball's two in-flows into
/// its node (`balls_after`), and with the trees apart 16 bytes per tissue cell whose in-flows from
/// its links the sweep holds at once ([`FlowCounts::summed`]) and the flags of the cells' links in
/// and out, two bits per 32 cells ([`link_bit_words`]). Per boundary face its diffusive
/// conductance and its inflow and outflow, 16 bytes each (compensated sums, in single i128 of
/// fixed point); in double per brick of the grid and per chunk of the nodes ([`crate::reduce`])
/// the compensation's sum, in single the continuity's slots and the cells' exchange's
/// (`CONTINUITY_SLOTS` i64 each, and an i128 total each), the continuity's with the fixed
/// point's overflow word after them; the amounts' partial sum per brick and chunk; per node its
/// value gathered; the step's buffer; the check of a volume source's sink, three words (its first
/// voxel and the sink's two values); the staged neighbours of two wavefronts of at most
/// [`FlowCounts::stage`] cells, 32 bytes a cell ([`stage_words`]). Then the diffusion's
/// ([`diffusion_buffers`]).
pub fn transport_buffers(
    sizes: &PlanSizes,
    counts: &FlowCounts,
    diffusing: Diffusing,
    precision: Precision,
) -> Vec<u64> {
    let real = real_bytes(precision);
    let bytes = |n: u64, size: u64| n.max(1).saturating_mul(size);
    let s = sizes;
    let parts = grid_bricks(s.dims).saturating_add(reduce::chunks(s.nodes as usize) as u64);
    let slots = crate::transport::gpu::CONTINUITY_SLOTS as u64;
    let (amount, even, task_sums, continuity, exchanged) = match precision {
        // The slots, an i64 each, and their totals, an i128 each, the continuity's with the
        // overflow word after them; no task sums.
        Precision::Single => (s.cells, s.nodes, 0, 3 * slots + 1, 3 * slots),
        Precision::Double => (
            1,
            1,
            counts.tasks.saturating_mul(2),
            parts.saturating_mul(2),
            1,
        ),
    };
    let values = transport_values(s, diffusing) as u64;
    let mut buffers = vec![
        bytes(values, real),
        bytes(values, real),
        bytes(amount, 8),
        bytes(even, 8),
    ];
    if s.wells.wells > 0 {
        let ball_in = match precision {
            Precision::Single => 0,
            Precision::Double => s.wells.wells.saturating_mul(2),
        };
        let link_bits = match counts.summed {
            0 => 0,
            _ => link_bit_words(s.cells),
        };
        buffers.extend([
            bytes(task_sums, 8),
            bytes(s.wells.wells, 4),
            bytes(ball_in, 8),
            bytes(counts.summed, SUMMED_BYTES),
            bytes(link_bits, 4),
        ]);
    }
    buffers.extend([
        bytes(s.boundary_faces, real),
        bytes(s.boundary_faces.saturating_mul(2), 8),
        bytes(s.boundary_faces.saturating_mul(2), 8),
        bytes(continuity, 8),
        bytes(exchanged, 8),
        bytes(parts.saturating_mul(2), 8),
        bytes(s.nodes, real),
        bytes(
            (s.boundaries.saturating_mul(2))
                .saturating_add(crate::transport::gpu::step_head(precision) as u64),
            8,
        ),
        bytes(3, 8),
        bytes(stage_words(counts), 4),
    ]);
    buffers.extend(diffusion_buffers(s, diffusing, precision));
    buffers
}

/// The most cells of a wavefront whose cells' neighbours the launch of the wavefront before it
/// stages ([`stage_stride`]): their slots, and with held voxels the cells' held links, read
/// in one coalesced round with the cells' words in place of a round of gathers through the
/// voxels' map after them. On set 10 beads at 100 um (an RTX 4090, single) a step took 111.3 ms
/// staging wavefronts of at most 8192 cells, 109.2 at most 32768, 107.4 at most 131072 and 107.5
/// at most 2^20; every wavefront of set 10 at 200 um has fewer than 3.3e4 cells. The scratch takes
/// 8 MiB at most, and no more than two of the largest wavefront ([`FlowCounts::stage`]): on set 10
/// trees at 200 um 2 MiB, which keeps its sweep with the trees apart within 64 bytes per voxel.
pub const STAGE_CELLS: u64 = 131072;

/// The most cells of a staged wavefront of a transport on the flows of a plan of `sizes`, the
/// least of [`STAGE_CELLS`] and the plan's cells (at least 1): the stride of the words of the
/// staged neighbours, which the kernels take from the host (`sweep.cu`'s `stage_cell`), so that a
/// small plan's scratch is small and holds every word staged.
pub fn stage_stride(sizes: &PlanSizes) -> u64 {
    STAGE_CELLS.min(sizes.cells.max(1))
}

/// The words of the staged neighbours of a transport on flows of the counts `counts`: for two
/// wavefronts (the one stepped and the next) of at most [`FlowCounts::stage`] cells eight words
/// per cell.
pub fn stage_words(counts: &FlowCounts) -> u64 {
    2 * 8 * counts.stage
}

/// The bytes of each buffer of the output's images on the device of a plan of `sizes`, the run's
/// one pyramid its flows hold ([`crate::transport::Transport::field_levels`], the cells' and the
/// observation's images), in the order it allocates them, saturating at `u64::MAX`: the staging
/// buffer of two chunks of the blocks of an image, each block's level 0 as `float` and, where it
/// has more than one level, its record of levels 1 to [`crate::partition::ALIGN_LEVELS`], which
/// leave the device chunk by chunk as they are made (9.6 MB at most); no image's level 0 is held
/// whole, and the coarser levels are made on the host (the slot of each voxel is the flows',
/// [`flows_buffers`]).
pub fn output_buffers(sizes: &PlanSizes) -> Vec<u64> {
    let levels = contracts::level_dims(sizes.dims);
    vec![4 * crate::transport::pyramid::stage_floats(&levels) as u64]
}

/// The device memory in bytes of the output's images on the device of a plan of `sizes`
/// ([`output_buffers`]) as the pool takes them, once per run.
pub fn output_bytes(sizes: &PlanSizes) -> u64 {
    pool_bytes(&output_buffers(sizes))
}

/// The bytes of a value in `REAL` of `precision`.
fn real_bytes(precision: Precision) -> u64 {
    match precision {
        Precision::Single => 4,
        Precision::Double => 8,
    }
}

/// The number of in-flows of the nodes the device holds room for: the edges and the
/// boundaries (every root a boundary).
pub(crate) fn node_entries(edges: u64, boundaries: u64) -> u64 {
    edges.saturating_add(boundaries)
}

/// Whether the flows of a plan of `sizes` can read the well links from their compact table
/// ([`compact_link_bytes`]): where it has wells and the table holds them
/// (`table_holds`, fewer than 2^24). Else the sweep walks the wells' balls' bins
/// for them at each use, with the same bits.
pub fn can_table_well_links(sizes: &PlanSizes) -> bool {
    sizes.wells.wells > 0 && super::wells::table_holds(sizes.wells.wells)
}

/// The share of a card's memory that stays free beside a run, or a perfusion solve, that reads
/// the well links from their compact table ([`table_fits`]): a tenth, the rule the engine keeps
/// for every card.
pub const TABLE_HEADROOM: u64 = 10;

/// Whether a run (or a perfusion solve) that needs `needed` bytes with the compact table of the
/// well links fits a card of `total` bytes, of which `free` are free, with a tenth of the card
/// free beside it ([`TABLE_HEADROOM`]): then it reads the links from the table, else it walks the
/// bins of the wells' balls, with the same bits. With the table a step is faster (set 1000 trees
/// at 100 um in single on an RTX 4090: 116.9 ms against 163.3 walking the bins), and the flows
/// take its starts and entries (8 bytes per slot and 4 per link) in place of the bins' records:
/// 81.8 bytes per voxel at the peak against 61.2, which [`BYTES_PER_VOXEL_MAX`] bounds. Set 1000
/// trees at 100 um reads the table on a card of 24 GB; at 50 um on five such cards it walks the
/// bins. The headroom keeps the room the estimates do not count (the modules, the driver's
/// reservations, other processes) for the table, which needs more.
pub fn table_fits(needed: u64, free: u64, total: u64) -> bool {
    needed.saturating_add(total / TABLE_HEADROOM) <= free
}

/// The way a run ([`ensure_run_fits`]) or a perfusion solve comes by the well links on a card of
/// `total` bytes of which `free` are free, the one rule of both: from their compact table where it
/// can (`can_table`: there are links and the table holds their wells, [`can_table_well_links`])
/// and the need `with` the table either leaves a tenth of the card free ([`table_fits`]) or is no
/// more than the need `without` it, walking the bins; else walking the bins of the wells' balls,
/// with the same bits. A solve's table only adds to its buffers, so there the second clause never
/// holds and the headroom alone decides.
pub fn well_links_way(
    can_table: bool,
    with: u64,
    without: u64,
    free: u64,
    total: u64,
) -> VoxelWellLinks {
    if can_table && (table_fits(with, free, total) || with <= without) {
        VoxelWellLinks::Table
    } else {
        VoxelWellLinks::Bins
    }
}

/// The device memory in bytes of the perfusion on the device of a grid of `voxels` voxels
/// ([`crate::perfusion::DevicePerfusion`]): per voxel its pressure and the conductances of its
/// three faces in double, 32 bytes.
pub fn device_perfusion_bytes(voxels: u64) -> u64 {
    pool_bytes(&[voxels.max(1).saturating_mul(8); 4])
}

/// The bytes of the scratch of the build's scan of `n` counts of `size` bytes in place
/// ([`super::scan::Scan`]): per level a total per tile of the level below, down to one tile.
fn scan_bytes(n: u64, size: u64) -> Vec<u64> {
    let tile = u64::from(SCAN_THREADS) * SCAN_ITEMS;
    let mut buffers = Vec::new();
    let mut n = n.max(1);
    loop {
        let tiles = n.div_ceil(tile);
        buffers.push(tiles.saturating_mul(size));
        if tiles <= 1 {
            return buffers;
        }
        n = tiles;
    }
}

/// The device memory in bytes the build of the flows of a plan of `sizes` with the counts `counts`
/// (room for every one, [`FlowCounts::room`], and the links read from their compact table or found
/// walking the bins as the build does) in `precision` takes at its peak
/// ([`crate::transport::DeviceFlows::build`]), the perfusion on the device
/// ([`device_perfusion_bytes`]) included: the most of its phases.
///
/// - Throughout: the voxels' samples in the lumen (and with held voxels their tags), the wells, the
///   nodes' pressures and rows.
/// - The order: the perfusion, each voxel's index (its cell, then its slot), per cell its id
///   (the sorts' values, their keys read from the pressures and the depths; twice in the sorts),
///   per id its depth; in the sorts their counts, a 16th of a value per cell, with their scans'
///   scratch; in the depths' pass, in the trees mode, the voxels of the balls' links into their
///   nodes (room for every link) by row of their boxes, a 64-bit start per row.
/// - The faces' flows: the perfusion, the voxels' slots, with held voxels the records of their held
///   links and their groups' counts, the slots' flows and the boundary faces with the held links'
///   keys.
/// - The rows: the voxels' pressures and slots (with a volume source its voxels' bits), the slots'
///   flows and words, voxels and residuals, the boundary faces, and per well whether a link of it
///   flows into its node.
/// - The compact table of the well links, where the flows read it: the rows' arrays and the
///   table with the scratch of the scan of its starts.
/// - The residuals put in the order of the bricks: the flows' buffers and the slots' residuals
///   twice.
pub fn plan_build_bytes(sizes: &PlanSizes, counts: &FlowCounts, precision: Precision) -> u64 {
    let real = real_bytes(precision);
    let s = sizes;
    let bytes = |n: u64, size: u64| n.max(1).saturating_mul(size);
    let v = s.voxels.max(1);
    let c = s.cells.max(1);
    let ids = s.voxels.saturating_add(s.nodes);
    let wells = s.wells.wells > 0;
    let roots = s.boundaries.saturating_sub(s.held);
    let entries = s.edges.saturating_mul(2);
    // The problem's arrays (`Inputs`), held to the rows: with held voxels their tags, with a
    // lobule's wall faces their keys and distances.
    let mut inputs = vec![v];
    if s.held > 0 {
        inputs.push(v);
    }
    if s.wall_faces > 0 {
        inputs.extend([bytes(s.wall_faces, 8), bytes(s.wall_faces, 4)]);
    }
    if wells {
        inputs.extend(wells_buffers(&s.wells));
    }
    inputs.extend([
        bytes(s.wells.wells, 8),
        bytes(s.nodes, 8),
        bytes(s.nodes.saturating_add(1), 4),
        bytes(entries, 4),
        bytes(entries, 8),
        bytes(s.nodes.saturating_add(1), 4),
        bytes(roots, 8),
    ]);
    if wells {
        inputs.extend([
            bytes(s.nodes.saturating_add(1), 4),
            bytes(s.wells.wells, 4),
            bytes(s.wells.wells, 8),
        ]);
    }
    let pressure = bytes(v, 8);
    let conductances = [bytes(v, 8); 3];
    let index = voxel_slots_bytes(s);
    let node_slot = bytes(s.nodes, 4);
    let phase = |parts: &[&[u64]]| pool_bytes(&parts.concat());

    // The order: the sorts' counts (and their scan) or the depths' pass with its balls' voxels,
    // whichever is more.
    let tiles = c.div_ceil(256 * RADIX_KEYS_PER_TILE);
    let mut sort = vec![tiles.saturating_mul(256 * 4)];
    sort.extend(scan_bytes(tiles.saturating_mul(256), 4));
    // The second sort's wavefronts' starts (at the depth of a run's early check) and the nodes'
    // slots.
    sort.extend([bytes(early_depth(s).saturating_add(1), 4), node_slot]);
    let mut depths = vec![4, 4, EXTREMUM_BLOCKS_BYTES];
    if wells {
        // Per row of the wells' boxes the 64-bit start of its links into the node (and the
        // scan's scratch, given back before the voxels), and the voxels of those links, at most
        // every link.
        let starts = bytes(s.wells.rows.saturating_add(1), 8);
        let scan = scan_bytes(s.wells.rows.saturating_add(1), 8);
        depths.push(starts);
        depths.push(bytes(s.well_links, 4).max(scan.iter().sum()));
    }
    // The sorts hold the values twice, the depths' pass once (the scratch given back).
    let held = [pressure, index, bytes(c, 4), bytes(ids, 4)];
    let order = phase(&[&inputs, &conductances, &held, &[bytes(c, 4)], &sort]).max(phase(&[
        &inputs,
        &conductances,
        &held,
        &depths,
    ]));

    // The faces' flows.
    let groups = s.voxels.div_ceil(HELD_GROUP).max(1);
    let mut held_records = Vec::new();
    if s.held > 0 {
        held_records.push(held_records_bytes(s));
    }
    let bound = [
        bytes(s.boundary_faces, 4),
        bytes(s.boundary_faces, 4),
        bytes(s.boundary_faces, real),
        bytes(s.boundary_faces, 8),
    ];
    let flow = bytes(c.saturating_mul(3), real);
    let mut group_counts = Vec::new();
    if s.held > 0 {
        group_counts.push(bytes(groups.saturating_add(1), 4));
        group_counts.extend(scan_bytes(groups.saturating_add(1), 4));
    }
    let faces = phase(&[
        &inputs,
        &conductances,
        &[pressure, index, node_slot, flow],
        &held_records,
        &bound,
        &group_counts,
        &[bytes(s.boundary_faces, 8)],
    ]);

    // The rows, the wells whose links flow into their nodes flagged.
    let mut links = Vec::new();
    if wells {
        links.push(bytes(s.wells.wells, 4));
    }
    let source = if s.source {
        vec![source_bits_bytes(s)]
    } else {
        Vec::new()
    };
    // In single precision the nodes' in-flows, which the nodes' rows sum.
    let in_flows = match precision {
        Precision::Single => vec![bytes(s.nodes, 4)],
        Precision::Double => Vec::new(),
    };
    let rows = phase(&[
        &inputs,
        &[pressure, index, node_slot, flow],
        &held_records,
        &bound,
        &[bytes(c, 4), bytes(c, 4), bytes(c, real)],
        &source,
        &links,
        &in_flows,
    ]);

    // The compact table of the well links built where the sweep finds them from the balls, the
    // rows' arrays held, the links into the nodes given back.
    let table = match wells && counts.table_links {
        true => phase(&[
            &inputs,
            &[pressure, index, node_slot, flow],
            &held_records,
            &bound,
            &[bytes(c, 4), bytes(c, 4), bytes(c, real)],
            &source,
            &in_flows,
            &compact_link_buffers(s.cells, s.well_links, true),
        ]),
        false => 0,
    };

    // The residuals put in the order of the bricks: the flows' buffers and the slots' residuals
    // twice.
    let mut bricked = flows_buffers(s, counts, precision);
    bricked.push(bytes(c, real));
    [order, faces, rows, table, pool_bytes(&bricked)]
        .into_iter()
        .max()
        .unwrap_or(0)
}

/// The bytes of the build's partial extrema per block ([`super::EXTREMUM_BLOCKS`] of them).
const EXTREMUM_BLOCKS_BYTES: u64 = super::EXTREMUM_BLOCKS as u64 * 4;

/// The bricks of a grid of `dims` voxels ([`crate::reduce::bricks`]), saturating at `u64::MAX`.
fn grid_bricks(dims: [usize; 3]) -> u64 {
    (reduce::bricks(dims).iter()).fold(1u64, |n, &b| n.saturating_mul(b as u64))
}

/// The keys of a tile of a radix pass of the build (`plan.cu`'s `THREADS * RADIX_ITEMS`) over 256.
const RADIX_KEYS_PER_TILE: u64 = 16;

/// The device memory in bytes the buffers `buffers` of a part of a run take from the driver's
/// pool beside the others: their [`granule_bytes`], at least the pool's step ([`POOL_CHUNK`]),
/// saturating at `u64::MAX`. The pool rounds the sum of all its buffers up to its step, once,
/// so a part is not rounded up to it alone: the run's check of all its parts at once
/// ([`ensure_run_fits`]) rounds their sum.
fn pool_bytes(buffers: &[u64]) -> u64 {
    granule_bytes(buffers).max(POOL_CHUNK)
}

/// `bytes` rounded up to the pool's step ([`POOL_CHUNK`]), at least one step, saturating at
/// `u64::MAX`.
fn in_chunks(bytes: u64) -> u64 {
    (bytes.checked_next_multiple_of(POOL_CHUNK))
        .unwrap_or(u64::MAX)
        .max(POOL_CHUNK)
}

/// The bytes of the buffers `buffers` in the pool's granules: each of a [`GRANULE`] or more
/// rounded up to the granule, the smaller ones together rounded up to it (the pool places them
/// side by side in its granules), saturating at `u64::MAX`.
fn granule_bytes(buffers: &[u64]) -> u64 {
    let rounded = |bytes: u64| bytes.checked_next_multiple_of(GRANULE).unwrap_or(u64::MAX);
    let large = (buffers.iter().filter(|&&b| b >= GRANULE))
        .map(|&b| rounded(b))
        .fold(0, u64::saturating_add);
    let small = (buffers.iter().filter(|&&b| b < GRANULE)).sum::<u64>();
    large.saturating_add(rounded(small))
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

/// The depths of the sweeps measured, at most 8.3 times the grid's `nx + ny + nz` (the trees
/// apart, set 10 at 100 um: 18 205 for 2200; at 200 um 6.6 times, set 1000 at 100 um 7.1), rounded
/// up: the depth a run's early check ([`ensure_run_fits`]) gives the order's wavefronts and the
/// graph of a step before its order is known ([`early_depth`]). The step's launches are fewer than
/// its wavefronts with the trees apart, the trees' fronts launched up to `TREE_FRONTS` at once
/// (5.4 times the span on set 10 at 200 um).
pub const EARLY_DEPTH_PER_SPAN: u64 = 9;

/// The wavefronts a run's early check ([`ensure_run_fits`]) counts the graph of a step of a
/// plan of `sizes` with, before its order is known: [`EARLY_DEPTH_PER_SPAN`] times the grid's
/// `nx + ny + nz`, at most a wavefront per cell. A margin from the depths measured, not a
/// bound: a deeper order is refused by the transport's own check with its depth
/// ([`transport_bytes`]), before it allocates, after the perfusion and the build.
pub fn early_depth(sizes: &PlanSizes) -> u64 {
    let span = sizes.dims.iter().map(|&n| n as u64).sum::<u64>();
    span.saturating_mul(EARLY_DEPTH_PER_SPAN).min(sizes.cells)
}

/// The device memory in bytes the CUDA graph of a sweep of `launches` launches of its wavefronts
/// and passes takes ([`crate::transport::DeviceFlows::launches`]): a kernel per launch and at
/// most three for the step's amounts (the boundary faces', and the compensation's or in single
/// precision the folds of the continuity's and the exchange's slots) at [`GRAPH_NODE_BYTES`] each
/// and a [`GRANULE`] for the graph itself, rounded up to the [`GRANULE`]; none for no launch.
pub fn sweep_graph_bytes(launches: u64) -> u64 {
    if launches == 0 {
        return 0;
    }
    (launches.saturating_add(3).saturating_mul(GRAPH_NODE_BYTES))
        .saturating_add(GRANULE)
        .checked_next_multiple_of(GRANULE)
        .unwrap_or(u64::MAX)
}

/// The device memory in bytes the transport of one field (its implicit diffusion `diffusing`)
/// on the flows of a plan of `sizes` with the counts `counts` and `launches` launches a step needs
/// in `precision`, beside the flows and the run's images ([`output_bytes`]): its buffers
/// ([`transport_buffers`]) as the pool takes them and its graph ([`sweep_graph_bytes`]).
pub fn transport_bytes(
    sizes: &PlanSizes,
    counts: &FlowCounts,
    launches: u64,
    diffusing: Diffusing,
    precision: Precision,
) -> u64 {
    (pool_bytes(&transport_buffers(sizes, counts, diffusing, precision)))
        .saturating_add(sweep_graph_bytes(launches))
}

/// The most device memory the cells of a cell model without mapped parameters may take per voxel
/// in single precision, in bytes ([`cells_bytes`]): the budget of the cells, the coupling and the
/// observation, which the gadoxetate model's cells (four stored states, 20 bytes per cell) and
/// the SPT model's without its zonation (24.6 per cell, two laws) stay within. A model's mapped
/// parameters add theirs per cell ([`cells_bytes_per_voxel_max`]): the zonated SPT model's two
/// take it to 32.6 per cell, and a run of the SPT study on the 1 um slab in single to a peak of
/// 97.1 bytes per voxel: within [`BYTES_PER_VOXEL_MAX`] and that model's budget together (64 and
/// 38), above the 94 of this constant's.
pub const CELLS_BYTES_PER_VOXEL_MAX: u64 = 30;

/// The most device memory the cells of `model` may take per voxel in single precision, in bytes:
/// [`CELLS_BYTES_PER_VOXEL_MAX`], and per mapped parameter ([`CellModel::mapped_count`]) its value
/// per cell in single precision, 4 bytes ([`cells_buffers`]).
pub fn cells_bytes_per_voxel_max(model: &CellModel) -> u64 {
    let mapped = model.mapped_count() as u64;
    CELLS_BYTES_PER_VOXEL_MAX.saturating_add(mapped.saturating_mul(real_bytes(Precision::Single)))
}

/// The part of a run the cells of `model` are, as [`VoxelError::Memory`] names it: by the fields
/// they are coupled to.
pub fn cells_part(model: &CellModel) -> String {
    let fields: Vec<String> = (model.links.iter())
        .map(|l| format!("'{}'", l.field))
        .collect();
    match fields.as_slice() {
        [field] => format!("the cells coupled to field {field}"),
        fields => format!("the cells coupled to fields {}", fields.join(", ")),
    }
}

/// The words of the counts of a split step of the cells on the device: the failure, the accepted
/// and the rejected step attempts and the largest projection.
pub(crate) const CELL_COUNTS: usize = 4;

/// The bytes of each buffer of the cells of the cell model `model` on the flows of a plan of
/// `sizes` in `precision` ([`crate::cells::Cells`] on a CUDA device), in the order they are
/// allocated (each at least one value), saturating at `u64::MAX`: per slot (a cell of the flows,
/// the nodes' unused) the stored states ([`CellModel::stored`]) and the step in `REAL`, 20 bytes
/// per cell in single for four stored states; the counts of a split step; per fixed brick of the
/// grid ([`crate::reduce::BRICK`]) a compensated sum of each amount the cells sum
/// ([`CellModel::amount_count`]); the table of the links, 48 bytes per link; with links of the
/// bile phase, whose fields share the bile's flows, the bile's slot of each slot (`u32`), 4
/// bytes per cell more; and with links in no law ([`crate::cells::CellLink::law`]) per such
/// link what each cell gave its field in a split step (`f64`), 8 bytes per cell, and its
/// compensated sum per fixed brick; with mapped parameters ([`CellModel::mapped_count`], the
/// tables over the lobules' zonation) each cell's value of each in `REAL`, 4 bytes per cell and
/// mapped parameter in single, 8 in double.
pub fn cells_buffers(sizes: &PlanSizes, model: &CellModel, precision: Precision) -> Vec<u64> {
    let real = real_bytes(precision);
    let bytes = |n: u64, size: u64| n.max(1).saturating_mul(size);
    let bricks = grid_bricks(sizes.dims);
    let (stored, amounts) = (model.stored.len(), model.amount_count() as u64);
    let links = model.links.len() as u64;
    let unlawed = model.links.iter().filter(|l| l.law.is_none()).count() as u64;
    let mut buffers = vec![
        bytes(sizes.cells.saturating_mul(stored as u64), real),
        bytes(sizes.cells, real),
        bytes(CELL_COUNTS as u64, 8),
        bytes(bricks.saturating_mul(amounts).saturating_mul(2), 8),
        bytes(links.saturating_mul(CELL_LINK_WORDS), 8),
    ];
    if model.phase_links(Phase::Bile).next().is_some() {
        buffers.push(bytes(sizes.cells, 4));
    }
    if unlawed > 0 {
        buffers.push(bytes(sizes.cells.saturating_mul(unlawed), 8));
        buffers.push(bytes(bricks.saturating_mul(unlawed).saturating_mul(2), 8));
    }
    let mapped = model.mapped_count() as u64;
    if mapped > 0 {
        buffers.push(bytes(sizes.cells.saturating_mul(mapped), real));
    }
    buffers
}

/// The words of a link's field in the table of the cells' links on the device (`cells.cu`'s
/// `LinkArgs`): its values, its fixed-point amounts, their scale, its slots of the exchange, its
/// overflow word and its map of slots.
pub(crate) const CELL_LINK_WORDS: u64 = 6;

/// The device memory in bytes the cells of the cell model `model` on the flows of a plan of
/// `sizes` need in `precision` ([`cells_buffers`]) as the driver's pool takes them
/// (each buffer of a [`GRANULE`] or more rounded up to it, the smaller ones together, their sum
/// at least the pool's step, [`POOL_CHUNK`]), saturating at `u64::MAX`: checked against the free
/// memory before the cells allocate any.
pub fn cells_bytes(sizes: &PlanSizes, model: &CellModel, precision: Precision) -> u64 {
    pool_bytes(&cells_buffers(sizes, model, precision))
}

/// The device memory in bytes the flows of a plan of `sizes` with the counts `counts` take in
/// `precision` ([`flows_buffers`]) as the driver's pool takes them: each buffer of a [`GRANULE`]
/// or more rounded up to the granule, the smaller ones together rounded up to it (the pool places
/// them side by side in its granules: on set 10 trees at 200 um it took 8.2 MB beside the
/// buffers and the graph, its module included, where a granule each would be 36 MiB), their sum
/// at least the pool's step ([`POOL_CHUNK`]), saturating at `u64::MAX`.
pub fn flows_bytes(sizes: &PlanSizes, counts: &FlowCounts, precision: Precision) -> u64 {
    pool_bytes(&flows_buffers(sizes, counts, precision))
}

/// The device memory in bytes the implicit sweep of a plan of `sizes` with `wavefronts`
/// wavefronts and the implicit diffusion `diffusing` needs in `precision`, with room for every
/// count and the well links read from their compact table wherever it holds them
/// ([`FlowCounts::room`]), as the run allocates it: its flows ([`flows_bytes`]) and the transport
/// of a field ([`transport_buffers`]) each in the pool's granules, and its graph
/// ([`sweep_graph_bytes`]), saturating at `u64::MAX`. From the sizes alone, which the problem
/// fixes before its perfusion is solved: a run checks it with its [`early_depth`] before the
/// solve, the transport with the order's depth before it allocates. Per cell 40 bytes in single,
/// 52 in double, and 4 per voxel, the run's map of the voxels' slots, with the diffusion's
/// ([`diffusion_buffers`]) on top; with a volume source ([`PlanSizes::source`]) its voxels' bits,
/// a byte per 8 voxels.
pub fn sweep_bytes(
    sizes: &PlanSizes,
    wavefronts: u64,
    diffusing: Diffusing,
    precision: Precision,
) -> u64 {
    let room = FlowCounts::room(sizes);
    (flows_bytes(sizes, &room, precision)).saturating_add(transport_bytes(
        sizes, &room, wavefronts, diffusing, precision,
    ))
}

/// The counts of the arrays of a run's observation on a device ([`observe_buffers`]), from its
/// lumen maps, its regions and its quantities ([`crate::observe::Observation::device_sizes`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ObserveSizes {
    /// The voxels of the grid along each axis.
    pub dims: [usize; 3],
    /// Per phase, the blood's and the bile's, its lumen map's counts and its fields.
    pub phases: [LumenSizes; 2],
    /// The regions, `all` among them.
    pub regions: u64,
    /// The quantities summed per region over its voxels.
    pub quantities: u64,
    /// Whether the problem has held voxels, which the observation marks.
    pub held: bool,
}

impl ObserveSizes {
    /// The fields of the study, of both phases.
    pub fn fields(&self) -> u64 {
        (self.phases.iter()).fold(0u64, |n, p| n.saturating_add(p.fields))
    }
}

/// The counts of a phase's lumen map and fields in a run's observation on a device
/// ([`ObserveSizes`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LumenSizes {
    /// The voxels with lumen of the phase.
    pub lumen_voxels: u64,
    /// The groups of the lumen map: the voxels holding vessel pieces of the phase.
    pub groups: u64,
    /// The vessel pieces of the phase in the box.
    pub pieces: u64,
    /// The vessel pieces of the phase outside the box.
    pub outside: u64,
    /// The fields of the phase.
    pub fields: u64,
}

/// The bytes of each buffer of a run's observation of the counts `observe` on a device
/// (`observe::gpu`), in the order it allocates them, saturating at `u64::MAX`:
/// the lumen maps, the fields' addresses and the sums, each part of a buffer at least one value.
/// A lumen map, the blood's and then the bile's: per voxel with lumen its index, its share and
/// its group, 12 bytes; the lumen map's groups (their voxels and where their pieces start), its
/// pieces in and outside the box; after them, with held voxels, a bit per voxel. Per field the
/// addresses of its values and fixed-point amounts and the fixed point's scale. The sums: per
/// field the amount and volume of each group of its phase's map in double and the compensated
/// sums of the pieces outside the box; per fixed brick of the grid ([`crate::reduce::BRICK`]) a
/// compensated sum of each quantity of each region. Some 0.6 bytes per voxel on set 10 trees at
/// 400 um with four regions, MRI and CT.
pub fn observe_buffers(observe: &ObserveSizes) -> Vec<u64> {
    let o = observe;
    let total = |parts: &[u64]| (parts.iter()).fold(0u64, |n, &p| n.saturating_add(p.max(1)));
    let count = |dims: [usize; 3]| (dims.iter()).fold(1u64, |n, &b| n.saturating_mul(b as u64));
    let bricks = count(crate::reduce::bricks(o.dims));
    let held = if o.held {
        count(o.dims).div_ceil(32)
    } else {
        0
    };
    let maps = (o.phases.iter()).fold(0u64, |n, p| {
        n.saturating_add(total(&[
            p.lumen_voxels,
            p.lumen_voxels,
            p.lumen_voxels,
            p.groups,
            p.groups.saturating_add(1),
            p.pieces,
            p.outside,
        ]))
    });
    let map = maps.saturating_add(held.max(1));
    let fields = o.fields();
    let groups = (o.phases.iter()).fold(0u64, |n, p| {
        n.saturating_add(total(&[p
            .groups
            .saturating_mul(p.fields)
            .saturating_mul(2)]))
    });
    let sums = groups.saturating_add(total(&[
        fields.saturating_mul(4),
        (bricks.saturating_mul(o.regions))
            .saturating_mul(o.quantities)
            .saturating_mul(2),
    ]));
    vec![
        map.saturating_mul(4),
        fields.saturating_mul(3).max(1).saturating_mul(8),
        sums.saturating_mul(8),
    ]
}

/// The device memory in bytes of a run's observation of the counts `observe` on a device
/// ([`observe_buffers`]) as the driver's pool takes them (each buffer of a [`GRANULE`] or more
/// rounded up to it, the smaller ones together, their sum up to the pool's step, [`POOL_CHUNK`], as
/// they are the first buffers of the pool, trimmed before them) with the load of its program
/// ([`OBSERVE_PROGRAM_BYTES`]), saturating at `u64::MAX`: checked with the transport's before the
/// perfusion is solved ([`ensure_run_fits`]) and against the free memory before the observation
/// allocates any. The observation makes its arrays before the perfusion, in the pool its check
/// trimmed: on an RTX 4090 the device's free memory fell by 32 MiB, one step of the pool, for its
/// 2.6 MB on set 10 trees at 400 um, and by nothing more at its first snapshot (its kernels take no
/// local memory, so the driver reserves none for them); on set 10 trees at 100 um with the shipped
/// cell study's regions and MRI and a CT by 130 MiB for its buffers' 121.4 MiB (128 MiB for them,
/// four steps, and 2 MiB for its program; counted 130 MiB), and with held voxels by 64 MiB for
/// their 47.5 MiB, its program loaded in the first's granule (counted 66 MiB).
pub fn observe_bytes(observe: &ObserveSizes) -> u64 {
    in_chunks(granule_bytes(&observe_buffers(observe))).saturating_add(OBSERVE_PROGRAM_BYTES)
}

/// The device memory in bytes the perfusion solve of `problem` takes in `precision`
/// ([`perfusion_bytes`]) with its held faces and its volume source: with `links` the compact
/// table of its wells' links where the table holds them (`table_holds`), else
/// the links found walking the balls' bins at each use, the least the solve takes (where the
/// table would not leave a tenth of the card free, [`table_fits`]). The one count of a solve: the
/// run's early check counts the blood's and the bile's least ([`ensure_run_fits`]), and the
/// solve checks both before it allocates.
///
/// Errors: [`VoxelError::Capacity`] naming card 0 where the grid, the one card's slab, passes
/// the 32-bit positions inside a slab ([`crate::partition::SLAB_VOXELS_MAX`]), which no solve
/// takes.
pub fn solve_bytes(
    problem: &PerfusionProblem,
    links: bool,
    precision: Precision,
) -> Result<u64, VoxelError> {
    crate::partition::one_card_slab(problem.grid.dims)?;
    let held = perfusion_held(problem);
    let table = links && super::wells::table_holds(problem.wells.sizes().wells);
    Ok(solve_bytes_with(problem, held, table, precision))
}

/// [`perfusion_bytes`] of the solve of `problem` whose held faces have the free voxels `held`
/// beside them ([`perfusion_held`], counted by the solve, which has them), with `links` the
/// compact table of its wells' links.
pub(crate) fn solve_bytes_with(
    problem: &PerfusionProblem,
    held: Option<usize>,
    links: bool,
    precision: Precision,
) -> u64 {
    let with = problem.wells.sizes();
    let wells = if links {
        with
    } else {
        WellSizes { links: 0, ..with }
    };
    let source = problem.volume_source.is_some();
    perfusion_bytes(problem.grid.dims, &wells, held, source, precision)
}

/// What a phase of a run, the blood's or the bile's, holds on the device, as the run's early
/// check counts it ([`ensure_run_fits`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhaseNeed<'a> {
    /// The sizes of the plan of a field of the phase ([`PlanSizes::of`] of its problem).
    pub sizes: PlanSizes,
    /// The least device memory of its perfusion solve ([`solve_bytes`] without the links).
    pub solve: u64,
    /// The fields of the phase; none, and the run builds no flows of it.
    pub fields: &'a [FieldNeed<'a>],
}

/// A field of a phase of a run as its early check counts it ([`PhaseNeed`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FieldNeed<'a> {
    /// The id of the field.
    pub id: &'a str,
    /// What its implicit diffusion holds ([`Diffusing`]).
    pub diffusing: Diffusing,
}

impl PhaseNeed<'_> {
    /// What the phase holds once its flows are built, to the end of the steps, its well links
    /// read from their compact table where `table` ([`FlowCounts::room_with`]); none where it has
    /// no field ([`phase_flows`]).
    fn flows(&self, precision: Precision, table: bool) -> u64 {
        match self.fields.is_empty() {
            true => 0,
            false => phase_flows(
                &self.sizes,
                &FlowCounts::room_with(&self.sizes, table),
                precision,
            ),
        }
    }

    /// The build of the phase's flows at its peak ([`plan_build_bytes`]), its well links read
    /// from their compact table where `table` ([`FlowCounts::room_with`]); none where it has no
    /// field.
    fn build(&self, precision: Precision, table: bool) -> u64 {
        match self.fields.is_empty() {
            true => 0,
            false => plan_build_bytes(
                &self.sizes,
                &FlowCounts::room_with(&self.sizes, table),
                precision,
            ),
        }
    }

    /// The transports of the phase's fields, its well links read from their compact table where
    /// `table` ([`phase_transports`]).
    fn transports(&self, precision: Precision, table: bool) -> u64 {
        let room = FlowCounts::room_with(&self.sizes, table);
        let diffusing: Vec<Diffusing> = self.fields.iter().map(|f| f.diffusing).collect();
        phase_transports(&self.sizes, &room, &diffusing, precision)
    }
}

/// What a phase of a plan of `sizes` holds once its flows of the counts `room` are built: its
/// flows and the images of their output ([`flows_bytes`], [`output_bytes`]).
fn phase_flows(sizes: &PlanSizes, room: &FlowCounts, precision: Precision) -> u64 {
    (flows_bytes(sizes, room, precision)).saturating_add(output_bytes(sizes))
}

/// The transports of the fields of the diffusions `fields` on the flows of a plan of `sizes` of
/// the counts `room`: per field its buffers and the graph of a step at [`early_depth`]
/// wavefronts ([`transport_bytes`]).
fn phase_transports(
    sizes: &PlanSizes,
    room: &FlowCounts,
    fields: &[Diffusing],
    precision: Precision,
) -> u64 {
    let depth = early_depth(sizes);
    (fields.iter()).fold(0u64, |sum, &diffusing| {
        sum.saturating_add(transport_bytes(sizes, room, depth, diffusing, precision))
    })
}

/// The fields `fields` as a part of a run names them: `field 'a'`, `the fields 'a', 'b'`, with
/// `of` after them.
fn named_fields(fields: &[FieldNeed], of: &str) -> String {
    match fields {
        [field] => format!("field '{}'{of}", field.id),
        fields => format!(
            "the fields {}{of}",
            (fields.iter().map(|f| format!("'{}'", f.id)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Checks, as soon as the problems are assembled and before the perfusion is solved, that a run
/// of the blood's phase `blood` and with the bile phase the bile's `bile`, the cells of the cell
/// model `cells` where it has them and its observation of the counts `observe` where it observes
/// regions, MRI or CT fit in `free` bytes of device memory in `precision`, at each of the parts
/// of the run in its order, each beside the observation's arrays ([`observe_bytes`]), which the
/// run makes before the perfusion and holds to its end:
///
/// 1. the blood's perfusion solve ([`PhaseNeed::solve`]);
/// 2. the build of the blood's flows ([`plan_build_bytes`], the perfusion on the device
///    included);
/// 3. with the bile phase, the bile's perfusion solve beside the blood's flows and their output's
///    images ([`flows_bytes`] with room for every count, [`output_bytes`]), which the run builds
///    before it;
/// 4. the build of the bile's flows beside the blood's;
/// 5. the arrays of the steps: each phase's flows and output's images, every field's transport
///    on its phase's flows ([`transport_buffers`] and the graph of a step at [`early_depth`]
///    wavefronts, [`sweep_graph_bytes`]) and the cells' [`cells_bytes`] (with a bile link the
///    bile's slot of each of their slots).
///
/// A phase without a field builds no flows: neither its build nor its flows count. Each part's
/// need is rounded up to the pool's step ([`POOL_CHUNK`]), as the pool rounds the sum of its
/// buffers. The part of the largest need is the one checked: where it does not fit, the run is
/// refused naming it, a solve by its phase, the builds and the steps together as the transport
/// of the fields (by their phase where the run has the bile phase). Each pool is rounded as the
/// run allocates it, so the steps' need is at or above the transports' and the cells' own checks
/// ([`flows_bytes`] with [`output_bytes`] per phase, [`transport_bytes`] per field,
/// [`cells_bytes`], [`observe_bytes`]) for every order of at most [`early_depth`] wavefronts. The
/// solves, the builds, each transport, the cells and the observation check their need again
/// before they allocate.
///
/// The need is counted with the well links read from their compact table and found walking the
/// bins ([`run_need`]), and the flows of each phase whose table holds its wells
/// ([`can_table_well_links`]) read the table wherever the need with it leaves a tenth of the card
/// of `total` bytes free (the rule of [`table_fits`], over the whole run), or the table takes no
/// more than the bins ([`well_links_way`], the rule of the perfusion's solve too): returns the way
/// the run's builds take; the need of that way must fit `free`.
///
/// Errors: [`VoxelError::Memory`] naming the part of the largest need, the cells where the run
/// has them and the observation where it observes, where that need exceeds `free`.
pub fn ensure_run_fits(
    blood: &PhaseNeed,
    bile: Option<&PhaseNeed>,
    cells: Option<&CellModel>,
    observe: Option<&ObserveSizes>,
    precision: Precision,
    free: u64,
    total: u64,
) -> Result<VoxelWellLinks, VoxelError> {
    let can = |phase: &PhaseNeed| !phase.fields.is_empty() && can_table_well_links(&phase.sizes);
    let need = |table| run_need(blood, bile, cells, observe, precision, table);
    let (with, without) = (need(true), need(false));
    let can_table = can(blood) || bile.is_some_and(can);
    let way = well_links_way(can_table, with.1, without.1, free, total);
    let (part, needed) = match way {
        VoxelWellLinks::Table => with,
        VoxelWellLinks::Bins => without,
    };
    fits(&part, needed, free)?;
    Ok(way)
}

/// The part of the largest need of a run ([`ensure_run_fits`]) of the blood's phase `blood` and
/// with the bile phase the bile's `bile`, the cells of the cell model `cells` where it has them and
/// its observation of the counts `observe` where it observes regions, MRI or CT, in `precision`,
/// each phase's well links read from their compact table where `table` and it holds them
/// ([`can_table_well_links`]), else found walking the bins: its name, and its need with the
/// observation's arrays in the pool's steps ([`POOL_CHUNK`]), saturating at `u64::MAX`. The first
/// of equal ones.
pub fn run_need(
    blood: &PhaseNeed,
    bile: Option<&PhaseNeed>,
    cells: Option<&CellModel>,
    observe: Option<&ObserveSizes>,
    precision: Precision,
    table: bool,
) -> (String, u64) {
    let observed = observe.map_or(String::new(), |_| format!(" and {OBSERVE_PART}"));
    let held = observe.map_or(0, observe_bytes);
    let blood_flows = blood.flows(precision, table);
    let mut parts = vec![(
        format!("{}{observed}", solve_part(Phase::Blood)),
        blood.solve,
    )];
    let mut builds = blood.build(precision, table);
    let mut steps = (blood_flows).saturating_add(blood.transports(precision, table));
    if let Some(bile) = bile {
        let beside = if blood.fields.is_empty() {
            ""
        } else {
            " beside the blood's transport flows"
        };
        parts.push((
            format!("{}{beside}{observed}", solve_part(Phase::Bile)),
            blood_flows.saturating_add(bile.solve),
        ));
        if !bile.fields.is_empty() {
            builds = builds.max(blood_flows.saturating_add(bile.build(precision, table)));
        }
        steps = (steps)
            .saturating_add(bile.flows(precision, table))
            .saturating_add(bile.transports(precision, table));
    }
    let cells_need = cells.map_or(0, |model| cells_bytes(&blood.sizes, model, precision));
    steps = steps.saturating_add(cells_need);
    let fields = (blood.fields.len()).saturating_add(bile.map_or(0, |b| b.fields.len()));
    if fields > 0 {
        let named = match bile {
            None => named_fields(blood.fields, ""),
            Some(bile) => {
                let phases = [
                    (blood.fields, " of the blood"),
                    (bile.fields, " of the bile"),
                ];
                (phases.iter().filter(|(fields, _)| !fields.is_empty()))
                    .map(|&(fields, of)| named_fields(fields, of))
                    .collect::<Vec<_>>()
                    .join(" and ")
            }
        };
        let coupled = cells.map_or(String::new(), |model| format!(" and {}", cells_part(model)));
        let (its, sweep) = if fields == 1 {
            ("its flows and its arrays", "its sweep")
        } else {
            ("their flows and their arrays", "their sweeps")
        };
        parts.push((
            format!(
                "the transport of {named}{coupled}{observed} (the build of {its}, before the \
                 depth of {sweep} is known)"
            ),
            builds.max(steps),
        ));
    }
    // The part of the largest need, the first of equal ones; its need with the observation's
    // arrays in the pool's steps.
    let (part, bytes) = (parts.into_iter())
        .reduce(|most, next| if next.1 > most.1 { next } else { most })
        .expect("the blood's solve is a part");
    (part, in_chunks(bytes.saturating_add(held)))
}

/// The device memory in bytes a run's early check ([`ensure_run_fits`]) counts for the transport
/// of the fields of the diffusions `fields` of the blood's phase alone on a plan of `sizes` in
/// `precision`, the well links read from their compact table where `table` (and it holds them)
/// else found walking the bins, with the cells of the
/// cell model `cells` and the observation of the counts `observe` where the run has them: the
/// greater of the build of the flows and of the arrays the run holds after it, with the
/// observation's arrays, in the pool's steps ([`POOL_CHUNK`]), saturating at `u64::MAX`; the
/// transport's part of [`run_need`], its solve aside.
pub fn early_need(
    sizes: &PlanSizes,
    fields: &[Diffusing],
    cells: Option<&CellModel>,
    observe: Option<&ObserveSizes>,
    precision: Precision,
    table: bool,
) -> u64 {
    let room = FlowCounts::room_with(sizes, table);
    let arrays = (phase_flows(sizes, &room, precision))
        .saturating_add(phase_transports(sizes, &room, fields, precision))
        .saturating_add(cells.map_or(0, |model| cells_bytes(sizes, model, precision)));
    let build = plan_build_bytes(sizes, &room, precision);
    // The observation holds its arrays from before the perfusion; the pool rounds the sum of its
    // buffers up to its step, once.
    in_chunks(
        build
            .max(arrays)
            .saturating_add(observe.map_or(0, observe_bytes)),
    )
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

/// How many guards of the tests' [`crate::testing::poison_freed_buffers`] live in the process:
/// while one does, a [`Buffer`] dropped sets each of its bytes to `0xff` before its memory is
/// freed, in the order of its device's stream.
pub(crate) static POISONED_FREES: AtomicUsize = AtomicUsize::new(0);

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
        if POISONED_FREES.load(Ordering::Relaxed) > 0 {
            let stream = self.device.stream();
            let (ptr, _) = self.slice.device_ptr(stream);
            // SAFETY: the buffer's `bytes` on the device, written in the stream's order after
            // every launch and copy queued before, and freed after (the slice's drop, below).
            let poisoned = unsafe {
                cudarc::driver::result::memset_d8_async(
                    ptr,
                    0xff,
                    self.bytes as usize,
                    stream.cu_stream(),
                )
            };
            // As the slice's own drop does: the context keeps the error, which its next call
            // returns.
            stream.context().record_err(poisoned);
        }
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
}
