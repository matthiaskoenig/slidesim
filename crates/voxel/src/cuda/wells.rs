//! The wells of the trees mode on a CUDA device ([`DeviceWells`]): the balls' boxes, rows and
//! sample counts and the bins of [`Wells`], as `kernels/wells.cuh` reads them, with the kernels'
//! argument ([`WellsArg`]) that points at them; and the well links of the voxels with their flows
//! ([`WellCsr`]), as the transport's sweep reads them.

use cudarc::driver::{CudaStream, DevicePtr, DeviceRepr};

use rayon::prelude::*;

use super::memory::Buffer;
use super::{CudaDevice, Real, cuda_error};
use crate::VoxelError;
use crate::fractions::SAMPLES;
use crate::transport::plan::{NONE, TransportPlan, WellLink};
use crate::wells::{BallRow, WellSizes, Wells};

/// The kernels' sources of the wells' helpers, prepended to every source that takes the wells'
/// links (after `common.cuh`, by [`wells_source`]).
const WELLS: &str = include_str!("../../kernels/wells.cuh");

// A voxel's sample count is a byte on the device as on the host.
const _: () = assert!(SAMPLES <= u8::MAX as usize);

/// The source of `kernels/wells.cuh` with the samples per voxel of the host's fractions
/// ([`SAMPLES`]) as `WELL_SAMPLES`, which the kernels' weights `inside / WELL_SAMPLES * tissue`
/// divide by.
pub(crate) fn wells_source() -> String {
    format!("#define WELL_SAMPLES {SAMPLES}u\n{WELLS}")
}

/// A ball's box and conductance as the kernels read it: `wells.cuh`'s `Ball`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct BallArg {
    /// [`crate::Well::origin`].
    origin: [u32; 3],
    /// [`crate::Well::size`].
    size: [u32; 3],
    /// The box's first row in the rows.
    rows: u64,
    /// The box's first sample count.
    samples: u64,
    /// [`crate::Well::conductance`].
    conductance: f64,
    /// [`crate::Well::weight`].
    weight: f64,
    /// [`crate::Well::node`].
    node: u32,
    /// Padding to 8 bytes.
    unused: u32,
}

/// The kernels' `Ball` holds 64 bytes.
const _: () = assert!(std::mem::size_of::<BallArg>() == 64);
const _: () = assert!(std::mem::offset_of!(BallArg, node) == 56);
const _: () = assert!(std::mem::offset_of!(BallArg, rows) == 24);
const _: () = assert!(std::mem::offset_of!(BallArg, conductance) == 40);
/// The kernels' `BallRow` holds 12 bytes.
const _: () = assert!(std::mem::size_of::<BallRow>() == 12);

// SAFETY: plain old data of the kernels' layout.
unsafe impl DeviceRepr for BallArg {}
// SAFETY: zero bits are a valid ball.
unsafe impl cudarc::driver::ValidAsZeroBits for BallArg {}
// SAFETY: plain old data of the kernels' layout (`wells.cuh`'s `BallRow`).
unsafe impl DeviceRepr for BallRow {}
// SAFETY: a byte of zero bits is a valid row.
unsafe impl cudarc::driver::ValidAsZeroBits for BallRow {}

/// The wells on the device as the kernels take them: `wells.cuh`'s `Wells`, the device addresses
/// of [`DeviceWells`]' buffers and the bins' and grid's shapes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct WellsArg {
    /// The balls.
    balls: u64,
    /// The rows of their boxes.
    rows: u64,
    /// The sample counts of their surfaces' voxels.
    samples: u64,
    /// Where each bin's balls start, and their end.
    bin_offsets: u64,
    /// The balls of each bin.
    bin_wells: u64,
    /// The voxels along an edge of a bin.
    edge: u32,
    /// The bins along x, y and z.
    bins: [u32; 3],
    /// The voxels of the grid along x, y and z.
    dims: [u32; 3],
    /// The wells.
    count: u32,
}

const _: () = assert!(std::mem::size_of::<WellsArg>() == 72);
const _: () = assert!(std::mem::offset_of!(WellsArg, edge) == 40);
const _: () = assert!(std::mem::offset_of!(WellsArg, count) == 68);

// SAFETY: plain old data of the kernels' layout.
unsafe impl DeviceRepr for WellsArg {}

/// The bytes of each buffer of [`DeviceWells`] for wells of the counts `sizes`, in the order it
/// allocates them; none without wells.
pub(crate) fn wells_buffers(sizes: &WellSizes) -> Vec<u64> {
    if sizes.wells == 0 {
        return Vec::new();
    }
    let at_least_one = |n: u64| n.max(1);
    vec![
        at_least_one(sizes.wells).saturating_mul(std::mem::size_of::<BallArg>() as u64),
        at_least_one(sizes.rows).saturating_mul(12),
        at_least_one(sizes.samples),
        (sizes.bins + 1).saturating_mul(4),
        at_least_one(sizes.binned).saturating_mul(4),
    ]
}

/// The wells' balls, rows, sample counts and bins on a device.
pub(crate) struct DeviceWells {
    /// The balls.
    balls: Buffer<BallArg>,
    /// The rows of their boxes.
    rows: Buffer<BallRow>,
    /// The sample counts of their surfaces' voxels.
    samples: Buffer<u8>,
    /// Where each bin's balls start, and their end.
    bin_offsets: Buffer<u32>,
    /// The balls of each bin.
    bin_wells: Buffer<u32>,
    /// The kernels' argument without its addresses.
    shape: WellsArg,
}

impl DeviceWells {
    /// `wells` on `device`, `None` where there are none: the buffers of [`wells_buffers`].
    ///
    /// Errors: [`VoxelError::Cuda`] where an allocation or a copy fails.
    pub(crate) fn new(device: &CudaDevice, wells: &Wells) -> Result<Option<Self>, VoxelError> {
        if wells.is_empty() {
            return Ok(None);
        }
        let balls: Vec<BallArg> = (wells.wells().iter())
            .map(|w| BallArg {
                origin: w.origin,
                size: w.size,
                rows: w.rows,
                samples: w.samples,
                conductance: w.conductance,
                weight: w.weight,
                node: w.node,
                unused: 0,
            })
            .collect();
        let bins = &wells.bins;
        let dims = wells.dims().map(|n| n as u32);
        Ok(Some(DeviceWells {
            balls: Buffer::from_host(device, &balls)?,
            rows: Buffer::from_host(device, &wells.rows)?,
            samples: Buffer::from_host(device, &wells.samples)?,
            bin_offsets: Buffer::from_host(device, &bins.offsets)?,
            bin_wells: Buffer::from_host(device, &bins.wells)?,
            shape: WellsArg {
                edge: bins.edge,
                bins: bins.dims,
                dims,
                count: wells.len() as u32,
                ..WellsArg::default()
            },
        }))
    }

    /// The kernels' argument of the wells on `stream`.
    pub(crate) fn arg(&self, stream: &CudaStream) -> WellsArg {
        // The context does not track the streams' events (`CudaDevice::open`): the address alone.
        WellsArg {
            balls: self.balls.slice.device_ptr(stream).0,
            rows: self.rows.slice.device_ptr(stream).0,
            samples: self.samples.slice.device_ptr(stream).0,
            bin_offsets: self.bin_offsets.slice.device_ptr(stream).0,
            bin_wells: self.bin_wells.slice.device_ptr(stream).0,
            ..self.shape
        }
    }
}

/// The well links of the transport's sweep on a device, each where the sweep reads it: per row
/// (a cell's slot, or a voxel, in the order the caller gives them) the links whose flow runs
/// from the node into the row's voxel, which its cell sums, in the order of the wells
/// ([`crate::Wells::for_each_covering`]); then per row of each ball's box the links whose flow
/// runs from the voxel into the node, which the node sums, in the order of the voxels
/// ([`crate::transport::plan::PlanWells::of_well_in_rows`]). Per link the index the caller gives
/// it (the sweep's: the slot of the cell it flows from) and its flow along it, positive, in
/// `REAL`: 8 bytes per link in single precision, room for every link of the problem
/// ([`crate::transport::PlanSizes::well_links`]); a link of no flow is in neither.
pub(crate) struct WellCsr<R: Real> {
    /// Where each row's links start among the links, and the end of the last.
    pub(crate) start: Buffer<u32>,
    /// The index of each link.
    pub(crate) index: Buffer<u32>,
    /// The flow of each link along it in um^3/s.
    pub(crate) flows: Buffer<R>,
    /// Where each box row's links start among the links (after every row's), by the box rows'
    /// index in [`Wells`], and the end of the last.
    pub(crate) row_start: Buffer<u32>,
    /// Whether some link of each well flows into its node: the wells whose node sums its
    /// ball's rows.
    pub(crate) into_node: Vec<bool>,
}

/// The end of a well link a row of a [`WellCsr`] sums it at: the voxel (a row of the voxels)
/// or the node (a row of a ball's box).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LinkEnd {
    /// The link's flow runs into its voxel.
    Voxel,
    /// The link's flow runs into its node.
    Node,
}

/// A capacity error of `count` well links, beyond what a 32-bit index holds.
fn too_many_links(count: u64) -> VoxelError {
    VoxelError::Capacity {
        what: "well links",
        count,
        limit: u64::from(u32::MAX),
        within: "a 32-bit index holds",
    }
}

/// The rows of a [`WellCsr`] a thread of the pool builds at once.
const ROWS_CHUNK: usize = 1 << 14;

/// The chunks of rows (or the wells) per worker a [`WellCsr`] builds on the host before it
/// copies their links to the device.
const BATCH_PER_THREAD: usize = 4;

/// The most workers whose chunks make up a batch of a [`WellCsr`], whatever the threads of the
/// pool: the host holds the links of at most `BATCH_WORKERS * BATCH_PER_THREAD * ROWS_CHUNK`
/// rows (2^21) at a time, about 80 MB at set 1000's 3.35 links per voxel and 12 bytes per link
/// while they are built, then of at most `BATCH_WORKERS * BATCH_PER_THREAD` wells (128), not
/// all of them. A batch's size changes only how the links are grouped
/// on their way to the device, not where they land: the table is the same bits on any threads.
const BATCH_WORKERS: usize = 32;

/// The links of a [`WellCsr`] as they are copied to the device: its index and flow buffers of
/// room for `capacity` links, filled from `at` on.
struct LinkSink<R: Real> {
    /// The index of each link.
    index: Buffer<u32>,
    /// The flow of each link.
    flows: Buffer<R>,
    /// The links copied so far.
    at: u64,
    /// The links the buffers hold.
    capacity: u64,
}

impl<R: Real> LinkSink<R> {
    /// Copies the links of the indices `index` and flows `flows` (as many) after those copied so
    /// far.
    ///
    /// Errors: [`VoxelError::Capacity`] where they pass the capacity, the count the links found
    /// so far (at least that many); [`VoxelError::Cuda`] where a copy fails.
    fn append(
        &mut self,
        device: &CudaDevice,
        index: &[u32],
        flows: &[R],
    ) -> Result<(), VoxelError> {
        debug_assert_eq!(index.len(), flows.len());
        if index.is_empty() {
            return Ok(());
        }
        let end = self.at + index.len() as u64;
        if end > self.capacity {
            return Err(VoxelError::Capacity {
                what: "well links",
                count: end,
                limit: self.capacity,
                within: "the problem's well links",
            });
        }
        let range = self.at as usize..end as usize;
        let stream = device.stream();
        (stream.memcpy_htod(index, &mut self.index.slice.slice_mut(range.clone())))
            .map_err(|e| cuda_error("the well links' indices to the device", e))?;
        (stream.memcpy_htod(flows, &mut self.flows.slice.slice_mut(range)))
            .map_err(|e| cuda_error("the well links' flows to the device", e))?;
        self.at = end;
        Ok(())
    }
}

impl<R: Real> WellCsr<R> {
    /// The links of the wells of `plan` on `device`, `None` without wells: a row per voxel of
    /// `rows` (none for [`NONE`]), each link's index `index` of the link and the end it flows
    /// into, found on the host per chunk of rows and per well on the threads of the rayon pool,
    /// the flows the plan's ([`crate::transport::TransportPlan`]'s well links) rounded to `R`,
    /// in room for the `capacity` links the device holds (the problem's), the rest 0. The host
    /// builds a batch of chunks (or wells) at a time ([`BATCH_WORKERS`]) and copies its links
    /// to the device before the next: it never holds all the links, which on set 1000 trees at
    /// 100 um (6.7e8 links, 12 to 20 bytes each while built) would take several GB.
    ///
    /// Errors: [`VoxelError::Capacity`] for more links than `capacity` or a 32-bit index holds;
    /// [`VoxelError::Cuda`] where an allocation or a copy fails.
    pub(crate) fn of_plan(
        plan: &TransportPlan,
        capacity: u64,
        device: &CudaDevice,
        rows: &[u32],
        index: impl Fn(&WellLink, LinkEnd) -> u32 + Sync,
    ) -> Result<Option<WellCsr<R>>, VoxelError> {
        let Some(wells) = &plan.wells else {
            return Ok(None);
        };
        if capacity >= u64::from(u32::MAX) {
            return Err(too_many_links(capacity));
        }
        let mut sink = LinkSink {
            index: Buffer::zeros(device, capacity as usize)?,
            flows: Buffer::zeros(device, capacity as usize)?,
            at: 0,
            capacity,
        };
        let batch = rayon::current_num_threads().clamp(1, BATCH_WORKERS) * BATCH_PER_THREAD;
        // The links into the rows' voxels, chunk by chunk in the order of the rows.
        let mut start = Vec::with_capacity(rows.len() + 1);
        start.push(0u32);
        for rows in rows.chunks(ROWS_CHUNK * batch) {
            let chunks: Vec<(Vec<u32>, Vec<u32>, Vec<R>)> = (rows.par_chunks(ROWS_CHUNK))
                .map(|chunk| {
                    let mut counts = Vec::with_capacity(chunk.len());
                    let (mut ix, mut qs) = (Vec::new(), Vec::new());
                    for &v in chunk {
                        let before = ix.len();
                        if v != NONE && plan.voxel_cell[v as usize] != NONE {
                            wells.of_voxel(v as usize, plan.tissue[v as usize], |link| {
                                if link.q > 0.0 {
                                    ix.push(index(&link, LinkEnd::Voxel));
                                    qs.push(R::from_f64(link.q));
                                }
                            });
                        }
                        counts.push((ix.len() - before) as u32);
                    }
                    (counts, ix, qs)
                })
                .collect();
            for (counts, ix, qs) in chunks {
                // Within the capacity, below `u32::MAX`, once appended.
                sink.append(device, &ix, &qs)?;
                let mut at = *start.last().expect("the first start");
                for n in counts {
                    at += n;
                    start.push(at);
                }
            }
        }
        let start = Buffer::from_host(device, &start)?;
        // The links out of the voxels into the nodes, per row of each ball's box in the order of
        // the wells, one box after the other.
        let well_list = wells.wells.wells();
        let mut row_start = Vec::with_capacity(wells.wells.rows.len() + 1);
        let mut into_node = Vec::with_capacity(well_list.len());
        let mut at = sink.at as u32;
        for first in (0..well_list.len()).step_by(batch) {
            let last = (first + batch).min(well_list.len());
            let balls: Vec<(Vec<u32>, Vec<u32>, Vec<R>)> = (first..last)
                .into_par_iter()
                .map(|w| {
                    let mut counts = vec![0u32; wells.box_rows(w)];
                    let (mut ix, mut qs) = (Vec::new(), Vec::new());
                    wells.of_well_in_rows(w, &plan.tissue, |row, link| {
                        if link.q < 0.0 {
                            counts[row] += 1;
                            ix.push(index(&link, LinkEnd::Node));
                            qs.push(R::from_f64(-link.q));
                        }
                    });
                    (counts, ix, qs)
                })
                .collect();
            for (w, (counts, ix, qs)) in (first..).zip(balls) {
                assert_eq!(
                    well_list[w].rows as usize,
                    row_start.len(),
                    "the rows of well {w}"
                );
                sink.append(device, &ix, &qs)?;
                for n in counts {
                    row_start.push(at);
                    at += n;
                }
                into_node.push(!ix.is_empty());
            }
        }
        row_start.push(at);
        let row_start = Buffer::from_host(device, &row_start)?;
        Ok(Some(WellCsr {
            start,
            index: sink.index,
            flows: sink.flows,
            row_start,
            into_node,
        }))
    }
}
