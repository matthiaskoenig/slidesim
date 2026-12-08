//! The wells of the trees mode on a CUDA device ([`DeviceWells`]): the balls' boxes, rows and
//! sample counts and the bins of [`Wells`], as `kernels/wells.cuh` reads them, with the kernels'
//! argument ([`WellsArg`]) that points at them; and the well links in compressed rows
//! ([`WellCsr`]), as the perfusion's operator and the transport's sweep read them.

use cudarc::driver::{CudaStream, DevicePtr, DeviceRepr};

use super::CudaDevice;
use super::memory::Buffer;
use crate::VoxelError;
use crate::fractions::SAMPLES;
use crate::wells::{BallRow, WellSizes, Wells};

/// The kernels' sources of the wells' helpers, prepended to every source that takes the wells'
/// links (after `common.cuh` and [`super::REDUCE`], whose `TreeStack` its ball sums combine the
/// rows with, by [`wells_source`]).
const WELLS: &str = include_str!("../../kernels/wells.cuh");

// A voxel's sample count is a byte on the device as on the host.
const _: () = assert!(SAMPLES <= u8::MAX as usize);

/// The bits of a voxel's link's entry below its well (`wells.cu`'s `INSIDE_BITS`): the voxel's
/// samples inside the well's ball ([`WellCsr`]).
pub(crate) const INSIDE_BITS: u32 = 8;
const _: () = assert!(SAMPLES < 1 << INSIDE_BITS);

/// The source of `kernels/wells.cuh` with the samples per voxel of the host's fractions
/// ([`SAMPLES`]) as `WELL_SAMPLES`, which the kernels' weights `inside / WELL_SAMPLES * tissue`
/// divide by.
pub(crate) fn wells_source() -> String {
    format!("#define WELL_SAMPLES {SAMPLES}u\n{WELLS}")
}

/// How a solve on CUDA comes by the wells' links, the perfusion's (the voxels' links in
/// `WellCsr`, [`crate::WellSizes::links`]) and the transport's sweep's (the links whose flow
/// runs, [`crate::transport::DeviceFlows::stores_well_links`]), each way with the same bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WellLinks {
    /// Found from the balls at each use.
    FromBalls,
    /// Stored where the card has room for them (the transport's wherever it has, with a tenth
    /// of it free, [`crate::cuda::memory::stores_well_links`]; the perfusion's within its bytes
    /// per voxel too), else found from the balls: a run's way.
    WhereKept,
    /// Stored wherever they fit 32 bits and the solve with them fits the card, whether or not
    /// the solve keeps them: for the tests of the paths no run takes.
    Stored,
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

/// The well links of the voxels or of the transport's slots in compressed rows on a device: row
/// `r`'s links are `index[start[r]..start[r + 1]]`, a 32-bit entry each, 4 bytes per link and per
/// row.
///
/// - The perfusion's (`crate::perfusion`'s CUDA solve), built from the balls: per voxel the
///   links of the balls that hold a sample of it, in the order of the wells
///   ([`crate::Wells::for_each_covering`]), each `well << 8 | inside` with `inside` the voxel's
///   samples inside the ball (at most [`SAMPLES`]): the conductance `G w / W` follows from them
///   and the voxel's tissue fraction as on the host.
/// - The transport's ([`crate::transport::DeviceFlows::build`]), built from the perfusion's
///   pressures: per slot of the sweep the links whose flow runs from the node into the slot's
///   tissue cell, in the order of the wells, each the slot of the node; then, after every slot's,
///   per segment of each row of each ball's box ([`crate::wells::segments`]) the links whose
///   flow runs from the voxel into the node, in the order of the voxels, each the slot of the
///   voxel, which the segments' own starts find (`FlowWells::segment_start`). A link of no
///   flow is in neither; the flows are beside the links (`FlowWells::flow`).
pub(crate) struct WellCsr {
    /// Where each row's links start among the links, and the end of the last.
    pub(crate) start: Buffer<u32>,
    /// The entry of each link.
    pub(crate) index: Buffer<u32>,
}
