//! The wells of the trees mode on a CUDA device ([`DeviceWells`]): the balls' boxes, rows and
//! sample counts and the bins of [`Wells`], as `kernels/wells.cuh` reads them, with the kernels'
//! argument ([`WellsArg`]) that points at them; and the compact table of the voxels' well links
//! ([`CompactLinks`]), as the perfusion's operator and the transport's sweep read them.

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

/// The source of `kernels/wells.cuh` with the samples per voxel of the host's fractions
/// ([`SAMPLES`]) as `WELL_SAMPLES`, which the kernels' weights `inside / WELL_SAMPLES * tissue`
/// divide by.
pub(crate) fn wells_source() -> String {
    format!("#define WELL_SAMPLES {SAMPLES}u\n{WELLS}")
}

/// How the perfusion's solve on CUDA comes by the wells' links: from their compact table
/// (`CompactLinks`, [`crate::WellSizes::links`]) or walking the bins of the wells' balls at each
/// use, each way with the same bits. The transport's sweep takes the way of its run
/// ([`contracts::VoxelWellLinks`], [`crate::transport::DeviceFlows::build`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WellLinks {
    /// A run's way: the table where the solve with it leaves a tenth of the card free and the
    /// table holds the wells ([`crate::cuda::memory::table_fits`], `table_holds`), else the
    /// bins.
    Fit,
    /// The table wherever the solve with it fits the card, for the tests of a way.
    Table,
    /// The bins walked, for the tests of a way.
    Bins,
}

/// A ball's box and conductance as the kernels read it: `wells.cuh`'s `Ball`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct BallArg {
    /// [`crate::Well::origin`].
    pub(crate) origin: [u32; 3],
    /// [`crate::Well::size`].
    pub(crate) size: [u32; 3],
    /// The box's first row in the rows.
    rows: u64,
    /// The box's first sample count.
    samples: u64,
    /// [`crate::Well::conductance`].
    pub(crate) conductance: f64,
    /// [`crate::Well::weight`].
    pub(crate) weight: f64,
    /// [`crate::Well::node`].
    pub(crate) node: u32,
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
    /// Where each bin's balls start, and their end, 64-bit each.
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
        (sizes.bins + 1).saturating_mul(8),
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
    bin_offsets: Buffer<u64>,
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

    /// The balls as the device holds them, for a readback of what the kernels read.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    pub(crate) fn balls(&self, device: &CudaDevice) -> Result<Vec<BallArg>, VoxelError> {
        let mut balls = vec![BallArg::default(); self.shape.count as usize];
        (device.stream().memcpy_dtoh(&self.balls.slice, &mut balls))
            .map_err(|e| super::cuda_error("the wells' balls from the device", e))?;
        device.synchronize()?;
        Ok(balls)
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

/// The bits of an entry of the compact table of the well links below its well ([`CompactLinks`],
/// `wells.cuh`'s `LINK_INSIDE_BITS`): the samples of the link's voxel inside the well's ball.
pub(crate) const LINK_INSIDE_BITS: u32 = 8;
const _: () = assert!(SAMPLES < 1 << LINK_INSIDE_BITS);

/// The most wells whose links a compact table holds ([`CompactLinks`]): a link's well is held in
/// the 24 bits above [`LINK_INSIDE_BITS`]. Set 1000 trees has 3003 wells, set 10000 about ten
/// times as many.
pub(crate) const LINK_WELLS_MAX: u64 = 1 << (32 - LINK_INSIDE_BITS);

/// Whether a compact table holds the links of `wells` wells ([`LINK_WELLS_MAX`]): where it does
/// not, the links are found walking the balls' bins at each use, with the same bits.
pub(crate) fn table_holds(wells: u64) -> bool {
    wells < LINK_WELLS_MAX
}

/// The refusal of a compact table of the links of `wells` wells where it cannot hold them
/// ([`table_holds`]), which its builders check before they allocate.
///
/// Errors: [`VoxelError::Capacity`] for [`LINK_WELLS_MAX`] wells or more.
pub(crate) fn check_table(wells: u64) -> Result<(), VoxelError> {
    match table_holds(wells) {
        true => Ok(()),
        false => Err(VoxelError::Capacity {
            what: "wells of a compact table of well links".into(),
            count: wells,
            limit: LINK_WELLS_MAX - 1,
            within: "the 24 bits of a link's entry above its samples hold",
        }),
    }
}

/// A compact table of well links on a device: row `r`'s links are the entries
/// `entry[start[r]..start[r + 1]]`, 64-bit starts, so that no count of links is bound to 32 bits,
/// and a 32-bit entry per link, its well above [`LINK_INSIDE_BITS`] and its voxel's samples inside
/// the well's ball below: 8 bytes per row and 4 per link. A link's conductance `G w / W` follows
/// from its ball and its voxel's tissue fraction, and its flow from the pressures, at each use
/// (`kernels/wells.cu`, `kernels/sweep.cu`), with the bits of the links found from the balls.
///
/// - The perfusion's, where its solve keeps it ([`crate::perfusion::cuda::compact_links`]): a
///   row per voxel, the links of the wells whose balls hold a sample of it, in the order of the
///   wells ([`crate::Wells::for_each_covering`]).
/// - The transport's sweep's ([`crate::transport::DeviceFlows::build`]): a row per slot of the
///   sweep, a tissue cell's its voxel's links as the perfusion's, a node's none, so that the
///   cells of a wavefront read their rows side by side (a row per voxel, read through each slot's
///   voxel, took a step on set 1000 trees at 100 um of 247.7 ms in place of 138.2).
pub(crate) struct CompactLinks {
    /// Where each row's links start among the links, and the end of the last.
    pub(crate) start: Buffer<u64>,
    /// The entry of each link.
    pub(crate) entry: Buffer<u32>,
}

#[cfg(test)]
mod tests {
    use super::{LINK_WELLS_MAX, check_table, table_holds};
    use crate::VoxelError;

    #[test]
    fn a_compact_table_holds_the_links_of_fewer_than_2_pow_24_wells() {
        assert_eq!(LINK_WELLS_MAX, 1 << 24);
        assert!(table_holds(LINK_WELLS_MAX - 1));
        assert!(!table_holds(LINK_WELLS_MAX));
        assert!(check_table(LINK_WELLS_MAX - 1).is_ok());
        match check_table(LINK_WELLS_MAX) {
            Err(VoxelError::Capacity { count, limit, .. }) => {
                assert_eq!((count, limit), (1 << 24, (1 << 24) - 1));
            }
            other => panic!("not refused as past the table's capacity: {other:?}"),
        }
    }
}
