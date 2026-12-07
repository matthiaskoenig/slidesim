//! The multiscale images of a run at an output time made on a CUDA device ([`Pyramid`]) and
//! copied to the host while the sweep steps on: the levels of the store
//! ([`contracts::level_dims`]) of a field from the values of the slots ([`Pyramid::levels`]), or
//! of an image from a level 0 written on the device ([`Pyramid::image`]), each the bits of the
//! host's [`crate::store::multiscale::coarse_levels`] (`kernels/pyramid.cu`).

use std::sync::{Arc, Mutex};

use contracts::Precision;
use cudarc::driver::{CudaFunction, DeviceRepr, PushKernelArg};

use super::PendingLevels;
use super::device_plan::address;
use crate::VoxelError;
use crate::cuda::download::Downloads;
use crate::cuda::memory::Buffer;
use crate::cuda::{CudaDevice, cuda_error, linear};
use crate::observe::ImageWeight;

/// The source of the pyramid's kernels, compiled per precision.
const SOURCE: &str = include_str!("../../kernels/pyramid.cu");

/// The threads of a block of the pyramid's kernels (`pyramid.cu`'s `PYRAMID_THREADS`).
const PYRAMID_THREADS: u32 = 256;

/// The arguments of the kernel `top`: `pyramid.cu`'s `Top`, field for field, every field 8
/// bytes; an address of 0 for a level not written.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct TopArg {
    u: u64,
    in0: u64,
    slot: u64,
    word: u64,
    share: f64,
    plain: u64,
    nx: u64,
    ny: u64,
    nz: u64,
    out0: u64,
    out1: u64,
    out2: u64,
    v2: u64,
    w2: u64,
}

// The kernel's `Top` holds 14 fields of 8 bytes.
const _: () = assert!(std::mem::size_of::<TopArg>() == 14 * 8);

// SAFETY: plain old data of the kernel's `Top`, field for field.
unsafe impl DeviceRepr for TopArg {}

/// The voxels of a level of `dims`.
fn voxels(dims: &[usize; 3]) -> usize {
    dims.iter().product()
}

/// The multiscale images of a run on a CUDA device, one at a time: every level as `float` one
/// after the other, and the means and weights in double of the levels from 2 that another
/// follows, in the order of [`crate::cuda::memory::output_buffers`]; the voxels' slots and the
/// slots' words are the flows' ([`super::device_plan::Flows::voxel_slots`]). The run's one
/// pyramid, held by its flows: it makes the levels of every field, every cell state and the
/// observation's images at an output time one after the other ([`Pyramid::levels`],
/// [`Pyramid::image`]), each on the engine's stream once the copies before have read the levels
/// it overwrites, and copied to the host on the device's stream of the copies ([`Downloads`]).
pub(crate) struct Pyramid {
    /// The device.
    device: CudaDevice,
    /// The slot of each voxel of level 0, [`super::plan::NONE`] where it is no cell: the device
    /// address of the flows' map.
    slot: u64,
    /// The word of each slot (a tissue cell's its tissue fraction's bits): the device address of
    /// the flows' words.
    word: u64,
    /// The copies to the host.
    downloads: Arc<Downloads>,
    /// The voxels along x, y and z of each level, finest first, each the one before halved.
    levels: Vec<[usize; 3]>,
    /// Where each level starts in `out`, and the end of the last.
    offsets: Vec<usize>,
    /// Where the means and weights of each level from 2 that another follows start in theirs,
    /// level `k`'s at `kept[k - 2]`.
    kept: Vec<usize>,
    /// Every level as `float`.
    out: Buffer<f32>,
    /// The means of the levels kept in double.
    means: Buffer<f64>,
    /// The weights of the levels kept in double.
    weights: Buffer<f64>,
    /// The kernel of levels 0, 1 and 2.
    top: CudaFunction,
    /// The kernel of a level from the one before.
    coarser: CudaFunction,
    /// Held while an image is made: the images of threads sharing the pyramid one after the
    /// other, each its level 0 written, its levels made and its copy queued together.
    busy: Mutex<()>,
}

impl Pyramid {
    /// The images of the levels `levels` (finest first, each the one before halved rounding up)
    /// of fields of values in `precision`, the slot of each voxel of level 0 at the device
    /// address `slot` and the word of each slot at `word` (buffers which outlive the pyramid),
    /// its buffers allocated and its kernels compiled.
    ///
    /// Errors: [`VoxelError::Cuda`] where NVRTC or the driver fail.
    pub(crate) fn new(
        device: &CudaDevice,
        precision: Precision,
        levels: Vec<[usize; 3]>,
        slot: u64,
        word: u64,
    ) -> Result<Pyramid, VoxelError> {
        let threads = format!("-DPYRAMID_THREADS={PYRAMID_THREADS}");
        let module = device.module("pyramid", SOURCE, precision, &[threads.as_str()])?;
        let mut offsets = vec![0];
        for dims in &levels {
            offsets.push(offsets.last().unwrap() + voxels(dims));
        }
        let mut kept = vec![0];
        for dims in levels.iter().take(levels.len().saturating_sub(1)).skip(2) {
            kept.push(kept.last().unwrap() + voxels(dims));
        }
        let held = *kept.last().unwrap();
        Ok(Pyramid {
            device: device.clone(),
            slot,
            word,
            downloads: device.downloads()?,
            out: Buffer::zeros(device, *offsets.last().unwrap())?,
            means: Buffer::zeros(device, held)?,
            weights: Buffer::zeros(device, held)?,
            levels,
            offsets,
            kept,
            top: module.function("top")?,
            coarser: module.function("coarser")?,
            busy: Mutex::new(()),
        })
    }

    /// The levels from `first` on of the field of the values at the device address `u` (one in
    /// the precision's `REAL` per slot) and the porosity `porosity`: level 0 the value of each
    /// voxel's slot, NaN where it is no cell, each coarse level weighted by the voxels' blood
    /// volume fractions `porosity * tissue`; made on the engine's stream after what is queued on
    /// it, once the copies before have read the last levels, and copied to the host on the
    /// stream of the copies, which the engine's stream does not wait for.
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch, the copy or the allocation of its host buffer
    /// fails.
    pub(crate) fn levels(
        &self,
        u: u64,
        porosity: f64,
        first: usize,
    ) -> Result<PendingLevels, VoxelError> {
        let _busy = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        self.downloads.order_after_copies(self.device.stream())?;
        self.make(u, 0, porosity, false, first)
    }

    /// The levels from `first` on of an image whose level 0 `write` queues on the engine's stream
    /// into the device address it is given (a `float` per voxel of level 0, `f32::NAN` where it
    /// has no value), once the copies before have read the last levels: each coarse level the
    /// mean of its block weighted per `weight`, by the voxels' share of `porosity * tissue`
    /// ([`ImageWeight::Blood`]) or of `(1 - porosity) * tissue` ([`ImageWeight::Cells`]) of
    /// their slots' words, none where a voxel is no cell, or plainly ([`ImageWeight::Plain`]);
    /// the bits of [`crate::observe::Observation::image_levels`] of the same level 0, where a
    /// weighted image is NaN in every voxel that is no cell. Copied to the host as
    /// [`Pyramid::levels`]' are.
    ///
    /// Errors: those of `write`; [`VoxelError::Cuda`] where a launch, the copy or the allocation
    /// of its host buffer fails.
    pub(crate) fn image(
        &self,
        weight: ImageWeight,
        porosity: f64,
        first: usize,
        write: impl FnOnce(u64) -> Result<(), VoxelError>,
    ) -> Result<PendingLevels, VoxelError> {
        let _busy = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        let stream = self.device.stream();
        self.downloads.order_after_copies(stream)?;
        let level0 = address(&self.out, stream);
        write(level0)?;
        let (share, plain) = match weight {
            ImageWeight::Blood => (porosity, false),
            ImageWeight::Cells => (1.0 - porosity, false),
            ImageWeight::Plain => (0.0, true),
        };
        self.make(0, level0, share, plain, first)
    }

    /// The levels from `first` on of the field of the values at `u`, or of the image whose level
    /// 0 is at `in0` (`u` 0), weighted by `share` of the tissue fractions or `plain`, made and
    /// copied ([`Pyramid::levels`], [`Pyramid::image`]): the engine's stream ordered after the
    /// copies before by the caller.
    fn make(
        &self,
        u: u64,
        in0: u64,
        share: f64,
        plain: bool,
        first: usize,
    ) -> Result<PendingLevels, VoxelError> {
        let stream = self.device.stream();
        let n = self.levels.len();
        debug_assert!(first < n);
        let out = address(&self.out, stream);
        let level = |k: usize| out + 4 * self.offsets[k] as u64;
        let (means, weights) = (address(&self.means, stream), address(&self.weights, stream));
        let kept = |k: usize| 8 * self.kept[k - 2] as u64;
        let [nx, ny, nz] = self.levels[0];
        let top = TopArg {
            u,
            in0,
            slot: self.slot,
            word: self.word,
            share,
            plain: u64::from(plain),
            nx: nx as u64,
            ny: ny as u64,
            nz: nz as u64,
            // An image's level 0 is written already.
            out0: if first == 0 && in0 == 0 { level(0) } else { 0 },
            out1: if n > 1 && first <= 1 { level(1) } else { 0 },
            out2: if n > 2 && first <= 2 { level(2) } else { 0 },
            v2: if n > 3 { means + kept(2) } else { 0 },
            w2: if n > 3 { weights + kept(2) } else { 0 },
        };
        let quarter = [nx, ny, nz].map(|d| d.div_ceil(2).div_ceil(2));
        let mut builder = stream.launch_builder(&self.top);
        builder.arg(&top);
        // SAFETY: the argument is the kernel's `Top`; its buffers hold every value it reads and
        // writes (the levels at their offsets, the means and weights of level 2 where another
        // follows it), alive while the pyramid is; `u` the caller's values of every slot the
        // slots name or `in0` level 0 of `out`, and `word` and `slot` the flows' words of every
        // slot and slot per voxel of level 0.
        unsafe { builder.launch(linear(voxels(&quarter), PYRAMID_THREADS)) }
            .map_err(|e| cuda_error("the kernel top", e))?;
        for k in 2..n.saturating_sub(1) {
            let [nx, ny, nz] = self.levels[k].map(|d| d as u64);
            let (v, w) = (means + kept(k), weights + kept(k));
            let next = k + 2 < n;
            let (cv, cw) = if next {
                (means + kept(k + 1), weights + kept(k + 1))
            } else {
                (0, 0)
            };
            let to = level(k + 1);
            let mut builder = stream.launch_builder(&self.coarser);
            builder
                .arg(&v)
                .arg(&w)
                .arg(&nx)
                .arg(&ny)
                .arg(&nz)
                .arg(&to)
                .arg(&cv)
                .arg(&cw);
            // SAFETY: the arguments are the kernel's, in number, type and order; level `k`'s
            // means and weights and level `k + 1`'s are within their buffers, and `to` is level
            // `k + 1` of `out`.
            unsafe { builder.launch(linear(voxels(&self.levels[k + 1]), PYRAMID_THREADS)) }
                .map_err(|e| cuda_error("the kernel coarser", e))?;
        }
        let start = self.offsets[first];
        let len = self.offsets[n] - start;
        let download = self.downloads.copy(stream, level(first), len)?;
        let lens = self.levels[first..].iter().map(voxels).collect();
        Ok(PendingLevels::copied(first, download, lens))
    }
}

impl Drop for Pyramid {
    fn drop(&mut self) {
        // The buffers are freed on the engine's stream once the copies have read them; a failure
        // is the stream's, which the next use of the device reports.
        let _ = self.downloads.order_after_copies(self.device.stream());
    }
}
