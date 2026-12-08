//! The multiscale images of a run at an output time made on a CUDA device ([`Pyramid`]) up to
//! the alignment ([`ALIGN_LEVELS`]) and copied to the host as they are made while the sweep steps
//! on: the levels of the store ([`contracts::level_dims`]) of a field from the values of the slots
//! ([`Pyramid::levels`]), or of an image from a level 0 written on the device
//! ([`Pyramid::image`]), each the bits of the host's
//! [`crate::store::multiscale::coarse_levels`] (`kernels/pyramid.cu`); the coarser levels made on
//! the host from level [`ALIGN_LEVELS`]'s means and weights in double
//! ([`crate::store::multiscale::levels_past`], [`Layout::read`]).

use std::sync::{Arc, Mutex};

use contracts::Precision;
use cudarc::driver::{CudaFunction, DeviceRepr, PushKernelArg};
use rayon::prelude::*;

use super::PendingLevels;
use super::device_plan::address;
use crate::VoxelError;
use crate::cells::PhaseShares;
use crate::cuda::download::{Downloads, Sink, copied};
use crate::cuda::memory::Buffer;
use crate::cuda::{CudaDevice, cuda_error, linear};
use crate::observe::ImageWeight;
use crate::partition::ALIGN_LEVELS;
use crate::store::multiscale::{self, Level};

/// The source of the pyramid's kernels, compiled per precision.
const SOURCE: &str = include_str!("../../kernels/pyramid.cu");

/// The threads of a block of the kernel `level_zero` (`pyramid.cu`'s `PYRAMID_THREADS`).
const PYRAMID_THREADS: u32 = 256;

/// The threads of a block of the kernel `coarse`, a voxel of level 1 each of the block of a voxel
/// of level [`ALIGN_LEVELS`] (`pyramid.cu`'s `COARSE_THREADS`).
const COARSE_THREADS: u32 = 1 << (3 * (ALIGN_LEVELS - 1));

/// The voxels of level `l` (1 to [`ALIGN_LEVELS`]) of a block of the kernel `coarse`.
const fn block_voxels(l: usize) -> usize {
    1 << (3 * (ALIGN_LEVELS - l))
}

/// Where the voxels of level `l` of a block start in its record, level 1 first (`pyramid.cu`'s
/// `block_start`).
const fn block_start(l: usize) -> usize {
    let mut start = 0;
    let mut k = 1;
    while k < l {
        start += block_voxels(k);
        k += 1;
    }
    start
}

/// Where the mean and the weight in double of level [`ALIGN_LEVELS`] start in a block's record:
/// the even value after its levels' voxels (`pyramid.cu`'s `RECORD_DOUBLES`).
const RECORD_DOUBLES: usize = block_start(ALIGN_LEVELS + 1).next_multiple_of(2);

/// The values of `f32` of a block's record (`pyramid.cu`'s `PYRAMID_RECORD`): the voxels of levels
/// 1 to [`ALIGN_LEVELS`] of the block of a voxel of level [`ALIGN_LEVELS`], then that voxel's
/// mean and weight in double. 590 floats, 2360 bytes.
pub(crate) const RECORD_FLOATS: usize = RECORD_DOUBLES + 4;

/// The blocks of the kernel `coarse` whose records a half of the staging buffer holds: a launch
/// of the kernel and a copy to the host per chunk of as many blocks, the kernel of a chunk
/// writing one half while the other's copy runs (604 KB a half).
pub(crate) const STAGE_BLOCKS: usize = 256;

/// The values of `f32` of the staging buffer of the records of the levels `levels` (finest
/// first, each the one before halved rounding up; none for an image of one level): two halves of
/// at most [`STAGE_BLOCKS`] records.
pub(crate) fn stage_floats(levels: &[[usize; 3]]) -> usize {
    match levels {
        [] | [_] => 0,
        [dims, ..] => {
            let blocks = voxels(&dims.map(|n| n.div_ceil(1 << ALIGN_LEVELS)));
            2 * STAGE_BLOCKS.min(blocks) * RECORD_FLOATS
        }
    }
}

/// The arguments of the kernel `coarse`: `pyramid.cu`'s `Coarse`, field for field, every field 8
/// bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct CoarseArg {
    in0: u64,
    slot: u64,
    word: u64,
    share: f64,
    plain: u64,
    dims: [[u64; 3]; ALIGN_LEVELS + 1],
    first: u64,
    records: u64,
}

// The kernel's `Coarse` holds 7 + 3 (ALIGN_LEVELS + 1) fields of 8 bytes.
const _: () = assert!(std::mem::size_of::<CoarseArg>() == (7 + 3 * (ALIGN_LEVELS + 1)) * 8);

// SAFETY: plain old data of the kernel's `Coarse`, field for field.
unsafe impl DeviceRepr for CoarseArg {}

/// The voxels of a level of `dims`.
fn voxels(dims: &[usize; 3]) -> usize {
    dims.iter().product()
}

/// The dims of levels 0 to [`ALIGN_LEVELS`] of a level 0 of `dims`, each the one before halved
/// rounding up: those of an image's levels, and past its last those a block of `coarse` makes.
fn aligned_dims(dims: [usize; 3]) -> [[usize; 3]; ALIGN_LEVELS + 1] {
    let mut all = [dims; ALIGN_LEVELS + 1];
    for k in 1..=ALIGN_LEVELS {
        all[k] = all[k - 1].map(|d| d.div_ceil(2));
    }
    all
}

/// Where the levels of an image of the levels `levels` (finest first) from `first` on lie in the
/// host buffer of their download ([`Pyramid`]): with more than one level the records of the
/// blocks of the kernel `coarse` ([`RECORD_FLOATS`] each, in the order of the voxels of level
/// [`ALIGN_LEVELS`]), then level 0 where `first` is 0.
pub(crate) struct Layout {
    /// The voxels along x, y and z of each level, finest first.
    levels: Vec<[usize; 3]>,
    /// The first level.
    first: usize,
}

impl Layout {
    /// The records' values in the host buffer, 0 for an image of one level.
    fn records(&self) -> usize {
        match self.levels.len() {
            1 => 0,
            _ => voxels(&aligned_dims(self.levels[0])[ALIGN_LEVELS]) * RECORD_FLOATS,
        }
    }

    /// The values of the host buffer.
    fn len(&self) -> usize {
        self.records()
            + if self.first == 0 {
                voxels(&self.levels[0])
            } else {
                0
            }
    }

    /// The levels from the first on, finest first, each a value per voxel of its level in the
    /// order of [`crate::Grid::index`] over its dims, from the host buffer `values`: level 0 as
    /// copied, levels 1 to [`ALIGN_LEVELS`] placed from the blocks' records, and the levels past
    /// [`ALIGN_LEVELS`] made from its means and weights ([`multiscale::levels_past`]), on the
    /// threads of the rayon pool it is called in.
    pub(crate) fn read(&self, values: &[f32]) -> Vec<Vec<f32>> {
        let n = self.levels.len();
        let top = ALIGN_LEVELS.min(n - 1);
        let dims = aligned_dims(self.levels[0]);
        let records = &values[..self.records()];
        let mut levels = Vec::with_capacity(n - self.first);
        if self.first == 0 {
            levels.push(copied(&values[records.len()..self.len()]));
        }
        for k in self.first.max(1)..=top {
            levels.push(placed(records, &dims, k));
        }
        if n - 1 > ALIGN_LEVELS {
            let double = |b: usize, at: usize| {
                let word = |w: usize| values[b * RECORD_FLOATS + RECORD_DOUBLES + w].to_ne_bytes();
                let [a, c] = [word(at), word(at + 1)];
                f64::from_ne_bytes([a[0], a[1], a[2], a[3], c[0], c[1], c[2], c[3]])
            };
            let blocks = 0..voxels(&dims[ALIGN_LEVELS]);
            let level = Level {
                dims: dims[ALIGN_LEVELS],
                values: blocks
                    .clone()
                    .into_par_iter()
                    .map(|b| double(b, 0))
                    .collect(),
                weights: blocks.into_par_iter().map(|b| double(b, 2)).collect(),
            };
            let past = multiscale::levels_past(&level, &self.levels[ALIGN_LEVELS + 1..]);
            let skip = self.first.saturating_sub(ALIGN_LEVELS + 1);
            levels.extend(
                past.into_iter()
                    .skip(skip)
                    .map(|level| (level.values.par_iter()).map(|&v| v as f32).collect()),
            );
        }
        levels
    }
}

/// Level `k` (1 to [`ALIGN_LEVELS`]) of the levels of `dims` from the blocks' records `records`:
/// its voxel `(i, j, z)` the one of its block's record at `block_start(k)` and the voxel's place
/// in the block, on the threads of the rayon pool it is called in.
fn placed(records: &[f32], dims: &[[usize; 3]; ALIGN_LEVELS + 1], k: usize) -> Vec<f32> {
    let [nx, ny, nz] = dims[k];
    let [bx, by, _] = dims[ALIGN_LEVELS];
    let side = 1 << (ALIGN_LEVELS - k);
    let start = block_start(k);
    let mut level = vec![0.0f32; nx * ny * nz];
    (level.par_chunks_mut(nx.max(1)))
        .enumerate()
        .for_each(|(row, values)| {
            let (j, z) = (row % ny, row / ny);
            let blocks = bx * (j / side + by * (z / side));
            let inside = start + side * (j % side + side * (z % side));
            for (i, value) in values.iter_mut().enumerate() {
                let record = (blocks + i / side) * RECORD_FLOATS;
                *value = records[record + inside + i % side];
            }
        });
    level
}

/// The multiscale images of a run on a CUDA device, one at a time: level 0 as `float` and a
/// staging buffer of the blocks' records of levels 1 to [`ALIGN_LEVELS`] on the device
/// ([`crate::cuda::memory::output_buffers`]); the voxels' slots and the slots' words are the
/// flows' ([`super::device_plan::Flows::voxel_slots`]). The run's one pyramid, held by its flows:
/// it makes the levels of every field, every cell state and the observation's images at an
/// output time one after the other ([`Pyramid::levels`], [`Pyramid::image`]), each on the
/// engine's stream once the copies before have read what it overwrites, and copied to the host
/// on the device's stream of the copies ([`Downloads`]): the records chunk by chunk as they are
/// made, level 0 after them while the sweep steps on.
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
    /// Level 0 as `float`.
    out: Buffer<f32>,
    /// The records of two chunks of blocks of the kernel `coarse` ([`stage_floats`]), `None`
    /// for an image of one level.
    stage: Option<Buffer<f32>>,
    /// The kernel of a field's level 0.
    level_zero: CudaFunction,
    /// The kernel of levels 1 to [`ALIGN_LEVELS`].
    coarse: CudaFunction,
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
        let aligned = format!("-DPYRAMID_LEVELS={ALIGN_LEVELS}");
        let record = format!("-DPYRAMID_RECORD={RECORD_FLOATS}");
        let flags = [threads.as_str(), aligned.as_str(), record.as_str()];
        let module = device.module("pyramid", SOURCE, precision, &flags)?;
        // Level 0 first, then the staging, in the order of `output_buffers`.
        let out = Buffer::zeros(device, voxels(&levels[0]))?;
        let stage = match stage_floats(&levels) {
            0 => None,
            floats => Some(Buffer::zeros(device, floats)?),
        };
        Ok(Pyramid {
            device: device.clone(),
            slot,
            word,
            downloads: device.downloads()?,
            out,
            stage,
            levels,
            level_zero: module.function("level_zero")?,
            coarse: module.function("coarse")?,
            busy: Mutex::new(()),
        })
    }

    /// The levels from `first` on of the field of the values at the device address `u` (one in
    /// the precision's `REAL` per slot) and the porosity `porosity`: level 0 the value of each
    /// voxel's slot, NaN where it is no cell, each coarse level weighted by the voxels' blood
    /// volume fractions `porosity * tissue`; made on the engine's stream after what is queued on
    /// it, once the copies before have read level 0, and copied to the host on the stream of the
    /// copies, which the engine's stream does not wait for.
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
        let stream = self.device.stream();
        self.downloads.order_after_copies(stream)?;
        let n = voxels(&self.levels[0]);
        let (len, out) = (n as u64, address(&self.out, stream));
        let mut builder = stream.launch_builder(&self.level_zero);
        builder.arg(&u).arg(&self.slot).arg(&len).arg(&out);
        // SAFETY: the arguments are the kernel's, in number, type and order; `u` the caller's
        // values of every slot the slots name, `slot` the flows' slot of each voxel of level 0,
        // and `out` level 0 of `n` values.
        unsafe { builder.launch(linear(n, PYRAMID_THREADS)) }
            .map_err(|e| cuda_error("the kernel level_zero", e))?;
        self.make(porosity, false, first)
    }

    /// The levels from `first` on of an image whose level 0 `write` queues on the engine's stream
    /// into the device address it is given (a `float` per voxel of level 0, `f32::NAN` where it
    /// has no value), once the copies before have read the last level 0: each coarse level the
    /// mean of its block weighted per `weight`, by the voxels' share `share * tissue` of their
    /// slots' words with `share` that of the phases `shares` ([`ImageWeight::share`]: the
    /// blood's, the hepatocytes' or the bile's), none where a voxel is no cell, or plainly
    /// ([`ImageWeight::Plain`]);
    /// the bits of [`crate::observe::Observation::image_levels`] of the same level 0, where a
    /// weighted image is NaN in every voxel that is no cell. Copied to the host as
    /// [`Pyramid::levels`]' are.
    ///
    /// Errors: those of `write`; [`VoxelError::Cuda`] where a launch, the copy or the allocation
    /// of its host buffer fails.
    pub(crate) fn image(
        &self,
        weight: ImageWeight,
        shares: PhaseShares,
        first: usize,
        write: impl FnOnce(u64) -> Result<(), VoxelError>,
    ) -> Result<PendingLevels, VoxelError> {
        let _busy = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        let stream = self.device.stream();
        self.downloads.order_after_copies(stream)?;
        write(address(&self.out, stream))?;
        let (share, plain) = match weight.share(shares) {
            Some(share) => (share, false),
            None => (0.0, true),
        };
        self.make(share, plain, first)
    }

    /// The levels from `first` on of the image whose level 0 the pyramid's buffer holds,
    /// weighted by `share` of the tissue fractions or `plain`, into the host buffer of a download
    /// ([`Layout`]): the blocks' records of levels 1 to [`ALIGN_LEVELS`] made a chunk of
    /// [`STAGE_BLOCKS`] at a time into a half of the staging buffer, once the copy of the chunk
    /// two before has read it, and copied as made; then level 0 where `first` is 0. The engine's
    /// stream is ordered after the copies before by the caller.
    fn make(&self, share: f64, plain: bool, first: usize) -> Result<PendingLevels, VoxelError> {
        let stream = self.device.stream();
        debug_assert!(first < self.levels.len());
        let dims = aligned_dims(self.levels[0]);
        debug_assert!(
            (self.levels.iter().zip(&dims)).all(|(level, aligned)| level == aligned),
            "a halving pyramid"
        );
        let layout = Layout {
            levels: self.levels.clone(),
            first,
        };
        let level0 = address(&self.out, stream);
        let fill = |sink: &mut Sink<'_>| -> Result<(), VoxelError> {
            if let Some(stage) = &self.stage {
                let blocks = voxels(&dims[ALIGN_LEVELS]);
                let per = STAGE_BLOCKS.min(blocks);
                let stage = address(stage, stream);
                let mut copies = [0; 2];
                for (c, from) in (0..blocks).step_by(per).enumerate() {
                    let count = per.min(blocks - from);
                    let half = stage + (4 * (c % 2) * per * RECORD_FLOATS) as u64;
                    if c >= 2 {
                        sink.order_after(copies[c % 2])?;
                    }
                    let arg = CoarseArg {
                        in0: level0,
                        slot: self.slot,
                        word: self.word,
                        share,
                        plain: u64::from(plain),
                        dims: dims.map(|d| d.map(|n| n as u64)),
                        first: from as u64,
                        records: half,
                    };
                    let mut builder = stream.launch_builder(&self.coarse);
                    builder.arg(&arg);
                    // SAFETY: the argument is the kernel's `Coarse`; `in0` level 0 of the
                    // pyramid's buffer, `slot` and `word` the flows' slot of each voxel of level 0
                    // and word of each slot; `records` a half of the staging buffer, which holds
                    // the records of `count` blocks, the copy of its last records run before.
                    unsafe {
                        builder.launch(linear(count * COARSE_THREADS as usize, COARSE_THREADS))
                    }
                    .map_err(|e| cuda_error("the kernel coarse", e))?;
                    let (at, len) = (from * RECORD_FLOATS, count * RECORD_FLOATS);
                    copies[c % 2] = sink.copy(half, at, len)?;
                }
            }
            if first == 0 {
                sink.copy(level0, layout.records(), voxels(&self.levels[0]))?;
            }
            Ok(())
        };
        let download = self.downloads.download(stream, layout.len(), fill)?;
        Ok(PendingLevels::copied(first, download, layout))
    }
}

impl Drop for Pyramid {
    fn drop(&mut self) {
        // The buffers are freed on the engine's stream once the copies have read them; a failure
        // is the stream's, which the next use of the device reports.
        let _ = self.downloads.order_after_copies(self.device.stream());
    }
}
