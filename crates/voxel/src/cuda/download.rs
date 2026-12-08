//! The copies of a run's output from the device to the host ([`Downloads`]): on a stream of their
//! own, so the engine's stream runs on while they do, into page-locked host buffers, which the
//! copy engine writes at the full speed of the bus; and a large copy to the host through such
//! buffers on the engine's stream ([`download_staged`]).

use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use cudarc::driver::{CudaContext, CudaEvent, CudaStream, PinnedHostSlice, result, sys};
use rayon::prelude::*;

use super::{CudaDevice, cuda_error};
use crate::VoxelError;
use crate::transport::PINNED_BUFFERS;

/// The copies of a download the engine's stream can wait for ([`Sink::order_after`]): the last
/// two queued.
const RING: usize = 2;

/// A page-locked host buffer and whether a download holds it ([`Download`]).
struct Slot {
    /// The buffer, `None` before the first download into it and while one holds it.
    buffer: Option<PinnedHostSlice<f32>>,
    /// Whether a download holds it.
    lent: bool,
}

/// The buffers and the last download queued.
struct State {
    /// The buffers.
    slots: Vec<Slot>,
    /// The buffer of the last download queued, `None` before the first.
    last: Option<usize>,
}

/// The downloads of a device's output to the host: a stream of their own, [`PINNED_BUFFERS`]
/// page-locked host buffers, each lent to one download at a time ([`Downloads::download`]), and
/// per buffer an event after its last copy. A copy starts once the engine's stream has run what
/// was queued on it before; the engine's stream waits for a copy before it overwrites what the
/// copy reads ([`Sink::order_after`], [`Downloads::order_after_copies`]); the streams are
/// otherwise independent, so the sweep steps on while a copy runs.
pub(crate) struct Downloads {
    /// The context.
    ctx: Arc<CudaContext>,
    /// The stream of the copies.
    stream: Arc<CudaStream>,
    /// Recorded on the engine's stream before each copy, which waits on it.
    ready: CudaEvent,
    /// Recorded after each copy of a download, the copy `n` on `copied[n % RING]`.
    copied: [CudaEvent; RING],
    /// Per buffer, recorded after its last download: a host that waits on it may read the
    /// buffer.
    done: Vec<CudaEvent>,
    /// The buffers and the last download.
    state: Mutex<State>,
    /// Notified when a buffer is given back.
    returned: Condvar,
}

impl Downloads {
    /// The downloads of the context `ctx`: a stream of their own and their events; the buffers
    /// come with the first downloads into them.
    ///
    /// Errors: [`VoxelError::Cuda`] where the driver fails.
    pub(crate) fn new(ctx: &Arc<CudaContext>) -> Result<Downloads, VoxelError> {
        let stream = (ctx.new_stream()).map_err(|e| cuda_error("a stream of the copies", e))?;
        let event = |flags| {
            (ctx.new_event(Some(flags))).map_err(|e| cuda_error("an event of the copies", e))
        };
        // The host waits for a copy without spinning on a CPU.
        let blocking = sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC;
        let untimed = sys::CUevent_flags::CU_EVENT_DISABLE_TIMING;
        Ok(Downloads {
            ctx: ctx.clone(),
            stream,
            ready: event(untimed)?,
            copied: [event(untimed)?, event(untimed)?],
            done: (0..PINNED_BUFFERS)
                .map(|_| event(blocking))
                .collect::<Result<_, _>>()?,
            state: Mutex::new(State {
                slots: (0..PINNED_BUFFERS)
                    .map(|_| Slot {
                        buffer: None,
                        lent: false,
                    })
                    .collect(),
                last: None,
            }),
            returned: Condvar::new(),
        })
    }

    /// The state, whatever a thread that panicked holding it left.
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Queues a download of `len` values of `f32` into a page-locked host buffer lent to it,
    /// waiting while every buffer is lent: `fill` queues the kernels which make the values on
    /// `engine` (the engine's stream) and their copies into the buffer ([`Sink`]). A buffer too
    /// small for `len` values is made anew, cached (not write-combined: the host reads it), once
    /// the copies into the old one have run; a buffer reused is written by copies after them on
    /// the same stream.
    ///
    /// Errors: those of `fill`; [`VoxelError::Cuda`] where the allocation, a copy or an event
    /// fails.
    pub(crate) fn download(
        self: &Arc<Self>,
        engine: &CudaStream,
        len: usize,
        fill: impl FnOnce(&mut Sink<'_>) -> Result<(), VoxelError>,
    ) -> Result<Download, VoxelError> {
        let mut state = self.state();
        let slot = loop {
            match state
                .slots
                .iter()
                .position(|s| !s.lent && s.buffer.is_some())
                .or_else(|| state.slots.iter().position(|s| !s.lent))
            {
                Some(slot) => break slot,
                None => {
                    state = (self.returned.wait(state)).unwrap_or_else(|e| e.into_inner());
                }
            }
        };
        // A buffer reused is written by copies after those of a download dropped unread on the
        // same stream; one too small is freed once they have run.
        let mut buffer = match state.slots[slot].buffer.take() {
            Some(buffer) if buffer.len() >= len => buffer,
            old => {
                if let Some(old) = old {
                    (self.done[slot].synchronize())
                        .map_err(|e| cuda_error("a copy to the host", e))?;
                    drop(old);
                }
                // SAFETY: the values are written by the copies before the host reads any.
                unsafe { self.ctx.alloc_pinned_with_flags::<f32>(len.max(1), 0) }
                    .map_err(|e| cuda_error(&format!("a pinned buffer of {len} values"), e))?
            }
        };
        let queued = (buffer.as_mut_slice())
            .map_err(|e| cuda_error("a pinned buffer", e))
            .and_then(|host| {
                let mut sink = Sink {
                    downloads: self,
                    engine,
                    host: &mut host[..len],
                    copies: 0,
                };
                fill(&mut sink)?;
                // The download is done once the engine's stream has run what `fill` queued and
                // the copies have.
                (|| -> Result<(), cudarc::driver::DriverError> {
                    self.ready.record(engine)?;
                    self.stream.wait(&self.ready)?;
                    self.done[slot].record(&self.stream)
                })()
                .map_err(|e| cuda_error("a copy to the host", e))
            });
        match queued {
            Ok(()) => {
                state.slots[slot].lent = true;
                state.last = Some(slot);
                Ok(Download {
                    downloads: self.clone(),
                    slot,
                    buffer: Some(buffer),
                    len,
                })
            }
            Err(e) => {
                // A copy `fill` queued may still write the buffer: it is given back once the
                // streams have run (a failure is theirs, which `e` reports).
                let _ = engine.synchronize();
                let _ = self.stream.synchronize();
                state.slots[slot].buffer = Some(buffer);
                Err(e)
            }
        }
    }

    /// Makes `engine` (the engine's stream) wait, on the device, until every copy queued has
    /// run: the kernels queued on it after may overwrite what they read.
    ///
    /// Errors: [`VoxelError::Cuda`] where the driver fails.
    pub(crate) fn order_after_copies(&self, engine: &CudaStream) -> Result<(), VoxelError> {
        // The copies run in order on their stream: the last one's event passes after all.
        if let Some(last) = self.state().last {
            (engine.wait(&self.done[last])).map_err(|e| cuda_error("the wait for a copy", e))?;
        }
        Ok(())
    }
}

impl Drop for Downloads {
    fn drop(&mut self) {
        // The buffers are freed once no copy writes them; a failure is the stream's, which the
        // next use of the context reports.
        let _ = self.stream.synchronize();
    }
}

/// The copies of a download being queued ([`Downloads::download`]) into its host buffer.
pub(crate) struct Sink<'a> {
    /// The downloads.
    downloads: &'a Downloads,
    /// The engine's stream.
    engine: &'a CudaStream,
    /// The host buffer.
    host: &'a mut [f32],
    /// The copies queued so far.
    copies: usize,
}

impl Sink<'_> {
    /// Queues the copy of the `count` values of `f32` at the device address `src` into the host
    /// buffer from its value `at`, on the stream of the copies once the engine's stream has run
    /// what is queued on it now; the copy's number, for [`Sink::order_after`].
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy or an event fails.
    pub(crate) fn copy(&mut self, src: u64, at: usize, count: usize) -> Result<usize, VoxelError> {
        let d = self.downloads;
        let n = self.copies;
        (|| -> Result<(), cudarc::driver::DriverError> {
            d.ready.record(self.engine)?;
            d.stream.wait(&d.ready)?;
            let host = &mut self.host[at..at + count];
            // SAFETY: `src` holds `count` values of the caller's device buffer, which the
            // engine's stream does not overwrite before the copy has read it (`order_after`,
            // `order_after_copies`); the host buffer is not read or freed before the download's
            // `done` passes, after this copy.
            unsafe { result::memcpy_dtoh_async(host, src, d.stream.cu_stream()) }?;
            d.copied[n % RING].record(&d.stream)
        })()
        .map_err(|e| cuda_error("a copy to the host", e))?;
        self.copies += 1;
        Ok(n)
    }

    /// Makes the engine's stream wait, on the device, until the copy `copy` (one of the last two
    /// queued, [`Sink::copy`]) has run: the kernels queued on it after may overwrite what it
    /// read.
    ///
    /// Errors: [`VoxelError::Cuda`] where the driver fails.
    pub(crate) fn order_after(&self, copy: usize) -> Result<(), VoxelError> {
        debug_assert!(copy < self.copies && copy + RING >= self.copies);
        (self.engine.wait(&self.downloads.copied[copy % RING]))
            .map_err(|e| cuda_error("the wait for a copy", e))
    }
}

/// A download queued by [`Downloads::download`], which holds its buffer until it is read
/// ([`Download::read`]) or dropped.
pub(crate) struct Download {
    /// The downloads.
    downloads: Arc<Downloads>,
    /// The buffer's slot.
    slot: usize,
    /// The buffer, `None` once given back.
    buffer: Option<PinnedHostSlice<f32>>,
    /// The values downloaded.
    len: usize,
}

impl Download {
    /// Waits until the download has run and reads its values with `read`; gives the buffer back.
    ///
    /// Errors: [`VoxelError::Cuda`] where the download, or the work of the engine's stream
    /// before it, failed.
    pub(crate) fn read<T>(self, read: impl FnOnce(&[f32]) -> T) -> Result<T, VoxelError> {
        (self.downloads.done[self.slot].synchronize())
            .map_err(|e| cuda_error("a copy to the host", e))?;
        let buffer = self.buffer.as_ref().expect("held until given back");
        let values = (buffer.as_slice()).map_err(|e| cuda_error("a copy to the host", e))?;
        Ok(read(&values[..self.len]))
    }
}

impl Drop for Download {
    fn drop(&mut self) {
        let mut state = self.downloads.state();
        state.slots[self.slot].buffer = self.buffer.take();
        state.slots[self.slot].lent = false;
        drop(state);
        self.downloads.returned.notify_one();
    }
}

/// The values of `values` in a new vector, copied on the threads of the rayon pool it is called
/// in, which also first write its pages. On one thread the copy of an image's levels at 100 um
/// (0.9 GB) from a page-locked buffer took about 1 s, the writer's thread waiting on it for each
/// image.
pub(crate) fn copied(values: &[f32]) -> Vec<f32> {
    let mut part = vec![0.0f32; values.len()];
    (part.par_chunks_mut(STAGE_CHUNK))
        .zip(values.par_chunks(STAGE_CHUNK))
        .for_each(|(d, s)| d.copy_from_slice(s));
    part
}

/// The values of a part of a staged download ([`download_staged`]): 32 MiB of `f64`.
const STAGE: usize = 4 << 20;

/// The values a thread of the host copies at a time in a staged download.
const STAGE_CHUNK: usize = 1 << 17;

/// The `dst.len()` values of `f64` at the device address `src` copied into `dst` on the host, in
/// the order of `device`'s stream, through two page-locked buffers of [`STAGE`] values: the
/// device copies a part into one while the threads of the rayon pool copy the part before from
/// the other into `dst`. A copy into pageable memory runs through the driver's own staging on one
/// thread at a fraction of the bus's speed; here `dst`'s pages are also first written on many
/// threads.
///
/// Errors: [`VoxelError::Cuda`] where an allocation, a copy or the stream's work before it fails.
pub(crate) fn download_staged(
    device: &CudaDevice,
    src: u64,
    dst: &mut [f64],
) -> Result<(), VoxelError> {
    let len = dst.len();
    if len == 0 {
        return Ok(());
    }
    let ctx = &device.inner.ctx;
    let stream = device.stream();
    let parts = len.div_ceil(STAGE);
    let mut buffers = Vec::with_capacity(2);
    let mut events = Vec::with_capacity(2);
    for _ in 0..parts.min(2) {
        // SAFETY: each copy writes its part before the host reads it.
        let buffer = unsafe { ctx.alloc_pinned_with_flags::<f64>(STAGE.min(len), 0) }
            .map_err(|e| cuda_error("a pinned buffer of a download", e))?;
        buffers.push(buffer);
        let blocking = sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC;
        events.push((ctx.new_event(Some(blocking))).map_err(|e| cuda_error("an event", e))?);
    }
    let range = |part: usize| part * STAGE..len.min((part + 1) * STAGE);
    let copied = (|| -> Result<(), cudarc::driver::DriverError> {
        let queue = |part: usize, buffer: &mut PinnedHostSlice<f64>, event: &CudaEvent| {
            let values = range(part);
            let host = &mut buffer.as_mut_slice()?[..values.len()];
            let from = src + (values.start * std::mem::size_of::<f64>()) as u64;
            // SAFETY: `src` holds `len` values on the device, which the stream's later work does
            // not overwrite before the copy; the host buffer is read only after `event`.
            unsafe { result::memcpy_dtoh_async(host, from, stream.cu_stream()) }?;
            event.record(stream)
        };
        for part in 0..parts.min(2) {
            queue(part, &mut buffers[part], &events[part])?;
        }
        for part in 0..parts {
            let b = part % 2;
            events[b].synchronize()?;
            let values = range(part);
            let host = &buffers[b].as_slice()?[..values.len()];
            (dst[values].par_chunks_mut(STAGE_CHUNK))
                .zip(host.par_chunks(STAGE_CHUNK))
                .for_each(|(d, s)| d.copy_from_slice(s));
            if part + 2 < parts {
                queue(part + 2, &mut buffers[b], &events[b])?;
            }
        }
        Ok(())
    })();
    if let Err(e) = copied {
        // No copy may still write a buffer once it is freed.
        let _ = stream.synchronize();
        return Err(cuda_error("a download to the host", e));
    }
    Ok(())
}
