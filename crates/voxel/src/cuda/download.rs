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

/// A page-locked host buffer and whether a copy holds it ([`Download`]).
struct Slot {
    /// The buffer, `None` before the first copy into it and while a copy holds it.
    buffer: Option<PinnedHostSlice<f32>>,
    /// Whether a copy holds it.
    lent: bool,
}

/// The buffers and the last copy queued.
struct State {
    /// The buffers.
    slots: Vec<Slot>,
    /// The buffer of the last copy queued, `None` before the first.
    last: Option<usize>,
}

/// The copies of a device's output to the host: a stream of their own, [`PINNED_BUFFERS`]
/// page-locked host buffers, each lent to one copy at a time ([`Downloads::copy`]), and per
/// buffer an event after its last copy. A copy starts once the engine's stream has run what was
/// queued on it before, and the engine's stream waits for the copies before it overwrites what
/// they read ([`Downloads::order_after_copies`]); the streams are otherwise independent, so the
/// sweep steps on while a copy runs.
pub(crate) struct Downloads {
    /// The context.
    ctx: Arc<CudaContext>,
    /// The stream of the copies.
    stream: Arc<CudaStream>,
    /// Recorded on the engine's stream before each copy, which waits on it.
    ready: CudaEvent,
    /// Per buffer, recorded after its last copy: a host that waits on it may read the buffer.
    done: Vec<CudaEvent>,
    /// The buffers and the last copy.
    state: Mutex<State>,
    /// Notified when a buffer is given back.
    returned: Condvar,
}

impl Downloads {
    /// The copies of the context `ctx`: a stream of their own and their events; the buffers come
    /// with the first copies into them.
    ///
    /// Errors: [`VoxelError::Cuda`] where the driver fails.
    pub(crate) fn new(ctx: &Arc<CudaContext>) -> Result<Downloads, VoxelError> {
        let stream = (ctx.new_stream()).map_err(|e| cuda_error("a stream of the copies", e))?;
        let event = |flags| {
            (ctx.new_event(Some(flags))).map_err(|e| cuda_error("an event of the copies", e))
        };
        // The host waits for a copy without spinning on a CPU.
        let blocking = sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC;
        Ok(Downloads {
            ctx: ctx.clone(),
            stream,
            ready: event(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING)?,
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

    /// Queues the copy of the `len` values of `f32` at the device address `src` into a buffer
    /// lent to it, on the stream of the copies once `engine` (the engine's stream) has run what
    /// is queued on it now; waits while every buffer is lent. A buffer too small for `len`
    /// values is made anew, page-locked and cached (not write-combined: the host reads it).
    ///
    /// Errors: [`VoxelError::Cuda`] where the allocation, the copy or an event fails.
    pub(crate) fn copy(
        self: &Arc<Self>,
        engine: &CudaStream,
        src: u64,
        len: usize,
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
        let mut buffer = match state.slots[slot].buffer.take() {
            Some(buffer) if buffer.len() >= len => buffer,
            old => {
                if let Some(old) = old {
                    // A copy into it may still run: it is freed once that has.
                    self.done[slot]
                        .synchronize()
                        .map_err(|e| cuda_error("a copy to the host", e))?;
                    drop(old);
                }
                // SAFETY: the values are written by the copy before the host reads any.
                unsafe { self.ctx.alloc_pinned_with_flags::<f32>(len.max(1), 0) }
                    .map_err(|e| cuda_error(&format!("a pinned buffer of {len} values"), e))?
            }
        };
        let queued = (|| -> Result<(), cudarc::driver::DriverError> {
            self.ready.record(engine)?;
            self.stream.wait(&self.ready)?;
            let host = buffer.as_mut_slice()?;
            // SAFETY: `src` holds `len` values of the caller's device buffer, which the engine's
            // stream does not overwrite before the copy has read it (`order_after_copies`); the
            // host buffer holds at least `len` and is not read or freed before `done` passes.
            unsafe { result::memcpy_dtoh_async(&mut host[..len], src, self.stream.cu_stream()) }?;
            self.done[slot].record(&self.stream)
        })();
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
                state.slots[slot].buffer = Some(buffer);
                Err(cuda_error("a copy to the host", e))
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

/// A copy queued by [`Downloads::copy`], which holds its buffer until it is read
/// ([`Download::wait`]) or dropped.
pub(crate) struct Download {
    /// The copies.
    downloads: Arc<Downloads>,
    /// The buffer's slot.
    slot: usize,
    /// The buffer, `None` once given back.
    buffer: Option<PinnedHostSlice<f32>>,
    /// The values copied.
    len: usize,
}

impl Download {
    /// Waits until the copy has run and reads its values, split in parts of `lens` values one
    /// after the other (their sum the values copied), on the threads of the rayon pool it is
    /// called in, which also first write the parts' pages; gives the buffer back. On one thread
    /// the copy of an image's levels at 100 um (0.9 GB) took about 1 s, the writer's thread
    /// waiting on it for each image.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy, or the work of the engine's stream before
    /// it, failed.
    pub(crate) fn wait(self, lens: &[usize]) -> Result<Vec<Vec<f32>>, VoxelError> {
        debug_assert_eq!(lens.iter().sum::<usize>(), self.len);
        (self.downloads.done[self.slot].synchronize())
            .map_err(|e| cuda_error("a copy to the host", e))?;
        let buffer = self.buffer.as_ref().expect("held until given back");
        let values = buffer
            .as_slice()
            .map_err(|e| cuda_error("a copy to the host", e))?;
        let mut parts = Vec::with_capacity(lens.len());
        let mut at = 0;
        for &len in lens {
            let mut part = vec![0.0f32; len];
            (part.par_chunks_mut(STAGE_CHUNK))
                .zip(values[at..at + len].par_chunks(STAGE_CHUNK))
                .for_each(|(d, s)| d.copy_from_slice(s));
            parts.push(part);
            at += len;
        }
        Ok(parts)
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
