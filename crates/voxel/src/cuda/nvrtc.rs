//! Every call of the engine into NVRTC, made on one thread of its own which lives until the
//! process ends ([`call`]).
//!
//! NVRTC keeps state per thread that calls it, which a destructor of its own (a key of the
//! thread's specific data) frees when that thread ends. A thread which ends while the process
//! exits runs that destructor while the main thread runs the exit's handlers, the driver's
//! among them, and the heap is corrupted: glibc aborts the process, in `libnvrtc`'s destructor
//! on the ending thread under `MALLOC_CHECK_=3` (`free(): invalid pointer`), else mostly later in
//! the driver's exit handler on the main thread (`double free or corruption (out)`, `corrupted
//! double-linked list`). The threads of a rayon pool end so when the pool is dropped just before
//! the process exits: a pool does not wait for its threads to end. A thread which ended before
//! the exit, or never called NVRTC, is safe. The one thread here never ends, so no NVRTC state
//! of a thread is freed before the process is gone, whatever threads the callers load kernels on
//! and however they end (`tests/exit_cuda.rs`).

use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::OnceLock;
use std::sync::mpsc::{Sender, channel};

use crate::VoxelError;

/// A call to run on the thread.
type Job = Box<dyn FnOnce() + Send>;

/// The queue of the thread's calls, the thread started on the first; the error where it could
/// not be started.
static THREAD: OnceLock<Result<Sender<Job>, String>> = OnceLock::new();

/// The name of the thread, as a debugger and `/proc` show it.
pub(crate) const THREAD_NAME: &str = "voxel-nvrtc";

/// The result of `f`, run on the thread of NVRTC's calls after the calls queued before it; `f`'s
/// panic is resumed on the caller's thread. Every call into NVRTC (`cudarc::nvrtc`) goes
/// through here.
///
/// Errors: [`VoxelError::Cuda`] where the thread cannot be started.
pub(crate) fn call<T: Send + 'static>(
    f: impl FnOnce() -> T + Send + 'static,
) -> Result<T, VoxelError> {
    let jobs = THREAD.get_or_init(|| {
        let (jobs, received) = channel::<Job>();
        // The thread waits for calls as long as the queue's sender, a static, lives: until the
        // process ends. It never returns, so its NVRTC state is never freed on an exit.
        std::thread::Builder::new()
            .name(THREAD_NAME.into())
            .spawn(move || {
                for job in received {
                    job();
                }
            })
            .map(|_| jobs)
            .map_err(|e| e.to_string())
    });
    let jobs = (jobs.as_ref()).map_err(|e| VoxelError::Cuda(format!("NVRTC's thread: {e}")))?;
    let (sent, result) = channel();
    let job: Job = Box::new(move || {
        // A panic is the caller's: it is caught here, so the thread lives on.
        let _ = sent.send(catch_unwind(AssertUnwindSafe(f)));
    });
    // The thread never ends, so neither the send nor the receive fails; were it to, the call
    // has not run.
    let lost = || VoxelError::Cuda("NVRTC's thread has ended".into());
    jobs.send(job).map_err(|_| lost())?;
    match result.recv().map_err(|_| lost())? {
        Ok(value) => Ok(value),
        Err(panic) => resume_unwind(panic),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calls_from_many_threads_all_run_on_the_one_thread_of_nvrtc() {
        // Each call runs on the thread named for NVRTC, the same one for every caller, and
        // returns its value to its caller; the callers' threads end and the thread lives on.
        let thread = |i: u32| {
            std::thread::spawn(move || {
                call(move || {
                    (
                        std::thread::current().id(),
                        std::thread::current().name().map(str::to_string),
                        i,
                    )
                })
                .unwrap()
            })
        };
        let ran: Vec<_> = (0..8).map(thread).map(|t| t.join().unwrap()).collect();
        for (k, (id, name, i)) in ran.iter().enumerate() {
            assert_eq!(*id, ran[0].0);
            assert_eq!(name.as_deref(), Some(THREAD_NAME));
            assert_eq!(*i, k as u32);
        }
        assert_ne!(ran[0].0, std::thread::current().id());
    }

    #[test]
    fn a_panicking_call_panics_its_caller_and_leaves_the_thread_running() {
        let panicked = std::thread::spawn(|| call(|| -> u32 { panic!("a call that panics") }))
            .join()
            .expect_err("the caller panics");
        assert_eq!(panicked.downcast_ref::<&str>(), Some(&"a call that panics"));
        assert_eq!(call(|| 7).unwrap(), 7);
    }
}
