//! Every call of the engine into NVRTC, made on one engine thread that lives until the process
//! ends ([`call`]).
//!
//! NVRTC keeps state for each thread that calls it and frees it when the thread ends (a
//! destructor of the thread's specific data). A thread that ends while the process is exiting
//! runs that destructor beside the exit's handlers on the main thread, the driver's among them,
//! and corrupts the heap: glibc aborts the process, under `MALLOC_CHECK_=3` in `libnvrtc` on the
//! ending thread (`free(): invalid pointer`), else mostly later in the driver's exit handler on
//! the main thread (`double free or corruption (out)`, `corrupted double-linked list`). The
//! threads of a rayon pool end so when the pool is dropped just before the process exits: a pool
//! does not wait for its threads to end. The engine's thread never ends, so no NVRTC state of a
//! thread is freed before the process is gone, whatever threads the callers load kernels on and
//! however they end (`tests/exit_cuda.rs`).
//!
//! - A call made on the engine's thread itself (a call within a call) runs at once, in place.
//! - A panic of a call is caught on the engine's thread and resumed on the caller's: the panic
//!   hook reports it first, as a panic of the thread `voxel-nvrtc`.
//! - A process which exits while a call runs here, because some other thread exits while a
//!   caller waits for its compile, can still race NVRTC's teardown. The engine never exits so.
//! - A process forked after the thread started has no such thread: its first call starts its
//!   own, as the queue keeps the id of the process that made it. As with every lock, a fork while
//!   another thread holds the queue leaves the child unable to call.
//! - A thread that cannot be started is an error of that call; the next call tries again.

use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::Mutex;
use std::sync::mpsc::{Sender, channel};

use crate::VoxelError;

/// A call to run on the thread.
type Job = Box<dyn FnOnce() + Send>;

/// The queue of the engine's thread and the process it was started in.
struct Queue {
    /// The id of the process.
    pid: u32,
    /// The calls to the thread.
    jobs: Sender<Job>,
}

/// The queue of the thread, `None` before the first call starts it.
static QUEUE: Mutex<Option<Queue>> = Mutex::new(None);

thread_local! {
    /// Whether this thread is the engine's thread of NVRTC.
    static ON_THREAD: Cell<bool> = const { Cell::new(false) };
}

/// The name of the thread, as a debugger and `/proc` show it.
pub(crate) const THREAD_NAME: &str = "voxel-nvrtc";

/// The queue of the thread of this process, the thread started where there is none yet.
///
/// Errors: [`VoxelError::Cuda`] where the thread cannot be started.
fn queue() -> Result<Sender<Job>, VoxelError> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let pid = std::process::id();
    if let Some(started) = queue.as_ref().filter(|q| q.pid == pid) {
        return Ok(started.jobs.clone());
    }
    let (jobs, received) = channel::<Job>();
    // The thread waits for calls as long as the queue's sender, in a static, lives: until the
    // process ends. It never returns, so its NVRTC state is never freed during an exit.
    std::thread::Builder::new()
        .name(THREAD_NAME.into())
        .spawn(move || {
            ON_THREAD.set(true);
            for job in received {
                job();
            }
        })
        .map_err(|e| VoxelError::Cuda(format!("NVRTC's thread cannot be started: {e}")))?;
    *queue = Some(Queue {
        pid,
        jobs: jobs.clone(),
    });
    Ok(jobs)
}

/// The result of `f`, run on the engine's thread of NVRTC after the calls queued before it, or
/// at once where this is that thread; `f`'s panic is resumed on the caller's thread. Every call
/// into NVRTC (`cudarc::nvrtc`) goes through here.
///
/// Errors: [`VoxelError::Cuda`] where the thread cannot be started.
pub(crate) fn call<T: Send + 'static>(
    f: impl FnOnce() -> T + Send + 'static,
) -> Result<T, VoxelError> {
    if ON_THREAD.get() {
        return Ok(f());
    }
    let jobs = queue()?;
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

    /// Whether the thread running this is the engine's thread of NVRTC, by its name.
    fn on_the_thread() -> bool {
        std::thread::current().name() == Some(THREAD_NAME)
    }

    #[test]
    fn calls_from_many_threads_all_run_on_the_one_thread_of_nvrtc() {
        // Each call runs on the thread named for NVRTC, the same one for every caller; the
        // callers' threads end and the thread lives on.
        let thread = |_| {
            std::thread::spawn(|| call(|| (std::thread::current().id(), on_the_thread())).unwrap())
        };
        let ran: Vec<_> = (0..8).map(thread).map(|t| t.join().unwrap()).collect();
        for (id, named) in &ran {
            assert!(named, "a call ran on another thread than {THREAD_NAME}");
            assert_eq!(*id, ran[0].0);
        }
        assert_ne!(ran[0].0, std::thread::current().id());
    }

    #[test]
    fn a_call_within_a_call_runs_at_once_on_the_thread_of_nvrtc() {
        // The inner call does not queue behind the outer one, which would wait for ever.
        let (outer, inner) = call(|| {
            let outer = std::thread::current().id();
            let inner = call(|| (std::thread::current().id(), on_the_thread())).unwrap();
            (outer, inner)
        })
        .unwrap();
        assert_eq!(outer, inner.0);
        assert!(
            inner.1,
            "the inner call ran on another thread than {THREAD_NAME}"
        );
    }

    #[test]
    fn a_panicking_call_panics_its_caller_and_leaves_the_thread_running() {
        let panicked = std::thread::spawn(|| call(|| -> u32 { panic!("a call that panics") }))
            .join()
            .expect_err("the caller panics");
        assert_eq!(panicked.downcast_ref::<&str>(), Some(&"a call that panics"));
        assert!(call(on_the_thread).unwrap());
    }
}
