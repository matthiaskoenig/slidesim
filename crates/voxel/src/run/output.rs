//! The writer of a run's store on threads of its own ([`Writer`]), so the transport steps on
//! while an output time's levels are copied from the device, compressed and written.

use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::store::Store;
use crate::transport::{PINNED_BUFFERS, PendingLevels};
use crate::{VesselGraph, VoxelError};

/// What the writer writes to the store, each by the call of its store.
pub enum OutputJob {
    /// A property, every coarse level the plain mean ([`Store::write_property`]).
    Property {
        /// The property's name.
        name: String,
        /// Its value per voxel.
        values: Vec<f32>,
    },
    /// A field's levels at an output time ([`Store::write_field_levels`]), once they have come
    /// ([`PendingLevels::wait`]).
    Field {
        /// The field's id.
        name: String,
        /// The index of the output time.
        time: usize,
        /// The levels.
        levels: PendingLevels,
    },
    /// The vessel pieces of a graph with their flows ([`Store::write_vessels`]).
    Vessels {
        /// The graph.
        graph: VesselGraph,
        /// The flow into each node, um^3/s.
        flows: Vec<f64>,
    },
    /// A field's concentration in the lumen of each vessel piece at an output time
    /// ([`Store::write_vessel_field`]).
    Lumen {
        /// The field's id.
        name: String,
        /// The index of the output time.
        time: usize,
        /// The concentration of each node, mM.
        values: Vec<f32>,
    },
}

impl OutputJob {
    /// Writes the job to `store`.
    ///
    /// Errors: those of the store's call, and of [`PendingLevels::wait`].
    fn write(self, store: &mut Store) -> Result<(), VoxelError> {
        match self {
            OutputJob::Property { name, values } => store.write_property(&name, &values, None),
            OutputJob::Field { name, time, levels } => {
                let first = levels.first();
                let levels = levels.wait()?;
                store.write_field_levels(&name, time, &levels, first)
            }
            OutputJob::Vessels { graph, flows } => store.write_vessels(&graph, &flows),
            OutputJob::Lumen { name, time, values } => {
                store.write_vessel_field(&name, time, &values)
            }
        }
    }
}

/// What the run's thread and the writer's share.
#[derive(Default)]
struct State {
    /// The jobs submitted and not yet written.
    pending: usize,
    /// The first error of a job, until the run takes it.
    error: Option<VoxelError>,
    /// Whether a job failed: the writer writes no job after it.
    failed: bool,
    /// The wall time the run waited for the writer.
    waited: Duration,
}

/// The state and its changes.
#[derive(Default)]
struct Shared {
    /// The state.
    state: Mutex<State>,
    /// Notified when a job is written.
    written: Condvar,
}

impl Shared {
    /// The state, whatever a thread that panicked holding it left.
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The writer of a run's store: it owns the store and writes the jobs submitted to it
/// ([`Writer::submit`]) one after the other in their order on a thread of its own, each on a
/// rayon pool of its own threads (the chunks' compression), so the store is the same byte for
/// byte on any number of them. It holds at most [`PINNED_BUFFERS`] jobs unwritten: a field's
/// levels copied from a CUDA device are read into the host's memory as their job starts, giving
/// their page-locked buffer back for the next output time. The first error of a job ends the
/// writing: the run's next call returns it.
pub struct Writer {
    /// The jobs to the writer's thread; `None` once it is told to finish.
    jobs: Option<Sender<OutputJob>>,
    /// The writer's thread, which gives the store back.
    thread: Option<JoinHandle<Store>>,
    /// The state the threads share.
    shared: Arc<Shared>,
}

/// The error of a call after the writer stopped at an error the run has taken.
fn stopped() -> VoxelError {
    VoxelError::Store("the store's writer stopped at an earlier error".into())
}

impl Writer {
    /// The writer of `store` on a thread of its own, the chunks compressed on a pool of
    /// `threads` threads (where the pool cannot be built, the first job's error says so).
    pub fn new(store: Store, threads: usize) -> Writer {
        let shared = Arc::new(Shared::default());
        let (jobs, received) = channel();
        let theirs = shared.clone();
        let thread = std::thread::Builder::new()
            .name("voxel-store".into())
            .spawn(move || write_jobs(store, threads, &received, &theirs))
            .expect("the system starts a thread");
        Writer {
            jobs: Some(jobs),
            thread: Some(thread),
            shared,
        }
    }

    /// Submits `job`, written after the jobs before it; waits while [`PINNED_BUFFERS`] jobs are
    /// unwritten.
    ///
    /// Errors: the first error of a job written before ([`VoxelError::Store`] where the store
    /// cannot be written, [`VoxelError::Cuda`] where a copy from the device failed), once; then
    /// [`VoxelError::Store`] saying the writer stopped.
    pub fn submit(&self, job: OutputJob) -> Result<(), VoxelError> {
        let waiting = Instant::now();
        let mut state = self.shared.lock();
        while state.pending >= PINNED_BUFFERS && !state.failed {
            state = (self.shared.written.wait(state)).unwrap_or_else(|e| e.into_inner());
        }
        state.waited += waiting.elapsed();
        if state.failed {
            return Err(state.error.take().unwrap_or_else(stopped));
        }
        state.pending += 1;
        drop(state);
        let jobs = self
            .jobs
            .as_ref()
            .expect("the writer takes jobs until it finishes");
        // The writer's thread ends before its receiver only where it panicked: `finish` says so.
        jobs.send(job).map_err(|_| stopped())
    }

    /// Waits until every job submitted is written; the store and the wall time in s the run
    /// waited for the writer (in [`Writer::submit`] and here).
    ///
    /// Errors: the first error of a job, where the run has not taken it, else
    /// [`VoxelError::Store`] saying the writer stopped at it.
    pub fn finish(mut self) -> Result<(Store, f64), VoxelError> {
        let waiting = Instant::now();
        drop(self.jobs.take());
        let thread = self.thread.take().expect("joined once");
        let store = thread
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        let mut state = self.shared.lock();
        state.waited += waiting.elapsed();
        if state.failed {
            return Err(state.error.take().unwrap_or_else(stopped));
        }
        Ok((store, state.waited.as_secs_f64()))
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        // A writer dropped unfinished (the run failed) writes the jobs submitted, then ends.
        drop(self.jobs.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The writer's thread: writes the jobs `jobs` to `store` in their order on a pool of `threads`
/// threads until the run stops sending them, none after the first error; gives the store back.
fn write_jobs(
    mut store: Store,
    threads: usize,
    jobs: &Receiver<OutputJob>,
    shared: &Shared,
) -> Store {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("voxel-store-{i}"))
        .build();
    for job in jobs {
        let failed = shared.lock().failed;
        let written = match (&pool, failed) {
            // A job after an error is dropped, its levels' buffer given back.
            (_, true) => Ok(()),
            (Ok(pool), false) => pool.install(|| job.write(&mut store)),
            (Err(e), false) => Err(VoxelError::Solver(format!(
                "a pool of {threads} threads of the store's writer: {e}"
            ))),
        };
        let mut state = shared.lock();
        state.pending -= 1;
        if let Err(e) = written
            && !state.failed
        {
            state.failed = true;
            state.error = Some(e);
        }
        drop(state);
        shared.written.notify_all();
    }
    store
}
