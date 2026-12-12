//! The writer of a run's store on threads of its own ([`Writer`]), so the transport steps on
//! while an output time's levels are copied from the device, compressed and written.

use std::any::Any;
use std::panic::AssertUnwindSafe;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use contracts::ImageInfo;
use rayon::ThreadPool;

use crate::store::Store;
use crate::transport::{PINNED_BUFFERS, PendingLevels};
use crate::{VesselGraph, VoxelError};

/// What the writer writes to the store, each by the call of its store.
pub enum OutputJob {
    /// A property, every coarse level the mean weighted by `weight` or the plain mean
    /// ([`Store::write_property`]).
    Property {
        /// The property's name.
        name: String,
        /// Its description.
        info: ImageInfo,
        /// Its value per voxel.
        values: Vec<f32>,
        /// The weight per voxel of its coarse levels' means (shared, not counted against the
        /// queue: the run holds it anyway), or `None` for the plain mean.
        weight: Option<Arc<[f32]>>,
        /// The names of the tags of a property of tags ([`Store::write_tags_property`]), its
        /// weight `None`; `None` for any other property.
        tags: Option<Vec<String>>,
    },
    /// The levels of an image of `fields` at an output time ([`Store::write_field_levels`]): a
    /// field's, a cell state's or a signal's, once they have come ([`PendingLevels::wait`]).
    Image {
        /// The image's name: a field's id, `cells.<state>`, `mri` or `ct`.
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
    /// A job whose writing panics, for the tests of the writer's thread, counted as an output
    /// time's levels.
    #[cfg(test)]
    Panic,
    /// A job whose writing says it started and waits until it is let go, for the tests of the
    /// writer's thread.
    #[cfg(test)]
    Gate {
        /// Told when the job starts.
        started: Sender<()>,
        /// Waited on until the test lets the job go.
        go: Receiver<()>,
    },
}

/// The host bytes per voxel of the grid the jobs which hold no output time's levels (the
/// properties, the vessels, the lumen concentrations) may hold while they wait to be written
/// ([`Writer::submit`]): four properties of a run (4 bytes per voxel each) wait without holding
/// the run up. A run submits its velocities first, which it holds from its solves anyway (12
/// bytes per voxel, 24 with the bile), and then makes each other property (the pressures, the
/// lumen and tissue fractions, the held tags) once the queue has room for it.
pub const QUEUED_BYTES_PER_VOXEL: u64 = 16;

impl OutputJob {
    /// Whether the job holds an output time's levels, which count against [`PINNED_BUFFERS`].
    fn holds_levels(&self) -> bool {
        match self {
            OutputJob::Image { .. } => true,
            // A panicking job stands for levels, so that the run's third waits for the first.
            #[cfg(test)]
            OutputJob::Panic => true,
            _ => false,
        }
    }

    /// The host bytes a job which holds no output time's levels holds while it waits (0 for a
    /// field's levels).
    fn bytes(&self) -> u64 {
        let bytes = match self {
            OutputJob::Property { values, .. } | OutputJob::Lumen { values, .. } => {
                size_of_val(values.as_slice())
            }
            OutputJob::Vessels { graph, flows } => {
                size_of_val(graph.nodes.as_slice())
                    + size_of_val(graph.edges.as_slice())
                    + size_of_val(graph.roots.as_slice())
                    + size_of_val(graph.terminals.as_slice())
                    + size_of_val(flows.as_slice())
            }
            OutputJob::Image { .. } => 0,
            #[cfg(test)]
            OutputJob::Panic | OutputJob::Gate { .. } => 0,
        };
        bytes as u64
    }

    /// Writes the job to `store`.
    ///
    /// Errors: those of the store's call, and of [`PendingLevels::wait`].
    fn write(self, store: &mut Store) -> Result<(), VoxelError> {
        match self {
            OutputJob::Property {
                name,
                info,
                values,
                weight,
                tags,
            } => match tags {
                Some(tags) => store.write_tags_property(&name, &info, &values, &tags),
                None => store.write_property(&name, &info, &values, weight.as_deref()),
            },
            OutputJob::Image { name, time, levels } => {
                let first = levels.first();
                let levels = levels.wait()?;
                store.write_field_levels(&name, time, &levels, first)
            }
            OutputJob::Vessels { graph, flows } => store.write_vessels(&graph, &flows),
            OutputJob::Lumen { name, time, values } => {
                store.write_vessel_field(&name, time, &values)
            }
            #[cfg(test)]
            OutputJob::Panic => panic!("a job that panics"),
            #[cfg(test)]
            OutputJob::Gate { started, go } => {
                let _ = started.send(());
                let _ = go.recv();
                Ok(())
            }
        }
    }
}

/// What the run's thread and the writer's share.
#[derive(Default)]
struct State {
    /// The jobs submitted which hold an output time's levels and are not yet written.
    levels: usize,
    /// The host bytes of the other jobs submitted and not yet written.
    queued: u64,
    /// The first error of a job, until the run takes it.
    error: Option<VoxelError>,
    /// Whether a job failed or the run did (the writer dropped unfinished): the writer writes
    /// no job after it.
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
/// byte on any number of them. It holds at most [`PINNED_BUFFERS`] output times' levels
/// unwritten: a field's levels copied from a CUDA device are read into the host's memory as their
/// job starts, giving their page-locked buffer back for the next output time, and the levels past
/// those the device made made on the writer's threads ([`PendingLevels::wait`]). The other jobs
/// wait up to a bound of host bytes ([`QUEUED_BYTES_PER_VOXEL`]). The first error of a job, or
/// its panic, ends the writing: the run's next call returns it. A writer dropped unfinished (a
/// failed run) writes none of the jobs still waiting.
pub struct Writer {
    /// The jobs to the writer's thread; `None` once it is told to finish.
    jobs: Option<Sender<OutputJob>>,
    /// The writer's thread, which gives the store back.
    thread: Option<JoinHandle<Store>>,
    /// The state the threads share.
    shared: Arc<Shared>,
    /// The host bytes the jobs without levels may hold while they wait.
    queue: u64,
}

/// The error of a call after the writer stopped at an error the run has taken.
fn stopped() -> VoxelError {
    VoxelError::Store("the store's writer stopped at an earlier error".into())
}

impl Writer {
    /// The writer of `store` on a thread of its own, the chunks compressed on a pool of
    /// `threads` threads; the jobs without an output time's levels hold at most `queue` host
    /// bytes while they wait (one such job larger than it waits alone).
    ///
    /// Errors: [`VoxelError::Store`] where the pool or the thread cannot be started.
    pub fn new(store: Store, threads: usize, queue: u64) -> Result<Writer, VoxelError> {
        let pool = (rayon::ThreadPoolBuilder::new().num_threads(threads))
            .thread_name(|i| format!("voxel-store-{i}"))
            .build()
            .map_err(|e| {
                VoxelError::Store(format!(
                    "the store's writer: a pool of {threads} threads: {e}"
                ))
            })?;
        let shared = Arc::new(Shared::default());
        let (jobs, received) = channel();
        let theirs = shared.clone();
        let thread = std::thread::Builder::new()
            .name("voxel-store".into())
            .spawn(move || write_jobs(store, &pool, &received, &theirs))
            .map_err(|e| VoxelError::Store(format!("the store's writer: a thread: {e}")))?;
        Ok(Writer {
            jobs: Some(jobs),
            thread: Some(thread),
            shared,
            queue,
        })
    }

    /// Submits `job`, written after the jobs before it. Waits while [`PINNED_BUFFERS`] output
    /// times' levels are unwritten where `job` holds levels, and else while the jobs without
    /// levels unwritten and it would hold more host bytes than the writer's bound.
    ///
    /// Errors: the first error of a job written before ([`VoxelError::Store`] where the store
    /// cannot be written or the writer panicked, [`VoxelError::Cuda`] where a copy from the
    /// device failed), once; then [`VoxelError::Store`] saying the writer stopped.
    pub fn submit(&self, job: OutputJob) -> Result<(), VoxelError> {
        let waiting = Instant::now();
        let (levels, bytes) = (job.holds_levels(), job.bytes());
        let full = |state: &State| {
            if levels {
                state.levels >= PINNED_BUFFERS
            } else {
                state.queued > 0 && state.queued + bytes > self.queue
            }
        };
        let mut state = self.shared.lock();
        while full(&state) && !state.failed {
            state = (self.shared.written.wait(state)).unwrap_or_else(|e| e.into_inner());
        }
        state.waited += waiting.elapsed();
        if state.failed {
            return Err(state.error.take().unwrap_or_else(stopped));
        }
        if levels {
            state.levels += 1;
        } else {
            state.queued += bytes;
        }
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
        let joined = thread.join();
        let mut state = self.shared.lock();
        state.waited += waiting.elapsed();
        match joined {
            _ if state.failed => Err(state.error.take().unwrap_or_else(stopped)),
            Ok(store) => Ok((store, state.waited.as_secs_f64())),
            Err(panic) => Err(panicked(&*panic)),
        }
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        // A writer dropped unfinished (the run failed, and its store is removed): the job being
        // written ends, the jobs waiting are dropped unwritten (their levels' buffers given
        // back), and the writer's thread ends with them. No error: the run returns its own.
        let Some(thread) = self.thread.take() else {
            return;
        };
        self.shared.lock().failed = true;
        self.shared.written.notify_all();
        drop(self.jobs.take());
        let _ = thread.join();
    }
}

/// The error of a panic on the writer's thread, its message where it has one.
fn panicked(panic: &(dyn Any + Send)) -> VoxelError {
    let message = (panic.downcast_ref::<&str>().copied())
        .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("no message");
    VoxelError::Store(format!("the store's writer panicked: {message}"))
}

/// Marks the writing failed where the writer's thread unwinds past it, so that the run's calls
/// waiting on the writer return instead of waiting for ever.
struct Unwinding<'a>(&'a Shared);

impl Drop for Unwinding<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            let mut state = self.0.lock();
            if !state.failed {
                state.failed = true;
                state.error = Some(VoxelError::Store("the store's writer panicked".into()));
            }
            drop(state);
            self.0.written.notify_all();
        }
    }
}

/// The writer's thread: writes the jobs `jobs` to `store` in their order on `pool` until the run
/// stops sending them, none after the first error or panic of one; gives the store back.
fn write_jobs(
    mut store: Store,
    pool: &ThreadPool,
    jobs: &Receiver<OutputJob>,
    shared: &Shared,
) -> Store {
    let _unwinding = Unwinding(shared);
    for job in jobs {
        let (levels, bytes) = (job.holds_levels(), job.bytes());
        let failed = shared.lock().failed;
        let written = if failed {
            // A job after an error is dropped, its levels' buffer given back.
            Ok(())
        } else {
            // A panic of the job (of the store or the codecs) ends the writing as its error does.
            std::panic::catch_unwind(AssertUnwindSafe(|| pool.install(|| job.write(&mut store))))
                .unwrap_or_else(|panic| Err(panicked(&*panic)))
        };
        let mut state = shared.lock();
        if levels {
            state.levels -= 1;
        } else {
            state.queued -= bytes;
        }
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

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::mpsc::channel;
    use std::time::{Duration, Instant};

    use contracts::{GridMeta, RESULT_VOXEL_CONTRACT, VoxelResultMeta};

    use super::{OutputJob, Writer};
    use crate::store::Store;
    use crate::{Grid, VoxelError};

    /// A store of a grid of 4 x 3 x 2 voxels with a field `c` and a property `p` in `out`.
    fn store(out: &Scratch) -> Store {
        let grid = Grid::new([[0.0; 3], [40.0, 30.0, 20.0]], 10.0).unwrap();
        let meta = VoxelResultMeta {
            contract: RESULT_VOXEL_CONTRACT.to_string(),
            grid: GridMeta {
                min_um: grid.min_um,
                voxel_um: grid.voxel_um,
                dims: grid.dims,
            },
            times: vec![0.0],
            fields: vec!["c".into()],
            properties: vec!["p".into()],
            mri_level: None,
            provenance: None,
        };
        let fields = crate::testing::field_infos(&meta);
        Store::create(&out.0, &grid, &meta, &[], &fields).unwrap()
    }

    /// The property `p` of [`store`]'s grid.
    fn property() -> OutputJob {
        OutputJob::Property {
            name: "p".into(),
            info: crate::testing::image_info("p"),
            values: vec![1.0; 24],
            weight: None,
            tags: None,
        }
    }

    /// A directory of the system's temporary directory for a test, removed when dropped, the
    /// test passed or failed.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Scratch {
            let dir = std::env::temp_dir().join(format!("voxel-{name}-{}", std::process::id()));
            if dir.exists() {
                std::fs::remove_dir_all(&dir).unwrap();
            }
            Scratch(dir)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_panic_on_the_writers_thread_fails_the_run_without_a_hang() {
        // Two jobs whose writing panics fill the writer's levels: the third submit waits for
        // the first, whose panic ends the writing with an error instead of leaving the run
        // waiting for ever; the finish after it says the writer stopped. All of it within a
        // minute.
        let out = Scratch::new("writer-panic");
        let store = store(&out);
        let (sent, received) = channel();
        std::thread::spawn(move || {
            let writer = Writer::new(store, 2, 0).unwrap();
            let error = (0..3).find_map(|_| writer.submit(OutputJob::Panic).err());
            sent.send((error, writer.finish().err())).unwrap();
        });
        let (error, finished) = (received.recv_timeout(Duration::from_secs(60)))
            .expect("the writer's panic ends the run within a minute");
        let error = error.expect("a submit returns the panic");
        assert!(matches!(error, VoxelError::Store(_)), "{error}");
        assert!(
            error.to_string().contains("panicked: a job that panics"),
            "{error}"
        );
        let finished = finished.expect("the finish fails");
        assert!(
            finished.to_string().contains("writer stopped"),
            "{finished}"
        );
    }

    #[test]
    fn a_writer_dropped_unfinished_writes_none_of_the_jobs_waiting() {
        // A failed run drops its writer while a job is being written and a property waits: the
        // drop returns once the job being written ends, and the property is not written. A
        // writer that finishes writes it. All of it within a minute.
        for finish in [false, true] {
            let out = Scratch::new(&format!("writer-drop-{finish}"));
            let writer = Writer::new(store(&out), 2, 0).unwrap();
            let (started, has_started) = channel();
            let (go, gate) = channel();
            writer
                .submit(OutputJob::Gate { started, go: gate })
                .unwrap();
            writer.submit(property()).unwrap();
            (has_started.recv_timeout(Duration::from_secs(60))).expect("the gate starts");
            let shared = writer.shared.clone();
            let (sent, received) = channel();
            std::thread::spawn(move || {
                let finished = finish.then(|| writer.finish().map(|_| ()));
                sent.send(finished).unwrap();
            });
            // The drop marks the writing ended before it waits for the job being written.
            let waiting = Instant::now();
            while !finish && !shared.lock().failed {
                assert!(waiting.elapsed() < Duration::from_secs(60), "never marked");
                std::thread::yield_now();
            }
            go.send(()).unwrap();
            let finished = (received.recv_timeout(Duration::from_secs(60)))
                .expect("the writer ends within a minute");
            let written = (out.0.join(crate::store::RESULT_STORE))
                .join("properties/p")
                .exists();
            if finish {
                assert!(matches!(finished, Some(Ok(()))), "{finished:?}");
                assert!(written, "a finished writer writes the property");
            } else {
                assert!(!written, "a dropped writer wrote the property");
                assert!(shared.lock().error.is_none(), "the drop is no error");
            }
        }
    }
}
