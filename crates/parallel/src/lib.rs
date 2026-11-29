//! The threads of a slidesim process: one rayon pool ([`Parallel`]), built at the first
//! [`Parallel::new`] and kept for the rest of the process, so that no thread is made per run or
//! per step. The crates which run loops on it (`petsc`, `pde`, `cells`, `simulation`) depend on
//! this one, which depends on none of them.
//!
//! The pool counts its owner: of its `N` threads, one is the thread which built it, which runs
//! the work it hands to the pool ([`Parallel::run`]) itself and takes part in it, and `N - 1` are
//! threads of the pool's own (`ThreadPoolBuilder::num_threads(N).use_current_thread()`). With
//! `N = 1` no thread is made: the owner runs everything alone, also on a target without threads
//! (the browser build without them). PETSc stays on the owner, the thread which initialized it
//! (`petsc::owner_thread_check`): the pool's threads run Rust loops on memory borrowed from it.
//!
//! [`default_threads`] is the count of a process without one given: the CPUs of its affinity
//! mask, shared with the other processes of its node when their masks overlap.

use std::sync::{Arc, Mutex};

use rayon::{ThreadPool, ThreadPoolBuilder};

/// The errors of [`Parallel::new`].
#[derive(Debug, thiserror::Error)]
pub enum ParallelError {
    #[error("the number of threads is 0: at least 1")]
    NoThreads,
    /// The process has its pool, of another number of threads: a process has one pool.
    #[error("the threads of this process are {threads}, not {requested}: it has one pool")]
    OtherCount { threads: usize, requested: usize },
    /// The pool of the process was built on another thread, and the calling thread is none of
    /// its threads: work it handed to the pool would wait for the owner (with 1 thread, forever).
    #[error("the thread pool of this process belongs to another thread")]
    OtherThread,
    /// rayon could not build the pool (for example a thread which cannot be made, or the
    /// calling thread already a thread of another pool).
    #[error("cannot build the thread pool: {0}")]
    Build(#[from] rayon::ThreadPoolBuildError),
}

/// The thread pool of the process (see the crate documentation): cheap to clone, every clone
/// the same pool.
#[derive(Clone, Debug)]
pub struct Parallel {
    pool: Arc<ThreadPool>,
}

/// The pool of the process, once built.
static POOL: Mutex<Option<Parallel>> = Mutex::new(None);

impl Parallel {
    /// The pool of the process, of `threads` threads: built at the first call, the calling thread
    /// one of them (its owner), and the same pool at every later call, from a thread of the pool.
    ///
    /// Errors: `threads` is 0 ([`ParallelError::NoThreads`]), the process has its pool already
    /// of another number of threads ([`ParallelError::OtherCount`]) or built on another thread,
    /// which the calling thread is not one of ([`ParallelError::OtherThread`]), or rayon cannot
    /// build it.
    pub fn new(threads: usize) -> Result<Parallel, ParallelError> {
        if threads == 0 {
            return Err(ParallelError::NoThreads);
        }
        let mut pool = POOL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(parallel) = &*pool {
            return if parallel.threads() != threads {
                Err(ParallelError::OtherCount {
                    threads: parallel.threads(),
                    requested: threads,
                })
            } else if parallel.pool.current_thread_index().is_none() {
                Err(ParallelError::OtherThread)
            } else {
                Ok(parallel.clone())
            };
        }
        let built = ThreadPoolBuilder::new()
            .num_threads(threads)
            .use_current_thread()
            .thread_name(|index| format!("slidesim-{index}"))
            .build()?;
        let parallel = Parallel {
            pool: Arc::new(built),
        };
        *pool = Some(parallel.clone());
        Ok(parallel)
    }

    /// The number of threads of the pool, its owner included.
    pub fn threads(&self) -> usize {
        self.pool.current_num_threads()
    }

    /// Runs `f` in the pool and returns its result: rayon's parallel iterators and joins in `f`
    /// run on the threads of the pool. Called on the owner, `f` runs on it.
    pub fn run<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        self.pool.install(f)
    }
}

/// The threads of a process by default, for the `mask` CPUs of its affinity mask and the
/// `ranks_on_node` processes of its node: its mask shared between them where `masks_overlap`
/// (an `mpiexec` which does not bind its processes, or a `taskset` around all of them), at least
/// 1; its mask as it is where each process has CPUs of its own.
pub fn default_threads(mask: usize, ranks_on_node: usize, masks_overlap: bool) -> usize {
    if masks_overlap {
        (mask / ranks_on_node.max(1)).max(1)
    } else {
        mask.max(1)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::Mutex;

    use super::*;

    #[test]
    fn default_threads_divides_overlapping_masks() {
        assert_eq!(default_threads(10, 4, true), 2);
        assert_eq!(default_threads(10, 4, false), 10);
        assert_eq!(default_threads(10, 1, true), 10);
        // More processes than CPUs: one thread each.
        assert_eq!(default_threads(2, 4, true), 1);
    }

    /// `Parallel::new(4)` runs 4 distinct threads, the owner one of them, and is the pool of the
    /// process from then on. (One test: the pool is the process's, and the owner its thread.)
    #[test]
    fn threads_count_includes_the_owner() {
        let owner = std::thread::current().id();
        let parallel = Parallel::new(4).unwrap();
        assert_eq!(parallel.threads(), 4);
        let ids = Mutex::new(BTreeSet::new());
        parallel.pool.broadcast(|_| {
            ids.lock()
                .unwrap()
                .insert(format!("{:?}", std::thread::current().id()));
        });
        let ids = ids.into_inner().unwrap();
        assert_eq!(ids.len(), 4, "{ids:?}");
        assert!(ids.contains(&format!("{owner:?}")), "{ids:?}");
        // Work handed to the pool from the owner runs on it.
        assert_eq!(parallel.run(|| std::thread::current().id()), owner);
        // The same pool again, and no other.
        assert_eq!(Parallel::new(4).unwrap().threads(), 4);
        assert!(matches!(
            Parallel::new(2),
            Err(ParallelError::OtherCount {
                threads: 4,
                requested: 2
            })
        ));
        assert!(matches!(Parallel::new(0), Err(ParallelError::NoThreads)));
        // Not from a thread outside the pool: its work would wait for the owner.
        let other = std::thread::spawn(|| Parallel::new(4).map(|_| ()));
        assert!(matches!(
            other.join().unwrap(),
            Err(ParallelError::OtherThread)
        ));
    }
}
