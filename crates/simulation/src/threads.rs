//! The threads of a run ([`Threads`]): the thread pool of the process ([`Parallel`]) and where
//! its number of threads came from. `voxstrata run --threads N` gives it, else the environment
//! variable [`THREADS_ENV`], else the default: the CPUs of the process
//! (`std::thread::available_parallelism`: on Linux its affinity mask, or the CPU quota of its
//! cgroup where that is lower), divided between the processes of its node when their affinity
//! masks overlap (an `mpiexec` which does not bind its processes, or a `taskset` around all of
//! them), as they are when each process has CPUs of its own ([`parallel::default_threads`]). A
//! count given above the CPUs of the process is taken, with a warning on stderr.

use anyhow::{Context, Result, anyhow};
use contracts::ThreadsSource;
use parallel::{Parallel, default_threads};
use petsc::Comm;

/// The environment variable of the number of threads, below `voxstrata run --threads`.
pub const THREADS_ENV: &str = "VOXSTRATA_THREADS";

/// The bytes of an affinity mask: a bit per CPU, of the CPUs below 1024 (`CPU_SETSIZE`).
const MASK_BYTES: usize = 1024 / 8;

/// The threads of a run: the pool of the process and where its number came from (see the module
/// documentation).
#[derive(Clone, Debug)]
pub struct Threads {
    pub parallel: Parallel,
    pub source: ThreadsSource,
}

impl Threads {
    /// The threads of `cli` (`voxstrata run --threads`), else of `env` (the value of
    /// [`THREADS_ENV`]), else the default, for a process of `comm`: the pool of the process,
    /// built at the first call ([`Parallel::new`]), the calling thread one of its threads; a
    /// warning on stderr where they are more than the CPUs of the process. Collective: the
    /// processes of a node compare their affinity masks whatever is given.
    ///
    /// Errors: `env` is not an integer of at least 1, `cli` is 0, the process has its pool
    /// already of another number of threads, the pool cannot be built.
    pub fn from_options(cli: Option<usize>, env: Option<&str>, comm: &Comm) -> Result<Threads> {
        let masks = comm
            .gather_on_node(&affinity_mask())
            .context("cannot compare the affinity masks of the processes of the node")?;
        let cpus = available_cpus();
        let default = default_threads(cpus, masks.len(), overlap(&masks));
        let (threads, source) = requested(cli, env, default)?;
        if threads > cpus {
            eprintln!(
                "warning: process {}: {threads} threads on {cpus} CPUs, so they wait for each \
                 other's CPUs",
                comm.rank()
            );
        }
        let parallel = Parallel::new(threads).context("cannot start the threads")?;
        Ok(Threads { parallel, source })
    }
}

/// The number of threads and its source: `cli` before `env` before `default`.
fn requested(
    cli: Option<usize>,
    env: Option<&str>,
    default: usize,
) -> Result<(usize, ThreadsSource)> {
    if let Some(threads) = cli {
        return Ok((threads, ThreadsSource::Cli));
    }
    if let Some(text) = env {
        let threads = text
            .trim()
            .parse::<usize>()
            .ok()
            .filter(|&n| n >= 1)
            .ok_or_else(|| {
                anyhow!(
                    "{THREADS_ENV}={text:?} is not a number of threads (an integer, at least 1)"
                )
            })?;
        return Ok((threads, ThreadsSource::Env));
    }
    Ok((default, ThreadsSource::Default))
}

/// The CPUs this process may run on, at least 1.
fn available_cpus() -> usize {
    std::thread::available_parallelism().map_or(1, std::num::NonZero::get)
}

/// Whether two of `masks` share a CPU.
fn overlap(masks: &[Vec<u8>]) -> bool {
    masks.iter().enumerate().any(|(i, a)| {
        masks[i + 1..]
            .iter()
            .any(|b| a.iter().zip(b).any(|(x, y)| x & y != 0))
    })
}

/// The affinity mask of this process (`sched_getaffinity`): bit `c % 8` of byte `c / 8` for the
/// CPU `c`; where there is none, the first [`available_cpus`] CPUs.
fn affinity_mask() -> Vec<u8> {
    let mut mask = vec![0u8; MASK_BYTES];
    let mut set = |cpu: usize| mask[cpu / 8] |= 1 << (cpu % 8);
    #[cfg(target_os = "linux")]
    {
        // SAFETY: an all-zero `cpu_set_t` is the empty set, which the call fills.
        let mut cpus: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        // SAFETY: `cpus` is a `cpu_set_t` of the size passed.
        let got = unsafe {
            libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut cpus)
        } == 0;
        if got {
            (0..MASK_BYTES * 8)
                // SAFETY: `cpu` is below `CPU_SETSIZE`, a CPU of the set.
                .filter(|&cpu| unsafe { libc::CPU_ISSET(cpu, &cpus) })
                .for_each(&mut set);
            return mask;
        }
    }
    (0..available_cpus().min(MASK_BYTES * 8)).for_each(&mut set);
    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_threads_beat_env() {
        assert_eq!(
            requested(Some(2), Some("3"), 8).unwrap(),
            (2, ThreadsSource::Cli)
        );
        assert_eq!(
            requested(None, Some("3"), 8).unwrap(),
            (3, ThreadsSource::Env)
        );
        assert_eq!(
            requested(None, Some(" 3\n"), 8).unwrap(),
            (3, ThreadsSource::Env)
        );
        assert_eq!(
            requested(None, None, 8).unwrap(),
            (8, ThreadsSource::Default)
        );
        for bad in ["0", "", "four", "-1", "2.5"] {
            let e = requested(None, Some(bad), 8).unwrap_err();
            assert!(e.to_string().contains(THREADS_ENV), "{e}");
        }
    }

    #[test]
    fn masks_overlap_when_two_share_a_cpu() {
        let mask = |cpus: &[usize]| {
            let mut m = vec![0u8; MASK_BYTES];
            for &c in cpus {
                m[c / 8] |= 1 << (c % 8);
            }
            m
        };
        assert!(!overlap(&[mask(&[0, 1, 2])]));
        assert!(!overlap(&[mask(&[0, 1]), mask(&[2, 3]), mask(&[8, 1000])]));
        assert!(overlap(&[mask(&[0, 1]), mask(&[2, 3]), mask(&[3, 9])]));
        assert!(overlap(&[mask(&[0, 9]), mask(&[9])]));
    }

    /// The mask of this process has the CPUs it may run on.
    #[test]
    fn affinity_mask_counts_the_cpus() {
        let mask = affinity_mask();
        let cpus: u32 = mask.iter().map(|b| b.count_ones()).sum();
        assert!(cpus as usize >= available_cpus(), "{cpus}");
    }
}
