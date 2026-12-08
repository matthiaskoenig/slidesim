//! Support for slidesim's tests (a dev-dependency only).
//!
//! [`parallel`] runs selected tests of the current test binary again under `mpiexec`, for the
//! code paths a single process does not take. nextest runs each test in its own process, so each
//! run initializes PETSc (and MPI) once. A test reads the number of processes it runs on with
//! [`ranks`].
//!
//! Usage, in a test file:
//!
//! ```no_run
//! #[test]
//! fn parallel_on_2_processes() {
//!     test_support::parallel(2, &["mpi_world_has_the_expected_size", "some_test"]);
//! }
//! ```
//!
//! A test which compares its results on several numbers of threads runs itself again once per
//! number ([`on_threads`]), since a process has one pool of threads: each run reads its number
//! with [`threads`].
//!
//! For other programs (a binary of the workspace, or a test expected to fail), [`Mpiexec`] makes
//! the `mpiexec` command and [`run_with_timeout`] runs it, a hang killed after [`timeout`].
//!
//! A test which starts `mpiexec` or threads needs an entry in `.config/nextest.toml`
//! (`threads-required`, one test thread per process and thread it runs at once, and the list of
//! the profile ci, whose tests run alone). [`timeout`] stays below nextest's `terminate-after`
//! there ([`TIMEOUT_MAX`]), so that it ends a hanging `mpiexec` with all its processes; and a
//! program which [`run_with_timeout`] started ends when its test does.

use std::ffi::OsStr;
use std::io::{ErrorKind, Read};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

/// Set in the runs [`parallel`] starts under `mpiexec`: the number of processes.
pub const MPI_RANKS: &str = "SLIDESIM_TEST_MPI_RANKS";

/// Set in the runs [`on_threads`] starts: the number of threads of each process.
pub const TEST_THREADS: &str = "SLIDESIM_TEST_THREADS";

/// Set in the runs [`on_threads`] starts: the file of the results of the run.
const TEST_OUT: &str = "SLIDESIM_TEST_OUT";

/// The least factor of [`timeout`], a whole number of at least 1 (default 1), to give the runs
/// more time than the load asks for. `scripts/check.sh` sets it to the factor of its backstops,
/// so that a run has room for a load which rises after it started.
pub const TIMEOUT_SCALE: &str = "SLIDESIM_TEST_TIMEOUT_SCALE";

/// The most [`timeout`] gives a run, in seconds (default 540): below nextest's `terminate-after`
/// of the test (10 min, scaled by `scripts/check.sh`, which sets this a minute below its
/// backstop), so that the run's own kill, of its whole process group, comes first.
pub const TIMEOUT_MAX: &str = "SLIDESIM_TEST_TIMEOUT_MAX";

/// How long a run of a program (a test under `mpiexec`, the `slidesim` binary) which starts now
/// may take before it counts as a hang (a process waiting for another which left a collective
/// call with an error) and fails its test: 300 s times a factor, the load of the machine now
/// (the 1-minute load per CPU this process may run on, rounded up) or [`TIMEOUT_SCALE`] if that
/// is larger, at least 1; at most [`TIMEOUT_MAX`]. A machine loaded while the tests run slows
/// them without failing them.
pub fn timeout() -> Duration {
    let load = std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|text| text.split_whitespace().next()?.parse().ok());
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    let var = |name| std::env::var(name).ok();
    scaled_timeout(
        var(TIMEOUT_SCALE).as_deref(),
        var(TIMEOUT_MAX).as_deref(),
        load,
        cpus,
    )
}

/// [`timeout`] with the values of [`TIMEOUT_SCALE`] and [`TIMEOUT_MAX`] (if they are set), the
/// 1-minute load `load` (if known) and `cpus` CPUs.
fn scaled_timeout(
    least: Option<&str>,
    most: Option<&str>,
    load: Option<f64>,
    cpus: usize,
) -> Duration {
    let whole = |name: &str, s: &str| {
        s.parse::<u32>()
            .ok()
            .filter(|&n| n >= 1)
            .unwrap_or_else(|| panic!("{name}={s}: not a whole number of at least 1"))
    };
    let least = least.map_or(1, |s| whole(TIMEOUT_SCALE, s));
    let most = most.map_or(540, |s| whole(TIMEOUT_MAX, s));
    // `max` takes 1 for a NaN load.
    let by_load = load.map_or(1.0, |l| (l / cpus as f64).ceil().max(1.0));
    let seconds = 300.0 * by_load.max(f64::from(least));
    Duration::from_secs_f64(seconds.min(f64::from(most)))
}

/// The number of processes this test runs on: as started by [`parallel`], else 1.
pub fn ranks() -> usize {
    std::env::var(MPI_RANKS).map_or(1, |n| n.parse().expect("number of processes"))
}

/// `text`, a `summary.json`, without what depends on how it ran rather than on the study: its wall
/// times (`phases`, the last key, and the `seconds` of the cells) and its `threads`.
pub fn without_run_details(text: &str) -> String {
    let at = text.find(",\n  \"phases\": {").expect("phases last");
    let mut kept = Vec::new();
    let mut lines = text[..at].lines();
    while let Some(line) = lines.next() {
        let key = line.trim_start();
        if key.starts_with("\"seconds\": {") || key.starts_with("\"threads\": {") {
            // Up to the end of the object.
            lines.find(|l| l.trim_start().starts_with('}'));
            continue;
        }
        kept.push(line);
    }
    kept.join("\n")
}

/// Runs each of `tests` of the current test binary under `mpiexec -n ranks`, one run per test,
/// and panics unless every process of every run passes. Does nothing inside such a run, and is
/// skipped (with a message) if there is no `mpiexec`.
pub fn parallel(ranks: usize, tests: &[&str]) {
    parallel_with_env(ranks, tests, &[]);
}

/// As [`parallel`], with the environment variables `env` (name, value) set in the runs: for
/// example results of this process for the runs to compare theirs with.
pub fn parallel_with_env(ranks: usize, tests: &[&str], env: &[(&str, &str)]) {
    if std::env::var_os(MPI_RANKS).is_some() {
        // A run under mpiexec: do not start runs from it.
        return;
    }
    let Some(mpiexec) = Mpiexec::find() else {
        eprintln!("skipped: no mpiexec");
        return;
    };
    for test in tests {
        run_test(Some(mpiexec), ranks, test, env);
    }
}

/// The number of threads of each process of this test: as started by [`on_threads`], else 1.
pub fn threads() -> usize {
    std::env::var(TEST_THREADS).map_or(1, |n| n.parse().expect("a number of threads"))
}

/// For the test `test` which compares its results on each of `threads` threads per process, on
/// `ranks` processes. Inside a run of it which this function started (on [`threads`] threads):
/// runs `run`, writes the results it gives (`Some` on one process, for example process 0 after
/// gathering those of the others) for the test which started it, and returns `None`. Else runs
/// `test` again, directly for one process and under `mpiexec` for several, once per entry of
/// `threads`, and returns the results of each, in their order; `None`, with a message, where
/// several processes need an `mpiexec` there is not. The results pass through files beside the
/// test binary (in the target directory; unit tests have no `CARGO_TARGET_TMPDIR`), removed also
/// when a run fails. Panics unless every run passes.
pub fn on_threads(
    ranks: usize,
    threads: &[usize],
    test: &str,
    run: impl FnOnce() -> Option<Vec<u8>>,
) -> Option<Vec<Vec<u8>>> {
    on_threads_with_env(ranks, threads, test, &[], run)
}

/// [`on_threads`], with the environment variables `env` set for the runs it starts.
pub fn on_threads_with_env(
    ranks: usize,
    threads: &[usize],
    test: &str,
    env: &[(&str, &str)],
    run: impl FnOnce() -> Option<Vec<u8>>,
) -> Option<Vec<Vec<u8>>> {
    if let Some(out) = std::env::var_os(TEST_OUT) {
        if let Some(results) = run() {
            std::fs::write(&out, results).unwrap();
        }
        return None;
    }
    let mpiexec = Mpiexec::find();
    if ranks > 1 && mpiexec.is_none() {
        eprintln!("skipped: no mpiexec");
        return None;
    }
    let exe = std::env::current_exe().unwrap();
    let dir = exe.parent().expect("the directory of the test binary");
    let results = threads
        .iter()
        .map(|threads| {
            let file = Removed(dir.join(format!(
                "slidesim-{test}-{ranks}-{threads}-{}.bin",
                std::process::id()
            )));
            let out = &file.0;
            let _ = std::fs::remove_file(out);
            let own = [
                (TEST_THREADS, threads.to_string()),
                (TEST_OUT, out.display().to_string()),
            ];
            let env: Vec<(&str, &str)> = own
                .iter()
                .map(|(k, v)| (*k, v.as_str()))
                .chain(env.iter().copied())
                .collect();
            run_test(mpiexec.filter(|_| ranks > 1), ranks, test, &env);
            std::fs::read(out)
                .unwrap_or_else(|e| panic!("{test} on {threads} threads wrote no results: {e}"))
        })
        .collect();
    Some(results)
}

/// A file removed when it is dropped, also in a panic.
struct Removed(PathBuf);

impl Drop for Removed {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Runs the test `test` of the current test binary on `ranks` processes, under `mpiexec` if
/// given, else directly (one process), with the environment variables `env`, and panics unless
/// every process passes.
fn run_test(mpiexec: Option<Mpiexec>, ranks: usize, test: &str, env: &[(&str, &str)]) {
    let exe = std::env::current_exe().unwrap();
    let mut cmd = match mpiexec {
        Some(mpiexec) => mpiexec.command(ranks, &exe),
        None => {
            assert_eq!(ranks, 1, "several processes need mpiexec");
            let mut cmd = Command::new(&exe);
            cmd.process_group(0);
            cmd
        }
    };
    cmd.args(["--exact", test, "--test-threads", "1", "--color", "never"])
        .env(MPI_RANKS, ranks.to_string())
        .envs(env.iter().copied());
    let Run {
        status,
        stdout,
        stderr,
        limit,
    } = run_with_timeout(cmd);
    let output = format!("{stdout}\n{stderr}");
    let status = status.unwrap_or_else(|| {
        panic!("{test} on {ranks} processes timed out after {limit:?}:\n{output}")
    });
    assert!(
        status.success(),
        "{test} on {ranks} processes failed ({status}):\n{output}"
    );
    // Each process ran the test (and not zero tests): output of the processes may be
    // interleaved, so count the summaries in the whole text.
    let ran = stdout.matches("1 passed; 0 failed").count();
    assert_eq!(
        ran, ranks,
        "{test} ran on {ran} of {ranks} processes:\n{output}"
    );
}

/// The `mpiexec` of the system, for runs of any program on several processes.
#[derive(Debug, Clone, Copy)]
pub struct Mpiexec {
    /// Open MPI, which refuses more processes than cores unless told otherwise.
    open_mpi: bool,
}

impl Mpiexec {
    /// The `mpiexec` on the `PATH`, or `None` if there is none (the caller skips its test).
    /// Panics if it is there but cannot run.
    pub fn find() -> Option<Mpiexec> {
        match Command::new("mpiexec").arg("--version").output() {
            Ok(out) => {
                let version = String::from_utf8_lossy(&out.stdout);
                Some(Mpiexec {
                    open_mpi: version.contains("Open MPI") || version.contains("OpenRTE"),
                })
            }
            Err(e) if e.kind() == ErrorKind::NotFound => None,
            Err(e) => panic!("cannot run mpiexec: {e}"),
        }
    }

    /// Whether it is Open MPI's (else MPICH's).
    pub fn is_open_mpi(&self) -> bool {
        self.open_mpi
    }

    /// `mpiexec -n ranks program`, in its own process group (so that [`run_with_timeout`] can
    /// kill mpiexec and every process), with no binding: the processes keep the CPUs of the
    /// test (Open MPI binds each to a core, or with 3 or more to a socket, of the whole machine
    /// by default, whatever `taskset` confines the test to). Arguments of `program` and the
    /// environment are for the caller to add.
    pub fn command(&self, ranks: usize, program: impl AsRef<OsStr>) -> Command {
        let mut cmd = Command::new("mpiexec");
        if self.open_mpi {
            // More processes than cores is fine for the small meshes of tests.
            cmd.args(["--oversubscribe", "--bind-to", "none"]);
        } else {
            // MPICH's Hydra binds nothing by default; said explicitly.
            cmd.args(["-bind-to", "none"]);
        }
        cmd.args(["-n", &ranks.to_string()])
            .arg(program)
            // An isolated singleton of Open MPI (`OMPI_MCA_ess_singleton_isolated`, set for the
            // tests in .cargo/config.toml) puts `OMPI_MCA_pmix=isolated` in the environment of
            // its process, where it stays after MPI_Finalize: the processes of an mpiexec this
            // process starts would select no PMIx server and crash in MPI_Init.
            .env_remove("OMPI_MCA_pmix")
            // Nor the session directory tree `Petsc::init` gives an isolated singleton: mpiexec
            // makes one of its own (`pid.<pid of mpiexec>` in Open MPI's default tree).
            .env_remove("OMPI_MCA_orte_top_session_dir")
            .process_group(0);
        cmd
    }
}

/// The result of [`run_with_timeout`].
#[derive(Debug)]
pub struct Run {
    /// The exit status, or `None` if the run was killed for taking too long.
    pub status: Option<ExitStatus>,
    pub stdout: String,
    pub stderr: String,
    /// The time the run was given ([`timeout`] when it started).
    pub limit: Duration,
}

/// Runs `cmd` for at most [`timeout`], with its stdout and stderr piped and collected, as the
/// leader of a process group of its own (as [`Mpiexec::command`] makes it). If it takes longer,
/// it is killed with its whole process group.
///
/// The program also ends with the thread which runs this (the parent-death signal, which
/// util-linux's `setpriv --pdeathsig` sets before it executes the program): when nextest ends a
/// test which takes too long, or the test panics, its program does not live on (a program of
/// its own process group escapes nextest's kill of the test's group). `mpiexec` gets TERM, on
/// which it ends its processes too (Open MPI 4.1, tried; on KILL its processes lived on), any
/// other program KILL. This thread spawns the program and waits for it, so the signal comes
/// only when it is gone. Through `setpriv` rather than a `pre_exec` of `cmd`, which would make
/// std fork the process: in a process with MPI initialized, the fork handler of MPICH's
/// libfabric (its EFA provider) aborts it. A test which ends in the few microseconds before
/// `setpriv` sets the signal leaves the program without it. `cmd`'s program, arguments,
/// environment and directory are kept; nothing else of it.
pub fn run_with_timeout(cmd: Command) -> Run {
    let limit = timeout();
    let signal = if Path::new(cmd.get_program()).file_name() == Some(OsStr::new("mpiexec")) {
        "TERM"
    } else {
        "KILL"
    };
    let mut wrapped = Command::new("setpriv");
    wrapped
        .args(["--pdeathsig", signal, "--"])
        .arg(cmd.get_program())
        .args(cmd.get_args())
        .process_group(0);
    for (name, value) in cmd.get_envs() {
        match value {
            Some(value) => wrapped.env(name, value),
            None => wrapped.env_remove(name),
        };
    }
    if let Some(dir) = cmd.get_current_dir() {
        wrapped.current_dir(dir);
    }
    let mut child = wrapped
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("cannot run {cmd:?} (through setpriv): {e}"));
    let read = |mut pipe: Box<dyn Read + Send>| {
        std::thread::spawn(move || {
            let mut text = String::new();
            pipe.read_to_string(&mut text).unwrap();
            text
        })
    };
    let stdout = read(Box::new(child.stdout.take().unwrap()));
    let stderr = read(Box::new(child.stderr.take().unwrap()));
    let start = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break Some(status);
        }
        if start.elapsed() > limit {
            // A leader's group id is its pid; killing a group which does not exist fails, so
            // the child alone is killed as well.
            let group = format!("-{}", child.id());
            let _ = Command::new("kill")
                .args(["-KILL", "--", &group])
                .stderr(Stdio::null())
                .status();
            let _ = child.kill();
            child.wait().unwrap();
            break None;
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    Run {
        status,
        stdout: stdout.join().unwrap(),
        stderr: stderr.join().unwrap(),
        limit,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 300 s times the larger of the factor and the load per CPU, rounded up, at least 1.
    #[test]
    fn timeout_scales_by_the_factor_and_the_load() {
        let minutes = |n: u64| Duration::from_secs(60 * n);
        let most = Some("100000");
        assert_eq!(scaled_timeout(None, most, None, 4), minutes(5));
        assert_eq!(scaled_timeout(Some("1"), most, Some(2.0), 4), minutes(5));
        assert_eq!(scaled_timeout(Some("4"), most, None, 4), minutes(20));
        assert_eq!(scaled_timeout(None, most, Some(4.1), 4), minutes(10));
        assert_eq!(scaled_timeout(None, most, Some(80.0), 18), minutes(25));
        assert_eq!(scaled_timeout(Some("6"), most, Some(80.0), 18), minutes(30));
        assert_eq!(scaled_timeout(None, most, Some(f64::NAN), 4), minutes(5));
    }

    /// At most the cap: 540 s by default, below nextest's 10 min, whatever the load.
    #[test]
    fn timeout_is_capped() {
        let seconds = Duration::from_secs;
        assert_eq!(scaled_timeout(None, None, None, 4), seconds(300));
        assert_eq!(scaled_timeout(None, None, Some(80.0), 18), seconds(540));
        assert_eq!(scaled_timeout(Some("3"), None, None, 4), seconds(540));
        assert_eq!(scaled_timeout(None, None, Some(1e300), 1), seconds(540));
        assert_eq!(
            scaled_timeout(Some("3"), Some("1740"), Some(80.0), 18),
            seconds(1500)
        );
        assert_eq!(
            scaled_timeout(Some("9"), Some("1740"), None, 4),
            seconds(1740)
        );
    }

    #[test]
    #[should_panic(expected = "not a whole number of at least 1")]
    fn timeout_refuses_a_factor_below_1() {
        scaled_timeout(Some("0"), None, None, 1);
    }

    #[test]
    #[should_panic(expected = "SLIDESIM_TEST_TIMEOUT_MAX=0: not a whole number of at least 1")]
    fn timeout_refuses_a_cap_of_zero() {
        scaled_timeout(None, Some("0"), None, 1);
    }

    #[test]
    #[should_panic(expected = "not a whole number of at least 1")]
    fn timeout_refuses_a_fraction() {
        scaled_timeout(Some("1.5"), None, None, 1);
    }
}
