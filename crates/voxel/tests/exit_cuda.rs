//! A process which exits while a thread that loaded the engine's kernels ends, as a program
//! does that drops its rayon pool just before `main` returns: the exit leaves the heap intact.
//! The thread's end once ran NVRTC's destructor of its per-thread state beside the exit's
//! handlers, and glibc aborted the process now and then (`double free or corruption (out)`,
//! `corrupted double-linked list`). Now every NVRTC call runs on one engine thread, which never
//! ends.
//!
//! The test needs a CUDA device: without one it prints `SKIP: no CUDA device` and passes, and
//! fails where `VOXSTRATA_REQUIRE_CUDA=1` ([`voxel::testing::cuda_or_skip`]).

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use contracts::Precision;
use rayon::ThreadPoolBuilder;
use voxel::CudaDevice;
use voxel::testing::cuda_or_skip;

/// Set in the processes the test starts: they run [`exit_as_the_pool_thread_ends`].
const CHILD_ENV: &str = "VOXEL_EXIT_CUDA_CHILD";

/// The processes the test starts, one after the other. Before the fix 10 of 10 runs of the test
/// failed on an RTX 4090, at process 2 to 74; with it the test takes about 25 s there.
const RUNS: usize = 80;

/// The longest a process of the test may take before it is ended and the test fails.
const CHILD_TIMEOUT: Duration = Duration::from_secs(60);

/// The longest all processes of the test may take together before the running one is ended and
/// the test fails: well below the 600 s after which nextest ends the test
/// (`.config/nextest.toml`).
const TEST_TIMEOUT: Duration = Duration::from_secs(300);

/// The name of the test, which its processes run alone.
const TEST: &str =
    "a_process_exiting_as_a_pool_thread_that_loaded_kernels_ends_keeps_its_heap_intact";

/// The line a process of the test prints when it starts its work: a process that ran no test does
/// not print it.
const MARKER: &str = "exit_cuda child: the test runs";

/// A kernel to compile and load.
const SOURCE: &str = "extern \"C\" __global__ void fill(REAL *x) { x[threadIdx.x] = 1; }";

/// The library of glibc's checks of the heap (glibc 2.34 or later), found beside the
/// `libc.so.6` this process has loaded, where the system has it: with `MALLOC_CHECK_=3` it checks
/// every block a `free` gives back, so a corrupted heap aborts the process at once rather than
/// now and then.
fn malloc_debug() -> Option<PathBuf> {
    let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
    let libc = (maps.lines())
        .filter_map(|line| line.split_whitespace().nth(5))
        .find(|path| path.ends_with("/libc.so.6"))?;
    let library = Path::new(libc).parent()?.join("libc_malloc_debug.so.0");
    library.exists().then_some(library)
}

/// A directory of the test's own in Cargo's directory of the integration tests' temporary files
/// (under the target directory), removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Scratch {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("voxel-exit-cuda-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A process of the test: a pool's one thread opens the device and loads a module in each
/// precision (NVRTC's version and architectures read, the PTX compiled or read from the test's
/// cache), the pool is dropped, which does not wait for its thread to end, and the process exits
/// at once.
fn exit_as_the_pool_thread_ends() -> ! {
    // The marker first: a write between the pool's drop and the exit gives the pool's thread the
    // time to end before the exit, and the race is seldom seen.
    let mut out = std::io::stdout();
    writeln!(out, "{MARKER}").unwrap();
    out.flush().unwrap();
    let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    pool.install(|| {
        let device = CudaDevice::open(0).unwrap();
        for precision in [Precision::Single, Precision::Double] {
            device.module("exit", SOURCE, precision, &[]).unwrap();
        }
    });
    drop(pool);
    std::process::exit(0)
}

#[test]
fn a_process_exiting_as_a_pool_thread_that_loaded_kernels_ends_keeps_its_heap_intact() {
    if std::env::var_os(CHILD_ENV).is_some() {
        exit_as_the_pool_thread_ends();
    }
    let Some(device) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    drop(device);
    let exe = std::env::current_exe().unwrap();
    let debug = malloc_debug();
    if debug.is_none() {
        eprintln!("no libc_malloc_debug: the processes run without glibc's checks of the heap");
    }
    // The cache of NVRTC's PTX, the test's own: the first process compiles the kernels on its
    // pool's thread, the others read them from it. The driver's cache of its compiles of the PTX
    // is the user's, as for any CUDA program. Before the fix, with a driver's cache of the test's
    // own the test failed about half as often; with none (`CUDA_CACHE_DISABLE=1`), or with every
    // process compiling with NVRTC, it never failed in 3 runs each (40 processes a run).
    let scratch = Scratch::new();
    let test_started = Instant::now();
    for run in 1..=RUNS {
        // The output goes to files, which a process never waits on as it would on a full pipe.
        let (out, err) = (
            scratch.0.join(format!("{run}.stdout")),
            scratch.0.join(format!("{run}.stderr")),
        );
        let mut process = Command::new(&exe);
        process
            .args(["--exact", TEST, "--nocapture", "--test-threads=1"])
            .env(CHILD_ENV, "1")
            .env("XDG_CACHE_HOME", &scratch.0)
            .stdout(File::create(&out).unwrap())
            .stderr(File::create(&err).unwrap());
        if let Some(library) = &debug {
            process.env("LD_PRELOAD", library).env("MALLOC_CHECK_", "3");
        }
        let mut child = process.spawn().unwrap();
        let started = Instant::now();
        let status = loop {
            if let Some(status) = child.try_wait().unwrap() {
                break status;
            }
            let late = if started.elapsed() > CHILD_TIMEOUT {
                Some(format!(
                    "process {run} of {RUNS} still runs after {CHILD_TIMEOUT:?}"
                ))
            } else if test_started.elapsed() > TEST_TIMEOUT {
                Some(format!(
                    "the test still runs after {TEST_TIMEOUT:?}, at process {run}"
                ))
            } else {
                None
            };
            if let Some(late) = late {
                let _ = child.kill();
                let _ = child.wait();
                panic!("{late}: ended");
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        let (stdout, stderr) = (
            std::fs::read_to_string(&out).unwrap_or_default(),
            std::fs::read_to_string(&err).unwrap_or_default(),
        );
        assert!(
            status.success(),
            "process {run} of {RUNS}: {status}\n{stderr}"
        );
        assert!(
            stdout.contains(MARKER),
            "process {run} of {RUNS} ran no test: {stdout}\n{stderr}"
        );
    }
}
