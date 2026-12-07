//! A process which exits while a thread that loaded the engine's kernels ends, as a program
//! does that drops its rayon pool just before `main` returns: the exit leaves the heap intact.
//! The thread's end once ran NVRTC's destructor of its state per thread beside the exit's
//! handlers, and glibc aborted the process now and then (`double free or corruption (out)`,
//! `corrupted double-linked list`); now every NVRTC call runs on the engine's one thread of
//! NVRTC, which never ends.
//!
//! The test needs a CUDA device: without one it prints `SKIP: no CUDA device` and passes, and
//! fails where `SLIDESIM_REQUIRE_CUDA=1` ([`voxel::testing::cuda_or_skip`]).

use std::path::Path;
use std::process::Command;

use contracts::Precision;
use rayon::ThreadPoolBuilder;
use voxel::CudaDevice;
use voxel::testing::cuda_or_skip;

/// Set in the processes the test starts: they run [`exit_as_the_pool_thread_ends`].
const CHILD_ENV: &str = "VOXEL_EXIT_CUDA_CHILD";

/// The processes the test starts. Before the fix about one in five aborted under glibc's
/// checks of the heap (`MALLOC_CHECK_=3`) on an RTX 4090, so all 40 passing had a chance of
/// about 1e-4.
const RUNS: usize = 40;

/// The name of the test, which its processes run alone.
const TEST: &str =
    "a_process_exiting_as_a_pool_thread_that_loaded_kernels_ends_keeps_its_heap_intact";

/// A kernel to compile and load.
const SOURCE: &str = "extern \"C\" __global__ void fill(REAL *x) { x[threadIdx.x] = 1; }";

/// The library of glibc's checks of the heap (glibc 2.34 or later), where the system has it:
/// with `MALLOC_CHECK_=3` it checks every block a `free` gives back, so a corrupted heap aborts
/// the process at once rather than now and then.
fn malloc_debug() -> Option<&'static str> {
    [
        "/lib/x86_64-linux-gnu/libc_malloc_debug.so.0",
        "/usr/lib/x86_64-linux-gnu/libc_malloc_debug.so.0",
        "/usr/lib64/libc_malloc_debug.so.0",
        "/lib64/libc_malloc_debug.so.0",
    ]
    .into_iter()
    .find(|path| Path::new(path).exists())
}

/// A process of the test: a pool's one thread opens the device and loads a module (NVRTC's
/// version and architectures read, the PTX compiled or read from the cache), the pool is
/// dropped, which does not wait for its thread to end, and the process exits at once.
fn exit_as_the_pool_thread_ends() -> ! {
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
    drop(device);
    let exe = std::env::current_exe().unwrap();
    let debug = malloc_debug();
    if debug.is_none() {
        eprintln!("no libc_malloc_debug: the processes run without glibc's checks of the heap");
    }
    for run in 0..RUNS {
        let mut process = Command::new(&exe);
        process
            .args(["--exact", TEST, "--nocapture", "--test-threads=1"])
            .env(CHILD_ENV, "1");
        if let Some(library) = debug {
            process.env("LD_PRELOAD", library).env("MALLOC_CHECK_", "3");
        }
        let out = process.output().unwrap();
        assert!(
            out.status.success(),
            "process {} of {RUNS}: {}\n{}",
            run + 1,
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
