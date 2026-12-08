//! Thin safe wrappers around PETSc.
//!
//! [`Petsc::init`] initializes PETSc (once per process) and installs an error handler which
//! neither prints nor aborts: every failing PETSc call returns an [`Error`] carrying the PETSc
//! message and traceback (see [`chk!`]). Dropping [`Petsc`] finalizes PETSc; after that, every
//! wrapper call returns an error (`PETSC_ERR_ORDER`) and dropped objects are leaked instead of
//! destroyed. One exception: if [`Petsc`] is dropped inside a callback called by PETSc (for
//! example by a [`ShellOperator`] owning it, dropped with its matrix or during `mult`), PETSc
//! code is on the stack, so PETSc is not finalized but stays initialized (and usable through
//! the wrappers) for the rest of the process.
//!
//! A solver whose solve failed ([`Ksp::solve`], [`Ts::solve`]) is leaked too when dropped: PETSc
//! returns errors without restoring the state of the objects they passed through, and destroying
//! them can free memory twice. If PETSc reports an error when a vector, matrix, mesh or solver is
//! destroyed, the drop panics with it: the state of PETSc is corrupt.
//!
//! PETSc is not thread safe: no type here is `Send` or `Sync`, and PETSc is called from one
//! thread, its owner, the thread which initialized it ([`Petsc::init`]). Other threads (those of
//! a pool) run Rust code on memory borrowed from PETSc between two calls of the owner. In debug
//! builds every wrapper checks that it runs on the owner ([`owner_thread_check`]).
//!
//! The one exception is the end of the run on a panic ([`Petsc::abort_world_on_panic`]): the
//! panicking thread, which may be one of a pool, flushes PETSc's output and calls `MPI_Abort`
//! itself. PETSc initializes MPI at `MPI_THREAD_FUNNELED` at most, under which the MPI standard
//! leaves a call from another thread undefined; MPICH and Open MPI end every process on it all
//! the same, and the process ends there, so nothing runs after it.
//!
//! ```compile_fail
//! fn send<T: Send>() {}
//! send::<petsc::Comm>();
//! ```
//!
//! ```compile_fail
//! fn sync<T: Sync>() {}
//! sync::<petsc::Comm>();
//! ```
//!
//! The raw bindings are re-exported as [`sys`], and every wrapper gives its raw handle with
//! `as_raw()`, for the PETSc API not wrapped here.

mod dm;
mod error;
mod fe;
mod ksp;
mod matrix;
mod metric;
mod options;
mod pc;
mod sf;
mod snes;
mod ts;
mod vector;
mod viewer;

use std::cell::Cell;
use std::ffi::{CStr, CString, c_char, c_int};
use std::io::Write;
use std::marker::PhantomData;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

pub use petsc_sys as sys;

pub use dm::{Dm, InsertMode, LocalOffsets, Partitioner, Point};
use error::check;
pub use error::{Error, Result};
#[doc(hidden)]
pub use error::{check as __check, ensure_alive as __ensure_alive};
pub use fe::{Fe, Quadrature, Tabulation};
pub use ksp::{ConvergedReason, Ksp};
pub use matrix::{Matrix, ShellOperator};
#[cfg(feature = "test-counters")]
pub use matrix::{ThreadedMults, threaded_mults};
pub use metric::MetricOptions;
pub use options::{OptionsScope, get as global_option, set_global_reproducible_ptap};
pub use pc::Pc;
pub use sf::{Leaf, Sf};
pub use snes::Snes;
pub use ts::{ExactFinalTime, Implicit, ProblemType, Ts};
#[cfg(feature = "test-counters")]
pub use vector::threaded_vec_ops;
pub use vector::{AsVec, AsVecMut, MemoryType, Operand, VecKernels, VecMut, VecRef, Vector};
pub use viewer::Viewer;

/// Number of CUDA devices visible to this process, or zero for a PETSc build without CUDA.
pub fn cuda_device_count() -> Result<usize> {
    error::ensure_alive("cudaGetDeviceCount")?;
    let mut count = 0;
    // SAFETY: count is a writable size_t for the duration of the call.
    check(
        unsafe { sys::petsc_sys_cuda_device_count(&raw mut count) },
        "cudaGetDeviceCount",
    )?;
    Ok(count)
}

static INITIALIZED: AtomicBool = AtomicBool::new(false);

/// The MCA parameter of Open MPI 4 for the top of a process's session directory tree, read from
/// the environment by `MPI_Init`.
#[cfg(target_os = "linux")]
const OPEN_MPI_TOP_SESSION_DIR: &str = "OMPI_MCA_orte_top_session_dir";

/// Gives this process a session directory tree of its own if it is an isolated singleton of
/// Open MPI (`OMPI_MCA_ess_singleton_isolated`, set for the tests in .cargo/config.toml), before
/// `MPI_Init`: [`OPEN_MPI_TOP_SESSION_DIR`] is `ompi.<uid>.singleton.<pid>` in Open MPI's
/// temporary directory, which Open MPI removes when the process finalizes.
///
/// Open MPI 4 names every isolated singleton alike (`[[0,1],0]`), so that by default all of them
/// of a user on a machine share the session directory `ompi.<host>.<uid>/jf.0/1/0` in the
/// temporary directory, and each one removes the whole of `jf.0` when it finalizes, under the
/// others which still run. A singleton which starts meanwhile fails in `MPI_Init` ("A call to
/// mkdir was unable to create the desired directory ... File exists": the directory its `mkdir`
/// found is gone when it looks at it).
///
/// Set whatever the process inherited: a singleton started by another (the CLI by a test) has its
/// value. A process started by a launcher (`mpiexec`, Slurm) is not a singleton and is left
/// alone; its session directory is its launcher's.
///
/// A process which exits without finalizing MPI (PETSc dropped inside a callback stays
/// initialized) removes the tree at its exit ([`remove_session_dir`]), which Open MPI leaves.
#[cfg(target_os = "linux")]
fn own_open_mpi_session_dir() {
    let env = |name| std::env::var_os(name).filter(|v| !v.is_empty());
    let isolated = std::env::var("OMPI_MCA_ess_singleton_isolated").is_ok_and(|v| {
        let v = v.trim().to_ascii_lowercase();
        ["true", "yes", "enabled"].contains(&v.as_str()) || v.parse::<i64>().is_ok_and(|n| n != 0)
    });
    let launched = ["OMPI_COMM_WORLD_SIZE", "PMIX_RANK", "PMI_SIZE"]
        .into_iter()
        .any(|name| std::env::var_os(name).is_some());
    if !isolated || launched {
        return;
    }
    // Open MPI's temporary directory: `orte_tmpdir_base`, else that of `opal_tmp_directory`.
    let tmp = ["OMPI_MCA_orte_tmpdir_base", "TMPDIR", "TEMP", "TMP"]
        .into_iter()
        .find_map(env)
        .unwrap_or_else(|| "/tmp".into());
    // SAFETY: geteuid cannot fail.
    let uid = unsafe { libc::geteuid() };
    let top =
        std::path::Path::new(&tmp).join(format!("ompi.{uid}.singleton.{}", std::process::id()));
    // SAFETY: once per process (`INITIALIZED`), before PETSc and MPI start, on the thread which
    // then initializes them; Rust reads the environment under std's lock, and the C libraries of
    // slidesim read it in PETSc and MPI only, which run on this thread.
    unsafe { std::env::set_var(OPEN_MPI_TOP_SESSION_DIR, &top) };
    if SESSION_DIR.set((std::process::id(), top)).is_ok() {
        // SAFETY: an `extern "C"` fn without arguments, which does not unwind. A failure to
        // register leaves the tree, as Open MPI would.
        unsafe { libc::atexit(remove_session_dir) };
    }
}

/// The process which set [`OPEN_MPI_TOP_SESSION_DIR`] and its value.
#[cfg(target_os = "linux")]
static SESSION_DIR: std::sync::OnceLock<(u32, std::path::PathBuf)> = std::sync::OnceLock::new();

/// At the exit of the process: removes its session directory tree of Open MPI
/// ([`own_open_mpi_session_dir`]) if it is still there, as it is when MPI is not finalized. In
/// the process which made it only, not in a child forked without `exec`.
#[cfg(target_os = "linux")]
extern "C" fn remove_session_dir() {
    if let Some((pid, top)) = SESSION_DIR.get()
        && *pid == std::process::id()
    {
        // Gone already when MPI was finalized; other errors are ignored at the exit.
        let _ = std::fs::remove_dir_all(top);
    }
}

/// Nothing: slidesim runs Open MPI on Linux only.
#[cfg(not(target_os = "linux"))]
fn own_open_mpi_session_dir() {}

thread_local! {
    /// Whether this thread initialized PETSc: its owner.
    static OWNER: Cell<bool> = const { Cell::new(false) };
}

/// Panics, in debug builds, unless PETSc is not initialized yet or this thread is its owner, the
/// thread which initialized it ([`Petsc::init`]): the check of the wrappers before each call into
/// PETSc and MPI (also when they destroy an object). Nothing in release builds.
pub fn owner_thread_check() {
    #[cfg(debug_assertions)]
    assert!(
        !INITIALIZED.load(Ordering::Relaxed) || OWNER.with(Cell::get),
        "PETSc called from {:?}, not from its owner, the thread which initialized it",
        std::thread::current()
            .name()
            .unwrap_or("a thread without a name")
    );
}

/// Whether this thread is the owner of PETSc, the thread which initialized it (for the counters of
/// the tests).
#[cfg(feature = "test-counters")]
pub(crate) fn is_owner() -> bool {
    OWNER.with(Cell::get)
}

/// Whether PETSc is initialized and not yet finalized, PETSc objects may be destroyed, on the
/// owner thread ([`owner_thread_check`]).
pub(crate) fn alive() -> bool {
    owner_thread_check();
    initialized()
}

/// Whether PETSc is initialized and not yet finalized, on any thread.
fn initialized() -> bool {
    unsafe { sys::PetscInitializeCalled && !sys::PetscFinalizeCalled }
}

/// `usize` to `PetscInt`, or an error naming `what`.
pub(crate) fn to_int(n: usize, what: &str) -> Result<sys::PetscInt> {
    sys::PetscInt::try_from(n).map_err(|_| {
        Error::new(
            sys::PETSC_ERR_ARG_OUTOFRANGE,
            format!("{what} = {n} does not fit in PetscInt"),
        )
    })
}

/// `s` as a C string, or an error naming `what` if it contains a NUL character.
pub(crate) fn c_string(s: &str, what: &str) -> Result<CString> {
    CString::new(s).map_err(|_| {
        Error::new(
            sys::PETSC_ERR_ARG_WRONG,
            format!("{what} {s:?} contains a NUL character"),
        )
    })
}

/// A copy of the C string `s`, or `None` if `s` is null.
///
/// # Safety
/// `s` is null or a NUL terminated string, valid for the call.
pub(crate) unsafe fn string_from(s: *const c_char) -> Option<String> {
    if s.is_null() {
        return None;
    }
    // SAFETY: not null, so a valid string (the caller's promise).
    Some(unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned())
}

/// An initialized PETSc (and MPI, if PETSc initialized it). Dropping it finalizes PETSc.
pub struct Petsc {
    // PETSc keeps pointers to the arguments: they live until PetscFinalize.
    _args: Vec<CString>,
    _argv: Vec<*mut c_char>,
}

impl Petsc {
    /// Initializes PETSc with the options `args` (for example `["-ksp_type", "cg"]`, without a
    /// program name). PETSc can be initialized once per process, since MPI cannot be
    /// initialized again after it is finalized.
    pub fn init(args: &[&str]) -> Result<Petsc> {
        let args = std::iter::once("slidesim")
            .chain(args.iter().copied())
            .map(|a| c_string(a, "PETSc option"))
            .collect::<Result<Vec<_>>>()?;
        if INITIALIZED.swap(true, Ordering::SeqCst) {
            return Err(Error::new(
                sys::PETSC_ERR_ORDER,
                "PETSc can be initialized once per process",
            ));
        }
        OWNER.with(|owner| owner.set(true));
        own_open_mpi_session_dir();
        let mut argv: Vec<*mut c_char> = args.iter().map(|a| a.as_ptr().cast_mut()).collect();
        argv.push(null_mut());
        let mut argc = args.len() as c_int;
        let mut argv_ptr = argv.as_mut_ptr();
        // Not `chk!`: PETSc is not initialized yet. SAFETY: `argv` is NULL terminated, and it
        // and the strings live in `Petsc` until PetscFinalize (PETSc keeps pointers to them).
        check(
            unsafe { sys::PetscInitialize(&mut argc, &mut argv_ptr, null(), null()) },
            "PetscInitialize",
        )?;
        let petsc = Petsc {
            _args: args,
            _argv: argv,
        };
        chk!(unsafe { sys::PetscPushErrorHandler(Some(error::record), null_mut()) });
        Ok(petsc)
    }

    /// The options PETSc was initialized with ([`Petsc::init`]), without the program name.
    pub fn options(&self) -> Vec<String> {
        self._args[1..]
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect()
    }

    /// `PETSC_COMM_WORLD`, borrowed from `self`: valid until PETSc is finalized.
    pub fn comm(&self) -> Comm<'_> {
        Comm::new(unsafe { sys::PETSC_COMM_WORLD })
    }

    /// Ends every process of `MPI_COMM_WORLD` with the exit code `code` (`MPI_Abort`), without
    /// finalizing PETSc. For an error on some processes only, which would otherwise leave the
    /// others waiting in a collective call forever; with one process, return the error instead.
    ///
    /// Flushes this process's buffered output first, Rust's standard output and C's `stdio`
    /// streams (`fflush(NULL)`), so that what it printed is not lost: Rust keeps an unfinished
    /// line, and C an unfinished line, or whole blocks if the output is a pipe (MPICH makes C's
    /// stdout unbuffered and Open MPI's `mpiexec` gives a terminal, other launchers need not).
    /// PETSc flushes after each of its own prints; other C code need not.
    ///
    /// Then waits until the launcher has read that output from the pipes of this process's
    /// standard output and error, at most 5 s, as MPICH's `mpiexec` (Hydra) drops what it has not
    /// yet read when the abort reaches it.
    pub fn abort_world(&self, code: i32) -> ! {
        // MPI is initialized while `self` lives.
        abort_world(code)
    }

    /// Makes a panic on this process end every process of `MPI_COMM_WORLD` (as
    /// [`Petsc::abort_world`] with the exit code `code`), after printing
    /// `[rank <rank>] panic: <message> (at <location>)` to stderr, and the backtrace if
    /// `RUST_BACKTRACE` asks for one. Without it, a panicking process would finalize PETSc and MPI
    /// while unwinding (dropping `Petsc`) and wait there for the others, which wait for it in a
    /// collective call: the run hangs. Replaces the panic hook of the process; a panic after
    /// PETSc is finalized only prints, and so does a panic which `parallel::catch_panic` catches
    /// (a bug in a block of work of a pool thread, whose caller returns it as an error).
    pub fn abort_world_on_panic(&self, code: i32) {
        let rank = self.comm().rank();
        std::panic::set_hook(Box::new(move |info| {
            let message = info.payload_as_str().unwrap_or("Box<dyn Any>");
            let location = info
                .location()
                .map_or_else(|| "unknown location".to_string(), ToString::to_string);
            eprintln!("[rank {rank}] panic: {message} (at {location})");
            let backtrace = std::backtrace::Backtrace::capture();
            if backtrace.status() == std::backtrace::BacktraceStatus::Captured {
                eprintln!("{backtrace}");
            }
            // On any thread: a panic of a thread of a pool ends the run too, unless it is caught
            // there, to become an error of the run.
            if initialized() && !parallel::panic_is_caught() {
                abort_world(code);
            }
        }));
    }

    /// `PETSC_COMM_SELF`: this process alone. Borrowed from `self`, as [`Petsc::comm`].
    pub fn comm_self(&self) -> Comm<'_> {
        Comm::self_()
    }

    /// Whether PETSc was built with the external package `name`, for example `ptscotch`
    /// (`PetscHasExternalPackage`; case insensitive).
    pub fn has_external_package(&self, name: &str) -> Result<bool> {
        let name = c_string(name, "package name")?;
        let mut has = false;
        // SAFETY: PETSc reads the name during the call.
        chk!(unsafe { sys::PetscHasExternalPackage(name.as_ptr(), &mut has) });
        Ok(has)
    }

    /// Resets the random generator of the graph partitioner PT-Scotch to its initial seed
    /// (`SCOTCH_randomReset`), so that the next partitioning gives the same partition as the
    /// first in this process; does nothing if PETSc has no PT-Scotch. The generator is global and
    /// otherwise continues from one partitioning to the next. Call it on every process.
    ///
    /// The reset alone makes partitions reproducible only with a PT-Scotch built without threads
    /// and with its deterministic algorithms (`THREADS=OFF`, `SCOTCH_DETERMINISTIC=FULL`, as
    /// `scripts/deps/build-native.sh` builds it): then the partition depends on the graph and the
    /// number of processes only.
    pub fn reset_partitioner_random(&self) {
        // SAFETY: no arguments; PT-Scotch is initialized lazily.
        unsafe { sys::petsc_sys_ptscotch_random_reset() };
    }

    /// The value of the option `name` (for example `-ksp_type`) in the global options database:
    /// `None` if it is not set, `Some("")` if it is set without a value (`PetscOptionsFindPair`).
    pub fn option(&self, name: &str) -> Result<Option<String>> {
        options::get(name)
    }

    /// Sets the option `name` (starting with `-`) to `value`, or without a value, in the global
    /// options database (`PetscOptionsSetValue`).
    pub fn set_option(&self, name: &str, value: Option<&str>) -> Result<()> {
        options::set(name, value)
    }

    /// Removes the option `name` from the global options database (`PetscOptionsClearValue`).
    pub fn clear_option(&self, name: &str) -> Result<()> {
        options::clear(name)
    }

    /// Runs `body` with the option `name` set to `value` (or without a value) in the global
    /// options database, then restores the option as it was, also when `body` fails. An error of
    /// `body` takes precedence over one of restoring.
    pub fn with_option<T, E: From<Error>>(
        &self,
        name: &str,
        value: Option<&str>,
        body: impl FnOnce() -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E> {
        let previous = self.option(name)?;
        self.set_option(name, value)?;
        let result = body();
        let restored = options::restore(name, previous.as_deref());
        let value = result?;
        restored?;
        Ok(value)
    }
}

impl Drop for Petsc {
    fn drop(&mut self) {
        if error::in_callback() {
            // Dropped inside a callback (for example by an operator owning `Petsc`): PETSc code
            // is on the stack and must not see PETSc and MPI finalized under it. PETSc stays
            // initialized for the rest of the process, and keeps pointers to the arguments.
            std::mem::forget(std::mem::take(&mut self._args));
            std::mem::forget(std::mem::take(&mut self._argv));
            return;
        }
        // Nothing to report an error to; PETSc is finalized either way.
        unsafe {
            sys::PetscPopErrorHandler();
            sys::PetscFinalize();
        }
    }
}

/// Flushes the output of this process and ends every process of `MPI_COMM_WORLD` with the exit
/// code `code`: [`Petsc::abort_world`], for a caller which ensures that MPI is initialized.
fn abort_world(code: i32) -> ! {
    // Errors are ignored: the processes end either way.
    let _ = std::io::stdout().flush();
    // SAFETY: PetscFFlush(NULL) is fflush(NULL), which flushes every C output stream.
    let _ = unsafe { sys::PetscFFlush(null_mut()) };
    wait_until_output_is_read(OUTPUT_READ_LIMIT);
    // SAFETY: MPI is initialized (the caller's contract). MPI_Abort does not return; if an MPI
    // implementation does, this process exits all the same.
    unsafe { sys::petsc_sys_mpi_abort(sys::petsc_sys_comm_world(), code) };
    std::process::exit(code)
}

/// How long [`abort_world`] waits for the launcher to read the output of the process.
const OUTPUT_READ_LIMIT: Duration = Duration::from_secs(5);

/// Waits until the reader of each pipe which is this process's standard output or error, the
/// launcher of the process, has read everything written to it, but at most `limit` (a reader
/// which stopped reading, or another thread which goes on writing, does not hold the process),
/// polling the unread bytes (`FIONREAD`) every millisecond: a pipe gives no event when it becomes
/// empty. Does nothing for an output which is not a pipe (a terminal, a file).
///
/// For an abort: MPICH's `mpiexec` (Hydra, 4.0) ends at once when the abort reaches it, and what
/// the proxy of the processes has not read from their pipes by then is lost: the panic message of
/// [`Petsc::abort_world_on_panic`] in one of eight runs on one CPU, a print before
/// [`Petsc::abort_world`] in one of four. The proxy
/// sends what it reads, and then the abort, to `mpiexec` over one connection, in the order it
/// handles them; and it handles the abort, which this process sends after the wait, after any
/// output it has read. So output which the proxy read before the abort comes out before
/// `mpiexec` ends. Linux only (`FIONREAD` on the writing end of a pipe); WASI has no MPI.
fn wait_until_output_is_read(limit: Duration) {
    #[cfg(target_os = "linux")]
    {
        let start = std::time::Instant::now();
        for fd in [libc::STDOUT_FILENO, libc::STDERR_FILENO] {
            // SAFETY: fstat writes the status into the zeroed struct, which is plain data.
            let mut stat: libc::stat = unsafe { std::mem::zeroed() };
            if unsafe { libc::fstat(fd, &mut stat) } != 0
                || stat.st_mode & libc::S_IFMT != libc::S_IFIFO
            {
                continue;
            }
            loop {
                let mut unread: c_int = 0;
                // SAFETY: FIONREAD writes the number of unread bytes into `unread`.
                let read = unsafe { libc::ioctl(fd, libc::FIONREAD, &mut unread) };
                if read != 0 || unread == 0 || start.elapsed() >= limit {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = limit;
}

/// An MPI communicator, borrowed for `'a` from what keeps it alive: [`Petsc`] for
/// `PETSC_COMM_WORLD` and `PETSC_COMM_SELF`, a [`Dm`] for PETSc's communicator of the mesh (freed
/// with the last object on it), an [`OwnedComm`]. To keep a communicator beyond its source, own
/// a reference to it with [`Comm::duplicate`]. Not `Send` or `Sync` (on every MPI: MPICH's
/// handle is an integer).
///
/// Every MPI call goes through a function of petsc-sys's shim: PETSc without MPI (MPIUNI, the
/// wasm32-wasip1 build) defines the MPI functions as macros. There every communicator is the one
/// process: rank 0 of size 1, a reduction or a gather the value itself, a broadcast or a barrier
/// nothing.
///
/// ```compile_fail
/// let petsc = petsc::Petsc::init(&[]).unwrap();
/// let comm = petsc.comm();
/// drop(petsc);
/// comm.rank();
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Comm<'a>(sys::MPI_Comm, PhantomData<(&'a (), *const ())>);

impl<'a> Comm<'a> {
    /// The communicator `raw`, valid for `'a` (the caller's contract).
    pub(crate) fn new(raw: sys::MPI_Comm) -> Comm<'a> {
        Comm(raw, PhantomData)
    }

    /// `PETSC_COMM_SELF`, for a call within this crate while PETSc is initialized.
    pub(crate) fn self_() -> Comm<'static> {
        Comm::new(unsafe { sys::petsc_sys_comm_self() })
    }

    /// A reference of its own to PETSc's inner communicator of this one, valid until it is
    /// dropped, whatever happens to the objects it came from (`PetscCommDuplicate`). Collective:
    /// PETSc built with debugging waits for every process of the communicator here.
    pub fn duplicate(&self) -> Result<OwnedComm> {
        error::ensure_alive("PetscCommDuplicate")?;
        let mut inner = self.0;
        chk!(unsafe { sys::PetscCommDuplicate(self.0, &mut inner, null_mut()) });
        Ok(OwnedComm(std::rc::Rc::new(Reference(inner))))
    }

    /// The rank of this process.
    pub fn rank(&self) -> usize {
        assert!(alive(), "MPI communicator used after PetscFinalize");
        let mut rank: c_int = 0;
        // Cannot fail on a valid communicator (and MPI aborts on errors by default).
        unsafe { sys::petsc_sys_mpi_comm_rank(self.0, &mut rank) };
        rank as usize
    }

    /// The number of processes.
    pub fn size(&self) -> usize {
        assert!(alive(), "MPI communicator used after PetscFinalize");
        let mut size: c_int = 0;
        unsafe { sys::petsc_sys_mpi_comm_size(self.0, &mut size) };
        size as usize
    }

    /// The sum of `x` over all processes (`MPI_Allreduce`).
    pub fn sum_int(&self, x: sys::PetscInt) -> Result<sys::PetscInt> {
        let op = unsafe { sys::petsc_sys_mpi_sum() };
        self.all_reduce(x, unsafe { sys::petsc_sys_mpiu_int() }, op)
    }

    /// The maximum of `x` over all processes (`MPI_Allreduce`).
    pub fn max_int(&self, x: sys::PetscInt) -> Result<sys::PetscInt> {
        let op = unsafe { sys::petsc_sys_mpi_max() };
        self.all_reduce(x, unsafe { sys::petsc_sys_mpiu_int() }, op)
    }

    /// The sum of `x` over all processes (`MPI_Allreduce`).
    pub fn sum_real(&self, x: sys::PetscReal) -> Result<sys::PetscReal> {
        let op = unsafe { sys::petsc_sys_mpi_sum() };
        self.all_reduce(x, unsafe { sys::petsc_sys_mpiu_real() }, op)
    }

    /// The maximum of `x` over all processes (`MPI_Allreduce`).
    pub fn max_real(&self, x: sys::PetscReal) -> Result<sys::PetscReal> {
        let op = unsafe { sys::petsc_sys_mpi_max() };
        self.all_reduce(x, unsafe { sys::petsc_sys_mpiu_real() }, op)
    }

    /// The bytes `data` of the process `root`, on every process (`MPI_Bcast`): the others'
    /// `data` is replaced, whatever its length. For messages of errors which one process found,
    /// so that every process reports the same.
    pub fn broadcast_bytes(&self, root: usize, data: &mut Vec<u8>) -> Result<()> {
        let root_rank = c_int::try_from(root)
            .map_err(|_| Error::new(sys::PETSC_ERR_ARG_OUTOFRANGE, format!("rank {root}")))?;
        let mut length = sys::PetscInt::try_from(data.len()).map_err(|_| {
            Error::new(
                sys::PETSC_ERR_ARG_OUTOFRANGE,
                format!("{} bytes to broadcast", data.len()),
            )
        })?;
        self.broadcast(
            (&raw mut length).cast(),
            1,
            unsafe { sys::petsc_sys_mpiu_int() },
            root_rank,
        )?;
        let length = usize::try_from(length).expect("a length is not negative");
        data.resize(length, 0);
        if length == 0 {
            // MPICH refuses the dangling buffer of an empty vector.
            return Ok(());
        }
        let count = c_int::try_from(length).map_err(|_| {
            Error::new(
                sys::PETSC_ERR_ARG_OUTOFRANGE,
                format!("{length} bytes to broadcast"),
            )
        })?;
        self.broadcast(
            data.as_mut_ptr().cast(),
            count,
            unsafe { sys::petsc_sys_mpi_byte() },
            root_rank,
        )
    }

    /// The bytes `data` of every process on the process `root`, one vector per process in the
    /// order of the ranks (`MPI_Gather` of the lengths, `MPI_Gatherv`): `Some` on `root`, `None`
    /// on the others. Collective.
    ///
    /// Errors (on every process) if `root` is not a rank of the communicator, or if the bytes of
    /// all processes together exceed `i32::MAX` (MPI counts them in an `int`).
    pub fn gather_bytes(&self, root: usize, data: &[u8]) -> Result<Option<Vec<Vec<u8>>>> {
        error::ensure_alive("MPI_Gatherv")?;
        let size = self.size();
        let root_rank = c_int::try_from(root)
            .ok()
            .filter(|_| root < size)
            .ok_or_else(|| {
                Error::new(
                    sys::PETSC_ERR_ARG_OUTOFRANGE,
                    format!("rank {root} of a communicator of {size} processes"),
                )
            })?;
        // Exact: far below 2^53.
        let total = self.sum_real(data.len() as f64)?;
        if total > f64::from(c_int::MAX) {
            return Err(Error::new(
                sys::PETSC_ERR_ARG_OUTOFRANGE,
                format!("{total} bytes to gather; MPI counts them in a 32-bit integer"),
            ));
        }
        let count = c_int::try_from(data.len()).expect("checked against the total");
        let is_root = self.rank() == root;
        let mut counts: Vec<c_int> = vec![0; if is_root { size } else { 1 }];
        // SAFETY: one int in; `counts` holds one per process on the root (and is not written
        // elsewhere).
        let ierr =
            unsafe { sys::petsc_sys_mpi_gather_int(count, counts.as_mut_ptr(), root_rank, self.0) };
        mpi_result(ierr, "MPI_Gather")?;
        let offsets: Vec<c_int> = counts
            .iter()
            .scan(0, |offset, &n| {
                let o = *offset;
                *offset += n;
                Some(o)
            })
            .collect();
        let total = if is_root {
            counts.iter().map(|&n| n as usize).sum()
        } else {
            0
        };
        // MPICH refuses the dangling buffer of an empty vector: at least one byte each.
        let mut gathered = vec![0u8; total.max(1)];
        let one = [0u8];
        let send = if data.is_empty() { &one[..] } else { data };
        // SAFETY: `send` holds `count` bytes; on the root, `gathered` holds the `total` bytes
        // of `counts` at `offsets` (one per process); elsewhere they are not used.
        let ierr = unsafe {
            sys::petsc_sys_mpi_gatherv_bytes(
                send.as_ptr().cast(),
                count,
                gathered.as_mut_ptr().cast(),
                counts.as_ptr(),
                offsets.as_ptr(),
                root_rank,
                self.0,
            )
        };
        mpi_result(ierr, "MPI_Gatherv")?;
        if !is_root {
            return Ok(None);
        }
        Ok(Some(
            offsets
                .iter()
                .zip(&counts)
                .map(|(&o, &n)| gathered[o as usize..(o + n) as usize].to_vec())
                .collect(),
        ))
    }

    /// The bytes `data` of every process of this communicator on this node, on each of them, one
    /// vector per process in the order of their ranks among them
    /// (`MPI_Comm_split_type(MPI_COMM_TYPE_SHARED)`, `MPI_Allgather`): what the processes which
    /// share the memory of a machine compare, as their affinity masks. Collective.
    ///
    /// Errors (on every process) if the processes give bytes of different lengths, or more than
    /// MPI can count in an `int`.
    pub fn gather_on_node(&self, data: &[u8]) -> Result<Vec<Vec<u8>>> {
        error::ensure_alive("MPI_Allgather")?;
        let length = sys::PetscInt::try_from(data.len()).map_err(|_| {
            Error::new(
                sys::PETSC_ERR_ARG_OUTOFRANGE,
                format!("{} bytes to gather", data.len()),
            )
        })?;
        let longest = self.max_int(length)?;
        if -self.max_int(-length)? != longest {
            return Err(Error::new(
                sys::PETSC_ERR_ARG_SIZ,
                "the processes gather bytes of different lengths on their node",
            ));
        }
        let mut node: sys::MPI_Comm = self.0;
        // SAFETY: a valid communicator; `node` receives a communicator of its own.
        let ierr = unsafe { sys::petsc_sys_mpi_comm_split_shared(self.0, &mut node) };
        mpi_result(ierr, "MPI_Comm_split_type")?;
        let node = Comm::<'_>::new(node);
        let gathered = (|| {
            let size = node.size();
            let count = c_int::try_from(data.len()).map_err(|_| {
                Error::new(
                    sys::PETSC_ERR_ARG_OUTOFRANGE,
                    format!("{} bytes to gather", data.len()),
                )
            })?;
            if data.is_empty() {
                return Ok(vec![Vec::new(); size]);
            }
            let mut gathered = vec![0u8; data.len() * size];
            // SAFETY: `data` holds `count` bytes, `gathered` `count` per process of `node`.
            let ierr = unsafe {
                sys::petsc_sys_mpi_allgather_bytes(
                    data.as_ptr().cast(),
                    count,
                    gathered.as_mut_ptr().cast(),
                    node.0,
                )
            };
            mpi_result(ierr, "MPI_Allgather")?;
            Ok(gathered.chunks(data.len()).map(<[u8]>::to_vec).collect())
        })();
        let mut raw = node.0;
        // SAFETY: the communicator of the split, not used after.
        let freed = unsafe { sys::petsc_sys_mpi_comm_free(&mut raw) };
        let gathered = gathered?;
        mpi_result(freed, "MPI_Comm_free")?;
        Ok(gathered)
    }

    /// The bytes `sends[q]` of every process `p` on the process `q`, for every pair of processes
    /// (`MPI_Alltoall` of the lengths, `MPI_Alltoallv`): `sends` holds one vector per process
    /// in the order of the ranks (its own included, which it gets back), the result one vector
    /// per process, the bytes it sent to this one, in the order of the ranks. Collective.
    ///
    /// Errors (on every process) if a process gives other than one vector per process, or if
    /// the bytes one process sends or receives exceed `i32::MAX` (MPI counts them in an
    /// `int`).
    pub fn exchange_bytes(&self, sends: &[Vec<u8>]) -> Result<Vec<Vec<u8>>> {
        error::ensure_alive("MPI_Alltoallv")?;
        let size = self.size();
        /// The sum of `lengths`, if MPI can count it.
        fn total(mut lengths: impl Iterator<Item = usize>) -> Option<c_int> {
            c_int::try_from(lengths.try_fold(0usize, |sum, n| sum.checked_add(n))?).ok()
        }
        // -1: a length MPI cannot count.
        let mut send_counts: Vec<c_int> = sends
            .iter()
            .map(|v| c_int::try_from(v.len()).unwrap_or(-1))
            .collect();
        let mut problem = if sends.len() != size {
            Some(format!(
                "{} vectors of bytes to exchange among {size} processes",
                sends.len()
            ))
        } else if total(sends.iter().map(Vec::len)).is_none() {
            Some("more bytes to send than MPI counts in a 32-bit integer".to_string())
        } else {
            None
        };
        if problem.is_some() {
            send_counts = vec![0; size];
        }
        if size == 1 {
            return match problem {
                Some(message) => Err(Error::new(sys::PETSC_ERR_ARG_OUTOFRANGE, message)),
                None => Ok(vec![sends[0].clone()]),
            };
        }
        let mut receive_counts: Vec<c_int> = vec![0; size];
        // SAFETY: one int per process in and out.
        let ierr = unsafe {
            sys::petsc_sys_mpi_alltoall_int(
                send_counts.as_ptr(),
                receive_counts.as_mut_ptr(),
                self.0,
            )
        };
        mpi_result(ierr, "MPI_Alltoall")?;
        if receive_counts.iter().any(|&n| n < 0)
            || total(receive_counts.iter().map(|&n| n as usize)).is_none()
        {
            problem.get_or_insert_with(|| {
                "more bytes to receive than MPI counts in a 32-bit integer".to_string()
            });
        }
        if self.max_int(problem.is_some().into())? > 0 {
            return Err(Error::new(
                sys::PETSC_ERR_ARG_OUTOFRANGE,
                problem.unwrap_or_else(|| "an invalid exchange of bytes on another process".into()),
            ));
        }
        let offsets = |counts: &[c_int]| -> Vec<c_int> {
            counts
                .iter()
                .scan(0, |offset, &n| {
                    let o = *offset;
                    *offset += n;
                    Some(o)
                })
                .collect()
        };
        let (send_offsets, receive_offsets) = (offsets(&send_counts), offsets(&receive_counts));
        // MPICH refuses the dangling buffer of an empty vector: at least one byte each.
        let mut send: Vec<u8> =
            Vec::with_capacity(sends.iter().map(Vec::len).sum::<usize>().max(1));
        for v in sends {
            send.extend_from_slice(v);
        }
        if send.is_empty() {
            send.push(0);
        }
        let received: usize = receive_counts.iter().map(|&n| n as usize).sum();
        let mut receive = vec![0u8; received.max(1)];
        // SAFETY: `send` holds the bytes of `send_counts` at `send_offsets`, `receive` those of
        // `receive_counts` at `receive_offsets`, one count and offset per process each.
        let ierr = unsafe {
            sys::petsc_sys_mpi_alltoallv_bytes(
                send.as_ptr().cast(),
                send_counts.as_ptr(),
                send_offsets.as_ptr(),
                receive.as_mut_ptr().cast(),
                receive_counts.as_ptr(),
                receive_offsets.as_ptr(),
                self.0,
            )
        };
        mpi_result(ierr, "MPI_Alltoallv")?;
        Ok(receive_offsets
            .iter()
            .zip(&receive_counts)
            .map(|(&o, &n)| receive[o as usize..(o + n) as usize].to_vec())
            .collect())
    }

    /// `MPI_Bcast` of `count` values of `datatype` at `buffer` from `root`.
    fn broadcast(
        &self,
        buffer: *mut std::ffi::c_void,
        count: c_int,
        datatype: sys::MPI_Datatype,
        root: c_int,
    ) -> Result<()> {
        error::ensure_alive("MPI_Bcast")?;
        // SAFETY: `buffer` holds `count` values of `datatype` (the caller's contract); MPI aborts
        // on errors by default, and any other return is reported.
        let ierr = unsafe { sys::petsc_sys_mpi_bcast(buffer, count, datatype, root, self.0) };
        if ierr != 0 {
            return Err(Error::new(
                sys::PETSC_ERR_MPI,
                format!("MPI_Bcast failed with MPI error {ierr}"),
            ));
        }
        Ok(())
    }

    /// Waits until every process has called it (`MPI_Barrier`).
    pub fn barrier(&self) -> Result<()> {
        error::ensure_alive("MPI_Barrier")?;
        // SAFETY: a valid communicator while PETSc is initialized; MPI aborts on errors by
        // default, and any other return is reported.
        let ierr = unsafe { sys::petsc_sys_mpi_barrier(self.0) };
        if ierr != 0 {
            return Err(Error::new(
                sys::PETSC_ERR_MPI,
                format!("MPI_Barrier failed with MPI error {ierr}"),
            ));
        }
        Ok(())
    }

    /// `MPI_Allreduce` of one value; `datatype` is the MPI type of `T`.
    fn all_reduce<T: Copy>(&self, x: T, datatype: sys::MPI_Datatype, op: sys::MPI_Op) -> Result<T> {
        error::ensure_alive("MPI_Allreduce")?;
        let mut y = x;
        // SAFETY: one value of `datatype` in and out; MPI aborts on errors by default, and any
        // other return is reported.
        let ierr = unsafe {
            sys::petsc_sys_mpi_allreduce(
                (&raw const x).cast(),
                (&raw mut y).cast(),
                1,
                datatype,
                op,
                self.0,
            )
        };
        if ierr != 0 {
            return Err(Error::new(
                sys::PETSC_ERR_MPI,
                format!("MPI_Allreduce failed with MPI error {ierr}"),
            ));
        }
        Ok(y)
    }

    pub fn as_raw(&self) -> sys::MPI_Comm {
        self.0
    }
}

/// An error unless the MPI call `call` returned `ierr` 0 (MPI aborts on errors by default; any
/// other return is reported).
fn mpi_result(ierr: c_int, call: &str) -> Result<()> {
    if ierr == 0 {
        Ok(())
    } else {
        Err(Error::new(
            sys::PETSC_ERR_MPI,
            format!("{call} failed with MPI error {ierr}"),
        ))
    }
}

/// A communicator owned for as long as it lives, from [`Comm::duplicate`]: a reference to
/// PETSc's inner communicator, released when the last clone is dropped (`PetscCommDestroy`; MPI
/// frees the communicator with its last reference). Clones share the reference, so that cloning
/// is not collective. Not `Send` or `Sync`.
#[derive(Clone, Debug)]
pub struct OwnedComm(std::rc::Rc<Reference>);

impl OwnedComm {
    /// The communicator, borrowed from `self`.
    pub fn comm(&self) -> Comm<'_> {
        Comm::new(self.0.0)
    }
}

/// One reference counted by PETSc to an inner communicator.
#[derive(Debug)]
struct Reference(sys::MPI_Comm);

impl Drop for Reference {
    fn drop(&mut self) {
        if !alive() {
            // MPI is finalized and its communicators with it.
            return;
        }
        crate::error::destroyed(
            unsafe { sys::PetscCommDestroy(&mut self.0) },
            "PetscCommDestroy",
        );
    }
}
