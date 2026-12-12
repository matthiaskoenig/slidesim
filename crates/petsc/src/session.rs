//! The start of MPI by a launcher, and the session directory of an isolated singleton of Open
//! MPI 4.

/// The number of processes a launcher started this process among, or `None` when no launcher
/// started it (a singleton). A launcher is known by the variables it sets: Open MPI's `mpiexec`
/// `OMPI_COMM_WORLD_SIZE` and `PMIX_RANK`, MPICH's Hydra and Slurm's PMI-2 `PMI_SIZE`, Slurm's
/// PMIx `PMIX_RANK`. The number is the largest of the sizes set, 1 where the launcher gives none
/// (PMIx alone).
pub fn launched_processes() -> Option<usize> {
    let launched = ["OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_RANK"]
        .into_iter()
        .any(|name| std::env::var_os(name).is_some());
    launched.then(|| {
        ["OMPI_COMM_WORLD_SIZE", "PMI_SIZE"]
            .into_iter()
            .filter_map(|name| std::env::var(name).ok()?.parse().ok())
            .max()
            .unwrap_or(1)
    })
}

#[cfg(target_os = "linux")]
pub(crate) use linux::own_open_mpi_session_dir;

/// Nothing: voxstrata runs Open MPI on Linux only.
#[cfg(not(target_os = "linux"))]
pub(crate) fn own_open_mpi_session_dir() {}

#[cfg(target_os = "linux")]
mod linux {
    use std::ffi::{CStr, CString, OsString};
    use std::os::unix::ffi::OsStringExt as _;
    use std::path::{Path, PathBuf};
    use std::sync::OnceLock;

    use super::launched_processes;
    use crate::sys;

    /// The MCA parameter of Open MPI 4 for the top of a process's session directory tree, read
    /// from the environment by `MPI_Init`.
    const TOP_SESSION_DIR: &str = "OMPI_MCA_orte_top_session_dir";

    /// Gives this process a session directory tree of its own, before `MPI_Init`, if it is an
    /// isolated singleton of Open MPI 4 (`OMPI_MCA_ess_singleton_isolated`, which
    /// .cargo/config.toml sets for the tests): [`TOP_SESSION_DIR`] names a directory this
    /// function creates in Open MPI's temporary directory, `ompi.<host>.<uid>.singleton.<pid>.`
    /// and a random suffix, which Open MPI takes as it is and removes when the process
    /// finalizes.
    ///
    /// Open MPI 4 names every isolated singleton alike (`[[0,1],0]`), so that by default all of
    /// them of a user on a machine share the session directory `ompi.<host>.<uid>/jf.0/1/0` in
    /// the temporary directory, and each one removes the whole of `jf.0` when it finalizes,
    /// under the others which still run. A singleton which starts meanwhile fails in `MPI_Init`
    /// ("A call to mkdir was unable to create the desired directory ... File exists": the
    /// directory its `mkdir` found is gone when it looks at it). The directory is created
    /// exclusively (`mkdtemp`), so that no other process has it, whatever shares the temporary
    /// directory (hosts on a network file system, containers, a reused PID, another user of
    /// `/tmp`).
    ///
    /// Nothing for any other MPI, nor for a process a launcher started (`mpiexec`, Slurm: its
    /// session directory is its launcher's), nor for a singleton which is not isolated (Open
    /// MPI's daemon gives it a name of its own). Open MPI 5 has neither isolated singletons nor
    /// this parameter, and names its singletons apart. The MPI is that of PETSc's build
    /// (`OMPI_MAJOR_VERSION` of its `mpi.h`).
    ///
    /// The value of [`TOP_SESSION_DIR`] the process inherited is replaced, whoever set it: a
    /// singleton started by another (the CLI by a test) inherits that one's directory, and any
    /// one directory shared by isolated singletons, also one set by hand, brings the collision
    /// back. Isolated singletons are a setting of the tests.
    ///
    /// A process which exits without finalizing MPI (PETSc dropped inside a callback stays
    /// initialized) removes the tree at its exit ([`remove_session_dir`]), which Open MPI
    /// leaves. If the directory cannot be created, Open MPI's own layout stays, and Open MPI
    /// reports what fails.
    pub(crate) fn own_open_mpi_session_dir() {
        // SAFETY: a function of the shim without arguments, which returns a constant.
        let open_mpi = unsafe { sys::petsc_sys_open_mpi_major_version() };
        if open_mpi != 4 || !isolated() || launched_processes().is_some() {
            return;
        }
        let Ok(top) = create_top(
            &open_mpi_tmp(),
            &host(),
            // SAFETY: geteuid cannot fail.
            unsafe { libc::geteuid() },
            std::process::id(),
        ) else {
            return;
        };
        // SAFETY: setenv races with a read of the environment on another thread. None reads it
        // here in the setups which start MPI: the CLI initializes PETSc before its pool of
        // threads exists, and under nextest the other thread of a test's process is libtest's
        // main thread, waiting for the test. Under plain `cargo test` other tests may run on
        // other threads; there this call is no hazard of its own, as Open MPI's isolated
        // singleton calls setenv itself in MPI_Init a moment later on this thread
        // (`OMPI_MCA_pmix=isolated`), and the tests set `SBMLSIM_C_CACHE` the same way. Open MPI
        // 4 reads the parameter from the environment (or from a parameter file which the
        // environment names) only: PETSc's options do not reach it and MPI_T does not know it
        // before `MPI_Init`. A constructor of the binary (`.init_array`), before any thread,
        // would run in every process which links PETSc, most of which never start MPI.
        unsafe { std::env::set_var(TOP_SESSION_DIR, &top) };
        if SESSION_DIR.set((std::process::id(), top)).is_ok() {
            // SAFETY: an `extern "C"` fn without arguments, which does not unwind. A failure to
            // register leaves the tree, as Open MPI would.
            unsafe { libc::atexit(remove_session_dir) };
        }
    }

    /// Whether `OMPI_MCA_ess_singleton_isolated` is true, read as Open MPI reads a boolean.
    fn isolated() -> bool {
        std::env::var("OMPI_MCA_ess_singleton_isolated").is_ok_and(|v| {
            let v = v.trim().to_ascii_lowercase();
            ["true", "yes", "enabled"].contains(&v.as_str())
                || v.parse::<i64>().is_ok_and(|n| n != 0)
        })
    }

    /// Open MPI's temporary directory: `orte_tmpdir_base`, else that of `opal_tmp_directory`.
    fn open_mpi_tmp() -> PathBuf {
        ["OMPI_MCA_orte_tmpdir_base", "TMPDIR", "TEMP", "TMP"]
            .into_iter()
            .find_map(|name| std::env::var_os(name).filter(|v| !v.is_empty()))
            .unwrap_or_else(|| OsString::from("/tmp"))
            .into()
    }

    /// The name of this host (`gethostname`), `localhost` if it has none.
    fn host() -> String {
        let mut name = [0u8; 256];
        // SAFETY: `name` is writable for its length; gethostname writes at most that.
        let ok = unsafe { libc::gethostname(name.as_mut_ptr().cast(), name.len()) } == 0;
        let name = ok
            .then(|| CStr::from_bytes_until_nul(&name).ok())
            .flatten()
            .map(|name| name.to_string_lossy().replace('/', "_"))
            .filter(|name| !name.is_empty());
        name.unwrap_or_else(|| "localhost".to_string())
    }

    /// Creates the top of the session directory tree of the process `pid` of the user `uid` on
    /// `host` in `tmp`: `ompi.<host>.<uid>.singleton.<pid>.` and a random suffix, made
    /// exclusively and for the user only (`mkdtemp`, as Open MPI's own).
    pub(super) fn create_top(
        tmp: &Path,
        host: &str,
        uid: u32,
        pid: u32,
    ) -> std::io::Result<PathBuf> {
        let template = tmp.join(format!("ompi.{host}.{uid}.singleton.{pid}.XXXXXX"));
        let mut template =
            CString::new(template.into_os_string().into_vec())?.into_bytes_with_nul();
        // SAFETY: a writable NUL terminated template which ends in XXXXXX, replaced in place.
        if unsafe { libc::mkdtemp(template.as_mut_ptr().cast()) }.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        template.pop();
        Ok(PathBuf::from(OsString::from_vec(template)))
    }

    /// The process which set [`TOP_SESSION_DIR`] and its value.
    static SESSION_DIR: OnceLock<(u32, PathBuf)> = OnceLock::new();

    /// At the exit of the process: removes its session directory tree of Open MPI
    /// ([`own_open_mpi_session_dir`]) if it is still there, as it is when MPI is not finalized.
    /// In the process which made it only, not in a child forked without `exec`.
    extern "C" fn remove_session_dir() {
        if let Some((pid, top)) = SESSION_DIR.get()
            && *pid == std::process::id()
        {
            // Gone already when MPI was finalized; other errors are ignored at the exit.
            let _ = std::fs::remove_dir_all(top);
        }
    }

    #[cfg(test)]
    mod tests {
        use std::os::unix::fs::PermissionsExt;

        use super::*;

        /// Two processes of one PID (on two hosts which share the temporary directory, or in two
        /// PID namespaces) get tops apart, each a new directory of the user only.
        #[test]
        fn tops_of_one_pid_are_apart() {
            let tmp = tempfile::tempdir().unwrap();
            let a = create_top(tmp.path(), "node", 1000, 4242).unwrap();
            let b = create_top(tmp.path(), "node", 1000, 4242).unwrap();
            assert_ne!(a, b);
            for top in [&a, &b] {
                let name = top.file_name().unwrap().to_str().unwrap();
                assert!(name.starts_with("ompi.node.1000.singleton.4242."), "{name}");
                let mode = std::fs::metadata(top).unwrap().permissions().mode();
                assert_eq!(mode & 0o777, 0o700, "{top:?}");
            }
        }
    }
}
