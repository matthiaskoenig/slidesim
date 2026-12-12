//! The session directories of Open MPI's isolated singletons (`OMPI_MCA_ess_singleton_isolated`,
//! set for the tests in .cargo/config.toml): each process which runs on its own, every test under
//! nextest and the CLI a test starts, has a tree of its own, which another one leaves alone.

use std::path::{Path, PathBuf};
use std::process::Command;

use petsc::Petsc;
use test_support::run_with_timeout;

/// The part a run of a test of this file plays.
const ROLE: &str = "VOXSTRATA_SESSION_TEST_ROLE";
const TEST: &str = "a_singleton_keeps_its_session_dir_while_another_finalizes";

/// Open MPI 4 names every isolated singleton alike, so that by default all of them share one
/// session directory (`ompi.<host>.<uid>/jf.0/1/0` in the temporary directory) and each removes it
/// when it finalizes, under the others: one which starts meanwhile fails in `MPI_Init` ("A call
/// to mkdir was unable to create the desired directory ... File exists"). Here a singleton (the
/// holder) starts another one while it runs, which finalizes; the holder's session directory is
/// still there afterwards, and Open MPI removes the trees of both when they finalize.
#[test]
fn a_singleton_keeps_its_session_dir_while_another_finalizes() {
    match std::env::var(ROLE).as_deref() {
        Ok("holder") => return holder(),
        Ok("other") => {
            drop(Petsc::init(&[]).unwrap());
            return;
        }
        _ => {}
    }
    run_alone(TEST, "holder");
}

/// A process which ends without finalizing MPI (PETSc dropped inside a callback stays initialized,
/// see the docs of the crate) leaves no session directory behind either.
#[test]
fn a_singleton_which_does_not_finalize_leaves_no_session_dir() {
    if std::env::var_os(ROLE).is_some() {
        std::mem::forget(Petsc::init(&[]).unwrap());
        return;
    }
    run_alone(
        "a_singleton_which_does_not_finalize_leaves_no_session_dir",
        "unfinalized",
    );
}

/// Runs `test` of this binary again as `role`, an isolated singleton, in a temporary directory
/// of its own (away from the session directories of other processes of the machine), and checks
/// that it passes and leaves nothing there. Skipped but for Open MPI 4, the MPI of PETSc's build
/// (the only one with isolated singletons).
fn run_alone(test: &str, role: &str) {
    // SAFETY: a function of the shim without arguments, which returns a constant.
    if unsafe { petsc::sys::petsc_sys_open_mpi_major_version() } != 4 {
        eprintln!("skipped: not Open MPI 4");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let tmp = dir.path();
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args([test, "--exact", "--nocapture"])
        .env(ROLE, role)
        .env("TMPDIR", tmp)
        .env("OMPI_MCA_ess_singleton_isolated", "1");
    let run = run_with_timeout(cmd);
    let left: Vec<_> = std::fs::read_dir(tmp).unwrap().flatten().collect();
    drop(dir);
    assert!(
        run.status.is_some_and(|s| s.success()),
        "the {role} failed ({:?}):\n{}\n{}",
        run.status,
        run.stdout,
        run.stderr
    );
    assert!(left.is_empty(), "left in the temporary directory: {left:?}");
}

/// Initializes PETSc (and MPI), runs another singleton to its end and checks that its own session
/// directory is still there.
fn holder() {
    let petsc = Petsc::init(&[]).unwrap();
    let tmp = std::env::temp_dir();
    let mine = session_dirs(&tmp);
    assert_eq!(
        mine.len(),
        1,
        "the session directories in {tmp:?}: {mine:?}"
    );
    let mut other = Command::new(std::env::current_exe().unwrap());
    other
        .args([TEST, "--exact", "--nocapture"])
        .env(ROLE, "other");
    let run = run_with_timeout(other);
    assert!(
        run.status.is_some_and(|s| s.success()),
        "the other singleton failed ({:?}):\n{}\n{}",
        run.status,
        run.stdout,
        run.stderr
    );
    assert!(
        mine[0].is_dir(),
        "the session directory {:?} is gone after another singleton finalized",
        mine[0]
    );
    drop(petsc);
}

/// The session directories of Open MPI's isolated singletons in `tmp`: `<top>/jf.0/1/0`, the
/// directory of process 0 of job 1 of the job family 0.
fn session_dirs(tmp: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(tmp)
        .unwrap()
        .flatten()
        .map(|top| top.path().join("jf.0/1/0"))
        .filter(|dir| dir.is_dir())
        .collect()
}
