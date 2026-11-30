//! The processes [`Mpiexec::command`] starts stay on the CPUs of their launcher: mpiexec binds
//! none of them to cores of its own choosing, so a test run confined by `taskset` (check.sh's
//! `PROC_CPUS`) keeps its ranks on those CPUs.

use std::time::Duration;

use test_support::{Mpiexec, run_with_timeout};

/// The CPU list of `Cpus_allowed_list` in a `/proc/<pid>/status` text, one per process.
fn allowed(status: &str) -> Vec<&str> {
    status
        .lines()
        .filter_map(|line| line.strip_prefix("Cpus_allowed_list:"))
        .map(str::trim)
        .collect()
}

#[test]
fn ranks_keep_the_cpus_of_their_launcher() {
    let Some(mpiexec) = Mpiexec::find() else {
        eprintln!("skipped: no mpiexec");
        return;
    };
    let own = std::fs::read_to_string("/proc/self/status").unwrap();
    let own = allowed(&own)[0].to_string();
    for ranks in [2, 3] {
        let mut cmd = mpiexec.command(ranks, "cat");
        cmd.arg("/proc/self/status");
        let run = run_with_timeout(cmd, Duration::from_secs(60));
        assert!(
            run.status.is_some_and(|s| s.success()),
            "mpiexec -n {ranks} cat failed:\n{}{}",
            run.stdout,
            run.stderr
        );
        let masks = allowed(&run.stdout);
        assert_eq!(masks.len(), ranks, "{}", run.stdout);
        for mask in masks {
            assert_eq!(
                mask, own,
                "a rank of {ranks} left the CPUs {own} of its launcher"
            );
        }
    }
}
