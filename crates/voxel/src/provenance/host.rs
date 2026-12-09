//! The host a run runs on, read from procfs and `/etc/os-release` without root rights: each fact
//! that cannot be read is [`UNKNOWN`], or 0.

use std::path::Path;

/// What a fact of the host that cannot be read is recorded as.
pub(super) const UNKNOWN: &str = "unknown";

/// The host's facts for the run's record.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Host {
    /// The host name (`/proc/sys/kernel/hostname`).
    pub name: String,
    /// The operating system (`PRETTY_NAME` of `/etc/os-release`).
    pub os: String,
    /// The kernel version (`/proc/sys/kernel/osrelease`).
    pub kernel: String,
    /// The CPU model (the first `model name` of `/proc/cpuinfo`).
    pub cpu: String,
    /// The host's logical CPUs, all of them (the `processor` lines of `/proc/cpuinfo`, else
    /// [`std::thread::available_parallelism`]); the threads a run uses are in its run record.
    pub cores: usize,
    /// The memory of the host in bytes (`MemTotal` of `/proc/meminfo`).
    pub memory_bytes: u64,
}

impl Host {
    /// The facts of this host.
    pub(super) fn read() -> Host {
        let read = |path: &str| std::fs::read_to_string(Path::new(path)).ok();
        Host {
            name: known(read("/proc/sys/kernel/hostname").as_deref().map(str::trim)),
            os: known(read("/etc/os-release").as_deref().and_then(pretty_name)),
            kernel: known(read("/proc/sys/kernel/osrelease").as_deref().map(str::trim)),
            cpu: known(read("/proc/cpuinfo").as_deref().and_then(cpu_model)),
            cores: (read("/proc/cpuinfo").as_deref().and_then(logical_cpus))
                .or_else(|| std::thread::available_parallelism().ok().map(|n| n.get()))
                .unwrap_or(0),
            memory_bytes: read("/proc/meminfo")
                .as_deref()
                .and_then(mem_total)
                .unwrap_or(0),
        }
    }
}

/// The most memory the process has held in the host's RAM, in bytes (`VmHWM` of
/// `/proc/self/status`); `None` where it cannot be read.
pub(super) fn peak_resident_bytes() -> Option<u64> {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .as_deref()
        .and_then(|text| kib_of(text, "VmHWM:"))
}

/// `fact`, or [`UNKNOWN`] where it is missing or empty.
fn known(fact: Option<&str>) -> String {
    fact.filter(|f| !f.is_empty())
        .unwrap_or(UNKNOWN)
        .to_string()
}

/// The `PRETTY_NAME` of an `os-release` file `text`, its quotes removed.
fn pretty_name(text: &str) -> Option<&str> {
    let value = text
        .lines()
        .find_map(|line| line.trim().strip_prefix("PRETTY_NAME="))?;
    let value = value.trim();
    let unquoted = ['"', '\'']
        .iter()
        .find_map(|&q| value.strip_prefix(q).and_then(|v| v.strip_suffix(q)));
    Some(unquoted.unwrap_or(value))
}

/// The first `model name` of a `/proc/cpuinfo` `text`.
fn cpu_model(text: &str) -> Option<&str> {
    text.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        (key.trim() == "model name").then(|| value.trim())
    })
}

/// The logical CPUs of a `/proc/cpuinfo` `text`: its `processor` lines; `None` for none.
fn logical_cpus(text: &str) -> Option<usize> {
    let count = (text.lines())
        .filter(|line| {
            line.split_once(':')
                .is_some_and(|(key, _)| key.trim() == "processor")
        })
        .count();
    (count > 0).then_some(count)
}

/// The `MemTotal` of a `/proc/meminfo` `text` in bytes (the file gives kB, kibibytes).
fn mem_total(text: &str) -> Option<u64> {
    kib_of(text, "MemTotal:")
}

/// The value in bytes of the line `key` (`MemTotal:`, say) of a procfs `text` in kB, kibibytes.
fn kib_of(text: &str, key: &str) -> Option<u64> {
    let line = text.lines().find_map(|line| line.strip_prefix(key))?;
    let kib = line.trim().strip_suffix("kB")?.trim().parse::<u64>().ok()?;
    kib.checked_mul(1024)
}

#[cfg(test)]
mod tests {
    use super::{UNKNOWN, cpu_model, kib_of, known, logical_cpus, mem_total, pretty_name};

    #[test]
    fn the_cores_are_the_processor_lines() {
        let text = "processor\t: 0\nmodel name\t: x\n\nprocessor\t: 1\nmodel name\t: x\n\n\
                    processor\t: 2\n";
        assert_eq!(logical_cpus(text), Some(3));
        assert_eq!(logical_cpus("model name\t: x\n"), None);
    }

    #[test]
    fn the_os_is_the_pretty_name_without_its_quotes() {
        let text = "NAME=\"Ubuntu\"\nPRETTY_NAME=\"Ubuntu 26.04 LTS\"\nID=ubuntu\n";
        assert_eq!(pretty_name(text), Some("Ubuntu 26.04 LTS"));
        assert_eq!(pretty_name("PRETTY_NAME=Debian\n"), Some("Debian"));
        assert_eq!(pretty_name("NAME=x\n"), None);
    }

    #[test]
    fn the_cpu_is_the_first_model_name() {
        let text = "processor\t: 0\nmodel name\t: AMD EPYC 7763 64-Core Processor\n\n\
                    processor\t: 1\nmodel name\t: other\n";
        assert_eq!(cpu_model(text), Some("AMD EPYC 7763 64-Core Processor"));
        // An ARM host's cpuinfo has no model name.
        assert_eq!(cpu_model("processor\t: 0\nBogoMIPS\t: 50.00\n"), None);
    }

    #[test]
    fn the_memory_is_mem_total_in_bytes() {
        let text = "MemTotal:       65588536 kB\nMemFree:         1234 kB\n";
        assert_eq!(mem_total(text), Some(65_588_536 * 1024));
        assert_eq!(mem_total("MemFree: 1 kB\n"), None);
        assert_eq!(mem_total("MemTotal: many kB\n"), None);
    }

    #[test]
    fn the_peak_memory_is_vm_hwm_in_bytes() {
        let text = "VmPeak:\t  900 kB\nVmHWM:\t   12345 kB\nVmRSS:\t  100 kB\n";
        assert_eq!(kib_of(text, "VmHWM:"), Some(12_345 * 1024));
        assert_eq!(kib_of("VmRSS:\t 1 kB\n", "VmHWM:"), None);
    }

    #[test]
    fn a_missing_or_empty_fact_is_unknown() {
        assert_eq!(known(None), UNKNOWN);
        assert_eq!(known(Some("")), UNKNOWN);
        assert_eq!(known(Some("hu-gpu")), "hu-gpu");
    }
}
