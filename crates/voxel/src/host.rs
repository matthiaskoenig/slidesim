//! The host memory of a run: the least it takes ([`host_bytes`]), what the host has free for it
//! ([`available_host_memory`]), and the refusal of a run that cannot fit before it allocates
//! ([`ensure_host_fits`]).

use std::path::{Path, PathBuf};

use crate::{Device, VoxelError};

/// The least host memory in bytes per voxel a run on the CPU takes at its peak: the perfusion
/// problem and its solution, which stay for the transport, and the transport of a field (its
/// plan, the faces with their flows and the cells' links, and the state of its multirate
/// steps). Measured as the peak resident memory of runs of set 10 on 8 threads at 200 um (2.5e7
/// voxels, one field): 514 bytes per voxel with beads, 508 with trees; the vessel set and the
/// graph come on top.
pub const CPU_BYTES_PER_VOXEL: u64 = 448;

/// The least host memory in bytes per voxel a run on a CUDA device takes at its peak, whose
/// solve and transport keep their state on the device: the perfusion problem and its solution,
/// and the transport's plan and the layout it copies to the device. Measured as the peak
/// resident memory of runs of set 10 on an RTX 4090 at 200 um (2.5e7 voxels, one field, single
/// precision): 375 bytes per voxel with beads, 361 with trees.
pub const CUDA_BYTES_PER_VOXEL: u64 = 320;

/// The least host memory in bytes a run of `voxels` voxels takes on `device`
/// ([`CPU_BYTES_PER_VOXEL`], [`CUDA_BYTES_PER_VOXEL`]), saturating.
pub fn host_bytes(voxels: u64, device: &Device) -> u64 {
    let per_voxel = match device {
        Device::Cpu { .. } => CPU_BYTES_PER_VOXEL,
        Device::Cuda(_) => CUDA_BYTES_PER_VOXEL,
    };
    voxels.saturating_mul(per_voxel)
}

/// The host memory in bytes this process may still take: the kernel's estimate of the memory
/// available without swapping (`MemAvailable` of `/proc/meminfo`), and below it the room left
/// under the memory limit of the process's cgroup and of each of its ancestors (cgroup v2,
/// `memory.max` less `memory.current`, the reclaimable page cache counted as room). `None` where
/// the host tells neither (not Linux).
pub fn available_host_memory() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok();
    let available = meminfo.as_deref().and_then(mem_available);
    let cgroup = std::fs::read_to_string("/proc/self/cgroup").ok();
    let limited = (cgroup.as_deref())
        .and_then(cgroup_dir)
        .and_then(|dir| cgroup_room(Path::new("/sys/fs/cgroup"), &dir));
    match (available, limited) {
        (Some(a), Some(l)) => Some(a.min(l)),
        (a, l) => a.or(l),
    }
}

/// `MemAvailable` of the text of `/proc/meminfo`, in bytes.
fn mem_available(meminfo: &str) -> Option<u64> {
    let line = meminfo.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    kib.checked_mul(1024)
}

/// The cgroup v2 directory of the process, relative to the cgroup root, from the text of
/// `/proc/self/cgroup` (its line `0::<path>`).
fn cgroup_dir(cgroup: &str) -> Option<PathBuf> {
    let path = cgroup.lines().find_map(|l| l.strip_prefix("0::"))?;
    Some(PathBuf::from(path.trim().trim_start_matches('/')))
}

/// The page cache of the text of a cgroup's `memory.stat` the kernel reclaims under the limit, in
/// bytes: `active_file` and `inactive_file`, the file pages on the LRU lists (dirty ones after
/// their writeback; active ones demoted first). Not `file`, which counts shared memory (tmpfs)
/// too, which stays without swap. 0 where neither is there.
fn reclaimable(stat: &str) -> u64 {
    (stat.lines())
        .filter_map(|line| line.split_once(' '))
        .filter(|(key, _)| matches!(*key, "active_file" | "inactive_file"))
        .filter_map(|(_, value)| value.trim().parse::<u64>().ok())
        .fold(0u64, u64::saturating_add)
}

/// The least room under a memory limit of the cgroup `dir` of the hierarchy at `root` and of its
/// ancestors: `memory.max` less `memory.current` of each that has a limit (`max` is none), the
/// page cache it can reclaim ([`reclaimable`] of its `memory.stat`) counted as room, so a warm
/// cache does not refuse a run that fits: the room is the most a run can get, and the check
/// refuses only what surely does not fit.
fn cgroup_room(root: &Path, dir: &Path) -> Option<u64> {
    let read = |at: &Path, name: &str| -> Option<u64> {
        std::fs::read_to_string(at.join(name))
            .ok()?
            .trim()
            .parse()
            .ok()
    };
    let mut room: Option<u64> = None;
    for at in dir.ancestors().map(|d| root.join(d)) {
        if let (Some(max), Some(current)) = (read(&at, "memory.max"), read(&at, "memory.current")) {
            let cache = (std::fs::read_to_string(at.join("memory.stat")).ok())
                .map_or(0, |stat| reclaimable(&stat));
            let here = max.saturating_sub(current.saturating_sub(cache));
            room = Some(room.map_or(here, |r| r.min(here)));
        }
    }
    room
}

/// Checks that a run of `voxels` voxels on `device` fits the host memory `available` (from
/// [`available_host_memory`]; `None` checks nothing).
///
/// Errors: [`VoxelError::HostMemory`] with the least the run takes ([`host_bytes`]) where it
/// exceeds `available`.
pub fn ensure_host_fits(
    voxels: u64,
    device: &Device,
    available: Option<u64>,
) -> Result<(), VoxelError> {
    let needed = host_bytes(voxels, device);
    match available {
        Some(available) if needed > available => Err(VoxelError::HostMemory {
            needed,
            voxels,
            available,
        }),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CPU: Device = Device::Cpu { threads: 1 };

    #[test]
    fn a_run_past_the_available_memory_is_refused() {
        let voxels = 1_000_000;
        let needed = voxels * CPU_BYTES_PER_VOXEL;
        ensure_host_fits(voxels, &CPU, Some(needed)).unwrap();
        ensure_host_fits(voxels, &CPU, None).unwrap();
        let error = ensure_host_fits(voxels, &CPU, Some(needed - 1)).unwrap_err();
        let message = error.to_string();
        assert!(
            matches!(error, VoxelError::HostMemory { needed: n, voxels: 1_000_000, .. } if n == needed),
            "{message}"
        );
        assert!(message.contains("host memory"), "{message}");
        assert_eq!(host_bytes(u64::MAX, &CPU), u64::MAX);
    }

    #[test]
    fn the_available_memory_reads_meminfo_and_the_cgroup_limits() {
        let meminfo = "MemTotal:       65000000 kB\nMemAvailable:   40251532 kB\n";
        assert_eq!(mem_available(meminfo), Some(40251532 * 1024));
        assert_eq!(mem_available("MemTotal: 1 kB\n"), None);
        assert_eq!(
            cgroup_dir("0::/user.slice/run.scope\n"),
            Some(PathBuf::from("user.slice/run.scope"))
        );
        assert_eq!(cgroup_dir("1:cpu:/x\n"), None);

        let stat = "anon 100\nfile 900\nactive_file 300\ninactive_file 500\nshmem 100\n";
        assert_eq!(reclaimable(stat), 800);
        assert_eq!(reclaimable("anon 100\n"), 0);

        // A limit of 10 GB with 4 used on the parent, 8 GB with 1 used on the leaf, none at the
        // root: 6 GB of room; 2 GB of the parent's in its reclaimable page cache: 7 GB, the
        // leaf's limit then binding.
        let root = std::env::temp_dir().join(format!("voxel-cgroup-{}", std::process::id()));
        let leaf = root.join("parent/leaf");
        std::fs::create_dir_all(&leaf).unwrap();
        std::fs::write(root.join("memory.max"), "max\n").unwrap();
        std::fs::write(root.join("memory.current"), "1\n").unwrap();
        std::fs::write(root.join("parent/memory.max"), "10000000000\n").unwrap();
        std::fs::write(root.join("parent/memory.current"), "4000000000\n").unwrap();
        std::fs::write(leaf.join("memory.max"), "8000000000\n").unwrap();
        std::fs::write(leaf.join("memory.current"), "1000000000\n").unwrap();
        assert_eq!(
            cgroup_room(&root, Path::new("parent/leaf")),
            Some(6_000_000_000)
        );
        let stat = "anon 2000000000\nfile 2000000000\nactive_file 500000000\n\
                    inactive_file 1500000000\n";
        std::fs::write(root.join("parent/memory.stat"), stat).unwrap();
        assert_eq!(
            cgroup_room(&root, Path::new("parent/leaf")),
            Some(7_000_000_000)
        );
        std::fs::remove_dir_all(&root).unwrap();

        if cfg!(target_os = "linux") {
            assert!(available_host_memory().is_some_and(|bytes| bytes > 0));
        }
    }
}
