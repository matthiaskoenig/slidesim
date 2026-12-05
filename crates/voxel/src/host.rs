//! The host memory of a run: the least it takes ([`host_bytes`]), what the host has free for it
//! ([`available_host_memory`]), and the refusal of a run that cannot fit before it allocates
//! ([`ensure_host_fits`]).

use std::path::{Path, PathBuf};

use contracts::VoxelTerminals;

use crate::{Device, VoxelError};

/// What the host memory of a run grows with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostRun {
    /// The voxels of the grid.
    pub voxels: u64,
    /// The well links of the trees mode (0 where they are not known yet, and with beads).
    pub links: u64,
    /// The fields of the study.
    pub fields: usize,
    /// How the terminals meet the tissue, which decides what the fields but the last keep.
    pub terminals: VoxelTerminals,
    /// Whether the trees mode has wells, a terminal's ball in the box (false where it is not
    /// known yet): only then do the fields but the last keep the voxels' pressures.
    pub wells: bool,
}

/// The least host memory in bytes per voxel each phase of a run takes at its peak; the run
/// takes the highest ([`HostPhases::peak`]), since each phase drops what the next does not need.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostPhases {
    /// The perfusion: the problem (its conductances dropped after the solve) and the solve, then
    /// its solution, and the store's properties.
    pub perfusion: u64,
    /// The plan of a field's transport, built from the problem and the solution, which the last
    /// field's plan drops once built.
    pub plan: u64,
    /// The transport of a field: its plan and its state (on the CPU the multirate steps', on a
    /// CUDA device the arrays it copies to the device), and the store's buffers.
    pub transport: u64,
    /// The least that the transport of a field but the last keeps for the plans of the fields
    /// after it, of the perfusion's problem and solution, in either mode: the faces' flows (24
    /// bytes) and the tissue fraction (4).
    pub kept: u64,
    /// What it keeps on top in the trees mode with wells: the voxels' pressures (8 bytes; the
    /// wells, under a byte per link, are not counted). Without a well the run drops them.
    pub kept_trees: u64,
    /// What it keeps on top with beads: the voxels' bead tags (1 byte).
    pub kept_beads: u64,
    /// The bytes per well link the transport of a field takes on top of its bytes per voxel: on
    /// the CPU its well links as explicit faces (the groups' faces and links, and while they are
    /// built the faces of all levels), none on a CUDA device.
    pub link: u64,
}

impl HostPhases {
    /// The highest of the phases of a run of `fields` fields: the transport of a field but the
    /// last with what it keeps for the later fields' plans ([`HostPhases::kept`]).
    pub const fn peak(&self, fields: usize) -> u64 {
        let transport = if fields > 1 {
            self.transport + self.kept
        } else {
            self.transport
        };
        let first = if self.perfusion > self.plan {
            self.perfusion
        } else {
            self.plan
        };
        if first > transport { first } else { transport }
    }

    /// The highest of the phases of `run` in bytes ([`HostPhases::peak`], with what its mode
    /// keeps for the later fields and the transport's [`HostPhases::link`] per link on top),
    /// saturating.
    pub const fn bytes(&self, run: &HostRun) -> u64 {
        let kept = if run.fields > 1 {
            self.kept
                + match (run.terminals, run.wells) {
                    (VoxelTerminals::Trees, true) => self.kept_trees,
                    (VoxelTerminals::Trees, false) => 0,
                    (VoxelTerminals::Beads, _) => self.kept_beads,
                }
        } else {
            0
        };
        let transport = (run.voxels)
            .saturating_mul(self.transport + kept)
            .saturating_add(run.links.saturating_mul(self.link));
        let first = run.voxels.saturating_mul(if self.perfusion > self.plan {
            self.perfusion
        } else {
            self.plan
        });
        if first > transport { first } else { transport }
    }
}

/// The phases of a run on the CPU, each about 10 % below the lower of the peak resident memories
/// measured in two runs of set 10 on 8 threads at 200 um (2.5e7 voxels, one field, 2 s), one with
/// beads and one with trees, per voxel: the perfusion 164 and 177, the plan 205 and 215, the
/// transport 468 and 463 (each phase's peak from its start to the next's, read from `VmHWM`).
/// Per well link the transport takes about 10 % below 88 bytes on top (its links as explicit
/// faces, while they are built), measured in a run of set 1000 trees at 200 um on 32 threads
/// (2.5e7 voxels, 8.9e7 links: 776 bytes per voxel) against set 10's 463 per voxel. The vessel
/// set and the graph come on top.
pub const CPU_PHASES: HostPhases = HostPhases {
    perfusion: 148,
    plan: 184,
    transport: 416,
    kept: 28,
    kept_trees: 8,
    kept_beads: 1,
    link: 79,
};

/// The phases of a run on a CUDA device, whose solve and transport keep their state on the
/// device, each about 10 % below the lowest of the peak resident memories measured in three runs
/// on an RTX 4090 in single precision with one field, per voxel: set 10 at 200 um (2.5e7 voxels,
/// 2 s) with beads and with trees, the perfusion 97 and 103, the plan 225 and 222, the transport
/// 224 and 221; set 1000 trees at 100 um (2e8 voxels), the perfusion 100, the plan 199, the
/// transport 198 (its arrays copied to the device while the plan still holds its faces, which it
/// then drops: the steps take 68, 62 and 26).
pub const CUDA_PHASES: HostPhases = HostPhases {
    perfusion: 86,
    plan: 179,
    transport: 177,
    kept: 28,
    kept_trees: 8,
    kept_beads: 1,
    link: 0,
};

/// The least host memory in bytes `run` takes on `device`: the peak of its phases
/// ([`CPU_PHASES`], [`CUDA_PHASES`], [`HostPhases::bytes`]), saturating.
pub fn host_bytes(run: &HostRun, device: &Device) -> u64 {
    let phases = match device {
        Device::Cpu { .. } => CPU_PHASES,
        Device::Cuda(_) => CUDA_PHASES,
    };
    phases.bytes(run)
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

/// The host memory in bytes this process holds now (`VmRSS` of `/proc/self/status`); `None`
/// where the host does not tell (not Linux).
pub fn resident_host_memory() -> Option<u64> {
    vm_rss(&std::fs::read_to_string("/proc/self/status").ok()?)
}

/// `VmRSS` of the text of `/proc/self/status`, in bytes.
fn vm_rss(status: &str) -> Option<u64> {
    let line = status.lines().find(|l| l.starts_with("VmRSS:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    kib.checked_mul(1024)
}

/// The host memory in bytes a run may take in all once it holds `resident` bytes and `available`
/// more are free ([`available_host_memory`], [`resident_host_memory`]): their sum, since the
/// least a run takes ([`host_bytes`]) counts what it already holds, saturating; `available` where
/// the resident memory is not known, `None` where the free memory is not.
pub fn room_with_resident(available: Option<u64>, resident: Option<u64>) -> Option<u64> {
    available.map(|a| a.saturating_add(resident.unwrap_or(0)))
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

/// Checks that `run` on `device` fits the host memory `available` (from
/// [`available_host_memory`]; `None` checks nothing).
///
/// Errors: [`VoxelError::HostMemory`] with the least the run takes ([`host_bytes`]) where it
/// exceeds `available`.
pub fn ensure_host_fits(
    run: &HostRun,
    device: &Device,
    available: Option<u64>,
) -> Result<(), VoxelError> {
    let needed = host_bytes(run, device);
    match available {
        Some(available) if needed > available => Err(VoxelError::HostMemory {
            needed,
            voxels: run.voxels,
            links: run.links,
            available,
        }),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CPU: Device = Device::Cpu { threads: 1 };

    /// A run of `voxels` voxels, `links` well links and `fields` fields with `terminals`, with
    /// wells or not.
    fn run(
        voxels: u64,
        links: u64,
        fields: usize,
        terminals: VoxelTerminals,
        wells: bool,
    ) -> HostRun {
        HostRun {
            voxels,
            links,
            fields,
            terminals,
            wells,
        }
    }

    /// A run of the trees mode with wells.
    fn trees(voxels: u64, links: u64, fields: usize) -> HostRun {
        run(voxels, links, fields, VoxelTerminals::Trees, true)
    }

    #[test]
    fn a_run_takes_the_peak_of_its_phases_not_their_sum() {
        // The perfusion's problem and solution are dropped before the last field's transport, so
        // the phases' peaks do not add up; the transports of the fields before it keep what the
        // later fields' plans need of them.
        for device in [CPU, Device::Cpu { threads: 8 }] {
            let phases = CPU_PHASES;
            let peak = phases.perfusion.max(phases.plan).max(phases.transport);
            assert_eq!(phases.peak(1), peak);
            assert!(peak < phases.perfusion + phases.plan + phases.transport);
            assert_eq!(host_bytes(&trees(1_000, 0, 1), &device), 1_000 * peak);
            let several = peak.max(phases.transport + phases.kept);
            assert_eq!(phases.peak(2), several);
            assert!(several < phases.perfusion + phases.transport);
            // The fields but the last keep the voxels' pressures in the trees mode, the bead
            // tags with beads.
            let beads = run(1_000, 0, 3, VoxelTerminals::Beads, false);
            let kept_beads = phases.transport + phases.kept + phases.kept_beads;
            assert_eq!(host_bytes(&beads, &device), 1_000 * peak.max(kept_beads));
            let kept_trees = phases.transport + phases.kept + phases.kept_trees;
            assert_eq!(
                host_bytes(&trees(1_000, 0, 3), &device),
                1_000 * peak.max(kept_trees)
            );
            assert!(kept_trees > kept_beads && kept_beads > several);
            // A trees run without a well drops the pressures, as does one whose wells are not
            // known yet: the least counts them only once the wells are there.
            let bare = run(1_000, 0, 3, VoxelTerminals::Trees, false);
            assert_eq!(host_bytes(&bare, &device), 1_000 * several);
            // The CPU's transport holds its well links as faces on top.
            let links = 3_400;
            let with_links = (1_000 * kept_trees + links * phases.link)
                .max(1_000 * phases.perfusion.max(phases.plan));
            assert_eq!(host_bytes(&trees(1_000, links, 2), &device), with_links);
            assert!(with_links > 1_000 * kept_trees);
        }
        // A CUDA device keeps the solve's and the transport's state: less on the host.
        const {
            assert!(CUDA_PHASES.peak(1) < CPU_PHASES.peak(1));
            assert!(CUDA_PHASES.peak(2) < CPU_PHASES.peak(2));
            assert!(CUDA_PHASES.perfusion < CPU_PHASES.perfusion);
        }
    }

    #[test]
    fn a_run_past_the_available_memory_is_refused() {
        let voxels = 1_000_000;
        let needed = voxels * CPU_PHASES.peak(1);
        ensure_host_fits(&trees(voxels, 0, 1), &CPU, Some(needed)).unwrap();
        ensure_host_fits(&trees(voxels, 0, 1), &CPU, None).unwrap();
        // A second field keeps the later plans' inputs through the first's transport.
        ensure_host_fits(&trees(voxels, 0, 2), &CPU, Some(needed)).unwrap_err();
        // The well links of the trees mode, as the CPU's transport holds them, on top.
        ensure_host_fits(&trees(voxels, 1, 1), &CPU, Some(needed)).unwrap_err();
        let error = ensure_host_fits(&trees(voxels, 0, 1), &CPU, Some(needed - 1)).unwrap_err();
        let message = error.to_string();
        assert!(
            matches!(error, VoxelError::HostMemory { needed: n, voxels: 1_000_000, .. } if n == needed),
            "{message}"
        );
        assert!(message.contains("host memory"), "{message}");
        // The links are named where they are counted.
        assert!(!message.contains("well links"), "{message}");
        let error = ensure_host_fits(&trees(voxels, 7, 1), &CPU, Some(needed)).unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("1000000 voxels and 7 well links"),
            "{message}"
        );
        assert_eq!(host_bytes(&trees(u64::MAX, 0, 1), &CPU), u64::MAX);
        assert_eq!(host_bytes(&trees(1, u64::MAX, 1), &CPU), u64::MAX);
    }

    #[test]
    fn a_recheck_counts_the_memory_the_run_already_holds_as_room() {
        // Once the problem is assembled the run holds part of its least need: a need above the
        // free memory but within it plus the resident memory fits, one above both is refused.
        let (voxels, links) = (1_000_000, 3_000_000);
        let needed = host_bytes(&trees(voxels, links, 1), &CPU);
        let resident = needed / 3;
        let free = needed - resident;
        ensure_host_fits(&trees(voxels, links, 1), &CPU, Some(free)).unwrap_err();
        let room = room_with_resident(Some(free), Some(resident));
        assert_eq!(room, Some(needed));
        ensure_host_fits(&trees(voxels, links, 1), &CPU, room).unwrap();
        let short = room_with_resident(Some(free - 1), Some(resident));
        ensure_host_fits(&trees(voxels, links, 1), &CPU, short).unwrap_err();
        // An unknown resident memory counts nothing; an unknown free memory checks nothing.
        assert_eq!(room_with_resident(Some(free), None), Some(free));
        assert_eq!(room_with_resident(None, Some(resident)), None);
        assert_eq!(room_with_resident(Some(u64::MAX), Some(1)), Some(u64::MAX));
        let status = "Name:\tslidesim\nVmHWM:\t  2048 kB\nVmRSS:\t  1024 kB\n";
        assert_eq!(vm_rss(status), Some(1024 * 1024));
        assert_eq!(vm_rss("VmHWM:\t 2048 kB\n"), None);
        assert!(resident_host_memory().is_none_or(|r| r > 0));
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
