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
    /// The fields of the study.
    pub fields: usize,
    /// How the terminals meet the tissue, which decides what the fields but the last keep.
    pub terminals: VoxelTerminals,
}

/// The least host memory in bytes per voxel each phase of a run takes at its peak; the run
/// takes the highest ([`HostPhases::peak`]), since each phase drops what the next does not need.
/// The well links of the trees mode take none that grows with them: the CPU's sweep finds them
/// from the terminals' balls at each step, and a CUDA device's table of them is built on the
/// host a batch of rows at a time and copied to the device batch by batch (the CUDA sweep's
/// table of the well links), the host holding the links of one batch, of at most 2^21 rows or
/// 128 wells whatever the threads (about 80 MB at set 1000's 3.35 links per voxel).
///
/// The phases' figures are about 10 % below the lowest peaks measured: a run is refused only
/// where it surely does not fit, and the margin covers the runs' spread between sets, modes and
/// thread counts. Each peak is the process's `VmHWM`, reset at the start of the phase
/// (`/proc/<pid>/clear_refs` 5) and read at its end, the phases cut at the run's progress lines;
/// the resident memory sampled every 10 ms beside it stayed within 1.5 % of it, so no short peak
/// escapes the figures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostPhases {
    /// The perfusion: the problem (its conductances dropped after the solve) and the solve, then
    /// its solution (on a CUDA device without the faces' flows, which the device computes), and the
    /// store's properties.
    pub perfusion: u64,
    /// The plan of a field's transport, built from the problem and the solution (its faces and
    /// the order of its sweep) while they are still held, the last field's plan dropping them
    /// once built; on a CUDA device the flows built there for the first field from the
    /// perfusion's pressures on the device (the host's part the nodes' rows and the balls'
    /// tasks), the solution dropped after them, and each field's transport constructed there.
    pub plan: u64,
    /// The steps of a field's transport: on the CPU its plan and the sweep's state, on a CUDA
    /// device the table of the voxels' slots in the sweep; and the store's buffers.
    pub transport: u64,
    /// The least that the transport of a field but the last keeps for the plans of the fields
    /// after it, of the perfusion's problem and solution, in either mode: on the CPU the faces'
    /// flows (24 bytes), the tissue fraction (4) and the voxels' pressures (8), from which each
    /// plan orders its sweep; on a CUDA device, where the flows are built once, the tissue fraction
    /// (4) of each field's storages and conductances.
    pub kept: u64,
    /// What it keeps on top with beads: the voxels' bead tags (1 byte).
    pub kept_beads: u64,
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
    /// keeps for the later fields on top), saturating.
    pub const fn bytes(&self, run: &HostRun) -> u64 {
        let kept = if run.fields > 1 {
            self.kept
                + match run.terminals {
                    VoxelTerminals::Trees => 0,
                    VoxelTerminals::Beads => self.kept_beads,
                }
        } else {
            0
        };
        let per_voxel = if self.perfusion > self.plan {
            self.perfusion
        } else {
            self.plan
        };
        let per_voxel = if per_voxel > self.transport + kept {
            per_voxel
        } else {
            self.transport + kept
        };
        run.voxels.saturating_mul(per_voxel)
    }
}

/// The phases of a run on the CPU, each about 10 % below the lowest of the peaks measured
/// ([`HostPhases`]) in three runs at 200 um (2.5e7 voxels, one field, 2 s at the step 0.25 s,
/// three output times), set 10 with beads and with trees on 8 threads and set 1000 with trees
/// (8.9e7 well links) on 32, per voxel: the perfusion (with the properties, which take less) 156,
/// 169 and 175, the plan 236, 233 and 237, the transport 211, 219 and 221. Set 1000's links add
/// nothing measurable to set 10's. The plan's and the transport's phases hold the store's writer
/// too: the properties waiting to be written while the plan is built (at most
/// [`crate::run::output::QUEUED_BYTES_PER_VOXEL`]), and up to two output times' levels. The
/// vessel set and the graph come on top.
pub const CPU_PHASES: HostPhases = HostPhases {
    perfusion: 141,
    plan: 210,
    transport: 190,
    kept: 36,
    kept_beads: 1,
};

/// The phases of a run on a CUDA device, whose solve, transport's plan and transport keep their
/// state on the device, each about 10 % below the lowest of the peaks measured ([`HostPhases`])
/// in six runs on an RTX 4090 in single precision with one field, per voxel: with 2 s at the
/// step 0.25 s and three output times, set 10 at 200 um (2.5e7 voxels, 8 threads) with beads and
/// with trees, the perfusion 74 and 78, the plan 41 and 46, the transport 39 and 42; set 1000
/// trees at 200 um (8.9e7 well links, 32 threads), 84, 55 and 45; set 10 beads at 100 um (2e8
/// voxels, 32 threads), 69, 27 and 24; set 1000 trees at 100 um (2e8 voxels, 6.7e8 well links,
/// 32 threads), 76, 33 and 20; and the shipped study of set 10 beads at 100 um (300 s, seven
/// output times), 69, 26 and 21. The perfusion's phase is the highest; the plan's and the
/// transport's hold the problem's tissue fraction, the table of the voxels' slots and the
/// store's writer: the properties waiting to be written while the plan is built (at most
/// [`crate::run::output::QUEUED_BYTES_PER_VOXEL`]), the two page-locked buffers of the output
/// times' levels ([`crate::transport::PINNED_BUFFERS`], about 9 bytes per voxel at an output time
/// of every level) and the levels it compresses. The buffers stay allocated with the device
/// ([`crate::cuda::CudaDevice`]) from the first output time to the run's end, across the fields
/// of a study of several: in its later fields' plans too.
pub const CUDA_PHASES: HostPhases = HostPhases {
    perfusion: 62,
    plan: 23,
    transport: 18,
    kept: 4,
    kept_beads: 1,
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
            available,
        }),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CPU: Device = Device::Cpu { threads: 1 };

    /// A run of `voxels` voxels and `fields` fields with `terminals`.
    fn run(voxels: u64, fields: usize, terminals: VoxelTerminals) -> HostRun {
        HostRun {
            voxels,
            fields,
            terminals,
        }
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
            let trees = |voxels, fields| run(voxels, fields, VoxelTerminals::Trees);
            assert_eq!(host_bytes(&trees(1_000, 1), &device), 1_000 * peak);
            let several = peak.max(phases.transport + phases.kept);
            assert_eq!(phases.peak(2), several);
            assert!(several < phases.perfusion + phases.transport);
            assert_eq!(host_bytes(&trees(1_000, 3), &device), 1_000 * several);
            // The fields but the last keep the bead tags on top with beads.
            let beads = run(1_000, 3, VoxelTerminals::Beads);
            let kept_beads = phases.transport + phases.kept + phases.kept_beads;
            assert_eq!(host_bytes(&beads, &device), 1_000 * peak.max(kept_beads));
            assert!(kept_beads > phases.transport + phases.kept);
        }
        // A CUDA device keeps the solve's and the transport's state: less on the host.
        const {
            assert!(CUDA_PHASES.peak(1) < CPU_PHASES.peak(1));
            assert!(CUDA_PHASES.peak(2) < CPU_PHASES.peak(2));
            assert!(CUDA_PHASES.perfusion < CPU_PHASES.perfusion);
            assert!(CUDA_PHASES.transport < CPU_PHASES.transport);
        }
    }

    #[test]
    fn a_run_past_the_available_memory_is_refused() {
        let voxels = 1_000_000;
        let trees = |voxels, fields| run(voxels, fields, VoxelTerminals::Trees);
        let needed = voxels * CPU_PHASES.peak(1);
        ensure_host_fits(&trees(voxels, 1), &CPU, Some(needed)).unwrap();
        ensure_host_fits(&trees(voxels, 1), &CPU, None).unwrap();
        // A second field keeps the later plans' inputs through the first's transport, which
        // rises above the plan's peak.
        assert!(CPU_PHASES.peak(2) > CPU_PHASES.peak(1));
        ensure_host_fits(&trees(voxels, 2), &CPU, Some(needed)).unwrap_err();
        let error = ensure_host_fits(&trees(voxels, 1), &CPU, Some(needed - 1)).unwrap_err();
        let message = error.to_string();
        assert!(
            matches!(
                error,
                VoxelError::HostMemory { needed: n, voxels: 1_000_000, .. } if n == needed
            ),
            "{message}"
        );
        assert!(
            message.contains("host memory for its 1000000 voxels"),
            "{message}"
        );
        assert_eq!(host_bytes(&trees(u64::MAX, 1), &CPU), u64::MAX);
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
