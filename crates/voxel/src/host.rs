//! The host memory of a run: the least it takes ([`host_bytes`]), what the host has free for it
//! ([`available_host_memory`]), and the refusal of a run that cannot fit before it allocates
//! ([`ensure_host_fits`]).

use std::path::{Path, PathBuf};

use crate::{Device, VoxelError};

/// What the host memory of a run grows with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostRun {
    /// The voxels of the grid.
    pub voxels: u64,
    /// The fields of the study.
    pub fields: usize,
    /// The states the cell of each tissue voxel stores ([`crate::cells::CellModel::stored`]),
    /// where the study has cells.
    pub cells: Option<usize>,
    /// Whether the run observes its states ([`crate::observe::Observation`]): the images of the
    /// cells' species where the study has cells, the regions' curves, the MRI and the CT where it
    /// has them.
    pub observation: bool,
    /// Whether the study has the bile phase: the bile's problem beside the blood's, and the bit
    /// set of the voxels that secrete ([`crate::bile`]).
    pub bile: bool,
    /// The fields whose implicit diffusion may take the V-cycle at the run's step, their
    /// multigrid beside their vectors: twice their [`crate::transport::full_voxel_kappa`] (a
    /// partial voxel's bound) above [`crate::transport::KAPPA_VCYCLE`], as
    /// [`crate::transport::diffusing_of`] counts them for a device.
    pub vcycle: usize,
    /// Whether the run is a lobule's: it keeps the lobule's zonation, a `float` per voxel
    /// ([`ZONATION_BYTES`]), from the voxelization to its end (the store's property and the
    /// cells' map), the rest of the voxelized lobule dropped once the problem is assembled.
    pub zonation: bool,
}

/// What a lobule's zonation adds to every phase of its run ([`HostRun::zonation`]), in bytes per
/// voxel: a `float` per voxel, on the CPU and on a CUDA device alike.
pub const ZONATION_BYTES: u64 = 4;

/// The least host memory in bytes per voxel each phase of a run takes at its peak; the run
/// takes the highest ([`HostPhases::bytes`]), since each phase drops what the next does not need.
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
    /// store's properties. The tissue's velocities (12 bytes, [`crate::perfusion::velocities`]),
    /// made from the conductances before they are dropped, wait from the solve to the writer, and
    /// with the bile phase through the bile's solve, whose own velocities add 12 more once it is
    /// done; the writer takes them first, with their weight (the tissue fractions, 4 bytes), and
    /// frees them before it takes the properties made for it. They are in the figures: on a CUDA
    /// device they made this phase the run's peak, measured with them ([`CUDA_PHASES`]); on the
    /// CPU they add to the bile's solve alone (216.6 bytes per voxel against 204.5 on set 10
    /// trees at 200 um, measured on 2026-12-09), below the plan's phase (238.1).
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
    /// What the transport of each field but one adds to the plan's and the transport's phases:
    /// the run holds every field's transport at once, from its plan to the run's end, and steps
    /// them together. On the CPU a field's plan and the sweep's state; none on a CUDA device,
    /// whose fields share the flows and the slots and hold their states there.
    pub field: u64,
    /// What each value a tissue voxel's cell keeps adds to the transport's phase, its step and
    /// each stored state ([`HostRun::cells`]): 8 bytes (a double) on the CPU; none on a CUDA
    /// device, which holds the cells.
    pub cell_value: u64,
    /// What the index of each tissue voxel's cell adds to the transport's phase, the voxel of
    /// the cell ([`HostRun::cells`]): 4 bytes (a `u32`) on the CPU; none on a CUDA device.
    pub cell_index: u64,
    /// What the observation adds to the transport's phase ([`HostRun::observation`]): its images at
    /// an output time, one image's level 0 at a time with its weights and levels on the CPU, on a
    /// CUDA device the levels of one image at a time, made there
    /// ([`crate::observe::Snapshot::images`]) and copied from it as a field's are, the writer
    /// holding up to two output times' levels; its lumen maps (the blood's, and the bile's with a
    /// field of the bile phase) and, with held voxels, its copy of the held tags; on a CUDA device
    /// the problem's tissue fractions, which it keeps once the problem is dropped (4 bytes; on the
    /// CPU the plans keep them, which the observation shares). In the perfusion's and the plan's
    /// phases it shares the problem's tissue fractions and adds its lumen maps (each voxel with
    /// lumen of a phase its index, its share and its group) and its regions: measured on set 10
    /// trees at 200 um with four regions, MRI and CT ([`CPU_PHASES`], [`CUDA_PHASES`]), 4.2 bytes
    /// per voxel to the perfusion's phase on the CPU (10.3 with the bile's solve), 14.1 to the
    /// plan's with the blood's field (11.7 with the bile beside it, none measurable with the bile's
    /// field as well), 2.9 and 3.0 to the perfusion's on a CUDA device: not counted, the phases'
    /// figures staying 16 % or more below the peaks of the runs observed.
    pub observation: u64,
    /// What the bile phase adds to the perfusion's phase ([`HostRun::bile`]), about 10 % below
    /// the growth measured ([`CPU_PHASES`], [`CUDA_PHASES`]). The bile's problem, assembled before
    /// the blood's solve, holds its faces' conductances (24 bytes) through it, and shares the
    /// blood's tissue fractions and the lumen's, which the run takes from the blood's problem
    /// before the bile's is assembled (no copy of them). The bile's solve then holds the bile's
    /// faces in place of the blood's, dropped after the blood's solve, and the blood's solution:
    /// on the CPU its pressures and its faces' flows (32 bytes), the most the bile adds there,
    /// measured 35.8; on a CUDA device, which keeps the faces' flows, its pressures alone (8
    /// bytes), below the blood's solve with the bile's problem, measured 24.6 above the blood's
    /// solve alone. The bit set of the voxels that secrete (an eighth of a byte), the bile's
    /// sparse arrays (its wells' balls and B's shares of the lumen, under half a byte) and the
    /// allocator's rounding are in these: the CPU's 3.8 above its 32 is no array of a byte or more
    /// per voxel (a copy of the lumen, the one such array the bile's problem could hold, would be
    /// 4 on a CUDA device too, which measured 0.6 above its 24), and the figure 32 is 10.6 %
    /// below what was measured, as the phases' figures are. The blood's sink in its plans, a
    /// double per cell on the CPU, adds 8.2 bytes per voxel to the plan's and the transport's
    /// phases there and 2.0 to the plan's on a CUDA device: not counted, the phases' figures
    /// staying 14 % or more below the peaks of the runs with the bile.
    pub bile: u64,
    /// What the multigrid of each field whose diffusion takes the V-cycle adds to the transport's
    /// phase ([`HostRun::vcycle`]); none on a CUDA device, whose fields hold their states there.
    pub vcycle: u64,
}

impl HostPhases {
    /// The highest of the phases of `run` in bytes per voxel: the perfusion with the bile's
    /// problem, the plan of the last field with the transports of the fields before it, and the
    /// steps of every field's transport with the cells and the observation, saturating.
    pub const fn per_voxel(&self, run: &HostRun) -> u64 {
        let more = self
            .field
            .saturating_mul(run.fields.saturating_sub(1) as u64);
        let cells = match run.cells {
            Some(stored) => {
                (self.cell_value.saturating_mul(stored as u64 + 1)).saturating_add(self.cell_index)
            }
            None => 0,
        };
        let observation = if run.observation { self.observation } else { 0 };
        let vcycle = self.vcycle.saturating_mul(run.vcycle as u64);
        let bile = if run.bile { self.bile } else { 0 };
        let perfusion = self.perfusion.saturating_add(bile);
        let plan = self.plan.saturating_add(more);
        let transport = (self.transport.saturating_add(more).saturating_add(cells))
            .saturating_add(observation)
            .saturating_add(vcycle);
        let first = if perfusion > plan { perfusion } else { plan };
        let highest = if first > transport { first } else { transport };
        if run.zonation {
            highest.saturating_add(ZONATION_BYTES)
        } else {
            highest
        }
    }

    /// The highest of the phases of `run` in bytes ([`HostPhases::per_voxel`]), saturating.
    pub const fn bytes(&self, run: &HostRun) -> u64 {
        run.voxels.saturating_mul(self.per_voxel(run))
    }
}

/// The phases of a run on the CPU, each about 10 % below the lowest of the peaks measured
/// ([`HostPhases`]), measured on hu-gpu (AMD EPYC, 2026-12-07) since the plans share the
/// problem's tissue fractions ([`crate::Fractions::tissue`]): runs at 200 um (2.5e7 voxels, one
/// field, 2 s at the step 0.25 s, output times 0, 1 and 2 s), set 10 with trees and with beads on
/// 8 threads and set 1000 with trees (8.9e7 well links) on 32, two runs each, the lower of the
/// two, in bytes per voxel:
///
/// | run                                        | perfusion |  plan | steps |
/// |--------------------------------------------|----------:|------:|------:|
/// | set 10 trees                               |     167.7 | 219.6 | 207.4 |
/// | set 10 beads                               |     155.4 | 223.0 | 208.5 |
/// | set 1000 trees                             |     175.1 | 226.3 | 224.4 |
/// | set 10 trees, observed                     |     169.1 | 221.5 | 217.0 |
/// | set 10 beads, observed                     |     156.3 | 226.3 | 213.1 |
/// | set 10 trees, cells                        |     168.0 | 228.6 | 256.6 |
/// | set 10 beads, cells                        |     156.5 | 227.5 | 255.6 |
/// | set 10 trees, cells and observed           |     169.1 | 228.3 | 257.4 |
/// | set 10 beads, cells and observed           |     156.4 | 227.5 | 257.2 |
/// | set 1000 trees, cells and observed         |     178.0 | 236.0 | 269.0 |
/// | set 10 trees, bile                         |     204.0 | 231.3 | 221.4 |
/// | set 10 trees, bile and its field           |     203.9 | 418.7 | 414.7 |
/// | set 10 trees, bile, observed               |     214.3 | 243.0 | 231.2 |
/// | set 10 trees, bile and its field, observed |     214.7 | 417.7 | 415.9 |
///
/// Observed is four regions, MRI and CT; cells the gadoxetate model (four stored states); bile
/// the bile phase (`k` 1e-3 um^2, the defaults otherwise) beside the blood's field, its field
/// `ged_bile` where named, measured on 2026-12-08 with set 10 trees beside them again (perfusion
/// 168.2, plan 223.1, steps 213.2; observed 172.4, 237.2, 223.9): the perfusion's column with the
/// bile is the higher of the blood's and the bile's solves, the bile's. The
/// perfusion (with the properties, which take less) is lowest with beads, the plan and the
/// transport with trees; set 1000's links add nothing measurable to set 10's. The plan's and the
/// transport's phases hold the store's writer too: the properties waiting to be written while
/// the plan is built (at most [`crate::run::output::QUEUED_BYTES_PER_VOXEL`]), and up to two
/// output times' levels. The vessel set and the graph come on top. A field's own transport is
/// the growth of the run's peak (`/usr/bin/time`'s largest resident size) from one field to two,
/// set 10 on 8 threads over 1 s: at 200 um (2.5e7 voxels) 170.0 bytes per voxel with beads and
/// 169.6 with trees, at 400 um (3.1e6 voxels) 221 and 184, while each plan kept its own copy of
/// the tissue fractions (4 bytes), which the plans now share. A cell's values are its step and
/// its stored states in double, its index its voxel's: 44 bytes per voxel for the gadoxetate
/// model. The observation's term is the growth of the steps' peak over the same run without it,
/// run by run: 8.0 and 9.6 bytes per voxel with trees, 4.0 and 4.6 with beads; with the cells
/// (their images) beside their own 44, 2.1 to 6.0 on set 10 and 0.0 and 10.1 on set 1000. So
/// the phases' 231 for the steps of a run with the cells are 9.6 % below the least measured of
/// such runs, 255.6, and their 234 with the observation as well 9.0 % below the least of those,
/// 257.2; the observation's 3 is above the growth of 0.0 measured once on set 1000, where the
/// steps' 234 are still 13 % below the run's 269.0. The perfusion's peak grew with the
/// observation by at most 1.4, the plan's by at most 3.3.
///
/// The implicit diffusion of each field (the table above was measured before it) adds to the
/// transport's phase and to each field's own: measured on hu-gpu on 2026-12-10 with the test
/// `measure_the_host_peak_of_a_study` of voxel's transport tests (the run's peak, set 10 at 200
/// um, 2 s on 32 threads, two runs each, the lower of the two, in bytes per voxel):
///
/// | run                                        |  peak |
/// |--------------------------------------------|------:|
/// | set 10 trees                               | 336.8 |
/// | set 10 trees, two fields                   | 643.8 |
/// | set 10 trees, bile                         | 353.9 |
/// | set 10 trees, bile and its field           | 634.5 |
/// | set 10 trees, bile, observed               | 360.8 |
/// | set 10 trees, bile and its field, observed | 639.6 |
/// | set 10 trees, a field of the V-cycle       | 419.3 |
/// | set 10 trees, two fields of the V-cycle    | 811.5 |
///
/// Observed is four regions and the MRI (no CT, no cells). The fields of the V-cycle diffuse at 3e5
/// um^2/s at the step 0.4 s (kappa about 18), with a rest of the steps at every curve time (1 s): a
/// field's multigrid adds 82.5 bytes per voxel to the run with one field (336.8), the figure
/// `vcycle` 74 10 % below it; the rest's coefficients replace the step's, no second set. The
/// transport's phase is the peak of each run with one field, 300 about 11 % below the least, 336.8;
/// a field's own the growth from one field to two, 307 on trees, of which 270 is 12 % below, and
/// the transport's and a field's 570 together stay 10 % below the bile with its field, 634.5. The
/// diffusion itself, measured alone on set 10 trees at 400 um
/// (`measure_the_bytes_of_a_diffusion_by_jacobi_per_voxel` of voxel's diffusion tests), holds 111
/// bytes per voxel with Jacobi, the preconditioner of the vessel sets' fields at their step (its
/// operator, storages and cells 45, its conjugate gradient's six vectors 48, the rest its held
/// links and the allocator), 134 at the peak of its build; with the V-cycle, a field of kappa above
/// 1 (a lobule), 180 and 203, the multigrid's levels the difference, which the figures leave out as
/// they leave out what a field adds beyond the least.
pub const CPU_PHASES: HostPhases = HostPhases {
    perfusion: 140,
    plan: 198,
    transport: 300,
    field: 270,
    cell_value: 8,
    cell_index: 4,
    observation: 3,
    bile: 32,
    vcycle: 74,
};

/// The phases of a run on a CUDA device, whose solve, transport's plan and transport keep their
/// state on the device, each about 10 % below the lowest of the peaks measured ([`HostPhases`])
/// in six runs on an RTX 4090 in single precision with one field, per voxel: with 2 s at the
/// step 0.25 s and three output times, set 10 at 200 um (2.5e7 voxels, 8 threads) with beads and
/// with trees, the perfusion 57 and 66, the plan 42 and 45, the transport 41 and 41; set 1000
/// trees at 200 um (8.9e7 well links, 32 threads), 76, 53 and 45; set 10 beads at 100 um (2e8
/// voxels, 32 threads), 53, 26 and 24; set 1000 trees at 100 um (2e8 voxels, 6.7e8 well links,
/// 32 threads), 68, 33 and 21; and the shipped study of set 10 beads at 100 um (300 s, seven
/// output times), 53, 26 and 21. The perfusion's phase is the highest; the plan's and the
/// transport's hold the problem's tissue fraction, the table of the voxels' slots and the store's
/// writer: the properties waiting to be written while the plan is built (at most
/// [`crate::run::output::QUEUED_BYTES_PER_VOXEL`]), the two page-locked buffers of the output
/// times' levels ([`crate::transport::PINNED_BUFFERS`], about 10 bytes per voxel at an output time
/// of every level, level 0 in whole blocks of 16^3 voxels) and the levels it compresses. The
/// buffers stay allocated with the device ([`crate::cuda::CudaDevice`]) from the first output time
/// to the run's end, across the fields of a study of several: in its later fields' plans too. The
/// observation's term is the growth of the steps' peak from set 10 trees at 200 um over 2 s (three
/// output times, 8 threads, single precision) without cells and without an observation, two runs
/// each, the images made on the device and only their levels copied from it, as a field's are: with
/// 4 regions, MRI and CT (no cells) 7.8 and 10.4 bytes per voxel; with the gadoxetate model's cells
/// (four stored states, their images alone) 8.0 and 7.0; with both 9.5 and 10.2. The perfusion's
/// peak grew by at most 0.9 and the plan's by at most 1.7: the perfusion's phase stays the highest.
/// With the bile phase (measured on 2026-12-08, set 10 trees at 200 um, 8 threads, the same runs as
/// on the CPU, [`CPU_PHASES`]) the perfusion's phase took 90.2 bytes per voxel (65.6 without, the
/// bile's solve after it 75.8), the plan 38.0 and the steps 34.5, with the bile's field 90.3, 40.9
/// and 45.6; observed (four regions, MRI and CT) 93.2 with the bile, 68.5 without.
///
/// With the fractions as their samples and the solves within 64 bytes per voxel, and the store's
/// velocities (measured on 2026-12-09 on an RTX 4090 in single precision, two runs each within
/// 1 % of each other, the steps' within 9 %), the run's peak is the
/// properties' or, with the bile, the bile's solve: 57.5 bytes per voxel for set 10 trees and
/// 57.6 for set 10 beads at 200 um (8 threads), 52.3 for set 10 beads and 54.8 for set 1000 trees
/// at 100 um (32 threads), and 76.0 for set 10 trees at 200 um with the bile, with its field too.
/// The figures are 10.1 % and 9.2 % below the least of them, as the phases' are. Without the
/// velocities the same runs peaked at 38.3 to 48.2 and 68.0, below the figures, which were
/// measured before this layout; with them unordered, before the run's properties in the writer's
/// queue, at 55.8 to 64.4 and 84.2, the plan and the steps holding them too.
pub const CUDA_PHASES: HostPhases = HostPhases {
    perfusion: 47,
    plan: 23,
    transport: 18,
    field: 0,
    cell_value: 0,
    cell_index: 0,
    observation: 6,
    bile: 22,
    vcycle: 0,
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

    /// A run of `voxels` voxels and `fields` fields, with cells storing `cells` states.
    fn run(voxels: u64, fields: usize, cells: Option<usize>) -> HostRun {
        HostRun {
            voxels,
            fields,
            cells,
            observation: false,
            bile: false,
            vcycle: 0,
            zonation: false,
        }
    }

    #[test]
    fn a_lobule_s_zonation_adds_its_float_per_voxel_to_every_phase() {
        // The zonation is held from the voxelization to the run's end: 4 bytes per voxel on top
        // of whichever phase peaks, on either device.
        for phases in [CPU_PHASES, CUDA_PHASES] {
            for plain in [run(1000, 1, None), run(1000, 2, Some(3))] {
                let lobule = HostRun {
                    zonation: true,
                    ..plain
                };
                assert_eq!(
                    phases.per_voxel(&lobule),
                    phases.per_voxel(&plain) + ZONATION_BYTES
                );
                assert_eq!(
                    phases.bytes(&lobule),
                    phases.bytes(&plain) + 1000 * ZONATION_BYTES
                );
            }
        }
    }

    #[test]
    fn a_run_takes_the_peak_of_its_phases_not_their_sum() {
        // The perfusion's problem and solution are dropped after the last field's plan, so the
        // phases' peaks do not add up; every field's transport is held from its plan on, so each
        // field but one adds its own to the plan's and the transport's phases.
        for device in [CPU, Device::Cpu { threads: 8 }] {
            let phases = CPU_PHASES;
            let peak = phases.perfusion.max(phases.plan).max(phases.transport);
            assert_eq!(phases.per_voxel(&run(1, 1, None)), peak);
            assert!(peak < phases.perfusion + phases.plan + phases.transport);
            assert_eq!(host_bytes(&run(1_000, 1, None), &device), 1_000 * peak);
            // The needs of the phases of three fields: the estimate is their peak, not their sum.
            let needs = [
                phases.perfusion,
                phases.plan + 2 * phases.field,
                phases.transport + 2 * phases.field,
            ];
            let three = needs.into_iter().max().unwrap();
            assert_eq!(phases.per_voxel(&run(1, 3, None)), three);
            assert!(three > peak && three < needs.iter().sum());
            assert_eq!(host_bytes(&run(1_000, 3, None), &device), 1_000 * three);
            // The cells' step and five stored states, a double each, and their voxel's index,
            // in the transport's phase.
            let cells = (phases.perfusion)
                .max(phases.plan)
                .max(phases.transport + 6 * 8 + 4);
            assert_eq!(phases.per_voxel(&run(1, 1, Some(5))), cells);
            assert_eq!(host_bytes(&run(1_000, 1, Some(5)), &device), 1_000 * cells);
        }
        // A CUDA device keeps the solve's, the transports' and the cells' states: less on the
        // host, and nothing more for a field or the cells.
        for several in [run(1, 1, None), run(1, 3, Some(5))] {
            assert!(CUDA_PHASES.per_voxel(&several) < CPU_PHASES.per_voxel(&several));
            assert_eq!(
                CUDA_PHASES.per_voxel(&several),
                CUDA_PHASES.per_voxel(&run(1, 1, None))
            );
        }
        const {
            assert!(CUDA_PHASES.perfusion < CPU_PHASES.perfusion);
            assert!(CUDA_PHASES.transport < CPU_PHASES.transport);
        }
    }

    #[test]
    fn the_observation_adds_to_the_steps_alone() {
        // It shares the problem's tissue fractions before the steps, and its lumen map there is
        // below the margin of the phases' figures: it adds to the transport's phase alone.
        for phases in [CPU_PHASES, CUDA_PHASES] {
            for plain in [run(1, 1, None), run(1, 2, Some(3))] {
                let observed = HostRun {
                    observation: true,
                    ..plain
                };
                let more = phases.field * (plain.fields as u64 - 1);
                let cells = plain.cells.map_or(0, |stored| {
                    phases.cell_value * (stored as u64 + 1) + phases.cell_index
                });
                let expected = (phases.perfusion)
                    .max(phases.plan + more)
                    .max(phases.transport + more + cells + phases.observation);
                assert_eq!(phases.per_voxel(&observed), expected);
                // It raises the peak where the steps are the highest phase.
                let steps = phases.transport + more + cells;
                if steps >= phases.per_voxel(&plain) {
                    assert_eq!(phases.per_voxel(&observed), steps + phases.observation);
                } else {
                    assert!(phases.per_voxel(&observed) >= phases.per_voxel(&plain));
                }
            }
        }
    }

    #[test]
    fn the_bile_phase_adds_its_problem_to_the_perfusions_phase() {
        // The bile's problem is assembled before the blood's solve and solved after it: it adds
        // to the perfusion's phase alone, and raises the peak where that phase is the highest.
        for phases in [CPU_PHASES, CUDA_PHASES] {
            for plain in [run(1, 1, None), run(1, 2, Some(3))] {
                let bile = HostRun {
                    bile: true,
                    ..plain
                };
                let rest = (phases.per_voxel(&plain)).max(phases.perfusion + phases.bile);
                assert_eq!(phases.per_voxel(&bile), rest);
            }
        }
        const {
            assert!(CPU_PHASES.bile > 0 && CUDA_PHASES.bile > 0);
            assert!(CUDA_PHASES.perfusion + CUDA_PHASES.bile > CUDA_PHASES.plan);
        }
    }

    #[test]
    fn the_phases_stay_below_the_peaks_measured_with_the_vcycle() {
        // The lower of the two peaks of the runs measured with fields of the V-cycle and rests of
        // the steps on set 10 trees at 200 um (CPU_PHASES): the estimate at least 10 % below
        // each, the multigrid of each field counted.
        let vcycle = |fields| HostRun {
            voxels: 1,
            fields,
            cells: None,
            observation: false,
            bile: false,
            vcycle: fields,
            zonation: false,
        };
        for (run, peak) in [(vcycle(1), 419.3), (vcycle(2), 811.5)] {
            let counted = CPU_PHASES.per_voxel(&run);
            assert!(
                counted as f64 <= 0.9 * peak,
                "{run:?}: {counted} against {peak}"
            );
            let jacobi = HostRun { vcycle: 0, ..run };
            assert_eq!(
                counted,
                CPU_PHASES.per_voxel(&jacobi) + CPU_PHASES.vcycle * run.fields as u64
            );
        }
    }

    #[test]
    fn the_phases_stay_below_the_peaks_measured_with_the_bile() {
        // The lowest of the two peaks of each run measured with the bile phase on set 10 trees at
        // 200 um (CPU_PHASES, CUDA_PHASES; on the CPU with the implicit diffusion), its highest
        // phase: the phases' figures are at least 10 % below it, and the bile's term at least 10 %
        // below what it added to the perfusion's phase (the bile's solve over the blood's solve
        // without the bile).
        let bile = |fields, observation| HostRun {
            voxels: 1,
            fields,
            cells: None,
            observation,
            bile: true,
            vcycle: 0,
            zonation: false,
        };
        for (phases, run, peak) in [
            (CPU_PHASES, bile(1, false), 353.9),
            (CPU_PHASES, bile(2, false), 634.5),
            (CPU_PHASES, bile(1, true), 360.8),
            (CPU_PHASES, bile(2, true), 639.6),
            (CUDA_PHASES, bile(1, false), 90.2),
            (CUDA_PHASES, bile(2, false), 90.3),
            (CUDA_PHASES, bile(1, true), 93.2),
            (CUDA_PHASES, bile(2, true), 92.7),
        ] {
            let counted = phases.per_voxel(&run) as f64;
            assert!(counted <= 0.9 * peak, "{run:?}: {counted} against {peak}");
        }
        for (phases, added) in [(CPU_PHASES, 204.0 - 168.2), (CUDA_PHASES, 90.2 - 65.6)] {
            assert!(
                phases.bile as f64 <= 0.9 * added,
                "{} against {added}",
                phases.bile
            );
        }
    }

    #[test]
    fn a_run_past_the_available_memory_is_refused() {
        let voxels = 1_000_000;
        let needed = voxels * CPU_PHASES.per_voxel(&run(1, 1, None));
        ensure_host_fits(&run(voxels, 1, None), &CPU, Some(needed)).unwrap();
        ensure_host_fits(&run(voxels, 1, None), &CPU, None).unwrap();
        // A second field's transport, held with the first's, rises above the plan's peak, and so
        // do the cells.
        ensure_host_fits(&run(voxels, 2, None), &CPU, Some(needed)).unwrap_err();
        ensure_host_fits(&run(voxels, 1, Some(20)), &CPU, Some(needed)).unwrap_err();
        let error = ensure_host_fits(&run(voxels, 1, None), &CPU, Some(needed - 1)).unwrap_err();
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
        assert_eq!(host_bytes(&run(u64::MAX, 1, None), &CPU), u64::MAX);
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
