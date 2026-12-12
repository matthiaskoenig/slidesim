//! Helpers of the engine's tests that need a CUDA device, or the crate's inner orders.

use std::collections::BTreeMap;
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

use contracts::{Derivation, ImageInfo, ImageKind, Precision, VoxelResultMeta};

use crate::cuda::memory::Buffer;
pub use crate::cuda::wells::WellLinks;
use crate::partition::Partition;
use crate::perfusion::{PerfusionSolution, Tolerances, cpu, cuda};
use crate::transport::device_plan::address;
use crate::transport::plan::NONE;
use crate::transport::pyramid::Pyramid;
use crate::transport::{
    BallChunkSums, DeviceFlows, Diffusion, Preconditioner, SumParts, SweepOrder, Transport,
    TransportPlan,
};
use crate::{CudaDevice, PerfusionProblem, VoxelError};

/// The description of the image `name` of a test's store, which a test writes by hand.
pub fn image_info(name: &str) -> ImageInfo {
    ImageInfo {
        long_name: name.into(),
        units: String::new(),
        kind: ImageKind::Field,
        description: format!("The image {name} of a test."),
        derivation: Derivation {
            method: "written by the test".into(),
            inputs: Vec::new(),
            parameters: Vec::new(),
            level: None,
        },
    }
}

/// The description of each field of `meta` ([`image_info`]), for [`crate::store::Store::create`]
/// in a test.
pub fn field_infos(meta: &VoxelResultMeta) -> BTreeMap<String, ImageInfo> {
    (meta.fields.iter())
        .map(|name| (name.clone(), image_info(name)))
        .collect()
}

/// Voxel `v` of `fractions` of `samples` samples in the lumen: a test's lumen in a voxel of a
/// problem it assembled.
///
/// # Panics
///
/// Where `v` is no voxel or `samples` passes [`crate::fractions::SAMPLES`].
pub fn set_lumen_samples(fractions: &mut crate::Fractions, v: usize, samples: u8) {
    fractions.set_lumen_samples(v, samples);
}

/// The well `w` of `problem` with its conductance (and the sum of its links') negated: its links'
/// flows then run against the pressures, a test's flow that the order refuses as a cycle.
///
/// # Panics
///
/// Where `w` is no well of `problem`.
pub fn negate_well_conductance(problem: &mut PerfusionProblem, w: usize) {
    let well = &mut std::sync::Arc::make_mut(&mut problem.wells).wells[w];
    well.conductance = -well.conductance;
    well.total = -well.total;
}

/// Gives the driver back the device memory `device`'s pool holds beyond its buffers, as a run's
/// parts do before they allocate ([`CudaDevice::free_memory`] then counts it).
///
/// Errors: [`VoxelError::Cuda`] where the stream's work or the driver failed.
pub fn trim_pool(device: &CudaDevice) -> Result<(), VoxelError> {
    device.release_memory()
}

/// The bytes of `device`'s memory this process holds, by the driver's account of each process on
/// the device (NVML's, through `nvidia-smi --query-compute-apps=pid,used_memory`, in whole MiB):
/// unlike the device's free memory ([`CudaDevice::free_memory`]) it does not move with what other
/// processes on the same device allocate meanwhile. A test that measures what the engine takes
/// of the driver on a shared device measures the change of it, after
/// [`process_memory_or_skip`].
///
/// Errors: [`VoxelError::Cuda`] where `nvidia-smi` does not run or fails, or does not list this
/// process on the device (its pid is another than the driver's, as in a container's own pid
/// namespace, or `nvidia-smi` lists no processes, as under MIG).
pub fn process_memory(device: &CudaDevice) -> Result<u64, VoxelError> {
    let uuid = device.uuid()?;
    let output = std::process::Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
            "-i",
            &uuid,
        ])
        .output()
        .map_err(|e| VoxelError::Cuda(format!("nvidia-smi, this process's memory: {e}")))?;
    if !output.status.success() {
        return Err(VoxelError::Cuda(format!(
            "nvidia-smi, this process's memory on {uuid}: {} {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mib = process_mib(&text, std::process::id())
        .map_err(|e| VoxelError::Cuda(format!("{e} on {uuid}")))?;
    Ok(mib << 20)
}

/// The memory in MiB of the process `pid` in `csv`, the lines `pid, used_memory` of
/// `nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits`.
///
/// Errors: where no line names `pid` (the process holds no context on the device, or its pid is
/// another than the driver's, as in a container's own pid namespace or under MIG, where
/// `nvidia-smi` lists no processes) or its memory is not a whole number.
pub(crate) fn process_mib(csv: &str, pid: u32) -> Result<u64, String> {
    let pid = pid.to_string();
    let used = (csv.lines())
        .filter_map(|line| line.split_once(','))
        .find(|(p, _)| p.trim() == pid)
        .map(|(_, used)| used.trim())
        .ok_or_else(|| {
            format!(
                "nvidia-smi lists no memory of this process ({pid}) among {:?}",
                csv.trim()
            )
        })?;
    used.parse::<u64>()
        .map_err(|e| format!("nvidia-smi, the memory of this process ({pid}): {used:?}: {e}"))
}

/// Whether a test can measure this process's memory on `device` ([`process_memory`]): `true`
/// where it can; else, where `VOXSTRATA_REQUIRE_CUDA` is `1`, a panic naming why, otherwise a
/// printed `SKIP` naming why and `false`, the test to return.
///
/// # Panics
///
/// Where the memory cannot be measured and `VOXSTRATA_REQUIRE_CUDA` is `1`.
pub fn process_memory_or_skip(device: &CudaDevice) -> bool {
    match process_memory(device) {
        Ok(_) => true,
        Err(e) => {
            if std::env::var(REQUIRE_CUDA_ENV).is_ok_and(|v| v == "1") {
                panic!(
                    "{REQUIRE_CUDA_ENV}=1 and this process's device memory cannot be measured: {e}"
                );
            }
            eprintln!("SKIP: this process's device memory cannot be measured ({e})");
            false
        }
    }
}

/// The CUDA devices of a test process, which its tests share or take alone ([`device_shared`],
/// [`device_alone`]).
static DEVICES: RwLock<()> = RwLock::new(());

/// A test's use of the CUDA devices of its process beside the other tests which share them: a
/// test which neither measures the devices' free memory nor changes what the engine does for
/// every test of its process holds it, so that no test which does runs at the same time; the
/// tests which do ([`fail_device_snapshots`], [`poison_freed_buffers`], [`cap_free_memory`],
/// [`rewalk_every_out_link`], [`guard_the_stage`]) hold [`device_alone`].
/// Tests run as threads of one process under `cargo test`, as processes of their own under
/// nextest, where the guard waits for nothing. A test takes its guard right after
/// [`cuda_or_skip`]: opening a device retains the process's primary context and takes a handle
/// of its default stream, allocating nothing on the device and changing nothing another test
/// sees, so it needs no guard.
pub fn device_shared() -> RwLockReadGuard<'static, ()> {
    DEVICES.read().unwrap_or_else(|e| e.into_inner())
}

/// The environment variable that names the test a process of its own runs ([`own_process`]).
pub const OWN_PROCESS_ENV: &str = "VOXSTRATA_OWN_PROCESS";

/// Whether the test `name` (its full path in its test binary, `module::name` or `name`) runs its
/// body in this process: where it has the process to itself, under nextest (a process a test)
/// or as the child this function starts; otherwise (`cargo test`, tests as threads of one
/// process) it runs the test binary again on `name` alone, asserts the child passed, and returns
/// false. For a test that measures what the driver takes of a device's free memory: a CUDA graph
/// captured before in the process, by another test, leaves the driver memory that the next
/// capture takes without the free memory showing it (44 MiB of a graph of set 10 at 200 um
/// measured as 0).
pub fn own_process(name: &str) -> bool {
    if std::env::var_os("NEXTEST").is_some()
        || std::env::var(OWN_PROCESS_ENV).is_ok_and(|v| v == name)
    {
        return true;
    }
    let exe = std::env::current_exe().expect("the test binary");
    let out = std::process::Command::new(exe)
        .args([name, "--exact", "--nocapture", "--test-threads=1"])
        .env(OWN_PROCESS_ENV, name)
        .output()
        .expect("the test binary runs");
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    let (stdout, stderr) = (text(&out.stdout), text(&out.stderr));
    assert!(
        out.status.success() && stdout.contains("1 passed"),
        "{name} in a process of its own: {}\n{stdout}\n{stderr}",
        out.status
    );
    eprint!("{stderr}");
    false
}

/// A test's use of the CUDA devices of its process alone, while no other test of its process
/// uses them ([`device_shared`]): a test which measures the devices' free memory, whose fall
/// another test's buffers would add to, holds it.
pub fn device_alone() -> RwLockWriteGuard<'static, ()> {
    DEVICES.write().unwrap_or_else(|e| e.into_inner())
}

/// Makes every buffer of the engine on a CUDA device set each of its bytes to `0xff` when it is
/// dropped, before its memory is freed, in this process while the guard it returns lives: a
/// kernel which reads a buffer after its free, before another allocation has taken its memory,
/// then reads NaNs and all-ones words and indices instead of the values it held, as it would
/// once another thread of the process had taken the memory. It changes what the engine does for
/// every test of the process, so a test which poisons holds the devices alone
/// ([`device_alone`]): a test beside it which compares its results against poisoned ones would
/// compare poisoned against poisoned. [`POISON_FREED_ENV`] poisons every test of its process.
#[must_use = "the buffers are poisoned only while the guard lives"]
pub fn poison_freed_buffers() -> PoisonedFrees {
    (crate::cuda::memory::POISONED_FREES).fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    PoisonedFrees(())
}

/// The guard of [`poison_freed_buffers`]: while it, or another, lives, every buffer dropped is
/// poisoned before its free.
#[derive(Debug)]
pub struct PoisonedFrees(());

impl Drop for PoisonedFrees {
    fn drop(&mut self) {
        (crate::cuda::memory::POISONED_FREES).fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Makes every snapshot of an observation taking the curves on a CUDA device fail with a
/// [`VoxelError::Cuda`] in this process while the guard it returns lives: a run fails in its
/// observation at its first stop, after it has created its store. The guard holds the devices
/// alone ([`device_alone`]), so no test sharing them sees its snapshots fail; dropped, it lets
/// the snapshots be again, so a test cannot leave the failure to the tests after it in its
/// process.
#[must_use = "the snapshots fail only while the guard lives"]
pub fn fail_device_snapshots() -> FailingSnapshots {
    let alone = device_alone();
    crate::observe::gpu::FAIL_SNAPSHOTS.store(true, std::sync::atomic::Ordering::Relaxed);
    FailingSnapshots { _alone: alone }
}

/// The guard of [`fail_device_snapshots`]: while it lives, every snapshot of an observation on a
/// CUDA device fails and no other test of the process uses the devices; dropped, no snapshot
/// fails.
#[derive(Debug)]
pub struct FailingSnapshots {
    /// The devices alone while the snapshots fail.
    _alone: RwLockWriteGuard<'static, ()>,
}

impl Drop for FailingSnapshots {
    fn drop(&mut self) {
        crate::observe::gpu::FAIL_SNAPSHOTS.store(false, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The guard of the staged neighbours' scratch of the CUDA sweeps built while the returned
/// [`StageGuard`] lives: each allocates past its scratch a guard of as many words as the scratch
/// holds at most, `2 * 8 * STAGE_CELLS` ([`crate::cuda::memory::STAGE_CELLS`]), and the read of
/// its state ([`crate::transport::Transport::state`]) fails where a kernel wrote into it. One
/// test at a time in a process.
pub fn guard_the_stage() -> StageGuard {
    let words = (2 * 8 * crate::cuda::memory::STAGE_CELLS) as usize;
    crate::transport::gpu::STAGE_GUARD.store(words, std::sync::atomic::Ordering::Relaxed);
    StageGuard(())
}

/// The guard of [`guard_the_stage`]: while it lives, the CUDA sweeps built guard their staged
/// neighbours' scratch; dropped, the ones built after do not.
#[derive(Debug)]
pub struct StageGuard(());

impl Drop for StageGuard {
    fn drop(&mut self) {
        crate::transport::gpu::STAGE_GUARD.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Caps the free memory every CUDA device reports in this process at `bytes` while the guard it
/// returns lives ([`CudaDevice::free_memory`]): a run then counts its need against no more, as
/// on a card with less room. One test at a time in a process.
#[must_use = "the free memory is capped only while the guard lives"]
pub fn cap_free_memory(bytes: u64) -> FreeMemoryCap {
    crate::cuda::FREE_MEMORY_CAP.store(bytes, std::sync::atomic::Ordering::Relaxed);
    FreeMemoryCap(())
}

/// The guard of [`cap_free_memory`]: while it lives, the devices report at most the bytes capped
/// free; dropped, what the driver tells.
#[derive(Debug)]
pub struct FreeMemoryCap(());

impl Drop for FreeMemoryCap {
    fn drop(&mut self) {
        crate::cuda::FREE_MEMORY_CAP.store(u64::MAX, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Sets the scale of the fixed-point amounts of the bile the cells feed in single precision for
/// the concentrations up to `c_max` mM, in place of [`crate::cells::BILE_ENRICHMENT`] times the
/// blood's, for the cells made while the guard it returns lives ([`crate::cells::Cells::new`]):
/// a tiny `c_max` drives a run's bile out of its fixed point's range. One test at a time in a
/// process.
#[must_use = "the bile's bound holds only while the guard lives"]
pub fn bound_the_bile(c_max: f64) -> BileBound {
    crate::cells::BILE_BOUND.store(c_max.to_bits(), std::sync::atomic::Ordering::Relaxed);
    BileBound(())
}

/// The guard of [`bound_the_bile`]: while it lives, the bile the cells feed takes the bound set;
/// dropped, [`crate::cells::BILE_ENRICHMENT`] times the blood's.
#[derive(Debug)]
pub struct BileBound(());

impl Drop for BileBound {
    fn drop(&mut self) {
        crate::cells::BILE_BOUND.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The environment variable which, set to `1`, makes a test that needs a CUDA device fail where
/// none opens instead of skipping: set on the machines with a GPU (hu-gpu).
pub const REQUIRE_CUDA_ENV: &str = "VOXSTRATA_REQUIRE_CUDA";

/// The environment variable which, set to `1`, poisons every freed buffer of the engine for the
/// whole test process from its first [`cuda_or_skip`] on ([`poison_freed_buffers`]): a run of
/// the CUDA tests with it finds a kernel that reads a buffer after its free.
pub const POISON_FREED_ENV: &str = "VOXSTRATA_POISON_FREED";

/// The CUDA device 0 for a test, or `None` after printing `SKIP: no CUDA device` (and why) where
/// none opens: a test starts with `let Some(dev) = cuda_or_skip() else { return };`. Where
/// [`POISON_FREED_ENV`] is `1`, the freed buffers of the process are poisoned from then on.
///
/// Panics where no device opens and [`REQUIRE_CUDA_ENV`] is `1`.
pub fn cuda_or_skip() -> Option<CudaDevice> {
    static POISONED: std::sync::Once = std::sync::Once::new();
    if std::env::var(POISON_FREED_ENV).is_ok_and(|v| v == "1") {
        // The guard is kept for the process: every test of it after this one poisons too.
        POISONED.call_once(|| std::mem::forget(poison_freed_buffers()));
    }
    match CudaDevice::open(0) {
        Ok(device) => Some(device),
        Err(e) => {
            if std::env::var(REQUIRE_CUDA_ENV).is_ok_and(|v| v == "1") {
                panic!("{REQUIRE_CUDA_ENV}=1 and no CUDA device opens: {e}");
            }
            eprintln!("SKIP: no CUDA device ({e})");
            None
        }
    }
}

/// The levels from `first` on of an image of the levels `levels` (finest first, each the one
/// before halved rounding up) whose level 0 is `values` with the weights `weights` (a value and a
/// finite weight >= 0 per voxel of level 0), made on `device` by the kernels of a CUDA transport's
/// output ([`crate::transport::Transport::field_levels`]) in single precision: a voxel of a NaN
/// value is no cell, or where `nan_cells` a cell whose value is a NaN of other bits than
/// `f32::NAN`'s (a state that diverged), the others are cells whose tissue fraction is their
/// weight, of a porosity 1. They are the bits of [`crate::store::multiscale::coarse_levels`] (and
/// level 0 of `values`, its NaN `f32::NAN`).
///
/// Errors: [`VoxelError::Cuda`] where NVRTC or the driver fail.
pub fn device_pyramid(
    device: &CudaDevice,
    levels: &[[usize; 3]],
    values: &[f32],
    weights: &[f32],
    first: usize,
    nan_cells: bool,
) -> Result<Vec<Vec<f32>>, VoxelError> {
    let slot: Vec<u32> = (0..values.len() as u32)
        .map(|n| match values[n as usize].is_nan() && !nan_cells {
            true => NONE,
            false => n,
        })
        .collect();
    // A NaN with its sign and a payload, which a conversion keeps.
    let diverged = f32::from_bits(0xffc0_0001);
    let cells: Vec<f32> = values
        .iter()
        .map(|&v| match (v.is_nan(), nan_cells) {
            (false, _) => v,
            (true, false) => 0.0,
            (true, true) => diverged,
        })
        .collect();
    let words: Vec<u32> = weights.iter().map(|w| w.to_bits()).collect();
    let u = Buffer::from_host(device, &cells)?;
    let word = Buffer::from_host(device, &words)?;
    let slot = Buffer::from_host(device, &slot)?;
    let stream = device.stream();
    let (u, word, slot) = (
        address(&u, stream),
        address(&word, stream),
        address(&slot, stream),
    );
    let pyramid = Pyramid::new(device, Precision::Single, levels.to_vec(), slot, word)?;
    let pending = pyramid.levels(u, 1.0, first)?;
    pending.wait()
}

/// The levels from `first` on of an image of the levels `levels` (finest first, each the one
/// before halved rounding up) whose level 0 is `values`, written on `device` and averaged there
/// by the run's pyramid ([`crate::observe::Snapshot::images`]) per `weight`: every voxel a cell
/// whose tissue fraction is `tissue`, of the phases `shares`. They are the bits of
/// [`crate::observe::Observation::image_levels`] of the same level 0 (`values` itself where
/// `first` is 0, its NaN `f32::NAN`).
///
/// Errors: [`VoxelError::Cuda`] where NVRTC or the driver fail.
pub fn device_image(
    device: &CudaDevice,
    levels: &[[usize; 3]],
    values: &[f32],
    tissue: &[f32],
    weight: crate::observe::ImageWeight,
    shares: crate::cells::PhaseShares,
    first: usize,
) -> Result<Vec<Vec<f32>>, VoxelError> {
    let slot: Vec<u32> = (0..values.len() as u32).collect();
    let words: Vec<u32> = tissue.iter().map(|t| t.to_bits()).collect();
    let word = Buffer::from_host(device, &words)?;
    let slot = Buffer::from_host(device, &slot)?;
    let stream = device.stream();
    let (word, slot) = (address(&word, stream), address(&slot, stream));
    // Level 0 on the device, gathered chunk by chunk as a field's of the slots' values, each
    // voxel its own slot.
    let image = Buffer::from_host(device, values)?;
    let u = address(&image, stream);
    let pyramid = Pyramid::new(device, Precision::Single, levels.to_vec(), slot, word)?;
    let pending = pyramid.image(weight, shares, first, |level0, chunk| {
        pyramid.gather(u, slot, chunk, level0)
    })?;
    pending.wait()
}

/// The wall times of a perfusion solve on a CUDA device in seconds ([`perfusion_timed`]).
#[derive(Debug, Clone, Copy)]
pub struct PerfusionTimes {
    /// The system built and uploaded.
    pub setup: f64,
    /// The conjugate gradient's iterations.
    pub iterations: f64,
    /// The pressures downloaded, the solution on the host and the buffers freed.
    pub finish: f64,
}

/// The steady perfusion of `problem` on `device` in `precision` converged to `rtol`
/// ([`crate::perfusion::solve`] on CUDA, without the faces' flows), with its wall times; the
/// voxels' well links come by as `links` says.
///
/// Errors: those of [`crate::perfusion::solve`].
pub fn perfusion_timed(
    problem: &PerfusionProblem,
    device: &CudaDevice,
    precision: Precision,
    rtol: f64,
    links: WellLinks,
) -> Result<(PerfusionSolution, PerfusionTimes), VoxelError> {
    let tolerances = Tolerances::new(rtol);
    let (solution, kept, times) =
        cuda::solve_timed(problem, device, precision, &tolerances, links)?;
    drop(kept);
    device.synchronize()?;
    let times = PerfusionTimes {
        setup: times.setup,
        iterations: times.iterations,
        finish: times.finish,
    };
    Ok((solution, times))
}

/// The steady perfusion of `problem` on `device` in `precision` converged to `rtol` with its
/// arrays on the device ([`crate::perfusion::solve_on_device`]), the voxels' well links come by
/// as `links` says.
///
/// Errors: those of [`crate::perfusion::solve_on_device`].
pub fn perfusion_on_device(
    problem: &PerfusionProblem,
    device: &CudaDevice,
    precision: Precision,
    rtol: f64,
    links: WellLinks,
) -> Result<(PerfusionSolution, crate::perfusion::DevicePerfusion), VoxelError> {
    cuda::solve_on_device(problem, device, precision, &Tolerances::new(rtol), links)
}

/// The imbalance of the flows and the magnitudes `S` of the residual's terms, which scale the
/// rounding floor of the imbalance's tolerance ([`crate::perfusion::Tolerances`]), at the
/// pressures of `solution` of `problem` (those of its unknowns, 0 at the other voxels): as the
/// solve on the CUDA `device` checks them, in double, or with `None` as the CPU's solve does.
///
/// Errors: on a device, those of [`crate::perfusion::solve`] before its iterations.
pub fn perfusion_check(
    problem: &PerfusionProblem,
    solution: &PerfusionSolution,
    device: Option<&CudaDevice>,
) -> Result<(f64, f64), VoxelError> {
    let x = cpu::iterate_of(problem, solution);
    match device {
        Some(device) => cuda::check_at(problem, device, x),
        None => Ok(cpu::check_at(problem, &x)),
    }
}

/// The sums of `transport`'s sweep per part before they are combined: the amounts at its state
/// and the compensation's amounts since time 0, per brick of the grid and then per chunk of
/// 4096 nodes ([`SumParts`]), on the CPU or the device it runs on.
///
/// Errors: [`VoxelError::Cuda`] where a launch or a copy on a CUDA device fails.
pub fn sweep_parts(transport: &Transport) -> Result<SumParts, VoxelError> {
    transport.sum_parts()
}

/// In single precision on a CUDA device the exponent `e` of the fixed point of `transport` and
/// each cell's amount in it, a unit `2^-e` mM um^3, in the order of [`Transport::state`]; `None`
/// in double and on the CPU.
///
/// Errors: [`VoxelError::Cuda`] where the copy fails.
pub fn fixed_amounts(transport: &Transport) -> Result<Option<(i32, Vec<i64>)>, VoxelError> {
    transport.fixed_amounts()
}

/// In single precision on a CUDA device the total of every slot of the continuity's fixed-point
/// amounts of `transport` set to `units` (where a long run's continuity is kept) and its balance's
/// base moved with them, as if a long run had booked so much continuity; nothing in double and on
/// the CPU.
///
/// Errors: [`VoxelError::Cuda`] where the copy fails.
pub fn preload_continuity(transport: &mut Transport, units: i64) -> Result<(), VoxelError> {
    transport.preload_continuity(units)
}

/// In single precision on a CUDA device the scale of the fixed-point amounts of `transport` set
/// for the concentrations up to `c_max` mM before its first step, as the cells set the bile's: a
/// tiny `c_max` drives a sweep out of its fixed point's range. Nothing in double and on the CPU.
///
/// Errors: [`VoxelError::Contract`] after the first step and where the scale refuses `c_max`;
/// [`VoxelError::Cuda`] where a copy or a launch fails.
pub fn bound_concentrations(transport: &mut Transport, c_max: f64) -> Result<(), VoxelError> {
    transport.bound_concentrations(c_max)
}

/// The cells of `model` on a CUDA device with the bile's share `bile`, each link's field the
/// field of the first transport of its pair in `fields` (one pair per link, in their order) on
/// the flows of the second, as [`crate::cells::Cells::new`] never takes them (it takes each
/// transport's field on its own flows): a field on other flows than its own is refused.
///
/// Their mapped parameters at the value of `map` in each cell's voxel (one per voxel of the
/// grid), passed to the cells as it is: no check of [`crate::cells::Cells::new`] stands before
/// theirs.
///
/// Errors: those of [`crate::cells::Cells::new`] on a CUDA device.
///
/// # Panics
///
/// Where a transport is not on a CUDA device, or `fields` is not one pair per link.
pub fn device_cells_of(
    model: std::sync::Arc<crate::cells::CellModel>,
    fields: &[(&Transport, &Transport)],
    bile: f64,
    map: Option<&[f32]>,
) -> Result<crate::cells::DeviceCells, VoxelError> {
    let fields: Vec<_> = (fields.iter())
        .map(|(field, flows)| {
            let (field, _) = field.device_blood().expect("a transport on a device");
            let (_, flows) = flows.device_blood().expect("a transport on a device");
            (field, flows)
        })
        .collect();
    let first = (model.phase_links(contracts::Phase::Blood).next())
        .expect("the model links a field of the blood phase")
        .0;
    let shares = crate::cells::PhaseShares {
        blood: fields[first].0.porosity,
        bile,
    };
    let checked = crate::cells::DeviceCells::check(&model, &fields)?;
    crate::cells::DeviceCells::new(model, &fields, shares, map, checked)
}

/// The cells of `model` on the CPU over the transports `transports` (one per link, in their
/// order, each on the CPU) with no bile, on one thread, their mapped parameters at the value of
/// `map` in each cell's voxel, passed to the cells as it is: no check of
/// [`crate::cells::Cells::new`] stands before theirs.
///
/// Errors: those of [`crate::cells::Cells::new`] on the CPU.
///
/// # Panics
///
/// Where a transport is not on the CPU, or the first link is not of the blood.
pub fn cpu_cells_of(
    model: std::sync::Arc<crate::cells::CellModel>,
    transports: &[&Transport],
    map: Option<&[f32]>,
) -> Result<(), VoxelError> {
    let plans: Vec<_> = (transports.iter())
        .map(|t| std::sync::Arc::clone(t.cpu_plan().expect("a transport on the CPU")))
        .collect();
    let shares = crate::cells::PhaseShares {
        blood: plans[0].porosity,
        bile: 0.0,
    };
    crate::cells::CpuCells::new(model, plans, shares, 1, map).map(|_| ())
}

/// On a CUDA device the value of the first tissue cell of `transport` set to NaN, its amount
/// kept, past the checks of [`Transport::set_state`], as a value gone wrong in a step would be:
/// the next step's checks of the fixed point's range see it. Nothing on the CPU.
///
/// Errors: [`VoxelError::Cuda`] where the copy fails.
pub fn poison_a_value(transport: &mut Transport) -> Result<(), VoxelError> {
    transport.poison_a_value()
}

/// The checks of the fixed point's range of the single sweep on `device` on their own: per case
/// `(v, k, amount)` whether the check of the float product `v k` (2^62 or more in magnitude, or
/// NaN) or of the amount (not within 2^62 in magnitude) fails, as a thread of a kernel would set
/// the overflow word.
///
/// Errors: [`VoxelError::Cuda`] where NVRTC, an allocation, the launch or a copy fails.
pub fn fixed_range_checks(
    device: &CudaDevice,
    cases: &[(f32, f32, i64)],
) -> Result<Vec<bool>, VoxelError> {
    crate::transport::gpu::fixed_range_checks(device, cases)
}

/// On a CUDA device the graph of a step of `transport` dropped, as the sweep of flows without
/// cells has none: each step then launches nothing, as there; nothing on the CPU.
pub fn drop_step_graph(transport: &mut Transport) {
    transport.drop_step_graph();
}

/// Makes each step's implicit diffusion of `transport` in double restart its conjugate gradient
/// from the true residual once, at its first convergence, as where the recurrence's residual met
/// the tolerance and the true one did not (a drift no small case shows), on the CPU and on a CUDA
/// device alike: for the tests of the restart, which then runs at every step (the tally's
/// `restarts`). Single precision, which stops on the recurrence's residual, does not restart.
pub fn restart_the_diffusion_once_a_step(transport: &mut Transport) {
    transport.restart_the_diffusion_once_a_step();
}

/// While the guard lives, the implicit diffusions made on a CUDA device take `preconditioner` at
/// every step, whatever their diffusion number ([`crate::transport::KAPPA_VCYCLE`]), for the
/// measures of its cost; one guard at a time in a process. The device's memory counts
/// ([`crate::cuda::memory::Diffusing`]) do not follow it.
pub fn force_device_preconditioner(preconditioner: Preconditioner) -> ForcedPreconditioner {
    let forced = match preconditioner {
        Preconditioner::Jacobi => 1,
        Preconditioner::VCycle => 2,
    };
    crate::transport::diffusion_gpu::FORCED.store(forced, std::sync::atomic::Ordering::Relaxed);
    ForcedPreconditioner(())
}

/// The guard of [`force_device_preconditioner`].
#[derive(Debug)]
pub struct ForcedPreconditioner(());

impl Drop for ForcedPreconditioner {
    fn drop(&mut self) {
        crate::transport::diffusion_gpu::FORCED.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// While the guard lives, the sweeps compiled in single precision keep no link out of a tissue
/// cell walked from the balls (`sweep.cu`'s `WALKED_OUT` 0): every cell with one walks its balls
/// again once its value is known, the branch of a cell with more such links than kept.
pub fn rewalk_every_out_link() -> RewalkGuard {
    crate::transport::gpu::REWALK.store(true, std::sync::atomic::Ordering::Relaxed);
    RewalkGuard(())
}

/// The guard of [`rewalk_every_out_link`].
#[derive(Debug)]
pub struct RewalkGuard(());

impl Drop for RewalkGuard {
    fn drop(&mut self) {
        crate::transport::gpu::REWALK.store(false, std::sync::atomic::Ordering::Relaxed);
    }
}

/// While the guard lives, the CUDA sweeps record their steps' tissue wavefronts with the trees
/// apart without the sums of their links' in-flows, as a wiring that forgot them would: a tissue
/// cell launched so traps (`sweep.cu`'s `wavefront`), which fails the step, rather than drop its
/// links. One test at a time in a process.
pub fn forget_the_link_sums() -> ForgottenSums {
    crate::transport::gpu::FORGET_LINK_SUMS.store(true, std::sync::atomic::Ordering::Relaxed);
    ForgottenSums(())
}

/// The guard of [`forget_the_link_sums`].
#[derive(Debug)]
pub struct ForgottenSums(());

impl Drop for ForgottenSums {
    fn drop(&mut self) {
        crate::transport::gpu::FORGET_LINK_SUMS.store(false, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The most links out of a tissue cell the single precision walk of the bins keeps while it
/// walks them (`sweep.cu`'s `WALKED_OUT`): a cell with more walks its balls again.
pub const WALKED_OUT: u32 = crate::transport::gpu::WALKED_OUT;

/// The balls of a bin the single precision walk takes at a time (`sweep.cu`'s `WALK_BATCH`).
pub const WALK_BATCH: u32 = crate::transport::gpu::WALK_BATCH;

/// The links of a tissue cell the single precision sweep takes from the compact table at a time
/// (`sweep.cu`'s `TABLE_BATCH`); it keeps no link out but reads them again.
pub const TABLE_BATCH: u32 = crate::transport::gpu::TABLE_BATCH;

/// The registers and the bytes of local memory (its stack frame and spills) a thread of the
/// sweep's kernel `name` (`kernels/sweep.cu`) takes on `device` in `precision`, as a sweep
/// compiles it.
///
/// Errors: [`VoxelError::Cuda`] where NVRTC or the driver fail, or there is no such kernel.
pub fn sweep_kernel_resources(
    device: &CudaDevice,
    precision: Precision,
    name: &str,
) -> Result<(u32, u32), VoxelError> {
    crate::transport::gpu::sweep_kernel_resources(device, precision, name)
}

/// The exclusive scan of the 64-bit `counts` on `device` (`Scan::run_wide`, the compact table's
/// starts): each count's start, and the total after the last.
///
/// Errors: [`VoxelError::Cuda`] where NVRTC, an allocation, a launch or a copy fails.
pub fn scan_wide(device: &CudaDevice, counts: &[u64]) -> Result<Vec<u64>, VoxelError> {
    crate::perfusion::cuda::scan_wide(device, counts)
}

/// A compact table of well links on the host: the 64-bit start of each row and the end of the
/// last, and the entry of each link ([`compact_links`]).
pub type CompactTable = (Vec<u64>, Vec<u32>);

/// The compact table of the well links of the voxels of `problem` built on `device` in
/// `precision` as the perfusion reads it (`CompactLinks`), downloaded: each
/// voxel's links' start and the end of the last (64-bit), and the entry of each link, its well
/// above 8 bits and its voxel's samples inside the ball below; `None` without wells.
///
/// Errors: [`VoxelError::Cuda`] where NVRTC, an allocation, a launch or a copy fails.
pub fn compact_links(
    device: &CudaDevice,
    problem: &PerfusionProblem,
    precision: Precision,
) -> Result<Option<CompactTable>, VoxelError> {
    let Some(wells) = crate::cuda::wells::DeviceWells::new(device, &problem.wells)? else {
        return Ok(None);
    };
    let lumen = Buffer::from_host(device, problem.fractions.lumen_samples())?;
    let table = cuda::compact_links(problem, device, precision, &wells, &lumen)?;
    let voxels = problem.grid.len();
    let what = "the compact table of the well links";
    let start = crate::transport::device_plan::download(device, &table.start, 0..voxels + 1, what)?;
    let links = start[voxels] as usize;
    let entry = crate::transport::device_plan::download(device, &table.entry, 0..links, what)?;
    Ok(Some((start, entry)))
}

/// The PTX of the sweep's kernels (`kernels/sweep.cu`) on `device` in `precision`, as a sweep
/// compiles them.
///
/// Errors: [`VoxelError::Cuda`] where NVRTC fails.
pub fn sweep_ptx(device: &CudaDevice, precision: Precision) -> Result<String, VoxelError> {
    crate::transport::gpu::sweep_ptx(device, precision)
}

/// The rate `q_in / S` of each cell of `transport` in 1/s (0 where its field is not advected), the
/// parts of the greatest rate its Courant number is taken from, on the CPU or the device it runs
/// on.
///
/// Errors: [`VoxelError::Cuda`] where a launch or a copy on a CUDA device fails.
pub fn sweep_rates(transport: &Transport) -> Result<Vec<f64>, VoxelError> {
    transport.rates()
}

/// Keeps the sums of [`sweep_ball_chunks`] of each step of `transport` from its next step on: on
/// the CPU, which takes them from its sweep's values before the step's implicit diffusion moves
/// them; nothing on a CUDA device, whose tasks of the balls hold them anyway.
pub fn keep_sweep_ball_chunks(transport: &mut Transport) {
    transport.keep_ball_chunk_sums();
}

/// The sums of the in-flows into each ball's node from one of its wells and of their terms
/// `q u'` per 32 rows of the well's box in the last step of `transport` in double, by well and
/// chunk: on a CUDA device the sums of its tasks of the balls, on the CPU those of its sweep's
/// rows in the device's chunks from the sweep's values of the step, before its diffusion, kept
/// since [`keep_sweep_ball_chunks`]; the parts of the nodes' sums.
///
/// Errors: [`VoxelError::Cuda`] where a copy on a CUDA device fails, [`VoxelError::Contract`]
/// on the CPU where its sums were not kept before the step.
pub fn sweep_ball_chunks(transport: &Transport) -> Result<BallChunkSums, VoxelError> {
    transport.ball_chunk_sums()
}

/// The transport of `plan` on the CPU at time 0 on `threads` threads with the trees in one chain
/// with the tissue, the well links on it, whatever the plan's links ([`Transport::new`] takes
/// the trees apart where the plan does, [`crate::transport::TransportPlan::trees_apart`]): the
/// reference the trees apart equal bit for bit.
///
/// Errors: those of [`Transport::new`].
pub fn transport_in_one_chain(
    plan: TransportPlan,
    threads: usize,
) -> Result<Transport, VoxelError> {
    Transport::in_one_chain(plan, threads)
}

/// The order the CPU's sweep cut by `partition` ([`Transport::on_parts`]) sweeps the part `part`
/// in, built from `plan`'s own order without the pressures: the wavefronts of
/// [`SweepOrder::of_part`].
pub fn part_order_in_plan(plan: &TransportPlan, partition: &Partition, part: usize) -> SweepOrder {
    let tissue_part = crate::transport::order::tissue_parts(plan, partition);
    let spatial = crate::transport::order::spatial_order(plan).expect("the plan took its keys");
    SweepOrder::of_part_in_plan(plan, &tissue_part, &spatial, part)
}

/// The sweep order of the nodes of the tree `tree` of `plan` alone, which `flow` drives: the
/// reference of the trees' phases of an order with the trees apart.
///
/// Errors: [`VoxelError::Cycle`] for a flow against the pressures, [`VoxelError::Contract`] for
/// pressures not of the plan's problem.
pub fn tree_order(
    plan: &TransportPlan,
    flow: &PerfusionSolution,
    tree: vessels::TreeId,
) -> Result<SweepOrder, VoxelError> {
    SweepOrder::of_tree(plan, flow, tree)
}

/// The sweep order of the tissue cells of `plan` alone, which `flow` drives: the reference of
/// the tissue's phase of an order with the trees apart.
///
/// Errors: [`VoxelError::Cycle`] for a flow against the pressures, [`VoxelError::Contract`] for
/// pressures not of the plan's problem.
pub fn tissue_order(
    plan: &TransportPlan,
    flow: &PerfusionSolution,
) -> Result<SweepOrder, VoxelError> {
    SweepOrder::of_tissue(plan, flow)
}

/// Applies `f` to the blood of the tissue cells of `transport` on the CPU, as the cells exchange
/// with it (the concentrations of its tissue cells in mM); nothing on a CUDA device.
pub fn change_blood(transport: &mut Transport, f: impl FnOnce(&mut [f64])) {
    if let Some(u) = transport.tissue_mut() {
        f(u);
    }
}

/// Whether each node of `plan` feeds no tissue (the venous tree), which the parts of a CPU sweep
/// cut by a partition ([`Transport::on_parts`]) sweep once after the last pass.
pub fn venous_nodes(plan: &TransportPlan) -> Vec<bool> {
    crate::transport::parts::venous_nodes(plan)
}

/// A boundary face as the totals order it: a held link by the global voxel of its cell and the
/// direction from it to the held voxel (0 to 5: -z, -y, -x, +x, +y, +z), or a root by its index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundaryKey {
    /// A held link.
    HeldLink {
        /// The global index of the voxel of the face's cell.
        voxel: u64,
        /// The direction from the cell to the held voxel.
        direction: u8,
    },
    /// A root of the trees, by its index among the roots.
    Root(usize),
}

/// The boundary faces of the CPU's `plan` in the order their totals sum them in: the held links
/// by their keys, then the roots.
pub fn plan_boundary_order(plan: &TransportPlan) -> Vec<BoundaryKey> {
    keyed(&plan.boundary_order(), &plan.held_link_keys())
}

/// The boundary faces of the device's `flows` in the order their totals sum them in, from the
/// keys the device wrote ([`crate::transport::DeviceFlows`]).
pub fn device_boundary_order(flows: &DeviceFlows) -> Vec<BoundaryKey> {
    let (order, keys) = flows.boundary_order();
    keyed(order, keys)
}

/// The faces `order` as [`BoundaryKey`]s, `keys` the held links' keys, the faces before the
/// roots.
fn keyed(order: &[u32], keys: &[u64]) -> Vec<BoundaryKey> {
    (order.iter())
        .map(|&f| match keys.get(f as usize) {
            Some(&key) => BoundaryKey::HeldLink {
                voxel: key / 6,
                direction: (key % 6) as u8,
            },
            None => BoundaryKey::Root(f as usize - keys.len()),
        })
        .collect()
}

pub use crate::perfusion::cuda::BallTerm;

/// The wells' sums of a [`BallTerm`] with the voxels at `x_t` and the nodes at `x_n` and the
/// sums of the segments of their boxes' rows they are combined from ([`crate::wells::ball_sum`]).
#[derive(Debug, Clone, PartialEq)]
pub struct BallParts {
    /// Per well, per row of its box (along x, by y then z), the sum of each of the row's
    /// segments left to right ([`crate::wells::segments`]), NaN for a segment without a link.
    pub segments: Vec<Vec<Vec<f64>>>,
    /// The sum of each well.
    pub sums: Vec<f64>,
}

/// The [`BallParts`] of the `term` of the wells of `problem` with the voxels at `x_t` and the
/// nodes at `x_n` on the CUDA `device` in double, or with `None` on the CPU: the wells' sums the
/// perfusion's solve takes there ([`crate::perfusion`]), the CPU's segments' sums each its links'
/// terms in the order of the voxels from `-0.0`.
///
/// Errors: on a device, [`VoxelError::Cuda`] where NVRTC, an allocation, a launch or a copy
/// fails.
pub fn ball_parts(
    problem: &PerfusionProblem,
    (x_t, x_n): (&[f64], &[f64]),
    term: BallTerm,
    device: Option<&CudaDevice>,
) -> Result<BallParts, VoxelError> {
    let wells = &problem.wells;
    let (flat, sums) = match device {
        Some(device) => cuda::ball_parts(problem, device, (x_t, x_n), term)?,
        None => {
            let tissue = &problem.fractions;
            let mut flat = vec![f64::NAN; wells.sizes().segments as usize];
            for (w, well) in wells.wells().iter().enumerate() {
                let node = x_n[well.node as usize];
                let per_row = (well.box_segments() / wells.box_rows(w) as u64) as usize;
                let leftmost = well.origin[0] as usize / crate::partition::ALIGN;
                wells.for_each_link_in_segments(w, tissue, |row, segment, v, g| {
                    let x = match term {
                        BallTerm::Flow => g * x_t[v],
                        BallTerm::Magnitude => g * (node.abs() + x_t[v].abs()),
                        BallTerm::Terminal => g * (node - x_t[v]),
                    };
                    let part =
                        &mut flat[well.segments as usize + row * per_row + segment - leftmost];
                    *part = if part.is_nan() { -0.0 + x } else { *part + x };
                });
            }
            let sums = match term {
                BallTerm::Flow => {
                    let mut sums = vec![0.0; wells.len()];
                    cpu::well_sums(problem, x_t, &mut sums);
                    sums
                }
                BallTerm::Magnitude => cpu::well_magnitudes(problem, x_n, x_t),
                BallTerm::Terminal => cpu::well_flows_out(problem, x_n, x_t),
            };
            (flat, sums)
        }
    };
    let segments = (wells.wells().iter().enumerate())
        .map(|(w, well)| {
            let rows = wells.box_rows(w);
            let per_row = (well.box_segments() / rows as u64) as usize;
            let first = well.segments as usize;
            (flat[first..first + rows * per_row].chunks(per_row))
                .map(<[f64]>::to_vec)
                .collect()
        })
        .collect();
    Ok(BallParts { segments, sums })
}

/// The tissue fraction of each voxel of the samples `lumen` in the lumen as the perfusion's
/// kernels on `device` decode it, for the tests against the host's
/// ([`crate::fractions::tissue_of`]).
///
/// Errors: [`VoxelError::Cuda`] where NVRTC, an allocation, a launch or a copy fails.
pub fn device_tissue_fractions(device: &CudaDevice, lumen: &[u8]) -> Result<Vec<f32>, VoxelError> {
    cuda::tissue_fractions(device, lumen)
}

/// The dot product of `a` and `b`, a value per voxel of a grid of `dims` voxels, on `device` as
/// the device perfusion's conjugate gradient takes it over the tissue: a plain sum per brick
/// combined in the fixed tree on the device.
///
/// Errors: [`VoxelError::Cuda`] where NVRTC, an allocation, a launch or a copy fails.
pub fn device_grid_dot(
    device: &CudaDevice,
    dims: [usize; 3],
    a: &[f64],
    b: &[f64],
) -> Result<f64, VoxelError> {
    cuda::tissue_dot(device, dims, a, b)
}

/// The implicit diffusion of `plan` at the step `dt` in `precision` ([`Diffusion::new`]) with the
/// preconditioner `preconditioner` in place of the one its diffusion number chooses
/// ([`crate::transport::KAPPA_VCYCLE`]), for the measures of the preconditioners' costs.
///
/// Errors: those of [`Diffusion::new`].
pub fn diffusion_with(
    plan: &TransportPlan,
    dt: f64,
    precision: Precision,
    preconditioner: Preconditioner,
) -> Result<Option<Diffusion>, VoxelError> {
    Diffusion::build(plan, dt, precision, Some(preconditioner))
}

#[cfg(test)]
mod tests {
    use super::process_mib;

    #[test]
    fn the_memory_of_this_process_is_read_from_its_line() {
        let csv = "1234, 512\n5678, 203\n";
        assert_eq!(process_mib(csv, 5678), Ok(203));
        assert_eq!(process_mib(csv, 1234), Ok(512));
    }

    #[test]
    fn a_process_nvidia_smi_does_not_list_is_an_error_naming_it() {
        // Another pid namespace (a container) or MIG, where no process is listed.
        for csv in ["1234, 512\n", "", "No running processes found\n"] {
            let error = process_mib(csv, 42).unwrap_err();
            assert!(
                error.starts_with("nvidia-smi lists no memory of this process (42) among "),
                "{error}"
            );
        }
        let error = process_mib("42, [N/A]\n", 42).unwrap_err();
        assert!(
            error.starts_with("nvidia-smi, the memory of this process (42): \"[N/A]\": "),
            "{error}"
        );
    }
}
